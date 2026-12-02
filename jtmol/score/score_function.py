"""Score function: sum of weighted :class:`EnergyTerm` s.

Upstream reference: :mod:`tmol.score.score_function`. The torch version
maintains an ordered list of nn.Module terms, a weight tensor, and three
"dirty" flags for the sorted term caches. The JAX port is deliberately
simpler:

* Weights are a plain ``dict[ScoreType, float]``. They are Python floats
  (static under ``jit``), so changing a weight does not invalidate the
  traced energy graph - only changing which term is registered does.
* Terms are a ``list[EnergyTerm]`` in insertion order. There are no
  separate one-body / two-body / multi-body buckets because the JAX
  design collapses all body counts into a single ``__call__(pose_stack,
  term_state, coords)`` signature.
* Registration is lazy: the first time :meth:`set_weight` mentions a
  score type that no currently-registered term provides, the import
  path is looked up in :data:`_TERM_FOR_TYPE`, the module imported, and
  the term instantiated.

The score function produces three levels of output:

    * :meth:`setup_for_pose_stack`  - precompute per-pose state.
    * ``__call__``                  - scalar-per-pose weighted total.
    * :meth:`score_by_term`         - dict of weighted per-score-type
                                      energies.

All three accept an optional ``coords_override`` that is threaded into
every term; ``jax.grad`` differentiates with respect to it.
"""

from __future__ import annotations

import functools
import importlib
from typing import Any, Callable, Optional

import attrs
import jax
import jax.numpy as jnp
import yaml

from jtmol.score.energy_term import EnergyTerm
from jtmol.score.score_types import ScoreType


# Term registry: the import path of each EnergyTerm class,
# "module.path:ClassName", to the score types it produces. ``_TERM_FOR_TYPE``
# is the inverse. The ScoreFunction uses it to lazily import and instantiate
# a term when a weight is first set for a score type it covers.
_TERMS: dict[str, tuple[ScoreType, ...]] = {
    "jtmol.score.ljlk.ljlk_energy_term:LJLKEnergyTerm": (
        ScoreType.fa_ljatr, ScoreType.fa_ljrep, ScoreType.fa_lk,
    ),
    "jtmol.score.elec.elec_energy_term:ElecEnergyTerm": (ScoreType.fa_elec,),
    "jtmol.score.hbond.hbond_energy_term:HBondEnergyTerm": (ScoreType.hbond,),
    "jtmol.score.cartbonded.cartbonded_energy_term:CartBondedEnergyTerm": (
        ScoreType.cart_lengths, ScoreType.cart_angles, ScoreType.cart_torsions,
        ScoreType.cart_impropers, ScoreType.cart_hxltorsions,
    ),
    "jtmol.score.constraint.constraint_energy_term:ConstraintEnergyTerm": (ScoreType.constraint,),
    "jtmol.score.disulfide.disulfide_energy_term:DisulfideEnergyTerm": (ScoreType.disulfide,),
    "jtmol.score.backbone_torsion.backbone_torsion_energy_term:BackboneTorsionEnergyTerm": (
        ScoreType.omega, ScoreType.rama,
    ),
    "jtmol.score.dunbrack.dunbrack_energy_term:DunbrackEnergyTerm": (
        ScoreType.dunbrack_rot, ScoreType.dunbrack_rotdev, ScoreType.dunbrack_semirot,
    ),
    "jtmol.score.lk_ball.lk_ball_energy_term:LKBallEnergyTerm": (
        ScoreType.lk_ball_iso, ScoreType.lk_ball, ScoreType.lk_bridge, ScoreType.lk_bridge_uncpl,
    ),
    "jtmol.score.ref.ref_energy_term:RefEnergyTerm": (ScoreType.ref,),
    "jtmol.score.genbonded.genbonded_energy_term:GenBondedEnergyTerm": (
        ScoreType.gen_torsions, ScoreType.gen_bond_length, ScoreType.gen_bond_angle,
    ),
    "jtmol.score.na_torsion.na_torsion_energy_term:NaTorsionEnergyTerm": (
        ScoreType.na_torsion, ScoreType.na_torsion_well,
    ),
    "jtmol.score.metal.metal_coordination_energy_term:MetalCoordinationEnergyTerm": (
        ScoreType.metal_coordination,
    ),
}  # fmt: skip
_TERM_FOR_TYPE: dict[ScoreType, str] = {st: path for path, sts in _TERMS.items() for st in sts}


# Major version of the .sfxn weights-file format this reader understands.
SFXN_FORMAT_VERSION = "1"


def _resolve(path: str):
    """Turn a ``"pkg.mod:Name"`` string into the referenced object."""
    module_path, _, attr = path.partition(":")
    if not attr:
        raise ValueError(f"Invalid term import path {path!r}: expected 'module:ClassName'.")
    module = importlib.import_module(module_path)
    return getattr(module, attr)


# ---------------------------------------------------------------------- #
# Per-pose term state bag.                                               #
# ---------------------------------------------------------------------- #


@attrs.define(slots=False)
class ScoreFunctionState:
    """Bag of per-term, per-pose-stack precomputed state.

    Produced by :meth:`ScoreFunction.setup_for_pose_stack` and threaded
    through subsequent score calls. It is registered as a JAX pytree so
    it can flow through ``jit``, ``vmap``, and ``scan`` transparently;
    ``term_states`` is a list of pytrees (one per registered term, in
    the same order as :attr:`ScoreFunction._terms`).
    """

    term_states: list[Any]


def _sfs_flatten(s: ScoreFunctionState):
    return (s.term_states,), None


def _sfs_unflatten(aux, children):
    (term_states,) = children
    return ScoreFunctionState(term_states=list(term_states))


jax.tree_util.register_pytree_node(ScoreFunctionState, _sfs_flatten, _sfs_unflatten)


# ---------------------------------------------------------------------- #
# Score function.                                                        #
# ---------------------------------------------------------------------- #


class ScoreFunction:
    """Weighted sum of :class:`EnergyTerm`s.

    Build one by creating an empty score function against a
    :class:`~jtmol.database.ParameterDatabase` and then calling
    :meth:`set_weight` for each desired channel, or use the
    :func:`~jtmol.score.beta2016_score_function` preset for the
    full beta_nov2016_cart weights.

    The score function is immutable with respect to ``jit``: the set of
    registered terms and the weights are captured into the traced graph
    when you first call it. If you later want to change weights or add a
    term, re-run ``jax.jit`` (or call ``sfxn`` fresh in eager mode).

    Parameters
    ----------
    param_db
        Parameter database shared between all energy terms.
    """

    def __init__(self, param_db: Any):
        self._param_db = param_db
        self._weights: dict[ScoreType, float] = {}
        self._terms: list[EnergyTerm] = []
        # st -> index into self._terms, for fast "is this covered?" checks
        # and for locating the owning term when a weight is zeroed.
        self._term_for_st: dict[ScoreType, int] = {}
        # Caches of pre-jitted closures, keyed by ``id(pose_stack)`` and by
        # the precision their setup was made in. Each entry holds up to three
        # variants (``value``, ``grad``, ``value_and_grad``) so repeated calls
        # with the same pose stack don't recompile. See :meth:`jitted` /
        # :meth:`jitted_grad` / :meth:`jitted_value_and_grad`.
        self._jit_cache: dict[tuple[int, bool], dict[str, Callable]] = {}
        self._options: dict[str, Any] = {}

    @classmethod
    def from_sfxn_file(cls, path: str, param_db: Any = None) -> "ScoreFunction":
        """Build a score function from a ``.sfxn`` weights file.

        The file is YAML with a ``version``, a ``weights`` mapping from
        score type names to weights and optional ``options`` (see
        :meth:`set_options`). The bundled files are in
        ``jtmol/database/score_functions``.
        """
        if param_db is None:
            from jtmol.database import ParameterDatabase

            param_db = ParameterDatabase.get_default()
        with open(path) as f:
            data = yaml.load(f, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))

        version = data.get("version")
        if version is None or str(version).split(".")[0] != SFXN_FORMAT_VERSION:
            raise ValueError(
                f"{path}: .sfxn format version {version!r} is not readable; "
                f"expected major version {SFXN_FORMAT_VERSION}."
            )

        sfxn = cls(param_db)
        for name, weight in data["weights"].items():
            st = ScoreType[name]
            # A channel of the file that no term in _TERM_FOR_TYPE implements
            # is left out.
            if st in _TERM_FOR_TYPE:
                sfxn.set_weight(st, weight)
        sfxn.set_options(data.get("options", {}))
        return sfxn

    def set_options(self, options: dict[str, Any]) -> None:
        """Replace the options passed to every term that takes options.

        ``soft_rep`` selects the soft Lennard-Jones repulsive wall and
        ``ref_weights`` replaces the reference energies of the database.
        """
        self._options = dict(options)
        for term in self._terms:
            term.set_options(self._options)
        self._jit_cache.clear()

    # ------------------------------------------------------------------ #
    # Weight management.                                                 #
    # ------------------------------------------------------------------ #

    def set_weight(self, st: ScoreType, weight: float) -> None:
        """Set the weight for score type ``st``.

        If no currently registered term produces ``st``, look the term
        up in :data:`_TERM_FOR_TYPE`, import it, and add it. Setting a
        weight to ``0.0`` does *not* remove the term - the term stays
        registered so its sibling score types continue to work. A zero
        weight for a score type that no term implements is ignored, so a
        loop that zeroes every ``ScoreType`` works.
        """
        if not isinstance(st, ScoreType):
            raise TypeError(f"Expected ScoreType, got {type(st).__name__}")
        if st not in self._term_for_st:
            if weight == 0.0 and st not in _TERM_FOR_TYPE:
                return
            self._retrieve_term_for_score_type(st)
        if self._weights.get(st) != float(weight):
            self._weights[st] = float(weight)
            self._jit_cache.clear()  # their traces hold the weights

    def get_weight(self, st: ScoreType) -> float:
        """Return the current weight for ``st`` (``0.0`` if unset)."""
        return float(self._weights.get(st, 0.0))

    def _retrieve_term_for_score_type(self, st: ScoreType) -> None:
        """Lazily import and register the term that produces ``st``."""
        if st not in _TERM_FOR_TYPE:
            raise KeyError(
                f"No term registered in jtmol.score.score_function for {st!r}. "
                f"Update _TERMS if you added a new EnergyTerm."
            )
        term_cls = _resolve(_TERM_FOR_TYPE[st])
        # A term keeps tables of its database, for every later call.
        with jax.core.eval_context():
            term = term_cls(self._param_db)
        term.set_options(self._options)
        # All terms must expose ``score_types_provided`` per the EnergyTerm
        # base class contract. If a new term doesn't, fix the term - don't
        # widen the dispatcher.
        provided = list(term.score_types_provided())
        assert st in provided, (
            f"Term {term_cls.__name__} does not provide {st!r}; it provides {list(provided)}."
        )
        term_index = len(self._terms)
        self._terms.append(term)
        for tst in provided:
            # Register sibling score types too so future set_weight calls on
            # them don't spuriously re-import and re-instantiate the term.
            if tst not in self._term_for_st:
                self._term_for_st[tst] = term_index

    # ------------------------------------------------------------------ #
    # Introspection.                                                     #
    # ------------------------------------------------------------------ #

    @property
    def param_db(self) -> Any:
        return self._param_db

    @property
    def terms(self) -> list[EnergyTerm]:
        """Read-only view of the registered terms, in insertion order."""
        return list(self._terms)

    @property
    def options(self) -> dict[str, Any]:
        """Shallow copy of the options set with :meth:`set_options`."""
        return dict(self._options)

    @property
    def weights(self) -> dict[ScoreType, float]:
        """Shallow copy of the weights dict."""
        return dict(self._weights)

    def active_score_types(self) -> list[ScoreType]:
        """Score types with a non-zero weight, in ScoreType enum order."""
        return [
            st
            for st in ScoreType
            if st is not ScoreType.n_score_types and self._weights.get(st, 0.0) != 0.0
        ]

    # ------------------------------------------------------------------ #
    # Setup and evaluation.                                              #
    # ------------------------------------------------------------------ #

    def setup_for_pose_stack(self, pose_stack: Any) -> ScoreFunctionState:
        """Run each term's :meth:`EnergyTerm.setup_for_pose_stack`.

        Returns a :class:`ScoreFunctionState` that must be threaded
        into later calls of :meth:`__call__` / :meth:`score_by_term`.
        Pass ``state=None`` to have the caller auto-run setup each call
        (fine in eager mode, wasteful under jit).
        """
        pbt = getattr(pose_stack, "packed_block_types", None)
        # The setup reads nothing that is traced, and the terms keep part of
        # it for later calls.
        with jax.core.eval_context():
            term_states = [t.setup_for_pose_stack(pose_stack, pbt) for t in self._terms]
        return ScoreFunctionState(term_states=term_states)

    def __call__(
        self,
        pose_stack: Any,
        state: Optional[ScoreFunctionState] = None,
        coords_override: Optional[jax.Array] = None,
        check_finite: bool = False,
    ) -> jax.Array:
        """Return the total weighted energy as ``float32[n_poses]``.

        If ``state`` is ``None``, :meth:`setup_for_pose_stack` runs first.
        This is convenient for one-shot scoring, but prefer the
        explicit-state form inside a jit to avoid redoing the setup on
        every trace.

        ``check_finite`` (eager-only debug guard, default off so the hot path
        pays nothing): if set, RAISE when the total is non-finite. A NaN in the
        input coords or a broken/unbuilt atom poisons a whole term's score and
        gradient to NaN; this fails loudly at the source rather than letting a
        NaN propagate silently downstream. It deliberately does NOT mask the NaN
        to 0 -- a silent floor would hide the broken pose and let a minimizer
        wander off it. Do not pass this under ``jit`` (the boolean check syncs).
        """
        per_term = self.score_by_term(pose_stack, state=state, coords_override=coords_override)
        if not per_term:
            # No active terms - return zero-per-pose.
            coords = coords_override if coords_override is not None else pose_stack.coords
            n_poses = coords.shape[0]
            return jnp.zeros((n_poses,), dtype=jnp.float32)

        total = None
        for value in per_term.values():
            total = value if total is None else total + value
        if check_finite and not bool(jnp.all(jnp.isfinite(total))):
            raise ValueError(
                "non-finite score (NaN/Inf): a NaN/Inf coord or a broken/unbuilt "
                "atom is poisoning a term. Fix the input structure -- do not mask "
                "the NaN (that hides the broken pose). check_finite is eager-only."
            )
        return total

    def score_by_term(
        self,
        pose_stack: Any,
        state: Optional[ScoreFunctionState] = None,
        coords_override: Optional[jax.Array] = None,
    ) -> dict[ScoreType, jax.Array]:
        """Return ``{ScoreType: weighted_energy[n_poses]}``.

        Only score types with a non-zero weight are included. Zero-weighted
        score types covered by a registered term are still evaluated by
        that term internally - they just aren't returned here, because
        multiplying by zero would waste memory without affecting the sum.
        """
        if state is None:
            state = self.setup_for_pose_stack(pose_stack)

        result: dict[ScoreType, jax.Array] = {}
        for term, term_state in zip(self._terms, state.term_states):
            unweighted = term(pose_stack, term_state, coords_override=coords_override)
            for st, energy in unweighted.items():
                w = self._weights.get(st, 0.0)
                if w == 0.0:
                    # Skip zero-weighted channels. They remain unreported so
                    # downstream code that iterates over score_by_term sees
                    # only the active terms. The total energy is unchanged.
                    continue
                result[st] = w * energy
        return result

    # ------------------------------------------------------------------ #
    # Pre-jitted convenience wrappers.                                   #
    #                                                                    #
    # For repeated calls with the same pose-stack shape (L-BFGS inner    #
    # loop, Monte Carlo sampling, ML training) callers want a            #
    # pre-compiled ``coords -> energy`` (or gradient) callable so every  #
    # iteration amortises over a single trace. These helpers use         #
    # ``jax.jit`` + ``functools.partial`` to close over the pose stack   #
    # and term state as pytrees, then cache the result on ``self`` keyed #
    # by ``id(pose_stack)`` so calling ``jitted`` twice with the same    #
    # pose stack is free.                                                #
    # ------------------------------------------------------------------ #

    def _jitted(self, kind: str, pose_stack: Any, state: Any, fn: Callable) -> Callable:
        """``jax.jit`` of ``fn(pose_stack, state, coords)`` with the first two
        arguments bound, cached under ``kind`` for ``pose_stack`` and the
        current precision. ``state`` defaults to the setup of ``pose_stack``,
        which then runs once up-front and never enters the traced graph."""
        entry = self._jit_cache.setdefault((id(pose_stack), jax.config.jax_enable_x64), {})
        if kind not in entry:
            if state is None:
                state = self.setup_for_pose_stack(pose_stack)
            entry[kind] = jax.jit(functools.partial(fn, pose_stack, state))
        return entry[kind]

    def jitted(
        self,
        pose_stack: Any,
        state: Optional[ScoreFunctionState] = None,
    ) -> Callable[[jax.Array], jax.Array]:
        """Return a ``jax.jit``-compiled ``coords -> energy[n_poses]``.

        The returned callable takes a coords array with the same shape as
        ``pose_stack.coords`` and returns per-pose weighted energies.
        ``pose_stack`` and the precomputed ``state`` are captured into
        the traced graph, so the first call compiles and subsequent calls
        reuse the cached trace.

        If ``state`` is ``None``, :meth:`setup_for_pose_stack` runs
        once up-front so the setup never enters the traced graph.

        Results are cached on ``self`` keyed by ``id(pose_stack)``:
        calling ``jitted`` again with the same pose stack returns the
        already-compiled closure without retracing.
        """

        def _score(ps: Any, st: ScoreFunctionState, coords: jax.Array) -> jax.Array:
            return self(ps, state=st, coords_override=coords)

        return self._jitted("value", pose_stack, state, _score)

    def jitted_grad(
        self,
        pose_stack: Any,
        state: Optional[ScoreFunctionState] = None,
    ) -> Callable[[jax.Array], jax.Array]:
        """Return a ``jax.jit``-compiled gradient ``coords -> d(sum_E)/d(coords)``.

        The gradient has the same shape as ``pose_stack.coords`` (i.e.
        ``[n_poses, max_n_atoms_per_pose, 3]``). The derivative is of the
        *sum* of per-pose energies - for single-pose stacks this is the
        usual scalar gradient; for multi-pose stacks each pose
        contributes additively (which is what every minimizer, sampler,
        and ML loss in upstream actually wants).
        """

        def _sum_energy(ps: Any, st: ScoreFunctionState, coords: jax.Array) -> jax.Array:
            return jnp.sum(self(ps, state=st, coords_override=coords))

        return self._jitted("grad", pose_stack, state, jax.grad(_sum_energy, argnums=2))

    def jitted_value_and_grad(
        self,
        pose_stack: Any,
        state: Optional[ScoreFunctionState] = None,
    ) -> Callable[[jax.Array], tuple[jax.Array, jax.Array]]:
        """Return a ``jax.jit``-compiled fused ``(energy, gradient)``.

        Returns a closure ``vg(coords) -> (energy[n_poses], grad_coords)``
        where ``grad_coords`` has the same shape as ``coords``. Backed by
        ``jax.value_and_grad`` on the summed energy, so it's the right
        shape for L-BFGS / Adam / any gradient-based driver. The *value*
        is returned per-pose (not summed) because downstream code often
        wants both total and per-pose energies without a second trace.
        """

        def _energy_and_sum(
            ps: Any, st: ScoreFunctionState, coords: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            per_pose = self(ps, state=st, coords_override=coords)
            return jnp.sum(per_pose), per_pose

        # ``has_aux=True`` returns the per-pose energies alongside
        # the scalar-for-grad so the gradient is taken against the sum
        # while the caller still gets the full ``[n_poses]`` vector.
        vg = jax.value_and_grad(_energy_and_sum, argnums=2, has_aux=True)

        def _apply(
            ps: Any, st: ScoreFunctionState, coords: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            (_, per_pose), grad = vg(ps, st, coords)
            return per_pose, grad

        return self._jitted("value_and_grad", pose_stack, state, _apply)

    # ------------------------------------------------------------------ #
    # Rendered scoring modules (upstream's API).                         #
    # ------------------------------------------------------------------ #

    def all_score_types(self) -> list[ScoreType]:
        """Score types of the registered terms, in the order of the rendered
        modules' term axis.

        Terms are ordered by their first score type and each contributes all
        of its score types, weighted or not, as upstream's
        ``get_sorted_terms`` does.
        """
        owner = {st: term for term in self._terms for st in term.score_types_provided()}
        ordered: list[ScoreType] = []
        for st in ScoreType:
            if st in owner and st not in ordered:
                ordered.extend(owner[st].score_types_provided())
        return ordered

    def render_whole_pose_scoring_module(self, pose_stack: Any):
        """Return ``scorer(coords, sum_terms=True, apply_weights=True)``.

        The default call gives the weighted energy ``[n_poses]``;
        ``sum_terms=False`` gives ``[n_score_types, n_poses]`` in the order of
        :meth:`all_score_types`. See
        :class:`~jtmol.score.scoring_module.WholePoseScoringModule`.
        """
        from jtmol.score.scoring_module import WholePoseScoringModule

        return WholePoseScoringModule(self, pose_stack)

    def render_block_pair_scoring_module(
        self, pose_stack: Any, *, interaction_only: bool = False, skin: float = 1.0
    ):
        """Return a scorer that keeps the energy of every pair of blocks.

        The default call gives weighted energies ``[n_poses, n_blocks,
        n_blocks]``; ``sum_terms=False`` gives ``[n_score_types, n_poses,
        n_blocks, n_blocks]``. With ``interaction_only=True`` the terms that
        only fill the diagonal are left out, so the diagonal is incomplete.

        The pair terms run on neighbour lists built from ``pose_stack.coords``
        with a margin of ``skin`` Å; see
        :class:`~jtmol.score.scoring_module.BlockPairScoringModule` for how far
        coordinates may move before a new module is needed.
        """
        from jtmol.score.scoring_module import BlockPairScoringModule

        return BlockPairScoringModule(
            self, pose_stack, interaction_only=interaction_only, skin=skin
        )


__all__ = ["ScoreFunction", "ScoreFunctionState"]
