"""Minimization on the neighbour-list score function.

The dense score function evaluates every atom pair, which is what makes a
minimization slow. :class:`NeighbourListScorer` evaluates the same energy
through :func:`jtmol.fast_scorer` and keeps the list valid at every point it
is asked about, so a minimizer can use it wherever it would use the dense
energy.

Why the result is never stale
-----------------------------
The list holds every pair within ``cutoff + skin`` of its reference
coordinates. While no atom is further than ``skin / 2`` from its reference
position, every pair within ``cutoff`` is on the list and the list energy
equals the dense energy (see :mod:`jtmol.nonbonded.verlet`). The compiled
function that returns the energy also returns that displacement test, computed
from the same coordinates and the same list. An energy whose test failed is
never used: the list is built again at the very point being evaluated and the
point is evaluated again. A line search may therefore try any point, however
far from the last one.

A list can be the union of the lists at several reference conformations. It
then holds wherever every atom is within ``skin / 2`` of its position in one
and the same reference.

Two callers rely on this. :meth:`NeighbourListScorer.value_and_grad` does the
rebuild itself, for an optimizer that runs on the host.
:meth:`NeighbourListScorer.score` is the energy as a pure function with the
test as a third result, for the compiled loop of
:mod:`jtmol.optimization.lbfgs_compiled`, which stops on a failed test and has
:meth:`NeighbourListScorer.refresh` build the list before it goes on.

Off the CPU the loop builds the lists itself
(:meth:`NeighbourListScorer.sources`), at the point it is about to evaluate,
so a minimization is one compiled call.

Stacks
------
The poses of a stack that share one topology are scored on one list, the
union of their lists. A stack of different structures has one list per pose,
all padded to the same sizes, and the compiled energy is mapped over the
poses. Only :meth:`NeighbourListScorer.score` serves such a stack.

The first trial steps of a minimization throw the conformations of a stack
far apart, each in its own way, and their joint list is then several times
longer than the list of any one of them. A loop that builds its own lists
evaluates such a point on one list per conformation, at the lengths of the
joint list.

In a large stack most later trials of a line search are wanted by one or two
poses. On a joint list the energy of a few conformations is a call of its
own that costs a fraction of the whole stack, and the loop is given it
(:meth:`NeighbourListScorer.sources`).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.nonbonded import device_setup
from jtmol.nonbonded.full_score import fast_scorer, known_scorer
from jtmol.types import as_jnp


def default_skin(built_by_loop: bool = False) -> float:
    """Skin in Å for the backend in use, for lists that the compiled loop
    builds itself or that the host builds for it.

    A longer list costs time at every evaluation and a shorter one is built
    more often. On a CPU an evaluation takes time in proportion to the pairs
    on the list, and 1 Å balances the two. On an accelerator a list built by
    the host costs a return from the loop, far more than the evaluations it
    serves, so it is made to last. A list the loop builds costs about as much
    as one evaluation, and a short one pays.
    """
    if jax.default_backend() == "cpu":
        return 1.0
    return 1.5 if built_by_loop else 4.0


# Padded list lengths in use off the CPU, by (padded atoms, skin, poses on one
# list, whether the list covers a far line search). A list for a far line
# search is several times longer than the others and serves a few evaluations,
# so it has a record of its own.
# A list is never padded to less than a list of its kind before it, so a list
# that got shorter runs the code that is already compiled, and the device
# builds it at lengths it knows. Off the CPU the record is shared by every
# scorer of one size, because compiling for an accelerator takes far longer
# than its padding entries cost. On a CPU the padding entries cost in
# proportion to their number, and each scorer keeps a record of its own.
_SIZES: dict = {}

# Room that the lists of a loop which builds its own are given over what the
# lists at the start need. During a minimization the width of a gather table
# outgrows the start by up to a quarter, or by a few entries where it is
# narrow, and a count by a few percent, and each new length is a program
# compiled again. The two long lists a list is made from get no room: their
# length is what a build costs.
_NO_ROOM = ("half", "lk_a")


def _with_room(name: str, need: int) -> int:
    """The length to provide for the list ``name`` that needs ``need`` at the start."""
    if name in _NO_ROOM:
        return need
    if name.endswith("_run"):
        return math.ceil(1.25 * need) + 1
    return math.ceil(1.25 * need) + 8 if name.endswith("_width") else math.ceil(1.05 * need)


# Reference conformations a list can be the union of. Six cover a first trial
# step 500 times the range of a list.
_N_REFS = 6

# A trial that at most one pose in this many wants is evaluated for those
# poses alone. The energy of that many poses costs about a fifth of the whole
# stack's, and a smaller share would serve hardly more trials. It is a second
# energy to compile, which a stack of fewer than twice this many poses does
# not earn back.
_FEW = 16


def _one_topology(pose_stack: Any) -> bool:
    """True if every pose of the stack is a conformation of the first."""
    return pose_stack.constraint_set is None and all(
        (np.asarray(x) == np.asarray(x)[:1]).all()
        for x in (
            pose_stack.block_type_ind,
            pose_stack.block_coord_offset,
            pose_stack.inter_residue_connections,
            pose_stack.inter_block_bondsep,
        )
    )


# What the compiled energy is mapped over, as the axes of ``(args, refs,
# limit)`` in :meth:`NeighbourListScorer.lists`: the poses of a stack of
# different structures, or the lists of the conformations of one topology.
_POSES = (0, 1, 0)
_LISTS = ((None, None, 0, None), 1, None)


def _range(lists, coords):
    """``(finite [K], stale)`` of padded ``coords`` on one list: the poses
    with no non-finite coordinate, and whether one of them has left the range
    of the list."""
    args, refs, limit2 = lists
    real = args[2]["real"]
    # refs is [R, K, N, 3]: a pose is in range of any one of its R references
    moved2 = jnp.sum((coords - refs) ** 2, axis=-1)
    in_range = jnp.any(jnp.all(jnp.where(real, moved2, 0.0) < limit2, axis=-1), axis=0)
    finite = jnp.all(jnp.isfinite(coords) | ~real[:, None], axis=(-2, -1))
    return finite, jnp.any(finite & ~in_range)


def _out_of_range(mapped=None) -> Callable:
    """``f(lists, coords) -> stale``, the third result of :func:`_score`
    without the energy."""
    if mapped is None:
        return lambda lists, coords: _range(lists, coords)[1]

    def many(lists, coords):
        args, refs, limit2 = lists
        stale = jax.vmap(lambda *one: _range(*one)[1], in_axes=(mapped, 0))(
            (args, refs[:, :, None], limit2), coords[:, None]
        )
        return jnp.any(stale)

    return many


def _score(energy_fn: Callable, mapped=None) -> Callable:
    """``f(lists, coords) -> (energy [K], gradient [K, N, 3], stale)``.

    ``lists`` is :meth:`NeighbourListScorer.lists` and ``coords`` the padded
    coordinates. ``stale`` is True when a pose has left the range of its
    list, and its energy is then not the dense one. ``mapped`` is ``_POSES``
    or ``_LISTS`` for lists with one entry per pose.
    """

    def one(lists, coords):
        args = lists[0]

        def summed(c):
            energy = energy_fn(*args, c)
            return jnp.sum(energy), energy

        (_, energy), grad = jax.value_and_grad(summed, has_aux=True)(coords)
        finite, stale = _range(lists, coords)
        # No list exists for a pose with a non-finite coordinate, and its
        # dense energy is not finite either.
        energy = jnp.where(finite, energy, jnp.nan)
        grad = jnp.where(finite[:, None, None], grad, jnp.nan)
        return energy, grad, stale

    if mapped is None:
        return one

    def many(lists, coords):
        args, refs, limit2 = lists
        energy, grad, stale = jax.vmap(one, in_axes=(mapped, 0))(
            (args, refs[:, :, None], limit2), coords[:, None]
        )
        return energy[:, 0], grad[:, 0], jnp.any(stale)

    return many


def _score_some(energy_fn: Callable) -> Callable:
    """``f(lists, coords, rows) -> (energy [K], gradient [K, N, 3], stale)``
    on a joint list: :func:`_score` for the poses ``rows`` alone. The values
    of the other poses are not theirs."""
    one = _score(energy_fn)

    def some(lists, coords, rows):
        args, refs, limit2 = lists
        energy, grad, stale = one((args, refs[:, rows], limit2), coords[rows])
        # every pose reads a row that was evaluated, its own if it has one
        at = jnp.argmax(rows[None, :] == jnp.arange(coords.shape[0])[:, None], axis=1)
        return energy[at], grad[at], stale

    return some


def _lists_at(caps: tuple, with_tables: bool, each: bool) -> Callable:
    """``f(coords, at, base) -> (lists, fits, needs, far)``: the lists of
    :func:`_score` built at the padded coordinates ``coords`` ``[K, N, 3]``.

    ``caps`` holds the padded length of every list as sorted ``(name,
    length)`` pairs and ``base`` is :meth:`NeighbourListScorer.base`. With
    ``each`` every conformation gets a list of its own, for ``_LISTS``;
    without it they share one. ``fits`` says whether no list needs more than
    its length, and ``needs`` the lengths needed, in the order of ``caps``.
    ``far`` says whether an atom is beyond the range of a list from its place
    in ``at``, the coordinates of the iterate. A pose with a non-finite
    coordinate has no list at ``coords``, and its energy there is not finite
    whatever the list, so its list is built at ``at``.
    """
    sizes = dict(caps)
    limits = np.asarray([length for _, length in caps], dtype=np.int32)

    def build(coords, at, base):
        (pose, rest, weights), tables, topo, n_real, reach, limit2 = base
        real = topo["real"]
        finite = jnp.all(jnp.isfinite(coords) | ~real[:, None], axis=(-2, -1))
        refs = jnp.where(finite[:, None, None], coords, at)
        moved2 = jnp.sum((refs - at) ** 2, axis=-1)
        far = jnp.any(jnp.where(real, moved2, 0.0) >= limit2)
        one = lambda ref: device_setup.lists(tables, topo, ref, n_real, reach, sizes, with_tables)
        if each:
            arrays, needs = jax.vmap(one)(refs[:, None])
            needs = jnp.max(needs, axis=0)
        else:
            arrays, needs = one(refs)
        fits = jnp.all(needs <= limits)
        return ((pose, rest, arrays, weights), refs[None], limit2), fits, needs, far

    return build


class NeighbourListScorer:
    """Energy and gradient of a pose stack on neighbour lists that are never stale.

    Parameters
    ----------
    pose_stack
        It supplies the topology, the dtype and the coordinates of the first
        lists.
    sfxn
        Source of the weights and the parameter database. The scorer reads
        its weights at every call, so reweighting the score function changes
        the energy without compiling it again, as long as the set of weighted
        score types stays the same.
    skin
        Extra distance in Å kept on the list beyond the cutoff. A larger skin
        means fewer rebuilds and more pairs per call. Defaults to
        :func:`default_skin`.
    like
        A :class:`~jtmol.nonbonded.full_score.FastScorer` of one pose with
        the topology of ``pose_stack``. Its host setup is reused and the
        lists are built on the device.

    ``n_evals`` and ``n_rebuilds`` count the host calls and the lists built
    after the first. Set ``record`` to a list to collect ``(coords, energy)``
    of every evaluation an optimizer uses.
    """

    def __init__(
        self, pose_stack: Any, sfxn: Any, *, skin: Optional[float] = None, like: Any = None
    ):
        self.sfxn = sfxn
        n_poses = int(pose_stack.coords.shape[0])
        self.per_pose = n_poses > 1 and not _one_topology(pose_stack)
        off_cpu = jax.default_backend() != "cpu"
        chosen, skin = skin, default_skin(not self.per_pose) if skin is None else skin
        if self.per_pose:
            self.scorers = [
                fast_scorer(pose_stack[k], None, sfxn, skin=skin) for k in range(n_poses)
            ]
        else:
            base = pose_stack if n_poses == 1 else pose_stack[0]
            known = None
            if n_poses > 1 and off_cpu and like is None:
                known = known_scorer(base, pose_stack.coords, sfxn, skin)
            if known is None or known.device_topology() is None:
                # The host sets the pose up at its first conformation; the
                # list of all of them is then one compiled call.
                first = like or fast_scorer(base, pose_stack.coords[:1], sfxn, skin=skin)
                if chosen is None and off_cpu and like is None and first.device_topology() is None:
                    # the host builds the lists of this pose
                    skin = default_skin()
                    first = fast_scorer(base, pose_stack.coords[:1], sfxn, skin=skin)
                alone = n_poses == 1 and like is None
                known = first if alone else first.rebuild(pose_stack.coords)
            self.scorers = [known]
        size_key = (int(self.scorer.args[0].coords.shape[1]), skin, 1 if self.per_pose else n_poses)
        self._floors = [{}, {}]
        if off_cpu:
            self._floors = [_SIZES.setdefault(size_key + (far,), {}) for far in (False, True)]
        self._real = np.asarray(pose_stack.real_atoms)
        self._pad_xyz = self.scorer._pad_host
        self._set_refs(np.asarray(pose_stack.coords)[None])
        self._record_sizes()
        # A loop that builds its own lists does not read those of the scorer,
        # which get the lengths on record if something else does.
        self._fitted = False
        if not self.in_program():
            self.lists()  # raises if the poses cannot be stacked
        self._roomy = False  # whether the lengths on record have room, see caps
        self.n_evals = 0
        self.n_rebuilds = 0
        self.record: Optional[list] = None

    @property
    def scorer(self):
        return self.scorers[0]

    def _record_sizes(self, far: bool = False) -> dict:
        """The lengths on record for lists that do or do not cover a far line
        search, raised to those of the lists of all poses."""
        floor = self._floors[far]
        for scorer in self.scorers:
            floor.update({k: max(v, floor.get(k, 0)) for k, v in scorer.sizes.items()})
        return floor

    def _fit(self, far: bool = False) -> None:
        """Give the lists of all poses the same padded lengths, those on
        record."""
        floor, self._fitted = self._record_sizes(far), True
        self.scorers = [
            s
            if all(floor[k] == v for k, v in s.sizes.items())
            else s.rebuild(np.asarray(s.list_range[0])[:, : s.n_atoms], floor)
            for s in self.scorers
        ]

    # ----------------------------------------------------------------- host
    def value_and_grad(self, coords) -> tuple[jax.Array, jax.Array]:
        """Energy ``[K]`` and its gradient ``[K, N, 3]`` at ``coords`` ``[K, N, 3]``."""
        if self.per_pose:
            raise NotImplementedError("a stack of different structures is scored through score")
        if not self._fitted:
            self._fit()
        self.scorer.set_weights(self.sfxn)
        energy, grad, valid = self.scorer.value_grad_valid(coords)
        self.n_evals += 1
        if not valid:
            at = np.asarray(coords)
            if not np.isfinite(at[self._real]).all():
                # no list exists for such a point; the dense energy is not finite either
                return jnp.full_like(energy, jnp.nan), jnp.full_like(grad, jnp.nan)
            self.scorers = [self.scorer.rebuild(at, self._floors[False])]
            self._fit()
            self._set_refs(at[None])
            self.n_rebuilds += 1
            energy, grad, valid = self.scorer.value_grad_valid(coords)
            if not valid:
                raise RuntimeError("a neighbour list is invalid at its own reference point")
        if self.record is not None:
            self.record.append((np.asarray(coords), float(energy[0])))
        return energy, grad

    # ------------------------------------------------------------- compiled
    def pad(self, coords) -> np.ndarray:
        """``coords`` ``[K, N, 3]`` followed by the scorer's padding atoms,
        on the host."""
        coords = np.asarray(coords, dtype=self._pad_xyz.dtype)
        tail = np.broadcast_to(self._pad_xyz, (coords.shape[0],) + self._pad_xyz.shape)
        return np.concatenate([coords, tail], axis=1)

    def _set_refs(self, refs, poses=slice(None)) -> None:
        """Take ``refs`` ``[R, K, N, 3]`` as the conformations the lists of
        ``poses`` were built at, repeating the first up to ``_N_REFS`` so
        that the shape is always the same."""
        refs = np.concatenate([refs, np.repeat(refs[:1], _N_REFS - len(refs), axis=0)])
        if isinstance(poses, slice):
            self._host_refs = refs
        else:
            self._host_refs[:, poses] = refs[:, poses]
        self._device_refs = None

    @property
    def _refs(self) -> jax.Array:
        """The padded conformations ``[R, K, N, 3]`` of :meth:`_set_refs`."""
        if self._device_refs is None:
            refs = self._host_refs
            padded = np.asarray(self.scorer._padded(refs.reshape((-1,) + refs.shape[2:])))
            # a copy: the host's array is written to in place later
            self._device_refs = as_jnp(padded.reshape(refs.shape[:2] + padded.shape[1:]))
        return self._device_refs

    def lists(self):
        """The arrays :meth:`score` reads: topology, lists, weights and the
        range the lists hold in. Their shapes follow from the size bucket of
        the pose, so the code compiled for one structure serves the others
        in its bucket."""
        if not self._fitted:
            self._fit()
        for scorer in self.scorers:
            scorer.set_weights(self.sfxn)
        if not self.per_pose:
            return self.scorer.prepared(), self._refs, self.scorer.list_range[1]
        # Every pose's arrays are stacked again after each rebuild.
        on_host = jax.default_backend() == "cpu"
        stack = lambda *xs: jax.device_put(np.stack(xs)) if on_host else jnp.stack(xs)
        try:
            args = jax.tree.map(stack, *(s.prepared() for s in self.scorers))
        except ValueError as error:
            raise NotImplementedError(
                "the poses' arrays differ in more than list length"
            ) from error
        return args, self._refs, stack(*(s.list_range[1] for s in self.scorers))

    @property
    def score(self) -> Callable:
        """``score(lists, coords) -> (energy [K], gradient [K, N, 3], stale)``,
        a pure function for a caller that compiles it into a loop. ``stale``
        is True when a pose has left the range of its list; the energy is
        then not the dense one and :meth:`refresh` is due."""
        return _score(self.scorer.energy_fn, _POSES if self.per_pose else None)

    @property
    def out_of_range(self) -> Callable:
        """``out_of_range(lists, coords) -> stale``: the test :meth:`score`
        makes, as a pure function that does not evaluate the energy."""
        return _out_of_range(_POSES if self.per_pose else None)

    def derived(self, key, build: Callable):
        """``build(score)``, made once per ``key`` and compiled energy."""
        return self.scorer.derived((key, self.per_pose), lambda _: build(self.score))

    # ----------------------------------------------- lists built by the loop
    def in_program(self) -> bool:
        """Whether a compiled loop builds the lists of this stack itself:
        off the CPU, for conformations of one topology whose lists the device
        builder serves."""
        return (
            jax.default_backend() != "cpu"
            and not self.per_pose
            and self.scorer.device_topology() is not None
        )

    def caps(self) -> tuple:
        """The padded length of every list a loop builds, as sorted ``(name,
        length)`` pairs: the lengths on record for this size of stack, which
        hold the lists at the start with room to grow."""
        floor = self._floors[False]
        tables, topo, reach = self.scorer.device_topology()
        with_tables = "idx" in self.scorer.args[2]["lj"]
        known = self.scorer.needs
        # a list that was cut short can hide what its tables need
        for _ in range(0 if self._roomy else 3):
            caps = tuple(sorted(floor.items()))
            if known is not None and known.keys() == floor.keys():
                needs = [known[name] for name, _ in caps]
            else:
                _, needs = device_setup.lists_program(caps, with_tables)(
                    tables, topo, self._refs[0], np.int32(self.scorer.n_atoms), reach
                )
                needs = np.asarray(needs).tolist()
            self.grow(_with_room(name, need) for (name, _), need in zip(caps, needs))
            if all(need <= length for (_, length), need in zip(caps, needs)):
                break
        self._roomy = True
        return tuple(sorted(floor.items()))

    def grow(self, needs) -> None:
        """Raise the lengths on record so that lists needing ``needs``, in
        the order of :meth:`caps`, fit."""
        floor = self._floors[False]
        cap = self.scorer.list_cap(floor)
        floor.update({name: cap(name, int(need)) for name, need in zip(sorted(floor), needs)})

    def base(self) -> tuple:
        """The arrays the functions of :meth:`sources` read besides the
        coordinates: the topology, the weights and the range of a list."""
        tables, topo, reach = self.scorer.device_topology()
        self.scorer.set_weights(self.sfxn)
        pose, rest, _, weights = self.scorer.args
        n_real = np.int32(self.scorer.n_atoms)
        return (pose, rest, weights), tables, topo, n_real, reach, self.scorer.list_range[1]

    @property
    def few(self) -> int:
        """Poses up to which a trial is evaluated for the poses that want it
        alone; 0 for a stack too small for that to pay."""
        few = self._real.shape[0] // _FEW
        return few if few > 1 else 0

    def sources(self, caps: tuple) -> list:
        """``(score, out_of_range, lists_at, score_some)`` for each kind of
        list a loop that builds its own lists runs on, at the lengths ``caps``.

        ``lists_at(coords, at, base)`` returns ``(lists, fits, needs, far)``:
        the lists built at the padded coordinates ``coords``, whether they
        fit their lengths, the lengths they need, and whether ``coords`` is
        beyond the range of a list from the iterate ``at``. ``score`` and
        ``out_of_range`` take those lists as :meth:`score` and
        :meth:`out_of_range` take :meth:`lists`. ``score_some(lists, coords,
        rows)`` is ``score`` for the poses ``rows`` alone, or None for a kind
        of list that has no such call.

        The first kind is the joint list of all conformations. A stack has a
        second kind, one list per conformation, for a point where the joint
        list does not fit and which is far from the iterate.
        """
        energy_fn = self.scorer.energy_fn
        with_tables = "idx" in self.scorer.args[2]["lj"]
        kinds = (None,) if self._real.shape[0] == 1 else (None, _LISTS)
        return [
            (
                _score(energy_fn, kind),
                _out_of_range(kind),
                _lists_at(caps, with_tables, bool(kind)),
                None if kind else _score_some(energy_fn),
            )
            for kind in kinds
        ]

    def refresh(self, coords_at: Callable) -> None:
        """Build the lists for a line search that went out of range.

        ``coords_at(scale)`` gives the padded coordinates ``[K, N_padded, 3]``
        at ``scale`` ``[K]`` times the pending step of each pose: 1 is the
        point whose evaluation was stale, 0 the current iterate.

        The new list is built at the pending point. When that point is far
        from the iterate, as the first steps of a minimization are, the
        search is likely to come back towards the iterate by a factor of four
        per trial. The list then also covers those trial points and the
        iterate, so that the whole search runs on it. Which points are
        included only decides how soon the next list is due: every
        evaluation is still tested against the references of the list it
        ran on.
        """
        n_atoms, n_poses = self.scorer.n_atoms, self._real.shape[0]
        real = self._real[..., None]
        at = lambda scale: np.asarray(coords_at(np.full(n_poses, scale)))[:, :n_atoms]
        finite = lambda c: np.isfinite(np.where(real, c, 0.0)).all(axis=(1, 2))
        pending, iterate = at(1.0), at(0.0)
        # a pose with a non-finite coordinate has no list there, and its
        # energy there is NaN whatever the list
        pending = np.where(finite(pending)[:, None, None], pending, iterate)
        reach = np.sqrt(np.where(real[..., 0], ((pending - iterate) ** 2).sum(-1), 0.0).max(axis=1))
        limit = float(np.sqrt(self.scorer.list_range[1]))
        # trial points beyond the range of a list at the iterate, per pose
        far = np.where(
            reach > limit, np.floor(np.log(np.maximum(reach, limit) / limit) / np.log(4.0)), -1
        )
        far = np.minimum(far, _N_REFS - 2).astype(int)
        refs = [pending]
        for j in range(1, int(far.max()) + 2):
            scale = np.where(j <= far, 0.25**j, np.where(far >= 0, 0.0, 1.0))
            refs.append(
                np.where(
                    (scale == 1.0)[:, None, None],
                    pending,
                    np.asarray(coords_at(scale))[:, :n_atoms],
                )
            )
        refs = np.stack(refs)
        # The number of conformations a list is built from is one of two, so
        # that the compiled builder serves every refresh: the pending point
        # of each pose, or _N_REFS points of each with some of them repeated.
        every = np.concatenate([refs, np.repeat(refs[:1], _N_REFS - len(refs), axis=0)])
        if not self.per_pose:
            is_far = bool(far.max() >= 0)
            built_at = every.reshape((-1,) + every.shape[2:]) if is_far else refs[0]
            self.scorers = [self.scorer.rebuild(built_at, self._floors[is_far])]
            self._fit(is_far)
            self._set_refs(refs)
            self.n_rebuilds += 1
            return
        # A pose keeps its list while it is within half the range of one of
        # its references. Rebuilding the others with the pose that stopped
        # the loop saves each of them a stop of its own soon after.
        moved2 = np.where(real[..., 0], ((pending - self._host_refs) ** 2).sum(-1), 0.0)
        due = np.nonzero(~(moved2 < 0.25 * limit**2).all(axis=-1).any(axis=0))[0]
        for k in due:
            built_at = every[:, k] if far[k] >= 0 else refs[:1, k]
            self.scorers[k] = self.scorers[k].rebuild(built_at, self._floors[False])
        # equal padded lengths keep the arrays of the poses stackable
        self._fit()
        self._set_refs(refs, due)
        self.n_rebuilds += len(due)


def pose_scorers(pose_stack: Any, sfxn: Any) -> list:
    """One :class:`NeighbourListScorer` per pose of the stack, each with lists
    of its own. Conformations of one topology share the host setup of the
    first, and the lists of the others are built on the device."""
    poses = [pose_stack[k] for k in range(int(pose_stack.coords.shape[0]))]
    first = NeighbourListScorer(poses[0], sfxn)
    like = first.scorer if _one_topology(pose_stack) else None
    return [first] + [NeighbourListScorer(pose, sfxn, like=like) for pose in poses[1:]]


def through(scorer: NeighbourListScorer, to_coords):
    """Energy and gradient in parameters ``x`` with ``coords = to_coords(x, *args)``.

    The list is validated on Cartesian coordinates, so the objective is split
    there: ``to_coords``, then :meth:`NeighbourListScorer.value_and_grad`,
    then the coordinate gradient pulled back to ``x``. Returns
    ``f(x, *args) -> (energy[K], dE/dx)``.
    """
    coords_of = jax.jit(to_coords)
    pull_back = jax.jit(
        lambda grad, x, *args: jax.vjp(lambda x_: to_coords(x_, *args), x)[1](grad)[0]
    )

    def value_and_grad(x, *args):
        energy, grad = scorer.value_and_grad(coords_of(x, *args))
        return energy, pull_back(grad, x, *args)

    return value_and_grad


__all__ = ["NeighbourListScorer", "pose_scorers", "through"]
