"""Cartesian and kinematic minimization of a pose stack.

Port of ``tmol/optimization/_minimizers.py`` and ``_sfxn_modules.py``.

:func:`run_cart_min` minimizes atom coordinates and :func:`run_kin_min`
minimizes kinematic degrees of freedom (torsions and jumps) along a fold
forest. Both drive an optimizer, by default
:class:`~jtmol.optimization.lbfgs_armijo.LBFGS_Armijo`, that treats every pose
of the stack as its own problem.

:class:`CartesianMinimizer` and :class:`KinematicMinimizer` are the reusable
forms. They keep the score function's per-topology setup and its compiled
energy and gradient between calls, and reuse them when the next pose stack
has the same topology, which is what makes a relax schedule affordable.

With ``fast=True``, the default, a pose stack is minimized on the
neighbour-list energy of :mod:`jtmol.optimization.fast_min`, which equals the
dense one at every point the optimizer evaluates and costs O(N) per call. A
score function with ``soft_core_rep`` or ``soft_rep`` uses the dense energy.

On the neighbour list the default optimizer runs as one compiled program
(:mod:`jtmol.optimization.lbfgs_compiled`): the energy, its gradient and the
whole L-BFGS iteration, with no host round trip per evaluation. The program
takes the topology, the lists, the score weights, the optimizer's tolerances
and what is free to move as arguments, so one compilation serves every
structure in a size bucket, every reweighting and every move map. It returns
to the host only to have a neighbour list built again.

On a CPU each pose of a stack runs in a compiled loop of its own, on a list
of its own, and the loops run side by side on threads. A pose then ends
where it ends when it is minimized alone.

Any other optimizer class is constructed as
``optimizer_cls(**optimizer_kwargs)``, plus ``segment_ids`` when it sets
``supports_segments``, and is run through ``optimizer.minimize(closure, x0)``
where ``closure(x)`` returns the energies and their gradient.
"""

from __future__ import annotations

import copy
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from jtmol import cache
from jtmol.optimization import lbfgs_compiled
from jtmol.optimization.lbfgs_armijo import LBFGS_Armijo


def _assert_dense_for_minimization(score_function: Any) -> None:
    """Refuse to minimize with a neighbor-list score function.

    The neighbor list is built once from the starting coordinates and never
    rebuilt as the minimizer moves atoms, so a pair that crosses the cutoff
    is never added or removed. The energy is then not the gradient's
    potential near the cutoff, which breaks the line search.
    """
    if any(getattr(t, "use_neighbor_list", False) for t in getattr(score_function, "terms", ())):
        raise ValueError(
            "run_*_min requires a DENSE score function: use_neighbor_list is on "
            "for at least one term, but the neighbor list is frozen at setup and "
            "goes stale as the minimizer moves atoms (non-conservative field). "
            "Rebuild the score function with use_neighbor_list=False for minimization."
        )


def _same(a, b) -> bool:
    return a is b or np.array_equal(a, b)


# Compiled code runs outside the interpreter lock, so the loops of the poses
# of a stack run side by side, one per core this process may run on.
_POOL = ThreadPoolExecutor(
    max_workers=len(os.sched_getaffinity(0))
    if hasattr(os, "sched_getaffinity")
    else os.cpu_count() or 1
)


def _poses_alone() -> bool:
    """Whether each pose of a stack is minimized in a loop of its own.

    The poses are independent problems to the optimizer. On a CPU one loop
    per pose on a thread each uses the cores, which one loop over the stack
    does not. On an accelerator one loop over the stack is one program on
    the device.
    """
    return jax.default_backend() == "cpu"


def _compiled_once(run):
    """``run`` with each new set of argument shapes compiled by one thread,
    while the other threads that call it with those shapes wait."""
    seen, lock = set(), threading.Lock()

    def once(*args):
        key = tuple(np.shape(leaf) for leaf in jax.tree.leaves(args))
        if key not in seen:
            with lock:
                if key not in seen:
                    out = run(*args)
                    seen.add(key)
                    return out
        return run(*args)

    return once


def _objective(score, to_coords):
    """The objective of the compiled loop: ``to_coords``, the energy on the
    neighbour list, and its gradient pulled back to the free parameters.

    ``aux`` is ``(lists, transform)``: the arrays of
    :meth:`~jtmol.optimization.fast_min.NeighbourListScorer.lists` and those
    of ``to_coords``, with ``transform["free"]`` marking the parameters that
    are optimized. A ``score`` for some of the poses takes them as a third
    argument, and so does its objective.
    """

    def objective(x, aux, *rows):
        lists, transform = aux
        coords, pull_back = jax.vjp(lambda v: to_coords(v, transform), x)
        energy, grad, stale = score(lists, coords, *rows)
        return energy, pull_back(grad)[0] * transform["free"], stale

    return objective


def _stale_at(out_of_range, to_coords):
    """Whether the objective of :func:`_objective` is stale at ``x``, from the
    coordinates alone."""
    return lambda x, aux: out_of_range(aux[0], to_coords(x, aux[1]))


def _renew(lists_at, to_coords):
    """The ``aux`` of :func:`_objective` built at the pending point ``x``, for
    :func:`~jtmol.optimization.lbfgs_compiled.make_renewing`. ``base`` is
    ``(arrays of the list builder, transform)``."""

    def renew(x, x0, base):
        built, transform = base
        lists, fits, needs, far = lists_at(to_coords(x, transform), to_coords(x0, transform), built)
        return (lists, transform), fits, needs, far

    return renew


def _cartesian_coords(x, transform):
    """Padded coordinates ``[K, N, 3]`` from one row of parameters per pose."""
    return x.reshape(x.shape[0], -1, 3)


def _kinematic_coords(x, transform):
    """Padded coordinates from the degrees of freedom of every node, laid out
    one row per pose. Fixed degrees of freedom keep their starting value in
    full precision."""
    from jtmol.kinematics.operations import _forward_kin_dispatch

    start = transform["dofs"]
    dofs = x.reshape(-1)[transform["slot"]].reshape(start.shape).astype(start.dtype)
    hts = _forward_kin_dispatch(
        transform["forest"], jnp.where(transform["moves"], dofs, start), None,
        transform["gen_atoms"], transform["gen_valid"],
    )  # fmt: skip
    base = transform["coords"]
    # node 0 is the kinematic root; it has no pose-stack atom
    flat = base.reshape(-1, 3).at[transform["atom"]].set(hts[1:, 3, :3].astype(base.dtype))
    return flat.reshape(base.shape)


# the coordinates ``scale`` of the way to the pending evaluation of ``state``
_trial_coords_of = {
    f: jax.jit(
        lambda x, d, trial, scale, transform, f=f: f(
            x + d * (trial * scale.astype(x.dtype))[:, None], transform
        )
    )
    for f in (_cartesian_coords, _kinematic_coords)
}
# the coordinates of the first ``n`` atoms of every pose, the real ones
_real_coords_of = {
    f: jax.jit(lambda x, transform, n, f=f: f(x, transform)[:, :n], static_argnums=2)
    for f in _trial_coords_of
}


class _SfxnNetwork:
    """A score function bound to one pose-stack topology.

    Subclasses map a parameter vector to coordinates. The compiled energy and
    gradient take the pose's coordinates and the score weights as arguments,
    so a new conformation or a reweighted score function of the same topology
    reuses them. Only the set of score types with a nonzero weight is fixed
    at compile time.
    """

    def __init__(self, sfxn: Any, pose_stack: Any):
        self.sfxn = sfxn
        self._built_for = self._reads(sfxn)
        self.pose_stack = pose_stack
        self.fast = True
        self.list_scorer = None
        self.parts: list = []  # one network per pose, see minimize_poses
        self._one_list_per_pose = False
        self._state = None
        self._compiled: dict = {}

    @property
    def state(self):
        """The dense per-term setup, built when the dense energy is first used."""
        if self._state is None:
            self._state = self.sfxn.setup_for_pose_stack(self.pose_stack)
        return self._state

    @staticmethod
    def _reads(sfxn: Any) -> tuple:
        """What the setup and the compiled energy take from ``sfxn`` once: all
        but the values of its weights."""
        types = {st for st, w in sfxn.weights.items() if w != 0.0}
        options = repr(sorted(sfxn.options.items()))
        return tuple(sfxn.terms), types, options, jax.config.jax_enable_x64

    def _reusable_for(self, sfxn: Any, pose_stack: Any) -> bool:
        mine = self.pose_stack
        return (
            sfxn is self.sfxn
            and self._reads(sfxn) == self._built_for
            and pose_stack.packed_block_types is mine.packed_block_types
            and pose_stack.constraint_set is mine.constraint_set
            and pose_stack.coords.shape == mine.coords.shape
            and _same(pose_stack.block_type_ind, mine.block_type_ind)
            and _same(pose_stack.block_coord_offset, mine.block_coord_offset)
            and _same(pose_stack.inter_residue_connections, mine.inter_residue_connections)
            and _same(pose_stack.inter_block_bondsep, mine.inter_block_bondsep)
        )

    def _coords(self, x, *base):
        raise NotImplementedError

    def _dense(self, active):
        pose_stack, state, terms = self.pose_stack, self.state, self.sfxn.terms

        def total(x, weight, *base):
            coords = self._coords(x, *base)
            energy = jnp.zeros(coords.shape[0], dtype=coords.dtype)
            for term, term_state in zip(terms, state.term_states):
                unweighted = term(pose_stack, term_state, coords_override=coords)
                for st, value in unweighted.items():
                    if st in active:
                        energy = energy + weight[active.index(st)] * value
            return jnp.sum(energy), energy

        compiled = jax.jit(jax.value_and_grad(total, has_aux=True))

        def value_and_grad(x, *base):
            weights = self.sfxn.weights
            weight = np.array([weights[st] for st in active])
            (_, energy), grad = compiled(x, weight, *base)
            return energy, grad

        return value_and_grad

    def on_list(self) -> bool:
        """Whether this stack is minimized on the neighbour list. Builds the
        list scorer on first use."""
        from jtmol.nonbonded.full_score import supports
        from jtmol.optimization.fast_min import NeighbourListScorer

        if not self.fast or self._one_list_per_pose or supports(self.sfxn) is not None:
            return False
        if self.list_scorer is None:
            try:
                self.list_scorer = NeighbourListScorer(self.pose_stack, self.sfxn)
            except NotImplementedError:
                self._one_list_per_pose = True
        return self.list_scorer is not None

    def value_and_grad(self, x):
        """Per-pose energies at ``x`` and the gradient of their sum."""
        from jtmol.optimization.fast_min import through

        active = tuple(sorted(st for st, w in self.sfxn.weights.items() if w != 0.0))
        # the host scorer keeps one list, which a stack of different structures does not have
        on_list = self.on_list() and not self.list_scorer.per_pose
        key = (active, on_list)
        if key not in self._compiled:
            self._compiled[key] = (
                through(self.list_scorer, self._coords) if on_list else self._dense(active)
            )
        return self._compiled[key](jnp.asarray(x), *self._base)

    def minimize_on_list(self, optimizer: LBFGS_Armijo):
        """Minimize from the pose given to ``start`` in the compiled loop.

        Returns the minimized coordinates and leaves the counts, the final
        energies and the stop flags on ``optimizer``, as its own ``minimize``
        does.
        """
        scorer, to_coords = self.list_scorer, self._to_coords
        x0, transform = self._program()
        transform = jax.tree.map(jax.device_put, transform)
        optimizer._warn_tolerances(x0.dtype)
        fixed, verbose = optimizer.fixed_iterations, optimizer.verbose
        record = scorer.record

        def loop(score, out_of_range, score_some=None):
            some = None
            if score_some is not None and record is None and scorer.few:
                some = (scorer.few, _objective(score_some, to_coords))
            if record is not None:
                # every evaluation the optimizer uses, for a caller that checks them
                def observed(lists, coords, score=score):
                    energy, grad, stale = score(lists, coords)
                    jax.debug.callback(
                        lambda c, e, s: s or record.append((np.asarray(c), float(e[0]))),
                        coords[:, : scorer.scorer.n_atoms], energy, stale, ordered=True,
                    )  # fmt: skip
                    return energy, grad, stale

            return lbfgs_compiled.make_run(
                _objective(score if record is None else observed, to_coords),
                fixed_iterations=fixed, verbose=verbose,
                stale_at=_stale_at(out_of_range, to_coords), some=some,
            )  # fmt: skip

        # a loop that records is made for this run alone
        made = scorer.derived if record is None else lambda key, build: build(None)
        history = lbfgs_compiled.history_size_for(optimizer.history_size, optimizer.max_iter)
        state = lbfgs_compiled.init_state(x0, history, optimizer.lr)
        opts = lbfgs_compiled.options(
            x0.dtype, optimizer.max_iter, optimizer.rtol, optimizer.atol, optimizer.gradtol,
            optimizer.minstep, optimizer.patience,
        )  # fmt: skip
        if scorer.in_program():
            state = self._minimize_in_program(state, opts, transform, loop, made, (fixed, verbose))
        else:
            run = made(
                (to_coords, fixed, verbose),
                lambda _: _compiled_once(
                    self._kept(
                        loop(scorer.score, scorer.out_of_range),
                        (to_coords, (fixed, verbose), scorer.per_pose),
                    )
                ),
            )

            def refresh(aux, state):
                scorer.refresh(
                    lambda scale: _trial_coords_of[to_coords](
                        state.x, state.d, state.trial, scale, transform
                    )
                )
                return scorer.lists(), transform

            state, _ = lbfgs_compiled.drive(run, state, (scorer.lists(), transform), opts, refresh)
        optimizer.n_iter, optimizer.func_evals = int(state.n_iter), int(state.func_evals)
        optimizer.loss = np.asarray(state.loss)
        optimizer.converged, optimizer.stalled = (
            np.asarray(state.converged),
            np.asarray(state.stalled),
        )
        if verbose:
            print(
                f"  LBFGS_Armijo done: {optimizer.n_iter} iters, {optimizer.func_evals} func evals,"
                f" E={float(optimizer.loss.sum()):.4f}"
            )
        return _real_coords_of[to_coords](state.x, transform, scorer.scorer.n_atoms)

    def _kept(self, run, key):
        """The compiled loop ``run`` with its trace kept between processes,
        see :func:`jtmol.cache.stored`. ``key`` is the key the loop is kept
        under in this process: the form of the coordinates, ``(fixed_iterations,
        verbose)`` and what the lists of the loop depend on."""
        scorer, (to_coords, (fixed, verbose), *lists) = self.list_scorer, key
        engine, in_rows = scorer.scorer._engine, "idx" in scorer.scorer.args[2]["lj"]
        # A loop that records or prints calls back to the host, and the
        # kinematic coordinates have static data of the fold forest.
        plain = to_coords is _cartesian_coords and not verbose and scorer.record is None
        kind = ("minimise", fixed, lists, in_rows)

        # The loop outlives this structure, so nothing of it is read here but
        # what the engine shares with all of them.
        def describe(state, aux, *_):
            (_, rest_state, *_), *_ = aux[0]
            return engine.describe(kind, rest_state) if plain else None

        return jax.jit(cache.stored(run, describe))

    def _minimize_in_program(self, state, opts, transform, loop, made, options):
        """Run the minimization of ``state`` to its end in a program that
        builds its own neighbour lists.

        The program is compiled for the list lengths on record. It returns
        early when a list needs more; the record is then raised and the
        program for the new lengths takes the state over.
        """
        scorer, to_coords = self.list_scorer, self._to_coords
        while True:
            caps = scorer.caps()

            def build(_, caps=caps):
                sources = scorer.sources(caps)
                run = lbfgs_compiled.make_renewing(
                    [loop(score, stale, some) for score, stale, _, some in sources],
                    [_renew(lists_at, to_coords) for _, _, lists_at, _ in sources],
                    np.zeros(len(caps), dtype=np.int32),
                )
                return self._kept(run, key)

            key = (to_coords, options, caps, state.x.shape[0] > 1, scorer.few)
            run = made(key, build)
            state, fits, needs, renewals = run(state, (scorer.base(), transform), opts)
            scorer.n_rebuilds += int(np.asarray(renewals).sum())
            if bool(state.finished):
                lbfgs_compiled.report_failures(state)
                return state
            if bool(fits):
                raise RuntimeError("a neighbour list is stale at the point it was built for")
            scorer.grow(np.asarray(needs))

    def splits(self, pose_stack: Any) -> bool:
        """Whether ``pose_stack`` is minimized through :meth:`minimize_poses`."""
        from jtmol.nonbonded.full_score import supports

        return (
            self.fast
            and pose_stack.coords.shape[0] > 1
            and _poses_alone()
            and supports(self.sfxn) is None
        )

    def minimize_poses(self, pose_stack: Any, optimizer: LBFGS_Armijo):
        """Minimize each pose of ``pose_stack`` in a compiled loop of its own,
        the loops side by side on threads.

        Returns the minimized coordinates and leaves the final energies and
        the stop flags of every pose on ``optimizer``, with the largest
        iteration and evaluation counts among the poses.
        """
        from jtmol.nonbonded.full_score import for_threads
        from jtmol.optimization.fast_min import pose_scorers

        self.pose_stack = pose_stack
        n_poses = pose_stack.coords.shape[0]
        if not self.parts:
            self.parts = [self._pose(k) for k in range(n_poses)]
            for part, scorer in zip(self.parts, pose_scorers(pose_stack, self.sfxn)):
                part.list_scorer = scorer

        def one(k):
            part, own = self.parts[k], copy.copy(optimizer)
            part.start(pose_stack[k])
            return np.asarray(part.minimize_on_list(own)), own

        coords, runs = zip(*_POOL.map(for_threads(one), range(n_poses)))
        optimizer.n_iter = max(o.n_iter for o in runs)
        optimizer.func_evals = max(o.func_evals for o in runs)
        for name in ("loss", "converged", "stalled"):
            setattr(optimizer, name, np.concatenate([getattr(o, name) for o in runs]))
        return np.concatenate(coords)

    def coords(self, x):
        return self._coords(jnp.asarray(x), *self._base)


class CartesianSfxnNetwork(_SfxnNetwork):
    """Energy as a function of the coordinates of the movable atoms."""

    def __init__(self, sfxn: Any, pose_stack: Any, coord_mask=None):
        super().__init__(sfxn, pose_stack)
        self._default_mask = coord_mask is None
        # Padding atoms never contribute to a score, so by default they are
        # not optimizer degrees of freedom either.
        self.coord_mask = np.asarray(
            pose_stack.real_atoms if coord_mask is None else coord_mask, dtype=bool
        )
        self._atom_idx = np.flatnonzero(self.coord_mask)
        # pose of each element of the flattened [n_movable, 3] parameters
        self.segment_ids = np.repeat(self._atom_idx // self.coord_mask.shape[1], 3)

    def _reusable_for(self, sfxn, pose_stack, coord_mask=None) -> bool:
        if coord_mask is None:
            same_mask = self._default_mask
        else:
            same_mask = np.array_equal(coord_mask, self.coord_mask)
        return same_mask and super()._reusable_for(sfxn, pose_stack)

    def start(self, pose_stack: Any) -> np.ndarray:
        self.pose_stack = pose_stack
        self._base = (jnp.asarray(pose_stack.coords),)
        return np.asarray(pose_stack.coords).reshape(-1, 3)[self._atom_idx]

    def _pose(self, k: int) -> "CartesianSfxnNetwork":
        """The network of pose ``k`` alone."""
        mask = None if self._default_mask else self.coord_mask[k : k + 1]
        return CartesianSfxnNetwork(self.sfxn, self.pose_stack[k], mask)

    def _coords(self, x, base_coords):
        flat = base_coords.reshape(-1, 3).at[self._atom_idx].set(x.astype(base_coords.dtype))
        return flat.reshape(base_coords.shape)

    _to_coords = staticmethod(_cartesian_coords)

    def _program(self):
        """Every padded coordinate is a parameter, and the mask says which
        are free, so the parameter shapes follow from the size bucket alone."""
        coords = self.list_scorer.pad(self.pose_stack.coords)
        free = np.zeros(coords.shape, dtype=coords.dtype)
        free[:, : self.coord_mask.shape[1]] = self.coord_mask[..., None]
        n_poses = coords.shape[0]
        return coords.reshape(n_poses, -1), {"free": free.reshape(n_poses, -1)}


class KinForestSfxnNetwork(_SfxnNetwork):
    """Energy as a function of the movable kinematic degrees of freedom."""

    def __init__(
        self,
        sfxn: Any,
        pose_stack: Any,
        fold_forest: Any,
        move_map: Any,
        kin_dtype=np.float32,
    ):
        from jtmol.kinematics import MinimizerMap, construct_kin_module_data

        super().__init__(sfxn, pose_stack)
        # The move map is mutable, so later calls compare against a copy.
        self.fold_forest = fold_forest
        self.move_map = copy.deepcopy(move_map)
        self.kin_dtype = np.dtype(kin_dtype)
        self.kmd = construct_kin_module_data(fold_forest, pose_stack)
        self.dof_mask = MinimizerMap(pose_stack, self.kmd, move_map).dof_mask
        self._dof_idx = np.flatnonzero(self.dof_mask)
        node_id = np.asarray(self.kmd.forest.id)
        # node 0 is the kinematic root; it has no pose-stack atom
        self._atom_idx = node_id[1:]
        pose_for_node = node_id // pose_stack.max_n_atoms_per_pose
        self.segment_ids = pose_for_node[self._dof_idx // self.dof_mask.shape[1]]

    def _reusable_for(self, sfxn, pose_stack, fold_forest, move_map, kin_dtype) -> bool:
        return (
            np.dtype(kin_dtype) == self.kin_dtype
            and np.array_equal(fold_forest.edges, self.fold_forest.edges)
            and move_map == self.move_map
            and super()._reusable_for(sfxn, pose_stack)
        )

    def start(self, pose_stack: Any) -> np.ndarray:
        from jtmol.kinematics import inverse_kin

        self.pose_stack = pose_stack
        coords = np.asarray(pose_stack.coords)
        kin_coords = np.zeros((len(self._atom_idx) + 1, 3), dtype=coords.dtype)
        kin_coords[1:] = coords.reshape(-1, 3)[self._atom_idx]
        dofs = inverse_kin(self.kmd.forest, kin_coords).raw
        self._base = (dofs, jnp.asarray(coords))
        return np.asarray(dofs).reshape(-1)[self._dof_idx].astype(self.kin_dtype)

    def _pose(self, k: int) -> "KinForestSfxnNetwork":
        """The network of pose ``k`` alone."""
        forest = self.fold_forest
        forest = type(forest)(edges=forest.edges[k : k + 1], n_edges=forest.n_edges[k : k + 1])
        move_map = copy.copy(self.move_map)
        for name, value in vars(move_map).items():
            if isinstance(value, np.ndarray):
                setattr(move_map, name, value[k : k + 1])
        return KinForestSfxnNetwork(self.sfxn, self.pose_stack[k], forest, move_map, self.kin_dtype)

    def _coords(self, x, base_dofs, base_coords):
        from jtmol.kinematics import forward_kin

        dofs = base_dofs.reshape(-1).at[self._dof_idx].set(x.astype(base_dofs.dtype))
        kin_coords = forward_kin(
            self.kmd.forest, dofs.reshape(base_dofs.shape), scan_data=self.kmd.scan_data_fw
        )
        flat = (
            base_coords.reshape(-1, 3)
            .at[self._atom_idx]
            .set(kin_coords[1:].astype(base_coords.dtype))
        )
        return flat.reshape(base_coords.shape)

    _to_coords = staticmethod(_kinematic_coords)

    def _program(self):
        """Every degree of freedom of a pose's nodes is a parameter in that
        pose's row, and the mask says which are free."""
        from jtmol.kinematics.operations import _resolve_gen_layout

        dofs, base = self._base
        coords = self.list_scorer.pad(base)
        n_atoms, n_padded = base.shape[1], coords.shape[1]
        node_id = np.asarray(self.kmd.forest.id)
        layout = LBFGS_Armijo(segment_ids=np.repeat(np.maximum(node_id, 0) // n_atoms, 9))
        layout._init_segments(node_id.size * 9)
        gen_atoms, gen_valid = _resolve_gen_layout(self.kmd.forest, self.kmd.scan_data_fw)
        transform = {
            "free": layout._pad(self.dof_mask.reshape(-1).astype(self.kin_dtype)),
            "slot": layout._pad_index.astype(np.int32),
            "moves": self.dof_mask,
            "dofs": dofs,
            "forest": self.kmd.forest,
            "gen_atoms": gen_atoms,
            "gen_valid": gen_valid,
            "atom": (self._atom_idx // n_atoms * n_padded + self._atom_idx % n_atoms).astype(
                np.int32
            ),
            "coords": coords,
        }
        return layout._pad(np.asarray(dofs).reshape(-1).astype(self.kin_dtype)), transform


def _run_min(network, pose_stack, optimizer_cls, optimizer_kwargs, verbose):
    """Minimize ``pose_stack`` over the parameters of ``network``.

    Returns the minimized pose stack and the optimizer that produced it.
    """
    start_time = time.perf_counter()
    kwargs = dict(optimizer_kwargs or {})
    # Per-pose segments give each pose its own inverse-Hessian estimate and
    # convergence test, so minimizing a stack matches minimizing its poses
    # one at a time.
    segmented = getattr(optimizer_cls, "supports_segments", False)
    if segmented:
        kwargs["segment_ids"] = network.segment_ids
    optimizer = optimizer_cls(**kwargs)
    compiled = optimizer_cls is LBFGS_Armijo
    per_pose = compiled and network.splits(pose_stack)
    x0 = None if per_pose else network.start(pose_stack)
    if per_pose:
        coords = network.minimize_poses(pose_stack, optimizer)
    elif compiled and network.on_list():
        coords = network.minimize_on_list(optimizer)
    else:

        def closure(x):
            energy, grad = network.value_and_grad(x)
            return (energy if segmented else jnp.sum(energy)), grad

        coords = network.coords(optimizer.minimize(closure, x0))
    result = pose_stack.replace(coords=coords)
    if verbose:
        print(f"run_min {time.perf_counter() - start_time: .2f}")
    return result, optimizer


class CartesianMinimizer:
    """Reusable Cartesian minimizer for pose stacks of stable topology.

    Keeps the score-function setup and compiled energy between calls and
    reuses them while the score function, topology and coordinate mask stay
    the same; anything else rebuilds them. ``optimizer`` holds the optimizer
    of the last call.
    """

    def __init__(self):
        self.network: Optional[CartesianSfxnNetwork] = None
        self.optimizer = None

    def release_retained_state(self) -> None:
        """Drop the topology-specific setup and the compiled energy."""
        self.network = None
        self.optimizer = None

    def __call__(
        self,
        pose_stack: Any,
        sfxn: Any,
        coord_mask=None,
        optimizer_cls=LBFGS_Armijo,
        optimizer_kwargs: Optional[dict] = None,
        verbose: bool = False,
        fast: bool = True,
    ) -> Any:
        _assert_dense_for_minimization(sfxn)
        if self.network is None or not self.network._reusable_for(sfxn, pose_stack, coord_mask):
            self.network = CartesianSfxnNetwork(sfxn, pose_stack, coord_mask)
        self.network.fast = fast
        result, self.optimizer = _run_min(
            self.network, pose_stack, optimizer_cls, optimizer_kwargs, verbose
        )
        return result


class KinematicMinimizer:
    """Reusable kinematic minimizer for pose stacks of stable topology.

    Keeps the kinematic forest, the score-function setup and the compiled
    energy between calls and reuses them while the score function, topology,
    fold forest and move map stay the same.

    Args:
        kin_dtype: dtype of the optimized degrees of freedom. Forward
            kinematics itself runs in jtmol's kinematics precision.
    """

    def __init__(self, kin_dtype=np.float32):
        self.kin_dtype = kin_dtype
        self.network: Optional[KinForestSfxnNetwork] = None
        self.optimizer = None

    def release_retained_state(self) -> None:
        """Drop the topology-specific setup and the compiled energy."""
        self.network = None
        self.optimizer = None

    def __call__(
        self,
        pose_stack: Any,
        sfxn: Any,
        fold_forest: Any,
        move_map: Any,
        optimizer_cls=LBFGS_Armijo,
        optimizer_kwargs: Optional[dict] = None,
        verbose: bool = False,
        fast: bool = True,
    ) -> Any:
        _assert_dense_for_minimization(sfxn)
        if self.network is None or not self.network._reusable_for(
            sfxn, pose_stack, fold_forest, move_map, self.kin_dtype
        ):
            self.network = KinForestSfxnNetwork(
                sfxn, pose_stack, fold_forest, move_map, self.kin_dtype
            )
        self.network.fast = fast
        result, self.optimizer = _run_min(
            self.network, pose_stack, optimizer_cls, optimizer_kwargs, verbose
        )
        return result


def run_cart_min(
    pose_stack: Any,
    sfxn: Any,
    coord_mask=None,
    optimizer_cls=LBFGS_Armijo,
    optimizer_kwargs: Optional[dict] = None,
    verbose: bool = False,
    fast: bool = True,
) -> Any:
    """Minimize a pose stack in Cartesian coordinate space.

    Args:
        pose_stack: structures and coordinates to minimize. A coordinate that
            is not finite is a ValueError on the neighbour list.
        sfxn: score function defining the objective.
        coord_mask: movable atoms, ``bool[pose, atom]``; ``None`` moves all.
        optimizer_cls: optimizer class, see the module docstring.
        optimizer_kwargs: optional optimizer constructor arguments.
        verbose: print the minimization time.
        fast: minimize on the neighbour-list energy, see the module
            docstring. ``False`` always uses the dense energy.

    Returns:
        A new pose stack with the minimized coordinates.
    """
    return CartesianMinimizer()(
        pose_stack,
        sfxn,
        coord_mask=coord_mask,
        optimizer_cls=optimizer_cls,
        optimizer_kwargs=optimizer_kwargs,
        verbose=verbose,
        fast=fast,
    )


def run_kin_min(
    pose_stack: Any,
    sfxn: Any,
    ff: Any,
    mm: Any,
    optimizer_cls=LBFGS_Armijo,
    optimizer_kwargs: Optional[dict] = None,
    verbose: bool = False,
    kin_dtype=np.float32,
    fast: bool = True,
) -> Any:
    """Minimize a pose stack in internal-coordinate space.

    Args:
        pose_stack: structures and coordinates to minimize. A coordinate that
            is not finite is a ValueError on the neighbour list.
        sfxn: score function defining the objective.
        ff: fold forest defining the kinematic tree.
        mm: move map selecting the degrees of freedom allowed to move.
        optimizer_cls: optimizer class, see the module docstring.
        optimizer_kwargs: optional optimizer constructor arguments.
        verbose: print the minimization time.
        kin_dtype: dtype of the optimized degrees of freedom.
        fast: as in :func:`run_cart_min`.

    Returns:
        A new pose stack with the minimized coordinates.
    """
    return KinematicMinimizer(kin_dtype=kin_dtype)(
        pose_stack,
        sfxn,
        ff,
        mm,
        optimizer_cls=optimizer_cls,
        optimizer_kwargs=optimizer_kwargs,
        verbose=verbose,
        fast=fast,
    )


__all__ = [
    "CartesianMinimizer",
    "CartesianSfxnNetwork",
    "KinForestSfxnNetwork",
    "KinematicMinimizer",
    "run_cart_min",
    "run_kin_min",
]
