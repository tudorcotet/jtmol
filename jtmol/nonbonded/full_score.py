"""Full score function on a neighbour list, for repeated scoring near one structure.

:class:`~jtmol.score.ScoreFunction` evaluates the pair terms over every atom
pair, which costs O(N²) per call but stays exact however far the atoms move.
Ensembles, short trajectories and gradient-based design steps score many
conformations that all sit close to one structure. For those,
:func:`fast_scorer` evaluates the nine pair channels on a Verlet list through
:mod:`jtmol.nonbonded.fast` and takes the remaining channels from the ordinary
score function::

    scorer = jtmol.fast_scorer(pose_stack)
    energy = scorer(pose_stack.coords)                 # [K]
    energy, grad = scorer.value_and_grad(pose_stack.coords)

The list holds every pair within ``cutoff + skin`` of the coordinates the
scorer was built from, so the energy equals the dense one until some atom has
moved more than ``skin / 2``. Past that point a pair can enter the cutoff
without being on the list. ``scorer.is_stale(coords)`` tests for it;
``scorer.rebuild(coords)`` then gives a scorer with a fresh list.

Compilation is shared between structures. The compiled energy takes the
topology, the neighbour list, every parameter array and the score weights as
arguments, and each array is padded to a size on a geometric grid
(:func:`bucket`) that follows from the atom count. Two structures whose atom
counts fall in the same grid cell therefore run the same compiled code, and
so do a rebuilt list and a reweighted score function. On an accelerator the
first structure of a cell has a compiled form of its own, which saves the
calls that pad its coordinates (:meth:`FastScorer.pad`). Padding atoms and
padding list entries contribute exactly zero energy and zero gradient, and
cost time in proportion to their number. ``fast_scorer(..., exact_shapes=True)``
leaves the padding out for a caller that scores one list many times.

A scorer of a topology that was scored before takes over what does not depend
on the coordinates and builds its lists only. The setups are kept by the
content of the pose's arrays, up to a number and a size per database, score
types and options (``_MAX_SETUPS``, ``_MAX_SETUP_BYTES``). Block types and
databases count as immutable.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

import attrs
import jax
import jax.numpy as jnp
import numpy as np
from jax.extend.core import get_opaque_trace_state

from jtmol import cache
from jtmol.nonbonded import bonded, device_setup
from jtmol.nonbonded.fast import (
    bridge_range,
    fast_nonbonded,
    fast_nonbonded_folded,
    pair_types,
    row_sums,
    s2_arrays,
    s2_static,
)
from jtmol.nonbonded.multipose import _FULL_CUTOFF, s2_dense, setup_s2
from jtmol.pose.pose_stack_builder import MAX_SIG_BOND_SEPARATION
from jtmol.score.common import take
from jtmol.score.score_function import ScoreFunction, ScoreFunctionState
from jtmol.score.score_types import ScoreType

# Guards the check and the build of FastScorer.derived.
_DERIVED_LOCK = threading.RLock()
# Guards the engines and the layouts they keep for batches, and _Engine.bind.
_ENGINE_LOCK = threading.RLock()

_PAIR_CHANNELS = (
    ScoreType.fa_ljatr,
    ScoreType.fa_ljrep,
    ScoreType.fa_lk,
    ScoreType.fa_elec,
    ScoreType.lk_ball_iso,
    ScoreType.lk_ball,
    ScoreType.lk_bridge,
    ScoreType.lk_bridge_uncpl,
    ScoreType.hbond,
)

# Five padding atoms in general position, 100 Å or more from each other. The
# padding entries of every pair list point at them (see ``s2_arrays``): no
# cutoff reaches 100 Å, and no three of the points are collinear, so the
# hbond angles of a padding edge are well defined.
_PAD_XYZ = 1.0e3 + 1.0e2 * np.array(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float64
)

# Ratio between consecutive sizes of the padding grid.
_GRID_RATIO = 1.25

# Length of each list per padded atom (pair lists, the block count and the
# cartbonded lists) or per padded block (the other bonded lists). Each value
# sits just above the largest ratio found over sixteen proteins of 14 to 752
# residues, so the lists of a typical protein fit and every array shape
# follows from the atom count alone. A longer list moves up the grid from
# there.
_PER_ATOM = {
    "half": 60.0,
    "lk_a": 11.5,
    "lk_b": 4.0,
    "polar": 0.2,
    "hb": 0.38,
    "block": 1 / 14,
    "length": 1.02,
    "angle": 1.85,
    "torsion": 0.7,
    "improper": 0.32,
    "hxltorsion": 0.03,
    # rows of the pair lists from either atom of a pair (fast.row_list), and
    # of the gather table of the hydrogen bonds
    "half_rows": 4.0,
    "half_back": 4.0,
    "lk_a_rows": 0.74,
    "lk_a_back": 0.9,
    "lk_b_rows": 0.4,
    "lk_b_back": 0.41,
    "hb_rows": 0.48,
    # rows of the table of the reverse pass of the bonded terms
    "bonded_rows": 2.07,
    # hydrogen-bond donors (one per polar hydrogen) and acceptors; nucleic
    # acids set the acceptor ratio
    "don": 0.15,
    "acc": 0.23,
}
_PER_BLOCK = {"inter_torsion": 0.1, "cys": 0.15}
# Longest run of rows of one atom, by list, and width of each gather table, the
# largest number of list entries that read one atom. They do not grow with the
# structure. The values sit just above the largest found over the same proteins
# with the default skin. A reduction over 1, 2, 4, 8, 16 or 32 rows is compiled
# in another form on a GPU, which takes twice as long as one over a length in
# between.
_WIDTH = {
    "half_run": 13,
    "half_back_run": 13,
    "lk_a_run": 7,
    "lk_a_back_run": 5,
    "lk_b_run": 7,
    "lk_b_back_run": 7,
    "hb_width": 16,
    "length_width": 4,
    "angle_width": 16,
    "torsion_width": 22,
    "improper_width": 6,
    "hxltorsion_width": 2,
    # rows of the table of the bonded terms of one atom
    "bonded_run": 5,
}
# A list built with a skin of ``STATIC_SKIN`` or less serves the coordinates it
# was built from and no others. It holds about two thirds of the pairs, so
# its sizes have their own values, found as above over 700 repacked sequence
# variants of eleven proteins.
STATIC_SKIN = 0.01
_PER_ATOM_STATIC = {
    "half": 40.0,
    "lk_a": 7.8,
    "lk_b": 2.8,
    "hb": 0.18,
    "half_rows": 2.7,
    "half_back": 2.7,
    "lk_a_rows": 0.49,
    "lk_a_back": 0.61,
    "lk_b_rows": 0.22,
    "lk_b_back": 0.23,
}
_WIDTH_STATIC = {
    "half_run": 9,
    "half_back_run": 9,
    "lk_a_run": 6,
    "lk_a_back_run": 3,
    "lk_b_run": 5,
    "lk_b_back_run": 5,
    "hb_width": 12,
}
# First padded length of the metal term's row lists. A structure without
# rows of a kind keeps none.
_METAL_ROWS = {"metal_fan": 16, "metal_site": 8, "metal_bridge": 4}
# Fill value of each state field that is padded, the list it belongs to and
# the axis, by state class. The fills are the ones the terms use for their own
# padding.
_REST_PAD = {
    "CartBondedTermState": {
        f"{k}_{part}": (fill, k + suffix, axis)
        for k in ("length", "angle", "torsion", "improper", "hxltorsion")
        for part, fill, suffix, axis in (
            ("atoms", -1, "", 1),
            ("params", 0.0, "", 1),
            ("mask", False, "", 1),
            ("tab", 0, "_width", 2),
            ("valid", False, "_width", 2),
        )
    },
    "GenBondedTermState": {
        f"inter_torsion_{part}": (fill, "inter_torsion", 1)
        for part, fill in (("atoms", -1), ("params", 0.0), ("mask", False))
    },
    # disulfide and metal coordination
    "dict": {
        **{
            k: (fill, "cys", 1)
            for k, fill in (
                ("ca_idx", 0),
                ("cb_idx", 0),
                ("sg_idx", 0),
                ("is_cys", False),
                ("partner_sg", -1),
                ("mirror", 1.0),
            )
        },
        # a metal row with atom -1 scores zero; unit widths keep it finite
        **{
            f"{kind}_{part}": (fill, f"metal_{kind}", 0)
            for kind in ("fan", "site", "bridge")
            for part, fill in (("pose", 0), ("atoms", -1), ("params", 1.0))
        },
    },
}


# Terms whose state without rows scores zero.
_NO_ROWS = ("MetalCoordinationEnergyTerm", "NaTorsionEnergyTerm", "ConstraintEnergyTerm")


def bucket(n: int, start: int = 32, ratio: float = _GRID_RATIO) -> int:
    """Smallest size on the geometric grid of ``ratio`` that begins at
    ``start`` and holds ``n``."""
    size = start
    while size < n:
        size = math.ceil(size * ratio)
    return size


# The lists whose rows are most of the time of an evaluation, and the
# conformations from which that time outweighs the compilation a list length
# of its own costs. Their lengths are then on a grid of a third of the steps
# that begins below the length of a typical structure.
_LONG = ("half_rows", "half_back", "lk_a_rows", "lk_a_back", "lk_b_rows", "lk_b_back")
_MANY = 16
_FINE = 1.08


def _cap(
    n_atoms: int,
    n_blocks: int,
    floor: Optional[dict] = None,
    used: Optional[dict] = None,
    static: bool = False,
    many: bool = False,
):
    """``cap(name, count)``: padded length of the list ``name`` holding
    ``count`` entries in a structure padded to ``n_atoms`` and ``n_blocks``.

    ``floor`` gives lengths by name that the result is not to fall below,
    and ``used`` collects the lengths handed out. ``static`` selects the
    sizes of pair lists built without a skin and ``many`` the finer grid of
    the long lists of many conformations."""
    width = {**_WIDTH, **_WIDTH_STATIC} if static else _WIDTH
    per_atom = {**_PER_ATOM, **_PER_ATOM_STATIC} if static else _PER_ATOM

    def size(name, count):
        if name in width:
            return bucket(count, width[name])
        if name in _METAL_ROWS:
            return bucket(count, _METAL_ROWS[name]) if count else 0
        if many and name in _LONG:
            return bucket(count, math.ceil(0.7 * per_atom[name] * n_atoms), _FINE)
        if name in per_atom:
            return bucket(count, math.ceil(per_atom[name] * n_atoms))
        return bucket(count, math.ceil(_PER_BLOCK[name] * n_blocks))

    def cap(name, count):
        n = max(size(name, count), (floor or {}).get(name, 0))
        if used is not None:
            used[name] = max(n, used.get(name, 0))
        return n

    return cap


def _pad_pose_stack(pose_stack: Any, n_atoms: int, n_blocks: int) -> Any:
    """``pose_stack`` extended to ``n_atoms`` and ``n_blocks`` with padding.

    Follows ``PoseStackBuilder.from_poses``: padding blocks get type ``-1``,
    padding atoms sit at the origin and padding connections stay unconnected.
    """
    da = n_atoms - pose_stack.coords.shape[1]
    db = n_blocks - pose_stack.block_type_ind.shape[1]

    def pad(x, widths, fill):
        # device_put, not jnp.asarray: the latter compiles a conversion for
        # every new array shape.
        return jax.device_put(np.pad(np.asarray(x), widths, constant_values=fill))

    offset = pad(pose_stack.block_coord_offset, ((0, 0), (0, db)), 0)
    return pose_stack.replace(
        coords=pad(pose_stack.coords, ((0, 0), (0, da), (0, 0)), 0.0),
        block_type_ind=pad(pose_stack.block_type_ind, ((0, 0), (0, db)), -1),
        block_coord_offset=offset,
        block_coord_offset64=jax.device_put(np.asarray(offset, dtype=np.int64)),
        inter_residue_connections=pad(
            pose_stack.inter_residue_connections, ((0, 0), (0, db), (0, 0), (0, 0)), -1
        ),
        inter_block_bondsep=pad(
            pose_stack.inter_block_bondsep,
            ((0, 0), (0, db), (0, db), (0, 0), (0, 0)),
            MAX_SIG_BOND_SEPARATION,
        ),
        # Static metadata takes part in the compilation cache key, and the
        # scorer never reads it or the per-block chain ids.
        pdb_info=None,
        chain_id=None,
    )


def _pad_rest_state(state: ScoreFunctionState, cap) -> ScoreFunctionState:
    """Pad the term-state fields whose length depends on the structure."""

    def pad(x, fill, lst, axis):
        x = np.asarray(x)
        shape = list(x.shape)
        shape[axis] = cap(lst, x.shape[axis])
        out = np.full(shape, fill, dtype=x.dtype)
        out[tuple(slice(0, n) for n in x.shape)] = x
        return jax.device_put(out)

    padded = []
    for ts in state.term_states:
        fields = _REST_PAD.get(type(ts).__name__, {})
        if isinstance(ts, dict):
            ts = {k: pad(v, *fields[k]) if k in fields else v for k, v in ts.items()}
        elif fields:
            present = {k: f for k, f in fields.items() if getattr(ts, k) is not None}
            ts = attrs.evolve(ts, **{k: pad(getattr(ts, k), *f) for k, f in present.items()})
        padded.append(ts)
    return ScoreFunctionState(term_states=padded)


def _on_host(x) -> bool:
    """True for concrete values on a CPU backend.

    Padding and slicing those in numpy costs no copy to speak of, while the
    same jax operations compile once for every new atom count.
    """
    return not isinstance(x, jax.core.Tracer) and jax.default_backend() == "cpu"


# Leaves of at most this many bytes reach a compiled function inside one array
# per dtype. A larger leaf is an argument of its own: the gradient programs
# copy part of what they read from a joined array, at the memory bandwidth of
# the device, and one more argument is nothing beside the work done on a
# large leaf.
_PACK_BYTES = 1 << 20


class _Layout:
    """Where each leaf of a tree sits in the arrays :func:`_pack` makes of it.

    ``spec`` holds ``(position, offset, shape)`` per leaf, with ``shape``
    None for a leaf that is an array of its own, and ``groups`` the indices
    of the leaves joined into each of the other arrays. Layouts compare by
    identity and :func:`_pack` hands out one object per distinct layout, so
    a compiled function that takes one as a static argument finds its code
    without comparing trees.
    """

    __slots__ = ("treedef", "spec", "groups", "extra")

    def __init__(self, treedef, spec, groups, extra):
        self.treedef, self.spec, self.groups, self.extra = treedef, spec, groups, extra


@jax.jit
def _join(groups):
    """Each group of arrays as one flat array."""
    return [jnp.concatenate([jnp.ravel(x) for x in group]) for group in groups]


def _pack(tree, layouts: dict, extra=None):
    """``(layout, arrays)``: the leaves of ``tree`` as few arrays.

    A compiled function pays for every argument at every call, before it
    does any work. The small leaves are therefore joined into one flat array
    per dtype, and :func:`_unpack` slices them out again inside the compiled
    function. The layout follows from the tree
    structure, the shapes and the dtypes alone, so trees that would share
    compiled code as arguments share it packed. ``layouts`` keeps the
    layouts handed out, by value, and ``extra`` is static data that goes
    with the layout and tells layouts apart.
    """
    leaves, treedef = jax.tree.flatten(tree)
    packed = [
        isinstance(x, (jax.Array, np.ndarray))
        and not getattr(x, "weak_type", False)
        and x.size * x.dtype.itemsize <= _PACK_BYTES
        for x in leaves
    ]
    names = sorted({str(x.dtype) for x, small in zip(leaves, packed) if small})
    n_own = len(leaves) - sum(packed)
    spec, groups, own = [], [[] for _ in names], []
    fill = [0] * len(names)
    for i, (x, small) in enumerate(zip(leaves, packed)):
        if not small:
            spec.append((len(own), 0, None))
            own.append(x)
            continue
        g = names.index(str(x.dtype))
        spec.append((n_own + g, fill[g], tuple(x.shape)))
        groups[g].append(i)
        fill[g] += x.size
    key = (treedef, tuple(spec), extra)
    layout = layouts.get(key)
    if layout is None:
        # setdefault: threads that pack the same tree at once get one layout
        layout = layouts.setdefault(
            key, _Layout(treedef, tuple(spec), tuple(map(tuple, groups)), extra)
        )
    if jax.default_backend() == "cpu":
        # numpy joins host arrays without compiling for their shapes
        joined = [
            jax.device_put(np.concatenate([np.ravel(np.asarray(leaves[i])) for i in group]))
            for group in layout.groups
        ]
    else:
        joined = _join([[leaves[i] for i in group] for group in layout.groups])
    return layout, tuple(own) + tuple(joined)


def _unpack(layout: _Layout, arrays):
    """The tree :func:`_pack` was given, from its result."""
    leaves = [
        arrays[at] if shape is None else arrays[at][off : off + math.prod(shape)].reshape(shape)
        for at, off, shape in layout.spec
    ]
    return jax.tree.unflatten(layout.treedef, leaves)


def _described(layout: _Layout, name):
    """``name`` with what tells ``layout`` apart from others, by value, for
    :func:`jtmol.cache.stored`, or None if one of them has no description."""
    tree = None if name is None else cache.structure(layout.treedef)
    return None if tree is None else (name, tree, layout.spec)


# Coordinates up to which the kernels of a gradient program on a GPU run side
# by side.
_SIDE_BY_SIDE = 3 << 17
# Compiler options of the energy programs, by backend (see energy_program).
_OPTIONS: dict = {
    "gpu": {"xla_gpu_command_buffer_scheduling_mode": "CONCURRENT"},
    "cpu": {"xla_cpu_experimental_ynn_fusion_type": ""},
}


@functools.cache
def _known(backend: str) -> bool:
    """Whether the compiler of ``backend`` knows its options in ``_OPTIONS``."""
    try:
        # outside any trace, where jax takes the options
        with jax.core.eval_context():
            jax.jit(lambda x: x, compiler_options=_OPTIONS[backend])(np.float32(0.0))
    except jax.errors.JaxRuntimeError:
        return False
    return True


def energy_program(fn, coords, grad=True, **kwargs):
    """``jax.jit(fn, **kwargs)`` for a program that evaluates the energy of
    the coordinates ``coords(*args)``, with ``grad`` with its gradient.

    A GPU runs the kernels of such a program as one graph. The default
    schedule of the graph is a chain, in which every kernel waits for the
    one before it. In another schedule a kernel waits for the kernels whose
    results it reads, and those that do not depend on each other run side by
    side. The terms are independent up to the final sums. In a small program
    their kernels are short next to the time between two kernels of a chain.
    In a large one a kernel fills the GPU and the gain is small, while the
    temporary arrays of kernels that run side by side share less memory, so
    a gradient of more than ``_SIDE_BY_SIDE`` coordinates keeps the chain.
    The energy alone has few temporary arrays.

    A CPU hands sums to a library, and calls side by side get in each other's
    way there. The sums of these programs are short, so they are compiled as
    plain loops.

    Both are options of the compilation, which jax takes for a compiled
    function that is not called inside another one. A call under a trace
    goes without them, and so do releases of jax before 0.10.2 and compilers
    that do not know them.
    """
    plain = jax.jit(fn, **kwargs)
    backend = jax.default_backend()
    options = _OPTIONS.get(backend)
    if options is None or jax.__version_info__ < (0, 10, 2) or not _known(backend):
        return plain
    scheduled = jax.jit(fn, compiler_options=options, **kwargs)

    def call(*args):
        small = backend == "cpu" or not grad or coords(*args).size <= _SIDE_BY_SIDE
        small = small and get_opaque_trace_state() == _NO_TRACE
        return (scheduled if small else plain)(*args)

    return call


# outside any trace, also when this module is first imported inside one
with jax.core.eval_context():
    _NO_TRACE = get_opaque_trace_state()


def _coords_of(layout, arrays, weights, coords, *rest):
    """The coordinates among the arguments of a packed program."""
    return coords


def results_apart(run, coords, weights, energy_shape, n_grad):
    """``run(coords)``, the energies and the gradient of a compiled program,
    written into arrays that are live from its start. ``energy_shape`` is
    the shape of the energies and ``n_grad`` the size of the gradient.

    Left alone, the arrays of the results also hold temporary arrays of the
    program. They are new arrays in every call while the caller keeps the
    earlier ones, and a GPU then rewrites the launch of every kernel that
    works there (see :func:`_packed`). Energies without a gradient are
    returned as they are.
    """
    if jax.default_backend() != "gpu":
        return run(coords)
    if not weights.size:  # no term, and no temporary array of one
        return run(coords)
    start = lambda shape, dtype: jnp.zeros(shape, dtype) + (0 * weights[0]).astype(dtype)
    # The gradient is flat, so that no kernel writes it along with the
    # coordinates. An energy has the shape it is returned in: a reshaped one
    # is written elsewhere and copied.
    zeros = start(energy_shape, float), start(n_grad, coords.dtype)
    coords, (of_energy, of_grad) = jax.lax.optimization_barrier((coords, zeros))
    out = run(coords)
    if not any(x.size == n_grad for x in jax.tree.leaves(out)):
        return out

    def apart(x):
        if x.size == n_grad:
            return of_grad.reshape(x.shape) + x
        if x.shape == energy_shape and jnp.issubdtype(x.dtype, jnp.floating):
            return of_energy.astype(x.dtype) + x
        return x

    return jax.tree.map(apart, out)


def _packed(fn, describe, grad=True, summed=False):
    """``fn(*tree, weights, coords, *rest)`` compiled as a function of
    ``(layout, arrays, weights, coords, *rest)`` with the tree packed by
    :func:`_pack`. ``describe(*tree)`` names what the trace reads besides,
    for :func:`jtmol.cache.stored`. The energy ``fn`` gives is one per
    conformation, or with ``summed`` their sum.

    ``coords`` ``[K, N, 3]`` without the padding atoms get them inside, and
    the gradient is cut to ``N``. That makes a program for this ``N`` alone,
    see :meth:`FastScorer._taken`.
    """

    def packed(layout, arrays, weights, coords, *rest):
        tree = _unpack(layout, arrays)
        n, n_pad = coords.shape[1], tree[0].coords.shape[1]
        if n < n_pad:
            coords = _with_tail(coords, _tail(n_pad - n, weights.dtype))
        run = lambda coords: _cut(fn(*tree, weights, coords, *rest), n)
        if jax.default_backend() != "gpu" or not weights.size:
            return run(coords)
        # One kernel copies the coordinates, and the others read the copy,
        # which is at the same place in every call. A GPU rewrites each
        # kernel launch of the program that reads or writes an array at
        # another place than in the call before, and the coordinates of an
        # optimizer or a trajectory are a new array every time. (A copy that
        # adds nothing would be left out.)
        copied = coords + 0 * weights[0]
        n_conf = coords.shape[0]
        return results_apart(run, copied, weights, () if summed else (n_conf,), n_conf * n * 3)

    def stored(layout, *args):
        tree = jax.tree.unflatten(layout.treedef, range(len(layout.spec)))
        name = _described(layout, describe(*tree))
        return cache.stored(lambda *args: packed(layout, *args), lambda *_: name)(*args)

    return energy_program(stored, _coords_of, grad, static_argnums=0)


def _tail(n: int, dtype) -> np.ndarray:
    """The ``n`` padding atoms that follow the atoms of a structure."""
    tail = np.zeros((n, 3), dtype=dtype)
    tail[: len(_PAD_XYZ)] = _PAD_XYZ[:n]
    return tail


def _with_tail(coords, tail):
    """``coords`` ``[K, N, 3]`` followed by the rows ``tail`` in every conformation."""
    tail = jnp.broadcast_to(tail, (coords.shape[0],) + tail.shape)
    return jnp.concatenate([coords.astype(tail.dtype), tail], axis=1)


def _cut(out, n):
    """``out``, the results of an energy function, with the gradient cut to ``n`` atoms."""
    return jax.tree.map(lambda x: x[:, :n] if x.ndim == 3 else x, out)


_pad_rows = jax.jit(_with_tail)
_first_rows = jax.jit(lambda x, n: x[:, :n], static_argnums=1)

# A compiled call on a CPU keeps to a few cores however large it is, and runs
# outside the interpreter lock. Calls sent from these threads run side by
# side, so the conformations or the structures of one request go one to a
# call.
# The cores this process may run on, which can be fewer than the machine's.
_WORKERS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
_POOL = ThreadPoolExecutor(max_workers=_WORKERS)


def for_threads(fn):
    """``fn`` for other threads, which run it under the x64 setting and on the
    default device of this one. JAX keeps the two per thread."""
    x64, device = jax.config.jax_enable_x64, jax.config.jax_default_device

    def call(*args):
        with jax.enable_x64(x64), jax.default_device(device):
            return fn(*args)

    return call


def side_by_side(fn, parts, started: dict, key) -> list:
    """``[fn(part) for part in parts]``, the calls on threads.

    ``key(part)`` names the compiled code a call runs and ``started`` holds
    the names that have run. Until the first call of a name returns, the
    others of that name wait, so that one thread compiles for all of them.
    """

    def call(part):
        name = key(part)
        lock = started.setdefault(name, threading.Lock())
        if lock is None:
            return fn(part)
        with lock:
            out = fn(part)
        started[name] = None
        return out

    return list(_POOL.map(for_threads(call), parts))


class _Engine:
    """Compiled energy for one database, one set of weighted score types and
    one set of options.

    Every structure scored with them goes through this object, which is what
    lets structures share compiled code. The weights are an argument of the
    energy, ordered as ``types``.

    ``energy_fn(pose_stack, rest_state, arrays, weights, coords)`` is the
    energy as a pure function. ``energy``, ``value_and_grad`` and
    ``value_grad_valid`` are compiled, and take the first three arguments
    packed: ``(layout, arrays, weights, coords, ...)`` with ``layout, arrays``
    from :meth:`FastScorer.packed`.
    """

    def __init__(self, sfxn: ScoreFunction):
        self.param_db = sfxn.param_db
        self.types = _weighted_types(sfxn)
        self.options = _options(sfxn)
        # A score function holding only the other channels never builds the dense
        # pair terms, so their O(N²) work is skipped, not computed and discarded.
        # Its unit weights make it return each channel unweighted.
        self.rest = ScoreFunction(sfxn.param_db)
        self.rest.set_options(sfxn.options)
        for st in self.types:
            if st not in _PAIR_CHANNELS:
                self.rest.set_weight(st, 1.0)
        self.n_traces = 0  # times the energy was traced, by any of the compiled functions
        self._pair_fn = None
        self.derived: dict = {}  # see FastScorer.derived
        self.layouts: dict = {}  # see _pack
        self.started: dict = {}  # see side_by_side
        self.first: dict = {}  # see FastScorer._taken
        self.setups: dict = {}  # see _Setup
        self.lists: dict = {}  # see _Setup.lists, by padded atom count as well
        self.palettes: dict = {}  # see _set_up_on_host

        self.bonded = bonded.bonded_energy(self.rest.terms)

        def rest_channels(pose_stack, rest_state, coords):
            """``{ScoreType: [K]}`` of the terms that are neither pair terms
            nor among those of :mod:`jtmol.nonbonded.bonded`."""
            out = {}
            for k, state in rest_state["other"].items():
                term = self.rest.terms[k]
                one = lambda x: term(pose_stack, state, coords_override=x[None])
                out.update({st: v[:, 0] for st, v in jax.vmap(one)(coords).items()})
            return out

        def energy(pose_stack, rest_state, arrays, weights, coords):
            """``[K]`` energies of padded ``coords`` ``[K, N, 3]``."""
            self.n_traces += 1
            weight = dict(zip(self.types, weights))
            rest = rest_channels(pose_stack, rest_state, coords)
            if coords.shape[0] == 1:
                # One conformation: the per-entry energies of the pair lists
                # in one reduction (fast.row_sums) and those of the bonded
                # terms in another. The dunbrack energies come out of a long
                # chain of short kernels, and the many entries of the pair
                # lists need not wait for them to be joined.
                bonded = self.bonded.entries(rest_state["bonded"], coords)
                total = row_sums(self._pair_fn.entries(arrays, coords, weight))
                total = total + row_sums(
                    [weight[st] * x for st in self.types for x in bonded.get(st, ())]
                )
            else:
                rest = {**self.bonded(rest_state["bonded"], coords), **rest}
                total = self._pair_fn(arrays, coords, weight)
            return total + sum(weight[st] * rest[st] for st in self.types if st in rest)

        def value_grad_valid(pose_stack, rest_state, arrays, weights, coords, ref, limit2):
            """Energies ``[K]``, the gradient of their sum, and whether every
            real atom is within ``sqrt(limit2)`` of ``ref``."""

            def summed(c):
                per_pose = energy(pose_stack, rest_state, arrays, weights, c)
                return jnp.sum(per_pose), per_pose

            (_, per_pose), grad = jax.value_and_grad(summed, has_aux=True)(coords)
            moved2 = jnp.sum((coords - ref) ** 2, axis=-1)
            # A NaN displacement compares False, so it counts as invalid.
            valid = jnp.all(jnp.where(arrays["real"], moved2, 0.0) < limit2)
            return per_pose, grad, valid

        self.energy_fn = energy
        self.rest_channels = rest_channels
        named = lambda kind: lambda pose, rest, arrays: self.describe(kind, rest)
        self.energy = _packed(energy, named("energy"), grad=False)
        self.value_and_grad = _packed(
            jax.value_and_grad(lambda p, r, a, w, c: jnp.sum(energy(p, r, a, w, c)), argnums=4),
            named("value_and_grad"),
            summed=True,
        )
        self.value_grad_valid = _packed(value_grad_valid, named("value_grad_valid"))

    def describe(self, kind, rest_state: dict):
        """``kind`` with what tells the energy of this engine apart from
        others, by value, for :func:`jtmol.cache.stored`, or None if it has
        no such description: for a database that was changed after it was
        read, and with terms in ``rest_state`` that read the pose stack,
        which holds static data of its own."""
        db = self.param_db
        read = cache.origin(db.scoring), cache.origin(db.chemical)
        if None in read or rest_state["other"]:
            return None
        types = [st.name for st in self.types]
        tables = (db.scoring.ljlk, db.scoring.elec, db.scoring.hbond, db.scoring.disulfide)
        values = [repr(table.global_parameters) for table in tables]
        return kind, read, types, self.options, values, take.use_tables()

    def rest_arguments(self, pose_stack, state: ScoreFunctionState, cap=None) -> dict:
        """What the energy reads of the terms that are not pair terms, from
        their padded states for ``pose_stack``: the arrays of
        :mod:`jtmol.nonbonded.bonded` under ``"bonded"`` and, under
        ``"other"``, the states of the remaining terms by their position.

        A metal, nucleic-acid torsion or constraint term whose state has no
        rows scores zero and is left out. ``cap`` gives the padded sizes of
        the table of the reverse pass.
        """
        parts, other = {}, {}
        for k, (term, term_state) in enumerate(zip(self.rest.terms, state.term_states)):
            name = type(term).__name__
            if name in bonded.TERMS:
                parts[name] = bonded.fields(term_state)
            elif name not in _NO_ROWS or any(x.size for x in jax.tree.leaves(term_state)):
                other[k] = term_state
        pbt = pose_stack.packed_block_types
        pose = {
            "block_type_ind": np.asarray(pose_stack.block_type_ind),
            "block_coord_offset": np.asarray(pose_stack.block_coord_offset),
            "connections": np.asarray(pose_stack.inter_residue_connections),
            "conn_atoms": np.asarray(pbt.conn_atoms),
            "n_atoms": pose_stack.coords.shape[1],
        }
        table = bonded.host_table(cap) if take.use_tables() else None
        made = jax.tree.map(jax.device_put, bonded.arrays(parts, pose, self.types, table))
        return {"bonded": {**made, "tables": bonded.tables(parts)}, "other": other}

    def pair_tables(self, pbt) -> dict:
        """The tables of pair constants that the lists of the palette ``pbt``
        read, for a bound engine."""
        return self.pair_types.tables()

    def bind(self, bundle) -> None:
        """Take the database constants of the pair terms from the first bundle."""
        with _ENGINE_LOCK:
            if self._pair_fn is not None:
                return
            static = s2_static(bundle)
            self.pair_types = pair_types(self.param_db, static.lj_globals, static.kt)
            pair_fn = fast_nonbonded(static)
            # The pair lists as the energy reads them (fast_nonbonded): on a
            # CPU from a compiled call, elsewhere as they are.
            on_cpu = jax.default_backend() == "cpu"
            self.prepare = jax.jit(pair_fn.prepare) if on_cpu else lambda arrays: arrays
            self.pair_folded = fast_nonbonded_folded(static)
            self._pair_fn = pair_fn  # last: it tells other threads that the rest is there


def _weighted_types(sfxn: ScoreFunction) -> tuple:
    """The score types with a non-zero weight, in a fixed order."""
    return tuple(sorted((st for st, w in sfxn.weights.items() if w != 0.0), key=lambda st: st.name))


def _options(sfxn: ScoreFunction) -> str:
    """The options of ``sfxn`` by value."""
    return repr(sorted(sfxn.options.items()))


def supports(sfxn: ScoreFunction) -> Optional[str]:
    """Why :func:`fast_scorer` cannot evaluate ``sfxn``, or None if it can."""
    if any(getattr(t, "soft_core_rep_cap", None) is not None for t in sfxn.terms):
        return "soft_core_rep"
    if sfxn.options.get("soft_rep"):
        return "soft_rep"
    return None


# Engines by (database, weighted score types, options, precision). An entry
# holds its database, which keeps the id in its key from being reused. An
# engine keeps tables on the device, in the precision of its first use.
_ENGINES: dict = {}


def _engine(sfxn: ScoreFunction) -> _Engine:
    x64 = jax.config.jax_enable_x64
    key = (id(sfxn.param_db), _weighted_types(sfxn), _options(sfxn), x64)
    with _ENGINE_LOCK:
        engine = _ENGINES.pop(key, None) or _Engine(sfxn)
        _ENGINES[key] = engine  # most recently used last
        if len(_ENGINES) > 8:
            del _ENGINES[next(iter(_ENGINES))]
    return engine


class _Setup:
    """The arrays of one topology that do not depend on the coordinates.

    The scorers of the topology share them, and nothing writes to them.
    ``pose`` is the padded pose stack, ``rest`` what
    :meth:`_Engine.rest_arguments` gives for it and ``dense`` the ``dense``
    field of :class:`~jtmol.nonbonded.multipose.S2Bundle`. ``topo`` holds the
    palette tables and the topology of the device builder, made when the
    first list is built there. ``lists`` holds, by the shape of the
    conformations and the skin, the padded lengths of the last lists a scorer
    was set up with. ``on_host`` says whether ``dense`` is in host memory and
    ``n_bytes`` how much memory it all takes.
    """

    def __init__(self, pose, rest, constraint_set, on_host: bool):
        self.pose, self.rest, self.constraint_set = pose, rest, constraint_set
        self.on_host, self.dense, self.topo = on_host, None, None
        self.lists: dict = {}
        self.n_bytes = 0

    def pose_at(self, coords):
        """The padded pose with the atoms at ``coords``."""
        tail = ((0, 0), (0, self.pose.coords.shape[1] - coords.shape[1]), (0, 0))
        return self.pose.replace(coords=jax.device_put(np.pad(np.asarray(coords), tail)))

    def rest_copy(self) -> dict:
        """``rest`` for one scorer: what can be written to is a copy."""
        return jax.tree.map(lambda x: np.array(x) if isinstance(x, np.ndarray) else x, self.rest)

    def count(self, key: tuple) -> None:
        """Add the bytes of the arrays that belong to the topology and of
        ``key`` to ``n_bytes``. The tables of the database and of the palette
        are kept by those."""
        bonded = {k: v for k, v in self.rest["bonded"].items() if k != "tables"}
        own = self.pose, bonded, self.rest["other"], self.dense[1::2], self.dense[6]
        self.n_bytes += _n_bytes(own) + sum(len(held) for *_, held in key[-1])


def _n_bytes(tree) -> int:
    return sum(x.nbytes for x in jax.tree.leaves(tree) if hasattr(x, "nbytes"))


def _set_up_on_host(engine: _Engine, key: Optional[tuple], pbt) -> bool:
    """Whether a pose is set up with its arrays in host memory, from where
    they go to the accelerator in one piece. A setup makes about 250 small
    arrays and reads as many back, and each is a transfer of its own.

    The first pose of a palette is set up on the device and leaves the tables
    all poses share there.
    """
    if key is None or jax.default_backend() == "cpu" or jax.config.jax_default_device is not None:
        return False
    name = id(pbt), jax.config.jax_enable_x64
    with _SETUPS_LOCK:
        known = engine.palettes.pop(name, None) is not None
        engine.palettes[name] = pbt  # held, so that its id stays its own
        if len(engine.palettes) > 8:
            del engine.palettes[next(iter(engine.palettes))]
    return known


def _in_memory_of(on_host: bool):
    """The context of a setup with its arrays in host memory, or as usual."""
    return jax.default_device(jax.devices("cpu")[0]) if on_host else contextlib.nullcontext()


def _to_device(tree):
    """``tree`` with its arrays in host memory moved to the default device,
    in one call."""
    leaves, treedef = jax.tree.flatten(tree)
    at = [
        k
        for k, x in enumerate(leaves)
        if isinstance(x, jax.Array) and all(d.platform == "cpu" for d in x.devices())
    ]
    for k, x in zip(at, jax.device_put([np.asarray(leaves[k]) for k in at])):
        leaves[k] = x
    return jax.tree.unflatten(treedef, leaves)


# Bounds on the setups an engine keeps: their number, and the bytes of their
# arrays and keys.
_MAX_SETUPS, _MAX_SETUP_BYTES = 64, 1 << 26
_SETUPS_LOCK = threading.Lock()


def _setup_key(pose_stack, n_pad: int, n_blocks: int) -> Optional[tuple]:
    """What the arrays of :class:`_Setup` follow from within one engine, by
    value, or None for a pose whose setup is not kept."""
    if get_opaque_trace_state() != _NO_TRACE:
        return None  # arrays made under a trace belong to it
    arrays = [
        pose_stack.block_type_ind, pose_stack.block_coord_offset,
        pose_stack.inter_residue_connections, pose_stack.inter_block_bondsep,
    ]  # fmt: skip
    functions = ()
    constraints = pose_stack.constraint_set
    if constraints is not None:
        functions = tuple(map(id, constraints.constraint_functions))
        arrays += [x for x in vars(constraints).values() if hasattr(x, "shape")]
    arrays = map(np.asarray, arrays)
    return (
        # the setup holds the objects, which keeps their ids their own
        id(pose_stack.packed_block_types), id(pose_stack.split_block_mapping), functions,
        pose_stack.coords.shape, pose_stack.coords.dtype, n_pad, n_blocks,
        jax.config.jax_enable_x64, jax.config.jax_default_device, jax.default_backend(),
        take.use_tables(), tuple((x.shape, x.dtype.str, x.tobytes()) for x in arrays),
    )  # fmt: skip


def _known_setup(engine: _Engine, key: Optional[tuple]) -> Optional[_Setup]:
    """The setup kept under ``key``, which becomes the one used last."""
    with _SETUPS_LOCK:
        setup = engine.setups.pop(key, None)
        if setup is not None:
            engine.setups[key] = setup
        return setup


def _keep_setup(engine: _Engine, key: Optional[tuple], setup: _Setup) -> None:
    """Keep ``setup`` under ``key``, and within the bounds drop those used
    longest ago."""
    if key is None:
        return
    setup.count(key)
    with _SETUPS_LOCK:
        kept = engine.setups
        kept.pop(key, None)
        if setup.n_bytes > _MAX_SETUP_BYTES:
            return
        kept[key] = setup
        while len(kept) > _MAX_SETUPS or sum(s.n_bytes for s in kept.values()) > _MAX_SETUP_BYTES:
            del kept[next(iter(kept))]


def list_reach(dense, skin: float) -> np.ndarray:
    """The search radii :func:`jtmol.nonbonded.device_setup.lists` takes, for
    the ``dense`` setups of a pose and lists with ``skin``."""
    max_ah_dist = float(np.asarray(dense[6].global_params.max_ah_dist))
    bridges = bridge_range(dense[4].defaults, skin)
    return np.concatenate([np.asarray([_FULL_CUTOFF, max_ah_dist]) + skin, bridges])


class FastScorer:
    """Compiled ``coords[K, N, 3] -> energy[K]`` for one topology.

    Build it with :func:`fast_scorer`, outside a trace: its lists follow from
    concrete coordinates. It can be called inside ``jit``, ``grad`` or ``vmap``.
    Coordinates are ``[K, N, 3]``, or ``[K, N_padded, 3]`` from :meth:`pad`,
    and another atom count is a ValueError. The list holds for the ``K``
    conformations it was built from; :meth:`value_grad_valid` and
    :meth:`is_stale` test ``K`` conformations against them one by one, or one
    against all of them, or all against one. The energy of a
    conformation with a NaN coordinate is NaN. (A score function of a few
    terms can leave the atom out, as it does in the dense form.) No list can
    be built there: :func:`fast_scorer` and :meth:`rebuild` raise a
    ValueError for coordinates that are not finite.

    ``energy_fn(*args, pad(coords))`` is the same energy as a pure function of
    arrays, for callers that compile their own transformation of it (a
    Hessian-vector product, a minimiser step). Passing ``args`` as arguments,
    not through a closure, keeps that compilation shared between structures.
    """

    def __init__(
        self, engine: _Engine, pose_stack, rest_state, n_atoms: int, ref_coords, skin: float,
        weights, floor=None, previous: Optional["FastScorer"] = None,
        setup: Optional[_Setup] = None, as_before: bool = False,
    ):  # fmt: skip
        self._engine, self._pose, self._rest_state = engine, pose_stack, rest_state
        self._setup = previous._setup if previous else setup
        self.n_atoms = int(n_atoms)
        n_pad = pose_stack.coords.shape[1]
        ref = np.asarray(ref_coords)
        n_conf = ref.shape[0] if ref.ndim else 0
        self._shapes = ((n_conf, self.n_atoms, 3), (n_conf, n_pad, 3))
        if not n_conf:
            raise ValueError("a scorer needs at least one conformation")
        self._check(ref)
        # a copy: a device array can share the memory of the caller's
        ref = np.array(ref[:, : self.n_atoms])
        if not np.isfinite(ref).all():
            raise ValueError("a neighbour list cannot be built at a coordinate that is not finite")
        self._ref = jax.device_put(ref)
        self.skin = float(skin)

        pad_xyz = _tail(n_pad - self.n_atoms, ref.dtype)
        self._pad_xyz = jax.device_put(pad_xyz)
        # in the precision of the device, which without x64 is not that of ``ref``
        self._pad_host = pad_xyz.astype(self._pad_xyz.dtype)

        padded_ref = np.concatenate(
            [ref, np.broadcast_to(pad_xyz, (ref.shape[0],) + pad_xyz.shape)], axis=1
        )
        self._padded_ref = jax.device_put(padded_ref)
        # The margin covers float32 rounding of the displacement test and of
        # the pair distances in the energy, each about 1e-6 Å, so that a passed
        # test implies every pair the energy sees inside a cutoff is listed.
        self._limit2 = np.asarray((0.5 * self.skin) ** 2 * (1.0 - 1e-4), dtype=ref.dtype)
        # the padded length of each neighbour list, and the length it needs if
        # the device built the lists
        self.sizes: dict = {}
        self.needs: Optional[dict] = None
        # what the device builder takes besides the coordinates
        self._topo = previous._topo if previous else None
        n_conf = ref.shape[0]
        if previous:
            built = previous._lists_on_device(self._padded_ref, floor)
        else:
            if setup.dense is None:
                with _in_memory_of(setup.on_host):
                    setup.dense = s2_dense(pose_stack, engine.param_db)
            built = self._lists_again(np.isfinite(ref).all(), as_before)
        if built is None:
            built = self._lists_on_host(padded_ref, floor)
        arrays, self.sizes, self.needs = built
        if floor is None and n_pad > self.n_atoms:
            kept = {
                (n_conf, self.skin): self._setup.lists,
                (n_pad, n_conf, self.skin): engine.lists,
            }
            with _SETUPS_LOCK:
                for key, lists in kept.items():
                    lists.pop(key, None)
                    lists[key] = dict(self.sizes)
                    if len(lists) > (8 if lists is self._setup.lists else 64):
                        del lists[next(iter(lists))]
        self.args = (pose_stack, rest_state, arrays, weights)
        # the weights as set_weights put them on the device, None until it has
        self._weights = previous._weights if previous and weights is previous.args[3] else None
        self.energy_fn = engine.energy_fn
        self._packed_args, self._is_prepared = None, False

    @property
    def _dense(self):
        return self._setup.dense

    def device_topology(self):
        """``(tables, topo, reach)``, the arguments of
        :func:`jtmol.nonbonded.device_setup.lists` that every list of this
        pose shares, or None for a pose whose lists the host builds: a
        scorer without padding, a pose without a hydrogen bond in range,
        which has no list of them to size, and a pose of more than
        ``device_setup.MAX_ATOMS`` padded atoms."""
        n_pad = self._pose.coords.shape[1]
        if "hb" not in self.sizes or n_pad > device_setup.MAX_ATOMS:
            return None
        if self._topo is None:
            arrays = self.args[2]
            own = {}
            if "pairs" in arrays["lj"]:
                # every list of the pose reads the tables of the first one
                own = {f"pair_{k}": arrays[k]["pairs"] for k in ("lj", "lk")}
            self._topo = self._topology(own)
        return self._topo

    def _topology(self, pairs: dict, ran_only=False) -> Optional[tuple]:
        """:meth:`device_topology` with the tables ``pairs`` of the constants
        of a pair in place of those of the palette. With ``ran_only`` None if
        that compiles a program."""
        setup = self._setup
        if setup.topo is None:
            hbond = setup.dense[6]
            n_pad = self._pose.coords.shape[1]
            cap = _cap(n_pad, 0)
            sizes = (
                n_pad,
                cap("don", hbond.atom_params.donor_H_atom.shape[1]),
                cap("acc", hbond.atom_params.acceptor_atom.shape[1]),
            )
            pose = {
                "block_type_ind": np.asarray(self._pose.block_type_ind)[0],
                "block_coord_offset": np.asarray(self._pose.block_coord_offset)[0],
                "conn_sep": np.asarray(self._pose.inter_block_bondsep)[0],
            }
            with jax.core.eval_context():  # kept, so not tracers
                tables = device_setup.palette_tables(
                    self._pose.packed_block_types, self._engine.param_db
                )
                args = tables, pose, device_setup.hbond_sites(hbond, *sizes[1:])
                program = device_setup.topology_program(sizes)
                if ran_only and not program.has_run(*args):
                    return None
                setup.topo = tables, program(*args)[0]
            setup.n_bytes += _n_bytes(setup.topo[1])
        tables, topo = setup.topo
        return {**tables, **pairs}, topo, list_reach(setup.dense, self.skin)

    def list_cap(self, floor: Optional[dict] = None):
        """``cap(name, count)``: the padded length the size grid gives the
        list ``name`` of this pose for ``count`` entries, no less than its
        length in ``floor``."""
        return _cap(
            self._pose.coords.shape[1],
            self._pose.block_type_ind.shape[1],
            floor,
            static=self.skin <= STATIC_SKIN,
            many=self._ref.shape[0] >= _MANY,
        )

    def _lists_on_device(self, padded_ref, floor: Optional[dict]):
        """``(arrays, sizes, needs)`` of the lists at ``padded_ref`` from
        compiled calls, with the length each list needs, or None for a pose
        whose lists the host builds (see :meth:`device_topology`).

        The lists keep the padded lengths of this scorer, or with ``floor``
        take those a first list of the pose would have, raised to ``floor``.
        A list that needs more is built again at the length the size grid
        gives its count.
        """
        if self.device_topology() is None:
            return None
        cap = self.list_cap(floor)
        sizes = dict(self.sizes) if floor is None else {name: cap(name, 0) for name in self.sizes}
        return self._compiled_lists(padded_ref, sizes, cap, "idx" in self.args[2]["lj"])

    def _compiled_lists(self, padded_ref, sizes: dict, cap, with_tables: bool, ran_only=False):
        """The result of :meth:`_lists_on_device` for lists of the lengths
        ``sizes`` or, where they need more, of those of ``cap``; None for
        lists that do not fit after three passes and, with ``ran_only``, for
        lengths the device builder is not compiled for."""
        names = sorted(sizes)
        args = (*self._topo[:2], padded_ref, np.int32(self.n_atoms), self._topo[2])
        # A second pass serves a list that outgrew its length, a third the
        # tables of a list the first pass cut short.
        for _ in range(3):
            program = device_setup.lists_program(tuple(sorted(sizes.items())), with_tables)
            if ran_only and not program.has_run(*args):
                return None
            arrays, needs = program(*args)
            needs = dict(zip(names, np.asarray(needs).tolist()))
            if all(needs[name] <= sizes[name] for name in names):
                return arrays, sizes, needs
            sizes = {name: max(sizes[name], cap(name, needs[name])) for name in names}
        return None

    def _lists_on_host(self, padded_ref, floor: Optional[dict]):
        """``(arrays, sizes, None)`` of the lists at ``padded_ref`` from the
        host builder."""
        setup, engine, n_pad = self._setup, self._engine, padded_ref.shape[1]
        sizes: dict = {}
        with _in_memory_of(setup.on_host):
            bundle = setup_s2(
                self._pose, padded_ref, engine.param_db, skin=self.skin, dense=setup.dense
            )
            engine.bind(bundle)
            if n_pad > self.n_atoms:
                cap = _cap(
                    n_pad,
                    self._pose.block_type_ind.shape[1],
                    floor,
                    sizes,
                    static=self.skin <= STATIC_SKIN,
                    many=padded_ref.shape[0] >= _MANY,
                )
                arrays = s2_arrays(bundle, n_real=self.n_atoms, cap=cap)
            else:
                arrays = s2_arrays(bundle)
        if setup.on_host:
            # Every list reads one copy of the tables of constants.
            has_tables = "pairs" in arrays["lj"]
            for name in ("lj", "lk") if has_tables else ():
                del arrays[name]["pairs"]
            arrays = _to_device(arrays)
            if has_tables:
                for name, x in engine.pair_tables(self._pose.packed_block_types).items():
                    arrays[name]["pairs"] = x
        return arrays, sizes, None

    def _lists_again(self, finite: bool, as_before: bool):
        """The result of :meth:`_lists_on_device` where the programs for that
        are compiled, or None.

        The lists are those of the host, at the lengths the host gives them.
        With ``as_before`` they keep the lengths of the last lists of as many
        conformations, or outgrow them, and the program is compiled if need
        be.
        """
        setup, engine, cap = self._setup, self._engine, self.list_cap()
        n_conf, n_pad, _ = self._padded_ref.shape
        sizes = setup.lists.get((n_conf, self.skin))
        sizes = dict(sizes or engine.lists.get((n_pad, n_conf, self.skin), {}))
        if "hb" not in sizes or not finite or engine._pair_fn is None:
            return None
        # A list without padding is built on the host, and so is everything
        # that belongs to a trace.
        if n_pad == self.n_atoms or get_opaque_trace_state() != _NO_TRACE:
            return None
        tables = take.use_tables()
        pairs = engine.pair_tables(self._pose.packed_block_types) if tables else {}
        self._topo = self._topology({f"pair_{k}": x for k, x in pairs.items()}, ran_only=True)
        # The host does not read palette tables made in another precision.
        if self._topo is None or self._topo[0]["hb_ahd"].dtype != jnp.result_type(float):
            return None
        build = lambda sizes: self._compiled_lists(
            self._padded_ref, sizes, cap, tables, not as_before
        )
        built = build(sizes)
        if built is not None and not as_before:
            own = {name: cap(name, need) for name, need in built[2].items()}
            if own != built[1]:
                built = build(own)
        # The host gives a pose without a hydrogen bond no list of them.
        return built if built is not None and built[2]["hb"] else None

    def set_weights(self, sfxn: ScoreFunction) -> None:
        """Take the weights of ``sfxn``, which must weight the score types this
        scorer was built with and have its options. The compiled code is kept."""
        types = self._engine.types
        if _weighted_types(sfxn) != types:
            raise ValueError("the score function weights a different set of score types")
        if _options(sfxn) != self._engine.options:
            raise ValueError("the score function has other options")
        weights = np.asarray([sfxn.weights[st] for st in types], dtype=self._ref.dtype)
        # A copy to the device costs as much as a small compiled call, and a
        # minimizer sets the weights before every evaluation.
        if self._weights is None or not np.array_equal(weights, self._weights):
            self.args = self.args[:3] + (jax.device_put(weights),)
            self._weights = weights

    def packed(self) -> tuple:
        """``(layout, arrays)``: the pose, the term states and the lists as
        the compiled functions of the engine take them, made at the first
        call and kept."""
        if self._packed_args is None:
            with jax.core.eval_context():  # kept, so not a tracer
                self._packed_args = _pack(self.prepared()[:3], self._engine.layouts)
        return self._packed_args

    def prepared(self) -> tuple:
        """``args`` with the pair lists prepared for many evaluations, for a
        caller that compiles its own loop over ``energy_fn``. They take the
        place of the lists in ``args``."""
        if not self._is_prepared:
            with jax.core.eval_context():  # kept, so not a tracer
                lists = self._engine.prepare(self.args[2])
            self.args, self._is_prepared = (*self.args[:2], lists, self.args[3]), True
        return self.args

    def _check(self, coords, against_list: bool = False) -> None:
        """Refuse coordinates of another atom count, which would be scored with
        the padding atoms in the place of atoms, or of atoms beyond the list.
        ``against_list`` refuses a number of conformations that cannot be
        tested against the conformations the list was built from."""
        shape = np.shape(coords)
        (n_conf, n_atoms, _), (_, n_pad, _) = self._shapes
        if len(shape) != 3 or shape[0] < 1 or shape[1:] not in ((n_atoms, 3), (n_pad, 3)):
            padded = "" if n_pad == n_atoms else f" or [K, {n_pad}, 3] from pad"
            raise ValueError(
                f"coordinates of shape {list(shape)}: the scorer was built for "
                f"[K, {n_atoms}, 3]{padded}, K >= 1"
            )
        if against_list and shape[0] not in (n_conf, 1) and n_conf != 1:
            raise ValueError(
                f"{shape[0]} conformations: the list was built from {n_conf}, and is tested "
                f"against {n_conf} conformations or one"
            )

    def _padded(self, coords):
        """:meth:`pad` that leaves host coordinates on the host, for a
        compiled call to take there."""
        host = not isinstance(coords, jax.Array) or _on_host(coords)
        theirs = host and not isinstance(coords, jax.Array)
        if host:
            coords = np.asarray(coords, dtype=self._pad_host.dtype)
        if coords.shape[1] == self._pose.coords.shape[1]:  # the padding atoms are there
            if theirs:
                # The compiled call may read it after it returns, when the
                # caller may have written to it.
                return np.array(coords)
            same = host or coords.dtype == self._pad_xyz.dtype
            return coords if same else coords.astype(self._pad_xyz.dtype)
        if host:
            tail = np.broadcast_to(self._pad_host, (coords.shape[0],) + self._pad_host.shape)
            return np.concatenate([coords, tail], axis=1)
        return _pad_rows(coords, self._pad_xyz)

    def _taken(self, coords):
        """``coords`` in the form the compiled functions of the engine get.

        The program that every atom count of a size cell shares takes padded
        coordinates. Appending the padding atoms and cutting them off the
        gradient are two compiled calls more, and off the CPU a call costs
        about as much as the energy of a small structure. The first atom
        count an engine scores with a layout therefore goes to a program of
        its own, which does both inside. One structure compiles no more than
        it would with the shared program, and several structures of a cell
        compile the shared one once. With the compile cache on every atom
        count takes the shared program, which other processes read back.
        :meth:`value_grad_valid`, which the minimizers call for one structure
        after another, takes it as well.
        """
        if (
            isinstance(coords, (jax.Array, np.ndarray))
            and not isinstance(coords, jax.core.Tracer)
            and coords.shape[1] == self.n_atoms
            and coords.dtype == self._pad_host.dtype
            and jax.default_backend() != "cpu"
            and cache._dir is None
            and self._engine.first.setdefault(self.packed()[0], self.n_atoms) == self.n_atoms
        ):
            # The compiled call may read a host array after it returns.
            return coords if isinstance(coords, jax.Array) else np.array(coords)
        return self._padded(coords)

    def pad(self, coords) -> jax.Array:
        """``coords`` ``[K, N, 3]`` followed by the padding atoms.

        The compiled energy shared by the structures of a size cell reads
        coordinates in this form. On an accelerator a call with coordinates
        ``[K, N, 3]`` runs a program of their own for the first structure of
        a cell. For the others, and with the compile cache on, it appends
        the padding atoms in a compiled call of its own, which adds about a
        quarter to the energy call of one small structure, and cuts them off
        the gradient in another. Coordinates padded once are scored as they
        are, and their gradient comes back at their shape, zero on the
        padding atoms.
        """
        self._check(coords)
        padded = self._padded(coords)
        return jax.device_put(padded) if isinstance(padded, np.ndarray) else padded

    def _unpad(self, grad, coords):
        """``grad`` at the shape of ``coords``, the coordinates it was asked for."""
        if np.shape(coords)[1] == grad.shape[1]:
            return jax.device_put(grad) if isinstance(grad, np.ndarray) else grad
        if _on_host(grad):
            return jax.device_put(np.asarray(grad)[:, : self.n_atoms])
        return _first_rows(grad, self.n_atoms)

    def _each(self, name: str, coords, ref=None, *rest) -> Optional[list]:
        """The results of the compiled function ``name`` of the engine for
        padded ``coords`` cut into calls that run side by side, as host
        arrays, or None where one call takes all the conformations: off the
        CPU, under a trace, and with one conformation or one thread.

        A call takes as many conformations as leave every thread one call,
        one each while there are no more conformations than threads. A
        shorter last call compiles once more. ``ref`` holds a row per
        conformation as well, and ``rest`` the arguments after it.
        """
        n = coords.shape[0]
        size = -(-n // _WORKERS)
        if size >= n or not _on_host(coords):
            return None
        fn, packed, weights = getattr(self._engine, name), self.packed(), self.args[3]
        # one reference is that of every conformation
        rows = [coords] if ref is None else [coords, np.broadcast_to(ref, coords.shape)]

        def one(start):
            out = fn(*packed, weights, *(x[start : start + size] for x in rows), *rest)
            return jax.tree.map(np.asarray, out)

        key = lambda start: (name, packed[0], coords[start : start + size].shape, coords.dtype)
        return side_by_side(one, range(0, n, size), self._engine.started, key)

    def __call__(self, coords) -> jax.Array:
        """Weighted total energy of each conformation, shape ``[K]``.

        ``coords`` is ``[K, N, 3]`` or, from :meth:`pad`, ``[K, N_padded, 3]``.
        """
        self._check(coords)
        taken = self._taken(coords)
        each = self._each("energy", taken)
        if each is not None:
            return jax.device_put(np.concatenate(each))
        return self._engine.energy(*self.packed(), self.args[3], taken)

    def value_and_grad(self, coords) -> tuple[jax.Array, jax.Array]:
        """Summed energy over the K conformations and its gradient, which
        has the shape of ``coords``: ``[K, N, 3]`` or, for coordinates from
        :meth:`pad`, ``[K, N_padded, 3]``."""
        self._check(coords)
        taken = self._taken(coords)
        each = self._each("value_and_grad", taken)
        if each is not None:
            values, grads = zip(*each)
            return jax.device_put(np.sum(values)), self._unpad(np.concatenate(grads), coords)
        value, grad = self._engine.value_and_grad(*self.packed(), self.args[3], taken)
        return value, self._unpad(grad, coords)

    def value_grad_valid(self, coords) -> tuple[jax.Array, jax.Array, bool]:
        """Energies ``[K]``, the gradient of their sum at the shape of
        ``coords`` and whether the list still holds at ``coords``, from one
        compiled call.

        The energies are the dense ones only where the flag is True; see
        :meth:`rebuild`.
        """
        self._check(coords, against_list=True)
        padded = self._padded(coords)
        each = self._each("value_grad_valid", padded, self._padded_ref, self._limit2)
        if each is not None:
            energies, grads, valid = zip(*each)
            energy = jax.device_put(np.concatenate(energies))
            return energy, self._unpad(np.concatenate(grads), coords), bool(np.all(valid))
        energy, grad, valid = self._engine.value_grad_valid(
            *self.packed(), self.args[3], padded, self._padded_ref, self._limit2
        )
        return energy, self._unpad(grad, coords), bool(valid)

    @property
    def list_range(self) -> tuple[jax.Array, jax.Array]:
        """``(reference, limit)``: the list holds at padded coordinates while
        every real atom is closer to ``reference`` ``[K, N_padded, 3]`` than
        ``sqrt(limit)``. The test :meth:`value_grad_valid` makes, for a caller
        that compiles its own."""
        return self._padded_ref, self._limit2

    def derived(self, key, build):
        """``build(energy_fn)``, made once per ``key`` and kept with the compiled
        energy, so that every structure scored with the same database, score
        types and options shares what ``build`` compiles."""
        cache = self._engine.derived
        with _DERIVED_LOCK:  # threads minimizing the poses of a stack share it
            if key not in cache:
                cache[key] = build(self._engine.energy_fn)
            return cache[key]

    def is_stale(self, coords) -> bool:
        """True once any atom has moved more than ``skin / 2`` since
        construction, or has a NaN coordinate."""
        self._check(coords, against_list=True)
        moved = jnp.linalg.norm(jnp.asarray(coords)[:, : self.n_atoms] - self._ref, axis=-1)
        return not bool(jnp.max(moved) <= 0.5 * self.skin)

    def rebuild(self, coords, floor: Optional[dict] = None) -> "FastScorer":
        """A scorer for the same pose with its neighbour list built at ``coords``.

        It reuses the compiled code of this one as long as the new lists fit
        the same padded sizes. A scorer built with ``exact_shapes`` has no
        spare room, so its rebuilt list compiles again.

        ``floor`` maps list names to padded lengths the new lists are to
        have at least, as ``sizes`` of another scorer reports them. Scorers
        of different structures brought to common sizes that way have arrays
        of equal shapes and can be stacked.

        The lists are built on the device, in one compiled call when they
        fit the padded lengths of this scorer, or with ``floor`` the lengths
        a first list of the pose would have, raised to ``floor``. The host
        builds them for a scorer with ``exact_shapes``, a pose with no
        hydrogen bond in range or more atoms than the device builder takes,
        and lists that still do not fit after three passes.
        """
        coords = _concrete(coords)
        with jax.core.eval_context():  # what it makes is kept beyond a trace
            return FastScorer(
                self._engine, self._pose, self._rest_state, self.n_atoms, coords, self.skin,
                self.args[3], floor, self,
            )  # fmt: skip


def _concrete(coords) -> np.ndarray:
    """``coords`` on the host, which a list is built from."""
    if isinstance(coords, jax.core.Tracer):
        raise ValueError(
            "a neighbour list is built from concrete coordinates: build the scorer outside "
            "jit, grad or vmap, and call it inside with traced coordinates"
        )
    return np.asarray(coords)


def fast_scorer(
    pose_stack: Any,
    coords: Optional[Any] = None,
    sfxn: Optional[ScoreFunction] = None,
    *,
    skin: float = 1.0,
    exact_shapes: bool = False,
    n_pad: Optional[int] = None,
) -> FastScorer:
    """Build a neighbour-list scorer for conformations of one pose.

    Parameters
    ----------
    pose_stack
        A single-pose stack that supplies the topology.
    coords
        ``[K, N, 3]`` conformations to build the neighbour list from. The
        scorer then accepts batches of exactly ``K``. Defaults to
        ``pose_stack.coords``, which gives ``K = 1``.
    sfxn
        Source of the weights and the parameter database. Defaults to
        :func:`jtmol.beta2016_score_function`. Pair-term options that live on
        the dense terms, such as ``soft_core_rep``, are not carried over.
    skin
        Extra distance in Å kept on the list beyond each term's cutoff. A
        larger skin tolerates more motion before the scorer goes stale and
        costs more pairs per call. ``STATIC_SKIN`` gives a scorer for the
        build coordinates alone, with lists a third shorter.
    exact_shapes
        Give every array the size this structure and this list need, with no
        padding. Each call then does no work on padding entries, and the
        compiled code is specific to these sizes: another structure, or a
        list rebuilt after the atoms moved, compiles again. Worth it only
        for many calls on one list. The default pads to shared sizes.
    n_pad
        Padded atom count, a size of :func:`bucket` no smaller than the
        structure's own. Structures built with one value have arrays of
        equal shapes, which :func:`jtmol.batch_scorer` stacks. The default
        is the structure's own size.

    Returns
    -------
    FastScorer
        Its energies match ``sfxn(pose_stack, coords_override=...)`` to
        floating-point reduction order while ``is_stale`` is False.
    """
    if sfxn is None:
        from jtmol.score import beta2016_score_function

        sfxn = beta2016_score_function()
    unsupported = supports(sfxn)
    if unsupported:
        raise NotImplementedError(f"fast_scorer does not support {unsupported}")
    if coords is None:
        coords = pose_stack.coords
    return _scorer(pose_stack, _concrete(coords), sfxn, skin, exact_shapes, n_pad)


def known_scorer(pose_stack: Any, coords, sfxn: ScoreFunction, skin: float):
    """A scorer of a pose whose topology the device has built lists of before
    for as many conformations as ``coords`` holds, or None. It equals the
    scorer those lists were made by, rebuilt at ``coords``."""
    return _scorer(pose_stack, _concrete(coords), sfxn, skin, only_known=True)


def _scorer(*args, **kwargs):
    """:func:`fast_scorer`, or with ``only_known`` :func:`known_scorer`.

    Under a trace as well the setup runs on concrete arrays: the engine, the
    palette and the setups keep what it makes for later calls.
    """
    with jax.core.eval_context():
        return _set_up(*args, **kwargs)


def _set_up(pose_stack, coords, sfxn, skin, exact_shapes=False, n_pad=None, only_known=False):
    engine = _engine(sfxn)
    n_atoms = pose_stack.coords.shape[1]
    n_blocks = pose_stack.block_type_ind.shape[1]
    if not n_atoms:
        raise ValueError("the pose has no atoms")
    if exact_shapes:
        n_pad = n_atoms
    else:
        least = n_atoms + len(_PAD_XYZ)
        n_pad = n_pad or bucket(least)
        if n_pad < least:
            raise ValueError(f"n_pad is {n_pad} and the structure needs {least}")
        n_blocks = _cap(n_pad, 0)("block", n_blocks)
    weights = np.asarray([sfxn.weights[st] for st in engine.types], dtype=coords.dtype)
    new = functools.partial(
        FastScorer, engine, n_atoms=n_atoms, ref_coords=coords, skin=skin,
        weights=jax.device_put(weights), as_before=only_known,
    )  # fmt: skip

    key = _setup_key(pose_stack, n_pad, n_blocks)
    setup = _known_setup(engine, key)
    if setup is not None:
        if only_known and (setup.topo is None or (len(coords), float(skin)) not in setup.lists):
            return None
        pose = setup.pose_at(pose_stack.coords)
        return new(pose_stack=pose, rest_state=setup.rest_copy(), setup=setup)
    if only_known:
        return None
    on_host = _set_up_on_host(engine, key, pose_stack.packed_block_types)
    with _in_memory_of(on_host):
        padded = _pad_pose_stack(pose_stack, n_pad, n_blocks)
        rest_state = engine.rest.setup_for_pose_stack(padded)
        cap = None if exact_shapes else _cap(n_pad, n_blocks)
        if not exact_shapes:
            rest_state = _pad_rest_state(rest_state, cap)
        rest_state = engine.rest_arguments(padded, rest_state, cap)
        # The constraint term has read the set by now. It is static data of
        # the pose stack and would take part in the compilation cache key.
        padded = padded.replace(constraint_set=None)
    if on_host:
        padded, rest_state = _to_device((padded, rest_state))
    setup = _Setup(padded, rest_state, pose_stack.constraint_set, on_host)
    made = new(pose_stack=padded, rest_state=setup.rest_copy(), setup=setup)
    _keep_setup(engine, key, setup)
    return made
