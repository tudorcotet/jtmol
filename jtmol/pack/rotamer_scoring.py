"""One-body and two-body rotamer energies from the full score function.

The counterpart of ``ScoreFunction.render_rotamer_scoring_module`` in tmol.
For a rotamer set it returns, per score type, an energy for every rotamer
(``one_body``) and for every pair of rotamers on different blocks that
interact (``two_body``), with upstream's assignment of each energy:

* a rotamer's own atoms: its one-body energy;
* atoms of two rotamers on different blocks: their two-body energy;
* backbone-torsion terms (rama, omega) of a block: the two-body energy of
  that block and its upper neighbour, with the lower neighbour's atoms taken
  from that block's first rotamer;
* dunbrack: one-body, with phi and psi closed by the neighbours' first
  rotamers.

Nothing here re-implements a potential. The energies come from the score
function's own terms, evaluated on small poses cut out of the rotamer set
(:class:`_Stack`), and those of the atom-pair terms from their potentials on
tiles of unique atoms (:mod:`jtmol.pack.site_tiles`).

Compilation is shared between rotamer sets. Every evaluation runs in a
compiled function (:func:`_compiled`) that takes its index and parameter
arrays as arguments, and no array shape follows from the size of the rotamer
set: poses are fed in chunks of one size on a CPU and in one call of a padded
length on an accelerator, and the lists a term keeps per pose are padded to a
length from :func:`~jtmol.pack.padding.padded_size`. A term's setup, which is
plain Python per pose, runs on one pose per distinct combination of block
types and connections, not on one per rotamer.

The chunks of a compiled function run on a pool of threads; they leave the
interpreter lock while they work. An accelerator keeps the energies until the
annealer has read them.
"""

from __future__ import annotations

import collections
from functools import partial
from types import SimpleNamespace
from typing import Any, Callable, Optional

import attr
import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse

from jtmol.nonbonded.full_score import _POOL, _pad_rest_state, for_threads
from jtmol.pack.padding import index_type, padded_size
from jtmol.pack.rotamer.kinforest import atoms_below, rotamer_kinforest
from jtmol.pose.pose_stack import PoseStack
from jtmol.score.score_function import ScoreFunctionState
from jtmol.score.score_types import ScoreType
from jtmol.types import as_jnp


@attr.s(auto_attribs=True, frozen=True, slots=True)
class RotamerEnergies:
    """Unweighted rotamer energies per score type.

    ``one_body[st]`` is ``float64[n_rotamers]``. ``two_body[st]`` is a sparse
    ``[n_rotamers, n_rotamers]`` matrix holding each interacting pair once, at
    ``[i, j]`` with ``i`` on the lower-numbered block.
    """

    one_body: dict
    two_body: dict

    def weighted(self, weights: dict):
        """Weighted sums over score types: ``(one_body, two_body)``."""
        n = next(iter(self.one_body.values())).shape[0]
        e1 = np.zeros(n)
        e2 = sparse.csr_matrix((n, n))
        for st, w in weights.items():
            if w == 0.0:
                continue
            if st in self.one_body:
                e1 = e1 + w * self.one_body[st]
            if st in self.two_body:
                e2 = e2 + w * self.two_body[st]
        return e1, e2.tocsr()


# --------------------------------------------------------------------------- #
# Compiled functions shared between calls.                                     #
# --------------------------------------------------------------------------- #

# Times each compiled function was traced, by (function, term class).
n_traces: collections.Counter = collections.Counter()
# Every database, and every list of options, brings functions of its own.
_COMPILED: dict = {}
_MOST_COMPILED = 256


# Keys of :func:`_map_chunks` whose code is compiled.
_WARM: set = set()
_MOST_WARM = 4096


def _map_chunks(fn: Callable, chunks, key: Any) -> Callable:
    """Start ``fn(*chunk)`` for every chunk on threads.

    Returns the function that waits for the results and lists them in the
    order of the chunks, so the caller can prepare other work meanwhile.
    ``key`` names the compiled code ``fn`` runs and the shapes it runs on.
    The first chunk of a new key runs alone, so that the code compiles once.
    """
    chunks = list(chunks)
    done = []
    if chunks and key not in _WARM:
        done = [fn(*chunks[0])]
        if len(_WARM) >= _MOST_WARM:
            _WARM.clear()
        _WARM.add(key)
    on_thread = for_threads(fn)
    futures = [_POOL.submit(on_thread, *chunk) for chunk in chunks[len(done) :]]
    return lambda: done + [future.result() for future in futures]


# Multipliers that mix the columns of a row into one number.
_MIX = np.random.default_rng(0).integers(1, 2**63, size=4096, dtype=np.uint64) | np.uint64(1)


def _distinct_rows(rows: np.ndarray) -> tuple:
    """``(first, inverse)`` of the distinct rows of an integer array.

    As ``np.unique(rows, axis=0, return_index=True, return_inverse=True)``,
    except that the distinct rows are ordered by their first column only.
    Rows are compared by a mixture of their columns, which is checked.
    """
    narrow = rows.dtype == np.int32 and rows.shape[1] % 2 == 0
    rows = np.ascontiguousarray(rows, dtype=np.int32 if narrow else np.int64)
    if rows.shape[1] <= len(_MIX) and len(rows):
        words = rows.view(np.uint64)  # two 32-bit columns, or one of 64 bits
        mixed = words @ _MIX[: words.shape[1]]
        lead = rows[:, 0].astype(np.int64)
        if lead.min() >= 0 and lead.max() < 1 << 20:
            mixed = (mixed >> np.uint64(20)) | (lead.astype(np.uint64) << np.uint64(44))
            order = np.argsort(mixed)
            new = np.ones(len(rows), dtype=bool)
            new[1:] = mixed[order][1:] != mixed[order][:-1]
            first = order[new]
            inverse = np.empty(len(rows), dtype=np.int64)
            inverse[order] = np.cumsum(new) - 1
            if np.array_equal(words[first[inverse]], words):
                return first, inverse
    _, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    return first, inverse.reshape(-1)


def _chunks(n: int, size: int):
    """``(indices, count)`` covering ``range(n)`` in pieces of ``size`` indices.

    The last piece is filled up with copies of its first index, so every
    piece has the same shape; ``count`` says how many of its indices are real.
    """
    for start in range(0, n, size):
        idx = np.arange(start, start + size)
        idx[idx >= n] = start
        yield idx, min(size, n - start)


def _options(term: Any) -> tuple:
    """What tells terms apart that evaluate differently: the class, the
    database and the scalar options."""
    options = tuple(
        sorted(
            (k, v)
            for k, v in vars(term).items()
            if isinstance(v, (bool, int, float, str, type(None)))
        )
    )
    return type(term), id(term.param_db), options


def _identity(*terms: Any) -> tuple:
    """What names the states of some terms: the precision, the terms, and their
    options, which ``ScoreFunction.set_options`` changes in place."""
    return jax.config.jax_enable_x64, *(
        (id(term), _options(term), repr(getattr(term, "_ref_weights", None))) for term in terms
    )


def _compiled_for(key: tuple, build: Callable, keep: Any = None, donated: tuple = ()) -> Callable:
    """``jit(build())``, built once for a key, with the memory of the arguments
    ``donated`` given away.

    An entry holds ``keep``, for a key that names an object by its id.
    """
    entry = _COMPILED.get(key)
    if entry is None:
        if len(_COMPILED) >= _MOST_COMPILED:
            _COMPILED.clear()
            _WARM.clear()  # its keys hold compiled functions
        fn = build()

        def counted(*args):
            n_traces[key[0], key[1].__name__ if isinstance(key[1], type) else key[1]] += 1
            return fn(*args)

        entry = _COMPILED[key] = jax.jit(counted, donate_argnums=donated), keep
    return entry[0]


def _compiled(term: Any, name: str, build: Callable) -> Callable:
    """``jit(build(term))``, built once for all terms that evaluate alike, so
    that a second score function runs what the first compiled."""
    return _compiled_for((name, *_options(term)), lambda: build(term), term)


# --------------------------------------------------------------------------- #
# Poses cut out of a rotamer set.                                              #
# --------------------------------------------------------------------------- #


@attr.s(auto_attribs=True, frozen=True, slots=True)
class _Stack:
    """Small poses made of rotamers.

    Most of the poses differ only in coordinates, and a term's setup reads no
    coordinate. ``topo`` holds one pose per distinct combination of block
    types and connections, with every atom at the origin, and each pose
    names its row there. ``topo`` is padded with copies of its first pose to
    a length from :func:`padded_size`.
    """

    kind: str  # names the lengths it is padded to
    topo: PoseStack
    index: np.ndarray  # int[n], row of ``topo`` for each pose
    rots: np.ndarray  # int32[n, k], the rotamers of each pose, -1 for none
    # Of the rotamer set: float32[n_rots, width, 3] and int32[n_rots], padded.
    xyz: jax.Array
    n_atoms: jax.Array

    def chunk(self, idx: np.ndarray) -> tuple:
        """What :func:`_pose_coords` reads of the poses ``idx``."""
        return self.xyz, self.n_atoms, self.rots[idx]

    def shape(self) -> tuple:
        return (self.rots.shape[1], *self.xyz.shape)

    def pose_stack(self) -> PoseStack:
        """The poses written out one by one, for a term that needs them so."""
        t = self.topo
        return PoseStack.from_components(
            t.packed_block_types,
            np.asarray(_pose_coords(*self.chunk(np.arange(len(self.index))))),
            np.asarray(t.block_type_ind)[self.index],
            np.asarray(t.inter_residue_connections)[self.index],
            np.asarray(t.inter_block_bondsep)[self.index],
        )


def _pose_coords(xyz, n_atoms, rots) -> jax.Array:
    """Coordinates ``[n, k * width, 3]`` of poses of the rotamers ``rots[n, k]``,
    the atoms of one after those of another."""
    n, k = rots.shape
    width = xyz.shape[1]
    count = jnp.where(rots >= 0, n_atoms[rots], 0)
    start = jnp.cumsum(count, axis=1) - count
    out = jnp.zeros((n, k * width, 3), dtype=xyz.dtype)
    atom, row = jnp.arange(width), jnp.arange(n)[:, None]
    for slot in range(k):
        to = jnp.where(atom < count[:, slot, None], start[:, slot, None] + atom, k * width)
        out = out.at[row, to].set(xyz[rots[:, slot]], mode="drop")
    return out


# The ``topo`` of :func:`_cut` by content, and the states of terms on them. A
# relax packs the same blocks at every stage, and a term's setup reads the
# block types and connections only. An entry holds what its key names. The
# preparation of the other terms reads and clears these on a thread of its own,
# so an entry is read once and not looked up again.
_TOPOS: dict = {}
_STATES: dict = {}


def _padded(state: Any) -> Any:
    """A term's state with the lists whose length follows from the block
    types present padded with the term's own fill values, so that the state
    of another rotamer set has the same shapes."""
    return _pad_rest_state(ScoreFunctionState(term_states=[state]), padded_size).term_states[0]


def _state(term: Any, topo: PoseStack, padded: bool = False) -> Any:
    """The term's state for a ``topo`` of :func:`_cut`, set up once."""
    key = (_identity(term), id(topo), padded)
    entry = _STATES.get(key)
    if entry is None:
        if len(_STATES) >= 256:  # every new score function brings terms of its own
            _STATES.clear()
        state = term.setup_for_pose_stack(topo)
        if padded:
            # Kept where the compiled functions read it.
            state = jax.tree_util.tree_map(as_jnp, _padded(state))
        entry = _STATES[key] = state, term, topo
    return entry[0]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class _Links:
    """The chemical bonds between the blocks of a pose stack, as numpy arrays."""

    connections: np.ndarray  # inter_residue_connections
    bondsep: np.ndarray  # inter_block_bondsep
    near: np.ndarray  # bool[n_poses, n_blocks, n_blocks], within count-pair range
    near_pairs: tuple  # (pose, lower block, upper block) of those
    bonded_pairs: np.ndarray  # int[n, 3], the same of blocks that share a bond


# By the arrays they were read from, which a packer hands on from pose to pose.
_LINKS: dict = {}


def _links(pose_stack: Any) -> _Links:
    from jtmol.score.common.count_pair import MAX_COUNTPAIR_SEPARATION

    source = pose_stack.inter_residue_connections, pose_stack.inter_block_bondsep
    key = tuple(map(id, source))
    entry = _LINKS.get(key)
    if entry is None:
        if len(_LINKS) >= 16:
            _LINKS.clear()
        connections, bondsep = map(np.asarray, source)
        near = bondsep.min(axis=(-1, -2)) < MAX_COUNTPAIR_SEPARATION
        near |= near.transpose(0, 2, 1)
        n_blocks = near.shape[1]
        pairs = np.nonzero(near & np.triu(np.ones((n_blocks, n_blocks), bool), 1))
        pose, block, conn = np.nonzero(connections[..., 0] >= 0)
        other = connections[pose, block, conn, 0]
        low, high = np.minimum(block, other), np.maximum(block, other)
        bonded = np.unique(np.stack([pose, low, high], axis=1), axis=0)
        bonded = bonded[bonded[:, 1] != bonded[:, 2]]
        entry = _LINKS[key] = _Links(connections, bondsep, near, pairs, bonded), source
    return entry[0]


def _cut(pose_stack: Any, rs: Any, rots: np.ndarray, kind: str) -> _Stack:
    """Poses whose pose ``p`` holds the rotamers ``rots[p]`` and nothing else.

    ``rots`` is ``int[n, k]`` with -1 for an empty slot (empty slots must come
    last in a row). Blocks keep the chemical bonds they have to one another in
    ``pose_stack`` and lose their bonds to blocks left out; bond separations
    between the kept blocks are those of the full pose, so count-pair weights
    are unchanged. Every pose is ``k`` times the largest block type wide.
    """
    pbt = pose_stack.packed_block_types
    all_rots = rots = np.asarray(rots, dtype=np.int64)
    k = rots.shape[1]
    present = rots >= 0
    safe = np.where(present, rots, 0)
    # What a pose's setup reads follows from the blocks and their types.
    of_rot = _global_block(rs, np.arange(rs.n_rotamers_total)) * pbt.n_types
    of_rot = np.where(present, (of_rot + rs.block_type_ind_for_rot)[safe], -1)
    first, index = _distinct_rows(of_rot)
    present, safe = present[first], safe[first]
    types = np.where(present, rs.block_type_ind_for_rot[safe], -1)
    poses, blocks = rs.pose_for_rot[safe], rs.block_ind_for_rot[safe]

    links = _links(pose_stack)
    irc = links.connections[poses, blocks]  # [m,k,C,2]
    other_block, other_conn = irc[..., 0], irc[..., 1]
    # Slot holding the block each connection leads to, if it was kept.
    match = (other_block[:, :, :, None] == blocks[:, None, None, :]) & present[:, None, None, :]
    slot = np.where(match.any(axis=-1), match.argmax(axis=-1), -1)
    kept = present[:, :, None] & (other_block >= 0) & (slot >= 0)
    new_irc = np.stack([np.where(kept, slot, -1), np.where(kept, other_conn, -1)], axis=-1)
    ibs = links.bondsep[poses[:, :, None], blocks[:, :, None], blocks[:, None, :]]

    rows = np.concatenate([types, new_irc.reshape(len(types), -1), ibs.reshape(len(types), -1)], 1)
    first, topo_of = _distinct_rows(rows)
    size = padded_size(f"{kind} topologies", len(first), 32)
    first = np.concatenate([first, np.repeat(first[:1], size - len(first))])
    key = (id(pbt), k, rows[first].tobytes())
    topo = _TOPOS.get(key)
    if topo is None:
        if len(_TOPOS) >= 64:
            _TOPOS.clear()
            _STATES.clear()
        topo = _TOPOS[key] = PoseStack.from_components(
            pbt,
            np.zeros((size, k * pbt.max_n_atoms, 3), dtype=np.float32),
            types[first],
            new_irc[first],
            ibs[first],
        )
    return _Stack(
        kind,
        topo,
        topo_of[index].astype(np.int32),
        all_rots.astype(np.int32),
        *rs.padded(pbt.max_n_atoms),
    )


# Terms whose state lists rows of every pose in one array. Their poses are
# written out and set up one by one.
_FLAT_STATE_TERMS = ("MetalCoordinationEnergyTerm",)
# Which leaves of a term's state hold a row per pose, by (term class, tree).
_PER_POSE: dict = {}


def _per_pose_leaves(term: Any, topo: PoseStack, state: Any) -> tuple:
    """For each leaf of ``state``, whether it holds a row per pose of ``topo``."""
    leaves, tree = jax.tree_util.tree_flatten(state)
    key = (type(term), tree)
    found = _PER_POSE.get(key)
    if found is None:
        if len(_PER_POSE) >= 256:
            _PER_POSE.clear()
        # Set up the same poses with the first one repeated: a leaf that
        # gained a row holds a row per pose, an unchanged one is shared.
        longer = PoseStack.from_components(
            topo.packed_block_types,
            *(
                np.concatenate([np.asarray(a), np.asarray(a)[:1]])
                for a in (
                    topo.coords,
                    topo.block_type_ind,
                    topo.inter_residue_connections,
                    topo.inter_block_bondsep,
                )
            ),
        )
        n = topo.coords.shape[0]
        per_pose = []
        grown = _padded(term.setup_for_pose_stack(longer))
        for a, b in zip(leaves, jax.tree_util.tree_leaves(grown)):
            grew = a.shape[1:] == b.shape[1:] and (a.shape[:1], b.shape[:1]) == ((n,), (n + 1,))
            if not grew and a.shape != b.shape:
                raise NotImplementedError(
                    f"the state of {type(term).__name__} is not laid out per pose"
                )
            per_pose.append(grew)
        found = _PER_POSE[key] = tuple(per_pose)
    return found


def _pose_energies(term: Any, per_pose: tuple) -> Callable:
    def run(state, coords, block_types, rows):
        leaves, tree = jax.tree_util.tree_flatten(state)
        state = tree.unflatten([x[rows] if own else x for x, own in zip(leaves, per_pose)])
        # A term reads the coordinates and, for the reference energies, the
        # block types of a pose stack, and nothing else of it.
        pose = SimpleNamespace(coords=_pose_coords(*coords), block_type_ind=block_types[rows])
        out = term(pose, state)
        return jnp.stack([out[st] for st in term.score_types_provided()])

    return run


def _in_calls(fn: Callable, n: int, kind: str, key: Any, size: int = 512) -> Callable:
    """Start ``fn(indices)`` over ``range(n)``, whose result has a column per index.

    Returns the function that waits for the result. A CPU takes ``size``
    indices to a call and the calls run on threads; the result is a numpy
    array of doubles. An accelerator takes one call, padded to a length for
    ``kind``; the result stays there and has columns for the padding.
    """
    if jax.default_backend() == "cpu":
        parts = _map_chunks(
            lambda idx, count: np.asarray(fn(idx), dtype=np.float64)[:, :count],
            _chunks(n, size),
            key,
        )
        return lambda: np.concatenate(parts(), axis=1)
    idx, _ = next(_chunks(n, padded_size(kind, n, size)))
    result = fn(idx)
    return lambda: result


def _score(term: Any, stack: _Stack) -> Callable:
    """Start a term's unweighted energies of the poses of ``stack``.

    Returns the function that waits for them, :func:`_in_calls` of channels.
    """
    if type(term).__name__ in _FLAT_STATE_TERMS:
        pose = stack.pose_stack()
        out = term(pose, term.setup_for_pose_stack(pose))
        energies = np.stack([np.asarray(out[st]) for st in term.score_types_provided()])
        if jax.default_backend() != "cpu":  # as many columns as from _in_calls
            n = energies.shape[1]
            length = padded_size(f"{stack.kind} poses", n, 512)
            energies = np.pad(energies, ((0, 0), (0, length - n)))
        return lambda: energies
    state = _state(term, stack.topo, True)
    per_pose = _per_pose_leaves(term, stack.topo, state)
    block_types = stack.topo.block_type_ind
    key = ("poses", *_options(term), per_pose)
    fn = _compiled_for(key, lambda: _pose_energies(term, per_pose), term)
    shapes = tuple(x.shape for x in jax.tree_util.tree_leaves(state))
    return _in_calls(
        lambda idx: fn(state, stack.chunk(idx), block_types, stack.index[idx]),
        len(stack.index),
        f"{stack.kind} poses",
        (fn, *stack.shape(), shapes),
    )


@attr.s(auto_attribs=True, frozen=True, slots=True)
class _Part:
    """Energies of one term: of every rotamer, and of pairs of classes.

    ``energies()`` waits for an array with a row per channel. Its first columns
    are the rotamers; the energy of pair ``k`` is the sum over ``(sign, columns)``
    of ``combined`` of ``sign`` times column ``columns[k]``.
    """

    channels: list
    energies: Callable
    pairs: Optional["_Pairs"] = None
    combined: tuple = ()

    def on_host(self, n: int) -> tuple:
        """The one-body energies of ``n`` rotamers by score type, and the pairs'."""
        energy = np.asarray(self.energies(), dtype=np.float64)
        own = dict(zip(self.channels, energy[:, :n]))
        if self.pairs is None:
            return own, []
        values = sum(sign * energy[:, columns] for sign, columns in self.combined)
        return own, [_PairEnergies(self.pairs, self.channels, values.T)]


# --------------------------------------------------------------------------- #
# Classes of rotamers and the sparse assembly of rotamer-pair tables.          #
# --------------------------------------------------------------------------- #


@attr.s(auto_attribs=True, frozen=True, slots=True)
class _Classes:
    """Rotamers of a block that look the same from across a chemical bond.

    Classes are ordered by block.
    """

    rot: np.ndarray  # int[n_classes], a rotamer of the class
    block: np.ndarray  # int[n_classes], its block, numbered over all poses
    of_rot: np.ndarray  # int[n_rotamers]

    @property
    def n(self) -> int:
        return len(self.rot)

    @property
    def incidence(self) -> sparse.csr_matrix:
        """``[n_rotamers, n_classes]``, 1 where the rotamer is of the class."""
        n = len(self.of_rot)
        return sparse.csr_matrix((np.ones(n), self.of_rot, np.arange(n + 1)), shape=(n, self.n))


def _global_block(rs: Any, rot: np.ndarray) -> np.ndarray:
    return rs.pose_for_rot[rot] * rs.n_rots_for_block.shape[1] + rs.block_ind_for_rot[rot]


@attr.s(auto_attribs=True, slots=True, eq=False)
class _Pairs:
    """Pairs of classes on different blocks, in the order of the first ones, ``iu``."""

    classes: _Classes
    iu: np.ndarray
    iv: np.ndarray
    # bool[n_pairs], the first class is on the upper block; None when none is.
    flipped: Optional[np.ndarray] = None


@attr.s(auto_attribs=True, frozen=True, slots=True)
class _PairEnergies:
    """Unweighted energies of pairs of classes, a column per score type."""

    pairs: _Pairs
    channels: list
    values: np.ndarray  # float64[n_pairs, n_channels]


def _assemble(rs: Any, pairs: _Pairs, values: np.ndarray) -> sparse.csr_matrix:
    """The rotamer-pair table of energies ``values[n_pairs]`` of class pairs,
    stored once with the lower block first."""
    n = rs.n_rotamers_total
    n_classes, holders = pairs.classes.n, pairs.classes.incidence
    # Pairs whose first class is on the upper block are stored transposed.
    groups = [(slice(None), False)]
    if pairs.flipped is not None:
        groups = [(~pairs.flipped, False), (pairs.flipped, True)]
    table = sparse.csr_matrix((n, n))
    for sel, flip in groups:
        iu = pairs.iu[sel]
        if len(iu) == 0:
            continue
        # The pairs are in row order, which is the compressed layout.
        indptr = np.zeros(n_classes + 1, dtype=np.int64)
        np.cumsum(np.bincount(iu, minlength=n_classes), out=indptr[1:])
        of_classes = sparse.csr_matrix(
            (values[sel], pairs.iv[sel], indptr), shape=(n_classes, n_classes)
        )
        part = holders @ of_classes @ holders.T.tocsr()
        table = table + (part.T if flip else part)
    return table.tocsr()


@attr.s(auto_attribs=True, frozen=True, slots=True)
class _NearPairs:
    """Two-block poses for every pair of blocks close enough in the bond graph
    for count-pair rules to apply, one per combination of block types.

    A term's own setup on ``stack.topo`` then says how it counts bonds between
    any two atoms of such a pair, whatever its convention (plain paths,
    representative atoms, ...). Pairs of blocks not listed are far apart.
    """

    stack: Optional[_Stack]
    keys: np.ndarray  # sorted int64 codes of (block, type, block, type)
    n_types: int
    n_blocks: int
    n_atoms: np.ndarray  # int[n_types]

    def _code(self, gb_lo, t_lo, gb_hi, t_hi):
        return ((gb_lo * self.n_types + t_lo) * self.n_blocks + gb_hi) * self.n_types + t_hi


def _expand(sizes):
    """``(owner, index within it)`` of the elements of groups of these sizes."""
    owner = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
    return owner, np.arange(len(owner)) - np.repeat(np.cumsum(sizes) - sizes, sizes)


def _every_pair(first, count, a, b) -> tuple:
    """Every member of group ``a[k]`` with every one of group ``b[k]``, for every
    ``k``; members of a group are ``count`` numbers from ``first`` on."""
    k, at = _expand(count[a] * count[b])
    wide = count[b][k]
    return k, first[a][k] + at // np.maximum(wide, 1), first[b][k] + at % np.maximum(wide, 1)


def _near_pairs(pose_stack: Any, rs: Any) -> _NearPairs:
    pbt = pose_stack.packed_block_types
    n_all, n_blocks = rs.n_rots_for_block.size, rs.n_rots_for_block.shape[1]
    ctx = _NearPairs(None, np.zeros(0, np.int64), pbt.n_types, n_all, np.asarray(pbt.n_atoms))
    pose, low, high = _links(pose_stack).near_pairs
    # One representative rotamer per (block, block type).
    gblock = _global_block(rs, np.arange(rs.n_rotamers_total))
    uniq, first = np.unique(gblock * pbt.n_types + rs.block_type_ind_for_rot, return_index=True)
    count = np.bincount(uniq // pbt.n_types, minlength=n_all)
    _, i, j = _every_pair(
        np.cumsum(count) - count, count, pose * n_blocks + low, pose * n_blocks + high
    )
    if not len(i):
        return ctx
    low, high = uniq[i], uniq[j]
    codes = ctx._code(
        low // pbt.n_types, low % pbt.n_types, high // pbt.n_types, high % pbt.n_types
    )
    order = np.argsort(codes)
    rots = np.stack([first[i], first[j]], axis=1)
    return attr.evolve(ctx, stack=_cut(pose_stack, rs, rots[order], "near"), keys=codes[order])


@attr.s(auto_attribs=True, slots=True, eq=False)
class _Scene:
    """A rotamer set and what the atom-pair terms of one call share."""

    pose_stack: Any
    rs: Any
    single: _Stack  # every rotamer alone
    fixed: Optional[np.ndarray]  # blocks whose pairs with one another are left out
    cache: dict = attr.Factory(dict)

    def near(self) -> _NearPairs:
        if "near" not in self.cache:
            self.cache["near"] = _near_pairs(self.pose_stack, self.rs)
        return self.cache["near"]

    def blocks(self) -> np.ndarray:
        """The block of every rotamer, numbered over all poses."""
        return _global_block(self.rs, np.arange(self.rs.n_rotamers_total))


def _lk_ball_waters(term):
    def run(coords, rows, *fields):
        return jax.vmap(term._place_all_waters)(_pose_coords(*coords), *(f[rows] for f in fields))

    return run


_WATER_FIELDS = (
    "is_donor", "is_acceptor", "is_polar", "B_idx", "B0_idx", "acc_hybridization",
    "attached_H_idx", "attached_H_mask", "n_attached_H",
)  # fmt: skip


def _start_waters(term: Any, single: _Stack) -> Callable:
    """Start placing the waters of every atom of every rotamer, NaN where there
    is none. Returns the function that waits for them, a row per rotamer of the
    padded set.

    Waters hang off a polar atom's own block, so each rotamer places its own.
    """
    state = _state(term, single.topo)
    place = _compiled(term, "waters", _lk_ball_waters)
    fields = [as_jnp(getattr(state, f)) for f in _WATER_FIELDS]
    n_padded = single.xyz.shape[0]

    def call(idx):
        return place(single.chunk(idx), single.index[idx], *fields)

    if jax.default_backend() != "cpu":
        idx, _ = next(_chunks(len(single.index), n_padded))
        waters = call(idx)
        return lambda: waters
    parts = _map_chunks(
        lambda idx, count: np.asarray(call(idx))[:count],
        _chunks(len(single.index), 512),
        (place, *single.shape()),
    )

    def result():
        done = parts()
        fill = np.full((n_padded - len(single.index), *done[0].shape[1:]), np.nan, done[0].dtype)
        return np.concatenate([*done, fill])

    return result


# --------------------------------------------------------------------------- #
# Terms that follow chemical bonds between blocks.                             #
# --------------------------------------------------------------------------- #


def _bond_classes(pose_stack: Any, rs: Any) -> _Classes:
    """Group rotamers that look the same from across a chemical bond.

    Energies that follow bonds into a neighbouring block reach at most two
    bonds past a connection atom, so rotamers of one conformer that agree in
    the chi that move those atoms share every such energy. Usually that leaves
    two classes per block type: the rebuilt backbone and the input one.
    """
    pbt = pose_stack.packed_block_types
    built = rs.built
    if built is None:
        n = np.arange(rs.n_rotamers_total)
        return _Classes(n, _global_block(rs, n), n)
    # Whether a chi moves an atom that counts, by block type and chi atom.
    matters = np.zeros(built.chi.shape, dtype=bool)
    types = rs.block_type_ind_for_rot[:, None]
    code = np.where(built.chi_atom >= 0, types * pbt.max_n_atoms + built.chi_atom, -1)
    for c in np.unique(code):
        if c >= 0 and _moves_near_connection(pbt, *divmod(int(c), pbt.max_n_atoms)):
            matters |= code == c
    key = built.conformer[:, None]
    if matters.any():
        chi = np.where(matters, built.chi, 0.0)[:, matters.any(axis=0)]
        key = np.concatenate([key, np.ascontiguousarray(chi).view(np.int64)], axis=1)
    # Conformers are numbered in the order of their blocks.
    first, of_rot = _distinct_rows(key)
    return _Classes(first, _global_block(rs, first), of_rot)


def _moves_near_connection(pbt: Any, t: int, atom: int) -> bool:
    """Whether turning the bond above ``atom`` of block type ``t`` moves an atom
    within two bonds of one that is bonded to another block."""
    cache = pbt.__dict__.get("_pack_moves_near_connection")
    if cache is None:
        cache = {}
        object.__setattr__(pbt, "_pack_moves_near_connection", cache)
    if (t, atom) not in cache:
        rt, conn = pbt.active_block_types[t], np.asarray(pbt.conn_atoms)[t]
        path = np.asarray(pbt.intrares_path_distance)[t][conn[conn >= 0]]
        below = atoms_below(rt, atom)[rotamer_kinforest(rt).kinforest_idx]
        cache[t, atom] = bool((path[:, : rt.n_atoms] <= 2)[:, below].any())
    return cache[t, atom]


def _class_pairs(rs, classes, block_a, block_b, fixed):
    """Every pair of classes for each listed pair of blocks, numbered over all poses.

    A pair of two blocks marked in ``fixed`` is left out.
    """
    if fixed is not None:
        kept = ~(fixed[block_a] & fixed[block_b])
        block_a, block_b = block_a[kept], block_b[kept]
    count = np.bincount(classes.block, minlength=rs.n_rots_for_block.size)
    _, iu, iv = _every_pair(np.cumsum(count) - count, count, block_a, block_b)
    order = np.argsort(iu, kind="stable")
    iu, iv = iu[order], iv[order]
    flipped = classes.block[iu] > classes.block[iv]
    return _Pairs(classes, iu, iv, flipped if flipped.any() else None)


def _bonded_stack(pose_stack, rs, classes, fixed):
    """Every rotamer alone, then every pair of classes across a chemical bond.

    Returns the poses and the pairs of classes.
    """
    n = rs.n_rotamers_total
    pose, low, high = _links(pose_stack).bonded_pairs.T
    first = pose * rs.n_rots_for_block.shape[1]
    cp = _class_pairs(rs, classes, first + low, first + high, fixed)
    rots = np.concatenate(
        [
            np.stack([np.arange(n), np.full(n, -1)], axis=1),
            np.stack([classes.rot[cp.iu], classes.rot[cp.iv]], axis=1),
        ]
    )
    return _cut(pose_stack, rs, rots, "bonded"), cp


def _bonded_energies(term, rs, stack, pairs) -> _Part:
    """Each rotamer's own energy, and the energy across each inter-block bond:
    the pair's energy less each block's alone."""
    n = rs.n_rotamers_total
    rot = pairs.classes.rot
    combined = ((1.0, n + np.arange(len(pairs.iu))), (-1.0, rot[pairs.iu]), (-1.0, rot[pairs.iv]))
    return _Part(term.score_types_provided(), _score(term, stack), pairs, combined)


def _backbone_torsion_energies(term, pose_stack, rs, classes, fixed) -> _Part:
    """Each rotamer's own energy, and the backbone-torsion energy of each
    block, given to it and its upper neighbour.

    The block's torsions close on its lower neighbour too; that block is
    represented by its first rotamer, since rotamers of a block share their
    backbone.
    """
    pbt = pose_stack.packed_block_types
    bti = np.asarray(pose_stack.block_type_ind)
    irc = _links(pose_stack).connections[..., 0]
    n, n_blocks = rs.n_rotamers_total, rs.n_rots_for_block.shape[1]
    up, down = (
        np.array([getattr(bt, f"{x}_connection_ind") for bt in pbt.active_block_types])
        for x in ("up", "down")
    )
    pose, block = np.nonzero(bti >= 0)

    def neighbour(conn):
        there = irc[pose, block, np.maximum(conn[bti[pose, block]], 0)]
        return np.where(conn[bti[pose, block]] >= 0, there, -1)

    upper, lower = neighbour(up), neighbour(down)
    first_rot = np.where(rs.n_rots_for_block > 0, rs.rot_offset_for_block, -1)
    low_of = np.full(bti.size, -1, dtype=np.int64)
    low_of[pose * n_blocks + block] = np.where(lower >= 0, first_rot[pose, lower], -1)
    has = upper >= 0
    here = pose * n_blocks
    cp = _class_pairs(rs, classes, (here + block)[has], (here + upper)[has], fixed)
    ra, rb = classes.rot[cp.iu], classes.rot[cp.iv]
    low = low_of[classes.block[cp.iu]]
    empty, alone = np.full(len(ra), -1), np.full(n, -1)
    # Every rotamer alone; each block with its upper and lower neighbours;
    # the same without the upper one. A missing lower neighbour is an empty
    # slot, and empty slots are last.
    rots = np.concatenate(
        [
            np.stack([np.arange(n), alone, alone], axis=1),
            np.stack([ra, rb, low], axis=1),
            np.stack([ra, low, empty], axis=1),
        ]
    )
    with_upper = n + np.arange(len(ra))
    combined = ((1.0, with_upper), (-1.0, with_upper + len(ra)))
    energies = _score(term, _cut(pose_stack, rs, rots, "torsions"))
    return _Part(term.score_types_provided(), energies, cp, combined)


def _dunbrack_residues(term):
    from jtmol.score.dunbrack.dunbrack_energy_term import _score_single_residue

    def run(state, conn_atoms, atom_is_real, coords, per_pose, rows):
        block_types, offsets, connections = (x[rows] for x in per_pose)
        dihedrals, valid = term._compute_all_dihedrals(
            _pose_coords(*coords), block_types, offsets, connections, conn_atoms, atom_is_real,
            state.dihedral_uaids, state.mirror_per_type,
        )  # fmt: skip
        score = jax.vmap(_score_single_residue, in_axes=(0, 0, 0, None))
        return jnp.stack(score(dihedrals[:, 0], valid[:, 0], block_types[:, 0], state))

    return run


def _dunbrack_one_body(term, pose_stack, rs) -> Optional[_Part]:
    """Dunbrack energy of each rotamer with phi and psi closed by its neighbours.

    The neighbours' atoms come from their first rotamers. None when no block
    has any.
    """
    pbt = pose_stack.packed_block_types
    n = rs.n_rotamers_total
    irc = _links(pose_stack).connections[..., 0]  # [poses, blocks, C], neighbouring blocks
    first_rot = np.where(rs.n_rots_for_block > 0, rs.rot_offset_for_block, -1)
    pose = np.arange(len(irc))[:, None, None]
    nbr = np.where(irc >= 0, first_rot[pose, np.maximum(irc, 0)], -1)
    # Empty slots go last.
    nbr = np.take_along_axis(nbr, np.argsort(nbr < 0, axis=2, kind="stable"), axis=2)
    nbr = nbr[rs.pose_for_rot, rs.block_ind_for_rot]
    stack = _cut(pose_stack, rs, np.concatenate([np.arange(n)[:, None], nbr], axis=1), "dunbrack")
    topo = stack.topo
    state = _state(term, topo)
    if state.empty:
        return None
    fn = _compiled(term, "residues", _dunbrack_residues)
    per_pose = (topo.block_type_ind, topo.block_coord_offset, topo.inter_residue_connections)
    energies = _in_calls(
        lambda idx: fn(
            state, pbt.conn_atoms, pbt.atom_is_real, stack.chunk(idx), per_pose, stack.index[idx]
        ),
        n,
        "dunbrack poses",
        (fn, *stack.shape()),
    )
    return _Part(term.score_types_provided(), energies)


def _pose_state(term: Any, pose_stack: Any) -> Any:
    """The term's state for the whole pose stack, set up once for the same
    block types and connections."""
    types, links = np.asarray(pose_stack.block_type_ind), _links(pose_stack)

    key = (_identity(term), id(pose_stack.packed_block_types), types.tobytes(), id(links))
    entry = _STATES.get(key)
    if entry is None:
        if len(_STATES) >= 256:
            _STATES.clear()
        held = term, pose_stack.packed_block_types, links
        entry = _STATES[key] = term.setup_for_pose_stack(pose_stack), held
    return entry[0]


def _finds_nothing(term: Any, pose_stack: Any) -> bool:
    """As ``scoring_module._scores_nothing``, with the state set up once."""
    leaves = jax.tree_util.tree_leaves(_pose_state(term, pose_stack))
    return bool(leaves) and all(np.size(leaf) == 0 for leaf in leaves)


def _na_torsion_one_body(term, pose_stack, rs):
    """Nucleic-acid torsion energies, which upstream gives to the nucleotide
    alone although its torsions read atoms of the bonded neighbours.

    Every rotamer of a nucleotide gets the nucleotide's energy in
    the input pose. That is exact because no sampler here moves a heavy atom
    of a nucleotide, and placing hydrogens does not. It is not exact for a
    sampler of nucleic-acid chi angles, whose rotamers change these torsions.
    """
    from jtmol.score.scoring_module import atom_blocks

    channels = term.score_types_provided()
    state = _pose_state(term, pose_stack)
    pose = np.asarray(state["pose_ind"])
    if len(pose) == 0:
        return {st: np.zeros(rs.n_rotamers_total) for st in channels}
    # the sugar ring is inside the nucleotide's own block
    block = atom_blocks(pose_stack)[0][pose, np.asarray(state["ring_atoms"])[:, 0]]
    out = {}
    for st, energy in zip(channels, term.per_nucleotide(pose_stack.coords, state)):
        per_block = np.zeros(rs.n_rots_for_block.shape)
        per_block[pose, block] = np.asarray(energy, dtype=np.float64)
        out[st] = per_block[rs.pose_for_rot, rs.block_ind_for_rot]
    return out


def _metal_bridge_one_body(term, pose_stack, rs):
    """The wall between two metals that hold one donor atom of a third block.

    The two metal blocks share no bond, so the bonded pair energies do not
    reach it.

    Every rotamer of the lower metal block gets the wall's energy
    in the input pose. That is exact because no sampler here moves a metal
    atom. For a sampler that moves ions it is a two-body energy of the two
    metal blocks.
    """
    from jtmol.score.scoring_module import atom_blocks

    state = _pose_state(term, pose_stack)
    pose, atoms = np.asarray(state["bridge_pose"]), np.asarray(state["bridge_atoms"])
    per_block = np.zeros(rs.n_rots_for_block.shape)
    if len(pose):
        block = atom_blocks(pose_stack)[0]
        lower, upper = np.sort(block[pose[:, None], atoms], axis=1).T
        # a bridge inside a bonded pair of blocks is part of that pair's energy
        bonded = {tuple(row) for row in _links(pose_stack).bonded_pairs}
        apart = np.array([row not in bonded for row in zip(pose, lower, upper)])
        energy = np.asarray(term.per_row(pose_stack.coords, state)[2], dtype=np.float64)
        np.add.at(per_block, (pose[apart], lower[apart]), energy[apart])
    return per_block[rs.pose_for_rot, rs.block_ind_for_rot]


def _constraint_energies(pose_stack, rs):
    """Constraints scored on rotamers: ``(one_body, two_body)``.

    A constraint within one block is scored on every rotamer of that block
    and one between two blocks on every pair of their rotamers, as upstream
    does; one that spans more blocks is not scored. A constraint names an
    atom by its index within its block, and that index is used in every
    rotamer, also in rotamers of another block type. A rotamer too short to
    have the index gets nothing, where upstream reads past its end.
    """
    n = rs.n_rotamers_total
    zero = {ScoreType.constraint: np.zeros(n)}, {}
    cs = getattr(pose_stack, "constraint_set", None)
    if cs is None or cs.n_constraints == 0:
        return zero
    pbt_n_atoms = np.asarray(pose_stack.packed_block_types.n_atoms)
    atoms = np.asarray(cs.constraint_atoms, dtype=np.int64)  # [c, 4, (pose, block, atom)]
    used = atoms[:, :, 0] >= 0
    on_first = used & (atoms[:, :, 1] == atoms[:, :1, 1])
    n_bodies = np.asarray(cs.constraint_num_unique_blocks)
    pose = atoms[:, 0, 0]
    first, second = (np.asarray(cs.constraint_unique_blocks)[:, k] for k in (1, 2))
    second = np.where(n_bodies == 2, second, first)

    n_first = rs.n_rots_for_block[pose, first]
    n_second = np.where(n_bodies == 2, rs.n_rots_for_block[pose, second], 1)
    copies = np.where(n_bodies <= 2, n_first * n_second, 0)
    which = np.repeat(np.arange(len(copies)), copies)
    if len(which) == 0:
        return zero
    k = np.arange(len(which)) - np.repeat(np.cumsum(copies) - copies, copies)
    rot_a = rs.rot_offset_for_block[pose, first][which] + k % n_first[which]
    rot_b = rs.rot_offset_for_block[pose, second][which] + k // n_first[which]
    rot = np.where(on_first[which], rot_a[:, None], rot_b[:, None])  # [rows, 4]
    local = atoms[which, :, 2]
    fits = ((local < pbt_n_atoms[rs.block_type_ind_for_rot[rot]]) | ~used[which]).all(axis=1)
    index = np.where(used[which], rs.coord_offset_for_rot[rot] + local, 0)[fits]
    which, rot_a, rot_b = which[fits], rot_a[fits], rot_b[fits]

    scores = np.zeros(len(which))
    coords = jnp.asarray(rs.coords)
    fn_inds = np.asarray(cs.constraint_function_inds)[which]
    for ind, fn in enumerate(cs.constraint_functions):
        rows = np.nonzero(fn_inds == ind)[0]
        if len(rows):
            scores[rows] = np.asarray(
                fn(coords[index[rows]], jnp.asarray(cs.constraint_params[which[rows]])),
                dtype=np.float64,
            )
    single = n_bodies[which] == 1
    one_body = np.zeros(n)
    np.add.at(one_body, rot_a[single], scores[single])
    lo, hi = np.minimum(rot_a, rot_b)[~single], np.maximum(rot_a, rot_b)[~single]
    two_body = sparse.csr_matrix((scores[~single], (lo, hi)), shape=(n, n))
    return {ScoreType.constraint: one_body}, {ScoreType.constraint: two_body}


# --------------------------------------------------------------------------- #
# Entry point.                                                                 #
# --------------------------------------------------------------------------- #

# A filled metal site is a bond between the metal's block and the donor's.
_BONDED_TERMS = (
    "CartBondedEnergyTerm",
    "DisulfideEnergyTerm",
    "GenBondedEnergyTerm",
    "MetalCoordinationEnergyTerm",
)
_ONE_BODY_TERMS = ("RefEnergyTerm",)
_KNOWN_TERMS = (
    *_BONDED_TERMS,
    *_ONE_BODY_TERMS,
    "BackboneTorsionEnergyTerm",
    "ConstraintEnergyTerm",
    "DunbrackEnergyTerm",
    "NaTorsionEnergyTerm",
)


def _energies(
    sfxn: Any, pose_stack: Any, rs: Any, skip_fixed_pairs: bool, begin: Callable
) -> tuple:
    """Start the energies of every active term.

    Returns the function that waits for what :func:`_start_terms` returns, the
    :class:`_Scene`, and what ``begin(scene, tiles)`` returned for the tiles of
    the atom-pair terms (None without any).
    """
    weights = sfxn.weights
    fixed = (rs.n_rots_for_block == 1).reshape(-1) if skip_fixed_pairs else None
    single = _cut(pose_stack, rs, np.arange(rs.n_rotamers_total)[:, None], "single")
    scene = _Scene(pose_stack, rs, single, fixed)
    finite = _all_finite(single.xyz)

    def checked(other):
        """``other``, once the coordinates are known to be numbers: tiles of
        others are near nothing, and their energies would be left out."""
        if not finite:
            rot = np.searchsorted(
                rs.coord_offset_for_rot, np.nonzero(~np.isfinite(rs.coords))[0][0], side="right"
            )
            pose, block = rs.pose_for_rot[rot - 1], rs.block_ind_for_rot[rot - 1]
            raise ValueError(
                f"the coordinates of block {block} of pose {pose} are not all finite, in the"
                " input or in a rotamer"
            )
        return other

    terms = [
        term
        for term in sfxn.terms
        if any(weights.get(st, 0.0) != 0.0 for st in term.score_types_provided())
    ]
    atom_terms = {type(t).__name__: t for t in terms if type(t).__name__ in site_tiles.TERMS}
    others = [term for term in terms if type(term).__name__ not in site_tiles.TERMS]
    for term in others:
        if type(term).__name__ not in _KNOWN_TERMS:
            raise NotImplementedError(f"no rotamer energies for {type(term).__name__}")
    if not atom_terms:
        other = _start_terms(others, pose_stack, rs, single, fixed)
        return lambda: checked(other), scene, None
    waters = None
    ball = atom_terms.get("LKBallEnergyTerm")
    if ball is not None:
        waters = _start_waters(ball, single)
    if jax.default_backend() == "cpu":
        # The other terms are prepared while the atom-pair terms are.
        start = for_threads(_start_terms)
        started = _POOL.submit(start, others, pose_stack, rs, single, fixed).result
        tiles, _ = site_tiles.make_tiles(scene, atom_terms, waters)
        result = begin(scene, checked(tiles()))
        return started, scene, result
    # An accelerator works on the sites while the other terms are prepared, and
    # on their pairs as soon as there are any.
    tiles, is_ready = site_tiles.make_tiles(scene, atom_terms, waters)
    begun = []

    def between():
        if not begun and is_ready():
            begun.append(begin(scene, tiles()))

    other = _start_terms(others, pose_stack, rs, single, fixed, between)
    result = begun[0] if begun else begin(scene, tiles())
    return lambda: checked(other), scene, result


@jax.jit
def _all_finite(x):
    return jnp.all(jnp.isfinite(x))


def _start_terms(terms, pose_stack, rs, single, fixed, between=lambda: None) -> tuple:
    """Start the terms that are not atom-pair terms, and call ``between`` before each.

    Returns the :class:`_Part` of each that has one, one-body energies by score
    type, and rotamer-pair tables by score type.
    """
    classes = bonded = None
    parts, one_body, two_body = [], {}, {}

    def alone(energies):
        for st, energy in energies.items():
            one_body[st] = one_body.get(st, 0.0) + energy

    for term in terms:
        between()
        name = type(term).__name__
        if name == "DunbrackEnergyTerm":
            part = _dunbrack_one_body(term, pose_stack, rs)
            if part is not None:
                parts.append(part)
            else:
                alone({st: np.zeros(rs.n_rotamers_total) for st in term.score_types_provided()})
        elif name == "NaTorsionEnergyTerm":
            alone(_na_torsion_one_body(term, pose_stack, rs))
        elif name == "ConstraintEnergyTerm":
            own, tables = _constraint_energies(pose_stack, rs)
            alone(own)
            two_body.update(tables)
        elif name == "MetalCoordinationEnergyTerm" and _finds_nothing(term, pose_stack):
            alone({ScoreType.metal_coordination: np.zeros(rs.n_rotamers_total)})
        elif name in _ONE_BODY_TERMS:
            # A rotamer's own energy is the term's score of that block alone.
            parts.append(_Part(term.score_types_provided(), _score(term, single)))
        else:
            classes = classes if classes is not None else _bond_classes(pose_stack, rs)
            if name == "BackboneTorsionEnergyTerm":
                parts.append(_backbone_torsion_energies(term, pose_stack, rs, classes, fixed))
            else:
                if bonded is None:
                    bonded = _bonded_stack(pose_stack, rs, classes, fixed)
                parts.append(_bonded_energies(term, rs, *bonded))
            if name == "MetalCoordinationEnergyTerm":
                wall = _metal_bridge_one_body(term, pose_stack, rs)
                alone({ScoreType.metal_coordination: wall})
    return parts, one_body, two_body


def rotamer_energies(
    sfxn: Any, pose_stack: Any, rs: Any, skip_fixed_pairs: bool = False
) -> RotamerEnergies:
    """Unweighted one-body and two-body rotamer energies for every active term.

    Args:
        sfxn: the score function; terms whose score types all have zero
            weight are skipped.
        pose_stack: the poses the rotamers were built for.
        rs: the :class:`~jtmol.pack.rotamer.RotamerSet`.
        skip_fixed_pairs: leave out the pair energies of two blocks that have
            one rotamer each. No choice of rotamers changes them, so a packer
            does not need them. Without them the tables do not add up to
            the energy of a pose.

    Raises:
        NotImplementedError: an active term has no rotamer decomposition
            here.
        ValueError: a coordinate of a rotamer is not finite.
    """
    started, scene, tiles = _energies(
        sfxn, pose_stack, rs, skip_fixed_pairs, lambda scene, tiles: tiles
    )
    parts, one_body, two_body = started()
    for part in parts:
        own, class_pairs = part.on_host(rs.n_rotamers_total)
        for st, energy in own.items():
            one_body[st] = one_body.get(st, 0.0) + energy
        for pe in class_pairs:
            for c, st in enumerate(pe.channels):
                two_body[st] = _assemble(rs, pe.pairs, pe.values[:, c])
    if tiles is not None:
        provided = {st for term in tiles.terms.values() for st in term.score_types_provided()}
        for c, st in enumerate(site_tiles.CHANNELS):
            if st in provided:
                unit = np.eye(len(site_tiles.CHANNELS))[c]
                one_body[st] = site_tiles.own_energies(scene, tiles, unit)()
                two_body[st] = site_tiles.to_sparse(
                    rs, site_tiles.pair_energies(scene, tiles, unit)()
                )
    return RotamerEnergies(one_body=one_body, two_body=two_body)


def packer_energies(sfxn: Any, pose_stack: Any, rs: Any, skip_fixed_pairs: bool = False) -> tuple:
    """Weighted rotamer energies in the form the packer reads.

    Returns the one-body energies, the dense energies of neighbouring blocks
    (:class:`~jtmol.pack.site_tiles.Edges`), and the two-body energies that are
    not in those as a sparse matrix. On an accelerator the one-body energies
    stay there, with values of no rotamer at the end.
    """
    weights = sfxn.weights
    n = rs.n_rotamers_total

    def begin(scene, tiles):
        w = np.array([weights.get(st, 0.0) for st in site_tiles.CHANNELS])
        own = site_tiles.own_energies(scene, tiles, w)
        return own, site_tiles.pair_energies(scene, tiles, w)

    started, scene, pairs = _energies(sfxn, pose_stack, rs, skip_fixed_pairs, begin)
    parts, one_body, tables = started()
    own, edges = None, site_tiles.no_edges()
    if pairs is not None:
        own, edges = pairs[0], pairs[1]()
    e1 = np.zeros(n)
    for st, energy in one_body.items():
        e1 += weights.get(st, 0.0) * energy
    rest = sparse.csr_matrix((n, n))
    for st, table in tables.items():
        rest = rest + weights.get(st, 0.0) * table
    if jax.default_backend() != "cpu" and pairs is not None:
        e1, edges = _finish(rs, scene, weights, e1, own, edges, parts)
        return e1, edges, rest
    if own is not None:
        e1 += own()
    summed: dict = {}
    for part in parts:
        energies, class_pairs = part.on_host(n)
        for st, energy in energies.items():
            e1 += weights.get(st, 0.0) * energy
        for pe in class_pairs:
            w = np.array([weights.get(st, 0.0) for st in pe.channels])
            pairs, total = summed.get(id(pe.pairs), (pe.pairs, 0.0))
            summed[id(pe.pairs)] = pairs, total + pe.values @ w
    for pairs, values in summed.values():
        rest = rest + _assemble(rs, pairs, values)
    return e1, edges, rest


def _finish(rs, scene, weights, e1, own, edges, parts) -> tuple:
    """The one-body energies, and ``edges`` with the energies of the class pairs.

    ``e1`` holds one-body energies that are on the host. What :func:`packer_energies`
    does with ``parts``, where they are.
    """
    n, n_all = rs.n_rotamers_total, rs.n_rots_for_block.size
    n_rots, rot0 = rs.n_rots_for_block.reshape(-1), rs.rot_offset_for_block.reshape(-1)
    with_pairs = [part for part in parts if part.pairs is not None and len(part.pairs.iu)]
    classes = with_pairs[0].pairs.classes if with_pairs else None
    n_classes = np.zeros(n_all, dtype=np.int64)
    if classes is not None:
        n_classes = np.bincount(classes.block, minlength=n_all)
    class0 = np.cumsum(n_classes) - n_classes

    # A table of the energies of pairs of classes, a block for every bonded pair of blocks.
    ends = {}
    for part in with_pairs:
        iu, iv = part.pairs.iu, part.pairs.iv
        if part.pairs.flipped is not None:
            iu, iv = np.where(part.pairs.flipped, (iv, iu), (iu, iv))
        ends[id(part.pairs)] = iu, iv, classes.block[iu] * n_all + classes.block[iv]
    none = [np.zeros(0, dtype=np.int64)]
    code = np.unique(np.concatenate([x for *_, x in ends.values()] + none))
    low, high = code // n_all, code % n_all
    size = n_classes[low] * n_classes[high]
    begin = np.cumsum(size) - size
    n_table = padded_size("class pairs", int(size.sum()), 256)
    places = {
        key: begin[np.searchsorted(code, x)]
        + (iu - class0[low][np.searchsorted(code, x)]) * n_classes[high][np.searchsorted(code, x)]
        + (iv - class0[high][np.searchsorted(code, x)])
        for key, (iu, iv, x) in ends.items()
    }

    def padded(x, length, fill=0, kind=np.int32):
        out = np.full(length, fill, dtype=kind)
        out[: len(x)] = x
        return out

    # The parts with pairs, by the columns their pairs are made of.
    columns, signs, found = {}, {}, []
    for part in parts:
        w = np.array([weights.get(st, 0.0) for st in part.channels])
        which = None
        if part.pairs is not None and len(part.pairs.iu):
            which = id(part.pairs)
            m = padded_size(f"pairs of classes {len(part.combined)}", len(part.pairs.iu), 256)
            rows = [padded(x, m) for _, x in part.combined]
            columns[which] = np.stack([padded(places[which], m, n_table), *rows])
            signs[which] = np.array([sign for sign, _ in part.combined])
        found.append((part.energies(), w, which))
    order = {which: k for k, which in enumerate(columns)}
    of_pairs = tuple(order.get(which, -1) for *_, which in found)
    found = [(energies, w) for energies, w, _ in found]
    columns = [(columns[which], signs[which]) for which in order]

    # The entries of the dense tables those are added to.
    edge = np.searchsorted(edges.low * n_all + edges.high, code)
    n_edges = padded_size("bonded edges", len(code), 32)
    entries = n_rots[low] * n_rots[high]
    length = padded_size("bonded entries", int(entries.sum()), 4096)
    kind = index_type(max(edges.energy.size, length))
    lists = [
        (np.cumsum(entries), np.iinfo(kind).max),
        (np.cumsum(entries) - entries, 0),
        (edges.start[edge], 0),
        (edges.stride[edge], 0),
        (rot0[low], 0),
        (rot0[high], 0),
        (n_rots[low], 1),
        (begin, 0),
        (n_classes[high], 0),
    ]
    to = np.stack([padded(x, n_edges, fill, kind) for x, fill in lists])
    n_padded = scene.single.xyz.shape[0]
    class_of = np.zeros(n, dtype=np.int64)
    if classes is not None:
        class_of = classes.of_rot - class0[classes.block[classes.of_rot]]
    nonzero = edges.nonzero.copy()
    nonzero[edge] = True
    host = np.zeros(n_padded)
    host[:n] = e1
    with jax.enable_x64(True):
        e1, energy = _add_parts(
            n_table, length, of_pairs, host, own(), edges.energy, found, columns, to,
            padded(class_of, n_padded), kind(entries.sum()),
        )  # fmt: skip
    return e1, attr.evolve(edges, energy=energy, nonzero=nonzero)


@partial(jax.jit, static_argnums=(0, 1, 2), donate_argnums=5)
def _add_parts(n_table, length, of_pairs, e1, own, energy, found, columns, to, class_of, n_entries):
    """The compiled part of :func:`_finish`. ``of_pairs`` says which of
    ``columns`` the pairs of a part are made of, -1 for a part without."""

    def rotamers(x):
        kept = x[: len(e1)]
        return jnp.pad(kept, (0, len(e1) - len(kept)))

    total = e1 + rotamers(own)
    table = jnp.zeros(n_table)
    for which in range(-1, len(columns)):
        mine = [w @ energies for (energies, w), k in zip(found, of_pairs) if k == which]
        total = total + sum(map(rotamers, mine))
        if which >= 0:
            (place, *at), sign = columns[which]
            values = sum(mine)
            pair = sum(sign[k] * values[x] for k, x in enumerate(at))
            table = table.at[place].add(pair, mode="drop")
    end, begin, start, stride, low, high, n_low, first, wide = to
    entry = jnp.arange(length, dtype=to.dtype)
    e = jnp.searchsorted(end, entry, side="right").astype(jnp.int32)
    real, e = entry < n_entries, jnp.minimum(e, len(end) - 1)
    k = entry - begin[e]
    i, j = k % n_low[e], k // n_low[e]
    a, b = class_of[low[e] + i], class_of[high[e] + j]
    values = table[first[e] + a * wide[e] + b].astype(jnp.float32)
    at = jnp.where(real, start[e] + i + j * stride[e], energy.size)
    return total, energy.at[at].add(values, mode="drop")


def weighted_rotamer_energies(
    sfxn: Any, pose_stack: Any, rs: Any, skip_fixed_pairs: bool = False
) -> tuple:
    """Rotamer energies summed over score types with the score function's weights.

    The ``(one_body, two_body)`` of
    ``rotamer_energies(...).weighted(sfxn.weights)``, with the weights applied
    to the energies of atom pairs.
    """
    e1, edges, rest = packer_energies(sfxn, pose_stack, rs, skip_fixed_pairs)
    e1 = np.asarray(e1, dtype=np.float64)[: rs.n_rotamers_total]
    return e1, (site_tiles.to_sparse(rs, edges) + rest).tocsr()


from jtmol.pack import site_tiles  # noqa: E402  (it reads the functions above)

__all__ = ["RotamerEnergies", "packer_energies", "rotamer_energies", "weighted_rotamer_energies"]
