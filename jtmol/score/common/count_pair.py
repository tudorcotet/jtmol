"""Count-pair connectivity weight function and bonded-path-length helper.

Short-range non-bonded energies are damped (or zeroed) for atom pairs
that are close along the bonded graph. Rosetta's convention:

    path_length  > 4  -> weight 1.0  (full interaction)
    path_length == 4  -> weight 0.2  (1-4 interaction, scaled)
    path_length  < 4  -> weight 0.0  (1-1, 1-2, 1-3: excluded)

:func:`connectivity_weight` operates elementwise on arrays and is safe
under ``jit``/``vmap``. :func:`pairwise_bonded_path_length` is the
per-pose-stack setup helper that builds the full ``[P, N, N]``
bond-distance matrix for a ``PoseStack`` by threading through
inter-residue connections. It is implemented as a pure-JAX jit-able
function that lives on-device, so repeated setup calls for equivalently
shaped ``PoseStack``s amortise the first-call XLA compilation cost.
"""

from __future__ import annotations

import collections
import threading
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.score.common.palette import kept_on
from jtmol.types import Array, as_jnp


# The setup caches below are bounded LRU dicts keyed on ``id(pose_stack)``. The
# minimizer re-scores one pose stack, which stays hot, while a sweep over many
# pose stacks evicts old entries instead of keeping every [P, N, N] int32
# matrix alive. Each entry also holds its owner objects: Python reuses an id
# once the object is collected, so without the reference a new pose stack
# could be handed the topology cached for a dead one.
_CACHE_CAP = 128
_CACHE_LOCK = threading.Lock()


def _cache_put(cache: "collections.OrderedDict", key, value, owners=()) -> None:
    """Insert into an LRU cache, evicting the oldest entry over ``_CACHE_CAP``.
    A value made under a trace belongs to it and is not kept."""
    if any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(value)):
        return
    with _CACHE_LOCK:
        cache[key] = (owners, value)
        cache.move_to_end(key)
        if len(cache) > _CACHE_CAP:
            cache.popitem(last=False)


def _cache_get(cache: "collections.OrderedDict", key):
    """LRU get: mark the entry most-recently-used on a hit."""
    with _CACHE_LOCK:
        entry = cache.get(key)
        if entry is None:
            return None
        cache.move_to_end(key)
        return entry[1]


# Max chemical-bond separation that matters for count-pair. Anything
# larger is clamped to this value. The weight function returns 1.0 for
# ``path_length > 4``, so any value >= 5 has the same effect; 6
# matches upstream's ``MAX_SIG_BOND_SEPARATION`` slot
# padding.
MAX_COUNTPAIR_SEPARATION: int = 6


def connectivity_weight(bonded_path_length: Array) -> Array:
    """Count-pair weight for the given bonded path length(s).

    Returns a float32 array matching the shape of ``bonded_path_length``.
    """
    bpl = jnp.asarray(bonded_path_length)
    # Start from the "too close" case (weight 0), then override for
    # 1-4 and further-than-1-4 in ascending precedence. Using
    # ``jnp.where`` means this is a pure functional cascade with no
    # Python branching on traced values.
    w = jnp.where(bpl == 4, jnp.float32(0.2), jnp.float32(0.0))
    w = jnp.where(bpl > 4, jnp.float32(1.0), w)
    return w


# --------------------------------------------------------------------- #
# JIT-able pose-level pair lookups                                       #
# --------------------------------------------------------------------- #


@partial(jax.jit, static_argnames=("max_n_atoms_per_pose",))
def pose_atom_block_index(
    block_type_ind: jax.Array,
    block_coord_offset: jax.Array,
    n_atoms_per_type: jax.Array,
    max_n_atoms_per_pose: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Map every pose-level atom slot to its owning block and local index.

    Given the standard PoseStack layout arrays, return three ``[P, N]``
    arrays:

    * ``block_for_atom``: index of the block containing this atom
      (``0 <= idx < max_n_blocks``). Padding atoms (slots beyond every
      real block's span) get ``0``; callers should gate with
      ``atom_is_real``.
    * ``local_for_atom``: index of this atom *within* its block
      (``0 <= idx < n_atoms_per_type[bti]``). Zero for padding.
    * ``atom_is_real``: bool, ``True`` iff this slot falls inside the
      span of a real block.

    Pure JAX, ``jit`` / ``vmap`` safe. Uses a broadcast comparison against
    block-coord-offset and end-offset to vectorise the "which block owns
    this atom" question.

    Compiled, with ``max_n_atoms_per_pose`` static. A setup on the host
    calls :func:`_pose_atom_block_index` with numpy, which compiles nothing.
    """
    return _pose_atom_block_index(
        jnp, block_type_ind, block_coord_offset, n_atoms_per_type, max_n_atoms_per_pose
    )


def _pose_atom_block_index(
    xp, block_type_ind, block_coord_offset, n_atoms_per_type, max_n_atoms_per_pose
):
    """:func:`pose_atom_block_index` in the array library ``xp``."""
    P = block_type_ind.shape[0]
    real_block = block_type_ind >= 0
    safe_t = xp.where(real_block, block_type_ind, 0)
    n_atoms_b = xp.where(real_block, n_atoms_per_type[safe_t], 0)
    end_offsets = block_coord_offset + n_atoms_b  # [P, B]

    atom_idx = xp.arange(max_n_atoms_per_pose)  # [N]
    in_block = (atom_idx[None, None, :] >= block_coord_offset[:, :, None]) & (
        atom_idx[None, None, :] < end_offsets[:, :, None]
    )  # [P, B, N]
    atom_is_real = in_block.any(axis=1)  # [P, N]
    block_for_atom = xp.argmax(in_block.astype(xp.int32), axis=1).astype(xp.int32)  # [P, N]
    P_ar = xp.arange(P)[:, None]
    local_for_atom = (atom_idx[None, :] - block_coord_offset[P_ar, block_for_atom]).astype(xp.int32)
    return block_for_atom, local_for_atom, atom_is_real


def scatter_per_atom(
    per_type_table: jax.Array,
    block_type_ind: jax.Array,
    block_coord_offset: jax.Array,
    n_atoms_per_type: jax.Array,
    max_n_atoms_per_pose: int,
    default: Any = 0,
) -> jax.Array:
    """Scatter a ``[n_types, max_n_atoms_per_block[, ...]]`` palette-level
    table into ``[P, max_n_atoms_per_pose[, ...]]`` pose-atom layout.

    A vectorised form of the numpy "per-pose, per-block slice-and-copy"
    loop, shared by the energy term setups. Works for float/int/bool
    per-atom tables via a single gather along the atom axis.

    ``default`` fills padding slots (non-real atoms). Uses the semantics
    of ``jnp.where(atom_is_real[..., None..None], gather, default)``.
    """
    block_for_atom, local_for_atom, atom_is_real = pose_atom_block_index(
        block_type_ind,
        block_coord_offset,
        n_atoms_per_type,
        max_n_atoms_per_pose,
    )  # [P, N], [P, N], [P, N]
    P = block_type_ind.shape[0]
    safe_bti = jnp.where(block_type_ind >= 0, block_type_ind, 0)
    # bti_of_atom[p, i] = block_type_ind[p, block_for_atom[p, i]]
    bti_of_atom = safe_bti[jnp.arange(P)[:, None], block_for_atom]  # [P, N]
    # gather per_type_table[bti_of_atom, local_for_atom]
    vals = per_type_table[bti_of_atom, local_for_atom]
    # Mask padding
    default_arr = jnp.asarray(default, dtype=vals.dtype)
    # Broadcast: vals may have trailing axes (e.g. [P, N, 3] for coords).
    extra_axes = vals.ndim - atom_is_real.ndim
    mask = atom_is_real.reshape(atom_is_real.shape + (1,) * extra_axes)
    return jnp.where(mask, vals, default_arr)


# --------------------------------------------------------------------- #
# Pose-level index cache + bulk scatter                                 #
# --------------------------------------------------------------------- #
#
# Per-pose-stack cache of the (block_for_atom, local_for_atom,
# atom_is_real, bti_of_atom) tuple. Every energy term computes this
# quantity once to drive palette-table scatter; memoising the result by
# ``id(pose_stack)`` (same convention as _BPL_CACHE) lets the 9-ish LJLK
# scatters, the 7-ish LKBall scatters, and the elec scatter share one.
_POSE_INDEX_CACHE: "collections.OrderedDict[int, tuple]" = collections.OrderedDict()


def get_pose_atom_index(pose_stack: Any, packed_block_types: Any = None) -> tuple:
    """Return cached (block_for_atom, local_for_atom, atom_is_real,
    bti_of_atom) for a pose stack, as numpy arrays.

    Every element is ``[P, N]`` int32 / bool. ``bti_of_atom[p, i]`` is
    the block-type index of the block that owns atom ``i`` in pose ``p``
    (the "safe" version - padding atoms read from bt 0; gate on
    ``atom_is_real`` before using the result).

    Keyed by ``id(pose_stack)`` so repeated setup calls across energy
    terms hit the cache.
    """
    if packed_block_types is None:
        packed_block_types = pose_stack.packed_block_types
    key = id(pose_stack)
    cached = _cache_get(_POSE_INDEX_CACHE, key)
    if cached is not None:
        return cached
    bti = np.asarray(pose_stack.block_type_ind, dtype=np.int32)
    offsets = np.asarray(pose_stack.block_coord_offset, dtype=np.int32)
    n_atoms_per_type = np.asarray(packed_block_types.n_atoms, dtype=np.int32)
    A = int(pose_stack.coords.shape[1])
    block_for_atom, local_for_atom, atom_is_real = _pose_atom_block_index(
        np, bti, offsets, n_atoms_per_type, A
    )
    # numpy does not clip an index past the end of a palette table
    local_for_atom = np.where(atom_is_real, local_for_atom, 0)
    bti_of_atom = np.take_along_axis(np.where(bti >= 0, bti, 0), block_for_atom, axis=1)
    result = (block_for_atom, local_for_atom, atom_is_real, bti_of_atom)
    _cache_put(_POSE_INDEX_CACHE, key, result, (pose_stack,))
    return result


def scatter_many_per_atom(
    tables: "tuple[jax.Array, ...]",
    pose_stack: Any,
    packed_block_types: Any = None,
    defaults: "tuple | None" = None,
) -> "tuple[jax.Array, ...]":
    """Batched ``scatter_per_atom`` for a set of per-BT palette tables.

    Computes ``pose_atom_block_index`` (+ ``bti_of_atom``) exactly once
    via :func:`get_pose_atom_index`, then performs a simple fancy-index
    gather per table, both on the host, where nothing is compiled for the
    shapes of the pose.

    Arguments
    ---------
    tables
        Tuple of per-BT tables shaped ``[n_types, max_n_atoms[, ...]]``.
        All tables share the same leading axes; trailing axes may vary
        (e.g. int/bool/float, vector/scalar).
    pose_stack
        The pose stack being scattered onto.
    packed_block_types
        Matching PBT; defaults to ``pose_stack.packed_block_types``.
    defaults
        Optional per-table default values for padding slots. If
        supplied must match ``len(tables)``. Defaults to zero of the
        table's dtype.
    """
    if packed_block_types is None:
        packed_block_types = pose_stack.packed_block_types
    if defaults is None:
        defaults = (0,) * len(tables)
    elif len(defaults) != len(tables):
        raise ValueError(
            f"defaults length {len(defaults)} does not match tables length {len(tables)}"
        )

    _, local_for_atom, atom_is_real, bti_of_atom = get_pose_atom_index(
        pose_stack, packed_block_types
    )

    outputs: list[jax.Array] = []
    for table, default in zip(tables, defaults):
        vals = np.asarray(table)[bti_of_atom, local_for_atom]
        default_arr = np.asarray(default, dtype=vals.dtype)
        extra_axes = vals.ndim - atom_is_real.ndim
        mask = atom_is_real.reshape(atom_is_real.shape + (1,) * extra_axes)
        outputs.append(as_jnp(np.where(mask, vals, default_arr)))
    return tuple(outputs)


def pose_atom_real_mask(
    block_type_ind: jax.Array,
    block_coord_offset: jax.Array,
    n_atoms_per_type: jax.Array,
    max_n_atoms_per_pose: int,
) -> jax.Array:
    """Return ``bool[P, max_n_atoms_per_pose]`` real-atom mask.

    Pure JAX convenience wrapper around :func:`pose_atom_block_index`.
    """
    _, _, atom_is_real = pose_atom_block_index(
        block_type_ind,
        block_coord_offset,
        n_atoms_per_type,
        max_n_atoms_per_pose,
    )
    return atom_is_real


# --------------------------------------------------------------------- #
# Pairwise bonded-path-length matrix                                     #
# --------------------------------------------------------------------- #


def _extract_static(pose_stack: Any, packed_block_types: Any) -> tuple:
    pbt = packed_block_types
    bti = jnp.asarray(pose_stack.block_type_ind, dtype=jnp.int32)
    offsets = jnp.asarray(pose_stack.block_coord_offset, dtype=jnp.int32)
    ibs = jnp.asarray(pose_stack.inter_block_bondsep, dtype=jnp.int32)
    n_atoms_per_type = jnp.asarray(pbt.n_atoms, dtype=jnp.int32)
    conn_atoms = jnp.asarray(pbt.conn_atoms, dtype=jnp.int32)
    intra_pd = jnp.asarray(pbt.intrares_path_distance, dtype=jnp.int32)
    max_n_atoms_per_pose = int(pose_stack.coords.shape[1])
    return (
        bti,
        offsets,
        ibs,
        n_atoms_per_type,
        conn_atoms,
        intra_pd,
        max_n_atoms_per_pose,
    )


@partial(jax.jit, static_argnames=("max_n_atoms_per_pose", "max_sep"))
def _pairwise_bpl_jit(
    block_type_ind: jax.Array,  # [P, B] int32
    block_coord_offset: jax.Array,  # [P, B] int32
    inter_block_bondsep: jax.Array,  # [P, B, B, C, C] int32
    n_atoms_per_type: jax.Array,  # [T] int32
    conn_atoms: jax.Array,  # [T, C] int32
    per_type_pair_table: jax.Array,  # [T, M, M] int32 - intra-block pair BPL
    max_n_atoms_per_pose: int,
    max_sep: int = MAX_COUNTPAIR_SEPARATION,
) -> jax.Array:
    """JIT-friendly core. Builds ``[P, N, N]`` pair BPL using Floyd-Warshall
    across residue-connection points.

    ``per_type_pair_table`` is the per-BT *intra-block* pair path-length
    table used for both the (atom -> conn) and (conn -> conn) intra-block
    edges. For the standard LJLK / HBond / LK-ball path this is
    ``intrares_path_distance`` from the PBT; for the elec path (which uses
    representative atom remapping) the caller should supply the
    ``intra_repr_path_distance`` table.

    Floyd-Warshall runs on the ``[B * C, B * C]`` connection-point graph
    per pose. For proteins of ≲1500 atoms (``B * C`` on the order of 2-300)
    this is a ≪10 ms ``lax.fori_loop``.
    """
    P, B = block_type_ind.shape
    C = conn_atoms.shape[1]
    Nn = B * C
    BIG = max_sep + 1

    real_block = block_type_ind >= 0
    safe_t = jnp.where(real_block, block_type_ind, 0)

    conn_atoms_pose = conn_atoms[safe_t]
    conn_atoms_pose = jnp.where(real_block[:, :, None], conn_atoms_pose, -1)
    valid_conn = conn_atoms_pose >= 0
    safe_ca = jnp.where(valid_conn, conn_atoms_pose, 0)

    # ---- Intra-block conn-conn edges ---- #
    pd_blocks = per_type_pair_table[safe_t]  # [P, B, M, M]
    pd_intra_conn = pd_blocks[
        jnp.arange(P)[:, None, None, None],
        jnp.arange(B)[None, :, None, None],
        safe_ca[:, :, :, None],
        safe_ca[:, :, None, :],
    ]  # [P, B, C, C]
    valid_intra = valid_conn[:, :, :, None] & valid_conn[:, :, None, :]
    pd_intra_conn = jnp.where(valid_intra, pd_intra_conn, BIG)

    # ---- Inter-block conn-conn edges ---- #
    ibs = inter_block_bondsep  # [P, B, B, C, C]
    valid_ba = valid_conn[:, :, None, :, None]
    valid_bb = valid_conn[:, None, :, None, :]
    ibs = jnp.where(valid_ba & valid_bb, ibs, BIG)
    block_diag_sel = jnp.arange(B)[:, None] == jnp.arange(B)[None, :]
    ibs = jnp.where(block_diag_sel[None, :, :, None, None], BIG, ibs)

    # Combine into a [P, B, B, C, C] unified table with intra-block on
    # the diagonal and inter-block elsewhere.
    pd_intra_full = jnp.zeros_like(ibs).at[:, jnp.arange(B), jnp.arange(B), :, :].set(pd_intra_conn)
    unified = jnp.where(block_diag_sel[None, :, :, None, None], pd_intra_full, ibs)

    # Reshape to [P, Nn, Nn]: node index = b * C + c.
    D = unified.transpose(0, 1, 3, 2, 4).reshape(P, Nn, Nn)
    diag_idx = jnp.arange(Nn)
    D = D.at[:, diag_idx, diag_idx].set(0)

    # ---- Floyd-Warshall ---- #
    def fw_step(k, D):
        Dk_row = jax.lax.dynamic_slice_in_dim(D, k, 1, axis=1)
        Dk_col = jax.lax.dynamic_slice_in_dim(D, k, 1, axis=2)
        return jnp.minimum(D, Dk_col + Dk_row)

    D = jax.lax.fori_loop(0, Nn, fw_step, D)
    D = jnp.minimum(D, max_sep)  # [P, Nn, Nn]

    # ---- Map every (p, i) to (block, local) ---- #
    n_atoms_b = jnp.where(real_block, n_atoms_per_type[safe_t], 0)
    end_offsets = block_coord_offset + n_atoms_b
    atom_idx = jnp.arange(max_n_atoms_per_pose)
    in_block = (atom_idx[None, None, :] >= block_coord_offset[:, :, None]) & (
        atom_idx[None, None, :] < end_offsets[:, :, None]
    )  # [P, B, N]
    atom_real = in_block.any(axis=1)  # [P, N]
    block_for_atom = jnp.argmax(in_block.astype(jnp.int32), axis=1).astype(jnp.int32)
    local_for_atom = (
        atom_idx[None, :] - block_coord_offset[jnp.arange(P)[:, None], block_for_atom]
    ).astype(jnp.int32)
    bti_of_atom = safe_t[jnp.arange(P)[:, None], block_for_atom]  # [P, N]

    # ---- Intra-block atom pair BPL ---- #
    # intra_bpl[p, i, j] = per_type_pair_table[bti_i, local_i, local_j]
    # only valid when block_for_atom[i] == block_for_atom[j].
    intra_bpl = per_type_pair_table[
        bti_of_atom[:, :, None],
        local_for_atom[:, :, None],
        local_for_atom[:, None, :],
    ]  # [P, N, N]

    # ---- Inter-block atom pair BPL ---- #
    # For each atom i: the intra-block distance from its local
    # position to each connection atom on its block.
    conn_atom_i = conn_atoms_pose[jnp.arange(P)[:, None], block_for_atom, :]
    valid_conn_i = valid_conn[jnp.arange(P)[:, None], block_for_atom, :]
    safe_conn_i = jnp.where(valid_conn_i, conn_atom_i, 0)

    # da[p, i, ca] = path inside i's block from local_i to the conn atom
    da = per_type_pair_table[
        bti_of_atom[:, :, None],
        local_for_atom[:, :, None],
        safe_conn_i,
    ]  # [P, N, C]
    da = jnp.where(valid_conn_i, da, BIG)

    # db[p, j, cb] = path inside j's block from the conn atom to local_j
    db = per_type_pair_table[
        bti_of_atom[:, :, None],
        safe_conn_i,
        local_for_atom[:, :, None],
    ]  # [P, N, C]
    db = jnp.where(valid_conn_i, db, BIG)

    # Gather the connection-graph distance.
    node_i = block_for_atom[:, :, None] * C + jnp.arange(C)[None, None, :]
    node_j = block_for_atom[:, :, None] * C + jnp.arange(C)[None, None, :]

    Dg = D[
        jnp.arange(P)[:, None, None, None, None],
        node_i[:, :, None, :, None],
        node_j[:, None, :, None, :],
    ]  # [P, N, N, C, C]

    combined = da[:, :, None, :, None] + Dg + db[:, None, :, None, :]
    inter_bpl = jnp.min(combined, axis=(-1, -2))
    inter_bpl = jnp.minimum(inter_bpl, max_sep)

    same_block = block_for_atom[:, :, None] == block_for_atom[:, None, :]
    intra_bpl_clamped = jnp.minimum(intra_bpl, max_sep)
    bpl = jnp.where(same_block, intra_bpl_clamped, inter_bpl)

    real_pair = atom_real[:, :, None] & atom_real[:, None, :]
    bpl = jnp.where(real_pair, bpl, max_sep)
    return bpl.astype(jnp.int32)


# Per-pose-stack cache for the APSP bonded-path-length matrix. Keyed by
# ``id(pose_stack)`` so any energy term computing this expensive quantity
# reuses the first result. Bounded LRU (``_CACHE_CAP``): a batched sweep of
# many pose stacks evicts old entries instead of leaking [P, N, N] arrays.
_BPL_CACHE: "collections.OrderedDict[int, jax.Array]" = collections.OrderedDict()


def pairwise_bonded_path_length(
    pose_stack: Any,
    packed_block_types: Any = None,
    max_sep: int = MAX_COUNTPAIR_SEPARATION,
    table: Any = None,
) -> jnp.ndarray:
    """Build the exact ``[P, N, N]`` bonded-path-length matrix.

    ``table`` replaces ``packed_block_types.intrares_path_distance`` for the
    distances inside a block and from an atom to its block's connection
    atoms; see :func:`ligand_path_table`.

    For intra-residue pairs the value is
    ``packed_block_types.intrares_path_distance[bt, a, b]``.

    For cross-residue pairs an APSP (all-pairs shortest
    paths) is first run over the residue-connection-point graph, so that the
    shortest path between any two connection points in the pose is
    known, threading through any number of intermediate residues. Each
    atom's intra-block distance to a connection point is then
    combined with the inter-connection APSP distance:

        out[A, B] = min over (ca on A's block, cb on B's block) of:
            intra_path(A, conn_atom_ca) + conn_apsp[(ba, ca), (bb, cb)]
            + intra_path(conn_atom_cb, B)

    Values are clipped above by ``max_sep`` (the weight function
    returns 1.0 for anything ``> 4`` so the clip is only for integer
    bookkeeping).

    This mirrors the ``CountPair::inter_block_separation`` logic and
    the APSP-based ``min_block_bondsep`` tensor built by
    ``PoseStackBuilder._find_inter_block_separation_*`` in upstream.
    The direct ``inter_block_bondsep`` connection distance alone (1 for
    peptide-bonded pairs, max_sep otherwise) is correct for adjacent
    residues but misses multi-residue paths -- e.g. res_i:C -> res_{i+2}:N
    is 4 bonds, which must receive the 0.2 "1-4 interaction" weight rather
    than the full weight that ``max_sep`` implies. The APSP relaxation
    below recovers those paths.

    Implemented as a ``jax.jit``'d routine; the Floyd-Warshall relaxation
    over residue-connection points runs via ``lax.fori_loop`` and the
    atom-level combine uses broadcasted gather. For a 1ubq-class pose
    (~1200 atoms, ~70 blocks) this returns in ~10 ms once the XLA graph
    has been cached for this shape.

    Parameters
    ----------
    pose_stack
        A :class:`~jtmol.pose.pose_stack.PoseStack`. Read:
        ``block_type_ind``, ``block_coord_offset``,
        ``inter_block_bondsep``, and ``coords.shape[1]``.
    packed_block_types
        The matching :class:`~jtmol.pose.packed_block_types.PackedBlockTypes`.
        Defaults to ``pose_stack.packed_block_types``.
    max_sep
        Upper clamp on the integer path length. Defaults to
        :data:`MAX_COUNTPAIR_SEPARATION`.

    Returns
    -------
    ``jnp.int32[n_poses, max_n_atoms_per_pose, max_n_atoms_per_pose]``
        Every pair (including ``i == j`` which reads 0 from
        ``intrares_path_distance``) gets a chemical-bond path length.
        Cross-residue pairs for which no connection pair can reach
        within ``max_sep`` bonds are left at ``max_sep``.
    """
    if packed_block_types is None:
        packed_block_types = pose_stack.packed_block_types

    # Per-pose-stack memoisation - same (pose_stack, max_sep) call from
    # LJLK / LKBall / HBond / elec should hit the cache without redoing
    # the APSP. Keyed by object ``id`` (pose stacks are long-lived
    # containers and not hashable as pytrees), with ``max_sep`` in the
    # key too to respect the rare callers that change it.
    cache_key = (id(pose_stack), int(max_sep), None if table is None else id(table))
    cached = _cache_get(_BPL_CACHE, cache_key)
    if cached is not None:
        return cached

    (
        bti,
        offsets,
        ibs,
        n_atoms_per_type,
        conn_atoms,
        intra_pd,
        max_n_atoms_per_pose,
    ) = _extract_static(pose_stack, packed_block_types)

    result = _pairwise_bpl_jit(
        bti,
        offsets,
        ibs,
        n_atoms_per_type,
        conn_atoms,
        intra_pd if table is None else jnp.asarray(table, dtype=jnp.int32),
        max_n_atoms_per_pose,
        max_sep,
    )
    _cache_put(
        _BPL_CACHE, cache_key, result, (pose_stack,) if table is None else (pose_stack, table)
    )
    return result


@partial(jax.jit, static_argnames=("max_n_atoms_per_pose", "max_sep"))
def _pairwise_bpl_direct_jit(
    block_type_ind: jax.Array,  # [P, B] int32
    block_coord_offset: jax.Array,  # [P, B] int32
    inter_block_bondsep: jax.Array,  # [P, B, B, C, C] int32
    n_atoms_per_type: jax.Array,  # [T] int32
    conn_atoms: jax.Array,  # [T, C] int32
    per_type_intra_rpd: jax.Array,  # [T, M, M] int32
    per_type_inter_rpd: jax.Array,  # [T, M, M] int32 (path_distance[a, rep[b]])
    max_n_atoms_per_pose: int,
    max_sep: int = MAX_COUNTPAIR_SEPARATION,
) -> jax.Array:
    """Direct (no-APSP) variant - uses ``inter_block_bondsep`` only for
    1-hop cross-residue connections. Matches upstream's elec
    ``inter_block_separation`` semantics: intra-block uses
    ``intra_repr_path_distance`` (= ``path[rep[a], rep[b]]``), cross-block
    uses ``inter_repr_path_distance`` (= ``path[conn_atom, rep[.]]``) plus
    ``inter_block_bondsep``.

    Does NOT run Floyd-Warshall because the elec path-length convention
    only follows one connection hop.
    """
    P, B = block_type_ind.shape
    C = conn_atoms.shape[1]

    real_block = block_type_ind >= 0
    safe_t = jnp.where(real_block, block_type_ind, 0)
    n_atoms_b = jnp.where(real_block, n_atoms_per_type[safe_t], 0)

    conn_atoms_pose = conn_atoms[safe_t]
    conn_atoms_pose = jnp.where(real_block[:, :, None], conn_atoms_pose, -1)
    valid_conn = conn_atoms_pose >= 0

    # Map every (p, i) to (block, local).
    end_offsets = block_coord_offset + n_atoms_b
    atom_idx = jnp.arange(max_n_atoms_per_pose)
    in_block = (atom_idx[None, None, :] >= block_coord_offset[:, :, None]) & (
        atom_idx[None, None, :] < end_offsets[:, :, None]
    )
    atom_real = in_block.any(axis=1)
    block_for_atom = jnp.argmax(in_block.astype(jnp.int32), axis=1).astype(jnp.int32)
    local_for_atom = (
        atom_idx[None, :] - block_coord_offset[jnp.arange(P)[:, None], block_for_atom]
    ).astype(jnp.int32)
    bti_of_atom = safe_t[jnp.arange(P)[:, None], block_for_atom]  # [P, N]

    # Intra-block pair BPL: per_type_intra_rpd[bti_i, local_i, local_j]
    intra_bpl = per_type_intra_rpd[
        bti_of_atom[:, :, None],
        local_for_atom[:, :, None],
        local_for_atom[:, None, :],
    ]  # [P, N, N]
    intra_bpl_clamped = jnp.minimum(intra_bpl, max_sep)

    # Inter-block pair BPL:
    #   best = min_{ca, cb} [per_type_inter_rpd[bti_i, ca_atom, local_i]
    #                        + inter_block_bondsep[p, ba, bb, ca, cb]
    #                        + per_type_inter_rpd[bti_j, cb_atom, local_j]]
    # Read the conn-atom indices (per-BT) for each atom's owning block.
    conn_atom_i = conn_atoms_pose[jnp.arange(P)[:, None], block_for_atom, :]
    valid_conn_i = valid_conn[jnp.arange(P)[:, None], block_for_atom, :]
    safe_conn_i = jnp.where(valid_conn_i, conn_atom_i, 0)

    # da[p, i, ca] = per_type_inter_rpd[bti_i, ca_atom, local_i]
    da = per_type_inter_rpd[bti_of_atom[:, :, None], safe_conn_i, local_for_atom[:, :, None]]
    da = jnp.where(valid_conn_i, da, max_sep + 1)

    # db[p, j, cb] = per_type_inter_rpd[bti_j, cb_atom, local_j]
    db = per_type_inter_rpd[bti_of_atom[:, :, None], safe_conn_i, local_for_atom[:, :, None]]
    db = jnp.where(valid_conn_i, db, max_sep + 1)

    # Gather inter_block_bondsep entries into [P, N, N, C, C].
    # ibs[p, ba, bb, ca, cb]. ba = block_for_atom[p, i], bb = block_for_atom[p, j].
    ibs_gather = inter_block_bondsep[
        jnp.arange(P)[:, None, None, None, None],
        block_for_atom[:, :, None, None, None],
        block_for_atom[:, None, :, None, None],
        jnp.arange(C)[None, None, None, :, None],
        jnp.arange(C)[None, None, None, None, :],
    ]  # [P, N, N, C, C]

    # Combine (outer sum over ca, cb).
    combined = da[:, :, None, :, None] + ibs_gather + db[:, None, :, None, :]
    inter_bpl = jnp.min(combined, axis=(-1, -2))
    inter_bpl = jnp.minimum(inter_bpl, max_sep)

    same_block = block_for_atom[:, :, None] == block_for_atom[:, None, :]
    bpl = jnp.where(same_block, intra_bpl_clamped, inter_bpl)

    real_pair = atom_real[:, :, None] & atom_real[:, None, :]
    bpl = jnp.where(real_pair, bpl, max_sep)
    return bpl.astype(jnp.int32)


# Cache for elec-style direct bpl, same lifecycle semantics as
# :data:`_BPL_CACHE`. Keyed by ``(id(pose_stack), id(intra_rpd),
# id(inter_rpd), max_sep)`` so callers with different rep tables don't
# collide.
_BPL_DIRECT_CACHE: "collections.OrderedDict[tuple, jax.Array]" = collections.OrderedDict()


def pair_bonded_path_length_direct(
    pose_stack: Any,
    packed_block_types: Any,
    per_type_intra_rpd: jax.Array,
    per_type_inter_rpd: jax.Array,
    max_sep: int = MAX_COUNTPAIR_SEPARATION,
) -> jax.Array:
    """Elec-style pair BPL: uses rep-remapped tables + direct inter-bondsep
    (no APSP over connection points).

    Memoised per ``(id(pose_stack), id(intra_rpd), id(inter_rpd),
    max_sep)`` so repeated setup calls of the elec term amortise the
    jit compilation + gather work.
    """
    cache_key = (
        id(pose_stack),
        id(per_type_intra_rpd),
        id(per_type_inter_rpd),
        int(max_sep),
    )
    cached = _cache_get(_BPL_DIRECT_CACHE, cache_key)
    if cached is not None:
        return cached
    bti = jnp.asarray(pose_stack.block_type_ind, dtype=jnp.int32)
    offsets = jnp.asarray(pose_stack.block_coord_offset, dtype=jnp.int32)
    ibs = jnp.asarray(pose_stack.inter_block_bondsep, dtype=jnp.int32)
    n_atoms_per_type = jnp.asarray(packed_block_types.n_atoms, dtype=jnp.int32)
    conn_atoms = jnp.asarray(packed_block_types.conn_atoms, dtype=jnp.int32)
    max_n_atoms_per_pose = int(pose_stack.coords.shape[1])
    result = _pairwise_bpl_direct_jit(
        bti,
        offsets,
        ibs,
        n_atoms_per_type,
        conn_atoms,
        jnp.asarray(per_type_intra_rpd, dtype=jnp.int32),
        jnp.asarray(per_type_inter_rpd, dtype=jnp.int32),
        max_n_atoms_per_pose,
        max_sep,
    )
    _cache_put(
        _BPL_DIRECT_CACHE,
        cache_key,
        result,
        (pose_stack, per_type_intra_rpd, per_type_inter_rpd),
    )
    return result


# --------------------------------------------------------------------- #
# Bonded path length for a list of atom pairs (host side)                #
# --------------------------------------------------------------------- #
#
# The two functions below give the same values as the ``[P, N, N]`` matrices
# above, for chosen pairs of one pose only. A neighbour-list scorer needs the
# separation of a few tens of pairs per atom, so building the whole matrix
# (and compiling its builder for every atom count) is wasted work there.


def _pair_layout(pose_stack: Any, pbt: Any, atoms, pose: int) -> tuple:
    """Block, block type and in-block index of each atom in ``atoms`` (one pose)."""
    bti = np.asarray(pose_stack.block_type_ind)[pose]
    offsets = np.asarray(pose_stack.block_coord_offset)[pose]
    real = np.nonzero(bti >= 0)[0]
    real = real[np.argsort(offsets[real], kind="stable")]
    block = real[np.searchsorted(offsets[real], atoms, side="right") - 1]
    return block, bti[block], atoms - offsets[block]


def _conn_atoms_per_block(pose_stack: Any, pbt: Any, pose: int) -> np.ndarray:
    """``[B, C]`` in-block index of each connection atom, -1 where absent."""
    bti = np.asarray(pose_stack.block_type_ind)[pose]
    conn = np.asarray(pbt.conn_atoms)[np.where(bti >= 0, bti, 0)]
    return np.where((bti >= 0)[:, None], conn, -1)


def _min_through_connections(da, link, db, max_sep: int) -> np.ndarray:
    """``min over (ca, cb) of da[e, ca] + link[e, ca, cb] + db[e, cb]``, clamped."""
    total = da[:, :, None] + link + db[:, None, :]
    return np.minimum(total.min(axis=(1, 2)), max_sep)


# Per thread, the result of the last call of connection_path_lengths and what
# it was asked for. The setup of a list scorer asks four times for one
# structure. The entry holds its arrays, so their identity stays their own.
_LAST_CONNECTION_PATHS = threading.local()


def connection_path_lengths(
    pose_stack: Any, pbt: Any, pose: int = 0, max_sep: int = MAX_COUNTPAIR_SEPARATION
) -> np.ndarray:
    """``[B, C, B, C]`` bonds between the connection atoms of one pose, clamped
    to ``max_sep``. The array is shared between callers and read-only."""
    from scipy.sparse.csgraph import csgraph_from_dense, dijkstra

    asked = (pose_stack.inter_block_bondsep, pose_stack.block_type_ind, pbt)
    held, at, last = getattr(_LAST_CONNECTION_PATHS, "entry", ((), None, None))
    if at == (pose, max_sep) and all(a is b for a, b in zip(asked, held)):
        return last

    table = np.asarray(pbt.intrares_path_distance)
    conn = _conn_atoms_per_block(pose_stack, pbt, pose)  # [B, C]
    B, C = conn.shape
    valid = conn >= 0
    safe = np.where(valid, conn, 0)
    bti = np.asarray(pose_stack.block_type_ind)[pose]
    safe_t = np.where(bti >= 0, bti, 0)

    # Shortest paths between connection points. Nodes are (block, connection);
    # edges run inside a block and across each inter-block bond. A path of
    # max_sep or more is clamped to max_sep, so edges that long are left out.
    # Unbonded blocks are stored at max_sep; keeping those edges would make
    # the graph dense and the search quadratic in the number of blocks.
    graph = np.full((B, C, B, C), np.inf)
    inter = np.asarray(pose_stack.inter_block_bondsep)[pose].transpose(0, 2, 1, 3)  # [B, C, B, C]
    ok = valid[:, :, None, None] & valid[None, None, :, :] & (inter < max_sep)
    graph[ok] = inter[ok]
    blocks = np.arange(B)
    intra = table[safe_t[:, None, None], safe[:, :, None], safe[:, None, :]]  # [B, C, C]
    graph[blocks, :, blocks, :] = np.where(
        valid[:, :, None] & valid[:, None, :] & (intra < max_sep), intra, np.inf
    )
    graph = graph.reshape(B * C, B * C)
    np.fill_diagonal(graph, 0.0)
    dist = dijkstra(csgraph_from_dense(graph, null_value=np.inf), limit=max_sep)
    dist = np.minimum(dist, max_sep).astype(np.int64).reshape(B, C, B, C)
    dist.flags.writeable = False
    _LAST_CONNECTION_PATHS.entry = (asked, (pose, max_sep), dist)
    return dist


def bonded_path_length_at(
    pose_stack: Any,
    pbt: Any,
    i,
    j,
    pose: int = 0,
    max_sep: int = MAX_COUNTPAIR_SEPARATION,
    table: Any = None,
) -> np.ndarray:
    """:func:`pairwise_bonded_path_length` of pose ``pose`` at the real atoms ``(i, j)``.

    ``table`` replaces the palette's in-block path distances from each atom
    to the other atoms of its block; the paths between connection atoms keep
    the palette's.
    """
    i, j = np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64)
    atom_table = np.asarray(pbt.intrares_path_distance if table is None else table)
    conn = _conn_atoms_per_block(pose_stack, pbt, pose)  # [B, C]
    valid = conn >= 0
    safe = np.where(valid, conn, 0)
    dist = connection_path_lengths(pose_stack, pbt, pose, max_sep)

    bi, ti, li = _pair_layout(pose_stack, pbt, i, pose)
    bj, tj, lj = _pair_layout(pose_stack, pbt, j, pose)
    big = max_sep + 1
    # Two atoms are no closer than the nearest connection points of their
    # blocks, so the sum is needed only where those are within max_sep.
    out = np.full(i.shape, max_sep, dtype=np.int64)
    e = np.nonzero(dist.min(axis=(1, 3))[bi, bj] < max_sep)[0]
    bi_e, bj_e = bi[e], bj[e]
    da = np.where(valid[bi_e], atom_table[ti[e, None], li[e, None], safe[bi_e]], big)  # [E, C]
    db = np.where(valid[bj_e], atom_table[tj[e, None], safe[bj_e], lj[e, None]], big)
    out[e] = _min_through_connections(da, dist[bi_e, :, bj_e, :], db, max_sep)
    same = bi == bj
    out[same] = np.minimum(atom_table[ti[same], li[same], lj[same]], max_sep)
    return out.astype(np.int32)


def bonded_path_length_direct_at(
    pose_stack: Any,
    pbt: Any,
    per_type_intra_rpd,
    per_type_inter_rpd,
    i,
    j,
    pose: int = 0,
    max_sep: int = MAX_COUNTPAIR_SEPARATION,
) -> np.ndarray:
    """:func:`pair_bonded_path_length_direct` of pose ``pose`` at the real atoms ``(i, j)``."""
    i, j = np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64)
    intra, inter = np.asarray(per_type_intra_rpd), np.asarray(per_type_inter_rpd)
    conn = _conn_atoms_per_block(pose_stack, pbt, pose)
    valid = conn >= 0
    safe = np.where(valid, conn, 0)
    bondsep = np.asarray(pose_stack.inter_block_bondsep)[pose]  # [B, B, C, C]

    bi, ti, li = _pair_layout(pose_stack, pbt, i, pose)
    bj, tj, lj = _pair_layout(pose_stack, pbt, j, pose)
    big = max_sep + 1
    # As in bonded_path_length_at: only blocks bonded within max_sep need the sum.
    out = np.full(i.shape, max_sep, dtype=np.int64)
    e = np.nonzero(bondsep.min(axis=(2, 3))[bi, bj] < max_sep)[0]
    bi_e, bj_e = bi[e], bj[e]
    da = np.where(valid[bi_e], inter[ti[e, None], safe[bi_e], li[e, None]], big)  # [E, C]
    db = np.where(valid[bj_e], inter[tj[e, None], safe[bj_e], lj[e, None]], big)
    out[e] = _min_through_connections(da, bondsep[bi_e, bj_e], db, max_sep)
    same = bi == bj
    out[same] = np.minimum(intra[ti[same], li[same], lj[same]], max_sep)
    return out.astype(np.int32)


def _ligand_typed_atoms(pose_stack: Any, pbt: Any, rosetta_typed, pose: int):
    """Per atom of one pose: is it ligand-typed, is its whole block, and its
    block. None when no block of the pose could hold a pair the rule changes."""
    # Kept on the palette: the neighbour-list scorers ask at every rebuild.
    ligand_by_type = kept_on(
        pbt,
        ("ligand typed", frozenset(rosetta_typed)),
        lambda: [
            np.array([a.atom_type not in rosetta_typed for a in bt.atoms], dtype=bool)
            for bt in pbt.active_block_types
        ],
    )
    bti = np.asarray(pose_stack.block_type_ind)[pose]
    # A lone ligand-typed atom in a block of Rosetta types (the thiol hydrogen
    # of CYS) has no partner the rule could apply to.
    if not any(
        ligand_by_type[t].sum() >= 2 or ligand_by_type[t].all() for t in np.unique(bti[bti >= 0])
    ):
        return None
    offsets = np.asarray(pose_stack.block_coord_offset)[pose]
    n_atoms = int(pose_stack.coords.shape[1])
    ligand = np.zeros(n_atoms, dtype=bool)
    all_ligand = np.zeros(n_atoms, dtype=bool)
    block = np.full(n_atoms, -1, dtype=np.int32)
    for b in np.flatnonzero(bti >= 0):
        flags = ligand_by_type[bti[b]]
        span = slice(offsets[b], offsets[b] + len(flags))
        ligand[span] = flags
        all_ligand[span] = flags.all()
        block[span] = b
    return ligand, all_ligand, block


def ligand_path_table(pbt: Any, rosetta_typed) -> np.ndarray:
    """Path distances inside each block type as tmol 1.0.0's LJ and LK kernels
    read them: a path of three or four bonds between two ligand-typed atoms
    of a block type is 5.

    The kernels measure an atom's distance to its block's connection atoms in
    this table too, so an atom three bonds from a ligand-typed connection
    atom is five from it, and a pair that joins through that connection is
    further apart than its bonds say. Electrostatics reads the plain table.
    Kept on the palette, which the neighbour-list scorers ask at every
    rebuild.
    """

    def build():
        table = np.array(pbt.intrares_path_distance)
        for t, bt in enumerate(pbt.active_block_types):
            ligand = np.array([a.atom_type not in rosetta_typed for a in bt.atoms])
            n = len(ligand)
            block = table[t, :n, :n]
            block[(ligand[:, None] & ligand[None, :]) & ((block == 3) | (block == 4))] = 5
        return table

    return kept_on(pbt, ("ligand paths", frozenset(rosetta_typed)), build)


def ljlk_bonded_path_length_at(
    pose_stack: Any, pbt: Any, rosetta_typed, plain, i, j, pose: int = 0
):
    """The separations the LJ and LK terms weight the pairs ``(i, j)`` by.

    ``plain`` is :func:`bonded_path_length_at` at those pairs, which is the
    answer for a pose without ligand-typed atoms.
    """
    if _ligand_typed_atoms(pose_stack, pbt, rosetta_typed, pose) is None:
        return plain
    separation = bonded_path_length_at(
        pose_stack, pbt, i, j, pose, table=ligand_path_table(pbt, rosetta_typed)
    )
    return ligand_count_pair_at(pose_stack, pbt, rosetta_typed, separation, i, j, pose)


def ligand_count_pair_at(pose_stack: Any, pbt: Any, rosetta_typed, separation, i, j, pose: int = 0):
    """Count-pair separations of the atom pairs ``(i, j)`` of one pose, with
    upstream's rule for atoms outside the Rosetta types.

    A pair of ligand-typed atoms three or four bonds apart interacts at full
    weight, which is encoded as a separation of 5. Within a block the rule
    follows the two atoms; between blocks it applies when every atom of both
    block types is ligand-typed. This is what tmol 1.0.0's LJ/LK and
    electrostatics kernels do (``crossover_3full``), each on its own
    separations; lk_ball and hbond keep the plain ones. The atoms of an ion
    or a metal cluster are ligand-typed. ``separation``, ``i`` and ``j``
    broadcast against each other. ``separation`` is returned as it came when
    the pose has no such atoms.
    """
    flags = _ligand_typed_atoms(pose_stack, pbt, rosetta_typed, pose)
    if flags is None:
        return separation
    ligand, all_ligand, block = flags
    separation = np.asarray(separation)
    full = np.where(block[i] == block[j], ligand[i] & ligand[j], all_ligand[i] & all_ligand[j])
    return np.where(full & ((separation == 3) | (separation == 4)), 5, separation).astype(
        separation.dtype
    )


def with_ligand_count_pair(
    pose_stack: Any, pbt: Any, rosetta_typed, bonded_path_length: Array
) -> Array:
    """The ``[P, N, N]`` matrix with :func:`ligand_count_pair_at` applied."""
    n_poses, n_atoms = bonded_path_length.shape[:2]
    changed = [
        pose
        for pose in range(n_poses)
        if _ligand_typed_atoms(pose_stack, pbt, rosetta_typed, pose) is not None
    ]
    if not changed:
        return bonded_path_length
    atoms = np.arange(n_atoms)
    out = np.array(bonded_path_length)
    for pose in changed:
        out[pose] = ligand_count_pair_at(
            pose_stack, pbt, rosetta_typed, out[pose], atoms[:, None], atoms[None, :], pose
        )
    return jnp.asarray(out, dtype=bonded_path_length.dtype)


__all__ = [
    "MAX_COUNTPAIR_SEPARATION",
    "connectivity_weight",
    "pose_atom_block_index",
    "scatter_per_atom",
    "scatter_many_per_atom",
    "get_pose_atom_index",
    "pose_atom_real_mask",
    "pairwise_bonded_path_length",
    "pair_bonded_path_length_direct",
    "connection_path_lengths",
    "ligand_path_table",
    "ljlk_bonded_path_length_at",
    "bonded_path_length_at",
    "bonded_path_length_direct_at",
    "ligand_count_pair_at",
    "with_ligand_count_pair",
]
