"""The arrays of the list scorer as a compiled function of block types and
coordinates.

:func:`~jtmol.nonbonded.multipose.setup_s2` and
:func:`~jtmol.nonbonded.fast.s2_arrays` build the neighbour lists and the
parameter arrays of one structure on the host. The functions here build the
same arrays on the device, for one structure or mapped over a stack of them:

:func:`topology`
    Everything that follows from the block types alone: the parameters of
    every atom, the donors and acceptors, and what the count-pair separations
    are read from. All of it is gathered from tables indexed by block type
    (:func:`palette_tables`).

:func:`lists`
    Everything that depends on the coordinates: the pair lists, the
    separations and parameters of their entries and the gather tables of the
    reverse passes.

:func:`structure`
    Both of the above and the states of the bonded terms, which follow from
    the block types and the bonds between blocks (:func:`rest_tables`): the
    arguments of the list energy for one structure.
    :func:`~jtmol.nonbonded.batch.batch_scorer` maps it over the structures
    of a size cell.

The pair search writes one bit per atom pair into ``[N, N / 32]`` words in a
single pass over the distance matrix. Each list is then read out of the
words by gathers: the entry at a list position is found by a binary search
over the running bit count, and the position of a pair by a bit count below
it. Lists come out in the order of the host builder, ``(i, j)`` ascending,
so the arrays of the two builders are equal element by element.

The search tests every pair of atoms, where the host builder asks a k-d
tree. Its cost grows with the square of the atom count and its memory with
an eighth of a byte per pair, which suits structures of thousands of atoms
on an accelerator.

Every list has a fixed length. :func:`lists` reports the length each list
needs, and the caller builds a structure whose lists do not fit again: at
those lengths, or on the host.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.nonbonded import bonded
from jtmol.nonbonded.fast import _ATOM_BITS, _ROW, count_class, pair_types
from jtmol.nonbonded.multipose import _LKBALL_ATOM, _SIDE_FIELDS
from jtmol.score.common.count_pair import (
    MAX_COUNTPAIR_SEPARATION,
    ligand_path_table,
    pose_atom_block_index,
)

_U = jnp.uint32
_SEP = MAX_COUNTPAIR_SEPARATION
# Padded atoms up to which the callers build lists here. The pair search may
# hold a float64 per atom pair of one structure, 2 GB at this size, and a
# larger structure is as quick through the k-d tree of the host builder.
MAX_ATOMS = 16384
# lk_ball type parameters of a list entry, by the side of the pair they are read from.
_LK_PAIR = (
    ("i", "lj_radius"), ("j", "lj_radius"), ("i", "lk_dgfree"), ("i", "lk_lambda"),
    ("j", "lk_volume"), ("i", "is_donor"), ("j", "is_donor"), ("i", "is_hydroxyl"),
    ("j", "is_hydroxyl"), ("i", "is_polarh"), ("j", "is_polarh"), ("i", "is_acceptor"),
    ("j", "is_acceptor"), ("i", "is_carbon_lk"), ("j", "is_carbon_lk"),
)  # fmt: skip


# --------------------------------------------------------------------------- #
# bit matrices                                                                 #
# --------------------------------------------------------------------------- #
def _popcount(words):
    return jax.lax.population_count(words).astype(jnp.int32)


def _row_count(words):
    """Number of set bits in each row of ``words``."""
    return _popcount(words).sum(axis=1, dtype=jnp.int32)


def _pack(flags):
    """``[..., 32 * G]`` flags as ``[..., G]`` words, flag ``k`` in bit ``k % 32``."""
    grouped = flags.reshape(flags.shape[:-1] + (-1, 32)).astype(_U)
    return (grouped << jnp.arange(32, dtype=_U)).sum(axis=-1, dtype=_U)


def _pack_row(flags):
    """``[N]`` flags as ``[G]`` words."""
    return _pack(jnp.pad(flags, (0, -flags.shape[0] % 32)))


def _select_bit(word, k):
    """Position of set bit number ``k`` (from 0) of each word."""
    pos = jnp.zeros_like(k)
    for width in (16, 8, 4, 2, 1):
        low = _popcount((word >> pos.astype(_U)) & _U((1 << width) - 1))
        up = k >= low
        k = k - jnp.where(up, low, 0)
        pos = pos + jnp.where(up, width, 0)
    return pos


# Elements that :func:`_running_sum` adds up in one product with a matrix.
_SUM_BLOCK = 64


def _running_sum(x):
    """``jnp.cumsum(x)`` for non-negative int32 ``x`` ``[n]`` whose sums over
    ``_SUM_BLOCK`` elements stay below ``2**24``.

    A CPU computes a running sum as a tree of reductions over padded windows,
    forty times slower than the sum. The sums inside blocks are a matrix
    product there, exact in float32, and only the blocks are summed on.
    """
    if jax.default_backend() != "cpu":
        return jnp.cumsum(x)
    n = x.shape[0]
    blocks = jnp.pad(x, (0, -n % _SUM_BLOCK)).reshape(-1, _SUM_BLOCK).astype(jnp.float32)
    ones = np.triu(np.ones((_SUM_BLOCK, _SUM_BLOCK), np.float32))
    inside = (blocks @ ones).astype(jnp.int32)
    total = inside[:, -1]
    start = jnp.cumsum(total) - total
    return (start[:, None] + inside).reshape(-1)[:n]


def _entries(words, cap: int):
    """The set bits of ``words`` ``[R, G]`` in row-major order.

    Returns ``(row, col, n, before)``: row and column of the bit at each of
    ``cap`` list positions, the number of set bits, and per word the number
    of set bits before it. Positions from ``n`` on hold no entry.
    """
    flat = words.reshape(-1)
    count = _popcount(flat)
    end = _running_sum(count)
    slot = jnp.arange(cap, dtype=jnp.int32)
    if jax.default_backend() == "cpu":
        # A slot lies in the last word that begins at it or before it. The
        # scatter and the running sum take a tenth of the search on a CPU.
        begins = jnp.zeros(cap, jnp.int32).at[end - count].add(1, mode="drop")
        word = _running_sum(begins) - 1
    else:
        word = jnp.searchsorted(end, slot, side="right", method="scan_unrolled")
    word = jnp.minimum(word, flat.shape[0] - 1).astype(jnp.int32)
    before = end - count
    bit = _select_bit(flat[word], slot - before[word])
    width = words.shape[1]
    return word // width, (word % width) * 32 + bit, end[-1], before.reshape(words.shape)


def _position(words, before, row, col):
    """List position of the set bit ``(row, col)`` in the order of :func:`_entries`."""
    word = col // 32
    below = words[row, word] & ((_U(1) << (col % 32).astype(_U)) - _U(1))
    return before[row, word] + _popcount(below)


def _above(n: int, width: int):
    """``[n, width]`` words with the bits ``j > i`` of row ``i`` set."""
    i = jnp.arange(n, dtype=jnp.int32)[:, None]
    low = 32 * jnp.arange(width, dtype=jnp.int32)[None, :]
    partial = ~_U(0) << jnp.clip(i - low + 1, 0, 31).astype(_U)
    return jnp.where(low > i, ~_U(0), jnp.where(low + 31 <= i, _U(0), partial))


# Pair tests of one pass over the distance matrices of several conformations.
# A pass costs a few kernel launches whatever the number of conformations in
# it, so the conformations of a joint list are searched a pass at a time and
# not one by one.
_PAIR_TESTS = 1 << 28


def _passes(refs, n_tests: int):
    """``refs`` ``[R, N, 3]`` as ``[passes, R / passes, N, 3]`` with at most
    ``_PAIR_TESTS`` pair tests in a pass, of ``n_tests`` per conformation.
    The first conformation fills the last pass, which leaves the union of
    the conformations as it is."""
    n_refs = refs.shape[0]
    n_passes = -(-n_refs // max(1, min(n_refs, _PAIR_TESTS // max(n_tests, 1))))
    size = -(-n_refs // n_passes)
    fill = jnp.broadcast_to(refs[:1], (n_passes * size - n_refs,) + refs.shape[1:])
    return jnp.concatenate([refs, fill]).reshape((n_passes, size) + refs.shape[1:])


def _neighbour_words(refs, real, reach):
    """``[N, G]`` words: bit ``j`` of row ``i`` is set when the real atoms
    ``i != j`` are within ``reach`` of each other in one of ``refs`` ``[R, N, 3]``.

    Distances are taken in float64 and compared as the host search does, so
    a pair at the edge of the range falls on the same side in both.
    """
    n = refs.shape[1]
    width = -(-n // 32)
    reach2 = jnp.asarray(reach, jnp.float64) ** 2

    def add(words, c):
        c = c.astype(jnp.float64)
        cj = jnp.pad(c, ((0, 0), (0, 32 * width - n), (0, 0))).reshape(-1, width, 32, 3)
        # Bit b of a word is the test against atom b of its group, three
        # plain products per pair. The 32 tests of a word and the
        # conformations of the pass are one reduction, so nothing of the
        # size of the distance matrix is written: a byte per atom pair
        # would be the largest allocation of a setup.
        near = jnp.zeros((), _U)
        for bit in range(32):
            d2 = sum((c[:, :, None, k] - cj[:, None, :, bit, k]) ** 2 for k in range(3))
            near = near | ((d2 <= reach2).astype(_U) << _U(bit))
        return words | jax.lax.reduce(near, _U(0), jax.lax.bitwise_or, (0,)), None

    words, _ = jax.lax.scan(add, jnp.zeros((n, width), _U), _passes(refs, n * n))
    i = jnp.arange(n, dtype=jnp.int32)
    own = jnp.where(
        jnp.arange(width)[None, :] == (i // 32)[:, None],
        _U(1) << (i % 32).astype(_U)[:, None],
        _U(0),
    )
    return jnp.where(real[:, None], words & _pack_row(real)[None, :] & ~own, _U(0))


# --------------------------------------------------------------------------- #
# tables of a palette                                                          #
# --------------------------------------------------------------------------- #
def palette_tables(pbt: Any, param_db: Any) -> dict:
    """Arrays by block type that :func:`topology` and :func:`lists` gather
    from, built once per palette, database and precision and kept on the
    palette."""
    from jtmol.score.elec.params import palette_tables as elec_tables
    from jtmol.score.hbond.params import _hbond_per_bt_cache, pair_tables
    from jtmol.score.ljlk.ljlk_energy_term import palette_parameters
    from jtmol.score.ljlk.params import LJLKGlobal
    from jtmol.score.lk_ball.lk_ball_energy_term import LKBallEnergyTerm

    kept = pbt.__dict__.setdefault("device_setup_tables", {})
    key = id(param_db), jax.config.jax_enable_x64
    if key in kept:
        return kept[key][1]

    side = palette_parameters(pbt, param_db)
    charges, intra_path, inter_path = elec_tables(pbt, param_db.scoring.elec)
    kt = LKBallEnergyTerm(param_db)

    rosetta_typed = param_db.scoring.genbonded.rosetta_typed
    n_types, width = int(pbt.n_types), int(pbt.max_n_atoms)
    ligand = np.zeros((n_types, width), dtype=bool)
    for t, bt in enumerate(pbt.active_block_types):
        ligand[t, : len(bt.atoms)] = [a.atom_type not in rosetta_typed for a in bt.atoms]
    n_atoms = np.asarray(pbt.n_atoms)
    all_ligand = ligand.sum(axis=1) == n_atoms

    pair, polys, don_types, acc_types, _ = pair_tables(param_db.scoring.hbond, pbt.chem_db)
    (don_local, don_type, _, don_mask, acc_local, acc_type, _, _, acc_mask) = _hbond_per_bt_cache(
        pbt, pbt.chem_db, don_types, acc_types
    )
    in_block = acc_mask & (acc_local[..., 1] >= 0) & (acc_local[..., 2] >= 0)

    # the number of the LJ and LK parameters of every atom of a block type
    types = pair_types(param_db, LJLKGlobal.from_database(param_db.scoring.ljlk), kt)
    number = types.of_palette(pbt, param_db)

    put = lambda x, dtype=None: jax.device_put(np.asarray(x, dtype=dtype))
    tables = {
        "pair_type": put(number),
        "n_atoms": put(n_atoms, np.int32),
        "conn_atoms": put(pbt.conn_atoms, np.int32),
        "side": {f: side[f] for f in _SIDE_FIELDS},
        "charge": put(charges, np.float32),
        "lk": kt.palette_tables(pbt, kt.max_H_per_donor),
        # in-block path lengths: plain, with the ligand rule of LJ and LK,
        # and the two of electrostatics
        "path": put(pbt.intrares_path_distance, np.int8),
        "path_ligand": put(ligand_path_table(pbt, rosetta_typed), np.int8),
        "path_elec": put(intra_path, np.int8),
        "path_elec_conn": put(inter_path, np.int8),
        "ligand": put(ligand),
        "all_ligand": put(all_ligand),
        "don_local": put(don_local), "don_type": put(don_type), "don_mask": put(don_mask),
        "acc_local": put(acc_local), "acc_type": put(acc_type), "acc_mask": put(in_block),
        "hb_weight": pair.weight, "hb_hyb": pair.acceptor_hybridization,
        "hb_ahdist": polys.AHdist_poly, "hb_ahd": polys.cosAHD_poly, "hb_bah": polys.cosBAH_poly,
    }  # fmt: skip
    # Host side: block types with an acceptor whose base is in another block.
    # The hbond term finds those bases by a walk over the pose's bonds, so
    # such donors and acceptors come from its setup (hbond_sites).
    tables_host = {"walks": (acc_mask & ~in_block).any(axis=1)}
    kept[key] = (param_db, tables, tables_host)
    return tables


# --------------------------------------------------------------------------- #
# count-pair separations                                                       #
# --------------------------------------------------------------------------- #
def _separation(cp: dict, path, i, j, column: int):
    """Bond separation of the atoms ``i`` and ``j``, clamped to 6.

    ``path`` is the ``[T, M, M]`` table for two atoms of one block and
    ``column`` the kind of distance to the block's connection atoms in
    ``cp["to_conn"]``. Atoms of two blocks are joined through every pair of
    connection atoms, with the separations between those from the pose.
    """
    block_i, block_j = cp["block"][i], cp["block"][j]
    inside = path[cp["type"][i], cp["local"][i], cp["local"][j]].astype(jnp.int32)
    link = cp["conn_sep"][block_i, block_j].astype(jnp.int32)  # [..., C, C]
    out_i = cp["to_conn"][i, :, column].astype(jnp.int32)
    out_j = cp["to_conn"][j, :, column].astype(jnp.int32)
    across = (out_i[..., :, None] + link + out_j[..., None, :]).min(axis=(-2, -1))
    return jnp.minimum(jnp.where(block_i == block_j, inside, across), _SEP)


def _ligand_rule(cp: dict, sep, i, j):
    """A pair of ligand-typed atoms three or four bonds apart counts in full."""

    def apply(sep):
        full = jnp.where(
            cp["block"][i] == cp["block"][j],
            cp["ligand"][i] & cp["ligand"][j],
            cp["all_ligand"][i] & cp["all_ligand"][j],
        )
        return jnp.where(full & ((sep == 3) | (sep == 4)), 5, sep)

    if jax.default_backend() != "cpu":
        return apply(sep)
    # A CPU pays for every gather, and most structures have no such atom.
    any_ligand = jnp.any(cp["ligand"]) | jnp.any(cp["all_ligand"])
    return jax.lax.cond(any_ligand, apply, lambda sep: sep, sep)


def connection_separations(tables: dict, block_type_ind, connections):
    """``[B, B, C, C]`` bonds between the connection atoms of every two
    blocks of a pose, clamped to 6: the pose stack's ``inter_block_bondsep``,
    from the block types and the connections between blocks.

    A path shorter than 6 crosses at most five bonds between blocks, so five
    rounds that each extend every path by one such bond find them all.
    """
    n_blocks, n_conn = connections.shape[:2]
    real = block_type_ind >= 0
    block_type = jnp.where(real, block_type_ind, 0)
    conn = tables["conn_atoms"][block_type]
    has = real[:, None] & (conn >= 0)
    at = jnp.maximum(conn, 0)
    inside = tables["path"][block_type[:, None, None], at[:, :, None], at[:, None, :]].astype(
        jnp.int32
    )
    inside = jnp.where(
        has[:, :, None] & has[:, None, :] & (inside >= 0), jnp.minimum(inside, _SEP), _SEP
    )
    other, other_conn = connections[..., 0], connections[..., 1]
    bonded = has & (other >= 0)
    other, other_conn = jnp.where(bonded, other, 0), jnp.where(bonded, other_conn, 0)

    same = jnp.arange(n_blocks)[:, None, None, None] == jnp.arange(n_blocks)[None, None, :, None]
    sep = jnp.where(same, inside[:, :, None, :], _SEP)  # [B, C, B, C]
    for _ in range(_SEP - 1):
        # to the far end of each bond of the target block, over the bond,
        # and on inside the target block
        reach = jnp.where(bonded, sep[:, :, other, other_conn] + 1, _SEP)  # [B, C, B, C]
        onward = (reach[..., :, None] + inside[None, None]).min(axis=-2)
        sep = jnp.minimum(sep, jnp.minimum(onward, _SEP))
    return sep.transpose(0, 2, 1, 3).astype(jnp.int8)


# --------------------------------------------------------------------------- #
# topology                                                                     #
# --------------------------------------------------------------------------- #
def topology(tables: dict, pose: dict, sizes: tuple, sites=None):
    """Per-atom arrays, donors, acceptors and count-pair data of one padded pose.

    ``pose`` holds ``block_type_ind`` ``[B]``, ``block_coord_offset`` ``[B]``
    and ``conn_sep`` ``[B, B, C, C]``, the pose stack's
    ``inter_block_bondsep``. ``sizes`` is ``(n_atoms, n_donors,
    n_acceptors)``, the padded counts. ``sites`` replaces the donors and
    acceptors of the tables with those of :func:`hbond_sites`.

    Returns ``(topo, overflow)``.
    """
    from jtmol.score.ljlk.ljlk_energy_term import _ljlk_pose_palette
    from jtmol.score.lk_ball.lk_ball_energy_term import _lkball_pose_palette

    n, n_don, n_acc = sizes
    bti, offset = pose["block_type_ind"], pose["block_coord_offset"]
    stacked = (bti[None], offset[None], tables["n_atoms"])
    index = pose_atom_block_index(*stacked, n)
    block, local, real = (x[0] for x in index)
    is_block = bti >= 0
    safe_type = jnp.where(is_block, bti, 0)
    atom_type = safe_type[block]
    index = (*index, atom_type[None])

    side = _ljlk_pose_palette(jnp, *index[1:], *(tables["side"][f] for f in _SIDE_FIELDS))
    lk = _lkball_pose_palette(jnp, offset[None], *index, *tables["lk"])
    as_float = lambda x: x.astype(jnp.float32)
    lk = dict(
        lj_radius=lk[0], lk_dgfree=lk[1], lk_lambda=lk[2], lk_volume=lk[3],
        is_donor=as_float(lk[4]), is_acceptor=as_float(lk[5]), is_hydroxyl=as_float(lk[6]),
        is_polarh=as_float(lk[7]), is_carbon_lk=as_float(lk[17]), is_polar=lk[8],
        is_occluder=lk[9], is_real=lk[10], B_idx=lk[11], B0_idx=lk[12],
        acc_hybridization=lk[13], attached_H_idx=lk[14], attached_H_mask=lk[15],
        n_attached_H=lk[16],
    )  # fmt: skip

    # distance of every atom to the connection atoms of its block
    conn = tables["conn_atoms"][atom_type]  # [N, C]
    to_conn = jnp.stack(
        [
            jnp.where(conn >= 0, table[atom_type[:, None], first, second], _SEP + 1)
            for table, first, second in (
                (tables["path"], local[:, None], conn),
                (tables["path_ligand"], local[:, None], conn),
                (tables["path_elec_conn"], conn, local[:, None]),
            )
        ],
        axis=-1,
    ).astype(jnp.int8)
    cp = {
        "block": block, "type": atom_type, "local": local, "to_conn": to_conn,
        "ligand": tables["ligand"][atom_type, local] & real,
        "all_ligand": tables["all_ligand"][atom_type] & real,
        "conn_sep": pose["conn_sep"],
    }  # fmt: skip

    if sites is None:
        # Donors and acceptors in block order, each block's in table order.
        def listed(mask, cap):
            mask = mask[safe_type] & is_block[:, None]
            at = jnp.nonzero(mask.reshape(-1), size=cap, fill_value=0)[0]
            count = mask.sum()
            return at // mask.shape[1], at % mask.shape[1], jnp.arange(cap) < count, count

        b, s, on, n_d = listed(tables["don_mask"], n_don)
        pick = lambda x, fill: jnp.where(on, x, fill).astype(jnp.int32)
        donors = {
            "H": pick(offset[b] + tables["don_local"][safe_type[b], s, 0], -1),
            "D": pick(offset[b] + tables["don_local"][safe_type[b], s, 1], -1),
            "type": pick(tables["don_type"][safe_type[b], s], 0),
        }
        don_block, don_stand_in = b, offset[b] + s
        b, s, on, n_a = listed(tables["acc_mask"], n_acc)
        acceptors = {
            "A": pick(offset[b] + tables["acc_local"][safe_type[b], s, 0], -1),
            "B": pick(offset[b] + tables["acc_local"][safe_type[b], s, 1], -1),
            "B0": pick(offset[b] + tables["acc_local"][safe_type[b], s, 2], -1),
            "type": pick(tables["acc_type"][safe_type[b], s], 0),
        }
        # What the separation of a donor and an acceptor is read from: the
        # block of each and its position in the lists of its block
        # (_hbond_separation). The separations of all donors and acceptors
        # are a table of 36 bytes per pair while it is built, and a list
        # reads a few of them.
        hb_sep = {
            "don_block": don_block, "don_at": don_stand_in, "acc_block": b, "acc_at": offset[b] + s,
        }  # fmt: skip
        overflow = (n_d > n_don) | (n_a > n_acc)
    else:
        donors, acceptors, hb_sep = sites
        overflow = jnp.asarray(False)

    topo = {
        "real": real,
        "side": dict(zip(_SIDE_FIELDS, (x[0] for x in side[:10]))),
        "charge": jnp.where(real, tables["charge"][atom_type, local], 0.0),
        "pair_type": tables["pair_type"][atom_type, local],
        "lk": {f: v[0] for f, v in lk.items()},
        "cp": cp,
        "don": donors, "acc": acceptors, "hb_sep": hb_sep,
    }  # fmt: skip
    return topo, overflow


def _hbond_separation(topo: dict, path, d, a):
    """Count-pair separation of the donors ``d`` and the acceptors ``a`` of
    ``topo``, pair by pair, clamped to 6.

    Two atoms of one block are separated by their path in the block. Across
    blocks the kernel upstream reads the path table at the position of the
    donor and of the acceptor in their block's lists, and caps the result at
    5; the host builder documents the case. A topology with the sites of the
    hbond term's own setup (:func:`hbond_sites`) holds the separations as a
    table.
    """
    at = topo["hb_sep"]
    if not isinstance(at, dict):
        return at[d, a].astype(jnp.int32)
    cp, hydrogen, acceptor = topo["cp"], topo["don"]["H"][d], topo["acc"]["A"][a]
    n = cp["block"].shape[0]
    same = at["don_block"][d] == at["acc_block"][a]
    i = jnp.clip(jnp.where(same, hydrogen, at["don_at"][d]), 0, n - 1)
    j = jnp.clip(jnp.where(same, acceptor, at["acc_at"][a]), 0, n - 1)
    sep = _separation(cp, path, i, j, 0)
    sep = jnp.where(same, sep, jnp.minimum(sep, 5))
    return jnp.where((hydrogen >= 0) & (acceptor >= 0), sep, _SEP).astype(jnp.int32)


def hbond_sites(dense: Any, n_don: int, n_acc: int):
    """The donors, the acceptors and their count-pair separations of the
    hbond term's own setup ``dense`` of one pose, padded to ``n_don`` and
    ``n_acc``, in the form :func:`topology` takes."""
    ap = dense.atom_params

    def pad(x, sizes, fill, dtype=np.int32):
        x = np.asarray(x)[0]
        out = np.full(sizes, fill, dtype=dtype)
        out[tuple(slice(0, k) for k in x.shape)] = x
        return out

    donors = {
        "H": pad(ap.donor_H_atom, n_don, -1), "D": pad(ap.donor_heavy_atom, n_don, -1),
        "type": pad(ap.donor_type, n_don, 0),
    }  # fmt: skip
    acceptors = {
        "A": pad(ap.acceptor_atom, n_acc, -1), "B": pad(ap.acceptor_base, n_acc, -1),
        "B0": pad(ap.acceptor_base0, n_acc, -1), "type": pad(ap.acceptor_type, n_acc, 0),
    }  # fmt: skip
    sep = pad(dense.donor_acceptor_bond_sep, (n_don, n_acc), _SEP, np.int8)
    return donors, acceptors, sep


class _Program:
    """``jax.jit(fn)`` that knows the shapes it has been called with."""

    def __init__(self, fn):
        self._compiled, self._forms = jax.jit(fn), set()

    @staticmethod
    def _form(args):
        leaves, treedef = jax.tree.flatten(args)
        config = jax.config.jax_enable_x64, jax.config.jax_default_device
        return treedef, tuple((x.shape, x.dtype) for x in leaves), config

    def __call__(self, *args):
        out = self._compiled(*args)
        if not isinstance(jax.tree.leaves(out)[0], jax.core.Tracer):
            self._forms.add(self._form(args))
        return out

    def has_run(self, *args) -> bool:
        """Whether a call with ``args`` compiles nothing."""
        return self._form(args) in self._forms


@functools.lru_cache(maxsize=64)
def topology_program(sizes: tuple):
    """Compiled :func:`topology` for the padded counts ``sizes``."""
    return _Program(lambda tables, pose, sites: topology(tables, pose, sizes, sites))


@functools.lru_cache(maxsize=64)
def lists_program(caps: tuple, with_tables: bool):
    """Compiled :func:`lists` for the list lengths ``caps``, given as sorted
    ``(name, length)`` pairs."""
    sizes = dict(caps)
    return _Program(
        lambda tables, topo, refs, n_real, reach: lists(
            tables, topo, refs, n_real, reach, sizes, with_tables
        )
    )


# --------------------------------------------------------------------------- #
# gather tables                                                                #
# --------------------------------------------------------------------------- #
def _in_rows(count, n_rows: int, width: int):
    """The entries of groups of ``count`` ``[G]`` in rows of their own, as
    :func:`~jtmol.nonbonded.fast.row_list` lays them out in ``n_rows`` rows of
    ``width`` entries.

    Returns ``(group, place, on, run, needs)``: the group of every row, the
    number of every entry ``[n_rows, width]`` in its group and whether it is
    one, the first row and the number of rows of every group, and the rows
    and the longest run needed.
    """
    rows = -(-count // width)
    end = jnp.cumsum(rows)
    start = end - rows
    row = jnp.arange(n_rows, dtype=jnp.int32)
    used = row < end[-1]
    group = jnp.searchsorted(end, row, side="right", method="scan_unrolled")
    group = jnp.where(used, group, 0).astype(jnp.int32)
    place = (row - start[group])[:, None] * width + jnp.arange(width, dtype=jnp.int32)
    on = used[:, None] & (place < count[group][:, None])
    run = jnp.stack([start, rows], axis=1).astype(jnp.int32)
    return group, place, on, run, (end[-1], rows.max())


def _row_list(words, back_words, classes, caps: dict, name: str, i=None, j=None, near=None):
    """The set bits of ``words`` as :func:`~jtmol.nonbonded.fast.row_list`
    lays them out.

    ``back_words`` holds the same pairs by their second atom,
    ``classes(row, col)`` gives their count-pair classes and ``near(row,
    col)`` marks those that are kept. ``i`` and ``j``
    are ``(atoms, position)`` for a side that counts in a list of atoms: the
    atoms of the list and the position of every atom in it. Returns
    ``(arrays, needs)`` with the sizes needed by their names in ``caps``.
    """
    cap = caps[name]
    out, needs = {}, {}
    of = lambda x, side: x if side is None else x[side[0]]
    slot = jnp.arange(cap, dtype=jnp.int32)

    def kept(words, before, on):
        """The entries ``on`` of the list of ``words``: the number of them
        before every entry and, per row of ``words``, before it and in it."""
        through = jnp.cumsum(on, dtype=jnp.int32)
        upto = jnp.concatenate([jnp.zeros(1, jnp.int32), through])
        first = upto[jnp.minimum(before[:, 0], cap)]
        end = upto[jnp.minimum(before[:, 0] + _row_count(words), cap)]
        return through, first, end - first

    def in_rows(through, first, count, side, kind, run_kind):
        """The position in the list of every entry of the rows and whether it
        is one."""
        group, place, on, run, (rows, longest) = _in_rows(
            of(count, side), caps[f"{name}_{kind}"], _ROW[name]
        )
        needs[f"{name}_{kind}"], needs[f"{name}_{run_kind}"] = rows, longest
        out[run_kind] = run
        out[f"{run_kind}_k"] = jnp.arange(caps[f"{name}_{run_kind}"], dtype=jnp.int32)
        number = of(first, side)[group][:, None] + place
        # where the running count passes that number
        at = jnp.searchsorted(through, number, side="right", method="scan_unrolled")
        return group, jnp.minimum(at, cap - 1), on

    row, col, needs[name], before = _entries(words, cap)
    code = classes(row, col)
    on = (slot < needs[name]) & (code != 0)
    if near is not None:
        on = on & near(row, col)
    through, first, count = kept(words, before, on)
    out["atom"], at, filled = in_rows(through, first, count, i, "rows", "run")
    second = col if j is None else j[1][col]
    out["idx"] = jnp.where(filled, (second | (code << _ATOM_BITS))[at], 0).astype(jnp.int32)

    # A pair by its second atom: where it is in the rows of the first.
    late, early, _, back_before = _entries(back_words, cap)
    position = jnp.minimum(_position(words, before, early, late), cap - 1)
    start = out["run"][:, 0] if i is None else out["run"][i[1], 0]
    place = start[early] * _ROW[name] + through[position] - 1 - first[early]
    back_on = (slot < needs[name]) & on[position]
    back = kept(back_words, back_before, back_on)
    out["back_atom"], at, filled = in_rows(*back, j, "back", "back_run")
    out["back"] = jnp.where(filled, place[at], -1).astype(jnp.int32)
    return out, needs


def _sorted_table(idx, n_valid, n: int, n_rows: int, width: int):
    """:func:`_compact_table` for positions in no particular order: the
    first ``n_valid`` entries of ``idx`` grouped by a stable sort."""
    slot = jnp.arange(idx.shape[0], dtype=jnp.int32)
    key = jnp.where(slot < n_valid, idx, n)
    order = jnp.argsort(key, stable=True).astype(jnp.int32)
    key = key[order]
    on = key < n
    new = on & jnp.concatenate([jnp.ones(1, bool), key[1:] != key[:-1]])
    row = jnp.where(on, jnp.cumsum(new) - 1, n_rows).astype(jnp.int32)
    col = slot - jax.lax.cummax(jnp.where(new, slot, 0))
    tab = jnp.zeros((n_rows, width), jnp.int32).at[row, col].set(order, mode="drop")
    valid = jnp.zeros((n_rows, width), bool).at[row, col].set(True, mode="drop")
    back = jnp.full(n, n_rows, jnp.int32).at[jnp.where(new, key, n)].set(row, mode="drop")
    needs = (new.sum(), jnp.where(on, col + 1, 0).max())
    return {"tab": tab, "valid": valid, "back": back}, needs


# --------------------------------------------------------------------------- #
# lists                                                                        #
# --------------------------------------------------------------------------- #
def lists(tables: dict, topo: dict, refs, n_real, reach, caps: dict, with_tables: bool):
    """The arrays of :func:`~jtmol.nonbonded.fast.s2_arrays` for one padded pose.

    ``refs`` ``[R, N, 3]`` are the padded conformations the lists are to
    hold at: a pair is listed when it is in range in any of them. ``n_real``
    is the number of real atoms, ``reach`` the search radius of the atom
    pairs and of the hydrogen bonds and the range of the pairs of list B
    (:func:`~jtmol.nonbonded.fast.bridge_range`), and ``caps`` the padded length of
    every list by its name in ``FastScorer.sizes``. ``with_tables`` gives the
    lists an accelerator reads: the pairs in rows
    (:func:`~jtmol.nonbonded.fast.row_list`) and the hydrogen bonds with the
    gather table of :func:`~jtmol.score.common.take.take_arrays`.

    Returns ``(arrays, needs)``: ``needs`` holds, in the order of the sorted
    names of ``caps``, the length each list needs. The arrays are those of
    the host builder when no list needs more than it has, and not to be used
    otherwise. A table of a list that was cut short can need more than
    reported.
    """
    n = refs.shape[1]
    first_pad = jnp.asarray(n_real, jnp.int32)
    is_pad = jnp.arange(n) >= first_pad
    # A padding atom takes the parameters of atom 0, as in s2_arrays.
    fixed = lambda x: jnp.where(is_pad.reshape((n,) + (1,) * (x.ndim - 1)), x[:1], x)
    cp, lk = topo["cp"], topo["lk"]
    lk_fixed = {f: fixed(lk[f]) for f in _LKBALL_ATOM}
    slots = lambda cap: jnp.arange(cap, dtype=jnp.int32)

    near = _neighbour_words(refs, topo["real"], reach[0])
    above = _above(n, near.shape[1])
    upper, lower = near & above, near & ~above

    polar = lk["is_polar"] & lk["is_real"]
    occluder = lk["is_occluder"] & lk["is_real"]
    bridging = occluder & ((lk["is_donor"] > 0.5) | (lk["is_acceptor"] > 0.5))
    rows_of = lambda flags, words: jnp.where(flags[:, None], words, _U(0))
    needs = {}

    # ---- the polar atoms, which place waters ----
    cap = caps["polar"]
    _, idx, count, _ = _entries(_pack_row(lk["is_polar"])[None, :], cap)
    idx = jnp.where(slots(cap) < count, idx, first_pad)
    needs["polar"] = count
    at_zero = lambda f: jnp.where(lk_fixed[f] >= 0, lk_fixed[f], 0)[idx]
    listed = jnp.cumsum(lk["is_polar"]) - 1
    pol = {
        "idx": idx, "H": at_zero("attached_H_idx"), "B": at_zero("B_idx"), "B0": at_zero("B0_idx"),
        "row": jnp.where(lk["is_polar"] & (listed < cap), listed, cap).astype(jnp.int32),
        **{f: lk_fixed[f][idx] for f in
           ("is_donor", "is_acceptor", "acc_hybridization", "n_attached_H", "attached_H_mask")},
    }  # fmt: skip

    ligand_rule = lambda path, column, row, col: _ligand_rule(
        cp, _separation(cp, path, row, col, column), row, col
    )
    plain = lambda row, col: _separation(cp, tables["path"], row, col, 0)
    if with_tables:
        # ---- half list: LJ, LK and electrostatics ----
        def classes(row, col):
            lj = count_class(ligand_rule(tables["path_ligand"], 1, row, col))
            return lj | count_class(ligand_rule(tables["path_elec"], 2, row, col)) << 2

        number = fixed(topo["pair_type"])
        lj, more = _row_list(upper, lower, classes, caps, "half")
        lj.update(type=number, charges=fixed(topo["charge"]), pairs=tables["pair_lj"])
        needs.update(more)

        # ---- lk_ball: polar atom i, occluding atom j, both directions of a
        # pair, and the pairs of polar atoms, once ----
        pol["bridges"] = bridging[idx]
        by_row = (idx, jnp.minimum(pol["row"], cap - 1))
        bits = lambda flags: _pack_row(flags)[None, :]
        lk_classes = lambda row, col: count_class(plain(row, col))
        A, more = _row_list(
            rows_of(polar, near & bits(occluder)), rows_of(occluder, near & bits(polar)),
            lk_classes, caps, "lk_a", by_row,
        )  # fmt: skip
        needs.update(more)
        second = polar & occluder
        either = lambda words, p, q: (
            rows_of(p & bridging, words & bits(q)) | rows_of(p, words & bits(q & bridging))
        )

        def bridging_range(row, col):
            low, high = jnp.asarray(reach[2:4], jnp.float64) ** 2
            x = refs.astype(jnp.float64)
            d2 = sum((x[:, row, k] - x[:, col, k]) ** 2 for k in range(3))
            return ((low <= d2) & (d2 <= high)).any(axis=0)

        B, more = _row_list(
            either(upper, polar, second), either(lower, second, polar),
            lk_classes, caps, "lk_b", by_row, by_row, bridging_range,
        )  # fmt: skip
        needs.update(more)
        lk_out = {"A": A, "B": B, "polar": pol, "type": number, "pairs": tables["pair_lk"]}
    else:
        # ---- half list: LJ, LK and electrostatics ----
        cap = caps["half"]
        row, col, needs["half"], _ = _entries(upper, cap)
        on = slots(cap) < needs["half"]
        ei, ej = jnp.where(on, row, first_pad), jnp.where(on, col, first_pad + 1)
        separation = lambda path, column: jnp.where(
            on, ligand_rule(path, column, row, col), _SEP
        ).astype(jnp.int32)
        side = {f: fixed(topo["side"][f])[None] for f in _SIDE_FIELDS}
        charges = fixed(topo["charge"])[None]
        lj = {
            "ei": ei, "ej": ej,
            "lj_bpl": separation(tables["path_ligand"], 1),
            "el_bpl": separation(tables["path_elec"], 2),
            "ip": {f: v[:, ei] for f, v in side.items()},
            "jp": {f: v[:, ej] for f, v in side.items()},
            "qi": charges[:, ei], "qj": charges[:, ej],
        }  # fmt: skip

        # ---- lk_ball: polar atom i, occluding atom j, both directions of a pair ----
        polar_bits = _pack_row(polar)[None, :]
        lk_out = {"polar": pol}
        for name, key, other in (("lk_a", "A", occluder), ("lk_b", "B", bridging)):
            cap = caps[name]
            other_bits = _pack_row(other)[None, :]
            # entries with i < j, by (i, j), then entries with i > j, by (j, i)
            both = [rows_of(polar, upper & other_bits), rows_of(other, upper & polar_bits)]
            row, col, needs[name], _ = _entries(jnp.concatenate(both), cap)
            on = slots(cap) < needs[name]
            is_forward = row < n
            i = jnp.where(on, jnp.where(is_forward, row, col), first_pad)
            j = jnp.where(on, jnp.where(is_forward, col, row - n), first_pad + 1)
            lk_out[key] = {
                "i": {"idx": i}, "j": {"idx": j},
                "prm": {f"{s}_{f}": lk_fixed[f][i if s == "i" else j] for s, f in _LK_PAIR},
                "bpl": jnp.where(on, plain(i, j), _SEP).astype(jnp.int32),
            }  # fmt: skip

    # ---- hbond: donor hydrogen and acceptor in range ----
    cap = caps["hb"]
    don, acc = topo["don"], topo["acc"]
    is_don, is_acc = don["H"] >= 0, acc["A"] >= 0
    n_acc = acc["A"].shape[0]
    reach2 = jnp.asarray(reach[1], jnp.float64) ** 2

    def add(words, c):
        c = c.astype(jnp.float64)
        h = c[:, jnp.where(is_don, don["H"], 0)]
        a = jnp.pad(c[:, jnp.where(is_acc, acc["A"], 0)], ((0, 0), (0, -n_acc % 32), (0, 0)))
        d2 = sum((h[:, :, None, k] - a[:, None, :, k]) ** 2 for k in range(3))
        return words | _pack(jnp.any(d2 <= reach2, axis=0)), None

    n_don = is_don.shape[0]
    words, _ = jax.lax.scan(
        add, jnp.zeros((n_don, -(-n_acc // 32)), _U), _passes(refs, n_don * n_acc)
    )
    words = rows_of(is_don, words & _pack_row(is_acc)[None, :])
    row, col, count, _ = _entries(words, cap)
    on = slots(cap) < count
    needs["hb"] = count
    # A padding edge repeats the parameters of the last edge on five padding
    # atoms and is switched off through its separation.
    last = jnp.where(on, slots(cap), jnp.maximum(count - 1, 0))
    d, a = row[last], col[last]
    atoms = jnp.stack([don["D"][d], don["H"][d], acc["A"][a], acc["B"][a], acc["B0"][a]], axis=1)
    atoms = jnp.where(on[:, None], atoms, first_pad + jnp.arange(5, dtype=jnp.int32))
    atoms = jnp.where(atoms < 0, atoms + n, atoms)
    types = (don["type"][d], acc["type"][a])
    hb = {
        "atoms": {"idx": atoms},
        "edge_hyb": tables["hb_hyb"][types], "edge_weight": tables["hb_weight"][types],
        "edge_ahdist": tables["hb_ahdist"][types], "edge_ahd": tables["hb_ahd"][types],
        "edge_bah": tables["hb_bah"][types],
        "edge_cp_sep": jnp.where(on, _hbond_separation(topo, tables["path"], d, a), 0),
    }  # fmt: skip
    if with_tables:
        table, (needs["hb_rows"], needs["hb_width"]) = _sorted_table(
            atoms.reshape(-1), 5 * jnp.minimum(count, cap), n, caps["hb_rows"], caps["hb_width"]
        )
        hb["atoms"].update(table)

    needs = jnp.stack([jnp.asarray(needs[name], jnp.int32) for name in sorted(caps)])
    return {"lj": lj, "lk": lk_out, "hb": hb, "real": lk["is_real"]}, needs


# --------------------------------------------------------------------------- #
# the states of the other terms                                                #
# --------------------------------------------------------------------------- #
# Rows of the tables by bond before they grow. The canonical amino acids
# with their termini and variants make fewer kinds of bond.
_N_BONDS = 1024


def bond_numbers(pbt: Any, block_type_ind, connections) -> tuple:
    """``[S, B, C]`` number of the bond each connection slot holds, counted
    at the lower of its two blocks, and -1 elsewhere.

    Bonds between blocks are numbered per palette by ``(block type,
    connection, block type, connection)``. The second result lists those
    tuples by number: the rows of the tables of :func:`rest_tables`.
    """
    bti, irc = np.asarray(block_type_ind), np.asarray(connections)
    n_types, n_conn = int(pbt.n_types), irc.shape[2]
    other, other_conn = irc[..., 0], irc[..., 1]
    stack = np.arange(bti.shape[0])[:, None, None]
    other_type = np.where(other >= 0, bti[stack, np.maximum(other, 0)], -1)
    lower = np.arange(bti.shape[1])[None, :, None]
    bonded = (bti[:, :, None] >= 0) & (other > lower) & (other_type >= 0)
    conn = np.arange(n_conn)[None, None, :]
    packed = (bti[:, :, None].astype(np.int64) * n_conn + conn) * n_types + other_type
    packed = packed * n_conn + other_conn
    known = pbt.__dict__.setdefault("device_setup_bonds", {})
    values, inverse = np.unique(packed[bonded], return_inverse=True)
    numbers = []
    for value in values.tolist():
        value, conn_b = divmod(value, n_conn)
        value, type_b = divmod(value, n_types)
        numbers.append(known.setdefault((*divmod(value, n_conn), type_b, conn_b), len(known)))
    out = np.full(other.shape, -1, np.int32)
    out[bonded] = np.asarray(numbers, np.int32)[inverse.reshape(-1)]
    return out, list(known)


def _capacity(n: int, least: int) -> int:
    """A power of two that holds ``n``, ``least`` or more. Tables sized by it
    keep their shape, and the code compiled for them, as entries are added."""
    return max(least, 1 << max(n - 1, 0).bit_length())


def _stacked(pieces: dict, n_rows: int, tail: tuple, dtype) -> tuple:
    """``pieces`` maps a row to its ``[m, *tail]`` array. Returns the rows
    padded to one length, ``[n_rows, M, *tail]``, and their lengths."""
    width = _capacity(max([len(x) for x in pieces.values()] + [1]), 8)
    out = np.zeros((n_rows, width) + tail, dtype)
    count = np.zeros(n_rows, np.int32)
    for row, x in pieces.items():
        out[row, : len(x)] = x
        count[row] = len(x)
    return out, count


def _cart_tables(term: Any, pbt: Any, bonds) -> dict:
    """The subgraphs of cartbonded inside each block type and across each
    bond of ``bonds``, by channel."""
    from jtmol.score.cartbonded.cartbonded_energy_term import (
        _CHANNELS, _K_ATOMS, _K_PARAMS, _entry_arrays,
    )  # fmt: skip

    bts = pbt.active_block_types
    intra, across = term.subgraph_tables(bts)
    types = range(len(bts))
    for t in types:
        if t not in intra:
            intra[t] = [
                _entry_arrays(entries, ch)
                for ch, entries in enumerate(term._intra_subgraphs(bts[t]))
            ]

    def crossing(key):
        if key not in across:
            a, conn_a, b, conn_b = key
            across[key] = [
                _entry_arrays(entries, ch, cross=True)
                for ch, entries in enumerate(
                    term._connection_subgraphs(bts[a], conn_a, bts[b], conn_b)
                )
            ]
        return across[key]

    # A slot that is not a connection of its block type carries no bonded
    # parameters.
    scored = {
        number: (crossing(key), crossing(key[2:] + key[:2]))
        for number, key in enumerate(bonds)
        if key[1] < len(bts[key[0]].atom_paths_from_conn)
        and key[3] < len(bts[key[2]].atom_paths_from_conn)
    }
    n_types, n_bonds = int(pbt.n_types), _capacity(len(bonds), _N_BONDS)
    out = {}
    for ch, name in enumerate(_CHANNELS):
        k, kp = (_K_ATOMS[ch],), (_K_PARAMS[ch],)
        atoms, count = _stacked({t: intra[t][ch][0] for t in types}, n_types, k, np.int32)
        params, _ = _stacked({t: intra[t][ch][1] for t in types}, n_types, kp, np.float64)
        # Both directions of a bond in the order the host lists them. The
        # second names its atoms from the upper block.
        join = lambda part, flip=False: {
            number: np.concatenate([there[ch][part], ~back[ch][part] if flip else back[ch][part]])
            for number, (there, back) in scored.items()
        }
        x_atoms, x_count = _stacked(join(0), n_bonds, k, np.int32)
        out[name] = {
            "inside": {"atoms": atoms, "params": params, "count": count},
            "across": {
                "atoms": x_atoms, "upper": _stacked(join(1, True), n_bonds, k, bool)[0],
                "params": _stacked(join(2), n_bonds, kp, np.float64)[0], "count": x_count,
            },
        }  # fmt: skip
    return out


def _gen_tables(term: Any, pbt: Any, bonds) -> dict:
    """The per-block tables of genbonded and its torsions across each bond."""
    tables = term._build_pbt_tables(pbt)
    entries = {number: term._inter_torsions(pbt, tables, key) for number, key in enumerate(bonds)}
    part = lambda k, tail, dtype: _stacked(
        {n: np.asarray([e[k] for e in es], dtype).reshape((len(es),) + tail) for n, es in entries.items()},
        _capacity(len(bonds), _N_BONDS), tail, dtype,
    )  # fmt: skip
    atoms, count = part(0, (4,), np.int32)
    groups = ("torsion", "improper", "bond_length", "bond_angle")
    return {
        "block": {
            g: {
                "atoms": tables[f"{g}_atoms"].astype(np.int32),
                "params": tables[f"{g}_params"].astype(np.float32),
                "mask": tables[f"{g}_mask"].astype(bool),
            }
            for g in groups
        },
        "across": {
            "atoms": atoms, "upper": part(1, (4,), bool)[0],
            "params": part(2, (7,), np.float32)[0], "count": count,
        },
    }  # fmt: skip


def _backbone_tables(term: Any, pbt: Any, bonds) -> dict:
    """Per block type, the atoms of phi, psi and omega as tmol names them and
    the atoms inward of each connection, with the term's own tables."""
    bts = pbt.active_block_types
    n_conn = int(np.asarray(pbt.conn_atoms).shape[1])
    depth = max([np.asarray(bt.atom_downstream_of_conn).shape[-1] for bt in bts] + [1])
    uaid = np.full((len(bts), 3, 4, 3), -1, np.int32)
    defined = np.zeros((len(bts), 3), bool)
    inward = np.full((len(bts), n_conn, depth), -1, np.int32)
    for t, bt in enumerate(bts):
        for k, name in enumerate(("phi", "psi", "omega")):
            atoms = bt.torsion_to_uaids.get(name)
            if atoms is not None:
                uaid[t, k], defined[t, k] = np.asarray(atoms), True
        down = np.asarray(bt.atom_downstream_of_conn)
        if down.size:
            inward[t, : down.shape[0], : down.shape[1]] = down
    return {**term.block_type_tables(pbt), "uaid": uaid, "defined": defined, "inward": inward}


def _disulfide_tables(term: Any, pbt: Any, bonds) -> dict:
    return dict(zip(("ca", "cb", "sg", "dslf", "mirror"), term.block_type_tables(pbt)))


def _no_tables(term: Any, pbt: Any, bonds) -> dict:
    return {}


def _dunbrack_tables(term: Any, pbt: Any, bonds) -> dict:
    """Per block type, the atoms of phi, psi and the chi torsions as the
    dunbrack term names them, its other arrays by block type, and the atom
    of each connection."""
    state = vars(term.setup_for_pose_stack(None, pbt))
    by_type = ("dihedral_uaids",) + bonded._DUN_PER_TYPE
    return {
        **{name: np.asarray(state[name]) for name in by_type},
        "conn_atoms": np.asarray(pbt.conn_atoms),
    }


def _ref_tables(term: Any, pbt: Any, bonds) -> dict:
    return {"ref_values": np.asarray(term.setup_for_pose_stack(None, pbt)["ref_values"])}


def _scores_none_metal(term: Any, pbt: Any) -> np.ndarray:
    """Block types that add no row to the metal term's state."""
    bts = pbt.active_block_types
    if id(bts) not in term._bt_cache:
        atom_types = {at.name: at for at in pbt.chem_db.atom_types}
        term._bt_cache[id(bts)] = (bts, [term._tables_for(bt, atom_types) for bt in bts])
    return np.array([not t.fan and not t.conn_is_site.any() for t in term._bt_cache[id(bts)][1]])


def _scores_none_na(term: Any, pbt: Any) -> np.ndarray:
    """Block types that are no nucleotide the torsion term scores."""
    from jtmol.score.na_torsion.na_torsion_energy_term import block_type_params

    return np.array(
        [
            block_type_params(bt, term._element_for_atom_type)["base"] < 0
            for bt in pbt.active_block_types
        ]
    )


def plain_block_types(engine: Any, pbt: Any):
    """``[T]`` flags of the block types whose structures :func:`structure`
    serves: those the metal and the nucleic-acid torsion terms do not score
    and whose acceptors have their base atoms in the block. None when the
    score function has a term whose state this module does not build."""
    terms = engine.rest.terms
    if any(type(term).__name__ not in _STATES for term in terms):
        return None
    kept = engine.__dict__.setdefault("device_rest_tables", {})
    # The entry holds the palette, so its id stays its own.
    entry = kept.setdefault(id(pbt), {"pbt": pbt, "n_bonds": -1})
    if "plain" not in entry:
        palette_tables(pbt, engine.param_db)
        key = id(engine.param_db), jax.config.jax_enable_x64
        plain = ~pbt.device_setup_tables[key][2]["walks"]
        for term in terms:
            empty_for = _STATES[type(term).__name__][2]
            if empty_for is not None:
                plain = plain & empty_for(term, pbt)
        entry["plain"] = plain
    return entry["plain"]


def rest_tables(engine: Any, pbt: Any, bonds) -> dict:
    """Tables by block type and by bond for the states of the terms outside
    the pair lists, covering the bonds ``bonds`` of :func:`bond_numbers`.
    They are built again when structures bring new bonds."""
    entry = engine.device_rest_tables[id(pbt)]
    if len(bonds) > entry["n_bonds"]:
        entry["n_bonds"] = len(bonds)
        entry["tables"] = jax.tree.map(
            jax.device_put,
            {
                type(term).__name__: _STATES[type(term).__name__][0](term, pbt, bonds)
                for term in engine.rest.terms
            },
        )
    return entry["tables"]


def _expand(row: dict, inside, across: dict, cap: int) -> tuple:
    """The entries of one bonded list of a pose in the order of the host
    setups: block by block, the entries inside the block, then those across
    each bond that is counted at it.

    ``inside`` holds ``atoms [T, m, k]``, ``params`` and ``count [T]`` by
    block type, or is None; ``across`` holds the same by bond number, with
    ``upper`` marking the atoms of the bond's upper block. Returns
    ``(atoms [cap, k], params, mask, overflow)``.
    """
    bti, offset, bond = row["block_type_ind"], row["block_coord_offset"], row["bond"]
    n_blocks, n_conn = bond.shape
    real = bti >= 0
    block_type = jnp.where(real, bti, 0)
    width = across["atoms"].shape[1]
    n_across = jnp.where(bond >= 0, across["count"][jnp.maximum(bond, 0)], 0)
    flags = (jnp.arange(width) < n_across[..., None]).reshape(n_blocks, -1)
    n_inside = 0
    if inside is not None:
        n_inside = inside["atoms"].shape[1]
        count = jnp.where(real, inside["count"][block_type], 0)
        flags = jnp.concatenate([jnp.arange(n_inside) < count[:, None], flags], axis=1)
    flags = jnp.pad(flags, ((0, 0), (0, -flags.shape[1] % 32)))
    block, col, n, _ = _entries(_pack(flags), cap)
    on = jnp.arange(cap) < n

    at = jnp.maximum(col - n_inside, 0)
    conn, entry = jnp.minimum(at // width, n_conn - 1), at % width
    number = jnp.maximum(bond[block, conn], 0)
    upper_block = jnp.maximum(row["connections"][block, conn, 0], 0)
    shift = jnp.where(
        across["upper"][number, entry], offset[upper_block][:, None], offset[block][:, None]
    )
    atoms, params = across["atoms"][number, entry] + shift, across["params"][number, entry]
    if inside is not None:
        own, entry = (col < n_inside)[:, None], jnp.minimum(col, n_inside - 1)
        t = block_type[block]
        atoms = jnp.where(own, inside["atoms"][t, entry] + offset[block][:, None], atoms)
        params = jnp.where(own, inside["params"][t, entry], params)
    return jnp.where(on[:, None], atoms, -1), jnp.where(on[:, None], params, 0), on, n > cap


def _atom_table(idx, n: int, like: dict) -> tuple:
    """The table of :func:`~jtmol.nonbonded.bonded.host_table` for ``idx``, in
    arrays of the shapes of those of ``like``. Returns ``(table, overflow)``."""
    n_rows, width = like["rows"].shape[-2:]
    if not idx.size:  # a score function without bonded terms; one unused slot
        idx = jnp.full(1, -1, jnp.int32)
    key = jnp.where(idx >= 0, idx, n)
    order = jnp.argsort(key, stable=True).astype(jnp.int32)
    count = jnp.zeros(n + 1, jnp.int32).at[key].add(1)[:n]
    first = jnp.cumsum(count) - count
    group, place, on, run, (rows, longest) = _in_rows(count, n_rows, width)
    at = jnp.minimum(first[group][:, None] + place, idx.shape[0] - 1)
    # A run_k of its own: the template's would count as a table every
    # structure shares, and the calls of a batch make it again anyway.
    run_k = jnp.arange(like["run_k"].shape[-1], dtype=jnp.int32).reshape(like["run_k"].shape)
    table = {"rows": jnp.where(on, order[at], -1)[None], "run": run[None], "run_k": run_k}
    return table, (rows > n_rows) | (longest > like["run_k"].shape[-1])


def _cart_state(tables: dict, row: dict, like: dict) -> tuple:
    fields, overflow = {}, False
    for name, params in like.get("cart", {}).items():
        atoms, params, _, over = _expand(
            row, tables[name]["inside"], tables[name]["across"], params.shape[1]
        )
        fields.update({f"{name}_atoms": atoms[None], f"{name}_params": params[None]})
        overflow |= over
    return fields, overflow


def _gen_state(tables: dict, row: dict, like: dict) -> tuple:
    bti, offset = row["block_type_ind"], row["block_coord_offset"]
    real = bti >= 0
    block_type = jnp.where(real, bti, 0)
    fields, overflow = {}, False
    for group, table in tables["block"].items():
        atoms = table["atoms"][block_type]
        fields[f"{group}_atoms"] = jnp.where(atoms >= 0, atoms + offset[:, None, None], -1)[None]
        fields[f"{group}_params"] = table["params"][block_type][None]
        fields[f"{group}_mask"] = (table["mask"][block_type] & real[:, None])[None]
    if "inter_torsion" in like.get("gen", {}):
        atoms, params, mask, overflow = _expand(
            row, None, tables["across"], like["gen"]["inter_torsion"].shape[1]
        )
        fields.update(
            inter_torsion_atoms=atoms[None],
            inter_torsion_params=params[None],
            inter_torsion_mask=mask[None],
        )
    return fields, overflow


def _backbone_state(tables: dict, row: dict, like: dict) -> tuple:
    bti, offset, irc = row["block_type_ind"], row["block_coord_offset"], row["connections"]
    n_blocks, n_conn = irc.shape[:2]
    real = bti >= 0
    block_type = jnp.where(real, bti, 0)
    # An atom of a torsion is one of the block, or one a number of bonds
    # inward of the connection of a bonded block.
    atom, conn, bonds = (tables["uaid"][block_type][..., k] for k in range(3))  # [B, 3, 4]
    link = irc[jnp.arange(n_blocks)[:, None, None], jnp.clip(conn, 0, n_conn - 1)]
    other, other_conn = link[..., 0], link[..., 1]
    other_type = jnp.where(other >= 0, bti[jnp.maximum(other, 0)], -1)
    depth = tables["inward"].shape[2]
    inward = tables["inward"][
        jnp.maximum(other_type, 0),
        jnp.clip(other_conn, 0, n_conn - 1),
        jnp.clip(bonds, 0, depth - 1),
    ]
    found = (atom >= 0) | ((other_type >= 0) & (bonds < depth) & (inward >= 0))
    at = jnp.where(atom >= 0, offset[:, None, None] + atom, offset[jnp.maximum(other, 0)] + inward)
    whole = found.all(axis=-1) & tables["defined"][block_type] & real[:, None]
    atoms = jnp.where(whole[..., None], at, -1).astype(jnp.int32)  # [B, 3, 4]

    # The row of the rama and omega tables follows the residue bonded at up.
    up = tables["up"][block_type]
    after = irc[jnp.arange(n_blocks), jnp.maximum(up, 0), 0]
    has_next = real & (up >= 0) & (after >= 0)
    next_type = bti[jnp.where(has_next, after, 0)]
    has_next = has_next & (next_type >= 0)
    before_pro = jnp.where(has_next, tables["is_pro"][jnp.where(has_next, next_type, 0)], 0)
    pick = lambda table: jnp.where(real, table[block_type, before_pro], -1).astype(jnp.int32)[None]
    fields = {
        "phi_atom_idx": atoms[None, :, 0], "psi_atom_idx": atoms[None, :, 1],
        "omega_atom_idx": atoms[None, :, 2],
        "aa_rama_idx": pick(tables["rama2"]), "aa_omega_idx": pick(tables["omega2"]),
        "mirror": jnp.where(tables["mirrored"][jnp.maximum(bti, 0)], -1.0, 1.0).astype(jnp.float32)[None],
    }  # fmt: skip
    return fields, False


def _disulfide_state(tables: dict, row: dict, like: dict) -> tuple:
    bti, offset, irc = row["block_type_ind"], row["block_coord_offset"], row["connections"]
    real = bti >= 0
    block_type = jnp.where(real, bti, 0)
    ca, cb, sg = (tables[k][block_type] for k in ("ca", "cb", "sg"))
    is_cys = real & (ca >= 0) & (cb >= 0) & (sg >= 0)
    cap = like["dis"]["mirror_i"].shape[1]
    _, block, n, _ = _entries(_pack_row(is_cys)[None, :], cap)
    on = jnp.arange(cap) < n
    block = jnp.where(on, block, 0)
    at = lambda local, fill: jnp.where(on, offset[block] + local[block], fill).astype(jnp.int32)[
        None
    ]
    # the sulfur each one's dslf connection is bonded to
    conn = jnp.maximum(tables["dslf"][block_type[block]], 0)
    other, other_conn = irc[block, conn, 0], irc[block, conn, 1]
    partner = jnp.maximum(other, 0)
    bonded = (other >= 0) & is_cys[partner] & (other_conn == tables["dslf"][block_type[partner]])
    fields = {
        "ca_idx": at(ca, 0), "cb_idx": at(cb, 0), "sg_idx": at(sg, 0), "is_cys": on[None],
        "partner_sg": jnp.where(on & bonded, offset[partner] + sg[partner], -1).astype(jnp.int32)[None],
        "mirror": jnp.where(on, tables["mirror"][block_type[block]], 1.0)[None],
    }  # fmt: skip
    return fields, n > cap


def _dunbrack_state(tables: dict, row: dict, like: dict) -> tuple:
    return {**tables, "empty": "dun" not in like}, False


def _ref_state(tables: dict, row: dict, like: dict) -> tuple:
    return tables, False


# Per term class: the tables of its state, the fields of the state of one
# pose from them and from the bonded arrays of a pose of the same padded
# sizes (None for a term the structures served here do not score), and the
# block types for which the term's state has no rows.
_STATES = {
    "CartBondedEnergyTerm": (_cart_tables, _cart_state, None),
    "GenBondedEnergyTerm": (_gen_tables, _gen_state, None),
    "BackboneTorsionEnergyTerm": (_backbone_tables, _backbone_state, None),
    "DisulfideEnergyTerm": (_disulfide_tables, _disulfide_state, None),
    "MetalCoordinationEnergyTerm": (_no_tables, None, _scores_none_metal),
    "NaTorsionEnergyTerm": (_no_tables, None, _scores_none_na),
    "DunbrackEnergyTerm": (_dunbrack_tables, _dunbrack_state, None),
    "RefEnergyTerm": (_ref_tables, _ref_state, None),
}


def structure(
    terms, tables: dict, template: tuple, row: dict, reach, caps: dict, sizes: tuple,
    with_tables: bool,
) -> tuple:  # fmt: skip
    """The arguments of the list energy for one padded structure.

    ``template`` is ``(pose stack, state of the other terms, arrays)`` of a
    structure of the same padded sizes with plain block types
    (:func:`plain_block_types`), as ``FastScorer.args`` holds them; the
    result has its layout, and every array the template built for its own
    structure is built for this one. ``row`` holds the structure:
    ``refs [1, N, 3]``, ``n_real``, ``block_type_ind [B]``,
    ``block_coord_offset [B]``, ``connections [B, C, 2]`` and
    ``bond [B, C]`` of :func:`bond_numbers`.
    ``tables`` holds :func:`palette_tables` under ``"pair"`` and
    :func:`rest_tables` under ``"rest"``; the other arguments are those of
    :func:`topology` and :func:`lists`.

    Returns ``(arguments, overflow)``.
    """
    pose, rest, _ = template
    row = dict(
        row,
        conn_sep=connection_separations(tables["pair"], row["block_type_ind"], row["connections"]),
    )
    topo, overflow = topology(tables["pair"], row, sizes)
    pair = tables["pair"]
    if with_tables:  # the constants of the template, which every structure shares
        pair = {**pair, **{f"pair_{k}": template[2][k]["pairs"] for k in ("lj", "lk")}}
    arrays, needs = lists(pair, topo, row["refs"], row["n_real"], reach, caps, with_tables)
    overflow |= (needs > jnp.asarray([caps[name] for name in sorted(caps)])).any()
    like = rest["bonded"]
    parts = {}
    for term in terms:
        name = type(term).__name__
        if _STATES[name][1] is not None:
            parts[name], over = _STATES[name][1](tables["rest"][name], row, like)
            overflow |= over
    described = {
        "block_type_ind": row["block_type_ind"][None],
        "block_coord_offset": row["block_coord_offset"][None],
        "connections": row["connections"][None],
        "conn_atoms": tables["rest"].get("DunbrackEnergyTerm", {}).get("conn_atoms"),
        "n_atoms": row["refs"].shape[1],
    }
    table = None
    if "tab" in like:
        overflows = []

        def table(idx, n):
            tab, over = _atom_table(idx, n, like["tab"])
            overflows.append(over)
            return tab

    made = bonded.arrays(parts, described, bonded.listed(like), table, xp=jnp)
    if table is not None:
        overflow |= overflows[0]
    rest = {"bonded": {**made, "tables": rest["bonded"]["tables"]}, "other": rest["other"]}
    is_real = jnp.arange(row["refs"].shape[1]) < row["n_real"]
    pose = pose.replace(
        coords=jnp.where(is_real[None, :, None], row["refs"], 0.0),
        block_type_ind=row["block_type_ind"][None],
        block_coord_offset=row["block_coord_offset"][None],
        block_coord_offset64=row["block_coord_offset"][None].astype(jnp.int64),
        inter_residue_connections=row["connections"][None],
    )
    return (pose, rest, arrays), overflow
