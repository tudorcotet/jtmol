"""Interaction graph and simulated annealing over rotamer assignments.

Ported from tmol's packer (``tmol/pack/compiled``): the interaction graph
builder and the multi-trajectory annealer.

The graph keeps only *molten* blocks, those with more than one rotamer. A
block with one rotamer is background: its pair energies with every molten
rotamer are folded into that rotamer's one-body energy.

The annealer is upstream's funnel:

1. ``n_trajectories`` high-temperature trajectories from random assignments
   (temperature 30 cooling toward 0.3), each followed by a light quench that
   is only used to rank it;
2. the best quarter each seed ten low-temperature trajectories (0.2 toward
   0.1) from their unquenched best assignment, again ranked after a light
   quench;
3. the best quarter of those are fully quenched and returned in order of
   energy.

On a CPU a trajectory is a loop over single-rotamer moves and the calls of a
phase, a few trajectories each, run on threads. On an accelerator one call
takes the whole funnel, and a step of its loop decides the next few moves of
every trajectory together. Both make the same moves.

The compiled phases are shared between interaction graphs. The tables are
padded to lengths from :func:`~jtmol.pack.rotamer_scoring.padded_size`, the
number of moves is an argument and a batch has one size, so a graph of
similar size runs the code compiled for an earlier one, with any number of
trajectories. Padding residues have one rotamer, no neighbour
and are never drawn.

Differences from upstream:

* Upstream runs this funnel only with eight or more threads and otherwise a
  single trajectory on another schedule. Here the funnel always runs.
* Random numbers come from JAX keys derived from the seed, so a seed
  reproduces a run here but not upstream's run with that seed.
* Pair energies of two residues are one dense block, not upstream's blocks
  of 16 by 16 rotamers. The bump check takes a rotamer's best pair energy
  with a neighbouring block over every rotamer there, and a pair with no
  stored energy counts as zero. Upstream takes that minimum over the 16 by
  16 blocks that hold stored pairs.
"""

from __future__ import annotations

import collections
import contextlib
from functools import partial
from typing import Any, Optional

import attr
import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse

from jtmol.pack.padding import MAX_PAIR_ENERGIES, check_pair_energies, padded_size
from jtmol.pack.rotamer_scoring import _chunks, _expand, _map_chunks
from jtmol.types import as_jnp

DEFAULT_ANNEAL_TRAJECTORIES = 128
# Times each phase was traced.
n_traces: collections.Counter = collections.Counter()

# Schedule constants of upstream's FunnelSchedule.
LOTEMP_EXPANSIONS = 10
ROUND1_CUT = 0.25
ROUND2_CUT = 0.25
N_OUTER = 5
INNER_MULT_HITEMP = 0.4
INNER_MULT_LOTEMP = 0.15
HIGH_TEMP_INITIAL, LOW_TEMP_INITIAL = 30.0, 0.3
HIGH_TEMP_LATER, LOW_TEMP_LATER = 0.2, 0.1
COOLING_FACTOR = 0.35
QUENCH_LITE_STRIDE = 31
BUMP_CHECK_CUTOFF = 5.0
# Trajectories in one call of a compiled phase on a CPU, where the calls run
# side by side.
BATCH = {"hitemp": 4, "lotemp": 10, "quench": 5}
# Moves a trajectory looks at in one step on an accelerator, bits of a word, and
# the waves they are decided in, by phase.
WINDOW = 32
WAVES = {"hitemp": 4, "lotemp": 3, "quench": 1}


@attr.s(auto_attribs=True, frozen=True, slots=True)
class PackerEnergyTables:
    """One pose's interaction graph, in the layout the annealer reads.

    Residues are the molten blocks, rotamers the ones kept for them. The pair
    energies of two residues that interact are a dense block of ``energy2b``,
    which may have entries of no block. Each residue lists its neighbours; for
    neighbour slot ``k`` of residue ``r`` the pair energy of local rotamers
    ``(rot_r, rot_k)`` is at
    ``pair_offset[r, k] + rot_r * stride_self[r, k] + rot_k * stride_other[r, k]``.
    """

    n_rots_for_res: np.ndarray  # int32[n_res]
    rot_offset_for_res: np.ndarray  # int32[n_res]
    res_for_rot: np.ndarray  # int32[n_rots]
    energy1b: Any  # float32[n_rots] or more with zeros at the end, of numpy or JAX
    energy2b: Any  # float32[n_pair_energies], of numpy or JAX
    neighbors: np.ndarray  # int32[n_res, max_degree], -1 padded
    pair_offset: np.ndarray  # int32[n_res, max_degree]
    stride_self: np.ndarray  # int32[n_res, max_degree]
    stride_other: np.ndarray  # int32[n_res, max_degree]
    # Bookkeeping back to the rotamer set.
    rot_to_orig_rot: np.ndarray  # int64[n_rots], global rotamer index
    res_to_block: np.ndarray  # int64[n_res]
    background_energy: float  # energy among the background blocks

    @property
    def n_res(self) -> int:
        return int(self.n_rots_for_res.shape[0])

    @property
    def n_rots(self) -> int:
        return int(self.res_for_rot.shape[0])


def build_energy_tables(
    block_for_rot: np.ndarray,
    energy1b: np.ndarray,
    energy2b: sparse.spmatrix,
    bump_check: bool = False,
) -> tuple[PackerEnergyTables, np.ndarray]:
    """Interaction graph of one pose from its rotamer energies.

    Args:
        block_for_rot: block of each rotamer of the pose; rotamers of a block
            are contiguous and blocks ascend.
        energy1b: ``[n]`` one-body energies.
        energy2b: sparse ``[n, n]`` pair energies, each pair stored once with
            the lower block first.
        bump_check: drop rotamers whose best possible energy is above 5 when
            another rotamer of their block is below it.

    Returns:
        The tables, and ``fixed_rot_for_block``: for each block index up to
        the largest, the rotamer of a background block, or -1.
    """
    n = len(block_for_rot)
    energy1b = np.asarray(energy1b, dtype=np.float64)
    # Every pair with an energy once, lower rotamer first.
    coo = sparse.coo_matrix(energy2b)
    stored = (coo.data != 0) & (coo.row != coo.col)
    row, col = coo.row[stored], coo.col[stored]
    lo, hi = np.minimum(row, col), np.maximum(row, col)
    pair_energy = np.asarray(coo.data[stored], dtype=np.float64)
    blocks, first, counts = np.unique(block_for_rot, return_index=True, return_counts=True)
    block_slot = np.searchsorted(blocks, block_for_rot)

    keep = np.ones(n, dtype=bool)
    if bump_check:
        # Best energy a rotamer can reach: its own plus, for each other block,
        # its lowest pair energy with any rotamer there. Pairs with no stored
        # energy do not interact and count as zero.
        # The scratch arrays are dense, [n_rotamers, n_blocks].
        cell = (np.concatenate([lo, hi]), block_slot[np.concatenate([hi, lo])])
        shape = (n, len(blocks))
        lowest = np.full(shape, np.inf)
        np.minimum.at(lowest, cell, np.concatenate([pair_energy, pair_energy]))
        stored = np.zeros(shape, dtype=np.int64)
        np.add.at(stored, cell, 1)
        lowest = np.where(stored >= counts[None, :], lowest, np.minimum(lowest, 0.0))
        best = energy1b + lowest.sum(axis=1)
        block_best = np.full(len(blocks), np.inf)
        np.minimum.at(block_best, block_slot, best)
        keep = (best < BUMP_CHECK_CUTOFF) | (block_best[block_slot] > BUMP_CHECK_CUTOFF)

    kept_per_block = np.bincount(block_slot, weights=keep, minlength=len(blocks)).astype(int)
    molten_block = kept_per_block > 1
    fixed_rot_for_block = np.full(int(blocks.max()) + 1 if n else 0, -1, dtype=np.int64)
    is_fixed = keep & ~molten_block[block_slot]
    fixed_rot_for_block[block_for_rot[is_fixed]] = np.nonzero(is_fixed)[0]
    molten = keep & molten_block[block_slot]

    # Background rotamers add their pair energies to each molten rotamer.
    # A rotamer's pairs are summed in the order of its partners.
    target, other = np.concatenate([hi, lo]), np.concatenate([lo, hi])
    with_fixed = is_fixed[other]
    e1 = energy1b + np.bincount(
        target[with_fixed], np.concatenate([pair_energy, pair_energy])[with_fixed], minlength=n
    )
    background = float(energy1b[is_fixed].sum() + pair_energy[is_fixed[lo] & is_fixed[hi]].sum())

    rot_to_orig = np.nonzero(molten)[0]
    res_blocks = blocks[molten_block]
    res_for_rot = np.searchsorted(res_blocks, block_for_rot[rot_to_orig])
    n_res = len(res_blocks)
    n_rots_for_res = np.bincount(res_for_rot, minlength=n_res)
    rot_offset = np.cumsum(n_rots_for_res) - n_rots_for_res

    # Pairs of two molten rotamers, by residue and local rotamer.
    both = molten[lo] & molten[hi]
    new_index = np.cumsum(molten) - 1
    row, col = new_index[lo[both]], new_index[hi[both]]
    ra, rb = res_for_rot[row], res_for_rot[col]
    # Dense over pairs of residues.
    edge_of = np.zeros((n_res, n_res), dtype=bool)
    edge_of[ra, rb] = True
    edges = np.stack(np.nonzero(edge_of), axis=1)
    size = n_rots_for_res[edges[:, 0]] * n_rots_for_res[edges[:, 1]]
    check_pair_energies(int(size.sum()))
    edge_offset = np.cumsum(size) - size
    edge_of = edge_of.astype(np.int64)
    edge_of[edges[:, 0], edges[:, 1]] = np.arange(len(edges))
    e2 = np.bincount(
        edge_offset[edge_of[ra, rb]]
        + (row - rot_offset[ra]) * n_rots_for_res[rb]
        + (col - rot_offset[rb]),
        pair_energy[both],
        minlength=int(size.sum()),
    ).astype(np.float32)

    neighbors = _neighbour_lists(
        n_res, edges[:, 0], edges[:, 1], edge_offset, n_rots_for_res[edges[:, 1]], 1
    )

    tables = PackerEnergyTables(
        n_rots_for_res=n_rots_for_res.astype(np.int32),
        rot_offset_for_res=rot_offset.astype(np.int32),
        res_for_rot=res_for_rot.astype(np.int32),
        energy1b=e1[rot_to_orig].astype(np.float32),
        energy2b=e2,
        rot_to_orig_rot=rot_to_orig,
        res_to_block=res_blocks,
        background_energy=background,
        **neighbors,
    )
    return tables, fixed_rot_for_block


def _neighbour_lists(n_res, low, high, offset, stride_low, stride_high) -> dict:
    """The neighbours of every residue and where their energies are.

    The energy of rotamer ``i`` of ``low[e]`` with rotamer ``j`` of
    ``high[e]`` is at ``offset[e] + i * stride_low[e] + j * stride_high[e]``.
    """
    res, other = np.concatenate([low, high]), np.concatenate([high, low])
    order = np.argsort(res, kind="stable")
    degree = np.bincount(res, minlength=n_res)
    slot = np.arange(len(res)) - np.repeat(np.cumsum(degree) - degree, degree)
    shape = (n_res, max(int(degree.max(initial=0)), 1))
    strides = [np.broadcast_to(x, low.shape) for x in (stride_low, stride_high)]
    out = {}
    for name, values, fill in (
        ("neighbors", other, -1),
        ("pair_offset", np.concatenate([offset, offset]), 0),
        ("stride_self", np.concatenate(strides), 0),
        ("stride_other", np.concatenate(strides[::-1]), 0),
    ):
        out[name] = np.full(shape, fill, dtype=np.int32)
        out[name][res[order], slot] = values[order]
    return out


def energy_tables_of_pose(rs: Any, pose: int, energy1b: Any, edges: Any) -> tuple:
    """Interaction graph of one pose from the dense energies of block pairs.

    ``energy1b`` covers every rotamer of the rotamer set ``rs`` and ``edges``
    (:class:`~jtmol.pack.site_tiles.Edges`) every pair of its blocks. Returns
    what :func:`build_energy_tables` returns, without a bump check.
    """
    n_blocks = rs.n_rots_for_block.shape[1]
    counts = rs.n_rots_for_block[pose]
    start = int(rs.rot_offset_for_pose[pose])
    first = rs.rot_offset_for_block[pose]
    molten = counts > 1
    fixed_rot = np.where(counts == 1, first - start, -1)

    energy, begin = _energies_of_pose(edges, pose, n_blocks, counts)
    mine = (edges.low // n_blocks == pose) & edges.nonzero
    low, high = edges.low[mine] % n_blocks, edges.high[mine] % n_blocks
    offset, stride = edges.start[mine] - begin, edges.stride[mine]
    both, none = molten[low] & molten[high], ~molten[low] & ~molten[high]

    # A molten block and a background one: the energies to add, and to which rotamer.
    of_low = ~both & molten[low]
    of_high = ~both & ~none & ~of_low
    n_low, n_high = np.where(of_low, counts[low], 0), np.where(of_high, counts[high], 0)
    e, k = _expand(n_low + n_high)
    to = np.where(of_low[e], first[low][e], first[high][e]) + k
    at = offset[e] + k * np.where(of_low[e], 1, stride[e])

    res_to_block = np.nonzero(molten)[0]
    n_rots_for_res = counts[res_to_block]
    res_of = np.cumsum(molten) - 1
    res_for_rot = np.repeat(np.arange(len(res_to_block)), n_rots_for_res)
    rot_offset = np.cumsum(n_rots_for_res) - n_rots_for_res
    local = np.arange(len(res_for_rot)) - rot_offset[res_for_rot]
    rot_to_orig = first[res_to_block][res_for_rot] + local

    alone, apart = first[counts == 1], offset[none]
    if isinstance(energy1b, np.ndarray):
        energy = np.asarray(energy)
        e1 = np.array(energy1b, dtype=np.float64)
        np.add.at(e1, to, energy[at])
        background = float(e1[alone].sum() + energy[apart].astype(np.float64).sum())
        e1 = e1[rot_to_orig].astype(np.float32)
    else:
        rots = np.full(_padded_rotamers(len(rot_to_orig)), -1, dtype=np.int32)
        rots[: len(rot_to_orig)] = rot_to_orig
        lists = [to, at, alone, apart]
        size = padded_size("background entries", max(map(len, lists)), 256)
        lists = [np.pad(x, (0, size - len(x)), constant_values=-1).astype(np.int32) for x in lists]
        e1, background = _condensed(energy1b, energy, rots, *lists)
    lists = _neighbour_lists(
        len(res_to_block), res_of[low[both]], res_of[high[both]], offset[both], 1, stride[both]
    )
    tables = PackerEnergyTables(
        n_rots_for_res=n_rots_for_res.astype(np.int32),
        rot_offset_for_res=rot_offset.astype(np.int32),
        res_for_rot=res_for_rot.astype(np.int32),
        energy1b=e1,
        energy2b=energy,
        rot_to_orig_rot=rot_to_orig - start,
        res_to_block=res_to_block,
        background_energy=background,
        **lists,
    )
    return tables, fixed_rot


def _energies_of_pose(edges: Any, pose: int, n_blocks: int, counts: np.ndarray) -> tuple:
    """The pair energies of one pose with zeros after them, and where they begin.

    ``counts`` are the numbers of rotamers of its blocks. The energies of a
    pose are next to one another, in the order of its edges.
    """
    mine = np.nonzero(edges.low // n_blocks == pose)[0]
    begin = n = 0
    if len(mine):
        begin, last = int(edges.start[mine[0]]), mine[-1]
        end = edges.start[last] + edges.stride[last] * counts[edges.high[last] % n_blocks]
        n = int(end) - begin
    check_pair_energies(n)
    energy = edges.energy
    if (edges.low // n_blocks == pose).all() and energy.size <= MAX_PAIR_ENERGIES:
        return energy, 0
    size = min(padded_size("annealer pair energies", n + 1, 1024, 4.0), MAX_PAIR_ENERGIES + 1)
    if isinstance(energy, np.ndarray):
        out = np.zeros(size, dtype=energy.dtype)
        out[:n] = energy[begin : begin + n]
        return out, begin
    with jax.enable_x64(True):
        return _piece(energy, np.int64(begin), np.int64(n), size), begin


@partial(jax.jit, static_argnums=3)
def _piece(energy, begin, n, size):
    """``size`` entries: ``n`` of ``energy`` from ``begin`` on, and zeros."""
    k = jnp.arange(size, dtype=begin.dtype)
    return jnp.where(k < n, energy[jnp.minimum(begin + k, energy.size - 1)], 0.0)


@jax.jit
def _condensed(e1, energy, rots, to, at, alone, apart):
    """One-body energies ``float32`` of ``rots`` with those of background blocks,
    ``energy[at]``, added at ``to``, and the energy among the background blocks.
    The lists are padded with -1."""

    def entries(values, index):
        return jnp.where(index >= 0, values[jnp.maximum(index, 0)], 0.0)

    background = jnp.sum(entries(e1, alone)) + jnp.sum(entries(energy, apart))
    e1 = e1.at[jnp.where(to >= 0, to, e1.size)].add(entries(energy, at), mode="drop")
    return entries(e1, rots).astype(jnp.float32), background


def _padded_rotamers(n_rots: int) -> int:
    return padded_size("annealer rotamers", n_rots + 1, 64)


# --------------------------------------------------------------------------- #
# Energies of an assignment (local rotamer index per residue).                 #
# --------------------------------------------------------------------------- #


# The compiled phases read the padded tables of :func:`_device_tables`, with
# rotamers numbered over all residues.


def _total(t: dict, cur: jax.Array) -> jax.Array:
    """Energy of an assignment."""
    res = jnp.arange(cur.shape[0])
    e1 = jnp.sum(t["energy1b"][t["rot_offset_for_res"] + cur])
    nbr = t["neighbors"]
    at = t["pair_offset"] + cur[:, None] * t["stride_self"] + cur[nbr] * t["stride_other"]
    # Each pair is listed from both residues; count it from the lower one.
    return e1 + jnp.sum(jnp.where(nbr > res[:, None], t["energy2b"][at], 0.0))


_totals = jax.vmap(_total, in_axes=(None, 0))


# --------------------------------------------------------------------------- #
# Trajectories.                                                                #
# --------------------------------------------------------------------------- #


def _sweep_one(t, cur, rot, threshold, n_moves):
    """:func:`_sweep` of one trajectory, move by move."""
    n_all = rot.shape[0]

    def step(i, state):
        cur, accepted, change = state
        new = rot[i]
        res = t["res_for_rot"][new]
        offset = t["rot_offset_for_res"][res]
        old_local, new_local = cur[res], new - offset
        prev = offset + old_local

        def add(k, total):
            at = t["pair_offset"][res, k] + cur[t["neighbors"][res, k]] * t["stride_other"][res, k]
            step = t["stride_self"][res, k]
            e2 = t["energy2b"]
            return total + (e2[at + new_local * step] - e2[at + old_local * step])

        d = t["energy1b"][new] - t["energy1b"][prev]
        d = jax.lax.fori_loop(0, t["degree"][res], add, d)
        accept = (new != prev) & (d < threshold[i])
        return (
            cur.at[res].set(jnp.where(accept, new_local, old_local)),
            accepted.at[i].set(accept),
            change.at[i].set(jnp.where(accept, d, 0.0)),
        )

    state = cur, jnp.zeros(n_all, dtype=bool), jnp.zeros(n_all, dtype=jnp.float32)
    return jax.lax.fori_loop(0, jnp.int32(n_moves), step, state)


def _by_pair(t):
    """The tables with those that :func:`_sweep_window` reads by pair of
    residues: whether they interact, and where their energies are (those of
    two that do not are the zero)."""
    n_res, nbr = len(t["degree"]), t["neighbors"]
    res = jnp.arange(n_res)[:, None]
    real = jnp.arange(nbr.shape[1]) < t["degree"][:, None]
    at = res, jnp.where(real, nbr, n_res)
    zero = t["energy2b"].shape[0] - 1
    found = {"interacts": jnp.eye(n_res, dtype=bool).at[at].set(True, mode="drop")}
    for name, values, fill in (
        ("offset", t["pair_offset"], zero),
        ("self", t["stride_self"], 0),
        ("other", t["stride_other"], 0),
    ):
        table = jnp.full((n_res, n_res), fill, dtype=jnp.int32)
        found[f"pair {name}"] = table.at[at].set(values, mode="drop")
    return {**t, **found}


def _sweep_window(t, cur, rot, threshold, n_moves, waves):
    """:func:`_sweep` in steps that look at several moves at once.

    A step looks at the next ``WINDOW`` moves of every trajectory, and decides
    them in ``waves``. A move whose outcome no earlier open move can change is
    decided: every earlier open move on its residue or on one of its
    neighbours is rejected and is itself decided. Decided moves need not be
    consecutive. A wave after the first sees the moves made by the ones before
    it through the pair energies between the moves of the window.
    """
    n_batch, n_all = rot.shape
    n_res = cur.shape[1]
    word = jnp.uint32
    slot = jnp.arange(WINDOW, dtype=jnp.int32)
    lane = jnp.arange(n_batch, dtype=jnp.int32)[:, None]
    bit = word(1) << slot.astype(word)
    # Moves past the end look like moves that are never accepted.
    threshold = jnp.where(jnp.arange(n_all) < n_moves, threshold, -jnp.inf)
    rot, threshold = (
        jnp.pad(x, ((0, 0), (0, WINDOW)), constant_values=fill)
        for x, fill in ((rot, 0), (threshold, -jnp.inf))
    )
    res = t["res_for_rot"][rot]
    local = rot - t["rot_offset_for_res"][res]
    width = rot.shape[1]
    # Bit ``32 - k`` of ``near[b, i]``: move ``i - k`` is on the residue of move
    # ``i`` or on a neighbour of it. The same of ``same`` and ``later``, for
    # the residue alone and for move ``i + k``.
    near = same = later = jnp.zeros(rot.shape, dtype=word)
    for k in range(1, WINDOW):
        a, b = res[:, k:], res[:, :-k]
        touch, equal = t["interacts"][a, b].astype(word), (a == b).astype(word)
        after = ((0, 0), (k, 0))
        near = near | jnp.pad(touch << word(32 - k), after)
        same = same | jnp.pad(equal << word(32 - k), after)
        later = later | jnp.pad(equal << word(k), ((0, 0), (0, k)))

    def step(state):
        cur, start, decided, change = state
        at = lane * width + start[:, None] + slot

        def here(x):
            return x.reshape(-1)[at]

        # The energy of a move's residue with its new and with its old rotamer.
        r, new, new_rot, limit = here(res), here(local), here(rot), here(threshold)
        old = cur.reshape(-1)[lane * n_res + r]
        old_rot = t["rot_offset_for_res"][r] + old
        there = cur.reshape(-1)[(lane * n_res)[:, :, None] + t["neighbors"][r]]
        there = there * t["stride_other"][r] + t["pair_offset"][r]
        e1, e2, stride = t["energy1b"], t["energy2b"], t["stride_self"][r]
        with_new = e1[new_rot] + jnp.sum(e2[there + new[..., None] * stride], axis=-1)
        with_old = e1[old_rot] + jnp.sum(e2[there + old[..., None] * stride], axis=-1)
        earlier = here(near) >> (32 - slot).astype(word)
        earlier_same = here(same) >> (32 - slot).astype(word)
        later_same = here(later) << slot.astype(word)

        # By two moves of the window, what the second one adds to the energy of
        # the new and of the old rotamer of the first.
        mine, other = r[:, :, None], r[:, None, :]
        base, by_mine, by_other = (t[f"pair {x}"][mine, other] for x in ("offset", "self", "other"))

        def pair(x, y):
            return e2[base + x[:, :, None] * by_mine + y[:, None, :] * by_other]

        new_old = pair(new, old)
        on_new, on_old = pair(new, new) - new_old, jnp.swapaxes(new_old, 1, 2) - pair(old, old)

        done, made, rounds = decided, jnp.zeros(n_batch, dtype=word), []
        for wave in range(waves):
            after, before, now = with_new, with_old, old
            if wave:
                # A move stands until a later one on its residue is made.
                stands = ((made[:, None] & bit) != 0) & ((made[:, None] & later_same) == 0)
                after = after + jnp.sum(jnp.where(stands[:, None], on_new, 0.0), axis=-1)
                before = before + jnp.sum(jnp.where(stands[:, None], on_old, 0.0), axis=-1)
                # The rotamer the residue has is that of the last move made on it.
                last = made[:, None] & earlier_same
                from_ = lane * WINDOW + WINDOW - 1 - jax.lax.clz(last).astype(jnp.int32)
                from_ = jnp.where(last != 0, from_, 0)
                before = jnp.where(last != 0, after.reshape(-1)[from_], before)
                now = jnp.where(last != 0, new.reshape(-1)[from_], old)
            d = after - before
            accept = (new != now) & (d < limit)
            accept = jnp.sum(jnp.where(accept, bit, 0), axis=1, dtype=word) & ~done
            # Later moves wait for the open ones that are accepted or wait themselves.
            waiting, free = accept, jnp.zeros(n_batch, dtype=word)
            for k in range(WINDOW):
                is_free = (earlier[:, k] & waiting) == 0
                is_open = (done & word(1 << k)) == 0
                free = jnp.where(is_open & is_free, free | word(1 << k), free)
                waiting = jnp.where(is_open & ~is_free, waiting | word(1 << k), waiting)
            done, newly = done | free, accept & free
            made = made | newly
            rounds.append((newly, d))
        total = jnp.zeros((n_batch, WINDOW), dtype=jnp.float32)
        for newly, d in rounds:
            total = jnp.where((newly[:, None] & bit) != 0, d, total)
        # Moves that change nothing write outside the arrays.
        is_made = (made[:, None] & bit) != 0
        stands = is_made & ((made[:, None] & later_same) == 0)
        cur = put(cur, jnp.where(stands, lane * n_res + r, cur.size), new)
        change = put(change, jnp.where(is_made, at, change.size), total)
        run = jax.lax.population_count(done & ~(done + 1)).astype(jnp.int32)
        kept = jnp.where(run < 32, done >> jnp.minimum(run, 31).astype(word), 0)
        return cur, jnp.minimum(start + run, n_all), kept, change

    def put(x, at, values):
        flat = x.reshape(-1).at[at].set(values, mode="drop", unique_indices=True)
        return flat.reshape(x.shape)

    state = (
        cur,
        jnp.zeros(n_batch, dtype=jnp.int32),
        jnp.zeros(n_batch, dtype=word),
        jnp.full(rot.shape, jnp.inf, dtype=jnp.float32),
    )
    cur, _, _, change = jax.lax.while_loop(lambda s: jnp.any(s[1] < n_moves), step, state)
    accepted = change[:, :n_all] < jnp.inf
    return cur, accepted, jnp.where(accepted, change[:, :n_all], 0.0)


def _sweep(t, cur, rot, threshold, n_moves, waves):
    """Offer ``rot[b, i]`` (global rotamers) to trajectory ``b`` in order ``i``.

    A move is accepted when its energy change is below ``threshold[b, i]``,
    and moves from ``n_moves`` on are not made. Returns the assignments, and
    for every move whether it was accepted and its energy change if it was.
    ``waves`` is for :func:`_sweep_window`.

    A step of a compiled loop costs an accelerator about the same however
    much it computes, and a CPU its arithmetic.
    """
    if jax.default_backend() != "cpu":
        return _sweep_window(t, cur, rot, threshold, n_moves, waves)
    return jax.lax.map(lambda one: _sweep_one(t, *one, n_moves), (cur, rot, threshold))


def _anneal(t, keys, cur, hi, lo, share, waves):
    """Metropolis annealing with geometric cooling from ``hi`` toward ``lo``.

    ``keys[b]`` and ``cur[b]`` belong to trajectory ``b``; ``share`` times the
    number of rotamers is the number of moves at each temperature. Returns
    the lowest-energy assignments seen.
    """
    n_rots = t["n_rots"].astype(jnp.uint32)
    n_inner = (n_rots * jnp.float32(share)).astype(jnp.int32)
    max_inner = int(t["res_for_rot"].shape[0] * share)
    n_batch, n_res = cur.shape
    lane = jnp.arange(n_batch, dtype=jnp.int32)[:, None]

    def outer(carry, keys):
        cur, best, best_e, temperature = carry
        # Three random words per move, drawn for the whole round at once.
        words = jax.vmap(lambda key: jax.random.bits(key, (max_inner, 3), jnp.uint32))(keys)
        # A residue is drawn in proportion to its rotamer count, then one of
        # its rotamers uniformly.
        res = t["res_for_rot"][(words[..., 0] % n_rots).astype(jnp.int32)]
        local = (words[..., 1] % t["n_rots_for_res"][res].astype(jnp.uint32)).astype(jnp.int32)
        uniform = (words[..., 2] >> 8).astype(jnp.float32) * jnp.float32(2.0**-24)
        after, accepted, change = _sweep(
            t, cur, t["rot_offset_for_res"][res] + local, -temperature * jnp.log(uniform), n_inner,
            waves,
        )  # fmt: skip
        # The energy is summed anew each round so rounding does not build up.
        energy = _totals(t, cur)[:, None] + jnp.cumsum(change, axis=1)
        energy = jnp.where(accepted, energy, jnp.inf)
        lowest = jnp.argmin(energy, axis=1)[:, None]
        lowest_e = energy[lane, lowest][:, 0]
        # The assignment there: the last move accepted on each residue by then.
        order = jnp.arange(max_inner, dtype=jnp.int32)
        last = jnp.full((n_batch, n_res), -1, dtype=jnp.int32)
        last = last.at[lane, res].max(jnp.where(accepted & (order <= lowest), order, -1))
        there = jnp.where(last >= 0, local[lane, jnp.maximum(last, 0)], cur)
        better = lowest_e < best_e
        best = jnp.where(better[:, None], there, best)
        best_e = jnp.where(better, lowest_e, best_e)
        return (after, best, best_e, COOLING_FACTOR * (temperature - lo) + lo), None

    keys = jnp.swapaxes(jax.vmap(lambda key: jax.random.split(key, N_OUTER))(keys), 0, 1)
    (_, best, _, _), _ = jax.lax.scan(outer, (cur, cur, _totals(t, cur), jnp.float32(hi)), keys)
    return best


def _quench(t, keys, cur, candidates):
    """One greedy pass over ``candidates`` (global rotamer indices) in random
    order, those that are padding last."""
    shape = candidates.shape
    words = jax.vmap(lambda key: jax.random.bits(key, shape, jnp.uint32))(keys)
    real = candidates < t["n_rots"]
    words = jnp.where(real, words, np.uint32(2**32 - 1))
    _, rot = jax.lax.sort_key_val(words, jnp.broadcast_to(candidates, words.shape))
    threshold = jnp.zeros(rot.shape, dtype=jnp.float32)
    return _sweep(t, cur, rot, threshold, jnp.sum(real), WAVES["quench"])[0]


def _split(keys, n):
    return tuple(jnp.swapaxes(jax.vmap(lambda key: jax.random.split(key, n))(keys), 0, 1))


def _hitemp(t, keys, lite):
    n_traces["hitemp"] += 1
    k0, k1, k2 = _split(keys, 3)
    counts = t["n_rots_for_res"]
    start = jax.vmap(lambda key: jax.random.randint(key, counts.shape, 0, counts))(k0)
    best = _anneal(
        t, k1, start.astype(jnp.int32), HIGH_TEMP_INITIAL, LOW_TEMP_INITIAL, INNER_MULT_HITEMP,
        WAVES["hitemp"],
    )  # fmt: skip
    # The unquenched best seeds the next phase; its light quench ranks it.
    return best, _totals(t, _quench(t, k2, best, lite))


def _lotemp(t, keys, starts, lite):
    n_traces["lotemp"] += 1
    k1, k2 = _split(keys, 2)
    best = _anneal(
        t, k1, starts, HIGH_TEMP_LATER, LOW_TEMP_LATER, INNER_MULT_LOTEMP, WAVES["lotemp"]
    )
    cur = _quench(t, k2, best, lite)
    return cur, _totals(t, cur)


def _full_quench(t, keys, starts, everything):
    n_traces["quench"] += 1
    cur = _quench(t, keys, starts, everything)
    return cur, _totals(t, cur)


_PHASES = {"hitemp": _hitemp, "lotemp": _lotemp, "quench": _full_quench}
_COMPILED_PHASES = {name: jax.jit(phase) for name, phase in _PHASES.items()}


def _funnel_sizes(n_trajectories):
    """Trajectories of the low-temperature round and of the full quench."""
    n_lo = int(n_trajectories * LOTEMP_EXPANSIONS * ROUND1_CUT)
    return n_lo, int(n_lo * ROUND2_CUT)


def _funnel(key, n_trajectories, run):
    """Scores, ascending, and assignments of the funnel.

    ``run(name, keys, *starts)`` is a phase over trajectories.
    """
    n_lo, n_fq = _funnel_sizes(n_trajectories)
    keys = [
        jax.random.split(k, n)
        for k, n in zip(jax.random.split(key, 3), (n_trajectories, n_lo, n_fq))
    ]
    hi_best, hi_score = run("hitemp", keys[0])
    source = jnp.argsort(hi_score)[np.arange(n_lo) // LOTEMP_EXPANSIONS]
    lo_cur, lo_score = run("lotemp", keys[1], hi_best[source])
    kept = jnp.argsort(lo_score)[:n_fq]
    fq, fq_score = run("quench", keys[2], lo_cur[kept])
    order = jnp.argsort(fq_score)
    return fq_score[order], fq[order]


@partial(jax.jit, static_argnums=1)
def _funnel_at_once(key, n_trajectories, t, lite, everything):
    last = {"hitemp": lite, "lotemp": lite, "quench": everything}
    t = _by_pair(t)

    def run(name, *args):
        return _PHASES[name](t, *args, last[name])

    return _funnel(key, n_trajectories, run)


def _device_tables(tables: PackerEnergyTables) -> tuple:
    """The tables padded for the compiled phases, and their padded sizes.

    There is one residue and one rotamer more than the graph has: the first
    padding residue owns the first padding rotamer. Padding neighbours are
    that residue, and their energy is a zero at the end of ``energy2b``.
    """
    n_res, n_rots = tables.n_res, tables.n_rots
    counts, nbr = tables.n_rots_for_res.astype(np.int64), tables.neighbors
    is_nbr = nbr >= 0
    last = (counts[:, None] - 1) * tables.stride_self + (counts[nbr] - 1) * tables.stride_other
    n_energies = int((tables.pair_offset + last + 1)[is_nbr].max(initial=0))
    energy2b = tables.energy2b
    if energy2b.shape[0] <= n_energies:
        # Padding the tables costs memory and no moves, so the pair energies
        # may be padded further than the rest.
        size = padded_size("annealer pair energies", n_energies + 1, 1024, 4.0)
        energy2b = np.pad(np.asarray(energy2b), (0, size - energy2b.shape[0]))
    zero = energy2b.shape[0] - 1
    size = {
        "res": padded_size("annealer residues", n_res + 1, 16),
        "rot": _padded_rotamers(n_rots),
        "nbr": padded_size("annealer neighbours", nbr.shape[1], 16),
        "pair": zero + 1,
    }

    def padded(x, fill, *axes):
        widths = [(0, size[axis] - n) for axis, n in zip(axes, x.shape)]
        return np.pad(x, widths, constant_values=fill)

    energy1b = tables.energy1b
    if isinstance(energy1b, np.ndarray):
        energy1b = padded(energy1b, 0.0, "rot")
    t = {
        "n_rots": np.int32(n_rots),
        "n_rots_for_res": padded(tables.n_rots_for_res, 1, "res"),
        "rot_offset_for_res": padded(tables.rot_offset_for_res, n_rots, "res"),
        "res_for_rot": padded(tables.res_for_rot, n_res, "rot"),
        "energy1b": energy1b,
        "degree": padded(is_nbr.sum(axis=1).astype(np.int32), 0, "res"),
        "neighbors": padded(np.where(is_nbr, nbr, n_res).astype(np.int32), n_res, "res", "nbr"),
        "pair_offset": padded(
            np.where(is_nbr, tables.pair_offset, zero).astype(np.int32), zero, "res", "nbr"
        ),
        "stride_self": padded(tables.stride_self, 0, "res", "nbr"),
        "stride_other": padded(tables.stride_other, 0, "res", "nbr"),
        "energy2b": energy2b,
    }
    return t, size


@contextlib.contextmanager
def _draws():
    """The settings of JAX that the numbers drawn for a seed depend on.

    A thread has its own. Without the partitionable form of threefry the first
    draws of a longer array differ from those of a shorter one, and the arrays
    are padded.
    """
    with jax.enable_x64(True), jax.threefry_partitionable(True):
        yield


def _in_batches(phase, key, *per_trajectory) -> tuple:
    """``phase`` over trajectories, ``key[1]`` at a time, as numpy arrays.

    The arguments hold a row per trajectory; ``key`` is the one of
    :func:`~jtmol.pack.rotamer_scoring._map_chunks`. Batches of one size run the
    same compiled phase whatever the number of trajectories; the last one is
    filled up with copies of its first trajectory.
    """
    args = [np.asarray(a) for a in per_trajectory]

    def call(idx, count):
        with _draws():
            return [np.asarray(o)[:count] for o in phase(*(a[idx] for a in args))]

    out = _map_chunks(call, _chunks(len(args[0]), key[1]), key)()
    return tuple(np.concatenate(parts) for parts in zip(*out))


@_draws()
def run_simulated_annealing(
    tables: PackerEnergyTables,
    seed: Optional[int] = None,
    n_trajectories: int = DEFAULT_ANNEAL_TRAJECTORIES,
) -> tuple[np.ndarray, np.ndarray]:
    """Rank rotamer assignments of one pose by simulated annealing.

    Args:
        tables: the pose's interaction graph.
        seed: seed of every random draw; the same seed and tables give the
            same result. ``None`` draws a fresh seed.
        n_trajectories: high-temperature trajectories; at least 4.

    Returns:
        ``scores[n_final]`` ascending and ``assignments[n_final, n_res]``
        (local rotamer per residue), with
        ``n_final = int(int(n_trajectories * 10 * 0.25) * 0.25)``. The scores
        leave out ``tables.background_energy``.
    """
    if n_trajectories < 4:
        raise ValueError(f"n_trajectories must be at least 4; got {n_trajectories}")
    if tables.n_res == 0:
        n_fq = _funnel_sizes(n_trajectories)[1]
        return np.zeros(n_fq, dtype=np.float32), np.zeros((n_fq, 0), dtype=np.int32)
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1)[0])
    n_res, n_rots = tables.n_res, tables.n_rots

    t, size = _device_tables(tables)
    local = np.arange(n_rots) - tables.rot_offset_for_res[tables.res_for_rot]
    # A padding candidate is the padding rotamer, which its residue already has.
    everything = np.full(size["rot"], n_rots, dtype=np.int32)
    everything[:n_rots] = np.arange(n_rots)
    # The light quench tries every 31st rotamer of each residue.
    lite = np.full(size["rot"] // QUENCH_LITE_STRIDE + size["res"], n_rots, dtype=np.int32)
    first_of_31 = np.nonzero(local % QUENCH_LITE_STRIDE == 0)[0]
    lite[: len(first_of_31)] = first_of_31
    key = jax.random.PRNGKey(seed)
    if jax.default_backend() == "cpu":
        t, lite, everything = jax.tree_util.tree_map(as_jnp, (t, lite, everything))
        last = {"hitemp": lite, "lotemp": lite, "quench": everything}

        def run(name, *args):
            return _in_batches(
                lambda *rows: _COMPILED_PHASES[name](t, *rows, last[name]),
                (name, BATCH[name], *size.values()),
                *args,
            )

        scores, found = _funnel(key, n_trajectories, run)
    else:
        scores, found = _funnel_at_once(key, n_trajectories, t, lite, everything)
    return np.asarray(scores), np.asarray(found)[:, :n_res]


def energy_of_assignment(tables: PackerEnergyTables, assignment: Any) -> float:
    """Energy of one assignment (local rotamer per residue), in float64 numpy."""
    a = np.asarray(assignment, dtype=np.int64)
    e = float(tables.energy1b[tables.rot_offset_for_res + a].astype(np.float64).sum())
    nbr = tables.neighbors
    idx = (
        tables.pair_offset
        + a[:, None] * tables.stride_self
        + a[np.maximum(nbr, 0)] * tables.stride_other
    )
    lower = (nbr >= 0) & (nbr > np.arange(tables.n_res)[:, None])
    if tables.energy2b.size:
        energy2b = np.asarray(tables.energy2b)
        e += float(energy2b[np.where(lower, idx, 0)][lower].astype(np.float64).sum())
    return e


__all__ = [
    "DEFAULT_ANNEAL_TRAJECTORIES",
    "PackerEnergyTables",
    "build_energy_tables",
    "energy_of_assignment",
    "energy_tables_of_pose",
    "run_simulated_annealing",
]
