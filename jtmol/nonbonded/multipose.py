"""Nonbonded pair terms for many conformations of one topology on a Verlet list.

Topology, count-pair separations and parameters are shared and only the
coordinates vary. The setup builds one union Verlet list: a candidate
``(i<j)`` pair is kept if it is within ``cutoff+skin`` in any conformation.
Each conformation's own candidate set holds all its pairs within the cutoff,
so the union does too, and a union edge that is too far apart in one
conformation scores exactly 0 there (every term is 0 beyond its cutoff).

The per-pair physics is that of the score terms (``lj_atr_rep``,
``lk_isotropic_pair``, ``elec_pair``, ``lk_ball_pair``, ``hbond_pair_V``,
``_place_all_waters``), and their edge paths broadcast over the pose axis
(``coords[:, edge_i, :]`` is ``[P,E,3]``), so ``[P,N,3]`` coordinates and the
union edges evaluate all P conformations in one call. :func:`s2_energies`
returns all nine channels (fa_ljatr, fa_ljrep, fa_lk, fa_elec, lk_ball_iso,
lk_ball, lk_bridge, lk_bridge_uncpl, hbond), each as ``[P]``, with the value
and gradient of the single-pose terms.

Importing this module turns on ``jax_enable_x64`` for the whole process. The
line below sets it, and so does importing :mod:`jtmol.score.hbond`, whose
degree-10 polynomials need float64 to match upstream.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import attrs
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from jtmol.nonbonded.verlet import (  # noqa: E402
    VerletList,
    build_verlet_list,
    resolve_param_db,
)
from jtmol.nonbonded.hbond import HBondVerletState, hbond_verlet_state  # noqa: E402
from jtmol.score.elec.elec_energy_term import ElecEnergyTerm  # noqa: E402
from jtmol.score.hbond.hbond_energy_term import HBondEnergyTerm  # noqa: E402
from jtmol.score.ljlk.ljlk_energy_term import LJLKEnergyTerm  # noqa: E402
from jtmol.score.lk_ball.lk_ball_energy_term import LKBallEnergyTerm  # noqa: E402
from jtmol.score.common import distance  # noqa: E402
from jtmol.score.common.palette import kept_on  # noqa: E402
from jtmol.score.elec.params import palette_tables  # noqa: E402
from jtmol.score.common.count_pair import (  # noqa: E402
    MAX_COUNTPAIR_SEPARATION,
    bonded_path_length_at,
    bonded_path_length_direct_at,
    connection_path_lengths,
    ligand_count_pair_at,
    ljlk_bonded_path_length_at,
)
from jtmol.score.hbond.potentials import hbond_pair_V  # noqa: E402
from jtmol.score.score_types import ScoreType  # noqa: E402
from jtmol.types import as_jnp  # noqa: E402

# Pair cutoff shared by ljlk (max_dis) and lk_ball, whose ``lk_ball_pair``
# multiplies all four channels by ``dist < distance_threshold``. elec is 0
# beyond 5.5, so it reads a superset of its own pairs.
_FULL_CUTOFF = 6.0

# Per-atom LJLK/elec side params consumed by lj_atr_rep / lk_isotropic_pair.
_SIDE_FIELDS = (
    "lj_radius",
    "lj_wdepth",
    "is_donor",
    "is_acceptor",
    "is_hydroxyl",
    "is_polarh",
    "lk_volume",
    "lk_dgfree",
    "lk_lambda",
    "is_carbon_lk",
)

# Per-atom lk_ball fields the edge path reads. setup_s2 tiles them over the
# pose axis, which ``_eval_full`` maps over.
_LKBALL_ATOM = (
    "lj_radius",
    "lk_dgfree",
    "lk_lambda",
    "lk_volume",
    "is_donor",
    "is_acceptor",
    "is_hydroxyl",
    "is_polarh",
    "is_carbon_lk",
    "is_polar",
    "is_occluder",
    "is_real",
    "B_idx",
    "B0_idx",
    "acc_hybridization",
    "attached_H_idx",
    "attached_H_mask",
    "n_attached_H",
)


class _LJLKGlobals:
    """The five ljlk global scalars ``lj_atr_rep`` / ``lk_isotropic_pair`` read."""

    def __init__(self, ls):
        self.lj_hbond_dis = ls.global_lj_hbond_dis
        self.lj_hbond_OH_donor_dis = ls.global_lj_hbond_OH_donor_dis
        self.lj_hbond_hdis = ls.global_lj_hbond_hdis
        self.max_dis = ls.global_max_dis
        self.lj_dlin_sigma_factor = ls.global_lj_dlin_sigma_factor


def build_union_verlet_list(coords_PN3, cutoff, skin=1.0, atom_is_real=None) -> VerletList:
    """EXACT-UNION Verlet list over P conformations of one shared topology.

    A candidate ``(i<j)`` pair is kept if it lies within ``cutoff+skin`` for ANY
    of the P poses. Reuses :func:`build_verlet_list` per pose (hence exact and
    uncapped) and unions the resulting pair sets. The union is a
    complete superset of every pose's within-cutoff set.

    ``coords_PN3``: ``[P,N,3]``. Returns a :class:`VerletList` whose ``pairs_i/j``
    are the union edges.
    """
    coords = np.asarray(coords_PN3, dtype=np.float64)
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError(f"coords_PN3 must be [P,N,3], got {coords.shape}")
    P, N = coords.shape[0], coords.shape[1]
    keys = []
    ref: VerletList | None = None
    for p in range(P):
        ref = build_verlet_list(coords[p], cutoff, skin, atom_is_real=atom_is_real)
        keys.append(np.asarray(ref.pairs_i).astype(np.int64) * N + np.asarray(ref.pairs_j))
    if P == 1:
        pi, pj = np.asarray(ref.pairs_i), np.asarray(ref.pairs_j)  # sorted by (i, j) already
    else:
        # np.unique sorts the keys, which orders the pairs by (i, j).
        pi, pj = (x.astype(np.int32) for x in np.divmod(np.unique(np.concatenate(keys)), N))
    return VerletList(
        pairs_i=jax.device_put(pi),
        pairs_j=jax.device_put(pj),
        skin=float(skin),
    )


@dataclass
class S2Bundle:
    """Shared-topology multi-pose evaluation state (union edges swapped in)."""

    lt: Any
    ls: Any  # ljlk term + state (union half-edges)
    et: Any
    es: Any  # elec term + state (union half-edges)
    kt: Any
    ks: Any  # lk_ball term + state (union directed edges, params tiled [P,N])
    hs: Any  # hbond state (union donor x acceptor edges)
    union: VerletList
    P: int
    N: int
    dense: Any = None  # the coordinate-independent setups, for the next list of this pose
    coords: Any = None  # [P, N, 3] the conformations the lists hold at
    palette: Any = None  # the packed block types of the pose


def _bcast_P(x, P):
    return jnp.broadcast_to(x, (P,) + tuple(x.shape[1:]))


def _bonded_pair_table(pose_stack, pbt, scoring) -> tuple:
    """Count-pair separations of every atom pair of a single-pose stack that
    is fewer than ``MAX_COUNTPAIR_SEPARATION`` bonds apart in some convention.

    Returns ``(keys, separations)``: ``keys`` holds ``i * N + j`` (``i < j``)
    in increasing order and ``separations`` ``[T, 3]`` the lk_ball, LJ/LK and
    electrostatics separations of each pair. Every other pair has
    ``MAX_COUNTPAIR_SEPARATION`` in all three. The table follows from the
    topology alone, so each neighbour list of the pose reads it instead of
    walking the bond graph again.

    The rows of two blocks follow from their two block types and the bonds
    between their connection atoms, so they are kept on the palette by those
    and computed for the block pairs it has not seen.
    """
    n_atoms = int(pose_stack.coords.shape[1])
    bti = np.asarray(pose_stack.block_type_ind)[0]
    start = np.asarray(pose_stack.block_coord_offset)[0]
    count = np.asarray(pbt.n_atoms)[np.where(bti >= 0, bti, 0)]
    # Atoms of two blocks can be that close only if two of their connection
    # atoms are.
    paths = connection_path_lengths(pose_stack, pbt)  # [B, C, B, C]
    direct = np.asarray(pose_stack.inter_block_bondsep)[0]  # [B, B, C, C]
    near = paths.min(axis=(1, 3)) < MAX_COUNTPAIR_SEPARATION
    np.fill_diagonal(near, True)
    blocks = list(zip(*np.nonzero(np.triu(near) & (bti >= 0)[:, None] & (bti >= 0)[None, :])))
    names = [
        (bti[a], bti[b], a == b, paths[a, :, b, :].tobytes(), direct[a, b].tobytes())
        for a, b in blocks
    ]
    rosetta_typed, elec_db = scoring.genbonded.rosetta_typed, scoring.elec
    key = "bonded pair rows", rosetta_typed, id(elec_db)
    known = kept_on(pbt, key, dict, elec_db)
    new = {name: ab for name, ab in zip(names, blocks) if name not in known}
    if new:
        at_a, at_b = [], []
        for a, b in new.values():
            i, j = np.meshgrid(np.arange(count[a]), np.arange(count[b]), indexing="ij")
            keep = (i < j) | (a != b)
            at_a.append(start[a] + i[keep])
            at_b.append(start[b] + j[keep])
        size = np.cumsum([len(x) for x in at_a])[:-1]
        at_a, at_b = np.concatenate(at_a), np.concatenate(at_b)
        lk = bonded_path_length_at(pose_stack, pbt, at_a, at_b)
        el = bonded_path_length_direct_at(
            pose_stack,
            pbt,
            *palette_tables(pbt, elec_db)[1:],
            at_a,
            at_b,
        )
        # LJ/LK and elec give ligand-typed pairs three or four bonds apart full
        # weight; lk_ball does not.
        sep = np.stack(
            [
                lk,
                ljlk_bonded_path_length_at(pose_stack, pbt, rosetta_typed, lk, at_a, at_b),
                ligand_count_pair_at(pose_stack, pbt, rosetta_typed, el, at_a, at_b),
            ],
            axis=1,
        ).astype(np.int32)
        for name, (a, b), i, j, rows in zip(
            new, new.values(), np.split(at_a, size), np.split(at_b, size), np.split(sep, size)
        ):
            keep = (rows != MAX_COUNTPAIR_SEPARATION).any(axis=1)
            known[name] = (i[keep] - start[a], j[keep] - start[b], rows[keep])

    rows = [known[name] for name in names]
    if not rows:
        return np.zeros(0, np.int64), np.zeros((0, 3), np.int32)
    i = np.concatenate([start[a] + r[0] for (a, _), r in zip(blocks, rows)]).astype(np.int64)
    j = np.concatenate([start[b] + r[1] for (_, b), r in zip(blocks, rows)]).astype(np.int64)
    keys = np.minimum(i, j) * n_atoms + np.maximum(i, j)
    order = np.argsort(keys)
    return keys[order], np.concatenate([r[2] for r in rows])[order]


def _bonded_pair_separations(table, i, j, n_atoms) -> np.ndarray:
    """``[E, 3]`` separations of the pairs ``(i, j)``, ``i < j``, from
    :func:`_bonded_pair_table`."""
    keys, sep = table
    wanted = np.asarray(i, dtype=np.int64) * n_atoms + np.asarray(j)
    at = np.searchsorted(keys, wanted)
    # One row past the table stands for every pair that is not in it.
    keys = np.append(keys, -1)
    sep = np.concatenate([sep, np.full((1, 3), MAX_COUNTPAIR_SEPARATION, np.int32)])
    return sep[np.where(keys[at] == wanted, at, len(keys) - 1)]


def s2_dense(pose_stack, param_db=None) -> tuple:
    """What the lists of a pose are built from besides its coordinates: the
    ``dense`` field of :class:`S2Bundle`."""
    db = resolve_param_db(param_db)
    lt, et, kt, ht = (
        LJLKEnergyTerm(db),
        ElecEnergyTerm(db),
        LKBallEnergyTerm(db),
        HBondEnergyTerm(db),
    )
    # The edge lists carry the count-pair separations, so the dense setups
    # get a placeholder and skip their [N, N] matrices.
    no_matrix = as_jnp(np.zeros((1, 1, 1), dtype=np.int32))
    ld, ed, kd = (
        t.setup_for_pose_stack(pose_stack, bonded_path_length=no_matrix) for t in (lt, et, kt)
    )
    hd = ht.setup_for_pose_stack(pose_stack)
    kt.use_neighbor_list = True  # _eval_full takes its edge branch only with the flag set
    pairs = _bonded_pair_table(pose_stack, pose_stack.packed_block_types, db.scoring)
    return lt, ld, et, ed, kt, kd, hd, pairs


def setup_s2(pose_stack, coords_PN3, param_db=None, skin=1.0, dense=None) -> S2Bundle:
    """Build the shared-topology multi-pose bundle for ``coords_PN3`` ``[P,N,3]``.

    ``pose_stack`` is the single-pose (P==1) base topology; the P conformations
    ride in ``coords_PN3``. Each term's dense setup supplies the per-atom
    params; one exact-union neighbour list supplies the edges of ljlk, elec
    and lk_ball, and the count-pair separations are evaluated on those edges.

    ``dense`` is the ``dense`` field of an earlier bundle of the same pose
    stack and database. Passing it skips the per-term setups, which do not
    depend on the coordinates, and builds the lists only.
    """
    if int(np.asarray(pose_stack.coords).shape[0]) != 1:
        raise ValueError("setup_s2 expects a single-pose base pose_stack (P==1)")
    coords = np.asarray(coords_PN3, dtype=np.float64)
    P, N, _ = coords.shape

    dense = dense or s2_dense(pose_stack, param_db)
    lt, ld, et, ed, kt, kd, hd, pairs = dense

    atom_is_real = np.asarray(ld.atom_is_real, dtype=bool)[0]
    union = build_union_verlet_list(
        coords, cutoff=_FULL_CUTOFF, skin=skin, atom_is_real=atom_is_real
    )
    uvi = np.asarray(union.pairs_i)
    uvj = np.asarray(union.pairs_j)

    # lk_ball scores every ordered pair, so its list holds both directions.
    # The bond separation of a pair is the same in both.
    ei = np.concatenate([uvi, uvj])
    ej = np.concatenate([uvj, uvi])
    # ljlk / elec: the union half-edges (i<j) with each term's own count-pair
    # separation at those pairs. Params [1,N] broadcast over the pose axis.
    sep = _bonded_pair_separations(pairs, uvi, uvj, N)
    lk_bpl, lj_bpl, el_bpl = np.tile(sep[:, 0], 2), sep[:, 1], sep[:, 2]
    ls = attrs.evolve(
        ld,
        edge_i=union.pairs_i,
        edge_j=union.pairs_j,
        edge_bpl=jax.device_put(lj_bpl),
    )
    es = attrs.evolve(
        ed,
        edge_i=union.pairs_i,
        edge_j=union.pairs_j,
        edge_bpl=jax.device_put(el_bpl),
    )

    # lk_ball: params tiled to [P,N] (_eval_full vmaps per pose in_axes=0; the
    # shared topology's params are the same for all P conformations).
    upd = {f: _bcast_P(getattr(kd, f), P) for f in _LKBALL_ATOM}
    # _eval_full maps these four over the pose axis and its edge branch reads
    # none of them, so one element per pose is enough.
    dummy = as_jnp(np.zeros((P, 1, 1), dtype=np.int32))
    upd.update(
        bonded_path_length=dummy,
        neighbor_idx=dummy,
        neighbor_mask=as_jnp(np.zeros((P, 1, 1), dtype=bool)),
        bpl_neighbor=dummy,
        edge_i=jax.device_put(ei),
        edge_j=jax.device_put(ej),
        edge_bpl=jax.device_put(lk_bpl),
    )
    ks = attrs.evolve(kd, **upd)

    hs = hbond_verlet_state(hd, coords, skin=skin)
    palette = pose_stack.packed_block_types
    return S2Bundle(lt, ls, et, es, kt, ks, hs, union, P, N, dense, coords, palette)


def _hbond_multipose_energy(state: HBondVerletState, coords_PN3):
    """hbond over shared donor x acceptor edges for ``[P,N,3]`` coords -> ``[P]``.

    Flattens ``[P,E]`` to ``[P*E]`` so ``hbond_pair_V`` sees the rank-1 layout
    of the dense term, then reshapes and sums per pose. The hard
    ``ah_dist < max_ah_dist`` mask is that of the dense term.
    """
    c = jnp.asarray(coords_PN3)
    P = c.shape[0]
    E = int(state.edge_H.shape[0])

    def gather(idx):
        return c[:, idx, :]  # [P, E, 3]

    D, H, A = gather(state.edge_D), gather(state.edge_H), gather(state.edge_A)
    B, B0 = gather(state.edge_B), gather(state.edge_B0)

    flat3 = lambda x: x.reshape(P * E, 3)
    tile1 = lambda x: jnp.broadcast_to(x[None], (P, E)).reshape(P * E)
    tile2 = lambda x: jnp.broadcast_to(x[None], (P, E) + x.shape[1:]).reshape(
        (P * E,) + x.shape[1:]
    )

    Ev = hbond_pair_V(
        flat3(D),
        flat3(H),
        flat3(A),
        flat3(B),
        flat3(B0),
        tile1(state.edge_hyb),
        tile1(state.edge_weight),
        tile2(state.edge_ahdist),
        tile2(state.edge_ahd),
        tile2(state.edge_bah),
        state.gp,
    ).reshape(P, E)
    ah = distance(A, H)  # [P, E]
    mask = (ah < state.gp.max_ah_dist) & (state.edge_cp_sep[None] >= 5)
    Ev = jnp.where(mask, Ev, jnp.zeros_like(Ev))
    return {ScoreType.hbond: Ev.sum(axis=-1)}


def s2_energies(bundle: S2Bundle, coords_PN3) -> dict:
    """All 9 nonbonded channels for ``coords_PN3`` ``[P,N,3]``, each as ``[P]``.

    Reuses the single-pose edge paths with the union edges. Differentiable in
    ``coords_PN3``.
    """
    c = jnp.asarray(coords_PN3)
    out: dict = {}
    out.update(bundle.lt._call_edge_list(c, bundle.ls))  # ljlk 3ch [P]
    out.update(bundle.et._call_edge_list(c, bundle.es))  # elec [P]
    out.update(bundle.kt._eval_full(c, bundle.ks))  # lk_ball 4ch [P]
    out.update(_hbond_multipose_energy(bundle.hs, c))  # hbond [P]
    return out
