"""Nucleic-acid torsion energy term, a JAX port of ``tmol.score.na_torsion``.

Each backbone, sugar and glycosidic torsion of a nucleotide sits in a
harmonic well around a mean angle. The mean depends on a discrete state: the
g+/t/g- bin of alpha and gamma, the BI/BII state of epsilon and zeta, the
sugar pucker, and anti or syn chi. The states are assigned softly, so the
energy is continuous in the coordinates. ``na_torsion`` is the weighted sum
of the harmonic parts and ``na_torsion_well`` charges each state its
``-ln P``.

Only nucleotides enter the computation: :meth:`setup_for_pose_stack` lists
them across the poses of the stack and resolves their torsion atoms once.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.numeric.dihedrals import coord_dihedrals
from jtmol.pose.util import _resolve_uaid
from jtmol.score.backbone_torsion.omega import _wrap_offset_deg
from jtmol.score.energy_term import EnergyTerm
from jtmol.score.score_types import ScoreType
from jtmol.types import as_jnp

# Torsions the term reads, by their name in the chemical database. The order
# fixes the layout of every per-torsion array.
BACKBONE_TORSIONS = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta")
SUGAR_TORSIONS = ("delta", "nu4", "nu0", "nu1")
TORSION_NAMES = BACKBONE_TORSIONS + ("nu4", "nu0", "nu1", "chi1")
ALPHA, BETA, GAMMA, DELTA, EPSILON, ZETA = range(6)
CHI = TORSION_NAMES.index("chi1")
SUGAR_SLOTS = tuple(TORSION_NAMES.index(name) for name in SUGAR_TORSIONS)

# One index space for both polymers: DNA bases 0-4, RNA bases 5-9, so the
# polymer of a base is ``base // 5``. Base "x" is a nucleotide whose base is
# none of the four and takes their average.
POLYMERS = ("dna", "rna")
BASES = {"dna": ("a", "c", "g", "t", "x"), "rna": ("a", "c", "g", "u", "x")}
N_BASE_PER_POLYMER = 5
BASE_FOR_NAME3 = {
    "DA": 0, "DC": 1, "DG": 2, "DT": 3, "DX": 4,
    "A": 5, "C": 6, "G": 7, "U": 8, "RX": 9,
}  # fmt: skip
# the reference a nucleotide falls back to when its base cannot be identified
UNKNOWN_BASE_REFERENCE = {"dna": "DX", "rna": "RX"}
N_PUCKER = 10
# pucker states on the C3'-endo side; the rest are south
NORTH_PUCKERS = (0, 1, 2, 3, 4)
# chi inside the syn window is scored against this fixed mean
SYN_MEAN = 50.0

# Stand-in coordinates for a torsion whose atoms do not all exist (alpha at a
# 5' end, epsilon and zeta at a 3' end). Its energy is masked; four atoms in
# general position keep the masked branch's derivative finite.
_PLACEHOLDER_TORSION = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 1.0, 1.0]]
)


def _circular_mean(degrees: np.ndarray) -> np.ndarray:
    """Mean over the leading axis of angles in degrees, in [0, 360)."""
    radians = np.radians(degrees)
    mean = np.arctan2(np.sin(radians).mean(0), np.cos(radians).mean(0))
    return np.degrees(mean) % 360.0


def na_torsion_params(database: Any) -> dict[str, np.ndarray]:
    """Tables of ``na_torsion.yaml`` as float32 arrays, as upstream lays them out."""
    f32 = np.float32
    backbone_means = np.zeros((2, 6, 3), f32)
    sugar_means = np.zeros((2, N_PUCKER, 4), f32)
    chi_means = np.zeros((2 * N_BASE_PER_POLYMER, N_PUCKER), f32)
    well_chi_syn = np.zeros((2, N_PUCKER, 2 * N_BASE_PER_POLYMER), f32)
    for pi, poly in enumerate(POLYMERS):
        for i, name in enumerate(BACKBONE_TORSIONS):
            # delta has no backbone entry: the sugar part scores it
            vals = database.backbone_means[poly].get(name, ())
            backbone_means[pi, i, : len(vals)] = vals
        for j, name in enumerate(SUGAR_TORSIONS):
            sugar_means[pi, :, j] = database.sugar_means[poly][name]["all"]
        chi = database.sugar_means[poly]["chi"]
        syn = database.well_energies[poly].chi_syn_given_pucker
        named = [b for b in BASES[poly] if b != "x"]
        for b, base in enumerate(BASES[poly]):
            ind = pi * N_BASE_PER_POLYMER + b
            if base == "x":
                # angles average on the circle, energies directly
                chi_means[ind] = _circular_mean(np.array([chi[n] for n in named], f32))
                for si, state in enumerate(("anti", "syn")):
                    well_chi_syn[si, :, ind] = np.array([syn[state][n] for n in named], f32).mean(0)
                continue
            chi_means[ind] = chi[base]
            for si, state in enumerate(("anti", "syn")):
                well_chi_syn[si, :, ind] = syn[state][base]

    def well(field):
        return np.array([getattr(database.well_energies[p], field) for p in POLYMERS], f32)

    def scalar(field):
        return np.array([getattr(database.global_parameters[p], field) for p in POLYMERS], f32)

    is_north = np.zeros(N_PUCKER, f32)
    is_north[list(NORTH_PUCKERS)] = 1.0
    # the soft-assignment shapes are shared by the polymers
    shared = database.global_parameters[POLYMERS[0]]
    return {
        "backbone_means": backbone_means,
        "backbone_sdev": scalar("sdev_backbone"),
        "sugar_means": sugar_means,
        "chi_means": chi_means,
        "well_pucker": well("pucker"),
        "well_alpha_gamma": well("alpha_gamma"),
        "well_bibii_pucker": well("bibii_given_pucker"),
        "well_alphanext_bibii": well("alphanext_given_bibii"),
        "well_chi_syn": well_chi_syn,
        "is_north": is_north,
        "sdev_sugar": scalar("sdev_sugar"),
        "sdev_chi": scalar("sdev_chi"),
        "weight_bb": scalar("weight_bb"),
        "weight_chi": scalar("weight_chi"),
        "weight_sugar": scalar("weight_sugar"),
        "pucker_temperature": np.float32(shared.pucker_temperature),
        "bin_blend_sdev": np.float32(shared.bin_blend_sdev),
    }


def sugar_ring_atoms(block_type: Any, element_for_atom_type: dict) -> list | None:
    """The five sugar ring atoms in cyclic order with the ring oxygen last.

    Read from the nu0 and nu1 torsions, which span four consecutive ring
    atoms each, one apart. None if the block type has no such ring.
    """
    nu0 = block_type.torsion_to_uaids.get("nu0")
    nu1 = block_type.torsion_to_uaids.get("nu1")
    if nu0 is None or nu1 is None:
        return None
    cycle = [uaid[0] for uaid in nu0] + [nu1[-1][0]]
    if len(set(cycle)) != 5 or any(a < 0 for a in cycle):
        return None
    hetero = [
        i
        for i, a in enumerate(cycle)
        if element_for_atom_type[block_type.atoms[a].atom_type] != "C"
    ]
    if len(hetero) != 1:
        return None
    k = hetero[0]
    return cycle[k + 1 :] + cycle[: k + 1]


def block_type_params(block_type: Any, element_for_atom_type: dict) -> dict:
    """Base index, torsion uaids ``[10, 4, 3]``, ring atoms and down connection.

    ``base`` is -1 for a block type the term does not score, which includes a
    nucleotide whose sugar ring cannot be found.
    """
    base = BASE_FOR_NAME3.get(block_type.na_base_reference or block_type.name3, -1)
    uaids = np.full((len(TORSION_NAMES), 4, 3), -1, dtype=np.int64)
    ring = None
    if base >= 0:
        for i, name in enumerate(TORSION_NAMES):
            tor = block_type.torsion_to_uaids.get(name)
            if tor is not None:
                uaids[i] = np.asarray(tor)
        ring = sugar_ring_atoms(block_type, element_for_atom_type)
        if ring is None:
            base = -1
    return {
        "base": base,
        "uaids": uaids,
        "ring": ring,
        "down": block_type.connection_to_cidx.get("down", -1),
    }


def scored_torsion_bonds(block_type: Any, element_for_atom_type: dict) -> frozenset:
    """Central bonds, as index pairs, of the torsions this term scores.

    Empty for anything the term does not handle. Another term that would
    otherwise constrain the same rotation reads this to stay off it.
    """
    params = block_type_params(block_type, element_for_atom_type)
    if params["base"] < 0:
        return frozenset()
    return frozenset(
        frozenset((int(torsion[1][0]), int(torsion[2][0])))
        for torsion in params["uaids"]
        # a uaid names an atom of this block only when its atom index is set
        if torsion[1][0] >= 0 and torsion[2][0] >= 0
    )


def _unit(v):
    return v / jnp.maximum(jnp.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# the five cyclic rotations of the ring, and the permutation that takes
# (endo of rotation 0-4, exo of rotation 0-4) onto Rosetta's pucker slots.
# int32: JAX cannot index with a 64-bit constant with x64 on after a trace with
# x64 off has.
_RING_ROTATIONS = np.array([[(r + k) % 5 for k in range(5)] for r in range(5)], np.int32)
_PUCKER_UNSHUFFLE = np.array(
    [((9, 0, 6, 2, 8) + (4, 5, 1, 7, 3)).index(j) for j in range(10)], np.int32
)


def pucker_weights(ring, temperature):
    """Soft distribution over the 10 sugar pucker states.

    ``ring``: ``[..., 5, 3]`` ring atoms in cyclic order, ring oxygen last.
    For each rotation of the ring, ``dot`` measures how far the fourth atom is
    from the plane of the first three and ``exxo`` which face the fifth sits
    on. A softmax over ``-dot`` picks the apex and a sigmoid on ``exxo``
    splits endo from exo.
    """
    a = ring[..., _RING_ROTATIONS, :]  # [..., rotation, atom, xyz]
    n12 = _unit(jnp.cross(a[..., 1, :] - a[..., 0, :], a[..., 2, :] - a[..., 1, :]))
    dot = jnp.abs(jnp.sum(n12 * _unit(a[..., 3, :] - a[..., 2, :]), axis=-1))
    exxo = jnp.sum(n12 * _unit(a[..., 4, :] - 0.5 * (a[..., 3, :] + a[..., 0, :])), axis=-1)
    w_rot = jax.nn.softmax(-dot / temperature, axis=-1)
    p_endo = jax.nn.sigmoid(-2.0 * exxo / temperature)
    endo_exo = jnp.concatenate([w_rot * p_endo, w_rot * (1.0 - p_endo)], axis=-1)
    return endo_exo[..., _PUCKER_UNSHUFFLE]


def _blended_devsq(angle, means, weights):
    """Weighted mixture of harmonic wells: one minimum per bin."""
    dev = _wrap_offset_deg(angle[..., None] - means)
    return jnp.sum(weights * dev * dev, axis=-1)


def _triple_bin_weights(angle, means, sdev):
    """Soft g+/t/g- assignment of alpha or gamma."""
    dev = _wrap_offset_deg(angle[..., None] - means)
    return jax.nn.softmax(-dev * dev / (2.0 * sdev * sdev), axis=-1)


def _bi_bii_weight(epsilon, zeta):
    """Weight on BI, from sin(epsilon - zeta)."""
    return jax.nn.sigmoid(-40.0 * jnp.sin(jnp.radians(_wrap_offset_deg(epsilon - zeta))))


def _syn_weight(chi, width=5.0):
    """Soft indicator of chi in the syn window (20, 100)."""
    chi = chi % 360.0
    return jax.nn.sigmoid((chi - 20.0) / width) * jax.nn.sigmoid((100.0 - chi) / width)


def subterm_energies(xyz, tor_ok, ring_xyz, base, prev, params):
    """(backbone, chi, sugar, well) energies of ``N`` nucleotides.

    ``xyz``: ``[N, 10, 4, 3]`` torsion atoms; ``tor_ok``: ``bool[N, 10]``;
    ``ring_xyz``: ``[N, 5, 3]``; ``base``: ``int[N]``; ``prev``: ``int[N]``,
    the index in ``N`` of the nucleotide bonded to the 5' side, -1 if none;
    ``params``: :func:`na_torsion_params`.
    """
    dtype = xyz.dtype
    p = {k: jnp.asarray(v, dtype=dtype) for k, v in params.items()}
    poly = base // N_BASE_PER_POLYMER
    tors = jnp.degrees(
        coord_dihedrals(xyz[..., 0, :], xyz[..., 1, :], xyz[..., 2, :], xyz[..., 3, :])
    )
    tors = jnp.where(tor_ok, tors, 0.0) % 360.0
    pucker = pucker_weights(ring_xyz, p["pucker_temperature"])

    # --- backbone ---------------------------------------------------------
    means = p["backbone_means"][poly]
    sdev_bb = p["backbone_sdev"][poly]
    e_bb = jnp.zeros(tors.shape[:-1], dtype=dtype)

    bin_w = {}
    for tor in (ALPHA, GAMMA):
        ang = tors[..., tor]
        w = _triple_bin_weights(ang, means[:, tor, :3], p["bin_blend_sdev"])
        bin_w[tor] = w
        e_bb += jnp.where(
            tor_ok[..., tor],
            _blended_devsq(ang, means[:, tor, :3], w) / sdev_bb[:, tor] ** 2,
            0.0,
        )

    w_bi = _bi_bii_weight(tors[..., EPSILON], tors[..., ZETA])
    w_bibii = jnp.stack([w_bi, 1.0 - w_bi], axis=-1)
    both = tor_ok[..., EPSILON] & tor_ok[..., ZETA]
    for tor in (EPSILON, ZETA):
        e_bb += jnp.where(
            both,
            _blended_devsq(tors[..., tor], means[:, tor, :2], w_bibii) / sdev_bb[:, tor] ** 2,
            0.0,
        )

    # beta is binned on the BI/BII state of the nucleotide before it, and on
    # BI where there is none
    prev_ok = (prev >= 0) & both[prev]
    w_beta = jnp.where(prev_ok, w_bi[prev], 1.0)
    w_bprev = jnp.stack([w_beta, 1.0 - w_beta], axis=-1)
    e_bb += jnp.where(
        tor_ok[..., BETA],
        _blended_devsq(tors[..., BETA], means[:, BETA, :2], w_bprev) / sdev_bb[:, BETA] ** 2,
        0.0,
    )

    # --- chi --------------------------------------------------------------
    chi = tors[..., CHI]
    w_syn = _syn_weight(chi)[..., None]
    dev_pucker = _wrap_offset_deg(chi[..., None] - p["chi_means"][base])
    dev_syn = _wrap_offset_deg(chi - SYN_MEAN)[..., None]
    e_chi = (
        jnp.sum(pucker * ((1.0 - w_syn) * dev_pucker**2 + w_syn * dev_syn**2), axis=-1)
        / p["sdev_chi"][poly] ** 2
    )
    e_chi = jnp.where(tor_ok[..., CHI], e_chi, 0.0)

    # --- sugar ------------------------------------------------------------
    e_sugar = jnp.zeros_like(e_bb)
    for slot, tor in enumerate(SUGAR_SLOTS):
        dev = _wrap_offset_deg(tors[..., tor][..., None] - p["sugar_means"][poly][:, :, slot])
        e_sugar += jnp.where(tor_ok[..., tor], jnp.sum(pucker * dev**2, axis=-1), 0.0)
    e_sugar = e_sugar / p["sdev_sugar"][poly] ** 2

    # --- wells: -ln P of each state assignment ----------------------------
    e_well = jnp.sum(pucker * p["well_pucker"][poly], axis=-1)

    w_a, w_g = bin_w[ALPHA], bin_w[GAMMA]
    e_well += jnp.where(
        tor_ok[..., ALPHA] & tor_ok[..., GAMMA],
        jnp.einsum("ni,nij,nj->n", w_a, p["well_alpha_gamma"][poly], w_g),
        0.0,
    )

    w_north = jnp.sum(pucker * p["is_north"], axis=-1)
    w_ns = jnp.stack([w_north, 1.0 - w_north], axis=-1)
    e_well += jnp.where(
        both,
        jnp.einsum("nb,nbs,ns->n", w_bibii, p["well_bibii_pucker"][poly], w_ns),
        0.0,
    )

    e_well += jnp.where(
        prev_ok & tor_ok[..., ALPHA],
        jnp.einsum("ni,nib,nb->n", w_a, p["well_alphanext_bibii"][poly], w_bprev),
        0.0,
    )

    syn_table = jnp.transpose(p["well_chi_syn"][..., base], (2, 0, 1))
    w_anti_syn = jnp.concatenate([1.0 - w_syn, w_syn], axis=-1)
    e_well += jnp.where(
        tor_ok[..., CHI],
        jnp.einsum("ns,nsp,np->n", w_anti_syn, syn_table, pucker),
        0.0,
    )

    return e_bb, e_chi, e_sugar, e_well


class NaTorsionEnergyTerm(EnergyTerm):
    """Backbone, sugar-pucker and glycosidic torsions of DNA and RNA."""

    def __init__(self, param_db: Any):
        super().__init__(param_db)
        self.params = na_torsion_params(param_db.scoring.na_torsion)
        self._element_for_atom_type = {at.name: at.element for at in param_db.chemical.atom_types}

    def score_types_provided(self) -> list[ScoreType]:
        return [ScoreType.na_torsion, ScoreType.na_torsion_well]

    def setup_for_pose_stack(self, pose_stack: Any, pbt: Any = None) -> Any:
        pbt = pbt or pose_stack.packed_block_types
        bti = np.asarray(pose_stack.block_type_ind)
        offsets = np.asarray(pose_stack.block_coord_offset)
        irc = np.asarray(pose_stack.inter_residue_connections)
        by_type = [
            block_type_params(bt, self._element_for_atom_type) for bt in pbt.active_block_types
        ]

        # the nucleotides of every pose, in one list
        where = [
            (pose, block)
            for pose, block in zip(*np.nonzero(bti >= 0))
            if by_type[bti[pose, block]]["base"] >= 0
        ]
        index = {pb: i for i, pb in enumerate(where)}
        n = len(where)
        pose_ind = np.zeros(n, dtype=np.int32)
        base = np.zeros(n, dtype=np.int32)
        prev = np.full(n, -1, dtype=np.int32)
        torsion_atoms = np.full((n, len(TORSION_NAMES), 4), -1, dtype=np.int32)
        ring_atoms = np.zeros((n, 5), dtype=np.int32)
        for i, (pose, block) in enumerate(where):
            params = by_type[bti[pose, block]]
            pose_ind[i] = pose
            base[i] = params["base"]
            ring_atoms[i] = offsets[pose, block] + np.asarray(params["ring"])
            for t, uaids in enumerate(params["uaids"]):
                torsion_atoms[i, t] = [
                    _resolve_uaid(pose_stack, bti, offsets, irc, pose, block, uaid)
                    for uaid in uaids
                ]
            if params["down"] >= 0:
                prev[i] = index.get((pose, int(irc[pose, block, params["down"], 0])), -1)
        return {
            "pose_ind": as_jnp(pose_ind),
            "base": as_jnp(base),
            "prev": as_jnp(prev),
            "torsion_atoms": as_jnp(torsion_atoms),
            "ring_atoms": as_jnp(ring_atoms),
        }

    def per_nucleotide(self, coords: jax.Array, term_state: Any) -> tuple[jax.Array, jax.Array]:
        """``(na_torsion, na_torsion_well)`` of each nucleotide of the stack."""
        pose_ind = term_state["pose_ind"]
        base = term_state["base"]
        torsion_atoms = term_state["torsion_atoms"]
        tor_ok = jnp.all(torsion_atoms >= 0, axis=-1)
        xyz = jnp.where(
            tor_ok[..., None, None],
            coords[pose_ind[:, None, None], torsion_atoms],
            jnp.asarray(_PLACEHOLDER_TORSION, dtype=coords.dtype),
        )
        ring_xyz = coords[pose_ind[:, None], term_state["ring_atoms"]]
        e_bb, e_chi, e_sugar, e_well = subterm_energies(
            xyz, tor_ok, ring_xyz, base, term_state["prev"], self.params
        )
        poly = base // N_BASE_PER_POLYMER
        p = {
            k: jnp.asarray(self.params[k], dtype=coords.dtype)[poly]
            for k in ("weight_bb", "weight_chi", "weight_sugar")
        }
        harmonic = p["weight_bb"] * e_bb + p["weight_chi"] * e_chi + p["weight_sugar"] * e_sugar
        return harmonic, e_well

    def __call__(
        self,
        pose_stack: Any,
        term_state: Any,
        coords_override: jax.Array | None = None,
    ) -> dict[ScoreType, jax.Array]:
        coords = coords_override if coords_override is not None else pose_stack.coords
        n_poses = coords.shape[0]
        pose_ind = term_state["pose_ind"]
        if pose_ind.shape[0] == 0:
            zero = jnp.zeros((n_poses,), dtype=jnp.float32)
            return {ScoreType.na_torsion: zero, ScoreType.na_torsion_well: zero}
        harmonic, e_well = self.per_nucleotide(coords, term_state)

        def per_pose(energy):
            total = jnp.zeros((n_poses,), dtype=energy.dtype).at[pose_ind].add(energy)
            return total.astype(jnp.float32)

        return {
            ScoreType.na_torsion: per_pose(harmonic),
            ScoreType.na_torsion_well: per_pose(e_well),
        }


__all__ = ["NaTorsionEnergyTerm"]
