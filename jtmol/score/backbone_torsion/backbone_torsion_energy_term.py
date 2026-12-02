"""BackboneTorsionEnergyTerm - Rama + bb-dependent omega in pure JAX.

This is the JAX port of
``tmol/score/backbone_torsion/bb_torsion_energy_term.py``. The
evaluation matches the three torsions defined by Rosetta:

* ``phi_i``   = dihedral(C_{i-1}, N_i,     CA_i,    C_i)
* ``psi_i``   = dihedral(N_i,     CA_i,    C_i,     N_{i+1})
* ``omega_i`` = dihedral(CA_i,    C_i,     N_{i+1}, CA_{i+1})

For each residue the term interpolates the 2-D ``(phi, psi)``
Ramachandran energy grid (``ScoreType.rama``) with a periodic cubic
B-spline and evaluates the bb-dependent harmonic omega penalty
(``ScoreType.omega``). Residues lacking a
previous (``down`` connection) or next (``up`` connection) neighbour
are masked out - their contributions are simply 0.

The term lives inside the standard :class:`jtmol.score.EnergyTerm`
contract:

* :meth:`setup_for_pose_stack` runs once per PoseStack and returns a
  pytree of per-residue "backbone-atom pointers" plus the packed
  parameter tables.
* :meth:`__call__` runs inside jit/grad and is fully vectorised with
  :func:`jax.vmap` over residues and poses.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.score.backbone_torsion.omega import (
    OmegaBBDepDatabaseAccess,
    OmegaParams,
    omega_score,
)
from jtmol.score.backbone_torsion.rama import (
    RamaDatabaseAccess,
    rama_score,
)
from jtmol.score.common.geom import dihedral_angle
from jtmol.score.energy_term import EnergyTerm
from jtmol.score.score_types import ScoreType
from jtmol.types import as_jnp, pytree_dataclass


# --------------------------------------------------------------------------- #
# Per-pose setup container                                                    #
# --------------------------------------------------------------------------- #


@pytree_dataclass
class BackboneTorsionTermState:
    """Per-pose precomputed state for :class:`BackboneTorsionEnergyTerm`.

    Fields
    ------
    phi_atom_idx
        ``int32[n_poses, max_n_blocks, 4]`` - global (pose-local) atom
        indices of the four atoms defining phi for residue i. ``-1``
        entries mean phi is undefined (terminal).
    psi_atom_idx
        Same shape/semantics for psi.
    omega_atom_idx
        Same shape/semantics for omega.
    aa_rama_idx
        ``int32[n_poses, max_n_blocks]`` - per-residue index into the
        leading (AA) axis of the rama table. ``-1`` disables rama.
    aa_omega_idx
        ``int32[n_poses, max_n_blocks]`` - same for the omega tables.
    rama_table
        ``float[n_aa, n_phi, n_psi]`` packed energy grid.
    rama_bbstart, rama_bbstep
        ``float[2]`` axis start and step for the rama table.
    omega_params
        :class:`OmegaParams` bundle: ``k_table``, ``omega0_table``,
        ``bbstart``, ``bbstep``.
    """

    phi_atom_idx: jax.Array
    psi_atom_idx: jax.Array
    omega_atom_idx: jax.Array
    aa_rama_idx: jax.Array
    aa_omega_idx: jax.Array
    # float[n_poses, max_n_blocks]: -1 for a residue that is the mirror image
    # of its rama_reference (a D-amino acid), else 1.
    mirror: jax.Array
    rama_table: jax.Array
    rama_bbstart: jax.Array
    rama_bbstep: jax.Array
    omega_params: OmegaParams


# --------------------------------------------------------------------------- #
# Helpers - CPU-side setup                                                    #
# --------------------------------------------------------------------------- #


def _connection_index(block_type: Any, conn_name: str) -> int:
    """Return the index of ``conn_name`` within the block type's
    connection list (or ``-1``)."""
    for i, conn in enumerate(block_type.connections):
        if conn.name == conn_name:
            return i
    return -1


def _resolve_torsion_atoms(pose_stack: Any, pbt: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the global ``(phi, psi, omega)`` atom-index tensors.

    Each residue type names the atoms of its ``phi``, ``psi`` and ``omega``
    torsions, as tmol 1.0 reads them: an atom of the block itself, or an atom
    a number of bonds inside the residue bonded at one of its connections. A
    backbone therefore needs no particular atom names. ``-1`` marks a torsion
    that is undefined for a residue.
    """
    block_type_ind = np.asarray(pose_stack.block_type_ind, dtype=np.int32)
    offsets = np.asarray(pose_stack.block_coord_offset, dtype=np.int32)
    inter_conn = np.asarray(pose_stack.inter_residue_connections, dtype=np.int32)
    n_poses, max_n_blocks = block_type_ind.shape
    active = pbt.active_block_types
    out = {
        name: np.full((n_poses, max_n_blocks, 4), -1, dtype=np.int32)
        for name in ("phi", "psi", "omega")
    }
    for pose in range(n_poses):
        for block in range(max_n_blocks):
            bt_ind = int(block_type_ind[pose, block])
            if bt_ind < 0:
                continue
            torsions = active[bt_ind].torsion_to_uaids
            for name, table in out.items():
                uaids = torsions.get(name)
                if uaids is None:
                    continue
                atoms = []
                for atom, conn, bond_sep in uaids:
                    if atom >= 0:
                        atoms.append(int(offsets[pose, block]) + int(atom))
                        continue
                    other, other_conn = inter_conn[pose, block, conn]
                    other_bt = int(block_type_ind[pose, other]) if other >= 0 else -1
                    if other_bt < 0:
                        break
                    inward = active[other_bt].atom_downstream_of_conn[other_conn]
                    if bond_sep >= len(inward) or inward[bond_sep] < 0:
                        break
                    atoms.append(int(offsets[pose, other]) + int(inward[bond_sep]))
                if len(atoms) == 4:
                    table[pose, block] = atoms
    return out["phi"], out["psi"], out["omega"]


def _gather_coords(coords_pose: jax.Array, atom_idx: jax.Array) -> jax.Array:
    """Gather 4 atom coordinates while tolerating ``-1`` sentinels.

    Returns ``float32[4, 3]``. ``-1`` entries are clamped to index 0
    on gather; the caller zeros their contribution via a mask.
    """
    safe = jnp.where(atom_idx >= 0, atom_idx, 0)
    return coords_pose[safe]


def _torsion_energies(
    phi: jax.Array,
    psi: jax.Array,
    omega: jax.Array,
    bb_ok: jax.Array,
    omega_ok: jax.Array,
    aa_rama: jax.Array,
    aa_omega: jax.Array,
    mirror: jax.Array,
    rama_table: jax.Array,
    rama_bbstart: jax.Array,
    rama_bbstep: jax.Array,
    omega_params: OmegaParams,
) -> Tuple[jax.Array, jax.Array]:
    """``(rama, omega)`` energies of one residue from its three torsions.

    ``bb_ok`` says that phi and psi are both defined and ``omega_ok`` that
    omega is."""
    # A D-amino acid reads its L form's tables at the mirror image of its
    # torsions.
    phi, psi, omega = mirror * phi, mirror * psi, mirror * omega

    # Also require ``aa_rama`` / ``aa_omega`` >= 0 before considering
    # rama/omega valid - matches upstream's ``rama_table_ind >= 0`` and
    # ``omega_table_ind >= 0`` branch guards.
    rama_e = rama_score(
        phi,
        psi,
        aa_rama,
        rama_table,
        rama_bbstart,
        rama_bbstep,
    )
    rama_e = jnp.where(bb_ok, rama_e, jnp.zeros_like(rama_e))

    # With a table: the backbone-dependent form when phi and psi are both
    # defined, else a harmonic about the nearest planar omega. Without a
    # table omega is not scored.
    omega_e_bbdep = omega_score(phi, psi, omega, aa_omega, omega_params)

    half_pi = 0.5 * jnp.pi
    omega_offset = omega
    omega_offset = jnp.where(omega_offset > half_pi, omega_offset - jnp.pi, omega_offset)
    omega_offset = jnp.where(omega_offset < -half_pi, omega_offset + jnp.pi, omega_offset)
    omega_e_simple = 32.8 * omega_offset * omega_offset

    omega_e = jnp.where(bb_ok, omega_e_bbdep, omega_e_simple)
    omega_e = jnp.where(jnp.logical_and(omega_ok, aa_omega >= 0), omega_e, jnp.zeros_like(omega_e))

    return rama_e, omega_e


def _residue_energies(
    coords_pose: jax.Array,
    phi_idx: jax.Array,  # int32[4]
    psi_idx: jax.Array,  # int32[4]
    omega_idx: jax.Array,  # int32[4]
    aa_rama: jax.Array,  # scalar
    aa_omega: jax.Array,  # scalar
    mirror: jax.Array,  # scalar
    rama_table: jax.Array,
    rama_bbstart: jax.Array,
    rama_bbstep: jax.Array,
    omega_params: OmegaParams,
) -> Tuple[jax.Array, jax.Array]:
    """Compute ``(rama, omega)`` energies for a single residue."""

    phi_ok = jnp.all(phi_idx >= 0)
    psi_ok = jnp.all(psi_idx >= 0)
    omega_ok = jnp.all(omega_idx >= 0)
    bb_ok = jnp.logical_and(phi_ok, psi_ok)

    phi_atoms = _gather_coords(coords_pose, phi_idx)
    psi_atoms = _gather_coords(coords_pose, psi_idx)
    omega_atoms = _gather_coords(coords_pose, omega_idx)

    phi = dihedral_angle(phi_atoms[0], phi_atoms[1], phi_atoms[2], phi_atoms[3])
    psi = dihedral_angle(psi_atoms[0], psi_atoms[1], psi_atoms[2], psi_atoms[3])
    omega = dihedral_angle(omega_atoms[0], omega_atoms[1], omega_atoms[2], omega_atoms[3])
    return _torsion_energies(
        phi, psi, omega, bb_ok, omega_ok, aa_rama, aa_omega, mirror,
        rama_table, rama_bbstart, rama_bbstep, omega_params,
    )  # fmt: skip


# --------------------------------------------------------------------------- #
# EnergyTerm                                                                  #
# --------------------------------------------------------------------------- #


# Packed coefficient tables per database, keyed by ``id``. Building them runs
# the spline prefilter, so every term built on one database shares them. Each
# entry holds the database too, which keeps its id from being reused.
_DB_ACCESS: dict = {}


def _db_access(access_cls, database):
    entry = _DB_ACCESS.get(id(database))
    if entry is None:
        entry = _DB_ACCESS[id(database)] = (database, access_cls(database))
    return entry[1]


class BackboneTorsionEnergyTerm(EnergyTerm):
    """JAX energy term computing :data:`ScoreType.rama` and
    :data:`ScoreType.omega`.

    Parameters
    ----------
    param_db
        :class:`jtmol.database.ParameterDatabase` (or any object
        exposing ``scoring.rama`` and ``scoring.omega_bbdep``).
    """

    def __init__(self, param_db: Any):
        super().__init__(param_db=param_db)

        self.rama_access = _db_access(RamaDatabaseAccess, param_db.scoring.rama)
        self.omega_access = _db_access(OmegaBBDepDatabaseAccess, param_db.scoring.omega_bbdep)

    # ------------------------------------------------------------------ #
    # Metadata                                                           #
    # ------------------------------------------------------------------ #

    def score_types_provided(self) -> list[ScoreType]:
        return [ScoreType.rama, ScoreType.omega]

    # ------------------------------------------------------------------ #
    # Helpers                                                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _resolve_idx_with_prepro(
        pose_stack: Any,
        block_type_ind_np: np.ndarray,
        per_block_aa_table2: np.ndarray,
        per_block_up_cind: np.ndarray,
        per_block_is_pro: np.ndarray,
    ) -> np.ndarray:
        """Vectorised resolve of per-residue table indices honouring the
        prepro vs non-prepro split (used for both rama and omega).

        For each residue the upper-neighbour block is looked up (via the
        pose's ``inter_residue_connections``), and its
        ``is_pro`` flag picks column 0 or 1 of the 2-col per-block
        table mapping. Residues with no resolvable upper neighbour
        (terminal, gaps) fall back to the non-prepro column.
        """

        n_poses, max_n_blocks = block_type_ind_np.shape
        inter_conn = np.asarray(pose_stack.inter_residue_connections, dtype=np.int32)

        real = block_type_ind_np >= 0
        safe_bti = np.where(real, block_type_ind_np, 0)
        up_cind = per_block_up_cind[safe_bti]  # [P, B]

        P_ar = np.arange(n_poses)[:, None]
        B_ar = np.arange(max_n_blocks)[None, :]
        safe_up = np.where(up_cind >= 0, up_cind, 0)
        next_entry = inter_conn[P_ar, B_ar, safe_up]
        next_b = next_entry[..., 0]
        next_valid = real & (up_cind >= 0) & (next_b >= 0)
        safe_next_b = np.where(next_valid, next_b, 0)
        next_bt = block_type_ind_np[P_ar, safe_next_b]
        next_valid = next_valid & (next_bt >= 0)
        safe_next_bt = np.where(next_valid, next_bt, 0)

        is_next_pro = np.where(next_valid, per_block_is_pro[safe_next_bt], 0).astype(np.int32)

        out = np.where(
            real,
            per_block_aa_table2[safe_bti, is_next_pro],
            -1,
        ).astype(np.int32)
        return out

    # ------------------------------------------------------------------ #
    # Setup                                                              #
    # ------------------------------------------------------------------ #

    def block_type_tables(self, pbt: Any) -> dict:
        """Per block type of ``pbt``: the index of its ``up`` connection,
        whether it reads the proline tables, whether it mirrors its
        reference, and its rows of the rama and omega tables, one for a
        residue before a proline and one for the others."""
        active = pbt.active_block_types
        kept = self.__dict__.setdefault("_block_type_tables", {})
        if id(active) in kept:
            return kept[id(active)][1]
        n_types = len(active)

        per_block_up_cind = np.full((n_types,), -1, dtype=np.int32)
        per_block_is_pro = np.zeros((n_types,), dtype=np.int32)
        per_block_mirrored = np.array(
            [bool(getattr(bt, "reference_mirrored", False)) for bt in active]
        )
        # Upstream indexes both rama and omega tables as
        # ``block_type_<name>_table[bt][upper_nbr_is_pro]``; this is the
        # same 2-column mapping (column 0: non-prepro, column 1: prepro).
        per_block_aa_rama2 = np.full((n_types, 2), -1, dtype=np.int32)
        per_block_aa_omega2 = np.full((n_types, 2), -1, dtype=np.int32)

        for i, bt in enumerate(active):
            per_block_up_cind[i] = _connection_index(bt, "up")
            # A residue reads the tables its rama_reference names; one with
            # no reference, or whose reference has no rama table, scores
            # neither rama nor omega. is_pro selects the previous residue's
            # prepro table, so it follows the reference as well.
            ref = bt.rama_reference
            per_block_is_pro[i] = 1 if ref == "PRO" else 0
            rama2 = self.rama_access.name_to_table_idx_2.get(ref, (-1, -1))
            if max(rama2) >= 0:
                per_block_aa_rama2[i] = rama2
                per_block_aa_omega2[i] = self.omega_access.name_to_table_idx_2.get(ref, (-1, -1))
        tables = {
            "up": per_block_up_cind, "is_pro": per_block_is_pro,
            "mirrored": per_block_mirrored,
            "rama2": per_block_aa_rama2, "omega2": per_block_aa_omega2,
        }  # fmt: skip
        # The entry holds the block types, so their id stays their own.
        kept[id(active)] = (active, tables)
        return tables

    def setup_for_pose_stack(self, pose_stack: Any, pbt: Any = None) -> BackboneTorsionTermState:
        if pbt is None:
            pbt = pose_stack.packed_block_types

        tables = self.block_type_tables(pbt)
        per_block_up_cind, per_block_is_pro = tables["up"], tables["is_pro"]
        per_block_aa_rama2, per_block_aa_omega2 = tables["rama2"], tables["omega2"]
        per_block_mirrored = tables["mirrored"]

        phi_idx_np, psi_idx_np, omega_idx_np = _resolve_torsion_atoms(pose_stack, pbt)

        # Per-residue AA indices are keyed off the pose's block_type_ind.
        block_type_ind_np = np.asarray(pose_stack.block_type_ind, dtype=np.int32)

        # Both rama and omega resolve the upper neighbour via the pose's
        # inter-residue connections and pick the prepro vs non-prepro
        # column of the 2-col mapping accordingly. This mirrors
        # upstream's ``block_type_<name>_table[bt][upper_nbr_is_pro]``
        # indexing pattern used in
        # ``backbone_torsion_pose_score.impl.hh``.
        aa_rama_idx_np = self._resolve_idx_with_prepro(
            pose_stack,
            block_type_ind_np,
            per_block_aa_rama2,
            per_block_up_cind,
            per_block_is_pro,
        )
        aa_omega_idx_np = self._resolve_idx_with_prepro(
            pose_stack,
            block_type_ind_np,
            per_block_aa_omega2,
            per_block_up_cind,
            per_block_is_pro,
        )

        return BackboneTorsionTermState(
            phi_atom_idx=as_jnp(phi_idx_np, dtype=jnp.int32),
            psi_atom_idx=as_jnp(psi_idx_np, dtype=jnp.int32),
            omega_atom_idx=as_jnp(omega_idx_np, dtype=jnp.int32),
            aa_rama_idx=as_jnp(aa_rama_idx_np, dtype=jnp.int32),
            aa_omega_idx=as_jnp(aa_omega_idx_np, dtype=jnp.int32),
            mirror=as_jnp(
                np.where(per_block_mirrored[np.maximum(block_type_ind_np, 0)], -1.0, 1.0),
                dtype=jnp.float32,
            ),
            rama_table=self.rama_access.rama_table,
            rama_bbstart=self.rama_access.bbstart,
            rama_bbstep=self.rama_access.bbstep,
            omega_params=self.omega_access.params,
        )

    # ------------------------------------------------------------------ #
    # Evaluation                                                         #
    # ------------------------------------------------------------------ #

    def __call__(
        self,
        pose_stack: Any,
        term_state: BackboneTorsionTermState,
        coords_override: Optional[jax.Array] = None,
    ) -> dict[ScoreType, jax.Array]:
        coords = coords_override if coords_override is not None else pose_stack.coords
        # coords: float[n_poses, max_n_atoms_per_pose, 3]

        # vmap over residues, then vmap over poses. `coords` is indexed
        # per pose, so `coords[pose_idx]` is passed inside the per-pose
        # vmap.
        per_residue = jax.vmap(
            _residue_energies,
            in_axes=(None, 0, 0, 0, 0, 0, 0, None, None, None, None),
        )

        def _per_pose(
            coords_pose,
            phi_idx,  # [max_n_blocks, 4]
            psi_idx,
            omega_idx,
            aa_rama,  # [max_n_blocks]
            aa_omega,
            mirror,
        ):
            rama_vec, omega_vec = per_residue(
                coords_pose,
                phi_idx,
                psi_idx,
                omega_idx,
                aa_rama,
                aa_omega,
                mirror,
                term_state.rama_table,
                term_state.rama_bbstart,
                term_state.rama_bbstep,
                term_state.omega_params,
            )
            return jnp.sum(rama_vec), jnp.sum(omega_vec)

        rama_per_pose, omega_per_pose = jax.vmap(
            _per_pose,
            in_axes=(0, 0, 0, 0, 0, 0, 0),
        )(
            coords,
            term_state.phi_atom_idx,
            term_state.psi_atom_idx,
            term_state.omega_atom_idx,
            term_state.aa_rama_idx,
            term_state.aa_omega_idx,
            term_state.mirror.astype(coords.dtype),
        )

        return {
            ScoreType.rama: rama_per_pose.astype(jnp.float32),
            ScoreType.omega: omega_per_pose.astype(jnp.float32),
        }


__all__ = [
    "BackboneTorsionEnergyTerm",
    "BackboneTorsionTermState",
]
