"""LK-ball energy term, JAX port.

Upstream reference: :mod:`tmol.score.lk_ball.lk_ball_energy_term`.

This module exposes :class:`LKBallEnergyTerm`, which implements the
standard :class:`jtmol.score.energy_term.EnergyTerm` interface and
returns four per-pose score channels:

    ScoreType.lk_ball_iso      -> [n_poses]
    ScoreType.lk_ball          -> [n_poses]
    ScoreType.lk_bridge        -> [n_poses]
    ScoreType.lk_bridge_uncpl  -> [n_poses]

Correspondence with upstream
----------------------------

* :func:`~jtmol.score.lk_ball.potentials.lk_fraction` and
  :func:`~jtmol.score.lk_ball.potentials.lk_bridge_fraction` -
  direct ports of the ``lk_fraction`` / ``lk_bridge_fraction``
  templates in ``tmol/score/lk_ball/potentials/lk_ball.hh``. Water
  slots are masked via ``logsumexp(..., b=mask)`` so NaN-padded slots
  contribute zero (upstream: ``if (!std::isnan(d2_delta)) ...``).
* :func:`~jtmol.score.lk_ball.potentials.f_desolv` - the LK
  gaussian from ``lk_isotropic.hh``.
* :func:`~jtmol.score.lk_ball.potentials.lk_isotropic_pair_simplified`
  - piecewise ramp with the **cubic-Hermite** close / far
  transitions from ``common/cubic_hermite_polynomial.hh``.
* :func:`~jtmol.score.lk_ball.potentials.lj_sigma` - the
  donor/acceptor/hydroxyl/polar-H sigma selector from ``common.hh``.
* :func:`~jtmol.score.lk_ball.potentials.lk_ball_pair` - the
  ``lk_ball_score::V`` combiner, returning all four channels, with
  the ``cp_separation <= 3`` hard gate on ``lk_bridge_uncpl``
  applied via the pose-level :class:`LKBallTermState.bonded_path_length`.
* **Water placement.** Upstream's ``build_don_water`` (D-H axis,
  ``lkb_water_dist``) + ``build_water_for_acc``
  (sp2 / sp3 / ring-specific torsions) are implemented verbatim in
  :func:`~jtmol.score.lk_ball.potentials.place_waters_for_polar_atom`,
  dispatching on ``(is_donor, is_acceptor, hybridization)``. Donor
  waters fill the first ``n_attached_H`` slots, acceptor waters fill
  the remainder (same layout as upstream's ``water_offset``).
* **Count-pair.** The bonded path length is built once via
  :func:`jtmol.score.common.count_pair.pairwise_bonded_path_length`,
  threading ``pose_stack.inter_block_bondsep`` so peptide-bonded
  cross-residue pairs (e.g. ``O(N) ↔ H(N+1)``) get the correct
  ``bpl=3`` weight (zeroed out).
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.score.common.count_pair import get_pose_atom_index, pairwise_bonded_path_length
from jtmol.score.common.palette import kept_on
from jtmol.score.common.neighbor_list import (
    build_cell_list,
    gather_pair_matrix,
)
from jtmol.score.energy_term import EnergyTerm
from jtmol.score.hbond.params import _pick_intra_block_acceptor_bases
from jtmol.score.ljlk.ljlk_energy_term import ljlk_parameters
from jtmol.score.lk_ball.potentials import (
    HYBRIDIZATION_NONE,
    HYBRIDIZATION_RING,
    HYBRIDIZATION_SP2,
    HYBRIDIZATION_SP3,
    LK_BALL_DEFAULTS,
    LKBallDefaults,
    lk_ball_pair,
    place_waters_for_polar_atom,
)
from jtmol.score.score_types import ScoreType
from jtmol.types import as_jnp, pytree_dataclass

_HYB_NAME_TO_INT = {
    None: HYBRIDIZATION_NONE,
    "sp2": HYBRIDIZATION_SP2,
    "sp3": HYBRIDIZATION_SP3,
    "ring": HYBRIDIZATION_RING,
}


# --------------------------------------------------------------------------- #
# Fused palette-level per-pose scatter                                        #
# --------------------------------------------------------------------------- #


def _lkball_pose_palette(
    xp,
    block_coord_offset: jax.Array,  # [P, B] int32
    block_for_atom: jax.Array,  # [P, N]
    local_for_atom: jax.Array,  # [P, N]
    atom_is_real: jax.Array,  # [P, N]
    bti_of_atom: jax.Array,  # [P, N]
    lj_radius_table: jax.Array,
    lk_dgfree_table: jax.Array,
    lk_lambda_table: jax.Array,
    lk_volume_table: jax.Array,
    is_donor_table: jax.Array,
    is_polar_donor_table: jax.Array,
    is_acc_table: jax.Array,
    is_hxl_table: jax.Array,
    is_ph_table: jax.Array,
    is_hydrogen_table: jax.Array,
    B_local_table: jax.Array,
    B0_local_table: jax.Array,
    acc_hyb_table: jax.Array,
    H_local_table: jax.Array,
    is_carbon_lk_table: jax.Array,
) -> Tuple[jax.Array, ...]:
    """Every LK-ball palette table in the pose-atom layout, in the array
    library ``xp``: numpy in a setup on the host, which compiles nothing for
    the size of the pose, ``jax.numpy`` inside a compiled setup. The indices
    are those of ``get_pose_atom_index``.
    """
    P_ar = xp.arange(block_coord_offset.shape[0])[:, None]
    block_offset = block_coord_offset[P_ar, block_for_atom]  # [P, N]

    # Simple per-atom scatters. Masking padding to 0 / False preserves
    # the semantics of ``scatter_per_atom(..., default=0)``.
    def _s_f(table):
        return xp.where(atom_is_real, table[bti_of_atom, local_for_atom], xp.zeros((), table.dtype))

    def _s_b(table):
        return xp.where(atom_is_real, table[bti_of_atom, local_for_atom], False)

    lj_radius = _s_f(lj_radius_table)
    lk_dgfree = _s_f(lk_dgfree_table)
    lk_lambda = _s_f(lk_lambda_table)
    lk_volume = _s_f(lk_volume_table)
    is_donor = _s_b(is_donor_table)
    is_acc = _s_b(is_acc_table)
    is_hxl = _s_b(is_hxl_table)
    is_ph = _s_b(is_ph_table)
    is_hydrogen = _s_b(is_hydrogen_table)
    is_carbon_lk = _s_b(is_carbon_lk_table)

    heavy = xp.logical_not(is_hydrogen)
    # The donor flag of the pair potential is the atom type's own. Which
    # donors are polar is a narrower question: see ``_atype_is_hbond_donor``.
    is_polar = xp.logical_and(heavy, xp.logical_or(_s_b(is_polar_donor_table), is_acc))

    # Acceptor bases + donor Hs.
    B_loc = B_local_table[bti_of_atom, local_for_atom]
    B0_loc = B0_local_table[bti_of_atom, local_for_atom]
    acc_hyb_pose = acc_hyb_table[bti_of_atom, local_for_atom]
    H_loc = H_local_table[bti_of_atom, local_for_atom]

    B_valid = (B_loc >= 0) & atom_is_real
    B0_valid = (B0_loc >= 0) & atom_is_real
    H_valid = (H_loc >= 0) & atom_is_real[:, :, None]
    B_idx = xp.where(B_valid, block_offset + xp.where(B_valid, B_loc, 0), -1)
    B0_idx = xp.where(B0_valid, block_offset + xp.where(B0_valid, B0_loc, 0), -1)
    att_H_idx = xp.where(
        H_valid,
        block_offset[:, :, None] + xp.where(H_valid, H_loc, 0),
        -1,
    )
    acc_hyb_out = xp.where(atom_is_real, acc_hyb_pose, 0)
    n_H_out = xp.sum(H_valid.astype(xp.int32), axis=-1)

    return (
        lj_radius,
        lk_dgfree,
        lk_lambda,
        lk_volume,
        is_donor,
        is_acc,
        is_hxl,
        is_ph,
        is_polar,
        heavy,
        atom_is_real,
        B_idx.astype(xp.int32),
        B0_idx.astype(xp.int32),
        acc_hyb_out.astype(xp.int32),
        att_H_idx.astype(xp.int32),
        H_valid,
        n_H_out.astype(xp.int32),
        is_carbon_lk,
    )


# --------------------------------------------------------------------------- #
# Term state                                                                   #
# --------------------------------------------------------------------------- #


@pytree_dataclass
class LKBallTermState:
    """Precomputed per-pose-stack state needed by the hot-path.

    All integer arrays encode palette-level metadata (polar indices,
    neighbor indices, LK params by atom) broadcast onto the pose-stack
    coordinate layout. Float arrays are per-atom LK parameters.
    """

    # Per-atom LK params, [n_poses, max_n_atoms_per_pose].
    lj_radius: jax.Array
    lk_dgfree: jax.Array
    lk_lambda: jax.Array
    lk_volume: jax.Array
    is_donor: jax.Array
    is_acceptor: jax.Array
    is_hydroxyl: jax.Array
    is_polarh: jax.Array
    # LK-carbon flag (CH1/CH2/CH3/Caro; Rosetta
    # ``Etable::initialize_carbontypes_to_linearize_fasol``, as in tmol
    # 1.0.0). Carbon-carbon pairs raise the LK ``d_min`` to 4.2 A. Stored
    # float32 like the other is_* flags.
    is_carbon_lk: jax.Array

    # Polar-atom mask, [n_poses, max_n_atoms_per_pose].
    is_polar: jax.Array
    # Heavy-occluder mask (polars + other heavy atoms),
    # [n_poses, max_n_atoms_per_pose].
    is_occluder: jax.Array
    # Atom realness mask (for padding).
    is_real: jax.Array

    # ---- Upstream-faithful water-placement metadata --------------------- #
    # Per-polar-atom acceptor base (B) and base-of-base (B0) atom indices
    # (pose-level). ``-1`` when the atom is not an acceptor. Shape
    # ``[n_poses, max_n_atoms_per_pose]``.
    B_idx: jax.Array
    B0_idx: jax.Array
    # Per-polar-atom acceptor hybridization code (0=none, 1=sp2, 2=sp3,
    # 3=ring). Shape ``[n_poses, max_n_atoms_per_pose]``.
    acc_hybridization: jax.Array
    # Per-polar-atom attached-polar-H indices (pose-level), padded with
    # -1; shape ``[n_poses, max_n_atoms_per_pose, max_H_per_donor]``.
    attached_H_idx: jax.Array
    # Bool mask for the above. Shape ``[n_poses, max_n_atoms_per_pose,
    # max_H_per_donor]``.
    attached_H_mask: jax.Array
    # Per-polar-atom number of attached polar Hs (scalar per atom;
    # int32). Waters 0..n_attached_H-1 are donor waters; later slots are
    # acceptor waters.
    n_attached_H: jax.Array

    # ---- Count-pair (intra-residue) bonded path distance --------------- #
    # Pairwise shortest-path distance along bonds, clamped at ``>6``
    # (``cp_clamp``). Shape ``[n_poses, max_n_atoms_per_pose,
    # max_n_atoms_per_pose]`` int32. Only intra-block distances are
    # filled; inter-block pairs are set to the clamp value (so the
    # ``bpl > 4`` count-pair weight gate returns 1.0 for them).
    bonded_path_length: jax.Array

    # ---- Optional NL state (populated only when use_neighbor_list=True). #
    # neighbor_idx       : [P, N, max_nbr] int32 (FULL list - asymmetric
    #                      polar→occluder gate, so both directions are kept)
    # neighbor_mask      : [P, N, max_nbr] bool
    # bpl_neighbor       : [P, N, max_nbr] int32 (gathered bonded-path-length)
    neighbor_idx: Any = None
    neighbor_mask: Any = None
    bpl_neighbor: Any = None

    # ---- Optional flat edge-list state (single-template P==1 fast path) --- #
    # Padding-free FULL (asymmetric) edge list of the real neighbour pairs,
    # read by the batched coords_override path in place of the padded
    # [P, N, max_nbr] layout (the same edge-list pattern as LJLK).
    edge_i: Any = None
    edge_j: Any = None
    edge_bpl: Any = None


# --------------------------------------------------------------------------- #
# Main term                                                                    #
# --------------------------------------------------------------------------- #


class LKBallEnergyTerm(EnergyTerm):
    """Anisotropic Lazaridis-Karplus (LK-ball) energy term.

    Parameters
    ----------
    param_db
        :class:`jtmol.database.ParameterDatabase` containing an
        ``scoring.ljlk`` sub-database with the LK globals and per-atom
        parameters.
    defaults
        Optional override for the LK-ball tunables
        (:class:`LKBallDefaults`). Usually left at
        :data:`~jtmol.score.lk_ball.potentials.LK_BALL_DEFAULTS`.
    n_waters
        How many water sites to place per polar atom. Upstream uses 4.
    """

    def __init__(
        self,
        param_db: Any,
        defaults: LKBallDefaults = LK_BALL_DEFAULTS,
        n_waters: int = 4,
        max_H_per_donor: int = 3,
        use_neighbor_list: bool = False,
        neighbor_list_cutoff: float = 6.0,
    ):
        # The hot path uses ``safe_norm`` / ``safe_normalize`` (double-
        # where trick) throughout and sanitizes NaN-sentinel waters at the
        # entry of ``lk_ball_pair``, so it is safe to differentiate through.
        super().__init__(param_db)
        self.defaults = defaults
        self.n_waters = int(n_waters)
        # ``max_H_per_donor`` = upper bound on the number of polar Hs any
        # donor heavy atom in the pose carries. 3 covers the -NH3+ of LYS /
        # the N-terminus (three bonded Hs). Amide nitrogens carry 2.
        self.max_H_per_donor = int(max_H_per_donor)
        # NL plumbing. The cell list is FULL (not half) because lk_ball
        # is directionally asymmetric - the polar→occluder gate distinguishes
        # (i, j) from (j, i). Storing both directions doubles per-atom
        # neighbour count vs LJLK but is still ~25x smaller than dense [N, N]
        # at 6 Å on protein cores.
        self.use_neighbor_list = bool(use_neighbor_list)
        self.neighbor_list_cutoff = float(neighbor_list_cutoff)
        # Compiled even when called eagerly. Run op by op, the all-pairs path
        # builds arrays of N^2 x 4 x 4 x 3 entries, which on a structure of
        # 12,360 atoms (7OPB) pass 2^31 and give wrong sums. Compiled, XLA fuses
        # them away.
        self._compiled_eval = jax.jit(self._eval_full)

    # ------------------------------------------------------------------ #
    # Metadata                                                            #
    # ------------------------------------------------------------------ #

    def score_types_provided(self) -> List[ScoreType]:
        return [
            ScoreType.lk_ball_iso,
            ScoreType.lk_ball,
            ScoreType.lk_bridge,
            ScoreType.lk_bridge_uncpl,
        ]

    # ------------------------------------------------------------------ #
    # Setup                                                               #
    # ------------------------------------------------------------------ #

    def setup_for_pose_stack(
        self, pose_stack: Any, pbt: Any = None, *, bonded_path_length: Any = None
    ) -> LKBallTermState:
        """Materialize per-pose-atom metadata for the hot path.

        Returns a :class:`LKBallTermState`.

        ``bonded_path_length`` replaces the ``[P, N, N]`` count-pair matrix
        in the returned state. A caller that takes the separations of its
        own pair list from elsewhere passes a placeholder and skips the
        O(N²) build.
        """

        if pbt is None:
            pbt = pose_stack.packed_block_types

        (
            lj_radius_2d,
            lk_dgfree_2d,
            lk_lambda_2d,
            lk_volume_2d,
            is_donor_2d,
            is_acc_2d,
            is_hxl_2d,
            is_ph_2d,
            is_polar_2d,
            is_occluder_2d,
            is_real_2d,
            B_idx_2d,
            B0_idx_2d,
            acc_hyb_2d,
            att_H_idx_3d,
            att_H_mask_3d,
            n_att_H_2d,
            is_carbon_lk_2d,
        ) = self._per_atom_full_palette(pose_stack, pbt, self.max_H_per_donor)
        bpl_3d = bonded_path_length
        if bpl_3d is None:
            bpl_3d = pairwise_bonded_path_length(pose_stack, pbt)

        # Optional cell-list construction. lk_ball needs a FULL list (not
        # half) because the polar→occluder gate is asymmetric: contributions
        # at (i, j) and (j, i) are independent when i is polar+real and j
        # is occluder+real (or vice versa).
        neighbor_idx = None
        neighbor_mask = None
        bpl_neighbor = None
        edge_i = None
        edge_j = None
        edge_bpl = None
        if self.use_neighbor_list:
            nbr_idx, _n_nbrs, nbr_mask = build_cell_list(
                pose_stack.coords,
                cutoff=self.neighbor_list_cutoff,
                atom_is_real=np.asarray(is_real_2d),
                half_list=False,
            )
            bpl_neighbor = gather_pair_matrix(bpl_3d, nbr_idx)
            neighbor_idx = nbr_idx
            neighbor_mask = nbr_mask
            # Padding-free FULL edge list for the single-template case (P == 1).
            if pose_stack.coords.shape[0] == 1:
                m0 = np.asarray(nbr_mask)[0]
                ii, kk = np.nonzero(m0)
                edge_i = jnp.asarray(ii.astype(np.int32))
                edge_j = jnp.asarray(np.asarray(nbr_idx)[0][ii, kk].astype(np.int32))
                edge_bpl = jnp.asarray(np.asarray(bpl_neighbor)[0][ii, kk])

        return LKBallTermState(
            lj_radius=lj_radius_2d,
            lk_dgfree=lk_dgfree_2d,
            lk_lambda=lk_lambda_2d,
            lk_volume=lk_volume_2d,
            is_donor=is_donor_2d.astype(jnp.float32),
            is_acceptor=is_acc_2d.astype(jnp.float32),
            is_hydroxyl=is_hxl_2d.astype(jnp.float32),
            is_polarh=is_ph_2d.astype(jnp.float32),
            is_carbon_lk=is_carbon_lk_2d.astype(jnp.float32),
            is_polar=is_polar_2d,
            is_occluder=is_occluder_2d,
            is_real=is_real_2d,
            B_idx=B_idx_2d,
            B0_idx=B0_idx_2d,
            acc_hybridization=acc_hyb_2d,
            attached_H_idx=att_H_idx_3d,
            attached_H_mask=att_H_mask_3d,
            n_attached_H=n_att_H_2d,
            bonded_path_length=bpl_3d,
            neighbor_idx=neighbor_idx,
            neighbor_mask=neighbor_mask,
            bpl_neighbor=bpl_neighbor,
            edge_i=edge_i,
            edge_j=edge_j,
            edge_bpl=edge_bpl,
        )

    # ------------------------------------------------------------------ #
    # Hot path                                                            #
    # ------------------------------------------------------------------ #

    def __call__(
        self,
        pose_stack: Any,
        term_state: LKBallTermState,
        coords_override: Optional[jax.Array] = None,
    ) -> dict:
        """Evaluate the four LK-ball channels for every pose."""

        coords = pose_stack.coords if coords_override is None else coords_override
        return self._compiled_eval(jnp.asarray(coords), term_state)

    # ------------------------------------------------------------------ #
    # Hot path internals                                                  #
    # ------------------------------------------------------------------ #

    def _eval_full(self, coords: jax.Array, state: LKBallTermState) -> dict:
        """LK-ball over all atom pairs."""

        n_poses, max_n_atoms, _ = coords.shape

        use_nl = self.use_neighbor_list and (state.neighbor_idx is not None)
        use_edge = use_nl and (state.edge_i is not None)

        def eval_one_pose(
            pose_coords: jax.Array,
            pose_state: Any,
            pose_nbr_idx: Any,
            pose_nbr_mask: Any,
            pose_bpl_neighbor: Any,
        ) -> jax.Array:
            # pose_coords: [N, 3]
            # pose_state fields: [N, ...] each.
            waters = self._place_all_waters(
                pose_coords,
                pose_state["is_donor"],
                pose_state["is_acceptor"],
                pose_state["is_polar"],
                pose_state["B_idx"],
                pose_state["B0_idx"],
                pose_state["acc_hybridization"],
                pose_state["attached_H_idx"],
                pose_state["attached_H_mask"],
                pose_state["n_attached_H"],
            )  # [N, n_waters, 3]

            if use_edge:
                totals = self._score_all_pairs_edges(
                    coords=pose_coords,
                    waters=waters,
                    state=pose_state,
                    edge_i=state.edge_i,
                    edge_j=state.edge_j,
                    edge_bpl=state.edge_bpl,
                )
            elif use_nl:
                totals = self._score_all_pairs_nl(
                    coords=pose_coords,
                    waters=waters,
                    state=pose_state,
                    nbr_idx=pose_nbr_idx,
                    nbr_mask=pose_nbr_mask,
                    bpl_neighbor=pose_bpl_neighbor,
                )
            else:
                totals = self._score_all_pairs(
                    coords=pose_coords,
                    waters=waters,
                    state=pose_state,
                )
            return totals  # [4]

        # Extract per-pose slices of term state.
        per_pose = {
            "lj_radius": state.lj_radius,
            "lk_dgfree": state.lk_dgfree,
            "lk_lambda": state.lk_lambda,
            "lk_volume": state.lk_volume,
            "is_donor": state.is_donor,
            "is_acceptor": state.is_acceptor,
            "is_hydroxyl": state.is_hydroxyl,
            "is_polarh": state.is_polarh,
            "is_carbon_lk": state.is_carbon_lk,
            "is_polar": state.is_polar,
            "is_occluder": state.is_occluder,
            "is_real": state.is_real,
            "B_idx": state.B_idx,
            "B0_idx": state.B0_idx,
            "acc_hybridization": state.acc_hybridization,
            "attached_H_idx": state.attached_H_idx,
            "attached_H_mask": state.attached_H_mask,
            "n_attached_H": state.n_attached_H,
            "bonded_path_length": state.bonded_path_length,
        }

        # Pass NL state (or per-pose dummies for the dense path) through
        # the per-pose vmap. When use_nl is False the dummy 0-vectors are
        # never read.
        if use_nl:
            nbr_idx_v = state.neighbor_idx
            nbr_mask_v = state.neighbor_mask
            bpl_neighbor_v = state.bpl_neighbor
        else:
            n_poses, n_atoms = coords.shape[0], coords.shape[1]
            nbr_idx_v = jnp.zeros((n_poses, n_atoms, 1), dtype=jnp.int32)
            nbr_mask_v = jnp.zeros((n_poses, n_atoms, 1), dtype=jnp.bool_)
            bpl_neighbor_v = jnp.zeros((n_poses, n_atoms, 1), dtype=jnp.int32)

        totals = jax.vmap(eval_one_pose, in_axes=(0, 0, 0, 0, 0))(
            coords, per_pose, nbr_idx_v, nbr_mask_v, bpl_neighbor_v
        )
        # totals: [n_poses, 4]

        return {
            ScoreType.lk_ball_iso: totals[:, 0],
            ScoreType.lk_ball: totals[:, 1],
            ScoreType.lk_bridge: totals[:, 2],
            ScoreType.lk_bridge_uncpl: totals[:, 3],
        }

    def _place_all_waters(
        self,
        coords: jax.Array,
        is_donor: jax.Array,
        is_acceptor: jax.Array,
        is_polar: jax.Array,
        B_idx: jax.Array,
        B0_idx: jax.Array,
        acc_hybridization: jax.Array,
        attached_H_idx: jax.Array,
        attached_H_mask: jax.Array,
        n_attached_H: jax.Array,
    ) -> jax.Array:
        """Upstream-faithful water placement for every atom in a pose.

        Dispatches on (is_donor, is_acceptor, hybridization) via
        :func:`place_waters_for_polar_atom`. Non-polar atoms get NaN
        water coords (the upstream sentinel used by :func:`lk_ball_pair`
        to early-exit).
        """

        n_atoms = coords.shape[0]

        # Gather acceptor base coordinates via ``take_along_axis``-like
        # safe gather. -1 is clipped to 0; the result is zeroed downstream by the
        # acceptor-flag gate in ``place_waters_for_polar_atom``.
        safe_B = jnp.where(B_idx >= 0, B_idx, 0)
        safe_B0 = jnp.where(B0_idx >= 0, B0_idx, 0)
        B_coords = coords[safe_B]  # [N, 3]
        B0_coords = coords[safe_B0]  # [N, 3]

        # Attached-H coordinates: [N, max_H, 3], gathered per-atom.
        safe_H = jnp.where(attached_H_idx >= 0, attached_H_idx, 0)
        H_coords = coords[safe_H]  # [N, max_H, 3]

        def place_one(i):
            return place_waters_for_polar_atom(
                coord=coords[i],
                is_donor=is_donor[i],
                is_acceptor=is_acceptor[i],
                hybridization=acc_hybridization[i],
                n_attached_H=n_attached_H[i],
                H_coords=H_coords[i],
                H_mask=attached_H_mask[i],
                B_xyz=B_coords[i],
                B0_xyz=B0_coords[i],
                n_waters=self.n_waters,
                water_dist=self.defaults.lkb_water_dist,
            )

        waters = jax.vmap(place_one)(jnp.arange(n_atoms))  # [N, n_waters, 3]

        # For non-polar atoms, mark waters NaN so the pair routine gates them out.
        polar_f = is_polar[:, None, None].astype(jnp.float32)
        nan_waters = jnp.full_like(waters, jnp.nan)
        return jnp.where(polar_f > 0.5, waters, nan_waters)

    def _score_all_pairs_nl(
        self,
        coords: jax.Array,
        waters: jax.Array,
        state: dict,
        nbr_idx: jax.Array,
        nbr_mask: jax.Array,
        bpl_neighbor: jax.Array,
    ) -> jax.Array:
        """NL variant of :meth:`_score_all_pairs`.

        ``nbr_idx`` is a FULL (non-half) list - both (i, j) and (j, i) are
        present when within cutoff - because the polar→occluder gate is
        asymmetric. Same lk_ball_pair call as the dense path; the j-side
        coords / waters / params are gathered along the neighbour axis
        instead of materialising the [N, N] meshgrid.
        """

        # Gather j-side coords, waters, and per-atom params along the
        # neighbour axis. coords_j: [N, max_nbr, 3]; waters_j: [N, max_nbr, n_waters, 3].
        coords_j = coords[nbr_idx]
        waters_j = waters[nbr_idx]

        def pair_at(i, k):
            j = nbr_idx[i, k]
            params = {
                "i_lj_radius": state["lj_radius"][i],
                "j_lj_radius": state["lj_radius"][j],
                "i_lk_dgfree": state["lk_dgfree"][i],
                "i_lk_lambda": state["lk_lambda"][i],
                "j_lk_volume": state["lk_volume"][j],
                "i_is_donor": state["is_donor"][i],
                "j_is_donor": state["is_donor"][j],
                "i_is_hydroxyl": state["is_hydroxyl"][i],
                "j_is_hydroxyl": state["is_hydroxyl"][j],
                "i_is_polarh": state["is_polarh"][i],
                "j_is_polarh": state["is_polarh"][j],
                "i_is_acceptor": state["is_acceptor"][i],
                "j_is_acceptor": state["is_acceptor"][j],
                "i_is_carbon_lk": state["is_carbon_lk"][i],
                "j_is_carbon_lk": state["is_carbon_lk"][j],
            }
            bpl = bpl_neighbor[i, k]
            res = lk_ball_pair(
                coord_i=coords[i],
                waters_i=waters[i],
                coord_j=coords_j[i, k],
                waters_j=waters_j[i, k],
                params=params,
                defaults=self.defaults,
                bonded_path_length=bpl,
            )
            gate = (
                state["is_polar"][i]
                & state["is_occluder"][j]
                & nbr_mask[i, k]
                & state["is_real"][i]
                & state["is_real"][j]
            )
            g = gate.astype(jnp.float32)
            return jnp.stack(
                [g * res.lk_iso, g * res.lk_ball, g * res.lk_bridge, g * res.lk_bridge_uncpl]
            )

        n_atoms, max_nbr = nbr_idx.shape
        ii = jnp.broadcast_to(jnp.arange(n_atoms)[:, None], (n_atoms, max_nbr))
        kk = jnp.broadcast_to(jnp.arange(max_nbr)[None, :], (n_atoms, max_nbr))
        per_pair = jax.vmap(jax.vmap(pair_at))(ii, kk)  # [N, max_nbr, 4]
        return jnp.sum(per_pair, axis=(0, 1))  # [4]

    def _score_all_pairs_edges(
        self,
        coords: jax.Array,
        waters: jax.Array,
        state: dict,
        edge_i: jax.Array,
        edge_j: jax.Array,
        edge_bpl: jax.Array,
    ) -> jax.Array:
        """Edge-list variant of :meth:`_score_all_pairs_nl`.

        Same ``lk_ball_pair`` math over a flat, padding-free ``[E]`` list of
        the real (i, j) neighbour pairs built once at setup. The list holds no
        padded slots, so neither the pair evaluation nor its backward scatter
        touches one.
        """
        ci = coords[edge_i]  # [E, 3]
        cj = coords[edge_j]
        wi = waters[edge_i]  # [E, n_waters, 3]
        wj = waters[edge_j]

        def gi(f):
            return state[f][edge_i]

        def gj(f):
            return state[f][edge_j]

        params = {
            "i_lj_radius": gi("lj_radius"),
            "j_lj_radius": gj("lj_radius"),
            "i_lk_dgfree": gi("lk_dgfree"),
            "i_lk_lambda": gi("lk_lambda"),
            "j_lk_volume": gj("lk_volume"),
            "i_is_donor": gi("is_donor"),
            "j_is_donor": gj("is_donor"),
            "i_is_hydroxyl": gi("is_hydroxyl"),
            "j_is_hydroxyl": gj("is_hydroxyl"),
            "i_is_polarh": gi("is_polarh"),
            "j_is_polarh": gj("is_polarh"),
            "i_is_acceptor": gi("is_acceptor"),
            "j_is_acceptor": gj("is_acceptor"),
            "i_is_carbon_lk": gi("is_carbon_lk"),
            "j_is_carbon_lk": gj("is_carbon_lk"),
        }

        def pair_at(coord_i, waters_i, coord_j, waters_j, prm, bpl):
            res = lk_ball_pair(
                coord_i=coord_i,
                waters_i=waters_i,
                coord_j=coord_j,
                waters_j=waters_j,
                params=prm,
                defaults=self.defaults,
                bonded_path_length=bpl,
            )
            return jnp.stack([res.lk_iso, res.lk_ball, res.lk_bridge, res.lk_bridge_uncpl])

        per_pair = jax.vmap(pair_at)(ci, wi, cj, wj, params, edge_bpl)  # [E, 4]
        # Per-edge polar->occluder gate. nbr_mask & is_real are already true for
        # every real edge, so only the asymmetric polar/occluder test remains --
        # bit-for-bit the same gate as _score_all_pairs_nl.
        gate = (gi("is_polar") & gj("is_occluder") & gi("is_real") & gj("is_real")).astype(
            jnp.float32
        )[:, None]  # [E, 1]
        return jnp.sum(per_pair * gate, axis=0)  # [4]

    def _score_all_pairs(
        self,
        coords: jax.Array,
        waters: jax.Array,
        state: dict,
    ) -> jax.Array:
        """Sum the four channels across all polar×occluder pairs.

        Returns ``[4]`` scalars = (lk_iso, lk_ball, lk_bridge,
        lk_bridge_uncpl) for this pose.
        """
        n_atoms = coords.shape[0]

        def pair(i, j):
            params = {
                "i_lj_radius": state["lj_radius"][i],
                "j_lj_radius": state["lj_radius"][j],
                "i_lk_dgfree": state["lk_dgfree"][i],
                "i_lk_lambda": state["lk_lambda"][i],
                "j_lk_volume": state["lk_volume"][j],
                "i_is_donor": state["is_donor"][i],
                "j_is_donor": state["is_donor"][j],
                "i_is_hydroxyl": state["is_hydroxyl"][i],
                "j_is_hydroxyl": state["is_hydroxyl"][j],
                "i_is_polarh": state["is_polarh"][i],
                "j_is_polarh": state["is_polarh"][j],
                "i_is_acceptor": state["is_acceptor"][i],
                "j_is_acceptor": state["is_acceptor"][j],
                "i_is_carbon_lk": state["is_carbon_lk"][i],
                "j_is_carbon_lk": state["is_carbon_lk"][j],
            }
            bpl = state["bonded_path_length"][i, j]
            res = lk_ball_pair(
                coord_i=coords[i],
                waters_i=waters[i],
                coord_j=coords[j],
                waters_j=waters[j],
                params=params,
                defaults=self.defaults,
                bonded_path_length=bpl,
            )
            # Mask: only score when i is polar, j is an occluder, i != j,
            # and both atoms are real.
            gate = (
                state["is_polar"][i]
                & state["is_occluder"][j]
                & (i != j)
                & state["is_real"][i]
                & state["is_real"][j]
            )
            g = gate.astype(jnp.float32)
            return jnp.stack(
                [g * res.lk_iso, g * res.lk_ball, g * res.lk_bridge, g * res.lk_bridge_uncpl]
            )

        ii, jj = jnp.meshgrid(jnp.arange(n_atoms), jnp.arange(n_atoms), indexing="ij")
        per_pair = jax.vmap(jax.vmap(pair))(ii, jj)  # [N, N, 4]
        return jnp.sum(per_pair, axis=(0, 1))  # [4]

    # ------------------------------------------------------------------ #
    # Palette metadata extraction                                         #
    # ------------------------------------------------------------------ #

    def palette_tables(self, pbt: Any, max_H_per_donor: int) -> list:
        """The tables ``[n_types, max_n_atoms, ...]`` of the atoms of the block
        types, in the order :func:`_lkball_pose_palette` takes them. They are
        kept on the palette by what they follow from in the databases."""
        ljlk = self.param_db.scoring.ljlk
        hbond = self.param_db.scoring.hbond
        radii = kept_on(
            pbt, ("lk_ball radii", ljlk_parameters(ljlk)), lambda: self._ljlk_tables(pbt, ljlk)
        )
        flags = kept_on(pbt, ("lk_ball flags", id(hbond)), lambda: self._polar_flags(pbt), hbond)
        bases = kept_on(
            pbt,
            ("lk_ball bases", max_H_per_donor, id(hbond)),
            lambda: self._acceptor_bases(pbt, max_H_per_donor),
            hbond,
        )
        *polar, carbon = flags
        return [*radii, *polar, *bases, carbon]

    def _ljlk_tables(self, pbt: Any, ljlk: Any) -> list:
        """LJ radius and LK free energy, correlation length and volume."""
        type_params = list(ljlk.atom_type_parameters)
        type_names = [p.name for p in type_params]
        name_to_idx = {n: i for i, n in enumerate(type_names)}

        lj_radius_table = np.asarray([p.lj_radius for p in type_params], dtype=np.float32)
        lk_dgfree_table = np.asarray([p.lk_dgfree for p in type_params], dtype=np.float32)
        lk_lambda_table = np.asarray([p.lk_lambda for p in type_params], dtype=np.float32)
        lk_volume_table = np.asarray([p.lk_volume for p in type_params], dtype=np.float32)

        chem_db = pbt.chem_db
        chem_atom_type_names = [at.name for at in chem_db.atom_types]
        chem_to_ljlk = np.asarray(
            [name_to_idx.get(n, -1) for n in chem_atom_type_names],
            dtype=np.int32,
        )
        atom_types_np = np.asarray(pbt.atom_types)  # [n_types, max_n_atoms_per_block]
        ljlk_idx_np = np.where(
            atom_types_np >= 0, chem_to_ljlk[np.clip(atom_types_np, 0, None)], -1
        )
        safe_idx = np.clip(ljlk_idx_np, 0, None)

        def _gather(tab):
            out = tab[safe_idx]
            return np.where(ljlk_idx_np >= 0, out, 0.0).astype(np.float32)

        tables = (lj_radius_table, lk_dgfree_table, lk_lambda_table, lk_volume_table)
        return [as_jnp(_gather(x)) for x in tables]

    def _atype_is_hbond_donor(self, atom_types: Any) -> np.ndarray:
        """Donor atom types that carry a donor type in the hbond database.

        tmol 1.0 builds waters on, and scores as polar, only those donors: a
        flagged donor without a donor type there (the glycosidic ``Nglyc`` of
        a glycosylated asparagine keeps a polar hydrogen) is an occluder.

        The pair potential does not read this. Its donor flag, which picks the
        separation of a donor and an acceptor, is the atom type's own, so the
        nitrogen of proline is a donor there though it builds no water.
        """
        typed = {d.d for d in self.param_db.scoring.hbond.donor_atom_types}
        return np.asarray([at.is_donor and at.name in typed for at in atom_types], dtype=bool)

    def _polar_flags(self, pbt: Any) -> list:
        """The flags donor, donor with a water, acceptor, hydroxyl, polar
        hydrogen, hydrogen, for the heavy-atom gate, and the carbon types of
        the C-C desolvation flatten (upstream #393)."""
        chem_db = pbt.chem_db
        chem_is_donor = np.asarray([at.is_donor for at in chem_db.atom_types], dtype=bool)
        chem_is_polar_donor = self._atype_is_hbond_donor(chem_db.atom_types)
        chem_is_acc = np.asarray([at.is_acceptor for at in chem_db.atom_types], dtype=bool)
        chem_is_hxl = np.asarray([at.is_hydroxyl for at in chem_db.atom_types], dtype=bool)
        chem_is_ph = np.asarray([at.is_polarh for at in chem_db.atom_types], dtype=bool)
        # Rosetta's ``Etable::initialize_carbontypes_to_linearize_fasol``
        # (as in tmol 1.0.0): carbon types whose C-C pairs get the flattened
        # LK desolvation ramp.
        chem_is_carbon_lk = np.asarray(
            [at.name in ("CH1", "CH2", "CH3", "Caro") for at in chem_db.atom_types],
            dtype=bool,
        )

        atom_types_np = np.asarray(pbt.atom_types)
        safe_types = np.clip(atom_types_np, 0, None)
        real = atom_types_np >= 0

        def _g(tab):
            out = tab[safe_types]
            return np.where(real, out, False)

        polar = (chem_is_donor, chem_is_polar_donor, chem_is_acc, chem_is_hxl, chem_is_ph)
        is_hydrogen = np.asarray(pbt.atom_is_hydrogen, dtype=bool)
        return [as_jnp(x) for x in (*map(_g, polar), is_hydrogen, _g(chem_is_carbon_lk))]

    def _acceptor_bases(self, pbt: Any, max_H_per_donor: int) -> list:
        """The bases of the acceptors and the hydrogens of the donors.

        The bond graph of a block type and the flags of its atom types give
        for every atom the local indices of its bases ``B`` and ``B0``, its
        acceptor hybridization and the polar hydrogens attached to it, the
        last as ``[n_types, max_n_atoms, max_H_per_donor]``.
        """
        chem_db = pbt.chem_db
        atom_types_list = list(chem_db.atom_types)
        atype_is_donor = self._atype_is_hbond_donor(atom_types_list)
        atype_is_acceptor = np.asarray([a.is_acceptor for a in atom_types_list], dtype=bool)
        atype_is_polarh = np.asarray([a.is_polarh for a in atom_types_list], dtype=bool)
        atype_is_hydrogen = np.asarray([a.element == "H" for a in atom_types_list], dtype=bool)
        atype_hybridization = np.asarray(
            [_HYB_NAME_TO_INT.get(a.acceptor_hybridization, 0) for a in atom_types_list],
            dtype=np.int32,
        )

        n_types = int(pbt.n_types)
        max_atoms_block = int(pbt.max_n_atoms)
        pbt_n_atoms = np.asarray(pbt.n_atoms)
        atom_types_pbt = np.asarray(pbt.atom_types)
        bond_indices_pbt = np.asarray(pbt.bond_indices)
        n_bonds_pbt = np.asarray(pbt.n_bonds)

        B_local = np.full((n_types, max_atoms_block), -1, dtype=np.int32)
        B0_local = np.full((n_types, max_atoms_block), -1, dtype=np.int32)
        acc_hyb = np.zeros((n_types, max_atoms_block), dtype=np.int32)
        H_local = np.full((n_types, max_atoms_block, max_H_per_donor), -1, dtype=np.int32)

        for bt in range(n_types):
            n_ats = int(pbt_n_atoms[bt])
            if n_ats <= 0:
                continue
            ats_here = atom_types_pbt[bt, :n_ats]

            # Per-BT adjacency list (intra-block only: no acceptor of the
            # amino acids or nucleotides has a base in another block).
            n_b = int(n_bonds_pbt[bt])
            adj: list[list[int]] = [[] for _ in range(n_ats)]
            for e in range(n_b):
                a = int(bond_indices_pbt[bt, e, 0])
                b = int(bond_indices_pbt[bt, e, 1])
                if 0 <= a < n_ats and 0 <= b < n_ats:
                    adj[a].append(b)

            for local_i in range(n_ats):
                at_i = int(ats_here[local_i])
                if at_i < 0:
                    continue

                # Donor heavy -> attached polar Hs list.
                if atype_is_donor[at_i] and not atype_is_hydrogen[at_i]:
                    k = 0
                    for nbr in adj[local_i]:
                        at_nbr = int(ats_here[nbr])
                        if at_nbr < 0:
                            continue
                        if atype_is_polarh[at_nbr]:
                            if k < max_H_per_donor:
                                H_local[bt, local_i, k] = nbr
                                k += 1

                # Acceptor -> (B_local, B0_local) by hybridization rules.
                if atype_is_acceptor[at_i]:
                    hyb = int(atype_hybridization[at_i])
                    bL, b0L = _pick_intra_block_acceptor_bases(
                        local_i, hyb, adj, ats_here, atype_is_hydrogen
                    )
                    # Upstream builds no water for an acceptor without two
                    # distinct base atoms: the water frame is undefined.
                    if bL < 0 or b0L < 0:
                        bL, b0L, hyb = -1, -1, 0
                    acc_hyb[bt, local_i] = hyb
                    B_local[bt, local_i] = bL
                    B0_local[bt, local_i] = b0L

        return [as_jnp(x) for x in (B_local, B0_local, acc_hyb, H_local)]

    def _per_atom_full_palette(
        self,
        pose_stack: Any,
        pbt: Any,
        max_H_per_donor: int,
    ) -> Tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,  # lj/dgfree/lambda/volume
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,  # flags
        jax.Array,  # is_occluder
        jax.Array,  # is_real
        jax.Array,
        jax.Array,
        jax.Array,  # B_idx, B0_idx, acc_hyb
        jax.Array,
        jax.Array,
        jax.Array,  # attached_H_idx, _mask, n_H
    ]:
        """Batched per-pose-atom scatter of all LK-ball palette tables.

        :func:`_lkball_pose_palette` on the host.
        """
        index = get_pose_atom_index(pose_stack, pbt)
        offsets = np.asarray(pose_stack.block_coord_offset, dtype=np.int32)
        tables = self.palette_tables(pbt, max_H_per_donor)
        out = _lkball_pose_palette(np, offsets, *index, *map(np.asarray, tables))
        # the flags the pair potential multiplies with, as floats
        return tuple(
            as_jnp(x, dtype=np.float32 if k in (4, 5, 6, 7, 17) else None)
            for k, x in enumerate(out)
        )


__all__ = [
    "LKBallEnergyTerm",
    "LKBallTermState",
]
