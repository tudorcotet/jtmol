"""LJ/LK energy term implementation - three score types from a single traversal.

Glues the per-pair potentials in :mod:`.potentials` to the full PoseStack
coord tensor. The hot path builds an ``[n_poses, N, N]`` distance matrix,
gathers per-atom LJ/LK parameters via ``LJTypeParams.gather``, and evaluates
``lj_atr_rep`` + ``lk_isotropic_pair`` across the upper triangle. All ops
are pure JAX (jit/vmap/grad-safe).

The inter-atomic bonded-path-length matrix is computed exactly via
:func:`jtmol.score.common.count_pair.pairwise_bonded_path_length`,
which threads through inter-residue connection atoms using
``pose_stack.inter_block_bondsep``. This matches upstream's
``CountPair::inter_block_separation`` logic and is essential for
getting ``fa_ljrep`` right on residues connected by peptide bonds (the
coarse "every cross-residue pair has weight 1" approximation inflates
``fa_ljrep`` by orders of magnitude).
"""

from __future__ import annotations

from typing import Any, Optional

import attrs
import jax
import jax.numpy as jnp
import numpy as np

from jtmol.score.common.count_pair import (
    get_pose_atom_index,
    ligand_path_table,
    pairwise_bonded_path_length,
    with_ligand_count_pair,
)


def _ljlk_pose_palette(
    xp,
    local_for_atom: jax.Array,  # [P, N]
    atom_is_real: jax.Array,  # [P, N]
    bti_of_atom: jax.Array,  # [P, N]
    lj_radius_table: jax.Array,
    lj_wdepth_table: jax.Array,
    is_donor_table: jax.Array,
    is_acceptor_table: jax.Array,
    is_hydroxyl_table: jax.Array,
    is_polarh_table: jax.Array,
    lk_volume_table: jax.Array,
    lk_dgfree_table: jax.Array,
    lk_lambda_table: jax.Array,
    is_carbon_lk_table: jax.Array,
) -> tuple:
    """The ten per-atom LJ/LK parameters of a pose and its real-atom mask,
    in the array library ``xp``: numpy in a setup on the host, which compiles
    nothing for the size of the pose, ``jax.numpy`` inside a compiled setup.
    The indices are those of ``get_pose_atom_index``.
    """

    def _s_f(table):
        values = table[bti_of_atom, local_for_atom]
        return xp.where(atom_is_real, values, xp.zeros((), values.dtype))

    def _s_b(table):
        return xp.where(atom_is_real, table[bti_of_atom, local_for_atom], False)

    return (
        _s_f(lj_radius_table),
        _s_f(lj_wdepth_table),
        _s_b(is_donor_table),
        _s_b(is_acceptor_table),
        _s_b(is_hydroxyl_table),
        _s_b(is_polarh_table),
        _s_f(lk_volume_table),
        _s_f(lk_dgfree_table),
        _s_f(lk_lambda_table),
        _s_b(is_carbon_lk_table),
        atom_is_real,
    )


from jtmol.score.common.palette import kept_on
from jtmol.score.common.neighbor_list import (
    _take_2d,
    _take_3d,
    build_cell_list,
    gather_pair_matrix,
)
from jtmol.score.energy_term import EnergyTerm
from jtmol.score.ljlk.params import LJLKGlobal, LJTypeParams
from jtmol.score.ljlk.potentials import lj_atr_rep, lk_isotropic_pair
from jtmol.score.score_types import ScoreType
from jtmol.types import as_jnp, pytree_dataclass


# Atom type parameters read per pose atom, in the order of
# :func:`_ljlk_pose_palette`.
_PALETTE_FIELDS = (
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


@attrs.define
class _Side:
    """The per-atom LJ/LK parameters of one side of a set of atom pairs, the
    ``i`` or ``j`` argument of ``lj_atr_rep`` and ``lk_isotropic_pair``."""

    lj_radius: jax.Array
    lj_wdepth: jax.Array
    is_donor: jax.Array
    is_acceptor: jax.Array
    is_hydroxyl: jax.Array
    is_polarh: jax.Array
    lk_volume: jax.Array
    lk_dgfree: jax.Array
    lk_lambda: jax.Array
    is_carbon_lk: jax.Array


def _side(state: Any, take) -> _Side:
    """The parameters of ``state``, each passed through ``take``."""
    return _Side(**{name: take(getattr(state, name)) for name in _PALETTE_FIELDS})


@pytree_dataclass
class _LJLKState:
    """Per-pose-stack precomputed LJ/LK state."""

    # Per-atom LJ/LK parameters (packed to pose-atom layout):
    # Each is [n_poses, max_n_atoms_per_pose].
    lj_radius: jax.Array
    lj_wdepth: jax.Array
    is_donor: jax.Array
    is_acceptor: jax.Array
    is_hydroxyl: jax.Array
    is_polarh: jax.Array
    lk_volume: jax.Array
    lk_dgfree: jax.Array
    lk_lambda: jax.Array
    is_carbon_lk: jax.Array

    # Per-atom real mask: [n_poses, max_n_atoms_per_pose] bool.
    atom_is_real: jax.Array

    # Bonded-path-length matrix per pose: [n_poses, N, N] int32.
    # Values >= 5 mean "ignore count-pair" (weight = 1.0).
    bonded_path_length: jax.Array

    # Global params (scalar arrays).
    global_lj_hbond_dis: jax.Array
    global_lj_hbond_OH_donor_dis: jax.Array
    global_lj_hbond_hdis: jax.Array
    global_max_dis: jax.Array
    global_lj_dlin_sigma_factor: jax.Array

    # ---- Optional cell-list state ---------------------------------- #
    # Populated iff the term was configured with ``use_neighbor_list=True``.
    # Shapes:
    #   neighbor_idx        : [P, N, max_nbr]  int32 (half-list; j > i)
    #   neighbor_mask       : [P, N, max_nbr]  bool
    #   bpl_neighbor        : [P, N, max_nbr]  int32 (bonded_path_length
    #                                                  compressed to nbr layout)
    # If the term is in dense mode, these arrays are None so the dense
    # path can skip the gather entirely (pytree_dataclass supports
    # ``None`` leaves as static metadata).
    neighbor_idx: Any = None
    neighbor_mask: Any = None
    bpl_neighbor: Any = None

    # ---- Optional flat edge-list state (single-template P==1 fast path) --- #
    # A padding-free ``[E]`` list of the real (i, j) neighbour pairs, built once
    # at setup and read by the batched coords_override path. It holds no padded
    # slots, and its backward pass is a segment gather. None on multi-pose
    # stacks.
    edge_i: Any = None
    edge_j: Any = None
    edge_bpl: Any = None


def ljlk_parameters(ljlk_db: Any) -> tuple:
    """The atom-type parameters of the LJ and LK terms by value."""
    return tuple(
        (p.name, p.lj_radius, p.lj_wdepth, p.lk_dgfree, p.lk_lambda, p.lk_volume)
        for p in ljlk_db.atom_type_parameters
    )


def palette_parameters(pbt: Any, param_db: Any) -> dict:
    """The LJ and LK parameters of every atom of the block types of ``pbt``, an
    array ``[n_types, max_n_atoms]`` per name in ``_PALETTE_FIELDS``. They are
    kept on the palette by the values of the parameters."""
    chemical = param_db.chemical
    key = "ljlk", ljlk_parameters(param_db.scoring.ljlk), id(chemical)
    return kept_on(pbt, key, lambda: _palette_parameters(pbt, param_db), chemical)


def _palette_parameters(pbt: Any, param_db: Any) -> dict:
    type_params = LJTypeParams.from_database(param_db.scoring.ljlk, param_db.chemical)

    atom_types = np.asarray(pbt.atom_types, dtype=np.int32)  # [T, M]
    real = atom_types >= 0
    safe_idx = np.where(real, atom_types, 0)

    def _g_f(arr):
        return np.where(real, np.asarray(arr)[safe_idx], 0.0).astype(np.float32)

    def _g_b(arr):
        return np.where(real, np.asarray(arr)[safe_idx], False)

    values = {name: np.asarray(getattr(type_params, name)) for name in _PALETTE_FIELDS}
    return {name: as_jnp(_g_b(x) if x.dtype == bool else _g_f(x)) for name, x in values.items()}


class LJLKEnergyTerm(EnergyTerm):
    """beta_nov2016 LJ + LK term - provides ``fa_ljatr``, ``fa_ljrep``, ``fa_lk``.

    The :meth:`setup_for_pose_stack` step looks up LJ/LK parameters for every
    atom in every pose and precomputes an approximate bonded-path-length
    matrix. The :meth:`__call__` step runs entirely inside jit-able pure-JAX.

    Two evaluation paths:

    * Dense (default): materialise ``[P, N, N]`` distance / param /
      bonded-path-length tensors. Bit-exact parity with upstream,
      fast enough for typical proteins (≲3000 atoms).
    * Cell-list (``use_neighbor_list=True``): build a padded
      ``[P, N, max_nbr]`` neighbour list from a 3D spatial hash during
      setup, then sum only over those pairs inside the hot loop.
      Memory scales as ``O(N * k_max)`` rather than ``O(N^2)``.
      Intended for large systems (>~4000 atoms) where the dense
      tensors start to dominate GPU memory.

    The cell-list is built once at setup time with a cutoff of 6.0 A
    (the LJ / LK ``cpoly_dmax``). If coordinates drift significantly
    after minimisation, the caller should rebuild the term state.
    """

    def __init__(
        self,
        param_db: Any = None,
        use_neighbor_list: bool = False,
        # When ``None`` (default), resolved at setup time from
        # ``db.scoring.ljlk.global_parameters.max_dis``. Override to pin a
        # non-default cell-list cutoff (must be >= the actual ``max_dis``
        # or the neighbour list will drop pairs the potentials would
        # otherwise score).
        neighbor_list_cutoff: Optional[float] = None,
        # Opt-in soft-core repulsion cap (REU). ``None`` -> exact upstream
        # parity; a float smoothly saturates ``fa_ljrep`` per pair at that
        # value to tame clash-driven stiffness during minimisation / training.
        soft_core_rep_cap: Optional[float] = None,
    ) -> None:
        # The base EnergyTerm stores ``param_db``; the opt-in flag is
        # kept so setup can route to the cell-list builder.
        super().__init__(param_db=param_db)
        self.use_neighbor_list = bool(use_neighbor_list)
        self.neighbor_list_cutoff = (
            None if neighbor_list_cutoff is None else float(neighbor_list_cutoff)
        )
        self.soft_core_rep_cap = None if soft_core_rep_cap is None else float(soft_core_rep_cap)
        self.soft_repulsive = False

    def set_options(self, options: dict[str, Any]) -> None:
        self.soft_repulsive = bool(options.get("soft_rep", False))

    def score_types_provided(self) -> list[ScoreType]:
        return [ScoreType.fa_ljatr, ScoreType.fa_ljrep, ScoreType.fa_lk]

    def setup_for_pose_stack(
        self, pose_stack: Any, pbt: Optional[Any] = None, *, bonded_path_length: Any = None
    ) -> _LJLKState:
        """Per-atom parameters and count-pair separations of ``pose_stack``.

        ``bonded_path_length`` replaces the ``[P, N, N]`` count-pair matrix
        in the returned state. A caller that takes the separations of its
        own pair list from elsewhere passes a placeholder and skips the
        O(N²) build.
        """
        if pbt is None:
            pbt = pose_stack.packed_block_types

        global_params = LJLKGlobal.from_database(
            self.param_db.scoring.ljlk, soft_rep=self.soft_repulsive
        )

        index = get_pose_atom_index(pose_stack, pbt)[1:]
        of_palette = palette_parameters(pbt, self.param_db)
        tables = (of_palette[name] for name in _PALETTE_FIELDS)

        (
            lj_radius,
            lj_wdepth,
            is_donor,
            is_acceptor,
            is_hydroxyl,
            is_polarh,
            lk_volume,
            lk_dgfree,
            lk_lambda,
            is_carbon_lk,
            atom_is_real,
        ) = map(as_jnp, _ljlk_pose_palette(np, *index, *map(np.asarray, tables)))

        if bonded_path_length is None:
            rosetta_typed = self.param_db.scoring.genbonded.rosetta_typed
            plain = pairwise_bonded_path_length(pose_stack, pbt)
            bonded_path_length = with_ligand_count_pair(pose_stack, pbt, rosetta_typed, plain)
            if bonded_path_length is not plain:
                # A pose with ligand-typed atoms: their distances inside a
                # block and to its connection atoms come from the table
                # tmol's LJ and LK kernels read.
                bonded_path_length = with_ligand_count_pair(
                    pose_stack,
                    pbt,
                    rosetta_typed,
                    pairwise_bonded_path_length(
                        pose_stack, pbt, table=ligand_path_table(pbt, rosetta_typed)
                    ),
                )

        # Optional cell-list construction. The state fields stay
        # ``None`` for the dense path so the pytree has no extra leaves
        # (see ``_LJLKState``); for the fast path they are built here once,
        # using the (static) real-atom mask and the pose-stack coords.
        neighbor_idx = None
        neighbor_mask = None
        bpl_neighbor = None
        edge_i = None
        edge_j = None
        edge_bpl = None
        if self.use_neighbor_list:
            cutoff = (
                self.neighbor_list_cutoff
                if self.neighbor_list_cutoff is not None
                else float(self.param_db.scoring.ljlk.global_parameters.max_dis)
            )
            nbr_idx, _n_nbrs, nbr_mask = build_cell_list(
                pose_stack.coords,
                cutoff=cutoff,
                atom_is_real=np.asarray(atom_is_real),
                half_list=True,
            )
            # Compress the [P, N, N] bonded_path_length matrix down to
            # the [P, N, max_nbr] layout used by the hot loop. This is
            # done once, outside jit, so no full dense int32 pair tensor
            # is materialised inside the traced evaluation.
            bpl_neighbor = gather_pair_matrix(bonded_path_length, nbr_idx)
            neighbor_idx = nbr_idx
            neighbor_mask = nbr_mask
            # Padding-free edge list for the single-template case (P == 1): the
            # batched coords_override path reuses one state, so topology is fixed
            # and the padded [N, max_nbr] layout collapses to a flat [E] list of
            # real edges. Multi-pose stacks keep the per-pose dense path.
            if pose_stack.coords.shape[0] == 1:
                m0 = np.asarray(nbr_mask)[0] & np.asarray(atom_is_real)[0][:, None]
                ii, kk = np.nonzero(m0)
                edge_i = jnp.asarray(ii.astype(np.int32))
                edge_j = jnp.asarray(np.asarray(nbr_idx)[0][ii, kk].astype(np.int32))
                edge_bpl = jnp.asarray(np.asarray(bpl_neighbor)[0][ii, kk])

        return _LJLKState(
            lj_radius=lj_radius,
            lj_wdepth=lj_wdepth,
            is_donor=is_donor,
            is_acceptor=is_acceptor,
            is_hydroxyl=is_hydroxyl,
            is_polarh=is_polarh,
            lk_volume=lk_volume,
            lk_dgfree=lk_dgfree,
            lk_lambda=lk_lambda,
            is_carbon_lk=is_carbon_lk,
            atom_is_real=atom_is_real,
            bonded_path_length=bonded_path_length,
            global_lj_hbond_dis=global_params.lj_hbond_dis,
            global_lj_hbond_OH_donor_dis=global_params.lj_hbond_OH_donor_dis,
            global_lj_hbond_hdis=global_params.lj_hbond_hdis,
            global_max_dis=global_params.max_dis,
            global_lj_dlin_sigma_factor=global_params.lj_dlin_sigma_factor,
            neighbor_idx=neighbor_idx,
            neighbor_mask=neighbor_mask,
            bpl_neighbor=bpl_neighbor,
            edge_i=edge_i,
            edge_j=edge_j,
            edge_bpl=edge_bpl,
        )

    def __call__(
        self,
        pose_stack: Any,
        term_state: _LJLKState,
        coords_override: Optional[jax.Array] = None,
    ) -> dict:
        coords = coords_override if coords_override is not None else pose_stack.coords
        # coords: [P, N, 3]
        if self.use_neighbor_list and term_state.edge_i is not None:
            return self._call_edge_list(coords, term_state)
        if self.use_neighbor_list and term_state.neighbor_idx is not None:
            return self._call_neighbor_list(coords, term_state)

        # Build pairwise distance matrix [P, N, N].
        # NaN-safe distance computation: the gradient of ``jnp.linalg.norm``
        # is ``diff/|diff|`` which is ``0/0`` at the diagonal. Use the
        # double-where trick so sqrt sees only positive inputs and the
        # downstream branch gets a safe constant.
        diff = coords[:, :, None, :] - coords[:, None, :, :]
        dist_sq = jnp.sum(diff * diff, axis=-1)
        safe = dist_sq > 1e-6
        dist = jnp.where(
            safe,
            jnp.sqrt(jnp.where(safe, dist_sq, 1.0)),
            0.1,
        )

        # Build per-pair parameter views using broadcasting:
        # i_params: [P, N, 1, ...]   j_params: [P, 1, N, ...]
        def _as_i(arr):
            return arr[:, :, None]

        def _as_j(arr):
            return arr[:, None, :]

        s = term_state
        i_params, j_params = _side(s, _as_i), _side(s, _as_j)

        class _G:
            lj_hbond_dis = s.global_lj_hbond_dis
            lj_hbond_OH_donor_dis = s.global_lj_hbond_OH_donor_dis
            lj_hbond_hdis = s.global_lj_hbond_hdis
            max_dis = s.global_max_dis
            lj_dlin_sigma_factor = s.global_lj_dlin_sigma_factor

        Vatr, Vrep = lj_atr_rep(
            dist,
            s.bonded_path_length,
            i_params,
            j_params,
            _G,
            soft_core_cap=self.soft_core_rep_cap,
        )
        Vlk = lk_isotropic_pair(dist, s.bonded_path_length, i_params, j_params, _G)

        # Mask: real-atom-pairs, upper triangle only (avoid double-count).
        real_pair = s.atom_is_real[:, :, None] & s.atom_is_real[:, None, :]
        iu = jnp.triu(jnp.ones(dist.shape[-2:], dtype=bool), k=1)[None]
        mask = real_pair & iu

        Vatr = jnp.where(mask, Vatr, 0.0).sum(axis=(-1, -2))
        Vrep = jnp.where(mask, Vrep, 0.0).sum(axis=(-1, -2))
        Vlk = jnp.where(mask, Vlk, 0.0).sum(axis=(-1, -2))

        return {
            ScoreType.fa_ljatr: Vatr,
            ScoreType.fa_ljrep: Vrep,
            ScoreType.fa_lk: Vlk,
        }

    # ------------------------------------------------------------------ #
    # Edge-list fast path (padding-free; single-template P==1)           #
    # ------------------------------------------------------------------ #

    def _call_edge_list(self, coords: jax.Array, s: _LJLKState) -> dict:
        """Evaluate LJ/LK over a flat, padding-free ``[E]`` edge list.

        Same math as :meth:`_call_neighbor_list`, over a flat list of the
        real ``(i, j)`` edges built once at setup. The list holds no padded
        slots, and the backward pass of its gather is a segment gather.
        """
        ei, ej = s.edge_i, s.edge_j  # [E]
        ci = coords[:, ei, :]  # [P, E, 3]
        cj = coords[:, ej, :]
        diff = ci - cj
        d2 = jnp.sum(diff * diff, axis=-1)
        safe = d2 > 1e-6
        dist = jnp.where(safe, jnp.sqrt(jnp.where(safe, d2, 1.0)), 0.1)  # [P, E]

        i_params = _side(s, lambda a: a[:, ei])
        j_params = _side(s, lambda a: a[:, ej])

        class _G:
            lj_hbond_dis = s.global_lj_hbond_dis
            lj_hbond_OH_donor_dis = s.global_lj_hbond_OH_donor_dis
            lj_hbond_hdis = s.global_lj_hbond_hdis
            max_dis = s.global_max_dis
            lj_dlin_sigma_factor = s.global_lj_dlin_sigma_factor

        bpl = s.edge_bpl[None]  # [1, E] broadcasts over the pose axis
        Vatr, Vrep = lj_atr_rep(
            dist,
            bpl,
            i_params,
            j_params,
            _G,
            soft_core_cap=self.soft_core_rep_cap,
        )
        Vlk = lk_isotropic_pair(dist, bpl, i_params, j_params, _G)
        # No mask needed: the edge list holds only real (i < j) pairs.
        return {
            ScoreType.fa_ljatr: Vatr.sum(axis=-1),
            ScoreType.fa_ljrep: Vrep.sum(axis=-1),
            ScoreType.fa_lk: Vlk.sum(axis=-1),
        }

    # ------------------------------------------------------------------ #
    # Cell-list fast path                                                #
    # ------------------------------------------------------------------ #

    def _call_neighbor_list(self, coords: jax.Array, term_state: _LJLKState) -> dict:
        """Evaluate LJ/LK using the precomputed half-list of neighbours.

        Never materialises the ``[P, N, N]`` distance / parameter /
        bonded-path-length tensors that the dense path builds. Instead
        it gathers ``[P, N, max_nbr]`` slices of each per-atom quantity
        along the neighbour axis and evaluates the same
        ``lj_atr_rep`` / ``lk_isotropic_pair`` potentials on them.

        The cell list is a *half*-list (``j > i``) built once in
        :meth:`setup_for_pose_stack`, which means the downstream sum
        already avoids double-counting - mirrors the
        ``jnp.triu(..., k=1)`` mask used by the dense path.
        """
        s = term_state
        nbr_idx = s.neighbor_idx  # [P, N, max_nbr] int32
        nbr_mask = s.neighbor_mask  # [P, N, max_nbr] bool

        # Gather coords along the neighbour axis to form per-pair
        # distances without a [P, N, N] intermediate. [P, N, max_nbr, 3].
        coords_j = _take_3d(coords, nbr_idx)
        coords_i = coords[:, :, None, :]

        diff = coords_i - coords_j  # [P, N, max_nbr, 3]
        dist_sq = jnp.sum(diff * diff, axis=-1)  # [P, N, max_nbr]
        # NaN-safe sqrt (padding slots may have zero distance because
        # their nbr index is 0). The mask nulls them out of the sum.
        safe = dist_sq > 1e-6
        dist = jnp.where(
            safe,
            jnp.sqrt(jnp.where(safe, dist_sq, 1.0)),
            0.1,
        )

        # Gather per-atom parameters along the neighbour axis. ``_as_i``
        # broadcasts i-side params across the neighbour axis; ``_as_j``
        # picks the j-side parameter *at the neighbour index*. All
        # outputs end up shape [P, N, max_nbr].
        def _as_i(a):
            return a[:, :, None]

        def _as_j(a):
            return _take_2d(a, nbr_idx)

        i_params, j_params = _side(s, _as_i), _side(s, _as_j)

        class _G:
            lj_hbond_dis = s.global_lj_hbond_dis
            lj_hbond_OH_donor_dis = s.global_lj_hbond_OH_donor_dis
            lj_hbond_hdis = s.global_lj_hbond_hdis
            max_dis = s.global_max_dis
            lj_dlin_sigma_factor = s.global_lj_dlin_sigma_factor

        # ``bpl_neighbor`` was gathered host-side in setup so the
        # count-pair weight is already in the neighbour layout.
        Vatr, Vrep = lj_atr_rep(
            dist,
            s.bpl_neighbor,
            i_params,
            j_params,
            _G,
            soft_core_cap=self.soft_core_rep_cap,
        )
        Vlk = lk_isotropic_pair(dist, s.bpl_neighbor, i_params, j_params, _G)

        # Mask out padded neighbour slots and pair-where-either-atom-is-padding.
        # The cell-list builder already excluded padded atoms on the ``i`` side,
        # and padded ``i`` rows are zeroed here too, for lists
        # built over all [P, N] rows regardless of realness.
        real_i = s.atom_is_real[:, :, None]
        mask = nbr_mask & real_i

        Vatr = jnp.where(mask, Vatr, 0.0).sum(axis=(-1, -2))
        Vrep = jnp.where(mask, Vrep, 0.0).sum(axis=(-1, -2))
        Vlk = jnp.where(mask, Vlk, 0.0).sum(axis=(-1, -2))

        return {
            ScoreType.fa_ljatr: Vatr,
            ScoreType.fa_ljrep: Vrep,
            ScoreType.fa_lk: Vlk,
        }


__all__ = ["LJLKEnergyTerm"]
