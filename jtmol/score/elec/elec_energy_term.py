"""Whole-pose electrostatics scoring term.

Port of :mod:`tmol.score.elec.elec_energy_term` to pure JAX. Unlike
the upstream C++/CUDA implementation, which uses tiled shared-memory
kernels, this term expresses the pairwise sum as a dense
``[max_n_atoms, max_n_atoms]`` reduction, or as a sum over a neighbour
list when ``use_neighbor_list`` is set. Both are ``jit`` / ``vmap``-safe.

The term produces one score channel --
:attr:`jtmol.score.score_types.ScoreType.fa_elec` -- and stores all
per-type setup on the packed-block-types instance so repeated
evaluation of the same pose does no extra work.

Setup pipeline (done once on the host, using numpy):

1. Build :class:`ElecGlobalParams` from the database.
2. Per block type: compute partial charges (length ``n_atoms``) and
   the count-pair representative remapping ``repr[j]``.
3. Per block type: ``inter_repr_path_distance[a, b] =
   path_distance[a, repr[b]]`` and
   ``intra_repr_path_distance[a, b] = path_distance[repr[a],
   repr[b]]``. These mirror upstream's
   ``elec_{inter,intra}_repr_path_distance``.
4. Stack those per-type arrays over the packed-block-types palette.

Scoring (pure JAX, ``jit``-safe):

1. Gather per-atom charges ``[P, N]`` from the palette tables.
2. Compute a ``[P, N, N]`` pair distance matrix from coords.
3. Compute a ``[P, N, N]`` chemical-bond path-length matrix by
   combining the intra-residue path distances and the inter-residue
   ``inter_block_bondsep`` -- see :func:`pair_bonded_path_length`.
4. Call :func:`elec_pair` element-wise, mask the diagonal and the
   lower triangle (so each pair contributes once), and sum per pose.
"""

from __future__ import annotations

from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.score.common.count_pair import (
    pair_bonded_path_length_direct,
    with_ligand_count_pair,
    get_pose_atom_index,
)
from jtmol.score.common.neighbor_list import (
    _take_2d,
    _take_3d,
    build_cell_list,
    gather_pair_matrix,
)
from jtmol.score.elec.params import (
    ElecGlobalParams,
    atom_charges_for_pose_stack,
    elec_global_params_from_database,
    palette_tables,
)
from jtmol.score.elec.potentials import elec_pair
from jtmol.score.energy_term import EnergyTerm
from jtmol.score.score_types import ScoreType
from jtmol.types import as_jnp, pytree_dataclass


# --------------------------------------------------------------------- #
# Per-atom-pair scoring                                                  #
# --------------------------------------------------------------------- #


def pair_bonded_path_length(pose_stack: Any, packed_block_types: Any, elec_db: Any) -> jax.Array:
    """Compute the ``[n_poses, max_n_atoms_per_pose, max_n_atoms_per_pose]``
    matrix of bonded path lengths.

    Thin wrapper around the jitted
    :func:`~jtmol.score.common.count_pair.pair_bonded_path_length_direct`
    - which implements the same no-APSP elec path-length logic (use
    ``inter_block_bondsep`` for the 1-hop connection link, and the
    rep-remapped per-BT tables for each atom's distance to the block's
    connection atom). Pure JAX on-device, so repeated setup calls for
    equivalently-shaped PoseStacks amortise the initial XLA compile.
    """
    _, intra, inter = palette_tables(packed_block_types, elec_db)
    return pair_bonded_path_length_direct(pose_stack, packed_block_types, intra, inter)


# --------------------------------------------------------------------- #
# Pairwise energy (JAX, ``jit``-safe)                                    #
# --------------------------------------------------------------------- #


def _pairwise_distance(coords: jax.Array) -> jax.Array:
    """Return the ``[P, N, N]`` Euclidean distance matrix for ``coords``.

    Uses the "double-where" idiom so ``jnp.sqrt`` never sees a zero input
    under autograd. Its gradient is ``1 / (2 sqrt(x))`` which is ``inf``
    at ``x == 0``; the outer ``where`` would then multiply ``inf * 0``
    producing ``NaN`` in the cotangent. Masking the square first with a
    safe constant avoids that.
    """
    diff = coords[:, :, None, :] - coords[:, None, :, :]
    dist_sq = jnp.sum(diff * diff, axis=-1)
    safe = dist_sq > 1e-6
    dist = jnp.where(
        safe,
        jnp.sqrt(jnp.where(safe, dist_sq, 1.0)),
        1.0,
    )
    return dist


def _atom_is_real_mask(pose_stack: Any, packed_block_types: Any) -> jax.Array:
    """Boolean ``[P, N]`` mask of real (non-padding) atoms.

    Computed on the host, where nothing is compiled for the pose's shapes.
    """
    return as_jnp(get_pose_atom_index(pose_stack, packed_block_types)[2])


# --------------------------------------------------------------------- #
# The EnergyTerm-facing class                                            #
# --------------------------------------------------------------------- #


@pytree_dataclass
class _ElecState:
    """Per-pose-stack precomputed elec state.

    All arrays are shaped to pose-atom layout (``[P, N]`` or
    ``[P, N, N]``). The :class:`ElecGlobalParams` pytree is carried
    alongside so the hot path is fully pure.
    """

    # [P, N] float32 partial charges, zero at padding slots.
    charges: jax.Array
    # [P, N, N] int32 bonded path length, the maximum count-pair separation
    # for cross-block pairs that can't be reached within the cutoff.
    bonded_path_length: jax.Array
    # [P, N] bool real-atom mask.
    atom_is_real: jax.Array

    # ElecGlobalParams scalars (kept as jax arrays so the state is a
    # flat pytree).
    D: jax.Array
    D0: jax.Array
    S: jax.Array
    min_dis: jax.Array
    max_dis: jax.Array

    # Optional cell-list state (populated only when use_neighbor_list=True).
    # neighbor_idx       : [P, N, max_nbr] int32 (half-list; j > i)
    # neighbor_mask      : [P, N, max_nbr] bool
    # bpl_neighbor       : [P, N, max_nbr] int32 (gathered bonded-path-length)
    neighbor_idx: Any = None
    neighbor_mask: Any = None
    bpl_neighbor: Any = None

    # Padding-free half edge list (single-template P==1 fast path).
    edge_i: Any = None
    edge_j: Any = None
    edge_bpl: Any = None


class ElecEnergyTerm(EnergyTerm):
    """Whole-pose electrostatics energy term.

    Provides :attr:`ScoreType.fa_elec`. The hot path is pure JAX and
    differentiable in the coordinates -- safe under ``jit`` / ``grad``
    / ``vmap``.

    :meth:`setup_for_pose_stack` walks each block type on the host to
    gather per-atom partial charges and the count-pair bonded
    path-length matrix, then returns a :class:`_ElecState` pytree that
    is threaded into :meth:`__call__`.
    """

    def __init__(
        self,
        param_db: Any,
        use_neighbor_list: bool = False,
        # 6.0 by default to match LJLK's cutoff; elec's actual max_dis is
        # 5.5 in the default params, but the extra 0.5 A of neighbours just
        # contribute E=0 inside the switch function. Same flag value across
        # terms also lets sfxn-level toggling be one number.
        neighbor_list_cutoff: float = 6.0,
    ):
        super().__init__(param_db)
        self.elec_db = param_db.scoring.elec
        self.global_params: ElecGlobalParams = elec_global_params_from_database(self.elec_db)
        self.use_neighbor_list = bool(use_neighbor_list)
        self.neighbor_list_cutoff = float(neighbor_list_cutoff)

    def score_types_provided(self) -> list[ScoreType]:
        return [ScoreType.fa_elec]

    # ---- setup ------------------------------------------------------

    def setup_for_pose_stack(
        self, pose_stack: Any, pbt: Optional[Any] = None, *, bonded_path_length: Any = None
    ) -> _ElecState:
        """Precompute per-pose charges + path-length matrix + atom mask.

        Returns a :class:`_ElecState` pytree. The setup is conformation-
        independent -- it depends only on the block types laid out on
        the pose, not on the coordinates -- so it can be reused across
        a trajectory of ``coords_override`` values.

        ``bonded_path_length`` replaces the ``[P, N, N]`` count-pair matrix
        in the returned state. A caller that takes the separations of its
        own pair list from elsewhere passes a placeholder and skips the
        O(N²) build.
        """
        if pbt is None:
            pbt = pose_stack.packed_block_types
        charges = atom_charges_for_pose_stack(pose_stack, pbt, self.elec_db)
        bpl = bonded_path_length
        if bpl is None:
            bpl = pair_bonded_path_length(pose_stack, pbt, self.elec_db)
            bpl = with_ligand_count_pair(
                pose_stack, pbt, self.param_db.scoring.genbonded.rosetta_typed, bpl
            )
        mask = _atom_is_real_mask(pose_stack, pbt)

        gp = self.global_params

        bpl_jax = jnp.asarray(bpl, dtype=jnp.int32)
        mask_jax = jnp.asarray(mask, dtype=bool)

        # Optional cell-list construction (mirror the LJLK pattern). State
        # stays None on the dense path so the pytree has no extra leaves.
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
                atom_is_real=np.asarray(mask),
                half_list=True,
            )
            bpl_neighbor = gather_pair_matrix(bpl_jax, nbr_idx)
            neighbor_idx = nbr_idx
            neighbor_mask = nbr_mask
            # Padding-free half edge list for the single-template case (P == 1).
            if pose_stack.coords.shape[0] == 1:
                m0 = np.asarray(nbr_mask)[0] & np.asarray(mask_jax)[0][:, None]
                ii, kk = np.nonzero(m0)
                edge_i = jnp.asarray(ii.astype(np.int32))
                edge_j = jnp.asarray(np.asarray(nbr_idx)[0][ii, kk].astype(np.int32))
                edge_bpl = jnp.asarray(np.asarray(bpl_neighbor)[0][ii, kk])

        return _ElecState(
            charges=jnp.asarray(charges, dtype=jnp.float32),
            bonded_path_length=bpl_jax,
            atom_is_real=mask_jax,
            D=jnp.asarray(gp.D, dtype=jnp.float32),
            D0=jnp.asarray(gp.D0, dtype=jnp.float32),
            S=jnp.asarray(gp.S, dtype=jnp.float32),
            min_dis=jnp.asarray(gp.min_dis, dtype=jnp.float32),
            max_dis=jnp.asarray(gp.max_dis, dtype=jnp.float32),
            neighbor_idx=neighbor_idx,
            neighbor_mask=neighbor_mask,
            bpl_neighbor=bpl_neighbor,
            edge_i=edge_i,
            edge_j=edge_j,
            edge_bpl=edge_bpl,
        )

    # ---- scoring ----------------------------------------------------

    def __call__(
        self,
        pose_stack: Any,
        term_state: _ElecState,
        coords_override: Optional[jax.Array] = None,
    ) -> dict[ScoreType, jax.Array]:
        """Return ``{ScoreType.fa_elec: [P]}`` for the given pose stack.

        If ``coords_override`` is supplied, it replaces
        ``pose_stack.coords`` for this evaluation -- used by the
        minimizer so ``jax.grad(fn)(coords)`` can trace cleanly without
        rebuilding a :class:`PoseStack` around the candidate array.
        """

        coords = coords_override if coords_override is not None else pose_stack.coords

        if self.use_neighbor_list and term_state.edge_i is not None:
            return self._call_edge_list(coords, term_state)
        if self.use_neighbor_list and term_state.neighbor_idx is not None:
            return self._call_neighbor_list(coords, term_state)

        # NaN-safe pairwise distances (double-where on the inside of sqrt).
        dist = _pairwise_distance(coords)  # [P, N, N]

        # elec_pair is agnostic to how global_params is presented; the
        # state just needs D / D0 / S / min_dis / max_dis fields, which
        # :class:`_ElecState` exposes directly.
        e_i = term_state.charges[:, :, None]
        e_j = term_state.charges[:, None, :]
        E_pair = elec_pair(dist, e_i, e_j, term_state.bonded_path_length, term_state)

        # Mask: upper triangle (each pair once) with both atoms real.
        n = dist.shape[-1]
        iu = jnp.arange(n)[:, None] < jnp.arange(n)[None, :]
        realm = term_state.atom_is_real[:, :, None] & term_state.atom_is_real[:, None, :]
        mask = iu[None, :, :] & realm
        # Masked zero must match ``E_pair``'s dtype, not be pinned to
        # float32; otherwise a float64 caller (gradchecks) silently
        # loses precision when the where-broadcast promotes ``E_pair``
        # down to float32 on the masked path.
        E_pair = jnp.where(mask, E_pair, jnp.asarray(0.0, dtype=E_pair.dtype))

        # Preserve the working precision rather than casting back to
        # float32. Callers that feed float32 coords get float32
        # scores; gradcheck callers feed float64 and
        # get float64 out, which is what the FD loop needs to avoid
        # ~1e-3 truncation noise on ``dE/dx ~ O(1)``.
        score = jnp.sum(E_pair, axis=(-1, -2))
        return {ScoreType.fa_elec: score}

    def _call_edge_list(self, coords: jax.Array, s: _ElecState) -> dict[ScoreType, jax.Array]:
        """Edge-list variant of :meth:`_call_neighbor_list`: the same
        ``elec_pair`` math over a flat, padding-free ``[E]`` half edge list
        built once at setup (no ``[P, N, max_nbr]`` intermediate, no mask)."""
        ei, ej = s.edge_i, s.edge_j
        ci = coords[:, ei, :]  # [P, E, 3]
        cj = coords[:, ej, :]
        diff = ci - cj
        d2 = jnp.sum(diff * diff, axis=-1)
        safe = d2 > 1e-6
        dist = jnp.where(safe, jnp.sqrt(jnp.where(safe, d2, 1.0)), 0.1)  # [P, E]
        e_i = s.charges[:, ei]  # [P, E]
        e_j = s.charges[:, ej]
        E_pair = elec_pair(dist, e_i, e_j, s.edge_bpl[None], s)  # [P, E]
        return {ScoreType.fa_elec: jnp.sum(E_pair, axis=-1)}

    def _call_neighbor_list(
        self, coords: jax.Array, term_state: _ElecState
    ) -> dict[ScoreType, jax.Array]:
        """NL variant of :meth:`__call__`.

        Mirrors the LJLK NL gather pattern: per-atom charges and bonded-
        path-length are gathered along the precomputed half-list axis,
        the same ``elec_pair`` element-wise function evaluates pair
        energies on the ``[P, N, max_nbr]`` layout, padded slots are
        masked out, and the sum runs over the trailing two axes.
        """
        s = term_state
        nbr_idx = s.neighbor_idx  # [P, N, max_nbr] int32
        nbr_mask = s.neighbor_mask  # [P, N, max_nbr] bool

        # Pair distances along the neighbour axis without a [P, N, N] tensor.
        coords_j = _take_3d(coords, nbr_idx)
        coords_i = coords[:, :, None, :]
        diff = coords_i - coords_j
        dist_sq = jnp.sum(diff * diff, axis=-1)  # [P, N, max_nbr]
        safe = dist_sq > 1e-6
        dist = jnp.where(safe, jnp.sqrt(jnp.where(safe, dist_sq, 1.0)), 0.1)

        # Gather charges along the neighbour axis. e_i broadcasts the
        # i-side charge across max_nbr; e_j picks the j-side charge at
        # nbr_idx.
        e_i = s.charges[:, :, None]  # [P, N, 1]
        e_j = _take_2d(s.charges, nbr_idx)  # [P, N, max_nbr]

        # bpl_neighbor was gathered host-side in setup and goes
        # straight to ``elec_pair`` at the NL layout.
        E_pair = elec_pair(dist, e_i, e_j, s.bpl_neighbor, s)

        # Mask out padded neighbour slots and real-atom rows. The cell
        # list is already a half-list (j > i), so no triu mask needed
        # here -- mirrors LJLK.
        real_i = s.atom_is_real[:, :, None]
        mask = nbr_mask & real_i
        E_pair = jnp.where(mask, E_pair, jnp.asarray(0.0, dtype=E_pair.dtype))

        score = jnp.sum(E_pair, axis=(-1, -2))
        return {ScoreType.fa_elec: score}


__all__ = [
    "ElecEnergyTerm",
    "pair_bonded_path_length",
]
