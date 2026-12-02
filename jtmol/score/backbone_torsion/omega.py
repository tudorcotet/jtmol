"""Backbone-dependent omega scoring in pure JAX.

Upstream tmol's omega term evaluates a Gaussian log-probability on
``omega`` centered at a backbone-dependent mean ``mu(phi, psi)`` with
standard deviation ``sigma(phi, psi)`` - both evaluated with a
degree-3 periodic B-spline over 2-D tables indexed by residue type.
Per-residue the energy is

    V = log(sigma / 6) + offset^2 / (2 * sigma^2),

where ``offset = omega_deg - mu`` (wrapped to ``[-180, 180]``) and
both ``mu`` and ``sigma`` are stored in degrees. All arithmetic is
performed *after* interpolation, so the two B-splined channels are the
raw ``mu`` / ``sigma`` grids, not any composite like
``1 / (2 * sigma^2)`` - that keeps the result bit-for-bit compatible
with the upstream kernel.

The cis branch: upstream falls back to a simple non-bb-dep harmonic
``K * omega_rad^2`` with ``K = 32.8 kcal/mol/rad^2`` whenever
``|omega| < pi/2``. This module does the same.

It provides:

* :func:`omega_score` - scalar evaluator that accepts a packed
  parameter pytree.
* :class:`OmegaBBDepDatabaseAccess` - helper that wraps
  :class:`~jtmol.database.scoring.omega_bbdep.OmegaBBDepDatabase` and
  produces the pre-filtered coefficient tables.

The packed ``OmegaParams`` object is the single argument
:func:`omega_score` expects; this keeps its signature compatible with
per-residue :func:`jax.vmap` dispatch in the whole-pose energy term.
"""

from __future__ import annotations


import jax
import jax.numpy as jnp
import numpy as np

from jtmol.score.dunbrack.potentials import bspline3_coeffs_for_2d_table
from jtmol.database.scoring.omega_bbdep import OmegaBBDepDatabase
from jtmol.score.backbone_torsion.potentials import bicubic_bspline_interp
from jtmol.score.backbone_torsion.rama import lookup_table_indices
from jtmol.types import Array, as_jnp, pytree_dataclass


# Upstream hard-codes the cis-omega spring constant to
# ``omega_V_dV(omega_coords, 32.8)`` (see
# ``tmol/score/backbone_torsion/potentials/backbone_torsion_pose_score.impl.hh``).
# Units: kcal/mol/rad^2.
_CIS_OMEGA_K = 32.8


@pytree_dataclass
class OmegaParams:
    """JAX-friendly packed omega_bbdep parameter set.

    ``k_table`` and ``omega0_table`` hold the pre-filtered B-spline
    coefficients of ``sigma(phi, psi)`` and ``mu(phi, psi)`` respectively,
    both in degrees as upstream stores them.

    Attributes
    ----------
    k_table
        ``float[n_aa, n_phi, n_psi]`` pre-filtered B-spline
        coefficients for the per-AA ``sigma(phi, psi)`` grid, in
        degrees.
    omega0_table
        ``float[n_aa, n_phi, n_psi]`` pre-filtered B-spline
        coefficients for the per-AA ``mu(phi, psi)`` grid, in degrees.
    bbstart
        ``float[2]`` axis start (radians).
    bbstep
        ``float[2]`` axis step (radians).
    """

    k_table: jax.Array
    omega0_table: jax.Array
    bbstart: jax.Array
    bbstep: jax.Array


def _wrap_offset_deg(offset_deg: Array) -> Array:
    """Wrap a degree offset into ``[-180, 180)``.

    Upstream only adjusts when ``offset < -180`` (mu is always near
    +180, so ``offset`` lives in ``[-360, +0]``). A generic two-sided
    wrap via mod is equivalent and avoids the data-dependent branch.
    """
    return jnp.mod(offset_deg + 180.0, 360.0) - 180.0


def omega_score(
    phi: Array,
    psi: Array,
    omega: Array,
    aa_type: Array,
    omega_params: OmegaParams,
) -> Array:
    """Scalar backbone-dependent omega energy.

    Matches upstream tmol's ``omega_bbdep_V_dV`` kernel:

    * If ``|omega| < pi/2`` (cis peptide), evaluate a non-bb-dep
      harmonic ``K * omega_rad^2`` with ``K = 32.8``.
    * Otherwise, interpolate ``mu(phi, psi)`` and ``sigma(phi, psi)``
      as degree-3 periodic B-splines, form ``offset_deg = omega_deg -
      mu`` (wrapped to ``[-180, 180]``), and return

          log(sigma / 6) + offset_deg^2 / (2 * sigma^2).

    All Gaussian arithmetic is in degrees - including the
    ``log(sigma/6)`` normalization - so the result matches upstream
    bit-for-bit.

    Parameters
    ----------
    phi, psi, omega
        Scalar JAX arrays (radians). Any dihedral convention works;
        ``phi``/``psi`` are wrapped to the table domain internally.
    aa_type
        Scalar integer index into the leading axis of the packed
        ``k_table`` / ``omega0_table``. Negative values zero the
        result (masks residues with no tabulated omega parameters).
    omega_params
        :class:`OmegaParams` bundle of pre-filtered tables + axis
        metadata.

    Returns
    -------
    jnp.ndarray
        Scalar energy. Zero when ``aa_type < 0``.
    """
    # Safe gather for negative aa_type sentinels; mask out at the end.
    safe_idx = jnp.where(aa_type >= 0, aa_type, 0)

    # Trans branch: bb-dep Gaussian. Interpolate the raw sigma/mu
    # grids (degrees) with a degree-3 B-spline, then compute the
    # Gaussian energy post-interp - same order of operations as
    # upstream's ``omega_bbdep_V_dV``.
    sigma_deg = bicubic_bspline_interp(
        omega_params.k_table, phi, psi, omega_params.bbstart, omega_params.bbstep, lead=(safe_idx,)
    )
    mu_deg = bicubic_bspline_interp(
        omega_params.omega0_table, phi, psi, omega_params.bbstart, omega_params.bbstep,
        lead=(safe_idx,),
    )  # fmt: skip

    # Guard against zero sigma arising from pathological B-spline
    # overshoot. 1e-6 is below any physical sigma seen in the shipped
    # tables (they bottom out around 3 degrees).
    sigma_safe = jnp.where(sigma_deg > 1e-6, sigma_deg, 1e-6)

    # Upstream: offset = omega_rad * 180/pi - mu_deg; then
    #   "if offset < -180: offset += 360"
    # since mu ~ +180 deg and omega_rad in [-pi, pi] => offset in
    # [-360, 0]. The wrap here is two-sided, which agrees on
    # the data-realisable range.
    omega_deg = omega * (180.0 / jnp.pi)
    offset_deg = _wrap_offset_deg(omega_deg - mu_deg)

    baseline = jnp.log(sigma_safe / 6.0)
    logprob = offset_deg * offset_deg / (2.0 * sigma_safe * sigma_safe)
    v_trans = baseline + logprob

    # Cis branch: non-bb-dep harmonic K * omega_rad^2 with K=32.8.
    # (omega is already in radians.)
    v_cis = _CIS_OMEGA_K * omega * omega

    # Pick the branch. The cis predicate matches upstream's
    # ``omegaang.V > -pi/2 && omegaang.V < pi/2``; evaluating both and
    # selecting is jit-friendly.
    half_pi = 0.5 * jnp.pi
    is_cis = jnp.logical_and(omega > -half_pi, omega < half_pi)
    energy = jnp.where(is_cis, v_cis, v_trans)

    mask = (aa_type >= 0).astype(energy.dtype)
    return energy * mask


class OmegaBBDepDatabaseAccess:
    """Pack an :class:`OmegaBBDepDatabase` into a JAX-ready
    :class:`OmegaParams`.

    Each table's ``mu(phi, psi)`` and ``sigma(phi, psi)`` grid (degrees)
    is pre-filtered into degree-3 periodic B-spline coefficients via
    :func:`~jtmol.score.dunbrack.potentials.bspline3_coeffs_for_2d_table`
    at load time. The harmonic spring constant and Gaussian normalization
    are computed at evaluation time from the interpolated values (matching
    upstream's order of operations).

    Attributes
    ----------
    params
        :class:`OmegaParams` pytree - feed directly to
        :func:`omega_score`.
    name_to_table_idx_2
        Table indices (non-prepro, prepro) by residue name, from
        :func:`~jtmol.score.backbone_torsion.rama.lookup_table_indices`.
        Mirrors upstream tmol's
        ``block_type_omega_table[bt][upper_nbr_is_pro]`` access pattern.
    """

    __slots__ = ("params", "name_to_table_idx_2")

    def __init__(self, omega_database: OmegaBBDepDatabase):
        tables, self.name_to_table_idx_2 = lookup_table_indices(
            omega_database.bbdep_omega_lookup, omega_database.bbdep_omega_tables
        )
        # mu and sigma ship in degrees and stay in degrees, so the
        # post-interpolation arithmetic matches upstream directly.
        mu_stacked = np.stack([np.asarray(t.mu, dtype=np.float32) for t in tables])
        sigma_stacked = np.stack([np.asarray(t.sigma, dtype=np.float32) for t in tables])
        # Avoid zero-sigma pathologies (none in the current tables, but the
        # bspline prefilter would blow up if one ever appeared).
        sigma_stacked = np.where(sigma_stacked > 1e-6, sigma_stacked, 1e-6)
        sigma_coeffs = bspline3_coeffs_for_2d_table(sigma_stacked)
        mu_coeffs = bspline3_coeffs_for_2d_table(mu_stacked)
        self.params = OmegaParams(
            k_table=as_jnp(sigma_coeffs),
            omega0_table=as_jnp(mu_coeffs),
            bbstart=as_jnp(np.asarray(tables[0].bbstart, dtype=np.float32)),
            bbstep=as_jnp(np.asarray(tables[0].bbstep, dtype=np.float32)),
        )


__all__ = [
    "OmegaBBDepDatabaseAccess",
    "OmegaParams",
    "omega_score",
]
