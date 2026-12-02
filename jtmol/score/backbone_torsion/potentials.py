"""Low-level JAX potentials for backbone-torsion scoring.

Pure JAX port of the C++ kernels in
``tmol/score/backbone_torsion/potentials/potentials.hh``.

Ramachandran is a 2-D degree-3 periodic B-spline interpolation of the
pre-filtered coefficient grid ``[n_aa, n_phi, n_psi]`` (10-degree spacing,
36x36), as upstream evaluates it. The coefficients are prefiltered once per
database load in :class:`jtmol.score.backbone_torsion.rama.RamaDatabaseAccess`
with :func:`jtmol.score.dunbrack.potentials.bspline3_coeffs_for_2d_table`,
and :func:`bicubic_bspline_interp`, the evaluation primitive shared with the
omega term, evaluates the B-spline at the fractional ``(phi, psi)`` grid index.
"""

from __future__ import annotations

import jax.numpy as jnp

from jtmol.numeric.bspline import spline_at
from jtmol.types import Array


def bicubic_bspline_interp(
    coeffs: Array,
    phi: Array,
    psi: Array,
    bbstart: Array,
    bbstep: Array,
    lead: tuple = (),
) -> Array:
    """Evaluate a 2-D periodic degree-3 B-spline at ``(phi, psi)``.

    This is the evaluation half of the Thévenaz-Blu-Unser B-spline
    algorithm: the input ``coeffs`` is the coefficient grid produced
    by a separable pair of causal / anti-causal IIR filters on the
    original samples (via
    :func:`jtmol.score.dunbrack.potentials.bspline3_coeffs_for_2d_table`).
    A 4x4 window is then looked up and weighted by the 4 cubic B-spline
    basis functions in each axis, exactly as upstream tmol's
    ``ndspline<2, 3>::interpolate`` does.

    Parameters
    ----------
    coeffs
        ``float[n_phi, n_psi]`` pre-filtered B-spline coefficients
        (periodic). Same shape as the original sample grid.
    phi, psi
        Scalar dihedral angles (radians). Any convention works as long
        as ``(phi - bbstart) / bbstep`` lands inside the
        periodic grid.
    bbstart, bbstep
        ``float[2]`` axis start and step (radians).
    lead
        Integer indices of leading axes of ``coeffs`` that pick the grid out
        of a table of several.

    Returns
    -------
    jnp.ndarray
        Scalar interpolated value. Differentiable in ``(phi, psi)``.
    """
    # Fractional grid indices. The angle's relation to bbstart modulo
    # 2*pi does not matter: the B-spline evaluator below wraps the
    # gather indices modulo the grid shape, so any real-valued
    # ``phi_idx`` / ``psi_idx`` produces the same periodic answer.
    phi_idx = (phi - bbstart[0]) / bbstep[0]
    psi_idx = (psi - bbstart[1]) / bbstep[1]
    return spline_at(coeffs, (phi_idx, psi_idx), 3, lead)


def rama_potential(
    phi: Array,
    psi: Array,
    aa_type: Array,
    rama_coeffs: Array,
    bbstart: Array,
    bbstep: Array,
) -> Array:
    """Per-residue Rama energy: bicubic B-spline interpolation of the AA grid.

    Parameters
    ----------
    phi, psi
        Scalar dihedral angles (radians).
    aa_type
        Int index into the first axis of ``rama_coeffs``
        (``[n_aa, n_phi, n_psi]``). If negative, the potential returns
        0 - used to mask residue types without a tabulated Rama table
        (e.g. non-canonical residues).
    rama_coeffs
        ``float[n_aa, n_phi, n_psi]`` B-spline coefficient grid
        (produced by prefiltering the original energy tables - see
        :class:`jtmol.score.backbone_torsion.rama.RamaDatabaseAccess`).
    bbstart, bbstep
        Per-table axis start and step. Both are ``float[2]``; shared
        across all AAs in the typical upstream data.

    Returns
    -------
    jnp.ndarray
        Scalar energy (kcal/mol in the canonical tmol tables).
    """
    # Safe gather: clamp the AA index so no read is OOB even when the
    # caller passes -1 for "no table". A mask is applied below.
    safe_idx = jnp.where(aa_type >= 0, aa_type, 0)
    val = bicubic_bspline_interp(rama_coeffs, phi, psi, bbstart, bbstep, lead=(safe_idx,))
    mask = (aa_type >= 0).astype(val.dtype)
    return val * mask


__all__ = [
    "bicubic_bspline_interp",
    "rama_potential",
]
