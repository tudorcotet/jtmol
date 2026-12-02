"""Vectorised hbond potentials in pure JAX.

Port of ``tmol/score/hbond/potentials/potentials.hh``. Each function
consumes 3-D coordinate arrays (leading batch axes preserved) plus a
*packed* polynomial-spec vector of length 15
``[c_a..c_k, x_lo, x_hi, y_lo, y_hi]`` - see :mod:`params` for the
convention and :class:`HBondPolynomials` for the full table.

The top-level entry point is :func:`hbond_pair_V`, which takes five
atomic positions plus all pair parameters and returns a scalar energy.
All helpers are pure and ``jit`` / ``vmap`` / ``grad`` friendly.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jtmol.score.common import (
    bound_poly,
    cos_interior_angle,
    dihedral_angle,
    distance,
    pt_interior_angle,
)
from jtmol.score.common.geom import _components, _sub
from jtmol.score.common.take import settled
from jtmol.score.hbond.params import (
    HYBRIDIZATION_RING,
    HYBRIDIZATION_SP2,
)


# --------------------------------------------------------------------- #
# Packed poly helpers                                                    #
# --------------------------------------------------------------------- #


def _eval_packed_poly(x, poly):
    """Evaluate a ``[15]``-packed polynomial at ``x``.

    ``poly = concatenate([coeffs(11), x_range(2), y_bound(2)])``.

    If every slot is zero (the sentinel for "no pair parameters for
    this (donor_type, acceptor_type)"), the result is 0, so the parameterless
    pair contributes nothing.

    The polynomial is evaluated at the precision of ``poly`` - upstream
    stores coefficients in ``double`` (``bound_poly<11, double>``) and
    promotes ``x`` to double inside the evaluation. Here ``x`` is cast
    to the dtype of ``poly`` (f64 per ``params.py``) so that coefficient
    precision isn't lost. Without the cast the energy of 1ubq drifts by
    ~0.45 kcal/mol - a degree-10 polynomial fit to ~10-digit YAML
    coefficients loses significant tail terms at f32.
    """
    coeffs = poly[..., :11]
    xrange = poly[..., 11:13]
    ybound = poly[..., 13:15]
    x_cast = x.astype(poly.dtype) if hasattr(x, "astype") else x
    val = bound_poly(x_cast, coeffs, xrange, ybound)
    # All-zeros poly -> zero. ``x_range[0] == x_range[1] == 0`` is a
    # clean sentinel (a genuine polynomial has xmax > xmin).
    is_empty = xrange[..., 1] <= xrange[..., 0]
    return jnp.where(is_empty, jnp.zeros_like(val), val)


# --------------------------------------------------------------------- #
# Individual components                                                  #
# --------------------------------------------------------------------- #


def AH_dist_V(A, H, poly):
    """A-H distance polynomial. ``A, H: [..., 3]``, ``poly: [..., 15]``."""
    d = distance(A, H)
    return _eval_packed_poly(settled(d), poly)


def AHD_angle_V(A, H, D, poly):
    """AHD angle polynomial (in angle space, not cos, matching the
    ``pt_interior_angle`` usage in ``potentials.hh``)."""
    ang = pt_interior_angle(A, H, D)
    return _eval_packed_poly(settled(ang), poly)


def _BAH_base(B, A, H, poly):
    """cos(BAH) polynomial evaluated at the cosine of the interior
    angle between the vectors ``AH`` and ``AB``. Used as the core of
    the sp2 / ring / sp3 BAH forms."""
    cos_t = cos_interior_angle(_sub(H, A), _sub(A, B))
    return _eval_packed_poly(settled(cos_t), poly)


def BAH_angle_V(B, B0, A, H, hybridization, poly, sp3_fade):
    """Hybridization-aware BAH angle term.

    * ``sp2``: evaluate against base atom ``B``.
    * ``ring``: evaluate against midpoint of B and B0.
    * ``sp3``: log-sum-exp of evaluations against B and B0 with
      temperature ``sp3_fade`` (soft-max fade in the upstream).

    The branching is done with ``jnp.where``, so hybridization can be a
    traced array. The base the first evaluation uses is selected, not its
    result, so every element evaluates the polynomial twice.
    """
    ring = hybridization == HYBRIDIZATION_RING
    b, b0 = _components(B), _components(B0)
    base = tuple(jnp.where(ring, 0.5 * (p + q), p) for p, q in zip(b, b0))
    v_b = _BAH_base(base, A, H, poly)
    v_b0 = _BAH_base(B0, A, H, poly)
    # sp3 branch (soft-max fade between evaluations against B and B0)
    # log(exp(a * f) + exp(b * f)) / f, as jax.scipy.special.logsumexp
    # computes it, with the two terms written out: a reduction over a
    # stacked axis of two ends the kernel an accelerator compiles it into.
    a, b = v_b * sp3_fade, v_b0 * sp3_fade
    top = jnp.maximum(a, b)
    top = jax.lax.stop_gradient(jnp.where(jnp.isfinite(top), top, 0.0))
    v_sp3 = (jnp.log(jnp.exp(a - top) + jnp.exp(b - top)) + top) / sp3_fade

    return jnp.where(ring | (hybridization == HYBRIDIZATION_SP2), v_b, v_sp3)


def _sp2chi_energy(ang, chi, d, m, l):
    """Analytic sp2 chi-angle penalty (Rosetta sp2_elec).

    Parameters
    ----------
    ang:
        B-A-H angle (radians).
    chi:
        B0-B-A-H dihedral (radians).
    d:
        ``hb_sp2_BAH180_rise``.
    m:
        ``hb_sp2_range_span``.
    l:
        ``hb_sp2_outer_width``.

    See :func:`sp2chi_energy_V` in the C++ reference - this is a
    branch-free ``jnp.where`` rewrite.
    """
    pi = jnp.pi
    H = 0.5 * (jnp.cos(2.0 * chi) + 1.0)

    # Region 1: ang > 2*pi/3
    F1 = 0.5 * d * jnp.cos(3.0 * (pi - ang)) + 0.5 * d - 0.5
    G1 = d - 0.5
    E1 = H * F1 + (1.0 - H) * G1

    # Region 2: pi*(2/3 - l) <= ang <= 2*pi/3. The outer-rise cosine
    # expects ``(2*pi/3 - ang) / l`` to span [0, pi] across this
    # interval, i.e. the region width is ``pi*l`` not ``l`` - matching
    # the upstream boundary ``pi * (2.0 / 3.0 - l)`` in
    # ``potentials.hh::sp2chi_energy_V``.
    outer_rise = jnp.cos(pi - (2.0 * pi / 3.0 - ang) / l)
    F2 = 0.5 * m * outer_rise + 0.5 * m - 0.5
    G2 = 0.5 * (m - d) * outer_rise + 0.5 * (m - d) + d - 0.5
    E2 = H * F2 + (1.0 - H) * G2

    # Region 3 (default): ang < pi*(2/3 - l). Upstream boundary is
    # ``pi * (2.0 / 3.0 - l)`` - note the leading factor of pi.
    E3 = m - 0.5

    E = jnp.where(ang > 2.0 * pi / 3.0, E1, E2)
    E = jnp.where(ang < pi * (2.0 / 3.0 - l), E3, E)
    return E


def chi_angle_V(D, H, A, B, B0, hybridization, global_params):
    """sp2 chi penalty on the BAH angle + B0-B-A-H dihedral.

    Returns 0 for non-sp2 acceptors (matches the C++ behaviour - sp3
    and ring hybridizations have no chi term).
    """
    BAH = settled(pt_interior_angle(B, A, H))
    B0BAH = settled(dihedral_angle(B0, B, A, H))
    E_sp2 = _sp2chi_energy(
        BAH,
        B0BAH,
        global_params.hb_sp2_BAH180_rise,
        global_params.hb_sp2_range_span,
        global_params.hb_sp2_outer_width,
    )
    return jnp.where(hybridization == HYBRIDIZATION_SP2, E_sp2, jnp.zeros_like(E_sp2))


# --------------------------------------------------------------------- #
# Fade near zero                                                         #
# --------------------------------------------------------------------- #


def _fade_near_zero(E):
    """Piecewise smooth truncation (matches ``potentials.hh`` logic).

    * ``E >  0.1``       → ``0``  (weak interactions zeroed)
    * ``-0.1 <= E <=  0.1`` → smooth cubic fade
      ``-0.025 + 0.5 E - 2.5 E^2``
    * ``E < -0.1``       → ``E`` (unchanged)
    """
    faded = -0.025 + 0.5 * E - 2.5 * E * E
    E1 = jnp.where(E > 0.1, jnp.zeros_like(E), E)
    E2 = jnp.where(E > -0.1, faded, E1)
    # And the "E > 0.1" clause still wins.
    return jnp.where(E > 0.1, jnp.zeros_like(E), E2)


# --------------------------------------------------------------------- #
# Top-level pair energy                                                  #
# --------------------------------------------------------------------- #


def hbond_pair_V(
    D,
    H,
    A,
    B,
    B0,
    hybridization,
    pair_weight,
    AHdist_poly,
    cosAHD_poly,
    cosBAH_poly,
    global_params,
):
    """Full hbond pair energy.

    ``D, H, A, B, B0`` are ``[..., 3]`` coordinate arrays, or tuples of
    their three components ``[...]``. The remaining
    arguments are scalar / ``[..., 15]`` polynomial specs paired with
    the (donor_type, acceptor_type) of the leading batch index.

    Returns a scalar (or batched scalar) energy.

    The pipeline: sum of four pre-weight components (AH distance,
    AHD angle, BAH angle, sp2 chi), then multiply by the pair weight,
    then apply the near-zero fade.
    """
    e_ah = AH_dist_V(A, H, AHdist_poly)
    e_ahd = AHD_angle_V(A, H, D, cosAHD_poly)
    e_bah = BAH_angle_V(
        B,
        B0,
        A,
        H,
        hybridization,
        cosBAH_poly,
        global_params.hb_sp3_softmax_fade,
    )
    e_chi = chi_angle_V(D, H, A, B, B0, hybridization, global_params)

    E = e_ah + e_ahd + e_bah + e_chi
    E = E * pair_weight
    return _fade_near_zero(E)


__all__ = [
    "AH_dist_V",
    "AHD_angle_V",
    "BAH_angle_V",
    "_BAH_base",
    "_sp2chi_energy",
    "chi_angle_V",
    "hbond_pair_V",
]
