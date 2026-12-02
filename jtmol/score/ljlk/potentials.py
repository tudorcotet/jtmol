"""Pure-function LJ/LK potentials in JAX.

Line-by-line port of ``tmol/score/ljlk/potentials/lj.hh`` (the shifted
+ faded Lennard-Jones split into attractive / repulsive channels) and
``tmol/score/ljlk/potentials/lk_isotropic.hh`` (symmetrised
Lazaridis-Karplus desolvation).

All branches are resolved via :func:`jax.numpy.where` so these work
under ``jit``/``vmap``/``grad`` and over arrays of any rank. ``dist``
and per-type parameter arrays must broadcast; the typical calling
convention is a ``[n_pairs_i, n_pairs_j]`` distance matrix with
``[n_pairs_i, 1]`` / ``[1, n_pairs_j]`` parameter arrays.

Vectorisation shape contract
---------------------------
Every scalar input (``lj_radius``, ``lj_wdepth``, ``is_donor``, ...)
may have arbitrary leading shape. Fields must broadcast to the same
shape as ``dist``. The output has that same broadcast shape.

The ``i_params`` / ``j_params`` objects must expose the LJTypeParams
attributes (``lj_radius``, ``lj_wdepth``, ``is_donor``, ``is_acceptor``,
``is_hydroxyl``, ``is_polarh``, ``lk_volume``, ``lk_dgfree``,
``lk_lambda``). They are *not* required to be :class:`LJTypeParams`
instances -- any pytree with these fields works (the term calls
``.gather(idx)`` to pack them per-atom-pair).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp

from jtmol.score.common import connectivity_weight, interpolate, interpolate_to_zero
from jtmol.score.common.cubic_hermite_polynomial import interpolate_to_zero_t
from jtmol.score.common.take import settled

# --------------------------------------------------------------------------- #
# Constants                                                                    #
# --------------------------------------------------------------------------- #

# Far / near cutoff geometry derives from ``global_params.max_dis``
# (upstream commit 1d7e18c). The "spline start" is ``max_dis - 1.5``;
# the linear-extrapolation crossover is ``sigma * lj_dlin_sigma_factor``.
# Only the hard offset between ``cpoly_dmax`` and the cap on
# ``cpoly_dmin`` is still a fixed literal (matches upstream's
# ``Real(0.1)``).
_LJ_CPOLY_DMIN_MAX_OFFSET: float = 0.1

# Width of the far fade (``cpoly_dmax - spline_start``), hard-coded in
# upstream as ``1.5`` A.
_FAR_FADE_WIDTH: float = 1.5

# pi^1.5 -- matches the literal in ``lk_isotropic.hh``.
_PI_POW_1P5: float = 5.56832799683


# --------------------------------------------------------------------------- #
# lj_sigma                                                                     #
# --------------------------------------------------------------------------- #


def lj_sigma(i_params: Any, j_params: Any, global_params: Any) -> jax.Array:
    """Per-pair ``sigma`` with hydrogen-bond overrides.

    Vectorised port of ``tmol::score::ljlk::potentials::lj_sigma`` in
    ``common.hh``. Four cases:

    1. Heavy donor / acceptor (non-hydroxyl):   ``sigma = lj_hbond_dis``.
    2. Hydroxyl donor / acceptor:               ``sigma = lj_hbond_OH_donor_dis``.
    3. Polar-H donor / acceptor:                ``sigma = lj_hbond_hdis``.
    4. Otherwise:                               ``sigma = lj_radius_i + lj_radius_j``.

    Each ``i_params`` / ``j_params`` attribute is expected to broadcast
    against the others. The output has the broadcast shape.
    """
    std_sigma = i_params.lj_radius + j_params.lj_radius

    # Mirror common.hh:29-43 exactly. Outer branch: any donor/acceptor pair.
    # Inside it, the hydroxyl-donor test is a *capability* check on either
    # atom (NOT gated by which side is the acceptor) and it wins -> OH dis.
    # The polar-H/acceptor case is a lower-precedence ``else if``.
    is_don_acc_pair = (i_params.is_donor & j_params.is_acceptor) | (
        j_params.is_donor & i_params.is_acceptor
    )
    is_hydroxyl_donor = (i_params.is_donor & i_params.is_hydroxyl) | (
        j_params.is_donor & j_params.is_hydroxyl
    )
    is_polarh_pair = (i_params.is_polarh & j_params.is_acceptor) | (
        j_params.is_polarh & i_params.is_acceptor
    )

    # ``else if`` polar-H/acceptor (lower precedence than donor/acceptor).
    sigma = jnp.where(is_polarh_pair, global_params.lj_hbond_hdis, std_sigma)
    # ``if`` donor/acceptor: hydroxyl-donor -> OH dis, else -> standard hbond dis.
    donor_acceptor_sigma = jnp.where(
        is_hydroxyl_donor,
        global_params.lj_hbond_OH_donor_dis,
        global_params.lj_hbond_dis,
    )
    sigma = jnp.where(is_don_acc_pair, donor_acceptor_sigma, sigma)
    return sigma


# --------------------------------------------------------------------------- #
# Bare Lennard-Jones (no shift / fade)                                         #
# --------------------------------------------------------------------------- #


def vdw(dist: jax.Array, sigma: jax.Array, epsilon: jax.Array) -> jax.Array:
    """Bare Lennard-Jones potential, no shift/fade.

    ``V = epsilon * (sd^12 - 2 sd^6)`` with ``sd = sigma / dist``.

    NaN-safe under ``jax.grad``: ``dist`` can be 0 on padded / virtual
    pairs (e.g. two atoms at identical coordinates), which would give
    ``sd = sigma/0 = inf`` and propagate into the cotangent. The caller
    always masks this branch out of the forward sum, but ``jnp.where``
    still pulls cotangents through both branches, hence the
    "double-where" trick: swap ``dist`` for a safe constant inside the
    division, then never look at the output on the masked-off path.
    """
    safe_d = dist > 0.0
    safe_dist = jnp.where(safe_d, dist, 1.0)
    sd = sigma / safe_dist
    sd2 = sd * sd
    sd6 = sd2 * sd2 * sd2
    sd12 = sd6 * sd6
    V = epsilon * (sd12 - 2.0 * sd6)
    # On the zero-dist branch substitute a finite dummy; downstream
    # selectors (``in_vdw`` etc. in ``lj_atr_rep``) zero its cotangent.
    return jnp.where(safe_d, V, jnp.zeros_like(V))


def vdw_and_deriv(
    dist: jax.Array, sigma: jax.Array, epsilon: jax.Array
) -> Tuple[jax.Array, jax.Array]:
    """Bare LJ value and its derivative w.r.t. ``dist``.

    Returns ``(V, dV/ddist)``. Formula is analytic and matches the C++
    ``vdw<Real>::V_dV`` in ``lj.hh``.

    The derivative is written out (instead of ``jax.grad``)
    because this expression appears *inside* the cpoly fade branch and
    the derivative is needed at ``cpoly_dmin`` (a per-pair
    quantity) for every pair simultaneously -- a vmap over grad is
    slower than the analytic form.

    NaN-safety: ``dist`` is typically a *constant* (e.g. ``cpoly_dmin``
    or ``d_lin = sigma * 0.6``) and can be 0 when ``sigma == 0`` on a
    padded / virtual pair. The double-where guard below ensures both
    the primal and the cotangent stay finite - even though the caller
    always masks this pair out of the final sum via ``jnp.where``.
    """
    safe_d = dist > 0.0
    safe_dist = jnp.where(safe_d, dist, 1.0)
    sd = sigma / safe_dist
    sd2 = sd * sd
    sd6 = sd2 * sd2 * sd2
    sd12 = sd6 * sd6
    V = epsilon * (sd12 - 2.0 * sd6)
    # d/ddist (sd^n) = -n * sd^n / dist
    dV_ddist = epsilon * ((-12.0 * sd12 / safe_dist) - (-12.0 * sd6 / safe_dist))
    V = jnp.where(safe_d, V, jnp.zeros_like(V))
    dV_ddist = jnp.where(safe_d, dV_ddist, jnp.zeros_like(dV_ddist))
    return V, dV_ddist


# --------------------------------------------------------------------------- #
# LJ (shift + fade)                                                            #
# --------------------------------------------------------------------------- #


def lj_atr_rep(
    dist: jax.Array,
    bonded_path_length: jax.Array,
    i_params: Any,
    j_params: Any,
    global_params: Any,
    soft_core_cap: Optional[float] = None,
) -> Tuple[jax.Array, jax.Array]:
    """Lennard-Jones attractive / repulsive pair with shift + fade.

    Vectorised port of ``tmol::score::ljlk::potentials::lj_score<Real>::V``
    in ``lj.hh``. Returns two broadcast-shaped arrays ``(Vatr, Vrep)``
    already multiplied by the count-pair weight.

    The four piecewise regions (in C++ order) are:

    1. ``dist > cpoly_dmax``  -> ``Vatr = Vrep = 0``.
    2. ``dist > cpoly_dmin`` -> attractive portion faded to zero via
       the cubic Hermite polynomial joining ``vdw(cpoly_dmin)`` to
       ``(0, 0)`` at ``cpoly_dmax``; ``Vrep = 0``.
    3. ``dist > d_lin``      -> ``Vatr = vdw(dist)``.
    4. ``dist <= d_lin``     -> ``Vatr = vdw(d_lin) +
                                        dVdw/ddist(d_lin) * (dist - d_lin)``
       (linear extrapolation into the "hard-wall" region).

    After selecting ``Vatr`` in regions 3/4:

    * If ``dist < sigma``: ``Vrep = Vatr + epsilon`` and ``Vatr = -epsilon``
      (clamp the attractive portion at its minimum of ``-epsilon``).
    * Otherwise: ``Vrep = 0``.

    All branches are expressed with ``jnp.where``; the outputs are
    multiplied by ``connectivity_weight(bonded_path_length)``.
    """
    # sigma and epsilon are read all through the branches below: held as
    # arrays where a CPU would compute them in every kernel (take.settled).
    sigma = settled(lj_sigma(i_params, j_params, global_params))
    # Geometric-mean well depth, exactly zero when either depth is zero: a
    # metal's site virtuals are real atoms that sit within an angstrom of
    # each other, where any floor on epsilon would be multiplied by the
    # steep linear wall. The inner ``where`` keeps the gradient of ``sqrt``
    # finite there.
    depth_product = i_params.lj_wdepth * j_params.lj_wdepth
    has_depth = depth_product > 0
    epsilon = settled(jnp.where(has_depth, jnp.sqrt(jnp.where(has_depth, depth_product, 1.0)), 0.0))

    cpoly_dmax = jnp.asarray(global_params.max_dis, dtype=sigma.dtype)
    spline_start = cpoly_dmax - jnp.asarray(_FAR_FADE_WIDTH, dtype=sigma.dtype)
    d_lin = sigma * jnp.asarray(global_params.lj_dlin_sigma_factor, dtype=sigma.dtype)
    cpoly_dmin_cap = cpoly_dmax - _LJ_CPOLY_DMIN_MAX_OFFSET
    cpoly_dmin = jnp.where(
        sigma > spline_start,
        jnp.minimum(sigma, cpoly_dmin_cap),
        spline_start,
    )

    # Regions
    above_cutoff = dist > cpoly_dmax
    in_fade = (dist > cpoly_dmin) & (~above_cutoff)
    in_vdw = (dist > d_lin) & (~in_fade) & (~above_cutoff)

    # --- fade branch ---------------------------------------------------
    # Evaluate vdw at cpoly_dmin for every pair (may produce garbage in
    # non-fade pairs but masked out below).
    V_at_dmin, dV_at_dmin = vdw_and_deriv(cpoly_dmin, sigma, epsilon)
    # ``interpolate_to_zero`` returns y==0 at x==x1, so divide-by-zero is
    # avoided by the region mask (``in_fade`` requires dist > cpoly_dmin,
    # which is strictly less than cpoly_dmax).
    V_fade = interpolate_to_zero(dist, cpoly_dmin, V_at_dmin, dV_at_dmin, cpoly_dmax)

    # --- bare vdw branch -----------------------------------------------
    V_bare = vdw(dist, sigma, epsilon)

    # --- linear branch -------------------------------------------------
    V_at_dlin, dV_at_dlin = vdw_and_deriv(d_lin, sigma, epsilon)
    V_lin = V_at_dlin + dV_at_dlin * (dist - d_lin)

    # Combine into ``Vatr_raw`` (before the sigma split)
    Vatr_raw = jnp.where(
        above_cutoff,
        jnp.zeros_like(dist),
        jnp.where(in_fade, V_fade, jnp.where(in_vdw, V_bare, V_lin)),
    )

    # Repulsive / attractive split:
    #   dist < sigma: Vrep = Vatr_raw + epsilon, Vatr = -epsilon
    #   else        : Vrep = 0,                 Vatr = Vatr_raw
    # But ALSO: when above_cutoff, both are zero.
    below_sigma = dist < sigma
    Vatr = jnp.where(below_sigma, -epsilon, Vatr_raw)
    Vrep = jnp.where(below_sigma, Vatr_raw + epsilon, jnp.zeros_like(dist))

    # Zero everything outside the cutoff.
    Vatr = jnp.where(above_cutoff, jnp.zeros_like(dist), Vatr)
    Vrep = jnp.where(above_cutoff, jnp.zeros_like(dist), Vrep)

    # Opt-in soft-core repulsion (OFF by default -> exact upstream parity).
    # A stiff clash makes ``Vrep`` (and its gradient) explode, which
    # destabilises minimisation / fine-tuning through the energy. When a cap
    # is given, smoothly saturate the repulsive channel: ``cap*tanh(Vrep/cap)``
    # is ~identity for ``Vrep << cap`` (near-native pairs unchanged) and
    # plateaus at ``cap`` for deep clashes, so the force of a single
    # overlapping pair is bounded. Attractive channel is untouched.
    if soft_core_cap is not None:
        c = jnp.asarray(soft_core_cap, dtype=Vrep.dtype)
        Vrep = c * jnp.tanh(Vrep / c)

    # Count-pair weight
    w = connectivity_weight(bonded_path_length).astype(Vatr.dtype)
    return w * Vatr, w * Vrep


# --------------------------------------------------------------------------- #
# LK isotropic desolvation                                                     #
# --------------------------------------------------------------------------- #


def _f_desolv(
    dist: jax.Array,
    lj_radius_i: jax.Array,
    lk_dgfree_i: jax.Array,
    lk_lambda_i: jax.Array,
    lk_volume_j: jax.Array,
) -> jax.Array:
    """Single-direction LK desolvation.

    ``-v_j * dg_i / (2 * pi^1.5 * lambda_i) / dist^2
        * exp(-((dist - r_i) / lambda_i)^2)``

    NaN-safe: ``lk_lambda_i`` is 0 on padded / virtual atoms (the
    ljlk parameter-gather fills padding with zeros), which would
    divide by zero in both ``z`` and the prefactor. Likewise ``dist``
    can be 0 on collinear pairs. Both are guarded via the double-where
    trick so gradients stay finite through ``jnp.where`` cascades in
    the caller; the caller zeroes the pair contribution downstream.
    """
    safe_lambda = lk_lambda_i != 0.0
    lambda_safe = jnp.where(safe_lambda, lk_lambda_i, 1.0)
    safe_d = dist > 0.0
    dist_safe = jnp.where(safe_d, dist, 1.0)
    z = (dist - lj_radius_i) / lambda_safe
    V = (
        -lk_volume_j
        * lk_dgfree_i
        / (2.0 * _PI_POW_1P5 * lambda_safe)
        / (dist_safe * dist_safe)
        * jnp.exp(-z * z)
    )
    ok = safe_lambda & safe_d
    return jnp.where(ok, V, jnp.zeros_like(V))


def _f_desolv_and_deriv(
    dist: jax.Array,
    lj_radius_i: jax.Array,
    lk_dgfree_i: jax.Array,
    lk_lambda_i: jax.Array,
    lk_volume_j: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """``f_desolv`` value and derivative (from ``lk_isotropic.hh``).

    NaN-safe: see :func:`_f_desolv` - ``lk_lambda_i`` may be 0 for
    virtual atoms and ``dist`` may be 0 on degenerate pairs. Both are
    guarded.
    """
    safe_lambda = lk_lambda_i != 0.0
    lambda_safe = jnp.where(safe_lambda, lk_lambda_i, 1.0)
    safe_d = dist > 0.0
    dist_safe = jnp.where(safe_d, dist, 1.0)
    z = (dist - lj_radius_i) / lambda_safe
    exp_val = jnp.exp(-z * z)
    coeff = -lk_volume_j * lk_dgfree_i / (2.0 * _PI_POW_1P5 * lambda_safe)
    V = coeff * exp_val / (dist_safe * dist_safe)
    dV_ddist = (
        coeff
        * exp_val
        * (
            (-2.0 / (dist_safe * dist_safe * dist_safe))
            + (1.0 / (dist_safe * dist_safe))
            * -(2.0 * dist - 2.0 * lj_radius_i)
            / (lambda_safe * lambda_safe)
        )
    )
    ok = safe_lambda & safe_d
    V = jnp.where(ok, V, jnp.zeros_like(V))
    dV_ddist = jnp.where(ok, dV_ddist, jnp.zeros_like(dV_ddist))
    return V, dV_ddist


def _lk_one_sided_with_fade(
    dist: jax.Array,
    lj_sigma_ij: jax.Array,
    lj_radius_i: jax.Array,
    lk_dgfree_i: jax.Array,
    lk_lambda_i: jax.Array,
    lk_volume_j: jax.Array,
    cpoly_far_dmax: jax.Array,
    cpoly_far_dmin: jax.Array,
    is_cc_pair: jax.Array,
) -> jax.Array:
    """One-direction LK with upstream's full close- and far-cpoly fades.

    Faithful port of ``lk_isotropic_pair::V`` in
    ``tmol/score/ljlk/potentials/lk_isotropic.hh`` (one-sided: i -> j).
    Five regions (in upstream order):

    * ``dist > cpoly_far_dmax`` (6.0 A)  -> 0
    * ``dist > cpoly_far_dmin`` (4.5 A)  -> cubic Hermite fade to zero
    * ``dist > cpoly_close_dmax``        -> raw ``f_desolv(dist)``
    * ``dist > cpoly_close_dmin``        -> cubic Hermite ramp from
          ``(cpoly_close_dmin, f_desolv(d_min), 0)`` to
          ``(cpoly_close_dmax, f_desolv(cpoly_close_dmax),
              f'_desolv(cpoly_close_dmax))``
    * else (``dist <= cpoly_close_dmin``) -> flat plateau at
          ``f_desolv(d_min)``.

    Here ``d_min = sigma * 0.89`` (raised to ``max(d_min, 4.2)`` for
    carbon-carbon pairs, ``is_cc_pair``), and the close-spline knots snap
    to etable bins 1/20 A^2 apart: with ``n = floor(20 * d_min^2)``,
    ``cpoly_close_dmin = sqrt(max(0, n - 29) / 20)`` and
    ``cpoly_close_dmax = sqrt(min(n + 21, 405) / 20)`` (upstream #393).

    ``lj_sigma_ij`` is the pair's effective LJ sigma (with H-bond
    overrides applied) obtained from :func:`lj_sigma`; it is shared
    between the two directions so the caller computes it once.
    ``is_cc_pair`` is the symmetric carbon-carbon flag, likewise shared.
    """
    d_min = lj_sigma_ij * 0.89
    # C-C desolvation flatten (upstream tmol #393): for carbon-carbon pairs
    # Rosetta raises d_min to 4.2 A, extending the close-range plateau so
    # aliphatic/aromatic carbons barely desolvate each other.
    d_min = settled(jnp.where(is_cc_pair, jnp.maximum(d_min, 4.2), d_min))
    # Close-spline knots lie on etable bins spaced 1/20 A^2 apart
    # (upstream tmol #393, ``lk_isotropic.hh``):
    #   n = floor(20 * d_min^2)
    #   cpoly_close_dmin = sqrt(max(0, n - 29) / 20)
    #   cpoly_close_dmax = sqrt(min(n + 21, 405) / 20)
    n_bin = jnp.floor(20.0 * d_min * d_min)
    cpoly_close_dmin = jnp.sqrt(jnp.maximum(n_bin - 29.0, 0.0) / 20.0)
    cpoly_close_dmax = jnp.sqrt(jnp.minimum(n_bin + 21.0, 405.0) / 20.0)

    # --- Far fade ------------------------------------------------------
    V_far_min, dV_far_min = _f_desolv_and_deriv(
        cpoly_far_dmin, lj_radius_i, lk_dgfree_i, lk_lambda_i, lk_volume_j
    )
    V_far_fade = interpolate_to_zero(dist, cpoly_far_dmin, V_far_min, dV_far_min, cpoly_far_dmax)

    # --- Close plateau & close fade -----------------------------------
    # f_desolv at d_min (used as the plateau value and as the low
    # endpoint of the close fade).
    V_at_dmin = _f_desolv(d_min, lj_radius_i, lk_dgfree_i, lk_lambda_i, lk_volume_j)
    # f_desolv and its derivative at cpoly_close_dmax (upper endpoint
    # of the close fade).
    V_close_max, dV_close_max = _f_desolv_and_deriv(
        cpoly_close_dmax, lj_radius_i, lk_dgfree_i, lk_lambda_i, lk_volume_j
    )
    # Cubic Hermite from (cpoly_close_dmin, V_at_dmin, 0) to
    # (cpoly_close_dmax, V_close_max, dV_close_max).
    V_close_fade = interpolate(
        dist,
        cpoly_close_dmin,
        V_at_dmin,
        jnp.zeros_like(V_at_dmin),
        cpoly_close_dmax,
        V_close_max,
        dV_close_max,
    )

    # --- Bare f_desolv ------------------------------------------------
    V_bare = _f_desolv(dist, lj_radius_i, lk_dgfree_i, lk_lambda_i, lk_volume_j)

    # Nested ``where`` mirroring upstream's if/else-if cascade, evaluated
    # outside-in (tightest cutoff last):
    #   above far_dmax -> 0
    #   above far_dmin -> V_far_fade
    #   above close_dmax -> V_bare
    #   above close_dmin -> V_close_fade
    #   else             -> V_at_dmin
    V = jnp.where(dist > cpoly_close_dmin, V_close_fade, V_at_dmin)
    V = jnp.where(dist > cpoly_close_dmax, V_bare, V)
    V = jnp.where(dist > cpoly_far_dmin, V_far_fade, V)
    V = jnp.where(dist > cpoly_far_dmax, jnp.zeros_like(dist), V)
    return V


def lk_isotropic_pair(
    dist: jax.Array,
    bonded_path_length: jax.Array,
    i_params: Any,
    j_params: Any,
    global_params: Any,
) -> jax.Array:
    """Symmetrised Lazaridis-Karplus isotropic desolvation.

    Computes ``f_desolv(i -> j) + f_desolv(j -> i)`` with upstream's
    piecewise close- and far-range cubic Hermite fades applied to each
    direction, and multiplied by the count-pair weight.

    See ``tmol/score/ljlk/potentials/lk_isotropic.hh`` for the C++
    reference. ``d_min = sigma * 0.89``, raised to 4.2 A for
    carbon-carbon pairs (upstream #393). The close-range cpoly knots snap
    to etable bins 1/20 A^2 apart (``n = floor(20 * d_min^2)``,
    ``cpoly_close_dmin = sqrt(max(0, n-29)/20)``,
    ``cpoly_close_dmax = sqrt(min(n+21, 405)/20)``); below
    ``cpoly_close_dmin`` the LK contribution is clamped to the plateau
    value ``f_desolv(d_min)``. The far-range cpoly runs between
    4.5 and 6.0 A and fades to zero.
    """
    # Shared across the two directions (sigma is symmetric in i/j).
    sigma = settled(lj_sigma(i_params, j_params, global_params))
    cpoly_far_dmax = jnp.asarray(global_params.max_dis, dtype=dist.dtype)
    cpoly_far_dmin = cpoly_far_dmax - jnp.asarray(_FAR_FADE_WIDTH, dtype=dist.dtype)
    # Carbon-carbon pair flag (upstream #393): both atoms are LK-carbon
    # types (CH1/CH2/CH3/Caro). Symmetric, so shared between directions.
    is_cc_pair = i_params.is_carbon_lk & j_params.is_carbon_lk

    V_ij = _lk_one_sided_with_fade(
        dist,
        sigma,
        i_params.lj_radius,
        i_params.lk_dgfree,
        i_params.lk_lambda,
        j_params.lk_volume,
        cpoly_far_dmax,
        cpoly_far_dmin,
        is_cc_pair,
    )
    V_ji = _lk_one_sided_with_fade(
        dist,
        sigma,
        j_params.lj_radius,
        j_params.lk_dgfree,
        j_params.lk_lambda,
        i_params.lk_volume,
        cpoly_far_dmax,
        cpoly_far_dmin,
        is_cc_pair,
    )
    V = V_ij + V_ji

    w = connectivity_weight(bonded_path_length).astype(V.dtype)
    return w * V


# --------------------------------------------------------------------------- #
# Both potentials from constants of the pair                                   #
# --------------------------------------------------------------------------- #
#
# Everything above that does not depend on the distance follows from the types
# of a pair and the bonds between its atoms. A caller that evaluates one list
# of pairs many times computes it once, as these constants.


def lj_constants(
    bonded_path_length: jax.Array, i_params: Any, j_params: Any, global_params: Any
) -> dict:
    """What :func:`lj_atr_rep_at` reads of a pair: ``sigma``, ``epsilon`` times
    the count-pair weight, and the fade to zero from ``fade_from`` on, whose
    width is ``1 / fade_rate`` and whose value and slope at its start, the
    slope over the width, are ``fade`` and ``fade_slope``."""
    sigma = lj_sigma(i_params, j_params, global_params)
    depth_product = i_params.lj_wdepth * j_params.lj_wdepth
    has_depth = depth_product > 0
    epsilon = jnp.where(has_depth, jnp.sqrt(jnp.where(has_depth, depth_product, 1.0)), 0.0)
    epsilon = epsilon * connectivity_weight(bonded_path_length).astype(epsilon.dtype)
    cut = jnp.asarray(global_params.max_dis, dtype=sigma.dtype)
    start = cut - jnp.asarray(_FAR_FADE_WIDTH, dtype=sigma.dtype)
    fade_from = jnp.where(sigma > start, jnp.minimum(sigma, cut - _LJ_CPOLY_DMIN_MAX_OFFSET), start)
    V, dV = vdw_and_deriv(fade_from, sigma, epsilon)
    return {
        "sigma": sigma,
        "epsilon": epsilon,
        "fade_from": fade_from,
        "fade_rate": 1.0 / (cut - fade_from),
        "fade": V,
        "fade_slope": dV * (cut - fade_from),
    }


def lj_atr_rep_at(dist: jax.Array, q: dict, global_params: Any) -> Tuple[jax.Array, jax.Array]:
    """:func:`lj_atr_rep` at a positive distance from :func:`lj_constants`."""
    sigma, epsilon = q["sigma"], q["epsilon"]
    cut = jnp.asarray(global_params.max_dis, dtype=sigma.dtype)
    # Closer than ``linear`` the energy continues along its tangent there.
    linear = sigma * jnp.asarray(global_params.lj_dlin_sigma_factor, dtype=sigma.dtype)
    at = jnp.where(dist > linear, dist, linear)
    sd = sigma / at
    sd2 = sd * sd
    sd6 = sd2 * sd2 * sd2
    sd12 = sd6 * sd6
    V = epsilon * (sd12 - 2.0 * sd6)
    tangent = V - 12.0 * epsilon * (sd12 - sd6) / at * (dist - at)
    V = jnp.where(dist > linear, V, tangent)
    fade = interpolate_to_zero_t(
        (dist - q["fade_from"]) * q["fade_rate"], q["fade"], q["fade_slope"]
    )
    V = jnp.where(dist > q["fade_from"], fade, V)
    below, beyond = dist < sigma, dist > cut
    Vatr = jnp.where(beyond, 0.0, jnp.where(below, -epsilon, V))
    Vrep = jnp.where(below & ~beyond, V + epsilon, 0.0)
    return Vatr, Vrep


def lk_constants(
    sigma: jax.Array,
    is_cc_pair: jax.Array,
    directions: Sequence[Tuple[jax.Array, jax.Array, jax.Array, jax.Array]],
    weight: jax.Array,
    start: jax.Array,
    cut: jax.Array,
) -> dict:
    """What :func:`lk_at` reads of a pair. ``directions`` holds the radius,
    the free energy and the length of the atom that loses solvent and the
    volume of the other, for each direction of the pair, and ``weight`` the
    count-pair weight."""
    d_min = sigma * 0.89
    d_min = jnp.where(is_cc_pair, jnp.maximum(d_min, 4.2), d_min)
    n_bin = jnp.floor(20.0 * d_min * d_min)
    ramp_from = jnp.sqrt(jnp.maximum(n_bin - 29.0, 0.0) / 20.0)
    ramp_to = jnp.sqrt(jnp.minimum(n_bin + 21.0, 405.0) / 20.0)
    width = jnp.where(ramp_to > ramp_from, ramp_to - ramp_from, 1.0)
    both = lambda values: weight * sum(values)
    plateau = both(_f_desolv(d_min, *p) for p in directions)
    end, far = (
        [both(x) for x in zip(*(_f_desolv_and_deriv(d, *p) for p in directions))]
        for d in (ramp_to, start)
    )
    slope = end[1] * width
    q = {
        "ramp_from": ramp_from,
        "ramp_to": ramp_to,
        "ramp_rate": 1.0 / width,
        "plateau": plateau,
        "ramp2": -slope - 3.0 * plateau + 3.0 * end[0],
        "ramp3": slope + 2.0 * plateau - 2.0 * end[0],
        "far": far[0],
        "far_slope": far[1] * (cut - start),
    }
    for k, (radius, dgfree, length, volume) in enumerate(directions):
        real = length != 0.0
        length = jnp.where(real, length, 1.0)
        scale = -volume * dgfree / (2.0 * _PI_POW_1P5 * length)
        q[f"radius{k}"], q[f"rate{k}"] = radius, 1.0 / length
        q[f"scale{k}"] = weight * jnp.where(real, scale, 0.0)
    return q


def lk_at(dist: jax.Array, q: dict, start: jax.Array, cut: jax.Array) -> jax.Array:
    """Desolvation at a positive distance from :func:`lk_constants`, with the
    regions of :func:`_lk_one_sided_with_fade`."""
    bare = 0.0
    for k in range(sum(name.startswith("rate") for name in q)):
        z = (dist - q[f"radius{k}"]) * q[f"rate{k}"]
        bare = bare + q[f"scale{k}"] * jnp.exp(-z * z)
    t = (dist - q["ramp_from"]) * q["ramp_rate"]
    ramp = q["plateau"] + t * t * (q["ramp2"] + t * q["ramp3"])
    far = interpolate_to_zero_t((dist - start) / (cut - start), q["far"], q["far_slope"])
    V = jnp.where(dist > q["ramp_from"], ramp, q["plateau"])
    V = jnp.where(dist > q["ramp_to"], bare / (dist * dist), V)
    V = jnp.where(dist > start, far, V)
    return jnp.where(dist > cut, 0.0, V)


__all__ = [
    "lj_sigma",
    "vdw",
    "vdw_and_deriv",
    "lj_atr_rep",
    "lj_atr_rep_at",
    "lj_constants",
    "lk_at",
    "lk_constants",
    "lk_isotropic_pair",
]
