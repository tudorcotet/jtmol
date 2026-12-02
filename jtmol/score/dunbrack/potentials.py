"""Dunbrack scoring primitives in pure JAX.

The upstream Dunbrack scoring (``tmol/score/dunbrack/potentials/*.hh``) is a
big C++ template library that does three things per rotameric residue:

* ``rot``   -- look up ``-ln P(rotamer | phi, psi)`` (a 2-D b-spline over
  the (phi, psi) grid with a b-spline coefficient table per rotamer).
* ``rotdev`` -- for every chi of a residue, add a Gaussian penalty
  ``(chi - mean(phi,psi))^2 / (2 * sigma(phi,psi)^2)`` where the mean
  and sigma are themselves 2-D (phi, psi) b-splines.
* ``semirot`` -- for aromatic residues that have a continuous last chi
  (PHE, TYR, HIS, ASN, ASP, GLN, GLU, TRP), add a 3-D (phi, psi, chi_last)
  b-spline ``-ln P(chi_last | rotamer, phi, psi)``.

The energy term interpolates with periodic cubic b-splines, as upstream
does: :func:`jtmol.numeric.bspline.spline_at`, on coefficients prefiltered from the library tables
(``rotamer_probabilities`` etc.). The wrap /
scale rules are identical to upstream (angles are stored in radians and
wrapped into ``[bb_start, bb_start + period)`` before being divided by
``bb_step``).

All functions are ``jit`` / ``vmap`` / ``grad``-safe: they rely only on
``jax.numpy`` primitives, take static axes via broadcasting, and use
no Python control flow keyed on traced values.

The public entry points are:

* :func:`dunbrack_rotdev_score` -- summed Gaussian chi-deviation penalty
  over a residue's chis, given per-chi means and sigmas.
* :func:`dunbrack_semirot_score` -- 3-D interpolation of the semirotameric
  ``-log P`` table at ``(phi, psi, chi_last)``.

Each is written to operate on a *single table* already sliced to the
correct rotamer/amino acid; the energy term above does the dispatch.
"""

from __future__ import annotations

import jax.numpy as jnp

from jtmol.numeric.bspline import spline_at
from jtmol.types import Array


# --------------------------------------------------------------------------- #
# Angle wrapping                                                              #
# --------------------------------------------------------------------------- #


def _wrap_angle(angle: Array, start: Array, period: Array) -> Array:
    """Wrap ``angle`` (radians) into ``[start, start + period)``.

    A pure-functional equivalent of the ``while`` loops in
    ``potentials.hh``::

        while (d < 0)        d += period;
        while (d > period)   d -= period;

    ``jnp.mod`` works for any real input and is
    ``jit``-friendly. Because ``jnp.mod`` returns a non-negative
    result when ``period > 0``, the output is guaranteed to live in
    ``[0, period)`` after subtracting the start offset.

    Parameters
    ----------
    angle
        Input angle in radians. Any shape; broadcast-compatible with
        ``start`` and ``period``.
    start
        Lower bound of the target interval (e.g. ``-pi`` for the
        rotameric phi/psi grids).
    period
        Width of the target interval (e.g. ``2 * pi`` for full rotation).
    """
    return start + jnp.mod(angle - start, period)


def _frac_index(angle: Array, start: Array, step: Array, period: Array) -> Array:
    """Convert an angle (radians) into a *fractional grid index*.

    The grids tabulate a function on equally spaced samples starting at
    ``start`` and separated by ``step``. Given ``angle``, this function
    returns where that angle lies within the grid, in units of grid
    cells. The caller is responsible for wrapping the returned value
    back into ``[0, n-1]`` if it uses it as a lookup index.

    Returns
    -------
    fractional index
        ``(wrap(angle) - start) / step``. Broadcast over any leading
        dims of ``angle``.
    """
    wrapped = _wrap_angle(angle, start, period)
    return (wrapped - start) / step


# --------------------------------------------------------------------------- #
# Cubic B-spline (periodic) - coefficient precomputation                      #
# --------------------------------------------------------------------------- #
#
# Port of ``tmol/numeric/bspline_compiled/bspline.hh`` restricted to 2-D,
# DEGREE=3 (bicubic) with periodic boundary conditions. Upstream uses the
# same code path for Dunbrack's rot / mean / sdev tables (see ``params.py``
# in upstream dunbrack, ``BSplineInterpolation.from_coordinates``).
#
# :func:`_bspline3_coeffs_1d` converts raw samples along a *single* axis into
# B-spline coefficients. Runs on CPU (numpy), called once at setup. The
# interpolation of the coefficients is :func:`jtmol.numeric.bspline.spline_at`.
#
# The coefficient filter is separable: an N-D grid is converted by running
# the 1-D filter along each axis in turn.


def _bspline3_coeffs_1d(line):  # numpy in/out, used at setup time
    """Compute periodic cubic-B-spline coefficients along axis 0.

    Mirrors the ``_init_causal_coeff`` / ``_convert_interp_coeffs``
    pipeline in ``bspline.hh`` specialised to DEGREE=3 (single pole
    ``z = sqrt(3) - 2``). ``line`` is ``[N, ...]``: the recursion runs
    over the first axis and every trailing axis is a batch of independent
    stripes, so one call filters a whole table.
    """
    import numpy as np

    line = np.asarray(line, dtype=np.float64).copy()
    N = line.shape[0]
    if N <= 1:
        return line.astype(np.float32)

    pole = np.sqrt(3.0) - 2.0  # ≈ -0.2679491924
    lam = (1.0 - pole) * (1.0 - 1.0 / pole)
    line *= lam

    tol = 4 * np.finfo(np.float64).eps
    horiz = int(np.ceil(np.log(tol) / np.log(abs(pole))))

    # --- causal (initial c[0]) --- #
    zn = pole
    if horiz < N:
        s = np.array(line[0])
        for i in range(1, horiz):
            s += zn * line[N - i]
            zn *= pole
        line[0] = s
    else:
        s = np.array(line[0])
        for i in range(1, N):
            s += zn * line[N - i]
            zn *= pole
        line[0] = s / (1.0 - zn)

    # Forward recursion: c[j] += pole * c[j-1]
    for j in range(1, N):
        line[j] += pole * line[j - 1]

    # --- anticausal (initial c[N-1]) --- #
    zn = pole
    if horiz < N:
        s = np.array(line[N - 1])
        for i in range(horiz):
            s += zn * line[i]
            zn *= pole
        line[N - 1] = s * (-pole)
    else:
        s = np.array(line[N - 1])
        for i in range(N):
            s += zn * line[i]
            zn *= pole
        line[N - 1] = s * (-pole / (1.0 - zn))

    # Backward recursion: c[j] = pole * (c[j+1] - c[j])
    for j in range(N - 2, -1, -1):
        line[j] = pole * (line[j + 1] - line[j])

    return line.astype(np.float32)


def bspline3_coeffs_for_2d_table(values, n_axes: int = 2):
    """Compute cubic B-spline coefficients over the last ``n_axes`` axes.

    The table's last ``n_axes`` axes are the periodic grid (``(phi, psi)``
    by default, ``(phi, psi, chi)`` with ``n_axes=3``); leading axes can be
    rotamer / AA / channel stacks and are batched over.
    """
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim < n_axes:
        raise ValueError(f"Need at least {n_axes} dims for the coefficient filter")
    # The filter is separable, so one pass per grid axis is the N-D filter.
    for ax in range(arr.ndim - n_axes, arr.ndim):
        arr = np.moveaxis(_bspline3_coeffs_1d(np.moveaxis(arr, ax, 0)), 0, ax)
    return arr.astype(np.float32)


# --------------------------------------------------------------------------- #
# Public scoring primitives                                                   #
# --------------------------------------------------------------------------- #


def dunbrack_rotdev_score(
    chis: Array,
    chi_means: Array,
    chi_sigmas: Array,
    chi_mask: Array | None = None,
) -> Array:
    """Summed Gaussian deviation penalty over the chi angles of a residue.

    Implements the standard rotamer-deviation term used by the Dunbrack
    library::

        sum_i  (chi_i - mean_i)^2 / (2 * sigma_i^2)

    Upstream (``block_chi_deviation_penalty`` in
    ``tmol/score/dunbrack/potentials/potentials.hh``) uses an
    *asymmetric* wrap to keep ``chi_dev`` on the trans branch::

        chi_dev = chi < -120deg ? chi + 2*pi - mean : chi - mean

    This function uses the same form. A symmetric shortest-arc
    wrap (``mod(diff + pi, 2pi) - pi``) gives the same numerical answer
    in the dominant case (chi in the centre of its rotamer well) but
    differs at the chi=-120deg seam between the trans and g-/g+ bins,
    and that difference reaches the gradient on backbone atoms that
    influence the (phi, psi)-dependent mean and sigma. With the upstream
    asymmetric formula the ``dunbrack_rotdev`` per-atom gradient agrees
    with upstream to float precision.

    Parameters
    ----------
    chis
        ``[..., n_chi]`` chi values in radians.
    chi_means, chi_sigmas
        ``[..., n_chi]`` means and sigmas (radians) from the library,
        interpolated from the mean / sigma tables at ``(phi, psi)``.
    chi_mask
        Optional ``[..., n_chi]`` bool mask. ``False`` entries contribute
        zero. Used to handle residues with fewer than ``max_nchi``
        chi angles in a batched setting.
    """
    # Upstream's asymmetric wrap: shift chi by 2*pi when chi < -120 deg
    # before subtracting the mean. The means table has already been
    # pre-shifted at setup time so that "trans" rotamer means live in
    # roughly [180, 240] deg (see DunbrackEnergyTerm._stack_rotameric_tables
    # - ``means_deg = where(means_deg < -120, means_deg + 360, means_deg)``).
    deg120 = jnp.deg2rad(120.0)
    two_pi = 2.0 * jnp.pi
    chi_shifted = jnp.where(chis < -deg120, chis + two_pi, chis)
    diff = chi_shifted - chi_means

    # Clamp sigma to avoid division by zero in padding slots.
    safe_sigma = jnp.where(chi_sigmas > 1e-6, chi_sigmas, 1.0)
    penalty = (diff * diff) / (2.0 * safe_sigma * safe_sigma)
    # Zero out contributions from padding / bad sigma.
    penalty = jnp.where(chi_sigmas > 1e-6, penalty, 0.0)

    if chi_mask is not None:
        penalty = jnp.where(chi_mask, penalty, 0.0)

    return jnp.sum(penalty, axis=-1)


def dunbrack_semirot_score(
    phi: Array,
    psi: Array,
    chi_last: Array,
    semirot_table: Array,
    semirot_start: Array,
    semirot_step: Array,
    semirot_period: Array,
    lead: tuple = (),
) -> Array:
    """Semirotameric ``-ln P(chi_last | rotamer, phi, psi)`` penalty.

    For aromatic / carboxyl residues (PHE, TYR, HIS, ASN, ASP, GLN,
    GLU, TRP) the terminal chi is not discretised into three wells;
    instead the library ships a 3-D table of ``-log P`` sampled on a
    ``(phi, psi, chi_last)`` grid (per rotamer on the *preceding*
    chis). Tricubic B-spline interpolation on the prefiltered
    coefficient grid matches upstream ``ndspline<3, 3>::interpolate``
    to float32 precision.

    Parameters
    ----------
    phi, psi, chi_last
        Angles in radians. Scalars or broadcast-compatible shapes.
    semirot_table
        ``[N_phi, N_psi, N_chi_last]`` array of tricubic B-spline
        *coefficients* (already prefiltered; NOT raw samples).
    semirot_start
        3-vector start in radians.
    semirot_step
        3-vector step in radians.
    semirot_period
        3-vector period in radians.
    lead
        Integer indices of leading axes of ``semirot_table`` that pick the
        ``[N_phi, N_psi, N_chi_last]`` grid out of a table of several.
    """
    fi = _frac_index(phi, semirot_start[0], semirot_step[0], semirot_period[0])
    fj = _frac_index(psi, semirot_start[1], semirot_step[1], semirot_period[1])
    fk = _frac_index(chi_last, semirot_start[2], semirot_step[2], semirot_period[2])
    return spline_at(semirot_table, (fi, fj, fk), 3, lead)


# --------------------------------------------------------------------------- #
# Rotamer bin classification (utility used by the energy term)                #
# --------------------------------------------------------------------------- #


def classify_rotamer_bin(chis: Array, n_rotameric_chi: int) -> Array:
    """Classify each chi into a three-letter rotamer well index.

    Upstream ``classify_rotamer`` in ``potentials.hh`` uses the same
    cutoffs:

    * chi in ``[-180, -120) deg``  -> ``1`` (trans)
    * chi in ``[-120,    0) deg``  -> ``2`` (g-)
    * chi in ``[   0, +120) deg``  -> ``0`` (g+)
    * chi in ``[+120, +180) deg``  -> ``1`` (trans)

    The composite rotamer index is
    ``sum_i 3^(n-1-i) * bin(chi_i)``, i.e. the standard base-3 encoding
    where the first (outermost) chi is the most significant digit.
    This matches the ``rotameric_rotind2tableind`` layout used to look
    up rotamer-specific probability / mean / sigma tables.

    Parameters
    ----------
    chis
        ``[..., n_chi_max]`` chi values in radians. Only the first
        ``n_rotameric_chi`` entries are used; the rest are ignored.
    n_rotameric_chi
        Static int: how many of the leading chis are discretised into
        rotameric bins.

    Returns
    -------
    rot_ind
        ``[...]`` integer rotamer index in ``[0, 3^n_rotameric_chi)``.
    """
    deg120 = jnp.deg2rad(120.0)

    def bin_of(chi):
        # chi < -120    -> 1 (trans)
        # -120 <= chi <    0 -> 2 (g-)
        #    0 <= chi <  120 -> 0 (g+)
        #  120 <= chi       -> 1 (trans)
        return jnp.where(
            chi < -deg120,
            1,
            jnp.where(chi < 0.0, 2, jnp.where(chi < deg120, 0, 1)),
        )

    rot_ind = jnp.zeros(chis.shape[:-1], dtype=jnp.int32)
    for i in range(n_rotameric_chi):
        rot_ind = rot_ind * 3 + bin_of(chis[..., i])
    return rot_ind


__all__ = [
    "classify_rotamer_bin",
    "dunbrack_rotdev_score",
    "dunbrack_semirot_score",
]
