"""Periodic B-spline evaluation in pure JAX.

A port of the interpolation half of ``tmol/numeric/bspline_compiled/bspline.hh``
(Thevenaz, Blu and Unser, *Interpolation revisited*, IEEE TMI 19(7), 2000):
:func:`spline_at` evaluates a spline of degree 2 to 5 at one point of a
periodic grid of coefficients. The coefficients are prefiltered from the
sample grids on the host, by
:func:`jtmol.score.dunbrack.potentials.bspline3_coeffs_for_2d_table`.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def _weights_1d(frac: jax.Array, degree: int) -> tuple:
    """Per-dimension spline weights for the (DEGREE+1) support cells.

    ``frac`` is the fractional offset (shape ``[...]``); the result holds
    ``DEGREE+1`` arrays of that shape. Directly mirrors the
    ``_get_weights`` function in ``bspline.hh``.
    """

    f = jnp.asarray(frac)
    if degree == 2:
        w1 = 0.75 - f * f
        w2 = 0.5 * (f - w1 + 1.0)
        w0 = 1.0 - w1 - w2
        return w0, w1, w2
    if degree == 3:
        w3 = (1.0 / 6.0) * f * f * f
        w0 = (1.0 / 6.0) + 0.5 * f * (f - 1.0) - w3
        w2 = f + w0 - 2.0 * w3
        w1 = 1.0 - w0 - w2 - w3
        return w0, w1, w2, w3
    if degree == 4:
        t = (1.0 / 6.0) * f * f
        t0 = f * (t - 11.0 / 24.0)
        t1 = 19.0 / 96.0 + f * f * (0.25 - t)
        w0 = (1.0 / 24.0) * (0.5 - f) ** 3
        w1 = t1 + t0
        w3 = t1 - t0
        w4 = w0 + t0 + 0.5 * f
        w2 = 1.0 - w0 - w1 - w3 - w4
        return w0, w1, w2, w3, w4
    if degree == 5:
        f2 = f * f
        w5 = (1.0 / 120.0) * f2 * f * f2
        w4d = (f2 - f) ** 2
        w_ = f - 0.5
        t = f2 * (f2 - 3.0)
        w0 = (1.0 / 24.0) * (0.2 + f2 + w4d) - w5
        t0 = (1.0 / 24.0) * (f2 * (f2 - 5.0) + 46.0 / 5.0)
        t1 = (-1.0 / 12.0) * w_ * (t + 4.0)
        w2 = t0 + t1
        w3 = t0 - t1
        t0 = (1.0 / 16.0) * (9.0 / 5.0 - t)
        t1 = (1.0 / 24.0) * w_ * (w4d - f2 - 5.0)
        w1 = t0 + t1
        w4 = t0 - t1
        return w0, w1, w2, w3, w4, w5
    raise ValueError(f"Unsupported B-spline degree {degree}.")


def _spline_window(coeffs, xs: tuple, degree: int, lead: tuple, partials: bool) -> list:
    """The spline at the point ``xs`` and, with ``partials``, its derivative
    in each coordinate, as ``[value, d/dx_0, ...]``.

    The window of coefficients is read in one gather from the flattened
    table. A gather through an index of several components has that index
    assembled in a kernel of its own on an accelerator. The window is then
    contracted with the weights one axis at a time, written out as a sum of
    slices: a reduction or an array stacked from the weights is a kernel of
    its own too, and the product written out over the whole window has so
    many operations that they dominate the compile time of a program.
    """
    k, ndim = degree + 1, len(xs)
    sizes = coeffs.shape[len(lead) :]
    position = jnp.zeros((), jnp.int32)
    for size, i in zip(coeffs.shape, lead):
        position = position * size + i
    weights, slopes = [], []
    for d, x in enumerate(xs):
        cell = jnp.floor(x).astype(jnp.int32)
        # the support starts ``degree // 2`` cells below, with periodic wrap
        shape = [1] * ndim
        shape[d] = k
        offsets = np.arange(k, dtype=np.int32).reshape(shape) - degree // 2
        position = position * sizes[d] + jnp.mod(cell + offsets, sizes[d])
        frac = x - cell.astype(x.dtype)
        if partials:
            w, dw = jax.jvp(lambda f: _weights_1d(f, degree), (frac,), (jnp.ones_like(frac),))
            slopes.append(dw)
        else:
            w = _weights_1d(frac, degree)
        weights.append(w)

    def contract(v, w):
        total = w[0] * v[0]
        for o in range(1, k):
            total = total + w[o] * v[o]
        return total

    out = [coeffs.reshape(-1)[position]]
    for d in range(ndim):
        slope = [contract(out[0], slopes[d])] if partials else []
        out = [contract(v, weights[d]) for v in out] + slope
    return out


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def spline_at(coeffs: jax.Array, xs: tuple, degree: int, lead: tuple = ()) -> jax.Array:
    """The spline of ``coeffs`` at one point, a tuple of scalar grid
    coordinates. ``lead`` holds integer indices of leading axes of
    ``coeffs``: they pick one grid of a table of several, and ``xs``
    addresses the remaining axes.

    The derivative is the sum of the same window with the slopes of the
    weights, not the derivative of every operation, so a gradient adds a
    few contractions to the program.
    """
    return _spline_window(coeffs, xs, degree, lead, partials=False)[0]


@partial(spline_at.defjvp, symbolic_zeros=True)
def _spline_at_jvp(degree, primals, tangents):
    coeffs, xs, lead = primals
    value, *partials = _spline_window(coeffs, xs, degree, lead, partials=True)
    is_zero = lambda t: isinstance(t, jax.custom_derivatives.SymbolicZero)
    out = jnp.zeros_like(value)
    for slope, dx in zip(partials, tangents[1]):
        if not is_zero(dx):
            out = out + slope * dx
    if not is_zero(tangents[0]):
        out = out + spline_at(tangents[0], xs, degree, lead)
    return value, out
