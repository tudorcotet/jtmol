"""Vector geometry helpers in pure JAX.

All functions are vectorized: inputs are ``[..., 3]`` arrays and the
leading batch dimensions are preserved. The value functions are ports of
``geom.hh``. :func:`pt_interior_angle` and :func:`dihedral_angle` carry
upstream's ``V_dV`` adjoints as :func:`jax.custom_jvp` rules. Every other
derivative comes from ``jax.grad``.

Autodiff safety
---------------
Upstream ``tmol`` hand-writes every adjoint kernel with explicit
case-splits for degenerate geometry (colinear atoms, zero-length
bonds, perfect 180° angles). ``jax.grad`` through ``jnp.where``
differentiates BOTH branches of every ``jnp.where``, so any division
by zero, ``sqrt(0)``, ``arccos(±1)``, ``atan2(0, 0)``, or ``norm(0)``
on the "masked-out" branch still backpropagates NaN/inf cotangents.

Every primitive below uses the double-``where`` pattern: the
denominator (or the radicand of a sqrt, or the argument of an
``atan2``) is swapped for a safe placeholder on the degenerate
branch BEFORE the unsafe op runs, then the output is rewritten to
the correct primal value AFTER. The primal path sees the true value;
the cotangent path sees a finite partial derivative.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jtmol.types import Array

# ---------------------------------------------------------------------------#
# Safe primitives
# ---------------------------------------------------------------------------#
#
# The ``eps`` values below are chosen so that ``sq > eps`` separates
# "exact zero" (padded / degenerate slots) from any physically
# plausible geometry. For single-precision (float32) coordinates,
# ``1e-12`` on a squared length corresponds to a vector magnitude
# of ``1e-6`` Å, which is below the resolution of any PDB input and
# below the noise floor of any optimizer step. For atan2 the floor is
# ``1e-30`` on ``x^2 + y^2`` because ``atan2`` only becomes ill-
# conditioned near the exact origin.

_EPS_SQ = 1e-12
_EPS_ATAN2 = 1e-30
_EPS_ACOS = 1e-7


def _safe_norm(v: Array, eps: float = _EPS_SQ) -> Array:
    """NaN-safe Euclidean norm of ``v`` ``[..., 3]``.

    Returns ``0`` on the degenerate branch (``|v|^2 <= eps``) and the
    true norm otherwise. Gradients are finite everywhere - the
    double-``where`` swaps the zero radicand for ``1.0`` inside the
    ``sqrt`` so the ``1/(2*sqrt(x))`` cotangent stays bounded.
    """
    c = _components(v)
    return _safe_sqrt(_dot(c, c), 0.0, eps)


def _safe_normalize(v: Array, eps: float = _EPS_SQ) -> Array:
    """NaN-safe unit vector of ``v`` ``[..., 3]``.

    Returns the zero vector on the degenerate branch; otherwise
    ``v / |v|``. Both primal and cotangent are finite - the
    double-``where`` on the norm makes the division safe, and the
    outer ``where`` restores the correct primal.
    """
    c = _components(v)
    sq = _dot(c, c)[..., None]
    safe = sq > eps
    norm = jnp.where(safe, jnp.sqrt(jnp.where(safe, sq, 1.0)), 1.0)
    return jnp.where(safe, v / norm, jnp.zeros_like(v))


def _safe_atan2(y: Array, x: Array, eps: float = _EPS_ATAN2) -> Array:
    """NaN-safe ``arctan2``.

    ``arctan2`` has derivative ``(-y, x) / (x^2 + y^2)``, NaN at the
    origin. Swap both args to ``(x=1, y=0)`` on the degenerate branch
    so the partial derivative is ``(0, 1) / 1 = (0, 1)`` (finite),
    then rewrite the primal to ``0`` - the correct limiting value
    for the call sites here, all of which treat ``atan2(0, 0)`` as an
    undefined angle that is always multiplied by a zero weight
    downstream.
    """
    degenerate = (y * y + x * x) < eps
    y_safe = jnp.where(degenerate, 0.0, y)
    x_safe = jnp.where(degenerate, 1.0, x)
    return jnp.where(degenerate, jnp.zeros_like(y_safe), jnp.arctan2(y_safe, x_safe))


# ---------------------------------------------------------------------------#
# Component arithmetic
# ---------------------------------------------------------------------------#
#
# The functions here hold a vector as a tuple of its three components and
# write every cross product, dot product and squared norm as a sum of
# products of components. ``jnp.sum(jnp.cross(u, v) ** 2, axis=-1)`` gives
# the same number through a concatenation followed by a reduction over an
# axis of length three, and on a CPU that reduction runs ten times slower
# when the vectors carry a batch axis of ``jax.vmap`` and an axis of length
# one, which is the shape every term has under ``fast_scorer``. On an
# accelerator a reduction ends the kernel it is compiled into, and inside a
# kernel it runs its operand's arithmetic once for every element it adds.


def _components(v) -> tuple:
    """The three components of ``v`` ``[..., 3]``, or ``v`` itself where it
    is such a tuple already.

    The distance and the angle functions of this module take a point or a
    vector in either form. A caller that differentiates with respect to
    gathered coordinates hands them over as tuples: the cotangent of an array ``[..., 3]`` is a sum of
    terms padded to their component, which an accelerator evaluates as a
    chain of branches per element, each computing its term from the start,
    while the cotangent of a component is a plain sum.
    """
    return v if isinstance(v, tuple) else (v[..., 0], v[..., 1], v[..., 2])


def _sub(a, b) -> tuple:
    """The components of ``a - b``."""
    return tuple(p - q for p, q in zip(_components(a), _components(b)))


def _cross(u: tuple, v: tuple) -> tuple:
    return (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )


def _dot(u: tuple, v: tuple) -> Array:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def _safe_sqrt(sq: Array, fill: float, eps: float = _EPS_SQ) -> Array:
    """``sqrt(sq)`` where ``sq > eps`` and ``fill`` elsewhere, with a finite
    derivative on both branches."""
    safe = sq > eps
    return jnp.where(safe, jnp.sqrt(jnp.where(safe, sq, 1.0)), fill)


# ---------------------------------------------------------------------------#
# Public API
# ---------------------------------------------------------------------------#


def distance(a: Array, b: Array) -> Array:
    """Euclidean distance between points ``a`` and ``b`` along the last axis.

    NaN-safe under ``jax.grad``: ``d/dx sqrt(x) = 1/(2 sqrt(x))`` is
    ``inf`` at ``x = 0``, which poisons every cotangent that flows
    through it. The :func:`_safe_norm` primitive handles this with
    the double-``where`` trick.
    """
    return _safe_norm(_sub(a, b))


def normalize(v: Array) -> Array:
    """Return ``v`` scaled to unit length along its last axis.

    NaN-safe for zero-length inputs: see :func:`_safe_normalize`.
    """
    return _safe_normalize(v)


def cos_interior_angle(u: Array, v: Array) -> Array:
    """Cosine of the angle between vectors ``u`` and ``v``.

    Safe against zero-length inputs (returns 0 on the degenerate
    branch) and clipped strictly inside ``(-1, 1)`` so that any
    downstream ``arccos`` stays differentiable at colinearity
    (its derivative ``-1/sqrt(1 - x^2)`` is unbounded at the
    endpoints).
    """
    u, v = _components(u), _components(v)
    dot, u_sq, v_sq = _dot(u, v), _dot(u, u), _dot(v, v)
    safe_u = u_sq > _EPS_SQ
    safe_v = v_sq > _EPS_SQ
    # Double-where on both sqrts - the cotangent of ``sqrt(0)`` is
    # inf, and would propagate into the product ``u_norm * v_norm``
    # even after ``safe_u & safe_v`` gates the quotient.
    u_norm = jnp.where(safe_u, jnp.sqrt(jnp.where(safe_u, u_sq, 1.0)), 1.0)
    v_norm = jnp.where(safe_v, jnp.sqrt(jnp.where(safe_v, v_sq, 1.0)), 1.0)
    denom_safe = safe_u & safe_v
    # Double-where on the divide - if the denominator is zero on the
    # "unsafe" branch, ``dot / denom`` still contributes to the JVP.
    denom = jnp.where(denom_safe, u_norm * v_norm, 1.0)
    cos = jnp.where(denom_safe, dot / denom, 0.0)
    # Strictly interior clip - arccos gradient is ``-1/sqrt(1-c^2)``
    # and blows up at ``|c| == 1``; the epsilon keeps grads finite
    # without measurably affecting the value.
    return jnp.clip(cos, -1.0 + _EPS_ACOS, 1.0 - _EPS_ACOS)


def _interior_angle_atan2(u: Array, v: Array) -> Array:
    """Interior angle between vectors ``u`` and ``v`` via ``atan2``.

    Mirrors the upstream ``interior_angle<Real>::V`` in ``geom.hh``::

        CR = u x v
        z_unit = CR / |CR|
        angle = 2 * atan2(CR . z_unit, |u| * |v| + u . v)

    Numerically stable across ``[0, pi]`` (arccos loses precision near
    the endpoints where ``|u . v|`` approaches ``|u| * |v|``). The
    factor of 2 and the ``|u||v| + u.v`` denominator together use the
    identity ``tan(theta/2) = sin(theta) / (1 + cos(theta))`` to avoid
    cancellation near ``theta = pi``.

    NaN-safety via :func:`_safe_norm` and :func:`_safe_atan2`:

    * ``_safe_norm`` handles the zero-length cross product (colinear
      ``u, v``) and the zero-length ``u`` / ``v`` themselves.
    * ``_safe_atan2`` handles the fully-degenerate case ``u == 0`` or
      ``v == 0`` where both ``atan2`` arguments are zero. This shows
      up at score time because padded subgraph slots gather atom
      index 0 three times over, so ``u = v = 0`` for those entries;
      the forward ``jnp.where(mask, ...)`` zeros their energy
      contribution but the cotangent still flows through both
      branches and would pollute the gradient at atom 0.
    """
    u, v = _components(u), _components(v)
    cr = _cross(u, v)
    cr_mag = _safe_sqrt(_dot(cr, cr), 0.0)
    u_norm = _safe_sqrt(_dot(u, u), 0.0)
    v_norm = _safe_sqrt(_dot(v, v), 0.0)
    # Upstream: 2 * atan2(CR . z_unit, |u|*|v| + u.v) - here ``CR . z_unit``
    # simplifies to ``|CR|`` since z_unit = CR/|CR|.
    return 2.0 * _safe_atan2(cr_mag, u_norm * v_norm + _dot(u, v))


@jax.custom_jvp
def pt_interior_angle(a: Array, b: Array, c: Array) -> Array:
    """Interior angle at point ``b`` formed by segments ``b-a`` and ``b-c``.

    Returns the angle in radians. Uses the upstream ``atan2`` formulation
    via :func:`_interior_angle_atan2` for numerical stability across
    the full ``[0, pi]`` range - especially important for hbond
    scoring, where AHD angles can sit close to ``pi`` for well-aligned
    donors and the ``arccos`` path would lose precision there.

    Gradients are computed via :func:`jax.custom_jvp` against the
    upstream analytical adjoint in ``interior_angle::V_dV`` in
    ``geom.hh``: the rule emits the closed-form ``dV/dA``, ``dV/dB``,
    ``dV/dC`` rather than differentiating ``2 * atan2(|CR|, |u|*|v| +
    u.v)``, whose roundoff differs from upstream's. On 1ubq the
    cart_angles gradient agrees with upstream to float-precision
    roundoff.
    """
    # Upstream ``pt_interior_angle::V`` in ``geom.hh`` calls
    # ``interior_angle::V(a-b, c-b)`` which uses the 2*atan2 identity
    # rather than ``arccos(cos(theta))``. The atan2 form keeps its
    # precision near 0 and pi, where ``arccos`` loses it. For hbonds AHD
    # is typically close to pi and BAH close to 2pi/3.
    return _interior_angle_atan2(_sub(a, b), _sub(c, b))


@pt_interior_angle.defjvp
def _pt_interior_angle_jvp(primals, tangents):
    """JVP for :func:`pt_interior_angle` using upstream's analytic adjoint.

    Mirrors ``pt_interior_angle::V_dV`` in ``tmol/score/common/geom.hh``,
    which sets ``dV/dA = (BA/|BA|) x z_unit / |BA|``,
    ``dV/dC = -(BC/|BC|) x z_unit / |BC|``, ``dV/dB = -(dV/dA + dV/dC)``.

    All ``|...|`` denominators go through the double-where trick so
    the JVP is finite even on degenerate / padded inputs (zero-length
    BA or BC).
    """
    a, b, c = primals
    da, db, dc = tangents

    ba, bc = _sub(a, b), _sub(c, b)
    cr = _cross(ba, bc)
    a_sq, c_sq, cr_sq = _dot(ba, ba), _dot(bc, bc), _dot(cr, cr)

    # Degenerate norms are replaced by 1, which keeps the divisions finite;
    # those slots are zeroed below.
    inv_a = 1.0 / _safe_sqrt(a_sq, 1.0)
    inv_c = 1.0 / _safe_sqrt(c_sq, 1.0)
    inv_cr = 1.0 / _safe_sqrt(cr_sq, 1.0)
    z_unit = tuple(k * inv_cr for k in cr)

    # Upstream formula:
    # dV_dA = (BA / |BA|).cross(z_unit) / |BA|
    # dV_dC = -(BC / |BC|).cross(z_unit) / |BC|
    # dV_dB = -(dV_dA + dV_dC)
    finite = (a_sq > _EPS_SQ) & (c_sq > _EPS_SQ) & (cr_sq > _EPS_SQ)
    dV_dA = tuple(
        jnp.where(finite, k * inv_a, 0.0) for k in _cross(tuple(k * inv_a for k in ba), z_unit)
    )
    dV_dC = tuple(
        jnp.where(finite, -k * inv_c, 0.0) for k in _cross(tuple(k * inv_c for k in bc), z_unit)
    )
    dV_dB = tuple(-(p + q) for p, q in zip(dV_dA, dV_dC))

    primal_out = pt_interior_angle(a, b, c)
    tangent_out = (
        _dot(dV_dA, _components(da)) + _dot(dV_dB, _components(db)) + _dot(dV_dC, _components(dc))
    )
    return primal_out, tangent_out


@jax.custom_jvp
def dihedral_angle(a: Array, b: Array, c: Array, d: Array) -> Array:
    """Signed dihedral angle (radians) defined by the four points
    ``a -> b -> c -> d``.

    Uses the stable ``atan2`` formulation
    ``atan2((n1 x n2) . u_bc, n1 . n2)`` with
    ``n1 = (b - a) x (c - b)``,
    ``n2 = (c - b) x (d - c)``,
    ``u_bc = (c - b) / |c - b|``.

    NaN-safety:

    * ``u_bc`` is built with :func:`_safe_normalize` so a degenerate
      ``b == c`` bond produces a zero axis (garbage but finite).
    * The ``atan2`` call goes through :func:`_safe_atan2` so a
      fully-degenerate geometry (e.g. padded slots where all four
      atoms are index 0, or four colinear atoms where both ``n1`` and
      ``n2`` vanish) does not NaN-poison the cotangent.

    Gradients are computed via :func:`jax.custom_jvp` against the
    upstream Blondel-Karplus analytical adjoint
    (``dihedral_angle::V_dV`` in ``tmol/score/common/geom.hh``), the
    closed-form ``-G_norm / A.A * A`` expressions rather than the
    derivative of ``atan2``, whose roundoff differs from upstream's. The
    omega, cart_torsions, cart_hxltorsions and dunbrack_rotdev gradients
    agree with upstream tmol to float precision.
    """
    b1, b2, b3 = _sub(b, a), _sub(c, b), _sub(d, c)
    n1, n2 = _cross(b1, b2), _cross(b2, b3)

    b2_sq = _dot(b2, b2)
    inv_b2 = 1.0 / _safe_sqrt(b2_sq, 1.0)
    u_bc = tuple(jnp.where(b2_sq > _EPS_SQ, k * inv_b2, 0.0) for k in b2)

    return _safe_atan2(_dot(_cross(n1, n2), u_bc), _dot(n1, n2))


@dihedral_angle.defjvp
def _dihedral_angle_jvp(primals, tangents):
    """JVP using upstream's Blondel-Karplus analytical adjoint.

    Mirrors ``dihedral_angle<Real>::V_dV`` in ``geom.hh`` (Blondel,
    Karplus, J. Comput. Chem. 1996). Let::

        F = I - J
        G = J - K
        H = L - K
        A = F x G
        B = H x G

    then::

        dV_dI = -(|G| / A.A) * A
        dV_dJ =  (|G| / A.A) * A + (F.G / (A.A * |G|)) * A
                                  - (H.G / (B.B * |G|)) * B
        dV_dK = -(|G| / B.B) * B - (F.G / (A.A * |G|)) * A
                                  + (H.G / (B.B * |G|)) * B
        dV_dL =  (|G| / B.B) * B

    All denominators use the double-where pattern so the JVP is
    well-defined on degenerate inputs (zero-length G, colinear I-J-K
    or J-K-L).
    """
    I, J, K, L = primals
    dI, dJ, dK, dL = tangents

    F, G, H = _sub(I, J), _sub(J, K), _sub(L, K)
    A, B = _cross(F, G), _cross(H, G)
    A2, B2, G2 = _dot(A, A), _dot(B, B), _dot(G, G)

    safe_A = A2 > _EPS_SQ
    safe_B = B2 > _EPS_SQ
    safe_G = G2 > _EPS_SQ

    # Degenerate denominators are replaced by 1, which keeps the divisions
    # finite; those slots are zeroed below.
    G_norm = _safe_sqrt(G2, 1.0)
    inv_A2 = 1.0 / jnp.where(safe_A, A2, 1.0)
    inv_B2 = 1.0 / jnp.where(safe_B, B2, 1.0)
    inv_G = 1.0 / G_norm

    # Upstream Blondel-Karplus closed form:
    coef_A_dI = -G_norm * inv_A2
    coef_A_extra = _dot(F, G) * inv_A2 * inv_G
    coef_B_dK = -G_norm * inv_B2
    coef_B_extra = _dot(H, G) * inv_B2 * inv_G

    # Degenerate slots get zero, so that padded entries add nothing to the
    # gradient.
    finite = safe_A & safe_B & safe_G
    masked = lambda v: tuple(jnp.where(finite, k, 0.0) for k in v)
    dV_dI = masked(tuple(coef_A_dI * a for a in A))
    dV_dL = masked(tuple(-coef_B_dK * b for b in B))
    dV_dJ = masked(
        tuple(-coef_A_dI * a + coef_A_extra * a - coef_B_extra * b for a, b in zip(A, B))
    )
    dV_dK = masked(tuple(coef_B_dK * b - coef_A_extra * a + coef_B_extra * b for a, b in zip(A, B)))

    primal_out = dihedral_angle(I, J, K, L)
    tangent_out = (
        _dot(dV_dI, _components(dI))
        + _dot(dV_dJ, _components(dJ))
        + _dot(dV_dK, _components(dK))
        + _dot(dV_dL, _components(dL))
    )
    return primal_out, tangent_out


__all__ = [
    "cos_interior_angle",
    "dihedral_angle",
    "distance",
    "normalize",
    "pt_interior_angle",
]
