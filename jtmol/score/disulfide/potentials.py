"""Pure-JAX disulfide pair potential.

The upstream tmol disulfide term (``tmol/score/disulfide/potentials/``)
evaluates, for every Cys-Cys pair in chemical-bonding range, a weighted
sum of four 1-D potentials:

1. **S-S distance** - a skew-normal Weibull-like log-density of
   ``ssdist = |SG_i - SG_j|``.
2. **CA-CB-S angle, each cysteine** - a von Mises at ``angle(CB, SG, SG')``.
3. **CB-S-S-CB dihedral** - a mixture of two von Mises peaks at the
   ``dihedral(CB_i, SG_i, SG_j, CB_j)`` angle.
4. **CA-CB-S-S dihedral, each cysteine** - a mixture of three von Mises
   peaks at the ``dihedral(CA, CB, SG, SG')`` angle.

All components and their weights come from the small global-parameter
struct baked into :class:`jtmol.database.scoring.disulfide.DisulfideDatabase`
via the bundled ``disulfide.yaml``. The function is ``jit``-safe,
``vmap``-friendly, and has no Python-level control flow that depends on
the (traced) coordinates.

The potentials are implemented with stable numerics: all mixture
log-sum-exp steps add a ``MEST = exp(-20)`` floor before the outer
log, matching the upstream C++ reference. The Rosetta-derived fits in
``disulfide.yaml`` are Weibull / von Mises densities.
"""

from __future__ import annotations

import math

import jax.numpy as jnp

from jtmol.score.common.geom import (
    dihedral_angle,
    distance,
    pt_interior_angle,
)
from jtmol.types import Array


# ``exp(-20)`` floor inside the outer ``log`` of each mixture-of-peaks
# term. Matches the upstream C++ implementation (``MEST = exp(-20.0)``).
_MEST = math.exp(-20.0)


def _distance_score(ssdist: Array, p) -> Array:
    """Skew-normal (Weibull-flavoured) log-density at ``ssdist``."""
    z = (ssdist - p["d_location"]) / p["d_scale"]
    # ``erfc(-a z / sqrt(2))`` is the skewness factor.
    erfc_arg = -p["d_shape"] * z / jnp.sqrt(2.0)
    return 0.5 * z * z - jnp.log(jax_erfc(erfc_arg) + _MEST)


def jax_erfc(x: Array) -> Array:
    """Accurate ``erfc(x)`` via :func:`jax.scipy.special.erfc`.

    Was ``1 - erf(x)``, which catastrophically cancels for large ``x``
    (erf rounds to >=1 -> erfc 0 or slightly negative). That both (a)
    broke ``_distance_score``'s ``log(erfc + MEST)`` under jit (erfc+MEST
    collapsed to 0 -> log=-inf -> +inf score on strained disulfides) and
    (b) gave slightly wrong values. ``jax.scipy.special.erfc`` is accurate
    and always >= 0, matching upstream's ``std::erfc``.
    """
    from jax.scipy.special import erfc

    return erfc(x)


def _vm1_score(angle: Array, logA: Array, kappa: Array, mu: Array) -> Array:
    """Negative log of a single von Mises density (up to normalisation)."""
    return -logA - kappa * jnp.cos(angle - mu)


def _vm_mixture_score(angle: Array, logAs, kappas, mus) -> Array:
    """-log of a sum-of-von-Mises mixture with a numerical floor.

    ``logAs``, ``kappas``, ``mus`` are tuples of arrays (one per peak).
    """
    exps = [jnp.exp(lA) * jnp.exp(k * jnp.cos(angle - m)) for lA, k, m in zip(logAs, kappas, mus)]
    total = exps[0]
    for e in exps[1:]:
        total = total + e
    return -jnp.log(total + _MEST)


def disulfide_pair_E(
    ca_i: Array,
    cb_i: Array,
    sg_i: Array,
    ca_j: Array,
    cb_j: Array,
    sg_j: Array,
    params,
    mirror_i=1.0,
    mirror_j=1.0,
) -> Array:
    """Energy of one Cys-Cys pair.

    Parameters
    ----------
    ca_i, cb_i, sg_i, ca_j, cb_j, sg_j:
        ``[..., 3]`` coordinates of the two cysteines' CA / CB / SG atoms.
        All six must share a common broadcast shape; the pair energy is
        computed element-wise over the leading batch dimensions.
    params:
        Mapping with the 26 disulfide global parameters (see
        :class:`jtmol.database.scoring.disulfide.DisulfideGlobalParameters`).
        Accepts either a ``dict`` or an object with attribute access.
    mirror_i, mirror_j:
        -1 for a D-cysteine, else 1. Reflecting a residue negates the
        dihedrals it contributes, so a D-cysteine reads the L statistics at
        the negated CA-CB-S-S dihedral, and a D-D pair at the negated
        CB-S-S-CB dihedral. An L-D pair reads the mixed CB-S-S-CB
        distribution, which is symmetric.

    Returns
    -------
    ``float32[...]`` - the weighted sum of the four 1-D potentials, minus
    the global ``shift`` constant. Broadcasts over the leading batch
    dimensions of the coordinate inputs.
    """
    return disulfide_internal_E(
        distance(sg_i, sg_j),
        pt_interior_angle(cb_i, sg_i, sg_j),
        pt_interior_angle(cb_j, sg_j, sg_i),
        dihedral_angle(cb_i, sg_i, sg_j, cb_j),
        dihedral_angle(ca_i, cb_i, sg_i, sg_j),
        dihedral_angle(ca_j, cb_j, sg_j, sg_i),
        params,
        mirror_i,
        mirror_j,
    )


def disulfide_internal_E(
    ssdist: Array,
    ang_i: Array,
    ang_j: Array,
    dihed_ss: Array,
    dihed_cs_i: Array,
    dihed_cs_j: Array,
    params,
    mirror_i=1.0,
    mirror_j=1.0,
) -> Array:
    """Energy of one Cys-Cys pair from its internal coordinates.

    ``ssdist`` is the S-S distance, ``ang_i`` and ``ang_j`` the CB-S-S angles,
    ``dihed_ss`` the CB-S-S-CB dihedral and ``dihed_cs_i`` and ``dihed_cs_j``
    the CA-CB-S-S dihedrals, as :func:`disulfide_pair_E` measures them. The
    other arguments are those of :func:`disulfide_pair_E`.
    """
    p = _params_as_dict(params)
    dihed_cs_i = mirror_i * dihed_cs_i
    dihed_cs_j = mirror_j * dihed_cs_j

    e = -p["shift"]

    # Distance.
    e = e + p["wt_len"] * _distance_score(ssdist, p)

    # CA-CB-S angles.
    e = e + p["wt_ang"] * _vm1_score(ang_i, p["a_logA"], p["a_kappa"], p["a_mu"])
    e = e + p["wt_ang"] * _vm1_score(ang_j, p["a_logA"], p["a_kappa"], p["a_mu"])

    # CB-S-S-CB dihedral (2-peak mixture).
    homochiral = _vm_mixture_score(
        mirror_i * dihed_ss,
        (p["dss_logA1"], p["dss_logA2"]),
        (p["dss_kappa1"], p["dss_kappa2"]),
        (p["dss_mu1"], p["dss_mu2"]),
    )
    mixed = _vm_mixture_score(
        dihed_ss,
        (p["dss_mixed_logA1"], p["dss_mixed_logA2"]),
        (p["dss_mixed_kappa1"], p["dss_mixed_kappa2"]),
        (p["dss_mixed_mu1"], p["dss_mixed_mu2"]),
    )
    e = e + p["wt_dih_ss"] * jnp.where(mirror_i == mirror_j, homochiral, mixed)

    # CA-CB-S-S dihedrals (3-peak mixture, once per cysteine).
    logAs = (p["dcs_logA1"], p["dcs_logA2"], p["dcs_logA3"])
    kappas = (p["dcs_kappa1"], p["dcs_kappa2"], p["dcs_kappa3"])
    mus = (p["dcs_mu1"], p["dcs_mu2"], p["dcs_mu3"])
    e = e + p["wt_dih_cs"] * _vm_mixture_score(dihed_cs_i, logAs, kappas, mus)
    e = e + p["wt_dih_cs"] * _vm_mixture_score(dihed_cs_j, logAs, kappas, mus)

    return e


def _params_as_dict(params) -> dict:
    """Accept either a mapping or an attrs-style struct."""
    if isinstance(params, dict):
        return params
    # attrs / plain object - read attributes lazily on first use.
    names = (
        "d_location",
        "d_scale",
        "d_shape",
        "a_logA",
        "a_kappa",
        "a_mu",
        "dss_logA1",
        "dss_kappa1",
        "dss_mu1",
        "dss_logA2",
        "dss_kappa2",
        "dss_mu2",
        "dcs_logA1",
        "dcs_mu1",
        "dcs_kappa1",
        "dcs_logA2",
        "dcs_mu2",
        "dcs_kappa2",
        "dcs_logA3",
        "dcs_mu3",
        "dcs_kappa3",
        "wt_dih_ss",
        "wt_dih_cs",
        "wt_ang",
        "wt_len",
        "shift",
        "dss_mixed_logA1",
        "dss_mixed_kappa1",
        "dss_mixed_mu1",
        "dss_mixed_logA2",
        "dss_mixed_kappa2",
        "dss_mixed_mu2",
    )
    return {n: getattr(params, n) for n in names}


__all__ = ["disulfide_internal_E", "disulfide_pair_E"]
