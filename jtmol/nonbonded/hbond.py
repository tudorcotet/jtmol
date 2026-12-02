"""Donor x acceptor edge list for hbond on a Verlet list.

The dense hbond term enumerates every (donor, acceptor) slot, ``[P, D, A]``
(17136 pairs on 1ubq, almost all beyond the A-H cutoff), and masks by
``ah_dist < max_ah_dist`` (about 3.11 A). :func:`hbond_verlet_state` keeps
only the donor-H x acceptor pairs a Verlet list places within that cutoff
plus the skin:

  1. The Verlet list is built over the hbond atoms only (the polar H of each
     donor and each acceptor heavy atom, two disjoint sets) at
     ``cutoff = max_ah_dist``.
  2. Each candidate pair is oriented into (donor_slot, acceptor_slot) through
     atom -> slot maps. H-H and A-A pairs are dropped.
  3. Each edge gathers its D/H/A/B/B0 atoms and its (donor_type,
     acceptor_type) polynomials, weight and hybridization as the dense path
     does, and its count-pair separation from the dense
     ``donor_acceptor_bond_sep`` matrix.

The dense kept set is ``{(d,a): ah_dist < max_ah_dist and cp_sep >= 5}``. The
candidate radius ``max_ah_dist + skin`` holds every pair within the cutoff, so
the same mask on the edges keeps the same pairs, and the edge sum equals the
dense sum up to summation order. A larger radius adds only masked-out edges.

Importing this module turns on ``jax_enable_x64`` for the whole process, as
importing :mod:`jtmol.score.hbond` does: the degree-10 hbond polynomials need
float64 to match upstream.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

from jtmol.nonbonded.verlet import build_verlet_list  # noqa: E402
from jtmol.score.hbond.params import HBondGlobalParams  # noqa: E402


@dataclass(frozen=True)
class HBondVerletState:
    """Per-edge donor x acceptor work list for hbond on a Verlet list.

    All arrays are length ``E``, the number of donor-H x acceptor edges within
    the A-H cutoff plus the skin. ``edge_{H,D,A,B,B0}`` are int32 atom indices
    into the coordinates. The other fields are per-edge constants gathered by
    ``(donor_type, acceptor_type)`` as the dense path gathers its
    ``[P, D, A]`` grids.
    """

    edge_H: jax.Array  # int32[E] polar-H atom index
    edge_D: jax.Array  # int32[E] donor heavy atom index
    edge_A: jax.Array  # int32[E] acceptor atom index
    edge_B: jax.Array  # int32[E] acceptor base atom index
    edge_B0: jax.Array  # int32[E] acceptor base0 atom index
    edge_hyb: jax.Array  # int32[E] acceptor hybridization enum
    edge_weight: jax.Array  # f32[E] pair weight (donor_w * acceptor_w)
    edge_ahdist: jax.Array  # f64[E, 15] packed AH-distance polynomial
    edge_ahd: jax.Array  # f64[E, 15] packed AHD-angle polynomial
    edge_bah: jax.Array  # f64[E, 15] packed cos(BAH) polynomial
    edge_cp_sep: jax.Array  # int32[E] donor-acceptor bond separation (count-pair)
    gp: HBondGlobalParams  # scalar knobs incl. max_ah_dist


def hbond_verlet_state(dense, coords_PN3, skin: float = 1.0) -> HBondVerletState:
    """Donor x acceptor edge list for ``P`` conformations of one topology.

    ``dense`` is the pose's :class:`HBondParams`. An edge is kept when its
    donor H and acceptor are within ``max_ah_dist + skin`` in any
    conformation, so the list is complete for each of them.
    """
    ap = dense.atom_params
    dH = np.asarray(ap.donor_H_atom)[0]  # [D] polar-H atom idx (-1 pad)
    dHeavy = np.asarray(ap.donor_heavy_atom)[0]  # [D]
    dType = np.asarray(ap.donor_type)[0]  # [D]
    aA = np.asarray(ap.acceptor_atom)[0]  # [A] acceptor atom idx (-1 pad)
    aB = np.asarray(ap.acceptor_base)[0]  # [A]
    aB0 = np.asarray(ap.acceptor_base0)[0]  # [A]
    aType = np.asarray(ap.acceptor_type)[0]  # [A]

    coords = np.asarray(coords_PN3, dtype=np.float64)  # [P, N, 3]
    N = coords.shape[1]

    cut = float(np.asarray(dense.global_params.max_ah_dist))

    # atom -> slot maps (donor-H and acceptor atom sets are disjoint: H vs heavy).
    valid_d = dH >= 0
    valid_a = aA >= 0
    part_mask = np.zeros(N, dtype=bool)  # hbond-participating atoms
    part_mask[dH[valid_d]] = True
    part_mask[aA[valid_a]] = True
    atom_to_don = np.full(N, -1, dtype=np.int64)
    atom_to_don[dH[valid_d]] = np.nonzero(valid_d)[0]
    atom_to_acc = np.full(N, -1, dtype=np.int64)
    atom_to_acc[aA[valid_a]] = np.nonzero(valid_a)[0]

    keys = []
    for coords_p in coords:
        # Verlet candidates over the participating atoms only, at the A-H cutoff.
        vl = build_verlet_list(coords_p, cut, skin, atom_is_real=part_mask)
        pi = np.asarray(vl.pairs_i)
        pj = np.asarray(vl.pairs_j)

        # Orient each candidate (i<j) pair into (donor_slot, acceptor_slot). ok1/ok2
        # are mutually exclusive (an atom can't be both donor-H and acceptor), so no
        # pair is double-counted.
        d1, a1 = atom_to_don[pi], atom_to_acc[pj]
        ok1 = (d1 >= 0) & (a1 >= 0)
        d2, a2 = atom_to_don[pj], atom_to_acc[pi]
        ok2 = (d2 >= 0) & (a2 >= 0)
        keys.append(
            np.concatenate([d1[ok1], d2[ok2]]) * aA.shape[0] + np.concatenate([a1[ok1], a2[ok2]])
        )
    edge_d, edge_a = np.divmod(np.unique(np.concatenate(keys)), aA.shape[0])

    # Per-edge params, gathered EXACTLY like the dense [P,D,A] grid: by slot for
    # coords/atom-indices, by (donor_type, acceptor_type) for the pair tables.
    dt = dType[edge_d]
    at = aType[edge_a]
    weight = np.asarray(dense.pair_params.weight)  # [nd, na] f32
    hyb = np.asarray(dense.pair_params.acceptor_hybridization)  # [nd, na] i32
    ahdist = np.asarray(dense.polynomials.AHdist_poly)  # [nd, na, 15] f64
    cosahd = np.asarray(dense.polynomials.cosAHD_poly)
    cosbah = np.asarray(dense.polynomials.cosBAH_poly)
    cp = np.asarray(dense.donor_acceptor_bond_sep)[0]  # [D, A] i32

    # device_put, not jnp.asarray: the latter compiles a conversion for every
    # new array shape, and the edge count differs for each structure.
    return HBondVerletState(
        edge_H=jax.device_put(dH[edge_d].astype(np.int32)),
        edge_D=jax.device_put(dHeavy[edge_d].astype(np.int32)),
        edge_A=jax.device_put(aA[edge_a].astype(np.int32)),
        edge_B=jax.device_put(aB[edge_a].astype(np.int32)),
        edge_B0=jax.device_put(aB0[edge_a].astype(np.int32)),
        edge_hyb=jax.device_put(hyb[dt, at].astype(np.int32)),
        edge_weight=jax.device_put(weight[dt, at]),
        edge_ahdist=jax.device_put(ahdist[dt, at]),
        edge_ahd=jax.device_put(cosahd[dt, at]),
        edge_bah=jax.device_put(cosbah[dt, at]),
        edge_cp_sep=jax.device_put(cp[edge_d, edge_a].astype(np.int32)),
        gp=dense.global_params,
    )
