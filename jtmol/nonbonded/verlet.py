"""Verlet neighbour list: every atom pair within ``cutoff + skin``.

The list is built on the host with a k-d tree range query, so it is exact and
has no cap on the number of neighbours of an atom (the cell list of
``score/common/neighbor_list.build_cell_list`` keeps the closest 512). The
terms apply their own cutoff to the candidate pairs at evaluation time, so
the energy over the list equals the energy over all pairs within the cutoff,
and so does its gradient.

Differentiability
-----------------
The list is a set of integer index pairs and carries no gradient. The
gradient flows through the coordinates via ``r = |r_i - r_j|``, with the
candidate set held constant, as in the neighbour lists of MD codes (LAMMPS,
OpenMM, jax-md). A rebuild is host-side Python with dynamic shapes. The
energy is continuous across a rebuild because the cutoff mask selects the
same pairs from any complete candidate set.

Rebuild threshold
-----------------
If every atom moved at most ``D`` from where the list was built and
``D <= skin/2``, then every pair within ``cutoff`` now was a candidate then:
    r_ref <= r_new + |dr_i| + |dr_j| <= cutoff + 2D <= cutoff + skin.
So a list stays complete until some atom moves more than ``skin/2``, which is
the test the scorers that hold a list apply before reusing it.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import numpy as np
from scipy.spatial import cKDTree

from jtmol.score.common.take import stable_argsort


# --------------------------------------------------------------------------- #
# Candidate build: uncapped exact range query (host / numpy, non-differentiable) #
# --------------------------------------------------------------------------- #


def _candidate_pairs(
    coords_np: np.ndarray, radius: float, real_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """All real (i<j) pairs with |r_i - r_j| <= radius, sorted by (i, j).

    UNCAPPED and EXACT: a k-d tree range query returns every pair within the
    radius. Returns global atom indices.
    """
    coords_np = np.asarray(coords_np, dtype=np.float64)
    real_idx = np.asarray(real_idx, dtype=np.int64)
    M = int(real_idx.size)
    if M < 2:
        e = np.empty(0, dtype=np.int32)
        return e, e.copy()

    pairs = cKDTree(coords_np[real_idx]).query_pairs(float(radius), output_type="ndarray")
    gi, gj = real_idx[pairs[:, 0]], real_idx[pairs[:, 1]]  # query_pairs gives i < j
    # Two stable passes order the pairs by (i, j), as np.lexsort((gj, gi)) does.
    order = stable_argsort(gj, coords_np.shape[0])
    order = order[stable_argsort(gi[order], coords_np.shape[0])]
    return gi[order].astype(np.int32), gj[order].astype(np.int32)


# --------------------------------------------------------------------------- #
# The list                                                                    #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class VerletList:
    """Candidate pairs and the skin they were built with.

    ``pairs_i`` / ``pairs_j``: int32[E] candidate pairs (i<j), within
    ``cutoff + skin`` at build time.
    """

    pairs_i: jax.Array
    pairs_j: jax.Array
    skin: float


def resolve_param_db(param_db):
    """``param_db``, or the default database when it is None."""
    if param_db is None:
        from jtmol.database import ParameterDatabase

        param_db = ParameterDatabase.get_default()
    return param_db


def _coords_np(coords) -> np.ndarray:
    return np.asarray(coords, dtype=np.float64)


def build_verlet_list(coords, cutoff: float, skin: float = 1.0, atom_is_real=None) -> VerletList:
    """Build the uncapped candidate list at radius ``cutoff + skin``.

    ``coords``: [N,3]. ``atom_is_real``: optional bool[N] (default: all real).
    """
    c = _coords_np(coords)
    if c.ndim != 2 or c.shape[-1] != 3:
        raise ValueError(f"coords must be [N,3], got {c.shape}")
    N = c.shape[0]
    if atom_is_real is None:
        real_idx = np.arange(N, dtype=np.int64)
    else:
        real_idx = np.nonzero(np.asarray(atom_is_real, dtype=bool))[0].astype(np.int64)
    if skin <= 0.0:
        raise ValueError("skin must be > 0 (skin==0 has no displacement margin)")

    pi, pj = _candidate_pairs(c, float(cutoff) + float(skin), real_idx)
    return VerletList(
        # device_put, not jnp.asarray: the latter compiles a conversion for
        # every new array shape, and each list has its own length.
        pairs_i=jax.device_put(pi),
        pairs_j=jax.device_put(pj),
        skin=float(skin),
    )
