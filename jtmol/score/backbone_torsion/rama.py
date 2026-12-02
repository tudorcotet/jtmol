"""Ramachandran (rama) scoring in pure JAX.

This module exposes:

* :func:`rama_score` - a small, jit-safe scalar evaluator of a bicubic
  B-spline on a pre-filtered energy-coefficient grid at ``(phi, psi)``.
  It reads a packed ``[n_tables, n_phi, n_psi]`` coefficient grid at an
  integer table index.
* :class:`RamaDatabaseAccess` - a helper that wraps
  :class:`~jtmol.database.scoring.rama.RamaDatabase`, pre-filters every
  energy grid into B-spline coefficients and exposes the packed
  coefficient array, the ``bbstart``/``bbstep`` of the tables, and the
  table indices of every residue name.
* :func:`lookup_table_indices` - the table indices of the residue names of
  a lookup, shared with the omega tables.

Every residue name has two table indices: one for the canonical context
and one for the "prepro" context (upper neighbour == PRO). The upstream
kernel selects between them via
``block_type_rama_table[bt][upper_nbr_is_pro]``. The per-pose helper in
:mod:`~jtmol.score.backbone_torsion.backbone_torsion_energy_term` walks
``inter_residue_connections`` and picks the prepro index when the next
residue is proline.
"""

from __future__ import annotations

from typing import Any, Optional

import jax.numpy as jnp
import numpy as np

from jtmol.score.dunbrack.potentials import bspline3_coeffs_for_2d_table
from jtmol.database.scoring.rama import RamaDatabase
from jtmol.score.backbone_torsion.potentials import rama_potential
from jtmol.types import Array, as_jnp


def lookup_table_indices(lookup: Any, tables: Any) -> tuple:
    """The tables with distinct ``table_id``, in order of first appearance,
    and the indices into them by residue name of the ``lookup`` rows as a
    pair (non-prepro, prepro). An index is -1 where the lookup has no row
    for that context or names no table. A later row overrides an earlier
    one for the same residue and context.
    """
    first: dict = {}
    for t in tables:
        first.setdefault(t.table_id, t)
    index = {table_id: i for i, table_id in enumerate(first)}
    by_name: dict = {}
    for row in lookup:
        # "_" or any other upper residue but PRO is the non-prepro context.
        pair = by_name.setdefault(row.res_middle, [-1, -1])
        pair[row.res_upper == "PRO"] = index.get(row.table_id, -1)
    return list(first.values()), {name: tuple(pair) for name, pair in by_name.items()}


def rama_score(
    phi: Array,
    psi: Array,
    aa_type: Array,
    rama_table: Array,
    bbstart: Optional[Array] = None,
    bbstep: Optional[Array] = None,
) -> Array:
    """Bicubic B-spline Ramachandran energy for a single ``(phi, psi)`` sample.

    Parameters
    ----------
    phi, psi
        Scalar JAX arrays (radians). Dihedral angles are expected in
        ``[-pi, pi]`` but the periodic gather inside the B-spline
        evaluator wraps any convention modulo ``2*pi``.
    aa_type
        Scalar integer index into the leading axis of ``rama_table``
        (typically the residue's position in the canonical 20-AA list).
        Negative values zero the result, matching the "no table for
        this residue" convention.
    rama_table
        ``float[n_aa, n_phi, n_psi]`` packed B-spline coefficient grid.
        Each plane is prefiltered from an energy table by
        :class:`RamaDatabaseAccess`.
    bbstart, bbstep
        Optional ``float[2]`` start and step for the table axes
        (radians). When omitted, defaults to the canonical
        ``[-pi, -pi]`` start with ``2*pi / n_phi`` step - which is what
        the upstream tmol rama tables use.

    Returns
    -------
    jnp.ndarray
        Scalar energy (kcal/mol). Zero if ``aa_type < 0``.
    """
    n_phi = rama_table.shape[1]
    n_psi = rama_table.shape[2]

    if bbstart is None:
        bbstart = jnp.array([-jnp.pi, -jnp.pi], dtype=jnp.float32)
    if bbstep is None:
        bbstep = jnp.array(
            [2.0 * jnp.pi / n_phi, 2.0 * jnp.pi / n_psi],
            dtype=jnp.float32,
        )

    return rama_potential(phi, psi, aa_type, rama_table, bbstart, bbstep)


class RamaDatabaseAccess:
    """Pack a :class:`RamaDatabase` into JAX-ready arrays.

    Attributes
    ----------
    rama_table
        ``jnp.ndarray[n_tables, n_phi, n_psi]`` B-spline coefficient grids,
        one per distinct table of the database. Each plane is pre-filtered
        with :func:`~jtmol.score.dunbrack.potentials.bspline3_coeffs_for_2d_table`
        (Thevenaz-Blu-Unser, periodic boundary), so :func:`rama_score` is a
        pure cubic-B-spline interpolation, matching upstream tmol's
        ``ndspline<2, 3>::interpolate``.
    bbstart
        ``jnp.ndarray[2]`` start of the first table (radians).
    bbstep
        ``jnp.ndarray[2]`` step of the first table (radians).
    name_to_table_idx_2
        Table indices (non-prepro, prepro) by residue name, from
        :func:`lookup_table_indices`.
    """

    __slots__ = ("rama_table", "bbstart", "bbstep", "name_to_table_idx_2")

    def __init__(self, rama_database: RamaDatabase):
        tables, self.name_to_table_idx_2 = lookup_table_indices(
            rama_database.rama_lookup, rama_database.rama_tables
        )
        stacked = np.stack([np.asarray(t.table, dtype=np.float32) for t in tables])
        self.rama_table = as_jnp(bspline3_coeffs_for_2d_table(stacked))
        self.bbstart = as_jnp(np.asarray(tables[0].bbstart, dtype=np.float32))
        self.bbstep = as_jnp(np.asarray(tables[0].bbstep, dtype=np.float32))


__all__ = [
    "RamaDatabaseAccess",
    "lookup_table_indices",
    "rama_score",
]
