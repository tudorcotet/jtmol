"""Pure-JAX port of the parts of ``tmol.numeric`` that jtmol uses.

* :mod:`jtmol.numeric.bspline` evaluates periodic B-splines, as the
  Ramachandran, omega and Dunbrack terms read their tables.
* :mod:`jtmol.numeric.dihedrals` computes dihedral angles, matching
  :func:`tmol.numeric.dihedrals.coord_dihedrals`.
"""

from __future__ import annotations

from jtmol.numeric.bspline import spline_at
from jtmol.numeric.dihedrals import coord_dihedrals

__all__ = ["spline_at", "coord_dihedrals"]
