"""Dunbrack rotamer-library energy term for jtmol.

Pure-JAX port of ``tmol.score.dunbrack``. Implements the three Dunbrack
channels (``rot``, ``rotdev``, ``semirot``) over a :class:`PoseStack`,
reading the rotamer libraries of
:mod:`jtmol.database.scoring.dunbrack_libraries`.

Public surface
--------------
* :class:`DunbrackEnergyTerm` -- the energy-term entry point.
* :func:`dunbrack_rotdev_score`, :func:`dunbrack_semirot_score` -- low-level
  scoring primitives, importable on their own.
"""

from jtmol.score.dunbrack.dunbrack_energy_term import (
    DunbrackEnergyTerm,
    DunbrackTermState,
)
from jtmol.score.dunbrack.potentials import (
    classify_rotamer_bin,
    dunbrack_rotdev_score,
    dunbrack_semirot_score,
)

__all__ = [
    "DunbrackEnergyTerm",
    "DunbrackTermState",
    "classify_rotamer_bin",
    "dunbrack_rotdev_score",
    "dunbrack_semirot_score",
]
