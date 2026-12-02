"""Chemical constants for jtmol.

Ported verbatim from ``tmol.chemical.constants``.
"""

from __future__ import annotations

from typing import Dict


# MAX_SIG_BOND_SEPARATION: The maximum significant bond separation.
#
# The number of chemical bonds between a pair of atoms is needed exactly
# while it is below this value. At or above this value, the exact number
# is no more informative to scoring than knowing it is not less than this
# maximum.
#
# e.g. The C atom on residue i and the N atom on residue i+2 are 4 chemical bonds
# apart. Knowing this exactly impacts how these two atoms are scored against each
# other. The N atom on residue i and the C atom on residue i+2 are 8 chemical bonds
# apart; no part of scoring will differentiate between an atom pair 8 chemical bonds
# apart and a pair that is 6 chemical bonds apart, so if MAX_SACS is 6, then the
# separation between this second pair of atoms can be given as 6 (perhaps because
# computing this distance exactly is slow) without affecting the score.
MAX_SIG_BOND_SEPARATION: int = 6


# MAX_PATHS_FROM_CONNECTION:
#
# The maximum number of paths coming from a particular block type's connection.
# This is 13: 1 for the connection atom itself, 3 for the up-to-3 neighbors
# of that atom, and another 9 for the up-to-3 neighbors of each of those.
#
# The value follows from the maximum number of bonds to other atoms:
# sum( 0 <= i <= 2, (MAX_N_BONDS_TO_OTHER_ATOMS - 1) ^ i )
# where MAX_N_BONDS_TO_OTHER_ATOMS is 4.
MAX_PATHS_FROM_CONNECTION: int = 13


# Canonical three-letter codes for the 20 proteinogenic amino acids
# and their one-letter shorthand counterparts. These mappings are used by
# upstream downstream io and scoring code and are included here as top-level
# attributes so callers can ``from jtmol.chemical.constants import one2three``.
one2three: Dict[str, str] = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
    "M": "MET",
    "N": "ASN",
    "P": "PRO",
    "Q": "GLN",
    "R": "ARG",
    "S": "SER",
    "T": "THR",
    "V": "VAL",
    "W": "TRP",
    "Y": "TYR",
}


three2one: Dict[str, str] = {v: k for k, v in one2three.items()}


#: Canonical amino acid three-letter list (in the insertion order of ``one2three``).
canonical_aa_3letter: tuple = tuple(one2three.values())


#: Canonical amino acid one-letter list.
canonical_aa_1letter: tuple = tuple(one2three.keys())


#: ``name3`` of the DNA and RNA nucleotides. The RNA block types are named
#: RA, RC, RG and RU; their ``name3`` is the PDB residue name.
nucleic_acid_3letter: tuple = ("DA", "DC", "DG", "DT", "A", "C", "G", "U")


#: ``name3`` of the residues in the default palette. The amino acids come
#: first so that their block-type indices do not depend on what follows.
default_palette_3letter: tuple = canonical_aa_3letter + nucleic_acid_3letter


__all__ = [
    "MAX_SIG_BOND_SEPARATION",
    "MAX_PATHS_FROM_CONNECTION",
    "one2three",
    "three2one",
    "canonical_aa_3letter",
    "canonical_aa_1letter",
    "nucleic_acid_3letter",
    "default_palette_3letter",
]
