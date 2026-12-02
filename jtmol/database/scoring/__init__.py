"""JAX-friendly port of ``tmol.database.scoring``.

Exposes one :class:`ScoringDatabase` aggregating every scoring-term
sub-database, plus a :meth:`ScoringDatabase.from_file` classmethod that
reads the full set of YAMLs and ``.npz`` tables from a directory.

Individual term databases live in submodules and can also be loaded
and used in isolation:

* :mod:`.ljlk` - Lennard-Jones / Lazaridis-Karplus parameters.
* :mod:`.elec` - electrostatics (sigmoidal dielectric) parameters.
* :mod:`.hbond` - hydrogen-bond donor/acceptor + polynomial parameters.
* :mod:`.cartbonded` - Cartesian-bonded per-residue bond/angle/torsion
  parameters.
* :mod:`.ref` - per-residue reference energies.
* :mod:`.rama` - Ramachandran energy-grid mappings (tables read from
  ``rama.npz``).
* :mod:`.omega_bbdep` - backbone-dependent omega mean / sigma tables
  (read from ``omega_bbdep.npz``).
* :mod:`.dunbrack_libraries` - rotamer libraries (read from
  ``dunbrack.npz``).
* :mod:`.disulfide` - disulfide polynomial / gaussian mixture globals.
"""

from __future__ import annotations

import os

import attr

from .cartbonded import CartBondedDatabase
from .disulfide import DisulfideDatabase
from .genbonded import GenBondedDatabase
from .dunbrack_libraries import DunbrackRotamerLibrary
from .elec import ElecDatabase
from .hbond import HBondDatabase
from .ljlk import LJLKDatabase
from .metal_coordination import MetalCoordinationDatabase
from .na_torsion import NaTorsionDatabase
from .omega_bbdep import OmegaBBDepDatabase
from .rama import RamaDatabase
from .ref import RefDatabase


# Residue sets written by a support script, merged into the databases at load.
GENERATED_ELEC_FILES = (
    "elec_d_amino_acids.yaml",
    "elec_metal_ions.yaml",
    "elec_metal_clusters.yaml",
)
GENERATED_CARTBONDED_FILES = (
    "cartbonded_d_amino_acids.yaml",
    "cartbonded_metal_clusters.yaml",
)
GENERATED_REF_FILES = ("ref_d_amino_acids.yaml",)


@attr.s(auto_attribs=True, slots=True, frozen=True)
class ScoringDatabase:
    """Aggregate scoring-parameter database (one object per term)."""

    ljlk: LJLKDatabase
    elec: ElecDatabase
    hbond: HBondDatabase
    cartbonded: CartBondedDatabase
    genbonded: GenBondedDatabase
    ref: RefDatabase
    rama: RamaDatabase
    dunbrack: DunbrackRotamerLibrary
    disulfide: DisulfideDatabase
    omega_bbdep: OmegaBBDepDatabase
    na_torsion: NaTorsionDatabase
    metal_coordination: MetalCoordinationDatabase

    @classmethod
    def from_file(cls, path: str) -> "ScoringDatabase":
        """Load every scoring sub-database from ``<path>/*.yaml``. The
        Ramachandran, omega and Dunbrack tables are read from ``rama.npz``,
        ``omega_bbdep.npz`` and ``dunbrack.npz`` there.
        """
        path = os.path.abspath(path)

        return cls(
            ljlk=LJLKDatabase.from_file(os.path.join(path, "ljlk.yaml")),
            elec=ElecDatabase.from_file(
                os.path.join(path, "elec.yaml"),
                generated=[os.path.join(path, f) for f in GENERATED_ELEC_FILES],
            ),
            hbond=HBondDatabase.from_file(os.path.join(path, "hbond.yaml")),
            cartbonded=CartBondedDatabase.from_file(
                os.path.join(path, "cartbonded.yaml"),
                generated=[os.path.join(path, f) for f in GENERATED_CARTBONDED_FILES],
            ),
            genbonded=GenBondedDatabase.from_file(os.path.join(path, "genbonded.yaml")),
            ref=RefDatabase.from_file(
                os.path.join(path, "ref.yaml"),
                generated=[os.path.join(path, f) for f in GENERATED_REF_FILES],
            ),
            rama=RamaDatabase.from_file(os.path.join(path, "rama.yaml")),
            dunbrack=DunbrackRotamerLibrary.from_file(os.path.join(path, "dunbrack.yaml")),
            disulfide=DisulfideDatabase.from_file(os.path.join(path, "disulfide.yaml")),
            omega_bbdep=OmegaBBDepDatabase.from_file(os.path.join(path, "omega_bbdep.yaml")),
            na_torsion=NaTorsionDatabase.from_file(os.path.join(path, "na_torsion.yaml")),
            metal_coordination=MetalCoordinationDatabase.from_file(
                os.path.join(path, "metal_coordination.yaml")
            ),
        )


__all__ = [
    "ScoringDatabase",
    "CartBondedDatabase",
    "GenBondedDatabase",
    "DisulfideDatabase",
    "DunbrackRotamerLibrary",
    "ElecDatabase",
    "HBondDatabase",
    "LJLKDatabase",
    "MetalCoordinationDatabase",
    "NaTorsionDatabase",
    "OmegaBBDepDatabase",
    "RamaDatabase",
    "RefDatabase",
]
