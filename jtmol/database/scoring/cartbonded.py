"""Cartesian-bonded parameter database.

Per-residue length / angle / torsion / improper / hydroxyl-torsion
parameter groups. Straightforward port of
:mod:`tmol.database.scoring.cartbonded`.
"""

from __future__ import annotations

from typing import Dict, Tuple

import os

import attr

from jtmol.database.chemical import load_yaml

from ._structure import structure


@attr.s(auto_attribs=True, slots=True, frozen=True)
class LengthGroup:
    atm1: str
    atm2: str
    x0: float
    K: float
    type: int = 0


@attr.s(auto_attribs=True, slots=True, frozen=True)
class AngleGroup:
    atm1: str
    atm2: str
    atm3: str
    x0: float
    K: float
    type: int = 1


@attr.s(auto_attribs=True, slots=True, frozen=True)
class TorsionGroup:
    atm1: str
    atm2: str
    atm3: str
    atm4: str
    k1: float = 0.0
    phi1: float = 0.0
    k2: float = 0.0
    phi2: float = 0.0
    k3: float = 0.0
    phi3: float = 0.0
    type: int = 2


@attr.s(auto_attribs=True, slots=True, frozen=True)
class ImproperGroup(TorsionGroup):
    type: int = 3


@attr.s(auto_attribs=True, slots=True, frozen=True)
class HxlTorsionGroup(TorsionGroup):
    type: int = 4


@attr.s(auto_attribs=True, slots=True, frozen=True)
class CartRes:
    length_parameters: Tuple[LengthGroup, ...]
    angle_parameters: Tuple[AngleGroup, ...]
    torsion_parameters: Tuple[TorsionGroup, ...]
    improper_parameters: Tuple[ImproperGroup, ...]
    hxltorsion_parameters: Tuple[HxlTorsionGroup, ...]


@attr.s(auto_attribs=True, slots=True, frozen=True)
class ConnectionCartRes:
    """Length and angle parameters for one pair of named connections.

    Block names identify exact patched residue types. Atom names prefixed by
    ``+`` belong to ``block_type2``, other names to ``block_type1``.
    """

    block_type1: str
    connection1: str
    block_type2: str
    connection2: str
    length_parameters: Tuple[LengthGroup, ...]
    angle_parameters: Tuple[AngleGroup, ...]
    provenance: str = ""


@attr.s(auto_attribs=True, frozen=True, slots=True)
class CartBondedDatabase:
    residue_params: Dict[str, CartRes]
    connection_params: Tuple[ConnectionCartRes, ...] = ()

    @classmethod
    def from_cartres_dict(
        cls, cartres_dict: Dict[str, CartRes], connection_params=()
    ) -> "CartBondedDatabase":
        return cls(residue_params=cartres_dict, connection_params=tuple(connection_params))

    @classmethod
    def from_file(cls, path: str, generated=()) -> "CartBondedDatabase":
        """Load ``path``; ``generated`` files that exist add residues to it."""
        raw = load_yaml(path)
        for extra in generated:
            if os.path.exists(extra):
                raw["residue_params"].update(load_yaml(extra)["residue_params"])
        return structure(raw, cls)


__all__ = [
    "LengthGroup",
    "AngleGroup",
    "TorsionGroup",
    "ImproperGroup",
    "HxlTorsionGroup",
    "CartRes",
    "ConnectionCartRes",
    "CartBondedDatabase",
]
