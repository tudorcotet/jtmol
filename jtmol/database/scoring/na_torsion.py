"""Nucleic acid torsion parameter database (``na_torsion.yaml``).

Every field is keyed "dna" or "rna" first. Backbone means are then keyed by
torsion name; sugar means by torsion name then "all", except chi which is
keyed per base.
"""

from __future__ import annotations

from typing import Dict, Tuple

import attr

from jtmol.database.chemical import load_yaml

from ._structure import structure


@attr.s(auto_attribs=True, slots=True, frozen=True)
class NaTorsionGlobalParams:
    sdev_sugar: float
    sdev_chi: float
    sdev_backbone: Tuple[float, ...]  # alpha beta gamma delta epsilon zeta
    weight_bb: float
    weight_chi: float
    weight_sugar: float
    pucker_temperature: float
    bin_blend_sdev: float


@attr.s(auto_attribs=True, slots=True, frozen=True)
class NaTorsionWells:
    """Bin-population energies, -ln P shifted so the deepest well is 0."""

    pucker: Tuple[float, ...]
    alpha_gamma: Tuple[Tuple[float, ...], ...]
    bibii_given_pucker: Tuple[Tuple[float, ...], ...]
    alphanext_given_bibii: Tuple[Tuple[float, ...], ...]
    chi_syn_given_pucker: Dict[str, Dict[str, Tuple[float, ...]]]


@attr.s(auto_attribs=True, slots=True, frozen=True)
class NaTorsionDatabase:
    global_parameters: Dict[str, NaTorsionGlobalParams]
    backbone_means: Dict[str, Dict[str, Tuple[float, ...]]]
    sugar_means: Dict[str, Dict[str, Dict[str, Tuple[float, ...]]]]
    well_energies: Dict[str, NaTorsionWells]

    @classmethod
    def from_file(cls, path: str) -> "NaTorsionDatabase":
        return structure(load_yaml(path), cls)


__all__ = ["NaTorsionGlobalParams", "NaTorsionWells", "NaTorsionDatabase"]
