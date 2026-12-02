"""Metal coordination parameter database (``metal_coordination.yaml``)."""

from __future__ import annotations

from typing import Optional, Tuple

import attr

from jtmol.database.chemical import load_yaml

from ._structure import structure


@attr.s(auto_attribs=True, slots=True, frozen=True)
class MetalCoordinationGlobalParameters:
    radial_sd: float
    lateral_sd: float
    fan_sd: float
    # Width, in degrees, of the wall below a bridge floor.
    bridge_width: float


@attr.s(auto_attribs=True, slots=True, frozen=True)
class MetalIonWidths:
    atom_type: str
    radial_sd: Optional[float] = None
    lateral_sd: Optional[float] = None


@attr.s(auto_attribs=True, slots=True, frozen=True)
class MetalWellDepth:
    atom_type: str
    donor: str
    depth: float


@attr.s(auto_attribs=True, slots=True, frozen=True)
class MetalBridgeFloor:
    donor: str
    # Smallest metal-donor-metal angle, degrees.
    floor: float


@attr.s(auto_attribs=True, slots=True, frozen=True)
class MetalCoordinationDatabase:
    global_parameters: MetalCoordinationGlobalParameters
    ions: Tuple[MetalIonWidths, ...] = ()
    well_depths: Tuple[MetalWellDepth, ...] = ()
    bridge_floors: Tuple[MetalBridgeFloor, ...] = ()

    @classmethod
    def from_file(cls, path: str) -> "MetalCoordinationDatabase":
        return structure(load_yaml(path), cls)


__all__ = [
    "MetalCoordinationGlobalParameters",
    "MetalIonWidths",
    "MetalWellDepth",
    "MetalBridgeFloor",
    "MetalCoordinationDatabase",
]
