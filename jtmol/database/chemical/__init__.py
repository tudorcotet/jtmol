"""JAX-friendly port of ``tmol.database.chemical``.

Defines the frozen attrs dataclasses that mirror the upstream
``chemical.yaml`` schema and provides a ``ChemicalDatabase.from_file``
loader that does the YAML -> dataclass structuring in pure Python,
without relying on PyTorch or cattrs registered hooks.

Key differences from upstream:
  * No ``torch`` / ``cattr`` import -- these classes are plain, frozen
    attrs dataclasses so they interoperate cleanly with JAX pytrees if
    they ever need to flow through ``jit`` or ``vmap`` (the chemical DB
    is static, so they are normally treated as aux data).
  * Angle strings (e.g. ``"180.0 deg"``) are parsed into floats in radians
    by :func:`jtmol.utility.angle.parse_angle`.
  * A recursive ``_structure`` function walks the YAML tree and matches
    ``dict`` keys against each attrs class' field names, converting
    lists into tuples when the annotated type is ``Tuple[...]``.
"""

from __future__ import annotations

import functools
import os
import typing
from typing import Any, NewType, Optional, Tuple

import attr
import yaml

from jtmol.utility.angle import parse_angle as _parse_angle


# --------------------------------------------------------------------- #
# Angle parsing                                                          #
# --------------------------------------------------------------------- #
#
# Angle string parsing (``"180 deg"`` / ``"-1.2 rad"`` / bare numbers in
# radians) lives in :mod:`jtmol.utility.angle`; imported above.

AcceptorHybridization = NewType("AcceptorHybridization", str)
_ACCEPTOR_HYBRIDIZATIONS = {"sp2", "sp3", "ring"}

BondAngle = NewType("BondAngle", float)
DihedralAngle = NewType("DihedralAngle", float)

# (atom1, atom2, bond_type, in_ring)
Bond = Tuple[str, str, str, bool]

CoordinationGeometry = NewType("CoordinationGeometry", str)

# Vertices per coordination geometry. "irregular" is untemplated: only
# metal-ligand distances are restrained.
GEOMETRY_SITE_COUNT = {
    "linear": 2,
    "trigonal": 3,
    "tetrahedral": 4,
    "square_planar": 4,
    "trigonal_bipyramidal": 5,
    "square_pyramidal": 5,
    "octahedral": 6,
    "irregular": None,
}

# Residue sets written by a support script live in their own files.
GENERATED_RESIDUE_FILES = (
    "d_amino_acids.yaml",
    "metal_ions.yaml",
    "metal_clusters.yaml",
)


# The nucleic acid residues write their bond orders as integers.
_BOND_ORDER_NAMES = {1: "SINGLE", 2: "DOUBLE", 3: "TRIPLE"}


def _normalize_bonds(raw: dict) -> None:
    """Expand 2- and 3-field bond entries to (atom1, atom2, type, in_ring)."""
    for key, field in (("residues", "bonds"), ("variants", "add_bonds")):
        for entry in raw.get(key) or ():
            entry[field] = [
                (
                    b[0],
                    b[1],
                    _BOND_ORDER_NAMES.get(b[2], b[2]) if len(b) > 2 else "SINGLE",
                    bool(b[3]) if len(b) > 3 else False,
                )
                for b in entry.get(field) or ()
            ]


def _parse_acceptor_hybridization(v: Any) -> Optional[str]:
    if v is None:
        return None
    if v in _ACCEPTOR_HYBRIDIZATIONS:
        return v
    raise ValueError(f"Invalid AcceptorHybridization value: {v!r}")


# --------------------------------------------------------------------- #
# Dataclasses                                                            #
# --------------------------------------------------------------------- #


@attr.s(auto_attribs=True, frozen=True, slots=True)
class Element:
    name: str
    atomic_number: int


@attr.s(auto_attribs=True, frozen=True, slots=True)
class AtomType:
    name: str
    element: str
    is_acceptor: bool = False
    is_donor: bool = False
    is_hydroxyl: bool = False
    is_polarh: bool = False
    acceptor_hybridization: Optional[AcceptorHybridization] = None
    # Metals are typed per oxidation state: it sets both the charge and the
    # Lennard-Jones radius.
    is_metal: bool = False
    oxidation_state: Optional[int] = None
    # Donates a lone pair to a metal. Distinct from is_acceptor, which follows
    # hbond typing and excludes thiolate and thioether sulfur.
    is_metal_donor: bool = False
    # The type this atom takes when a covalent bond replaces its hydrogen.
    conjugated_type: Optional[str] = None


@attr.s(auto_attribs=True, frozen=True, slots=True)
class Atom:
    name: str
    atom_type: str
    # Type used for generic bonded lookup when it differs from atom_type.
    genbonded_type: Optional[str] = None
    # Peptide role used as a fallback in cross-residue Cartesian lookup.
    cartbonded_reference: Optional[str] = None


@attr.s(auto_attribs=True, frozen=True, slots=True)
class AtomAlias:
    name: str
    alt_name: str


@attr.s(auto_attribs=True, frozen=True, slots=True)
class Name3Alias:
    """An input residue name that is read, scored and written as another's."""

    name3: str
    read_as: str


@attr.s(auto_attribs=True, frozen=True, slots=True)
class Icoor:
    name: str
    phi: DihedralAngle
    theta: BondAngle
    d: float
    parent: str
    grand_parent: str
    great_grand_parent: str


@attr.s(auto_attribs=True, frozen=True, slots=True)
class Connection:
    name: str
    atom: str
    type: str = "SINGLE"
    # Whether the bond this connection completes closes a ring.
    in_ring: bool = False
    # False for a bond outside the kinematic tree (a disulfide, a metal-ligand
    # bond); it still counts for count-pair.
    kinematic: bool = True


@attr.s(auto_attribs=True, frozen=True, slots=True)
class UnresolvedAtom:
    atom: Optional[str] = None
    connection: Optional[str] = None
    bond_sep_from_conn: Optional[int] = None


@attr.s(auto_attribs=True, frozen=True, slots=True)
class Torsion:
    name: str
    a: UnresolvedAtom
    b: UnresolvedAtom
    c: UnresolvedAtom
    d: UnresolvedAtom


@attr.s(auto_attribs=True, frozen=True, slots=True)
class ChiSamples:
    chi_dihedral: str
    samples: Tuple[float, ...]
    expansions: Tuple[float, ...]
    # A proton chi turns a hydrogen; any other sampled chi moves heavy atoms.
    is_proton: bool = True


@attr.s(auto_attribs=True, frozen=True, slots=True)
class PolymerProperties:
    is_polymer: bool
    # None for a non-polymer.
    polymer_type: Optional[str]
    backbone_type: Optional[str]
    mainchain_atoms: Optional[Tuple[str, ...]]
    sidechain_chirality: str
    termini_variants: Tuple[str, ...]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class ProtonationProperties:
    protonated_atoms: Tuple[str, ...]
    protonation_state: str
    pH: float


@attr.s(auto_attribs=True, frozen=True, slots=True)
class ChemicalProperties:
    is_canonical: bool
    polymer: PolymerProperties
    chemical_modifications: Tuple[str, ...]
    connectivity: Tuple[str, ...]
    protonation: ProtonationProperties
    virtual: Tuple[str, ...]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class MetalSite:
    """The coordination sites on one metal atom of a residue type."""

    metal_atom: str
    geometry: CoordinationGeometry
    # In-block atoms filling sites.
    internal_satisfiers: Tuple[str, ...] = ()
    # Free-site directions.
    site_virts: Tuple[str, ...] = ()
    # Connections a donor fills, parallel to site_virts.
    site_connections: Tuple[str, ...] = ()


def _no_patch_separator(instance, attribute, value):
    # Type names split on ':' into base and patches.
    if ":" in value:
        raise ValueError(f"residue base_name {value!r} contains ':'")


@attr.s(auto_attribs=True)
class RawResidueType:
    """Residue definition.

    Not slotted and not frozen: the patching code mutates fields in place.
    Each bond is ``(atom1, atom2, bond_type, in_ring)``.
    """

    name: str
    base_name: str = attr.ib(validator=_no_patch_separator)
    name3: str
    io_equiv_class: str
    atoms: Tuple[Atom, ...]
    atom_aliases: Tuple[AtomAlias, ...]
    bonds: Tuple[Bond, ...]
    connections: Tuple[Connection, ...]
    torsions: Tuple[Torsion, ...]
    icoors: Tuple[Icoor, ...]
    properties: ChemicalProperties
    chi_samples: Tuple[ChiSamples, ...]
    default_jump_connection_atom: str
    # True when the hydrogens were regenerated from a SMILES, so input
    # hydrogen names do not correspond and pose construction rebuilds them.
    hydrogens_regenerated: bool = False
    is_ligand_fragment: bool = False
    # Residue type supplying each torsion potential; None means no reference.
    rama_reference: Optional[str] = None
    dunbrack_reference: Optional[str] = None
    na_base_reference: Optional[str] = None
    # The residue is the mirror image of its reference (D-amino acids).
    reference_mirrored: bool = False
    # Unique only within a backbone type: "a" is both DA and RA.
    one_letter_code: Optional[str] = None
    # Attachment atom, partner equivalence class, partner atom.
    conjugation_context: Tuple[Tuple[str, str, str], ...] = ()
    # One entry per metal atom this residue carries.
    metal_sites: Tuple[MetalSite, ...] = ()
    # Output only: the chemical order of each bond whose ``bonds`` order is a
    # topology order, as (atom, atom, order).
    io_bond_orders: Tuple[Tuple[str, str, str], ...] = ()

    def atom_name(self, index: int) -> str:
        return self.atoms[index].name


@attr.s(auto_attribs=True, frozen=True, slots=True)
class IcoorVariant:
    name: str
    source: Optional[str] = None
    # None means "take the source's", so 0.0 can be asked for outright.
    phi: Optional[DihedralAngle] = None
    theta: Optional[BondAngle] = None
    d: Optional[float] = None
    parent: Optional[str] = None
    grand_parent: Optional[str] = None
    great_grand_parent: Optional[str] = None


@attr.s(auto_attribs=True, frozen=True, slots=True)
class VariantScope:
    """Which base residue types a patch may match. An unset field places no
    restriction."""

    backbone_types: Optional[Tuple[str, ...]] = None
    base_names: Optional[Tuple[str, ...]] = None

    def matches(self, res: RawResidueType) -> bool:
        if self.base_names is not None and res.base_name not in self.base_names:
            return False
        backbone = res.properties.polymer.backbone_type
        return self.backbone_types is None or backbone in self.backbone_types


@attr.s(auto_attribs=True, frozen=True, slots=True)
class VariantType:
    name: str
    display_name: str
    pattern: str
    remove_atoms: Tuple[str, ...]
    add_atoms: Tuple[Atom, ...]
    add_atom_aliases: Tuple[AtomAlias, ...]
    modify_atoms: Tuple[Atom, ...]
    add_connections: Tuple[Connection, ...]
    add_bonds: Tuple[Bond, ...]
    icoors: Tuple[IcoorVariant, ...]
    add_torsions: Tuple[Torsion, ...] = ()
    add_chi_samples: Tuple[ChiSamples, ...] = ()
    applies_to: VariantScope = VariantScope()


def l_base_name(restype) -> str:
    """The L residue type a block type's base name corresponds to.

    A D-amino acid is named after the L form it mirrors. Tautomer and
    disulfide states belong to the sidechain, which a mirror image shares.
    """
    base = restype.base_name
    if restype.properties.polymer.sidechain_chirality == "d":
        return base[1:]
    return base


def special_case_key(restype) -> str:
    """Which form of its io class a base residue type is.

    The key separates the types that share one input residue name: a metal's
    coordination geometry, ``"dep"`` for a form without its titratable
    hydrogen, ``"cyd"``, ``"hisd"``, ``"hispos"``, else ``"default"``.
    """
    if restype.metal_sites:
        return restype.metal_sites[0].geometry
    if restype.properties.protonation.protonation_state == "negatively_charged":
        return "dep"
    return {"CYD": "cyd", "HIS_D": "hisd", "HIS_POS": "hispos"}.get(l_base_name(restype), "default")


def site_connections(restype) -> Tuple[str, ...]:
    """Every free-site connection of a residue's metals. A site's index is its
    position here, so a cluster's sites run on across its metals."""
    return tuple(name for site in restype.metal_sites for name in site.site_connections)


def is_metal_cluster(restype) -> bool:
    """Whether a residue's metals are a cluster: several, or bonded in-residue."""
    sites = restype.metal_sites
    return len(sites) > 1 or any(site.internal_satisfiers for site in sites)


_METAL_TABLE = None


def metal_table() -> dict:
    """The metal reference table in ``chemical/metals.yaml``, loaded once."""
    global _METAL_TABLE
    if _METAL_TABLE is None:
        _METAL_TABLE = load_yaml(
            os.path.join(os.path.dirname(__file__), "..", "default", "chemical", "metals.yaml")
        )
    return _METAL_TABLE


def ideal_distances(ion: dict, donor_radii: dict) -> dict:
    """Measured metal-ligand distances, completed by ionic_radius + donor_radius."""
    out = dict(ion["distances"])
    for donor, radius in donor_radii.items():
        out.setdefault(donor, round(ion["ionic_radius"] + radius, 3))
    return out


# --------------------------------------------------------------------- #
# YAML -> dataclass structurer                                           #
# --------------------------------------------------------------------- #


@functools.lru_cache(maxsize=None)
def _type_hints(t: type) -> dict:
    """Field types of an attrs class, with forward references resolved."""
    try:
        return typing.get_type_hints(t)
    except Exception:
        return {a.name: a.type for a in t.__attrs_attrs__}


def _is_attrs_class(t: Any) -> bool:
    return isinstance(t, type) and hasattr(t, "__attrs_attrs__")


def _unwrap_optional(t: Any) -> Tuple[Any, bool]:
    """If ``t`` is ``Optional[X]`` / ``Union[X, None]``, return ``(X, True)``.

    Otherwise return ``(t, False)``.
    """
    origin = typing.get_origin(t)
    if origin is typing.Union:
        args = [a for a in typing.get_args(t) if a is not type(None)]  # noqa: E721
        if len(args) == 1:
            return args[0], True
    return t, False


def _structure(value: Any, target_type: Any) -> Any:
    """Recursively structure a YAML-decoded value into ``target_type``.

    Handles primitives, ``Optional[T]``, ``Tuple[T, ...]`` /
    ``Tuple[T1, T2]``, and nested attrs dataclasses. Custom hooks are
    applied for angle-like types and for the ``AcceptorHybridization``
    string enum.
    """

    # Unwrap Optional / Union[..., None]
    target_type, _optional = _unwrap_optional(target_type)

    if value is None:
        return None

    # Custom scalar hooks -------------------------------------------------
    if target_type is BondAngle or target_type is DihedralAngle:
        return _parse_angle(value)
    # an integer written for a float field is a float, as in upstream's loader
    if target_type is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if target_type is AcceptorHybridization:
        return _parse_acceptor_hybridization(value)
    if target_type is CoordinationGeometry:
        if value not in GEOMETRY_SITE_COUNT:
            raise ValueError(f"Invalid CoordinationGeometry value: {value!r}")
        return value

    # Nested attrs dataclasses --------------------------------------------
    if _is_attrs_class(target_type):
        if not isinstance(value, dict):
            raise TypeError(
                f"Expected mapping for {target_type.__name__}, got {type(value).__name__}"
            )
        kwargs = {}
        hints = _type_hints(target_type)
        for field in target_type.__attrs_attrs__:
            if field.name in value:
                kwargs[field.name] = _structure(
                    value[field.name], hints.get(field.name, field.type)
                )
            elif field.default is not attr.NOTHING:
                # Leave it for attrs to apply the default.
                pass
            else:
                raise KeyError(f"Missing required field {field.name!r} for {target_type.__name__}")
        return target_type(**kwargs)

    # Generic container types ---------------------------------------------
    origin = typing.get_origin(target_type)
    args = typing.get_args(target_type)

    if origin in (tuple, Tuple):
        if len(args) == 2 and args[1] is Ellipsis:
            elem_t = args[0]
            return tuple(_structure(v, elem_t) for v in value)
        # Fixed-length tuple (e.g. ``Tuple[str, str]`` for a bond pair).
        if len(args) == len(value):
            return tuple(_structure(v, a) for v, a in zip(value, args))
        # Fall back to element-by-element using the first type arg.
        if args:
            return tuple(_structure(v, args[0]) for v in value)
        return tuple(value)

    if origin is list:
        elem_t = args[0] if args else Any
        return [_structure(v, elem_t) for v in value]

    # Plain primitives (str, int, float, bool, Any, or unknown).
    return value


# --------------------------------------------------------------------- #
# ChemicalDatabase                                                       #
# --------------------------------------------------------------------- #


@attr.s(auto_attribs=True, frozen=True, slots=True)
class ChemicalDatabase:
    element_types: Tuple[Element, ...]
    atom_types: Tuple[AtomType, ...]
    residues: Tuple[RawResidueType, ...]
    variants: Tuple[VariantType, ...]
    name3_aliases: Tuple[Name3Alias, ...] = ()

    _default: typing.ClassVar[Optional["ChemicalDatabase"]] = None

    @classmethod
    def get_default(cls) -> "ChemicalDatabase":
        """Load and return the default chemical database (once, memoized)."""
        if cls._default is None:
            default_path = os.path.join(os.path.dirname(__file__), "..", "default", "chemical")
            cls._default = cls.from_file(default_path)
        return cls._default

    @classmethod
    def from_file(cls, path: str) -> "ChemicalDatabase":
        """Load ``<path>/chemical.yaml`` and the generated residue files."""
        raw = load_yaml(os.path.join(path, "chemical.yaml"))
        for generated in GENERATED_RESIDUE_FILES:
            generated_path = os.path.join(path, generated)
            if os.path.exists(generated_path):
                raw["residues"].extend(load_yaml(generated_path)["residues"])
        _normalize_bonds(raw)
        return _structure(raw, cls)


def load_yaml(path: str) -> Any:
    # The C loader is about ten times faster on the residue files.
    with open(path, "r") as infile:
        return yaml.load(infile, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def _safe_load(stream) -> Any:
    return yaml.load(stream, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def _normalize_bond_tuples(raw: Any) -> Any:
    """Expand 2- and 3-field bonds in a database dict, or in a list of residue
    or variant dicts, to (atom1, atom2, type, in_ring)."""
    if isinstance(raw, dict):
        _normalize_bonds(raw)
    elif isinstance(raw, list):
        for key, field in (("residues", "bonds"), ("variants", "add_bonds")):
            _normalize_bonds({key: [e for e in raw if field in e]})
    return raw


def _site_connections(restype) -> Tuple[str, ...]:
    """Every free-site connection of a residue's metals, in site order."""
    return tuple(name for site in restype.metal_sites for name in site.site_connections)


__all__ = [
    "AcceptorHybridization",
    "BondAngle",
    "DihedralAngle",
    "Element",
    "AtomType",
    "Atom",
    "AtomAlias",
    "Name3Alias",
    "Bond",
    "MetalSite",
    "VariantScope",
    "GEOMETRY_SITE_COUNT",
    "l_base_name",
    "special_case_key",
    "site_connections",
    "is_metal_cluster",
    "metal_table",
    "ideal_distances",
    "load_yaml",
    "Icoor",
    "Connection",
    "UnresolvedAtom",
    "Torsion",
    "ChiSamples",
    "PolymerProperties",
    "ProtonationProperties",
    "ChemicalProperties",
    "RawResidueType",
    "IcoorVariant",
    "VariantType",
    "ChemicalDatabase",
]
