"""Canonical-form atom ordering for jtmol.

Ported from ``tmol.io.canonical_ordering``.

A :class:`CanonicalOrdering` holds a "palette" of per-residue-type
canonical atom orderings, built from a
:class:`~jtmol.chemical.patched_chemdb.PatchedChemicalDatabase`. For
each residue type it records:

- The ordered tuple of atom names (backbone ``N / CA / C / O`` followed
  by the side-chain atoms, in the order they appear in the chemical
  database).
- A mapping from atom name (and any ``atom_aliases`` alternate name) to
  the integer index of that atom within the canonical ordering. This
  lets callers fill in a per-position coord tensor given only atom
  names.

The module also exports two default-factory helpers used by the rest of
the io pipeline:

- :func:`default_canonical_ordering` returns the canonical ordering of
  the default palette, built from the default chemical database.
- :func:`default_packed_block_types` returns the matching
  :class:`PackedBlockTypes` "palette": the same residues and
  their terminal variants (``:nterm``, ``:cterm``,
  ``:cterm:nterm`` for the amino acids). Including the termini variants in the default
  palette lets ``pose_stack_from_canonical_form`` assign the
  appropriate variant to each chain's first / last residue (matching
  upstream tmol behaviour), which is necessary for correct fa_elec /
  hbond / LJ-LK scoring.

Residue types outside the ordering are returned with sentinel
values when queried so callers can filter them out.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, Mapping, Optional, Tuple

import attr


# --------------------------------------------------------------------- #
# CanonicalOrdering                                                      #
# --------------------------------------------------------------------- #


@attr.s(auto_attribs=True, frozen=True, slots=True)
class PolymerConnectionIndices:
    """The canonical atom index of each equivalence class's down and up
    connection, -1 where the class has none."""

    down_atom_for_co_restype: Tuple[int, ...]
    up_atom_for_co_restype: Tuple[int, ...]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class CanonicalOrdering:
    """Per-residue-type canonical atom ordering.

    Attributes
    ----------
    max_n_canonical_atoms:
        The largest number of distinct canonical atom names across all
        residue-type equivalence classes in the palette.
    restype_io_equiv_classes:
        Tuple of 3-letter residue-type codes, in the order they were
        added. Use ``tuple.index("ALA")`` etc. to get the integer index
        canonical-form arrays use for each residue.
    restypes_ordered_atom_names:
        Mapping ``{name3: tuple(atom_name, ...)}`` of the canonical
        atom-name ordering for each residue type. Does NOT include
        alternate names / aliases.
    restypes_atom_index_mapping:
        Mapping ``{name3: {atom_name: int_index}}``. Alternate names
        (from ``atom_aliases``) are merged in and point at the same
        index as the canonical name.
    restypes_mainchain_atoms:
        Mapping ``{name3: tuple(atom_name, ...) or None}`` with the
        polymeric main-chain atoms (N / CA / C / O for standard AAs).
    """

    max_n_canonical_atoms: int
    restype_io_equiv_classes: Tuple[str, ...]
    restypes_ordered_atom_names: Mapping[str, Tuple[str, ...]]
    restypes_atom_index_mapping: Mapping[str, Mapping[str, int]]
    restypes_mainchain_atoms: Mapping[str, Optional[Tuple[str, ...]]]
    polymer_conn_inds: Optional[PolymerConnectionIndices] = None

    # ---------------------------------------------------------------- #
    # Properties / lookups                                              #
    # ---------------------------------------------------------------- #

    @property
    def n_restype_io_equiv_classes(self) -> int:
        return len(self.restype_io_equiv_classes)

    def restype_index(self, name3: str) -> int:
        """Return the integer index of a 3-letter code, or ``-1``."""
        try:
            return self.restype_io_equiv_classes.index(name3)
        except ValueError:
            return -1

    def atom_index(self, name3: str, atom_name: str) -> int:
        """Return the canonical-form atom index for (``name3``, ``atom_name``),
        or ``-1`` when unknown."""
        mapping = self.restypes_atom_index_mapping.get(name3)
        if mapping is None:
            return -1
        return mapping.get(atom_name, -1)

    # ---------------------------------------------------------------- #
    # Builder                                                           #
    # ---------------------------------------------------------------- #

    @classmethod
    def from_chemdb(cls, chemdb: Any) -> "CanonicalOrdering":
        """Build a :class:`CanonicalOrdering` from a ``PatchedChemicalDatabase``.

        Walks ``chemdb.residues`` collecting, for each distinct 3-letter
        code, the union of atom names across every residue type (so that
        variant-specific atoms like termini hydrogens are representable
        in the canonical form). Atom alias mappings are folded into the
        returned atom-index lookup so callers can feed in either PDBv2
        or PDBv3 atom names without needing an extra translation step.
        """
        # 1. Iterate chem-db residues, collecting a per-name3 ordered
        #    set of atom names (dict keys keep insertion order) and a
        #    per-name3 alias-to-canonical map.
        all_atoms: Dict[str, Dict[str, None]] = {}
        aliases: "Dict[str, Dict[str, str]]" = {}
        mainchain: "Dict[str, Optional[Tuple[str, ...]]]" = {}

        for restype in chemdb.residues:
            name3 = restype.name3
            io_equiv = getattr(restype, "io_equiv_class", name3)

            atom_names = all_atoms.setdefault(io_equiv, {})
            for atom in restype.atoms:
                atom_names.setdefault(atom.name)

            if io_equiv not in aliases:
                aliases[io_equiv] = {}
            for alias in getattr(restype, "atom_aliases", ()) or ():
                # Alias records have ``.name`` (canonical) and ``.alt_name``.
                prior = aliases[io_equiv].get(alias.alt_name)
                if prior is not None and prior != alias.name:
                    # Conflicting alias -- keep the first and move on.
                    continue
                aliases[io_equiv][alias.alt_name] = alias.name

            if io_equiv not in mainchain:
                mc = None
                polymer = getattr(getattr(restype, "properties", None), "polymer", None)
                if polymer is not None:
                    mc_atoms = getattr(polymer, "mainchain_atoms", None)
                    if mc_atoms:
                        mc = tuple(mc_atoms)
                mainchain[io_equiv] = mc

        # 2. Freeze atom-name orderings and build atom-index maps.
        ordered_atom_names: Dict[str, Tuple[str, ...]] = {
            name3: tuple(names) for name3, names in all_atoms.items()
        }
        atom_index_mapping: Dict[str, Dict[str, int]] = {
            name3: {name: i for i, name in enumerate(names)}
            for name3, names in ordered_atom_names.items()
        }
        # Merge aliases: alias_name -> same index as canonical.
        for name3, alias_map in aliases.items():
            idx_map = atom_index_mapping.setdefault(name3, {})
            for alt, canon in alias_map.items():
                canon_idx = idx_map.get(canon)
                if canon_idx is not None:
                    idx_map[alt] = canon_idx

        max_n = max((len(v) for v in ordered_atom_names.values()), default=0)

        classes = tuple(all_atoms)
        down, up = [-1] * len(classes), [-1] * len(classes)
        for restype in chemdb.residues:
            equiv = getattr(restype, "io_equiv_class", restype.name3)
            atom_inds = atom_index_mapping[equiv]
            for conn in getattr(restype, "connections", ()) or ():
                target = {"down": down, "up": up}.get(conn.name)
                if target is not None and conn.atom in atom_inds:
                    target[classes.index(equiv)] = atom_inds[conn.atom]

        return cls(
            max_n_canonical_atoms=int(max_n),
            restype_io_equiv_classes=classes,
            restypes_ordered_atom_names=ordered_atom_names,
            restypes_atom_index_mapping=atom_index_mapping,
            restypes_mainchain_atoms=mainchain,
            polymer_conn_inds=PolymerConnectionIndices(tuple(down), tuple(up)),
        )


# --------------------------------------------------------------------- #
# Default-factory helpers                                                #
# --------------------------------------------------------------------- #


@lru_cache(maxsize=1)
def default_canonical_ordering() -> CanonicalOrdering:
    """Return the :class:`CanonicalOrdering` of the default palette: the
    residue classes of :func:`default_packed_block_types`.

    Those are the 20 canonical amino acids, the DNA and RNA nucleotides, the
    D-amino acids and AIB, read from
    :func:`jtmol.chemical.patched_chemdb.default_patched_chemdb`.
    """
    # Imported lazily to avoid a cycle at module import time.
    from jtmol.chemical.patched_chemdb import default_patched_chemdb

    chemdb = default_patched_chemdb()

    # The classes keep the database's order, in which the canonical amino
    # acids come first.
    canonical_set = {bt.name3 for bt in default_packed_block_types().active_block_types}
    filtered_residues = tuple(
        r for r in chemdb.residues if getattr(r, "name3", None) in canonical_set
    )

    # A minimal stand-in chem-db with just the residues of the palette;
    # ``from_chemdb`` only reads ``.residues``.
    class _MiniDb:
        __slots__ = ("residues",)

    mini = _MiniDb()
    mini.residues = filtered_residues  # type: ignore[attr-defined]

    return CanonicalOrdering.from_chemdb(mini)


@lru_cache(maxsize=1)
def default_packed_block_types() -> Any:
    """Return a :class:`PackedBlockTypes` matching :func:`default_canonical_ordering`.

    This is exactly :func:`PackedBlockTypes.default` -- the 20 canonical
    amino acids **plus their N-/C-terminal variants**
    (``:nterm``, ``:cterm``, ``:cterm:nterm``), then the DNA and RNA
    nucleotides with their 5' and 3' variants. The termini variants
    differ from the base block types in atom count and charge state:
    the N-terminal NH3+ adds H1/H2/H3 and drops H, and the C-terminal
    COO- adds OXT. Including them in the default palette lets
    :func:`pose_stack_from_canonical_form` assign the correct variant
    to each chain's first / last residue, matching upstream tmol
    behaviour.
    """
    from jtmol.pose.packed_block_types import PackedBlockTypes

    return PackedBlockTypes.default()


@lru_cache(maxsize=1)
def full_canonical_ordering() -> CanonicalOrdering:
    """The :class:`CanonicalOrdering` of every residue class in the default
    database, metal ions and clusters included."""
    from jtmol.chemical.patched_chemdb import default_patched_chemdb

    return CanonicalOrdering.from_chemdb(default_patched_chemdb())


__all__ = [
    "CanonicalOrdering",
    "default_canonical_ordering",
    "full_canonical_ordering",
    "default_packed_block_types",
]
