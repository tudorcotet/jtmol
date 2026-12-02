"""The AtomWorks functions upstream's ligand code calls, on biotite and RDKit.

Upstream reads structures and converts them to RDKit molecules through
AtomWorks. jtmol reads structures with biotite, so the same conversions live
here under AtomWorks' names. Component templates come from the Chemical
Component Dictionary bundled with biotite.

AtomWorks is distributed under the BSD 3-Clause License; its copyright
notice is reproduced in the NOTICE file at the root of this repository.
"""

from __future__ import annotations

import functools
import logging

import biotite.structure as struc
import numpy as np
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

logger = logging.getLogger(__name__)

METAL_ELEMENTS = frozenset(
    s.upper()
    for s in (
        "Li Na K Rb Cs Fr Be Mg Ca Sr Ba Ra Sc Ti V Cr Mn Fe Co Ni Cu Zn "
        "Y Zr Nb Mo Tc Ru Rh Pd Ag Cd Hf Ta W Re Os Ir Pt Au Hg "
        "Al Ga In Sn Tl Pb Bi La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
        "Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"
    ).split()
)

# A tuple, because it is passed to numpy.isin.
HYDROGEN_LIKE_SYMBOLS = ("H", "H2", "D", "T")

_BT = struc.BondType
BIOTITE_BOND_TYPE_TO_RDKIT = {
    _BT.ANY: (Chem.BondType.UNSPECIFIED, False),
    _BT.SINGLE: (Chem.BondType.SINGLE, False),
    _BT.DOUBLE: (Chem.BondType.DOUBLE, False),
    _BT.TRIPLE: (Chem.BondType.TRIPLE, False),
    _BT.QUADRUPLE: (Chem.BondType.QUADRUPLE, False),
    _BT.COORDINATION: (Chem.BondType.DATIVE, False),
    _BT.AROMATIC: (Chem.BondType.AROMATIC, True),
    _BT.AROMATIC_SINGLE: (Chem.BondType.SINGLE, True),
    _BT.AROMATIC_DOUBLE: (Chem.BondType.DOUBLE, True),
    _BT.AROMATIC_TRIPLE: (Chem.BondType.TRIPLE, True),
}


def element_to_atomic_number(element: str) -> int:
    element = str(element).strip()
    if element.upper() in ("D", "T"):
        return 1
    return Chem.GetPeriodicTable().GetAtomicNumber(element.capitalize())


def _has_correct_valence(mol: Chem.Mol) -> bool:
    mol.UpdatePropertyCache(strict=False)
    return len(rdMolStandardize.RDKitValidation().validate(mol)) == 0


def fix_charge_based_on_valence(mol: Chem.Mol) -> Chem.Mol:
    """Repair invalid valences in place by resetting formal charges; a failed
    repair restores the original charges."""
    if _has_correct_valence(mol):
        return mol
    table = Chem.GetPeriodicTable()
    changed = [
        (atom, atom.GetFormalCharge()) for atom in mol.GetAtoms() if atom.HasValenceViolation()
    ]
    for atom, _ in changed:
        atom.SetFormalCharge(
            atom.GetTotalValence()
            + atom.GetNumRadicalElectrons()
            - table.GetDefaultValence(atom.GetSymbol())
        )
    if not _has_correct_valence(mol):
        for atom, charge in changed:
            atom.SetFormalCharge(charge)
        mol.UpdatePropertyCache(strict=False)
    return mol


def atom_array_to_rdkit(
    atom_array: struc.AtomArray,
    *,
    set_coord=None,
    hydrogen_policy: str = "keep",
    annotations_to_keep=(),
    sanitize: bool = True,
    attempt_fixing_corrupted_molecules: bool = True,
    infer_bonds: bool = False,
) -> Chem.Mol:
    """An RDKit molecule with the array's atoms, formal charges and bonds.

    Each atom carries its array index as ``rdkit_atom_id`` and its name as
    ``atom_name``. Bond perception from coordinates is not available.
    """
    if infer_bonds:
        raise NotImplementedError("bond perception from coordinates is not ported")
    if hydrogen_policy in ("infer", "remove"):
        atom_array = atom_array[~np.isin(atom_array.element, HYDROGEN_LIKE_SYMBOLS)]
    elif hydrogen_policy != "keep":
        raise ValueError(f"Invalid hydrogen policy: {hydrogen_policy}")

    mol = Chem.RWMol()
    charges = atom_array.charge if "charge" in atom_array.get_annotation_categories() else None
    for i, (element, name) in enumerate(zip(atom_array.element, atom_array.atom_name)):
        atom = Chem.Atom(element_to_atomic_number(element))
        if charges is not None:
            atom.SetFormalCharge(int(charges[i]))
        atom.SetIntProp("rdkit_atom_id", i)
        atom.SetProp("atom_name", str(name))
        mol.AddAtom(atom)

    if set_coord is None:
        set_coord = not np.any(np.isnan(atom_array.coord))
    if set_coord:
        conf_id = mol.AddConformer(Chem.Conformer(len(atom_array)), assignId=True)
        mol.GetConformer(conf_id).SetPositions(
            np.ascontiguousarray(atom_array.coord, dtype=np.float64)
        )

    if atom_array.bonds is not None:
        for a, b, bond_type in atom_array.bonds.as_array():
            order, aromatic = BIOTITE_BOND_TYPE_TO_RDKIT[int(bond_type)]
            mol.AddBond(int(a), int(b), order=order)
            if aromatic and not attempt_fixing_corrupted_molecules:
                mol.GetAtomWithIdx(int(a)).SetIsAromatic(True)
                mol.GetAtomWithIdx(int(b)).SetIsAromatic(True)

    if mol.GetNumConformers() > 0:
        try:
            Chem.AssignStereochemistryFrom3D(mol)
        except (ValueError, RuntimeError):
            logger.warning("Failed to assign stereochemistry to molecule.")

    if attempt_fixing_corrupted_molecules:
        fix_charge_based_on_valence(mol)
    if sanitize or attempt_fixing_corrupted_molecules:
        try:
            Chem.SanitizeMol(mol)
        except Chem.MolSanitizeException as err:
            logger.warning("Sanitization failed: %s: %s", type(err).__name__, err)

    mol = mol.GetMol()
    mol._annotations = {"rdkit_atom_id": np.arange(len(atom_array))}
    for annotation in annotations_to_keep:
        if annotation in atom_array.get_annotation_categories():
            mol._annotations[annotation] = atom_array.get_annotation(annotation).copy()
    if hydrogen_policy == "infer":
        mol = Chem.AddHs(mol, addCoords=bool(set_coord))
    return mol


def concatenate_atom_array_plus(arrays, on_annotation_mismatch_policy="drop"):
    """Concatenate arrays, keeping the annotations they all carry."""
    arrays = list(arrays)
    shared = set.intersection(*(set(a.get_annotation_categories()) for a in arrays))
    trimmed = []
    for array in arrays:
        extra = set(array.get_annotation_categories()) - shared
        if extra:
            array = array.copy()
            for name in extra:
                array.del_annotation(name)
        trimmed.append(array)
    return struc.concatenate(trimmed)


def get_custom_ccd_entries() -> dict:
    """Components registered beyond the bundled dictionary; jtmol keeps none."""
    return {}


def custom_ccd_residues(registry):
    """AtomWorks scopes a per-structure component registry with this context
    manager. jtmol has no registry, so it is a no-op."""
    import contextlib

    return contextlib.nullcontext()


@functools.lru_cache(maxsize=512)
def _ccd_residue(code: str):
    import biotite.structure.info as info

    return info.residue(code)


def atom_array_from_ccd_code(code: str, **_unused) -> struc.AtomArray:
    """The component's ideal atoms and bonds from biotite's bundled dictionary.

    Raises ``KeyError`` for a code the dictionary does not hold.
    """
    return _ccd_residue(str(code).upper()).copy()


def read_any(path):
    """The CIF or BinaryCIF file at ``path``."""
    import biotite.structure.io.pdbx as pdbx

    path = str(path)
    if path.endswith((".bcif", ".bcif.gz")):
        return pdbx.BinaryCIFFile.read(path)
    return pdbx.CIFFile.read(path)


def get_leaving_atom_groups(chem_comp: struc.AtomArray) -> dict:
    """Leaving atom groups of a component template, by the atom they leave.

    A group is a set of atoms that falls off the template when its anchor
    atom is removed and whose heavy atoms are all flagged as leaving (or, for
    a group of hydrogens only, whose atoms all are). Empty without
    ``is_leaving_atom`` flags.
    """
    if "is_leaving_atom" not in chem_comp.get_annotation_categories():
        return {}
    leaving = np.asarray(chem_comp.is_leaving_atom, dtype=bool)
    if not leaving.any():
        return {}
    import networkx

    names = [str(n) for n in chem_comp.atom_name]
    is_h = [str(e).upper() == "H" for e in chem_comp.element]
    graph = networkx.Graph()
    graph.add_edges_from(chem_comp.bonds.as_array()[:, :2].tolist())
    groups: dict = {}
    for anchor in range(len(names)):
        if anchor not in graph:
            continue
        rest = graph.subgraph(n for n in graph if n != anchor)
        seeds = set(graph.neighbors(anchor))
        for component in networkx.connected_components(rest):
            if not component & seeds:
                continue
            heavy = [i for i in component if not is_h[i]]
            if all(leaving[i] for i in (heavy or component)):
                groups.setdefault(names[anchor], []).append(sorted(component))
    return {
        anchor: tuple(tuple(names[i] for i in group) for group in sorted(found, key=min))
        for anchor, found in groups.items()
    }


def component_template(code: str):
    """A component's dictionary atoms and bonds with ``is_leaving_atom``
    flags, or None without an entry."""
    import biotite.structure.info as info

    try:
        template = atom_array_from_ccd_code(code)
    except Exception:  # noqa: BLE001  a placeholder code is the ordinary case
        return None
    if template.bonds is None:
        return None
    atoms = info.get_ccd()["chem_comp_atom"]
    mine = atoms["comp_id"].as_array() == str(code).upper()
    flagged = dict(
        zip(
            atoms["atom_id"].as_array()[mine].tolist(),
            (atoms["pdbx_leaving_atom_flag"].as_array()[mine] == "Y").tolist(),
        )
    )
    template.set_annotation(
        "is_leaving_atom",
        np.array([flagged.get(str(n), False) for n in template.atom_name], dtype=bool),
    )
    return template
