"""Hydrogens for residues a structure gives none: counts and formal charges
at a pH from Dimorphite-DL, names after the parent atom.

Upstream delegates this to AtomWorks (``tmol.io._protonation`` over
``atomworks.experimental.protonation``). This module covers the part ligand
preparation needs: residues that are not in the database and have no
hydrogen at finite coordinates. Each connected group of such residues is
titrated as one molecule, with its bonds to other residues capped.

Not covered: residues of the database (the loader builds their hydrogens in
its default states and marks no ``PROTONATION_VARIANT``), metal donors, the
histidine tautomer rules, and the dictionary checks AtomWorks runs against a
component's template (missing heavy neighbours, leaving atoms). Hydrogen
positions are placeholders one angstrom from the parent: a prepared residue type
rebuilds its hydrogens from its own internal coordinates.
"""

from __future__ import annotations

import itertools
from collections import Counter

import biotite.structure as struc
import numpy
from rdkit import Chem, rdBase

from jtmol.ligand._atomworks_compat import (
    METAL_ELEMENTS,
    atom_array_from_ccd_code,
    atom_array_to_rdkit,
)

# per atom, the res_type_variant its residue's protonation state selects; -1 for none
PROTONATION_VARIANT = "tmol_protonation_variant"
_FORMAL_CHARGE_SPECIFIED = "tmol_formal_charge_specified"
_HYDROGEN = ("H", "D")
_WATER = ("HOH", "DOD", "WAT")
_CARRIES_HYDROGEN = ("C", "N", "O", "S", "P", "B", "SE")
_BOND_ORDER = {
    int(struc.BondType.DOUBLE): 2,
    int(struc.BondType.AROMATIC_DOUBLE): 2,
    int(struc.BondType.TRIPLE): 3,
    int(struc.BondType.AROMATIC_TRIPLE): 3,
    int(struc.BondType.QUADRUPLE): 4,
    int(struc.BondType.COORDINATION): 0,
}
# RDKit reads a phosphoryl P at its lowest valence, 3; it is P(V).
_PHOSPHORYL_AT_VALENCE_3 = Chem.MolFromSmarts("[P+0;v3;$(P=[O,S])]")


def _numbered(prefix: str, count: int, taken: set) -> list:
    candidates = (f"{prefix}{n}" for n in itertools.count(1))
    return list(itertools.islice((n for n in candidates if n not in taken), count))


def names_from_parent(heavy_name: str, element: str, count: int, taken: set) -> list:
    """Names for hydrogens of a component no dictionary describes.

    One H on X is ``HX``, several ``HX1``, ``HX2``. Past four characters the
    parent's element is dropped (``H101`` on C10); still too long or taken,
    ``H<element><n>``.
    """
    stems = [heavy_name]
    if heavy_name.upper().startswith(element.upper()) and len(heavy_name) > len(element):
        stems.append(heavy_name[len(element) :])
    for stem in stems:
        names = [f"H{stem}"] if count == 1 else [f"H{stem}{i}" for i in range(1, count + 1)]
        if all(len(name) <= 4 and name not in taken for name in names):
            return names
    return _numbered(f"H{element}", count, taken)


def _hydrogen_names_by_parent(parents, taken: set) -> list:
    """Names for the hydrogens of each ``(parent name, element, count)``.

    Names avoid ``taken``, which gains every name given."""
    out = []
    for name, element, count in parents:
        out.append(names_from_parent(name, element.upper(), count, taken))
        taken.update(out[-1])
    return out


def _database_forms(chemdb) -> dict:
    """The residue classes of ``chemdb``, which this module leaves alone.

    Upstream's value per class describes its protonation forms. The loader
    here picks the form of a database residue itself, so the values are empty.
    """
    return {res.io_equiv_class: ((), {}, {}, None) for res in chemdb.residues}


def _template(structure):
    return structure[0] if isinstance(structure, struc.AtomArrayStack) else structure


def _hydrogens_by_parent(template: struc.AtomArray) -> numpy.ndarray:
    """Resolved hydrogens bonded to each atom; bonded by residue name without bonds."""
    element = numpy.char.upper(template.element.astype(str))
    is_h = numpy.isin(element, _HYDROGEN) & numpy.isfinite(template.coord).all(-1)
    bonds = template.bonds
    if bonds is None:
        bonds = struc.connect_via_residue_names(template)
    a, b = bonds.as_array()[:, :2].T.astype(numpy.int64)
    parent = numpy.r_[a[is_h[b] & ~is_h[a]], b[is_h[a] & ~is_h[b]]]
    return numpy.bincount(parent, minlength=len(template))


def _bonded_out(template, residue_of, bonds) -> numpy.ndarray:
    """Atoms with a covalent bond to a heavy atom of another residue, metals aside."""
    element = numpy.char.upper(template.element.astype(str))
    other = numpy.isin(element, [*_HYDROGEN, *METAL_ELEMENTS])
    covalent = bonds[bonds[:, 2] != int(struc.BondType.COORDINATION)]
    a, b = covalent[:, 0], covalent[:, 1]
    across = (residue_of[a] != residue_of[b]) & ~other[a] & ~other[b]
    out = numpy.zeros(len(template), dtype=bool)
    out[numpy.r_[a[across], b[across]]] = True
    return out


def _residues_lacking_hydrogens(structure):
    """Residue starts, and which non-water residues with a hydrogen-bearing
    element have no hydrogen at finite coordinates."""
    template = _template(structure)
    starts = struc.get_residue_starts(template, add_exclusive_stop=True)
    if len(template) == 0:
        return starts, numpy.zeros(0, dtype=bool)
    element = numpy.char.upper(template.element.astype(str))
    resolved = numpy.isfinite(template.coord).all(axis=-1)
    first = starts[:-1]
    has_h = numpy.logical_or.reduceat(numpy.isin(element, _HYDROGEN) & resolved, first)
    has_carrier = numpy.logical_or.reduceat(numpy.isin(element, _CARRIES_HYDROGEN), first)
    names = template.res_name[first]
    lacking = ~has_h & has_carrier & ~numpy.isin(names, _WATER)
    return starts, lacking


def valence_capacity(element: str, charge: int, *, lowest: bool = True) -> int:
    """Bonds, hydrogens included, an atom holds: the lowest (or highest) valence
    of the element it is isoelectronic with at its charge; -1 for a metal or an
    unknown element."""
    table = Chem.GetPeriodicTable()
    try:
        number = table.GetAtomicNumber(str(element).capitalize())
    except RuntimeError:
        return -1
    if not number or -1 in table.GetValenceList(number):
        return -1
    valences = sorted(table.GetValenceList(number - charge)) if 0 < number - charge < 119 else [0]
    return max(valences[0] if lowest else valences[-1], 0)


def _set_hydrogens(mol, index: int, count: int, charge: int) -> None:
    atom = mol.GetAtomWithIdx(int(index))
    atom.SetNumExplicitHs(int(count))
    atom.SetNoImplicit(True)
    atom.SetFormalCharge(int(charge))
    atom.SetNumRadicalElectrons(0)


def _titrate(mol, ph: float):
    """Dimorphite-DL's most likely state of ``mol`` at ``ph``, drawn with
    ``mol``'s bonds, or None. Only protons carry over: an atom that gains or
    loses one gains or loses a unit of charge."""
    from jtmol.ligand._dimorphite import protonate_at_ph

    stripped = Chem.Mol(mol)
    Chem.RemoveStereochemistry(stripped)
    titrated = protonate_at_ph(stripped, ph, max_variants=1)
    if titrated is None or titrated.GetNumAtoms() != mol.GetNumAtoms():
        return None
    drawn = Chem.RWMol(mol)
    for atom, state in zip(drawn.GetAtoms(), titrated.GetAtoms()):
        gained = state.GetTotalNumHs() - atom.GetTotalNumHs()
        if gained:
            _set_hydrogens(
                drawn,
                atom.GetIdx(),
                state.GetTotalNumHs(),
                atom.GetFormalCharge() + gained,
            )
    drawn.UpdatePropertyCache(strict=False)
    return drawn.GetMol()


def _titrate_component(sub, ph, stated, links):
    """``(charge, hydrogens)`` per heavy atom of one component at ``ph``.

    ``stated`` holds declared hydrogen counts, -1 where unset; a declared atom
    keeps its input charge. ``links`` rows are (atom, atomic number, bond
    type) of bonds leaving the component; each is titrated as that atom bearing
    a methyl, so a linked group keeps its substitution.
    """
    mol = atom_array_to_rdkit(
        sub,
        set_coord=False,
        hydrogen_policy="remove",
        sanitize=True,
        attempt_fixing_corrupted_molecules=False,
    )
    n = len(sub)
    if len(links):
        capped = Chem.RWMol(mol)
        for index, number, bond_type in links:
            partner = capped.AddAtom(Chem.Atom(int(number)))
            order = {2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}.get(
                _BOND_ORDER.get(int(bond_type), 1), Chem.BondType.SINGLE
            )
            capped.AddBond(int(index), partner, order)
            capped.AddBond(partner, capped.AddAtom(Chem.Atom(6)), Chem.BondType.SINGLE)
        capped = capped.GetMol()
        if Chem.SanitizeMol(Chem.Mol(capped), catchErrors=True) == Chem.SanitizeFlags.SANITIZE_NONE:
            mol = capped
    mol.UpdatePropertyCache(strict=False)
    for (index,) in mol.GetSubstructMatches(_PHOSPHORYL_AT_VALENCE_3):
        _set_hydrogens(mol, index, mol.GetAtomWithIdx(index).GetTotalNumHs() + 2, 0)
    mol.UpdatePropertyCache(strict=False)
    # sanitizing draws a nitro group charge-separated; charges return as drawn
    redrawn = numpy.array([a.GetFormalCharge() for a in mol.GetAtoms()][:n]) - sub.charge
    with rdBase.BlockLogs():
        titrated = _titrate(mol, ph)
    titrated = Chem.RWMol(mol if titrated is None else titrated)
    for index in numpy.flatnonzero(stated >= 0):
        _set_hydrogens(titrated, index, stated[index], sub.charge[index] + redrawn[index])
    titrated.UpdatePropertyCache(strict=False)
    atoms = list(titrated.GetAtoms())[:n]
    charge = numpy.array([a.GetFormalCharge() for a in atoms]) - redrawn
    hydrogens = numpy.array([a.GetTotalNumHs() for a in atoms], dtype=numpy.int64)
    return charge, hydrogens


def _dictionary_hydrogens(res_name: str) -> dict:
    """Hydrogen count per heavy atom name of a component; empty without one."""
    try:
        template = atom_array_from_ccd_code(res_name)
    except Exception:  # noqa: BLE001  a placeholder code is the ordinary case
        return {}
    if template.bonds is None:
        return {}
    is_h = numpy.isin(numpy.char.upper(template.element.astype(str)), _HYDROGEN)
    a, b = template.bonds.as_array()[:, :2].T
    parent = numpy.r_[a[is_h[b] & ~is_h[a]], b[is_h[a] & ~is_h[b]]]
    count = numpy.bincount(parent, minlength=len(template))
    return {str(n): int(c) for n, c, h in zip(template.atom_name, count, is_h) if not h}


def _with_atomworks_hydrogens(
    structure,
    *,
    ph: float = 7.4,
    forms=None,
    hydrogens=None,
):
    """``structure`` with hydrogens on every residue lacking them that is not
    named in ``forms``.

    ``hydrogens`` is a count per atom to keep, -1 where none.
    Returns ``structure`` itself when nothing is added.
    """
    if isinstance(structure, struc.AtomArrayStack):
        models = [
            _with_atomworks_hydrogens(m, ph=ph, forms=forms, hydrogens=hydrogens) for m in structure
        ]
        if all(new is old for new, old in zip(models, structure)):
            return structure
        return struc.stack(models)

    starts, lacking = _residues_lacking_hydrogens(structure)
    if len(structure) == 0:
        return structure
    res_name = structure.res_name[starts[:-1]]
    placing = lacking & ~numpy.isin(res_name, list(forms or {}))
    if not placing.any():
        return structure
    if structure.bonds is None:
        raise ValueError(
            "Residues without hydrogens need bonds to be protonated: "
            f"{sorted(set(res_name[placing].tolist()))}"
        )

    n_atoms = len(structure)
    residue_of = struc.get_all_residue_positions(structure)
    element = numpy.char.upper(structure.element.astype(str))
    is_h = numpy.isin(element, _HYDROGEN)
    bonds = structure.bonds.as_array().astype(numpy.int64)
    if numpy.isin(bonds[:, 2], (int(struc.BondType.ANY), int(struc.BondType.AROMATIC))).any():
        raise ValueError("Bonds of unstated order (BondType.ANY or AROMATIC) cannot be protonated.")
    categories = structure.get_annotation_categories()
    charges = (
        structure.charge.astype(numpy.int64)
        if "charge" in categories
        else numpy.zeros(n_atoms, dtype=numpy.int64)
    )
    declared = numpy.full(n_atoms, -1) if hydrogens is None else numpy.asarray(hydrogens)

    selected = placing[residue_of] & ~is_h
    inner = bonds[selected[bonds[:, 0]] & selected[bonds[:, 1]]]
    crossing = bonds[
        (selected[bonds[:, 0]] ^ selected[bonds[:, 1]]) & ~is_h[bonds[:, 0]] & ~is_h[bonds[:, 1]]
    ]
    import networkx

    graph = networkx.Graph()
    graph.add_nodes_from(numpy.flatnonzero(selected).tolist())
    graph.add_edges_from(inner[:, :2].tolist())
    order_sum = numpy.zeros(n_atoms, dtype=numpy.int64)
    heavy_bonds = bonds[~is_h[bonds[:, 0]] & ~is_h[bonds[:, 1]]]
    for a, b, t in heavy_bonds:
        order = _BOND_ORDER.get(int(t), 1)
        order_sum[a] += order
        order_sum[b] += order
    boundary = numpy.zeros(n_atoms, dtype=bool)
    boundary[crossing[:, :2].ravel()] = True
    table = Chem.GetPeriodicTable()

    count = numpy.zeros(n_atoms, dtype=numpy.int64)
    new_charge = charges.copy()
    for component in networkx.connected_components(graph):
        indices = numpy.array(sorted(component))
        local = {int(g): i for i, g in enumerate(indices)}
        sub = structure[indices]
        sub.set_annotation("charge", charges[indices])
        mine = inner[numpy.isin(inner[:, 0], indices)]
        sub.bonds = struc.BondList(
            len(indices),
            numpy.array(
                [(local[int(a)], local[int(b)], int(t)) for a, b, t in mine],
                dtype=numpy.uint32,
            ).reshape(-1, 3),
        )
        links = []
        for a, b, t in crossing:
            for inside, outside in ((a, b), (b, a)):
                if int(inside) in local and element[outside] not in METAL_ELEMENTS:
                    links.append(
                        (
                            local[int(inside)],
                            table.GetAtomicNumber(element[outside].capitalize()),
                            int(t),
                        )
                    )
        charge, hydrogen = _titrate_component(sub, ph, declared[indices], sorted(links))
        interior = ~boundary[indices]
        new_charge[indices[interior]] = charge[interior]
        count[indices[interior]] = hydrogen[interior]
        for g in indices[~interior]:
            # a bond to another residue takes the room of a hydrogen
            room = valence_capacity(element[g], int(charges[g])) - order_sum[g]
            given = _dictionary_hydrogens(str(structure.res_name[g])).get(
                str(structure.atom_name[g])
            )
            count[g] = max(room, 0) if given is None else min(max(room, 0), given)
    count = numpy.where((declared >= 0) & selected, declared, count)
    for g in numpy.flatnonzero(selected):
        capacity = valence_capacity(element[g], int(new_charge[g]), lowest=False)
        if capacity >= 0 and declared[g] < 0:
            count[g] = min(count[g], max(capacity - order_sum[g], 0))

    parent = numpy.repeat(numpy.arange(n_atoms), numpy.where(selected, count, 0))
    names = numpy.empty(len(parent), dtype=object)
    for residue in numpy.unique(residue_of[parent]):
        mine = numpy.flatnonzero(residue_of[parent] == residue)
        taken = set(structure.atom_name[~is_h & (residue_of == residue)].tolist())
        counts = Counter(parent[mine].tolist())
        given = _hydrogen_names_by_parent(
            [
                (str(structure.atom_name[p]), str(structure.element[p]), n)
                for p, n in counts.items()
            ],
            taken,
        )
        for p, new in zip(counts, given):
            names[mine[parent[mine] == p]] = new

    coords = _placeholder_hydrogen_coords(structure, parent)

    # the placed residues' own unresolved hydrogens are replaced
    kept = ~(is_h & placing[residue_of])
    base = structure.copy()
    base.set_annotation("charge", new_charge.astype(numpy.int8))
    base.set_annotation(PROTONATION_VARIANT, numpy.full(n_atoms, -1, dtype=numpy.int8))
    if "charge" not in categories and _FORMAL_CHARGE_SPECIFIED not in categories:
        base.set_annotation(_FORMAL_CHARGE_SPECIFIED, placing[residue_of])
    base.bonds = None
    added = base[parent]
    added.coord = coords
    added.atom_name = names.astype(str)
    added.element[:] = "H"
    added.charge[:] = 0
    merged = struc.concatenate([base, added])
    total = n_atoms + len(parent)
    h_bonds = numpy.c_[
        parent,
        n_atoms + numpy.arange(len(parent)),
        numpy.full(len(parent), int(struc.BondType.SINGLE)),
    ]
    merged.bonds = struc.BondList(
        total, numpy.r_[bonds, h_bonds.reshape(-1, 3)].astype(numpy.uint32)
    )
    residue_key = numpy.r_[residue_of, residue_of[parent]]
    is_new = numpy.r_[numpy.zeros(n_atoms), numpy.ones(len(parent))]
    keep = numpy.r_[kept, numpy.ones(len(parent), dtype=bool)]
    order = numpy.lexsort((numpy.arange(total), is_new, residue_key))
    return merged[order[keep[order]]]


def _placeholder_hydrogen_coords(structure, parent) -> numpy.ndarray:
    """A position for each new hydrogen at bond length from its parent, spread
    away from the parent's other neighbours."""
    coords = numpy.full((len(parent), 3), numpy.nan)
    neighbours, _ = structure.bonds.get_all_bonds()
    rng = numpy.random.default_rng(0)
    placed: dict = {}
    for i, p in enumerate(parent):
        origin = structure.coord[p]
        if not numpy.isfinite(origin).all():
            continue
        others = [structure.coord[j] for j in neighbours[p] if j >= 0]
        others += placed.get(int(p), [])
        away = numpy.zeros(3)
        for other in others:
            if numpy.isfinite(other).all():
                delta = origin - other
                away += delta / max(numpy.linalg.norm(delta), 1e-6)
        if numpy.linalg.norm(away) < 0.1:
            away = away + rng.normal(size=3)
        coords[i] = origin + away / numpy.linalg.norm(away)
        placed.setdefault(int(p), []).append(coords[i])
    return coords


def _dictionary_component(res_name: str):
    """``(names, elements, charges, leaving, bonds)`` of a component's heavy
    atoms in the dictionary bundled with biotite, or None without an entry.

    ``bonds`` maps a pair of heavy atom names to its biotite bond type.
    """
    import biotite.structure.info as info

    try:
        template = atom_array_from_ccd_code(res_name)
    except Exception:  # noqa: BLE001  a placeholder code is the ordinary case
        return None
    if template.bonds is None:
        return None
    atoms = info.get_ccd()["chem_comp_atom"]
    mine = atoms["comp_id"].as_array() == str(res_name).upper()
    flagged = dict(
        zip(
            atoms["atom_id"].as_array()[mine].tolist(),
            (atoms["pdbx_leaving_atom_flag"].as_array()[mine] == "Y").tolist(),
        )
    )
    heavy = ~numpy.isin(numpy.char.upper(template.element.astype(str)), _HYDROGEN)
    names = [str(n) for n in template.atom_name]
    bonds = {
        frozenset((names[a], names[b])): int(t)
        for a, b, t in template.bonds.as_array()
        if heavy[a] and heavy[b]
    }
    keep = numpy.flatnonzero(heavy)
    return (
        [names[i] for i in keep],
        [str(template.element[i]) for i in keep],
        [int(template.charge[i]) for i in keep],
        {names[i]: bool(flagged.get(names[i], False)) for i in keep},
        bonds,
    )


def _with_declared_atoms(structure: struc.AtomArray, known_names) -> struc.AtomArray:
    """``structure`` with the heavy atoms a component's dictionary entry
    declares and the structure lacks, at NaN coordinates.

    Upstream's reader does this through AtomWorks, so a residue type is built
    for the whole component and not for the part a structure resolved. A
    residue is completed when it is not in ``known_names``, every heavy atom
    it has is named in the dictionary entry, and at least three are present. A
    leaving atom is not added where its neighbour is bonded to another
    residue, which is the bond that displaced it.
    """
    if isinstance(structure, struc.AtomArrayStack) or structure.bonds is None:
        return structure
    starts = struc.get_residue_starts(structure, add_exclusive_stop=True)
    residue_of = struc.get_all_residue_positions(structure)
    element = numpy.char.upper(structure.element.astype(str))
    is_h = numpy.isin(element, _HYDROGEN)
    bonds = structure.bonds.as_array().astype(numpy.int64)
    bonded_out = _bonded_out(structure, residue_of, bonds)
    known = set(known_names) | set(_WATER)

    additions = []  # (residue, name, element, charge)
    new_bonds = []  # (residue, name, name, type)
    for r, (start, stop) in enumerate(zip(starts[:-1], starts[1:])):
        res_name = str(structure.res_name[start])
        if res_name in known:
            continue
        component = _dictionary_component(res_name)
        if component is None:
            continue
        names, elements, charges, leaving, template_bonds = component
        present = {str(structure.atom_name[i]) for i in range(start, stop) if not is_h[i]}
        if len(present) < 3 or not present <= set(names):
            continue
        linked = {str(structure.atom_name[i]) for i in range(start, stop) if bonded_out[i]}
        neighbours: dict = {}
        for pair in template_bonds:
            a, b = tuple(pair)
            neighbours.setdefault(a, set()).add(b)
            neighbours.setdefault(b, set()).add(a)
        added = set()
        for name, symbol, charge in zip(names, elements, charges):
            if name in present:
                continue
            if leaving[name] and neighbours.get(name, set()) & linked:
                continue
            added.add(name)
            additions.append((r, name, symbol, charge))
        for pair, bond_type in template_bonds.items():
            if pair & added and pair <= present | added:
                new_bonds.append((r, *sorted(pair), bond_type))
    if not additions:
        return structure

    n_atoms = len(structure)
    # a bond table cannot be indexed with repeated atoms
    base = structure.copy()
    base.bonds = None
    extra = base[numpy.array([starts[r] for r, *_ in additions])]
    extra.coord[:] = numpy.nan
    extra.atom_name = numpy.array([name for _, name, _, _ in additions])
    extra.element = numpy.array([symbol for _, _, symbol, _ in additions])
    if "charge" in base.get_annotation_categories():
        extra.charge = numpy.array([charge for *_, charge in additions])
    merged = struc.concatenate([base, extra])
    index = {(int(residue_of[i]), str(structure.atom_name[i])): i for i in range(n_atoms)}
    index.update({(r, name): n_atoms + k for k, (r, name, _, _) in enumerate(additions)})
    added_bonds = numpy.array(
        [(index[r, a], index[r, b], t) for r, a, b, t in new_bonds], dtype=numpy.int64
    ).reshape(-1, 3)
    merged.bonds = struc.BondList(len(merged), numpy.r_[bonds, added_bonds].astype(numpy.uint32))
    residue_key = numpy.r_[residue_of, [r for r, *_ in additions]]
    order = numpy.lexsort((numpy.arange(len(merged)), residue_key))
    return merged[order]
