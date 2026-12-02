"""Match backbone atoms between residue types.

Ported from ``tmol.pack.rotamer._mainchain_fingerprint``. When a rotamer of
one block type is built on the backbone of another, the degrees of freedom of
the atoms the sampler does not rebuild are copied from the input residue. An
atom is identified by a fingerprint that does not depend on its name: which
mainchain atom it hangs from, how many bonds away, which side of the backbone
it sits on, and its element.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from jtmol.pack.rotamer.kinforest import (
    coord_dihedrals,
    rotamer_kinforest,
    sidechain_atoms,
)


def _chiral_reference_points(rt, mc_atoms, mc_index):
    """Icoor indices of the two points that define the sides of a mainchain atom."""
    backbone = [int(rt.at_to_icoor_ind[atom]) for atom in mc_atoms]
    if "down" in rt.icoors_index:
        backbone.insert(0, rt.icoors_index["down"])
        mc_index += 1
    if "up" in rt.icoors_index:
        backbone.append(rt.icoors_index["up"])
    if len(backbone) < 3:
        raise ValueError(f"{rt.name}: fewer than three backbone points")
    if mc_index == 0:
        return backbone[1], backbone[2]
    if mc_index == len(backbone) - 1:
        return backbone[-2], backbone[-3]
    return backbone[mc_index - 1], backbone[mc_index + 1]


def atom_fingerprints(rt: Any, chem_db: Any) -> tuple:
    """A fingerprint for every atom of a polymer block type, cached on it:
    ``(mc_ind, mc_bond_dist, chirality, element, duplicate_index)``."""
    cached = getattr(rt, "_atom_fingerprints", None)
    if cached is not None:
        return cached
    kf = rotamer_kinforest(rt)
    parents = np.where(kf.parent < 0, 0, kf.parent)
    parents_to = np.empty(rt.n_atoms, dtype=np.int64)
    parents_to[kf.id] = kf.id[parents]  # parent of each atom, block-type order

    element_for_type = {}
    for at in chem_db.atom_types:
        element_for_type.setdefault(at.name, at.element)
    number_for_element = {}
    for element in chem_db.element_types:
        number_for_element.setdefault(element.name, element.atomic_number)
    mc_atoms = np.array(
        [rt.atom_to_idx[at] for at in rt.properties.polymer.mainchain_atoms],
        dtype=np.int64,
    )
    mc_ind = np.full(rt.n_atoms, -1, dtype=np.int64)
    mc_ind[mc_atoms] = np.arange(mc_atoms.shape[0])
    n_bonds = np.bincount(
        np.concatenate(
            (np.asarray(rt.bond_indices)[:, 0], np.asarray(rt.ordered_connection_atoms))
        ).astype(np.int64),
        minlength=rt.n_atoms,
    )
    ideal = np.asarray(rt.ideal_coords, dtype=np.float64)

    fingerprints, seen = [], {}
    for at in range(rt.n_atoms):
        chirality = 0
        mc_anc, bonds_from_mc, atom = mc_ind[at], 0, at
        for _ in range(rt.n_atoms):
            if mc_anc != -1:
                break
            par = parents_to[atom]
            if par == atom:
                break
            mc_anc, atom = mc_ind[par], par
            bonds_from_mc += 1
        if mc_anc == -1:
            raise ValueError(f"{rt.name}: atom {at} does not descend from the mainchain")
        # A mainchain atom with four substituents has two off-backbone ones;
        # label which side each is on, so glycine's two hydrogens differ.
        if bonds_from_mc == 1 and n_bonds[atom] == 4:
            first, second = _chiral_reference_points(rt, mc_atoms, int(mc_anc))
            dihe = np.degrees(
                coord_dihedrals(
                    ideal[rt.at_to_icoor_ind[at]],
                    ideal[rt.at_to_icoor_ind[atom]],
                    ideal[first],
                    ideal[second],
                )
            )
            if abs(dihe) < 1 or abs(180 - abs(dihe)) < 1:
                chirality = 3
            else:
                chirality = 1 if dihe > 0 else 2
        base = (
            int(mc_anc),
            int(bonds_from_mc),
            chirality,
            int(number_for_element[element_for_type[rt.atoms[at].atom_type]]),
        )
        dup = seen.get(base, 0)
        seen[base] = dup + 1
        fingerprints.append(base + (dup,))
    fingerprints = tuple(fingerprints)
    object.__setattr__(rt, "_atom_fingerprints", fingerprints)
    return fingerprints


def retained_atoms(rt: Any, sampler: Any) -> np.ndarray:
    """Atoms a sampler keeps from the input residue: all but its sidechain."""
    roots = tuple(sorted(set(sampler.first_sc_atoms_for_rt(rt))))
    return np.nonzero(~sidechain_atoms(rt, roots))[0]


def dof_copy_atoms(src_rt, tgt_rt, sampler, samplers, chem_db):
    """Atom pairs whose degrees of freedom move from an input residue to a rotamer.

    The source side is the union of what every sampler in the task retains on
    the source type; the target side is what ``sampler`` retains on the
    target type. Returns ``(src_atoms, tgt_atoms)`` in block-type atom order.
    """
    empty = np.zeros(0, dtype=np.int64)
    for rt in (src_rt, tgt_rt):
        if not rt.properties.polymer.is_polymer:
            return empty, empty
    if not sampler.defines_rotamers_for_rt(tgt_rt):
        return empty, empty
    src_fps = atom_fingerprints(src_rt, chem_db)
    source = {}
    for s in samplers:
        if s.defines_rotamers_for_rt(src_rt):
            for at in retained_atoms(src_rt, s):
                source[src_fps[at]] = int(at)
    tgt_fps = atom_fingerprints(tgt_rt, chem_db)
    pairs = [
        (source[tgt_fps[at]], int(at))
        for at in retained_atoms(tgt_rt, sampler)
        if tgt_fps[at] in source
    ]
    if not pairs:
        return empty, empty
    arr = np.array(pairs, dtype=np.int64)
    return arr[:, 0], arr[:, 1]
