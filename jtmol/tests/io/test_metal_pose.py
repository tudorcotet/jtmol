"""A zinc ion in an AtomArray loads through the database's ion residue types.

A GLY dipeptide with a zinc 2.2 A from the first carbonyl oxygen. No
parameter file is given: ZN is a residue class of the database, with one
type per coordination geometry. The reference values are tmol 1.0.0's for
the same atoms.
"""

from __future__ import annotations

import numpy as np
import pytest

ZN_XYZ = [1.3, 4.6, 0.0]

# from tmol 1.0.0
TMOL_BLOCK_TYPES = ["GLY:nterm:metal_O", "GLY:cterm", "ZN_tetrahedral"]
TMOL_METAL_COORDINATION = 0.6972234503997996
# V1 lies on the ray to the donor, at the type's ideal distance
TMOL_V1 = [1.3, 2.456, 0.0]


def _build_arr(with_zn: bool):
    import biotite.structure as struc

    def a(name, resn, resi, elem, xyz, hetero=False):
        return struc.Atom(
            xyz,
            chain_id="A",
            res_id=resi,
            res_name=resn,
            atom_name=name,
            element=elem,
            hetero=hetero,
        )

    atoms = [
        a("N", "GLY", 1, "N", [0.0, 0.0, 0.0]),
        a("CA", "GLY", 1, "C", [1.46, 0.0, 0.0]),
        a("C", "GLY", 1, "C", [2.0, 1.4, 0.0]),
        a("O", "GLY", 1, "O", [1.3, 2.4, 0.0]),
        a("N", "GLY", 2, "N", [3.3, 1.5, 0.0]),
        a("CA", "GLY", 2, "C", [4.0, 2.7, 0.0]),
        a("C", "GLY", 2, "C", [5.5, 2.5, 0.0]),
        a("O", "GLY", 2, "O", [6.1, 1.5, 0.0]),
    ]
    if with_zn:
        atoms.append(a("ZN", "ZN", 3, "ZN", ZN_XYZ, hetero=True))
    return struc.array(atoms)


def test_zn_loads_as_the_database_ion() -> None:
    import jtmol
    from jtmol.database import ParameterDatabase
    from jtmol.score.metal import MetalCoordinationEnergyTerm

    ps = jtmol.pose_stack_from_atom_array(_build_arr(with_zn=True))
    pbt = ps.packed_block_types
    bts = [pbt.active_block_types[i] for i in np.asarray(ps.block_type_ind)[0]]
    assert [bt.name for bt in bts] == TMOL_BLOCK_TYPES

    # the ion is a non-polymer block of the metal atom and its site virtuals
    zn = bts[2]
    assert [atom.name for atom in zn.atoms] == ["ZN", "V1", "V2", "V3", "V4"]
    assert zn.atoms[0].atom_type == "Zn2p"
    start = int(np.asarray(ps.block_coord_offset)[0, 2])
    coords = np.asarray(ps.coords)[0]
    assert np.allclose(coords[start], ZN_XYZ, atol=1e-5)
    assert np.allclose(coords[start + 1], TMOL_V1, atol=1e-3)

    # its first site is bonded to the carbonyl oxygen of GLY 1
    irc = np.asarray(ps.inter_residue_connections)[0]
    site1 = zn.connection_to_cidx["site1"]
    donor_conn = bts[0].connection_to_cidx["metal_O"]
    assert irc[2, site1].tolist() == [0, donor_conn]
    assert irc[0, donor_conn].tolist() == [2, site1]
    assert bts[0].connections[donor_conn].atom == "O"

    term = MetalCoordinationEnergyTerm(ParameterDatabase.get_default())
    energy = term(ps, term.setup_for_pose_stack(ps))[jtmol.ScoreType.metal_coordination]
    assert float(energy[0]) == pytest.approx(TMOL_METAL_COORDINATION, abs=1e-4)


def test_the_palette_is_no_wider_without_a_metal() -> None:
    import jtmol

    without = jtmol.pose_stack_from_atom_array(_build_arr(with_zn=False))
    with_zn = jtmol.pose_stack_from_atom_array(_build_arr(with_zn=True))
    assert without.packed_block_types.max_n_conn < with_zn.packed_block_types.max_n_conn
    assert not any(bt.metal_sites for bt in without.packed_block_types.active_block_types)


def test_a_written_zinc_pose_reads_back() -> None:
    import jtmol

    ps = jtmol.pose_stack_from_atom_array(_build_arr(with_zn=True))
    for fmt in ("pdb", "cif"):
        text = jtmol.file_from_pose_stack(ps, format=fmt)
        # the site virtuals are not written; the bond to the donor is
        assert " V1 " not in text
        again = jtmol.pose_stack_from_file(text, fmt)
        names = [
            again.packed_block_types.active_block_types[i].name
            for i in np.asarray(again.block_type_ind)[0]
        ]
        assert names == TMOL_BLOCK_TYPES, fmt
        assert np.array_equal(
            np.asarray(again.inter_residue_connections),
            np.asarray(ps.inter_residue_connections),
        )
        assert np.allclose(np.asarray(again.coords), np.asarray(ps.coords), atol=2e-3)
