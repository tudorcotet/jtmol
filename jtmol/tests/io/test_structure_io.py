"""Structure files in and out, checked against poses built by tmol 1.0.0.

The fixtures under ``jtmol/tests/data/tmol1`` come from tmol 1.0.0:
``3plc.tmol1.pdb`` and ``3plc.tmol1.cif`` are what its ``file_from_pose_stack``
wrote for ``3plc.pdb``, ``3plc.pose.json`` is the pose it wrote them from, and
``sequences.json`` holds its ``extended_pose_stack_from_sequences`` poses.
``scripts/io_parity_tmol_side.py`` and ``scripts/io_parity_tmol_sequences.py``
regenerate them.
"""

from __future__ import annotations

import functools
import gzip
import io
import json
from pathlib import Path

import jax
import numpy as np
import pytest

import jtmol

DATA = Path(__file__).resolve().parents[1] / "data" / "tmol1"

# These tests compare with poses tmol built from the same files, whose
# hydrogens are to be read as they are.
_load = functools.partial(jtmol.pose_stack_from_file, no_optH=True)


def _blocks(pose, p=0):
    pbt = pose.packed_block_types
    bti = np.asarray(pose.block_type_ind)[p]
    off = np.asarray(pose.block_coord_offset)[p]
    coords = np.asarray(pose.coords)[p]
    conn = np.asarray(pose.inter_residue_connections)[p]
    info = pose.pdb_info
    out = []
    for b in np.flatnonzero(bti >= 0):
        bt = pbt.active_block_types[int(bti[b])]
        out.append(
            {
                "name": bt.name,
                "xyz": dict(zip((a.name for a in bt.atoms), coords[off[b] :])),
                "conn": conn[b, : len(bt.connections)].tolist(),
                "chain_id": int(np.asarray(pose.chain_id)[p, b]),
                "chain_label": str(info.chain_labels[p, b]),
                "res_label": int(info.residue_labels[p, b]),
                "ins_code": str(info.residue_insertion_codes[p, b]),
            }
        )
    return out


def _assert_matches(pose, ref_blocks, atol):
    mine = _blocks(pose)
    assert [b["name"] for b in mine] == [b["name"] for b in ref_blocks]
    for a, b in zip(mine, ref_blocks):
        assert a["conn"] == b["conn"][: len(a["conn"])], a["name"]
        for key in ("chain_id", "chain_label", "res_label", "ins_code"):
            assert a[key] == b[key]
        assert set(a["xyz"]) == set(b["atoms"])
        for name, xyz in zip(b["atoms"], b["coords"]):
            np.testing.assert_allclose(a["xyz"][name], xyz, atol=atol)


@pytest.fixture(scope="module")
def ref_3plc():
    return json.loads((DATA / "3plc.pose.json").read_text())["poses"][0]["blocks"]


# 3plc has a missing-density gap between residues 26 and 35 of one chain,
# four disulfides and both chain termini.
@pytest.mark.parametrize("ext,atol", [("pdb", 6e-4), ("cif", 1e-5)])
def test_load_tmol_written_file(ref_3plc, ext, atol):
    pose = _load(DATA / f"3plc.tmol1.{ext}")
    _assert_matches(pose, ref_3plc, atol)
    # the gap leaves both sides unbonded without making them termini
    assert ref_3plc[25]["name"] == "THR" and ref_3plc[25]["conn"][1] == [-1, -1]
    assert ref_3plc[26]["name"] == "ASP" and ref_3plc[26]["conn"][0] == [-1, -1]


@pytest.mark.parametrize("fmt,atol", [("pdb", 1.2e-3), ("cif", 1e-5)])
def test_write_then_read(ref_3plc, fmt, atol):
    pose = _load(DATA / "3plc.tmol1.cif")
    text = jtmol.file_from_pose_stack(pose, format=fmt)
    again = _load(text)
    _assert_matches(again, ref_3plc, atol)
    np.testing.assert_allclose(again.pdb_info.atom_b_factor, pose.pdb_info.atom_b_factor, atol=6e-3)


def test_sources_and_formats(tmp_path, ref_3plc):
    import biotite.structure.io.pdbx as pdbx

    text = (DATA / "3plc.tmol1.pdb").read_text()
    n_atoms = sum(len(b["atoms"]) for b in ref_3plc)
    assert len(jtmol.atom_array_from_file(text)) == n_atoms
    assert len(jtmol.atom_array_from_file(io.StringIO(text), "pdb")) == n_atoms
    gz = tmp_path / "x.pdb.gz"
    gz.write_bytes(gzip.compress(text.encode()))
    assert len(jtmol.atom_array_from_file(gz)) == n_atoms

    array = jtmol.atom_array_from_file(DATA / "3plc.tmol1.cif")
    bcif = pdbx.BinaryCIFFile()
    pdbx.set_structure(bcif, array)
    path = tmp_path / "x.bcif"
    bcif.write(path)
    np.testing.assert_allclose(jtmol.atom_array_from_file(path).coord, array.coord, atol=2e-3)

    written = jtmol.file_from_atom_array(array, tmp_path / "y.cif")
    np.testing.assert_allclose(jtmol.atom_array_from_file(written).coord, array.coord, atol=1e-5)
    with pytest.raises(ValueError):
        jtmol.file_from_atom_array(array, format="sdf")
    with pytest.raises(ValueError):
        jtmol.atom_array_from_file("no records here\n")


def test_residue_range_and_aliases(ref_3plc, tmp_path):
    pose = _load(DATA / "3plc.tmol1.pdb", residue_start=2, residue_end=10)
    assert (
        jtmol.get_sequence(pose)
        == jtmol.get_sequence(jtmol.pose_stack_from_pdb(str(DATA / "3plc.tmol1.pdb")))[2:10]
    )
    out = tmp_path / "z.pdb"
    jtmol.write_pose_stack_pdb(pose, str(out))
    assert len(jtmol.atom_array_from_file(out)) == int(
        np.asarray(pose.block_coord_offset)[0, -1]
    ) + len(pose.block_type(0, 7).atoms)


_SDF = """\
methanol
  test

  6  5  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.4000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
   -0.3600    1.0300    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.3600   -0.5100    0.8900 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.3600   -0.5100   -0.8900 H   0  0  0  0  0  0  0  0  0  0  0  0
    1.7200    0.9100    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  1  3  1  0
  1  4  1  0
  1  5  1  0
  2  6  1  0
M  END
$$$$
"""


def test_small_molecule_formats():
    array = jtmol.atom_array_from_file(_SDF, res_name="MOH")
    # tmol 1.0.0 names the atoms of an SDF molecule by element and position
    assert array.atom_name.tolist() == ["C1", "O2", "H3", "H4", "H5", "H6"]
    assert set(array.res_name) == {"MOH"} and array.hetero.all()
    assert array.bonds.get_bond_count() == 5
    assert set(jtmol.atom_array_from_file(_SDF).res_name) == {"L_1"}

    pytest.importorskip("rdkit")
    mol2 = Path(__file__).resolve().parents[1] / "data/protein_ligand_test/cdk2.lig.mol2"
    ligand = jtmol.atom_array_from_file(mol2)
    assert len(ligand) > 0 and ligand.bonds.get_bond_count() >= len(ligand) - 1
    assert len(set(ligand.atom_name)) == len(ligand)
    text = mol2.read_text()
    first = ligand.atom_name[0]
    renamed = text.replace(f" {ligand.atom_name[1]} ", f" {first} ", 1)
    assert jtmol.atom_array_from_file(renamed).atom_name[:2].tolist() == [first, first + "2"]
    bond = text.partition("@<TRIPOS>BOND")[2].splitlines()[1]
    undefined = text.replace(bond, " ".join(bond.split()[:3] + ["un"]), 1)
    with pytest.raises(ValueError, match="bond order"):
        jtmol.atom_array_from_file(undefined)


def test_extended_pose_stack_from_sequences():
    ref = json.loads((DATA / "sequences.json").read_text())
    for seq, rec in ref.items():
        pose = jtmol.extended_pose_stack_from_sequences(seq)
        _assert_matches(pose, rec["blocks"], atol=1e-3)
    stack = jtmol.extended_pose_stack_from_sequences(["AG", "W[TRP:nterm]C[CYS]"])
    assert jtmol.get_sequence(stack, 0) == "AG"
    assert [stack.block_type(1, b).name for b in range(2)] == ["TRP:nterm", "CYS:cterm"]
    with pytest.raises(ValueError):
        jtmol.extended_pose_stack_from_sequences("A::G")


def test_head_to_tail_cyclic_peptide():
    # tmol 1.0.0 reads this 14-residue peptide as GLY ... ASP with no terminus
    # variants, the up connection of ASP 14 bonded to the down connection of
    # GLY 1, and a disulfide between residues 3 and 11.
    path = DATA / "cyclic_1jbl.tmol1.pdb"
    pose = _load(path)
    blocks = _blocks(pose)
    assert [b["name"] for b in blocks] == [
        "GLY", "ARG", "CYD", "THR", "LYS", "SER", "ILE",
        "PRO", "PRO", "ILE", "CYD", "PHE", "PRO", "ASP",
    ]  # fmt: skip
    assert blocks[0]["conn"] == [[13, 1], [1, 0]]
    assert blocks[13]["conn"] == [[12, 1], [0, 0]]
    assert blocks[2]["conn"][2] == [10, 2]
    # one bond between the closing connections
    assert int(np.asarray(pose.inter_block_bondsep)[0, 0, 13, 0, 1]) == 1

    opened = _load(path, find_additional_cyclic_closures=False)
    assert [opened.block_type(0, b).name for b in (0, 13)] == ["GLY:nterm", "ASP:cterm"]


def test_hydrogens_built_as_tmol_does_without_optH():
    # 2OOB.pdb has no hydrogens. The reference is tmol 1.0.0's pose for its
    # first 40 residues with no_optH=True; every atom agrees, built ones too.
    ref = json.loads((DATA / "2OOB_first40_no_optH.pose.json").read_text())
    pose = _load(DATA.parent / "2OOB.pdb", residue_end=40)
    blocks = ref["poses"][0]["blocks"]
    assert sum(name.startswith("H") for b in blocks for name in b["atoms"]) > 300
    _assert_matches(pose, blocks, atol=1e-3)


def _atom37_inputs(res_names, atom37):
    from jtmol.io.canonical_ordering import default_canonical_ordering

    co = default_canonical_ordering()
    res_types = np.array([[co.restype_index(name) for name in res_names]])
    # unused slots are null in the fixture; they are never read
    return res_types, np.nan_to_num(np.array([atom37], dtype=np.float32))


def test_pose_stack_from_atom37():
    # atom37_1ubq.json: residues 3 to 24 of 1ubq as heavy atoms in atom37
    # slots, in two chains, with residue 14 of the range left unbonded to
    # residue 13 as across missing density; the pose tmol 1.0.0 builds from
    # them with pose_stack_from_atom37; and the gradient of
    # sum(coords * weight) with respect to the atom37 array.
    # scripts/io_parity_tmol_atom37.py writes it.
    from jtmol.io import pose_stack_from_atom37

    ref = json.loads((DATA / "atom37_1ubq.json").read_text())
    res_types, atom37 = _atom37_inputs(ref["res_names"], ref["atom37"])
    chain = np.array([ref["chain_id"]])
    gap = np.zeros(chain.shape + (2,), dtype=bool)
    gap[0, ref["gap"] - 1, 1] = gap[0, ref["gap"], 0] = True
    pose = pose_stack_from_atom37(atom37, res_types, chain, res_not_connected=gap)
    mine = _blocks(pose)
    assert [b["name"] for b in mine] == [b["name"] for b in ref["blocks"]]
    assert mine[9]["name"] == "THR:cterm" and mine[10]["name"] == "ILE:nterm"
    # the gap unbonds two residues without making them termini
    assert mine[13]["name"] == "GLU" and mine[13]["conn"][1] == [-1, -1]
    assert mine[14]["name"] == "VAL" and mine[14]["conn"][0] == [-1, -1]
    for a, b in zip(mine, ref["blocks"]):
        assert a["conn"] == b["conn"][: len(a["conn"])] and a["chain_id"] == b["chain_id"]
        assert set(a["xyz"]) == set(b["atoms"])
        for name, xyz in zip(b["atoms"], b["coords"]):
            np.testing.assert_allclose(a["xyz"][name], xyz, atol=2e-5)

    weight = np.zeros(pose.coords.shape, dtype=np.float32)
    offsets = np.asarray(pose.block_coord_offset)[0]
    for b, block in enumerate(mine):
        for a, name in enumerate(block["xyz"]):
            code = 0.37 * b + 0.11 * sum(map(ord, name))
            weight[0, offsets[b] + a] = np.sin(code + 1.3 * np.arange(3))

    @jax.jit
    def loss(x):
        built = pose_stack_from_atom37(x, res_types, chain, res_not_connected=gap)
        return (built.coords * weight).sum()

    grad = np.asarray(jax.grad(loss)(atom37))[0]
    assert np.abs(ref["grad"]).max() > 4.0
    np.testing.assert_allclose(grad, ref["grad"], atol=2e-5)


def test_atom37_declared_bonds_and_rebuilt_hydrogens():
    from jtmol.io import ATOM37_NAMES, pose_stack_from_atom37

    # An extended pose has its hydrogens at their ideal internal coordinates,
    # so rebuilding them from its heavy atoms must return the same pose.
    start = jtmol.extended_pose_stack_from_sequences("ACGCHA")
    blocks = _blocks(start)
    atom37 = [
        [b["xyz"].get(name, [None] * 3) if name != "OXT" else [None] * 3 for name in ATOM37_NAMES]
        for b in blocks
    ]
    res_types, atom37 = _atom37_inputs([b["name"][:3] for b in blocks], atom37)
    chain = np.zeros((1, 6), dtype=int)
    pose = pose_stack_from_atom37(atom37, res_types, chain)
    assert [b["name"] for b in _blocks(pose)] == [b["name"] for b in blocks]
    np.testing.assert_allclose(pose.coords, start.coords, atol=1e-4)

    bonded = pose_stack_from_atom37(
        atom37, res_types, chain, disulfides=[(0, 1, 3)], cyclic_bonds=[(0, 5, 0)]
    )
    names = [b["name"] for b in _blocks(bonded)]
    assert names == ["ALA", "CYD", "GLY", "CYD", "HIS", "ALA"]
    conn = np.asarray(bonded.inter_residue_connections)[0]
    assert conn[5, 1].tolist() == [0, 0] and conn[1, 2].tolist() == [3, 2]
    with pytest.raises(ValueError):
        pose_stack_from_atom37(atom37[:, :, :3], res_types, chain)
    with pytest.raises(ValueError):
        pose_stack_from_atom37(np.full_like(atom37, np.nan), res_types, chain)


def test_insertion_codes_round_trip():
    pose = _load(DATA / "3plc.tmol1.cif")
    info = pose.pdb_info
    # residues 11 and 12 become 10A and 10B, as in antibody numbering
    info.residue_labels[0, 10:12] = 10
    info.residue_insertion_codes[0, 10:12] = ["A", "B"]
    for fmt in ("pdb", "cif"):
        again = _load(jtmol.file_from_pose_stack(pose, format=fmt))
        assert jtmol.get_sequence(again) == jtmol.get_sequence(pose)
        assert again.pdb_info.residue_labels[0, 8:13].tolist() == [9, 10, 10, 10, 13]
        assert again.pdb_info.residue_insertion_codes[0, 8:13].tolist() == ["", "", "A", "B", ""]
        assert jtmol.block_for_residue_label(again, 0, "A", "10B") == 11


def test_assembly_copies_get_their_own_chains():
    import biotite.structure.io.pdbx as pdbx

    cif = pdbx.CIFFile.read(str(DATA / "3plc.tmol1.cif"))
    identity = {f"matrix[{i}][{j}]": [float(i == j)] * 2 for i in (1, 2, 3) for j in (1, 2, 3)}
    shift = {"vector[1]": [0.0, 40.0], "vector[2]": [0.0, 0.0], "vector[3]": [0.0, 0.0]}
    cif.block["pdbx_struct_oper_list"] = pdbx.CIFCategory({"id": ["1", "2"], **identity, **shift})
    asym = ",".join(sorted(set(cif.block["atom_site"]["label_asym_id"].as_array(str))))
    cif.block["pdbx_struct_assembly_gen"] = pdbx.CIFCategory(
        {"assembly_id": ["1"], "oper_expression": ["1,2"], "asym_id_list": [asym]}
    )
    text = io.StringIO()
    cif.write(text)

    one = _load(DATA / "3plc.tmol1.cif")
    two = _load(text.getvalue(), assembly_id="1")
    n = one.max_n_blocks
    assert two.max_n_blocks == 2 * n
    # tmol 1.0.0 names the copies of chain A "A_1" and "A_2"
    assert two.pdb_info.chain_labels[0, [0, n - 1, n, 2 * n - 1]].tolist() == [
        "A_1",
        "A_1",
        "A_2",
        "A_2",
    ]
    assert np.asarray(two.chain_id)[0, [0, n]].tolist() == [0, 1]
    n_atoms = one.coords.shape[1]
    np.testing.assert_allclose(two.coords[0, :n_atoms], one.coords[0], atol=1e-4)
    np.testing.assert_allclose(
        two.coords[0, n_atoms:] - one.coords[0], [[40.0, 0.0, 0.0]] * n_atoms, atol=1e-4
    )


def test_built_hydrogens_do_not_depend_on_the_placement_path():
    """The host's placement of missing leaf atoms, the traced one and an
    atom whose references lie on a line."""
    from jtmol.io.build_missing_leaf_atoms import LeafAtomPlan, build_missing_leaf_atoms

    rng = np.random.default_rng(0)
    coords = rng.normal(scale=3.0, size=(2, 12, 3)).astype(np.float32)
    coords[1, :3] = [[2, 0, 0], [1, 0, 0], [0, 0, 0]]
    ancestors = np.array([[0, 1, 2], [3, 4, 5], [0, 1, 2], [6, 7, 8]])
    geom = np.stack([rng.uniform(-3, 3, 4), rng.uniform(1, 2, 4), rng.uniform(1, 1.5, 4)], -1)
    plan = LeafAtomPlan(np.array([0, 0, 1, 1]), np.array([9, 10, 9, 10]), ancestors, geom)
    host = build_missing_leaf_atoms(coords, plan)
    assert host.dtype == np.float32 and np.isfinite(host).all()
    traced = jax.jit(lambda x: build_missing_leaf_atoms(x, plan))(coords)
    np.testing.assert_allclose(host, traced, atol=2e-6)
    placed = np.asarray(host)[plan.pose, plan.atom]
    parent = coords[plan.pose, ancestors[:, 0]]
    np.testing.assert_allclose(np.linalg.norm(placed - parent, axis=-1), geom[:, 2], rtol=1e-6)
