"""Pose queries, block selection and replication against tmol 1.0.0.

``data/tmol1/3plc.util.json`` holds what tmol 1.0.0 returns for the pose it
builds from ``3plc.tmol1.cif``; ``scripts/io_parity_util.py dump`` writes it.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import numpy as np
import pytest

import jtmol
from jtmol.pose import get_named_torsions, repeat_pose_stack, select_blocks

DATA = Path(__file__).resolve().parent / "data" / "tmol1"


@pytest.fixture(scope="module")
def pose():
    return jtmol.pose_stack_from_file(DATA / "3plc.tmol1.cif", no_optH=True)


@pytest.fixture(scope="module")
def ref():
    return json.loads((DATA / "3plc.util.json").read_text())


def test_sequence_and_masks(pose, ref):
    assert jtmol.get_sequence(pose) == ref["sequence"]
    assert np.asarray(jtmol.get_ligand_mask(pose)).tolist() == ref["ligand_mask"]
    n_blocks = len(ref["sequence"])
    assert [jtmol.get_torsion_names(pose, 0, b) for b in range(n_blocks)] == ref["torsion_names"]


def test_named_torsions(pose, ref):
    mine = get_named_torsions(pose)[0]
    for block, expected in enumerate(ref["named_torsions"]):
        assert set(mine[block]) == set(expected)
        for name, value in expected.items():
            if value != value:
                assert np.isnan(mine[block][name])
            else:
                # compare on the circle: a torsion near 180 may flip sign
                gap = (mine[block][name] - value + 180.0) % 360.0 - 180.0
                assert abs(gap) < 1e-3, (block, name)
    assert get_named_torsions(pose, 0, 10, "phi") == pytest.approx(ref["phi_10"], abs=1e-3)
    radians = get_named_torsions(pose, 0, 10, None, degrees=False)
    assert radians == pytest.approx(ref["chi_rad_10"], abs=1e-5)


def test_label_lookups(pose, ref):
    assert jtmol.block_for_residue_label(pose, 0, "A", "12") == ref["block_for_residue_label"]
    blocks = jtmol.blocks_for_residue_labels(pose, 0, "A", np.array([[1, 5], [999, 12]]))
    assert np.asarray(blocks).tolist() == ref["blocks_for_residue_labels"]
    atom = jtmol.atom_for_residue_label(pose, 0, "A", "12", "CA")
    assert np.asarray(atom).tolist() == ref["atom_for_residue_label"]
    atoms = jtmol.constraint_atoms_for_labels(pose, [(0, "A", "12", "CA"), (0, "A", "14", "N")])
    assert np.asarray(atoms).tolist() == ref["constraint_atoms"]
    with pytest.raises(ValueError):
        jtmol.block_for_residue_label(pose, 0, "A", "30")  # in the unresolved gap
    with pytest.raises(ValueError):
        jtmol.atom_for_residue_label(pose, 0, "A", "12", "XX")


def test_select_blocks(pose, ref):
    expected = ref["select"]
    sub = select_blocks(pose, [3, 5, 6, len(ref["sequence"]) - 1, 20])
    names = [sub.block_type(0, b).name for b in range(5)]
    assert names == expected["block_types"]
    for field in ("block_coord_offset", "chain_id"):
        assert np.asarray(getattr(sub, field)).tolist() == expected[field]
    n_conn = np.asarray(expected["connections"]).shape[2]
    assert (
        np.asarray(sub.inter_residue_connections)[:, :, :n_conn].tolist() == expected["connections"]
    )
    np.testing.assert_allclose(sub.coords, expected["coords"], atol=1e-4)
    assert sub.pdb_info.residue_labels.tolist() == expected["residue_labels"]
    np.testing.assert_allclose(sub.pdb_info.atom_b_factor, expected["b_factor"], atol=1e-3)


def test_repeat_and_stack(pose, ref):
    rep = repeat_pose_stack(pose, 3)
    assert list(rep.coords.shape) == ref["repeat"]["coords_shape"]
    assert list(rep.pdb_info.residue_labels.shape) == ref["repeat"]["labels_shape"]
    assert np.all(np.asarray(rep.coords) == np.asarray(pose.coords))
    one = rep[1]
    assert one.n_poses == 1 and one.pdb_info.chain_labels.shape[0] == 1

    short = jtmol.extended_pose_stack_from_sequences("AG")
    both = jtmol.PoseStackBuilder.from_poses([pose, short])
    assert jtmol.get_sequence(both, 1) == "AG"
    assert both.pdb_info.chain_labels[0, 0] == "A" and both.pdb_info.chain_labels[1, 5] == ""
    assert np.asarray(both.chain_id)[1, 2] == -1


def test_expand_coords_and_split(pose):
    short = jtmol.extended_pose_stack_from_sequences("AG")
    both = jtmol.PoseStackBuilder.from_poses([pose, short])
    n_atoms = np.asarray(both.n_ats_per_block)
    assert n_atoms[1].tolist()[:3] == [len(short.block_type(0, b).atoms) for b in (0, 1)] + [0]
    assert np.asarray(both.real_atoms).sum(axis=1).tolist() == n_atoms.sum(axis=1).tolist()
    expanded, real = both.expand_coords()
    assert expanded.shape == (2, both.max_n_blocks, both.max_n_block_atoms, 3)
    assert np.asarray(real).sum(axis=-1).tolist() == n_atoms.tolist()
    # block 1 of the short pose starts where block 0 ends
    np.testing.assert_array_equal(expanded[1, 1, 0], short.coords[0, n_atoms[1, 0]])
    assert not np.asarray(expanded)[~np.asarray(real)].any()
    one = both.split(1)
    assert one.n_poses == 1 and jtmol.get_sequence(one) == "AG"


def test_pose_is_a_jit_argument(pose):
    total = jax.jit(lambda p: p.coords.sum())
    assert np.isfinite(total(pose)) and np.isfinite(total(repeat_pose_stack(pose, 2)))
