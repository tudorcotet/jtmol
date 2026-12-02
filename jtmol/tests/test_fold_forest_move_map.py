"""Fold forests, kinematic forests and minimizer maps against tmol 1.0.0.

``data/kinematics_tmol1.json`` was written by tmol 1.0.0 for ``data/1ubq.pdb``
and the cases in ``kinematics_cases.py``
(``scripts/protocol_parity/tmol_kinematics_reference.py`` regenerates it).
Everything in it is keyed by atom index, because jtmol numbers the kinematic
nodes in a different order.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

import jtmol
from jtmol.kinematics import (
    FoldForest,
    MinimizerMap,
    MoveMap,
    construct_kin_module_data,
    forward_kin,
    inverse_kin,
)
from jtmol.kinematics.fold_forest import _build_pose_fold_forest
from jtmol.tests import kinematics_cases

REFERENCE = json.loads(
    (pathlib.Path(__file__).parent / "data" / "kinematics_tmol1.json").read_text()
)


@pytest.fixture(scope="module")
def pose(pdb_1ubq):
    pose = jtmol.pose_stack_from_pdb(pdb_1ubq)
    assert pose.coords.shape[1] == REFERENCE["n_atoms"]
    return pose


def _fold_forest(pose, name):
    edges = kinematics_cases.FOLD_FORESTS[name]
    if edges is None:
        return FoldForest.reasonable_fold_forest(pose)
    return FoldForest.from_edges(np.array(edges)[None])


def _pairs(mask, node_id):
    return sorted([int(node_id[n]), int(d)] for n, d in np.argwhere(mask))


@pytest.mark.parametrize("name", sorted(kinematics_cases.FOLD_FORESTS))
def test_kinforest_and_minimizer_map_match_tmol(pose, name):
    ref = REFERENCE["forests"][name]
    ff = _fold_forest(pose, name)
    np.testing.assert_array_equal(np.asarray(ff.edges)[0], ref["edges"])

    kmd = construct_kin_module_data(ff, pose)
    forest = kmd.forest
    node_id = np.asarray(forest.id)
    parent = np.asarray(forest.parent)
    assert (parent[1:] < np.arange(1, len(parent))).all()  # parents come first
    order = np.argsort(node_id)[1:]
    for field in ("parent", "frame_x", "frame_y", "frame_z"):
        got = node_id[np.asarray(getattr(forest, field))[order]]
        np.testing.assert_array_equal(got, ref[field], err_msg=field)
    np.testing.assert_array_equal(np.asarray(forest.doftype)[order], ref["doftype"])
    assert _pairs(kmd.keep_atom_fixed, node_id) == sorted(ref["keep_fixed"])

    for mm_name, configure in kinematics_cases.MOVE_MAPS.items():
        mm = MoveMap.from_pose_stack(pose)
        configure(mm)
        mask = MinimizerMap(pose, kmd, mm).dof_mask
        assert _pairs(mask, node_id) == sorted(ref["masks"][mm_name]), mm_name

    # coordinates -> degrees of freedom -> coordinates
    kin_coords = np.asarray(pose.coords).reshape(-1, 3)[np.maximum(node_id, 0)]
    kin_coords[0] = 0.0
    rebuilt = forward_kin(forest, inverse_kin(forest, kin_coords).raw)
    np.testing.assert_allclose(np.asarray(rebuilt)[1:], kin_coords[1:], atol=1e-3)


def test_atom_phi_c_setting_is_honoured(pose):
    # tmol 1.0.0 documents phi_c as settable per atom but its kernel only
    # reads the first three bond degrees of freedom; jtmol reads all four.
    kmd = construct_kin_module_data(FoldForest.reasonable_fold_forest(pose), pose)
    cb = pose.block_type(0, 5).atom_to_idx["CB"]
    node = int(
        np.nonzero(np.asarray(kmd.forest.id) == int(pose.block_coord_offset[0, 5]) + cb)[0][0]
    )
    mm = MoveMap.from_pose_stack(pose)
    mm.move_all_sc = True
    assert MinimizerMap(pose, kmd, mm).dof_mask[node, 3]
    mm.set_move_atom_dof_for_blocks(0, 5, cb, 3, False)
    assert not MinimizerMap(pose, kmd, mm).dof_mask[node, 3]


@pytest.mark.parametrize("name", sorted(kinematics_cases.CONNECTIVITY))
def test_fold_forest_edges_match_tmol(name):
    bti, irc, up, down, kinematic, n_conn, chains = kinematics_cases.connectivity_arrays(
        kinematics_cases.CONNECTIVITY[name]
    )
    edges = _build_pose_fold_forest(
        np.array(bti), np.array(irc), np.array(up), np.array(down),
        np.array(kinematic, dtype=bool), np.array(n_conn), np.array(chains, dtype=object),
    )  # fmt: skip
    assert edges == REFERENCE["edges"][name]


def test_move_map_selections():
    mm = MoveMap(2, 5, 4, 7)
    mm.set_move_all_mc_tors_for_blocks(1)
    assert mm.move_mcs[1].all() and not mm.move_mcs[0].any()
    assert mm.move_mcs_mask[1].all()
    selection = np.zeros((2, 5, 4), dtype=bool)
    selection[0, 2, 1] = True
    mm.set_move_sc_tor_for_blocks(selection, value=False)
    assert mm.move_sc_mask[0, 2, 1] and not mm.move_sc[0, 2, 1]
    assert mm.move_sc_mask.sum() == 1
    mm.set_move_named_torsion_for_blocks(np.array([0, 1]), np.array([3, 4]), np.array([0, 2]))
    assert mm.move_named_torsion[0, 3, 0] and mm.move_named_torsion[1, 4, 2]
    with pytest.raises(ValueError):
        mm.set_move_mc_tor_for_blocks(0, 1)
