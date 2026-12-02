"""ConstraintSet and the four constraint functions against tmol 1.0.0.

``data/constraints_tmol1.json`` holds energies and gradients computed by
tmol 1.0.0 on ``data/1ubq.pdb``
(``scripts/protocol_parity/tmol_constraint_reference.py`` regenerates it).
"""

from __future__ import annotations

import json
import os
import pathlib

import jax
import numpy as np
import pytest

import jtmol
from jtmol.pose.constraint_set import ConstraintSet
from jtmol.score.constraint import (
    ConstraintEnergyTerm,
    constrain_all_ca,
    constrain_closest_interchain_ca_pair,
    create_mainchain_coordinate_constraints,
)

REFERENCE = json.loads(
    (pathlib.Path(__file__).parent / "data" / "constraints_tmol1.json").read_text()
)


@pytest.fixture(scope="module")
def pose(pdb_1ubq):
    return jtmol.pose_stack_from_pdb(pdb_1ubq)


@pytest.fixture(scope="module")
def sfxn():
    sfxn = jtmol.ScoreFunction(jtmol.ParameterDatabase.get_default())
    sfxn.set_weight(jtmol.ScoreType.constraint, 1.0)
    return sfxn


def _index(pose, block, name):
    return [0, block, pose.block_type(0, block).atom_to_idx[name]]


def _flat(pose, block, name):
    return int(pose.block_coord_offset[0, block]) + _index(pose, block, name)[2]


@pytest.mark.parametrize("fn_name", sorted(REFERENCE["cases"]))
def test_function_matches_tmol(pose, sfxn, fn_name):
    case = REFERENCE["cases"][fn_name]
    atoms = np.array(
        [[_index(pose, b, n) for b, n in row] for row in case["atoms"]], dtype=np.int32
    )
    constraints = ConstraintSet.create_empty(pose.n_poses).add_constraints(
        getattr(ConstraintEnergyTerm, fn_name), atoms, np.array(case["params"])
    )
    constrained = pose.replace(constraint_set=constraints)
    state = sfxn.setup_for_pose_stack(constrained)

    def total(coords):
        return sfxn(constrained, state=state, coords_override=coords).sum()

    energy, grad = jax.value_and_grad(total)(constrained.coords)
    np.testing.assert_allclose(float(energy), case["energy"], rtol=1e-5, atol=1e-5)
    rows = [_flat(pose, b, n) for b, n in REFERENCE["atoms"]]
    np.testing.assert_allclose(
        np.asarray(grad)[0, rows], np.array(case["grad"]), rtol=1e-5, atol=1e-5
    )
    # nothing but the constrained atoms feels a force
    others = np.delete(np.asarray(grad)[0], rows, axis=0)
    assert not others.any()


def test_no_constraints_scores_zero(pose, sfxn):
    assert float(sfxn(pose)[0]) == 0.0


def test_mainchain_coordinate_constraints(pose, sfxn):
    constrained = create_mainchain_coordinate_constraints(pose)
    cs = constrained.constraint_set
    n_mainchain = sum(
        len(pose.block_type(0, b).properties.polymer.mainchain_atoms)
        for b in range(pose.max_n_blocks)
    )
    assert cs.n_constraints == n_mainchain
    assert cs.constraint_functions == (ConstraintEnergyTerm.harmonic_coordinate,)
    np.testing.assert_array_equal(cs.constraint_params[:, 4], 0.5)
    state = sfxn.setup_for_pose_stack(constrained)

    def total(coords):
        return sfxn(constrained, state=state, coords_override=coords).sum()

    # at the tethered positions the energy and its gradient vanish
    energy, grad = jax.value_and_grad(total)(constrained.coords)
    assert float(energy) == 0.0
    assert not np.asarray(grad).any()
    # each of the n atoms moved by 0.5 A = 1 sd contributes 1
    moved = float(total(constrained.coords + np.array([0.5, 0.0, 0.0], np.float32)))
    np.testing.assert_allclose(moved, n_mainchain, rtol=1e-5)


def test_constrain_all_ca(pose, sfxn):
    constrained = constrain_all_ca(pose)
    assert constrained.constraint_set.n_constraints == 76
    assert float(sfxn(constrained)[0]) == 0.0
    shifted = constrained.coords + np.array([1.0, 0.5, 0.0], np.float32)
    # tmol 1.0.0: 380.00012
    np.testing.assert_allclose(
        float(sfxn(constrained.replace(coords=shifted))[0]), 380.0, rtol=1e-5
    )


def test_constrain_closest_interchain_ca_pair(test_data_dir, sfxn):
    pose = jtmol.pose_stack_from_pdb(os.path.join(test_data_dir, "1CGI.pdb"))
    constrained = constrain_closest_interchain_ca_pair(pose, "E", "I")
    cs = constrained.constraint_set
    # tmol 1.0.0 picks the same pair, TRP 214 and THR 261, at 3.98477 A. Its
    # distance comes from torch.cdist, which is accurate to about 1e-4 A here.
    assert cs.constraint_atoms[0, :2].tolist() == [[0, 214, 1], [0, 261, 1]]
    assert cs.constraint_functions == (ConstraintEnergyTerm.harmonic,)
    np.testing.assert_allclose(cs.constraint_params[0], [3.98477, 0.5], atol=1e-4)
    assert float(sfxn(constrained)[0]) == 0.0
    with pytest.raises(ValueError):
        constrain_closest_interchain_ca_pair(pose, "E", "Z")


def test_add_constraints_bookkeeping():
    fn = ConstraintEnergyTerm.harmonic
    cs = ConstraintSet.create_empty(3)
    # no pose column: replicated to every pose
    cs = cs.add_constraints(fn, np.array([[[1, 0], [4, 2]]]), np.array([[3.0, 1.0]]))
    assert cs.n_constraints == 3
    np.testing.assert_array_equal(cs.constraint_atoms[:, 0, 0], [0, 1, 2])
    np.testing.assert_array_equal(
        cs.constraint_atoms[1], [[1, 1, 0], [1, 4, 2], [-1] * 3, [1, 4, 2]]
    )
    np.testing.assert_array_equal(cs.constraint_unique_blocks, [[0, 1, 4], [1, 1, 4], [2, 1, 4]])
    np.testing.assert_array_equal(cs.constraint_num_unique_blocks, [2, 2, 2])
    # a second function with wider parameters pads the first
    cs = cs.add_constraints(
        ConstraintEnergyTerm.harmonic_coordinate,
        np.array([[[2, 5, 1]]]),
        np.arange(5.0)[None],
    )
    assert cs.constraint_params.shape == (4, 5)
    assert cs.constraint_function_inds.tolist() == [0, 0, 0, 1]
    assert cs.constraint_num_unique_blocks[-1] == 1

    one = cs.split(2)
    assert one.n_poses == 1 and one.n_constraints == 2
    assert set(one.constraint_atoms[:, 0, 0].tolist()) == {0}
    both = ConstraintSet.concatenate([cs.split(0), None, cs.split(2)])
    assert both.n_poses == 3
    assert both.constraint_atoms[:, 0, 0].tolist() == [0, 2, 2]

    with pytest.raises(ValueError):
        cs.add_constraints(fn, np.array([[[0, 1, 0], [1, 4, 2]]]), np.array([[3.0, 1.0]]))
