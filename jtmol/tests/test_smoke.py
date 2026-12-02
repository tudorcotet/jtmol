"""The shortest path through the package on ubiquitin: load, score,
differentiate, minimize."""

from __future__ import annotations

import jax
import jax.numpy as jnp

import jtmol


def test_import_jtmol():
    assert isinstance(jtmol.__version__, str)


def test_pose_stack_from_pdb_1ubq(pose_stack_1ubq):
    assert pose_stack_1ubq.n_poses == 1
    assert int(jnp.ravel(pose_stack_1ubq.n_res_per_pose)[0]) == 76


def test_build_beta2016_score_function(default_score_function):
    weights = default_score_function.weights
    assert isinstance(weights, dict)
    assert len(weights) > 0


def test_energy_is_one_value_per_pose(pose_stack_1ubq, default_score_function):
    energy = default_score_function(pose_stack_1ubq)
    assert energy.shape == (pose_stack_1ubq.n_poses,)
    assert bool(jnp.isfinite(energy).all())


def test_gradient_matches_coords_shape(pose_stack_1ubq, default_score_function):
    def energy_of(coords):
        return default_score_function(pose_stack_1ubq, coords_override=coords).sum()

    grads = jax.grad(energy_of)(pose_stack_1ubq.coords)
    assert grads.shape == pose_stack_1ubq.coords.shape
    assert bool(jnp.isfinite(grads).all())


def test_cart_min_does_not_raise_the_energy(pose_stack_1ubq, default_score_function):
    before = float(default_score_function(pose_stack_1ubq).sum())
    minimized = jtmol.run_cart_min(
        pose_stack_1ubq, default_score_function, optimizer_kwargs={"max_iter": 5}
    )
    after = float(default_score_function(minimized).sum())
    # The line search can accept a step that leaves the energy where it was.
    assert after <= before + 1e-3 * max(abs(before), 1.0)
