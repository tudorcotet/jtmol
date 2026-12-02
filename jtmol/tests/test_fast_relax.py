"""FastRelax schedule and call sequence against tmol 1.0.0.

``data/fast_relax_calls_tmol1.json`` lists the pack and minimize calls tmol
1.0.0's ``fast_relax`` makes, with the fa_ljrep and constraint weights in
force and the minimizer's rtol, recorded with a stub packer and minimizer
(``scripts/protocol_parity/tmol_fast_relax_calls.py`` regenerates it).

``calls`` was recorded with the starting constraint weight held as a number.
tmol 1.0.0 reads it as a view of its weight tensor, which makes the ramp
compound and leaves later repeats unconstrained; that sequence is stored as
``calls_weight_view`` and jtmol does not reproduce it.
"""

from __future__ import annotations

import importlib
import json
import pathlib
import types

import jax.numpy as jnp
import numpy as np
import pytest

from jtmol.database import ParameterDatabase
from jtmol.relax import (
    DEFAULT_RELAX_SCHEDULE,
    KINEMATIC_RELAX_LBFGS_OPTIONS,
    CartesianRelaxMinimizer,
    KinematicRelaxMinimizer,
    fast_relax,
)
from jtmol.score.score_types import ScoreType

# jtmol.relax.fast_relax, the attribute, is the function
fast_relax_module = importlib.import_module("jtmol.relax.fast_relax")

REFERENCE = json.loads(
    (pathlib.Path(__file__).parent / "data" / "fast_relax_calls_tmol1.json").read_text()
)


class _Sfxn:
    """Weights, a constant score and a parameter database: all fast_relax
    needs from a score function."""

    param_db = ParameterDatabase.get_default()

    def __init__(self, fa_ljrep, constraint):
        self.weights = {ScoreType.fa_ljrep: fa_ljrep, ScoreType.constraint: constraint}

    def get_weight(self, st):
        return self.weights.get(st, 0.0)

    def set_weight(self, st, weight):
        self.weights[st] = weight

    def __call__(self, pose_stack):
        return jnp.zeros(pose_stack.n_poses)


def _weights(sfxn):
    return [
        round(sfxn.get_weight(ScoreType.fa_ljrep), 6),
        round(sfxn.get_weight(ScoreType.constraint), 6),
    ]


def test_default_schedule_is_monomer_relax_2019():
    # values from tmol 1.0.0 tmol/relax/_fast_relax.py
    rows = [
        (0.040, 0.051, 1.0, 0.01),
        (0.265, 0.280, 0.5, 0.01),
        (0.559, 0.581, 0.0, 0.01),
        (1.000, 1.000, 0.0, 5e-4),
    ]
    keys = ("fa_rep_pack_frac", "fa_rep_min_frac", "cst_frac", "min_rtol")
    assert DEFAULT_RELAX_SCHEDULE == [dict(zip(keys, row)) for row in rows]
    assert KINEMATIC_RELAX_LBFGS_OPTIONS == {
        "rtol": 0.01, "atol": None, "patience": 1, "gradtol": 180.0 / np.pi,
    }  # fmt: skip


@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_call_sequence_matches_tmol(name, monkeypatch):
    ref = REFERENCE[name]
    sfxn = _Sfxn(ref["fa_ljrep_start"], ref["constraint"])
    calls = []

    def pack(pose_stack, sfxn, packer_palette, task_operations, verbose):
        calls.append(["pack", *_weights(sfxn), None])
        return pose_stack

    def minimize(pose_stack, sfxn, *, verbose=False, rtol=None):
        calls.append(["min", *_weights(sfxn), rtol])
        return pose_stack

    monkeypatch.setattr(fast_relax_module, "_pack", pack)
    pose = types.SimpleNamespace(n_poses=1)
    assert fast_relax(pose, sfxn, minimizer=minimize, **ref["kwargs"]) is pose
    assert calls == ref["calls"]
    assert _weights(sfxn) == ref["weights_after"]


def test_unconstrained_relax_adds_no_constraint_weight(monkeypatch):
    sfxn = _Sfxn(0.55, 0.0)
    del sfxn.weights[ScoreType.constraint]
    monkeypatch.setattr(fast_relax_module, "_pack", lambda p, *a: p)
    pose = types.SimpleNamespace(n_poses=1)
    fast_relax(pose, sfxn, minimizer=lambda p, s, *, verbose=False, rtol=None: p)
    assert sfxn.weights == {ScoreType.fa_ljrep: 0.55}


def test_best_pose_is_kept_per_pose(monkeypatch):
    # two poses scored by their first coordinate; the minimizer improves
    # pose 0 and worsens pose 1 on every stage
    class Pose:
        n_poses = 2

        def __init__(self, coords):
            self.coords = jnp.asarray(coords, dtype=jnp.float32)
            self.block_coord_offset = self.block_coord_offset64 = jnp.zeros((2, 1), jnp.int32)
            self.block_type_ind = jnp.zeros((2, 1), jnp.int32)

        def replace(self, **updates):
            return Pose(updates["coords"])

    sfxn = _Sfxn(0.55, 0.0)
    sfxn.__class__ = type("S", (_Sfxn,), {"__call__": lambda self, p: p.coords[:, 0, 0]})
    monkeypatch.setattr(fast_relax_module, "_pack", lambda p, *a: p)

    def minimize(pose_stack, sfxn, *, verbose=False, rtol=None):
        return Pose(pose_stack.coords + jnp.array([-1.0, 1.0])[:, None, None])

    out = fast_relax(Pose(np.zeros((2, 3, 3))), sfxn, minimizer=minimize, num_repeats=1)
    np.testing.assert_array_equal(np.asarray(out.coords)[:, 0, 0], [-4.0, 0.0])


def test_minimizer_types_are_checked():
    from jtmol.kinematics import CartesianMoveMap, MoveMap

    with pytest.raises(TypeError):
        CartesianRelaxMinimizer(MoveMap(1, 1, 1, 1))
    with pytest.raises(TypeError):
        KinematicRelaxMinimizer(CartesianMoveMap())
