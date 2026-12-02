"""Record the pack and minimize calls tmol 1.0.0's fast_relax makes.

Run with a Python that has tmol 1.0.0, from the repository root::

    python scripts/protocol_parity/tmol_fast_relax_calls.py \
        jtmol/tests/data/1ubq.pdb jtmol/tests/data/fast_relax_calls_tmol1.json

The packer and the minimizer are replaced by recorders that return the pose
unchanged, so the output is the protocol's call sequence alone: per call the
operation, the fa_ljrep and constraint weights in force, and the minimizer's
rtol argument.

tmol 1.0.0's ``ScoreFunction.get_weight`` returns a view of the weight
tensor, so the constraint weight ``fast_relax`` reads at the start follows
every later ``set_weight``: the ramp fractions compound, repeats after the
first run unconstrained and the weight is not restored. ``calls`` is recorded
with ``get_weight`` returning a number, which is the documented behaviour;
``calls_weight_view`` is tmol 1.0.0 unmodified. The two agree when the
constraint weight is zero or is not ramped.
"""

import json
import sys

import torch
import tmol
import tmol.relax._fast_relax as fast_relax_module
from tmol.score._score_types import ScoreType
from tmol.score.constraint._utility import create_mainchain_coordinate_constraints

dev = torch.device("cpu")
pose = tmol.pose_stack_from_file(sys.argv[1], dev)
calls = []


def weights(sfxn):
    return [
        round(float(sfxn.get_weight(ScoreType.fa_ljrep)), 6),
        round(float(sfxn.get_weight(ScoreType.constraint)), 6),
    ]


def pack(pose_stack, sfxn, task, verbose=False):
    calls.append(["pack", *weights(sfxn), None])
    return pose_stack


def minimize(pose_stack, sfxn, *, verbose=False, rtol=None):
    calls.append(["min", *weights(sfxn), rtol])
    return pose_stack


fast_relax_module.pack_rotamers = pack

cases = {
    "default": dict(constraint=0.0, kwargs={}),
    "constrained": dict(constraint=1.0, kwargs={}),
    "constrained_no_ramp_numeric": dict(
        constraint=2.0,
        kwargs=dict(schedule=[0.1, 0.4, 0.7, 1.0, 1.0], ramp_constraints=False, num_repeats=1),
    ),
    "constrained_ramp_numeric": dict(
        constraint=2.0, kwargs=dict(schedule=[0.1, 0.4, 0.7, 1.0, 1.0], num_repeats=3)
    ),
}


def record(case, weight_view):
    sfxn = tmol.beta2016_score_function(dev)
    sfxn.set_weight(ScoreType.constraint, case["constraint"])
    start = pose if not case["constraint"] else create_mainchain_coordinate_constraints(pose)
    before = weights(sfxn)
    calls.clear()
    if not weight_view:
        get_weight = sfxn.get_weight
        sfxn.get_weight = lambda st: float(get_weight(st))
    try:
        tmol.fast_relax(start, sfxn, minimizer=minimize, **case["kwargs"])
    finally:
        # the score function object is shared between calls
        sfxn.__dict__.pop("get_weight", None)
    return before, list(calls), weights(sfxn)


out = {}
for name, case in cases.items():
    before, held, after = record(case, weight_view=False)
    _, view, after_view = record(case, weight_view=True)
    out[name] = {
        "constraint": case["constraint"],
        "kwargs": case["kwargs"],
        "fa_ljrep_start": before[0],
        "calls": held,
        "weights_after": after,
        "calls_weight_view": view,
        "weights_after_weight_view": after_view,
    }
    print(name, len(held), "calls; weights after", after, "; same with the view:", held == view)

with open(sys.argv[2], "w") as f:
    json.dump(out, f, indent=1)
