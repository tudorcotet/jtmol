"""Record tmol 1.0.0 constraint energies and gradients on 1UBQ.

Run with a Python that has tmol 1.0.0, from the repository root::

    python scripts/protocol_parity/tmol_constraint_reference.py \
        jtmol/tests/data/1ubq.pdb jtmol/tests/data/constraints_tmol1.json

Atoms are named ``[block, atom name]`` so the reader does not depend on the
atom order inside a block type. Only heavy atoms present in the PDB file are
used, so both libraries see the same coordinates.
"""

import json
import pathlib
import sys

import attrs
import torch
import tmol
from tmol.pose._constraint_set import ConstraintSet
from tmol.score._score_function import ScoreFunction
from tmol.score._score_types import ScoreType
from tmol.score.constraint._constraint_energy_term import ConstraintEnergyTerm

dev = torch.device("cpu")
pose = tmol.pose_stack_from_file(sys.argv[1], dev)


def index(block, name):
    return [0, block, pose.block_type(0, block).atom_to_idx[name]]


def xyz(block, name):
    offset = int(pose.block_coord_offset[0, block])
    return pose.coords[0, offset + index(block, name)[2]]


def dist(a, b):
    return float(torch.linalg.norm(xyz(*a) - xyz(*b)))


pairs = [[[3, "CA"], [10, "CA"]], [[20, "CA"], [25, "CB"]], [[1, "N"], [40, "O"]]]
d = [dist(*p) for p in pairs]
points = [[5, "CA"], [12, "N"], [60, "C"]]
shifts = [[0.3, -0.2, 0.5], [-1.0, 0.4, 0.2], [0.0, 0.0, 0.0]]
quads = [
    [[9, "C"], [10, "N"], [10, "CA"], [10, "C"]],
    [[30, "N"], [30, "CA"], [30, "C"], [31, "N"]],
    [[15, "N"], [15, "CA"], [15, "CB"], [15, "CG"]],
]
cases = {
    "harmonic": {
        "atoms": pairs,
        "params": [[5.0, 0.7], [8.0, 1.5], [d[2] + 0.5, 0.25]],
    },
    "harmonic_coordinate": {
        "atoms": [[p] for p in points],
        "params": [
            [dist0, *(xyz(*p) + torch.tensor(s)).tolist(), sd]
            for p, s, dist0, sd in zip(points, shifts, [0.0, 0.2, 0.0], [0.5, 0.8, 0.5])
        ],
    },
    # one constraint per regime: below, inside, harmonic above, linear above
    "bounded": {
        "atoms": [pairs[0], pairs[1], pairs[2], pairs[0]],
        "params": [
            [d[0] + 1.0, d[0] + 2.0, 0.8, 0.5],
            [d[1] - 1.0, d[1] + 1.0, 1.0, 0.5],
            [d[2] - 3.0, d[2] - 0.2, 1.0, 0.5],
            [d[0] - 5.0, d[0] - 2.0, 1.0, 0.5],
        ],
    },
    "circularharmonic": {
        "atoms": quads,
        "params": [[1.0, 0.3, 0.1], [-3.0, 0.5, 0.0], [3.1, 0.4, 0.25]],
    },
}

sfxn = ScoreFunction(tmol.ParameterDatabase.get_default(), dev)
sfxn.set_weight(ScoreType.constraint, 1.0)
names = sorted({(b, n) for c in cases.values() for row in c["atoms"] for b, n in row})

out = {"atoms": [list(n) for n in names], "cases": {}}
for fn_name, case in cases.items():
    atoms = torch.tensor([[index(*a) for a in row] for row in case["atoms"]], dtype=torch.int32)
    params = torch.tensor(case["params"], dtype=torch.float32)
    constraints = ConstraintSet.create_empty(dev, pose.n_poses).add_constraints(
        getattr(ConstraintEnergyTerm, fn_name), atoms, params
    )
    constrained = attrs.evolve(pose, constraint_set=constraints)
    scorer = sfxn.render_whole_pose_scoring_module(constrained)
    coords = constrained.coords.detach().clone().requires_grad_(True)
    energy = scorer(coords).sum()
    energy.backward()
    offset = pose.block_coord_offset[0]
    grad = [coords.grad[0, int(offset[b]) + index(b, n)[2]].tolist() for b, n in names]
    out["cases"][fn_name] = dict(case, energy=float(energy), grad=grad)
    print(fn_name, float(energy))

pathlib.Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
