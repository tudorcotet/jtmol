"""Minimize a structure with tmol 1.0.0 and save the result.

Run with a Python that has tmol 1.0.0::

    python scripts/protocol_parity/tmol_minimize.py cart|kin in.pdb out_prefix

Writes ``out_prefix.npy`` (final coordinates), ``out_prefix.start.npy`` and
``out_prefix.json`` (energies under tmol's score function, iteration and
evaluation counts). ``jtmol_minimize.py`` runs the same minimization in jtmol
and compares.
"""

import json
import sys

import numpy
import torch
import tmol
from tmol.kinematics._fold_forest import FoldForest
from tmol.kinematics._move_map import MoveMap
from tmol.optimization._minimizers import CartesianMinimizer, KinematicMinimizer

mode, pdb, out = sys.argv[1:4]
dev = torch.device("cpu")
pose = tmol.pose_stack_from_file(pdb, dev)
sfxn = tmol.beta2016_score_function(dev)


def score(p):
    return float(sfxn.render_whole_pose_scoring_module(p)(p.coords).sum())


if mode == "cart":
    minimizer = CartesianMinimizer()
    result = minimizer(pose, sfxn)
else:
    mm = MoveMap.from_pose_stack(pose)
    mm.move_all_mc = mm.move_all_sc = mm.move_all_jumps = True
    minimizer = KinematicMinimizer()
    result = minimizer(pose, sfxn, FoldForest.reasonable_fold_forest(pose), mm)

optimizer = minimizer.optimizer
state = next(iter(optimizer.state.values()))
record = {
    "start_energy": score(pose),
    "final_energy": score(result),
    "n_iter": state["n_iter"],
    # tmol's counter leaves out the evaluations that revisit an accepted step
    "func_evals": state["func_evals"],
    "converged": state["converged"].tolist(),
    "stalled": state["stalled"].tolist(),
    "n_dofs": int(optimizer._params[0].numel()),
}
print(record)
numpy.save(out + ".start.npy", pose.coords[0].detach().numpy())
numpy.save(out + ".npy", result.coords[0].detach().numpy())
with open(out + ".json", "w") as f:
    json.dump(record, f)
