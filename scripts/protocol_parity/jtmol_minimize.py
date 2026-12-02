"""Minimize a structure with jtmol and compare with tmol 1.0.0's result.

Run from the repository root, after ``tmol_minimize.py`` wrote ``tmol_prefix``::

    python scripts/protocol_parity/jtmol_minimize.py cart|kin in.pdb tmol_prefix out_prefix

Prints both libraries' start and final energies (each under its own score
function), iteration and evaluation counts, and the RMSD over all atoms
between the two minimized structures. Writes ``out_prefix.npy``.
"""

import json
import sys
import time

import numpy as np

import jtmol
from jtmol.kinematics import FoldForest, MoveMap
from jtmol.optimization import CartesianMinimizer, KinematicMinimizer

mode, pdb, tmol_prefix, out = sys.argv[1:5]
pose = jtmol.pose_stack_from_pdb(pdb)
sfxn = jtmol.beta2016_score_function()

start_time = time.perf_counter()
if mode == "cart":
    minimizer = CartesianMinimizer()
    result = minimizer(pose, sfxn, optimizer_kwargs={"verbose": True})
else:
    mm = MoveMap.from_pose_stack(pose)
    mm.move_all_mc = mm.move_all_sc = mm.move_all_jumps = True
    minimizer = KinematicMinimizer()
    result = minimizer(
        pose, sfxn, FoldForest.reasonable_fold_forest(pose), mm,
        optimizer_kwargs={"verbose": True},
    )  # fmt: skip
elapsed = time.perf_counter() - start_time

optimizer = minimizer.optimizer
record = {
    "start_energy": float(sfxn(pose)[0]),
    "final_energy": float(sfxn(result)[0]),
    "n_iter": optimizer.n_iter,
    "func_evals": optimizer.func_evals,
    "converged": optimizer.converged.tolist(),
    "stalled": optimizer.stalled.tolist(),
    "n_dofs": int(minimizer.network.segment_ids.size),
    "seconds": round(elapsed, 1),
}
real = np.asarray(pose.real_atoms)[0]
start = np.asarray(pose.coords)[0][real]
final = np.asarray(result.coords)[0][real]
np.save(out + ".npy", np.asarray(result.coords)[0])


def rmsd(a, b):
    return float(np.sqrt(((a - b) ** 2).sum(-1).mean()))


with open(tmol_prefix + ".json") as f:
    tmol_record = json.load(f)
tmol_start = np.load(tmol_prefix + ".start.npy")[real]
tmol_final = np.load(tmol_prefix + ".npy")[real]
print("jtmol", record)
print("tmol ", tmol_record)
print("max |start difference|", float(np.abs(start - tmol_start).max()))
print("rmsd start to jtmol result", rmsd(start, final))
print("rmsd start to tmol result ", rmsd(tmol_start, tmol_final))
print("rmsd jtmol result to tmol result", rmsd(final, tmol_final))
