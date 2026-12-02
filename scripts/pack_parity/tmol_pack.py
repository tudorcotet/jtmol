"""Repack a structure with tmol 1.0.0 over seeds and score packed structures.

Run with the tmol interpreter:
    python tmol_pack.py <pdb> <outdir> <n_seeds> [other.pdb ...]

Every packed pose is written to ``<outdir>/tmol_seed<n>.pdb`` and scored
after reading it back, so that poses packed elsewhere and passed as further
PDB files are scored on the same footing (coordinates rounded to 1e-3 A,
histidine tautomers taken from the hydrogens present).
"""

import pathlib
import sys

import numpy as np
import torch
import tmol
from tmol.pack._pack_rotamers import pack_rotamers
from tmol.pack._packer_task import PackerPalette, PackerTask
from tmol.pack.rotamer._fixed_aa_chi_sampler import FixedAAChiSampler
from tmol.pack.rotamer._include_current_sampler import IncludeCurrentSampler
from tmol.pack.rotamer.dunbrack._dunbrack_chi_sampler import (
    create_dunbrack_sampler_from_database,
)

pdb, out, n_seeds = sys.argv[1], pathlib.Path(sys.argv[2]), int(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
dev = torch.device("cpu")
# The multi-trajectory annealer is used from 8 threads up.
torch.set_num_threads(8)
sfxn = tmol.beta2016_score_function(dev)


def total(path):
    pose = tmol.pose_stack_from_file(str(path), dev)
    return float(sfxn.render_whole_pose_scoring_module(pose)(pose.coords.detach()).sum())


pose = tmol.pose_stack_from_file(pdb, dev)
mine = []
for seed in range(n_seeds):
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(create_dunbrack_sampler_from_database(sfxn._param_db, dev))
    task.add_conformer_sampler(FixedAAChiSampler())
    task.add_conformer_sampler(IncludeCurrentSampler())
    packed = pack_rotamers(pose, sfxn, task, seed=seed)
    tmol.file_from_pose_stack(packed, str(out / f"tmol_seed{seed}.pdb"))
    mine.append(total(out / f"tmol_seed{seed}.pdb"))
other = [total(p) for p in sys.argv[4:]]
print("input", total(pdb))
for name, x in (("tmol", np.array(mine)), ("other", np.array(other))):
    if len(x):
        print(f"{name:5s} n={len(x)} min {x.min():.3f} mean {x.mean():.3f} max {x.max():.3f}")
        print("     ", np.round(x, 3).tolist())
