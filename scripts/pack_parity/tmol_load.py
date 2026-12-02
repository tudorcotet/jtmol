"""Energies of tmol 1.0.0's default loads of a structure over packer seeds.

Run with the tmol interpreter:
    python tmol_load.py <structure> <outdir> <n_seeds> [other.pdb ...]

A default load places hydrogens and rebuilds incomplete side chains with the
packer, which is stochastic. Every loaded pose is written to
``<outdir>/<tag>_tmol_seed<n>.pdb`` and scored after reading it back with
``no_optH=True``, so that structures completed elsewhere and passed as
further PDB files are scored on the same footing. Also prints, per further
file, the atoms it has that tmol's load lacks and the reverse.
"""

import pathlib
import sys

import numpy as np
import torch
import tmol

src, out, n_seeds = sys.argv[1], pathlib.Path(sys.argv[2]), int(sys.argv[3])
tag = pathlib.Path(src).name.split(".")[0]
out.mkdir(parents=True, exist_ok=True)
dev = torch.device("cpu")
torch.set_num_threads(8)
sfxn = tmol.beta2016_score_function(dev)


def load(path):
    return tmol.pose_stack_from_file(str(path), dev, no_optH=True)


def total(pose):
    return float(sfxn.render_whole_pose_scoring_module(pose)(pose.coords.detach()).sum())


def atoms(pose):
    pbt = pose.packed_block_types
    return {
        (b, pbt.active_block_types[t].name3, a.name)
        for b, t in enumerate(pose.block_type_ind64[0].tolist())
        if t >= 0
        for a in pbt.active_block_types[t].atoms
        # tautomers differ in one hydrogen
        if not a.name.lstrip("0123456789").startswith("H")
    }


mine = []
for seed in range(n_seeds):
    pose = tmol.pose_stack_from_file(src, dev, packer_seed=seed)
    path = out / f"{tag}_tmol_seed{seed}.pdb"
    tmol.file_from_pose_stack(pose, str(path))
    mine.append(total(load(path)))
reference = atoms(load(out / f"{tag}_tmol_seed0.pdb"))
print(f"tmol  n={n_seeds} min {min(mine):.3f} mean {np.mean(mine):.3f} max {max(mine):.3f}")
print("     ", np.round(mine, 3).tolist())
for path in sys.argv[4:]:
    pose = load(path)
    extra, lacking = atoms(pose) - reference, reference - atoms(pose)
    print(
        f"{pathlib.Path(path).name}: total {total(pose):.3f}; heavy atoms "
        f"{len(atoms(pose))} (tmol {len(reference)}), not in tmol's "
        f"{sorted(extra)[:5]}, missing {sorted(lacking)[:5]}"
    )
