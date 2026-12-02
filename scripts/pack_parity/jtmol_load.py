"""Load a structure with jtmol's defaults over packer seeds and write PDBs.

    PYTHONPATH=<clone> python jtmol_load.py <structure> <outdir> <n_seeds>

Writes ``<outdir>/<tag>_jtmol_seed<n>.pdb`` for ``tmol_load.py`` to score.
"""

import pathlib
import sys
import time

import jtmol

src, out, n_seeds = sys.argv[1], pathlib.Path(sys.argv[2]), int(sys.argv[3])
tag = pathlib.Path(src).name.split(".")[0]
out.mkdir(parents=True, exist_ok=True)
for seed in range(n_seeds):
    t0 = time.time()
    pose = jtmol.pose_stack_from_file(src, packer_seed=seed)
    print(f"seed {seed}: loaded in {time.time() - t0:.1f}s", flush=True)
    jtmol.file_from_pose_stack(pose, out / f"{tag}_jtmol_seed{seed}.pdb")
