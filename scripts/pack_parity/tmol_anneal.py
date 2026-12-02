"""Run tmol 1.0.0's annealer over seeds on saved tables and on a small table.

Run with the tmol interpreter:
    python tmol_anneal.py <dump_dir> <out.json> [n_seeds]

``<dump_dir>`` is the output of tmol_dump.py. Writes the best energy per seed
for the dumped tables, the small random table (so jtmol anneals the same one)
and the assignment tmol finds on it.
"""

import json
import pathlib
import sys

import numpy as np
import torch
from tmol.pack._datatypes import PackerEnergyTables
from tmol.pack._simulated_annealing import _run_simulated_annealing
from tmol.pack.compiled._compiled import _build_interaction_graph

dump, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
n_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 24
# The multi-trajectory funnel is used from 8 threads up.
torch.set_num_threads(8)
assert torch.get_num_threads() >= 8

tables = torch.load(dump / "tables.pt", weights_only=False)
best = []
for seed in range(n_seeds):
    torch.manual_seed(seed)
    scores, _ = _run_simulated_annealing(tables)
    best.append(float(scores[0, 0]))
print("tmol best energies", np.round(best, 3))

# A small table with a known optimum: 7 blocks, one of them background.
rng = np.random.default_rng(0)
n_rots = np.array([3, 4, 1, 5, 3, 4, 2])
block_for_rot = np.repeat(np.arange(len(n_rots)), n_rots)
n = len(block_for_rot)
e1 = rng.normal(size=n).astype(np.float32)
e2 = np.triu(rng.normal(size=(n, n)) * (rng.random((n, n)) < 0.5), 1).astype(np.float32)
e2[block_for_rot[:, None] == block_for_rot[None, :]] = 0
e2[np.ix_(block_for_rot == 0, block_for_rot == 5)] = 0
i, j = np.nonzero(e2)
inds = np.concatenate([np.stack([np.arange(n)] * 2), np.stack([i, j])], axis=1)
vals = np.concatenate([e1, e2[i, j]])


def build_graph(bump_check, values):
    return _build_interaction_graph(
        bump_check,
        16,
        1,
        torch.tensor([n]),
        torch.tensor([0]),
        torch.tensor(n_rots[None]),
        torch.tensor((np.cumsum(n_rots) - n_rots)[None]),
        torch.zeros(n, dtype=torch.int64),
        torch.zeros(n, dtype=torch.int64),
        torch.tensor(block_for_rot, dtype=torch.int32),
        torch.tensor(
            np.concatenate([np.zeros((1, inds.shape[1]), dtype=np.int64), inds]), dtype=torch.int32
        ),
        torch.tensor(values),
        -1,
        False,
    )


graph = build_graph(False, vals)
# The same table four times larger with three rotamers made very bad, so that
# the bump check drops them; the last one leaves its block with one rotamer.
bump_rotamers, bump_penalty = [1, 9, 20], 60.0
bump_vals = 4.0 * vals
bump_vals[bump_rotamers] += bump_penalty
bumped = build_graph(True, bump_vals)
small = PackerEnergyTables(
    max_n_rotamers_per_pose=graph[0].item(),
    pose_n_res=graph[1],
    pose_n_rotamers=graph[2],
    pose_rotamer_offset=graph[3],
    nrotamers_for_res=graph[4],
    oneb_offsets=graph[5],
    res_for_rot=graph[6],
    chunk_size=16,
    neighbor_row_offsets=graph[11],
    neighbor_blocks=graph[12],
    neighbor_chunk_offset_offsets=graph[13],
    chunk_offsets=graph[14],
    energy1b=graph[10],
    energy2b=graph[15],
)
torch.manual_seed(1)
scores, assignments = _run_simulated_annealing(small)
out.write_text(
    json.dumps(
        {
            "best": best,
            "small_n_rots": n_rots.tolist(),
            "small_e1": e1.tolist(),
            "small_e2": e2.tolist(),
            "small_score": float(scores[0, 0]),
            "small_assignment": assignments[0, 0].tolist(),
            "small_background": float(graph[9][0]),
            "bump_scale": 4.0,
            "bump_rotamers": bump_rotamers,
            "bump_penalty": bump_penalty,
            "bump_kept": bumped[8].tolist(),
            "bump_fixed": bumped[7][0].tolist(),
        }
    )
)
print("small table: score", float(scores[0, 0]), "assignment", assignments[0, 0].tolist())
print("bump check keeps", bumped[8].tolist(), "fixed", bumped[7][0].tolist())
