"""Run jtmol's annealer on tmol 1.0.0's rotamer energies and compare.

    PYTHONPATH=<clone> python jtmol_anneal.py <dump_dir> <tmol_anneal.json> [n_seeds]

``<dump_dir>`` is the output of tmol_dump.py and ``<tmol_anneal.json>`` that
of tmol_anneal.py. The interaction graph is rebuilt here from tmol's weighted
sparse rotamer energies, checked against tmol's graph, and annealed over
seeds. Also anneals the small table from the json, whose optimum is found by
brute force.
"""

import itertools
import json
import pathlib
import sys

import numpy as np
from scipy import sparse

from jtmol.pack.annealer import (
    build_energy_tables,
    energy_of_assignment,
    run_simulated_annealing,
)

dump = pathlib.Path(sys.argv[1])
ref = json.loads(pathlib.Path(sys.argv[2]).read_text())
n_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 24

te = np.load(dump / "term_energies.npz")
weights = json.loads((dump / "weights.json").read_text())
rot = np.load(dump / "rotamers.npz")
graph = np.load(dump / "graph.npz")
n = len(rot["block_ind_for_rot"])
e1 = np.zeros(n)
e2 = sparse.csr_matrix((n, n))
for name, w in weights.items():
    if w == 0.0 or name + "_val" not in te.files:
        continue
    ind, val = te[name + "_ind"], te[name + "_val"].astype(np.float64)
    diag = ind[1] == ind[2]
    np.add.at(e1, ind[1][diag], w * val[diag])
    lo, hi = np.minimum(ind[1], ind[2])[~diag], np.maximum(ind[1], ind[2])[~diag]
    e2 = e2 + sparse.csr_matrix((w * val[~diag], (lo, hi)), shape=(n, n))

tables, fixed = build_energy_tables(rot["block_ind_for_rot"], e1, e2)
assert np.array_equal(tables.rot_to_orig_rot, graph["bc_rot_to_orig_rot"])
assert np.array_equal(tables.n_rots_for_res, graph["nrotamers_for_res"][0][: tables.n_res])
d1 = np.abs(tables.energy1b - graph["energy1b"]).max()
print(
    f"graph: {tables.n_res} molten blocks, {tables.n_rots} rotamers;"
    f" one-body max |jtmol - tmol| {d1:.2e};"
    f" background {tables.background_energy:.4f} vs tmol {float(graph['bg_bg'][0]):.4f};"
    f" pair energies {tables.energy2b.size} sum {tables.energy2b.astype(np.float64).sum():.3f}"
    f" vs tmol {graph['energy2b'].size} sum {graph['energy2b'].astype(np.float64).sum():.3f}"
)

best = []
for seed in range(n_seeds):
    scores, assign = run_simulated_annealing(tables, seed=seed)
    assert abs(energy_of_assignment(tables, assign[0]) - scores[0]) < 1e-2
    best.append(float(scores[0]))
best, tmol = np.array(best), np.array(ref["best"])
for name, x in (("jtmol", best), ("tmol", tmol)):
    print(
        f"{name:5s} n={len(x)} min {x.min():.3f} mean {x.mean():.3f} max {x.max():.3f} sd {x.std():.3f}"
    )

# The small table: brute force, then both annealers.
n_rots = np.array(ref["small_n_rots"])
block_for_rot = np.repeat(np.arange(len(n_rots)), n_rots)
s1, s2 = np.array(ref["small_e1"], dtype=np.float64), np.array(ref["small_e2"], dtype=np.float64)
offs = np.cumsum(n_rots) - n_rots
best_e, best_combo = np.inf, None
for combo in itertools.product(*[range(k) for k in n_rots]):
    a = offs + np.array(combo)
    e = s1[a].sum() + sum(s2[x, y] for x, y in itertools.combinations(a, 2))
    if e < best_e:
        best_e, best_combo = e, combo
small, _ = build_energy_tables(block_for_rot, s1, sparse.csr_matrix(s2))
scores, assign = run_simulated_annealing(small, seed=1)
molten = [c for c, k in zip(best_combo, n_rots) if k > 1]
print(
    f"small table: brute force {best_e:.5f} {molten};"
    f" jtmol {scores[0] + small.background_energy:.5f} {assign[0].tolist()};"
    f" tmol {ref['small_score'] + ref['small_background']:.5f} {ref['small_assignment']}"
)
assert assign[0].tolist() == molten

# Bump check on the same table scaled up, with a few rotamers penalised:
# the same kept rotamers and background blocks.
b1 = ref["bump_scale"] * s1
b1[ref["bump_rotamers"]] += ref["bump_penalty"]
bumped, fixed = build_energy_tables(
    block_for_rot, b1, sparse.csr_matrix(ref["bump_scale"] * s2), bump_check=True
)
print("bump check keeps", bumped.rot_to_orig_rot.tolist(), "fixed", fixed.tolist())
print("tmol            ", ref["bump_kept"], "fixed", ref["bump_fixed"])
assert bumped.rot_to_orig_rot.tolist() == ref["bump_kept"] and fixed.tolist() == ref["bump_fixed"]
