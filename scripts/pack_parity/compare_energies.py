"""Compare jtmol's rotamer energy tables with a tmol 1.0.0 dump, per score type.

    PYTHONPATH=<clone> python compare_energies.py <ref_dir> <pdb> [mode]

``mode`` is the one given to ``tmol_dump.py``.

Energies are computed on tmol's rotamer coordinates so that only the energy
tables are compared. An entry agrees when |jtmol - tmol| <= 1e-3 + 1e-5 |tmol|.
"""

import sys
import time

import numpy as np

import common
import jtmol
from common import (
    add_test_constraints,
    load,
    make_task,
    reference_tables,
    rotamer_map,
    with_reference_coords,
)
from jtmol.pack.packer_task import SetPackerTask
from jtmol.pack.rotamer import build_rotamers
from jtmol.pack.rotamer_scoring import rotamer_energies

ref_dir, pdb = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "repack"
constrained = "cst" in mode.split("+")
pose, ref, names, tnames = load(ref_dir, pdb)
rs = build_rotamers(pose, SetPackerTask.from_packer_task(make_task(pose, mode)))
rmap = rotamer_map(rs, ref["rotamers"], names, tnames)
rs = with_reference_coords(rs, ref["rotamers"], rmap, pose.packed_block_types)
sfxn = jtmol.beta2016_score_function(param_db=common.PARAM_DB)
if constrained:
    pose = add_test_constraints(pose)
    sfxn.set_weight(jtmol.ScoreType.constraint, 1.0)
t0 = time.time()
energies = rotamer_energies(sfxn, pose, rs)
print(f"rotamer_energies: {time.time() - t0:.1f}s for {rs.n_rotamers_total} rotamers")
te = ref["term_energies"]
n = rs.n_rotamers_total
rtype = np.array([names[t].split(":")[0] for t in rs.block_type_ind_for_rot])
print(
    f"{'score type':18s} {'1b max|d|':>10s} {'1b bad':>7s} {'2b nnz j/t':>17s} {'2b max|d|':>10s} {'2b bad':>7s}  worst residue-type pairs"
)
for st in sorted(set(energies.one_body) | set(energies.two_body), key=lambda s: s.value):
    if st.name + "_val" not in te.files:
        print(f"{st.name:18s} not scored by tmol")
        continue
    one, two = reference_tables(te, st.name, rmap)
    mine1 = energies.one_body.get(st, np.zeros(n))
    d1 = np.abs(mine1 - one)
    bad1 = int((d1 > 1e-3 + 1e-5 * np.abs(one)).sum())
    m = energies.two_body.get(st)
    mine2 = (
        np.zeros((n, n), dtype=np.float32)
        if m is None
        else np.asarray(m.todense(), dtype=np.float32)
    )
    d2 = np.abs(mine2 - two)
    bad = d2 > 1e-3 + 1e-5 * np.abs(two)
    note = ""
    if bad.any():
        i, j = np.nonzero(bad)
        pairs, counts = np.unique(
            [f"{a}-{b}" for a, b in zip(rtype[i], rtype[j])], return_counts=True
        )
        note = ", ".join(f"{p} {c}" for p, c in sorted(zip(pairs, counts), key=lambda x: -x[1])[:4])
    print(
        f"{st.name:18s} {d1.max():10.2e} {bad1:7d} {int((mine2 != 0).sum()):8d}/{int((two != 0).sum()):8d} "
        f"{d2.max():10.2e} {int(bad.sum()):7d}  {note}"
    )
