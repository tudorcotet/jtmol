"""Compare jtmol's packer task and rotamer set with a tmol 1.0.0 dump.

    PYTHONPATH=<clone> python compare_rotamers.py <ref_dir> <pdb>[,<pdb>...] [mode]

``mode`` is the one given to ``tmol_dump.py``.
"""

import sys
import time

import numpy as np

from common import load, make_task
from jtmol.pack.packer_task import SetPackerTask
from jtmol.pack.rotamer import build_rotamers

ref_dir, pdb = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "repack"
pose, ref, names, tnames = load(ref_dir, pdb)
task = make_task(pose, mode)
rt, rr = ref["task"], ref["rotamers"]


def named(considered, mask, table):
    return [
        [sorted(table[t] for t, m in zip(row, mrow) if t >= 0 and m) for row, mrow in zip(p, pm)]
        for p, pm in zip(considered, mask)
    ]


jn = set(names)
for label, mine, theirs in (
    ("considered", np.ones_like(task.per_block_is_block_type_allowed), np.ones_like(rt["allowed"])),
    ("allowed", task.per_block_is_block_type_allowed, rt["allowed"]),
    ("is_orig", task.per_block_considered_block_types_is_orig, rt["is_orig"]),
    ("restrict_to_repacking", task.restrict_to_repacking_masks, rt["rtr_mask"]),
):
    a = named(task.per_block_considered_block_types, mine, names)
    b = named(rt["considered"], theirs, tnames)
    # tmol block types that jtmol's database does not have cannot be offered.
    b = [[[n for n in blk if n in jn] for blk in p] for p in b]
    n_bad = sum(x != y for pa, pb in zip(a, b) for x, y in zip(pa, pb))
    print(f"task {label}: {n_bad} of {sum(len(p) for p in a)} blocks differ")

t0 = time.time()
rs = build_rotamers(pose, SetPackerTask.from_packer_task(task))
print(
    f"build_rotamers {time.time() - t0:.1f}s, rotamers jtmol {rs.n_rotamers_total} tmol {len(rr['block_ind_for_rot'])}"
)
print("n_rots_for_block equal:", np.array_equal(rs.n_rots_for_block, rr["n_rots_for_block"]))

# Rotamers of a block are ordered by block type; the two libraries number
# block types differently, so match per (block, block type name) in order.
worst, n_cmp, n_missing = 0.0, 0, 0
bts = pose.packed_block_types.active_block_types
ref_pose = (
    rr["pose_for_rot"]
    if "pose_for_rot" in rr.files
    else np.zeros(len(rr["block_ind_for_rot"]), int)
)
for p, block in np.ndindex(pose.n_poses, pose.max_n_blocks):
    mine, theirs = {}, {}
    for r in np.nonzero((rs.pose_for_rot == p) & (rs.block_ind_for_rot == block))[0]:
        mine.setdefault(names[rs.block_type_ind_for_rot[r]], []).append(r)
    for r in np.nonzero((ref_pose == p) & (rr["block_ind_for_rot"] == block))[0]:
        theirs.setdefault(tnames[rr["block_type_ind_for_rot"][r]], []).append(r)
    for name in set(mine) | set(theirs):
        a, b = mine.get(name, []), theirs.get(name, [])
        if len(a) != len(b):
            n_missing += 1
            print(f"  pose {p} block {block} {name}: jtmol {len(a)} rotamers, tmol {len(b)}")
            continue
        n = bts[names.index(name)].n_atoms
        for ra, rb in zip(a, b):
            ca = rs.coords[rs.coord_offset_for_rot[ra] :][:n]
            cb = rr["coords"][rr["coord_offset_for_rot"][rb] :][:n]
            d = float(np.abs(ca - cb).max())
            if d > 1e-2 and worst <= 1e-2:
                print(
                    f"  first large diff: pose {p} block {block} {name} rot {ra}: {d:.4f} at atom {bts[names.index(name)].atoms[int(np.abs(ca - cb).max(axis=1).argmax())].name}"
                )
            worst = max(worst, d)
            n_cmp += 1
print(
    f"rotamer coords: {n_cmp} rotamers compared, {n_missing} (block, type) count mismatches, max |dx| = {worst:.2e} A"
)
