"""Count the hydrogens jtmol places where tmol 1.0.0 does, on a structure
that comes without hydrogens.

    PYTHONPATH=. python scripts/io_parity_hydrogens.py <refdir> <structure file> [...]

``<refdir>`` holds ``<tag>.pose.json`` from ``io_parity_tmol_side.py``.
Prints, per structure, how many hydrogens agree to 0.01 A, and the residue
type and atom name of those that do not. Keyword arguments for
``jtmol.pose_stack_from_file`` go in ``JTMOL_LOAD_KWARGS`` as JSON.
"""

import collections
import json
import os
import pathlib
import sys

import numpy as np

import jtmol
from io_parity_jtmol_side import describe

ref_dir = pathlib.Path(sys.argv[1])
kwargs = json.loads(os.environ.get("JTMOL_LOAD_KWARGS", "{}"))
for src in sys.argv[2:]:
    tag = pathlib.Path(src).name.split(".")[0]
    ref = json.loads((ref_dir / f"{tag}.pose.json").read_text())["poses"][0]["blocks"]
    mine = describe(jtmol.pose_stack_from_file(src, **kwargs))
    types = [
        (i, a["name"], b["name"])
        for i, (a, b) in enumerate(zip(mine, ref))
        if a["name"] != b["name"]
    ]
    n_h = n_ok = 0
    heavy_worst = h_worst = 0.0
    off = collections.Counter()
    for a, b in zip(mine, ref):
        if a["name"] != b["name"]:
            continue
        ref_xyz = dict(zip(b["atoms"], np.asarray(b["coords"], dtype=float)))
        for name, xyz in zip(a["atoms"], a["coords"]):
            gap = float(np.linalg.norm(np.asarray(xyz, dtype=float) - ref_xyz[name]))
            if not name.lstrip("0123456789").startswith("H"):
                heavy_worst = max(heavy_worst, gap)
                continue
            n_h += 1
            if gap <= 0.01:
                n_ok += 1
                h_worst = max(h_worst, gap)
            else:
                off[(a["name"].split(":")[0], name)] += 1
    print(f"{tag}: blocks {len(mine)}/{len(ref)}, type mismatches {types}")
    print(f"  heavy atoms: largest gap {heavy_worst:.5f} A")
    print(
        f"  hydrogens: {n_ok} of {n_h} within 0.01 A (largest gap among them "
        f"{h_worst:.5f} A); others by (residue, atom): {dict(off)}"
    )
