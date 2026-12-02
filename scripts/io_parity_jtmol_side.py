"""Compare what jtmol builds from a structure file with a tmol 1.0.0 dump.

    PYTHONPATH=. python scripts/io_parity_jtmol_side.py <refdir> <ext> [tag...]

``<refdir>`` holds ``<tag>.pose.json`` written by ``io_parity_tmol_side.py``
and the files to load, ``<tag>.<ext>`` (for example ``tmol1.pdb`` or
``tmol1.cif``). Extra keyword arguments for ``jtmol.pose_stack_from_file`` go
in the environment variable ``JTMOL_LOAD_KWARGS`` as JSON.
"""

import json
import os
import pathlib
import sys

import numpy as np


def describe(pose, p=0):
    """Per-block summary of one pose, in the layout of the tmol dump."""
    pbt = pose.packed_block_types
    bti = np.asarray(pose.block_type_ind)[p]
    off = np.asarray(pose.block_coord_offset)[p]
    coords = np.asarray(pose.coords)[p]
    conn = np.asarray(pose.inter_residue_connections)[p]
    blocks = []
    for b, t in enumerate(bti):
        if t < 0:
            continue
        bt = pbt.active_block_types[int(t)]
        n = len(bt.atoms)
        blocks.append(
            {
                "name": bt.name,
                "atoms": [a.name for a in bt.atoms],
                "coords": coords[off[b] : off[b] + n],
                "conn": conn[b].tolist(),
                "chain_id": int(np.asarray(pose.chain_id)[p, b]),
                "chain_label": str(pose.pdb_info.chain_labels[p, b]),
                "res_label": int(pose.pdb_info.residue_labels[p, b]),
                "ins_code": str(pose.pdb_info.residue_insertion_codes[p, b]),
            }
        )
    return blocks


def compare(mine, ref_blocks):
    """Return a dict of mismatch counts and the largest coordinate gap."""
    res = {
        "n_blocks": (len(mine), len(ref_blocks)),
        "n_atoms": (
            sum(len(b["atoms"]) for b in mine),
            sum(len(b["atoms"]) for b in ref_blocks),
        ),
        "type_mismatch": [],
        "conn_mismatch": [],
        "label_mismatch": [],
        "max_coord_diff": 0.0,
        "n_atoms_over_0.01": 0,
        "worst": None,
    }
    for i, (a, b) in enumerate(zip(mine, ref_blocks)):
        if a["name"] != b["name"]:
            res["type_mismatch"].append((i, a["name"], b["name"]))
            continue
        labels = ("chain_id", "chain_label", "res_label", "ins_code")
        if any(k in a and a[k] != b[k] for k in labels):
            res["label_mismatch"].append((i, [a.get(k) for k in labels], [b[k] for k in labels]))
        n_conn = len(b["conn"])
        if a["conn"][:n_conn] != b["conn"]:
            res["conn_mismatch"].append((i, a["name"], a["conn"][:n_conn], b["conn"]))
        ref_xyz = dict(zip(b["atoms"], np.asarray(b["coords"], dtype=float)))
        for name, xyz in zip(a["atoms"], a["coords"]):
            d = float(np.abs(np.asarray(xyz, dtype=float) - ref_xyz[name]).max())
            if d > 0.01:
                res["n_atoms_over_0.01"] += 1
            if d > res["max_coord_diff"]:
                res["max_coord_diff"] = d
                res["worst"] = (i, a["name"], name)
    return res


def main():
    import jtmol

    ref_dir = pathlib.Path(sys.argv[1])
    ext = sys.argv[2]
    tags = sys.argv[3:] or sorted(p.name.split(".")[0] for p in ref_dir.glob("*.pose.json"))
    kwargs = json.loads(os.environ.get("JTMOL_LOAD_KWARGS", "{}"))
    for tag in tags:
        ref = json.loads((ref_dir / f"{tag}.pose.json").read_text())["poses"][0]
        pose = jtmol.pose_stack_from_file(str(ref_dir / f"{tag}.{ext}"), **kwargs)
        res = compare(describe(pose), ref["blocks"])
        print(tag, json.dumps(res, default=str)[:1500])


if __name__ == "__main__":
    main()
