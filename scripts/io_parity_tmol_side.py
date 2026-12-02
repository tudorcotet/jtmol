"""Dump what tmol 1.0.0 builds from a structure file, for comparison with jtmol.

Run with a Python that has tmol 1.0.0:

    python scripts/io_parity_tmol_side.py <outdir> <structure file> [...]

For each input it writes ``<tag>.pose.json`` (block types, connections, chain
ids, labels, per-atom names and coordinates, sequence, torsion names),
``<tag>.tmol1.pdb`` and ``<tag>.tmol1.cif``. Extra keyword arguments for
``pose_stack_from_file`` go in the environment variable ``TMOL_LOAD_KWARGS``
as JSON, for example ``{"no_optH": true}``.

With ``TMOL_COMPARE_DIR`` set, nothing is written: each input is loaded and
compared with ``<TMOL_COMPARE_DIR>/<tag>.pose.json``, which is how a file
written by jtmol is checked against the pose tmol built first.
"""

import json
import os
import pathlib
import sys

import torch

import tmol
from tmol.pose import get_named_torsions


def describe(pose):
    pbt = pose.packed_block_types
    out = []
    for p in range(pose.n_poses):
        bti = pose.block_type_ind64[p].tolist()
        blocks = []
        for b, t in enumerate(bti):
            if t < 0:
                continue
            bt = pbt.active_block_types[t]
            off = int(pose.block_coord_offset64[p, b])
            xyz = pose.coords[p, off : off + bt.n_atoms].detach().double()
            blocks.append(
                {
                    "name": bt.name,
                    "name3": bt.name3,
                    "atoms": [a.name for a in bt.atoms],
                    "coords": [[round(float(v), 5) for v in row] for row in xyz],
                    "conn": pose.inter_residue_connections64[p, b].tolist(),
                    "chain_id": int(pose.chain_id64[p, b]),
                    "chain_label": str(pose.pdb_info.chain_labels[p, b]),
                    "res_label": int(pose.pdb_info.residue_labels[p, b]),
                    "ins_code": str(pose.pdb_info.residue_insertion_codes[p, b]),
                    "torsion_names": tmol.get_torsion_names(pose, p, b),
                }
            )
        out.append(
            {
                "sequence": tmol.get_sequence(pose, p),
                "ligand_mask": tmol.get_ligand_mask(pose)[p].tolist(),
                "blocks": blocks,
            }
        )
    return out


def main():
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    kwargs = json.loads(os.environ.get("TMOL_LOAD_KWARGS", "{}"))
    dev = torch.device("cpu")
    compare_dir = os.environ.get("TMOL_COMPARE_DIR")
    for src in sys.argv[2:]:
        tag = pathlib.Path(src).name.split(".")[0]
        pose = tmol.pose_stack_from_file(src, dev, **kwargs)
        if compare_dir:
            from io_parity_jtmol_side import compare

            ref = json.loads((pathlib.Path(compare_dir) / f"{tag}.pose.json").read_text())
            res = compare(describe(pose)[0]["blocks"], ref["poses"][0]["blocks"])
            print(tag, json.dumps(res, default=str)[:1500])
            continue
        rec = {"source": pathlib.Path(src).name, "kwargs": kwargs, "poses": describe(pose)}
        tors = get_named_torsions(pose)
        rec["named_torsions_pose0"] = [
            {k: (None if v != v else round(v, 4)) for k, v in d.items()} for d in tors[0]
        ]
        (out / f"{tag}.pose.json").write_text(json.dumps(rec))
        tmol.file_from_pose_stack(pose, str(out / f"{tag}.tmol1.pdb"))
        tmol.file_from_pose_stack(pose, str(out / f"{tag}.tmol1.cif"))
        n_atoms = sum(len(b["atoms"]) for b in rec["poses"][0]["blocks"])
        print(tag, "blocks", len(rec["poses"][0]["blocks"]), "atoms", n_atoms)


if __name__ == "__main__":
    main()
