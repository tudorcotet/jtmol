"""Run the pose utilities on the same file under tmol 1.0.0 and under jtmol.

    <python with tmol>  scripts/io_parity_util.py dump <out.json> <structure.cif>
    <python with jtmol> scripts/io_parity_util.py dump <out.json> <structure.cif>
    python scripts/io_parity_util.py diff <a.json> <b.json>

``dump`` uses whichever of tmol and jtmol the interpreter can import. The
structure should carry all its hydrogens (a file written by tmol), so both
programs hold the same coordinates.
"""

import json
import sys

import numpy as np


def dump(out, path):
    try:
        import torch

        import tmol as m
        from tmol.pose import get_named_torsions, repeat_pose_stack, select_blocks

        pose = m.pose_stack_from_file(path, torch.device("cpu"), no_optH=True)
        numbers = torch.tensor([[1, 5], [999, 12]])
    except ImportError:
        import jtmol as m
        from jtmol.pose import get_named_torsions, repeat_pose_stack, select_blocks

        pose = m.pose_stack_from_file(path, no_optH=True)
        numbers = np.array([[1, 5], [999, 12]])

    def arr(x):
        return np.asarray(x).tolist()

    info = pose.pdb_info
    n_blocks = int((np.asarray(pose.block_type_ind)[0] >= 0).sum())
    chain = str(info.chain_labels[0, n_blocks - 1])
    picked = [3, 5, 6, n_blocks - 1, 20]
    sub = select_blocks(pose, picked)
    rep = repeat_pose_stack(pose, 3)
    rec = {
        "sequence": m.get_sequence(pose),
        "ligand_mask": arr(m.get_ligand_mask(pose)),
        "torsion_names": [m.get_torsion_names(pose, 0, b) for b in range(n_blocks)],
        "named_torsions": get_named_torsions(pose)[0],
        "phi_10": get_named_torsions(pose, 0, 10, "phi"),
        "chi_rad_10": get_named_torsions(pose, 0, 10, None, degrees=False),
        "block_for_residue_label": m.block_for_residue_label(pose, 0, chain, "12"),
        "blocks_for_residue_labels": arr(m.blocks_for_residue_labels(pose, 0, chain, numbers)),
        "atom_for_residue_label": arr(m.atom_for_residue_label(pose, 0, chain, "12", "CA")),
        "constraint_atoms": arr(
            m.constraint_atoms_for_labels(pose, [(0, chain, "12", "CA"), (0, chain, "14", "N")])
        ),
        "select": {
            "block_types": [
                sub.packed_block_types.active_block_types[int(i)].name
                for i in np.asarray(sub.block_type_ind)[0]
            ],
            "block_coord_offset": arr(sub.block_coord_offset),
            "connections": arr(sub.inter_residue_connections),
            "chain_id": arr(sub.chain_id),
            "coords": np.asarray(sub.coords).round(4).tolist(),
            "residue_labels": arr(sub.pdb_info.residue_labels),
            "b_factor": np.asarray(sub.pdb_info.atom_b_factor).round(3).tolist(),
        },
        "repeat": {
            "coords_shape": list(np.asarray(rep.coords).shape),
            "identical": bool(
                np.all(np.asarray(rep.coords) == np.asarray(pose.coords))
                and np.all(np.asarray(rep.chain_id) == np.asarray(pose.chain_id))
            ),
            "labels_shape": list(rep.pdb_info.residue_labels.shape),
        },
    }
    json.dump(rec, open(out, "w"))


def diff(a, b, path=""):
    """Largest numeric gap and the paths of every non-numeric mismatch."""
    worst, bad = 0.0, []
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                bad.append(f"{path}/{key} only on one side")
                continue
            w, x = diff(a[key], b[key], f"{path}/{key}")
            worst, bad = max(worst, w), bad + x
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return worst, [f"{path} lengths {len(a)} vs {len(b)}"]
        for i, (x, y) in enumerate(zip(a, b)):
            w, z = diff(x, y, f"{path}[{i}]")
            worst, bad = max(worst, w), bad + z
    elif isinstance(a, float) or isinstance(b, float):
        if a != a and b != b:
            return worst, bad
        if a != a or b != b:
            return worst, [f"{path}: {a} vs {b}"]
        # torsions wrap at 180 degrees
        gap = abs(a - b)
        worst = min(gap, abs(gap - 360.0)) if gap > 300 else gap
    elif a != b:
        bad.append(f"{path}: {a!r} vs {b!r}")
    return worst, bad


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dump(sys.argv[2], sys.argv[3])
    else:
        worst, bad = diff(json.load(open(sys.argv[2])), json.load(open(sys.argv[3])))
        print("largest numeric gap", worst, "| mismatches", len(bad))
        for line in bad[:20]:
            print("  ", line)
