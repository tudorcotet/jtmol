"""Dump the pose tmol 1.0.0 builds from atom37 coordinates, and a gradient
through the hydrogens it builds, for comparison with jtmol.

Run with a Python that has tmol 1.0.0:

    python scripts/io_parity_tmol_atom37.py <out.json> <structure file> <start> <end> <chain_break> [gap]

Residues ``start:end`` of the structure are laid out in atom37 slots (heavy
atoms only) and split into two chains ``chain_break`` residues in. With
``gap``, the residue at that offset is also left unbonded to the one before
it, as across missing density, and the pose is built by
``pose_stack_from_atom37`` instead. The
gradient is of ``sum(coords * weight)`` with respect to the atom37 array,
where ``weight`` comes from :func:`atom_weight` so that either program can
form it.
"""

import json
import math
import sys

import torch

import tmol
from tmol.io import (
    ATOMWORKS_ATOM37_NAMES,
    build_context_from_atom_array,
    pose_stack_from_atom37,
    pose_stack_from_canonical_aa_atom37,
)
from tmol.io._pose_stack_from_atomworks import ATOMWORKS_NAME3S
from io_parity_tmol_side import describe


def atom_weight(block, name, axis):
    return math.sin(0.37 * block + 0.11 * sum(map(ord, name)) + 1.3 * axis)


def main():
    out, src = sys.argv[1:3]
    start, end, chain_break = map(int, sys.argv[3:6])
    gap = int(sys.argv[6]) if len(sys.argv) > 6 else None
    n_res = end - start
    dev = torch.device("cpu")
    whole = tmol.pose_stack_from_file(src, dev, no_optH=True)
    blocks = describe(whole)[0]["blocks"][start:end]
    names = [b["name3"] for b in blocks]
    atom37 = torch.full((1, n_res, 37, 3), float("nan"))
    for r, b in enumerate(blocks):
        xyz = dict(zip(b["atoms"], b["coords"]))
        for slot, atom in enumerate(ATOMWORKS_ATOM37_NAMES[b["name3"]]):
            # OXT is built, and a terminus of the source need not be one here
            if atom and atom != "OXT":
                atom37[0, r, slot] = torch.tensor(xyz[atom])
    atom37.requires_grad_(True)
    tokens = torch.tensor([[ATOMWORKS_NAME3S.index(n) for n in names]])
    chain = torch.tensor([[int(r >= chain_break) for r in range(n_res)]])
    if gap is None:
        pose = pose_stack_from_canonical_aa_atom37(atom37, tokens, chain)
    else:
        context = build_context_from_atom_array(tmol.atom_array_from_file(src), dev)
        classes = list(context.canonical_ordering.restype_io_equiv_classes)
        res_types = torch.tensor([[classes.index(n) for n in names]])
        not_connected = torch.zeros((1, n_res, 2), dtype=torch.bool)
        not_connected[0, gap - 1, 1] = not_connected[0, gap, 0] = True
        pose = pose_stack_from_atom37(
            atom37, res_types, chain, context, res_not_connected=not_connected
        )
    built = []
    for b, t in enumerate(pose.block_type_ind64[0].tolist()):
        bt = pose.packed_block_types.active_block_types[t]
        off = int(pose.block_coord_offset64[0, b])
        built.append(
            {
                "name": bt.name,
                "atoms": [a.name for a in bt.atoms],
                "coords": [
                    [round(float(v), 5) for v in row]
                    for row in pose.coords[0, off : off + bt.n_atoms].detach()
                ],
                "conn": pose.inter_residue_connections64[0, b].tolist(),
                "chain_id": int(pose.chain_id64[0, b]),
            }
        )
    weight = torch.zeros_like(pose.coords)
    for b, block in enumerate(built):
        off = int(pose.block_coord_offset64[0, b])
        for a, name in enumerate(block["atoms"]):
            for axis in range(3):
                weight[0, off + a, axis] = atom_weight(b, name, axis)
    (pose.coords * weight).sum().backward()
    grad = torch.nan_to_num(atom37.grad[0])
    rec = {
        "res_names": names,
        "chain_id": chain[0].tolist(),
        "gap": gap,
        "atom37": [
            [[None if v != v else round(float(v), 4) for v in a] for a in r]
            for r in atom37[0].detach()
        ],
        "blocks": built,
        "grad": [[[round(float(v), 5) for v in a] for a in r] for r in grad],
    }
    json.dump(rec, open(out, "w"))
    print(len(built), "blocks", sum(len(b["atoms"]) for b in built), "atoms")


if __name__ == "__main__":
    main()
