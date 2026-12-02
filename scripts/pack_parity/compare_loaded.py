"""Compare two PDB files of the same structure atom by atom.

    python compare_loaded.py <a.pdb> <b.pdb>

Written for a structure loaded by jtmol and by tmol 1.0.0 with hydrogen
placement on. Prints how many hydrogens lie within 0.01 A of each other,
the largest heavy-atom gap, and every residue where the two files made a
different choice: another hydroxyl or thiol hydrogen position, an amide or
ring flip, another histidine tautomer, or another rebuilt side chain.
"""

import sys

import biotite.structure.io.pdb as pdb
import numpy as np


def atoms(path):
    a = pdb.PDBFile.read(path).get_structure(model=1)
    return {
        (c, int(r), i, n): (name, xyz)
        for c, r, i, n, name, xyz in zip(
            a.chain_id, a.res_id, a.ins_code, a.atom_name, a.res_name, a.coord
        )
    }


a, b = atoms(sys.argv[1]), atoms(sys.argv[2])
n_h = n_h_ok = 0
heavy_worst = 0.0
residues, differing = set(), {}
for key in sorted(set(a) | set(b)):
    res = key[:3]
    residues.add(res)
    name = (a.get(key) or b.get(key))[0]
    is_h = key[3].lstrip("0123456789").startswith("H")
    if key not in a or key not in b:
        differing.setdefault(res, [name, 0.0, set()])[2].add(key[3])
        n_h += is_h
        continue
    gap = float(np.linalg.norm(a[key][1] - b[key][1]))
    if is_h:
        n_h += 1
        n_h_ok += gap <= 0.01
    else:
        heavy_worst = max(heavy_worst, gap)
    if gap > 0.01:
        entry = differing.setdefault(res, [name, 0.0, set()])
        entry[1] = max(entry[1], gap)
print(f"atoms {len(a)} / {len(b)}, residues {len(residues)}")
print(f"hydrogens within 0.01 A: {n_h_ok} of {n_h}; largest heavy-atom gap {heavy_worst:.3f} A")
print(f"residues with a different choice: {len(differing)}")
for res, (name, gap, only) in sorted(differing.items()):
    note = f", atoms in one file only {sorted(only)}" if only else ""
    print(f"  {res[0]} {res[1]}{res[2]} {name}: largest gap {gap:.3f} A{note}")
