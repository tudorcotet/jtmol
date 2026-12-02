"""Dump the poses tmol 1.0.0 builds from sequences, for comparison with jtmol.

Run with a Python that has tmol 1.0.0:

    python scripts/io_parity_tmol_sequences.py <out.json> <sequence> [...]
"""

import json
import sys

import torch

import tmol
from io_parity_tmol_side import describe

out = {}
for seq in sys.argv[2:]:
    pose = tmol.extended_pose_stack_from_sequences(seq, torch.device("cpu"))
    out[seq] = describe(pose)[0]
json.dump(out, open(sys.argv[1], "w"))
print({seq: len(rec["blocks"]) for seq, rec in out.items()})
