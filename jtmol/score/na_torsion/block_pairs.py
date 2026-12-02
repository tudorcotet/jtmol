"""Block-pair energies of the nucleic-acid torsion term.

Upstream reference: ``tmol/score/na_torsion/_na_torsion_energy_term.py``. The
two energies of a nucleotide go on the diagonal, although its torsions read
atoms of the bonded neighbours.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.score.scoring_module import atom_blocks


def setup(term: Any, pose_stack: Any, skin: float) -> dict[str, Any]:
    state = term.setup_for_pose_stack(pose_stack)
    block, _ = atom_blocks(pose_stack)
    pose = np.asarray(state["pose_ind"])
    # the sugar ring is inside the nucleotide's own block
    ring = np.asarray(state["ring_atoms"])[:, 0]
    return {"state": state, "block": jnp.asarray(block[pose, ring])}


def energies(term: Any, pose_stack: Any, state: dict[str, Any], coords: jax.Array) -> jax.Array:
    n_poses, n_blocks = pose_stack.block_type_ind.shape
    out = jnp.zeros((2, n_poses, n_blocks, n_blocks), dtype=coords.dtype)
    pose = state["state"]["pose_ind"]
    if pose.shape[0] == 0:
        return out
    per_nucleotide = jnp.stack(term.per_nucleotide(coords, state["state"]))
    return out.at[:, pose, state["block"], state["block"]].add(per_nucleotide)
