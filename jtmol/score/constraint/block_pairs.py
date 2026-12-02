"""Block-pair energies of the constraint term.

Upstream reference: ``tmol/score/constraint/_constraint_energy_term.py``. A
constraint is stored at ``[first block, second block]``: the block of its
first atom and the first block along its atom list that differs from it, or
the same block again when all its atoms are in one block. Unlike the other
terms this is not ordered, so a constraint whose atoms are listed from the
higher block down lands below the diagonal.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def setup(term: Any, pose_stack: Any, skin: float) -> dict[str, Any]:
    state = term.setup_for_pose_stack(pose_stack)
    blocks = np.zeros((0, 3), dtype=np.int32)
    if len(state.pose):
        constraints = pose_stack.constraint_set
        # the term's state lists the constraints function by function
        order = np.argsort(constraints.constraint_function_inds, kind="stable")
        blocks = constraints.constraint_unique_blocks[order]
    return {
        "state": state,
        "first": jnp.asarray(blocks[:, 1]),
        "second": jnp.asarray(blocks[:, 2]),
    }


def energies(term: Any, pose_stack: Any, state: dict[str, Any], coords: jax.Array) -> jax.Array:
    n_poses, n_blocks = pose_stack.block_type_ind.shape
    out = jnp.zeros((1, n_poses, n_blocks, n_blocks), dtype=coords.dtype)
    constraints = state["state"]
    if not constraints.function_slices:
        return out
    pose = jnp.asarray(constraints.pose)
    atoms = coords[pose[:, None], jnp.asarray(constraints.atom_index)]
    params = jnp.asarray(constraints.params, dtype=coords.dtype)
    scores = jnp.concatenate(
        [
            fn(atoms[start:stop], params[start:stop])
            for fn, start, stop in constraints.function_slices
        ]
    )
    return out.at[0, pose, state["first"], state["second"]].add(scores)
