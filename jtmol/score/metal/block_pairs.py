"""Block-pair energies of the metal coordination term.

Upstream reference: ``metal_coordination_pose_score.impl.hh``. A fan energy
is inside the metal's block, a filled site belongs to the metal's block and
the donor's, and a bridge to the two metals' blocks.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.score.scoring_module import atom_blocks

_KINDS = ("fan", "site", "bridge")


def setup(term: Any, pose_stack: Any, skin: float) -> dict[str, Any]:
    state = term.setup_for_pose_stack(pose_stack)
    block, _ = atom_blocks(pose_stack)
    pose = np.concatenate([np.asarray(state[f"{k}_pose"]) for k in _KINDS])
    # Every row lists the metal's block first and the other block last: the
    # second atom of a fan pair, the donor of a site, the other metal of a
    # bridge.
    first = np.concatenate([np.asarray(state[f"{k}_atoms"])[:, 0] for k in _KINDS])
    last = np.concatenate([np.asarray(state[f"{k}_atoms"])[:, -1] for k in _KINDS])
    block_i, block_j = block[pose, first], block[pose, last]
    return {
        "state": state,
        "pose": jnp.asarray(pose),
        "lower": jnp.asarray(np.minimum(block_i, block_j)),
        "upper": jnp.asarray(np.maximum(block_i, block_j)),
    }


def energies(term: Any, pose_stack: Any, state: dict[str, Any], coords: jax.Array) -> jax.Array:
    n_poses, n_blocks = pose_stack.block_type_ind.shape
    out = jnp.zeros((1, n_poses, n_blocks, n_blocks), dtype=coords.dtype)
    per_row = jnp.concatenate(term.per_row(coords, state["state"]))
    return out.at[0, state["pose"], state["lower"], state["upper"]].add(per_row)
