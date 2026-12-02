"""Block-pair energies of the reference term: one value per block, on the diagonal."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from jtmol.score.scoring_module import on_diagonal


def setup(term: Any, pose_stack: Any, skin: float) -> Any:
    return term.setup_for_pose_stack(pose_stack)


def energies(term: Any, pose_stack: Any, state: Any, coords: jax.Array) -> jax.Array:
    bti = pose_stack.block_type_ind
    per_block = jnp.where(bti >= 0, state["ref_values"][jnp.maximum(bti, 0)], 0.0)
    return on_diagonal(per_block[None])
