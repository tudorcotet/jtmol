"""Block-pair energies of the disulfide term.

Upstream reference: ``disulfide_pose_score.impl.hh``. The energy of a
disulfide belongs to its two cysteines.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.score.score_types import ScoreType
from jtmol.score.scoring_module import blocks_spanned, one_at_a_time, scatter

_PER_CYS = ("ca_idx", "cb_idx", "sg_idx", "is_cys", "partner_sg", "mirror")


def setup(term: Any, pose_stack: Any, skin: float) -> dict[str, Any]:
    state = term.setup_for_pose_stack(pose_stack)
    # Every pair of cysteines; the term decides which pairs are bonded.
    pairs = np.stack(np.triu_indices(state["ca_idx"].shape[1], 1), axis=-1)
    per_pair = {f: jnp.asarray(np.asarray(state[f])[:, pairs]) for f in _PER_CYS}
    block_i, block_j = blocks_spanned(
        pose_stack, per_pair["sg_idx"], np.asarray(per_pair["is_cys"]).all(axis=-1)
    )
    return {
        "pairs": per_pair,
        "params": state["params"],
        "block_i": jnp.asarray(block_i),
        "block_j": jnp.asarray(block_j),
    }


def energies(term: Any, pose_stack: Any, state: dict[str, Any], coords: jax.Array) -> jax.Array:
    def one(pair):
        sub = {**pair, "params": state["params"]}
        return term(pose_stack, sub, coords_override=coords)[ScoreType.disulfide][None]

    per_pair = one_at_a_time(one, state["pairs"])
    return scatter(per_pair, state["block_i"], state["block_j"], pose_stack.max_n_blocks)
