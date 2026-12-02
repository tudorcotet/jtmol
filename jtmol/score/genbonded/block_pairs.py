"""Block-pair energies of the generic-bonded term.

Upstream reference: ``genbonded_pose_score.impl.hh``. Subgraphs inside a block
go on the diagonal; a torsion across a connection belongs to the two connected
blocks.
"""

from __future__ import annotations

from typing import Any

import attrs
import jax
import jax.numpy as jnp

from jtmol.score.scoring_module import (
    blocks_spanned,
    on_diagonal,
    one_at_a_time,
    scatter,
)

_INTRA = tuple(
    f"{kind}_{part}"
    for kind in ("torsion", "improper", "bond_length", "bond_angle")
    for part in ("atoms", "params", "mask")
)
_INTER = ("inter_torsion_atoms", "inter_torsion_params", "inter_torsion_mask")


def setup(term: Any, pose_stack: Any, skin: float) -> dict[str, Any]:
    state = term.setup_for_pose_stack(pose_stack)
    block_i, block_j = blocks_spanned(
        pose_stack, state.inter_torsion_atoms, state.inter_torsion_mask
    )
    return {
        "state": state,
        "block_i": jnp.asarray(block_i),
        "block_j": jnp.asarray(block_j),
    }


def energies(term: Any, pose_stack: Any, state: dict[str, Any], coords: jax.Array) -> jax.Array:
    full = state["state"]
    types = term.score_types_provided()

    def score(sub):
        out = term(pose_stack, sub, coords_override=coords)
        return jnp.stack([out[st] for st in types])

    no_inter = {f: getattr(full, f)[:, :0] for f in _INTER}

    def one_block(item):
        return score(attrs.evolve(full, **no_inter, **{f: v[:, None] for f, v in item.items()}))

    out = on_diagonal(one_at_a_time(one_block, {f: getattr(full, f) for f in _INTRA}))
    if full.inter_torsion_atoms.shape[1] == 0:
        return out

    no_intra = {
        f: jnp.zeros_like(getattr(full, f)[:, :1])
        if f.endswith("mask")
        else getattr(full, f)[:, :1]
        for f in _INTRA
    }

    def one_torsion(item):
        return score(attrs.evolve(full, **no_intra, **{f: v[:, None] for f, v in item.items()}))

    across = one_at_a_time(one_torsion, {f: getattr(full, f) for f in _INTER})
    return out + scatter(across, state["block_i"], state["block_j"], pose_stack.max_n_blocks)
