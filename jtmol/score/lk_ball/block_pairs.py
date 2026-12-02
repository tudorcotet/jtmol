"""Block-pair energies of the lk_ball term.

Upstream reference: ``lk_ball_pose_score.impl.hh``. The desolvation of a
polar atom by an occluding atom belongs to the pair of blocks the two atoms
are in, whichever of the two is the polar one.
"""

from __future__ import annotations

from typing import Any

import attrs
import jax
import jax.numpy as jnp
import numpy as np

from jtmol.score.scoring_module import (
    atom_blocks,
    neighbour_pairs,
    pad_pairs,
    per_atom_fields,
    scatter,
)

_WATER_FIELDS = (
    "is_donor",
    "is_acceptor",
    "is_polar",
    "B_idx",
    "B0_idx",
    "acc_hybridization",
    "attached_H_idx",
    "attached_H_mask",
    "n_attached_H",
)


def setup(term: Any, pose_stack: Any, skin: float) -> dict[str, Any]:
    dense = term.setup_for_pose_stack(pose_stack)
    is_polar = np.asarray(dense.is_polar)
    is_occluder = np.asarray(dense.is_occluder)
    # All four channels are zero from distance_threshold on. Only ordered
    # pairs (polar atom, occluder) score, so only those are kept.
    directed = []
    for p, (i, j) in enumerate(
        neighbour_pairs(pose_stack.coords, dense.is_real, term.defaults.distance_threshold, skin)
    ):
        i, j = np.concatenate([i, j]), np.concatenate([j, i])
        keep = is_polar[p, i] & is_occluder[p, j]
        directed.append((i[keep], j[keep]))
    i, j, mask = pad_pairs(directed)
    pose = np.arange(i.shape[0])[:, None]
    block, _ = atom_blocks(pose_stack)
    return {
        "base": attrs.evolve(
            dense,
            bonded_path_length=None,
            neighbor_idx=None,
            neighbor_mask=None,
            bpl_neighbor=None,
            edge_i=None,
            edge_j=None,
            edge_bpl=None,
        ),
        "i": jnp.asarray(i),
        "j": jnp.asarray(j),
        "bpl": jnp.asarray(np.asarray(dense.bonded_path_length)[pose, i, j]),
        "mask": jnp.asarray(mask),
        "block_i": jnp.asarray(block[pose, i]),
        "block_j": jnp.asarray(block[pose, j]),
    }


def energies(term: Any, pose_stack: Any, state: dict[str, Any], coords: jax.Array) -> jax.Array:
    n_poses, n_atoms = coords.shape[:2]

    def one_pose(c, fields, i, j, bpl):
        waters = term._place_all_waters(c, *(fields[f] for f in _WATER_FIELDS))

        def one_edge(i, j, bpl):
            return term._score_all_pairs_edges(
                coords=c,
                waters=waters,
                state=fields,
                edge_i=i[None],
                edge_j=j[None],
                edge_bpl=bpl[None],
            )

        return jax.vmap(one_edge, out_axes=-1)(i, j, bpl)

    per_edge = jax.vmap(one_pose, out_axes=1)(
        coords,
        per_atom_fields(state["base"], n_poses, n_atoms),
        state["i"],
        state["j"],
        state["bpl"],
    )
    per_edge = jnp.where(state["mask"], per_edge, 0.0)
    return scatter(per_edge, state["block_i"], state["block_j"], pose_stack.max_n_blocks)
