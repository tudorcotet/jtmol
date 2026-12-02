"""Block-pair energies of the backbone-torsion term (rama, omega).

Upstream reference: ``backbone_torsion_pose_score.impl.hh``. The rama and
omega energies of a residue belong to the pair made of the residue and the
block across its upper connection. The lower neighbour, which phi also
depends on, is not part of the pair.
"""

from __future__ import annotations

from typing import Any

import attrs
import jax
import jax.numpy as jnp
import numpy as np

from jtmol.score.backbone_torsion.backbone_torsion_energy_term import (
    _connection_index,
)
from jtmol.score.scoring_module import one_at_a_time, scatter

_PER_RESIDUE = (
    "phi_atom_idx",
    "psi_atom_idx",
    "omega_atom_idx",
    "aa_rama_idx",
    "aa_omega_idx",
    "mirror",
)


def setup(term: Any, pose_stack: Any, skin: float) -> dict[str, Any]:
    bti = np.asarray(pose_stack.block_type_ind)
    connections = np.asarray(pose_stack.inter_residue_connections)
    up_conn = np.array(
        [_connection_index(bt, "up") for bt in pose_stack.packed_block_types.active_block_types]
    )[np.maximum(bti, 0)]
    block = np.broadcast_to(np.arange(bti.shape[1]), bti.shape)
    upper = np.take_along_axis(connections[..., 0], np.maximum(up_conn, 0)[..., None], axis=2)[
        ..., 0
    ]
    # A residue without an upper neighbour scores zero; park it on the diagonal.
    upper = np.where((bti >= 0) & (up_conn >= 0) & (upper >= 0), upper, block)
    return {
        "state": term.setup_for_pose_stack(pose_stack),
        "block": jnp.asarray(block, dtype=jnp.int32),
        "upper": jnp.asarray(upper, dtype=jnp.int32),
    }


def energies(term: Any, pose_stack: Any, state: dict[str, Any], coords: jax.Array) -> jax.Array:
    full = state["state"]
    types = term.score_types_provided()

    def one(item):
        sub = attrs.evolve(full, **{f: v[:, None] for f, v in zip(_PER_RESIDUE, item)})
        out = term(pose_stack, sub, coords_override=coords)
        return jnp.stack([out[st] for st in types])

    per_residue = one_at_a_time(one, tuple(getattr(full, f) for f in _PER_RESIDUE))
    return scatter(per_residue, state["block"], state["upper"], pose_stack.max_n_blocks)
