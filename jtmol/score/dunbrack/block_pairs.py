"""Block-pair energies of the Dunbrack term.

Upstream reference: ``dunbrack_pose_score.impl.hh``. The three energies of a
residue go on the diagonal, although phi and psi reach into the neighbours.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from jtmol.score.dunbrack.dunbrack_energy_term import _score_single_residue
from jtmol.score.scoring_module import on_diagonal


def setup(term: Any, pose_stack: Any, skin: float) -> Any:
    return term.setup_for_pose_stack(pose_stack)


def energies(term: Any, pose_stack: Any, state: Any, coords: jax.Array) -> jax.Array:
    n_poses, n_blocks = pose_stack.block_type_ind.shape
    if state.empty:
        return jnp.zeros((3, n_poses, n_blocks, n_blocks), dtype=coords.dtype)
    pbt = pose_stack.packed_block_types
    dihedrals, valid = term._compute_all_dihedrals(
        coords,
        pose_stack.block_type_ind,
        pose_stack.block_coord_offset,
        pose_stack.inter_residue_connections,
        pbt.conn_atoms,
        pbt.atom_is_real,
        state.dihedral_uaids,
        state.mirror_per_type,
    )
    per_residue = jax.vmap(
        jax.vmap(_score_single_residue, in_axes=(0, 0, 0, None)),
        in_axes=(0, 0, 0, None),
    )(dihedrals, valid, pose_stack.block_type_ind, state)
    return on_diagonal(jnp.stack(per_residue))
