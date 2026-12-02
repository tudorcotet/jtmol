"""Select a subset of blocks of a PoseStack, or replicate a single pose.

Counterpart of ``tmol.pose._block_selection``.
"""

from __future__ import annotations

from typing import Any, Sequence

import attrs
import jax.numpy as jnp
import numpy as np

from jtmol.pose.pdb_info import PDBInfo


def select_blocks(pose_stack: Any, blocks: Sequence[int]) -> Any:
    """Compact PoseStack holding ``blocks`` (in the given order) of every pose.

    All poses must share one block layout. Connections to omitted blocks are
    cleared and connections between retained blocks are remapped. Chain ids,
    PDB metadata and bond separations are carried over.
    """
    keep = np.asarray(list(blocks), dtype=np.int64)
    bti = np.asarray(pose_stack.block_type_ind)
    if keep.size == 0 or np.any(bti[:, keep] < 0):
        raise ValueError("blocks must be a non-empty set present in every pose")
    new_types = bti[:, keep]
    if not np.all(new_types == new_types[:1]):
        raise ValueError("selecting blocks requires a homogeneous block layout")

    old_to_new = np.full(pose_stack.max_n_blocks, -1, dtype=np.int64)
    old_to_new[keep] = np.arange(keep.size)
    connections = np.asarray(pose_stack.inter_residue_connections)[:, keep].copy()
    partners = connections[..., 0]
    mapped = np.where(partners >= 0, old_to_new[np.where(partners >= 0, partners, 0)], -1)
    connections[mapped < 0] = -1
    connections[..., 0] = mapped

    n_atoms = np.asarray(pose_stack.packed_block_types.n_atoms)[new_types[0]]
    offsets = np.concatenate([[0], np.cumsum(n_atoms)[:-1]]).astype(np.int32)
    old_offsets = np.asarray(pose_stack.block_coord_offset)[0]
    atoms = np.concatenate([old_offsets[b] + np.arange(n) for b, n in zip(keep, n_atoms)])

    pdb_info = pose_stack.pdb_info
    if pdb_info is not None:
        pdb_info = PDBInfo(
            residue_labels=pdb_info.residue_labels[:, keep].copy(),
            residue_insertion_codes=pdb_info.residue_insertion_codes[:, keep].copy(),
            chain_labels=pdb_info.chain_labels[:, keep].copy(),
            atom_occupancy=pdb_info.atom_occupancy[:, atoms].copy(),
            atom_b_factor=pdb_info.atom_b_factor[:, atoms].copy(),
        )
    offsets = np.broadcast_to(offsets, new_types.shape)
    bondsep = np.asarray(pose_stack.inter_block_bondsep)[:, keep[:, None], keep[None, :]]
    return attrs.evolve(
        pose_stack,
        coords=jnp.asarray(pose_stack.coords)[:, atoms],
        block_coord_offset=jnp.asarray(offsets, dtype=jnp.int32),
        block_coord_offset64=jnp.asarray(offsets, dtype=jnp.int64),
        inter_residue_connections=jnp.asarray(connections, dtype=jnp.int32),
        inter_block_bondsep=jnp.asarray(bondsep),
        block_type_ind=jnp.asarray(new_types, dtype=jnp.int32),
        chain_id=(
            None if pose_stack.chain_id is None else jnp.asarray(pose_stack.chain_id)[:, keep]
        ),
        pdb_info=pdb_info,
    )


def repeat_pose_stack(pose_stack: Any, n_poses: int) -> Any:
    """A PoseStack of ``n_poses`` independent copies of a single pose."""
    if pose_stack.n_poses != 1:
        raise ValueError("only a single reference pose can be replicated")
    arrays = {
        f.name: jnp.repeat(getattr(pose_stack, f.name), n_poses, axis=0)
        for f in attrs.fields(type(pose_stack))
        if f.name not in ("packed_block_types", "pdb_info")
        and getattr(pose_stack, f.name) is not None
    }
    pdb_info = pose_stack.pdb_info
    if pdb_info is not None:
        pdb_info = PDBInfo(
            **{
                name: np.repeat(value, n_poses, axis=0)
                for name, value in attrs.asdict(pdb_info, recurse=False).items()
            }
        )
    return attrs.evolve(pose_stack, pdb_info=pdb_info, **arrays)


__all__ = ["repeat_pose_stack", "select_blocks"]
