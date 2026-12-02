"""Change residue identities through the packer.

Ported from ``tmol.pack._mutate``.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from jtmol.chemical.constants import one2three
from jtmol.pack.packer import pack_rotamers
from jtmol.pack.packer_task import PackerPalette, PackerTask
from jtmol.pack.rotamer import (
    FixedAAChiSampler,
    IncludeCurrentSampler,
    create_dunbrack_sampler_from_database,
)


def _mutate_blocks(pose_stack, pose_index, name3_by_block, score_function, param_db, seed):
    """Design the given blocks of one pose to the given three-letter identities.

    Every other block, and every other pose of the stack, is frozen at its
    input conformation.
    """
    if score_function is None:
        from jtmol.score import beta2016_score_function

        score_function = beta2016_score_function()
    target = np.zeros((pose_stack.n_poses, pose_stack.max_n_blocks), dtype=bool)
    target[pose_index, list(name3_by_block)] = True

    task = PackerTask(pose_stack, PackerPalette())
    task.disable_packing_by_block_mask(~target)
    for block, name3 in name3_by_block.items():
        single = np.zeros_like(target)
        single[pose_index, block] = True
        task.restrict_absent_name3s({name3}, single)
    task.add_conformer_sampler(
        create_dunbrack_sampler_from_database(param_db or score_function.param_db)
    )
    task.add_conformer_sampler(FixedAAChiSampler())
    task.add_conformer_sampler(IncludeCurrentSampler())
    return pack_rotamers(pose_stack, score_function, task, seed=seed)


def mutate_residue(
    pose_stack: Any,
    pose_index: int,
    block: int,
    new_identity: str,
    score_function: Optional[Any] = None,
    *,
    param_db: Optional[Any] = None,
    seed: Optional[int] = None,
) -> Any:
    """Change one block's residue identity.

    The block's allowed types are narrowed to those named ``new_identity``
    (a three-letter code) and its conformation is chosen by the packer from
    the Dunbrack library. Every other block, and every other pose of the
    stack, keeps its coordinates exactly. The input is not modified.

    Args:
        pose_stack: the pose stack to mutate.
        pose_index: which pose of the stack.
        block: block index to change.
        new_identity: three-letter code of the requested residue type.
        score_function: defaults to beta2016.
        param_db: database for the Dunbrack sampler; defaults to the score
            function's.
        seed: packer seed, as for :func:`~jtmol.pack.pack_rotamers`.
    """
    return _mutate_blocks(
        pose_stack, pose_index, {int(block): new_identity}, score_function, param_db, seed
    )


def mutate_to_sequence(
    pose_stack: Any,
    pose_index: int,
    sequence: str,
    score_function: Optional[Any] = None,
    *,
    param_db: Optional[Any] = None,
    seed: Optional[int] = None,
) -> Any:
    """Mutate every real block of one pose whose identity differs from ``sequence``.

    ``sequence`` has one letter per real block of the pose, in block order.
    Positions that already match are left untouched; all the others are
    redesigned in one packing run. With nothing to change the input stack
    itself is returned. The other arguments are those of
    :func:`mutate_residue`.
    """
    bts = pose_stack.packed_block_types.active_block_types
    block_types = np.asarray(pose_stack.block_type_ind)[pose_index]
    real_blocks = np.nonzero(block_types >= 0)[0].tolist()
    if len(sequence) != len(real_blocks):
        raise ValueError(
            f"sequence has {len(sequence)} residues but pose {pose_index} has "
            f"{len(real_blocks)} real blocks"
        )
    name3_by_block = {}
    for block, letter in zip(real_blocks, sequence):
        name3 = one2three.get(letter)
        if name3 is None:
            raise ValueError(f"{letter!r} is not a valid one-letter amino acid code")
        if name3 != bts[block_types[block]].name3:
            name3_by_block[block] = name3
    if not name3_by_block:
        return pose_stack
    return _mutate_blocks(pose_stack, pose_index, name3_by_block, score_function, param_db, seed)


__all__ = ["mutate_residue", "mutate_to_sequence"]
