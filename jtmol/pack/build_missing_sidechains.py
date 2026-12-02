"""Rebuild incomplete side chains and place hydrogens with the packer.

Ported from ``tmol.pack._build_missing_sidechains``.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from jtmol.pack.packer import pack_rotamers
from jtmol.pack.packer_task import PackerPalette, PackerTask
from jtmol.pack.rotamer import FixedAAChiSampler, OptHSampler


def build_missing_sidechains(
    pose_stack: Any,
    sfxn: Any,
    dunbrack_sampler: Any,
    block_has_missing_atoms: np.ndarray,
    no_optH: bool = False,
    seed: Optional[int] = None,
) -> Any:
    """Pack once, with a sampler chosen per block.

    * A block with missing heavy atoms gets Dunbrack rotamers, or the fixed
      conformer of a residue with no heavy-atom chi. Its input conformation
      is incomplete and is not offered.
    * A complete block the :class:`OptHSampler` covers keeps its heavy atoms
      and samples proton chi, amide and ring flips and histidine tautomers.
    * Every other block is frozen.

    With ``no_optH`` only the blocks with missing heavy atoms are packed.

    Args:
        pose_stack: poses to complete; atoms to be rebuilt may hold NaN.
        sfxn: score function that ranks the conformers.
        dunbrack_sampler: a :class:`~jtmol.pack.rotamer.DunbrackChiSampler`.
        block_has_missing_atoms: ``bool[n_poses, max_n_blocks]``.
        no_optH: leave the hydrogens of complete blocks where they are.
        seed: annealer seed, as for :func:`~jtmol.pack.packer.pack_rotamers`.
    """
    missing = np.asarray(block_has_missing_atoms, dtype=bool)
    task = PackerTask(pose_stack, PackerPalette())
    task.restrict_to_repacking()
    if missing.any():
        task.add_conformer_sampler_by_block_mask(dunbrack_sampler, missing)
        task.add_conformer_sampler_by_block_mask(FixedAAChiSampler(), missing)
    if no_optH:
        if not missing.any():
            return pose_stack  # nothing to pack
        task.disable_packing_by_block_mask(~missing)
    else:
        opth = OptHSampler()
        bti = np.asarray(pose_stack.block_type_ind)
        covered = np.array(
            [
                opth.defines_rotamers_for_rt(bt)
                for bt in pose_stack.packed_block_types.active_block_types
            ],
            dtype=bool,
        )
        complete = ~missing & (bti >= 0)
        opth_blocks = complete & covered[np.maximum(bti, 0)]
        if not (missing.any() or opth_blocks.any()):
            return pose_stack  # nothing to pack
        task.add_conformer_sampler_by_block_mask(opth, opth_blocks)
        # A complete block with nothing to sample would otherwise be a
        # one-rotamer packing position.
        task.disable_packing_by_block_mask(complete & ~opth_blocks)
    return pack_rotamers(pose_stack, sfxn, task, seed=seed)


__all__ = ["build_missing_sidechains"]
