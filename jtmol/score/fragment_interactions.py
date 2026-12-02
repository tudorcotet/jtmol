"""Per-fragment interaction energies of fragmented ligands.

Port of tmol 1.0's ``tmol/score/_fragment_interactions.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class FragmentInteractionScores:
    """Per-fragment interactions with an explicitly selected partner."""

    scores: jax.Array
    mapping: tuple


def calculate_fragment_interactions(
    pose_stack: Any,
    partner_mask: Any,
    sfxn: Any,
    mapping: Optional[Any] = None,
    sum_terms: bool = False,
) -> FragmentInteractionScores:
    """Return each ligand fragment's interaction with ``partner_mask``.

    The connected multi-block pose is scored once. Fragment-fragment entries
    remain in the block-pair matrix and are not assigned to either fragment.
    ``sfxn`` must use the same ligand-extended parameter database as
    ``pose_stack``.

    Args:
        pose_stack: Connected poses with identical fragment block layouts.
        partner_mask: Partner blocks shaped ``[n_poses, max_n_blocks]``. The
            mask must exclude every ligand fragment block.
        sfxn: Score function built from the pose's parameter database.
        mapping: Optional split-block mapping. By default the mapping attached
            to ``pose_stack`` is used.
        sum_terms: Sum the score-term dimension when true.

    Returns:
        Fragment scores shaped ``[n_terms, n_poses, n_fragments]``, or
        ``[n_poses, n_fragments]`` when ``sum_terms`` is true, plus the
        pose-zero mapping entries that define the fragment columns.

    Raises:
        TypeError: If ``partner_mask`` is not Boolean.
        ValueError: If the mask, score function, or mapping is incompatible
            with the poses.
    """
    if mapping is None:
        mapping = pose_stack.split_block_mapping
    if mapping is None:
        raise ValueError("No split-block mapping was supplied or attached to the pose")
    partner_mask = np.asarray(partner_mask)
    n_poses, max_n_blocks = pose_stack.block_type_ind.shape
    if partner_mask.shape != (n_poses, max_n_blocks):
        raise ValueError(
            f"partner_mask must have shape [n_poses, max_n_blocks]; got {tuple(partner_mask.shape)}"
        )
    if partner_mask.dtype != np.bool_:
        raise TypeError("partner_mask must be a boolean array")
    if sfxn is None:
        raise ValueError("sfxn is required and must use the ligand-extended parameter database")

    by_pose = [[] for _ in range(n_poses)]
    for entry in mapping.entries:
        if not (0 <= entry.pose_ind < n_poses and 0 <= entry.block_ind < max_n_blocks):
            raise ValueError(
                "Fragment mapping entry is outside the pose stack: "
                f"pose {entry.pose_ind}, block {entry.block_ind}"
            )
        by_pose[entry.pose_ind].append(entry)
    records = tuple(sorted(by_pose[0], key=lambda entry: entry.block_ind))
    if not records:
        raise ValueError("split_block_mapping has no entries for pose 0")
    columns = [entry.block_ind for entry in records]
    for entries in by_pose:
        blocks = [entry.block_ind for entry in entries]
        if len(set(blocks)) != len(blocks):
            raise ValueError("Fragment mapping contains duplicate columns in one pose")
        if set(blocks) != set(columns):
            raise ValueError("Fragment mappings must use identical block topology in every pose")
    if partner_mask[:, columns].any():
        raise ValueError("partner_mask must not include ligand fragment blocks")

    scorer = sfxn.render_block_pair_scoring_module(pose_stack, interaction_only=True)
    pairs = scorer(pose_stack.coords, sum_terms=False)
    fragments = jnp.asarray(columns)
    # both orientations of the block-pair matrix
    selected = pairs[:, :, fragments, :] + jnp.swapaxes(pairs[:, :, :, fragments], -1, -2)
    result = jnp.einsum("tpfb,pb->tpf", selected, jnp.asarray(partner_mask, pairs.dtype))
    if sum_terms:
        result = result.sum(axis=0)
    return FragmentInteractionScores(scores=result, mapping=records)
