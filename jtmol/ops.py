"""Reductions of block-pair energies to one value per residue.

Upstream reference: :mod:`tmol.ops._score_utils`. Both functions take the
tensor returned by
:meth:`jtmol.score.ScoreFunction.render_block_pair_scoring_module`.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from jtmol.score.score_types import ScoreType


def per_residue_block_pair_energies(block_pair_scores: jax.Array) -> jax.Array:
    """Reduce block-pair scores to one energy per residue.

    Each off-diagonal entry is split evenly between its two residues, so the
    per-residue energies sum to the same total as the pairs. ``[n_poses,
    n_blocks, n_blocks]`` gives ``[n_poses, n_blocks]``; a leading score-type
    axis passes through.
    """
    # In the symmetrized tensor the diagonal is doubled, so halving the row
    # sums keeps a block's own energy whole and gives it half of each pair.
    both = block_pair_scores + jnp.swapaxes(block_pair_scores, -2, -1)
    return 0.5 * both.sum(axis=-1)


def block_energies(
    score_function: Any,
    pose_stack: Any,
    score_type: ScoreType,
    pose: int,
    blocks: list[int],
) -> list[float]:
    """Weighted energy of one score type involving each of ``blocks``.

    Each value is the block's row plus its column of the block-pair matrix:
    every interaction the block takes part in, itself included, counted once.
    """
    scorer = score_function.render_block_pair_scoring_module(pose_stack)
    scores = scorer(pose_stack.coords, sum_terms=False)
    pair = scores[score_function.all_score_types().index(score_type), pose]
    return [float(pair[b].sum() + pair[:, b].sum() - pair[b, b]) for b in blocks]


__all__ = ["block_energies", "per_residue_block_pair_energies"]
