"""Chain deduction for ``PoseStack``.

Upstream reference: ``tmol/io/chain_deduction.py``. Walks the inter-residue
connection graph, marks valid "chain-building" connections (up/down for
polymers, all connections for small molecules), and finds connected
components with ``scipy.sparse.csgraph``. Chain identification is a discrete
labelling task, so it runs in numpy with nothing to JIT.

The API is :func:`chain_inds_for_pose_stack` (upstream name), which returns
an ``int64[n_poses, max_n_blocks]`` labelling.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph


# --------------------------------------------------------------------------- #
# PackedBlockTypes annotation                                                  #
# --------------------------------------------------------------------------- #


def annotate_pbt_w_valid_connection_masks(pbt: Any) -> np.ndarray:
    """Compute the ``(n_types, max_n_conn)`` bool mask of which
    connections count as "within-chain" for chain-detection.

    Polymeric residues only expose their ``up`` and ``down`` connections
    (so a disulfide does not make two cysteines "the same chain").
    Non-polymeric residues expose all their connections.
    """
    mask = np.zeros((pbt.n_types, pbt.max_n_conn), dtype=bool)
    for i, bt in enumerate(pbt.active_block_types):
        if bt.properties.polymer.is_polymer:
            for ind in (bt.up_connection_ind, bt.down_connection_ind):
                if ind >= 0:
                    mask[i, ind] = True
        else:
            mask[i, : len(bt.connections)] = True
    return mask


# --------------------------------------------------------------------------- #
# Chain labelling                                                              #
# --------------------------------------------------------------------------- #


def chain_inds_for_pose_stack(pose_stack: Any) -> np.ndarray:
    """Label each residue by chain, returning ``int64[n_poses, max_n_blocks]``.

    Residues sharing a "chain-building" bond (see
    :func:`annotate_pbt_w_valid_connection_masks`) receive the same
    chain index. Padding residues (``block_type_ind < 0``) are labelled
    ``-1``.
    """

    pbt = pose_stack.packed_block_types
    mask = annotate_pbt_w_valid_connection_masks(pbt)

    bti = np.asarray(pose_stack.block_type_ind)
    n_poses, max_n_blocks = bti.shape
    max_n_conn = pbt.max_n_conn

    irc = np.asarray(pose_stack.inter_residue_connections)
    # irc shape: (n_poses, max_n_blocks, max_n_conn, 2) -- last dim = (other_block, other_conn)

    real_blocks = bti != -1

    # For each (p, b, c): the target block index of the connection,
    # gated by is_valid_conn (polymer up/down or non-polymer wildcard).
    is_valid_conn = np.zeros((n_poses, max_n_blocks, max_n_conn), dtype=bool)
    if np.any(real_blocks):
        safe_bti = np.where(real_blocks, bti, 0)
        is_valid_conn = np.where(
            real_blocks[..., None],
            mask[safe_bti],
            False,
        )

    # Build an edge list (pose*max_n_blocks offsets).
    if max_n_conn == 0 or max_n_blocks == 0:
        labels = np.full((n_poses, max_n_blocks), -1, dtype=np.int64)
        return labels

    conn_target_block = irc[..., 0]  # [P, B, C]

    # Compose edges: forward (src -> tgt) and backward (tgt -> src).
    pose_ind_grid = np.broadcast_to(
        np.arange(n_poses, dtype=np.int64)[:, None, None],
        (n_poses, max_n_blocks, max_n_conn),
    )
    res_ind_grid = np.broadcast_to(
        np.arange(max_n_blocks, dtype=np.int64)[None, :, None],
        (n_poses, max_n_blocks, max_n_conn),
    )
    src_flat_all = pose_ind_grid * max_n_blocks + res_ind_grid
    tgt_flat_all = pose_ind_grid * max_n_blocks + conn_target_block.astype(np.int64)

    is_edge = is_valid_conn & (conn_target_block != -1)
    src_list = src_flat_all[is_edge]
    tgt_list = tgt_flat_all[is_edge]

    # Add the reverse direction for an undirected graph.
    row_idx = np.concatenate([src_list, tgt_list])
    col_idx = np.concatenate([tgt_list, src_list])
    n_nodes = n_poses * max_n_blocks

    if row_idx.size == 0:
        # No bonds at all -- every residue is its own chain.
        labels = np.arange(n_nodes, dtype=np.int64).reshape(n_poses, max_n_blocks)
    else:
        data = np.ones(row_idx.size, dtype=np.int8)
        csr = scipy.sparse.csr_matrix((data, (row_idx, col_idx)), shape=(n_nodes, n_nodes))
        _, components = scipy.sparse.csgraph.connected_components(
            csr, directed=False, return_labels=True
        )
        labels = components.astype(np.int64).reshape(n_poses, max_n_blocks)

    # Re-number per-pose so the first chain of each pose is 0 (not a
    # globally-growing counter). This matches upstream's behaviour of
    # subtracting the min label per pose.
    for p in range(n_poses):
        real = real_blocks[p]
        labels[p, real] = np.unique(labels[p, real], return_inverse=True)[1]
        labels[p, ~real] = -1

    return labels


__all__ = [
    "annotate_pbt_w_valid_connection_masks",
    "chain_inds_for_pose_stack",
]
