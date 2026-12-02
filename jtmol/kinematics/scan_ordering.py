"""Generational scan ordering for a KinForest.

Upstream reference: ``tmol/kinematics/scan_ordering.py``.

tmol partitions the atom-level forest into long depth-first scan paths for a
segmented GPU scan kernel. jtmol groups atoms by breadth-first depth from the
root instead: for a KinForest with the invariant ``parent[i] <= i``, atoms at
depth ``d`` have parents at depth ``d-1``, so every atom in generation ``d``
can be refolded in parallel once generation ``d-1`` is complete. This maps
onto ``jax.lax.scan`` over generations with ``jax.vmap`` over the atoms in a
generation.

:func:`build_padded_gen_layout` converts the flat ``(nodes, gens)`` layout into
``(gen_atoms, gen_valid)`` 2D arrays (padded per generation) that
``jtmol.kinematics.operations.forward_kin`` consumes.

The atom-level KinForest itself is assembled by
:meth:`FoldForest.kinematic_data`, which reproduces tmol's atom tree, frames
and fixed degrees of freedom but numbers the nodes breadth first.
"""

from __future__ import annotations

from typing import Tuple

import jax.numpy as jnp
import numpy as np

from jtmol.kinematics.datatypes import KinematicModuleData, KinForestScanData

_INT = np.int32


def _compute_bfs_depth(parents: np.ndarray) -> np.ndarray:
    """Compute the BFS-depth of every atom from its parent pointers.

    Since the KinForest invariant guarantees ``parent[i] <= i``, a single
    left-to-right linear sweep is enough: every parent is already
    processed by the time its child is visited.
    """
    parents = np.ascontiguousarray(parents, dtype=_INT)
    n = parents.shape[0]
    depth = np.zeros(n, dtype=_INT)
    for i in range(n):
        p = int(parents[i])
        if p == i:
            depth[i] = 0
        else:
            depth[i] = depth[p] + 1
    return depth


def construct_bfs_depth_scan_data(parents: np.ndarray) -> KinForestScanData:
    """Partition atoms by BFS depth from the root(s).

    ``nodes`` lists atoms in generation-major / KFO-minor order and
    ``gens[g]`` is the offset into ``nodes`` where generation ``g`` starts,
    with a final sentinel entry holding ``len(nodes)``. An atom's only data
    dependency is its parent, which lives in an earlier generation, so all
    atoms in one generation can be updated independently.
    """
    depth = _compute_bfs_depth(parents)
    # Stable sort keeps KFO order within a depth.
    order = np.argsort(depth, kind="stable").astype(_INT)
    n_gens = int(depth.max()) + 1 if depth.size else 0
    gens = np.searchsorted(depth[order], np.arange(n_gens + 1)).astype(_INT)
    return KinForestScanData(
        nodes=jnp.asarray(order, dtype=jnp.int32),
        gens=jnp.asarray(gens, dtype=jnp.int32),
    )


def build_padded_gen_layout(nodes: np.ndarray, gens: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a flat ``(nodes, gens)`` scan layout into padded 2D arrays.

    Parameters
    ----------
    nodes : int32[N]
        Atoms listed in generation-major order.
    gens : int32[n_gens + 1]
        Per-generation start offsets into ``nodes``, plus the final sentinel.

    Returns
    -------
    gen_atoms : int32[n_gens, max_gen_size]
        Per-generation atom index array. Padded slots contain ``0`` (a
        safe index that always points to the forest root).
    gen_valid : bool[n_gens, max_gen_size]
        True where ``gen_atoms[g, i]`` is a real atom, False for padding.

    Each step of the ``jax.lax.scan`` over generations pulls the atoms in one
    generation, gathers their parent transforms from the HT buffer, composes,
    and scatters back, with padding masked out so the forest root's HT is
    preserved.
    """
    nodes = np.ascontiguousarray(nodes, dtype=_INT)
    gens = np.ascontiguousarray(gens, dtype=_INT)
    n_gens = int(gens.shape[0]) - 1
    if n_gens <= 0:
        return (
            np.zeros((0, 0), dtype=_INT),
            np.zeros((0, 0), dtype=bool),
        )

    gen_sizes = np.diff(gens).astype(_INT)
    max_gen = int(gen_sizes.max())

    gen_atoms = np.zeros((n_gens, max_gen), dtype=_INT)
    gen_valid = np.zeros((n_gens, max_gen), dtype=bool)
    for g in range(n_gens):
        lo = int(gens[g])
        hi = int(gens[g + 1])
        size = hi - lo
        if size > 0:
            gen_atoms[g, :size] = nodes[lo:hi]
            gen_valid[g, :size] = True
    return gen_atoms, gen_valid


def construct_kin_module_data(fold_forest, pose_stack) -> KinematicModuleData:
    """Build the :class:`KinematicModuleData` of a fold forest and pose stack.

    The atom-level forest and its jump bookkeeping come from
    :meth:`FoldForest.kinematic_data`, and the forward scan groups atoms by
    breadth-first depth.
    """
    kinforest, keep, atom_for_jump, atom_for_root_jump = fold_forest.kinematic_data(pose_stack)
    return KinematicModuleData(
        forest=kinforest,
        scan_data_fw=construct_bfs_depth_scan_data(np.asarray(kinforest.parent, dtype=_INT)),
        keep_atom_fixed=keep,
        pose_stack_atom_for_jump=atom_for_jump,
        pose_stack_atom_for_root_jump=atom_for_root_jump,
    )


__all__ = [
    "construct_bfs_depth_scan_data",
    "construct_kin_module_data",
    "build_padded_gen_layout",
]
