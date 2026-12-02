"""Helpers that attach constraints to a pose stack.

Port of ``tmol/score/constraint/_utility.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from jtmol.pose.constraint_set import ConstraintSet
from jtmol.score.constraint.constraint_energy_term import ConstraintEnergyTerm


def _ca_atoms(pose_stack: Any, pose: int, blocks) -> np.ndarray:
    """``[block, CA atom index]`` rows for the blocks that have a CA atom."""
    rows = [
        (block, pose_stack.block_type(pose, block).atom_to_idx["CA"])
        for block in blocks
        if "CA" in pose_stack.block_type(pose, block).atom_to_idx
    ]
    return np.asarray(rows, dtype=np.int32).reshape(-1, 2)


def _with_constraints(pose_stack: Any, fn, atoms, params) -> Any:
    constraint_set = pose_stack.constraint_set
    if constraint_set is None:
        constraint_set = ConstraintSet.create_empty(pose_stack.n_poses)
    return pose_stack.replace(constraint_set=constraint_set.add_constraints(fn, atoms, params))


def constrain_closest_interchain_ca_pair(
    pose_stack: Any, chain_a: str, chain_b: str, *, std_dev: float = 0.5
) -> Any:
    """Restrain the closest CA-CA pair between two chains to its current distance.

    For each pose, finds the residue of ``chain_a`` and the residue of
    ``chain_b`` whose CA atoms are closest and adds a harmonic distance
    constraint at their current distance. Chains are named by
    ``pose_stack.pdb_info.chain_labels``.

    Raises ValueError for a pose where either chain has no residue with a CA.
    """
    coords = np.asarray(pose_stack.coords)
    offset = np.asarray(pose_stack.block_coord_offset)
    real = np.asarray(pose_stack.block_type_ind) >= 0
    atoms = np.zeros((pose_stack.n_poses, 2, 3), dtype=np.int32)
    params = np.zeros((pose_stack.n_poses, 2), dtype=np.float32)
    for pose in range(pose_stack.n_poses):
        labels = list(pose_stack.pdb_info.chain_labels[pose])
        ca_a, ca_b = (
            _ca_atoms(
                pose_stack,
                pose,
                [b for b, label in enumerate(labels) if label == chain and real[pose, b]],
            )
            for chain in (chain_a, chain_b)
        )
        if not len(ca_a) or not len(ca_b):
            raise ValueError(
                f"pose {pose}: chain {chain_a!r} or {chain_b!r} has no residue with a CA atom"
            )
        xyz_a = coords[pose, offset[pose, ca_a[:, 0]] + ca_a[:, 1]]
        xyz_b = coords[pose, offset[pose, ca_b[:, 0]] + ca_b[:, 1]]
        distance = np.linalg.norm(xyz_a[:, None] - xyz_b[None], axis=-1)
        i, j = np.unravel_index(np.argmin(distance), distance.shape)
        atoms[pose, 0] = (pose, *ca_a[i])
        atoms[pose, 1] = (pose, *ca_b[j])
        params[pose] = (distance[i, j], std_dev)
    return _with_constraints(pose_stack, ConstraintEnergyTerm.harmonic, atoms, params)


def constrain_all_ca(pose_stack: Any) -> Any:
    """Tether every CA atom to its current position, standard deviation 0.5 A."""
    coords = np.asarray(pose_stack.coords)
    offset = np.asarray(pose_stack.block_coord_offset)
    real = np.asarray(pose_stack.block_type_ind) >= 0
    atoms = np.concatenate(
        [
            np.insert(_ca_atoms(pose_stack, pose, np.nonzero(real[pose])[0]), 0, pose, axis=1)
            for pose in range(pose_stack.n_poses)
        ]
    )
    params = np.zeros((len(atoms), 5), dtype=np.float32)
    params[:, 1:4] = coords[atoms[:, 0], offset[atoms[:, 0], atoms[:, 1]] + atoms[:, 2]]
    params[:, 4] = 0.5
    return _with_constraints(
        pose_stack, ConstraintEnergyTerm.harmonic_coordinate, atoms[:, None, :], params
    )


def create_mainchain_coordinate_constraints(pose_stack: Any) -> Any:
    """Tether every declared polymer mainchain atom to its current position.

    Adds one ``harmonic_coordinate`` constraint per atom with a standard
    deviation of 0.5 A, the value Rosetta's FastRelax uses, and returns the
    pose stack carrying the extended constraint set.
    """
    pbt = pose_stack.packed_block_types
    mainchain = [
        [bt.atom_to_idx[name] for name in bt.properties.polymer.mainchain_atoms or ()]
        for bt in pbt.active_block_types
    ]
    block_type_ind = np.asarray(pose_stack.block_type_ind)
    offset = np.asarray(pose_stack.block_coord_offset)
    coords = np.asarray(pose_stack.coords)

    atoms = [
        (pose, block, atom)
        for pose, block in zip(*np.nonzero(block_type_ind >= 0))
        for atom in mainchain[block_type_ind[pose, block]]
    ]
    atoms = np.asarray(atoms, dtype=np.int32).reshape(-1, 3)
    params = np.zeros((len(atoms), 5), dtype=np.float32)
    params[:, 1:4] = coords[atoms[:, 0], offset[atoms[:, 0], atoms[:, 1]] + atoms[:, 2]]
    params[:, 4] = 0.5

    return _with_constraints(
        pose_stack, ConstraintEnergyTerm.harmonic_coordinate, atoms[:, None, :], params
    )


__all__ = [
    "constrain_all_ca",
    "constrain_closest_interchain_ca_pair",
    "create_mainchain_coordinate_constraints",
]
