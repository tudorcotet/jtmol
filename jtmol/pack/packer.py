"""Rotamer packing and sequence design: :func:`pack_rotamers`.

Ported from ``tmol.pack._pack_rotamers``. The stages are

1. build every rotamer the task allows (:mod:`jtmol.pack.rotamer`);
2. score them with the full score function (:mod:`jtmol.pack.rotamer_scoring`);
3. build each pose's interaction graph and anneal (:mod:`jtmol.pack.annealer`);
4. write the best assignment into a new pose stack, whose block types differ
   from the input wherever the task allowed design and another type won.
"""

from __future__ import annotations

import time
from typing import Any, Optional

import attrs
import jax
import numpy as np

from jtmol.pack import site_tiles
from jtmol.pack.annealer import (
    DEFAULT_ANNEAL_TRAJECTORIES,
    build_energy_tables,
    energy_tables_of_pose,
    run_simulated_annealing,
)
from jtmol.pack.padding import padded_size
from jtmol.pack.packer_task import PackerPalette, PackerTask, SetPackerTask
from jtmol.pack.rotamer import (
    FixedAAChiSampler,
    IncludeCurrentSampler,
    build_rotamers,
    create_dunbrack_sampler_from_database,
)
from jtmol.pack.rotamer_scoring import packer_energies
from jtmol.pose.pdb_info import DEFAULT_ATOM_B_FACTOR, DEFAULT_ATOM_OCCUPANCY
from jtmol.pose.pose_stack import PoseStack


def repack_operation(param_db: Any):
    """A task operation that repacks every residue.

    The returned callable restricts a task to repacking and enables Dunbrack
    rotamers, the fixed conformer of residues with no heavy-atom chi, and the
    input conformation. The samplers are built once and shared by every task
    it is applied to.
    """
    samplers = (
        create_dunbrack_sampler_from_database(param_db),
        FixedAAChiSampler(),
        IncludeCurrentSampler(),
    )

    def operation(task: PackerTask) -> None:
        task.restrict_to_repacking()
        for sampler in samplers:
            task.add_conformer_sampler(sampler)

    return operation


def default_repack_task(pose_stack: Any, param_db: Any) -> PackerTask:
    """Repack every residue: Dunbrack rotamers plus the input conformation."""
    task = PackerTask(pose_stack, PackerPalette())
    repack_operation(param_db)(task)
    return task


def impose_rotamers(pose_stack: Any, rs: Any, rot_for_block: np.ndarray) -> PoseStack:
    """A new pose stack with rotamer ``rot_for_block[pose, block]`` at each real block.

    Connections between blocks and their bond separations are those of the
    input: the packer cannot change them.
    """
    pbt = pose_stack.packed_block_types
    n_poses, n_blocks = rot_for_block.shape
    real = rot_for_block >= 0
    safe = np.where(real, rot_for_block, 0)
    types = np.where(real, rs.block_type_ind_for_rot[safe], -1)
    n_atoms = np.where(real, np.asarray(pbt.n_atoms)[np.maximum(types, 0)], 0)
    offsets = np.cumsum(n_atoms, axis=1) - n_atoms
    coords = np.zeros((n_poses, int(n_atoms.sum(axis=1).max()), 3), dtype=np.float32)
    flat_n = n_atoms.reshape(-1)
    owner = np.repeat(np.arange(n_poses * n_blocks), flat_n)
    atom = np.arange(owner.shape[0]) - np.repeat(np.cumsum(flat_n) - flat_n, flat_n)
    chosen = np.zeros(padded_size("blocks", safe.size, 32), dtype=np.int32)
    chosen[: safe.size] = safe.reshape(-1)
    xyz = np.asarray(_rows(rs.padded(pbt.max_n_atoms)[0], chosen))
    coords[owner // n_blocks, offsets.reshape(-1)[owner] + atom] = xyz[owner, atom]

    # Atoms of a block that keeps its type keep their occupancy and B-factor;
    # a block of a new type takes the defaults, as upstream's does.
    pdb_info = pose_stack.pdb_info
    old_types = np.asarray(pose_stack.block_type_ind)
    if pdb_info is not None and (types != old_types).any():
        kept = (types == old_types).reshape(-1)[owner]
        pose, new_atom = owner // n_blocks, offsets.reshape(-1)[owner] + atom
        old_atom = np.asarray(pose_stack.block_coord_offset).reshape(-1)[owner] + atom
        per_atom = {}
        for name, default in (
            ("atom_occupancy", DEFAULT_ATOM_OCCUPANCY),
            ("atom_b_factor", DEFAULT_ATOM_B_FACTOR),
        ):
            values = np.zeros(coords.shape[:2], dtype=np.float32)
            values[pose, new_atom] = default
            values[pose[kept], new_atom[kept]] = getattr(pdb_info, name)[pose[kept], old_atom[kept]]
            per_atom[name] = values
        pdb_info = attrs.evolve(pdb_info, **per_atom)

    # ``replace`` keeps every other field of the input stack as it is.
    coords, types, offset, offset64 = jax.device_put(
        (coords, types.astype(np.int32), offsets.astype(np.int32), offsets.astype(np.int64))
    )
    return pose_stack.replace(
        coords=coords,
        block_type_ind=types,
        block_coord_offset=offset,
        block_coord_offset64=offset64,
        pdb_info=pdb_info,
    )


@jax.jit
def _rows(x, at):
    return x[at]


def pack_rotamers(
    pose_stack: Any,
    sfxn: Any,
    task: Optional[PackerTask] = None,
    verbose: bool = False,
    seed: Optional[int] = None,
    n_anneal_trajectories: int = DEFAULT_ANNEAL_TRAJECTORIES,
) -> PoseStack:
    """Optimize side-chain conformers, and identities where the task allows.

    Args:
        pose_stack: poses whose task-enabled blocks are packed.
        sfxn: score function that ranks rotamer assignments.
        task: allowed block types, conformer samplers and packable blocks.
            Without one, every residue is repacked with Dunbrack rotamers
            and its input conformation.
        verbose: print stage timings.
        seed: seed for the annealer. Pose ``p`` of the stack anneals with
            ``seed + p``; the same seed gives the same result, whatever JAX's
            ``jax_threefry_partitionable`` is. ``None`` draws fresh seeds.
        n_anneal_trajectories: high-temperature annealing trajectories per
            pose; at least 4.

    Raises:
        ValueError: a coordinate of a rotamer is not finite, or one pose has
            2^31 pair energies or more.

    Returns:
        A new pose stack holding the lowest-energy assignment found for each
        pose. The input is not modified. A repacked histidine may come back
        as its other tautomer, which is another block type with the same
        three-letter name.

    Upstream requires ``task`` and takes an ``anneal_device``; here the task
    has a default and there is one device.
    """
    t0 = time.perf_counter()
    if task is None:
        task = default_repack_task(pose_stack, sfxn.param_db)
    set_task = SetPackerTask.from_packer_task(task)
    rs = build_rotamers(pose_stack, set_task)
    t1 = time.perf_counter()
    # Two blocks with one rotamer each have nothing to choose between.
    e1, edges, rest = packer_energies(sfxn, pose_stack, rs, skip_fixed_pairs=True)
    if rest.nnz:
        edges = site_tiles.with_sparse(rs, edges, rest)
    sparse_e2 = site_tiles.to_sparse(rs, edges) if set_task.bump_check else None
    t2 = time.perf_counter()

    rot_for_block = np.full(rs.n_rots_for_block.shape, -1, dtype=np.int64)
    for pose in range(rs.n_rots_for_pose.shape[0]):
        start, n = int(rs.rot_offset_for_pose[pose]), int(rs.n_rots_for_pose[pose])
        if n == 0:
            continue
        if set_task.bump_check:
            e1 = np.asarray(e1)
            sl = slice(start, start + n)
            tables, fixed = build_energy_tables(
                rs.block_ind_for_rot[sl], e1[sl], sparse_e2[sl][:, sl], bump_check=True
            )
        else:
            tables, fixed = energy_tables_of_pose(rs, pose, e1, edges)
        blocks = np.nonzero(fixed >= 0)[0]
        rot_for_block[pose, blocks] = start + fixed[blocks]
        if tables.n_res:
            _, assignments = run_simulated_annealing(
                tables,
                seed=None if seed is None else seed + pose,
                n_trajectories=n_anneal_trajectories,
            )
            rot_for_block[pose, tables.res_to_block] = (
                start + tables.rot_to_orig_rot[tables.rot_offset_for_res + assignments[0]]
            )
    t3 = time.perf_counter()
    new_pose_stack = impose_rotamers(pose_stack, rs, rot_for_block)
    if verbose:
        print(
            f"pack_rotamers {time.perf_counter() - t0:.2f}s: {rs.n_rotamers_total} rotamers,"
            f" build {t1 - t0:.2f}s, energies {t2 - t1:.2f}s, anneal {t3 - t2:.2f}s"
        )
    return new_pose_stack


__all__ = ["default_repack_task", "impose_rotamers", "pack_rotamers", "repack_operation"]
