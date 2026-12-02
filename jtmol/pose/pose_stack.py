"""PoseStack - a batch (stack) of molecular systems, ported to JAX.

Upstream reference: ``tmol/pose/pose_stack.py`` (torch TensorGroup).

jtmol keeps the same public surface but:

* Stores arrays as ``jax.Array`` rather than ``torch.Tensor``.
* Is immutable (``frozen=True``) - JAX pytree semantics require it, and
  upstream's "you may write to ``coords``" contract is replaced by the
  functional "produce a new ``PoseStack`` with updated coords" pattern.
* Registers itself as a pytree via the shared ``pytree_dataclass`` helper
  in :mod:`jtmol.types`, so ``jit``, ``vmap``, ``grad``, and ``scan``
  flow through it transparently.

Upstream's 64-bit companion fields (``*_64``) are left out, because JAX
prefers a single dtype for gather/scatter ops and a cast is cheap. The
exception is ``block_coord_offset64``, kept for upstream compatibility.

Fields:
    packed_block_types: reference to the PackedBlockTypes palette.
    coords: ``float32[n_poses, max_n_atoms_per_pose, 3]``.
    block_coord_offset: ``int32[n_poses, max_n_blocks]`` - atom start
        offset per block within each pose's coords slab.
    block_coord_offset64: ``int64`` copy (useful for some gather ops).
    inter_residue_connections: ``int32[n_poses, max_n_blocks,
        max_n_conn, 2]`` - (other_block, other_conn) pairs; sentinel -1
        means "no connection".
    inter_block_bondsep: ``int32[n_poses, max_n_blocks, max_n_blocks,
        max_n_conn, max_n_conn]`` - chemical-bond path distance between
        every pair of inter-residue connection points.
    block_type_ind: ``int32[n_poses, max_n_blocks]`` - index into
        ``packed_block_types`` for each block (sentinel -1).
    pdb_info: optional PDBInfo for PDB/mmCIF round-trips.
    chain_id: optional ``int32[n_poses, max_n_blocks]`` chain index per
        block, -1 on padding. Constructors in :mod:`jtmol.pose` and
        :mod:`jtmol.io` set it; a stack assembled by hand may leave it None.
    constraint_set: optional :class:`~jtmol.pose.constraint_set.ConstraintSet`
        scored by the ``constraint`` score type.
    split_block_mapping: optional
        :class:`~jtmol.pose.split_block_mapping.SplitBlockMapping` naming the
        blocks that are fragments of one ligand.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import attrs
import jax
import jax.numpy as jnp
import numpy as np

from jtmol.types import as_jnp, pytree_dataclass


def block_coord_offset_from_counts(
    block_type_ind: jax.Array,
    packed_block_types: Any,
) -> jax.Array:
    """Compute ``block_coord_offset`` from block-type indices.

    For each pose, the offset of block ``b`` is the sum of atom counts
    for blocks ``0..b-1``. Padding blocks (``block_type_ind < 0``)
    contribute zero atoms.

    Returns ``int32[n_poses, max_n_blocks]``.
    """

    bti = np.asarray(block_type_ind, dtype=np.int32)
    # Per-block-type atom count, gathered by block_type_ind. Sentinel
    # -1 positions contribute 0: they are clamped to 0 for the gather
    # and then zeroed with a mask.
    n_atoms_per_type = np.asarray(packed_block_types.n_atoms, dtype=np.int32)
    safe_idx = np.where(bti >= 0, bti, 0)
    per_block_counts = np.where(bti >= 0, n_atoms_per_type[safe_idx], 0)

    # Exclusive cumulative sum along the blocks axis gives start offsets.
    # On the host, where no length has to be compiled for.
    cumsum = np.cumsum(per_block_counts, axis=1)
    return as_jnp(cumsum - per_block_counts, dtype=np.int32)


@pytree_dataclass
class PoseStack:
    """A batch (stack) of molecular systems - see module docstring."""

    packed_block_types: Any  # PackedBlockTypes; aux (non-array) leaf.
    coords: jax.Array  # float32[n_poses, max_n_atoms_per_pose, 3]
    block_coord_offset: jax.Array  # int32[n_poses, max_n_blocks]
    block_coord_offset64: jax.Array  # int64[n_poses, max_n_blocks]
    inter_residue_connections: jax.Array  # int32[P, B, C, 2]
    inter_block_bondsep: jax.Array  # int32[P, B, B, C, C]
    block_type_ind: jax.Array  # int32[n_poses, max_n_blocks]
    pdb_info: Optional[Any] = None  # PDBInfo; aux.
    chain_id: Optional[jax.Array] = None  # int32[n_poses, max_n_blocks]
    constraint_set: Optional[Any] = None  # ConstraintSet
    split_block_mapping: Optional[Any] = None  # SplitBlockMapping; aux.

    # ---------------------------------------------------------------
    # Properties
    # ---------------------------------------------------------------

    @property
    def n_poses(self) -> int:
        return int(self.block_type_ind.shape[0])

    @property
    def max_n_blocks(self) -> int:
        return int(self.block_type_ind.shape[1])

    @property
    def max_n_atoms_per_pose(self) -> int:
        """Largest number of atoms packed into any pose's coord slab."""
        return int(self.coords.shape[1])

    # Upstream alias
    @property
    def max_n_pose_atoms(self) -> int:
        return self.max_n_atoms_per_pose

    @property
    def max_n_atoms_per_block(self) -> int:
        """Maximum atom count over all block types in the palette."""
        return int(self.packed_block_types.max_n_atoms)

    # Upstream aliases
    @property
    def max_n_atoms(self) -> int:
        return self.max_n_atoms_per_block

    @property
    def max_n_block_atoms(self) -> int:
        return self.max_n_atoms_per_block

    @property
    def n_res_per_pose(self) -> jax.Array:
        """Per-pose count of non-padding blocks (``block_type_ind >= 0``)."""
        return jnp.sum(self.block_type_ind >= 0, axis=1).astype(jnp.int32)

    @property
    def device(self):
        """Placeholder device - JAX doesn't track device per-pytree.

        Returns the device of a scalar on-backend array so downstream
        code that expects a device handle (e.g. for building new
        arrays) keeps working.
        """
        return jnp.asarray(0).device

    @property
    def n_ats_per_block(self) -> jax.Array:
        """``int32[n_poses, max_n_blocks]`` atoms in each block, 0 on padding."""
        bti = self.block_type_ind
        xp = jnp if isinstance(bti, jax.core.Tracer) else np
        n_atoms, bti = xp.asarray(self.packed_block_types.n_atoms), xp.asarray(bti)
        real = bti >= 0
        return as_jnp(xp.where(real, n_atoms[xp.where(real, bti, 0)], 0))

    @property
    def real_atoms(self) -> jax.Array:
        """``bool[n_poses, max_n_pose_atoms]``, false on a pose's padding."""
        counts = self.n_ats_per_block
        xp = jnp if isinstance(counts, jax.core.Tracer) else np
        n_atoms = xp.sum(xp.asarray(counts), axis=1, keepdims=True)
        return as_jnp(xp.arange(self.max_n_pose_atoms) < n_atoms)

    def expand_coords(self) -> Tuple[jax.Array, jax.Array]:
        """Coordinates as ``[pose, block, block atom, xyz]``, zero where a
        block has no such atom, and the ``[pose, block, block atom]`` mask of
        the atoms that exist."""
        atom = jnp.arange(self.max_n_block_atoms)
        real = atom < self.n_ats_per_block[..., None]
        index = jnp.where(real, self.block_coord_offset[..., None] + atom, 0)
        coords = self.coords[jnp.arange(self.n_poses)[:, None, None], index]
        return jnp.where(real[..., None], coords, 0), real

    def split(self, index: int) -> "PoseStack":
        """One pose as a single-pose stack."""
        return self[index]

    # ---------------------------------------------------------------
    # Slicing / indexing
    # ---------------------------------------------------------------

    def __len__(self) -> int:
        return self.n_poses

    def __getitem__(self, i) -> "PoseStack":
        """Slice along the pose axis. Single-index returns a 1-pose stack."""

        if isinstance(i, (int, np.integer)):
            # Iteration (and np.asarray) stops on IndexError.
            if not -self.n_poses <= i < self.n_poses:
                raise IndexError(f"pose {i} out of range for {self.n_poses} poses")
            i = int(i) % self.n_poses
        sl = slice(int(i), int(i) + 1) if isinstance(i, (int, np.integer)) else i
        pdb_info = self.pdb_info
        if pdb_info is not None:
            rows = sl if isinstance(sl, slice) else np.asarray(sl)
            pdb_info = type(pdb_info)(
                **{
                    name: value[rows]
                    for name, value in attrs.asdict(pdb_info, recurse=False).items()
                }
            )
        constraint_set = self.constraint_set
        if constraint_set is not None:
            from jtmol.pose.constraint_set import ConstraintSet

            poses = np.atleast_1d(np.arange(self.n_poses)[sl])
            constraint_set = ConstraintSet.concatenate(
                [constraint_set.split(int(p)) for p in poses]
            )
        mapping = self.split_block_mapping
        if mapping is not None:
            import dataclasses

            poses = np.atleast_1d(np.arange(self.n_poses)[sl])
            mapping = type(mapping)(
                entries=tuple(
                    dataclasses.replace(e, pose_ind=k)
                    for k, pose in enumerate(poses)
                    for e in mapping.entries
                    if e.pose_ind == pose
                )
            )
        return attrs.evolve(
            self,
            split_block_mapping=mapping,
            coords=self.coords[sl],
            block_coord_offset=self.block_coord_offset[sl],
            block_coord_offset64=self.block_coord_offset64[sl],
            inter_residue_connections=self.inter_residue_connections[sl],
            inter_block_bondsep=self.inter_block_bondsep[sl],
            block_type_ind=self.block_type_ind[sl],
            chain_id=None if self.chain_id is None else self.chain_id[sl],
            pdb_info=pdb_info,
            constraint_set=constraint_set,
        )

    # ---------------------------------------------------------------
    # Copy semantics
    # ---------------------------------------------------------------

    def to(self, device) -> "PoseStack":
        """No-op in JAX - device placement is tracer-driven, not
        attached to pytrees. Returns ``self`` unchanged so upstream
        call sites don't break."""
        return self

    def clone(self) -> "PoseStack":
        """JAX arrays are immutable - ``clone`` returns ``self``.

        Downstream mutation patterns should produce a new PoseStack
        via :meth:`replace` / functional updates instead.
        """
        return self

    def replace(self, **updates) -> "PoseStack":
        """Functional field update helper."""
        return attrs.evolve(self, **updates)

    def get_constraint_set(self) -> Optional[Any]:
        return self.constraint_set

    # ---------------------------------------------------------------
    # Block helpers (mirror the upstream Python-level conveniences)
    # ---------------------------------------------------------------

    def is_real_block(self, pose_ind: int, block_ind: int) -> bool:
        """True if ``(pose_ind, block_ind)`` is a real block, not padding."""
        return bool(self.block_type_ind[pose_ind, block_ind] >= 0)

    def block_type(self, pose_ind: int, block_ind: int):
        """Look up the ``RefinedResidueType``-equivalent block type.

        Delegates to ``packed_block_types.active_block_types``.
        ``is_real_block`` must be True.
        """
        return self.packed_block_types.active_block_types[
            int(self.block_type_ind[pose_ind, block_ind])
        ]

    # ---------------------------------------------------------------
    # Constructors
    # ---------------------------------------------------------------

    @classmethod
    def from_components(
        cls,
        packed_block_types: Any,
        coords: Any,
        block_type_ind: Any,
        inter_residue_connections: Any,
        inter_block_bondsep: Any,
        pdb_info: Optional[Any] = None,
    ) -> "PoseStack":
        """Build a ``PoseStack`` from its raw components.

        ``block_coord_offset`` is computed from per-block atom counts
        via :func:`block_coord_offset_from_counts`.
        """

        coords_j = as_jnp(coords, dtype=jnp.float32)
        bti = as_jnp(block_type_ind, dtype=jnp.int32)
        irc = as_jnp(inter_residue_connections, dtype=jnp.int32)
        ibs = as_jnp(inter_block_bondsep, dtype=jnp.int32)

        bco = block_coord_offset_from_counts(bti, packed_block_types)
        bco64 = as_jnp(np.asarray(bco), dtype=np.int64)

        return cls(
            packed_block_types=packed_block_types,
            coords=coords_j,
            block_coord_offset=bco,
            block_coord_offset64=bco64,
            inter_residue_connections=irc,
            inter_block_bondsep=ibs,
            block_type_ind=bti,
            pdb_info=pdb_info,
        )


__all__ = [
    "PoseStack",
    "block_coord_offset_from_counts",
]
