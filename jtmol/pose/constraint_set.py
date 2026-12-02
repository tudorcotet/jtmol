"""Batched geometric constraints carried by a :class:`PoseStack`.

Port of ``tmol/pose/_constraint_set.py``. A constraint names up to four atoms
as ``(pose, block, atom)`` triples, a row of parameters and a scoring
function. The set is immutable; :meth:`ConstraintSet.add_constraints` returns
a new one.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import attrs
import numpy as np

from jtmol.types import pytree_dataclass

# (coords [n, 4, 3], params [n, n_params]) -> score [n]
ConstraintFunction = Callable[[Any, Any], Any]


# eq=False: a set is compared and hashed by identity, which is what lets a
# PoseStack carrying one serve as static data under jit.
@pytree_dataclass
@attrs.define(frozen=True, slots=False, eq=False)
class ConstraintSet:
    """Immutable batched constraints and their array storage.

    Fields:
        n_poses: number of poses in the stack the set belongs to.
        constraint_function_inds: ``int32[n]`` index into
            ``constraint_functions``.
        constraint_atoms: ``int32[n, 4, 3]`` ``(pose, block, atom)`` per atom
            slot. Unused slots hold -1, except the last slot, which repeats
            the last real atom.
        constraint_params: ``float32[n, n_params]``, zero-padded on the right.
        constraint_num_unique_blocks: ``int32[n]`` number of block changes
            along the atom list, plus one.
        constraint_unique_blocks: ``int32[n, 3]`` pose, first block and second
            block of each constraint.
        constraint_functions: the scoring functions in use.
    """

    MAX_N_ATOMS = 4

    n_poses: int
    constraint_function_inds: np.ndarray
    constraint_atoms: np.ndarray
    constraint_params: np.ndarray
    constraint_num_unique_blocks: np.ndarray
    constraint_unique_blocks: np.ndarray
    constraint_functions: tuple

    @classmethod
    def create_empty(cls, n_poses: int) -> "ConstraintSet":
        return cls(
            n_poses=n_poses,
            constraint_function_inds=np.zeros((0,), dtype=np.int32),
            constraint_atoms=np.zeros((0, cls.MAX_N_ATOMS, 3), dtype=np.int32),
            constraint_params=np.zeros((0, 1), dtype=np.float32),
            constraint_num_unique_blocks=np.zeros((0,), dtype=np.int32),
            constraint_unique_blocks=np.zeros((0, 3), dtype=np.int32),
            constraint_functions=(),
        )

    @property
    def n_constraints(self) -> int:
        return int(self.constraint_function_inds.shape[0])

    @classmethod
    def concatenate(
        cls, constraint_sets: Sequence[Optional["ConstraintSet"]]
    ) -> Optional["ConstraintSet"]:
        """Combine the constraint sets of consecutive pose stacks.

        Pose indices of each input are shifted by the pose count of the
        inputs before it, and identical scoring functions are merged. A
        ``None`` entry stands for a single unconstrained pose. Returns
        ``None`` when every input is ``None``.
        """
        if all(cs is None for cs in constraint_sets):
            return None
        out = None
        offset = 0
        for cs in constraint_sets:
            if cs is None:
                offset += 1
                continue
            if out is None:
                out = cls.create_empty(0)
            atoms = cs.constraint_atoms.copy()
            atoms[..., 0] = np.where(atoms[..., 0] >= 0, atoms[..., 0] + offset, -1)
            for ind, fn in enumerate(cs.constraint_functions):
                rows = cs.constraint_function_inds == ind
                if rows.any():
                    out = out._append(
                        fn, atoms[rows], cs.constraint_params[rows],
                        cs.constraint_num_unique_blocks[rows],
                    )  # fmt: skip
            offset += cs.n_poses
        return attrs.evolve(out, n_poses=offset)

    def split(self, index: int) -> "ConstraintSet":
        """The constraints of one pose, as a set for a single-pose stack."""
        rows = (self.constraint_atoms[:, :, 0] == index).any(axis=1)
        atoms = self.constraint_atoms[rows].copy()
        atoms[..., 0] = np.where(atoms[..., 0] >= 0, 0, -1)
        unique_blocks = self.constraint_unique_blocks[rows].copy()
        unique_blocks[:, 0] = 0
        return attrs.evolve(
            self,
            n_poses=1,
            constraint_function_inds=self.constraint_function_inds[rows],
            constraint_atoms=atoms,
            constraint_params=self.constraint_params[rows],
            constraint_num_unique_blocks=self.constraint_num_unique_blocks[rows],
            constraint_unique_blocks=unique_blocks,
        )

    @staticmethod
    def count_unique_blocks(atom_indices) -> np.ndarray:
        """Count distinct consecutive blocks referenced by each constraint."""
        blocks = np.asarray(atom_indices)[:, :, 1]
        return (blocks[:, 1:] != blocks[:, :-1]).sum(axis=1).astype(np.int32) + 1

    @staticmethod
    def replicate_constraints(n_poses: int, c_atms, c_params):
        """Repeat pose-independent constraints, and their parameters, per pose."""
        n_cnstr = c_atms.shape[0]
        atoms = np.tile(c_atms, (n_poses, 1, 1))
        params = None if c_params is None else np.tile(c_params, (n_poses, 1))
        atoms[:, :, 0] = np.repeat(np.arange(n_poses, dtype=atoms.dtype), n_cnstr)[:, None]
        return atoms, params

    def add_constraints_to_all_poses(
        self, fn: ConstraintFunction, atom_indices, params=None
    ) -> "ConstraintSet":
        """Add the same constraints to every pose in the stack.

        ``atom_indices`` is ``[constraint, atom, (block, atom)]``; a leading
        pose column, if present, is ignored.
        """
        atom_indices = np.asarray(atom_indices)
        if atom_indices.ndim == 3 and atom_indices.shape[2] == 3:
            atom_indices = atom_indices[:, :, 1:3]
        return self.add_constraints(fn, atom_indices, params)

    def add_constraints(self, fn: ConstraintFunction, atom_indices, params=None) -> "ConstraintSet":
        """Return a constraint set holding the existing and the new constraints.

        Args:
            fn: scores ``(coords [n, 4, 3], params [n, n_params])`` to ``[n]``.
                Must be traceable by JAX.
            atom_indices: integer ``[constraint, atom, (pose, block, atom)]``.
                Without the pose column each constraint applies to every pose.
            params: optional float ``[constraint, parameter]`` values.
        """
        atom_indices = np.asarray(atom_indices)
        if atom_indices.ndim != 3 or atom_indices.shape[2] not in (2, 3):
            raise ValueError("atom_indices must have shape [constraint, atom, 2 or 3]")
        if not 0 < atom_indices.shape[1] <= self.MAX_N_ATOMS:
            raise ValueError(f"constraints must contain between 1 and {self.MAX_N_ATOMS} atoms")
        if not np.issubdtype(atom_indices.dtype, np.integer):
            raise TypeError("atom_indices must contain integers")
        atom_indices = atom_indices.astype(np.int32)
        if params is not None:
            params = np.asarray(params, dtype=np.float32)
            if params.ndim != 2 or params.shape[0] != atom_indices.shape[0]:
                raise ValueError(
                    "params must have shape [constraint, parameter] with one row per constraint"
                )

        if atom_indices.shape[2] == 2:
            filled = np.zeros(atom_indices.shape[:2] + (3,), dtype=np.int32)
            filled[:, :, 1:3] = atom_indices
            atom_indices, params = self.replicate_constraints(self.n_poses, filled, params)
        if (atom_indices[:, :, 0] != atom_indices[:, :1, 0]).any():
            raise ValueError("One or more constraints contains atoms from multiple poses")

        n_new = atom_indices.shape[0]
        padded = np.full((n_new, self.MAX_N_ATOMS, 3), -1, dtype=np.int32)
        padded[:, : atom_indices.shape[1]] = atom_indices
        # The last slot repeats the last real atom, which gives every
        # constraint a real atom to attribute its score to.
        padded[:, self.MAX_N_ATOMS - 1] = atom_indices[:, -1]
        if params is None:
            params = np.zeros((n_new, 0), dtype=np.float32)
        return self._append(fn, padded, params, self.count_unique_blocks(atom_indices))

    def _append(self, fn, atoms, params, num_unique_blocks) -> "ConstraintSet":
        """Append rows whose atoms are already padded to ``MAX_N_ATOMS`` slots."""
        functions = list(self.constraint_functions)
        if fn not in functions:
            functions.append(fn)
        fn_index = functions.index(fn)

        # pose, first block, and the first block that differs from it
        real = atoms[:, :, 0] >= 0
        blocks = atoms[:, :, 1]
        changed = real & (blocks != blocks[:, :1])
        second = blocks[np.arange(len(blocks)), np.argmax(changed, axis=1)]
        unique_blocks = np.stack([atoms[:, 0, 0], blocks[:, 0], second], axis=1)

        empty = self.n_constraints == 0
        width = max(params.shape[1], 0 if empty else self.constraint_params.shape[1])

        def widen(p):
            out = np.zeros((p.shape[0], width), dtype=np.float32)
            out[:, : p.shape[1]] = p
            return out

        old_params = self.constraint_params[:0] if empty else self.constraint_params
        return attrs.evolve(
            self,
            constraint_function_inds=np.concatenate(
                [self.constraint_function_inds, np.full(len(atoms), fn_index, np.int32)]
            ),
            constraint_atoms=np.concatenate([self.constraint_atoms, atoms]),
            constraint_params=np.concatenate([widen(old_params), widen(params)]),
            constraint_num_unique_blocks=np.concatenate(
                [self.constraint_num_unique_blocks, num_unique_blocks.astype(np.int32)]
            ),
            constraint_unique_blocks=np.concatenate(
                [self.constraint_unique_blocks, unique_blocks.astype(np.int32)]
            ),
            constraint_functions=tuple(functions),
        )


__all__ = ["ConstraintFunction", "ConstraintSet"]
