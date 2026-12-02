"""Labels a structure carried when it was read, kept for writing it back.

Same fields as ``tmol.pose.PDBInfo``. Nothing here affects an energy, so the
class is plain numpy metadata and not a pytree; a ``PoseStack`` holds it as
auxiliary data.
"""

from __future__ import annotations

import attrs
import numpy as np

DEFAULT_ATOM_OCCUPANCY = 1.0
# A B-factor of 0 misbehaves in refinement programs; 30 is a typical average.
DEFAULT_ATOM_B_FACTOR = 30.0


# eq=False: instances compare by identity, so a PoseStack that holds one can
# be a jit argument (numpy fields have no scalar truth value under ==).
@attrs.define(eq=False)
class PDBInfo:
    """Author labels and per-atom occupancy and B-factor of a ``PoseStack``.

    residue_labels: ``int[n_poses, max_n_blocks]`` author residue numbers,
        -1 on padding blocks.
    residue_insertion_codes: ``object[n_poses, max_n_blocks]``.
    chain_labels: ``object[n_poses, max_n_blocks]`` author chain ids.
    atom_occupancy: ``float32[n_poses, max_n_atoms_per_pose]``.
    atom_b_factor: ``float32[n_poses, max_n_atoms_per_pose]``.
    """

    residue_labels: np.ndarray
    residue_insertion_codes: np.ndarray
    chain_labels: np.ndarray
    atom_occupancy: np.ndarray
    atom_b_factor: np.ndarray

    def split(self, index: int) -> "PDBInfo":
        """The ``PDBInfo`` of one pose of a batch."""
        return self.sliced(index, index + 1)

    def sliced(self, start, stop) -> "PDBInfo":
        """A copy of poses ``start:stop``."""
        return PDBInfo(
            **{
                name: value[start:stop].copy()
                for name, value in attrs.asdict(self, recurse=False).items()
            }
        )

    @classmethod
    def default(cls, block_type_ind, chain_id, n_atoms_per_pose: int) -> "PDBInfo":
        """Chains lettered from A and residues numbered from 1 along each pose."""
        real = np.asarray(block_type_ind) >= 0
        chain_id = np.asarray(chain_id)
        n_poses = real.shape[0]
        chain_labels = np.full(real.shape, "", dtype=object)
        chain_labels[real] = [chr(ord("A") + int(c) % 26) for c in chain_id[real]]
        residue_labels = np.where(real, np.cumsum(real, axis=1), -1)
        return cls(
            residue_labels=residue_labels,
            residue_insertion_codes=np.full(real.shape, "", dtype=object),
            chain_labels=chain_labels,
            atom_occupancy=np.full(
                (n_poses, n_atoms_per_pose), DEFAULT_ATOM_OCCUPANCY, dtype=np.float32
            ),
            atom_b_factor=np.full(
                (n_poses, n_atoms_per_pose), DEFAULT_ATOM_B_FACTOR, dtype=np.float32
            ),
        )


__all__ = ["PDBInfo", "DEFAULT_ATOM_OCCUPANCY", "DEFAULT_ATOM_B_FACTOR"]
