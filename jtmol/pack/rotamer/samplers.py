"""Conformer samplers that need no rotamer library.

Ported from ``tmol.pack.rotamer``: the sampler interface, the fixed
amino-acid sampler (one ideal conformer for residues with no heavy-atom chi),
and the two samplers that offer the input conformation.

A sampler reports, for every considered block type of the task (the task's
``cons_bt_*`` arrays), how many conformers it builds and what they are:

* ``chi_for_rotamers`` / ``chi_defining_atom_for_rotamer``: chi values in
  radians and the atom whose ``phi_c`` carries each one. The builder copies
  the backbone from the input residue and builds the rest from ideal geometry.
* ``copy_input_coordinates``: the conformer is the input residue, copied
  coordinate for coordinate.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

ConformerSample = Tuple[np.ndarray, np.ndarray, dict]


def is_proton_chi(rt: Any, chi_samples: Any) -> bool:
    """Whether a sampled chi only turns a hydrogen."""
    flag = getattr(chi_samples, "is_proton", None)
    if flag is not None:
        return bool(flag)
    fourth = rt.torsion_to_uaids[chi_samples.chi_dihedral][3][0]
    return fourth >= 0 and rt.atoms[fourth].name.lstrip("0123456789").startswith("H")


def chi_moving_roots(rt: Any, chi_name: str) -> Tuple[str, ...]:
    """Atoms a chi turns: everything bonded to its third atom except its second."""
    uaids = rt.torsion_to_uaids.get(chi_name)
    if uaids is None:
        return ()
    held, turned = uaids[1][0], uaids[2][0]
    if held < 0 or turned < 0:
        return ()
    moved = {int(j) for i, j in rt.bond_indices if int(i) == turned and int(j) != held}
    return tuple(rt.atoms[at].name for at in sorted(moved))


def _allowed_for_sampler(task, sampler) -> np.ndarray:
    """Per considered block type: allowed by the task and sampler enabled there."""
    index = task.conformer_sampler_index[id(sampler)]
    return (
        task.is_cons_bt_allowed
        & task.per_block_conformer_sampler_allowed[task.cons_bt_pose, task.cons_bt_block, index]
    )


class ConformerSampler:
    """Interface for building conformers of considered block types."""

    #: Sample after every other sampler, receiving the rotamer counts they
    #: produced. A sampler that fills gaps must measure what was built.
    samples_after_other_samplers = False

    def defines_rotamers_for_rt(self, rt: Any) -> bool:
        raise NotImplementedError

    def first_sc_atoms_for_rt(self, rt: Any) -> Tuple[str, ...]:
        """Atoms where this sampler starts rebuilding from ideal geometry."""
        raise NotImplementedError

    def create_samples_for_poses(
        self, pose_stack: Any, task: Any, built_rotamer_counts: Optional[np.ndarray] = None
    ) -> ConformerSample:
        """Counts per considered block type, its index per rotamer, and data."""
        raise NotImplementedError


class FixedAAChiSampler(ConformerSampler):
    """One ideal side chain for amino acids with no heavy-atom chi (GLY, ALA)."""

    def defines_rotamers_for_rt(self, rt: Any) -> bool:
        polymer = rt.properties.polymer
        if not polymer.is_polymer or polymer.polymer_type != "amino_acid":
            return False
        if polymer.backbone_type not in ("alpha_aa", "alpha"):
            return False
        proton_chis = {cs.chi_dihedral for cs in rt.chi_samples if is_proton_chi(rt, cs)}
        return all(t.name in proton_chis for t in rt.torsions if t.name.startswith("chi"))

    def first_sc_atoms_for_rt(self, rt: Any) -> Tuple[str, ...]:
        """CA's side-chain branches, or all its non-mainchain substituents.

        Glycine has no branch, and its two alpha hydrogens exchange under
        reflection, so both are rebuilt.
        """
        ca, mainchain = rt.atom_to_idx["CA"], rt.properties.polymer.mainchain_atoms
        bonds = np.asarray(rt.bond_indices)
        n_bonds = np.bincount(bonds[:, 0], minlength=rt.n_atoms)
        substituents = [int(j) for i, j in bonds if i == ca and rt.atoms[j].name not in mainchain]
        branches = [j for j in substituents if n_bonds[j] > 1]
        return tuple(rt.atoms[j].name for j in (branches or substituents))

    def create_samples_for_poses(self, pose_stack, task, built_rotamer_counts=None):
        bts = pose_stack.packed_block_types.active_block_types
        builds = np.array([self.defines_rotamers_for_rt(bt) for bt in bts], dtype=bool)
        n_rots = (_allowed_for_sampler(task, self) & builds[task.cons_bt_block_type]).astype(
            np.int32
        )
        gbt_for_rotamer = np.nonzero(n_rots)[0]
        n = gbt_for_rotamer.shape[0]
        return (
            n_rots,
            gbt_for_rotamer,
            dict(
                chi_defining_atom_for_rotamer=np.full((n, 1), -1, dtype=np.int64),
                chi_for_rotamers=np.zeros((n, 1)),
            ),
        )


class IncludeCurrentSampler(ConformerSampler):
    """Add each packable residue's input conformation to its rotamers."""

    def defines_rotamers_for_rt(self, rt: Any) -> bool:
        return True

    def first_sc_atoms_for_rt(self, rt: Any) -> Tuple[str, ...]:
        return (rt.default_jump_connection_atom,)

    def create_samples_for_poses(self, pose_stack, task, built_rotamer_counts=None):
        n_rots = (
            _allowed_for_sampler(task, self)
            & task.per_block_considered_block_types_is_orig[
                task.cons_bt_pose, task.cons_bt_block, task.cons_bt_which_block_type
            ]
        ).astype(np.int32)
        return n_rots, np.nonzero(n_rots)[0], {"copy_input_coordinates": True}


class FallbackSampler(IncludeCurrentSampler):
    """Offer the input conformation only where nothing else was built.

    This is the palette's default sampler. A block gets its input conformation
    when it has no allowed block type (it is frozen), when every sampler is
    disabled there, or when the other samplers built no rotamer for any of its
    block types. The trigger is what the other samplers actually built, per
    block and not per block type: at a design position whose other candidates
    were built, the original identity must not be offered back.
    """

    samples_after_other_samplers = True

    def create_samples_for_poses(self, pose_stack, task, built_rotamer_counts=None):
        pose, block = task.cons_bt_pose, task.cons_bt_block
        allows_none = ~task.per_block_is_block_type_allowed.any(axis=2)[pose, block]
        index = task.conformer_sampler_index[id(self)]
        covered = np.zeros(task.per_block_n_considered_block_types.shape, dtype=np.int64)
        if built_rotamer_counts is not None:
            np.add.at(covered, (pose, block), (built_rotamer_counts > 0).astype(np.int64))
        others_build = covered[pose, block] > 0
        sampler_allowed = task.per_block_conformer_sampler_allowed[pose, block]
        n_rots = (
            task.per_block_considered_block_types_is_orig[
                pose, block, task.cons_bt_which_block_type
            ]
            & (
                allows_none
                | ~sampler_allowed.any(axis=-1)
                | (~others_build & sampler_allowed[:, index])
            )
        ).astype(np.int32)
        return n_rots, np.nonzero(n_rots)[0], {"copy_input_coordinates": True}


__all__ = [
    "ConformerSampler",
    "FallbackSampler",
    "FixedAAChiSampler",
    "IncludeCurrentSampler",
    "chi_moving_roots",
    "is_proton_chi",
]
