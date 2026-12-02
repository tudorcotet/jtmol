"""jtmol - pure-JAX port of tmol (Rosetta beta_nov2016_cart).

This top-level module re-exports the names of upstream's ``tmol.__init__``
that jtmol has, plus a few of its own. ``jtmol/tests/test_public_api.py``
lists the upstream names that are absent. See the README for the overall map.
"""

from __future__ import annotations

import importlib
import os
import time

__version__ = "0.1.0"

# What jtmol.cache compares the source files with.
_IMPORTED_AT = time.time_ns()

# ``name -> submodule``. Resolved on demand so one broken submodule does not
# break ``import jtmol``.
_EXPORTS: dict[str, str] = {
    "pose_stack_from_pdb": "jtmol.io.structure_io",
    "pose_stack_from_file": "jtmol.io.structure_io",
    "atom_array_from_file": "jtmol.io.structure_io",
    "file_from_pose_stack": "jtmol.io.structure_io",
    "file_from_atom_array": "jtmol.io.structure_io",
    "pose_stack_from_atom_array": "jtmol.io.pose_stack_from_biotite",
    "atom_array_from_pose_stack": "jtmol.io.pose_stack_from_biotite",
    "extended_pose_stack_from_sequences": "jtmol.io.pose_stack_from_sequence",
    "CanonicalOrdering": "jtmol.io.canonical_ordering",
    "PDBInfo": "jtmol.pose.pdb_info",
    "get_sequence": "jtmol.pose.util",
    "get_torsion_names": "jtmol.pose.util",
    "get_ligand_mask": "jtmol.pose.util",
    "block_for_residue_label": "jtmol.pose.util",
    "blocks_for_residue_labels": "jtmol.pose.util",
    "atom_for_residue_label": "jtmol.pose.util",
    "constraint_atoms_for_labels": "jtmol.pose.util",
    "beta2016_score_function": "jtmol.score",
    "beta_jan25_score_function": "jtmol.score",
    "ScoreFunction": "jtmol.score.score_function",
    "fast_scorer": "jtmol.nonbonded.full_score",
    "batch_scorer": "jtmol.nonbonded.batch",
    "ScoreType": "jtmol.score.score_types",
    "PoseStack": "jtmol.pose.pose_stack",
    "PackedBlockTypes": "jtmol.pose.packed_block_types",
    "PoseStackBuilder": "jtmol.pose.pose_stack_builder",
    "ParameterDatabase": "jtmol.database",
    "PatchedChemicalDatabase": "jtmol.chemical.patched_chemdb",
    "PackerPalette": "jtmol.pack.packer_task",
    "PackerTask": "jtmol.pack.packer_task",
    "pack_rotamers": "jtmol.pack.packer",
    "mutate_residue": "jtmol.pack.mutate",
    "mutate_to_sequence": "jtmol.pack.mutate",
    "run_cart_min": "jtmol.optimization.minimizers",
    "run_kin_min": "jtmol.optimization.minimizers",
    "write_pose_stack_pdb": "jtmol.io.structure_io",
    "fast_relax": "jtmol.relax.fast_relax",
    "CartesianRelaxMinimizer": "jtmol.relax.fast_relax",
    "KinematicRelaxMinimizer": "jtmol.relax.fast_relax",
    "ConstraintSet": "jtmol.pose.constraint_set",
    "FoldForest": "jtmol.kinematics.fold_forest",
    "EdgeType": "jtmol.kinematics.fold_forest",
    "MoveMap": "jtmol.kinematics.move_map",
    "CartesianMoveMap": "jtmol.kinematics.move_map",
    "enable_compile_cache": "jtmol.cache",
    "LigandFragmentDefinition": "jtmol.ligand._fragmentation",
    "recombine_fragmented_ligands": "jtmol.ligand._fragmentation",
    "calculate_fragment_interactions": "jtmol.score.fragment_interactions",
}


def __getattr__(name: str):
    try:
        modpath = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module 'jtmol' has no attribute {name!r}") from None
    return getattr(importlib.import_module(modpath), name)


__all__ = list(_EXPORTS)

if os.environ.get("JTMOL_COMPILE_CACHE", "0") not in ("", "0"):
    __getattr__("enable_compile_cache")()
