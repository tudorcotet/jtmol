"""The top-level names jtmol exports, against upstream tmol 1.0.0's.

``UPSTREAM`` is ``tmol.__all__`` at v1.0.0. A name moves out of ``MISSING``
when jtmol gains it, and this test fails until ``jtmol/__init__.py`` exports it.
"""

import jtmol

UPSTREAM = {
    "CanonicalOrdering", "CartesianMoveMap", "CartesianRelaxMinimizer",
    "ConstraintSet", "EdgeType", "FoldForest", "KinematicRelaxMinimizer",
    "LigandFragmentDefinition", "MoveMap", "PDBInfo", "PackedBlockTypes",
    "PackerPalette", "PackerTask", "ParameterDatabase", "PatchedChemicalDatabase",
    "PoseStack", "PoseStackBuilder", "ScoreFunction", "ScoreType",
    "atom_array_from_file", "atom_array_from_pose_stack", "atom_for_residue_label",
    "beta2016_score_function", "block_for_residue_label", "blocks_for_residue_labels",
    "calculate_fragment_interactions", "constraint_atoms_for_labels",
    "extended_pose_stack_from_sequences", "fast_relax", "file_from_atom_array",
    "file_from_pose_stack", "get_ligand_mask", "get_sequence", "get_torsion_names",
    "has_cuda", "mutate_residue", "mutate_to_sequence", "overlay_view",
    "pack_rotamers", "pose_stack_from_atom_array", "pose_stack_from_file",
    "recombine_fragmented_ligands", "run_cart_min", "run_kin_min",
    "selection_gallery", "switchable_view", "view",
}  # fmt: skip

# Upstream names jtmol does not have, with the reason.
MISSING = {
    # no compiled extension to query; jax.devices() answers the question
    "has_cuda",
    # notebook viewers built on py3Dmol
    "overlay_view", "selection_gallery", "switchable_view", "view",
}  # fmt: skip

# Names jtmol exports that upstream does not.
OWN = {
    "batch_scorer", "beta_jan25_score_function", "enable_compile_cache", "fast_scorer",
    "pose_stack_from_pdb", "write_pose_stack_pdb",
}  # fmt: skip


def test_exported_names():
    assert len(UPSTREAM) == 47
    assert set(jtmol.__all__) == (UPSTREAM - MISSING) | OWN


def test_every_export_resolves():
    for name in jtmol.__all__:
        assert getattr(jtmol, name) is not None
