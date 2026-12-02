"""``jtmol.io``: structure files, AtomArrays and pose construction.

Names resolve on first use, so importing the package stays cheap.
"""

from __future__ import annotations

import importlib

_EXPORTS = {
    "atom_array_from_file": "jtmol.io.structure_io",
    "file_from_atom_array": "jtmol.io.structure_io",
    "file_from_pose_stack": "jtmol.io.structure_io",
    "pose_stack_from_file": "jtmol.io.structure_io",
    "pose_stack_from_pdb": "jtmol.io.structure_io",
    "write_pose_stack_pdb": "jtmol.io.structure_io",
    "atom_array_from_pose_stack": "jtmol.io.pose_stack_from_biotite",
    "pose_stack_from_atom_array": "jtmol.io.pose_stack_from_biotite",
    "build_context_from_atom_array": "jtmol.io.pose_stack_from_biotite",
    "PoseBuildContext": "jtmol.io.pose_stack_from_biotite",
    "canonical_form_from_biotite": "jtmol.io.pose_stack_from_biotite",
    "CanonicalOrdering": "jtmol.io.canonical_ordering",
    "default_canonical_ordering": "jtmol.io.canonical_ordering",
    "default_packed_block_types": "jtmol.io.canonical_ordering",
    "pose_stack_from_canonical_form": "jtmol.io.pose_stack_construction",
    "ATOM37_NAMES": "jtmol.io.atom37",
    "atom37_slot_map_for_ordering": "jtmol.io.atom37",
    "pose_stack_from_atom37": "jtmol.io.atom37",
}


def __getattr__(name):
    module_path = _EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module 'jtmol.io' has no attribute {name!r}")
    return getattr(importlib.import_module(module_path), name)


__all__ = list(_EXPORTS)
