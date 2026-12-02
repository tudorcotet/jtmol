"""``jtmol.pose``: PoseStack, PackedBlockTypes, builders and pose queries.

Names resolve on first use, so importing the package stays cheap.
"""

from __future__ import annotations

import importlib

_EXPORTS = {
    "PoseStack": "jtmol.pose.pose_stack",
    "PackedBlockTypes": "jtmol.pose.packed_block_types",
    "PoseStackBuilder": "jtmol.pose.pose_stack_builder",
    "PDBInfo": "jtmol.pose.pdb_info",
    "repeat_pose_stack": "jtmol.pose.block_selection",
    "select_blocks": "jtmol.pose.block_selection",
    "atom_label": "jtmol.pose.util",
    "get_named_torsions": "jtmol.pose.util",
    "get_polymer_type_mask": "jtmol.pose.util",
    "residue_label": "jtmol.pose.util",
}


def __getattr__(name):
    module_path = _EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module 'jtmol.pose' has no attribute {name!r}")
    return getattr(importlib.import_module(module_path), name)


__all__ = list(_EXPORTS)
