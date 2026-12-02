"""Ligands and modified residues for jtmol.

A port of tmol 1.0.0's ``tmol.ligand`` package. The modules whose names
start with an underscore are upstream's, under upstream's names, adapted to
jtmol's database classes; ``docs/LIGANDS.md`` says which paths have been
checked against tmol and which have not. Preparation needs RDKit, installed
through the ``ligand`` extra. Reading a params file does not.

Entry points, under upstream's names: :func:`prepare_ligands` (every residue
of a structure the database does not hold), :func:`prepare_ligand_from_cif`,
:func:`prepare_ligand_from_mol2`, :func:`prepare_ligand_from_smiles`,
:func:`load_params_file`, :func:`inject_params_file` and
:func:`write_params_file`.

Open Babel is called where upstream calls it. Without it, preparing a
residue raises an error naming the ``ligand`` extra. AtomWorks
is replaced by :mod:`jtmol.ligand._atomworks_compat` and
:mod:`jtmol.io.protonation`, and upstream's torch refinement of the embedded
conformer by numpy code in :mod:`jtmol.ligand._conformer_generation` and
:mod:`jtmol.ligand._lbfgs`.

The modules without an underscore are a second, smaller route:
:mod:`~jtmol.ligand.params_file` and :mod:`~jtmol.ligand.params_io` read a
``.tmol`` file into a chemical database, and
:mod:`~jtmol.ligand.atom_typing` and :mod:`~jtmol.ligand.residue_builder`
write one from MOL2 or SMILES (:func:`mol2_to_params`,
:func:`smiles_to_params`).
"""

from __future__ import annotations

from jtmol.ligand.params_file import LigandParamsFile, load_ligand_params_file
from jtmol.ligand.params_io import extend_db_from_yaml

# residue_builder imports RDKit lazily (inside functions), so it is safe to
# import here without the `ligand` extra; only *calling* it needs RDKit.
from jtmol.ligand.residue_builder import (
    build_ligand_params_dict,
    mol2_to_params,
    mol2_to_params_dict,
    mol_to_params_dict,
    smiles_to_params,
    write_ligand_params,
)

__all__ = [
    "LigandParamsFile",
    "load_ligand_params_file",
    "extend_db_from_yaml",
    "mol2_to_params",
    "mol2_to_params_dict",
    "mol_to_params_dict",
    "smiles_to_params",
    "build_ligand_params_dict",
    "write_ligand_params",
]

# Upstream tmol 1.0's entry points. They need RDKit, so they resolve on first
# use and the base package stays importable without it.
_UPSTREAM_EXPORTS = {
    "FRAGMENT_ID_ANNOTATION": "_fragmentation",
    "LigandPreparationError": "_preparation",
    "NonStandardResidueInfo": "_detect",
    "TMOL_FORMAT_VERSION": "_params_file",
    "inject_params_file": "_params_file",
    "inject_params_files": "_params_file",
    "ligand_smiles_from_atom_array": "_structure_to_smiles",
    "load_params_file": "_params_file",
    "nonstandard_residue_info_from_mol2": "_detect",
    "nonstandard_residue_info_from_smiles_via_mol2": "_detect",
    "prepare_ligand_from_cif": "_preparation",
    "prepare_ligand_from_mol2": "_preparation",
    "prepare_ligand_from_smiles": "_preparation",
    "prepare_ligands": "_preparation",
    "prepare_single_ligand": "_preparation",
    "smiles_from_block_type": "_block_type_smiles",
    "smiles_from_pose_stack": "_block_type_smiles",
    "write_params_file": "_params_io",
    "write_params_from_mol2": "_params_io",
}
__all__ += list(_UPSTREAM_EXPORTS)


def __getattr__(name):
    module = _UPSTREAM_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'jtmol.ligand' has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(f"jtmol.ligand.{module}"), name)


# Atom typing needs RDKit (optional `ligand` extra). Guard the import so
# the base package stays importable without it; the names appear in
# __all__ only when RDKit is present.
try:
    from jtmol.ligand.atom_typing import (  # noqa: F401
        AtomTypeAssignment,
        assign_atom_types_from_mol2,
        assign_tmol_atom_types,
    )

    __all__ += [
        "AtomTypeAssignment",
        "assign_atom_types_from_mol2",
        "assign_tmol_atom_types",
    ]
except ImportError:  # rdkit not installed
    pass
