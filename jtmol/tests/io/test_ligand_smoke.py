"""Loading a ligand from a params file, without RDKit.

The steps covered:

1. Parse an upstream ``*.xtal-lig.mmff94.tmol`` YAML params file.
2. Extend the default :class:`ChemicalDatabase` with the ligand
   atom_types + RawResidueType.
3. Load the matching protein-ligand PDB via biotite.
4. Build a :class:`BiotitePoseBuildContext` and verify the protein
   half still produces a valid PoseStack.

The trypsin/benzamidine complex (LG1, 34 atoms) is the smallest of
upstream's protein-ligand fixtures.

``test_ligand_pose.py`` scores a ligand in a pose, and
``test_residue_builder.py`` builds params from SMILES and MOL2.

``canonical_form_from_pdb`` and ``canonical_form_from_biotite`` drop a
residue outside the canonical ordering, so the ligand is absent from the
canonical form checked here.

The tests skip without the upstream fixtures at ``./tmol``.
"""

from __future__ import annotations

from pathlib import Path

import pytest


# --------------------------------------------------------------------- #
# Fixture discovery                                                      #
# --------------------------------------------------------------------- #


def _find_upstream_protein_ligand_dir() -> Path | None:
    """The ``protein_ligand_test`` directory of a tmol checkout at ``./tmol``,
    or None without one."""
    fixtures = (
        Path(__file__).resolve().parents[3]
        / "tmol" / "tmol" / "tests" / "data" / "protein_ligand_test"
    )  # fmt: skip
    return fixtures if fixtures.is_dir() else None


LIGAND_DATA = _find_upstream_protein_ligand_dir()


# --------------------------------------------------------------------- #
# Tests                                                                  #
# --------------------------------------------------------------------- #


def test_load_ligand_params_file_trypsin() -> None:
    if LIGAND_DATA is None:
        pytest.skip("needs the tmol checkout at ./tmol")
    from jtmol.ligand import load_ligand_params_file

    lp = load_ligand_params_file(LIGAND_DATA / "trypsin.xtal-lig.mmff94.tmol")
    assert len(lp.residues) == 1
    lg1 = lp.residues[0]
    assert lg1.name == "LG1"
    assert lg1.name3 == "LG1"
    # 20 heavy atoms + 14 hydrogens = 34, matching the PDB HETATM count.
    assert len(lg1.atoms) == 34
    # 35 distinct bonds in the YAML (verified by manual count).
    assert len(lg1.bonds) == 35
    assert lg1.icoors  # ICOORs populated
    # MMFF94 atom types referenced by the residue.
    assert {"NG22", "CDp", "CR", "Nad", "Oad", "ClR", "HN", "HR"} <= set(lp.atom_type_names)
    # Partial charges available for downstream fa_elec.
    assert ("LG1", "N1") in lp.atom_charges


def test_extend_db_from_yaml_appends_atom_types() -> None:
    if LIGAND_DATA is None:
        pytest.skip("needs the tmol checkout at ./tmol")
    from jtmol.database.chemical import ChemicalDatabase
    from jtmol.ligand import extend_db_from_yaml

    base = ChemicalDatabase.get_default()
    base_atom_count = len(base.atom_types)
    base_residue_count = len(base.residues)

    ext, parsed = extend_db_from_yaml(base, [LIGAND_DATA / "trypsin.xtal-lig.mmff94.tmol"])

    assert len(parsed) == 1
    # The generic-potential ligand atom types are part of
    # chemical.yaml (upstream PR #361), so extend_db_from_yaml only adds
    # the ones not already present (here: none -- all are in the base db).
    new_atom_types = [
        n for n in parsed[0].atom_type_names if n not in {a.name for a in base.atom_types}
    ]
    assert len(ext.atom_types) == base_atom_count + len(new_atom_types)
    assert {a.name for a in base.atom_types} <= {a.name for a in ext.atom_types}
    assert len(ext.residues) == base_residue_count + 1
    # Element table and variants untouched.
    assert ext.element_types == base.element_types
    assert ext.variants == base.variants
    # LG1 must be retrievable.
    lg1 = next(r for r in ext.residues if r.name == "LG1")
    assert len(lg1.atoms) == 34


def test_prepare_ligands_true_raises() -> None:
    """``prepare_ligands=True`` must hard-fail with a pointer to YAML."""
    from jtmol.io.pose_stack_from_biotite import build_context_from_biotite

    with pytest.raises(NotImplementedError, match="RDKit"):
        # No real structure needed; the RDKit guard runs first.
        build_context_from_biotite(None, prepare_ligands=True)


def test_build_context_from_biotite_with_ligand() -> None:
    """PDB + YAML -> BiotitePoseBuildContext + PoseStack."""
    if LIGAND_DATA is None:
        pytest.skip("needs the tmol checkout at ./tmol")
    import biotite.structure.io.pdb as bpdb

    from jtmol.io.pose_stack_from_biotite import (
        BiotitePoseBuildContext,
        build_context_from_biotite,
        pose_stack_from_biotite,
    )

    pdb_path = LIGAND_DATA / "trypsin_complex.pdb"
    if not pdb_path.exists():
        # tmol v1.0.0 ships this structure zstd-compressed only.
        pytest.skip("the tmol checkout at ./tmol has no uncompressed trypsin_complex.pdb")
    pdb_file = bpdb.PDBFile.read(str(pdb_path))
    atoms = pdb_file.get_structure(model=1)

    ctx = build_context_from_biotite(
        atoms,
        ligand_params_files=[
            LIGAND_DATA / "trypsin.xtal-lig.mmff94.tmol",
        ],
    )

    assert isinstance(ctx, BiotitePoseBuildContext)
    # Ligand params file parsed and surfaced on the context.
    assert len(ctx.ligand_params_files) == 1
    assert any(r.name == "LG1" for r in ctx.chem_db.residues)
    # The canonical form holds the protein residues; the HETATM ligand is
    # outside the canonical ordering.
    cf = ctx.canonical_form
    n_res = int(cf["res_types"].shape[1])
    assert n_res > 0
    assert n_res > 200  # trypsin is ~220 residues

    # The plain `pose_stack_from_biotite` entry point still works,
    # produces a real PoseStack for the protein half, and is unchanged
    # for callers that pass no ligand kwargs.
    ps = pose_stack_from_biotite(atoms)
    assert ps is not None
    # The ligand is not part of this pose stack; test_ligand_pose.py covers
    # a pose that holds one.
