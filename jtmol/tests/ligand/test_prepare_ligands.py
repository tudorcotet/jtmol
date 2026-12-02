"""Ligands parameterised at load, against tmol 1.0.0.

Each reference file under ``data/ligand_tmol1`` was written by tmol 1.0.0
(``pose_stack_from_file(..., prepare_ligands=True, ligand_seed=0)``, Open
Babel 3.1.1 installed): the atoms and bonds of the residue type it built,
the partial charge of every atom, the coordinates it scored and its weighted
beta2016 energies. ``hivrt_lg1.tmol`` is the params file the same call
exported.

Preparing a residue needs Open Babel, as in tmol, and those tests are
skipped without it. The conformer's stress refinement runs in numpy here and
in float32 torch upstream, so a seeded conformer agrees with tmol's to a few
thousandths of an angstrom and not exactly. The ideal bond lengths and
angles are measured from it, so the cart_bonded terms are compared exactly
only when jtmol reads tmol's own params file.
"""

import json
import pathlib

import numpy as np
import pytest

pytest.importorskip("rdkit")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

import jtmol  # noqa: E402
from jtmol.io.pose_stack_from_biotite import pose_stack_from_atom_array  # noqa: E402
from jtmol.io.structure_io import atom_array_from_file  # noqa: E402
from jtmol.score.elec.params import (  # noqa: E402
    _charges_for_block_type,
    _partial_charges_dict,
)

DATA = pathlib.Path(__file__).parent.parent / "data" / "ligand_tmol1"

try:
    import openbabel  # noqa: F401

    HAVE_OPENBABEL = True
except ImportError:
    HAVE_OPENBABEL = False
needs_openbabel = pytest.mark.skipif(
    not HAVE_OPENBABEL, reason="preparing a residue needs Open Babel"
)
CONFORMER_DEPENDENT = {"cart_lengths", "cart_angles"}


def _reference(tag):
    return json.loads((DATA / f"{tag}.json").read_text())


def _load(tag, **kwargs):
    return pose_stack_from_atom_array(
        atom_array_from_file(str(DATA / f"{tag}.cif")),
        prepare_ligands=True,
        ligand_seed=0,
        no_optH=True,
        return_context=True,
        **kwargs,
    )


def _energies_on_reference_coords(pose, context, reference):
    """Weighted energies by term name with tmol's coordinates on jtmol's atoms."""
    pbt = pose.packed_block_types
    block_types = np.asarray(pose.block_type_ind)[0]
    offsets = np.asarray(pose.block_coord_offset)[0]
    coords = np.array(pose.coords, dtype=np.float64)
    for block, ref in enumerate(reference["blocks"]):
        block_type = pbt.active_block_types[int(block_types[block])]
        assert block_type.name == ref["type"]
        names = [a[0] for a in reference["block_types"][ref["type"]]["atoms"]]
        by_name = dict(zip(names, ref["coords"]))
        for i, atom in enumerate(block_type.atoms):
            coords[0, offsets[block] + i] = by_name[str(atom.name)]
    sfxn = jtmol.beta2016_score_function(param_db=context.parameter_database)
    scored = sfxn.score_by_term(pose.replace(coords=jnp.asarray(coords)))
    return {term.name: float(np.asarray(value)[0]) for term, value in scored.items()}


@needs_openbabel
@pytest.mark.parametrize("tag,name", [("hivrt_lg1", "LG1"), ("sah", "SAH")])
def test_prepared_residue_type_matches_tmol(tag, name):
    reference = _reference(tag)["block_types"][name]
    _, context = _load(tag)
    db = context.parameter_database
    residue = next(r for r in db.chemical.residues if r.name == name)

    assert [[str(a.name), a.atom_type] for a in residue.atoms] == reference["atoms"]
    assert {(frozenset(b[:2]), str(b[2]), str(b[3])) for b in residue.bonds} == {
        (frozenset(b[:2]), b[2], b[3]) for b in reference["bonds"]
    }
    assert [[c.name, c.atom] for c in residue.connections] == reference["connections"]
    charges = _charges_for_block_type(residue, _partial_charges_dict(db.scoring.elec))
    assert charges == pytest.approx(reference["charges"], abs=1e-5)
    assert residue.hydrogens_regenerated


@needs_openbabel
def test_ligand_without_hydrogens_is_protonated_at_ph():
    """S-adenosyl-homocysteine is given as 26 heavy atoms. At pH 7.4 its amine
    is an ammonium and its acid a carboxylate, as in tmol 1.0.0."""
    pose, context = _load("sah")
    assert int(pose.coords.shape[1]) == 46
    residue = next(r for r in context.parameter_database.chemical.residues if r.name == "SAH")
    types = {str(a.name): a.atom_type for a in residue.atoms}
    assert {"HN1", "HN2", "HN3"} <= set(types)
    assert types["N"] == "Nam" and types["O"] == types["OXT"] == "Oat"


@needs_openbabel
def test_energies_of_prepared_ligand_match_tmol():
    reference = _reference("hivrt_lg1")
    pose, context = _load("hivrt_lg1")
    energies = _energies_on_reference_coords(pose, context, reference)
    for term, expected in zip(reference["terms"], reference["weighted"]):
        if term in CONFORMER_DEPENDENT or term not in energies:
            assert term in CONFORMER_DEPENDENT or abs(expected) < 1e-9, term
            continue
        assert energies[term] == pytest.approx(expected, abs=1e-3, rel=1e-5), term


def test_energies_with_tmol_params_file_match_tmol():
    """With the residue type tmol exported, every term matches, the bonded
    ones included."""
    reference = _reference("hivrt_lg1")
    pose, context = _load("hivrt_lg1", ligand_params_files=[str(DATA / "hivrt_lg1.tmol")])
    energies = _energies_on_reference_coords(pose, context, reference)
    for term, expected in zip(reference["terms"], reference["weighted"]):
        if term not in energies:
            assert abs(expected) < 1e-9, term
            continue
        assert energies[term] == pytest.approx(expected, abs=1e-3, rel=1e-5), term


@needs_openbabel
def test_modified_residue_in_a_chain_matches_tmol():
    """A heptapeptide with a phosphoserine. The residue is prepared as a
    polymer residue with down and up connections, and every term that does
    not read the generated conformer matches tmol 1.0.0."""
    reference = _reference("phosphopeptide_5ema")
    pose, context = _load("phosphopeptide_5ema")
    residue = next(r for r in context.parameter_database.chemical.residues if r.name == "SEP")
    expected = reference["block_types"]["SEP"]
    assert [[str(a.name), a.atom_type] for a in residue.atoms] == expected["atoms"]
    assert [[c.name, c.atom] for c in residue.connections] == expected["connections"]
    assert residue.rama_reference == "SER"

    energies = _energies_on_reference_coords(pose, context, reference)
    for term, value in zip(reference["terms"], reference["weighted"]):
        if term in CONFORMER_DEPENDENT or term not in energies:
            assert term in CONFORMER_DEPENDENT or abs(value) < 1e-9, term
            continue
        assert energies[term] == pytest.approx(value, abs=1e-3, rel=1e-5), term


@needs_openbabel
def test_covalently_bonded_chains_match_tmol():
    """A tripeptide whose cysteine is bonded through SG to the last residue of
    a capped inhibitor peptide. Both ends take a ``conj_`` connection, and the
    bond gets its own cart_bonded record."""
    reference = _reference("peptide_inhibitor_7zv5")
    pose, context = _load("peptide_inhibitor_7zv5")
    pbt = pose.packed_block_types
    names = [pbt.active_block_types[int(i)].name for i in np.asarray(pose.block_type_ind)[0]]
    assert names == [block["type"] for block in reference["blocks"]]
    assert "CYS:conj_SG" in names and "HSV:conj_C" in names
    cys, hsv = names.index("CYS:conj_SG"), names.index("HSV:conj_C")
    connections = np.asarray(pose.inter_residue_connections)[0]
    assert hsv in connections[cys, :, 0] and cys in connections[hsv, :, 0]
    records = context.parameter_database.scoring.cartbonded.connection_params
    assert any({r.block_type1, r.block_type2} == {"CYS:conj_SG", "HSV:conj_C"} for r in records)

    _assert_terms_match(pose, context, reference)


def _assert_terms_match(pose, context, reference):
    """Every term that does not read the generated conformer matches tmol."""
    energies = _energies_on_reference_coords(pose, context, reference)
    for term, value in zip(reference["terms"], reference["weighted"]):
        if term in CONFORMER_DEPENDENT or term not in energies:
            assert term in CONFORMER_DEPENDENT or abs(value) < 1e-9, term
            continue
        assert energies[term] == pytest.approx(value, abs=1e-3, rel=1e-5), term


def _block_type_names(pose):
    pbt = pose.packed_block_types
    return [
        pbt.active_block_types[int(i)].name for i in np.asarray(pose.block_type_ind)[0] if i >= 0
    ]


@needs_openbabel
def test_gamma_residue_next_to_d_residues_matches_tmol():
    """A gamma-glutamate between an L and two D residues. The D-alanines come
    from the default palette, which the loader keeps under preparation. The
    gamma residue's atoms have ligand types and join their neighbours through
    polymer bonds, where LJ and LK read the path distances tmol's kernels do."""
    reference = _reference("gamma_peptide_1gac")
    pose, context = _load("gamma_peptide_1gac")
    assert _block_type_names(pose) == [b["type"] for b in reference["blocks"]]
    assert "DALA" in _block_type_names(pose)
    _assert_terms_match(pose, context, reference)


@needs_openbabel
def test_prepared_d_residues_take_d_references():
    """A lactam-bridged peptide with two prepared D-residues. tmol refers
    them to D-proline and D-serine."""
    reference = _reference("lactam_cyclic_7ag5")
    pose, context = _load("lactam_cyclic_7ag5")
    assert _block_type_names(pose) == [b["type"] for b in reference["blocks"]]
    residues = {r.name: r for r in context.parameter_database.chemical.residues}
    assert residues["CPI"].rama_reference == "DPRO"
    assert residues["2RA"].rama_reference == "DSER"
    _assert_terms_match(pose, context, reference)


@needs_openbabel
def test_modified_nucleotide_matches_tmol():
    """A DNA decamer with an 8-oxoguanine. na_torsion scores the prepared
    nucleotide on guanine's tables and gen_torsions stays off those bonds."""
    reference = _reference("na_dna_8og_183d")
    pose, context = _load("na_dna_8og_183d")
    assert _block_type_names(pose) == [b["type"] for b in reference["blocks"]]
    residue = next(r for r in context.parameter_database.chemical.residues if r.name == "8OG")
    assert residue.na_base_reference == "DG"
    _assert_terms_match(pose, context, reference)
