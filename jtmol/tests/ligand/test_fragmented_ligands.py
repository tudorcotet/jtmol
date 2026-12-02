"""A ligand cut into fragments by the ``tmol_fragment_id`` annotation, against tmol 1.0.0.

``data/ligand_tmol1/fragments_ada_pocket.cif`` holds the residues within 4.5 Å
of the ligand of tmol's ``protein_ligand_test/ada`` complex, and
``fragments_ada_lg1.tmol`` is that ligand's params file from the same
directory. tmol 1.0.0 cut the ligand at two bridge bonds, C3-C4 and C5-N1, and
the reference holds the block types, connections, split-block mapping,
coordinates, weighted beta2016 energies and per-fragment interaction energies
of the pose it built. No residue is prepared here, so Open Babel is not needed.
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
from jtmol.io.structure_io import atom_array_from_file  # noqa: E402
from jtmol.ligand import FRAGMENT_ID_ANNOTATION  # noqa: E402

DATA = pathlib.Path(__file__).parent.parent / "data" / "ligand_tmol1"
REFERENCE = json.loads((DATA / "fragments_ada_pocket.json").read_text())


def _build(fragmented):
    structure = atom_array_from_file(str(DATA / "fragments_ada_pocket.cif"))
    if fragmented:
        ligand = structure.res_name == "LG1"
        ids = np.zeros(structure.array_length(), dtype=np.int32)
        ids[ligand] = [REFERENCE["fragment_of"][str(name)] for name in structure.atom_name[ligand]]
        structure.set_annotation(FRAGMENT_ID_ANNOTATION, ids)
    pose, context = jtmol.pose_stack_from_atom_array(
        structure,
        prepare_ligands=True,
        no_optH=True,
        ligand_params_files=[str(DATA / "fragments_ada_lg1.tmol")],
        return_context=True,
    )
    sfxn = jtmol.beta2016_score_function(param_db=context.parameter_database)
    return pose, sfxn, sfxn.render_whole_pose_scoring_module(pose)


def _weighted(module, coords):
    scores = np.asarray(module(coords, sum_terms=False))[:, 0]
    return dict(zip((st.name for st in module.score_types), scores.tolist()))


def _block_types(pose):
    types = pose.packed_block_types.active_block_types
    return [types[int(i)] for i in np.asarray(pose.block_type_ind)[0] if i >= 0]


@pytest.fixture(scope="module")
def fragmented():
    return _build(fragmented=True)


def test_fragmented_pose_matches_tmol(fragmented):
    pose, sfxn, module = fragmented
    block_types = _block_types(pose)
    assert [bt.name for bt in block_types] == [b["type"] for b in REFERENCE["blocks"]]

    offsets = np.asarray(pose.block_coord_offset)[0]
    connections = np.asarray(pose.inter_residue_connections)[0]
    coords = np.array(pose.coords, dtype=np.float64)
    for block, (bt, ref) in enumerate(zip(block_types, REFERENCE["blocks"])):
        assert [atom.name for atom in bt.atoms] == ref["atoms"]
        assert connections[block, : len(bt.connections)].tolist() == ref["conn"]
        coords[0, offsets[block] : offsets[block] + bt.n_atoms] = ref["coords"]
    fragments = [bt for bt in block_types if bt.is_ligand_fragment]
    assert [bt.name for bt in fragments] == ["LG1.1", "LG1.2", "LG1.3"]
    assert all(c.name.startswith("conn_") for bt in fragments for c in bt.connections)

    types = pose.packed_block_types.active_block_types
    assert [
        [
            e.block_ind,
            e.group_ind,
            types[e.orig_block_type_ind].name,
            e.split_to_orig_atom_inds.tolist(),
            e.orig_residue_label,
            e.orig_chain_label,
        ]
        for e in pose.split_block_mapping.entries
    ] == REFERENCE["mapping"]

    pose = pose.replace(coords=jnp.asarray(coords, dtype=pose.coords.dtype))
    mine = _weighted(module, pose.coords)
    for term, value in REFERENCE["weighted"].items():
        assert mine[term] == pytest.approx(value, abs=1e-3, rel=1e-5), term

    partner = np.asarray(pose.block_type_ind) >= 0
    partner[0, REFERENCE["fragment_blocks"]] = False
    result = jtmol.calculate_fragment_interactions(pose, partner, sfxn=sfxn)
    assert [e.block_ind for e in result.mapping] == REFERENCE["fragment_blocks"]
    pair_module = sfxn.render_block_pair_scoring_module(pose, interaction_only=True)
    scores = np.asarray(result.scores)[:, 0]
    for index, score_type in enumerate(pair_module.score_types):
        expected = REFERENCE["interactions"].get(score_type.name, [0.0, 0.0, 0.0])
        np.testing.assert_allclose(
            scores[index], expected, atol=1e-3, rtol=1e-5, err_msg=score_type.name
        )

    with pytest.raises(TypeError):
        jtmol.calculate_fragment_interactions(pose, partner.astype(int), sfxn=sfxn)
    with pytest.raises(ValueError):
        jtmol.calculate_fragment_interactions(pose, np.asarray(pose.block_type_ind) >= 0, sfxn=sfxn)


def test_fragmented_ligand_scores_as_the_whole_ligand(fragmented):
    """Cutting a ligand changes no term's total, as tmol 1.0.0 holds to 1e-3."""
    pose, _, module = fragmented
    whole_pose, _, whole_module = _build(fragmented=False)
    whole = _weighted(whole_module, whole_pose.coords)
    for term, value in _weighted(module, pose.coords).items():
        assert value == pytest.approx(whole[term], abs=1e-3, rel=1e-3), term
    for term, value in REFERENCE["whole_weighted"].items():
        assert whole[term] == pytest.approx(value, abs=2e-3, rel=1e-4), term


def test_fragments_export_as_the_original_residue(fragmented):
    pose = fragmented[0]
    split = jtmol.atom_array_from_pose_stack(pose, merge_fragments=False)
    merged = jtmol.atom_array_from_pose_stack(pose)
    assert {"LG1.1", "LG1.2", "LG1.3"} <= set(split.res_name.tolist())
    assert "LG1" in set(merged.res_name.tolist())
    assert not any(name.startswith("LG1.") for name in merged.res_name.tolist())
    restored = jtmol.recombine_fragmented_ligands(split, pose)
    assert restored.res_name.tolist() == merged.res_name.tolist()
    assert restored.res_id.tolist() == merged.res_id.tolist()
    # one pose of a stack keeps its own entries
    assert len(pose[0].split_block_mapping.entries) == 3


def test_prepared_ligand_complex_through_every_scoring_path():
    """The pocket with its whole ligand: block pairs and the neighbour-list
    scorer give the dense energies, and the packer keeps the free ligand
    where it is, as tmol does."""
    pose, sfxn, module = _build(fragmented=False)
    dense = np.asarray(module(pose.coords, sum_terms=False))[:, 0]
    by_term = dict(zip((st.name for st in module.score_types), dense))

    pairs = sfxn.render_block_pair_scoring_module(pose)
    summed = np.asarray(pairs(pose.coords, sum_terms=False))[:, 0].sum(axis=(1, 2))
    for score_type, value in zip(pairs.score_types, summed):
        if score_type.name in by_term:
            assert value == pytest.approx(by_term[score_type.name], abs=1e-3, rel=1e-5), (
                score_type.name
            )

    fast = jtmol.fast_scorer(pose, sfxn=sfxn)
    total = float(np.ravel(np.asarray(fast(np.asarray(pose.coords))))[0])
    assert total == pytest.approx(float(dense.sum()), abs=1e-3)

    packed = jtmol.pack_rotamers(pose, sfxn, seed=0)
    assert np.isfinite(np.asarray(packed.coords)).all()
    assert _block_types(packed)[-1].name == "LG1"
    start = int(np.asarray(pose.block_coord_offset)[0, len(_block_types(pose)) - 1])
    np.testing.assert_allclose(
        np.asarray(packed.coords)[0, start:], np.asarray(pose.coords)[0, start:]
    )
