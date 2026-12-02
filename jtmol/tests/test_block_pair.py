"""Block-pair energies and the rendered scoring modules, against tmol 1.0.0.

``data/tmol1/1lu6_block_pairs.json`` holds every nonzero entry of the
unweighted block-pair tensor that tmol 1.0.0 computes for
``data/1lu6_tmol.pdb`` (14 residues) with beta2016.sfxn in float64.
``scripts/block_pair_parity_vs_tmol.py`` runs the same comparison on larger
structures. The PDB keeps three decimals of the coordinates tmol scored, which
moves single entries by up to a few 1e-4.
"""

from __future__ import annotations

import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jtmol
from jtmol.ops import block_energies, per_residue_block_pair_energies
from jtmol.pose.constraint_set import ConstraintSet
from jtmol.pose.pose_stack_builder import PoseStackBuilder
from jtmol.score import scoring_module
from jtmol.score.constraint import ConstraintEnergyTerm
from jtmol.score.score_types import ScoreType

DATA = os.path.join(os.path.dirname(__file__), "data")
PEPTIDE = os.path.join(DATA, "1lu6_tmol.pdb")
CYCLIC = os.path.join(DATA, "tmol1", "cyclic_1jbl.tmol1.pdb")
with open(os.path.join(DATA, "tmol1", "1lu6_block_pairs.json")) as f:
    TMOL_1_0 = json.load(f)

# Constraints on the peptide as (function, atoms as [block, name], params), and
# the block-pair entries [block_i, block_j, energy] tmol 1.0.0 gives for them.
# A constraint sits at [block of its first atom, next block in its atom list].
CONSTRAINTS = [
    ("harmonic", [[9, "CA"], [2, "CA"]], [5.0, 0.7]),
    ("circularharmonic", [[3, "C"], [4, "N"], [4, "CA"], [4, "C"]], [1.0, 0.3, 0.1]),
    ("harmonic", [[0, "N"], [13, "O"]], [18.9823, 0.25]),
    ("harmonic_coordinate", [[5, "CA"]], [0.0, 12.916, 24.761, 18.211, 0.5]),
    ("bounded", [[1, "CA"], [11, "CA"]], [14.5213, 15.5213, 0.8, 0.5]),
    ("circularharmonic", [[6, "N"], [6, "CA"], [6, "C"], [6, "O"]], [-3.0, 0.5, 0.0]),
    ("harmonic", [[2, "CA"], [9, "CA"]], [6.0, 1.5]),
]
TMOL_1_0_CONSTRAINT_ENTRIES = [
    [0, 13, 3.999980745091855], [1, 11, 1.5624236675275107],
    [2, 9, 9.973873413589128], [3, 4, 90.64452604280321],
    [5, 5, 1.5200016784692705], [6, 6, 28.60625143544701],
    [9, 2, 67.17479234466376],
]  # fmt: skip

# Weighted energy per residue from tmol 1.0.0:
# tmol.ops.per_residue_block_pair_energies(block_pair_scorer(coords)).
TMOL_1_0_PER_RESIDUE = [
    2.35287919, -0.45479695, 1.04053894, -1.35985683, -0.14443064, 2.65161391,
    1.95995039, -0.8646702, -5.30051442, -1.73347858, -2.37276217, -0.63669059,
    0.69727641, 2.25285887,
]  # fmt: skip


@pytest.fixture(scope="module")
def peptide():
    pose = jtmol.pose_stack_from_pdb(PEPTIDE)
    sfxn = jtmol.beta2016_score_function()
    scorer = sfxn.render_block_pair_scoring_module(pose)
    coords = jnp.asarray(pose.coords, dtype=jnp.float64)
    unweighted = np.asarray(scorer(coords, sum_terms=False, apply_weights=False))
    return pose, sfxn, scorer, coords, unweighted


def test_score_types_follow_upstream_order(peptide):
    _, sfxn, scorer, _, _ = peptide
    mine = [st.name for st in sfxn.all_score_types()]
    assert scorer.score_types == sfxn.all_score_types()
    assert len(set(mine)) == len(mine)
    shared = [name for name in TMOL_1_0["score_types"] if name in mine]
    assert len(shared) >= 22
    assert [name for name in mine if name in shared] == shared


def _assert_entries_match(sfxn, unweighted, reference):
    n = reference["n_blocks"]
    assert unweighted.shape == (len(sfxn.all_score_types()), 1, n, n)
    for st, mine in zip(sfxn.all_score_types(), unweighted[:, 0]):
        ref = np.zeros((n, n))
        for i, j, energy in reference["entries"].get(st.name, []):
            ref[i, j] = energy
        np.testing.assert_allclose(mine, ref, atol=1e-3, err_msg=st.name)


def test_entries_match_tmol_1_0(peptide):
    _, sfxn, _, _, unweighted = peptide
    _assert_entries_match(sfxn, unweighted, TMOL_1_0)


def test_protein_dna_entries_match_tmol_1_0(peptide):
    """Seven residues and nine nucleotides; tmol 1.0.0 scored the file's atoms."""
    sfxn = peptide[1]
    with open(os.path.join(DATA, "nucleic", "protein_dna_small_block_pairs.json")) as f:
        reference = json.load(f)
    pose = jtmol.pose_stack_from_file(os.path.join(DATA, "nucleic", "protein_dna_small.pdb"))
    scorer = sfxn.render_block_pair_scoring_module(pose)
    coords = jnp.asarray(pose.coords, dtype=jnp.float64)
    unweighted = np.asarray(scorer(coords, sum_terms=False, apply_weights=False))
    _assert_entries_match(sfxn, unweighted, reference)
    # the nucleic-acid torsions of a nucleotide stay on the diagonal
    na_torsion = unweighted[sfxn.all_score_types().index(ScoreType.na_torsion), 0]
    assert np.count_nonzero(np.diag(na_torsion)) == 9
    assert not (na_torsion - np.diag(np.diag(na_torsion))).any()


def test_pairs_are_stored_once_and_sum_to_the_whole_pose(peptide):
    pose, sfxn, scorer, coords, unweighted = peptide
    assert not np.tril(unweighted, -1).any()
    whole = sfxn.render_whole_pose_scoring_module(pose)
    per_term = np.asarray(whole(coords, sum_terms=False, apply_weights=False))
    assert per_term.shape == unweighted.shape[:2]
    np.testing.assert_allclose(unweighted.sum(axis=(2, 3)), per_term, atol=1e-4)

    total = np.asarray(whole(coords))
    np.testing.assert_allclose(total, np.asarray(sfxn(pose)), atol=1e-4)
    np.testing.assert_allclose(np.asarray(scorer(coords)).sum(axis=(1, 2)), total, atol=1e-4)


def test_sum_terms_and_apply_weights(peptide):
    _, sfxn, scorer, coords, unweighted = peptide
    weights = np.array([sfxn.get_weight(st) for st in sfxn.all_score_types()])
    weighted = unweighted * weights[:, None, None, None]
    np.testing.assert_allclose(np.asarray(scorer(coords, sum_terms=False)), weighted, atol=1e-9)
    np.testing.assert_allclose(np.asarray(scorer(coords)), weighted.sum(axis=0), atol=1e-9)
    np.testing.assert_allclose(
        np.asarray(scorer(coords, apply_weights=False)),
        unweighted.sum(axis=0),
        atol=1e-9,
    )


def test_per_residue_energies_match_tmol_1_0(peptide):
    pose, sfxn, scorer, coords, _ = peptide
    pairs = scorer(coords)
    per_residue = np.asarray(per_residue_block_pair_energies(pairs))
    np.testing.assert_allclose(per_residue[0], TMOL_1_0_PER_RESIDUE, atol=2e-3)
    np.testing.assert_allclose(per_residue.sum(), np.asarray(pairs).sum(), atol=1e-9)
    by_term = per_residue_block_pair_energies(scorer(coords, sum_terms=False))
    np.testing.assert_allclose(np.asarray(by_term).sum(axis=0), per_residue, atol=1e-9)

    ljatr = np.asarray(scorer(coords, sum_terms=False))[
        sfxn.all_score_types().index(ScoreType.fa_ljatr), 0
    ]
    expected = [ljatr[b].sum() + ljatr[:, b].sum() - ljatr[b, b] for b in (0, 5, 13)]
    np.testing.assert_allclose(
        block_energies(sfxn, pose, ScoreType.fa_ljatr, 0, [0, 5, 13]),
        expected,
        atol=1e-4,
    )


def test_score_interactions_and_interaction_only(peptide):
    pose, sfxn, scorer, coords, unweighted = peptide
    index = np.array([[0, 3], [2, 9], [5, 6]])
    picked = unweighted[:, :, index[:, 0], index[:, 1]].sum(axis=-1)
    np.testing.assert_allclose(
        np.asarray(scorer.score_interactions(coords, index, sum_terms=False, apply_weights=False)),
        picked,
        atol=1e-9,
    )
    assert scorer.score_interactions(coords, index).shape == (1,)
    with pytest.raises(ValueError):
        scorer.score_interactions(coords, index[:, 0])

    # Dunbrack and ref only fill the diagonal and are left out; every pair of
    # distinct blocks is unchanged.
    off_diagonal = sfxn.render_block_pair_scoring_module(pose, interaction_only=True)
    partial = np.asarray(off_diagonal(coords, sum_terms=False, apply_weights=False))
    types = sfxn.all_score_types()
    for st in (ScoreType.dunbrack_rot, ScoreType.dunbrack_semirot, ScoreType.ref):
        assert unweighted[types.index(st)].any()
        assert not partial[types.index(st)].any()
    np.testing.assert_allclose(np.triu(partial, 1), np.triu(unweighted, 1), atol=1e-9)


def test_gradient_of_an_interface_energy(peptide):
    _, sfxn, scorer, coords, _ = peptide
    # rama, omega, disulfide and ref come back in float32, which is too coarse
    # for a finite difference; the other channels carry the precision of coords.
    single_precision = (
        ScoreType.rama, ScoreType.omega, ScoreType.disulfide, ScoreType.ref
    )  # fmt: skip
    weights = jnp.asarray(
        [0.0 if st in single_precision else sfxn.get_weight(st) for st in sfxn.all_score_types()]
    )

    def interface(c):
        per_term = scorer(c, sum_terms=False, apply_weights=False)
        return jnp.sum(weights * per_term[:, 0, :7, 7:].sum(axis=(1, 2)))

    gradient = jax.jit(jax.grad(interface))(coords)
    assert bool(jnp.isfinite(gradient).all())
    direction = np.random.default_rng(0).normal(size=coords.shape)
    direction /= np.linalg.norm(direction)
    h = 1e-4
    finite_difference = (interface(coords + h * direction) - interface(coords - h * direction)) / (
        2 * h
    )
    assert float(jnp.sum(gradient * direction)) == pytest.approx(
        float(finite_difference), rel=1e-5, abs=1e-7
    )


def test_vmap_over_conformations(peptide):
    _, _, scorer, coords, unweighted = peptide
    batch = jnp.stack([coords, coords + 0.01])
    out = jax.vmap(lambda c: scorer(c, sum_terms=False, apply_weights=False))(batch)
    assert out.shape == (2,) + unweighted.shape
    np.testing.assert_allclose(np.asarray(out[0]), unweighted, atol=1e-9)
    # A rigid shift changes nothing.
    np.testing.assert_allclose(np.asarray(out[1]), unweighted, atol=1e-6)


def test_is_stale(peptide):
    _, _, scorer, coords, _ = peptide
    assert not scorer.is_stale(coords)
    assert not scorer.is_stale(coords + 0.25)
    assert scorer.is_stale(coords.at[0, 3, 0].add(0.6))
    assert scorer.is_stale(coords.at[0, 3, 0].set(jnp.nan))


def test_poses_of_a_stack_score_as_they_do_alone(peptide):
    pose, sfxn, _, _, unweighted = peptide
    stack = PoseStackBuilder.from_poses([pose, jtmol.pose_stack_from_pdb(CYCLIC)])
    coords = jnp.asarray(stack.coords, dtype=jnp.float64)
    pairs = np.asarray(
        sfxn.render_block_pair_scoring_module(stack)(coords, sum_terms=False, apply_weights=False)
    )
    assert pairs.shape[1] == 2
    assert not np.tril(pairs, -1).any()
    n = unweighted.shape[-1]
    np.testing.assert_allclose(pairs[:, 0, :n, :n], unweighted[:, 0], atol=1e-5)

    whole = sfxn.render_whole_pose_scoring_module(stack)
    per_term = np.asarray(whole(coords, sum_terms=False, apply_weights=False))
    np.testing.assert_allclose(pairs.sum(axis=(2, 3)), per_term, atol=1e-4)
    # The closing peptide bond of the cyclic peptide joins the last block to
    # the first; its rama and omega energies sit in the corner.
    rama = pairs[sfxn.all_score_types().index(ScoreType.rama), 1]
    last = int((np.asarray(stack.block_type_ind)[1] >= 0).sum()) - 1
    assert rama[0, last] != 0.0


def _constraint_score_function(ref_weight=None):
    sfxn = jtmol.ScoreFunction(jtmol.ParameterDatabase.get_default())
    sfxn.set_weight(ScoreType.constraint, 1.0)
    if ref_weight is not None:
        sfxn.set_weight(ScoreType.ref, 1.0)
        sfxn.set_weight(ScoreType.ref, ref_weight)
    return sfxn


def test_constraint_entries_match_tmol_1_0(peptide):
    pose, _, _, coords, _ = peptide
    constraints = ConstraintSet.create_empty(pose.n_poses)
    for fn, atoms, params in CONSTRAINTS:
        index = [[[0, b, pose.block_type(0, b).atom_to_idx[name]] for b, name in atoms]]
        constraints = constraints.add_constraints(
            getattr(ConstraintEnergyTerm, fn),
            np.array(index, dtype=np.int32),
            np.array([params]),
        )
    constrained = pose.replace(constraint_set=constraints)
    sfxn = _constraint_score_function()
    scorer = sfxn.render_block_pair_scoring_module(constrained)
    pairs = np.asarray(scorer(coords, sum_terms=False, apply_weights=False))
    n = pose.max_n_blocks
    assert pairs.shape == (1, 1, n, n)
    reference = np.zeros((n, n))
    for i, j, energy in TMOL_1_0_CONSTRAINT_ENTRIES:
        reference[i, j] = energy
    np.testing.assert_allclose(pairs[0, 0], reference, atol=1e-3)
    whole = sfxn.render_whole_pose_scoring_module(constrained)
    np.testing.assert_allclose(pairs.sum(), np.asarray(whole(coords))[0], rtol=1e-6)

    # Without constraints the term scores nothing.
    assert not np.asarray(sfxn.render_block_pair_scoring_module(pose)(coords)).any()


def test_term_without_a_block_pair_module(peptide, monkeypatch):
    pose, _, _, coords, _ = peptide
    known = dict(scoring_module._BLOCK_PAIRS_FOR_TERM)
    del known["ConstraintEnergyTerm"], known["RefEnergyTerm"]
    monkeypatch.setattr(scoring_module, "_BLOCK_PAIRS_FOR_TERM", known)

    # The pose has no constraints, so the constraint term needs no module.
    scorer = _constraint_score_function().render_block_pair_scoring_module(pose)
    assert not scorer.unscored_types
    assert not np.asarray(scorer(coords, apply_weights=False)).any()

    # The reference term scores every residue: an error while it is weighted,
    # zeros that cannot be read unweighted once it is not.
    with pytest.raises(NotImplementedError, match="RefEnergyTerm"):
        _constraint_score_function(1.0).render_block_pair_scoring_module(pose)
    scorer = _constraint_score_function(0.0).render_block_pair_scoring_module(pose)
    assert scorer.unscored_types == [ScoreType.ref]
    assert not np.asarray(scorer(coords)).any()
    with pytest.raises(NotImplementedError, match="ref"):
        scorer(coords, apply_weights=False)


def test_modules_render_for_separately_built_poses():
    """A second pose of the same structure, or a second module for one pose,
    scores like the first."""
    import jtmol

    path = "jtmol/tests/data/1lu6_tmol.pdb"
    sfxn = jtmol.beta2016_score_function()
    first, second = jtmol.pose_stack_from_pdb(path), jtmol.pose_stack_from_pdb(path)
    totals = [
        float(np.asarray(sfxn.render_whole_pose_scoring_module(p)(p.coords)).sum())
        for p in (first, second)
    ]
    assert totals[0] == pytest.approx(totals[1], abs=1e-6)
    pairs = [
        float(np.asarray(sfxn.render_block_pair_scoring_module(p)(p.coords)).sum())
        for p in (first, first, second)
    ]
    assert pairs == pytest.approx([totals[0]] * 3, abs=1e-3)
