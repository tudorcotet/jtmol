"""The bonded terms on internal coordinates against the terms of the dense
score function.

:mod:`jtmol.nonbonded.bonded` evaluates cartbonded, genbonded, the backbone
torsions, dunbrack, the disulfides and the reference energies from one flat
list of distances, angles and dihedrals. Every score type and the gradient
have to equal what the terms of :mod:`jtmol.score` give on the same padded
pose, for conformations of one pose and with the table of the reverse pass
on and off.
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jtmol
from jtmol.nonbonded import bonded
from jtmol.tests.conftest import from_pdb, prepared_ligand
from jtmol.score.common import take as take_module
from jtmol.score.score_types import ScoreType

DATA = os.path.join(os.path.dirname(__file__), "data")


def _with_generic_bonds(sfxn):
    """``sfxn`` with the two channels of genbonded its weights file leaves out."""
    sfxn.set_weight(ScoreType.gen_bond_length, 1.0)
    sfxn.set_weight(ScoreType.gen_bond_angle, 1.0)
    return sfxn


# Each structure with a score type it has to score, so that no case passes
# on zeros.
STRUCTURES = [
    pytest.param(from_pdb("pack_peptide.pdb"), ScoreType.dunbrack_rot, id="peptide"),
    pytest.param(from_pdb("1CGI.pdb"), ScoreType.disulfide, id="disulfides"),
    pytest.param(
        from_pdb("tmol1", "chem_mix.tmol1.pdb"), ScoreType.disulfide, id="d_residues_and_metal"
    ),
    pytest.param(
        from_pdb("nucleic", "protein_dna_small.pdb"), ScoreType.na_torsion, id="protein_dna"
    ),
    pytest.param(prepared_ligand, ScoreType.gen_torsions, id="prepared_ligand"),
]


def _conformations(pose, k):
    base = np.asarray(pose.coords, dtype=np.float64)
    rng = np.random.default_rng(0)
    return np.concatenate([base + 0.1 * rng.normal(size=base.shape) for _ in range(k)])


@pytest.mark.parametrize("structure, scored_type", STRUCTURES)
@pytest.mark.parametrize("tables", [False, True], ids=["scatter", "table"])
def test_every_score_type_and_the_gradient_equal_the_dense_terms(
    structure, scored_type, tables, monkeypatch
):
    monkeypatch.setattr(take_module, "use_tables", lambda: tables)
    pose, sfxn = structure()
    sfxn = _with_generic_bonds(sfxn)
    coords = _conformations(pose, 2)
    scorer = jtmol.fast_scorer(pose, coords, sfxn)
    engine, (padded_pose, state) = scorer._engine, scorer.args[:2]
    assert ("tab" in state["bonded"]) == tables
    padded = scorer.pad(coords)

    def listed(c):
        return {
            **engine.bonded(state["bonded"], c),
            **engine.rest_channels(padded_pose, state, c),
        }

    dense_state = engine.rest.setup_for_pose_stack(padded_pose)

    def dense(c):
        one = lambda x: engine.rest.score_by_term(padded_pose, dense_state, coords_override=x[None])
        return {st: v[:, 0] for st, v in jax.vmap(one)(c).items()}

    got, want = listed(padded), dense(padded)
    scored = [st for st in want if np.abs(np.asarray(want[st])).max() > 0]
    assert scored_type in scored
    # a type missing from the list engine's result is one that scores zero
    assert set(got) <= set(want) and set(scored) <= set(got)
    for st in got:
        np.testing.assert_allclose(
            np.asarray(got[st]), np.asarray(want[st]), rtol=1e-6, atol=1e-6, err_msg=st.name
        )

    total = lambda fn: lambda c: sum(jnp.sum(v) for v in fn(c).values())
    grad, dense_grad = jax.grad(total(listed))(padded), jax.grad(total(dense))(padded)
    assert np.isfinite(np.asarray(grad)).all()
    scale = np.abs(np.asarray(dense_grad)).max()
    np.testing.assert_allclose(np.asarray(grad), np.asarray(dense_grad), atol=1e-6 * scale)


def test_a_stack_of_poses_scores_as_each_pose_alone(monkeypatch):
    monkeypatch.setattr(take_module, "use_tables", lambda: True)
    sfxn = jtmol.beta2016_score_function()
    names = ["pack_peptide.pdb", "opth_peptide.pdb"]
    poses = [jtmol.pose_stack_from_pdb(os.path.join(DATA, name)) for name in names]
    n_pad = jtmol.fast_scorer(poses[0], sfxn=sfxn).args[0].coords.shape[1]
    scorers = [jtmol.fast_scorer(p, sfxn=sfxn, n_pad=n_pad) for p in poses]
    engine = scorers[0]._engine
    states = [s.args[1]["bonded"] for s in scorers]
    coords = jnp.stack([s.pad(np.asarray(p.coords, np.float64)) for s, p in zip(scorers, poses)])

    # the per-pose arrays with a leading stack axis, the tables once
    stacked = jax.tree.map(lambda *x: jnp.stack(x), *({**s, "tables": {}} for s in states))
    stacked["tables"] = states[0]["tables"]
    total = lambda state, c: sum(jnp.sum(v) for v in engine.bonded(state, c).values())
    together, grad = jax.value_and_grad(total, argnums=1)(stacked, coords)
    alone = [jax.value_and_grad(total, argnums=1)(s, c) for s, c in zip(states, coords)]
    # three of the score types are returned in float32, as the dense terms return them
    np.testing.assert_allclose(float(together), sum(float(v) for v, _ in alone), rtol=1e-7)
    for k, (_, g) in enumerate(alone):
        np.testing.assert_allclose(np.asarray(grad[k]), np.asarray(g), rtol=1e-9, atol=1e-9)


def test_the_flat_index_lists_distances_then_angles_then_dihedrals():
    pose = jtmol.pose_stack_from_pdb(os.path.join(DATA, "pack_peptide.pdb"))
    scorer = jtmol.fast_scorer(pose, exact_shapes=True)
    state = scorer.args[1]["bonded"]
    lengths = bonded._lengths(state)
    # the default weights leave two lists of genbonded out, and the peptide
    # has no cysteine
    assert ("cart", "length") in lengths and ("gen", "bond_length") not in lengths
    assert ("dis", "length") not in lengths
    atoms = sum(
        k * lengths[(part, name)] for part, name, k, _ in bonded._LISTS if (part, name) in lengths
    )
    assert state["idx"].shape == (1, atoms)
    # every listed atom is one of the pose
    idx = np.asarray(state["idx"])
    assert idx.max() < scorer.n_atoms and (idx >= -1).all() and (idx >= 0).any()
