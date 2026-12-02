"""The device builder of the neighbour lists against the host builder.

``FastScorer.rebuild`` builds its lists in one compiled call
(:mod:`jtmol.nonbonded.device_setup`); ``fast_scorer`` builds them on the
host. Both are asked for the lists of the same coordinates, and every array
the energy reads has to come out equal, element by element.
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jtmol
from jtmol.nonbonded import device_setup, fast, full_score
from jtmol.score.common import take as take_module
from jtmol.tests.conftest import from_pdb, prepared_ligand

DATA = os.path.join(os.path.dirname(__file__), "data")


STRUCTURES = [
    pytest.param(from_pdb("1ubq.pdb"), id="1ubq"),
    pytest.param(from_pdb("1CGI.pdb"), id="1CGI"),
    pytest.param(from_pdb("nucleic", "dna_4bp.pdb"), id="dna_duplex"),
    pytest.param(from_pdb("nucleic", "protein_dna_small.pdb"), id="protein_dna"),
    pytest.param(from_pdb("tmol1", "zn_sites.tmol1.pdb"), id="metal_site"),
    pytest.param(prepared_ligand, id="prepared_ligand"),
]


def _leaves(scorer) -> dict:
    flat, _ = jax.tree_util.tree_flatten_with_path(scorer.args[2])
    return {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in flat}


def _pairs(i, j, n_real) -> set:
    i, j = np.asarray(i), np.asarray(j)
    listed = (i < n_real) & (j < n_real)
    return set(zip(i[listed].tolist(), j[listed].tolist()))


def _listed(L, name) -> set:
    """The pairs of the list ``L`` in rows, and the same read from its back
    rows."""
    idx, back = np.asarray(L["idx"]), np.asarray(L["back"])
    entry, owner = idx.reshape(-1), np.repeat(np.asarray(L["atom"]), idx.shape[1])
    on = entry >> fast._ATOM_BITS > 0
    j = entry & ((1 << fast._ATOM_BITS) - 1)
    slot, late = back.reshape(-1), np.repeat(np.asarray(L["back_atom"]), back.shape[1])
    late, slot = late[slot >= 0], slot[slot >= 0]
    np.testing.assert_array_equal(j[slot], late, err_msg=name)
    assert sorted(slot.tolist()) == np.flatnonzero(on).tolist(), name
    for run, atoms in (("run", L["atom"]), ("back_run", L["back_atom"])):
        for atom, (first, count) in enumerate(np.asarray(L[run]).tolist()):
            assert (np.asarray(atoms)[first : first + count] == atom).all(), (name, run)
    return set(zip(owner[on].tolist(), j[on].tolist()))


def _host_only(monkeypatch):
    """Make a call of the host builder an error."""

    def no_host(*args, **kwargs):
        raise AssertionError("the lists were built on the host")

    monkeypatch.setattr(full_score, "setup_s2", no_host)


def _moved(pose, n_conformations, scale):
    base = np.asarray(pose.coords)
    rng = np.random.default_rng(0)
    return np.concatenate(
        [
            base + scale * rng.normal(size=base.shape).astype(base.dtype)
            for _ in range(n_conformations)
        ]
    )


@pytest.mark.parametrize("structure", STRUCTURES)
@pytest.mark.parametrize("skin", [1.0, full_score.STATIC_SKIN])
@pytest.mark.parametrize("tables", [False, True], ids=["scatters", "gather_tables"])
def test_device_lists_equal_host_lists(structure, skin, tables, monkeypatch):
    monkeypatch.setattr(take_module, "use_tables", lambda: tables)
    pose, sfxn = structure()
    first = jtmol.fast_scorer(pose, sfxn=sfxn, skin=skin)
    # one conformation, and the union list of three
    cases = [_moved(pose, 1, 0.2), _moved(pose, 3, 0.4)]
    host = [jtmol.fast_scorer(pose, coords, sfxn, skin=skin) for coords in cases]

    _host_only(monkeypatch)
    for coords, reference in zip(cases, host):
        device = first.rebuild(coords, reference.sizes)
        assert device.sizes == reference.sizes
        mine, theirs = _leaves(device), _leaves(reference)
        assert mine.keys() == theirs.keys()
        for name, expected in theirs.items():
            assert mine[name].dtype == expected.dtype, name
            np.testing.assert_array_equal(mine[name], expected, err_msg=name)

        # the lists as sets of pairs: the half list and each derived list
        n = device.n_atoms
        got, ref = device.args[2], reference.args[2]
        if tables:
            assert len(_listed(got["lj"], "LJ")) > 0
            assert _listed(got["lj"], "LJ") == _listed(ref["lj"], "LJ")
            for which in ("A", "B"):
                assert _listed(got["lk"][which], which) == _listed(ref["lk"][which], which)
        else:
            assert len(_pairs(got["lj"]["ei"], got["lj"]["ej"], n)) > 0
            assert _pairs(got["lj"]["ei"], got["lj"]["ej"], n) == _pairs(
                ref["lj"]["ei"], ref["lj"]["ej"], n
            )
            for which in ("A", "B"):
                a, b = got["lk"][which], ref["lk"][which]
                assert _pairs(a["i"]["idx"], a["j"]["idx"], n) == _pairs(
                    b["i"]["idx"], b["j"]["idx"], n
                )
        hydrogen, acceptor = (
            lambda x, k=k: np.asarray(x["hb"]["atoms"]["idx"])[:, k] for k in (1, 2)
        )
        assert _pairs(hydrogen(got), acceptor(got), n) == _pairs(hydrogen(ref), acceptor(ref), n)


def test_rebuilt_scorer_scores_as_the_host_built_one(monkeypatch):
    pose = jtmol.pose_stack_from_pdb(os.path.join(DATA, "pack_peptide.pdb"))
    coords = _moved(pose, 1, 0.3).astype(np.float64)
    reference = jtmol.fast_scorer(pose, coords)
    first = jtmol.fast_scorer(pose, np.asarray(pose.coords, dtype=np.float64))
    _host_only(monkeypatch)
    device = first.rebuild(coords, reference.sizes)
    value, grad = device.value_and_grad(coords)
    expected, expected_grad = reference.value_and_grad(coords)
    # equal arrays through one compiled program: nothing to round differently
    assert float(value) == float(expected)
    np.testing.assert_array_equal(np.asarray(grad), np.asarray(expected_grad))


def test_a_list_that_outgrows_its_length_is_built_again_at_the_length_it_needs(monkeypatch):
    pose = jtmol.pose_stack_from_pdb(os.path.join(DATA, "1ubq.pdb"))
    first = jtmol.fast_scorer(pose)
    # Shrunk to two thirds, the atoms have three times the neighbours.
    crowded = np.asarray(pose.coords) / 1.5
    reference = jtmol.fast_scorer(pose, crowded)
    assert reference.sizes["half"] > first.sizes["half"]

    _host_only(monkeypatch)
    rebuilt = first.rebuild(crowded)
    assert rebuilt.sizes == reference.sizes
    mine, theirs = _leaves(rebuilt), _leaves(reference)
    for name, expected in theirs.items():
        np.testing.assert_array_equal(mine[name], expected, err_msg=name)


def _stack_leaves(stacks) -> dict:
    """Per structure of the stacks of a batch scorer, the arrays of its
    setup and its coordinates."""
    out = {}
    for stack in stacks:
        treedef, shared = stack["layout"]
        for row in np.flatnonzero(stack["scored"]):
            once, own = iter(stack["shared"]), iter(stack["build"]())
            leaves = [np.asarray(next(once) if s else next(own)[row]) for s in shared]
            out[stack["rows"][row]] = (treedef, leaves, stack["refs"][row])
    return out


@pytest.mark.parametrize(
    "path",
    [
        ("1ubq.pdb",), ("nucleic", "protein_dna_small.pdb"), ("tmol1", "zn_sites.tmol1.pdb"),
        ("tmol1", "pcluster.tmol1.pdb"), ("tmol1", "chem_mix.tmol1.pdb"),
    ],
    ids=["protein", "protein_dna", "metal_site", "metal_cluster", "disulfides_and_metal"],
)  # fmt: skip
def test_connection_separations_equal_those_of_the_pose_stack(path):
    from jtmol.nonbonded import device_setup

    pose = jtmol.pose_stack_from_pdb(os.path.join(DATA, *path))
    tables = device_setup.palette_tables(
        pose.packed_block_types, jtmol.beta2016_score_function().param_db
    )
    found = device_setup.connection_separations(
        tables, pose.block_type_ind[0], pose.inter_residue_connections[0]
    )
    np.testing.assert_array_equal(
        np.asarray(found), np.minimum(np.asarray(pose.inter_block_bondsep)[0], 6)
    )


@pytest.mark.parametrize("tables", [False, True], ids=["scatters", "gather_tables"])
def test_batch_built_by_one_compiled_call_equals_the_host_built_one(tables, monkeypatch):
    from jtmol.nonbonded import batch

    monkeypatch.setattr(take_module, "use_tables", lambda: tables)
    # Peptides and a protein, a chain of D residues with two disulfides, and
    # a duplex and a metal site, which the host sets up.
    files = [
        ("pack_peptide.pdb",), ("opth_peptide.pdb",), ("1lu6_tmol.pdb",), ("1ubq.pdb",),
        ("nucleic", "dna_4bp.pdb"), ("tmol1", "zn_sites.tmol1.pdb"),
    ]  # fmt: skip
    poses = [jtmol.pose_stack_from_pdb(os.path.join(DATA, *f)) for f in files]
    with open(os.path.join(DATA, "tmol1", "chem_mix.tmol1.pdb")) as f:
        d_chain = "".join(
            line for line in f if line[:6] not in ("ATOM  ", "HETATM") or line[21] == "B"
        )
    poses.append(jtmol.pose_stack_from_pdb(d_chain))

    # The arrays of every structure, read as its stack is built: from the
    # calls of the compiled setup and, for the stacks of the host, before the
    # scorer writes them into its calls.
    leaves, by_device = {}, []
    steps, assemble = batch.BatchScorer._steps, batch.BatchScorer._assemble

    def watched(self, *args):
        for stack, made, count in steps(self, *args):
            leaves.update(_stack_leaves([{**stack, "build": lambda made=made: made}]))
            by_device.extend(i for i, scored in zip(stack["rows"], stack["scored"]) if scored)
            yield stack, made, count

    def keep(self, *args):
        leaves.update(_stack_leaves(self._stacks))
        return assemble(self, *args)

    monkeypatch.setattr(batch.BatchScorer, "_steps", watched)
    monkeypatch.setattr(batch.BatchScorer, "_assemble", keep)
    device = jtmol.batch_scorer(poses)
    assert sorted(by_device) == [0, 1, 2, 3, 6]
    mine = dict(leaves)
    leaves.clear()

    monkeypatch.setattr(batch.BatchScorer, "_served", lambda self, members, poses: [])
    host = jtmol.batch_scorer(poses)
    theirs = dict(leaves)

    assert sorted(mine) == sorted(theirs) == list(range(len(poses)))
    for i in range(len(poses)):
        assert mine[i][0] == theirs[i][0]
        np.testing.assert_array_equal(mine[i][2], theirs[i][2])
        for k, (got, expected) in enumerate(zip(mine[i][1], theirs[i][1])):
            assert got.dtype == expected.dtype, (i, k)
            np.testing.assert_array_equal(got, expected, err_msg=f"structure {i}, leaf {k}")

    # The two scorers stack the structures differently, so a structure sits
    # at other rows of the lists of its call and its sums round differently.
    energy, grads = device.value_and_grad()
    expected, expected_grads = host.value_and_grad()
    np.testing.assert_allclose(energy, expected, rtol=2e-6)
    for got, want in zip(grads, expected_grads):
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=2e-5 * np.abs(want).max())


@pytest.mark.parametrize("budget", [1 << 28, 9800, 1])
def test_conformations_searched_a_pass_at_a_time_give_the_union(budget, monkeypatch):
    """The pair search of several conformations sets the bits of each of
    them, whatever the number of conformations that fit in a pass."""
    rng = np.random.default_rng(0)
    n = 70
    refs = jnp.asarray(rng.normal(scale=6.0, size=(5, n, 3)).astype(np.float32))
    real = jnp.asarray(np.arange(n) < 64)
    one_by_one = [
        np.asarray(device_setup._neighbour_words(refs[r : r + 1], real, 6.0)) for r in range(5)
    ]
    monkeypatch.setattr(device_setup, "_PAIR_TESTS", budget)
    words = np.asarray(device_setup._neighbour_words(refs, real, 6.0))
    assert words.any()
    np.testing.assert_array_equal(words, np.bitwise_or.reduce(one_by_one))


def test_constants_do_not_depend_on_what_was_scored_before(monkeypatch):
    """Structures whose atoms have different parameter sets, scored in both
    orders by scorers and batches with lists built on the host and by the
    compiled setup: the same tables of constants, numbers, energies and
    gradients, bit by bit."""
    monkeypatch.setattr(take_module, "use_tables", lambda: True)
    # a zinc site has parameter sets the palette of the peptide lacks
    files = [("pack_peptide.pdb",), ("tmol1", "zn_sites.tmol1.pdb")]
    poses = [jtmol.pose_stack_from_pdb(os.path.join(DATA, *f)) for f in files]

    def scored(order):
        full_score._ENGINES.clear()
        fast._pair_types.cache_clear()
        for pose in poses:
            pose.packed_block_types.__dict__.pop("device_setup_tables", None)
        out = {}
        for i in order:
            pose = poses[i]
            host = jtmol.fast_scorer(pose)
            device = host.rebuild(pose.coords)
            for way, scorer in (("host", host), ("device", device)):
                out[i, way] = *scorer.value_and_grad(pose.coords), _leaves(scorer)
            for way in ("batch", "batch from kept layout"):
                out[i, way] = jtmol.batch_scorer([pose]).value_and_grad()
        out["batch"] = jtmol.batch_scorer(poses).value_and_grad()
        return out

    first, second = scored([0, 1]), scored([1, 0])
    assert first.keys() == second.keys()
    for key, expected in first.items():
        jax.tree.map(np.testing.assert_array_equal, second[key], expected)
    # Both palettes read one table of the database, so a number means the
    # same parameters in both.
    for name in ("['lj']['pairs']", "['lk']['pairs']"):
        np.testing.assert_array_equal(first[0, "host"][2][name], first[1, "host"][2][name])
