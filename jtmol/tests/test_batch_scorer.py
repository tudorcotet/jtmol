"""``jtmol.batch_scorer`` against ``jtmol.fast_scorer`` on each structure alone."""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jtmol.nonbonded.batch import _chunks, _stack_sizes

DATA = os.path.join(os.path.dirname(__file__), "data")


def _pose(name: str):
    """A structure of the test data in double precision."""
    import jtmol

    pose = jtmol.pose_stack_from_pdb(os.path.join(DATA, name))
    return pose.replace(coords=jnp.asarray(pose.coords, dtype=jnp.float64))


def _without_last_residues(pdb_path: str, n: int) -> list:
    """PDB texts of the chain with its last 0 to ``n - 1`` residues removed."""
    with open(pdb_path) as fh:
        lines = fh.read().splitlines()
    last = max(int(line[22:26]) for line in lines if line.startswith("ATOM"))
    return [
        "\n".join(
            line for line in lines if not (line.startswith("ATOM") and int(line[22:26]) > last - k)
        )
        for k in range(n)
    ]


def test_chunks_sort_by_size_and_hold_a_power_of_two():
    cells = [50, 100, 50, 100, 50, 50, 50]
    assert _chunks(cells, 200, 0) == [(100, [1, 3]), (50, [0, 2, 4, 5]), (50, [6])]
    # A structure larger than max_atoms still gets a chunk of one.
    assert _chunks([300, 50], 200, 0) == [(300, [0]), (50, [1])]
    assert _chunks([], 200) == []


def test_chunks_trade_padding_against_calls():
    # Free calls: every cell keeps its own chunk and nothing is padded up.
    assert _chunks([100, 50, 50], 400, 0) == [(100, [0]), (50, [1, 2])]
    # A call that costs 1,000 atoms: one call of four stacked structures
    # (400 padded atoms) beats two calls (200 padded atoms).
    assert _chunks([100, 50, 50], 400, 1000) == [(100, [0, 1, 2])]
    # Five structures are one stack of eight with three copies, or a stack of
    # four and a stack of one, whichever costs less.
    assert _stack_sizes(5, 8, 100, 300) == [8]
    assert _stack_sizes(5, 8, 100, 150) == [4, 1]
    assert _stack_sizes(21, 8, 100, 0) == [8, 8, 4, 1]


def test_batch_scorer_matches_fast_scorer_on_each_structure(pdb_1ubq, pdb_1qys, monkeypatch):
    """Eleven structures of two sizes in three compiled calls of one shape.

    The batch holds more atoms than one call may, so its structures are
    dealt into three calls from the largest down. The calls come out alike
    and run one compiled program. On a CPU with several threads the batch
    is dealt into a call for each of them.
    """
    import jtmol
    from jtmol.nonbonded import full_score
    from jtmol.nonbonded.full_score import bucket

    # one thread: the calls follow from the atoms alone
    monkeypatch.setattr(full_score, "_WORKERS", 1)

    sfxn = jtmol.beta2016_score_function()
    texts = _without_last_residues(pdb_1qys, 6) + _without_last_residues(pdb_1ubq, 5)
    poses = [jtmol.pose_stack_from_pdb(text) for text in texts]
    poses = [p.replace(coords=jnp.asarray(p.coords, dtype=jnp.float64)) for p in poses]
    sizes = [p.coords.shape[1] for p in poses]
    assert len(set(sizes)) == len(sizes)
    large, small = bucket(sizes[0] + 5), bucket(sizes[-1] + 5)
    assert {bucket(n + 5) for n in sizes} == {large, small}

    scorer = jtmol.batch_scorer(poses, sfxn, max_atoms=4 * large)
    assert [(size, len(members)) for _, size, members in scorer.calls] == [(4, 4), (4, 4), (4, 3)]
    assert len({n_atoms for n_atoms, _, _ in scorer.calls}) == 1
    assert scorer.calls[0][0] <= 4 * large
    assert sorted(i for _, _, members in scorer.calls for i in members) == list(range(11))
    # one layout, so one compiled program
    assert len({id(layout) for layout, _, _ in scorer._calls}) == 1

    # The tables of the database are passed once, not once per call.
    first, second = ({id(x): x.nbytes for x in arrays} for _, arrays, _ in scorer._calls[:2])
    common = sum(size for key, size in first.items() if key in second)
    assert common > 4 * sum(size for key, size in first.items() if key not in second)

    energies, grads = scorer.value_and_grad()
    # The energy alone and the energy beside a gradient come from two
    # compiled programs, which round a pair's energy independently. Some of
    # the bonded terms are sums in float32.
    np.testing.assert_allclose(scorer(), energies, rtol=1e-7)
    for i, pose in enumerate(poses):
        value, grad = jtmol.fast_scorer(pose, sfxn=sfxn).value_and_grad(pose.coords)
        # The ref term sums in float32, so the bound is a float32 one.
        np.testing.assert_allclose(energies[i], float(value), rtol=1e-7)
        np.testing.assert_allclose(grads[i], np.asarray(grad[0]), rtol=1e-8, atol=1e-7)

    # Padding atoms get exactly zero gradient, and an energy that belongs
    # to no structure is exactly zero.
    for (_, _, members), starts, (energy, grad) in zip(
        scorer.calls, scorer.starts, scorer.run(grad=True)
    ):
        grad = np.array(grad)
        for i, start in zip(members, starts):
            grad[start : start + sizes[i]] = 0
        assert not grad.any()
        assert not np.asarray(energy)[len(members) :].any()

    monkeypatch.setattr(full_score, "_WORKERS", 4)
    threaded = jtmol.batch_scorer(poses, sfxn)
    # on a CPU no call holds more than a thread's share of the atoms
    if jax.default_backend() == "cpu":
        assert len(threaded.calls) >= 4
        assert len({id(layout) for layout, _, _ in threaded._calls}) == 1
    else:
        assert len(threaded.calls) == 1
    again, again_grads = threaded.value_and_grad()
    np.testing.assert_allclose(again, energies, rtol=1e-7)
    for got, want in zip(again_grads, grads):
        np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-7)


def test_structures_of_any_sizes_share_a_call_with_gather_tables(monkeypatch):
    """A peptide, a protein with disulfides and ubiquitin in one call, on
    the lists an accelerator reads: every structure scores as it does alone."""
    import os

    import jtmol
    from jtmol.score.common import take

    monkeypatch.setattr(take, "use_tables", lambda: True)
    monkeypatch.setattr("jtmol.nonbonded.full_score._WORKERS", 1)
    data = os.path.join(os.path.dirname(__file__), "data")
    names = ("pack_peptide.pdb", "1ubq.pdb", "1lu6_tmol.pdb", "pack_peptide.pdb")
    poses = [jtmol.pose_stack_from_pdb(os.path.join(data, name)) for name in names]
    poses = [p.replace(coords=jnp.asarray(p.coords, dtype=jnp.float64)) for p in poses]
    scorer = jtmol.batch_scorer(poses)
    assert [(size, sorted(members)) for _, size, members in scorer.calls] == [(4, [0, 1, 2, 3])]
    energies, grads = scorer.value_and_grad()
    # Two compiled programs, and the parameters of the pairs are float32.
    np.testing.assert_allclose(scorer(), energies, rtol=1e-7, atol=1e-5)
    np.testing.assert_allclose(energies[0], energies[3], rtol=1e-12)
    for i, pose in enumerate(poses[:3]):
        value, grad = jtmol.fast_scorer(pose).value_and_grad(pose.coords)
        np.testing.assert_allclose(energies[i], float(value), rtol=1e-7)
        np.testing.assert_allclose(grads[i], np.asarray(grad[0]), rtol=1e-8, atol=1e-7)


def test_proteins_of_several_size_cells_built_by_the_compiled_setup(monkeypatch):
    """Five proteins of 600 to 4,400 atoms on the lists an accelerator reads,
    which the compiled setup builds a size cell at a time: they share one
    call, and every structure scores as it does alone."""
    import jtmol
    from jtmol.score.common import take

    monkeypatch.setattr(take, "use_tables", lambda: True)
    monkeypatch.setattr("jtmol.nonbonded.full_score._WORKERS", 1)
    names = ("1ubq.pdb", "1qys.pdb", "2OOB.pdb", "7OPB.pdb", "1CGI.pdb")
    poses = [_pose(name) for name in names]
    scorer = jtmol.batch_scorer(poses)
    # the stacks of the cells read the same tables, so they share one call
    assert len(scorer.calls) == 1
    energies, grads = scorer.value_and_grad()
    for i, pose in enumerate(poses):
        value, grad = jtmol.fast_scorer(pose).value_and_grad(pose.coords)
        np.testing.assert_allclose(energies[i], float(value), rtol=1e-7)
        np.testing.assert_allclose(grads[i], np.asarray(grad[0]), rtol=1e-8, atol=1e-6)


def test_the_arrays_given_to_the_placement_are_not_written_again(monkeypatch):
    """A compiled call may read a numpy argument where it lies, after the call
    has returned, so the setup leaves the ones it has passed alone."""
    import jtmol
    from jtmol.nonbonded import batch
    from jtmol.score.common import take

    monkeypatch.setattr(take, "use_tables", lambda: True)
    monkeypatch.setattr("jtmol.nonbonded.full_score._WORKERS", 4)
    data = os.path.join(os.path.dirname(__file__), "data")
    poses = [
        jtmol.pose_stack_from_pdb(os.path.join(data, name))
        for name in ("pack_peptide.pdb", "opth_peptide.pdb", "1ubq.pdb")
    ]
    passed = []
    place = batch._place

    def recorded(static, flat, own, *rest):
        arrays = [x for x in jax.tree.leaves(rest) if isinstance(x, np.ndarray)]
        passed.extend((x, x.copy()) for x in arrays)
        return place(static, flat, own, *rest)

    monkeypatch.setattr(batch, "_place", recorded)
    scorer = jtmol.batch_scorer(poses)
    assert len(scorer.calls) > 1
    assert passed
    for array, then in passed:
        np.testing.assert_array_equal(array, then)


@pytest.mark.parametrize("tables", [False, True])
def test_constraints_are_scored_for_the_structures_that_have_them(tables, monkeypatch):
    """Energy and gradient of constrained structures beside plain ones,
    against ``fast_scorer`` and the dense score function. A structure without
    constraints gets no term for them."""
    import jtmol
    from jtmol.score.common import take
    from jtmol.score.constraint import (
        constrain_all_ca,
        create_mainchain_coordinate_constraints,
    )

    monkeypatch.setattr(take, "use_tables", lambda: tables)
    sfxn = jtmol.ScoreFunction(jtmol.beta2016_score_function().param_db)
    for name in ("fa_ljrep", "hbond", "cart_lengths", "constraint"):
        sfxn.set_weight(jtmol.ScoreType[name], 1.0)
    one, other = _pose("pack_peptide.pdb"), _pose("opth_peptide.pdb")
    moved = lambda p: p.replace(
        coords=p.coords + 0.3 * np.random.default_rng(0).normal(size=p.coords.shape)
    )
    poses = [
        moved(create_mainchain_coordinate_constraints(one)),
        one,
        moved(constrain_all_ca(other)),
    ]
    scorer = jtmol.batch_scorer(poses, sfxn)
    energies, grads = scorer.value_and_grad()
    np.testing.assert_allclose(scorer(), energies, rtol=1e-6)
    for pose, energy, grad in zip(poses, energies, grads):
        total = lambda c, pose=pose: sfxn(pose, coords_override=c)[0]
        dense, dense_grad = jax.jit(jax.value_and_grad(total))(pose.coords)
        value, fast_grad = jtmol.fast_scorer(pose, sfxn=sfxn).value_and_grad(pose.coords)
        # the constraint energy is a sum in float32
        np.testing.assert_allclose(energy, float(value), rtol=1e-6)
        np.testing.assert_allclose(energy, float(dense), rtol=1e-6)
        np.testing.assert_allclose(grad, np.asarray(fast_grad[0]), rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(grad, np.asarray(dense_grad[0]), rtol=1e-4, atol=1e-3)
    terms = {i: call[0].extra[1] for call, (*_, of) in zip(scorer._calls, scorer.calls) for i in of}
    assert [terms[i] is None for i in range(3)] == [False, True, False]


def _light(*names: str):
    """A score function of a few terms, which compiles fast."""
    import jtmol

    sfxn = jtmol.ScoreFunction(jtmol.beta2016_score_function().param_db)
    for name in names:
        sfxn.set_weight(jtmol.ScoreType[name], 1.0)
    return sfxn


def test_deal_of_structures_that_do_not_fit_a_call(monkeypatch):
    """More atoms than the structures can be split into calls of."""
    from jtmol.nonbonded import batch, full_score

    monkeypatch.setattr(full_score, "_WORKERS", 1)
    assert batch._deal([300, 200, 100], 64) == [[0], [1], [2]]
    assert batch._deal([300], 64) == [[0]]
    monkeypatch.setattr(full_score, "_WORKERS", 4)
    assert batch._deal([300, 200, 100], 64) == [[0], [1], [2]]


@pytest.mark.parametrize("order", ["bad first", "bad last"])
def test_a_structure_that_is_not_finite_has_no_energy_and_leaves_the_others(order, monkeypatch):
    """On an engine that has scored nothing and on one that has."""
    import jtmol
    from jtmol.nonbonded import full_score

    sfxn = _light("fa_ljrep", "hbond", "cart_lengths")
    ok, other = _pose("pack_peptide.pdb"), _pose("opth_peptide.pdb")
    bad = other.replace(coords=other.coords.at[0, 3, 0].set(np.nan))
    poses = [bad, ok] if order == "bad first" else [ok, bad]
    at = int(order == "bad last")
    monkeypatch.setattr(full_score, "_ENGINES", {})
    for _ in range(2):
        scorer = jtmol.batch_scorer(poses, sfxn)
        energies, grads = scorer.value_and_grad()
        alone, alone_grad = jtmol.batch_scorer([ok], sfxn).value_and_grad()
        assert np.isnan(energies[at]) and np.isnan(scorer()[at])
        np.testing.assert_allclose(energies[1 - at], alone[0], rtol=1e-7)
        assert np.isnan(grads[at]).all() and grads[at].shape == bad.coords.shape[1:]
        np.testing.assert_allclose(grads[1 - at], alone_grad[0], atol=1e-5)


@pytest.mark.parametrize("tables", [False, True])
def test_a_score_function_without_bonded_terms(tables, monkeypatch):
    import jtmol
    from jtmol.score.common import take

    monkeypatch.setattr(take, "use_tables", lambda: tables)
    pose, sfxn = _pose("pack_peptide.pdb"), _light("fa_ljrep")
    value, grad = jtmol.fast_scorer(pose, sfxn=sfxn).value_and_grad(pose.coords)
    energies, grads = jtmol.batch_scorer([pose, pose], sfxn).value_and_grad()
    np.testing.assert_allclose(energies, [value, value], rtol=1e-6)
    np.testing.assert_allclose(grads[0], grad[0], rtol=1e-6, atol=1e-5)


def test_batches_with_nothing_to_score():
    import jtmol

    pose = _pose("pack_peptide.pdb")
    n = pose.coords.shape[1]
    assert jtmol.batch_scorer([])().shape == (0,)
    energies, grads = jtmol.batch_scorer([pose, pose], _light()).value_and_grad()
    np.testing.assert_array_equal(energies, np.zeros(2))
    assert [g.shape for g in grads] == [(n, 3)] * 2 and not np.any(grads)
    none = pose.replace(coords=pose.coords[:, :0], block_type_ind=pose.block_type_ind[:, :0])
    sfxn = _light("fa_ljrep")
    energies, grads = jtmol.batch_scorer([none, pose], sfxn).value_and_grad()
    assert energies[0] == 0.0 and energies[1] != 0.0
    assert [g.shape for g in grads] == [(0, 3), (n, 3)]
