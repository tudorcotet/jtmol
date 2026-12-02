"""run_cart_min, run_kin_min and reuse of a minimizer's compiled energy.

Runs on the first residues of 1UBQ for a few iterations: enough to check
which degrees of freedom move, not to converge.
"""

from __future__ import annotations

import gc
import weakref

import jax
import numpy as np
import pytest

import jtmol
from jtmol.kinematics import FoldForest, MoveMap
from jtmol.optimization import CartesianMinimizer, minimizers, run_kin_min

N_RESIDUES = 12


def _head(pdb, n_residues, directory):
    """The first residues of a PDB file as a pose."""
    path = directory / f"head{n_residues}.pdb"
    with open(pdb) as f:
        head = [line for line in f if line.startswith("ATOM") and int(line[22:26]) <= n_residues]
    path.write_text("".join(head))
    return jtmol.pose_stack_from_pdb(str(path))


@pytest.fixture(scope="module")
def pose(pdb_1ubq, tmp_path_factory):
    return _head(pdb_1ubq, N_RESIDUES, tmp_path_factory.mktemp("minimize"))


@pytest.fixture(scope="module")
def sfxn():
    return jtmol.beta2016_score_function()


@pytest.fixture(params=["threads", "stack"])
def path(request, monkeypatch):
    """The two ways a stack is minimized: one loop per pose on threads, the
    path of a CPU, and one loop over the stack, the path of an accelerator."""
    monkeypatch.setattr(minimizers, "_poses_alone", lambda: request.param == "threads")
    return request.param


def _atom(pose, block, name):
    return int(pose.block_coord_offset[0, block]) + pose.block_type(0, block).atom_to_idx[name]


def test_cart_min_moves_only_masked_atoms_and_reuses_its_network(pose, sfxn):
    start = np.asarray(pose.coords)
    mask = np.asarray(pose.real_atoms).copy()
    mask[0, : _atom(pose, 6, "N")] = False
    minimizer = CartesianMinimizer()
    result = minimizer(pose, sfxn, coord_mask=mask, optimizer_kwargs={"max_iter": 3})
    moved = np.abs(np.asarray(result.coords) - start).max(-1) > 0
    assert moved[mask].any() and not moved[~mask].any()
    assert float(sfxn(result)[0]) < float(sfxn(pose)[0])
    assert minimizer.optimizer.n_iter == 3

    # a reweighted score function on the same topology recompiles nothing
    network = minimizer.network
    engine = network.list_scorer.scorer._engine
    traces = engine.n_traces
    fa_ljrep = sfxn.get_weight(jtmol.ScoreType.fa_ljrep)
    sfxn.set_weight(jtmol.ScoreType.fa_ljrep, 0.1 * fa_ljrep)
    try:
        soft = minimizer(result, sfxn, coord_mask=mask, optimizer_kwargs={"max_iter": 1})
        np.testing.assert_allclose(
            float(minimizer.optimizer.loss[0]), float(sfxn(soft)[0]), rtol=1e-5, atol=1e-3
        )
    finally:
        sfxn.set_weight(jtmol.ScoreType.fa_ljrep, fa_ljrep)
    assert minimizer.network is network and engine.n_traces == traces


def test_kin_min_moves_torsions_only(pose, sfxn):
    mm = MoveMap.from_pose_stack(pose)
    mm.move_all_sc = True
    result = run_kin_min(
        pose, sfxn, FoldForest.reasonable_fold_forest(pose), mm,
        optimizer_kwargs={"max_iter": 3},
    )  # fmt: skip
    start, end = np.asarray(pose.coords)[0], np.asarray(result.coords)[0]
    assert float(sfxn(result)[0]) < float(sfxn(pose)[0])
    # side-chain torsions leave the backbone and every bond length alone
    backbone = [_atom(pose, b, n) for b in range(N_RESIDUES) for n in ("N", "CA", "C")]
    np.testing.assert_allclose(end[backbone], start[backbone], atol=1e-3)
    cb, cg = _atom(pose, 5, "CB"), _atom(pose, 5, "CG")
    np.testing.assert_allclose(
        np.linalg.norm(end[cb] - end[cg]), np.linalg.norm(start[cb] - start[cg]), atol=1e-3
    )
    assert np.abs(end - start).max() > 1e-3


def test_stack_of_conformations_follows_its_poses(pose, sfxn, path):
    """Each conformation ends where it ends when minimized alone: to the last
    bit in a loop of its own, and closely in one loop over the stack, where
    the conformations share a neighbour list and keep their own L-BFGS
    history."""
    noise = np.random.default_rng(0).normal(scale=0.05, size=(3,) + pose.coords.shape[1:])
    coords = (np.asarray(pose.coords) + noise).astype(np.float32)
    stack = jtmol.PoseStackBuilder.from_poses([pose] * 3).replace(coords=coords)
    minimizer = CartesianMinimizer()
    together = np.asarray(minimizer(stack, sfxn, optimizer_kwargs={"max_iter": 4}).coords)
    assert len(minimizer.network.parts) == (3 if path == "threads" else 0)
    assert minimizer.network.on_list() and minimizer.optimizer.loss.shape == (3,)
    np.testing.assert_allclose(
        minimizer.optimizer.loss,
        np.asarray(sfxn(stack.replace(coords=together))),
        rtol=1e-5,
        atol=1e-3,
    )
    single = CartesianMinimizer()
    for k in range(3):
        alone = single(
            pose.replace(coords=coords[k : k + 1]), sfxn, optimizer_kwargs={"max_iter": 4}
        )
        if path == "threads":
            np.testing.assert_array_equal(together[k], np.asarray(alone.coords)[0])
            assert minimizer.optimizer.loss[k] == single.optimizer.loss[0]
        else:
            np.testing.assert_allclose(together[k], np.asarray(alone.coords)[0], atol=2e-4)
    # a second stack of the topology runs on the networks of the first
    parts = list(minimizer.network.parts)
    again = np.asarray(minimizer(stack, sfxn, optimizer_kwargs={"max_iter": 4}).coords)
    assert all(a is b for a, b in zip(parts, minimizer.network.parts))
    np.testing.assert_allclose(again, together, atol=2e-4)


def test_off_the_cpu_a_list_the_loop_builds_has_a_shorter_skin(pose, sfxn, monkeypatch):
    import jax

    from jtmol.nonbonded.full_score import FastScorer
    from jtmol.optimization import fast_min

    class OffCpu:
        default_backend = staticmethod(lambda: "gpu")

        def __getattr__(self, name):
            return getattr(jax, name)

    monkeypatch.setattr(fast_min, "jax", OffCpu())
    monkeypatch.setattr(fast_min, "_SIZES", {})
    stack = jtmol.PoseStackBuilder.from_poses([pose] * 2)
    alone, together = (fast_min.NeighbourListScorer(ps, sfxn) for ps in (pose, stack))
    assert alone.in_program() and together.in_program()
    assert alone.scorer.skin == together.scorer.skin
    # an explicit skin is kept
    assert fast_min.NeighbourListScorer(stack, sfxn, skin=3.0).scorer.skin == 3.0
    # a pose whose lists the host builds keeps the list that lasts
    monkeypatch.setattr(FastScorer, "device_topology", lambda self: None)
    through_host = fast_min.NeighbourListScorer(pose, sfxn)
    assert not through_host.in_program()
    assert through_host.scorer.skin > alone.scorer.skin


@pytest.mark.parametrize("few", [False, True])
@pytest.mark.parametrize("kind", ["cartesian", "kinematic"])
def test_off_the_cpu_the_loop_builds_its_own_lists(pose, sfxn, monkeypatch, kind, few):
    """A stack minimized in the program that builds its lists ends where the
    loop that returns to the host for them ends, at the dense energy. With
    ``few`` the program evaluates the later trials of a line search for the
    poses that want them alone, as it does for a large stack."""
    import jax

    from jtmol.optimization import KinematicMinimizer, fast_min

    class OffCpu:
        default_backend = staticmethod(lambda: "gpu")

        def __getattr__(self, name):
            return getattr(jax, name)

    monkeypatch.setattr(fast_min, "jax", OffCpu())
    monkeypatch.setattr(fast_min, "_SIZES", {})
    monkeypatch.setattr(minimizers, "_poses_alone", lambda: False)
    monkeypatch.setattr(fast_min, "_FEW", 1 if few else fast_min._FEW)
    n_poses = 3 if kind == "cartesian" else 2
    noise = np.random.default_rng(0).normal(scale=0.1, size=(n_poses,) + pose.coords.shape[1:])
    coords = (np.asarray(pose.coords) + noise).astype(np.float32)
    stack = jtmol.PoseStackBuilder.from_poses([pose] * n_poses).replace(coords=coords)

    def minimize():
        if kind == "cartesian":
            minimizer, args = CartesianMinimizer(), ()
        else:
            mm = MoveMap.from_pose_stack(stack)
            mm.move_all_sc = True
            minimizer, args = KinematicMinimizer(), (FoldForest.reasonable_fold_forest(stack), mm)
        out = minimizer(stack, sfxn, *args, optimizer_kwargs={"max_iter": 4})
        return np.asarray(out.coords), minimizer

    ends, minimizer = minimize()
    scorer = minimizer.network.list_scorer
    assert scorer.in_program() and scorer.n_rebuilds > 0
    assert scorer.few == (n_poses if few else 0)
    np.testing.assert_allclose(
        minimizer.optimizer.loss,
        np.asarray(sfxn(stack.replace(coords=ends))),
        rtol=1e-5,
        atol=1e-3,
    )

    monkeypatch.setattr(fast_min.NeighbourListScorer, "in_program", lambda self: False)
    expected, through_host = minimize()
    assert through_host.optimizer.func_evals == minimizer.optimizer.func_evals
    np.testing.assert_allclose(ends, expected, atol=2e-4)


def test_stack_of_different_structures_runs_one_list_per_pose(pose, sfxn, pdb_1ubq, tmp_path, path):
    stack = jtmol.PoseStackBuilder.from_poses([pose, _head(pdb_1ubq, N_RESIDUES - 3, tmp_path)])
    minimizer = CartesianMinimizer()
    together = minimizer(stack, sfxn, optimizer_kwargs={"max_iter": 4})
    if path == "threads":
        assert [part.list_scorer.scorer.n_atoms for part in minimizer.network.parts] == [
            stack.coords.shape[1]
        ] * 2
    else:
        assert minimizer.network.on_list() and minimizer.network.list_scorer.per_pose
    # each pose's list energy is the dense energy of that pose
    np.testing.assert_allclose(
        minimizer.optimizer.loss, np.asarray(sfxn(together)), rtol=1e-5, atol=1e-3
    )
    assert (np.asarray(sfxn(together)) < np.asarray(sfxn(stack))).all()
    alone = CartesianMinimizer()(pose, sfxn, optimizer_kwargs={"max_iter": 4})
    n_atoms = pose.coords.shape[1]
    np.testing.assert_allclose(
        np.asarray(together.coords)[0, :n_atoms], np.asarray(alone.coords)[0], atol=2e-4
    )
    # padding atoms of the shorter pose stay where they are
    padding = ~np.asarray(stack.real_atoms)
    np.testing.assert_array_equal(
        np.asarray(together.coords)[padding], np.asarray(stack.coords)[padding]
    )


def test_kin_min_of_a_stack_follows_its_poses(pose, sfxn, path):
    noise = np.random.default_rng(1).normal(scale=0.05, size=(2,) + pose.coords.shape[1:])
    coords = (np.asarray(pose.coords) + noise).astype(np.float32)
    stack = jtmol.PoseStackBuilder.from_poses([pose] * 2).replace(coords=coords)

    def minimize(ps):
        mm = MoveMap.from_pose_stack(ps)
        mm.move_all_sc = True
        return np.asarray(
            run_kin_min(
                ps,
                sfxn,
                FoldForest.reasonable_fold_forest(ps),
                mm,
                optimizer_kwargs={"max_iter": 3},
            ).coords
        )

    together = minimize(stack)
    assert np.abs(together - coords).max() > 1e-3
    alone = minimize(pose.replace(coords=coords[1:]))
    if path == "threads":
        np.testing.assert_array_equal(together[1], alone[0])
    else:
        np.testing.assert_allclose(together[1], alone[0], atol=2e-4)


def test_poses_on_threads_are_minimized_under_the_x64_setting_of_the_caller(pose, sfxn):
    from types import SimpleNamespace

    stack = jtmol.PoseStackBuilder.from_poses([pose, pose])
    seen = []

    def minimize(optimizer):
        seen.append(jax.config.jax_enable_x64)
        optimizer.n_iter = optimizer.func_evals = 0
        optimizer.loss = optimizer.converged = optimizer.stalled = np.zeros(1)
        return np.zeros((1, 1, 3))

    network = minimizers.CartesianSfxnNetwork(sfxn, stack)
    part = SimpleNamespace(start=lambda pose: None, minimize_on_list=minimize)
    network.parts = [part, part]
    with jax.enable_x64(False):
        network.minimize_poses(stack, minimizers.LBFGS_Armijo())
    assert seen == [False, False]


@pytest.fixture
def light(sfxn):
    """A score function of few terms, which compiles fast, of its own."""
    made = jtmol.ScoreFunction(sfxn.param_db)
    for name in ("fa_ljatr", "fa_ljrep", "cart_lengths", "ref"):
        made.set_weight(jtmol.ScoreType[name], 1.0)
    return made


@pytest.mark.parametrize("fast", [True, False])
def test_a_reused_minimizer_follows_the_options_and_the_weighted_types(pose, light, fast):
    minimizer = CartesianMinimizer()
    run = lambda: minimizer(pose, light, optimizer_kwargs={"max_iter": 2}, fast=fast)
    run()
    light.set_options({"ref_weights": {"MET": 100.0}})
    result = run()
    np.testing.assert_allclose(minimizer.optimizer.loss, light(result), rtol=1e-5)
    light.set_weight(jtmol.ScoreType.fa_ljrep, 0.0)
    result = run()
    np.testing.assert_allclose(minimizer.optimizer.loss, light(result), rtol=1e-5)


def test_a_scorer_refuses_the_weights_of_a_score_function_with_other_options(pose, light):
    scorer = jtmol.fast_scorer(pose, sfxn=light)
    scorer.set_weights(light)
    light.set_options({"ref_weights": {"MET": 100.0}})
    with pytest.raises(ValueError, match="options"):
        scorer.set_weights(light)


def test_a_minimization_leaves_its_structure_behind(pose, light, monkeypatch):
    """The compiled loop stays for the next structure, the lists do not."""
    from jtmol.nonbonded import full_score

    monkeypatch.setattr(full_score, "_ENGINES", {})  # the loop of no one else
    minimizer = CartesianMinimizer()
    minimizer(pose, light, optimizer_kwargs={"max_iter": 1})
    scorer = weakref.ref(minimizer.network.list_scorer)
    del minimizer
    gc.collect()
    assert scorer() is None


@pytest.mark.parametrize("fast", [True, False])
def test_with_no_movable_atom_the_pose_comes_back(pose, light, fast):
    minimizer = CartesianMinimizer()
    mask = np.zeros(pose.coords.shape[:2], dtype=bool)
    result = minimizer(pose, light, mask, optimizer_kwargs={"max_iter": 3}, fast=fast)
    np.testing.assert_array_equal(result.coords, pose.coords)
    np.testing.assert_allclose(minimizer.optimizer.loss, light(pose), rtol=1e-5)


@pytest.mark.parametrize("bad", [0, 1])
def test_a_pose_that_is_not_finite_is_refused(pose, light, bad, path):
    stack = jtmol.PoseStackBuilder.from_poses([pose, pose])
    stack = stack.replace(coords=stack.coords.at[bad, 3, 0].set(np.nan))
    with pytest.raises(ValueError, match="not finite"):
        CartesianMinimizer()(stack, light, optimizer_kwargs={"max_iter": 1})
