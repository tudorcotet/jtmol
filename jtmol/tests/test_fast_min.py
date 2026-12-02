"""The neighbour-list scorer must equal the dense score function at every point
a minimizer evaluates, including line-search trial points far from the list's
reference coordinates.
"""

from __future__ import annotations

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from jtmol.optimization.lbfgs_armijo import LBFGS_Armijo, _armijo_linesearch_segmented

# Dense and list energies differ by float32 summation order only. The total
# is a sum of large terms of both signs, so near zero the bound is absolute.
_ATOL, _RTOL = 1e-3, 1e-5


@pytest.fixture(scope="module")
def setup(pdb_1ubq):
    import jtmol
    from jtmol.optimization.fast_min import NeighbourListScorer

    ps = jtmol.pose_stack_from_pdb(pdb_1ubq)
    sfxn = jtmol.beta2016_score_function()
    state = sfxn.setup_for_pose_stack(ps)
    dense = sfxn.jitted_value_and_grad(ps, state=state)
    return ps, sfxn, NeighbourListScorer(ps, sfxn), dense, state


def _assert_matches_dense(points, dense):
    for coords, energy in points:
        ref = float(dense(jnp.asarray(coords))[0][0])
        assert abs(energy - ref) <= max(_ATOL, _RTOL * abs(ref)), (energy, ref)


def test_line_search_through_a_clash_never_uses_a_stale_list(setup):
    """One atom is driven from outside the list radius into a clash.

    The pair is absent from the list built at the start, so a scorer that kept
    that list would miss the clash. Every point the line search evaluates must
    carry the dense energy.
    """
    ps, _, scorer, dense, _ = setup
    x0 = np.asarray(ps.coords)
    c = x0[0].astype(np.float64)
    energy0, grad0 = scorer.value_and_grad(x0)
    g = np.asarray(grad0)[0]

    # A pair further apart than cutoff + skin whose first atom is already
    # pushed towards the second, so that the move is a descent direction.
    target = None
    for a in range(c.shape[0]):
        r = np.linalg.norm(c - c[a], axis=-1)
        for b in np.nonzero((r > 8.0) & (r < 9.0))[0]:
            if g[a] @ (c[b] - c[a]) < 0:
                target = (a, int(b))
                break
        if target:
            break
    a, b = target
    sep = np.linalg.norm(c[b] - c[a])
    direction = np.zeros_like(x0)
    direction[0, a] = (c[b] - c[a]) * (sep - 1.0) / sep  # alpha = 1 ends 1 Å from b

    at_start = scorer.scorer
    rebuilds = scorer.n_rebuilds
    scorer.record = []
    _armijo_linesearch_segmented(
        lambda alpha: np.asarray(
            scorer.value_and_grad(x0 + alpha[0] * direction)[0], dtype=np.float64
        ),
        np.array([float(np.sum(g * direction[0]))]),
        np.asarray(energy0, dtype=np.float64),
        np.array([1.0], dtype=x0.dtype),
        np.array([True]),
    )
    points, scorer.record = scorer.record, None

    assert len(points) > 1
    _assert_matches_dense(points, dense)
    assert scorer.n_rebuilds > rebuilds

    # The test has teeth: at the clash the list from the start is invalid and
    # its energy is wrong by far more than the tolerance.
    clash = next(p for p, _ in points if np.linalg.norm(p[0, a] - p[0, b]) < 1.5)
    stale, _, valid = at_start.value_grad_valid(clash)
    assert not valid
    assert abs(float(stale[0]) - float(dense(jnp.asarray(clash))[0][0])) > 1.0

    # The function the compiled loop evaluates flags the same point on the
    # same list, and passes it on the list built there.
    score = jax.jit(scorer.score)
    refs = jnp.broadcast_to(at_start.list_range[0], scorer.lists()[1].shape)
    wrong, _, is_stale = score((at_start.args, refs, at_start.list_range[1]), scorer.pad(clash))
    # the same energy from two compiled programs
    assert bool(is_stale)
    np.testing.assert_allclose(float(wrong[0]), float(stale[0]), rtol=1e-7)
    scorer.refresh(lambda scale: scorer.pad(x0 + scale[:, None, None] * (clash - x0)))
    right, _, is_stale = score(scorer.lists(), scorer.pad(clash))
    ref = float(dense(jnp.asarray(clash))[0][0])
    assert not bool(is_stale) and abs(float(right[0]) - ref) <= max(_ATOL, _RTOL * abs(ref))


def test_minimization_on_the_list_follows_the_dense_one(setup):
    """Same optimizer, same start: the two runs end at the same place, and
    the lists rebuilt on the way reuse the compiled energy."""
    ps, _, scorer, dense, _ = setup
    x0 = np.asarray(ps.coords)
    engine = scorer.scorer._engine
    scorer.value_and_grad(x0)
    traces, rebuilds = engine.n_traces, scorer.n_rebuilds

    scorer.record = []
    fast = LBFGS_Armijo(max_iter=8).minimize(scorer.value_and_grad, x0)
    points, scorer.record = scorer.record, None
    _assert_matches_dense(points, dense)
    assert scorer.n_rebuilds > rebuilds and engine.n_traces == traces

    ref = LBFGS_Armijo(max_iter=8).minimize(dense, x0)
    energy = lambda x: float(dense(jnp.asarray(x))[0][0])
    assert energy(ref) < energy(x0)
    assert abs(energy(fast) - energy(ref)) <= 1e-3 * abs(energy(ref))
    assert float(np.sqrt(np.mean(np.sum((fast - ref) ** 2, -1)))) < 1e-2


def test_public_minimizers_run_on_the_list_by_default(setup):
    """Every evaluation the compiled loop uses carries the dense energy. The
    first line search from a crystal structure tries points tens of Å away,
    far outside the list the run starts with."""
    from jtmol.kinematics import FoldForest, MoveMap
    from jtmol.optimization import CartesianMinimizer, KinematicMinimizer
    from jtmol.optimization.minimizers import CartesianSfxnNetwork, KinForestSfxnNetwork

    ps, sfxn, _, dense, _ = setup
    mm = MoveMap.from_pose_stack(ps)
    mm.move_all_sc = True
    ff = FoldForest.reasonable_fold_forest(ps)
    runs = (
        (CartesianMinimizer(), CartesianSfxnNetwork(sfxn, ps), ()),
        (KinematicMinimizer(), KinForestSfxnNetwork(sfxn, ps, ff, mm), (ff, mm)),
    )
    for minimizer, network, args in runs:
        minimizer.network = network
        assert network.on_list(), "a single pose is minimized on the neighbour list"
        scorer = network.list_scorer
        scorer.record = []
        out = minimizer(ps, sfxn, *args, optimizer_kwargs={"max_iter": 3})
        points, scorer.record = scorer.record, None
        assert minimizer.network is network
        assert len(points) == minimizer.optimizer.func_evals >= 4
        assert scorer.n_rebuilds > 0
        _assert_matches_dense(points, dense)
        # the first point is the minimizer's own start
        assert float(dense(out.coords)[0][0]) < points[0][1]


def test_scorer_follows_the_weights_without_compiling_again(setup):
    import jtmol

    ps, sfxn, scorer, _, state = setup
    rep = jtmol.ScoreType.fa_ljrep
    engine = scorer.scorer._engine
    scorer.value_and_grad(ps.coords)
    traces = engine.n_traces
    start = sfxn.get_weight(rep)
    sfxn.set_weight(rep, 0.1 * start)
    try:
        energy = float(scorer.value_and_grad(ps.coords)[0][0])
        # eager call: the compiled dense function keeps the weights it was traced with
        ref = float(sfxn(ps, state=state)[0])
    finally:
        sfxn.set_weight(rep, start)
    assert engine.n_traces == traces
    assert abs(energy - ref) <= max(_ATOL, _RTOL * abs(ref)), (energy, ref)
