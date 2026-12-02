"""The compiled L-BFGS loop follows tmol 1.0.0's optimizer evaluation by
evaluation, and never uses a stale evaluation.

The reference trajectories are the ones ``test_lbfgs_armijo.py`` holds the
host optimizer to. The objectives run in numpy through a callback, so the loop
sees the same floating-point values as the reference did. The reference
evaluates the accepted steps once more after a line search that ended on
another trial; the loop keeps the values it has for them, so its sequence is
the reference's without those evaluations.
"""

from __future__ import annotations

import json
import pathlib

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from jtmol.optimization import lbfgs_armijo  # noqa: E402
from jtmol.optimization import lbfgs_compiled as compiled  # noqa: E402
from jtmol.optimization.lbfgs_armijo import LBFGS_Armijo  # noqa: E402
from jtmol.tests import lbfgs_cases  # noqa: E402

REFERENCE = json.loads(
    (pathlib.Path(__file__).parent / "data" / "lbfgs_armijo_tmol1.json").read_text()
)


def _minimize(case, record=None, stale_beyond=None, test_first=False, few=None):
    """Run ``case`` through the compiled loop.

    With ``stale_beyond``, the objective reports itself stale, and returns a
    loss any line search would take, once ``x`` is further than that from the
    point it was last refreshed at. With ``test_first``, the loop is given
    that test to apply before each evaluation. ``few`` is ``(size, served)``:
    the loop is given an objective for ``size`` segments that returns NaN for
    every other segment and appends the segments it was asked for to
    ``served``. Returns the flat minimizer, the final state and the number of
    refreshes.
    """
    host = LBFGS_Armijo(segment_ids=case["segment_ids"], **case["kwargs"])
    x0 = case["x0"]
    host._init_segments(x0.size)
    p, size, index = host._n_segments, host._segment_size, host._pad_index
    dtype = x0.dtype
    closure = lbfgs_cases.make_closure(case, record)
    shapes = (jax.ShapeDtypeStruct((p,), dtype), jax.ShapeDtypeStruct((x0.size,), dtype))

    def objective(x, origin):
        loss, grad = jax.pure_callback(
            lambda v: closure(np.asarray(v)), shapes, x.reshape(-1)[index]
        )
        grad = jnp.zeros(p * size, dtype).at[index].set(grad).reshape(p, size)
        if stale_beyond is None:
            return loss, grad, jnp.asarray(False)
        stale = jnp.max(jnp.abs(x - origin)) > stale_beyond
        return jnp.where(stale, -1e30, loss), grad, stale

    def objective_few(x, origin, rows):
        loss, grad, stale = objective(x, origin)
        asked = jnp.zeros(p, bool).at[rows].set(True)
        jax.debug.callback(lambda r: few[1].append(np.asarray(r).tolist()), rows)
        return jnp.where(asked, loss, jnp.nan), jnp.where(asked[:, None], grad, jnp.nan), stale

    refreshes = []

    def refresh(origin, state):
        refreshes.append(origin)
        return compiled.pending(state)

    stale_at = lambda x, origin: jnp.max(jnp.abs(x - origin)) > stale_beyond
    run = compiled.make_run(
        objective,
        fixed_iterations=host.fixed_iterations,
        stale_at=stale_at if test_first else None,
        some=None if few is None else (few[0], objective_few),
    )
    start = jnp.asarray(host._pad(x0))
    state = compiled.init_state(
        start, compiled.history_size_for(host.history_size, host.max_iter), host.lr
    )
    opts = compiled.options(
        dtype, host.max_iter, host.rtol, host.atol, host.gradtol, host.minstep, host.patience,
    )  # fmt: skip
    state, _ = compiled.drive(run, state, start, opts, refresh)
    return host._unpad(np.asarray(state.x)), state, len(refreshes)


def _closing_evaluations(case, monkeypatch) -> list:
    """Positions, in the host optimizer's sequence of evaluations, of those
    it makes at the accepted steps after a line search that ended on another
    trial."""
    calls, closing = [], []
    search = lbfgs_armijo._armijo_linesearch_segmented

    def watched(*args, **kwargs):
        out = search(*args, **kwargs)
        if not out[-1]:
            closing.append(len(calls))
        return out

    monkeypatch.setattr(lbfgs_armijo, "_armijo_linesearch_segmented", watched)
    host = LBFGS_Armijo(segment_ids=case["segment_ids"], **case["kwargs"])
    host.minimize(lbfgs_cases.make_closure(case, calls), case["x0"])
    return closing


@pytest.mark.parametrize("name", sorted(lbfgs_cases.CASES))
def test_trajectory_matches_tmol(name, monkeypatch):
    case = lbfgs_cases.CASES[name]
    ref = REFERENCE[name]
    losses = []
    x, state, _ = _minimize(case, losses)
    closing = _closing_evaluations(case, monkeypatch)
    ref_losses = np.delete(np.asarray(ref["losses"]), closing, axis=0)
    if name == "failed_line_search":
        assert closing

    assert int(state.n_iter) == ref["n_iter"]
    assert len(losses) == len(ref_losses)
    assert int(state.func_evals) == len(losses)
    assert np.asarray(state.converged).tolist() == ref["converged"]
    assert np.asarray(state.stalled).tolist() == ref["stalled"]
    losses = np.asarray(losses)
    np.testing.assert_allclose(losses[:150], ref_losses[:150], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(losses, ref_losses, rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(x, np.asarray(ref["x"]), atol=1e-5)
    assert x.dtype == case["x0"].dtype


@pytest.mark.parametrize("name", ["ragged_short_history", "failed_line_search"])
def test_a_stale_evaluation_is_never_used(name):
    """Stale evaluations carry a loss of -1e30. Had one of them reached the
    line search, the iterate or the history, the run would not end where the
    run without them does."""
    case = lbfgs_cases.CASES[name]
    x, state, _ = _minimize(case)
    x_stale, state_stale, refreshes = _minimize(case, stale_beyond=0.05)
    assert refreshes > 3
    np.testing.assert_array_equal(x_stale, x)
    for field in ("n_iter", "func_evals", "loss", "converged", "stalled"):
        np.testing.assert_array_equal(getattr(state_stale, field), getattr(state, field))


def test_a_point_known_to_be_stale_is_not_evaluated():
    """Given the staleness test, the loop stops before each stale point: the
    objective is called only where the optimizer uses its value, and the run
    ends where the run without stale points does."""
    case = lbfgs_cases.CASES["ragged_short_history"]
    x, state, _ = _minimize(case)
    calls = []
    x_tested, state_tested, refreshes = _minimize(case, calls, stale_beyond=0.05, test_first=True)
    assert refreshes > 3
    assert len(calls) == int(state_tested.func_evals)
    np.testing.assert_array_equal(x_tested, x)
    for field in ("n_iter", "func_evals", "loss", "converged", "stalled"):
        np.testing.assert_array_equal(getattr(state_tested, field), getattr(state, field))


@pytest.mark.parametrize("name", ["dense_default", "ragged_short_history", "failed_line_search"])
def test_a_trial_that_few_segments_want_is_evaluated_for_those_alone(name):
    """The objective of a few segments returns NaN for the segments it was
    not asked for. Had the loop read one of those values, the run would not
    end where the run on the full objective does."""
    case = lbfgs_cases.CASES[name]
    x, state, _ = _minimize(case)
    served = []
    x_few, state_few, _ = _minimize(case, few=(1, served))
    assert len(served) > 3
    np.testing.assert_array_equal(x_few, x)
    for field in ("n_iter", "func_evals", "loss", "converged", "stalled"):
        np.testing.assert_array_equal(getattr(state_few, field), getattr(state, field))


def test_a_refresh_that_does_not_help_is_an_error():
    case = lbfgs_cases.CASES["fixed_iterations"]
    run = compiled.make_run(lambda x, aux: (x[:, 0], x, jnp.asarray(True)))
    state = compiled.init_state(jnp.asarray(case["x0"][None]), 3)
    opts = compiled.options(case["x0"].dtype)
    with pytest.raises(RuntimeError, match="stale"):
        compiled.drive(run, state, None, opts, lambda aux, state: aux)
    tested = compiled.make_run(
        lambda x, aux: (x[:, 0], x, jnp.asarray(False)), stale_at=lambda x, aux: jnp.asarray(True)
    )
    with pytest.raises(RuntimeError, match="stale"):
        compiled.drive(tested, state, None, opts, lambda aux, state: aux)


def test_the_loop_has_no_host_callback_unless_verbose():
    # a program with a host callback is left out of the persistent compilation cache
    def objective(x, aux):
        return jnp.sum(x * x, axis=-1), 2 * x, jnp.asarray(False)

    state = compiled.init_state(jnp.ones((2, 3)), 4)
    opts = compiled.options(state.x.dtype)
    for verbose, expected in ((False, False), (True, True)):
        run = compiled.make_run(objective, verbose=verbose)
        program = str(jax.make_jaxpr(run)(state, None, opts))
        assert ("callback" in program) is expected
