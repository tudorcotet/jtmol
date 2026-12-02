"""L-BFGS with an Armijo line search as one compiled program.

The algorithm is the one in :mod:`jtmol.optimization.lbfgs_armijo`, with the
same per-segment history, line search and convergence test, written so that a
whole minimization runs inside ``lax.while_loop`` with no host round trip per
objective call.

One step, one evaluation
------------------------
Each step of the loop evaluates the objective once, at the pending point
``x + trial * d``, and then advances a small state machine: the first call at
the start, the first step of a line search or a later step of it. Everything
the optimizer knows is in :class:`State` between two evaluations, so the loop
can stop after any of them and be entered again.

A line search can end on a trial that a segment does not take: a longer step
that came out higher leaves the trial before it accepted, and a search that
failed leaves the iterate. The state keeps the loss and the gradient of each
segment at its accepted step, and the iteration closes on those values, where
the reference optimizer evaluates the accepted steps once more.

A later trial of a line search matters only to the segments that asked for
it. With many segments a few stragglers ask for most of them, so the loop
can be given a second objective that evaluates a few segments
(``some`` of :func:`make_run`); it serves the trials that no more segments
than that want.

Objectives that can go stale
----------------------------
``objective(x, aux)`` returns ``(loss, grad, stale)``. ``stale`` says that the
values are not to be trusted at this ``x``, as an energy on a neighbour list
is once an atom has left the list's range. A stale evaluation changes nothing
but the ``stale`` flag of the state and ends the loop. :func:`drive` then asks
the caller for an ``aux`` that is valid at the pending point and enters the
loop again, which repeats the evaluation. A stale value therefore never
reaches the line search, the iterate or the history.

A caller that can tell staleness from ``x`` alone passes that test as
``stale_at``. The loop then applies it to each pending point before the
evaluation and stops there without making it, so the objective is not
computed where its value would be thrown away.

:func:`make_renewing` puts the making of ``aux`` into the program as well: a
minimization is then one compiled call, with no return to the host for a
neighbour list.

Layout
------
Parameters are ``[p, S]``: one row per segment, in practice per pose, padded
with elements whose gradient is zero. Such elements never move.

The curvature pairs are kept as they are computed, in the dtype of the
parameters, and every product with them is taken in the widest float
available (float64 with the x64 flag set, as the reference optimizer uses).
On a CPU the products are matrix products of the widened pairs. An
accelerator widens, multiplies and sums in one pass over the stored pairs,
which reads each buffer once per product and writes no wide copy of it.
Of the products ``s_i . y_j``
the search direction reads those with ``i`` no newer than ``j``, and each
iteration adds the column of its new pair. A search direction reads only the
slots filled so far, through one of a few prefixes of the buffers.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.optimization.lbfgs_armijo import (
    _LS_BACKTRACK,
    _LS_DONE,
    _LS_FAILED,
    _LS_INCREASE,
)

# what the pending evaluation is
_INIT = 0  # the starting point
_FIRST = 1  # first step of a line search
_SEARCH = 2  # a later step

# line search constants, as in ``_armijo_linesearch_segmented``
_FACTOR, _SIGMA_DECREASE, _SIGMA_INCREASE = 0.5, 0.1, 0.8


class State(NamedTuple):
    """Everything the optimizer carries between two objective calls."""

    x: Any  # [p, S] current iterate
    loss: Any  # [p] loss there
    g: Any  # [p, S] gradient there
    g_step: Any  # [p, S] gradient at the accepted step of the search in progress
    d: Any  # [p, S] search direction of the iteration in progress
    gtd: Any  # [p] slope g . d
    searching: Any  # [p] segments taking part in the line search
    start_t: Any  # [p] first step of the line search
    trial: Any  # [p] step of the pending evaluation
    loss_step: Any  # [p] loss at the accepted step of the search in progress
    accepted: Any  # [p] accepted step so far
    status: Any  # [p] line search status, one of the _LS_ codes
    phase: Any  # what the pending evaluation is
    x_ref: Any  # [p, S] reference position of the s vectors
    hist_y: Any  # [p, m, S] gradient differences, in physical slots
    hist_s: Any  # [p, m, S] displacements
    sy: Any  # [p, m, m] s_i . y_j for i no newer than j
    slot_ok: Any  # [p, m] slots that hold a pair of this segment
    history_start: Any
    history_count: Any
    converged: Any  # [p]
    stalled: Any  # [p]
    needs_reset: Any  # [p] owed a steepest-descent restart
    was_reset: Any  # [p] restarted in the iteration in progress
    small_steps: Any  # [p] consecutive small iterations
    t: Any  # [p] last accepted step
    n_iter: Any
    func_evals: Any
    ls_evals: Any  # evaluations of the iteration in progress
    ls_failures: Any  # [p] line searches that failed so far
    finished: Any
    stale: Any


# The small fields of the state go through the loop as three arrays: the
# floats per segment, the flags and counts per segment, and the scalars. A
# step then writes them with three kernels, where each field of its own costs
# one.
_FLOATS = ("loss", "gtd", "start_t", "trial", "loss_step", "accepted", "t")
_FLAGS = (
    "searching", "status", "converged", "stalled", "needs_reset", "was_reset", "small_steps",
    "ls_failures",
)  # fmt: skip
_SCALARS = (
    "phase", "history_start", "history_count", "n_iter", "func_evals", "ls_evals", "finished",
    "stale",
)  # fmt: skip


def _pack(st: State):
    small = tuple(
        jnp.stack([jnp.asarray(getattr(st, f)).astype(dtype) for f in fields])
        for fields, dtype in ((_FLOATS, st.loss.dtype), (_FLAGS, jnp.int32), (_SCALARS, jnp.int32))
    )
    return small, st._replace(**dict.fromkeys(_FLOATS + _FLAGS + _SCALARS))


def _unpack(packed, like: State) -> State:
    """The state of :func:`_pack`, each field in the dtype it has in ``like``."""
    small, rest = packed
    return rest._replace(
        **{
            f: values[i].astype(jnp.asarray(getattr(like, f)).dtype)
            for values, fields in zip(small, (_FLOATS, _FLAGS, _SCALARS))
            for i, f in enumerate(fields)
        }
    )


def options(
    dtype,
    max_iter=200,
    rtol=None,
    atol=1e-2,
    gradtol=None,
    minstep=1e-12,
    patience=5,
) -> dict:
    """The optimizer options that are arguments of the compiled loop.

    They follow :class:`~jtmol.optimization.lbfgs_armijo.LBFGS_Armijo`. A
    tolerance that is switched off is passed as -1, which no energy change
    is below.
    """
    f = lambda v: np.asarray(-1.0 if v is None else v, dtype=dtype)
    return dict(
        max_iter=np.asarray(max_iter, dtype=np.int32),
        rtol=f(rtol),
        atol=f(atol),
        gradtol=f(gradtol),
        has_gradtol=np.asarray(gradtol is not None),
        minstep=f(minstep),
        patience=np.asarray(patience, dtype=np.int32),
    )


def history_size_for(history_size: int, max_iter: int) -> int:
    """Slots to allocate for ``history_size`` pairs over ``max_iter`` iterations.

    At most one pair is made per iteration after the first, and an empty
    slot does not change a search direction, so a short run needs fewer slots
    than ``history_size`` and may have more than it fills. The count is
    rounded up on a geometric grid so that runs of similar length share one
    compiled loop.
    """
    from jtmol.nonbonded.full_score import bucket

    return min(history_size, bucket(max(1, max_iter - 1)))


@functools.partial(jax.jit, static_argnums=1)
def init_state(x0, history_size: int, lr=1) -> State:
    """State whose pending evaluation is the starting point ``x0`` ``[p, S]``."""
    x0 = jnp.asarray(x0)
    p, size = x0.shape
    dtype = x0.dtype
    wide = jax.dtypes.canonicalize_dtype(np.promote_types(dtype, np.float64))
    zeros = jnp.zeros(p, dtype)
    flags = jnp.zeros(p, bool)
    count = jnp.zeros((), jnp.int32)
    return State(
        x=x0, loss=zeros, g=jnp.zeros_like(x0), g_step=jnp.zeros_like(x0),
        d=jnp.zeros_like(x0), gtd=zeros,
        searching=flags, start_t=zeros, trial=zeros, loss_step=zeros, accepted=zeros,
        status=jnp.zeros(p, jnp.int32), phase=jnp.asarray(_INIT, jnp.int32), x_ref=x0,
        hist_y=jnp.zeros((p, history_size, size), dtype),
        hist_s=jnp.zeros((p, history_size, size), dtype),
        sy=jnp.zeros((p, history_size, history_size), wide),
        slot_ok=jnp.zeros((p, history_size), bool),
        history_start=count, history_count=count,
        converged=flags, stalled=flags, needs_reset=flags, was_reset=flags,
        small_steps=jnp.zeros(p, jnp.int32), t=jnp.full(p, lr, dtype),
        n_iter=count, func_evals=count, ls_evals=count,
        ls_failures=jnp.zeros(p, jnp.int32),
        finished=jnp.asarray(False), stale=jnp.asarray(False),
    )  # fmt: skip


def _prefixes(m: int) -> list:
    """Numbers of leading history slots a search direction is computed from."""
    return sorted({max(1, -(-m * quarter // 4)) for quarter in (1, 2, 3, 4)})


def _wide(x):
    return x.astype(jax.dtypes.canonicalize_dtype(np.promote_types(x.dtype, np.float64)))


def _dots(hist, *vectors):
    """``hist [p, m, S] . v [p, S]`` per slot for each of ``vectors``: ``[p, m]``
    each, in the wide dtype."""
    if jax.default_backend() == "cpu":
        # one pass over the buffer serves all the vectors
        products = _wide(hist) @ jnp.stack(vectors, axis=-1)
        return [products[:, :, k] for k in range(len(vectors))]
    return [jnp.sum(_wide(hist) * v[:, None, :], axis=-1) for v in vectors]


def _mix(coef, hist):
    """``sum_i coef[p, i] hist[p, i, S]``, ``[p, S]`` in the wide dtype."""
    if jax.default_backend() == "cpu":
        return (coef[:, None, :] @ _wide(hist))[:, 0]
    return jnp.sum(coef[:, :, None] * _wide(hist), axis=1)


def _direction(q, a, hist_y, hist_s, sy, slot_ok, history_start=None):
    """L-BFGS search direction ``H q`` per segment, for ``q = -g``.

    The compact representation of ``_lbfgs_two_loop`` with ``H_0 = I``.
    ``a`` is ``hist_s . q`` per slot and the buffers are as stored. A slot
    that holds no pair of a segment is masked, which leaves the direction as
    if the slot were absent. ``history_start`` is the oldest slot of a buffer
    that has wrapped; without it the slots are taken to be in the order they
    were filled.
    """
    m = slot_ok.shape[1]
    a = jnp.where(slot_ok, a, 0.0)
    sy = jnp.where(slot_ok[:, :, None] & slot_ok[:, None, :], sy, 0.0)
    # Only the small history-space products need chronological order.
    if history_start is None:
        by_age = to_slot = lambda v: v
    else:
        oldest_first = (jnp.arange(m) + history_start) % m
        newest_last = (jnp.arange(m) - history_start) % m
        by_age, to_slot = lambda v: v[:, oldest_first], lambda v: v[:, newest_last]
        sy = by_age(sy)[:, :, oldest_first]
    diag = jnp.diagonal(sy, axis1=-2, axis2=-1)
    # a unit diagonal keeps R invertible where a slot is masked
    R = jnp.triu(sy, 1) + jnp.eye(m, dtype=sy.dtype) * jnp.where(diag == 0, 1.0, diag)[:, None, :]
    solve = jax.lax.linalg.triangular_solve

    u = solve(R, by_age(a)[:, :, None], left_side=True, lower=False)[:, :, 0]
    q = q - _mix(to_slot(u), hist_y)
    v = jnp.where(slot_ok, _dots(hist_y, q)[0], 0.0)
    v = diag * u - by_age(v)
    w = solve(R, v[:, :, None], left_side=True, lower=False, transpose_a=True)[:, :, 0]
    return q + _mix(to_slot(w), hist_s)


def _report_failure(segment, step, slope, loss, loss0):
    for p in np.nonzero(segment)[0]:
        s = float(step[p])
        finite = (float(loss[p]) - float(loss0[p])) / s if s else float("inf")
        print(
            "Inaccurate G! Segment=", int(p), " Step=", s,
            " Deriv=", float(slope[p]), " Finite=", finite,
        )  # fmt: skip


def _report_iteration(n_iter, energy, evals, done, stalled, n_seg):
    print(
        f"  iter {int(n_iter):4d}  E={float(energy):.6f}"
        f"  evals={int(evals)}  done={int(done)}/{int(n_seg)}"
        + (f"  stalled={int(stalled)}" if stalled else "")
    )


def make_run(
    objective: Callable,
    *,
    fixed_iterations: bool = False,
    verbose: bool = False,
    stale_at: Optional[Callable] = None,
    some: Optional[tuple] = None,
) -> Callable:
    """Compile the minimization loop for ``objective(x, aux)``.

    Returns ``run(state, aux, opts, go=True) -> state``. It advances ``state``
    until the minimization has finished (``state.finished``) or the pending
    evaluation is stale (``state.stale``), whichever comes first, and not at
    all when ``go`` is False. ``opts`` comes from :func:`options`. The
    history size is the one ``state`` was made with.

    ``stale_at(x, aux)``, if given, says whether ``objective(x, aux)`` would
    be stale and costs far less. The loop then relies on that test alone and
    does not read the flag of the objective.

    ``some`` is ``(size, objective_some)``. ``objective_some(x, aux, rows)``
    returns what ``objective`` returns, with the loss and the gradient right
    for the segments ``rows`` ``[size]`` and anything for the others, and
    costs less. It serves a later trial of a line search that at most
    ``size`` segments want.
    """

    def step(st: State, aux, opts) -> State:
        dtype = st.x.dtype
        x_t = st.x + st.d * st.trial[:, None]
        if some is None:
            loss_t, g_t, stale = objective(x_t, aux)
        else:
            # Only the segments still searching read a later trial.
            size, objective_some = some
            wants = (st.status == _LS_INCREASE) | (st.status == _LS_BACKTRACK)
            n_seg = wants.shape[0]
            rows = jnp.searchsorted(
                jnp.cumsum(wants), jnp.arange(size), side="right", method="compare_all"
            )
            loss_t, g_t, stale = jax.lax.cond(
                (st.phase == _SEARCH) & (jnp.sum(wants) <= size),
                lambda: objective_some(x_t, aux, jnp.minimum(rows, n_seg - 1)),
                lambda: objective(x_t, aux),
            )
        loss_t, g_t = loss_t.astype(dtype), g_t.astype(dtype)
        if stale_at is not None:
            stale = jnp.asarray(False)
        fresh = ~stale

        # ---- line search
        init, first, later = st.phase == _INIT, st.phase == _FIRST, st.phase == _SEARCH
        alpha, loss0, slope = st.trial, st.loss, st.gtd
        linear = loss_t <= loss0 + alpha * _SIGMA_INCREASE * slope
        sufficient = loss_t <= loss0 + alpha * _SIGMA_DECREASE * slope
        increase, backtrack = st.status == _LS_INCREASE, st.status == _LS_BACKTRACK
        longer_is_lower = increase & (loss_t < st.loss_step)
        armijo = backtrack & sufficient
        too_short = backtrack & ~armijo & (alpha < opts["minstep"])
        still_lower = too_short & (loss_t < loss0)
        failed_here = later & too_short & ~still_lower
        take = longer_is_lower | armijo | still_lower

        accepted = jnp.where(
            first,
            jnp.where(st.searching & (linear | sufficient), alpha, 0.0),
            jnp.where(later, jnp.where(take, alpha, jnp.where(failed_here, 0.0, st.accepted)), st.accepted),
        ).astype(dtype)  # fmt: skip
        status = jnp.where(
            first,
            jnp.where(
                ~st.searching,
                _LS_DONE,
                jnp.where(linear, _LS_INCREASE, jnp.where(~sufficient, _LS_BACKTRACK, _LS_DONE)),
            ),
            jnp.where(
                later,
                jnp.where(
                    failed_here,
                    _LS_FAILED,
                    jnp.where(increase | armijo | still_lower, _LS_DONE, st.status),
                ),
                st.status,
            ),
        ).astype(jnp.int32)  # fmt: skip
        wants_more = (status == _LS_INCREASE) | (status == _LS_BACKTRACK)
        goes_on = fresh & ~init & jnp.any(wants_more)
        ends = fresh & ~goes_on
        next_trial = jnp.where(
            status == _LS_INCREASE,
            alpha / _FACTOR,
            jnp.where(status == _LS_BACKTRACK, alpha * _FACTOR * _FACTOR, accepted),
        ).astype(dtype)
        # A host callback keeps a program out of the persistent compilation
        # cache, so each failure is printed only when verbose. `drive` reports
        # the count per segment either way.
        if verbose:
            jax.lax.cond(
                fresh & jnp.any(failed_here),
                lambda: jax.debug.callback(
                    _report_failure, failed_here, alpha, slope, loss_t, loss0
                ),
                lambda: None,
            )

        # ---- the point the iteration closes on: the accepted step of each
        # segment. It is this trial for a segment that takes it, an earlier
        # one after a longer step that was not lower, or the iterate after a
        # search that failed.
        took = fresh & jnp.where(first, st.searching & (linear | sufficient), later & take)
        loss_step = jnp.where(took, loss_t, st.loss_step)
        g_step = jnp.where(took[:, None], g_t, st.g_step)
        held = accepted != 0
        x_new = st.x + st.d * accepted[:, None]
        loss_new = jnp.where(init, loss_t, jnp.where(held, loss_step, loss0))
        g_new = jnp.where(init, g_t, jnp.where(held[:, None], g_step, st.g))

        # ---- end of the iteration that this evaluation closes
        failed = (status == _LS_FAILED) & ~init
        retry = jnp.minimum(1.0 / jnp.sqrt(jnp.maximum(-slope, opts["minstep"])), 1.0)
        t = jnp.where(
            init, st.t, jnp.where(st.searching, jnp.where(failed, retry, accepted), st.start_t)
        ).astype(dtype)
        stalled = st.stalled | (failed & st.was_reset)
        needs_reset = st.needs_reset | (failed & ~st.was_reset)
        converged, small_steps = st.converged, st.small_steps
        if not fixed_iterations:
            small_grad = jnp.max(jnp.abs(g_new), axis=-1) <= opts["gradtol"]
            # a line search that just failed at a low-gradient point is done
            newly_converged = opts["has_gradtol"] & needs_reset & small_grad
            dE = jnp.abs(loss_new - loss0)
            rdiff = 2 * dE / (jnp.abs(loss_new) + jnp.abs(loss0) + 1e-10)
            small = (dE <= opts["atol"]) | (rdiff <= opts["rtol"])
            # A rejected zero step also has dE == 0 but says nothing about
            # progress: the restart comes next, so it neither counts nor
            # resets the run of small steps.
            counted = jnp.where(small, st.small_steps + 1, 0)
            small_steps = jnp.where(init | needs_reset, st.small_steps, counted)
            energy_converged = (small_steps >= opts["patience"]) & (
                small_grad | ~opts["has_gradtol"]
            )
            converged = st.converged | (~init & (newly_converged | energy_converged))
        all_done = False if fixed_iterations else jnp.all(converged | stalled)
        finished = ends & (all_done | (st.n_iter >= opts["max_iter"]))
        if verbose and not fixed_iterations:
            jax.lax.cond(
                ends & ~init,
                lambda: jax.debug.callback(
                    _report_iteration, st.n_iter, jnp.sum(loss_new), st.ls_evals + 1,
                    jnp.sum(converged | stalled), jnp.sum(stalled), loss_new.shape[0],
                ),
                lambda: None,
            )  # fmt: skip

        # ---- start of the next iteration, from (x_new, loss_new, g_new)
        begins = ends & ~finished
        m = st.slot_ok.shape[1]
        wide = st.sy.dtype
        y, s = g_new - st.g, x_new - st.x_ref
        # a segment with no curvature of its own adds no history
        keep = begins & ~init & (jnp.sum(y * s, axis=-1) > 1e-6)
        adds = jnp.any(keep)
        full = st.history_count >= m
        slot = jnp.where(full, st.history_start, st.history_count)
        # The large buffers are written here, not inside a branch, so that
        # the loop updates them in place.
        hist_y = st.hist_y.at[:, slot].set(jnp.where(keep[:, None], y, st.hist_y[:, slot]))
        hist_s = st.hist_s.at[:, slot].set(jnp.where(keep[:, None], s, st.hist_s[:, slot]))

        history_start = jnp.where(adds & full, (st.history_start + 1) % m, st.history_start)
        history_count = jnp.where(adds & ~full, st.history_count + 1, st.history_count)

        def begin(size):
            """The start of an iteration with the search direction taken
            from the first ``size`` history slots, or without history."""

            def branch():
                slot_ok = st.slot_ok.at[:, slot].set(jnp.where(adds, keep, st.slot_ok[:, slot]))
                if size is None:
                    d, sy = -g_new, st.sy
                else:
                    q = -g_new.astype(wide)
                    part = hist_s[:, :size]
                    a, new_column = _dots(part, q, y.astype(wide))
                    column = jnp.where(keep[:, None], new_column, st.sy[:, :size, slot])
                    sy = st.sy.at[:, :size, slot].set(column)
                    d = _direction(
                        q, a, hist_y[:, :size], part, sy[:, :size, :size],
                        slot_ok[:, :size], history_start if size == m else None,
                    ).astype(dtype)  # fmt: skip
                # A segment whose line search failed gets a fresh steepest
                # descent with its history dropped. It is marked as restarted,
                # so a second failure retires it instead of searching again.
                reset = needs_reset
                slot_ok = slot_ok & ~reset[:, None]
                d = jnp.where(reset[:, None], -g_new, d)
                x_ref = jnp.where((keep | reset)[:, None], x_new, st.x_ref)
                # converged or retired segments hold still
                inactive = converged | stalled
                d = d * (~inactive)[:, None].astype(dtype)
                # Directional derivative g . d per segment. The BFGS update can
                # point uphill; first flip the sign of the uphill components,
                # then fall back to steepest descent.
                gtd = jnp.sum(g_new * d, axis=-1)
                for repaired in (lambda d: d * -jnp.sign(g_new * d), lambda d: -g_new):
                    bad = (gtd > -1e-5) & ~inactive
                    d = jnp.where(bad[:, None], repaired(d), d)
                    gtd = jnp.sum(g_new * d, axis=-1)
                # A segment with no downhill direction cannot search. Any
                # negative slope is worth searching, since the Armijo test
                # scales with it.
                searching = ~inactive & (gtd < 0)
                # start at twice the previous accepted step, capped at 1
                start_t = jnp.minimum(t / _FACTOR, 1.0).astype(dtype)
                return d, gtd, searching, start_t, x_ref, slot_ok, sy

            return branch

        def keep_on():
            return st.d, st.gtd, st.searching, st.start_t, st.x_ref, st.slot_ok, st.sy

        # A buffer that is not full holds its pairs in the leading slots, so
        # the direction reads the shortest prefix that holds them all. One
        # switch picks between no new iteration and each kind of start.
        sizes = _prefixes(m)
        prefix = sum((history_count > size).astype(jnp.int32) for size in sizes[:-1])
        d, gtd, searching, start_t, x_ref, slot_ok, sy = jax.lax.switch(
            jnp.where(begins, jnp.where(history_count == 0, 1, 2 + prefix), 0),
            [keep_on, begin(None)] + [begin(size) for size in sizes],
        )

        pick = lambda flag, new, old: jnp.where(flag, new, old)
        new = State(
            x=pick(ends, x_new, st.x),
            loss=pick(ends, loss_new, st.loss),
            g=pick(ends, g_new, st.g),
            g_step=g_step,
            d=d, gtd=gtd, searching=searching, start_t=start_t,
            trial=pick(
                begins,
                jnp.where(searching, start_t, 0.0).astype(dtype),
                pick(goes_on, next_trial, pick(ends, 0.0, st.trial)),
            ).astype(dtype),
            loss_step=loss_step,
            accepted=pick(goes_on, accepted, st.accepted),
            status=pick(goes_on, status, st.status),
            phase=pick(begins, _FIRST, pick(goes_on, _SEARCH, st.phase)).astype(jnp.int32),
            x_ref=x_ref, hist_y=hist_y, hist_s=hist_s, sy=sy, slot_ok=slot_ok,
            history_start=history_start, history_count=history_count,
            converged=pick(ends, converged, st.converged),
            stalled=pick(ends, stalled, st.stalled),
            # the restart is applied as the next iteration begins
            needs_reset=pick(begins, False, pick(ends, needs_reset, st.needs_reset)),
            was_reset=pick(begins, needs_reset, st.was_reset),
            small_steps=pick(ends, small_steps, st.small_steps),
            t=pick(ends, t, st.t),
            n_iter=st.n_iter + begins,
            func_evals=st.func_evals + fresh,
            ls_evals=pick(begins, 0, st.ls_evals + fresh),
            ls_failures=st.ls_failures + (fresh & failed_here),
            finished=finished,
            stale=stale,
        )  # fmt: skip
        if stale_at is None:
            return new
        return new._replace(stale=~finished & stale_at(pending(new), aux))

    from jtmol.nonbonded.full_score import energy_program

    @functools.partial(energy_program, coords=lambda state, *_: state.x)
    def run(state: State, aux, opts, go=True) -> State:
        stale = False if stale_at is None else stale_at(pending(state), aux)
        state = state._replace(stale=jnp.asarray(stale))
        finished, is_stale = _SCALARS.index("finished"), _SCALARS.index("stale")
        packed = jax.lax.while_loop(
            lambda c: go & (c[0][2][finished] == 0) & (c[0][2][is_stale] == 0),
            lambda c: _pack(step(_unpack(c, state), aux, opts)),
            _pack(state),
        )
        return _unpack(packed, state)

    return run


def make_renewing(runs, renews, report) -> Callable:
    """Compile a minimization that makes its own ``aux`` inside the program.

    ``runs`` are loops of :func:`make_run`, one per source of ``aux``, and
    ``renews[i](x, x0, base)`` returns ``(aux, fits, told, onward)``: an
    ``aux`` for ``runs[i]`` that is valid at the pending point ``x``, whether
    it could be made, what the caller wants to know about the attempt, shaped
    like ``report``, and whether the next source is to be tried when this one
    could not be made. ``x0`` is the current iterate.

    Returns ``run(state, base, opts) -> (state, fits, told, renewals)``. At
    its entry and whenever a loop stops on a stale evaluation, the program
    takes the ``aux`` of the first source that can make one at the pending
    point and goes on in the loop of that source, with no return to the host
    in between. It ends when the minimization has finished; with ``fits``
    False when no ``aux`` could be made, ``told`` then being that of the last
    attempt; or when an ``aux`` was stale at the point it was made for.
    ``renewals`` counts the attempts of each source.
    """

    def source(i):
        def attempt(carry, base, opts):
            state, _, _, _, renewals = carry
            aux, fits, told, onward = renews[i](pending(state), state.x, base)
            state = runs[i](state, aux, opts, fits)
            return state, fits, told, ~fits & onward, renewals.at[i].add(1)

        return attempt

    from jtmol.nonbonded.full_score import energy_program

    @functools.partial(energy_program, coords=lambda state, *_: state.x)
    def run(state: State, base, opts):
        def renewal(carry):
            evals = carry[0].func_evals
            carry = source(0)(carry[:5], base, opts)
            # A later source is asked only where the one before it failed:
            # a loop that makes one pass or none.
            for i in range(1, len(runs)):
                carry, _ = jax.lax.while_loop(
                    lambda c: c[1],
                    lambda c, i=i: (source(i)(c[0], base, opts), jnp.asarray(False)),
                    (carry, carry[3]),
                )
            return carry + (carry[0].func_evals > evals,)

        start = (
            state, jnp.asarray(True), jax.tree.map(jnp.asarray, report), jnp.asarray(False),
            jnp.zeros(len(runs), jnp.int32), jnp.asarray(True),
        )  # fmt: skip
        state, fits, told, _, renewals, _ = jax.lax.while_loop(
            lambda c: ~c[0].finished & c[1] & c[5], renewal, start
        )
        return state, fits, told, renewals

    return run


def pending(state: State):
    """The point ``[p, S]`` that the next evaluation is made at."""
    return state.x + state.d * state.trial[:, None]


def report_failures(state: State) -> None:
    """Print the count of failed line searches of each segment that had one."""
    failures = np.asarray(state.ls_failures)
    for segment in np.nonzero(failures)[0]:
        print(
            "Inaccurate G! Segment=", int(segment),
            " Failed line searches=", int(failures[segment]),
        )  # fmt: skip


def drive(run: Callable, state: State, aux, opts, refresh: Optional[Callable] = None):
    """Run a minimization to its end.

    Whenever the loop stops on a stale evaluation, ``refresh(aux, state)``
    must return an ``aux`` that is valid at the pending point,
    ``pending(state)``. Returns the final state and the last ``aux``.
    """
    stopped_at = -1
    while True:
        state = run(state, aux, opts)
        if not bool(state.stale):
            report_failures(state)
            return state, aux
        evals = int(state.func_evals)
        if refresh is None or evals == stopped_at:
            raise RuntimeError("the objective is stale at the point it was refreshed for")
        stopped_at = evals
        aux = refresh(aux, state)


__all__ = [
    "State", "drive", "history_size_for", "init_state", "make_renewing", "make_run", "options",
    "pending", "report_failures",
]  # fmt: skip
