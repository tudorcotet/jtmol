"""L-BFGS with an Armijo line search, one independent problem per segment.

Port of ``tmol/optimization/_lbfgs_armijo.py`` and the line-search state
machine in ``tmol/optimization/armijo_compiled.impl.hh``. Scaling and
parameters follow Rosetta.

A segment is a set of parameter elements that is minimized on its own, in
practice one pose of a stack. Every segment has its own curvature history,
step length, line search and convergence test, so minimizing a stack gives
each pose the trajectory it would have alone. One objective call evaluates
all segments.

The optimizer state lives in host numpy arrays and the loop is plain Python.
The objective is the expensive part and is the caller's jitted function. The
small history-space solve runs in float64 whatever the parameter dtype, which
numpy provides without the x64 flag.
:mod:`jtmol.optimization.lbfgs_compiled` holds the same algorithm as one
compiled program, for an objective that is a pure JAX function.
"""

from __future__ import annotations

from math import isfinite
from numbers import Integral, Real
from typing import Callable

import numpy as np

# per-segment line search states
_LS_DONE = 0
_LS_INCREASE = 1  # the step looked linear; a longer one is tried
_LS_BACKTRACK = 2
_LS_FAILED = 3


def _solve_triangular(R: np.ndarray, b: np.ndarray, upper: bool) -> np.ndarray:
    """Solve ``R x = b`` for batched triangular ``R`` [p, m, m] and ``b`` [p, m]."""
    m = b.shape[-1]
    x = np.zeros_like(b)
    order = range(m - 1, -1, -1) if upper else range(m)
    for i in order:
        done = slice(i + 1, m) if upper else slice(0, i)
        x[:, i] = (b[:, i] - np.einsum("pj,pj->p", R[:, i, done], x[:, done])) / R[:, i, i]
    return x


def _lbfgs_two_loop(grad, dirs, stps, history_start=0):
    """L-BFGS search direction ``-H_k @ grad`` per segment.

    Uses the compact representation of Byrd, Nocedal and Schnabel
    (Math. Prog. 63, 1994) with ``H_0 = I``::

        M = [[R^-T (D + Y^T Y) R^-1, -R^-T], [-R^-1, 0]]
        H_k g = g + [S Y] M [S^T g ; Y^T g]

    ``grad`` is [p, n]; ``dirs`` (the y vectors) and ``stps`` (the s vectors)
    are [m, p, n] in their physical circular-buffer slots, the oldest at
    ``history_start``.
    """
    out_dtype = grad.dtype
    # [p, m, n], so every product below is one batched BLAS call
    S = stps.astype(np.float64).transpose(1, 0, 2)
    Y = dirs.astype(np.float64).transpose(1, 0, 2)
    q = -grad.astype(np.float64)[:, :, None]
    a = (S @ q)[:, :, 0]  # a_i = s_i . g
    SY = S @ Y.transpose(0, 2, 1)  # SY_ij = s_i . y_j
    # Only the small history-space products need chronological order.
    if history_start:
        a = np.roll(a, -history_start, axis=-1)
        SY = np.roll(SY, (-history_start, -history_start), axis=(-2, -1))
    R = np.triu(SY)
    D = np.diagonal(SY, axis1=-2, axis2=-1).copy()
    # A segment that skipped an update has an all-zero row and column there;
    # a unit diagonal keeps R invertible and leaves the direction unchanged.
    slot = np.arange(R.shape[-1])
    R[:, slot, slot] = np.where(D == 0, 1.0, D)

    u = _solve_triangular(R, a, upper=True)
    Du = D * u
    if history_start:
        u = np.roll(u, history_start, axis=-1)
    q = q - Y.transpose(0, 2, 1) @ u[:, :, None]
    v = (Y @ q)[:, :, 0]
    if history_start:
        v = np.roll(v, -history_start, axis=-1)
    v = Du - v
    p = _solve_triangular(np.swapaxes(R, -2, -1), v, upper=False)
    if history_start:
        p = np.roll(p, history_start, axis=-1)
    return (q + S.transpose(0, 2, 1) @ p[:, :, None])[:, :, 0].astype(out_dtype)


def _armijo_linesearch_segmented(
    func,
    derphi0,
    phi0,
    alpha0,
    searching,
    factor=0.5,
    sigma_decrease=0.1,
    sigma_increase=0.8,
    minstep=1e-6,
):
    """Armijo search over ``f(x + alpha d)`` with one ``alpha`` per segment.

    See D.P. Bertsekas, Nonlinear Programming, 2nd ed, 1999, page 29. A first
    step that meets the ``sigma_increase`` test looks linear, so one longer
    step (``alpha / factor``) is tried and kept if it is lower. A first step
    that fails the ``sigma_decrease`` test is shortened by ``factor**2`` until
    it passes or drops below ``minstep``.

    Returns the accepted step and its function value per segment, the number
    of calls to ``func``, the per-segment status, and whether the last call to
    ``func`` was made at the accepted steps.
    """
    alpha = np.where(searching, alpha0, 0).astype(alpha0.dtype)
    phi = func(alpha)
    n_evals = 1

    linear = phi <= phi0 + alpha * sigma_increase * derphi0
    sufficient = phi <= phi0 + alpha * sigma_decrease * derphi0
    took = searching & (linear | sufficient)
    accepted = np.where(took, alpha, 0).astype(alpha.dtype)
    phi_accepted = np.where(took, phi, phi0)
    status = np.where(
        ~searching,
        _LS_DONE,
        np.where(linear, _LS_INCREASE, np.where(~sufficient, _LS_BACKTRACK, _LS_DONE)),
    )

    while ((status == _LS_INCREASE) | (status == _LS_BACKTRACK)).any():
        increase = status == _LS_INCREASE
        backtrack = status == _LS_BACKTRACK
        trial = np.where(
            increase, alpha / factor, np.where(backtrack, alpha * factor * factor, accepted)
        ).astype(alpha.dtype)
        phi_trial = func(trial)
        n_evals += 1

        longer_is_lower = increase & (phi_trial < phi)
        armijo = backtrack & (phi_trial <= phi0 + trial * sigma_decrease * derphi0)
        too_short = backtrack & ~armijo & (trial < minstep)
        still_lower = too_short & (phi_trial < phi0)
        failed = too_short & ~still_lower

        take = longer_is_lower | armijo | still_lower
        accepted = np.where(take, trial, np.where(failed, 0, accepted)).astype(alpha.dtype)
        phi_accepted = np.where(take, phi_trial, np.where(failed, phi0, phi_accepted))
        status = np.where(
            failed,
            _LS_FAILED,
            np.where(increase | armijo | still_lower, _LS_DONE, status),
        )
        for p in np.nonzero(failed)[0]:
            step = float(trial[p])
            finite = (float(phi_trial[p]) - float(phi0[p])) / step if step else float("inf")
            print(
                "Inaccurate G! Segment=", int(p), " Step=", step,
                " Deriv=", float(derphi0[p]), " Finite=", finite,
            )  # fmt: skip
        alpha = trial
        phi = phi_trial

    return accepted, phi_accepted, n_evals, status, bool(np.array_equal(alpha, accepted))


class LBFGS_Armijo:
    """L-BFGS with an Armijo line search.

    Parameters:
        lr (float): first trial step length (default: 1)
        max_iter (int): maximal number of iterations (default: 200)
        rtol (float): relative energy-change tolerance (default: None)
        atol (float): absolute energy-change tolerance (default: 1e-2)
        gradtol (float): max |gradient| required for convergence; a failed
            line search below it also converges (default: None)
        history_size (int): update history size (default: 200)
        minstep (float): shortest step the line search tries (default: 1e-12)
        verbose (bool): print one line per iteration (default: False)
        segment_ids (array): the segment (e.g. pose) each parameter element
            belongs to; each segment is minimized independently (default: one)
        fixed_iterations (bool): run exactly ``max_iter`` iterations instead
            of testing convergence (default: False)
        patience (int): consecutive small iterations required (default: 5)

    After :meth:`minimize`, ``n_iter``, ``func_evals``, ``loss``,
    ``converged`` and ``stalled`` describe the run; the last three hold one
    entry per segment.
    """

    supports_segments = True

    def __init__(
        self,
        lr=1,
        max_iter=200,
        rtol=None,
        atol=1e-2,
        gradtol=None,
        history_size=200,
        minstep=1e-12,
        verbose=False,
        segment_ids=None,
        fixed_iterations=False,
        *,
        patience=5,
    ):
        if isinstance(patience, bool) or not isinstance(patience, Integral) or patience < 1:
            raise ValueError("patience must be a positive integer")
        for name, value in (("rtol", rtol), ("atol", atol), ("gradtol", gradtol)):
            if value is not None and (
                not isinstance(value, Real) or not isfinite(value) or value < 0
            ):
                raise ValueError(f"{name} must be None or a finite nonnegative number")
        self.lr = lr
        self.max_iter = max_iter
        self.rtol = rtol
        self.atol = atol
        self.gradtol = gradtol
        self.history_size = history_size
        self.minstep = minstep
        self.verbose = verbose
        self.segment_ids = segment_ids
        self.fixed_iterations = fixed_iterations
        self.patience = patience

        self.n_iter = 0
        self.func_evals = 0
        self.loss = None
        self.converged = None
        self.stalled = None

    def _init_segments(self, n_elements: int) -> None:
        """Index that scatters a parameter vector to [n_segments, segment_size]."""
        if self.segment_ids is None:
            segment_ids = np.zeros(n_elements, dtype=np.int64)
        else:
            segment_ids = np.asarray(self.segment_ids).reshape(-1).astype(np.int64)
        assert segment_ids.size == n_elements, "segment_ids needs one entry per parameter element"
        assert (segment_ids >= 0).all(), "segment_ids must be non-negative"
        counts = np.bincount(segment_ids)
        assert (counts > 0).all(), "segment_ids must not skip a segment"
        # rank of each element within its own segment
        order = np.argsort(segment_ids, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(n_elements) - (np.cumsum(counts) - counts)[segment_ids[order]]
        self._segment_ids = segment_ids
        self._n_segments = counts.size
        self._segment_size = int(counts.max())
        self._pad_index = segment_ids * self._segment_size + rank

    def _pad(self, values: np.ndarray) -> np.ndarray:
        out = np.zeros(self._n_segments * self._segment_size, dtype=values.dtype)
        out[self._pad_index] = values
        return out.reshape(self._n_segments, self._segment_size)

    def _unpad(self, padded: np.ndarray) -> np.ndarray:
        return padded.reshape(-1)[self._pad_index]

    def _seg_sum(self, values: np.ndarray) -> np.ndarray:
        return self._pad(values).sum(-1)

    def _warn_tolerances(self, dtype) -> None:
        # tolerances below sqrt(eps) of the parameter dtype cannot be resolved
        dtype_based_tol = float(np.finfo(dtype).eps ** 0.5)
        for name in ("rtol", "atol"):
            tol = getattr(self, name)
            if tol is not None and 0 < tol < dtype_based_tol:
                print(f"  WARNING: {name} ({tol}) is too low for dtype! ({dtype_based_tol})")

    def minimize(
        self,
        closure: Callable[[np.ndarray], tuple],
        x0,
    ) -> np.ndarray:
        """Run the whole minimization trajectory from ``x0``.

        ``closure(x)`` returns ``(loss, grad)``: one loss per segment (a
        scalar when there is one segment) and the gradient of their sum with
        the shape of ``x``. Returns the minimized parameters with the shape
        and dtype of ``x0``.
        """
        x0 = np.asarray(x0)
        x = x0.reshape(-1).copy()
        dtype = x.dtype
        if not x.size:  # nothing to move
            loss, _ = closure(x.reshape(x0.shape))
            self.n_iter, self.func_evals = 0, 1
            self.loss = np.asarray(loss, dtype=dtype).reshape(-1)
            self.converged = np.ones(self.loss.size, dtype=bool)
            self.stalled = np.zeros(self.loss.size, dtype=bool)
            return x.reshape(x0.shape)
        self._init_segments(x.size)
        n_seg, seg_ids = self._n_segments, self._segment_ids

        def evaluate(x):
            loss, grad = closure(x.reshape(x0.shape))
            return (
                np.asarray(loss, dtype=dtype).reshape(n_seg),
                np.asarray(grad, dtype=dtype).reshape(-1),
            )

        # At most one curvature pair is created per iteration after the first.
        history_size = min(self.history_size, max(1, self.max_iter - 1))
        self._warn_tolerances(dtype)

        loss_vec, g = evaluate(x)
        func_evals = 1

        old_dirs = np.zeros((history_size, n_seg, self._segment_size), dtype=dtype)
        old_stps = np.zeros_like(old_dirs)
        history_start = 0
        history_count = 0
        x_ref = x.copy()  # reference position for the s vectors
        # stationary segments; segments that gave up; segments owed a
        # steepest-descent restart after a failed line search
        converged = np.zeros(n_seg, dtype=bool)
        stalled = np.zeros(n_seg, dtype=bool)
        needs_reset = np.zeros(n_seg, dtype=bool)
        was_reset = np.zeros(n_seg, dtype=bool)
        small_steps = np.zeros(n_seg, dtype=np.int64)
        prev_g = None
        t = np.full(n_seg, self.lr, dtype=dtype)

        n_iter = 0
        while n_iter < self.max_iter:
            n_iter += 1

            # search direction
            if n_iter == 1:
                d = -g
            else:
                y = g - prev_g
                s = x - x_ref  # displacement since the last kept step
                # a segment with no curvature of its own adds no history
                keep = self._seg_sum(y * s) > 1e-6
                if keep.any():
                    if history_count < history_size:
                        idx = history_count
                        history_count += 1
                    else:
                        idx = history_start
                        history_start = (history_start + 1) % history_size
                    keep_elem = keep[seg_ids]
                    old_dirs[idx] = self._pad(np.where(keep_elem, y, 0).astype(dtype))
                    old_stps[idx] = self._pad(np.where(keep_elem, s, 0).astype(dtype))
                    x_ref = np.where(keep_elem, x, x_ref)
                if history_count == 0:
                    d = -g
                else:
                    d = self._unpad(
                        _lbfgs_two_loop(
                            self._pad(g),
                            old_dirs[:history_count],
                            old_stps[:history_count],
                            history_start,
                        )
                    )

            # A segment whose line search failed gets a fresh steepest
            # descent with its history dropped. It is marked as restarted, so
            # a second failure retires it instead of searching again.
            was_reset = needs_reset.copy()
            if needs_reset.any():
                old_dirs[:, needs_reset, :] = 0.0
                old_stps[:, needs_reset, :] = 0.0
                reset_elem = needs_reset[seg_ids]
                d = np.where(reset_elem, -g, d)
                x_ref = np.where(reset_elem, x, x_ref)
                needs_reset[:] = False

            # converged or retired segments hold still
            inactive = converged | stalled
            d = d * (~inactive)[seg_ids].astype(dtype)

            prev_g = g.copy()
            prev_loss_vec = loss_vec

            # Directional derivative g . d per segment. The BFGS update can
            # point uphill; first flip the sign of the uphill components,
            # then fall back to steepest descent.
            gtd = self._seg_sum(g * d)
            for check in (1, 2):
                bad = (gtd > -1e-5) & ~inactive
                if not bad.any():
                    break
                repaired = d * -np.sign(g * d) if check == 1 else -g
                d = np.where(bad[seg_ids], repaired, d)
                gtd = self._seg_sum(g * d)

            # A segment with no downhill direction cannot search. Any
            # negative slope is worth searching, since the Armijo test
            # scales with it.
            searching = ~inactive & (gtd < 0)
            # start at twice the previous accepted step, capped at 1
            start_t = np.minimum(t / 0.5, 1.0).astype(dtype)
            x_backup = x.copy()
            last = {}

            def linefn(alpha_vec):
                last["x"] = x_backup + d * alpha_vec[seg_ids]
                last["loss"], last["g"] = evaluate(last["x"])
                return last["loss"]

            accepted, _, ls_evals, status, trial_is_accepted = _armijo_linesearch_segmented(
                linefn, gtd, prev_loss_vec, start_t, searching, minstep=self.minstep
            )
            if not trial_is_accepted:
                linefn(accepted)
                ls_evals += 1
            x, loss_vec, g = last["x"], last["loss"], last["g"]
            func_evals += ls_evals

            # A failed search restarts from a step sized by the slope. The
            # restart is applied on the next iteration so the other segments
            # are not held up.
            failed = status == _LS_FAILED
            retry = np.minimum(1.0 / np.sqrt(np.maximum(-gtd, self.minstep)), 1.0)
            t = np.where(searching, np.where(failed, retry, accepted), start_t).astype(dtype)
            stalled |= failed & was_reset
            needs_reset |= failed & ~was_reset

            if self.fixed_iterations:
                continue

            # Each segment stops at the iteration where it would stop alone,
            # so a pose's result does not depend on the rest of the stack.
            newly_converged = np.zeros(n_seg, dtype=bool)
            small_grad = None
            if self.gradtol is not None:
                small_grad = np.abs(self._pad(g)).max(-1) <= self.gradtol
                # a line search that just failed at a low-gradient point is done
                newly_converged |= needs_reset & small_grad
            dE = np.abs(loss_vec - prev_loss_vec)
            small = np.zeros(n_seg, dtype=bool)
            if self.atol is not None:
                small |= dE <= self.atol
            if self.rtol is not None:
                rdiff = 2 * dE / (np.abs(loss_vec) + np.abs(prev_loss_vec) + 1e-10)
                small |= rdiff <= self.rtol
            # A rejected zero step also has dE == 0 but says nothing about
            # progress: the restart comes next, so it neither counts nor
            # resets the run of small steps.
            counted = np.where(small, small_steps + 1, 0)
            small_steps = np.where(needs_reset, small_steps, counted)
            energy_converged = small_steps >= self.patience
            if small_grad is not None:
                energy_converged &= small_grad
            converged |= newly_converged | energy_converged
            done = converged | stalled
            if self.verbose:
                print(
                    f"  iter {n_iter:4d}  E={float(loss_vec.sum()):.6f}"
                    f"  evals={ls_evals}  done={int(done.sum())}/{n_seg}"
                    + (f"  stalled={int(stalled.sum())}" if stalled.any() else "")
                )
            if done.all():
                break

        if self.verbose:
            print(
                f"  LBFGS_Armijo done: {n_iter} iters, {func_evals} func evals,"
                f" E={float(loss_vec.sum()):.4f}"
            )
        self.n_iter = n_iter
        self.func_evals = func_evals
        self.loss = loss_vec
        self.converged = converged
        self.stalled = stalled
        return x.reshape(x0.shape)


__all__ = ["LBFGS_Armijo"]
