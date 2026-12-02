"""Analytic objectives shared by the L-BFGS test and its reference generator.

Pure numpy, so the script that records the reference trajectories with
tmol 1.0.0 (``scripts/protocol_parity/tmol_lbfgs_reference.py``) evaluates the
same floating-point operations as the test does.
"""

from __future__ import annotations

import numpy as np


def bowl(x):
    """Quadratic bowl with condition number 1e3."""
    a = np.logspace(0.0, 3.0, x.size)
    return 0.5 * np.sum(a * x * x), a * x


def rosenbrock(x):
    """Chained Rosenbrock function."""
    lo, hi = x[:-1], x[1:]
    f = np.sum(100.0 * (hi - lo * lo) ** 2 + (1.0 - lo) ** 2)
    g = np.zeros_like(x)
    g[:-1] += -400.0 * lo * (hi - lo * lo) - 2.0 * (1.0 - lo)
    g[1:] += 200.0 * (hi - lo * lo)
    return f, g


def coupled(x):
    """Tridiagonal quadratic with a linear term."""
    ax = 2.5 * x
    ax[:-1] -= x[1:]
    ax[1:] -= x[:-1]
    b = np.cos(np.arange(x.size))
    return 0.5 * np.dot(x, ax) - np.dot(b, x), ax - b


def wrong_sign(x):
    """Sphere whose reported gradient points uphill; every line search fails."""
    return np.sum(x * x), -2.0 * x


def _start(n, seed):
    return np.random.default_rng(seed).uniform(-1.5, 1.5, n)


def _case(functions, sizes, shuffle=False, dtype=np.float64, **kwargs):
    segment_ids = np.repeat(np.arange(len(sizes)), sizes)
    if shuffle:
        segment_ids = np.random.default_rng(7).permutation(segment_ids)
    x0 = np.zeros(segment_ids.size)
    for i, n in enumerate(sizes):
        x0[segment_ids == i] = _start(n, 100 + i)
    return dict(
        functions=functions,
        segment_ids=segment_ids,
        x0=x0.astype(dtype),
        kwargs=kwargs,
    )


# name -> objectives per segment, layout and optimizer options
CASES = {
    # equal-sized contiguous segments, default options
    "dense_default": _case([bowl, rosenbrock, coupled], [200, 200, 200]),
    # unequal interleaved segments; a short history wraps its circular buffer
    "ragged_short_history": _case(
        [rosenbrock, bowl, coupled],
        [150, 300, 220],
        shuffle=True,
        history_size=7,
        max_iter=150,
        rtol=1e-7,
        atol=None,
        patience=2,
        gradtol=1e-3,
    ),
    # one segment restarts and then retires while the other converges
    "failed_line_search": _case([coupled, wrong_sign], [120, 120]),
    "fixed_iterations": _case([rosenbrock], [300], fixed_iterations=True, max_iter=15),
    # the options the kinematic relax stage uses
    "relax_options": _case(
        [rosenbrock, coupled],
        [250, 250],
        rtol=0.01,
        atol=None,
        patience=1,
        gradtol=180.0 / np.pi,
    ),
    "single_precision": _case([bowl, coupled], [200, 200], dtype=np.float32, max_iter=40),
}


def make_closure(case, record=None):
    """``x -> (loss per segment, grad)``; appends each loss vector to ``record``."""
    ids = case["segment_ids"]
    masks = [ids == i for i in range(len(case["functions"]))]

    def closure(x):
        x = np.asarray(x)
        loss = np.zeros(len(masks), dtype=x.dtype)
        grad = np.zeros_like(x)
        for i, (fn, mask) in enumerate(zip(case["functions"], masks)):
            f, g = fn(x[mask].astype(np.float64))
            loss[i] = f
            grad[mask] = g
        if record is not None:
            record.append(loss.tolist())
        return loss, grad

    return closure
