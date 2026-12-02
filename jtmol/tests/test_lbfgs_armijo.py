"""LBFGS_Armijo follows tmol 1.0.0's optimizer evaluation by evaluation.

The reference trajectories in ``data/lbfgs_armijo_tmol1.json`` come from
tmol 1.0.0's ``LBFGS_Armijo`` run on the objectives in ``lbfgs_cases.py``
(``scripts/protocol_parity/tmol_lbfgs_reference.py`` regenerates them).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from jtmol.optimization.lbfgs_armijo import LBFGS_Armijo
from jtmol.tests import lbfgs_cases

REFERENCE = json.loads(
    (pathlib.Path(__file__).parent / "data" / "lbfgs_armijo_tmol1.json").read_text()
)


@pytest.mark.parametrize("name", sorted(lbfgs_cases.CASES))
def test_trajectory_matches_tmol(name):
    case = lbfgs_cases.CASES[name]
    ref = REFERENCE[name]
    losses = []
    optimizer = LBFGS_Armijo(segment_ids=case["segment_ids"], **case["kwargs"])
    x = optimizer.minimize(lbfgs_cases.make_closure(case, losses), case["x0"])

    assert optimizer.n_iter == ref["n_iter"]
    assert len(losses) == len(ref["losses"])
    assert optimizer.func_evals == len(losses)
    assert optimizer.converged.tolist() == ref["converged"]
    assert optimizer.stalled.tolist() == ref["stalled"]
    losses, ref_losses = np.asarray(losses), np.asarray(ref["losses"])
    # Rounding differences grow along a Rosenbrock trajectory, so the early
    # evaluations carry the tight bound.
    np.testing.assert_allclose(losses[:150], ref_losses[:150], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(losses, ref_losses, rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(x, np.asarray(ref["x"]), atol=1e-5)
    assert x.dtype == case["x0"].dtype


def test_scalar_loss_single_segment():
    optimizer = LBFGS_Armijo(atol=1e-12, patience=2)
    x = optimizer.minimize(lambda x: (np.sum((x - 3.0) ** 2), 2.0 * (x - 3.0)), np.zeros(5))
    np.testing.assert_allclose(x, 3.0, atol=1e-6)
    assert optimizer.converged.all()


def test_rejects_bad_options():
    with pytest.raises(ValueError):
        LBFGS_Armijo(patience=0)
    with pytest.raises(ValueError):
        LBFGS_Armijo(atol=-1.0)
