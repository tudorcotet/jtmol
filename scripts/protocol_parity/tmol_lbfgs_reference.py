"""Record tmol 1.0.0 ``LBFGS_Armijo`` trajectories on analytic objectives.

Run with a Python that has tmol 1.0.0, from the repository root::

    python scripts/protocol_parity/tmol_lbfgs_reference.py \
        jtmol/tests/data/lbfgs_armijo_tmol1.json

Writes, per case in ``jtmol/tests/lbfgs_cases.py``, the loss of every segment
at every objective evaluation, the iteration and evaluation counts and the
final parameters.
"""

import importlib.util
import json
import pathlib
import sys

import torch
from tmol.optimization._lbfgs_armijo import LBFGS_Armijo

root = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "lbfgs_cases", root / "jtmol" / "tests" / "lbfgs_cases.py"
)
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)

out = {}
for name, case in cases.CASES.items():
    param = torch.nn.Parameter(torch.tensor(case["x0"]))
    losses = []
    objective = cases.make_closure(case, losses)

    def closure():
        loss, grad = objective(param.detach().numpy())
        param.grad = torch.from_numpy(grad.copy())
        return torch.from_numpy(loss.copy())

    optimizer = LBFGS_Armijo(
        [param], segment_ids=torch.tensor(case["segment_ids"]), **case["kwargs"]
    )
    optimizer.step(closure)
    state = optimizer.state[param]
    out[name] = {
        "losses": losses,
        "n_iter": state["n_iter"],
        "func_evals": state["func_evals"],
        "converged": state["converged"].tolist(),
        "stalled": state["stalled"].tolist(),
        "x": param.detach().double().tolist(),
    }
    print(name, "iters", state["n_iter"], "evals", state["func_evals"], losses[-1])

pathlib.Path(sys.argv[1]).write_text(json.dumps(out))
