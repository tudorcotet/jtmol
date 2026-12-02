# Contributing to jtmol

jtmol ports [tmol](https://github.com/RosettaCommons/tmol) to JAX. It keeps
upstream's residue types, score terms and kinematics, and replaces PyTorch and
the C++/CUDA kernels with JAX functions.

## Setup

```bash
uv pip install -e ".[dev,ligand]"
pytest
```

`pytest` runs `jtmol/tests/`. The ligand tests skip without the `ligand`
extra, and three tests of `jtmol/tests/io/test_ligand_smoke.py` skip without
a tmol v1.0.0 checkout at `./tmol`.
`tests/test_panel_snapshot.py` scores twelve structures against stored
energies and reads eight of them from a tmol v1.0.0 checkout at `./tmol`.
See [`tests/README.md`](tests/README.md).

## Conventions

Five rules hold everywhere in the package, and each exists so that `jit`,
`vmap`, `grad` and `lax.scan` compose over any part of it.

1. **Data structures are pytrees.** Poses, kinematic trees and term states
   are `attrs` classes registered through `@pytree_dataclass` in
   `jtmol.types`. Arrays are fields and methods are pure functions.
2. **No PyTorch.** The package does not import `torch`. The Ramachandran,
   omega and Dunbrack tables are `.npz` files that
   `scripts/convert_binary_tables.py` writes from tmol's binary tables.
   That script and the comparison scripts under `scripts/` and
   `benchmarks/` run in tmol's environment.
3. **Gradients come from `jax.grad`.** Write the forward pass and let JAX
   differentiate it. A custom JVP or VJP needs a reason stated in its
   docstring and a test against plain autodiff. The reasons in the codebase
   are matching tmol's analytic derivatives of angles and dihedrals
   (`jtmol/score/common/geom.py`), fewer operations for XLA to compile
   (`jtmol/numeric/bspline.py`) and measured speedups
   (`jtmol/nonbonded/fast.py`, `jtmol/score/common/take.py`).
4. **Every energy term returns one value per pose.** `EnergyTerm.__call__`
   returns `dict[ScoreType, Array]` with arrays of shape `[n_poses]`, which
   lines up with the batch axis of `PoseStack`.
5. **Python loops stay outside `jit`.** Schedules, weight ramps and the outer
   loops of packing and relax are plain Python. One energy evaluation, one
   minimizer step or one kinematic sweep is a pure JAX function.

## Adding an energy term

A term subclasses `jtmol.score.energy_term.EnergyTerm` and implements three
methods.

`score_types_provided(self)` lists the channels the term produces. One term
can own several: `LJLKEnergyTerm` owns `fa_ljatr`, `fa_ljrep` and `fa_lk`.

`setup_for_pose_stack(self, pose_stack, pbt=None)` runs once per `PoseStack`
and returns a pytree of everything that does not depend on coordinates, such
as gathered parameters and bonded-atom indices. It must not read
`pose_stack.coords`.

`__call__(self, pose_stack, term_state, coords_override=None)` computes the
energies. It must read coordinates through `coords_override` when that is
given, because the minimizer and every `jax.grad` call pass coordinates that
way.

```python
# jtmol/score/my_term/my_energy_term.py
from typing import Any, Optional

import jax
import jax.numpy as jnp

from jtmol.score.energy_term import EnergyTerm
from jtmol.score.score_types import ScoreType


class MyEnergyTerm(EnergyTerm):
    def score_types_provided(self) -> list[ScoreType]:
        return [ScoreType.my_channel]

    def setup_for_pose_stack(self, pose_stack: Any, pbt: Any = None):
        return {"params": jnp.asarray(...)}

    def __call__(
        self,
        pose_stack: Any,
        term_state,
        coords_override: Optional[jax.Array] = None,
    ) -> dict[ScoreType, jax.Array]:
        coords = coords_override if coords_override is not None else pose_stack.coords
        energy_per_pose = jnp.sum(...)  # shape [n_poses]
        return {ScoreType.my_channel: energy_per_pose.astype(jnp.float32)}
```

Then register it:

1. Add the channel to `jtmol.score.score_types.ScoreType`, before
   `n_score_types`. Leave existing members in place, because their integer
   values are stored in saved outputs.
2. Add the term to `_TERM_FOR_TYPE` in `jtmol/score/score_function.py` as
   `"package.module:ClassName"`. The score function imports it the first time
   a weight is set for one of its channels.
3. Re-export the class from `jtmol/score/my_term/__init__.py`.

Add a test under `jtmol/tests/` that checks the output shape and compares
`jax.grad` with a finite difference. `jtmol/tests/test_gradcheck.py` has the
pattern.

## Before opening a pull request

- `pytest` passes. Skips are acceptable for layers that need optional
  dependencies. Failures are not.
- A change to any energy re-baselines `tests/snapshots/panel_energies.csv` in
  the same commit and says why.
- New terms return `float32[n_poses]` per channel and honour
  `coords_override`.
- Documentation that quotes a number says how to reproduce it.
