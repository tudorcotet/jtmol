"""Example: ``jax.grad`` of the jtmol energy with respect to coordinates.

The score function is a differentiable JAX function of the Cartesian
coordinates, so it can serve as the loss of a training loop or be
composed with a neural network.

This script shows two patterns:

    1. **Cartesian gradient** - ``dE / d(xyz)``, the gradient the
       Cartesian minimizer uses, computed here directly with
       ``jax.grad``.

    2. **Gradient through a coordinate-building function** -
       ``dE / d(dofs)``, where ``dofs`` is a Cartesian offset added to
       the starting coordinates, one displacement vector per atom. These
       are not kinematic degrees of freedom: no torsion or bond geometry
       is involved. Any JAX function that builds coordinates from its
       own variables and passes them to the score function is
       differentiated the same way.

``jax.value_and_grad(energy_of_dofs)`` returns the loss and its gradient,
which is what an optimizer step takes.

Run it:

    python examples/differentiable_folding.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path


DEFAULT_PDB = Path(__file__).resolve().parent.parent / "jtmol" / "tests" / "data" / "1ubq.pdb"

INPUT_PDB = Path(os.environ.get("JTMOL_PDB", str(DEFAULT_PDB)))
N_SGD_STEPS = int(os.environ.get("JTMOL_STEPS", "20"))
LEARNING_RATE = float(os.environ.get("JTMOL_LR", "1e-3"))
SEED = int(os.environ.get("JTMOL_SEED", "0"))


def _banner(title: str) -> None:
    line = "-" * 60
    print(f"\n{line}\n{title}\n{line}")


def main() -> int:
    _banner("jtmol: differentiable folding with jax.grad")
    print(f"Input PDB:        {INPUT_PDB}")
    print(f"SGD steps:        {N_SGD_STEPS}")
    print(f"Learning rate:    {LEARNING_RATE}")
    print(f"Seed:             {SEED}")

    if not INPUT_PDB.exists():
        print(f"ERROR: Input PDB not found at {INPUT_PDB}", file=sys.stderr)
        return 2

    import jax
    import jax.numpy as jnp

    from jtmol import pose_stack_from_pdb, beta2016_score_function

    # ------------------------------------------------------------------ #
    # Set up the pose and score function.                                #
    #                                                                    #
    # ``state`` is the precomputed per-term state. The energy functions  #
    # below close over it, so the setup runs once and not at every       #
    # gradient step.                                                     #
    # ------------------------------------------------------------------ #
    _banner("Step 1/3: Load pose + build score function")
    pose_stack = pose_stack_from_pdb(str(INPUT_PDB))
    sfxn = beta2016_score_function()
    state = sfxn.setup_for_pose_stack(pose_stack)
    base_coords = pose_stack.coords  # [n_poses, max_n_atoms, 3]
    print(f"  base_coords shape: {base_coords.shape}")

    # ------------------------------------------------------------------ #
    # Pattern 1: dE/d(xyz) - gradient w.r.t. Cartesian coordinates.      #
    #                                                                    #
    # The variables are the atomic coordinates themselves, and the total #
    # energy is differentiated with respect to them. An MD-style         #
    # integrator or a coordinate-space refinement loop takes this form.  #
    # ------------------------------------------------------------------ #
    _banner("Step 2/3: jax.grad of E w.r.t. coordinates")

    def energy_of_coords(coords: jnp.ndarray) -> jnp.ndarray:
        # ``sfxn(...)`` returns shape ``[n_poses]``; ``.sum()`` makes
        # it a scalar, which is what ``jax.grad`` requires.
        return sfxn(pose_stack, state=state, coords_override=coords).sum()

    grad_of_coords = jax.jit(jax.grad(energy_of_coords))

    t0 = time.perf_counter()
    g = grad_of_coords(base_coords)
    g.block_until_ready()
    print(f"  grad compile+run: {time.perf_counter() - t0:.3f}s")
    print(f"  grad shape: {g.shape}")
    # The gradient norm is close to zero at a stationary point and
    # large for a strained pose.
    gnorm = float(jnp.linalg.norm(g))
    print(f"  ||grad||_2: {gnorm:.4f}")

    # ------------------------------------------------------------------ #
    # Pattern 2: dE/d(dofs), where dofs is a Cartesian offset.           #
    #                                                                    #
    # ``dofs`` has the shape of the coordinates and is added to them: a  #
    # displacement per atom, not a set of kinematic degrees of freedom.  #
    # It stands in for the output of a model. ``energy_of_dofs`` is a    #
    # JAX function of it, so the gradient reaches ``dofs`` through       #
    # ``build_coords``.                                                  #
    #                                                                    #
    # The loop below is plain gradient descent on the offset, with the   #
    # energy as the loss.                                                #
    # ------------------------------------------------------------------ #
    _banner(f"Step 3/3: Gradient descent through DOFs ({N_SGD_STEPS} steps)")
    # Initial offset: zero, so the initial energy equals the energy
    # of the unperturbed pose.
    dofs = jnp.zeros_like(base_coords)

    def build_coords(dofs: jnp.ndarray) -> jnp.ndarray:
        """Map the offset to Cartesian coords. A function of other
        variables (quaternion -> xyz, torsion -> xyz, latent -> xyz)
        can take its place, as long as it is a JAX function."""
        return base_coords + dofs

    def energy_of_dofs(dofs: jnp.ndarray) -> jnp.ndarray:
        coords = build_coords(dofs)
        return sfxn(pose_stack, state=state, coords_override=coords).sum()

    # ``value_and_grad`` returns E and dE/d(dofs) from one trace:
    # the loss and the gradient of a training step.
    loss_and_grad = jax.jit(jax.value_and_grad(energy_of_dofs))

    # Start from a non-zero random offset so the descent has
    # something to do; it stands in for a noisy model prediction.
    rng = jax.random.PRNGKey(SEED)
    dofs = dofs + 0.05 * jax.random.normal(rng, dofs.shape)
    e0, _ = loss_and_grad(dofs)
    print(f"  step   0: E = {float(e0):12.4f}")

    t0 = time.perf_counter()
    for step in range(1, N_SGD_STEPS + 1):
        loss, grad = loss_and_grad(dofs)
        # Plain SGD. ``optax.adam`` / ``optax.sgd`` take the same
        # ``grad``.
        dofs = dofs - LEARNING_RATE * grad
        if step % max(1, N_SGD_STEPS // 10) == 0 or step == N_SGD_STEPS:
            print(f"  step {step:3d}: E = {float(loss):12.4f}")
    print(f"  total descent time: {time.perf_counter() - t0:.2f}s")

    e_final = float(energy_of_dofs(dofs))
    print(f"  final  E: {e_final:12.4f}   (delta {e_final - float(e0):+.4f})")

    # ------------------------------------------------------------------ #
    # ``energy_of_dofs`` is a JAX function, so it can be:                #
    #                                                                    #
    #   * the loss of an Optax training loop;                            #
    #   * vmapped over a batch of offsets;                               #
    #   * composed with a neural net that emits ``dofs`` from a          #
    #     sequence or latent, with gradients reaching the net's weights; #
    #   * passed to ``jax.hessian`` for second-order methods.            #
    # ------------------------------------------------------------------ #
    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
