"""Benchmark: Python loop vs ``jax.vmap`` vs ``jit(vmap(...))`` for batch scoring.

``jax.vmap`` turns the per-pose energy function into a batched one: one
Python call, one XLA compile and one compiled program for all N
conformations of a structure. Upstream tmol batches structures through
its ``PoseStack``; this script measures what ``jax.vmap`` and ``jax.jit``
give over calling the same jtmol function once per conformation.

Steps:

    1. Load 1ubq as a single-pose ``PoseStack`` (topology is shared).
    2. Generate ``N_BATCH`` perturbed coordinate tensors by adding
       Gaussian noise to the starting coords.
    3. Score the batch three ways and time each:
         a. Python loop over poses.
         b. ``jax.vmap`` over the batch axis (eager).
         c. ``jax.jit(jax.vmap(score_fn))``.
    4. Report speedup ratios.
    5. Time the same three forms of ``jax.grad``: loss and gradient on
       a whole minibatch of structures, the shape of a training step.

Each loop iteration pays a fixed dispatch overhead, and on a GPU a launch
per kernel, while the vmapped and jitted graph runs as a single dispatch.
The script prints the ratios it measures.

Run it:

    python examples/vmap_batch_scoring.py

Environment overrides:

    JTMOL_PDB     Path to an alternative PDB.
    JTMOL_BATCH   Batch size (default: 8). The eager vmap holds every pair grid of
                  the batch at once, so its memory grows with the batch.
    JTMOL_NOISE   Std of Gaussian coord noise in Angstroms (default: 0.1).
    JTMOL_SEED    PRNG seed (default: 0).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path


# ---------------------------------------------------------------------- #
# Make ``jtmol`` importable when this script is run directly as          #
# ``python examples/vmap_batch_scoring.py`` without the package being    #
# installed: the repo root (the parent of ``examples/``) goes first on   #
# ``sys.path``.                                                          #
# ---------------------------------------------------------------------- #
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ---------------------------------------------------------------------- #
# Bundled 1ubq fixture so the benchmark runs with no arguments.          #
# ---------------------------------------------------------------------- #
DEFAULT_PDB = Path(__file__).resolve().parent.parent / "jtmol" / "tests" / "data" / "1ubq.pdb"

INPUT_PDB = Path(os.environ.get("JTMOL_PDB", str(DEFAULT_PDB)))
N_BATCH = int(os.environ.get("JTMOL_BATCH", "8"))
NOISE_STD = float(os.environ.get("JTMOL_NOISE", "0.1"))
SEED = int(os.environ.get("JTMOL_SEED", "0"))


def _banner(title: str) -> None:
    line = "-" * 64
    print(f"\n{line}\n{title}\n{line}")


def _time_call(fn, *args, repeats: int = 1) -> float:
    """Run ``fn(*args)`` ``repeats`` times, blocking on the device result.

    ``jax.block_until_ready`` is critical: JAX dispatches are asynchronous,
    so without it the ``perf_counter`` delta just measures how long it took
    to queue the work, not to actually run it.
    """
    # The call sites warm up before calling this.
    t0 = time.perf_counter()
    for _ in range(repeats):
        out = fn(*args)
        # For grad calls ``out`` may be a pytree of arrays; every leaf is
        # waited on.
        _block_until_ready(out)
    return (time.perf_counter() - t0) / repeats


def _block_until_ready(pytree) -> None:
    """``block_until_ready`` for arrays, tuples, and dicts.

    Calls the method on every array leaf of the pytree, so the timer covers
    the computation when the function returns gradients, ``(loss, grad)``
    pairs, etc.
    """
    import jax
    import jax.numpy as jnp

    for leaf in jax.tree_util.tree_leaves(pytree):
        # Only jax arrays have ``block_until_ready``; scalars don't.
        if isinstance(leaf, jnp.ndarray):
            leaf.block_until_ready()


def main() -> int:
    _banner("jtmol: vmap batch-scoring benchmark")
    print(f"Input PDB:     {INPUT_PDB}")
    print(f"Batch size:    {N_BATCH}")
    print(f"Noise std (Å): {NOISE_STD}")
    print(f"Seed:          {SEED}")

    if not INPUT_PDB.exists():
        print(f"ERROR: Input PDB not found at {INPUT_PDB}", file=sys.stderr)
        return 2

    # ------------------------------------------------------------------ #
    # Imports.                                                           #
    # ------------------------------------------------------------------ #
    import jax
    import jax.numpy as jnp

    from jtmol import pose_stack_from_pdb, beta2016_score_function

    backend = jax.default_backend()
    print(f"JAX backend:   {backend}  (devices: {jax.devices()})")

    # ------------------------------------------------------------------ #
    # Load the pose and build the score function.                        #
    #                                                                    #
    # ``setup_for_pose_stack`` precomputes per-term state (bonded graph, #
    # neighbour lists, parameter tables expanded to pose layout, ...).   #
    # It runs once here and ``state`` goes into every scoring call, so   #
    # that no timed path repeats the setup.                              #
    # ------------------------------------------------------------------ #
    _banner("Setup: load pose, build score function, precompute state")
    pose_stack = pose_stack_from_pdb(str(INPUT_PDB))
    sfxn = beta2016_score_function()
    state = sfxn.setup_for_pose_stack(pose_stack)
    base_coords = pose_stack.coords  # [n_poses=1, max_n_atoms, 3]
    print(f"  base coords shape: {base_coords.shape}")

    # ------------------------------------------------------------------ #
    # Build the batch of perturbed coordinate tensors.                   #
    #                                                                    #
    # Shape: [N_BATCH, 1, max_n_atoms, 3]. vmap maps over the leading    #
    # axis; the inner ``[1, max_n_atoms, 3]`` matches the shape          #
    # that ``sfxn`` expects for a single pose stack of ``n_poses == 1``. #
    # ------------------------------------------------------------------ #
    _banner("Build perturbed coordinate batch")
    key = jax.random.PRNGKey(SEED)
    noise = jax.random.normal(key, (N_BATCH,) + base_coords.shape) * NOISE_STD
    # First element has zero noise so batch[0] matches the starting pose.
    noise = noise.at[0].set(0.0)
    coords_batch = base_coords[None, ...] + noise
    # Materialise so batch build time is not folded into any timer below.
    coords_batch.block_until_ready()
    print(f"  coords_batch shape: {coords_batch.shape}")

    # ------------------------------------------------------------------ #
    # Single-pose scoring closure.                                       #
    #                                                                    #
    # The function that is vmapped and looped. Pose topology and the     #
    # precomputed ``state`` are captured in the closure; only ``coords`` #
    # changes across the batch (via ``coords_override``).                #
    # ------------------------------------------------------------------ #
    def energy_of_coords(coords: jnp.ndarray) -> jnp.ndarray:
        """Scalar-ish energy for a single coords tensor ``[1, n_atoms, 3]``.

        Returns ``float32[n_poses]`` (i.e. shape ``[1]``), as
        ``ScoreFunction.__call__`` does. After a vmap over the leading
        batch axis the output shape is ``[N_BATCH, 1]``.
        """
        return sfxn(pose_stack, state=state, coords_override=coords)

    # ================================================================== #
    # Benchmark 1: Python loop over poses.                               #
    # ================================================================== #
    _banner("Bench A: naive Python loop over poses")

    def loop_score(batch: jnp.ndarray) -> jnp.ndarray:
        """Score each pose in a Python for-loop. One dispatch per pose.

        The same score function, called N times. Every iteration pays
        (a) Python overhead, (b) JAX tracing/dispatch overhead, (c)
        kernel launch overhead on GPU.
        """
        out = []
        for i in range(batch.shape[0]):
            out.append(energy_of_coords(batch[i]))
        return jnp.stack(out, axis=0)

    # Warmup: the first call traces / compiles the per-iteration graph,
    # a one-time cost kept out of the timer.
    warmup_out = loop_score(coords_batch[:2])
    _block_until_ready(warmup_out)

    loop_time = _time_call(loop_score, coords_batch)
    loop_energies = loop_score(coords_batch)
    _block_until_ready(loop_energies)
    print(f"  loop time:     {loop_time * 1000:8.2f} ms  (N={N_BATCH})")
    print(f"  per-pose:      {loop_time / N_BATCH * 1000:8.2f} ms")

    # ================================================================== #
    # Benchmark 2: jax.vmap (eager).                                      #
    # ================================================================== #
    _banner("Bench B: jax.vmap (eager, no jit)")
    vmap_score = jax.vmap(energy_of_coords)

    # Warmup.
    warmup_out = vmap_score(coords_batch[:2])
    _block_until_ready(warmup_out)

    vmap_time = _time_call(vmap_score, coords_batch)
    vmap_energies = vmap_score(coords_batch)
    _block_until_ready(vmap_energies)
    print(f"  vmap time:     {vmap_time * 1000:8.2f} ms  (N={N_BATCH})")
    print(f"  per-pose:      {vmap_time / N_BATCH * 1000:8.2f} ms")

    # ================================================================== #
    # Benchmark 3: jax.jit(jax.vmap(...)).                               #
    # ================================================================== #
    _banner("Bench C: jit(vmap(...))")
    jit_vmap_score = jax.jit(jax.vmap(energy_of_coords))

    # First call = trace + XLA compile. Exclude from the main timer.
    t0 = time.perf_counter()
    jit_warm = jit_vmap_score(coords_batch)
    _block_until_ready(jit_warm)
    compile_time = time.perf_counter() - t0
    print(f"  compile+first: {compile_time * 1000:8.2f} ms (one-time)")

    # Now time the cached, compiled call. Repeat a few times to average
    # out scheduler noise on short runs.
    jit_time = _time_call(jit_vmap_score, coords_batch, repeats=5)
    jit_energies = jit_vmap_score(coords_batch)
    _block_until_ready(jit_energies)
    print(f"  jit(vmap):     {jit_time * 1000:8.2f} ms  (N={N_BATCH}, avg of 5)")
    print(f"  per-pose:      {jit_time / N_BATCH * 1000:8.2f} ms")

    # ------------------------------------------------------------------ #
    # Correctness check - all three paths should agree.                  #
    # ------------------------------------------------------------------ #
    # ``loop_energies`` is [N, 1]; vmap outputs match shape. Compare.
    max_diff_vmap = float(jnp.max(jnp.abs(vmap_energies - loop_energies)))
    max_diff_jit = float(jnp.max(jnp.abs(jit_energies - loop_energies)))
    print(f"\n  max |vmap - loop|:      {max_diff_vmap:.3e}")
    print(f"  max |jit(vmap) - loop|: {max_diff_jit:.3e}")

    # ================================================================== #
    # Speedup table.                                                      #
    # ================================================================== #
    _banner("Speedup summary")
    print(f"  backend:              {backend}")
    print(f"  batch size:           {N_BATCH}")
    print()
    print(f"  {'method':<24s} {'time (ms)':>12s} {'speedup':>10s}")
    print(f"  {'-' * 24} {'-' * 12} {'-' * 10}")
    print(f"  {'Python loop':<24s} {loop_time * 1000:>12.2f} {1.0:>10.2f}x")
    print(f"  {'jax.vmap (eager)':<24s} {vmap_time * 1000:>12.2f} {loop_time / vmap_time:>10.2f}x")
    print(f"  {'jit(vmap)':<24s} {jit_time * 1000:>12.2f} {loop_time / jit_time:>10.2f}x")
    print()
    print(f"  Backend: {backend}. The loop launches one evaluation per pose;")
    print("  jit(vmap) evaluates the whole batch in one call.")

    # ================================================================== #
    # Benchmark 4: jax.grad under vmap - the ML training loop shape.     #
    # ================================================================== #
    _banner("Bench D: jax.grad under vmap  (ML training loop shape)")

    def scalar_energy(coords: jnp.ndarray) -> jnp.ndarray:
        """``jax.grad`` needs a scalar; sum over the (singleton) n_poses axis."""
        return sfxn(pose_stack, state=state, coords_override=coords).sum()

    # Per-pose gradient: dE/d(coords) for one pose. Shape [1, n_atoms, 3].
    grad_fn = jax.grad(scalar_energy)

    # ---- naive loop of grads ----
    def loop_grad(batch: jnp.ndarray) -> jnp.ndarray:
        """One gradient per pose, in a Python loop."""
        out = []
        for i in range(batch.shape[0]):
            out.append(grad_fn(batch[i]))
        return jnp.stack(out, axis=0)

    # Warmup.
    _block_until_ready(loop_grad(coords_batch[:2]))

    loop_grad_time = _time_call(loop_grad, coords_batch)

    # ---- vmap(grad) - one trace, batched differentiation ----
    # jax.vmap(jax.grad(...)) gives per-sample gradients. Each batch
    # element's gradient is independent of the others.
    vmap_grad_fn = jax.vmap(grad_fn)
    _block_until_ready(vmap_grad_fn(coords_batch[:2]))  # warmup
    vmap_grad_time = _time_call(vmap_grad_fn, coords_batch)

    # ---- jit(vmap(grad)) ----
    jit_vmap_grad_fn = jax.jit(jax.vmap(grad_fn))
    t0 = time.perf_counter()
    jit_grad_warm = jit_vmap_grad_fn(coords_batch)
    _block_until_ready(jit_grad_warm)
    grad_compile_time = time.perf_counter() - t0
    jit_vmap_grad_time = _time_call(jit_vmap_grad_fn, coords_batch, repeats=5)

    print(f"  loop grad:            {loop_grad_time * 1000:8.2f} ms")
    print(
        f"  vmap(grad) eager:     {vmap_grad_time * 1000:8.2f} ms  "
        f"({loop_grad_time / vmap_grad_time:.2f}x)"
    )
    print(
        f"  jit(vmap(grad)):      {jit_vmap_grad_time * 1000:8.2f} ms  "
        f"({loop_grad_time / jit_vmap_grad_time:.2f}x)  "
        f"[compile: {grad_compile_time * 1000:.1f} ms]"
    )
    print()
    print("  This is the shape of the inner step of an ML training loop:")
    print("    for each minibatch of N structures, compute loss + gradient")
    print("    for every structure in one fused kernel. No Python loop,")
    print("    no per-sample dispatch overhead.")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
