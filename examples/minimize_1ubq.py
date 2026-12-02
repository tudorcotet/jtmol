"""Worked example: load 1ubq, score it, minimize, save.

The script walks through five steps:

    1. Load a PDB into a :class:`PoseStack` pytree.
    2. Build the ``beta_nov2016_cart`` score function.
    3. Look at the per-term energy breakdown.
    4. Run a short Cartesian minimization.
    5. Write the minimized pose back out as a PDB.

Run it:

    python examples/minimize_1ubq.py

You can point it at a different PDB by setting the ``JTMOL_PDB``
environment variable.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path


# ---------------------------------------------------------------------- #
# Input PDB. The default is the bundled 1ubq test fixture, a 76-residue  #
# ubiquitin crystal structure, so the script runs with no arguments.     #
# ---------------------------------------------------------------------- #
DEFAULT_PDB = Path(__file__).resolve().parent.parent / "jtmol" / "tests" / "data" / "1ubq.pdb"

INPUT_PDB = Path(os.environ.get("JTMOL_PDB", str(DEFAULT_PDB)))
OUTPUT_PDB = Path(os.environ.get("JTMOL_OUT", "1ubq_min.pdb"))
N_MIN_STEPS = int(os.environ.get("JTMOL_STEPS", "100"))


def _banner(title: str) -> None:
    """Print a visual section header so the log is skimmable."""
    line = "-" * 60
    print(f"\n{line}\n{title}\n{line}")


def main() -> int:
    _banner("jtmol: load, score, minimize, save")
    print(f"Input PDB: {INPUT_PDB}")
    print(f"Output PDB: {OUTPUT_PDB}")
    print(f"Minimization steps: {N_MIN_STEPS}")

    if not INPUT_PDB.exists():
        print(f"ERROR: Input PDB not found at {INPUT_PDB}", file=sys.stderr)
        return 2

    # ------------------------------------------------------------------ #
    # 1. Import the library.                                             #
    #                                                                    #
    # ``jtmol`` loads its symbols on first access, so an import error in #
    # a submodule is raised here, at the ``from jtmol import`` line.     #
    # ------------------------------------------------------------------ #
    from jtmol import (
        pose_stack_from_pdb,
        beta2016_score_function,
        run_cart_min,
        write_pose_stack_pdb,
    )

    # ------------------------------------------------------------------ #
    # 2. Parse the PDB into a PoseStack.                                 #
    #                                                                    #
    # ``pose_stack_from_pdb`` returns a PoseStack of size n_poses=1. The #
    # score function and the minimizer work along that pose axis; see    #
    # examples/vmap_batch_scoring.py for scoring a batch of coordinates. #
    # ------------------------------------------------------------------ #
    _banner("Step 1/4: Load PDB into PoseStack")
    t0 = time.perf_counter()
    pose_stack = pose_stack_from_pdb(str(INPUT_PDB))
    print(f"  loaded in {time.perf_counter() - t0:.2f}s")
    print(f"  n_poses:  {pose_stack.n_poses}")
    print(f"  coords:   shape={pose_stack.coords.shape} dtype={pose_stack.coords.dtype}")

    # ------------------------------------------------------------------ #
    # 3. Build the score function.                                       #
    #                                                                    #
    # ``beta2016_score_function`` is the beta_nov2016_cart preset. It    #
    # instantiates the energy terms and sets the channel weights. A term #
    # is imported on its first weight assignment, so an error in a term  #
    # module is raised here.                                             #
    # ------------------------------------------------------------------ #
    _banner("Step 2/4: Build beta_nov2016_cart score function")
    sfxn = beta2016_score_function()
    active = [st.name for st, w in sfxn.weights.items() if w != 0.0]
    print(f"  {len(active)} active channels")

    # ------------------------------------------------------------------ #
    # 3b. Print the per-term energy breakdown.                           #
    #                                                                    #
    # ``score_by_term`` returns ``dict[ScoreType, float32[n_poses]]`` of #
    # *weighted* per-channel energies. The total is just the sum.        #
    # ------------------------------------------------------------------ #
    _banner("Step 3/4: Compute energy breakdown")
    per_term = sfxn.score_by_term(pose_stack)
    total = sfxn(pose_stack)
    print(f"  total energy per pose: {list(total)}")
    print("  per-term breakdown:")
    # Sort by absolute magnitude for readability.
    rows = [(st.name, float(v.sum())) for st, v in per_term.items()]
    rows.sort(key=lambda r: -abs(r[1]))
    for name, value in rows:
        print(f"    {name:<20s} {value:12.4f}")

    # ------------------------------------------------------------------ #
    # 4. Run Cartesian minimization.                                     #
    #                                                                    #
    # ``run_cart_min`` minimizes with L-BFGS (see jtmol.optimization).   #
    # It returns a new PoseStack with updated ``coords``; the rest of    #
    # the pytree (block types, connectivity, etc.) is unchanged.         #
    # ------------------------------------------------------------------ #
    _banner(f"Step 4/4: Run {N_MIN_STEPS} steps of cart min")
    t0 = time.perf_counter()
    minimized = run_cart_min(pose_stack, sfxn, optimizer_kwargs={"max_iter": N_MIN_STEPS})
    print(f"  minimized in {time.perf_counter() - t0:.2f}s")

    e_final = sfxn(minimized)
    print(f"  final energy per pose: {list(e_final)}")
    delta = float((e_final - total).sum())
    print(f"  delta from start:      {delta:+.4f}")

    # ------------------------------------------------------------------ #
    # 5. Save the minimized pose.                                        #
    # ------------------------------------------------------------------ #
    _banner("Save output PDB")
    write_pose_stack_pdb(minimized, str(OUTPUT_PDB))
    print(f"  wrote {OUTPUT_PDB}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
