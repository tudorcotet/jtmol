"""Time jtmol against upstream tmol on the full beta2016 score.

tmol 1.0 pins biotite 2.0.0 and jtmol is tested on biotite 1.x, so each
backend runs in its own environment and writes a JSON file. A third call prints the ratios:

    python benchmarks/bench_fast_vs_tmol.py --backend jtmol --out jtmol.json
    python benchmarks/bench_fast_vs_tmol.py --backend tmol  --out tmol.json
    python benchmarks/bench_fast_vs_tmol.py --compare jtmol.json tmol.json

On a GPU host, add ``--device cuda`` to the tmol run. JAX picks its own device.

Three regimes are timed, forward and value+grad (the gradient of the summed
energy with respect to coordinates, which is what a minimizer consumes):

S1  one structure, one conformation          single-pose latency
S2  one topology, K perturbed conformations  ensemble or trajectory
S3  several distinct structures in one batch scoring many designs

jtmol scores through ``jtmol.fast_scorer`` (S1, S2) and ``jtmol.batch_scorer``
(S3), with the coordinates and the results on the device. tmol
scores through ``render_whole_pose_scoring_module``, eagerly and on a CUDA device
also by replaying its captured graph, and the faster of the two is reported.
Timings are warm medians
with setup and compilation excluded. tmol places hydrogens when it loads a structure
and ``pose_stack_from_pdb`` keeps the file's, so the regimes compare equal
workloads, not equal numbers.

S1 and S2 use the bundled 1UBQ. S3 uses the bundled test structures unless
``--pdb-dir`` points at a directory of PDB files.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "jtmol" / "tests" / "data"
BUNDLED = ("1ubq.pdb", "1qys.pdb", "2OOB.pdb", "1CGI.pdb")

PERTURB = 0.1  # Å, standard deviation of the S2 coordinate noise


def _time(fn, reps, warmup=5):
    """Median wall time of ``fn`` in milliseconds after ``warmup`` calls."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000)
    return statistics.median(samples)


def _jtmol_rows(pdbs, k, reps):
    import jax
    import jtmol

    sfxn = jtmol.beta2016_score_function()
    ready = jax.block_until_ready
    rng = np.random.default_rng(0)

    def timed(energy, value_and_grad, n_poses):
        return {
            "n_poses": n_poses,
            "forward_ms": _time(lambda: ready(energy()), reps),
            "value_grad_ms": _time(lambda: ready(value_and_grad()), reps),
        }

    rows = {}
    ps = jtmol.pose_stack_from_pdb(str(DATA / "1ubq.pdb"))
    base = np.asarray(ps.coords)
    for tag, n in (("S1", 1), ("S2", k)):
        noise = 0 if n == 1 else rng.normal(scale=PERTURB, size=(n,) + base.shape[1:])
        coords = (base + noise).astype(base.dtype)
        scorer = jtmol.fast_scorer(ps, coords, sfxn)
        on_device = jax.device_put(coords)
        rows[tag] = timed(lambda: scorer(on_device), lambda: scorer.value_and_grad(on_device), n)

    batch = jtmol.batch_scorer([jtmol.pose_stack_from_pdb(p) for p in pdbs], sfxn)
    rows["S3"] = timed(lambda: batch.run(False), lambda: batch.run(True), len(pdbs))
    return rows, {
        "jtmol": jtmol.__version__,
        "jax": jax.__version__,
        "device": str(jax.devices()[0]),
    }


def _tmol_rows(pdbs, k, reps, device_name):
    import torch
    import tmol

    dev = torch.device(device_name)
    sfxn = tmol.beta2016_score_function(dev)
    rng = np.random.default_rng(0)

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    def timed(stack, coords):
        """Warm medians of the faster of tmol's two modes: eager and, on a
        CUDA device, the replay of its captured graph. Both are kept in
        ``paths``."""
        leaf = coords.detach().clone().requires_grad_(True)
        paths = {}
        for path in ("eager", "cuda_graph") if dev.type == "cuda" else ("eager",):
            scorer = sfxn.render_whole_pose_scoring_module(stack, cuda_graph=path == "cuda_graph")

            def fwd():
                with torch.no_grad():
                    scorer(coords)
                sync()

            def vg():
                torch.autograd.grad(scorer(leaf).sum(), leaf)
                sync()

            paths[path] = {"forward_ms": _time(fwd, reps), "value_grad_ms": _time(vg, reps)}
        return {
            "n_poses": int(coords.shape[0]),
            "forward_ms": min(row["forward_ms"] for row in paths.values()),
            "value_grad_ms": min(row["value_grad_ms"] for row in paths.values()),
            "paths": paths,
        }

    rows = {}
    ubq = str(DATA / "1ubq.pdb")
    for tag, n in (("S1", 1), ("S2", k)):
        stack = tmol.PoseStackBuilder.from_poses(
            [tmol.pose_stack_from_file(ubq, dev) for _ in range(n)], dev
        )
        coords = stack.coords.detach().clone()
        if n > 1:
            noise = rng.normal(scale=PERTURB, size=tuple(coords.shape)).astype(np.float32)
            coords = coords + torch.as_tensor(noise, device=dev)
        rows[tag] = timed(stack, coords)

    stack = tmol.PoseStackBuilder.from_poses([tmol.pose_stack_from_file(p, dev) for p in pdbs], dev)
    rows["S3"] = timed(stack, stack.coords.detach().clone())
    return rows, {"tmol": tmol.__version__, "torch": torch.__version__, "device": str(dev)}


def _compare(jtmol_json, tmol_json):
    j = json.loads(Path(jtmol_json).read_text())
    t = json.loads(Path(tmol_json).read_text())
    print(f"jtmol: {j['env']}\ntmol:  {t['env']}\n")
    print("ms per call (jtmol / tmol); ratio above 1 means jtmol is faster")
    print(f"{'regime':<8}{'poses':>6}{'forward':>22}{'ratio':>8}{'value+grad':>22}{'ratio':>8}")
    for tag in ("S1", "S2", "S3"):
        a, b = j["rows"][tag], t["rows"][tag]
        cells = []
        for key in ("forward_ms", "value_grad_ms"):
            cells.append(f"{a[key]:>10.2f} /{b[key]:>9.2f}{b[key] / a[key]:>7.2f}x")
        print(f"{tag:<8}{a['n_poses']:>6}{cells[0]}{cells[1]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", choices=("jtmol", "tmol"))
    ap.add_argument("--out", help="JSON file to write")
    ap.add_argument("--compare", nargs=2, metavar=("JTMOL_JSON", "TMOL_JSON"))
    ap.add_argument("--device", default="cpu", help="torch device for tmol; JAX picks its own")
    ap.add_argument("--pdb-dir", help="directory of distinct PDBs for S3")
    ap.add_argument("--n-s3", type=int, default=64, help="cap on S3 structures")
    ap.add_argument("--k", type=int, default=128, help="conformations in S2")
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()

    if args.compare:
        _compare(*args.compare)
        return
    if not (args.backend and args.out):
        ap.error("pass --backend and --out, or --compare")

    if args.pdb_dir:
        pdbs = sorted(str(p) for p in Path(args.pdb_dir).glob("*.pdb"))[: args.n_s3]
    else:
        pdbs = [str(DATA / name) for name in BUNDLED]
    if args.backend == "jtmol":
        rows, env = _jtmol_rows(pdbs, args.k, args.reps)
    else:
        rows, env = _tmol_rows(pdbs, args.k, args.reps, args.device)
    Path(args.out).write_text(
        json.dumps(
            {
                "env": env,
                "k": args.k,
                "reps": args.reps,
                "s3": [Path(p).name for p in pdbs],
                "rows": rows,
            },
            indent=2,
        )
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
