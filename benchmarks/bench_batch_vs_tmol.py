"""Time jtmol against upstream tmol on batches of different structures.

A design loop scores many candidates at once. Each backend runs in its own
environment and writes a JSON file, and a third call prints the comparison:

    python benchmarks/bench_batch_vs_tmol.py --make-inputs DIR --scaffold-dir TMOL/tmol/tests/data/pdb
    python benchmarks/bench_batch_vs_tmol.py --backend jtmol --pdb-dir DIR --out jtmol.json
    python benchmarks/bench_batch_vs_tmol.py --backend tmol --device cuda --pdb-dir DIR --out tmol.json
    python benchmarks/bench_batch_vs_tmol.py --compare jtmol.json tmol.json

``--make-inputs`` runs in the tmol environment. It threads new sequences onto
the single-chain proteins of upstream's test data: every variant redesigns a
random fifth of the positions that are not Gly, Pro or Cys to residues drawn
from ``ADEFHIKLMNQRSTVWY`` with ``tmol.mutate_to_sequence``, which repacks the
new side chains, and is written as a PDB with its hydrogens. Nothing is
minimised, so the energies are high; the atom counts and pair counts are those
of folded proteins. Both backends load the same files.

Two size mixes are timed at each batch size N:

cell   variants of two proteins of 92 and 97 residues, which share one size
       cell of ``jtmol.fast_scorer``
broad  variants of eleven proteins of 54 to 370 residues, taken in turn

jtmol scores through ``jtmol.batch_scorer``. tmol
scores one padded ``PoseStack`` through ``render_whole_pose_scoring_module``,
eagerly and with its CUDA graph replay; the comparison takes the faster of the
two for each number.

Per batch the script reports the setup time from loaded poses to a scorer
that can be called, the time of the first energy and the first gradient call
(for jtmol this is the compilation), warm medians of both calls with the
results left on the device and with the results copied to the host, and the
device memory. JAX reports the peak since the process started, so batches are
timed in order of size and a jtmol peak is the largest so far.
``batch_scorer`` reads the pair lists it built in setup; tmol finds
neighbouring residues on every call.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

CELL = ("bysize_100_res_5umr", "1qys")
BROAD = (
    "3plc",
    "bysize_055_res_2jwu",
    "bysize_075_res_2mtq",
    "1ubq",
    "1qys",
    "bysize_100_res_5umr",
    "bysize_150_res_5yzf",
    "bysize_200_res_5mm8",
    "bysize_250_res_5n5g",
    "bysize_300_res_6f8b",
    "bysize_400_res_6azu",
)
SETS = {"cell": CELL, "broad": BROAD}
MAX_N = 512
DESIGN_LETTERS = "ADEFHIKLMNQRSTVWY"


def _names(mix, n):
    """The first ``n`` file names of a mix: variant 0 of every scaffold, then variant 1."""
    scaffolds = SETS[mix]
    return [f"{s}_{v:03d}.pdb" for v in range(-(-n // len(scaffolds))) for s in scaffolds][:n]


def _make_inputs(out_dir, scaffold_dir):
    import torch
    import tmol

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu")
    wanted = sorted({name for mix in SETS for name in _names(mix, MAX_N)})
    scaffolds = sorted(set(CELL + BROAD))
    for name in wanted:
        target = out_dir / name
        if target.exists():
            continue
        scaffold, variant = name[:-4].rsplit("_", 1)
        pose = tmol.pose_stack_from_file(str(Path(scaffold_dir) / f"{scaffold}.pdb"), dev)
        rng = np.random.default_rng([scaffolds.index(scaffold), int(variant)])
        seq = list(tmol.get_sequence(pose))
        free = [i for i, letter in enumerate(seq) if letter not in "GPC"]
        for i in rng.choice(free, size=len(free) // 5, replace=False):
            seq[i] = DESIGN_LETTERS[rng.integers(len(DESIGN_LETTERS))]
        pose = tmol.mutate_to_sequence(pose, 0, "".join(seq), seed=int(variant))
        tmol.file_from_pose_stack(pose, str(target))
        print(name, flush=True)


def _time(fn, reps, warmup=3):
    """Median wall time of ``fn`` in milliseconds after ``warmup`` calls."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000)
    return statistics.median(samples)


def _once(fn):
    """Wall time of one call of ``fn`` in seconds."""
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def _jtmol_rows(pdb_dir, mixes, ns, reps, max_atoms, emit):
    import jax
    import jtmol

    sfxn = jtmol.beta2016_score_function()
    device = jax.devices()[0]
    ready = jax.block_until_ready
    loaded = {}

    def memory():
        stats = device.memory_stats() or {}
        return {k: stats.get(k) for k in ("bytes_in_use", "peak_bytes_in_use")}

    for n in ns:
        for mix in mixes:
            names = _names(mix, n)
            for name in names:
                if name not in loaded:
                    loaded[name] = jtmol.pose_stack_from_pdb(str(Path(pdb_dir) / name))
            poses = [loaded[name] for name in names]
            row = {"mix": mix, "n": n, "atoms": int(sum(p.coords.shape[1] for p in poses))}

            t0 = time.perf_counter()
            scorer = jtmol.batch_scorer(
                poses, sfxn, **({"max_atoms": max_atoms} if max_atoms else {})
            )
            row["setup_s"] = time.perf_counter() - t0
            row["calls"] = [[cell, size, len(members)] for cell, size, members in scorer.calls]
            row["first_energy_s"] = _once(lambda: ready(scorer.run(False)))
            row["first_grad_s"] = _once(lambda: ready(scorer.run(True)))
            row["energy_ms"] = _time(lambda: ready(scorer.run(False)), reps)
            row["grad_ms"] = _time(lambda: ready(scorer.run(True)), reps)
            row["energy_host_ms"] = _time(scorer, reps)
            row["grad_host_ms"] = _time(scorer.value_and_grad, reps)
            row["memory"] = memory()
            row["energies"] = [float(e) for e in scorer()]
            emit(dict(row, path="batch_scorer"))
            del scorer

    return {"jtmol": jtmol.__version__, "jax": jax.__version__, "device": str(device)}


def _tmol_rows(pdb_dir, mixes, ns, reps, device_name, emit):
    import torch
    import tmol

    dev = torch.device(device_name)
    cuda = dev.type == "cuda"
    sfxn = tmol.beta2016_score_function(dev)
    loaded = {}

    def sync():
        if cuda:
            torch.cuda.synchronize(dev)

    for n in ns:
        for mix in mixes:
            names = _names(mix, n)
            for name in names:
                if name not in loaded:
                    loaded[name] = tmol.pose_stack_from_file(str(Path(pdb_dir) / name), dev)
            poses = [loaded[name] for name in names]
            for path in ("eager", "cuda_graph") if cuda else ("eager",):
                row = {"mix": mix, "n": n, "path": path}
                if cuda:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(dev)
                try:
                    sync()
                    t0 = time.perf_counter()
                    stack = tmol.PoseStackBuilder.from_poses(poses, dev)
                    scorer = sfxn.render_whole_pose_scoring_module(
                        stack, cuda_graph=path == "cuda_graph"
                    )
                    sync()
                    row["setup_s"] = time.perf_counter() - t0
                    row["atoms"] = int(sum(p.coords.shape[1] for p in poses))
                    row["padded_atoms"] = int(stack.coords.shape[0] * stack.coords.shape[1])
                    coords = stack.coords.detach().clone()
                    leaf = coords.clone().requires_grad_(True)

                    def fwd(host=False):
                        with torch.no_grad():
                            out = scorer(coords)
                        out = out.cpu() if host else out
                        sync()
                        return out

                    def vg(host=False):
                        score = scorer(leaf)
                        (grad,) = torch.autograd.grad(score.sum(), leaf)
                        if host:
                            score.detach().cpu(), grad.cpu()
                        sync()

                    row["first_energy_s"] = _once(fwd)
                    row["first_grad_s"] = _once(vg)
                    row["energy_ms"] = _time(fwd, reps)
                    row["grad_ms"] = _time(vg, reps)
                    row["energy_host_ms"] = _time(lambda: fwd(True), reps)
                    row["grad_host_ms"] = _time(lambda: vg(True), reps)
                    row["energies"] = [float(e) for e in fwd(True)]
                    if cuda:
                        row["memory"] = {
                            "bytes_in_use": torch.cuda.memory_allocated(dev),
                            "peak_bytes_in_use": torch.cuda.max_memory_allocated(dev),
                            "bytes_reserved": torch.cuda.memory_reserved(dev),
                        }
                except Exception as err:  # an out-of-memory batch still leaves the smaller ones
                    row["error"] = f"{type(err).__name__}: {str(err)[:300]}"
                emit(row)
                scorer = stack = coords = leaf = None
    return {"tmol": tmol.__version__, "torch": torch.__version__, "device": str(dev)}


def _compare(jtmol_json, tmol_json):
    j = json.loads(Path(jtmol_json).read_text())
    t = json.loads(Path(tmol_json).read_text())
    print(f"jtmol: {j['env']}\ntmol:  {t['env']}\n")
    jrows = {(r["mix"], r["n"], r["path"]): r for r in j["rows"]}
    trows = {}
    for r in t["rows"]:
        if "error" not in r:
            trows.setdefault((r["mix"], r["n"]), {})[r["path"]] = r

    def best(paths, key):
        """Smallest ``key`` over tmol's paths and the path it came from."""
        path = min(paths, key=lambda p: paths[p][key])
        return paths[path][key], path[0]

    gb = lambda r: (r.get("memory", {}).get("peak_bytes_in_use") or 0) / 2**30
    print("ms per batch, results left on the device; e = eager, c = CUDA graph replay.")
    print("A ratio above 1 means jtmol is faster. /s is structures per second.")
    head = (
        f"{'mix':<6}{'N':>5}{'path':>14}{'energy':>9}{'tmol':>10}{'ratio':>7}{'/s':>9}"
        f"{'gradient':>10}{'tmol':>10}{'ratio':>7}{'/s':>9}"
    )
    print(head)
    for (mix, n, path), a in sorted(jrows.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
        if (mix, n) not in trows:
            continue
        te, pe = best(trows[mix, n], "energy_ms")
        tg, pg = best(trows[mix, n], "grad_ms")
        print(
            f"{mix:<6}{n:>5}{path:>14}{a['energy_ms']:>9.2f}{te:>9.2f}{pe}{te / a['energy_ms']:>6.2f}x"
            f"{1000 * n / a['energy_ms']:>9.0f}{a['grad_ms']:>10.2f}{tg:>9.2f}{pg}"
            f"{tg / a['grad_ms']:>6.2f}x{1000 * n / a['grad_ms']:>9.0f}"
        )

    print("\nresults copied to the host, ms per batch (jtmol batch_scorer / tmol)")
    for (mix, n, path), a in sorted(jrows.items()):
        if path == "batch_scorer" and (mix, n) in trows:
            te, _ = best(trows[mix, n], "energy_host_ms")
            tg, _ = best(trows[mix, n], "grad_host_ms")
            print(
                f"{mix:<6}{n:>5}  energy {a['energy_host_ms']:>8.2f} /{te:>8.2f}"
                f"   gradient {a['grad_host_ms']:>8.2f} /{tg:>8.2f}"
            )

    print("\nsetup and first calls in seconds, peak device memory in GiB")
    print(
        f"{'mix':<6}{'N':>5}{'path':>14}{'setup':>9}{'1st energy':>12}{'1st grad':>10}{'peak GiB':>10}"
    )
    rows = list(jrows.values()) + [r for paths in trows.values() for r in paths.values()]
    for r in sorted(rows, key=lambda r: (r["mix"], r["n"], r["path"])):
        print(
            f"{r['mix']:<6}{r['n']:>5}{r['path']:>14}{r['setup_s']:>9.3f}{r['first_energy_s']:>12.2f}"
            f"{r['first_grad_s']:>10.2f}{gb(r):>10.2f}"
        )
    for r in t["rows"]:
        if "error" in r:
            print(f"tmol {r['mix']} N={r['n']} {r['path']}: {r['error']}")

    print("\nenergies of the same files, jtmol batch_scorer against tmol eager")
    for (mix, n, path), a in sorted(jrows.items()):
        if path == "batch_scorer" and "energies" in a and "eager" in trows.get((mix, n), {}):
            diff = np.abs(np.array(a["energies"]) - np.array(trows[mix, n]["eager"]["energies"]))
            print(
                f"{mix:<6}{n:>5}  median |difference| {np.median(diff):.4f}  largest {diff.max():.4f}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", choices=("jtmol", "tmol"))
    ap.add_argument("--out", help="JSON file to write")
    ap.add_argument("--compare", nargs=2, metavar=("JTMOL_JSON", "TMOL_JSON"))
    ap.add_argument("--make-inputs", metavar="DIR", help="write the input PDBs (tmol environment)")
    ap.add_argument("--scaffold-dir", help="tmol/tests/data/pdb of an upstream checkout")
    ap.add_argument("--pdb-dir", help="directory written by --make-inputs")
    ap.add_argument("--device", default="cpu", help="torch device for tmol; JAX picks its own")
    ap.add_argument("--mixes", default="cell,broad")
    ap.add_argument("--ns", default="16,64,256,512", help="batch sizes, in the order timed")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument(
        "--max-atoms", type=int, default=0, help="batch_scorer's max_atoms; 0 keeps its default"
    )
    args = ap.parse_args()

    if args.compare:
        _compare(*args.compare)
        return
    if args.make_inputs:
        if not args.scaffold_dir:
            ap.error("--make-inputs needs --scaffold-dir")
        _make_inputs(args.make_inputs, args.scaffold_dir)
        return
    if not (args.backend and args.out and args.pdb_dir):
        ap.error("pass --backend, --pdb-dir and --out, or --compare, or --make-inputs")

    mixes = args.mixes.split(",")
    ns = [int(n) for n in args.ns.split(",")]
    result = {"reps": args.reps, "rows": []}

    def emit(row):
        # Written after every row, so a run that is cut short keeps its results.
        result["rows"].append(row)
        Path(args.out).write_text(json.dumps(result, indent=1))
        print(json.dumps({k: v for k, v in row.items() if k != "energies"}), flush=True)

    if args.backend == "jtmol":
        result["env"] = _jtmol_rows(args.pdb_dir, mixes, ns, args.reps, args.max_atoms, emit)
    else:
        result["env"] = _tmol_rows(args.pdb_dir, mixes, ns, args.reps, args.device, emit)
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
