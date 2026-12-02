"""Compare jtmol with upstream tmol term by term on identical coordinates.

tmol pins a biotite that jtmol is not tested on, so each backend runs in its
own environment and they exchange files:

    python scripts/parity_vs_tmol.py --backend tmol  --out DIR [--grad] [PDB ...]
    python scripts/parity_vs_tmol.py --backend jtmol --out DIR [--grad] [TAG ...]

The tmol backend loads each PDB, scores it in float64 and writes, per
structure, ``<tag>.tmol.pdb`` (the atoms it scored) and ``<tag>.tmol.npz``
(the coordinates at full precision, the unweighted energy of every term and,
with ``--grad``, the gradient of every term). The jtmol backend loads that
PDB, replaces its coordinates with the full-precision ones, scores in float64
and prints the gap per term. With ``--grad`` it also prints the largest
elementwise gap between ``jax.grad`` and ``torch.autograd.grad`` per term.

A term passes when the energies agree within 1e-3 absolute or 1e-5 relative.
The jtmol backend exits non-zero if a term that both backends score fails.

Without PDB arguments the tmol backend scores 1ubq, 1qys, 1CGI, 3plc and
1R21; the last two are read from the tmol checkout at ``./tmol``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DEFAULT_PDBS = (
    REPO / "jtmol/tests/data/1ubq.pdb",
    REPO / "jtmol/tests/data/1qys.pdb",
    REPO / "jtmol/tests/data/1CGI.pdb",
    REPO / "tmol/tmol/tests/data/pdb/3plc.pdb",
    REPO / "tmol/tmol/tests/data/pdb/1R21.pdb",
)
ATOL, RTOL = 1e-3, 1e-5


def _tmol(out: Path, pdbs: list[Path], grad: bool) -> None:
    import torch
    import tmol

    device = torch.device("cpu")
    sfxn = tmol.beta2016_score_function(device)
    names = [st.name for st in sfxn.all_score_types()]
    for pdb in pdbs:
        tag = pdb.stem
        pose = tmol.pose_stack_from_file(str(pdb), device)
        scorer = sfxn.render_whole_pose_scoring_module(pose)
        coords = pose.coords.detach().double().requires_grad_(grad)
        energies = scorer(coords, sum_terms=False, apply_weights=False)[:, 0]
        arrays = {
            "coords": coords.detach().numpy(),
            "terms": np.array(names),
            "energies": energies.detach().numpy(),
        }
        if grad:
            for name, energy in zip(names, energies):
                (g,) = torch.autograd.grad(energy, coords, retain_graph=True)
                arrays[f"grad_{name}"] = g.numpy()
        tmol.file_from_pose_stack(pose, str(out / f"{tag}.tmol.pdb"))
        np.savez(out / f"{tag}.tmol.npz", **arrays)
        print(f"{tag}: {coords.shape[1]} atoms, {len(names)} terms")


def _jtmol(out: Path, tags: list[str], grad: bool) -> bool:
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import jtmol

    sfxn = jtmol.beta2016_score_function()
    for st in sfxn.active_score_types():
        sfxn.set_weight(st, 1.0)

    ok = True
    for tag in tags:
        ref = np.load(out / f"{tag}.tmol.npz")
        theirs = dict(zip(ref["terms"].tolist(), ref["energies"].tolist()))
        pose = jtmol.pose_stack_from_pdb(str(out / f"{tag}.tmol.pdb"))
        coords = jnp.asarray(ref["coords"])
        loaded = np.asarray(pose.coords)
        print(f"\n{tag}: atoms jtmol {loaded.shape[1]} / tmol {coords.shape[1]}")
        if loaded.shape != coords.shape:
            print("  atom counts differ; not scored")
            ok = False
            continue
        # The PDB holds three decimals; a larger gap means the two backends
        # order or build atoms differently.
        drift = float(np.nanmax(np.abs(loaded - ref["coords"])))
        if drift > 1e-3:
            print(f"  coordinates differ from the PDB by {drift:.3g} A; not scored")
            ok = False
            continue

        state = sfxn.setup_for_pose_stack(pose)
        mine = {
            st.name: float(np.asarray(v).sum())
            for st, v in sfxn.score_by_term(pose, state=state, coords_override=coords).items()
        }
        grads = {}
        if grad:
            # One reverse pass per term: the Jacobian of the per-term vector.
            order = sorted(mine)

            def per_term(c):
                e = sfxn.score_by_term(pose, state=state, coords_override=c)
                return jnp.stack([jnp.sum(e[jtmol.ScoreType[n]]) for n in order])

            jac = np.asarray(jax.jacrev(per_term)(coords))
            grads = dict(zip(order, jac))

        header = f"  {'term':<20}{'jtmol':>14}{'tmol':>14}{'diff':>12}"
        print(header + (f"{'max |dgrad|':>14}" if grad else ""))
        for name in sorted(set(mine) | set(theirs)):
            a, b = mine.get(name), theirs.get(name)
            if a is None or b is None:
                if (a or b or 0.0) != 0.0:
                    side = "tmol only" if a is None else "jtmol only"
                    print(f"  {name:<20}{a or 0.0:14.4f}{b or 0.0:14.4f}{side:>12}")
                continue
            diff = a - b
            fails = abs(diff) > ATOL + RTOL * abs(b)
            ok = ok and not fails
            line = f"  {name:<20}{a:14.4f}{b:14.4f}{diff:12.4f}"
            if grad:
                gap = np.abs(grads[name] - ref[f"grad_{name}"])
                line += f"{float(np.nanmax(gap)):14.3g}"
            print(line + ("  <--" if fails else ""))
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", choices=("jtmol", "tmol"), required=True)
    ap.add_argument("--out", type=Path, required=True, help="exchange directory")
    ap.add_argument("--grad", action="store_true", help="also compare gradients")
    ap.add_argument("names", nargs="*", help="PDB files (tmol) or tags (jtmol)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.backend == "tmol":
        _tmol(args.out, [Path(p) for p in args.names] or list(DEFAULT_PDBS), args.grad)
        return
    tags = args.names or sorted(
        p.name.removesuffix(".tmol.npz") for p in args.out.glob("*.tmol.npz")
    )
    sys.exit(0 if _jtmol(args.out, tags, args.grad) else 1)


if __name__ == "__main__":
    main()
