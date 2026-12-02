"""Compare jtmol's block-pair energies with upstream tmol entry by entry.

Each backend runs in its own environment and they exchange files, as in
``scripts/parity_vs_tmol.py``:

    python scripts/block_pair_parity_vs_tmol.py --backend tmol  --out DIR [PDB ...]
    python scripts/block_pair_parity_vs_tmol.py --backend jtmol --out DIR [TAG ...]

The tmol backend loads each PDB, scores it in float64 and writes
``<tag>.tmol.pdb`` (the atoms it scored) and ``<tag>.bp.npz`` (coordinates at
full precision, the unweighted whole-pose energy of every term and the
unweighted ``[n_terms, n_blocks, n_blocks]`` block-pair tensor). The jtmol
backend loads that PDB, replaces its coordinates with the full-precision
ones, and prints per term: the largest absolute entry difference, the
difference of the tensor sums, and the gap between the sum of jtmol's tensor
and jtmol's whole-pose energy.

A term passes when every entry agrees within 1e-3. The jtmol backend exits
non-zero if a term that both backends score fails. The whole-pose energy is
computed over every atom pair, so its memory grows with the square of the
atom count; ``--neighbor-list`` computes it on jtmol's cell lists instead.

Without PDB arguments the tmol backend scores 1ubq, 3plc and 1CGI; 3plc is
read from the tmol checkout at ``./tmol``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DEFAULT_PDBS = (
    REPO / "jtmol/tests/data/1ubq.pdb",
    REPO / "tmol/tmol/tests/data/pdb/3plc.pdb",
    REPO / "jtmol/tests/data/1CGI.pdb",
)
ATOL = 1e-3


def _tmol(out: Path, pdbs: list[Path], no_optH: bool) -> None:
    import torch
    import tmol

    device = torch.device("cpu")
    sfxn = tmol.beta2016_score_function(device)
    names = [st.name for st in sfxn.all_score_types()]
    for pdb in pdbs:
        tag = pdb.stem
        pose = tmol.pose_stack_from_file(str(pdb), device, no_optH=no_optH)
        coords = pose.coords.detach().double()
        whole = sfxn.render_whole_pose_scoring_module(pose)
        pairs = sfxn.render_block_pair_scoring_module(pose)
        tmol.file_from_pose_stack(pose, str(out / f"{tag}.tmol.pdb"))
        np.savez(
            out / f"{tag}.bp.npz",
            coords=coords.numpy(),
            terms=np.array(names),
            energies=whole(coords, sum_terms=False, apply_weights=False)[:, 0].numpy(),
            block_pairs=pairs(coords, sum_terms=False, apply_weights=False)[:, 0].numpy(),
        )
        print(f"{tag}: {coords.shape[1]} atoms, {pose.max_n_blocks} blocks")


def _jtmol(out: Path, tags: list[str], neighbor_list: bool) -> bool:
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import jtmol

    sfxn = jtmol.beta2016_score_function(use_neighbor_list=neighbor_list)
    names = [st.name for st in sfxn.all_score_types()]

    ok = True
    for tag in tags:
        ref = np.load(out / f"{tag}.bp.npz")
        theirs = dict(zip(ref["terms"].tolist(), ref["block_pairs"]))
        pose = jtmol.pose_stack_from_pdb(str(out / f"{tag}.tmol.pdb"))
        coords = jnp.asarray(ref["coords"])
        if np.asarray(pose.coords).shape != coords.shape:
            print(f"\n{tag}: atom counts differ; not scored")
            ok = False
            continue
        # The PDB holds three decimals; a larger gap means the two backends
        # order or build atoms differently.
        drift = float(np.nanmax(np.abs(np.asarray(pose.coords) - ref["coords"])))
        if drift > 1e-2:
            print(f"\n{tag}: coordinates differ from the PDB by {drift:.3g} A; not scored")
            ok = False
            continue

        pairs = np.asarray(
            sfxn.render_block_pair_scoring_module(pose)(
                coords, sum_terms=False, apply_weights=False
            )
        )[:, 0]
        whole = np.asarray(
            sfxn.render_whole_pose_scoring_module(pose)(
                coords, sum_terms=False, apply_weights=False
            )
        )[:, 0]
        print(f"\n{tag}: {coords.shape[1]} atoms, {pairs.shape[-1]} blocks")
        print(
            f"  {'term':<20}{'sum jtmol':>14}{'sum tmol':>14}{'max |entry|':>13}"
            f"{'sum diff':>12}{'sum - whole':>13}"
        )
        for name, mine, total in zip(names, pairs, whole):
            if name not in theirs:
                if mine.any():
                    print(f"  {name:<20}{mine.sum():14.4f}{'jtmol only':>14}")
                continue
            entry = float(np.abs(mine - theirs[name]).max())
            fails = entry > ATOL
            ok = ok and not fails
            print(
                f"  {name:<20}{mine.sum():14.4f}{theirs[name].sum():14.4f}"
                f"{entry:13.2e}{mine.sum() - theirs[name].sum():12.2e}"
                f"{mine.sum() - total:13.2e}" + ("  <--" if fails else "")
            )
        for name in sorted(set(theirs) - set(names)):
            if theirs[name].any():
                print(f"  {name:<20}{'tmol only':>14}{theirs[name].sum():14.4f}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", choices=("jtmol", "tmol"), required=True)
    ap.add_argument("--out", type=Path, required=True, help="exchange directory")
    ap.add_argument(
        "--neighbor-list",
        action="store_true",
        help="jtmol: score the whole pose on cell lists, for structures whose "
        "dense atom-pair tensors do not fit in memory",
    )
    ap.add_argument(
        "--no-optH",
        dest="no_optH",
        action="store_true",
        help="tmol: keep the hydrogens of the input where they are",
    )
    ap.add_argument("names", nargs="*", help="PDB files (tmol) or tags (jtmol)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.backend == "tmol":
        _tmol(args.out, [Path(p) for p in args.names] or list(DEFAULT_PDBS), args.no_optH)
        return
    tags = args.names or sorted(p.name.removesuffix(".bp.npz") for p in args.out.glob("*.bp.npz"))
    sys.exit(0 if _jtmol(args.out, tags, args.neighbor_list) else 1)


if __name__ == "__main__":
    main()
