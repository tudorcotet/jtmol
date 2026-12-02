"""Write jtmol's ``.npz`` scoring tables from upstream's torch pickles.

tmol keeps the Ramachandran, omega and Dunbrack tables in ``rama.zip``,
``omega_bbdep.zip`` and ``dunbrack.bin``, ``torch.save`` pickles of its own
classes. jtmol reads the same arrays from ``rama.npz``, ``omega_bbdep.npz``
and ``dunbrack.npz`` under ``jtmol/database/default/scoring`` and has no
torch in it. This script turns the first into the second. It imports tmol,
which unpickles its own classes, and it does not import jtmol, so it runs in
tmol's environment:

    python scripts/convert_binary_tables.py [--check] [--tmol-db DIR]

``DIR`` is tmol's ``database/default/scoring`` directory and defaults to the
one of the installed tmol. With ``--check`` nothing is written: the arrays are
compared with the ``.npz`` files that are there, and the exit status is
non-zero if any key, dtype or value differs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

OUT_DIR = Path(__file__).resolve().parents[1] / "jtmol" / "database" / "default" / "scoring"

_LOOKUP_FIELDS = ("table_id", "res_middle", "res_upper", "invert_phi", "invert_psi")
_ROTAMERIC_FIELDS = (
    "rotamers",
    "rotamer_probabilities",
    "rotamer_means",
    "rotamer_stdvs",
    "prob_sorted_rot_inds",
    "backbone_dihedral_start",
    "backbone_dihedral_step",
    "rotamer_alias",
)


def _numpy(t) -> np.ndarray:
    return t.detach().cpu().numpy().copy() if hasattr(t, "detach") else np.asarray(t)


def _lookup(rows) -> dict:
    return {f"lookup__{f}": np.array([getattr(r, f) for r in rows]) for f in _LOOKUP_FIELDS}


def rama(src: Path) -> dict:
    db = torch.load(src / "rama.zip", map_location="cpu", weights_only=False)
    arrays = {"__n_tables": np.array(len(db.rama_tables), dtype=np.int32)}
    for i, t in enumerate(db.rama_tables):
        arrays[f"t{i}__table_id"] = np.array(t.table_id)
        arrays[f"t{i}__table"] = _numpy(t.table).astype(np.float32)
        arrays[f"t{i}__bbstep"] = np.array([float(x) for x in t.bbstep], dtype=np.float64)
        arrays[f"t{i}__bbstart"] = np.array([float(x) for x in t.bbstart], dtype=np.float64)
    arrays.update(_lookup(db.rama_lookup))
    return arrays


def omega_bbdep(src: Path) -> dict:
    db = torch.load(src / "omega_bbdep.zip", map_location="cpu", weights_only=False)
    arrays = {"__n_tables": np.array(len(db.bbdep_omega_tables), dtype=np.int32)}
    for i, t in enumerate(db.bbdep_omega_tables):
        arrays[f"t{i}__table_id"] = np.array(t.table_id)
        arrays[f"t{i}__mu"] = _numpy(t.mu).astype(np.float32)
        arrays[f"t{i}__sigma"] = _numpy(t.sigma).astype(np.float32)
        arrays[f"t{i}__bbstep"] = np.array([float(x) for x in t.bbstep], dtype=np.float64)
        arrays[f"t{i}__bbstart"] = np.array([float(x) for x in t.bbstart], dtype=np.float64)
    arrays.update(_lookup(db.bbdep_omega_lookup))
    return arrays


def dunbrack(src: Path) -> dict:
    # The pickle names its classes by the module path of older tmol releases;
    # tmol's loader maps them.
    from tmol.database.scoring._dunbrack_libraries import DunbrackRotamerLibrary

    db = DunbrackRotamerLibrary.from_file(str(src / "dunbrack.bin"))
    arrays = {
        "__n_rot": np.array(len(db.rotameric_libraries), dtype=np.int32),
        "__n_semi": np.array(len(db.semi_rotameric_libraries), dtype=np.int32),
    }

    def library(prefix: str, lib) -> None:
        arrays[prefix + "table_name"] = np.array(lib.table_name)
        for field in _ROTAMERIC_FIELDS:
            arrays[prefix + "data__" + field] = _numpy(getattr(lib.rotameric_data, field))

    for i, lib in enumerate(db.rotameric_libraries):
        library(f"rot{i}__", lib)
    for i, lib in enumerate(db.semi_rotameric_libraries):
        prefix = f"semi{i}__"
        library(prefix, lib)
        for field in ("non_rot_chi_start", "non_rot_chi_step", "non_rot_chi_period"):
            arrays[prefix + field] = np.asarray(float(getattr(lib, field)), dtype=np.float64)
        for field in (
            "rotameric_chi_rotamers",
            "nonrotameric_chi_probabilities",
            "rotamer_boundaries",
        ):
            arrays[prefix + field] = _numpy(getattr(lib, field))
    return arrays


def differences(arrays: dict, npz: Path) -> list[str]:
    """What separates ``arrays`` from the file at ``npz``, one line per key."""
    with np.load(npz, allow_pickle=False) as stored:
        out = [
            f"{k}: only in the {'file' if k in stored else 'pickle'}"
            for k in sorted(set(arrays) ^ set(stored))
        ]
        for k in sorted(set(arrays) & set(stored)):
            a, b = arrays[k], stored[k]
            if a.dtype != b.dtype or a.shape != b.shape:
                out.append(f"{k}: {a.dtype}{a.shape} against {b.dtype}{b.shape} in the file")
            elif not np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
                out.append(f"{k}: values differ")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--check", action="store_true", help="compare with the .npz files, write nothing"
    )
    ap.add_argument("--tmol-db", type=Path, help="tmol's database/default/scoring directory")
    args = ap.parse_args()
    src = args.tmol_db
    if src is None:
        import tmol

        src = Path(tmol.__file__).parent / "database" / "default" / "scoring"

    bad = 0
    for name, build in (("rama", rama), ("omega_bbdep", omega_bbdep), ("dunbrack", dunbrack)):
        arrays, out = build(src), OUT_DIR / f"{name}.npz"
        if args.check:
            diff = differences(arrays, out)
            bad += len(diff)
            print(f"{name}: {len(arrays)} arrays, {len(diff)} differ")
            for line in diff[:20]:
                print("  " + line)
        else:
            np.savez(out, **arrays)
            print(f"wrote {out} ({out.stat().st_size:,} bytes)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
