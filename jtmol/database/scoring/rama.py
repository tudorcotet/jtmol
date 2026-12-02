"""Ramachandran parameter database.

``rama.yaml`` holds lookup rows (residue to table name and prepro variant),
and ``rama.npz`` beside it holds the energy grids over (phi, psi) and the
lookup upstream reads. Upstream keeps both in ``rama.zip``, a ``torch.save``
pickle; ``scripts/convert_binary_tables.py`` writes the ``.npz`` from it.
"""

from __future__ import annotations

import os
from typing import Tuple

import attr
import numpy as np
from jtmol.cache import source_name
from jtmol.database.chemical import load_yaml

from ._structure import lookup_from_arrays, structure


@attr.s(auto_attribs=True, frozen=True, slots=True)
class RamaMappingParams:
    table_id: str
    res_middle: str
    res_upper: str = "_"
    invert_phi: bool = False
    invert_psi: bool = False


@attr.s(auto_attribs=True, frozen=True, slots=True)
class RamaTables:
    table_id: str
    table: np.ndarray  # 2-D energy grid over (phi, psi)
    bbstep: Tuple[float, float]
    bbstart: Tuple[float, float]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class _RamaLookupRaw:
    rama_lookup: Tuple[RamaMappingParams, ...]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class RamaDatabase:
    uniq_id: str  # unique id for memoization / cache keys
    rama_lookup: Tuple[RamaMappingParams, ...]
    rama_tables: Tuple[RamaTables, ...]

    @classmethod
    def from_file(cls, path: str) -> "RamaDatabase":
        """Load from ``rama.yaml`` and the ``.npz`` beside it.

        The ``.npz`` carries its own lookup, which is the one upstream reads;
        the YAML rows are used when it has none.
        """
        raw = load_yaml(path)
        lookup = structure(raw, _RamaLookupRaw).rama_lookup
        npz_path = os.path.splitext(path)[0] + ".npz"
        tables = cls.load_tables_from_npz(npz_path)
        with np.load(npz_path, allow_pickle=False) as data:
            lookup = lookup_from_arrays(data, RamaMappingParams) or lookup

        return cls(
            uniq_id=source_name(path),
            rama_lookup=lookup,
            rama_tables=tables,
        )

    @staticmethod
    def load_tables_from_npz(npz_path: str) -> Tuple[RamaTables, ...]:
        """The energy tables of an ``.npz`` written by
        ``scripts/convert_binary_tables.py``."""
        with np.load(npz_path, allow_pickle=False) as data:
            n = int(data["__n_tables"])
            out = []
            for i in range(n):
                out.append(
                    RamaTables(
                        table_id=str(data[f"t{i}__table_id"]),
                        table=np.asarray(data[f"t{i}__table"], dtype=np.float32),
                        bbstep=tuple(float(x) for x in data[f"t{i}__bbstep"]),
                        bbstart=tuple(float(x) for x in data[f"t{i}__bbstart"]),
                    )
                )
        return tuple(out)


__all__ = ["RamaMappingParams", "RamaTables", "RamaDatabase"]
