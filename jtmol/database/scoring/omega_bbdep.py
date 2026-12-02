"""Backbone-dependent omega parameter database.

``omega_bbdep.yaml`` holds lookup rows from residue to table, and
``omega_bbdep.npz`` beside it holds the mean and width tables and the lookup
upstream reads. Upstream keeps both in ``omega_bbdep.zip``, a ``torch.save``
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
class OmegaBBDepMappingParams:
    table_id: str
    res_middle: str
    res_upper: str = "_"
    invert_phi: bool = False
    invert_psi: bool = False


@attr.s(auto_attribs=True, frozen=True, slots=True)
class OmegaBBDepTables:
    table_id: str
    mu: np.ndarray
    sigma: np.ndarray
    bbstep: Tuple[float, float]
    bbstart: Tuple[float, float]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class _OmegaBBDepLookupRaw:
    omega_bbdep_lookup: Tuple[OmegaBBDepMappingParams, ...]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class OmegaBBDepDatabase:
    uniq_id: str
    bbdep_omega_lookup: Tuple[OmegaBBDepMappingParams, ...]
    bbdep_omega_tables: Tuple[OmegaBBDepTables, ...]

    @classmethod
    def from_file(cls, path: str) -> "OmegaBBDepDatabase":
        """Load from ``omega_bbdep.yaml`` and the ``.npz`` beside it.

        The ``.npz`` carries its own lookup, which is the one upstream reads;
        the YAML rows are used when it has none.
        """
        raw = load_yaml(path)
        lookup = structure(raw, _OmegaBBDepLookupRaw).omega_bbdep_lookup
        npz_path = os.path.splitext(path)[0] + ".npz"
        tables = cls.load_tables_from_npz(npz_path)
        with np.load(npz_path, allow_pickle=False) as data:
            lookup = lookup_from_arrays(data, OmegaBBDepMappingParams) or lookup

        return cls(
            uniq_id=source_name(path),
            bbdep_omega_lookup=lookup,
            bbdep_omega_tables=tables,
        )

    @staticmethod
    def load_tables_from_npz(npz_path: str) -> Tuple[OmegaBBDepTables, ...]:
        """Load omega_bbdep tables from a numpy ``.npz`` archive."""
        with np.load(npz_path, allow_pickle=False) as data:
            n = int(data["__n_tables"])
            out = []
            for i in range(n):
                out.append(
                    OmegaBBDepTables(
                        table_id=str(data[f"t{i}__table_id"]),
                        mu=np.asarray(data[f"t{i}__mu"], dtype=np.float32),
                        sigma=np.asarray(data[f"t{i}__sigma"], dtype=np.float32),
                        bbstep=tuple(float(x) for x in data[f"t{i}__bbstep"]),
                        bbstart=tuple(float(x) for x in data[f"t{i}__bbstart"]),
                    )
                )
        return tuple(out)


__all__ = [
    "OmegaBBDepMappingParams",
    "OmegaBBDepTables",
    "OmegaBBDepDatabase",
]
