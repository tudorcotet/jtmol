"""Reference-energy parameter database.

Thin wrapper around a ``{residue_name: weight}`` mapping. No numeric
arrays are needed until score time - the loader only needs ``yaml``.
"""

from __future__ import annotations

from typing import Dict

import os

import attr

from jtmol.database.chemical import load_yaml

from ._structure import structure


@attr.s(auto_attribs=True, slots=True, frozen=True)
class RefDatabase:
    weights: Dict[str, float]

    @classmethod
    def from_file(cls, path: str, generated=()) -> "RefDatabase":
        """Load ``path``; ``generated`` files that exist add weights to it."""
        raw = load_yaml(path)
        for extra in generated:
            if os.path.exists(extra):
                raw["weights"].update(load_yaml(extra)["weights"])
        return structure(raw, cls)


__all__ = ["RefDatabase"]
