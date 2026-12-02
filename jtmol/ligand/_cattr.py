"""Structure and unstructure attrs records without the cattrs package.

The ligand modules follow upstream in round-tripping residue types and bonded
records through plain dicts. jtmol's database loaders already structure
YAML into attrs classes, so this module reuses them under cattrs' two names.
"""

from __future__ import annotations

import attr

from jtmol.database.chemical import RawResidueType, _structure


structure = _structure


def unstructure(value):
    """Plain dicts, lists and scalars for an attrs record or a container of them."""
    if attr.has(type(value)):
        # a refined residue type is described by its raw fields; the rest is
        # derived from them
        cls = RawResidueType if isinstance(value, RawResidueType) else type(value)
        return {field.name: unstructure(getattr(value, field.name)) for field in attr.fields(cls)}
    if isinstance(value, dict):
        return {k: unstructure(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [unstructure(v) for v in value]
    return value
