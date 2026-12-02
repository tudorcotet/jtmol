"""Tables by block type that follow from a palette and from a database."""

from __future__ import annotations

import threading
from typing import Any, Callable, Hashable

import jax

_LOCK = threading.Lock()
_KEPT = 64  # entries per palette, about eight databases


def kept_on(pbt: Any, key: Hashable, build: Callable, holds: Any = None) -> Any:
    """``build()``, made once per ``key`` and kept on the palette ``pbt``.

    ``key`` names what the tables are of besides the palette: a palette is
    shared by the score functions of several databases. Where it names a
    database by its id, ``holds`` is the database, so that the id stays its own.
    """
    kept = pbt.__dict__.setdefault("_kept_tables", {})
    entry = kept.get(key)
    if entry is None:
        with jax.core.eval_context():  # kept, so not a tracer
            entry = (build(), holds)
        with _LOCK:
            kept[key] = entry
            if len(kept) > _KEPT:
                del kept[next(iter(kept))]
    return entry[0]


__all__ = ["kept_on"]
