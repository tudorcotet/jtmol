"""Shared parser for unit-qualified angle scalars in tmol YAML files.

Upstream tmol parses strings like ``"180 deg"`` into radians with ``pint``.
This parser takes its place, so ``pint`` is not a dependency; the chemical
and scoring databases both import it from here.

Forms accepted:
    - ``None`` -> ``None`` (passthrough; callers handle Optional themselves)
    - bare ``int`` / ``float`` -> already in radians, returned as ``float``
    - ``"<num>"`` -> ``float(num)`` (already radians)
    - ``"<num> rad|radian|radians"`` -> ``float(num)``
    - ``"<num> deg|degree|degrees"`` -> ``float(num) * pi / 180``
"""

from __future__ import annotations

import math
from typing import Any


def parse_angle(v: Any) -> float:
    """Parse a number or unit-qualified string into radians."""
    if v is None:
        return v  # type: ignore[return-value]
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        parts = v.strip().split()
        if len(parts) == 1:
            return float(parts[0])
        if len(parts) == 2:
            val = float(parts[0])
            unit = parts[1].lower()
            if unit in ("rad", "radian", "radians"):
                return val
            if unit in ("deg", "degree", "degrees"):
                return math.radians(val)
            raise ValueError(f"Unknown angle unit: {unit!r} in {v!r}")
        raise ValueError(f"Cannot parse angle: {v!r}")
    raise TypeError(f"Cannot parse angle from type {type(v).__name__}: {v!r}")


__all__ = ["parse_angle"]
