"""Lengths that the arrays of the packer are padded to, and their limits."""

from __future__ import annotations

import collections
import math

import numpy as np

from jtmol.nonbonded.full_score import bucket

_SIZES: dict = collections.defaultdict(list)


# The annealer counts the pair energies of a pose with 32 bits.
MAX_PAIR_ENERGIES = 2**31 - 1


def check_pair_energies(n: int) -> None:
    """Refuse a pose with more pair energies than the annealer can index."""
    if n > MAX_PAIR_ENERGIES:
        raise ValueError(
            f"the rotamers of one pose have {n:,} pair energies, {4 * n / 1e9:.1f} GB, and the"
            f" packer takes at most {MAX_PAIR_ENERGIES:,}: allow fewer block types, or disable"
            " packing for part of the blocks"
        )


def index_type(n: int) -> type:
    """The type of an index into an array of ``n`` entries, ``n`` included."""
    return np.int32 if n <= 2**31 - 1 else np.int64


def padded_size(kind: str, n: int, start: int = 8, slack: float = 2.0) -> int:
    """Length to pad a list of ``kind`` with ``n`` entries to, at least ``start``.

    The longest length handed out for the kind before is used again when it
    holds ``n`` and is at most ``slack`` times as long. Otherwise a new one
    is taken from the geometric grid, with room for a quarter more entries.
    Lists of similar length then get one length whichever comes first, and
    the rotamer sets they belong to run the same compiled code.
    """
    n = max(n, start)
    fits = [size for size in _SIZES[kind] if n <= size <= slack * n]
    if fits:
        return max(fits)
    _SIZES[kind].append(bucket(math.ceil(1.25 * n), start))
    return _SIZES[kind][-1]
