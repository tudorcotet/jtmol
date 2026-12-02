"""Gathers whose reverse pass is a gather too.

Reverse mode turns ``x[idx]`` into a scatter-add that collides on every row
read more than once. On a GPU that scatter costs more than the forward pass
it belongs to; on a CPU it is a plain loop and the cheapest form there is.
:func:`take` therefore carries a per-row table of the positions that read
the row, built by :func:`take_arrays` on accelerators only, and sums the
cotangents through it.
"""

from __future__ import annotations

from typing import Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np


def use_tables() -> bool:
    """Whether :func:`take_arrays` builds tables: not on a CPU backend."""
    return jax.default_backend() != "cpu"


def stable_argsort(idx, n: int) -> np.ndarray:
    """``np.argsort(idx, kind="stable")`` for indices below ``n``.

    numpy sorts 16-bit keys by radix, which is twenty times faster on a list
    of 200,000 entries than its merge sort of wider keys.
    """
    idx = np.asarray(idx)
    return np.argsort(idx.astype(np.uint16) if n <= 1 << 16 else idx, kind="stable")


def incident_table(idx, n):
    """Group the positions of ``idx`` by the row they point at.

    Returns ``(tab, valid)`` of shape ``[n, max_degree]``: row ``a`` of ``tab``
    lists every ``e`` with ``idx[e] == a`` and ``valid`` marks the real
    entries. Padding entries point at position 0.
    """
    idx = np.asarray(idx)
    deg = np.bincount(idx, minlength=n)
    order = stable_argsort(idx, n)
    width = int(deg.max()) if idx.size else 0
    tab = np.zeros((n, width), np.int32)
    valid = np.zeros((n, width), bool)
    col = np.arange(idx.size) - np.repeat(np.cumsum(deg) - deg, deg)
    tab[idx[order], col] = order
    valid[idx[order], col] = True
    return tab, valid


def in_rows(count, width: int) -> tuple:
    """Groups of ``count`` entries laid out in rows of ``width`` slots, every
    group in rows of its own.

    Returns ``(slot, owner, run)``: the slot, ``row * width + column``, of
    every entry in the order of the groups, the group of every row, and the
    first row and the number of rows of every group ``[groups, 2]``.
    """
    count = np.asarray(count)
    n_rows = -(-count // width)
    start, first = np.cumsum(n_rows) - n_rows, np.cumsum(count) - count
    slot = np.repeat(start, count) * width + np.arange(int(count.sum())) - np.repeat(first, count)
    owner = np.repeat(np.arange(count.size), n_rows)
    return slot, owner.astype(np.int32), np.stack([start, n_rows], axis=1).astype(np.int32)


def sum_terms(terms, axis):
    """The arrays ``terms`` summed along ``axis`` by one reduction."""
    zero = tuple(np.zeros((), x.dtype) for x in terms)
    add = lambda p, q: tuple(u + v for u, v in zip(p, q))
    return jax.lax.reduce(tuple(terms), zero, add, (axis,))


def run_sums(rows, run, k):
    """Each ``[P, R]`` array of ``rows`` summed over the runs of rows ``run``
    ``[n, 2]``, or ``[P, n, 2]``, of :func:`in_rows`: ``[P, n]`` arrays.
    ``k`` counts to the length of the longest run."""
    P, R = rows[0].shape
    on = k < run[..., 1:]
    at = jnp.where(on, run[..., :1] + k, 0)
    at = at + R * jnp.arange(P, dtype=run.dtype)[:, None, None]
    return sum_terms([jnp.where(on, x.reshape(-1)[at], 0) for x in rows], 2)


def paired(xs) -> list:
    """Two arrays of ``xs`` at a time as one complex array, and the last one
    alone if their number is odd: values that are gathered together are read
    together, which a GPU does with one access where two arrays take two."""
    out = [jax.lax.complex(x, y) for x, y in zip(xs[::2], xs[1::2])]
    return out + ([xs[-1]] if len(xs) % 2 else [])


def unpaired(xs) -> list:
    """The arrays :func:`paired` joined."""
    parts = lambda x: (x.real, x.imag) if jnp.iscomplexobj(x) else (x,)
    return [part for x in xs for part in parts(x)]


def take_arrays(
    idx,
    n: int,
    n_valid: Optional[int] = None,
    cap: Optional[Callable[[str, int], int]] = None,
    tables: Optional[bool] = None,
    compact: bool = True,
) -> dict:
    """Arrays for :func:`take` reading rows ``idx`` of an ``[n, ...]`` array.

    ``idx`` is ``[E]`` or ``[E, k]``. Only its first ``n_valid`` entries along
    the first axis enter the table: the caller guarantees that the cotangent
    of the others is zero (list padding). With ``compact``, only rows that
    are read get a table row, which keeps the table small when few rows are
    read many times; without it the table has one row per row of the array.
    ``cap("rows", count)`` and ``cap("width", count)`` give padded table
    sizes, so that lists of similar size share array shapes. ``tables``
    overrides :func:`use_tables`.
    """
    idx = np.asarray(idx)
    out = {"idx": idx}
    if not (use_tables() if tables is None else tables):
        return out
    used = idx[: idx.shape[0] if n_valid is None else n_valid].reshape(-1)
    if compact:
        rows, used = np.unique(used, return_inverse=True)
        used = used.reshape(-1)
    tab, valid = incident_table(used, rows.size if compact else n)
    n_rows, width = tab.shape
    if cap is not None:
        n_rows, width = cap("rows", n_rows) if compact else n, cap("width", width)
    out["tab"] = np.zeros((n_rows, width), np.int32)
    out["valid"] = np.zeros((n_rows, width), bool)
    out["tab"][: tab.shape[0], : tab.shape[1]] = tab
    out["valid"][: tab.shape[0], : tab.shape[1]] = valid
    if compact:
        # Rows that are not read point at a zero slot past the table.
        out["back"] = np.full(n, n_rows, np.int32)
        out["back"][rows] = np.arange(rows.size)
    return out


def settled(x):
    """``x``, held in memory on a CPU before the kernels that read it.

    A CPU program evaluates a cheap expression again in every kernel that
    reads it, once for every element that kernel writes: a gather computes
    its operand for every row read, a vector of three components computes
    its scalar coefficient three times, and a value of the parameters of a
    pair is computed in each of the dozens of kernels of its potential. A
    division that has several readers is computed once into an array. So
    ``x`` is divided by a one that the compiler cannot know to be one, and
    the quotient read a second time, for its first element, by a factor that
    is one as well. Elsewhere ``x`` is returned as it is.
    """
    if jax.default_backend() != "cpu" or x.size == 0:
        return x
    held = x / jnp.where(x == x, 1, 2).astype(x.dtype)
    flag = (held.reshape(-1)[0] == 0).astype(x.dtype)
    return held * (1 + 0 * flag)


# Indices that are known to be in range and not negative.
IN_RANGE: dict = dict(mode="promise_in_bounds", wrap_negative_indices=False)


def take_points(x, at):
    """The points ``x[i]`` of ``x`` ``[n, 3]`` for every array ``i`` of ``at``,
    the indices in range, as tuples of three components of the shape of
    ``i``. For a CPU.

    Every component of every point is a gather of its own. Reverse mode then
    gives each a cotangent of its own, which a plain loop writes and a
    scatter adds to its column of ``x``. The cotangent of one gather of
    ``[..., k, 3]`` is one loop that picks the expression of each element by
    its position.
    """
    columns = [x[:, d] for d in range(3)]
    return tuple(tuple(column.at[i].get(**IN_RANGE) for column in columns) for i in at)


@jax.custom_vjp
def _take_tabled(x, t):
    return x[t["idx"]]


def _fwd(x, t):
    return x[t["idx"]], t


def _bwd(t, ct):
    ct = ct.reshape((-1,) + ct.shape[t["idx"].ndim :])
    valid = t["valid"].reshape(t["valid"].shape + (1,) * (ct.ndim - 1))
    read = jnp.where(valid, ct[t["tab"]], 0).sum(axis=1)  # one row per table row
    if "back" in t:
        zero = jnp.zeros((1,) + read.shape[1:], read.dtype)
        read = jnp.concatenate([read, zero])[t["back"]]
    # The arrays are indices; nothing differentiates them.
    return read, None


def _take_bwd(t, ct):
    # The cotangent of a gather is whatever the reverse pass of its reader
    # computes, the derivative of a torsion for one. Left alone, that
    # expression is compiled into the loop of the table sum and runs once
    # for every table slot. Behind the barrier it runs once per entry.
    return _bwd(t, jax.lax.optimization_barrier(ct))


_take_tabled.defvjp(_fwd, _take_bwd)


def take(x, t: dict):
    """``x[t["idx"]]`` for ``t`` from :func:`take_arrays`."""
    return _take_tabled(x, t) if "tab" in t else x[t["idx"]]
