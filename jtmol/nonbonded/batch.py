"""Score many different structures in a few compiled calls.

:func:`~jtmol.nonbonded.full_score.fast_scorer` reads a structure through
lists: the atom pairs in range, the bonded internal coordinates and the
tables of their reverse passes. The lists of several structures laid end to
end, with the atoms of each structure at an offset, are the lists of one
large set of atoms, and one compiled program scores them all in one launch::

    scorer = jtmol.batch_scorer(poses)            # single-pose stacks
    energies = scorer()                           # [len(poses)]
    energies, grads = scorer.value_and_grad()     # grads[i] is [n_atoms_i, 3]

A call holds structures of any sizes. Each of its lists has a padded length
that follows from two numbers on a size grid (:func:`_grid`): the atoms of
the call and the atoms its pair lists have room for. Batches whose totals
fall in the same grid cells therefore share compiled code, however their
sizes are mixed. A
batch of more than ``max_atoms`` atoms is dealt into several calls of equal
shapes. Every list is cut into equal chunks, a structure fills whole chunks,
and the energy of a structure is the sum of its chunks (:func:`_sizes`).
The lists are built for the coordinates of the poses alone, without a skin.

The arrays of the structures are built by compiled calls from their block
types, connections and coordinates (:mod:`jtmol.nonbonded.device_setup`), a
size cell at a time, after one structure of the cell has been set up on the
host to give their layout (:func:`_chunks` chooses the cells). A structure
those calls do not serve is set up on the host: one with a metal site or a
nucleotide, one whose lists outgrow the sizes of its cell, and every
structure under a score function with a term the calls have no builder for.
So is a structure of more than ``device_setup.MAX_ATOMS`` atoms. The rows of
every structure that hold entries are then copied into the lists of its call
(:func:`_place`). Padding atoms and padding list entries add exactly zero to
every energy and gradient that is returned.
"""

from __future__ import annotations

import dataclasses
import math
from functools import partial
from typing import Any, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from jtmol import cache
from jtmol.nonbonded import device_setup, full_score
from jtmol.nonbonded.bonded import _LISTS, _lengths
from jtmol.nonbonded.full_score import (
    STATIC_SKIN,
    _ENGINE_LOCK,
    _GRID_RATIO,
    _PAD_XYZ,
    _PER_ATOM,
    _PER_ATOM_STATIC,
    _PER_BLOCK,
    _cap,
    _coords_of,
    _engine,
    _pack,
    _described,
    _unpack,
    bucket,
    energy_program,
    fast_scorer,
    list_reach,
    results_apart,
)
from jtmol.score.common import take
from jtmol.score.common.count_pair import MAX_COUNTPAIR_SEPARATION
from jtmol.score.score_function import ScoreFunction
from jtmol.score.score_types import ScoreType


# What one more stack of the setup costs, in padded atoms. A size cell of its
# own needs compiled programs of its own at first use, so padding a few
# small structures to a larger cell is cheaper than a stack for them. The
# padding of a cell is dropped when the lists of the calls are written.
_CALL_ATOMS = 30_000
# On an accelerator a launch of the compiled setup takes longer than its
# work on this many atoms, where a CPU pays for the atoms.
_CALL_ATOMS_LAUNCHED = 100_000


def _stack_sizes(n: int, full: int, cell: int, call_atoms: int) -> list:
    """Power-of-two sizes of the stacks that hold ``n`` structures padded to
    ``cell`` atoms, none above ``full``. The last stack is filled with copies
    when those cost less than another call."""
    sizes = [full] * (n // full)
    n %= full
    while n:
        up = 1 << (n - 1).bit_length()
        if (up - n) * cell <= call_atoms:
            sizes.append(up)
            break
        sizes.append(up // 2)
        n -= up // 2
    return sizes


def _chunks(cells: Sequence[int], max_atoms: int, call_atoms: int = _CALL_ATOMS) -> list:
    """Cut structures with padded atom counts ``cells`` into chunks.

    Returns ``(cell, members)`` per chunk, largest structures first. The
    members are padded to ``cell`` atoms and stacked, at most as many as the
    largest power of two ``size`` with ``size * cell <= max_atoms``, or one.

    Structures of one cell share chunks. Neighbouring cells are merged, and
    padded to the larger, where that lowers the padded atoms of all chunks
    plus ``call_atoms`` per chunk: a large batch gets a chunk per cell and
    pads little, a small mixed batch gets few chunks.
    """
    order = sorted(range(len(cells)), key=lambda i: -cells[i])
    # first position of each distinct cell in the sorted order, and the end
    starts = [k for k in range(len(order)) if k == 0 or cells[order[k]] != cells[order[k - 1]]]
    starts.append(len(order))

    def sizes(i, j):
        cell = cells[order[starts[i]]]
        full = 1 << (max(1, max_atoms // cell).bit_length() - 1)
        return cell, _stack_sizes(starts[j] - starts[i], full, cell, call_atoms)

    # best[j]: lowest cost of the first j cells and where its last group begins
    best = [(0, 0)]
    for j in range(1, len(starts)):
        options = []
        for i in range(j):
            cell, stacks = sizes(i, j)
            options.append((best[i][0] + sum(call_atoms + size * cell for size in stacks), i))
        best.append(min(options))
    groups, j = [], len(starts) - 1
    while j:
        groups.append((best[j][1], j))
        j = best[j][1]

    out = []
    for i, j in reversed(groups):
        cell, stacks = sizes(i, j)
        at = starts[i]
        for size in stacks:
            out.append((cell, order[at : min(at + size, starts[j])]))
            at += size
    return out


# Entries of a chunk of each pair list. A structure fills whole chunks, so a
# longer chunk pads more behind every structure, and a shorter one gives the
# sum of chunks into structures more chunks to read.
_CHUNK = {"half": 1024, "lk_a": 256, "lk_b": 128, "hb": 16}
# The same for the lists in rows an accelerator reads: rows of a chunk.
_CHUNK_ROWS = {"half_rows": 64, "lk_a_rows": 16, "lk_b_rows": 16, "hb": 16}
# The rows of the same pairs by their second atom, which hold no energy.
_BACK = ("half_back", "lk_a_back", "lk_b_back")
# Atoms a slot of the bonded lists stands for, and the entries of each
# bonded list in a slot: the lengths `full_score._cap` gives that many atoms.
_SLOT_ATOMS = 32
_PER = {**_PER_ATOM, **_PER_ATOM_STATIC}
_SLOT_BLOCKS = math.ceil(_PER["block"] * _SLOT_ATOMS)
_PER_SLOT = {
    "slot": 1,
    "block": _SLOT_BLOCKS,
    **{
        name: math.ceil(_PER[name] * _SLOT_ATOMS)
        for name in ("length", "angle", "torsion", "improper", "hxltorsion")
    },
    **{name: math.ceil(ratio * _SLOT_BLOCKS) for name, ratio in _PER_BLOCK.items()},
}
# The lists whose length follows from the atoms of a call: the polar atoms
# and the rows of the tables of the hydrogen bonds and of the bonded terms.
_ROWS = ("polar", "hb_rows", "bonded_rows")
_SEP = MAX_COUNTPAIR_SEPARATION


def _grid(n: int) -> int:
    """Smallest size that holds ``n`` on a geometric grid twice as fine as
    that of :func:`~jtmol.nonbonded.full_score.bucket`. The padding of a call
    is work in every one of its evaluations, where the padding of a size
    cell is work in the setup alone."""
    size = 32
    while size < n:
        size = math.ceil(size * math.sqrt(_GRID_RATIO))
    return size


def _chunks_of(in_rows: bool) -> dict:
    """Chunk length of every pair list, by family."""
    return _CHUNK_ROWS if in_rows else _CHUNK


# What the energies of a call are summed over into structures.
_PARTS = ("lj", "lk_a", "lk_b", "hb", "slot")


def _steps_of(in_rows: bool) -> list:
    """The family and the rows of a chunk of every part of ``_PARTS``."""
    return [*_chunks_of(in_rows).items(), ("slot", 1)]


def _longest(ends: Sequence[tuple], in_rows: bool) -> dict:
    """The most chunks of a structure in any of the calls, by family, on the
    size grid. ``ends`` holds per call the first rows of its structures and
    the rows they take together, by family."""
    of = lambda name, step: max(
        int(np.diff(np.append(start[name], used[name])).max()) // step for start, used in ends
    )
    return {name: bucket(max(of(name, step), 1), 5) for name, step in _steps_of(in_rows)}


def _sizes(n_atoms: int, n_pair: int, in_rows: bool) -> dict:
    """Rows of every list of a call of ``n_atoms`` atoms whose pair lists
    have room for the pairs of ``n_pair`` atoms, by family.

    The pair lists are whole chunks (:func:`_chunks_of`). The bonded lists are cut into one number of
    slots, ``"slot"``, each with ``_PER_SLOT`` entries of every list, so that
    slot ``k`` of every bonded list belongs to one structure.
    """
    sizes = {"atom": n_atoms}
    for name, chunk in _chunks_of(in_rows).items():
        sizes[name] = -(-math.ceil(_PER[name] * n_pair) // chunk) * chunk
    for name in _BACK:
        sizes[name] = math.ceil(_PER[name] * n_pair)
    for name in _ROWS:
        sizes[name] = math.ceil(_PER[name] * n_atoms)
    slots = -(-n_atoms // _SLOT_ATOMS)
    for name, per_slot in _PER_SLOT.items():
        sizes[name] = slots * per_slot
    return sizes


def _tree(layout: tuple, own):
    """``(pose stack, state of the other terms, arrays)`` of a stack of
    structures from its leaves ``own``, each with a leading structure axis.
    The leaves every structure shares are left out as None."""
    treedef, shared = layout
    rows = iter(own)
    return jax.tree.unflatten(treedef, [None if s else next(rows) for s in shared])


def _sections(state: dict, n_blocks: int) -> list:
    """The lists in the flat index of the bonded ``state``, in its order:
    ``(family, lead, start, n, tail)`` for a list at positions ``start`` and
    on that holds ``lead`` runs of ``n`` rows of the family, each row
    ``tail`` positions."""
    lengths = _lengths(state)
    out, start = [], 0
    for k in (2, 3, 4):
        here = [row for row in _LISTS if row[2] == k and row[:2] in lengths]
        for part, name, _, _ in here * k:  # the first atoms of the entries, the second ones, ...
            entries = lengths[(part, name)]
            if part == "cart" or name == "inter_torsion":
                family, lead, n = name, 1, entries
            elif part == "dis":
                family, lead = "cys", {"length": 1, "angle": 2, "torsion": 3}[name]
                n = entries // lead
            else:
                family, lead, n = "block", 1, n_blocks
            out.append((family, lead, start, n, entries // max(lead * n, 1)))
            start += entries
    return out


def _count(tree) -> dict:
    """Rows of every list that one structure fills, by family, and under
    ``"reach"`` the last atom its hydrogen bonds read. ``tree`` is ``(pose
    stack, state of the other terms, arrays)`` of the structure, set up at
    its own coordinates."""
    pose, rest, arrays = tree
    # one more than the position of the last marked entry
    last = lambda on: jnp.max(
        jnp.where(on, jnp.arange(1, on.shape[0] + 1, dtype=jnp.int32), 0), initial=0
    )
    lk, hb = arrays["lk"], arrays["hb"]["atoms"]
    # A padding entry of a list reads padding atoms, which follow the real ones.
    n_real = jnp.sum(arrays["real"], dtype=jnp.int32)
    bonds = hb["idx"][:, 2] < n_real
    out = {
        "hb": last(bonds),
        "polar": last(lk["polar"]["idx"] < n_real),
        "reach": jnp.max(jnp.where(bonds[:, None], hb["idx"], 0), initial=0),
        "block": last(pose.block_type_ind[0] >= 0),
    }
    pairs = {"half": arrays["lj"], "lk_a": lk["A"], "lk_b": lk["B"]}
    if "idx" in arrays["lj"]:
        end = lambda run: jnp.max(run.sum(axis=1), initial=0)
        for name, L in pairs.items():
            out[f"{name}_rows"], out[f"{name}_back"] = end(L["run"]), end(L["back_run"])
        out["hb_rows"] = last(hb["valid"][:, 0])
    else:
        out["half"] = last(arrays["lj"]["ei"] < n_real)
        out["lk_a"], out["lk_b"] = (last(lk[k]["i"]["idx"] < n_real) for k in "AB")
    state = rest["bonded"]
    if "tab" in state:
        out["bonded_rows"] = jnp.max(state["tab"]["run"][0].sum(axis=1), initial=0)
    for family, lead, start, n, tail in _sections(state, pose.block_type_ind.shape[1]):
        if family != "block":
            listed = state["idx"][0, start : start + lead * n * tail] >= 0
            count = last(listed.reshape(lead, n, tail).any(axis=(0, 2)))
            out[family] = jnp.maximum(out.get(family, 0), count)
    return out


# The families of :func:`_count` by layout of a stack, in the order of the
# columns of :func:`_counts`.
_COUNTED: dict = {}


@partial(jax.jit, static_argnums=0)
def _counts(layout: tuple, own):
    """:func:`_count` of every structure of a stack as one array ``[S,
    families]``, in the order of ``_COUNTED[layout]``."""

    def one(leaves):
        out = _count(_tree(layout, leaves))
        _COUNTED[layout] = tuple(out)
        return jnp.stack([jnp.asarray(x, jnp.int32) for x in out.values()])

    return jax.vmap(one)(own)


def _put(base, x, start, count):
    """``base`` ``[N, ...]`` with rows ``start[s]`` and on replaced by the
    first ``count[s]`` rows of ``x[s]``, for ``x`` ``[S, n, ...]``."""
    n_stack, n = x.shape[:2]
    k = jnp.arange(n, dtype=jnp.int32)
    at = jnp.where(k[None, :] < count[:, None], start[:, None] + k[None, :], base.shape[0])
    rows = x.reshape((n_stack * n,) + x.shape[2:])
    return base.at[at.reshape(-1)].set(rows, mode="drop", unique_indices=True)


# What the first stack of a call needs of the whole call to write the padding
# of the pair lists that point at padding atoms there: the first row of every
# structure in these lists.
_PADDED = tuple(_CHUNK)


@partial(jax.jit, static_argnums=0, donate_argnums=1)
def _place(static: tuple, *args):
    """:func:`_placed`, compiled."""
    treedef, *rest = static
    tree = cache.structure(treedef)
    name = None if tree is None else ("place", tree, rest)
    return cache.stored(partial(_placed, static), lambda *_: name)(*args)


def _placed(static: tuple, flat, own, at, call):
    """The lists of a call with the structures of one stack written into them.

    ``static`` holds the layout of the stack, the sizes of the call
    (:func:`_sizes`, with the widths of its tables) and the names of its
    families. ``own`` are the leaves of the stack and ``flat`` the lists of
    the call so far, which are overwritten, or None for the first stack of a
    call, which also gives every row no structure fills its padding. ``at``
    ``[families, 2, S]`` holds per family the first row each structure of
    the stack takes in the call and the rows it fills there, zero for a
    structure that is not of this call. ``call`` is ``(rows, first)``:
    ``rows`` holds, per list of ``_PADDED``, the first row of every
    structure of the call and last its first padding atom, repeated to the
    number of energies of the call, and ``first`` is the row of the stack
    that is the first structure of the call.

    Atom indices move by the first atom of their structure, and the
    positions the gather tables hold by the first row of the list they
    point into. A padding entry of a pair list reads the padding atoms of
    the structure before it and has the parameters of the first entry of the call, which are those
    of real atoms and keep its intermediates finite.
    """
    layout, sizes = static[:2], dict(static[2])
    at = {
        key: at[k, part]
        for k, name in enumerate(static[3])
        for part, key in enumerate((name, "n_" + name))
    }
    call = {"first": call[1], **dict(zip((*_PADDED, "pad"), call[0]))}
    pose, rest, arrays = _tree(layout, own)
    n_stack = arrays["real"].shape[0]
    # a value per structure beside the array x
    wide = lambda v, x: v.reshape((n_stack,) + (1,) * (x.ndim - 1))
    shift = lambda x, v: x + wide(v, x).astype(x.dtype)

    def rows(x, family, fill=None, lead=False):
        """Leaf of the family ``family`` that takes the rows ``x [S, n, ...]``.
        ``fill`` is the value of its padding rows, a function that returns
        it, or None for the first row of the first structure. ``lead``
        marks a leaf with a leading axis of length one."""

        def leaf(old):
            if old is None:
                value = x[call["first"], 0] if fill is None else fill
                value = jnp.asarray(value() if callable(value) else value, x.dtype)
                old = jnp.broadcast_to(value, (sizes[family],) + x.shape[2:])
            elif lead:
                old = old[0]
            new = _put(old, x, at[family], at["n_" + family])
            return new[None] if lead else new

        return leaf

    def pad_atom(family, k=0):
        """Per row of a pair list, padding atom ``k`` of the structure whose
        rows it follows."""

        def fill():
            row = jnp.arange(sizes[family], dtype=jnp.int32)
            t = jnp.searchsorted(call[family], row, side="right") - 1
            return call["pad"][jnp.maximum(t, 0)] + k

        return fill

    def table(t, family, width, entries):
        """The gather table ``t`` whose rows are of ``family`` and whose
        positions move by ``entries [S]``."""
        wider = ((0, 0), (0, 0), (0, sizes[width] - t["tab"].shape[2]))
        out = {
            "tab": rows(jnp.pad(shift(t["tab"], entries), wider), family, 0),
            "valid": rows(jnp.pad(t["valid"], wider), family, False),
        }
        if "back" in t:
            # the zero slot past the table moves past the table of the call
            none = t["tab"].shape[1]
            back = jnp.where(t["back"] == none, sizes[family], shift(t["back"], at[family]))
            out["back"] = rows(back, "atom", sizes[family])
        return out

    chunk_of = _chunks_of("idx" in arrays["lj"])
    chunks = lambda name: lambda old: jnp.arange(sizes[name] // chunk_of[name], dtype=jnp.int32)
    # A bond separation is at most six: a byte per pair in place of four.
    small = lambda x: x.astype(jnp.int8)

    def in_rows(L, name, i, j):
        """The list ``L`` in rows (fast.row_list), whose sides count in the
        families ``i`` and ``j``."""
        # the classes of an entry, above its atom, stay as they are
        width = L["idx"].shape[2]
        out = {
            "idx": rows(shift(L["idx"], at[j]), f"{name}_rows", 0),
            "atom": rows(shift(L["atom"], at[i]), f"{name}_rows", 0),
            "back": rows(
                jnp.where(L["back"] < 0, -1, shift(L["back"], at[f"{name}_rows"] * width)),
                f"{name}_back",
                -1,
            ),
            "back_atom": rows(shift(L["back_atom"], at[j]), f"{name}_back", 0),
            "structure": chunks(f"{name}_rows"),
        }
        for run, family, kind in (("run", i, "rows"), ("back_run", j, "back")):
            first = shift(L[run][:, :, 0], at[f"{name}_{kind}"])
            out[run] = rows(jnp.stack([first, L[run][:, :, 1]], -1), family, 0)
            length = sizes[f"{name}_{run}"]
            out[f"{run}_k"] = lambda old, length=length: jnp.arange(length, dtype=jnp.int32)
        return out

    a = arrays["lj"]
    if "idx" in a:
        lj = {
            **in_rows(a, "half", "atom", "atom"),
            "type": rows(a["type"], "atom", 0),
            "charges": rows(a["charges"], "atom", 0.0),
        }
    else:
        per_pair = lambda x: rows(x[:, 0], "half", lead=True)
        lj = {
            "ei": rows(shift(a["ei"], at["atom"]), "half", pad_atom("half")),
            "ej": rows(shift(a["ej"], at["atom"]), "half", pad_atom("half", 1)),
            "lj_bpl": rows(small(a["lj_bpl"]), "half", _SEP),
            "el_bpl": rows(small(a["el_bpl"]), "half", _SEP),
            "ip": {f: per_pair(v) for f, v in a["ip"].items()},
            "jp": {f: per_pair(v) for f, v in a["jp"].items()},
            "qi": per_pair(a["qi"]),
            "qj": per_pair(a["qj"]),
            "structure": chunks("half"),
        }

    def lk_list(L, family):
        side = lambda s, k: {
            "idx": rows(shift(L[s]["idx"], at["atom"]), family, pad_atom(family, k))
        }
        return {
            "i": side("i", 0),
            "j": side("j", 1),
            "bpl": rows(small(L["bpl"]), family, _SEP),
            "structure": chunks(family),
        }

    def lk_atom(field):
        """A type parameter of lk_ball per atom, from the parameters list A
        holds for the two atoms of every pair. The pairs of list B are
        among those of A. An atom in no pair, a padding atom among them,
        has the parameter of the first atom of the call."""
        L = arrays["lk"]["A"]
        sides = [s for s in "ij" if f"{s}_{field}" in L["prm"]]

        def leaf(old):
            if old is None:
                value = L["prm"][f"{sides[0]}_{field}"][call["first"], 0]
                old = jnp.broadcast_to(value, (sizes["atom"],))
            k = jnp.arange(L["bpl"].shape[1], dtype=jnp.int32)
            listed = k[None, :] < at["n_lk_a"][:, None]
            for s in sides:
                atom = jnp.where(listed, shift(L[s]["idx"], at["atom"]), sizes["atom"])
                values = L["prm"][f"{s}_{field}"]
                old = old.at[atom.reshape(-1)].set(values.reshape(-1), mode="drop")
            return old

        return leaf

    # A padding row of the polar atoms places water sites that nothing
    # reads. Its reverse pass still adds a zero to each of its atoms, and an
    # accelerator adds to one address in turn, so the padding rows are
    # spread: each sits on a padding atom of one of the structures and has
    # the hydrogens and the bases of a polar atom of the first structure.
    polar_row = lambda: jnp.arange(sizes["polar"], dtype=jnp.int32)

    def repeated(x):
        first = call["first"]
        fill = lambda: x[first][polar_row() % jnp.maximum(at["n_polar"][first], 1)]
        return rows(x, "polar", fill)

    def padding_atom():
        n = call["pad"].shape[0]
        return call["pad"][polar_row() % n] + (polar_row() // n) % len(_PAD_XYZ)

    pol = arrays["lk"]["polar"]
    moved = ("H", "B", "B0")
    polar = {f: repeated(v) for f, v in pol.items() if f not in (*moved, "idx", "row")}
    polar.update({f: repeated(shift(pol[f], at["atom"])) for f in moved})
    polar["idx"] = rows(shift(pol["idx"], at["atom"]), "polar", padding_atom)
    # the row past the last one moves past the rows of the call
    row = jnp.where(
        pol["row"] == pol["idx"].shape[1], sizes["polar"], shift(pol["row"], at["polar"])
    )
    polar["row"] = rows(row, "atom", sizes["polar"])
    A, B = arrays["lk"]["A"], arrays["lk"]["B"]
    if "idx" in A:
        lk = {"A": in_rows(A, "lk_a", "polar", "atom"), "B": in_rows(B, "lk_b", "polar", "polar")}
        lk["type"] = lj["type"]
    else:
        lk = {"A": lk_list(A, "lk_a"), "B": lk_list(B, "lk_b")}
        fields = sorted({name[2:] for name in A["prm"]})
        lk["atom"] = {field: lk_atom(field) for field in fields}
    lk["polar"] = polar

    a, t = arrays["hb"], arrays["hb"]["atoms"]
    five = lambda: pad_atom("hb")()[:, None] + jnp.arange(5, dtype=jnp.int32)
    atoms = {"idx": rows(shift(t["idx"], at["atom"]), "hb", five)}
    if "tab" in t:
        atoms.update(table(t, "hb_rows", "hb_width", 5 * at["hb"]))
    # a padding edge is switched off through its separation
    hb = {f: rows(v, "hb", 0 if f == "edge_cp_sep" else None) for f, v in a.items() if f != "atoms"}
    hb.update(atoms=atoms, structure=chunks("hb"))

    b = rest["bonded"]
    per = lambda x, family, fill=None: rows(x[:, 0], family, fill, lead=True)
    bonded = {"slot": lambda old: jnp.arange(sizes["slot"], dtype=jnp.int32)}
    if "cart" in b:
        bonded["cart"] = {name: per(x, name, 0.0) for name, x in b["cart"].items()}
    if "gen" in b:
        bonded["gen"] = {
            name: per(x, "inter_torsion" if name == "inter_torsion" else "block", 0.0)
            for name, x in b["gen"].items()
        }
    if "bb" in b:
        fills = {"rama": -1, "omega": -1, "mirror": 1.0}
        bonded["bb"] = {name: per(x, "block", fills[name]) for name, x in b["bb"].items()}
    if "dun" in b:
        bonded["dun"] = {
            name: per(x, "block", False if name == "real" else None) for name, x in b["dun"].items()
        }
    if "dis" in b:
        bonded["dis"] = {name: per(x, "cys", 1.0) for name, x in b["dis"].items()}
    if "ref" in b:
        bonded["ref"] = rows(b["ref"], "slot", 0.0)

    sections = _sections(b, pose.block_type_ind.shape[2])
    flat_start, total = [], 0
    for family, lead, _, _, tail in sections:
        flat_start.append(total)
        total += lead * sizes[family] * tail

    def index(old):
        """The flat index of the call: every list of it takes the rows of
        its family, an atom at a time."""
        parts = []
        for (family, lead, start, n, tail), first in zip(sections, flat_start):
            x = b["idx"][:, 0, start : start + lead * n * tail].reshape(n_stack, lead, n, tail)
            x = jnp.where(x >= 0, shift(x, at["atom"]), x)
            size = sizes[family]
            if old is None:
                base = jnp.full((lead, size, tail), -1, x.dtype)
            else:
                base = old[0, first : first + lead * size * tail].reshape(lead, size, tail)
            runs = [_put(base[k], x[:, k], at[family], at["n_" + family]) for k in range(lead)]
            parts.append(jnp.stack(runs).reshape(-1))
        # no list under a score function without bonded terms
        return jnp.concatenate(parts or [b["idx"][0, 0]])[None]

    bonded["idx"] = index
    if "tab" in b:
        tab = b["tab"]["rows"][:, 0]  # [S, R, width] positions of the flat index
        moved = tab
        for (family, lead, start, n, tail), first in zip(sections, flat_start):
            q = tab - start
            run = q // max(n * tail, 1)
            there = first + q + (run * (sizes[family] - n) + wide(at[family], tab)) * tail
            moved = jnp.where((q >= 0) & (q < lead * n * tail), there, moved)
        run = b["tab"]["run"][:, 0]
        run = jnp.stack([shift(run[:, :, 0], at["bonded_rows"]), run[:, :, 1]], -1)
        bonded["tab"] = {
            "rows": rows(moved, "bonded_rows", -1, lead=True),
            "run": rows(run, "atom", 0, lead=True),
            "run_k": lambda old: jnp.arange(sizes["bonded_run"], dtype=jnp.int32)[None],
        }

    leaves = {"bonded": bonded, "pair": {"lj": lj, "lk": lk, "hb": hb}}
    if flat is None:
        return jax.tree.map(lambda leaf: leaf(None), leaves)
    return jax.tree.map(lambda leaf, old: leaf(old), leaves, flat)


@jax.custom_vjp
def _per_structure(values, parts):
    """``values`` ``[T, chunks]`` summed into structures, ``[T, size]``.

    ``parts`` holds the runs of chunks of the structures ``run [size, 2]``
    with the counter ``k`` (:func:`~jtmol.score.common.take.run_sums`) and
    the structure every chunk belongs to, ``owner [chunks]``."""
    return take.run_sums([values], parts["run"], parts["k"])[0]


_per_structure.defvjp(
    lambda values, parts: (_per_structure(values, parts), parts["owner"]),
    lambda owner, ct: (ct[:, owner], None),
)


def _compiled(engine) -> tuple:
    """``(energy, value_and_grad)`` of ``engine`` over the lists of a call.

    Both take ``(layout, arrays, weights, coords)``: ``layout, arrays`` are
    the lists :func:`_place` made of the structures of the call, with the
    chunks and the slots of every structure under ``"parts"``, packed
    by :func:`~jtmol.nonbonded.full_score._pack`, and ``coords`` ``[n, 3]``
    the atoms of the call. The energies come per structure, ``[size]``, and
    the gradient is that of their sum. A call with terms that are neither
    pair terms nor those of :mod:`jtmol.nonbonded.bonded` is one stack of
    structures of one size: those terms run under ``jax.vmap`` over the
    stack, whose leaves the call holds under ``"stack"``. The functions are
    kept on the engine, so they live exactly as long as its other compiled
    functions.
    """
    if not hasattr(engine, "batched"):

        def energy(layout, arrays, weights, coords):
            flat = _unpack(layout, arrays)
            size, rest_def, is_shared, cell = layout.extra
            parts = flat["parts"]
            weight = dict(zip(engine.types, weights))
            lj, lk, hb = engine.pair_folded(flat["pair"], coords, weight)
            n_a = flat["pair"]["lk"]["A"]["structure"].shape[0]
            chunks = {"lj": lj, "lk_a": lk[:n_a], "lk_b": lk[n_a:]}
            total = sum(_per_structure(x[None], parts[name])[0] for name, x in chunks.items())
            if ScoreType.hbond in weight:
                total = total + weight[ScoreType.hbond] * _per_structure(hb[None], parts["hb"])[0]
            rest = engine.bonded(flat["bonded"], coords[None])
            if rest_def is not None:
                shared, stacked = flat["stack"]

                def one(row, c):
                    common, own = iter(shared), iter(row)
                    leaves = [next(common) if s else next(own) for s in is_shared]
                    pose, other = jax.tree.unflatten(rest_def, leaves)
                    return engine.rest_channels(pose, {"other": other}, c)

                stack = coords[: size * cell].reshape(size, 1, cell, 3)
                other = {st: v[:, 0] for st, v in jax.vmap(one)(stacked, stack).items()}
                total = total + sum(weight[st] * other[st] for st in engine.types if st in other)
            # the score types of one precision are summed by one reduction
            types = [st for st in engine.types if st in rest]
            for dtype in sorted({rest[st].dtype for st in types}, key=str):
                group = [st for st in types if rest[st].dtype == dtype]
                summed = _per_structure(jnp.stack([rest[st] for st in group]), parts["slot"])
                total = total + sum(weight[st] * summed[k] for k, st in enumerate(group))
            return total

        def value_and_grad(layout, arrays, weights, coords):
            def summed(c):
                per_structure = energy(layout, arrays, weights, c)
                return jnp.sum(per_structure), per_structure

            def run(c):
                (_, per_structure), grad = jax.value_and_grad(summed, has_aux=True)(c)
                return per_structure, grad

            return results_apart(run, coords, weights, (layout.extra[0],), coords.size)

        def named(kind, fn):
            def stored(layout, arrays, *rest):
                # with terms that have a compiled form per structure, the
                # layout holds static data of their poses
                alone = layout.extra[1] is None
                what = engine.describe((kind, layout.extra), {"other": not alone})
                name = _described(layout, what)
                run = lambda arrays, *rest: fn(layout, arrays, *rest)
                return cache.stored(run, lambda *_: name)(arrays, *rest)

            return stored

        engine.batched = (
            energy_program(named("batch_energy", energy), _coords_of, grad=False, static_argnums=0),
            energy_program(
                named("batch_value_and_grad", value_and_grad), _coords_of, static_argnums=0
            ),
        )
    return engine.batched


def _step_size(n_pad: int, batch_atoms: int) -> int:
    """Structures of ``n_pad`` padded atoms the compiled setup takes in one
    call, a power of two, for a batch of ``batch_atoms`` padded atoms.

    A CPU bounds the atom pairs a call tests at once. On an accelerator a
    call costs milliseconds before it does any work, so the calls are as
    large as the device memory allows: the stack a call builds is held
    beside the lists of the batch until they have taken it, and it stays
    below an eighth of the atoms of the batch, or 65,536 atoms for a small
    batch.
    """
    if jax.default_backend() == "cpu":
        most = 2**25 // n_pad**2
    else:
        most = min(2**30 // n_pad**2, max(2**16, batch_atoms // 8) // n_pad)
    return 1 << max(0, most.bit_length() - 1)


def _setup_program(engine) -> Any:
    """The compiled setup of ``engine``.

    ``program(layout, arrays, rows, reach)`` builds the arguments of the
    energy for the structures ``rows``. It returns their leaves, each with a
    leading structure axis, and one array ``[S, 1 + families]`` for the
    host: whether a structure overflowed, then the rows it fills in every
    list (:func:`_count`). ``layout, arrays`` are ``(tables, leaves)``
    packed by :func:`~jtmol.nonbonded.full_score._pack` with ``static`` as
    the data of the layout: the tables of the palette, and the leaves of a
    structure set up on the host, flattened to the tree in ``static``. They
    are some three hundred arrays, which a call would pay for one by one.
    The third result is a :class:`_Note` of ``(shared, families)``: the marks
    of the leaves every structure shares, which the program leaves out of
    its result, and the families of the counts.
    """
    if not hasattr(engine, "device_setup"):

        def build(layout, arrays, rows, reach):
            notes = []
            static = layout.extra
            treedef, caps, sizes, with_tables = static
            tables, leaves = _unpack(layout, arrays)
            template = jax.tree.unflatten(treedef, leaves)

            def one(row):
                made, overflow = device_setup.structure(
                    engine.rest.terms, tables, template, row, reach, dict(caps), sizes, with_tables
                )
                if jax.tree.structure(made) != treedef:
                    raise ValueError("the compiled setup lays its arrays out differently")
                count = _count(made)
                made = jax.tree.leaves(made)
                # A leaf the setup did not replace is one every structure shares.
                notes[:] = [tuple(x is old for x, old in zip(made, leaves)), tuple(count)]
                info = jnp.stack([jnp.asarray(x, jnp.int32) for x in (overflow, *count.values())])
                return [x for x, old in zip(made, leaves) if x is not old], info

            made, info = jax.vmap(one)(rows)
            return made, info, _Note(tuple(notes))

        def stored(layout, *args):
            treedef, *rest = layout.extra
            kind = ("batch_setup", cache.structure(treedef), rest)
            what = None if kind[1] is None else engine.describe(kind, {"other": {}})
            name = _described(layout, what)
            return cache.stored(partial(build, layout), lambda *_: name)(*args)

        engine.device_setup = jax.jit(stored, static_argnums=0)
    return engine.device_setup


@jax.tree_util.register_static
@dataclasses.dataclass(frozen=True)
class _Note:
    """Data a compiled function returns that is known once it is traced."""

    value: tuple


def _marks(treedef):
    """The tree of ``treedef`` with the position of every leaf in its place.
    The positions are arrays, because a data class of the tree counts a field
    that holds anything else as static data and not as a leaf."""
    return jax.tree.unflatten(treedef, [np.asarray(k) for k in range(treedef.num_leaves)])


def _pair_tables(treedef) -> list:
    """Positions of the tables of pair constants among the leaves of a tree
    ``(pose stack, state of the other terms, arrays)``."""
    arrays = _marks(treedef)[2]
    return [int(arrays[group]["pairs"]) for group in ("lj", "lk") if "pairs" in arrays[group]]


def _padded_rows(poses: Sequence[Any], layout: dict) -> dict:
    """The structures as arrays padded to the sizes in ``layout``, one row each."""
    n_pad, n_blocks, n_conn = layout["n_pad"], layout["n_blocks"], layout["n_conn"]
    n = len(poses)
    rows = {
        "refs": np.zeros((n, 1, n_pad, 3), layout["dtype"]),
        "n_real": np.asarray([p.coords.shape[1] for p in poses], np.int32),
        "block_type_ind": np.full((n, n_blocks), -1, np.int32),
        "block_coord_offset": np.zeros((n, n_blocks), np.int32),
        "connections": np.full((n, n_blocks, n_conn, 2), -1, np.int32),
    }
    for k, p in enumerate(poses):
        atoms, blocks = rows["n_real"][k], p.block_type_ind.shape[1]
        rows["refs"][k, 0, :atoms] = np.asarray(p.coords)[0]
        rows["refs"][k, 0, atoms : atoms + len(_PAD_XYZ)] = _PAD_XYZ
        rows["block_type_ind"][k, :blocks] = np.asarray(p.block_type_ind)[0]
        rows["block_coord_offset"][k, :blocks] = np.asarray(p.block_coord_offset)[0]
        rows["connections"][k, :blocks] = np.asarray(p.inter_residue_connections)[0]
    return rows


def _widths(tree) -> dict:
    """Columns of every gather table, and the longest run of rows of every
    list in rows, of the arrays ``tree`` of a structure or of a stack."""
    _, rest, arrays = tree
    out = {}
    if "tab" in arrays["hb"]["atoms"]:
        out["hb_width"] = arrays["hb"]["atoms"]["tab"].shape[-1]
    if "tab" in rest["bonded"]:
        out["bonded_run"] = rest["bonded"]["tab"]["run_k"].shape[-1]
    lists = {"half": arrays["lj"], "lk_a": arrays["lk"]["A"], "lk_b": arrays["lk"]["B"]}
    for name, L in lists.items():
        if "idx" in L:
            out.update({f"{name}_{run}": L[f"{run}_k"].shape[-1] for run in ("run", "back_run")})
    return out


def _layout(first) -> dict:
    """What the compiled setup takes from a structure set up on the host
    (``build`` of :class:`BatchScorer`): the tree of its arrays, the arrays
    themselves and their padded sizes."""
    treedef, leaves, _, _, scorer = first
    pose = scorer.args[0]
    n_pad = pose.coords.shape[1]
    cap = _cap(n_pad, 0)
    return {
        "treedef": treedef, "leaves": leaves,
        "n_pad": n_pad, "n_blocks": pose.block_type_ind.shape[1],
        "n_conn": pose.inter_residue_connections.shape[2],
        "dtype": np.asarray(scorer.list_range[0]).dtype,
        "static": (
            treedef, tuple(sorted(scorer.sizes.items())),
            (n_pad, cap("don", 0), cap("acc", 0)), "idx" in scorer.args[2]["lj"],
        ),
        "reach": list_reach(scorer._dense, STATIC_SKIN),
        "widths": _widths(jax.tree.unflatten(treedef, leaves)),
        # the palette of the structure, so that its id in the key stays its own
        "palette": pose.packed_block_types,
    }  # fmt: skip


def _deal(atoms: Sequence[int], max_atoms: int) -> list:
    """Structures of ``atoms`` atoms dealt into the fewest calls of at most
    ``max_atoms`` atoms: the positions of the structures of each call. The
    structures go around the calls from the largest down, so the calls come
    out alike and share one compiled program. On a CPU with several threads
    they are dealt into more calls, for the threads to run side by side."""
    order = sorted(range(len(atoms)), key=lambda t: -atoms[t])
    workers = full_score._WORKERS if jax.default_backend() == "cpu" else 1
    if len(atoms) > 1 and workers > 1:
        # A compiled call on a CPU keeps to a few cores, and calls run side
        # by side on threads. Every call has the shape of the largest, and
        # its padding costs time in proportion: a call has room for the
        # largest structure, or for a thread's share of a batch of many small
        # ones, and each structure goes into the first call with room left
        # for it.
        room = max(max(atoms), -(-sum(atoms) // workers))
        if _grid(room) <= max_atoms:
            calls, left = [], []
            for t in order:
                k = next((k for k, free in enumerate(left) if atoms[t] <= free), len(calls))
                if k == len(calls):
                    calls.append([])
                    left.append(room)
                calls[k].append(t)
                left[k] -= atoms[t]
            return [sorted(call) for call in calls]
    fewest = min(len(atoms), max(1, -(-sum(atoms) // max_atoms)))
    for n_calls in range(fewest, len(atoms) + 1):
        dealt = [sorted(order[c::n_calls]) for c in range(n_calls)]
        if _grid(max(sum(atoms[t] for t in call) for call in dealt)) <= max_atoms:
            break
    return dealt


def _taken(count: dict) -> dict:
    """Rows every structure takes in the lists of a call, by family, from
    the rows ``count`` it fills: whole chunks of a pair list, and of every
    bonded list the slots its longest list needs."""
    slots = np.ones(len(count["atom"]), np.int64)
    for name, per_slot in _PER_SLOT.items():
        if name in count:
            slots = np.maximum(slots, -(-count[name] // per_slot))
    taken = dict(count)
    for name, chunk in _chunks_of("half_rows" in count).items():
        taken[name] = -(-count[name] // chunk) * chunk
    for name, per_slot in _PER_SLOT.items():
        if name in count:
            taken[name] = slots * per_slot
    return taken


def _pair_leaves(pair: dict) -> dict:
    """The leaves of the pair lists in rows of a call whose length is that of
    a list, by list: where each is kept and its name there."""
    lists = {"half": pair["lj"], "lk_a": pair["lk"]["A"], "lk_b": pair["lk"]["B"]}
    out: dict = {"hb": [(pair["hb"]["atoms"], "idx")]}
    out["hb"] += [(pair["hb"], k) for k in pair["hb"] if k not in ("atoms", "structure")]
    for name, L in lists.items():
        out[f"{name}_rows"] = [(L, "idx"), (L, "atom")]
        out[f"{name}_back"] = [(L, "back"), (L, "back_atom")]
    return out


@partial(jax.jit, static_argnums=0)
def _cut(lengths: tuple, leaves: list):
    """The arrays ``leaves`` cut to ``lengths``."""
    return [x[:length] for x, length in zip(leaves, lengths)]


class BatchScorer:
    """Energies and gradients of a fixed set of structures at the coordinates
    they were built from. Build it with :func:`batch_scorer`.

    ``calls`` lists ``(n_atoms, size, members)`` per compiled call: its
    padded atom count, the number of energies it returns and the indices of
    the structures it scores, in the order of their energies. ``starts``
    holds, per call, the first atom of each member among the atoms of the
    call.
    """

    def __init__(self, poses: Sequence[Any], sfxn: ScoreFunction, max_atoms: int):
        self._engine = _engine(sfxn)
        self._n_atoms = [int(p.coords.shape[1]) for p in poses]
        self._dtypes = [p.coords.dtype for p in poses]
        # The energy of the structures no call scores: zero without atoms or
        # without weights, and NaN with a coordinate that is not finite,
        # where there are no lists.
        self._unscored = np.zeros(len(poses))
        called = []
        for i, pose in enumerate(poses):
            if not self._n_atoms[i] or not self._engine.types:
                continue
            if np.isfinite(np.asarray(pose.coords)).all():
                called.append(i)
            else:
                self._unscored[i] = np.nan
        cells = [bucket(self._n_atoms[i] + len(_PAD_XYZ)) for i in called]

        device, host = jax.devices()[0], jax.devices("cpu")[0]

        def build(i, cell, where):
            # The setup of a structure makes about two hundred small arrays,
            # each a transfer of its own if they go to an accelerator. The
            # stacks below go there in one piece, so the setup keeps its
            # arrays in host memory. The scorer is asked about these
            # coordinates only, so its lists need no skin.
            with jax.default_device(where):
                scorer = fast_scorer(poses[i], sfxn=sfxn, n_pad=cell, skin=STATIC_SKIN)
            pose, rest_state, arrays = scorer.args[:3]
            # The energy does not read the bond separations between blocks.
            # That array grows with the square of the block count, 9 MB for
            # 370 residues.
            pose = pose.replace(inter_block_bondsep=None)
            leaves, treedef = jax.tree.flatten((pose, rest_state, arrays))
            return treedef, leaves, np.asarray(scorer._padded_ref), scorer.args[3], scorer

        placed: dict = {}

        def on_device(x):
            # One copy per shared array, whatever number of stacks reads it.
            # The entry keeps x alive, so its id stays its own.
            if id(x) not in placed:
                placed[id(x)] = (x, jax.device_put(x, device))
            return placed[id(x)][1]

        self._stacks: list = []
        self.calls, self.starts, self._calls = [], [], []
        weights = [sfxn.weights[st] for st in self._engine.types]
        if not called:
            return
        self._weights = jax.device_put(np.asarray(weights, dtype=self._dtypes[called[0]]))
        # The layouts of the structures set up on the host for the compiled
        # setup, kept with the compiled energy: the next batch with a
        # structure of the same size cell builds all of its structures in
        # the compiled call.
        layouts = self._engine.__dict__.setdefault("batch_layouts", {})
        by_cell: dict = {}
        on_cpu = jax.default_backend() == "cpu"
        stack_cost = _CALL_ATOMS if on_cpu else _CALL_ATOMS_LAUNCHED
        for cell, members in _chunks(cells, max_atoms, stack_cost):
            by_cell.setdefault(cell, []).extend(called[m] for m in members)
        work = []
        for cell, members in by_cell.items():
            served = self._served(members, poses)
            first = layout = None
            if served:
                lead = poses[served[0]]
                key = (id(lead.packed_block_types), cell, lead.coords.dtype, take.use_tables())
                with _ENGINE_LOCK:
                    layout = layouts.pop(key, None)
                if layout is None:
                    # The one structure set up on the device, which leaves
                    # the tables every structure shares where the compiled
                    # calls need them.
                    first = build(served[0], cell, device)
                    # A structure without a hydrogen bond in range has no
                    # list of them, and gives the others no length for theirs.
                    layout = _layout(first) if "hb" in first[4].sizes else None
                if layout is not None:
                    with _ENGINE_LOCK:
                        layouts[key] = layout  # most recently used last
                        if len(layouts) > 16:
                            del layouts[next(iter(layouts))]
            fits = [
                i
                for i in served
                if layout is not None
                and poses[i].block_type_ind.shape[1] <= layout["n_blocks"]
                and poses[i].inter_residue_connections.shape[2] == layout["n_conn"]
            ]
            work.append((cell, members, served, first, layout, fits))

        # Lists read through gather tables need no order, so the structures
        # the compiled setup serves go into the lists of their calls as they
        # are built.
        done: set = set()
        cells = [(layout, fits) for *_, layout, fits in work if fits]
        self._setup_atoms = sum(layout["n_pad"] * len(fits) for layout, fits in cells)
        if cells and take.use_tables():
            done = self._streamed(cells, poses, max_atoms, on_device)
        for cell, members, served, first, layout, fits in work:
            if fits and not done:
                done |= set(self._stack_built_on_device(layout, fits, poses, on_device))
        for cell, members, served, first, layout, fits in work:
            left = [i for i in members if i not in done]
            built = [
                first if first is not None and i == served[0] else build(i, cell, host)
                for i in left
            ]
            # A structure whose lists outgrow the sizes of its cell has
            # larger arrays. Stacks hold equal shapes, so it gets its own.
            by_shape: dict = {}
            for i, (treedef, leaves, ref, _, _) in zip(left, built):
                # The structures of a stack share a table of pair constants.
                pairs = tuple(id(leaves[k]) for k in _pair_tables(treedef))
                key = (treedef, tuple((x.shape, x.dtype) for x in leaves), pairs)
                by_shape.setdefault(key, []).append((i, leaves, ref))
            for (treedef, _, _), rows in by_shape.items():
                # Copies of the first structure fill the stack to a power of
                # two, so that stacks of any size share the compiled
                # programs that read them.
                n_real = len(rows)
                size = 1 << (n_real - 1).bit_length()
                rows = rows + [rows[0]] * (size - n_real)
                columns = list(zip(*(leaves for _, leaves, _ in rows)))
                # An array that is one object in every structure is a table
                # of the database, 100 MB in all. It is passed once and not
                # stacked. The other arrays are stacked on the host:
                # stacking on the device compiles for every new shape.
                rest = _marks(treedef)[1]
                tables = set(map(int, jax.tree.leaves((rest["bonded"]["tables"], rest["other"]))))
                tables.update(_pair_tables(treedef))
                shared = tuple(
                    k in tables and all(x is c[0] for x in c) for k, c in enumerate(columns)
                )
                stacked = [
                    np.stack([np.asarray(x) for x in c]) for c, s in zip(columns, shared) if not s
                ]
                self._add(
                    {
                        "layout": (treedef, shared),
                        "shared": [on_device(c[0]) for c, s in zip(columns, shared) if s],
                        "build": lambda stacked=stacked: [jax.device_put(x) for x in stacked],
                        "refs": np.stack([ref for _, _, ref in rows]),
                        "rows": [i for i, _, _ in rows],
                        "scored": np.arange(size) < n_real,
                    }
                )
        self._assemble(max_atoms)

    def _served(self, members, poses) -> list:
        """The ``members`` the compiled setup can serve together: structures
        of plain block types that share a palette and a precision."""
        pbt = poses[members[0]].packed_block_types
        plain = device_setup.plain_block_types(self._engine, pbt)
        if plain is None:
            return []

        def is_plain(pose):
            bti = np.asarray(pose.block_type_ind)
            return pose.packed_block_types is pbt and bool(plain[bti[bti >= 0]].all())

        served = [
            i
            for i in members
            if poses[i].constraint_set is None
            and poses[i].coords.shape[1] + len(_PAD_XYZ) <= device_setup.MAX_ATOMS
            and is_plain(poses[i])
        ]
        return [i for i in served if poses[i].coords.dtype == poses[served[0]].coords.dtype]

    def _steps(self, layout: dict, fits, poses, on_device):
        """The calls of the compiled setup that build the structures ``fits``
        of one size cell, whose :func:`_layout` is ``layout``.

        Yields per call ``(stack, made, count)``: the stack as :meth:`_add`
        takes it, its arrays, and per structure the rows it fills in every
        list (:func:`_count`), zero for a structure the call did not build:
        a copy that fills the call, or one whose lists overflow.
        """
        engine, leaves, static = self._engine, layout["leaves"], layout["static"]
        pbt, n_pad = layout["palette"], layout["n_pad"]
        rows = _padded_rows([poses[i] for i in fits], layout)
        rows["bond"], bonds = device_setup.bond_numbers(
            pbt, rows["block_type_ind"], rows["connections"]
        )
        tables = {
            "pair": device_setup.palette_tables(pbt, engine.param_db),
            "rest": device_setup.rest_tables(engine, pbt, bonds),
        }
        reach = layout["reach"]
        # The setup takes the structures in calls of one size, the last one
        # filled with copies of the first structure, so that a batch of any
        # size runs one compiled program. Each call makes a stack.
        step = min(_step_size(n_pad, self._setup_atoms), 1 << (len(fits) - 1).bit_length())
        program = _setup_program(engine)
        packed = _pack((tables, leaves), engine.layouts, static)
        common = None
        for start in range(0, len(fits), step):
            at = np.arange(start, start + step)
            scored = at < len(fits)
            at[~scored] = 0
            build = lambda at=at: program(*packed, {k: x[at] for k, x in rows.items()}, reach)
            made, info, note = build()
            info = np.asarray(info)
            overflowed = bool(info[scored, 0].any())
            scored &= info[:, 0] == 0
            shared, families = note.value
            if common is None:
                common = [on_device(x) for x, s in zip(leaves, shared) if s]
            stack = {
                "layout": (layout["treedef"], shared),
                "shared": common,
                "build": lambda build=build: build()[0],
                "refs": rows["refs"][at],
                "rows": [fits[k] for k in at],
                "scored": scored,
                "overflowed": overflowed,
                "other": False,
                "widths": layout["widths"],
            }
            yield stack, made, dict(zip(families, (info[:, 1:] * scored[:, None]).T))

    def _stack_built_on_device(self, layout: dict, fits, poses, on_device) -> list:
        """Add the stacks of the structures ``fits`` built by the compiled
        setup and return those they hold. ``layout`` is :func:`_layout` of a
        structure of their size cell."""
        done = []
        for stack, made, count in self._steps(layout, fits, poses, on_device):
            if stack["scored"].any():
                self._add(stack, made, count)
                done += [i for i, scored in zip(stack["rows"], stack["scored"]) if scored]
        return done

    def _add(self, stack: dict, own=None, count=None) -> None:
        """Keep ``stack`` for :meth:`_assemble`, with what that needs of its
        arrays ``own`` to lay out the calls: the rows its structures fill
        in every list, ``count``, and the widths of its tables.

        An accelerator does not keep the arrays themselves.
        ``stack["build"]`` makes them again when the lists of the calls take
        them, so that the device holds one stack at a time beside those
        lists and not the stacks of the whole batch. A CPU keeps them: its
        setup is the larger cost there."""
        own = stack["build"]() if own is None else own
        if jax.default_backend() == "cpu":
            stack["build"] = lambda: own
        marks = _marks(stack["layout"][0])
        # Terms beside the pair terms and the bonded ones run over a stack
        # of one size, so their structures stay a call of their own, the
        # copies that fill the stack too.
        stack["other"] = bool(jax.tree.leaves(marks[1]["other"]))
        n_atoms = np.asarray(self._n_atoms)[stack["rows"]]
        stack["n_real"] = n_atoms * (stack["scored"] | stack["other"])
        if count is None:
            counted = np.asarray(_counts(stack["layout"], own))
            count = dict(zip(_COUNTED[stack["layout"]], counted.T))
        stack["count"] = count
        if "widths" not in stack:  # the compiled setup's stacks come with those of the layout
            stack["widths"] = _widths(_tree(stack["layout"], own))
        self._stacks.append(stack)

    def _streamed(self, cells, poses, max_atoms: int, on_device) -> set:
        """Build the structures the compiled setup serves, a call of the
        setup at a time, and write each stack into the lists of its calls
        before the next is built. Returns the structures scored that way.

        ``cells`` holds ``(layout, structures)`` per size cell. The calls
        and the atoms of every structure in them follow from the atom
        counts, so they are fixed before anything is built. The rows a
        structure fills in the other lists are known when its stack is, and
        it takes the rows that follow those of the stacks before it. The
        pair lists start at the length of a call whose pairs are as many as
        the size grid allows its atoms and are cut to the length they need
        at the end (:func:`_cut`). Should a structure overflow its cell or a
        list of a call, or two cells read different tables, nothing is kept
        and the result is empty: the caller then builds every stack before it
        lays out the calls.
        """
        n_pad = len(_PAD_XYZ)
        members = [i for _, fits in cells for i in fits]
        atoms = np.asarray(self._n_atoms)[members] + n_pad
        dealt = _deal(atoms.tolist(), max_atoms)
        call_of = np.zeros(len(members), np.int64)
        for c, call in enumerate(dealt):
            call_of[call] = c
        call_of = dict(zip(members, call_of.tolist()))
        n_atom = _grid(max(int(atoms[call].sum()) for call in dealt))
        size = max(1 << (len(call) - 1).bit_length() for call in dealt)
        sizes = _sizes(n_atom, n_atom, True)
        for layout, _ in cells:
            for name, width in layout["widths"].items():
                sizes[name] = max(sizes.get(name, 0), width)

        # per call: the structures in the order of their energies, the next
        # free row of every list, the first row every structure took, the
        # first padding atom of every structure and the coordinates
        order = [sorted(fits, key=lambda i: call_of[i]) for _, fits in cells]
        in_call = [
            [i for fits in order for i in fits if call_of[i] == c] for c in range(len(dealt))
        ]
        pads = []
        for call in in_call:
            n = np.asarray(self._n_atoms)[call]
            pads.append(np.cumsum(n + n_pad) - n_pad)
        free = [dict() for _ in dealt]
        started = [dict() for _ in dealt]
        coords = [np.zeros((n_atom, 3), cells[0][0]["dtype"]) for _ in dealt]
        flats = [None] * len(dealt)
        lead = names = shared = None
        for (layout, _), fits in zip(cells, order):
            for stack, made, count in self._steps(layout, fits, poses, on_device):
                rows = np.flatnonzero(stack["scored"])
                n_real = np.asarray(self._n_atoms)[stack["rows"]]
                if stack["overflowed"] or (count["reach"][rows] >= n_real[rows] + n_pad).any():
                    return set()
                # A call reads the tables of one of its stacks.
                ids = [id(x) for x in stack["shared"]]
                if shared is not None and ids != shared:
                    return set()
                shared = ids
                count = {name: x for name, x in count.items() if name != "reach"}
                count = {"atom": (n_real + n_pad) * stack["scored"], **count}
                count["slot"] = stack["scored"].astype(np.int64)
                taken = _taken(count)
                lead, names = stack, tuple(taken)
                static = (*stack["layout"], tuple(sorted(sizes.items())), names)
                calls = np.asarray([call_of[i] for i in stack["rows"]])
                for c in np.unique(calls[rows]).tolist():
                    mine = rows[calls[rows] == c]
                    at = np.zeros((len(names), 2, len(stack["rows"])), np.int32)
                    for k, name in enumerate(names):
                        start = (
                            free[c].get(name, 0) + np.cumsum(taken[name][mine]) - taken[name][mine]
                        )
                        free[c][name] = int(start[-1] + taken[name][mine][-1])
                        if free[c][name] > sizes[name]:
                            return set()
                        at[k, 0, mine], at[k, 1, mine] = start, count[name][mine]
                        started[c].setdefault(name, []).append(start)
                    for row, start in zip(mine, at[0, 0, mine]):
                        kept = n_real[row] + n_pad
                        coords[c][start : start + kept] = stack["refs"][row, 0, :kept]
                    # An array of its own per call: a compiled call may read
                    # it after it returns.
                    first = np.full((len(_PADDED) + 1, size), 2**30, np.int32)
                    first[:-1, 0] = 0
                    first[-1] = np.resize(pads[c], size)
                    flats[c] = _place(static, flats[c], made, at, (first, np.int32(mine[0])))

        # the pair lists at the length the fullest call needs
        pair_lists = (*_CHUNK_ROWS, *_BACK)
        n_pair = 32
        while any(
            free[c][name] > _sizes(n_atom, n_pair, True)[name]
            for c in range(len(dealt))
            for name in pair_lists
        ):
            n_pair = _grid(n_pair + 1)
        lengths = {name: _sizes(n_atom, n_pair, True)[name] for name in pair_lists}
        starts = [{name: np.concatenate(x) for name, x in call.items()} for call in started]
        longest = _longest(list(zip(starts, free)), True)
        for c, (flat, start) in enumerate(zip(flats, starts)):
            if any(lengths[name] < sizes[name] for name in pair_lists):
                leaves = [
                    (lengths[name], *leaf)
                    for name, group in _pair_leaves(flat["pair"]).items()
                    for leaf in group
                ]
                cut = _cut(tuple(n for n, _, _ in leaves), [L[k] for _, L, k in leaves])
                for (_, L, k), x in zip(leaves, cut):
                    L[k] = x
                lk = flat["pair"]["lk"]
                for L, name in (
                    (flat["pair"]["lj"], "half_rows"), (lk["A"], "lk_a_rows"),
                    (lk["B"], "lk_b_rows"), (flat["pair"]["hb"], "hb"),
                ):  # fmt: skip
                    n_chunks = lengths[name] // _CHUNK_ROWS[name]
                    L["structure"] = np.arange(n_chunks, dtype=np.int32)
            packed = self._packed(
                lead, flat, start, free[c], longest, {**sizes, **lengths}, size, coords[c]
            )
            self._calls.append(packed)
            self.calls.append((n_atom, size, in_call[c]))
            self.starts.append(start["atom"].tolist())
        return set(members)

    def _assemble(self, max_atoms: int) -> None:
        """Deal the structures of the stacks into calls and write the lists
        of every call (:func:`_place`). The stacks are dropped."""
        groups: dict = {}
        for k, stack in enumerate(self._stacks):
            key = (
                stack["layout"],
                tuple(id(x) for x in stack["shared"]),
                stack["refs"].dtype.str,
                k if stack["other"] else None,
            )
            groups.setdefault(key, []).append(k)

        for stacks in groups.values():
            lead = self._stacks[stacks[0]]
            if lead["other"]:
                dealt = [[(stacks[0], row) for row in range(len(lead["rows"]))]]
            else:
                members = [
                    (s, row)
                    for s in stacks
                    for row in np.flatnonzero(self._stacks[s]["scored"]).tolist()
                ]
                atoms = [int(self._stacks[s]["n_real"][row]) + len(_PAD_XYZ) for s, row in members]
                dealt = [[members[t] for t in call] for call in _deal(atoms, max_atoms)]
            plans = [self._plan(members, lead["other"]) for members in dealt]
            n_atom = max(plan["sizes"][0] for plan in plans)
            n_pair = max(plan["sizes"][1] for plan in plans)
            size = max(1 << (len(members) - 1).bit_length() for members in dealt)
            names = tuple(plans[0]["start"])
            sizes = _sizes(n_atom, n_pair, "half_rows" in names)
            for k in stacks:
                for name, width in self._stacks[k]["widths"].items():
                    sizes[name] = max(sizes.get(name, 0), width)
            flats = [None] * len(dealt)
            for k in stacks:
                stack = self._stacks[k]
                static = (*stack["layout"], tuple(sorted(sizes.items())), names)
                own = None
                for c, (members, plan) in enumerate(zip(dealt, plans)):
                    mine = [(t, row) for t, (s, row) in enumerate(members) if s == k]
                    if not mine:
                        continue
                    own = stack["build"]() if own is None else own
                    slots, rows = (np.asarray(x) for x in zip(*mine))
                    at = np.zeros((len(names), 2, len(stack["rows"])), np.int32)
                    for n, name in enumerate(names):
                        at[n, 0, rows] = plan["start"][name][slots]
                        at[n, 1, rows] = plan["count"][name][slots]
                    first = np.full((len(_PADDED) + 1, size), 2**30, np.int32)
                    for n, name in enumerate(_PADDED):
                        if name in plan["start"]:
                            first[n, : len(members)] = plan["start"][name]
                    first[-1] = np.resize(plan["pad"], size)
                    call = (first, np.int32(rows[0]))
                    flats[c] = _place(static, flats[c], own, at, call)
            longest = _longest([(p["start"], p["used"]) for p in plans], "half_rows" in names)
            for members, plan, flat in zip(dealt, plans, flats):
                start = plan["start"]
                coords = np.zeros((sizes["atom"], 3), lead["refs"].dtype)
                for t, (s, row) in enumerate(members):
                    n = plan["count"]["atom"][t]
                    coords[start["atom"][t] :][:n] = self._stacks[s]["refs"][row, 0, :n]
                self._calls.append(
                    self._packed(lead, flat, start, plan["used"], longest, sizes, size, coords)
                )
                scored = [
                    (self._stacks[s]["rows"][row], t)
                    for t, (s, row) in enumerate(members)
                    if self._stacks[s]["scored"][row]
                ]
                self.calls.append((n_atom, size, [i for i, _ in scored]))
                self.starts.append([int(start["atom"][t]) for _, t in scored])
        self._stacks = []

    def _plan(self, members, whole_cells: bool) -> dict:
        """Where the structures ``members`` of one call go in its lists.

        Returns, by family, the first row ``"start"`` and the number of rows
        ``"count"`` of every structure, its first padding atom ``"pad"``,
        and ``"sizes"``: the smallest atom count and pair-list count on the
        size grid whose lists (:func:`_sizes`) hold them all. A structure
        keeps its atoms and five padding atoms, or with ``whole_cells`` its
        size cell.
        """
        stacks = self._stacks
        counted = lambda name: np.asarray([stacks[s]["count"][name][row] for s, row in members])
        n_real = np.asarray([stacks[s]["n_real"][row] for s, row in members])
        cell = np.asarray([stacks[s]["refs"].shape[2] for s, _ in members])
        # A hydrogen bond of a structure the host set up can name an atom it
        # does not have and read the last atom of the size cell.
        whole = whole_cells | (counted("reach") >= n_real + len(_PAD_XYZ))
        count = {"atom": np.where(whole, cell, n_real + len(_PAD_XYZ))}
        names = [name for name in stacks[members[0][0]]["count"] if name != "reach"]
        count.update({name: counted(name) for name in names})
        count["slot"] = np.ones(len(members), np.int64)
        taken = _taken(count)
        total = {name: int(x.sum()) for name, x in taken.items()}
        holds = lambda sizes, names: all(total[name] <= sizes[name] for name in names)
        in_rows = "half_rows" in total
        pair_lists = [name for name in (*_chunks_of(in_rows), *_BACK) if name in total]
        on_atoms = [name for name in total if name not in pair_lists]
        n_atom = _grid(total["atom"])
        while not holds(_sizes(n_atom, 32, in_rows), on_atoms):
            n_atom = _grid(n_atom + 1)
        n_pair = 32
        while not holds(_sizes(n_atom, n_pair, in_rows), pair_lists):
            n_pair = _grid(n_pair + 1)
        start = {name: np.cumsum(x) - x for name, x in taken.items()}
        return {
            "start": start,
            "used": total,
            "count": count,
            "pad": start["atom"] + n_real,
            "sizes": (n_atom, n_pair),
        }

    def _packed(
        self, stack: dict, flat: dict, start: dict, used: dict, longest: dict, sizes: dict,
        size: int, coords,
    ):  # fmt: skip
        """``(layout, arrays, coords)`` of a call as the compiled energy
        takes them. ``stack`` is one of the stacks of the call, which all
        share its tables, ``start`` the first row of every structure by
        family, ``used`` the rows they take together, ``longest``
        :func:`_longest` of the calls and ``coords`` the atoms of the call."""
        treedef, shared = stack["layout"]
        marks = _marks(treedef)
        common = dict(zip((k for k, s in enumerate(shared) if s), stack["shared"]))
        pick = lambda tree: jax.tree.map(lambda k: common[int(k)], tree)
        flat["bonded"]["tables"] = pick(marks[1]["bonded"]["tables"])

        in_rows = "idx" in flat["pair"]["lj"]
        for group, k in zip(("lj", "lk"), _pair_tables(treedef)):
            flat["pair"][group]["pairs"] = common[k]
        flat["pair"] = self._engine.prepare(flat["pair"])
        # the chunks of the pair lists and the slots of every structure
        flat["parts"] = {}
        for part, (name, step) in zip(_PARTS, _steps_of(in_rows)):
            first = start[name] // step
            run = np.zeros((size, 2), np.int32)
            run[: len(first), 0] = first
            run[: len(first), 1] = np.diff(np.append(first, used[name] // step))
            n_chunks = sizes[name] // step
            owner = np.searchsorted(first, np.arange(n_chunks), side="right") - 1
            flat["parts"][part] = {
                "run": run,
                "k": np.arange(longest[name], dtype=np.int32),
                "owner": owner.astype(np.int32),
            }
        flat["parts"] = jax.tree.map(jax.device_put, flat["parts"])

        extra = (size, None, None, None)
        if stack["other"]:
            # what the terms outside the lists read, a row per structure
            pose, other = marks[0], marks[1]["other"]
            wanted, rest_def = jax.tree.flatten((pose, other))
            wanted = list(map(int, wanted))
            own = dict(zip((k for k, s in enumerate(shared) if not s), stack["build"]()))
            flat["stack"] = (
                [common[k] for k in wanted if shared[k]],
                [own[k] for k in wanted if not shared[k]],
            )
            extra = (size, rest_def, tuple(shared[k] for k in wanted), stack["refs"].shape[2])
        return _pack(flat, self._engine.layouts, extra) + (jax.device_put(coords),)

    def run(self, grad: bool = False) -> list:
        """Results of every compiled call, left on the device.

        One ``[size]`` energy array per entry of ``calls``, or with ``grad``
        a pair of it and the ``[n_atoms, 3]`` gradient at the atoms of the
        call. Energy ``k`` belongs to member ``k``, whose atoms begin at row
        ``starts[call][k]`` of the gradient.
        """
        fn = _compiled(self._engine)[int(grad)]
        run = lambda call: fn(call[0], call[1], self._weights, call[2])
        if jax.default_backend() == "cpu" and len(self._calls) > 1:
            done = lambda call: jax.block_until_ready(run(call))
            key = lambda call: (grad, call[0], call[2].shape)
            return full_score.side_by_side(done, self._calls, self._engine.started, key)
        return [run(call) for call in self._calls]

    def __call__(self) -> np.ndarray:
        """Weighted total energy of each structure, in the order given."""
        out = self._unscored.copy()
        for (_, _, members), energy in zip(self.calls, self.run()):
            out[members] = np.asarray(energy)[: len(members)]
        return out

    def value_and_grad(self) -> tuple[np.ndarray, list]:
        """Energies ``[n]`` and, per structure, the gradient of its energy
        with respect to its coordinates, ``[n_atoms, 3]`` in its own atom order."""
        out = self._unscored.copy()
        grads: list = [None] * len(self._n_atoms)
        # device_get copies the energies and the gradients at once
        results = jax.device_get(self.run(grad=True))
        for (_, _, members), starts, (energy, grad) in zip(self.calls, self.starts, results):
            out[members] = energy[: len(members)]
            for i, start in zip(members, starts):
                grads[i] = grad[start : start + self._n_atoms[i]]
        for i, grad in enumerate(grads):
            if grad is None:
                grads[i] = np.full((self._n_atoms[i], 3), self._unscored[i], self._dtypes[i])
        return out, grads


def batch_scorer(
    poses: Sequence[Any],
    sfxn: Optional[ScoreFunction] = None,
    *,
    max_atoms: int = 2**19,
) -> BatchScorer:
    """Build a scorer for several different structures.

    Parameters
    ----------
    poses
        Single-pose stacks, of any sizes. The energy and the gradient of one
        with a coordinate that is not finite are NaN.
    sfxn
        Source of the weights and the parameter database, as for
        :func:`~jtmol.nonbonded.full_score.fast_scorer`. Defaults to
        :func:`jtmol.beta2016_score_function`.
    max_atoms
        Largest number of padded atoms in one compiled call. It bounds the
        working memory of a call. A smaller value gives more calls of
        fewer structures.

    Returns
    -------
    BatchScorer
        Its energies and gradients equal those of ``fast_scorer`` on each
        structure alone, to floating-point reduction order. The results are
        numpy arrays on the host.
    """
    if sfxn is None:
        from jtmol.score import beta2016_score_function

        sfxn = beta2016_score_function()
    # what the setup makes is kept beyond a trace
    with jax.core.eval_context():
        return BatchScorer(poses, sfxn, max_atoms)
