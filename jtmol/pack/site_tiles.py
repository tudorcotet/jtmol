"""Atom-pair energies of rotamers, from tiles of atom sites.

Rotamers of a block share most of their atoms (all of the backbone, and
side-chain atoms up to the first chi that differs). Each distinct atom
position is a *site*; a site carries everything the atom-pair terms read of an
atom, so two atoms are one site only when no term can tell them apart.

The sites of a block are ordered along a space filling curve and cut into
tiles of a fixed number of sites. Pairs of tiles whose boxes are within the
cutoff are scored densely, every site of the one against every site of the
other. Such a table has one shape whatever the structure and is computed
without a list of atom pairs. The terms that concern few pairs of sites, for
waters and hydrogen bonds, are added to it pair by pair on a CPU, and tile
pair by tile pair on an accelerator.

Two blocks with tiles near each other are an *edge*. The energies of every
pair of rotamers on them are two sums over sites: over the sites of a rotamer
of the lower block for every site of the upper one, and over the sites of a
rotamer of the upper block. They are the dense blocks the annealer reads.

An edge is work for a *job*: some edges whose lists fit a set of padded
lengths. A job is one call of one compiled function. On a CPU the jobs run
side by side and work in pieces that fit a core's cache; an accelerator takes
much longer jobs and works on all of a list at once.
"""

from __future__ import annotations

import threading
from functools import partial
from types import SimpleNamespace
from typing import Any, Callable

import attr
import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse

from jtmol.nonbonded.fast import _lk_a, _lk_b, _sq
from jtmol.nonbonded.full_score import side_by_side
from jtmol.pack.padding import check_pair_energies, index_type, padded_size
from jtmol.pack.rotamer_scoring import _compiled_for, _expand, _identity, _links
from jtmol.score.common import distance
from jtmol.score.common.count_pair import MAX_COUNTPAIR_SEPARATION
from jtmol.score.common.take import settled
from jtmol.score.elec.potentials import elec_pair
from jtmol.score.hbond.potentials import hbond_pair_V
from jtmol.score.lk_ball.potentials import LK_BALL_DEFAULTS
from jtmol.score.ljlk.potentials import lj_atr_rep, lk_isotropic_pair
from jtmol.score.score_types import ScoreType
from jtmol.types import as_jnp

# What a site is to the terms, as bits: LK reads it, it is a polar atom or an
# occluder of lk_ball, a donor's hydrogen, an acceptor, and an occluder that
# takes part in a bridge.
_LK, _POLAR, _OCCLUDER, _DONOR_H, _ACCEPTOR, _BRIDGE = 1, 2, 4, 8, 16, 32

_LJLK = (
    "lj_radius", "lj_wdepth", "is_donor", "is_acceptor", "is_hydroxyl",
    "is_polarh", "lk_volume", "lk_dgfree", "lk_lambda", "is_carbon_lk",
)  # fmt: skip
_LJLK_FLAGS = ("is_donor", "is_acceptor", "is_hydroxyl", "is_polarh", "is_carbon_lk")
_LKBALL = (
    "lj_radius", "lk_dgfree", "lk_lambda", "lk_volume", "is_donor", "is_acceptor",
    "is_hydroxyl", "is_polarh", "is_carbon_lk", "is_polar", "is_occluder", "is_real",
)  # fmt: skip
# The channels of the atom-pair terms, in the order of their weights.
CHANNELS = (
    ScoreType.fa_ljatr, ScoreType.fa_ljrep, ScoreType.fa_lk, ScoreType.fa_elec,
    ScoreType.lk_ball_iso, ScoreType.lk_ball, ScoreType.lk_bridge,
    ScoreType.lk_bridge_uncpl, ScoreType.hbond,
)  # fmt: skip
TERMS = ("LJLKEnergyTerm", "ElecEnergyTerm", "LKBallEnergyTerm", "HBondEnergyTerm")

# Sites to a tile, rotamers to a piece of a row, and the pieces of a list a job
# works in (None: a whole list at once), on a CPU and on an accelerator.
# ``split`` are the bits that part the sites of a block into tiles of their
# own. With ``fine`` the lk_ball and hydrogen-bond lists are pairs of sites,
# otherwise they are pairs of tiles.
_CPU = SimpleNamespace(tile=8, row=8, pairs=16, single=256, rows=64, split=_LK, fine=True)
_DEVICE = SimpleNamespace(
    tile=16, row=16, pairs=None, single=None, rows=None, split=_LK | _POLAR | _DONOR_H, fine=False
)


def _layout():
    return _CPU if jax.default_backend() == "cpu" else _DEVICE


# --------------------------------------------------------------------------- #
# Energies of tiles.                                                           #
# --------------------------------------------------------------------------- #

# The rows of the table of parameters.
_FIELDS = (
    *(f"lj {f}" for f in _LJLK), "charge", *(f"lkb {f}" for f in _LKBALL),
    "donor type", "acceptor type", "atom", "type atoms",
)  # fmt: skip


class _Sites:
    """Sites of the compiled functions: ``m`` sites of each of ``n`` tiles, or
    single sites, as tiles of one. ``kinds`` says what is read of them."""

    def __init__(self, kinds, geometry, values, slot):
        self.fields = [f for kind in kinds for f in _READ[kind][1]]
        rows = max(_READ[kind][0] or geometry.shape[1] for kind in kinds)
        # Held as arrays: a CPU would read a site's parameters again for every
        # site it is paired with.
        self.geometry = settled(geometry[:, :rows])  # [n, k, m]
        self.values = settled(values(np.array([_FIELDS.index(f) for f in self.fields])))
        # The place of a site's block type among the types of its block.
        self.slot = slot  # [n, m]

    @classmethod
    def of_tiles(cls, t, tile, kinds):
        param = t["param"][tile]
        return cls(
            kinds,
            t["geometry"][tile],
            lambda f: t["params"][f[:, None, None], param],
            t["slot"][tile],
        )

    @classmethod
    def of_sites(cls, t, site, kinds):
        """The sites ``site[n, m]``."""
        tile, place = site // t["param"].shape[1], site % t["param"].shape[1]
        param = t["param"][tile, place]
        return cls(
            kinds,
            jnp.swapaxes(t["geometry"][tile, :, place], 1, 2),
            lambda f: t["params"][f[:, None, None], param],
            t["slot"][tile, place],
        )

    def value(self, name, expand):
        x = expand(self.values[self.fields.index(name)])
        return x > 0.5 if name in _BOOLEAN else x


# The rows of geometry (None: all of them) and the parameters a kind of energy reads.
_READ = {
    "main": (3, ("charge", *(f"lj {f}" for f in _LJLK[:6]))),
    "lk": (3, tuple(f"lj {f}" for f in _LJLK[6:])),
    "lk_ball": (None, tuple(f"lkb {f}" for f in _LKBALL)),
    "hbond": (9, ("donor type", "acceptor type")),
    "separation": (3, ("atom", "type atoms")),
}
_BOOLEAN = {f"lj {f}" for f in _LJLK_FLAGS}


def _u(x):
    return x[..., :, None]


def _v(x):
    return x[..., None, :]


def _dist(u, v):
    d2 = sum((_u(u.geometry[..., k, :]) - _v(v.geometry[..., k, :])) ** 2 for k in range(3))
    safe = d2 > 1e-6
    return jnp.where(safe, jnp.sqrt(jnp.where(safe, d2, 1.0)), 0.1)


def _main_energies(t, u, v, sep, weights, lk):
    """LJ, electrostatics and, with ``lk``, LK of every site of ``u`` with every
    site of ``v``. ``sep(k)`` is the bond separation in the term ``k``."""
    dist = _dist(u, v)
    total = jnp.zeros_like(dist)
    if "LJLKEnergyTerm" in t["terms"]:
        read = _LJLK if lk else _LJLK[:6]
        i = SimpleNamespace(**{f: u.value(f"lj {f}", _u) for f in read})
        j = SimpleNamespace(**{f: v.value(f"lj {f}", _v) for f in read})
        g = SimpleNamespace(**t["globals"]["LJLKEnergyTerm"])
        bonds = sep(0)
        cap = t["terms"]["LJLKEnergyTerm"].soft_core_rep_cap
        attractive, repulsive = lj_atr_rep(dist, bonds, i, j, g, soft_core_cap=cap)
        total = total + weights[0] * attractive + weights[1] * repulsive
        if lk:
            total = total + weights[2] * lk_isotropic_pair(dist, bonds, i, j, g)
    if "ElecEnergyTerm" in t["terms"]:
        g = SimpleNamespace(**t["globals"]["ElecEnergyTerm"])
        charges = u.value("charge", _u), v.value("charge", _v)
        total = total + weights[3] * elec_pair(dist, *charges, sep(1), g)
    return total


def _lk_ball_pairs(u, v, sep):
    """What the lk_ball functions read of the polar sites of ``u`` and the
    occluders of ``v``: distances, waters and parameters."""
    n_waters = (u.geometry.shape[-2] - 9) // 3

    def waters(side, expand):
        xyz = [
            [expand(side.geometry[..., 9 + 3 * w + k, :]) for k in range(3)]
            for w in range(n_waters)
        ]
        real = [~jnp.isnan(x[0]) for x in xyz]
        return [[jnp.where(on, x, 0.0) for x in w] for w, on in zip(xyz, real)], real

    names = (
        "lj_radius", "lk_dgfree", "lk_lambda", "lk_volume", "is_donor", "is_acceptor",
        "is_hydroxyl", "is_polarh", "is_carbon_lk",
    )  # fmt: skip
    params = {f"i_{f}": u.value(f"lkb {f}", _u) for f in names}
    params |= {f"j_{f}": v.value(f"lkb {f}", _v) for f in names}
    real = u.value("lkb is_real", _u) * v.value("lkb is_real", _v)
    gate = u.value("lkb is_polar", _u) * v.value("lkb is_occluder", _v) * real
    xj = [_v(v.geometry[..., k, :]) for k in range(3)]
    sq = sum((_u(u.geometry[..., k, :]) - x) ** 2 for k, x in enumerate(xj))
    safe = sq > 1e-8  # as lk_ball.potentials.safe_norm
    dist = jnp.where(safe, jnp.sqrt(jnp.where(safe, sq, 1.0)), 0.0)
    return sq, dist, xj, waters(u, _u), waters(v, _v), params, gate, sep(2)


# Their constants are Python floats, double precision where that is on.
def _lk_ball_energies(t, u, v, sep, weights):
    """Isotropic and water desolvation of the polar sites of ``u`` by the
    occluders of ``v``."""
    with jax.enable_x64(False):
        _, dist, xj, (wi, on_i), _, params, gate, bonds = _lk_ball_pairs(u, v, sep)
        r2 = [_sq(xj, w) for w in wi]
        return gate * _lk_a(weights[4:], dist, r2, on_i, params, bonds)[0]


def _bridge_energies(t, u, v, sep, weights):
    """Bridging waters of the polar sites of ``u`` and of ``v``."""
    defaults = t["terms"]["LKBallEnergyTerm"].defaults
    with jax.enable_x64(False):
        sq, dist, _, (wi, on_i), (wj, on_j), params, gate, bonds = _lk_ball_pairs(u, v, sep)
        s2 = [[_sq(p, q) for q in wj] for p in wi]
        e = _lk_b(defaults, weights[4:], dist, sq, s2, on_i, on_j, params, bonds)[0]
        return gate * e


def _hbond_energies(t, u, v, sep, weights):
    """Hydrogen bonds of the donor hydrogens of ``u`` with the acceptors of ``v``."""
    gp, pp, polys = t["globals"]["HBondEnergyTerm"]

    def atom(side, k, expand):
        return jnp.stack([expand(side.geometry[..., 3 * k + c, :]) for c in range(3)], axis=-1)

    h, d = atom(u, 0, _u), atom(u, 1, _u)
    a, b, b0 = (atom(v, k, _v) for k in range(3))
    dt = u.value("donor type", _u).astype(jnp.int32)
    at = v.value("acceptor type", _v).astype(jnp.int32)
    valid = (dt >= 0) & (at >= 0)
    dt, at = jnp.maximum(dt, 0), jnp.maximum(at, 0)
    e = hbond_pair_V(
        d, h, a, b, b0, pp.acceptor_hybridization[dt, at], pp.weight[dt, at],
        polys.AHdist_poly[dt, at], polys.cosAHD_poly[dt, at], polys.cosBAH_poly[dt, at], gp,
    )  # fmt: skip
    ok = valid & (distance(a, h) < gp.max_ah_dist) & (sep(3) >= 5)
    return weights[8] * jnp.where(ok, e, 0.0)


def _separations(t, u, v, pairs):
    """Bond separations of tile pairs, by term, the lower tile first.

    ``near[pairs["near"] + slot of the type of u * pairs["types"] + slot of
    the type of v]`` is the row of ``t["separation"]`` that holds two blocks
    of these types, when ``pairs["near"]`` is not negative.
    """

    def integer(side, name, expand):
        return side.value(name, expand).astype(jnp.int32)

    near, types = pairs["near"][:, None, None], pairs["types"][:, None, None]
    slot = _u(u.slot) * types + _v(v.slot)
    row = t["near"][jnp.maximum(near, 0) + slot]
    at_u = integer(u, "atom", _u)
    at_v = integer(u, "type atoms", _u) + integer(v, "atom", _v)
    n = t["separation"].shape[-1]

    def sep(k):
        found = t["separation"][k, row, jnp.minimum(at_u, n - 1), jnp.minimum(at_v, n - 1)]
        return jnp.where((near >= 0) & (row >= 0), found, MAX_COUNTPAIR_SEPARATION)

    return sep


def _far(k):
    return jnp.int32(MAX_COUNTPAIR_SEPARATION)


# --------------------------------------------------------------------------- #
# A job.                                                                       #
# --------------------------------------------------------------------------- #


def _run_job(static, layout, length, cutoffs):
    """The compiled function of a job: the rotamer-pair rows of its edges.

    ``length`` holds the padded lengths of the job's lists. The last argument
    is from :func:`_work`, and comes back with the result.
    """

    def in_pieces(size, length, count, body, state):
        """``state = body(start, state)`` for pieces of a list of ``length``,
        of which ``count`` are entries."""
        if size is None or size >= length:
            return body(0, state)
        return jax.lax.fori_loop(
            0, (count + size - 1) // size, lambda i, s: body(i * size, s), state
        )

    def run(arrays, weights, job, work):
        t = {**static, **arrays}
        n, n_tile, wide_row = length, layout.tile, layout.row
        n_pairs = n["x"] + n["h"] + n["n"]
        edge, sites = dict(zip(_EDGE, job["edge"])), t["rot_sites"]

        def of(start, size, total):
            unit = start + jnp.arange(size, dtype=jnp.int32)
            e = jnp.searchsorted(total, unit, side="right").astype(jnp.int32) - 1
            return e, unit - total[e]

        # Every tile of the lower block of an edge with every tile of the upper.
        e, k = of(0, n["map"], edge["map"])
        # Pairs of one upper tile are next to one another: the sums read them
        # together.
        tall = edge["tiles_u"][e]
        in_u, in_v = k % tall, k // tall
        u, v = edge["tile_u"][e] + in_u, edge["tile_v"][e] + in_v
        gap = jnp.maximum(t["low"][u] - t["high"][v], t["low"][v] - t["high"][u])
        d2 = jnp.sum(jnp.square(jnp.maximum(gap, 0.0)), axis=1)
        close = (jnp.arange(n["map"]) < job["n_map"]) & (d2 < cutoffs["all"] ** 2)
        near = (edge["near"][e] >= 0) & t["active"][edge["active_u"][e] + in_u]
        near &= t["active"][edge["active_v"][e] + in_v]
        fu, fv = t["flags"][u], t["flags"][v]
        lk = (fu & fv & _LK) != 0
        near_of = jnp.where(near, edge["near"][e], -1)
        pairs_of = {"u": u, "v": v, "near": near_of, "types": edge["types"][e]}

        # The lists of close pairs, and where each pair's energies are.
        count, lists = {}, {}
        place = jnp.full(n["map"], n_pairs, dtype=jnp.int32)
        first = 0
        for name, kept in (("x", ~near & ~lk), ("h", ~near & lk), ("n", near)):
            kept = kept & close
            at = jnp.cumsum(kept, dtype=jnp.int32) - 1
            count[name] = at[-1] + 1
            fits = kept & (at < n[name])
            place = jnp.where(fits, first + at, place)
            into = jnp.where(fits, at, n[name])
            lists[name] = {
                f: jnp.zeros(n[name], dtype=x.dtype).at[into].set(x, mode="drop")
                for f, x in pairs_of.items()
            }
            lists[name]["place"] = first + jnp.arange(n[name], dtype=jnp.int32)
            first += n[name]

        def piece(name, start, size):
            size = min(size or n[name], n[name])
            return {k: jax.lax.dynamic_slice_in_dim(x, start, size) for k, x in lists[name].items()}

        def score(name, first, kinds, energies, table):
            """``table`` with the energies of tile pairs at ``first`` on."""

            def body(start, table):
                pairs = piece(name, start, layout.pairs)
                u, v = (_Sites.of_tiles(t, pairs[x], kinds) for x in ("u", "v"))
                values = energies(u, v, pairs).astype(jnp.float32)
                return jax.lax.dynamic_update_slice_in_dim(table, values, first + start, 0)

            return in_pieces(layout.pairs, n[name], count[name], body, table)

        def add(name, kind, energies, table):
            """``table`` with the energies of a list of other pairs added."""

            def body(start, table):
                if not layout.fine:
                    pairs = piece(name, start, layout.single)
                    u, v = (_Sites.of_tiles(t, pairs[x], (kind, "separation")) for x in ("u", "v"))
                    values = energies(u, v, pairs)
                    flipped = pairs["flip"][:, None, None]
                    values = jnp.where(flipped, jnp.swapaxes(values, 1, 2), values)
                    return table.at[pairs["pair"]].add(values.astype(jnp.float32), mode="drop")
                code = jax.lax.dynamic_slice_in_dim(lists[name], start, layout.single)
                real = start + jnp.arange(layout.single) < count[name]
                pairs, at = _site_pairs(code, searched, n_tile)
                u, v = (
                    _Sites.of_sites(t, pairs[x][:, None], (kind, "separation")) for x in ("u", "v")
                )
                values = energies(u, v, pairs)[:, 0, 0].astype(jnp.float32)
                flat = table.reshape(-1)
                return flat.at[at].add(jnp.where(real, values, 0.0)).reshape(table.shape)

            return in_pieces(layout.single, n[name], count[name], body, table)

        def directed(energies):
            """``energies`` of a list whose tile ``u`` may be on the upper block."""

            def both(u, v, pairs):
                lower = _separations(t, u, v, pairs)
                upper = _separations(t, v, u, pairs)

                def sep(k):
                    flipped = pairs["flip"][:, None, None]
                    return jnp.where(flipped, jnp.swapaxes(upper(k), 1, 2), lower(k))

                return energies(t, u, v, sep, weights)

            return both

        # The energies of tile pairs; the last is of no pair and zero.
        table, half, room = work
        # A job that overfilled a list may have left energies at the end.
        table, half = table.at[-1].set(0.0), half.at[-1].set(0.0)
        main = _main_energies
        kinds = ("main",), ("main", "lk"), ("main", "lk", "separation")
        table = score("x", 0, kinds[0], lambda u, v, p: main(t, u, v, _far, weights, False), table)
        table = score(
            "h", n["x"], kinds[1], lambda u, v, p: main(t, u, v, _far, weights, True), table
        )
        table = score(
            "n", n["x"] + n["h"], kinds[2],
            lambda u, v, p: main(t, u, v, _separations(t, u, v, p), weights, True), table,
        )  # fmt: skip
        around = {**pairs_of, "place": place}, close, d2
        if layout.fine:
            searched, found = _site_lists(t, n, cutoffs, *around, count, room, in_pieces)
        else:
            found = _tile_lists(t, n, cutoffs, *around)
        for name, kind, energies in (
            ("l", "lk_ball", _lk_ball_energies),
            ("m", "lk_ball", _bridge_energies),
            ("b", "hbond", _hbond_energies),
        ):
            if name in found:
                lists[name], count[name] = found[name]
                table = add(name, kind, directed(energies), table)

        def sites_of(first, count, at):
            """Sites of rotamers ``first + at``, where ``at < count``."""
            real = at < count
            return jnp.where(real[..., None], sites[first + jnp.where(real, at, 0)], -1)

        def slices(flat, at, s):
            """The sum of the rows ``at[..., p]`` of ``flat``, where ``s`` holds
            sites, eight at a time.

            A sum of slices, not a reduction of a gather: a CPU computes it on
            whole slices. It skips eight when no rotamer has that many atoms.
            """

            def some(begin, total):
                return total + sum(flat[at[..., p]] for p in range(begin, begin + 8))

            total = jnp.zeros((*at.shape[:-1], flat.shape[1]), dtype=flat.dtype)
            for begin in range(0, at.shape[-1], 8):
                if begin == 0 or layout.rows is None:
                    total = some(begin, total)
                else:
                    wanted = jnp.any(s[..., begin] >= 0)
                    total = jax.lax.cond(
                        wanted, lambda x, begin=begin: some(begin, x), lambda x: x, total
                    )
            return total

        # The tiles of the upper block of an edge that are close to the lower
        # one have a row of energies for every piece of its rotamers.
        in_rank = edge["rank"][e] + in_v
        used = jnp.zeros(n["rank"], dtype=bool).at[in_rank].max(close)
        rank_edge, rank_tile = of(0, n["rank"], edge["rank"])
        n_row = jnp.where(used, edge["pieces_u"][rank_edge], 0)
        row_end = jnp.cumsum(n_row, dtype=jnp.int32)
        row_start = row_end - n_row
        count["rows"] = row_end[-1]

        # Over the sites of a rotamer of the lower block.
        def rows(start, out):
            size = min(layout.rows or n["rows"], n["rows"])
            q, i = of(start, size, row_start)
            e = rank_edge[q]
            i = i[:, None] * wide_row + jnp.arange(wide_row, dtype=jnp.int32)
            s = sites_of(edge["rot_u"][e][:, None], edge["n_rot_u"][e][:, None], i)
            at = s // n_tile - edge["tile_u"][e][:, None, None]
            at = at + (edge["map"][e] + rank_tile[q] * edge["tiles_u"][e])[:, None, None]
            at = jnp.where(s >= 0, place[jnp.clip(at, 0, n["map"] - 1)], n_pairs)
            at = at * n_tile + s % n_tile
            total = slices(table.reshape(-1, n_tile), at, s)
            return jax.lax.dynamic_update_slice_in_dim(out, jnp.swapaxes(total, 1, 2), start, 0)

        half = in_pieces(layout.rows, n["rows"], count["rows"], rows, half)

        # Over the sites of a rotamer of the upper block.
        def columns(start, out):
            size = min(layout.rows or n["out"], n["out"])
            e, k = of(start, size, edge["out"])
            wide = edge["pieces_u"][e]
            s = sites_of(edge["rot_v"][e], edge["n_rot_v"][e], k // wide)
            in_v = s // n_tile - edge["tile_v"][e][:, None]
            mine = (s >= 0) & (in_v >= 0) & (in_v < edge["tiles_v"][e][:, None])
            rank = jnp.clip(edge["rank"][e][:, None] + in_v, 0, n["rank"] - 1)
            at = row_start[rank] + (k % wide)[:, None]
            at = jnp.where(mine & used[rank], jnp.minimum(at, n["rows"]), n["rows"])
            at = at * n_tile + s % n_tile
            total = slices(half.reshape(-1, wide_row), at, s)
            return jax.lax.dynamic_update_slice_in_dim(out, total, start, 0)

        out = jnp.zeros((n["out"], wide_row), dtype=jnp.float32)
        out = in_pieces(layout.rows, n["out"], job["n_out"], columns, out)
        e, _ = of(0, n["out"], edge["out"])
        nonzero = jnp.zeros(n["edge"], dtype=bool).at[e].max(jnp.any(out != 0, axis=1))
        totals = jnp.stack([count.get(name, 0) for name in _COUNTED])
        room = {name: found[name][0] if name in found else x for name, x in room.items()}
        return (out, nonzero, totals), (table, half, room)

    return run


def _work(layout, n) -> tuple:
    """The memory a job works in. A job takes that of the one before it, and
    reads of it only what it wrote itself."""
    n_pairs = n["x"] + n["h"] + n["n"]
    return (
        jnp.zeros((n_pairs + 1, layout.tile, layout.tile), dtype=jnp.float32),
        jnp.zeros((n["rows"] + 1, layout.tile, layout.row), dtype=jnp.float32),
        {f: jnp.zeros(n[f], dtype=jnp.int32) for f in ("l", "m", "b")} if layout.fine else {},
    )


# What a job is told of an edge: where its tile pairs, its upper tiles and its
# rows start among the job's, its tiles and rotamers (``u`` of the lower block,
# ``v`` of the upper), pieces of rotamers of the lower block, block types of the
# upper block, and where the bonds between the blocks are listed.
_EDGE = (
    "map", "rank", "out", "tile_u", "tiles_u", "tile_v", "tiles_v", "rot_u", "rot_v", "n_rot_u", "n_rot_v",
    "pieces_u", "types", "near", "active_u", "active_v",
)  # fmt: skip

# The lists whose lengths a job finds out, and reports.
_COUNTED = ("x", "h", "n", "s", "l", "m", "b", "rows")


def _directed_lists(t, cutoffs):
    """``(name, bits of the first site, of the second, reach)`` of the lists of
    directed pairs."""
    if "LKBallEnergyTerm" in t["terms"]:
        yield "l", _POLAR, _OCCLUDER, (0.0, cutoffs["all"])
        yield "m", _POLAR, _BRIDGE, cutoffs["bridge"]
    if "HBondEnergyTerm" in t["terms"]:
        yield "b", _DONOR_H, _ACCEPTOR, (0.0, cutoffs["hbond"])


def _touching(t, cutoffs, pairs, close, d2):
    """By directed list, the close tile pairs with a site of the one kind in
    ``u`` and a site of the other in ``v``, and the other way round."""
    fu, fv = t["flags"][pairs["u"]], t["flags"][pairs["v"]]
    for name, p, q, (_, most) in _directed_lists(t, cutoffs):
        near = close & (d2 < np.float32(most**2))
        yield (
            name,
            near & ((fu & p) != 0) & ((fv & q) != 0),
            near & ((fv & p) != 0) & ((fu & q) != 0),
        )


def _compact(kept, fields, size, fill):
    """The entries of ``fields`` marked in ``kept``, padded to ``size``, and
    their number."""
    at = jnp.cumsum(kept, dtype=jnp.int32) - 1
    into = jnp.where(kept, at, size)
    out = {
        f: jnp.full(size, fill.get(f, 0), dtype=x.dtype).at[into].set(x, mode="drop")
        for f, x in fields.items()
    }
    return out, at[-1] + 1


# A pair of sites or tiles that is padding adds its energy outside the table.
_NOWHERE = {"pair": np.iinfo(np.int32).max}


def _tile_lists(t, n, cutoffs, pairs, close, d2) -> dict:
    """Pairs of tiles with a site of the one kind and a site of the other."""
    u, v = pairs["u"], pairs["v"]
    fields = {
        "pair": jnp.tile(pairs["place"], 2),
        "u": jnp.concatenate([u, v]),
        "v": jnp.concatenate([v, u]),
        "near": jnp.tile(pairs["near"], 2),
        "types": jnp.tile(pairs["types"], 2),
        "flip": jnp.arange(2 * len(u)) >= len(u),
    }
    return {
        name: _compact(jnp.concatenate([forth, back]), fields, n[name], _NOWHERE)
        for name, forth, back in _touching(t, cutoffs, pairs, close, d2)
    }


# Tile pairs searched for pairs of sites in one step.
_SEARCH = 16


def _site_lists(t, n, cutoffs, pairs, close, d2, count, room, in_pieces) -> tuple:
    """Pairs of sites, one of the one kind and one of the other, within reach.

    Returns the tile pairs that were searched, and by list the codes that
    :func:`_site_pairs` reads and their number. ``room`` is the memory of the
    lists.
    """
    n_tile = t["bits"].shape[1]
    wanted = list(_directed_lists(t, cutoffs))
    if not wanted:
        return {}, {}
    masks = [forth | back for _, forth, back in _touching(t, cutoffs, pairs, close, d2)]
    searched, count["s"] = _compact(sum(masks[1:], masks[0]), pairs, n["s"], {})

    def body(start, out):
        at = {k: jax.lax.dynamic_slice_in_dim(searched[k], start, _SEARCH) for k in ("u", "v")}
        real = (start + jnp.arange(_SEARCH) < count["s"])[:, None, None]
        xu, xv = (settled(t["geometry"][at[x], :3]) for x in ("u", "v"))
        d2 = sum((_u(xu[:, k]) - _v(xv[:, k])) ** 2 for k in range(3))
        bu, bv = _u(t["bits"][at["u"]]), _v(t["bits"][at["v"]])
        made = {}
        for name, p, q, (least, most) in wanted:
            within = real & (d2 >= np.float32(least**2)) & (d2 < np.float32(most**2))
            forth = within & ((bu & p) != 0) & ((bv & q) != 0)
            back = within & ((bv & p) != 0) & ((bu & q) != 0)
            kept = jnp.stack([forth, back], axis=-1).reshape(-1)
            so_far, total = out[name]
            code = 2 * n_tile**2 * start + jnp.arange(kept.size, dtype=jnp.int32)
            into = jnp.where(kept, total + jnp.cumsum(kept, dtype=jnp.int32) - 1, n[name])
            made[name] = (
                so_far.at[into].set(code.astype(jnp.int32), mode="drop"),
                total + jnp.sum(kept, dtype=jnp.int32),
            )
        return made

    empty = {name: (room[name], jnp.int32(0)) for name, *_ in wanted}
    return searched, in_pieces(_SEARCH, n["s"], count["s"], body, empty)


def _site_pairs(code, searched, n_tile) -> tuple:
    """The pairs of sites of codes of :func:`_site_lists`, and where their
    energies are in the table."""
    at, rest = code // (2 * n_tile**2), code % (2 * n_tile**2)
    at = jnp.clip(at, 0, len(searched["u"]) - 1)
    flip, i, j = (rest % 2) != 0, rest // (2 * n_tile), (rest // 2) % n_tile
    u, v = searched["u"][at] * n_tile + i, searched["v"][at] * n_tile + j
    pairs = {
        "u": jnp.where(flip, v, u),
        "v": jnp.where(flip, u, v),
        "near": searched["near"][at],
        "types": searched["types"][at],
        "flip": flip,
    }
    return pairs, (searched["place"][at] * n_tile + i) * n_tile + j


# --------------------------------------------------------------------------- #
# Sites and tiles of a rotamer set.                                            #
# --------------------------------------------------------------------------- #


@attr.s(auto_attribs=True, slots=True, eq=False)
class Tiles:
    """The tiles of a rotamer set, for the atom-pair terms of one score function."""

    terms: dict  # by class name
    states: dict  # of the terms on ``single.topo``
    arrays: dict  # of the compiled functions
    static: dict  # what they close over
    key: tuple  # names the compiled functions
    most_own: dict  # by directed list, the pairs inside a rotamer at most
    count: np.ndarray  # int[n_blocks], tiles of every block over all poses; they ascend by block
    low: np.ndarray  # [n_blocks, 3], the boxes of the blocks
    high: np.ndarray
    near: Any  # :class:`_Near`
    active_start: np.ndarray  # where arrays["active"] lists the tiles of its pairs of blocks
    type_slots: np.ndarray  # number of block types, per block
    cutoffs: dict  # distances beyond which energies are zero


# What the terms read of the atoms of the poses of a ``topo``, as the tables of
# bond separations below.
_PARAMS: dict = {}


def _params(terms, states, topo) -> tuple:
    """``(params, frames, bits)`` of :func:`_param_table` where the compiled
    functions read them, an entry for no atom after the parameters, and by
    directed list the most pairs inside a rotamer, padded."""
    key = (_identity(*terms.values()), id(topo))
    entry = _PARAMS.get(key)
    if entry is not None:
        return entry[0]
    if len(_PARAMS) >= 64:
        _PARAMS.clear()
    table, bits, frames = _param_table(states, topo)
    flat = np.concatenate([table.reshape(len(_FIELDS), -1), np.zeros((len(_FIELDS), 1))], axis=1)
    flat[[_FIELDS.index("donor type"), _FIELDS.index("acceptor type")], -1] = -1
    most_own = {}
    for name, p, q in (
        ("l", _POLAR, _OCCLUDER),
        ("m", _POLAR, _BRIDGE),
        ("b", _DONOR_H, _ACCEPTOR),
    ):
        is_p, is_q = (bits & p) != 0, (bits & q) != 0
        most = (is_p.sum(axis=1) * is_q.sum(axis=1) - (is_p & is_q).sum(axis=1)).max(initial=0)
        most_own[name] = -(-int(most) // 8) * 8
    found = (
        as_jnp(flat, dtype=np.float32),
        as_jnp(frames, dtype=np.int32),
        as_jnp(bits, dtype=np.int32),
        most_own,
    )
    _PARAMS[key] = found, terms, topo
    return found


def _param_table(states, topo):
    """Parameters by row and atom of the poses of ``topo``, their bits, and the
    atoms that the frame of a hydrogen bond reads beside them."""
    shape = topo.coords.shape[:2]
    table = np.zeros((len(_FIELDS), *shape), dtype=np.float32)
    bits = np.zeros(shape, dtype=np.int64)

    def put(name, values):
        table[_FIELDS.index(name)] = np.asarray(values)

    put("donor type", -1)
    put("acceptor type", -1)
    frames = np.full((2, *shape), -1, dtype=np.int64)
    if "LJLKEnergyTerm" in states:
        state = states["LJLKEnergyTerm"]
        for f in _LJLK:
            put(f"lj {f}", getattr(state, f))
        lk = (np.asarray(state.lk_dgfree) != 0) | (np.asarray(state.lk_volume) != 0)
        bits |= np.where(lk, _LK, 0)
    if "ElecEnergyTerm" in states:
        put("charge", states["ElecEnergyTerm"].charges)
    if "LKBallEnergyTerm" in states:
        state = states["LKBallEnergyTerm"]
        for f in _LKBALL:
            put(f"lkb {f}", getattr(state, f))
        real = np.asarray(state.is_real).astype(bool)
        bits |= np.where(real & np.asarray(state.is_polar).astype(bool), _POLAR, 0)
        occluder = real & np.asarray(state.is_occluder).astype(bool)
        bits |= np.where(occluder, _OCCLUDER, 0)
        other = (np.asarray(state.is_donor) > 0.5) | (np.asarray(state.is_acceptor) > 0.5)
        bits |= np.where(occluder & other, _BRIDGE, 0)
    if "HBondEnergyTerm" in states:
        ap = states["HBondEnergyTerm"].atom_params
        for kind, atom, others, bit in (
            ("donor type", ap.donor_H_atom, (ap.donor_heavy_atom,), _DONOR_H),
            ("acceptor type", ap.acceptor_atom, (ap.acceptor_base, ap.acceptor_base0), _ACCEPTOR),
        ):
            atom = np.asarray(atom)
            row, slot = np.nonzero(atom >= 0)
            a = atom[row, slot]
            if (bits[row, a] & (_DONOR_H | _ACCEPTOR)).any() or len(set(zip(row, a))) < len(row):
                raise NotImplementedError("an atom is listed twice as donor or acceptor")
            kinds = ap.donor_type if bit == _DONOR_H else ap.acceptor_type
            table[_FIELDS.index(kind), row, a] = np.asarray(kinds)[row, slot]
            for k, other in enumerate(others):
                frames[k, row, a] = np.maximum(np.asarray(other)[row, slot], 0)
            bits[row, a] |= bit
    put("atom", np.arange(shape[1])[None])
    types = np.asarray(topo.block_type_ind)[:, 0]
    put("type atoms", np.asarray(topo.packed_block_types.n_atoms)[np.maximum(types, 0)][:, None])
    return table, bits, frames


def _filled(x, n, fill):
    """``x`` with rows of ``fill`` after it, ``n`` in all, in single precision."""
    kind = {"f": np.float32, "i": np.int32, "b": bool}[x.dtype.kind]
    out = np.full((n, *x.shape[1:]), fill, dtype=kind)
    out[: len(x)] = x
    return out


# --------------------------------------------------------------------------- #
# The compiled steps that make tiles. An atom of a rotamer is a *unit*, number  #
# ``rotamer * width + atom``. Arrays have a row per unit, real or not. The      #
# numbers of sites need 64 bits, whatever the caller's setting.                #
# --------------------------------------------------------------------------- #

_LAST = np.uint64(2**64 - 1)


@partial(jax.jit, static_argnums=0)
def _site_codes(width, xyz, n_atoms, waters, frames, row, kind, seed):
    """What the terms read of every unit ``[n * width, columns]``, and a number
    that is the same for two units when that is. Units that are no atom have
    the last number."""
    n = len(xyz)
    xyz, atom = xyz[:, :width], jnp.arange(width)
    parts = [xyz]
    for frame in frames[:, row, :width]:
        there = jnp.take_along_axis(xyz, jnp.maximum(frame, 0)[..., None], axis=1)
        parts.append(jnp.where(frame[..., None] >= 0, there, 0.0))
    if waters is not None:
        parts.append(waters[:, :width].reshape(n, width, -1))
    geometry = jnp.concatenate(parts, axis=-1).astype(jnp.float32)
    words = jnp.where(jnp.isnan(geometry), jnp.float32(1e4), geometry)
    words = jax.lax.bitcast_convert_type(words, jnp.uint32).astype(jnp.uint64)
    code = jnp.full((n, width), seed, dtype=jnp.uint64)
    identity = kind[:, None].astype(jnp.uint64) * np.uint64(1 << 16) + atom.astype(jnp.uint64)
    for word in [identity, *(words[..., k] for k in range(words.shape[-1]))]:
        code = (code ^ word) * np.uint64(0x9E3779B97F4A7C15)
        code = code ^ (code >> np.uint64(29))
    code = jnp.where(atom < n_atoms[:, None], code, _LAST)
    return geometry.reshape(n * width, -1), code.reshape(-1)


@partial(jax.jit, static_argnums=(0, 1))
def _distinct_sites(width, split, order, code, geometry, kind, block, row, bits):
    """The sites among the units, whose ``order`` is that of their ``code``.

    Returns the site of every unit, a unit of every site, whether the units of
    a site are alike, and a number that orders the sites by block, by what
    reads them, and along a curve through space.
    """
    sorted_code = code[order]
    real = sorted_code != _LAST
    new = real & jnp.concatenate([jnp.ones(1, bool), sorted_code[1:] != sorted_code[:-1]])
    rank = jnp.cumsum(new, dtype=jnp.int32) - 1
    n = len(order)
    site_of = jnp.zeros(n, dtype=jnp.int32).at[order].set(rank, unique_indices=True)
    at = jnp.where(new, rank, n + jnp.arange(n, dtype=jnp.int32))
    unit = (
        jnp.zeros(n, dtype=jnp.int32)
        .at[at]
        .set(order.astype(jnp.int32), mode="drop", unique_indices=True)
    )
    mine, first = order, unit[jnp.maximum(rank, 0)]
    alike = kind[mine // width] == kind[first // width]
    alike &= mine % width == first % width
    words = jax.lax.bitcast_convert_type(geometry, jnp.uint32)
    # A water that is not there has no one representation.
    unset = jnp.isnan(geometry[mine]) & jnp.isnan(geometry[first])
    differ = jnp.any((words[mine] != words[first]) & ~unset, axis=1)
    alike = jnp.all(~real | (alike & ~differ))

    rot, atom = unit // width, unit % width
    real = jnp.arange(n) <= rank[-1]
    xyz = geometry[unit, :3].astype(jnp.float64)
    lowest = jnp.min(jnp.where(real[:, None], xyz, jnp.inf), axis=0)
    cell = jnp.clip(jnp.floor(xyz - lowest), 0, 1023).astype(jnp.int64)
    # The bits of the cells, every third of them along one axis.
    curve = jnp.zeros(n, dtype=jnp.int64)
    for k in range(3):
        x = cell[:, k]
        for shift, mask in ((16, 0x30000FF), (8, 0x300F00F), (4, 0x30C30C3), (2, 0x9249249)):
            x = (x | (x << shift)) & mask
        curve = curve | (x << k)
    group = block[rot].astype(jnp.int64) * 16 + (bits[row[rot], atom] & split)
    along = ((group << 30) | curve).astype(jnp.uint64)
    return site_of, unit, alike, jnp.where(real, along, _LAST)


@partial(jax.jit, static_argnums=(0, 1, 2))
def _tile_places(width, tile, n_blocks, order, along, unit, site_of, code, block):
    """Cut the sites, whose ``order`` is that of ``along``, into tiles.

    Returns the unit and the place of the sorted sites, the place of every
    unit's site, -1 for none, and the number of tiles of every block.
    """
    key = along[order]
    n = len(order)
    real, group = key != _LAST, key >> np.uint64(30)
    at = jnp.arange(n, dtype=jnp.int32)
    new = real & jnp.concatenate([jnp.ones(1, bool), group[1:] != group[:-1]])
    within = at - jax.lax.cummax(jnp.where(new, at, 0))
    new_tile = real & (within % tile == 0)
    place = (jnp.cumsum(new_tile, dtype=jnp.int32) - 1) * tile + within % tile
    unit = unit[order]
    place_of = jnp.zeros(n, dtype=jnp.int32).at[order].set(place, unique_indices=True)
    rot_sites = jnp.where(code != _LAST, place_of[site_of], -1).reshape(-1, width)
    # Tiles ascend by block.
    before = jnp.concatenate([jnp.zeros(1, jnp.int32), jnp.cumsum(new_tile, dtype=jnp.int32)])
    of = jnp.where(real, block[unit // width], n_blocks)
    ends = jnp.searchsorted(of, jnp.arange(n_blocks, dtype=of.dtype), side="right")
    count = jnp.diff(before[ends], prepend=0)
    return unit, jnp.where(real, place, -1), rot_sites, count


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def _tile_arrays(
    width,
    tile,
    n_tiles,
    n_blocks,
    unit,
    place,
    geometry,
    block,
    row,
    slot,
    bits,
    empty,
    n_atoms_topo,
):
    """The arrays of ``n_tiles`` tiles, and the boxes of the blocks."""
    n = n_tiles * tile
    at = jnp.where(place >= 0, place, n + jnp.arange(len(place), dtype=jnp.int32))
    site = jnp.full(n, -1, dtype=jnp.int32).at[at].set(unit, mode="drop", unique_indices=True)
    real, site = site >= 0, jnp.maximum(site, 0)
    rot, atom = site // width, site % width
    # Empty places are far from everything and have the parameters of no atom.
    columns = geometry.shape[1]
    far = jnp.where(jnp.arange(columns) < 9, 1e6, jnp.nan).astype(jnp.float32)
    places = jnp.where(real[:, None], geometry[site], far).reshape(n_tiles, tile, columns)
    xyz, here = places[..., :3], real.reshape(n_tiles, tile, 1)
    some = jnp.any(here, axis=(1, 2))[:, None]
    low = jnp.min(jnp.where(here, xyz, jnp.inf), axis=1)
    high = jnp.max(jnp.where(here, xyz, -jnp.inf), axis=1)
    of = jnp.where(some[:, 0], block[rot].reshape(n_tiles, tile)[:, 0], n_blocks)
    boxes = (
        jnp.full((n_blocks, 3), jnp.inf, jnp.float32).at[of].min(low, mode="drop"),
        jnp.full((n_blocks, 3), -jnp.inf, jnp.float32).at[of].max(high, mode="drop"),
    )
    flags = jnp.where(real, bits[row[rot], atom], 0).reshape(n_tiles, tile)
    arrays = {
        "geometry": jnp.swapaxes(places, 1, 2),
        "param": jnp.where(real, row[rot] * n_atoms_topo + atom, empty).reshape(n_tiles, tile),
        "slot": jnp.where(real, slot[rot], 0).reshape(n_tiles, tile),
        "low": jnp.where(some, low, 0.0),
        "high": jnp.where(some, high, 0.0),
        "flags": jax.lax.reduce(flags, np.int32(0), jax.lax.bitwise_or, (1,)),
        "bits": flags,
    }
    return arrays, jnp.stack(boxes)


@jax.jit
def _active_tiles(tile, base, reached, param, slot, empty, n_atoms_topo):
    """Which tiles of two near blocks hold an atom within four bonds of the
    other block, beyond which no term counts bonds.

    ``tile`` lists the tiles, -1 for none; the atoms that count of block type
    number ``slot`` of the tile's block are ``reached[base + slot]``.
    """
    at = jnp.maximum(tile, 0)
    atom = param[at] % n_atoms_topo
    hit = reached[base[:, None] + slot[at], jnp.minimum(atom, reached.shape[1] - 1)]
    return (tile >= 0) & jnp.any(hit & (param[at] != empty), axis=1)


def _order(code):
    """The order of some numbers. Sorting is what numpy does faster on a CPU."""
    if jax.default_backend() == "cpu":
        return np.argsort(np.asarray(code)).astype(np.int32)
    return _device_order(code)


@jax.jit
def _device_order(code):
    return jax.lax.sort_key_val(code, jnp.arange(len(code), dtype=jnp.int32))[1]


def make_tiles(scene: Any, terms: dict, waters: Callable) -> tuple:
    """Start cutting the sites of every rotamer of ``scene`` into tiles.

    ``waters()`` waits for the waters of lk_ball, a row per rotamer of the
    padded set. Returns the function that waits for the :class:`Tiles`, and one
    that says whether it would.
    """
    from jtmol.pack.rotamer_scoring import _options, _state

    rs, single = scene.rs, scene.single
    layout = _layout()
    states = {name: _state(term, single.topo) for name, term in terms.items()}
    ball = terms.get("LKBallEnergyTerm")
    if ball is not None and ball.defaults != LK_BALL_DEFAULTS:
        raise NotImplementedError("rotamer energies of lk_ball with other constants")
    params, frames, bits, most_own = _params(terms, states, single.topo)

    n_all = rs.n_rots_for_block.size
    n_blocks = padded_size("blocks", n_all, 32)
    n_types = scene.pose_stack.packed_block_types.n_types
    block = scene.blocks()
    # The slot of a rotamer's block type among the types of its block.
    kinds, kind_of = np.unique(block * n_types + rs.block_type_ind_for_rot, return_inverse=True)
    type_slots = np.bincount(kinds // n_types, minlength=n_all)
    slot_of_kind = np.arange(len(kinds)) - (np.cumsum(type_slots) - type_slots)[kinds // n_types]
    n_padded = single.xyz.shape[0]
    block, row, kind, slot = jax.device_put(
        [_filled(x, n_padded, 0) for x in (block, single.index, kind_of, slot_of_kind[kind_of])]
    )
    width = min(-(-int(rs.n_atoms_for_rot.max(initial=1)) // 8) * 8, single.xyz.shape[1])
    found = waters() if "LKBallEnergyTerm" in terms else None

    def sites(seed):
        with jax.enable_x64(True):
            geometry, code = _site_codes(
                width, single.xyz, single.n_atoms, found, frames, row, kind, np.uint64(seed)
            )
            site_of, unit, alike, along = _distinct_sites(
                width, layout.split, _order(code), code, geometry, kind, block, row, bits
            )
            unit, place, rot_sites, count = _tile_places(
                width, layout.tile, n_blocks, _order(along), along, unit, site_of, code, block
            )
        return geometry, unit, place, rot_sites, (alike, count)

    made = sites(0)
    near = _near(scene, terms, kinds, slot_of_kind, type_slots)

    def finish():
        nonlocal made
        seed = 0
        alike, count = jax.device_get(made[-1])
        while not alike:  # two sites of one number
            seed += 1
            made = sites(seed)
            alike, count = jax.device_get(made[-1])
        geometry, unit, place, rot_sites, _ = made
        count = count[:n_all].astype(np.int64)
        n_tiles = padded_size("tiles", int(count.sum()), 64)
        empty, n_atoms_topo = np.int32(params.shape[1] - 1), np.int32(bits.shape[1])
        arrays, boxes = _tile_arrays(
            width, layout.tile, n_tiles, n_blocks, unit, place, geometry, block, row, slot, bits,
            empty, n_atoms_topo,
        )  # fmt: skip
        first = np.cumsum(count) - count
        low, high = near.pairs // n_all, near.pairs % n_all
        size = count[low] + count[high]
        start = np.cumsum(size) - size
        pair, k = _expand(size)
        upper = k >= count[low][pair]
        tile = np.where(upper, first[high][pair] + k - count[low][pair], first[low][pair] + k)
        base = np.where(upper, near.base[1][pair], near.base[0][pair])
        n_active = padded_size("active tiles", max(len(tile), 1), 64)
        arrays["active"] = _active_tiles(
            _filled(tile, n_active, -1), _filled(base, n_active, 0), near.reached,
            arrays["param"], arrays["slot"], empty, n_atoms_topo,
        )  # fmt: skip
        arrays |= {
            "params": params,
            "rot_sites": rot_sites,
            "near": near.rows,
            "separation": near.separation,
            "own separation": _separation_table(terms, single.topo)[0],
            "own row": row,
        }
        low, high = np.asarray(boxes)[:, :n_all]
        return Tiles(
            terms=terms, states=states, arrays=arrays,
            static={"terms": terms, "globals": globals_},
            key=(
                *((name, *_options(term)) for name, term in terms.items()),
                *(tuple(map(float, globals_[n].values())) for n in TERMS[:2] if n in globals_),
            ),
            most_own=most_own, count=count, low=low, high=high, near=near,
            active_start=start, type_slots=type_slots, cutoffs=cutoffs,
        )  # fmt: skip

    globals_ = {}
    if "LJLKEnergyTerm" in terms:
        s = states["LJLKEnergyTerm"]
        globals_["LJLKEnergyTerm"] = {
            name: np.float32(getattr(s, f"global_{name}"))
            for name in ("lj_hbond_dis", "lj_hbond_OH_donor_dis", "lj_hbond_hdis", "max_dis",
                         "lj_dlin_sigma_factor")
        }  # fmt: skip
    if "ElecEnergyTerm" in terms:
        s = states["ElecEnergyTerm"]
        globals_["ElecEnergyTerm"] = {
            name: np.float32(getattr(s, name)) for name in ("D", "D0", "S", "min_dis", "max_dis")
        }
    if "HBondEnergyTerm" in terms:
        s = states["HBondEnergyTerm"]
        globals_["HBondEnergyTerm"] = (s.global_params, s.pair_params, s.polynomials)
    cutoff = max(
        [globals_[n]["max_dis"] for n in ("LJLKEnergyTerm", "ElecEnergyTerm") if n in globals_]
        + [float(t.param_db.scoring.ljlk.global_parameters.max_dis)
           for n, t in terms.items() if n == "LKBallEnergyTerm"],
        default=0.0,
    )  # fmt: skip
    hbond_cutoff = (
        float(globals_["HBondEnergyTerm"][0].max_ah_dist) if "HBondEnergyTerm" in terms else 0.0
    )
    cutoffs = {"all": max(cutoff, hbond_cutoff), "hbond": hbond_cutoff}
    if "LKBallEnergyTerm" in terms:
        # A bridge has energy in a window of the squared distance of its ends.
        defaults = terms["LKBallEnergyTerm"].defaults
        middle = (8.0 / 3.0) * defaults.lkb_water_dist**2
        window = middle + defaults.angle_overlap_A2 * np.array([-1.001, 1.001])
        cutoffs["bridge"] = tuple(float(x) for x in np.sqrt(np.maximum(window, 0.0)))
    return finish, lambda: made[-1][1].is_ready()


# Separations by terms and poses, which a relax asks for again at every stage.
# An entry holds what its key names.
_SEPARATIONS: dict = {}


def _separation_table(terms, topo) -> tuple:
    """Bond separations ``[term, pose, atom, atom]`` in the poses of ``topo``,
    as each term counts them, and the smallest of any term as a numpy array."""
    key = (_identity(*terms.values()), id(topo))
    entry = _SEPARATIONS.get(key)
    if entry is None:
        if len(_SEPARATIONS) >= 64:
            _SEPARATIONS.clear()
        table = _count_separations(terms, topo)
        entry = _SEPARATIONS[key] = as_jnp(table), table.min(axis=0), terms, topo
    return entry[:2]


def _count_separations(terms, topo) -> np.ndarray:
    from jtmol.pack.rotamer_scoring import _state

    shape = (topo.coords.shape[0], topo.coords.shape[1], topo.coords.shape[1])
    separation = np.full((4, *shape), MAX_COUNTPAIR_SEPARATION, dtype=np.int8)
    for k, name in enumerate(TERMS):
        if name not in terms:
            continue
        state = _state(terms[name], topo)
        if name != "HBondEnergyTerm":
            separation[k] = np.minimum(np.asarray(state.bonded_path_length), 100)
            continue
        h, a = (
            np.asarray(getattr(state.atom_params, f)) for f in ("donor_H_atom", "acceptor_atom")
        )
        row, i, j = np.nonzero((h >= 0)[:, :, None] & (a >= 0)[:, None, :])
        bonds = np.minimum(np.asarray(state.donor_acceptor_bond_sep)[row, i, j], 100)
        separation[k, row, h[row, i], a[row, j]] = bonds
        separation[k, row, a[row, j], h[row, i]] = bonds
    return separation


@attr.s(auto_attribs=True, frozen=True, slots=True)
class _Near:
    """Pairs of blocks near in the bond graph."""

    pairs: np.ndarray  # sorted codes, lower block times the number of blocks, plus upper
    # Where each starts in ``rows``, which has a row of ``separation`` (bond
    # separations ``[term, row, atom of the pair, atom of the pair]``) for every
    # type of the lower block and every type of the upper, -1 for none.
    start: np.ndarray
    rows: jax.Array
    separation: jax.Array
    # By block and type, whether an atom is within four bonds of the other
    # block, and where the rows of the lower and of the upper block start.
    reached: jax.Array
    base: tuple


# As the tables of bond separations. An entry holds what its key names.
_NEAR: dict = {}


def _near(scene, terms, kinds, slot_of_kind, type_slots) -> _Near:
    """The :class:`_Near` of blocks of some ``kinds`` (block and block type)."""
    links, pbt = _links(scene.pose_stack), scene.pose_stack.packed_block_types
    key = (_identity(*terms.values()), id(links), id(pbt), kinds.tobytes())
    entry = _NEAR.get(key)
    if entry is None:
        if len(_NEAR) >= 64:
            _NEAR.clear()
        tables = _near_tables(scene, terms, kinds, slot_of_kind, type_slots)
        entry = _NEAR[key] = tables, terms, links, pbt
    return entry[0]


def _near_tables(scene, terms, kinds, slot_of_kind, type_slots) -> _Near:
    near = scene.near()
    n_types, n_blocks = near.n_types, near.n_blocks
    if near.stack is None:
        none = np.zeros(0, dtype=np.int64)
        return _Near(
            none, none, jnp.full(8, -1, jnp.int32), jnp.zeros((4, 1, 1, 1), jnp.int8),
            jnp.zeros((1, 1), dtype=bool), (none, none),
        )  # fmt: skip
    keys = near.keys
    t_high, rest = keys % n_types, keys // n_types
    high, rest = rest % n_blocks, rest // n_blocks
    t_low, low = rest % n_types, rest // n_types

    def slot(block, kind):
        return slot_of_kind[np.searchsorted(kinds, block * n_types + kind)]

    code = low * n_blocks + high
    pairs, pair_of = np.unique(code, return_inverse=True)
    size = type_slots[pairs // n_blocks] * type_slots[pairs % n_blocks]
    start = np.cumsum(size) - size
    rows = np.full(padded_size("near rows", int(size.sum()), 64), -1, dtype=np.int32)
    rows[start[pair_of] + slot(low, t_low) * type_slots[high] + slot(high, t_high)] = (
        near.stack.index
    )
    separation, closest = _separation_table(terms, near.stack.topo)

    # By row, the atoms of the pair within reach of the other block.
    n_low = np.asarray(near.n_atoms)[np.asarray(near.stack.topo.block_type_ind)[:, 0]]
    of_low = np.arange(closest.shape[1])[None] < n_low[:, None]
    counts = (closest < 5) & (of_low[:, :, None] != of_low[:, None, :])
    reach = counts.any(axis=2)
    # By pair and type of either block, its atoms within reach of any type of
    # the other one. The rows of a pair are by lower type, then by upper.
    low, high = pairs // n_blocks, pairs % n_blocks
    n_slots = type_slots[low], type_slots[high]
    p, k = _expand(n_slots[0] * n_slots[1])
    row = rows[start[p] + k]
    slots = k // n_slots[1][p], k % n_slots[1][p]
    width = closest.shape[1] // 2
    reached, base, begin = [], [], 0
    for side in (0, 1):
        base.append(begin + np.cumsum(n_slots[side]) - n_slots[side])
        group = base[side][p] - begin + slots[side]
        real = row >= 0
        atoms = reach[row[real]]
        if side:  # the atoms of the upper block follow those of the lower
            at = n_low[row[real]][:, None] + np.arange(width)
            atoms = np.take_along_axis(atoms, np.minimum(at, 2 * width - 1), axis=1)
        order = np.argsort(group[real], kind="stable")
        groups, begins = np.unique(group[real][order], return_index=True)
        table = np.zeros((int(n_slots[side].sum()), width), dtype=bool)
        if len(groups):
            table[groups] = np.logical_or.reduceat(atoms[order, :width], begins, axis=0)
        reached.append(table)
        begin += len(table)
    reached = np.concatenate(reached)
    reached = _filled(reached, padded_size("reached", len(reached), 64), False)
    return _Near(pairs, start, as_jnp(rows), separation, as_jnp(reached), tuple(base))


# --------------------------------------------------------------------------- #
# Edges and their jobs.                                                        #
# --------------------------------------------------------------------------- #


@attr.s(auto_attribs=True, slots=True, eq=False)
class Edges:
    """Dense energies of the rotamer pairs of neighbouring blocks.

    The energy of rotamer ``i`` of ``low[e]`` with rotamer ``j`` of
    ``high[e]`` is ``energy[start[e] + i + j * stride[e]]``.
    """

    low: np.ndarray  # blocks, over all poses
    high: np.ndarray
    start: np.ndarray
    stride: np.ndarray
    energy: Any  # float32
    nonzero: np.ndarray  # whether any energy of the edge is not zero


# Lengths of a job's lists: the map of every tile of an edge's lower block with
# every tile of the upper one, the close pairs of tiles far in the bond graph
# without and with LK and near, the pairs for lk_ball, for its bridges and for
# hydrogen bonds, the tiles of the upper blocks, entries of the two sums, and
# edges. A job whose lists turn out longer runs again with longer ones on a
# CPU, and as two jobs on an accelerator.
_JOB = {
    True: dict(
        map=16384, x=8192, h=1536, n=3072, s=2560, l=262144, m=65536, b=32768, rank=2048, rows=3072,
        out=8192, edge=64,
    ),
    False: dict(
        map=524288, x=114688, h=24576, n=12288, s=0, l=24576, m=12288, b=6144, rank=65536,
        rows=49152, out=196608, edge=4096,
    ),
}  # fmt: skip


def _near_blocks(scene, tiles) -> tuple:
    """Pairs of blocks of a pose whose boxes are within the cutoff, the lower
    one first. Pairs of two blocks marked in ``scene.fixed`` are left out."""
    n_poses, n_blocks = scene.rs.n_rots_for_block.shape
    here = tiles.count.reshape(n_poses, n_blocks) > 0
    if not here.any():
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    low = tiles.low.astype(np.float64).reshape(n_poses, n_blocks, 3)
    high = tiles.high.astype(np.float64).reshape(n_poses, n_blocks, 3)
    gap = np.maximum(low[:, :, None] - high[:, None], low[:, None] - high[:, :, None])
    near = np.square(np.maximum(gap, 0.0)).sum(axis=-1) < tiles.cutoffs["all"] ** 2
    # Bonded blocks are edges however far apart, for the terms that follow bonds.
    pose, a, b = _links(scene.pose_stack).bonded_pairs.T
    near[pose, a, b] |= here[pose, a] & here[pose, b]
    near &= np.triu(np.ones((n_blocks, n_blocks), dtype=bool), 1)
    if scene.fixed is not None:
        fixed = scene.fixed.reshape(n_poses, n_blocks)
        near &= ~(fixed[:, :, None] & fixed[:, None, :])
    pose, a, b = np.nonzero(near)
    return pose * n_blocks + a, pose * n_blocks + b


def pair_energies(scene: Any, tiles: Tiles, weights: np.ndarray) -> Callable:
    """Start the weighted energies of the atom-pair terms, of every pair of
    rotamers of neighbouring blocks.

    Returns the function that waits for the :class:`Edges`.
    """
    rs = scene.rs
    layout, cpu = _layout(), jax.default_backend() == "cpu"
    n_all = rs.n_rots_for_block.size
    n_tiles, near = tiles.count.astype(np.int64), tiles.near
    first = np.cumsum(n_tiles) - n_tiles
    a, b = _near_blocks(scene, tiles)
    n_rots, rot0 = rs.n_rots_for_block.reshape(-1), rs.rot_offset_for_block.reshape(-1)
    pieces = -(-n_rots[a] // layout.row)
    need = {
        "map": n_tiles[a] * n_tiles[b], "rank": n_tiles[b], "out": pieces * n_rots[b],
        "edge": np.ones(len(a), dtype=np.int64),
    }  # fmt: skip
    per_pose = np.zeros(rs.n_rots_for_block.shape[0], dtype=np.int64)
    np.add.at(per_pose, a // rs.n_rots_for_block.shape[1], need["out"] * layout.row)
    check_pair_energies(int(per_pose.max(initial=0)))
    base = _JOB[cpu]
    # The edges go to jobs in order. One too long for a job has jobs of its own,
    # which share out the tiles of its upper block.
    load = np.max([need[name] / base[name] for name in need], axis=0)
    total_load = np.cumsum(load)
    parts = []
    begin = 0
    while begin < len(a):
        before = total_load[begin - 1] if begin else 0.0
        stop = max(int(np.searchsorted(total_load, before + 1.0, side="right")), begin + 1)
        step = max(_MOST * base["map"] // max(int(n_tiles[a[begin]]), 1), 1)
        whole = need["map"][begin] <= _MOST * base["map"]
        tiles_v = [(0, None)] if whole else [(v, step) for v in range(0, n_tiles[b[begin]], step)]
        parts += [(begin, stop, v, n) for v, n in tiles_v]
        begin = stop
    # Where the energies of an edge start. A zero at the end, and a length that
    # graphs of similar size share.
    start = (np.cumsum(need["out"]) - need["out"]) * layout.row
    total = int(need["out"].sum()) * layout.row
    longest = scale_for(max([need["out"][i:j].sum() / base["out"] for i, j, *_ in parts] + [1.0]))
    if not cpu:  # a job writes rows of its full length
        total += longest * base["out"] * layout.row
    total = padded_size("pair energies", total + 1, 1024, 4.0)

    code = a * n_all + b
    at = np.searchsorted(near.pairs, code)
    at[at == len(near.pairs)] = 0
    is_near = near.pairs[at] == code if len(near.pairs) else np.zeros(len(a), dtype=bool)
    at = np.where(is_near, at, 0)
    if not len(near.pairs):
        near_start = active_start = np.zeros(len(a), dtype=np.int64)
    else:
        near_start, active_start = near.start[at], tiles.active_start[at]
    columns = {
        "map": np.cumsum(need["map"]) - need["map"],
        "rank": np.cumsum(need["rank"]) - need["rank"],
        "out": np.cumsum(need["out"]) - need["out"],
        "tile_u": first[a], "tiles_u": n_tiles[a], "tile_v": first[b], "tiles_v": n_tiles[b],
        "rot_u": rot0[a], "rot_v": rot0[b], "n_rot_u": n_rots[a], "n_rot_v": n_rots[b],
        "pieces_u": pieces, "types": tiles.type_slots[b],
        "near": np.where(is_near, near_start, -1),
        "active_u": np.where(is_near, active_start, 0),
        "active_v": np.where(is_near, active_start + n_tiles[a], 0),
    }  # fmt: skip
    table = np.stack([columns[name] for name in _EDGE]).astype(np.int64)
    last = np.iinfo(np.int32).max
    fill = {"map": last, "rank": last, "out": last, "near": -1, "tiles_u": 1, "pieces_u": 1}
    blank = np.tile(np.array([[fill.get(name, 0)] for name in _EDGE], np.int32), (1, base["edge"]))
    starts = np.array([name in ("map", "rank", "out") for name in _EDGE])[:, None]

    row_of = {name: k for k, name in enumerate(_EDGE)}

    def make(q):
        i, j, v, n = parts[q]
        mine = table[:, i:j] - np.where(starts, table[:, i : i + 1], 0)
        n_map = int(need["map"][i:j].sum())
        if n is not None:
            n = min(n, int(mine[row_of["tiles_v"], 0]) - v)
            mine[row_of["tiles_v"]] = n
            for name in ("tile_v", "active_v"):
                mine[row_of[name]] += v
            n_map = int(mine[row_of["tiles_u"], 0]) * n
        edge = blank.copy()
        edge[:, : j - i] = mine
        n_out = int(need["out"][i:j].sum())
        return {"edge": edge, "n_map": np.int32(n_map), "n_out": np.int32(n_out)}, n_map, n_out

    w = as_jnp(weights, dtype=np.float32)
    shapes = tuple(x.shape for x in tiles.arrays.values())

    def name(scale, scale_out):
        return (*shapes, scale, scale_out, tiles.key)

    def compiled(scale, scale_out):
        size = {name: n * scale for name, n in base.items()}
        size |= {"edge": base["edge"], "out": base["out"] * scale_out}
        key = ("job", *tiles.key, *size.items())
        return size, _compiled_for(
            key, lambda: _run_job(tiles.static, layout, size, tiles.cutoffs), tiles.terms, (3,)
        )

    def scales(q):
        i, j, _, n = parts[q]
        job, n_map, n_out = make(q)
        over = [n_map / base["map"], need["rank"][i:j].sum() / base["rank"] if n is None else 0.0]
        fits = max(scale_for(max(over)), _FITS.get((n_map, n_out), 1))
        return job, fits, scale_for(n_out / base["out"])

    def run(q, scale, job, scale_out):
        """The result of a job whose lists fit, and what they were padded to."""
        while True:
            size, fn = compiled(scale, scale_out)
            # A thread keeps the memory of its last job.
            kept = _MEMORY.__dict__.setdefault("work", {})
            work = kept.pop(scale, None) if scale <= _MOST else None
            result, work = fn(tiles.arrays, w, job, _work(layout, size) if work is None else work)
            if scale <= _MOST:
                kept[scale] = work
            if not cpu:
                return result
            worst = _overfull(size, result[2])
            if worst <= 1.0:
                _STARTED[name(scale, scale_out)] = None
                return result
            scale *= scale_for(worst)
            longer(job, scale)

    def halves(part):
        """The two jobs that share the edges of a job, or the tiles of its
        only edge; None for a single tile."""
        i, j, v, n = part
        if j - i > 1:
            middle = (i + j) // 2
            return [(i, middle, v, n), (middle, j, v, n)]
        n = min(int(n_tiles[b[i]]) - v, n or last)
        return [(i, j, v, n // 2), (i, j, v + n // 2, n - n // 2)] if n > 1 else None

    def longer(job, scale):
        if len(_FITS) >= 65536:
            _FITS.clear()
        _FITS[int(job["n_map"]), int(job["n_out"])] = scale

    def edges(energy, nonzero):
        touched = np.zeros(len(a), dtype=bool)
        for i, j, x in nonzero:
            touched[i:j] |= x
        return Edges(a, b, start, pieces * layout.row, energy, touched)

    if not cpu:
        # Jobs that overfilled a list before are shared out at once.
        q = 0
        while q < len(parts):
            _, n_map, n_out = make(q)
            shorter = halves(parts[q]) if (n_map, n_out) in _OVERFULL else None
            parts[q : q + 1] = shorter or parts[q : q + 1]
            q += not shorter
    jobs = [scales(q) for q in range(len(parts))]
    if cpu:
        if len(_STARTED) >= 4096:
            _STARTED.clear()
        energy = np.zeros(total, dtype=np.float32)
        lock = threading.Lock()

        def keep(q):
            job, scale, scale_out = jobs[q]
            out, nonzero, _ = run(q, scale, job, scale_out)
            i, j, _, n = parts[q]
            begin, used = int(start[i]), int(job["n_out"])
            values, here = (
                np.asarray(out)[:used].reshape(-1),
                slice(begin, begin + used * layout.row),
            )
            if n is None:
                energy[here] = values
            else:
                with lock:
                    energy[here] += values
            return np.asarray(nonzero)[: j - i]

        # The longest first, so that none is left for the end.
        order = sorted(range(len(parts)), key=lambda q: -int(jobs[q][0]["n_map"]))
        kept = side_by_side(keep, order, _STARTED, lambda q: name(*jobs[q][1:]))
        nonzero = [(*parts[q][:2], x) for q, x in zip(order, kept)]
        return lambda: edges(energy, nonzero)
    done = [run(q, scale, job, out) for q, (job, scale, out) in enumerate(jobs)]

    def finish():
        energy = jnp.zeros(total, dtype=jnp.float32)
        nonzero = []
        q = 0
        while q < len(parts):  # it gets longer
            job, scale, scale_out = jobs[q]
            worst = _overfull(compiled(scale, scale_out)[0], np.asarray(done[q][2]))
            shorter = halves(parts[q]) if worst > 1.0 else None
            if shorter:  # the code for longer lists takes seconds to compile
                if len(_OVERFULL) >= 65536:
                    _OVERFULL.clear()
                _OVERFULL.add((int(job["n_map"]), int(job["n_out"])))
                for part in shorter:
                    parts.append(part)
                    jobs.append(scales(len(parts) - 1))
                    job, scale, scale_out = jobs[-1]
                    done.append(run(len(parts) - 1, scale, job, scale_out))
                q += 1
                continue
            while worst > 1.0:
                scale *= scale_for(worst)
                longer(job, scale)
                done[q] = run(q, scale, job, scale_out)
                worst = _overfull(compiled(scale, scale_out)[0], np.asarray(done[q][2]))
            out, some, _ = done[q]
            (i, j, *_), done[q] = parts[q], None
            with jax.enable_x64(True):
                energy = _write_rows(energy, out, index_type(total)(start[i]))
            nonzero.append((i, j, np.asarray(some)[: j - i]))
            q += 1
        return edges(energy, nonzero)

    return finish


# How many times the lengths of ``_JOB`` a job is made with.
_MOST = 4
# The memory a thread's jobs work in, by that multiple.
_MEMORY = threading.local()
# The lengths, as multiples of those of ``_JOB``, that held a job of so many
# pairs of tiles and rows when the usual ones did not, and the jobs of an
# accelerator that they did not hold.
_FITS: dict = {}
_OVERFULL: set = set()


def scale_for(x: float) -> int:
    """The power of four that is at least ``x``: few lengths, so few compiled
    functions."""
    return 4 ** max(int(np.ceil(np.log2(max(x, 1.0) - 1e-9) / 2)), 0)


def _overfull(size, found) -> float:
    """How many times the longest list of a job overfills its length."""
    return max([int(c) / size[name] for name, c in zip(_COUNTED, np.asarray(found)) if c] + [0.0])


@partial(jax.jit, donate_argnums=0)
def _write_rows(energy, rows, start):
    here = jax.lax.dynamic_slice_in_dim(energy, start, rows.size)
    return jax.lax.dynamic_update_slice_in_dim(energy, here + rows.reshape(-1), start, 0)


# For :func:`side_by_side`: by the compiled function and its shapes.
_STARTED: dict = {}


def no_edges() -> Edges:
    none = np.zeros(0, dtype=np.int64)
    return Edges(none, none, none, none, np.zeros(1, dtype=np.float32), none.astype(bool))


def with_sparse(rs: Any, edges: Edges, table: Any) -> Edges:
    """``edges`` with the sparse rotamer-pair energies ``table`` added.

    Every entry of ``table`` is on a pair of blocks with the lower one first.
    """
    table = table.tocoo()
    n_all = rs.n_rots_for_block.size
    block = rs.pose_for_rot * rs.n_rots_for_block.shape[1] + rs.block_ind_for_rot
    n_rots, rot0 = rs.n_rots_for_block.reshape(-1), rs.rot_offset_for_block.reshape(-1)
    code = edges.low * n_all + edges.high
    here = block[table.row] * n_all + block[table.col]
    missing = np.setdiff1d(here, code)
    if len(missing):
        low, high = missing // n_all, missing % n_all
        size = n_rots[low] * n_rots[high]
        # They follow the other energies of their pose, which stay together.
        n_blocks = rs.n_rots_for_block.shape[1]
        begins = np.append(edges.start, 0)
        if len(edges.low):
            begins[-1] = edges.start[-1] + edges.stride[-1] * n_rots[edges.high[-1]]
        at = begins[np.searchsorted(edges.low, (low // n_blocks + 1) * n_blocks)]
        before = np.append(0, np.cumsum(size))
        edges = Edges(
            np.concatenate([edges.low, low]),
            np.concatenate([edges.high, high]),
            np.concatenate(
                [
                    edges.start + before[np.searchsorted(at, edges.start, side="right")],
                    at + before[:-1],
                ]
            ),
            np.concatenate([edges.stride, n_rots[low]]),
            np.insert(np.asarray(edges.energy), np.repeat(at, size), np.float32(0.0)),
            np.concatenate([edges.nonzero, np.zeros(len(low), dtype=bool)]),
        )
        order = np.argsort(edges.low * n_all + edges.high)
        edges = attr.evolve(
            edges,
            **{f: getattr(edges, f)[order] for f in ("low", "high", "start", "stride", "nonzero")},
        )
        code = edges.low * n_all + edges.high
    if not table.nnz:
        return edges
    e = np.searchsorted(code, here)
    at = (
        edges.start[e]
        + table.row
        - rot0[edges.low[e]]
        + (table.col - rot0[edges.high[e]]) * edges.stride[e]
    )
    edges.nonzero[e] = True
    if isinstance(edges.energy, np.ndarray):
        edges.energy[at] += table.data.astype(np.float32)
        return edges
    length = padded_size("bonded entries", len(at), 256)
    size = edges.energy.size
    at = np.concatenate([at, np.full(length - len(at), size)]).astype(index_type(size))
    values = np.concatenate([table.data, np.zeros(length - len(table.data))]).astype(np.float32)
    with jax.enable_x64(True):
        return attr.evolve(edges, energy=_add_entries(edges.energy, at, values))


@jax.jit
def _add_entries(energy, at, values):
    return energy.at[at].add(values, mode="drop")


def to_sparse(rs: Any, edges: Edges) -> Any:
    """The energies of ``edges`` that are not zero, as a sparse matrix of rotamers."""
    n = rs.n_rotamers_total
    n_rots, rot0 = rs.n_rots_for_block.reshape(-1), rs.rot_offset_for_block.reshape(-1)
    wide = n_rots[edges.high]
    e, k = _expand(n_rots[edges.low] * wide)
    i, j = k // wide[e], k % wide[e]
    energy = np.asarray(edges.energy)[edges.start[e] + i + j * edges.stride[e]]
    real = energy != 0
    rows, columns = (rot0[edges.low[e]] + i)[real], (rot0[edges.high[e]] + j)[real]
    return sparse.csr_matrix((energy[real].astype(np.float64), (rows, columns)), shape=(n, n))


# Rotamers to a call of the energies inside rotamers.
_OWN = {True: 128, False: 4096}


def _run_own(static, n_rots, most):
    """The compiled function of the energies inside ``n_rots`` rotamers.

    ``most`` holds, by list of directed pairs, how many a rotamer has at most.
    """

    def run(arrays, weights, rot, n_real):
        t = {**static, **arrays}
        rot = jnp.where(jnp.arange(n_rots) < n_real, rot, rot[0])
        real_rot = (jnp.arange(n_rots) < n_real)[:, None]
        site = t["rot_sites"][rot]
        real = (site >= 0) & real_rot
        site = jnp.maximum(site, 0)
        row = t["own row"][rot]
        total = jnp.zeros(n_rots, dtype=jnp.float32)

        def separations(row, u, v):
            at = (side.value("atom", lambda x: x).astype(jnp.int32) for side in (u, v))
            at_u, at_v = (expand(x) for expand, x in zip((_u, _v), at))

            def sep(k):
                return t["own separation"][k, row[:, None, None], at_u, at_v].astype(jnp.int32)

            return sep

        if "LJLKEnergyTerm" in t["terms"] or "ElecEnergyTerm" in t["terms"]:
            sites = _Sites.of_sites(t, site, ("main", "lk", "separation"))
            energy = _main_energies(t, sites, sites, separations(row, sites, sites), weights, True)
            later = jnp.triu(jnp.ones(energy.shape[1:], dtype=bool), 1)
            kept = later & _u(real) & _v(real)
            total = total + jnp.sum(jnp.where(kept, energy, 0.0), axis=(1, 2))

        tile, place = site // t["bits"].shape[1], site % t["bits"].shape[1]
        bits = jnp.where(real, t["bits"][tile, place], 0)
        width = site.shape[1]
        score = {"l": _lk_ball_energies, "m": _bridge_energies, "b": _hbond_energies}
        for name, p, q, _ in _directed_lists(t, t["cutoffs"]):
            if not most[name]:
                continue
            kept = ((_u(bits) & p) != 0) & ((_v(bits) & q) != 0)
            kept = (kept & ~jnp.eye(width, dtype=bool)).reshape(-1)
            fields = {"at": jnp.arange(kept.size, dtype=jnp.int32)}
            found, count = _compact(kept, fields, most[name] * n_rots, {})
            at = found["at"]
            owner, i, j = at // width**2, at // width % width, at % width
            kinds = ("hbond" if name == "b" else "lk_ball", "separation")
            u, v = (_Sites.of_sites(t, site[owner, x][:, None], kinds) for x in (i, j))
            energy = score[name](t, u, v, separations(row[owner], u, v), weights)[:, 0, 0]
            energy = jnp.where(jnp.arange(len(at)) < count, energy, 0.0)
            total = total.at[owner].add(energy.astype(jnp.float32))
        return total

    return run


def own_energies(scene: Any, tiles: Tiles, weights: np.ndarray) -> Callable:
    """Start the weighted energies of the atom-pair terms inside every rotamer.

    Returns the function that waits for them.
    """
    from jtmol.pack.rotamer_scoring import _chunks, _map_chunks

    size = _OWN[jax.default_backend() == "cpu"]
    w = as_jnp(weights, dtype=np.float32)
    key = ("own", *tiles.key, size, *tiles.most_own.items())
    fn = _compiled_for(
        key,
        lambda: _run_own({**tiles.static, "cutoffs": tiles.cutoffs}, size, tiles.most_own),
        tiles.terms,
    )

    def call(idx, count):
        rot = idx.astype(np.int32)
        return np.asarray(fn(tiles.arrays, w, rot, np.int32(count)), dtype=np.float64)[:count]

    n = scene.rs.n_rotamers_total
    key = (fn, *(x.shape for x in tiles.arrays.values()))
    if jax.default_backend() != "cpu":
        done = [
            fn(tiles.arrays, w, idx.astype(np.int32), np.int32(count))
            for idx, count in _chunks(n, size)
        ]
        return lambda: jnp.concatenate(done) if len(done) > 1 else done[0]
    parts = _map_chunks(call, _chunks(n, size), key)
    return lambda: np.concatenate([*parts(), np.zeros(0)])
