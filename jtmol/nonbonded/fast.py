"""Same-topology batched nonbonded, equal to :func:`s2_energies` up to
reduction order.

It evaluates the bundle of :func:`~jtmol.nonbonded.multipose.setup_s2` and
differs from :func:`~jtmol.nonbonded.multipose.s2_energies` in three ways:

1. **Scatter-free backward.** Reverse mode turns every ``coords[edge]`` gather
   into a scatter-add that collides on each atom with more than one edge, and
   on a GPU that scatter costs more than the forward pass it belongs to.
   ljlk and elec are *analytic-force* (the pair force is a plain jvp through
   the scalar pair distance). Their weighted total keeps one coefficient per
   pair, and each atom sums that coefficient times the vector to its partner
   along its rows of the pair list (:func:`row_list`, :func:`_row_forces`).
   On a CPU, where a scatter is a plain loop, they are scatter-adds instead.
   lk_ball writes the forces of each pair on its atoms and its water sites
   with the pair's weighted energy, and its reverse pass sums them along such
   rows and takes the forces on the sites to the atoms that place them
   (:func:`_make_lkball`). hbond does the same with the forces on the five
   atoms of an edge through a table of incident edges (:func:`_make_hbond`).
   The rows and tables are arrays like the lists, so a rebuilt list and
   another structure of the same padded size keep the compiled code. The
   forward math is that of :func:`s2_energies`, so the gradient matches to
   reduction order.

2. **Bridge-split lk_ball forward.** The
   generic ``_eval_full`` runs the full ``lk_ball_pair`` - including the
   ``[MW, MW]`` water-water bridge log-sum-exp, ~85% of
   lk_ball's cost - on *every* directed edge, then zeroes the ungated ones with
   ``jnp.where``. But the polar->occluder gate is static (topology-fixed), and
   the bridge is nonzero only where ``is_donor[j] | is_acceptor[j]``. The build
   pre-filters to (A) the gated edge subset for iso/desolvation and (B) the much
   smaller donor/acceptor-j subset for the bridge, and place waters only on the
   static polar-atom set. Dropped edges contribute exactly zero.

3. **Static lk_ball parameters.** The per-edge type parameters depend only on
   the topology, so they are gathered once at build time instead of once per
   pose per call.

``jtmol/tests/test_nonbonded_fast.py`` holds it equal to :func:`s2_energies`
in float64. Every per-pair potential is that of the score terms. Only the
backward accumulation and the lk_ball edge/water enumeration differ.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache, partial, reduce
from types import SimpleNamespace
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.nonbonded.multipose import (
    S2Bundle,
    _LJLKGlobals,
    _LKBALL_ATOM,
    _SIDE_FIELDS,
)
from jtmol.score.common import distance, take
from jtmol.score.common.geom import _cross
from jtmol.score.common.count_pair import MAX_COUNTPAIR_SEPARATION, connectivity_weight
from jtmol.score.hbond.potentials import hbond_pair_V
from jtmol.score.ljlk.ljlk_energy_term import _Side
from jtmol.score.common.take import (
    IN_RANGE,
    in_rows,
    paired,
    run_sums,
    settled,
    stable_argsort,
    sum_terms,
    take_arrays,
    take_points,
    unpaired,
)
from jtmol.score.common.palette import kept_on
from jtmol.score.ljlk.ljlk_energy_term import palette_parameters
from jtmol.score.ljlk.params import LJTypeParams
from jtmol.score.ljlk.potentials import (
    lj_atr_rep,
    lj_atr_rep_at,
    lj_constants,
    lk_at,
    lk_constants,
    lk_isotropic_pair,
)
from jtmol.score.elec.potentials import elec_pair
from jtmol.score.lk_ball.potentials import (
    HYBRIDIZATION_RING,
    HYBRIDIZATION_SP2,
    HYBRIDIZATION_SP3,
    LK_BALL_DEFAULTS as _DEF,
    _LKB_WATER_ANGLE_RING,
    _LKB_WATER_ANGLE_SP2,
    _LKB_WATER_ANGLE_SP3,
    _LKB_WATER_TORS_RING,
    _LKB_WATER_TORS_SP2,
    _LKB_WATER_TORS_SP3,
    lj_sigma,
    lk_isotropic_pair_simplified,
)
from jtmol.score.score_types import ScoreType

_ATR, _REP, _LK = ScoreType.fa_ljatr, ScoreType.fa_ljrep, ScoreType.fa_lk
_EL = ScoreType.fa_elec
_ISO, _BALL, _BRIDGE, _UNCPL = (
    ScoreType.lk_ball_iso,
    ScoreType.lk_ball,
    ScoreType.lk_bridge,
    ScoreType.lk_bridge_uncpl,
)
_HB = ScoreType.hbond

# Width in Angstrom of the fade of the solvation energy to zero at its cutoff.
_FAR_FADE_WIDTH = 1.5

_LJ4 = (_ATR, _REP, _LK, _EL)
_LK4 = (_ISO, _BALL, _BRIDGE, _UNCPL)


# --------------------------------------------------------------------------- #
# shared helpers                                                              #
# --------------------------------------------------------------------------- #
def _dd(c, ei, ej):
    """Edge diff/dist with the substrate's exact coincident-atom guard."""
    if jax.default_backend() == "cpu":
        # A reduction over the three components is a library call on a CPU
        # and costs several times the sum written out.
        ci, cj = _rows_of(c, ei), _rows_of(c, ej)
        diff = ci - cj
        d2 = sum((ci[..., k] - cj[..., k]) ** 2 for k in range(3))
    else:
        diff = c[..., ei, :] - c[..., ej, :]  # [..., E, 3]
        d2 = jnp.sum(diff * diff, -1)  # [..., E]
    safe = d2 > 1e-6
    dist = jnp.where(safe, jnp.sqrt(jnp.where(safe, d2, 1.0)), 0.1)
    return diff, dist, safe


def _flat_rows(P, idx, n):
    """Positions of the rows ``idx`` ``[E]`` of each of ``P`` arrays of ``n``
    rows that are laid end to end, ``[P, E]``."""
    return idx if P == 1 else idx + jnp.arange(P, dtype=idx.dtype)[:, None] * n


def _rows_of(x, idx):
    """``x[..., idx, :]`` for ``x`` ``[n, k]``, or ``x[:, idx]`` for ``x``
    ``[P, n, ...]``, and ``idx`` ``[E]``, the indices in range.

    A CPU reads the flat array at offsets: a gather along the second axis
    is laid out with the index axis first there and is transposed after.
    """
    if jax.default_backend() != "cpu":
        return x[..., idx, :] if x.ndim == 2 else x[:, idx]
    if x.ndim == 2:
        return x.at[idx].get(**IN_RANGE)
    P, n = x.shape[:2]
    rows = x.reshape((P * n,) + x.shape[2:]).at[_flat_rows(P, idx, n)].get(**IN_RANGE)
    return rows.reshape((P,) + idx.shape + x.shape[2:])


def _points_of(c, idx):
    """The points of ``c`` ``[P, n, 3]`` that ``idx`` ``[E, k]`` reads, as
    :func:`~jtmol.score.common.take.take_points` gives them, ``[P, E]``."""
    at = idx[None] + c.shape[1] * jnp.arange(c.shape[0], dtype=idx.dtype)[:, None, None]
    return take_points(c.reshape(-1, 3), [at[..., k] for k in range(idx.shape[-1])])


def _add_rows(total, idx, rows):
    """``total`` ``[P, n, ...]`` with ``rows`` ``[P, E, ...]`` added to its
    rows ``idx`` ``[E]``, the indices in range. A scatter-add, for a CPU."""
    P, n = total.shape[:2]
    at = _flat_rows(P, idx, n).reshape(-1)
    flat = total.reshape((P * n,) + total.shape[2:])
    flat = flat.at[at].add(rows.reshape((-1,) + rows.shape[2:]), **IN_RANGE)
    return flat.reshape(total.shape)


# --------------------------------------------------------------------------- #
# pair lists in rows, for accelerators                                         #
# --------------------------------------------------------------------------- #
# Entries of a row of each pair list. An atom has few pairs of list B.
_ROW = {"half": 16, "lk_a": 16, "lk_b": 4}
# An entry of a row holds the second atom of its pair in the low bits and the
# count-pair classes of the pair, two bits each, above them.
_ATOM_BITS = 24


def count_class(separation):
    """0, 1 or 2 for the count-pair weights 0, 0.2 and 1 of a bond separation
    (:func:`~jtmol.score.common.count_pair.connectivity_weight`)."""
    return (separation >= 4) * 1 + (separation > 4) * 1


def _class_weight(entry, k=0):
    """Count-pair weight of the class number ``k`` of the entries of a row."""
    code = (entry >> (_ATOM_BITS + 2 * k)) & 3
    weight = lambda x: jnp.asarray(x, jnp.float32)
    return jnp.where(code == 2, weight(1.0), jnp.where(code == 1, weight(0.2), weight(0.0)))


def row_list(i, j, classes, n_i: int, n_j: int, width: int, cap=None) -> dict:
    """The pairs ``(i, j)``, sorted by ``i``, as the rows the evaluation reads.

    ``classes`` are the count-pair classes of the pairs. A pair of weight zero
    in all of them, two atoms three bonds apart or closer, is left out.
    ``n_i`` and ``n_j`` are the numbers of atoms (or of polar atoms) the two sides count in, and
    ``width`` is the number ``W`` of entries of a row. The result holds

    ``idx`` ``[R, W]``, ``atom`` ``[R]``
        The pairs of an atom ``i`` fill rows of their own, one after the
        other. ``atom`` is the atom of a row and ``idx`` the second atoms
        with the classes above them. An entry without a pair is zero: of
        class 0, it has weight 0.
    ``run`` ``[n_i, 2]``
        The rows of every atom: first row and number of rows.
    ``back`` ``[Rb, W]``, ``back_atom`` ``[Rb]``, ``back_run`` ``[n_j, 2]``
        The same seen from ``j``: the positions ``row * W + column`` of
        the pairs of an atom ``j`` in ``idx``, -1 in an entry without one.
    ``run_k``, ``back_run_k``
        Counters of the length of the longest run.

    Forces are then sums along rows and along runs, and the arrays written on
    the way have the size of the list, where a table with a line per atom has
    the width of its longest line.

    ``cap(name, count)`` gives the padded number of rows (``"rows"``,
    ``"back"``) and length of the longest run (``"run"``, ``"back_run"``).
    """
    i, j, classes = np.asarray(i), np.asarray(j), np.asarray(classes)
    counted = classes != 0
    i, j, classes = i[counted], j[counted], classes[counted]
    cap = cap or (lambda name, count: count)

    def rows(group, n, name, run_name):
        """The slot of every entry of the sorted ``group``, the number of
        rows, their groups and the runs."""
        slot, owner, run = in_rows(np.bincount(group, minlength=n), width)
        owner = _pad_end(owner, cap(name, owner.size), 0)
        k = np.arange(cap(run_name, int(run[:, 1].max(initial=0))), dtype=np.int32)
        return slot, owner.size, owner, run, k

    slot, n_rows, atom, run, run_k = rows(i, n_i, "rows", "run")
    idx = np.zeros((n_rows * width,), np.int32)
    idx[slot] = j | (classes << _ATOM_BITS)
    order = stable_argsort(j, n_j)
    at, n_back, back_atom, back_run, back_run_k = rows(j[order], n_j, "back", "back_run")
    back = np.full((n_back * width,), -1, np.int32)
    back[at] = slot[order]
    return {
        "idx": idx.reshape(-1, width),
        "atom": atom,
        "run": run,
        "run_k": run_k,
        "back": back.reshape(-1, width),
        "back_atom": back_atom,
        "back_run": back_run,
        "back_run_k": back_run_k,
    }


_ROW_ARRAYS = (
    "idx", "atom", "run", "run_k", "back", "back_atom", "back_run", "back_run_k",
)  # fmt: skip


def _from_back(L, held):
    """The arrays ``held`` ``[P, R, W]`` of the pairs of ``L`` in the order
    of its back rows, ``[P, Rb, W]``, zero in entries without a pair, and
    ``atom`` of the pair of every entry ``[Rb, W]``."""
    P, R, width = held[0].shape
    size = R * width
    on, slot = L["back"] >= 0, jnp.maximum(L["back"], 0)
    at = slot + size * jnp.arange(P, dtype=slot.dtype)[:, None, None]
    return [jnp.where(on, x.reshape(-1)[at], 0) for x in held], L["atom"][slot // width]


def _rows_with(x, idx):
    """``x[:, idx]`` ``[P, R, W]`` or ``[P, R, 1]`` for the components of
    points ``x`` ``[P, n, 3]``: three arrays. ``idx`` is ``[R, W]``, or
    ``[R]`` for a point that belongs to the row."""
    points = x[:, idx]
    return tuple(points[..., d] if idx.ndim == 2 else points[..., d][..., None] for d in range(3))


# --------------------------------------------------------------------------- #
# structure arrays - everything the evaluation reads that depends on the pose  #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class S2Static:
    """Constants of the S2 evaluation that depend on the database only.

    Every structure scored with one parameter database shares them, so a
    function compiled with them captured serves all those structures.
    """

    soft_core_rep_cap: Any
    lj_globals: Any  # _LJLKGlobals
    elec_globals: Any  # D, D0, S, min_dis, max_dis
    kt: Any  # lk_ball term: water count and defaults
    hb_globals: Any  # HBondGlobalParams


def s2_static(bundle: S2Bundle) -> S2Static:
    es = bundle.es
    return S2Static(
        soft_core_rep_cap=bundle.lt.soft_core_rep_cap,
        lj_globals=_LJLKGlobals(bundle.ls),
        elec_globals=SimpleNamespace(
            D=es.D, D0=es.D0, S=es.S, min_dis=es.min_dis, max_dis=es.max_dis
        ),
        kt=bundle.kt,
        hb_globals=bundle.hs.gp,
    )


# The constants of a pair of parameter sets, in the order of the columns of
# their tables: what the pair functions of LJ, LK and lk_ball read besides the
# distance. A pair reads one line of a table.
_LJ_PART = ("sigma", "epsilon", "fade_from", "fade_rate", "fade", "fade_slope")
_LK_PART = ("ramp_from", "ramp_to", "ramp_rate", "plateau", "ramp2", "ramp3", "far", "far_slope")
_LK_SIDE = ("radius", "rate", "scale")
_LJ_COLUMNS = (
    *(("lj", f) for f in _LJ_PART),
    *(("lk", f) for f in _LK_PART),
    *(("lk", f"{f}{k}") for k in (0, 1) for f in _LK_SIDE),
)
_LK_COLUMNS = (
    *(("iso", f) for f in _LK_PART),
    *(("iso", f"{f}0") for f in _LK_SIDE),
    ("pair", "j_lj_radius"),
)


@partial(jax.jit, static_argnums=(1, 2))
def _pair_constants(sets, lj_globals: tuple, lk_defaults: tuple) -> dict:
    """The tables of :class:`PairTypes` for the parameter sets ``sets``
    ``[T, len(_SIDE_FIELDS)]``. The pairs count in full."""
    T = sets.shape[0]
    G = SimpleNamespace(**dict(lj_globals))
    first, second = jnp.repeat(jnp.arange(T), T), jnp.tile(jnp.arange(T), T)
    side = lambda at: _Side(
        **{
            f: sets[at, k] > 0.5 if f.startswith("is_") else sets[at, k]
            for k, f in enumerate(_SIDE_FIELDS)
        }
    )
    ip, jp = side(first), side(second)
    lj = lj_constants(jnp.full(T * T, MAX_COUNTPAIR_SEPARATION), ip, jp, G)
    cut = jnp.asarray(G.max_dis, sets.dtype)
    carbons = ip.is_carbon_lk & jp.is_carbon_lk
    desolvation = lambda i, j: (i.lj_radius, i.lk_dgfree, i.lk_lambda, j.lk_volume)
    full = jnp.ones((), sets.dtype)
    lk = lk_constants(
        lj["sigma"], carbons, [desolvation(ip, jp), desolvation(jp, ip)], full,
        cut - _FAR_FADE_WIDTH, cut,
    )  # fmt: skip
    prm = {f"{s}_{f}": getattr(v, f) for s, v in (("i", ip), ("j", jp)) for f in _SIDE_FIELDS}
    sigma = _lk_sigma(prm, SimpleNamespace(**dict(lk_defaults)))
    iso = lk_constants(sigma, carbons, [desolvation(ip, jp)], full, *_LK_FADE)
    made = {"lj": lj, "lk": lk, "iso": iso, "pair": prm}
    table = lambda columns: jnp.stack(
        [jnp.asarray(made[group][f], sets.dtype) for group, f in columns], -1
    ).reshape(T, T, -1)
    return {"lj": table(_LJ_COLUMNS), "lk": table(_LK_COLUMNS)}


def _constants_of(table, columns, ti, tj) -> dict:
    """The constants of the pairs of the parameter sets ``ti`` and ``tj``, by
    group and name."""
    at = ti.astype(jnp.int32) * table.shape[0] + tj.astype(jnp.int32)
    row = table.reshape(-1, table.shape[-1])[at]
    out: dict = {}
    for k, (group, f) in enumerate(columns):
        out.setdefault(group, {})[f] = row[..., k]
    return out


_LJ_GLOBALS = (
    "lj_hbond_dis", "lj_hbond_OH_donor_dis", "lj_hbond_hdis", "max_dis", "lj_dlin_sigma_factor",
)  # fmt: skip
_LK_GLOBALS = ("lj_hbond_dis", "lj_hbond_OH_donor_dis", "lj_hbond_hdis")


def pair_types(param_db, lj_globals, kt) -> "PairTypes":
    """The parameter sets of the atom types of ``param_db`` under the global
    parameters of the LJ and LK term and of the lk_ball term ``kt``.

    They follow from these values alone, and equal values give one object, so
    structures of different palettes read one table and no structure changes
    the table of another.
    """
    values = lambda of, names: tuple((f, float(getattr(of, f))) for f in names)
    with jax.core.eval_context(), jax.default_device(jax.devices("cpu")[0]):
        params = LJTypeParams.from_database(param_db.scoring.ljlk, param_db.chemical)
        columns = [np.asarray(getattr(params, f)).astype(np.float64) for f in _SIDE_FIELDS]
    # And the zeros of an atom slot without a type. They are numbered in the
    # order of the database, which lists the types of the biopolymers first.
    rows = np.append(np.zeros((1, len(columns))), np.stack(columns, 1), 0)
    sets = np.array(list(dict.fromkeys(map(tuple, rows.tolist()))))
    key = values(lj_globals, _LJ_GLOBALS), values(kt.defaults, _LK_GLOBALS)
    with _TYPES_LOCK:
        # in either precision mode, which rounds the constants differently
        x64 = bool(jax.config.jax_enable_x64)
        return _pair_types(*key, sets.shape, sets.tobytes(), x64)


_TYPES_LOCK = threading.Lock()


@lru_cache(maxsize=16)
def _pair_types(lj_globals, lk_defaults, shape, sets, x64) -> "PairTypes":
    return PairTypes(lj_globals, lk_defaults, np.frombuffer(sets).reshape(shape))


class PairTypes:
    """The sets of LJ and LK parameters an atom can have, ``sets`` ``[n,
    len(_SIDE_FIELDS)]``, numbered in that order, and the constants of every
    pair of them."""

    def __init__(self, lj_globals: tuple, lk_defaults: tuple, sets):
        self._globals = lj_globals, lk_defaults
        self._sets = sets
        self._number = {tuple(x): k for k, x in enumerate(sets.tolist())}
        self._host = None  # the tables of all sets
        self._placed: dict = {}  # the tables by device

    def numbers(self, side: dict) -> np.ndarray:
        """The number of the parameters of every atom, given as one array of
        the shape of the result per name in ``_SIDE_FIELDS``."""
        columns = [np.asarray(side[f]) for f in _SIDE_FIELDS]
        flat = np.stack([x.reshape(-1).astype(np.float64) for x in columns], axis=1)
        sets, inverse = np.unique(flat, axis=0, return_inverse=True)
        number = [self._number.get(tuple(x), -1) for x in sets.tolist()]
        if -1 in number:
            unknown = dict(zip(_SIDE_FIELDS, sets[number.index(-1)].tolist()))
            raise ValueError(f"no atom type of the parameter database has the parameters {unknown}")
        return np.asarray(number, np.int32)[inverse.reshape(-1)].reshape(columns[0].shape)

    def tables(self) -> dict:
        """``{"lj": [T, T, len(_LJ_COLUMNS)], "lk": [T, T, len(_LK_COLUMNS)]}``
        for every set on the default device, the same arrays in every call.
        ``T`` is a power of two. Structures of any palettes read one table,
        so that a batch of them runs in one call and shares compiled code."""
        T = max(32, 1 << (len(self._sets) - 1).bit_length())
        device = jax.config.jax_default_device or jax.devices()[0]
        with _TYPES_LOCK, jax.core.eval_context():
            if self._host is None:
                sets = np.zeros((T, len(_SIDE_FIELDS)), np.float32)
                sets[: len(self._sets)] = self._sets
                # one result for every device, so that lists that were built
                # on different ones hold equal constants
                with jax.default_device(jax.devices("cpu")[0]):
                    made = _pair_constants(sets, *self._globals)
                self._host = jax.tree.map(np.asarray, made)
            if device not in self._placed:
                put = lambda x: jax.device_put(x, device)
                self._placed[device] = jax.tree.map(put, self._host)
            return dict(self._placed[device])

    def of_palette(self, pbt, param_db) -> np.ndarray:
        """:meth:`numbers` of the atoms of the block types of ``pbt``, whose
        parameters ``param_db`` gives."""
        side = palette_parameters(pbt, param_db)
        # ``side`` is one object per palette and parameters
        return kept_on(pbt, ("pair types", self, id(side)), lambda: self.numbers(side), side)


def _pad_end(x, n, fill):
    """``x`` extended along its first axis to length ``n`` with ``fill``."""
    out = np.full((n,) + x.shape[1:], fill, dtype=x.dtype)
    out[: x.shape[0]] = x
    return out


def _pair_params(p, I, J) -> dict:
    """lk_ball type parameters of the pairs ``(I, J)`` from per-atom arrays."""
    g = lambda f, X: p[f][X]
    return {
        "i_lj_radius": g("lj_radius", I),
        "j_lj_radius": g("lj_radius", J),
        "i_lk_dgfree": g("lk_dgfree", I),
        "i_lk_lambda": g("lk_lambda", I),
        "j_lk_volume": g("lk_volume", J),
        "i_is_donor": g("is_donor", I),
        "j_is_donor": g("is_donor", J),
        "i_is_hydroxyl": g("is_hydroxyl", I),
        "j_is_hydroxyl": g("is_hydroxyl", J),
        "i_is_polarh": g("is_polarh", I),
        "j_is_polarh": g("is_polarh", J),
        "i_is_acceptor": g("is_acceptor", I),
        "j_is_acceptor": g("is_acceptor", J),
        "i_is_carbon_lk": g("is_carbon_lk", I),
        "j_is_carbon_lk": g("is_carbon_lk", J),
    }


def bridge_range(defaults, skin: float) -> np.ndarray:
    """The distances of two polar atoms between which they can share a water,
    for a list with ``skin``: beyond them the bridge fraction
    (:func:`_lk_bridge_fraction`) is zero."""
    base = (8.0 / 3.0) * defaults.lkb_water_dist**2
    reach2 = np.maximum([base - defaults.angle_overlap_A2, base + defaults.angle_overlap_A2], 0.0)
    return np.maximum(np.sqrt(reach2) + np.asarray([-skin, skin]), 0.0)


def lk_arrays(
    p, ei, ej, bpl, n, pad_atom=None, cap=None, atom=None, types=None, bridging=None
) -> tuple:
    """Arrays of :func:`_make_lkball` for directed edges on ``n`` atoms.

    ``p`` maps each name in ``_LKBALL_ATOM`` to its ``[n]`` array. Returns
    ``(arrays, gidx, bidx)``: list A (``gidx``) holds the polar->occluder
    edges, which carry the iso and desolvation channels, and list B
    (``bidx``) the edges of A whose ``j`` is a donor or an acceptor, which
    carry the bridge channels. That gate is fixed by the topology.

    ``pad_atom`` and ``cap`` pad the lists as in :func:`s2_arrays`: a padding
    entry of a list points at the atoms ``pad_atom`` and ``pad_atom + 1``,
    and ``atom`` holds the per-atom arrays in which the padding atoms have
    parameters.

    On an accelerator the lists are rows (:func:`row_list`) that count polar
    atoms by their position among them: on side ``i`` of list A and on both
    sides of list B. A pair of list B is listed once, for both of its
    directions. ``types`` is then the number of the parameters of every atom
    and the table of :class:`PairTypes`, and ``bridging(i, j)`` marks the
    pairs of list B that are in range of each other, all of them without it.
    """
    p = {f: np.asarray(v) for f, v in p.items()}
    atom = p if atom is None else atom
    ei, ej, bpl = np.asarray(ei), np.asarray(ej), np.asarray(bpl)
    gate = p["is_polar"][ei] & p["is_occluder"][ej] & p["is_real"][ei] & p["is_real"][ej]
    bridges = p["is_occluder"] & ((p["is_donor"] > 0.5) | (p["is_acceptor"] > 0.5))
    lst = lambda x, name, fill: x if cap is None else _pad_end(x, cap(name, x.shape[0]), fill)

    # Waters are placed on the polar atoms only. The placement reads a few
    # hundred rows once each or a few times, where a plain gather with its
    # scatter-add transpose is cheaper than a table.
    polar_atoms = np.nonzero(p["is_polar"])[0].astype(np.int32)
    idx = lst(polar_atoms, "polar", pad_atom)
    # The position of each atom in the list of polar atoms; its length for
    # an atom that is not in it.
    row = np.full(n, idx.shape[0], np.int32)
    row[polar_atoms] = np.arange(polar_atoms.size, dtype=np.int32)
    safe = lambda f: np.where(atom[f] >= 0, atom[f], 0)[idx]
    polar = {
        "idx": idx,
        "row": row,
        "H": safe("attached_H_idx"),
        "B": safe("B_idx"),
        "B0": safe("B0_idx"),
        **{
            f: atom[f][idx]
            for f in (
                "is_donor",
                "is_acceptor",
                "acc_hybridization",
                "n_attached_H",
                "attached_H_mask",
            )
        },
    }
    if take.use_tables():
        number, table = types
        polar["bridges"] = bridges[idx]
        named = lambda name: None if cap is None else lambda what, k: cap(f"{name}_{what}", k)

        def rows(sel, name, i, j, n_j, near=None):
            if cap is not None:
                cap(name, int(sel.sum()))
            if near is not None:
                sel = np.flatnonzero(sel)
                sel = sel[near(ei[sel], ej[sel])]
            i, j, classes = i[sel], j[sel], count_class(bpl[sel])
            order = np.lexsort((j, i))
            return row_list(
                i[order], j[order], classes[order], idx.size, n_j, _ROW[name], named(name)
            )

        # A pair of polar atoms without sites on one of them has no bridge.
        both = gate & p["is_polar"][ej] & (ei < ej) & (bridges[ei] | bridges[ej])
        arrays = {
            "A": rows(gate, "lk_a", row[ei], ej, n),
            "B": rows(both, "lk_b", row[ei], row[ej], idx.size, bridging),
            "polar": polar,
            "type": number,
            "pairs": table,
        }
        return arrays, None, None

    def edge_list(sel, name):
        n_valid = int(sel.sum())
        I, J = lst(ei[sel], name, pad_atom), lst(ej[sel], name, pad_atom)
        if cap is not None:
            J[n_valid:] = pad_atom + 1
        return {
            "i": {"idx": I},
            "j": {"idx": J},
            "prm": _pair_params(atom, I, J),
            "bpl": lst(bpl[sel], name, MAX_COUNTPAIR_SEPARATION),
        }

    bridge = gate & bridges[ej]
    arrays = {"A": edge_list(gate, "lk_a"), "B": edge_list(bridge, "lk_b"), "polar": polar}
    return arrays, np.nonzero(gate)[0], np.nonzero(bridge)[0]


_HB_ATOMS = ("edge_D", "edge_H", "edge_A", "edge_B", "edge_B0")
_HB_PARAMS = ("edge_hyb", "edge_weight", "edge_ahdist", "edge_ahd", "edge_bah", "edge_cp_sep")


def hb_arrays(edges: dict, n, n_valid=None, cap=None) -> dict:
    """Arrays of :func:`_make_hbond` for donor x acceptor edges on ``n`` atoms.

    ``edges`` maps each name in ``_HB_ATOMS`` and ``_HB_PARAMS`` to its
    ``[E, ...]`` array. The five atoms of an edge are read with one gather
    through one table. ``n_valid`` and ``cap`` are those of
    :func:`~jtmol.score.common.take.take_arrays`.
    """
    atoms = np.stack([np.asarray(edges[f]) for f in _HB_ATOMS], axis=1)  # [E, 5]
    # An index of -1 reads the last atom, as a plain gather does.
    atoms = np.where(atoms < 0, atoms + n, atoms)
    return {
        "atoms": take_arrays(atoms, n, n_valid, cap),
        **{f: np.asarray(edges[f]) for f in _HB_PARAMS},
    }


def _make_hbond(gp) -> Callable:
    """Return ``f(c, a)``: the hbond energies ``[P, E]`` of the edges of
    ``a``, from :func:`hb_arrays`, for the coordinates ``c`` ``[P, n, 3]``.

    With a gather table the forward pass of a gradient writes the energy of
    an edge and the fifteen components of the forces on its atoms from one
    kernel, and the reverse pass sums the forces through the table. Left to
    reverse mode, every component is an expression of its own that starts
    from the coordinates, and the polynomials are evaluated again for each.
    """

    def energy(a, x):
        """``x`` holds the components of the atoms D, H, A, B and B0."""
        D, H, A, B, B0 = x
        Ev = hbond_pair_V(
            D,
            H,
            A,
            B,
            B0,
            a["edge_hyb"],
            a["edge_weight"],
            a["edge_ahdist"],
            a["edge_ahd"],
            a["edge_bah"],
            gp,
        )
        on = (distance(A, H) < gp.max_ah_dist) & (a["edge_cp_sep"] >= 5)
        return jnp.where(on, Ev, jnp.zeros_like(Ev))

    def atoms_of(c, a):
        if jax.default_backend() == "cpu":
            return _points_of(c, a["atoms"]["idx"])
        x = _rows_of(c, a["atoms"]["idx"].reshape(-1)).reshape(c.shape[0], -1, 5, 3)
        return tuple(_xyz(x[:, :, k]) for k in range(5))

    def edges(c, a):
        return energy(a, atoms_of(c, a))

    def fwd(c, a):
        E, pull = jax.vjp(partial(energy, a), atoms_of(c, a))
        (forces,) = pull(jnp.ones_like(E))
        # One kernel writes the energy and the forces of an edge.
        E, forces = jax.lax.optimization_barrier((E, forces))
        return E, (forces, a["atoms"], c.shape[1])

    def bwd(res, ct):
        forces, t, n = res
        ct = ct.astype(forces[0][0].dtype)
        # [P, 15 E]: the component d of the force on atom k of edge e at 15 e + 3 k + d
        flat = jnp.stack([ct * f for atom in forces for f in atom], -1).reshape(ct.shape[0], -1)
        flat = jax.lax.optimization_barrier(flat)
        at = jnp.arange(flat.shape[0], dtype=jnp.int32)[:, None, None] * flat.shape[1]
        slot, flat = 3 * t["tab"] + at, flat.reshape(-1)
        rows = _row_sums(t, [flat[slot + d] for d in range(3)])
        # The lists are indices and parameters; nothing differentiates them.
        return jnp.stack([_rows_to_atoms(t, r) for r in rows], -1), None

    tabled = jax.custom_vjp(edges)
    tabled.defvjp(fwd, bwd)
    return lambda c, a: (tabled if "tab" in a["atoms"] else edges)(c, a)


def s2_arrays(bundle: S2Bundle, n_real=None, cap=None) -> dict:
    """Index and parameter arrays of one structure for :func:`fast_nonbonded`.

    The result is a pytree of arrays and nothing else, so it can be passed to
    a compiled function as an argument: two structures whose arrays have equal
    shapes then run the same compiled code.

    ``n_real`` and ``cap`` request padding to shared shapes. The bundle must
    come from a pose stack that holds at least five padding atoms after its
    ``n_real`` real ones, and ``cap(name, count)`` gives the padded length of
    the list ``name`` (``"half"``, ``"lk_a"``, ``"lk_b"``, ``"polar"``,
    ``"hb"``, the sizes of :func:`row_list`, ``"half_rows"``, ``"half_run"``,
    ``"lk_a_back"`` and so on, and those of the hbond table, ``"hb_rows"`` and
    ``"hb_width"``). Padding entries point at the padding atoms, which the
    caller keeps further apart than every cutoff, or are entries of weight
    zero in a row. Each term is exactly zero beyond its cutoff, so a padding
    entry adds zero energy and zero gradient. The padding atoms take the
    parameters of atom 0, which keeps every intermediate of a padding entry
    finite.
    """
    ls, es, ks, hs = bundle.ls, bundle.es, bundle.ks, bundle.hs
    p = 0 if n_real is None else n_real  # first padding atom

    def atom(x):
        x = np.array(np.asarray(x)[:1])
        if n_real is not None:
            x[:, n_real:] = x[:, :1]
        return x

    def lst(x, name, fill):
        x = np.asarray(x)
        return x if cap is None else _pad_end(x, cap(name, x.shape[0]), fill)

    side = {f: atom(getattr(ls, f)) for f in _SIDE_FIELDS}
    charges = atom(es.charges)
    table = None
    if take.use_tables():
        # An accelerator reads what follows from the parameters of a pair
        # from a table by the parameter sets of its atoms.
        known = pair_types(bundle.lt.param_db, _LJLKGlobals(ls), bundle.kt)
        number = known.numbers({f: v[0] for f, v in side.items()})
        table = known.tables()
        classes = count_class(np.asarray(ls.edge_bpl)) | count_class(np.asarray(es.edge_bpl)) << 2
        named = None
        if cap is not None:
            cap("half", int(classes.shape[0]))
            named = lambda what, count: cap(f"half_{what}", count)
        lj = dict(
            row_list(ls.edge_i, ls.edge_j, classes, bundle.N, bundle.N, _ROW["half"], named),
            type=number,
            charges=charges[0],
            pairs=table["lj"],
        )
    else:
        # ljlk + elec share the half-edges; padding edges keep edge_i sorted.
        # On a CPU the list carries the parameters of both atoms of every edge.
        ei, ej = lst(ls.edge_i, "half", p), lst(ls.edge_j, "half", p + 1)
        lj = dict(
            ei=ei,
            ej=ej,
            ip={f: v[:, ei] for f, v in side.items()},
            jp={f: v[:, ej] for f, v in side.items()},
            qi=charges[:, ei],
            qj=charges[:, ej],
            lj_bpl=lst(ls.edge_bpl, "half", MAX_COUNTPAIR_SEPARATION),
            el_bpl=lst(es.edge_bpl, "half", MAX_COUNTPAIR_SEPARATION),
        )

    def bridging(i, j):
        low, high = bridge_range(bundle.kt.defaults, bundle.union.skin) ** 2
        diff = bundle.coords[:, i] - bundle.coords[:, j]
        d2 = sum(diff[..., k] ** 2 for k in range(3))
        return ((low <= d2) & (d2 <= high)).any(axis=0)

    # lk_ball: setup_s2 tiles one topology over the pose axis, so row 0 serves
    # every pose.
    lk, _, _ = lk_arrays(
        {f: np.asarray(getattr(ks, f))[0] for f in _LKBALL_ATOM},
        ks.edge_i,
        ks.edge_j,
        ks.edge_bpl,
        bundle.N,
        pad_atom=p,
        cap=cap,
        atom={f: atom(getattr(ks, f))[0] for f in _LKBALL_ATOM},
        types=None if table is None else (number, table["lk"]),
        bridging=None if bundle.coords is None else bridging,
    )

    # hbond: a padding edge repeats the parameters of the last real edge on
    # five padding atoms and is switched off through its bond separation.
    def hb(name, fill=None):
        x = np.asarray(getattr(hs, name))
        if x.shape[0] == 0:  # no real edge to take parameters from
            return x
        return lst(x, "hb", x[-1] if fill is None else fill)

    hbond = hb_arrays(
        {
            **{f: hb(f, p + k) for k, f in enumerate(_HB_ATOMS)},
            **{f: hb(f) for f in _HB_PARAMS},
            "edge_cp_sep": hb("edge_cp_sep", 0),
        },
        bundle.N,
        n_valid=int(np.asarray(hs.edge_H).shape[0]),
        cap=None if cap is None else (lambda what, count: cap(f"hb_{what}", count)),
    )
    # device_put, not jnp.asarray: the latter compiles a conversion for every
    # new array shape.
    return jax.tree.map(
        lambda x: x if isinstance(x, jax.Array) else jax.device_put(x),
        {"lj": lj, "lk": lk, "hb": hbond, "real": np.asarray(ks.is_real)[0]},
    )


# --------------------------------------------------------------------------- #
# ljlk + elec - fused analytic-force sorted backward on the union half-edges   #
# --------------------------------------------------------------------------- #
def _make_ljlk_elec_sorted(static: S2Static) -> Callable:
    """Fused LJ/LK + electrostatics on one shared radial pass.

    Returns ``f(c, a, w, pairs)``: the total of the four channels ``_LJ4``
    weighted by ``w`` ``[4]``, per coordinate set ``[P]`` or, for a list cut
    into ``C`` equal chunks (``a["structure"]`` has that length), per chunk
    ``[P, C]``. With ``pairs`` it is left per pair, ``[P, E]``, for
    :func:`row_sums` to add up with other terms. ``a`` is the ``"lj"`` group of :func:`s2_arrays`. ljlk and elec
    ride the same union half-edge list (only their count-pair classes
    differ).

    The weights are an argument so that a gradient needs one value and one
    coefficient per pair: the weighted energy and the derivative of it with
    respect to the pair distance, over that distance. Four channels weighted
    after their sums would each evaluate the pair functions again in a
    kernel of their own, as would the force. The cotangent of ``w`` is the
    four channel sums.

    On an accelerator the list is in rows (:func:`row_list`). The forward
    pass of a gradient writes the coefficients of the pairs, in rows, with
    the energy, and the reverse pass sums them along the rows of either
    atom of a pair.
    """
    scc, G, EG = static.soft_core_rep_cap, static.lj_globals, static.elec_globals

    def unit_charges(dist):
        """The energy of two unit charges that no bonds join."""
        return elec_pair(dist, 1.0, 1.0, MAX_COUNTPAIR_SEPARATION, EG)

    def from_constants(dist, lj, lk):
        Va, Vr = lj_atr_rep_at(dist, lj, G)
        cut = jnp.asarray(G.max_dis, dist.dtype)
        return Va, Vr, lk_at(dist, lk, cut - _FAR_FADE_WIDTH, cut)

    def pod(dist, a):
        """The four channels ``[P, E]`` at the distances ``[P, E]``."""
        if "constants" in a:
            q = a["constants"]
            return *from_constants(dist, q["lj"], q["lk"]), q["charge"] * unit_charges(dist)
        ip, jp, qi, qj = _Side(**a["ip"]), _Side(**a["jp"]), a["qi"], a["qj"]
        lj_bpl, el_bpl = a["lj_bpl"][None], a["el_bpl"][None]
        Va, Vr = lj_atr_rep(dist, lj_bpl, ip, jp, G, soft_core_cap=scc)
        Vl = lk_isotropic_pair(dist, lj_bpl, ip, jp, G)
        Ve = elec_pair(dist, qi, qj, el_bpl, EG)
        return Va, Vr, Vl, Ve

    def prepare(a):
        """``a`` with the constants of its pairs in place of the parameters
        they follow from, for a list that holds the parameters per pair."""
        if "ip" not in a or scc is not None:
            return a
        of = lambda side: _Side(**{f: v[0] for f, v in a[side].items()})
        ip, jp = of("ip"), of("jp")
        lj = lj_constants(a["lj_bpl"], ip, jp, G)
        cut = jnp.asarray(G.max_dis, lj["sigma"].dtype)
        directions = [(i.lj_radius, i.lk_dgfree, i.lk_lambda, j.lk_volume)
                      for i, j in ((ip, jp), (jp, ip))]  # fmt: skip
        lk = lk_constants(
            lj["sigma"], ip.is_carbon_lk & jp.is_carbon_lk, directions,
            connectivity_weight(a["lj_bpl"]).astype(cut.dtype), cut - _FAR_FADE_WIDTH, cut,
        )  # fmt: skip
        charge = a["qi"][0] * a["qj"][0]
        charge = charge * connectivity_weight(a["el_bpl"]).astype(charge.dtype)
        kept = {k: a[k] for k in ("ei", "ej", "structure") if k in a}
        return {**kept, "constants": {"lj": lj, "lk": lk, "charge": charge}}

    def geometry(c, a, pairs):
        """``(diff, dist, safe, V)``: the differences of the pairs (None for a
        list in rows), their distances, whether these are not zero, and the
        function from distances to the four channels. ``[P, E]``, or ``[P, R,
        W]`` for a list in rows."""
        if "idx" not in a:
            return *_dd(c, a["ei"], a["ej"]), lambda d: pod(d, a)
        entry, own = a["idx"], a["atom"]
        j = entry & ((1 << _ATOM_BITS) - 1)
        if pairs:
            of = lambda i: (c[:, i], a["charges"][i].astype(c.dtype), a["type"][i])
            (xi, qi, ti), (xj, qj, tj) = of(own), of(j)
            xi, qi, ti = xi[:, :, None], qi[:, None], ti[:, None]
        else:
            # The coordinates, the charge and the number of the parameters of
            # an atom are read together. The constants of a pair are then read
            # where they are used: XLA would write out, for every entry and
            # constant, what does not depend on the coordinates. For one
            # conformation the launch of a kernel of its own costs more.
            of_atom = jnp.stack([a["charges"].astype(c.dtype), a["type"].astype(c.dtype)], -1)
            of_atom = jnp.broadcast_to(of_atom[None], c.shape[:2] + (2,))
            x = jax.lax.optimization_barrier(jnp.concatenate([c, of_atom], -1))
            xi, xj = x[:, own][:, :, None], x[:, j]
            (qi, ti), (qj, tj) = ((p[..., 3], p[..., 4]) for p in (xi, xj))
        d2 = sum((xi[..., k] - xj[..., k]) ** 2 for k in range(3))
        safe = d2 > 1e-6  # as _dd
        dist = jnp.where(safe, jnp.sqrt(jnp.where(safe, d2, 1.0)), 0.1)
        q = _constants_of(a["pairs"], _LJ_COLUMNS, ti, tj)
        lj_weight, el_weight = _class_weight(entry), _class_weight(entry, 1)
        charge = el_weight * (qi * qj)

        def channels(d):
            Va, Vr, Vl = from_constants(d, q["lj"], q["lk"])
            if scc is not None:
                cap = jnp.asarray(scc, Vr.dtype)
                Vr = cap * jnp.tanh(Vr / cap)
            return *(lj_weight * v for v in (Va, Vr, Vl)), charge * unit_charges(d)

        return None, dist, safe, channels

    def weighted(w, V):
        if jax.default_backend() == "cpu":
            # A CPU does not vectorize the loop over all four channels.
            return settled(w[0] * V[0] + w[1] * V[1]) + settled(w[2] * V[2] + w[3] * V[3])
        return w[0] * V[0] + w[1] * V[1] + w[2] * V[2] + w[3] * V[3]

    def sums(a, V, pairs):
        """``[P]`` sums of ``V`` ``[P, E]``, or ``[P, C]`` for a list cut
        into ``C`` chunks, or with ``pairs`` the entries of ``V``."""
        if pairs:
            return V.reshape(V.shape[0], -1)
        if "structure" in a:
            return V.reshape((V.shape[0], a["structure"].shape[0], -1)).sum(-1)
        return V.sum(-1) if V.ndim == 2 else V.sum((-2, -1))

    @partial(jax.custom_vjp, nondiff_argnums=(3,))
    def f(c, a, w, pairs=False):
        a = prepare(a)
        _, dist, _, channels = geometry(c, a, pairs)
        return sums(a, weighted(w, channels(dist)), pairs)

    def fwd(c, a, w, pairs):
        a = prepare(a)
        diff, dist, safe, channels = geometry(c, a, pairs)
        V, dV = jax.jvp(channels, (dist,), (jnp.ones_like(dist),))
        invd = jnp.where(safe, 1.0 / jnp.where(safe, dist, 1.0), 0.0)
        # Left alone, XLA fuses the gathers, the norm and the pair functions
        # into the energy sum and again into every kernel that reads the
        # coefficient. The barrier makes one kernel write both. On a CPU
        # the barrier does not keep the coefficient out of its readers,
        # which evaluate it for every force component: there
        # :func:`settled` holds it as an array.
        total, g = weighted(w, V), settled(weighted(w, dV) * invd)
        total, g = jax.lax.optimization_barrier((total, g))
        how = {k: a[k] for k in (*_ROW_ARRAYS, "ei", "ej", "structure") if k in a}
        of_each = jnp.stack([sums(a, v, pairs) for v in V], -1)  # as the result, [..., 4]
        return sums(a, total, pairs), (g, diff, of_each, how, c)

    def bwd(pairs, res, ct):
        g, diff, of_each, how, c = res
        ct_w = (ct[..., None] * of_each).reshape(-1, 4).sum(0)
        if pairs:
            ct = ct.reshape(g.shape)
        elif "structure" in how:  # the cotangent of a chunk, at each of its pairs or rows
            ct = jnp.repeat(ct, g.shape[1] // how["structure"].shape[0], axis=1)
        else:
            ct = ct[:, None]
        # The arrays are indices and parameters; nothing differentiates them.
        if "idx" in how:
            return _row_forces(g * (ct if pairs else ct[..., None]), c, how), None, ct_w
        force = (g * ct)[..., None] * diff  # [P, E, 3]
        on_i = _add_rows(jnp.zeros_like(c), how["ei"], force)
        return _add_rows(on_i, how["ej"], -force), None, ct_w

    f.defvjp(fwd, bwd)
    f.prepare = prepare
    return f


def _row_forces(g, c, L):
    """``[P, n, 3]`` forces on the atoms ``c`` ``[P, n, 3]`` from one
    coefficient per pair, ``g`` ``[P, R, W]`` for the rows ``L`` of
    :func:`row_list`: the derivative of the energy with respect to the
    distance of a pair, over that distance. An atom receives the sum of
    ``g * (c[atom] - c[partner])`` over its pairs, along its rows and the
    back rows, in which every component is a sum along the last axis of
    products of scalars that are read where they are summed.
    """

    def along_rows(g, own, partner):
        xi, xj = _rows_with(c, own), _rows_with(c, partner)
        return [(g * (p - q)).sum(-1) for p, q in zip(xi, xj)]

    on_i = along_rows(g, L["atom"], L["idx"] & ((1 << _ATOM_BITS) - 1))
    # Written out, once: the sums of the three components read them.
    back = jax.lax.optimization_barrier(_from_back(L, [g]))
    on_j = along_rows(back[0][0], L["back_atom"], back[1])
    on_i, on_j = (
        run_sums(on_i, L["run"], L["run_k"]),
        run_sums(on_j, L["back_run"], L["back_run_k"]),
    )
    return jnp.stack([p + q for p, q in zip(on_i, on_j)], -1)


# --------------------------------------------------------------------------- #
# lk_ball - bridge-split: list A (gated, iso/desolv) + list B (bridge)  #
# --------------------------------------------------------------------------- #
def _lk_sigma(prm, defaults):
    return lj_sigma(
        prm["i_lj_radius"],
        prm["j_lj_radius"],
        prm["i_is_donor"],
        prm["j_is_donor"],
        prm["i_is_hydroxyl"],
        prm["j_is_hydroxyl"],
        prm["i_is_polarh"],
        prm["j_is_polarh"],
        prm["i_is_acceptor"],
        prm["j_is_acceptor"],
        defaults.lj_hbond_dis,
        defaults.lj_hbond_OH_donor_dis,
        defaults.lj_hbond_hdis,
    )


# Where the isotropic desolvation of lk_ball begins to fade and where it is zero.
_LK_FADE = (4.5, 6.0)


def _lk_iso(dist, prm, b, defaults=_DEF):
    """Isotropic desolvation of a pair at distance ``dist``."""
    if "iso" in prm:
        # The constants hold for a positive distance.
        return prm.get("weight", 1) * lk_at(jnp.where(dist > 0, dist, 1e-3), prm["iso"], *_LK_FADE)
    return lk_isotropic_pair_simplified(
        dist,
        settled(_lk_sigma(prm, defaults)),
        prm["i_lj_radius"],
        prm["i_lk_dgfree"],
        prm["i_lk_lambda"],
        prm["j_lk_volume"],
        b,
        is_cc_pair=(jnp.asarray(prm["i_is_carbon_lk"]) > 0.5)
        & (jnp.asarray(prm["j_is_carbon_lk"]) > 0.5),
    )


def _xyz(v):
    """The three components of ``v`` ``[..., 3]``."""
    return tuple(v[..., k] for k in range(3))


def _sq(p, q):
    """Squared distance of two points given by their components."""
    return sum((a - b) ** 2 for a, b in zip(p, q))


def _log_sum_exp(xs, on):
    """Logarithm of the sum of ``exp(x)`` over the arrays of ``xs`` whose
    entry in ``on`` is set, as ``jax.nn.logsumexp(x, b=on)`` computes it.

    The terms are separate arrays of one shape and the sum is written out,
    which keeps a pair's whole energy elementwise. A reduction along an
    axis of four ends the kernel it is compiled into, and every reader of
    its result becomes a kernel of its own.
    """
    xs = [settled(jnp.where(o, x, -jnp.inf)) for x, o in zip(xs, on)]
    top = reduce(jnp.maximum, xs)
    top = jax.lax.stop_gradient(jnp.where(jnp.isfinite(top), top, 0.0))
    return jnp.log(sum(jnp.exp(x - top) * o for x, o in zip(xs, on))) + top


def _lk_a(w, dist, r2, on, prm, b):
    """Weighted ``iso`` and ``ball`` of pairs of list A, and the two channels.

    ``dist`` is the distance of the pair, ``r2[k]`` the squared distance
    from ``j`` to water ``k`` of ``i`` and ``on[k]`` whether that water
    exists.
    """
    iso = _lk_iso(dist, prm, b)
    ramp = _DEF.ramp_width_A2
    d2_low = jnp.maximum((1.4 + prm["j_lj_radius"]) ** 2 - ramp, 0.0)
    wted = -_log_sum_exp([-(r - d2_low) for r in r2], on)
    frac = jnp.where(
        wted < 0.0, 1.0, jnp.where(wted < ramp, jnp.square(1.0 - jnp.square(wted / ramp)), 0.0)
    )
    gate = (reduce(jnp.logical_or, on) & (dist < _DEF.distance_threshold)).astype(iso.dtype)
    iso, ball = settled(iso * gate), settled(iso * frac * gate)
    return w[0] * iso + w[1] * ball, (iso, ball)


def _lk_bridge_fraction(defaults, sq, s2, on_i, on_j):
    """The bridge fraction of pairs of polar atoms from ``sq``, the squared
    distance of the pair, and ``s2[k][l]``, the squared distance from water
    ``k`` of ``i`` to water ``l`` of ``j``. ``on_i``, ``on_j`` mark the waters
    that exist."""
    n = range(len(on_i))
    wted = -_log_sum_exp(
        [-(s2[k][l] - defaults.overlap_gap_A2) for k in n for l in n],
        [on_i[k] & on_j[l] for k in n for l in n],
    )
    width = defaults.overlap_width_A2
    overlap = jnp.where(
        wted > width, 0.0, jnp.where(wted > 0.0, jnp.square(1.0 - jnp.square(wted / width)), 1.0)
    )
    base = sq - (8.0 / 3.0) * defaults.lkb_water_dist**2
    reach = defaults.angle_overlap_A2
    angle = jnp.where(jnp.abs(base) > reach, 0.0, jnp.square(1.0 - jnp.square(base / reach)))
    return overlap * angle


def _lk_b(defaults, w, dist, sq, s2, on_i, on_j, prm, b):
    """Weighted ``bridge`` and ``uncpl`` of pairs of list B, and the two
    channels. ``dist`` is the distance of the pair, for the rest see
    :func:`_lk_bridge_fraction`."""
    iso = _lk_iso(dist, prm, b, defaults)
    j_polar = (prm["j_is_donor"] > 0.5) | (prm["j_is_acceptor"] > 0.5)
    frac = jnp.where(j_polar, _lk_bridge_fraction(defaults, sq, s2, on_i, on_j), 0.0)
    gate = (reduce(jnp.logical_or, on_i) & (dist < defaults.distance_threshold)).astype(iso.dtype)
    # Pairs three bonds apart or closer have no uncoupled bridge.
    cp = jnp.where(b > 3, 1.0, 0.0).astype(iso.dtype)
    bridge, uncpl = settled(iso * frac * gate), settled((frac / 2.0) * gate * cp)
    return w[2] * bridge + w[3] * uncpl, (bridge, uncpl)


def _lk_b_both(defaults, w, dist, sq, s2, on_i, on_j, ways):
    """:func:`_lk_b` for both directions of a pair in one value. ``ways``
    holds for each direction ``(prm, on)``: what :func:`_lk_iso` reads and
    whether the pair is of list B in that direction."""
    frac = _lk_bridge_fraction(defaults, sq, s2, on_i, on_j)
    near = (dist < defaults.distance_threshold).astype(frac.dtype)
    iso = sum(jnp.where(on, _lk_iso(dist, prm, None, defaults), 0.0) for prm, on in ways)
    n_ways = sum(on.astype(frac.dtype) for _, on in ways)
    # Pairs three bonds apart or closer have weight zero and no uncoupled bridge.
    cp = (ways[0][0]["weight"] > 0).astype(frac.dtype)
    bridge, uncpl = settled(iso * frac * near), settled((frac / 2.0) * near * cp * n_ways)
    return w[2] * bridge + w[3] * uncpl, (bridge, uncpl)


def _unit(v):
    """``v`` over its length, by components: zero for a vector of no length,
    as :func:`~jtmol.score.lk_ball.potentials.safe_normalize`."""
    sq = sum(x * x for x in v)
    safe = sq > 1e-8
    norm = jnp.where(safe, jnp.sqrt(jnp.where(safe, sq, 1.0)), 0.0)
    return tuple(jnp.where(norm > 0, x / jnp.where(norm > 0, norm, 1.0), 0.0) for x in v)


# Bond angle and torsions of the water sites of an acceptor, by hybridization.
_ACCEPTOR_SITES = (
    (HYBRIDIZATION_SP2, _LKB_WATER_ANGLE_SP2, _LKB_WATER_TORS_SP2),
    (HYBRIDIZATION_SP3, _LKB_WATER_ANGLE_SP3, _LKB_WATER_TORS_SP3),
    (HYBRIDIZATION_RING, _LKB_WATER_ANGLE_RING, _LKB_WATER_TORS_RING),
)


def _lk_placing(pol, c):
    """The atoms that place the sites of the polar atoms ``pol``, from the
    coordinates ``c`` ``[P, n, 3]``: the polar atoms, their bases, the bases
    of those and the attached hydrogens in order, as ``(index [R], (x, y,
    z))`` with components ``[P, R]``."""
    index = [pol[f] for f in ("idx", "B", "B0")]
    n_H = pol["H"].shape[1]
    if jax.default_backend() == "cpu":
        frame = jnp.stack(index, -1)
        placing = list(_points_of(c, jnp.concatenate([frame, pol["H"]], -1)))
    else:
        at_H = c[:, pol["H"]]
        placing = [_xyz(c[:, i]) for i in index] + [_xyz(at_H[:, :, h]) for h in range(n_H)]
    return index + [pol["H"][:, h] for h in range(n_H)], placing


def _lk_waters(pol, placing, n_waters, water_dist):
    """The water sites of the polar atoms ``pol`` at the coordinates
    ``placing``, the second result of :func:`_lk_placing`, placed as
    :func:`~jtmol.score.lk_ball.potentials.place_waters_for_polar_atom`
    places them.

    Returns ``(xyz, on)``: ``xyz[s][d]`` ``[P, R]`` is component ``d`` of
    site ``s`` of each of the ``R`` polar atoms, zero where the atom has no
    such site, and ``on[s]`` ``[R]`` marks the sites that exist. Every
    array is elementwise in the coordinates of the atom, its hydrogens and
    its bases, so that one kernel places all the sites.
    """
    sub = lambda p, q: tuple(x - y for x, y in zip(p, q))
    D, B, B0, *H = placing
    H_mask = pol["attached_H_mask"]  # [R, max_H]

    # a donor: one site along each polar hydrogen
    donor = []
    for h in range(min(H_mask.shape[1], n_waters)):
        # a missing hydrogen takes a point beside the atom, which keeps the
        # unit vector and its gradient finite
        Hh = tuple(jnp.where(H_mask[:, h], H[h][d], D[d] + (1.0, 0.0, 0.0)[d]) for d in range(3))
        along = _unit(sub(Hh, D))
        donor.append(tuple(D[d] + water_dist * along[d] for d in range(3)))

    # an acceptor: sites at a bond angle and a torsion in the frame of the
    # atom, its base and the base of that (potentials.build_coordinate)
    hyb = pol["acc_hybridization"]
    Be = tuple(jnp.where(hyb == HYBRIDIZATION_RING, 0.5 * (p + q), p) for p, q in zip(B, B0))
    m0 = _unit(sub(D, Be))
    cross = _cross(m0, sub(B0, Be))
    degenerate = sum(x * x for x in cross) < 1e-8
    # a base in line with the atom leaves no plane: take the axis that is
    # further from the line
    one, zero = jnp.ones_like(m0[0]), jnp.zeros_like(m0[0])
    alt = tuple(jnp.where(jnp.abs(m0[0]) < 0.9, p, q) for p, q in ((one, zero), (zero, one)))
    alt = (*alt, zero)
    m2 = _unit(tuple(jnp.where(degenerate, p, q) for p, q in zip(_cross(m0, alt), cross)))
    m1 = _cross(m2, m0)

    def site(angle, torsion):
        sin_a, cos_a = jnp.sin(jnp.pi - angle), jnp.cos(jnp.pi - angle)
        local = jnp.stack(
            [
                water_dist * cos_a,
                water_dist * sin_a * jnp.cos(torsion),
                water_dist * sin_a * jnp.sin(torsion),
            ],
            axis=-1,
        )
        return tuple(
            D[d] + (m0[d] * local[0] + m1[d] * local[1] + m2[d] * local[2]) for d in range(3)
        )

    def acceptor(t):
        """Site ``t`` of an acceptor and whether its hybridization has one."""
        xyz, on = (zero,) * 3, jnp.zeros(hyb.shape, bool)
        for code, angle, torsions in _ACCEPTOR_SITES:
            if t < len(torsions):
                placed = site(angle, torsions[t])
                xyz = tuple(jnp.where(hyb == code, p, q) for p, q in zip(placed, xyz))
                on = on | (hyb == code)
        return xyz, on

    # The sites of the hydrogens come first and those of the acceptor follow.
    n_H = pol["n_attached_H"]
    is_donor, is_acceptor = pol["is_donor"] > 0, pol["is_acceptor"] > 0
    first, second = acceptor(0), acceptor(1)
    xyz, on = [], []
    for s in range(n_waters):
        t = s - n_H
        of_acceptor = tuple(jnp.where(t <= 0, p, q) for p, q in zip(first[0], second[0]))
        acceptor_on = is_acceptor & (t >= 0) & jnp.where(t <= 0, first[1], (t == 1) & second[1])
        use_donor = is_donor & (s < n_H)
        if s < len(donor):
            exists = jnp.where(use_donor, H_mask[:, s], acceptor_on)
            value = tuple(jnp.where(use_donor, p, q) for p, q in zip(donor[s], of_acceptor))
        else:
            exists, value = acceptor_on & jnp.logical_not(use_donor), of_acceptor
        xyz.append(tuple(jnp.where(exists, v, 0.0) for v in value))
        on.append(exists)
    return tuple(xyz), tuple(on)


def _lk_waters_of(waters, side):
    """The sites of the atoms of one side of a list, ``[E]``: ``(xyz, on)``
    as :func:`_lk_waters` returns them, ``[P, E]`` and ``[E]``. An atom that
    is not polar has none."""
    xyz, on = waters
    # A CPU runs every gather as a loop of its own, so the sites of an atom
    # are read as one row and taken apart afterwards.
    rows = jnp.stack([x for site in xyz for x in site], -1)
    rows = _rows_of(rows, side["row"])  # [P, E, 3 * MW]
    xyz = [tuple(rows[..., 3 * k + d] for d in range(3)) for k in range(len(xyz))]
    return xyz, [side["on"][:, k] for k in range(len(on))]


def _lk_pair_geometry(c, waters, L, both):
    """Scalars of every pair of the list ``L``, each ``[P, E]``: the
    components of ``ci - cj`` and of ``cj``, the squared distance and the
    distance, the components of the waters of ``i`` (and of ``j`` with
    ``both``) and their masks."""
    i, j = L["i"]["idx"], L["j"]["idx"]
    cj = _xyz(_rows_of(c, j))
    of = lambda s: _lk_waters_of(waters, L[s])
    geometry = _lk_distance(_xyz(_rows_of(c, i)), cj)
    return (cj, *geometry, *of("i"), *(of("j") if both else ()))


def _lk_distance(ci, cj):
    """The components of ``ci - cj``, the squared distance and the distance."""
    diff = tuple(p - q for p, q in zip(ci, cj))
    sq = sum(x * x for x in diff)
    safe = sq > 1e-8  # as lk_ball.potentials.safe_norm
    return diff, sq, jnp.where(safe, jnp.sqrt(jnp.where(safe, sq, 1.0)), 0.0)


def _lk_row_geometry(c, waters, pol, L):
    """:func:`_lk_pair_geometry` for list A in rows, with what :func:`_lk_a`
    reads besides. Every array is ``[P, R, W]``, or ``[P, R, 1]`` for a
    value of the polar atom of a row."""
    xyz, on = waters
    row, entry = L["atom"], L["idx"]
    i, j = pol["idx"][row], entry & ((1 << _ATOM_BITS) - 1)
    cj = _rows_with(c, j)
    geometry = _lk_distance(_rows_with(c, i), cj)
    wi = [tuple(x[:, row][..., None] for x in site) for site in xyz]
    q = _constants_of(L["pairs"], _LK_COLUMNS, L["type"][i][:, None], L["type"][j])
    prm = {"iso": q["iso"], "weight": _class_weight(entry), **q["pair"]}
    return cj, *geometry, wi, [o[row][:, None] for o in on], prm


def _lk_polar_geometry(c, waters, pol, L):
    """:func:`_lk_pair_geometry` for list B in rows, with the two directions
    of a pair as :func:`_lk_b_both` reads them."""
    xyz, on = waters
    row, entry = L["atom"], L["idx"]
    other = entry & ((1 << _ATOM_BITS) - 1)
    i, j = pol["idx"][row], pol["idx"][other]
    cj = _rows_with(c, j)
    geometry = _lk_distance(_rows_with(c, i), cj)
    wi = [tuple(x[:, row][..., None] for x in site) for site in xyz]
    wj = [tuple(x[:, other] for x in site) for site in xyz]
    on_i, on_j = [o[row][:, None] for o in on], [o[other] for o in on]
    ti, tj = L["type"][i][:, None], L["type"][j]
    weight = _class_weight(entry)
    iso = lambda p, q: _constants_of(L["pairs"], _LK_COLUMNS, p, q)["iso"]
    ways = [
        ({"iso": iso(ti, tj), "weight": weight}, pol["bridges"][other]),
        ({"iso": iso(tj, ti), "weight": weight}, pol["bridges"][row][:, None]),
    ]
    return cj, *geometry, wi, on_i, wj, on_j, ways


def _unit_coefficient(dist, slope):
    """``slope / dist``: the coefficient of ``ci - cj`` in the gradient of
    an energy whose derivative with respect to the distance is ``slope``."""
    return jnp.where(dist > 0, slope / jnp.where(dist > 0, dist, 1.0), 0.0)


def _lk_list_a(w, c, waters, pol, L, forces):
    """List A: the weighted energy per pair ``[P, E]`` and its two channels,
    and with ``forces`` what the reverse pass sums.

    A pair's energy depends on the atoms through the distance and through
    the squared distances from ``j`` to the waters of ``i``. Its gradient is
    therefore ``a * (ci - cj)`` on ``i``, ``h[k] * (water k - cj)`` on each
    water of ``i``, and minus their sum, ``fj``, on ``j``. The forces are
    ``(a, h[0], ..., fj[0], fj[1], fj[2])``, every one a ``[P, E]`` array, so
    that one kernel writes them all with the energy.
    """
    if "idx" in L:
        cj, diff, _, dist, wi, on, prm = _lk_row_geometry(c, waters, pol, L)
    else:
        cj, diff, _, dist, wi, on = _lk_pair_geometry(c, waters, L, False)
        prm = L["prm"]
    r2 = tuple(_sq(cj, wk) for wk in wi)
    energy = lambda dist, r2: _lk_a(w, dist, r2, on, prm, L.get("bpl"))
    if not forces:
        return (*energy(dist, r2), None)

    def summed(dist, r2):
        V, channels = energy(dist, r2)
        return V.sum(), (V, channels)

    (_, (V, channels)), (slope, dr2) = jax.value_and_grad(summed, argnums=(0, 1), has_aux=True)(
        dist, r2
    )
    a = _unit_coefficient(dist, slope)
    # A water that does not exist has no gradient; its slot holds what the
    # derivative of an empty sum left there.
    h = [2.0 * jnp.where(o, g, 0.0) for o, g in zip(on, dr2)]
    fj = tuple(-a * diff[d] + sum(hk * (cj[d] - wk[d]) for hk, wk in zip(h, wi)) for d in range(3))
    return V, channels, (a, *h, *fj)


def _lk_list_b(defaults, w, c, waters, pol, L, forces):
    """List B, as :func:`_lk_list_a`.

    The bridge fraction depends on the squared distances between the waters
    of ``i`` and those of ``j``, and on the squared distance of the pair.
    The gradient is ``b * (ci - cj)`` on ``i``, its negative on ``j``,
    ``u[k]`` on water ``k`` of ``i`` and ``v[l]`` on water ``l`` of ``j``.
    The forces are ``(b, u[0][0], ..., v[0][0], ...)`` by water and
    component.
    """
    if "idx" in L:
        _, _, sq, dist, wi, on_i, wj, on_j, ways = _lk_polar_geometry(c, waters, pol, L)
        one = lambda *x: _lk_b_both(defaults, w, *x, on_i, on_j, ways)
    else:
        _, _, sq, dist, wi, on_i, wj, on_j = _lk_pair_geometry(c, waters, L, True)
        one = lambda *x: _lk_b(defaults, w, *x, on_i, on_j, L["prm"], L["bpl"])
    n = range(len(wi))
    s2 = tuple(tuple(_sq(wi[k], wj[l]) for l in n) for k in n)
    energy = lambda dist, sq, s2: one(dist, sq, s2)
    if not forces:
        return (*energy(dist, sq, s2), None)

    def summed(dist, sq, s2):
        V, channels = energy(dist, sq, s2)
        return V.sum(), (V, channels)

    (_, (V, channels)), (slope, dsq, ds2) = jax.value_and_grad(
        summed, argnums=(0, 1, 2), has_aux=True
    )(dist, sq, s2)
    b = _unit_coefficient(dist, slope) + 2.0 * dsq
    h = [[2.0 * jnp.where(on_i[k] & on_j[l], ds2[k][l], 0.0) for l in n] for k in n]
    u = [sum(h[k][l] * (wi[k][d] - wj[l][d]) for l in n) for k in n for d in range(3)]
    v = [sum(h[k][l] * (wj[l][d] - wi[k][d]) for k in n) for l in n for d in range(3)]
    return V, channels, (b, *u, *v)


def _row_sums(t, terms):
    """Each ``[P, rows, width]`` array of ``terms`` summed over the valid
    slots of the rows of the table ``t``: a tuple of ``[P, rows]`` arrays
    from one reduction along the last axis.
    """
    terms = tuple(jnp.where(t["valid"], x, 0) for x in terms)
    zero = tuple(np.zeros((), x.dtype) for x in terms)
    add = lambda p, q: tuple(u + v for u, v in zip(p, q))
    return jax.lax.reduce(terms, zero, add, (2,))


def _rows_to_atoms(t, rows):
    """``[P, n]`` from the ``[P, rows]`` sums of a compact table: zero for an
    atom without a row."""
    n_rows = rows.shape[1]
    back = t["back"]
    return jnp.where(back < n_rows, rows[:, jnp.minimum(back, n_rows - 1)], 0)


def _lk_row_forces(c, waters, pol, A, B, held_a, held_b):
    """Forces on the atoms ``[P, n, 3]`` and on the water sites, in the form
    of the sites of :func:`_lk_waters`, from the per-pair forces of the two
    lists in rows (:func:`row_list`).

    The sums of one side of a list are one reduction along its rows, and one
    along the runs of rows.
    """
    xyz_w, on_w = waters
    MW = len(on_w)
    comp = range(3)
    sites = [(k, d) for k in range(MW) for d in comp]
    mask = (1 << _ATOM_BITS) - 1
    point = lambda x, idx: _rows_with(x, idx)
    c_polar = c[:, pol["idx"]]

    # list A: the polar atom of a row and its waters, and the occluders
    ci, cj = point(c_polar, A["atom"]), point(c, A["idx"] & mask)
    a, h, fj = held_a[0], held_a[1 : 1 + MW], held_a[1 + MW :]
    terms = [a * (ci[d] - cj[d]) for d in comp]
    terms += [h[k] * (xyz_w[k][d][:, A["atom"]][..., None] - cj[d]) for k, d in sites]
    on_polar = [run_sums(sum_terms(terms, 2), A["run"], A["run_k"])]
    on_occluders = unpaired(sum_terms(_from_back(A, paired(fj))[0], 2))
    on_occluders = run_sums(on_occluders, A["back_run"], A["back_run_k"])

    # list B: polar atoms on both sides
    ci, cj = point(c_polar, B["atom"]), point(c_polar, B["idx"] & mask)
    b, u, v = held_b[0], held_b[1 : 1 + 3 * MW], held_b[1 + 3 * MW :]
    terms = [b * (ci[d] - cj[d]) for d in comp] + list(u)
    on_polar.append(run_sums(sum_terms(terms, 2), B["run"], B["run_k"]))
    (b, *v), partner = _from_back(B, [b, *paired(v)])
    cj, ci = point(c_polar, B["back_atom"]), point(c_polar, partner)
    sums = sum_terms([b * (cj[d] - ci[d]) for d in comp] + v, 2)
    sums = [*sums[:3], *unpaired(sums[3:])]
    on_polar.append(run_sums(sums, B["back_run"], B["back_run_k"]))

    on_polar = [sum(x) for x in zip(*on_polar)]
    n_polar, row = pol["idx"].shape[0], pol["row"]
    to_atoms = lambda x: jnp.where(row < n_polar, x[:, jnp.minimum(row, n_polar - 1)], 0)
    on_atoms = jnp.stack([to_atoms(on_polar[d]) + on_occluders[d] for d in comp], -1)
    return on_atoms, tuple(tuple(on_polar[3 + 3 * k + d] for d in comp) for k in range(MW))


def _lk_scatter_forces(c, waters, pol, A, B, held_a, held_b):
    """:func:`_lk_row_forces` for lists that are not in rows, by scatter-adds."""
    xyz_w, on_w = waters
    MW, n_polar = len(on_w), on_w[0].shape[0]
    P, n = c.shape[:2]
    i_a, j_a, i_b, j_b = A["i"], A["j"], B["i"], B["j"]
    vec = lambda xs: jnp.stack(xs, -1)
    cj = _rows_of(c, j_a["idx"])
    w = _rows_of(vec([x for site in xyz_w for x in site]), i_a["row"])  # [P, E, 3 * MW]
    f_i = held_a[0][..., None] * (_rows_of(c, i_a["idx"]) - cj)
    f_w = [held_a[1 + k][..., None] * (w[..., 3 * k : 3 * k + 3] - cj) for k in range(MW)]
    g_i = held_b[0][..., None] * (_rows_of(c, i_b["idx"]) - _rows_of(c, j_b["idx"]))
    on_atoms = jnp.zeros((P, n, 3), c.dtype)
    for side, force in ((i_a, f_i), (j_a, vec(held_a[1 + MW :])), (i_b, g_i), (j_b, -g_i)):
        on_atoms = _add_rows(on_atoms, side["idx"], force)
    on_sites = jnp.zeros((P, n_polar, 3 * MW), c.dtype)
    for side, force in (
        (i_a, jnp.concatenate(f_w, -1)),
        (i_b, vec(held_b[1 : 1 + 3 * MW])),
        (j_b, vec(held_b[1 + 3 * MW :])),
    ):
        on_sites = _add_rows(on_sites, side["row"], force)
    return on_atoms, tuple(tuple(on_sites[..., 3 * k + d] for d in range(3)) for k in range(MW))


def _make_lkball(kt) -> Callable:
    """lk_ball on the bridge-split lists.

    Returns ``f(c, a, w, pairs)``: the total of the four channels ``_LK4``
    weighted by ``w`` ``[4]`` for the coordinates ``c`` ``[P, n, 3]``, per
    coordinate set ``[P]``. Lists cut into
    equal chunks (``"structure"`` of each list has the length of their
    number) give the chunks of list A followed by those of list B,
    ``[P, CA + CB]``. With ``pairs`` the result is left per pair of each
    list, ``([P, E_A], [P, E_B])``, for :func:`row_sums` to add up with
    other terms. ``a`` is the ``"lk"`` group of :func:`s2_arrays`.

    As in :func:`_make_ljlk_elec_sorted`, the weights are inside so that a
    gradient needs one energy per pair and one set of forces. The forward
    pass of a gradient writes them from one kernel per list, and the reverse
    pass sums them onto the atoms and the waters and takes the forces on
    the waters to the atoms that place them. The cotangent of ``w`` is the
    four channel sums.
    """
    defaults, n_waters = kt.defaults, kt.n_waters

    def waters(pol, placing):
        return _lk_waters(pol, placing, n_waters, defaults.lkb_water_dist)

    def from_waters(c, pol, on_waters):
        """``[P, n, 3]``: the forces ``on_waters`` on the sites, taken to the
        atoms that place them."""
        if jax.default_backend() == "cpu":
            placed = lambda c: waters(pol, _lk_placing(pol, c)[1])[0]
            return jax.vjp(placed, c)[1](on_waters)[0]
        index, placing = _lk_placing(pol, c)
        (f,) = jax.vjp(lambda placing: waters(pol, placing)[0], placing)[1](on_waters)
        # One kernel writes the forces on all the placing atoms, and one
        # scatter adds them up. The barrier after it keeps the scatter from
        # adding onto the sum of all the other forces, for the last of which
        # it would wait.
        f = jax.lax.optimization_barrier(f)
        rows = jnp.concatenate([jnp.stack(xyz, -1) for xyz in f], axis=1)
        on_atoms = jnp.zeros(c.shape, rows.dtype).at[:, jnp.concatenate(index)].add(rows)
        return jax.lax.optimization_barrier(on_atoms)

    def sums(L, V, pairs):
        """``V`` ``[P, E]`` summed per coordinate set or chunk, or with
        ``pairs`` the entries of ``V``."""
        if pairs:
            return V.reshape(V.shape[0], -1)
        if "structure" in L:
            return V.reshape((V.shape[0], L["structure"].shape[0], -1)).sum(-1)
        return V.sum(-1) if V.ndim == 2 else V.sum((-2, -1))

    def per_pair(L, ct, held, pairs):
        """The cotangent ``ct`` of :func:`sums` at each pair of ``held``."""
        if pairs:
            return ct.reshape(held.shape)
        if "structure" in L:
            ct = jnp.repeat(ct, held.shape[1] // L["structure"].shape[0], axis=1)
        else:
            ct = ct[:, None]
        return ct[..., None] if "idx" in L else ct

    def both(a, of_a, of_b, pairs):
        """The sums of the two lists as one result, or with ``pairs`` the
        two lists."""
        if pairs:
            return of_a, of_b
        if "structure" in a["A"]:
            return jnp.concatenate([of_a, of_b], axis=1)
        return of_a + of_b

    def each(a, ct, pairs):
        """The cotangent of :func:`both` for list A and for list B."""
        if pairs:
            return ct
        if "structure" in a["A"]:
            n = a["A"]["structure"].shape[0]
            return ct[:, :n], ct[:, n:]
        return ct, ct

    def with_parameters(a, L):
        """The list ``L`` with the type parameters of its pairs. A list
        without them leaves them to be read from the per-atom arrays
        ``a["atom"]``, which keeps fifteen numbers per pair off the device, and
        a list in rows to a table by the parameter sets of the two atoms."""
        if "prm" in L:
            return L
        if "idx" in L:
            return {**L, "type": a["type"], "pairs": a["pairs"]}
        return {**L, "prm": _pair_params(a["atom"], L["i"]["idx"], L["j"]["idx"])}

    def prepare(a):
        """``a`` with what its pairs read besides the coordinates in place of
        the parameters that follows from, for lists that are not in rows:
        the constants of the desolvation, and for either atom of a pair its
        row of the polar atoms and the sites it has."""
        if "idx" in a["A"] or "iso" in a["A"].get("prm", ()):
            return a
        pol = a["polar"]
        origin = jnp.zeros((1, pol["row"].shape[0], 3), pol["is_donor"].dtype)
        _, on = waters(pol, _lk_placing(pol, origin)[1])
        on = jnp.stack(on, -1)  # [R, MW]

        def side(s, sites):
            out = {"idx": s["idx"]}
            if sites:
                row = pol["row"][s["idx"]]
                out["row"] = jnp.minimum(row, on.shape[0] - 1)
                out["on"] = (row < on.shape[0])[:, None] & on[out["row"]]
            return out

        def prepared(L, both):
            L = with_parameters(a, L)
            prm, b = L["prm"], L["bpl"]
            iso = lk_constants(
                _lk_sigma(prm, defaults),
                (prm["i_is_carbon_lk"] > 0.5) & (prm["j_is_carbon_lk"] > 0.5),
                [tuple(prm[f] for f in ("i_lj_radius", "i_lk_dgfree", "i_lk_lambda", "j_lk_volume"))],
                connectivity_weight(b).astype(prm["i_lj_radius"].dtype),
                *_LK_FADE,
            )  # fmt: skip
            kept = ("j_is_donor", "j_is_acceptor") if both else ("j_lj_radius",)
            return {
                "i": side(L["i"], True),
                "j": side(L["j"], both),
                "prm": {"iso": iso, **{f: prm[f] for f in kept}},
                "bpl": b,
                **({"structure": L["structure"]} if "structure" in L else {}),
            }

        return {"A": prepared(a["A"], False), "B": prepared(a["B"], True), "polar": pol}

    def lists(c, a, w, forces):
        # The sites are written once. Left alone, their placement is
        # compiled into every kernel that reads a site.
        xyz, on = waters(a["polar"], _lk_placing(a["polar"], c)[1])
        W = jax.lax.optimization_barrier((jax.tree.map(settled, xyz), on))
        return (
            W,
            _lk_list_a(w, c, W, a["polar"], with_parameters(a, a["A"]), forces),
            _lk_list_b(defaults, w, c, W, a["polar"], with_parameters(a, a["B"]), forces),
        )

    @partial(jax.custom_vjp, nondiff_argnums=(3,))
    def f(c, a, w, pairs=False):
        a = prepare(a)
        _, (VA, _, _), (VB, _, _) = lists(c, a, w, False)
        return both(a, sums(a["A"], VA, pairs), sums(a["B"], VB, pairs), pairs)

    def fwd(c, a, w, pairs):
        a = prepare(a)
        W, (VA, chA, held_a), (VB, chB, held_b) = lists(c, a, w, True)
        # One kernel per list writes the energy and the forces of a pair.
        # Left alone, each of them is computed again in every kernel that
        # reads it.
        # (On a CPU the barrier does not keep them out of their readers,
        # and :func:`settled` holds them.)
        hold = jax.lax.optimization_barrier
        held_a, held_b = tuple(map(settled, held_a)), tuple(map(settled, held_b))
        if "idx" in a["A"]:
            # The kernel that evaluates the pairs of list A sums the energies
            # and the forces on the polar atom of a row and on its waters.
            n = 1 + n_waters
            held_a, held_b = held_a[:n] + hold(held_a[n:]), hold(held_b)
        else:
            (VA, held_a), (VB, held_b) = hold((VA, held_a)), hold((VB, held_b))
        channels = tuple(
            jnp.stack([sums(L, v, pairs) for v in ch], -1)
            for L, ch in ((a["A"], chA), (a["B"], chB))
        )
        total = both(a, sums(a["A"], VA, pairs), sums(a["B"], VB, pairs), pairs)
        return total, (held_a, held_b, channels, W, c, a)

    def bwd(pairs, res, ct):
        held_a, held_b, channels, W, c, a = res
        A, B, pol = a["A"], a["B"], a["polar"]
        ct_a, ct_b = each(a, ct, pairs)
        held_a = tuple(x * per_pair(A, ct_a, x, pairs) for x in held_a)
        held_b = tuple(x * per_pair(B, ct_b, x, pairs) for x in held_b)
        forces = _lk_row_forces if "idx" in A else _lk_scatter_forces
        on_atoms, on_waters = forces(c, W, pol, A, B, held_a, held_b)
        through_waters = from_waters(c, pol, on_waters)
        ct_w = jnp.concatenate(
            [
                (t[..., None] * ch).reshape(-1, ch.shape[-1]).sum(0)
                for t, ch in zip((ct_a, ct_b), channels)
            ]
        )
        # The lists are indices and parameters; nothing differentiates them.
        return on_atoms + through_waters, None, ct_w

    f.defvjp(fwd, bwd)
    f.prepare = prepare
    return f


# --------------------------------------------------------------------------- #
# assembly                                                                     #
# --------------------------------------------------------------------------- #
def _channels_or_total(groups: dict, others: dict, weights, dtype):
    """What the assembled functions return: ``{ScoreType: value}`` for all 9
    channels, or with ``weights`` the weighted total of the channels in that
    mapping from score type to weight.

    ``groups`` maps four score types to the function ``f(w)`` that gives
    their total under the weights ``w`` ``[4]``, and ``others`` holds the
    remaining channels. The total calls each ``f`` once. A single channel
    of a group is its ``f`` of a unit weight.
    """
    if weights is None:
        unit = jnp.eye(4, dtype=dtype)
        return {
            **{st: f(unit[k]) for types, f in groups.items() for k, st in enumerate(types)},
            **others,
        }
    w = lambda types: jnp.stack([jnp.asarray(weights.get(st, 0.0), dtype) for st in types])
    return sum(f(w(types)) for types, f in groups.items()) + sum(
        weights[st] * v for st, v in others.items() if st in weights
    )


# Largest array that :func:`row_sums` joins with others.
_JOIN_BYTES = 1 << 22


@jax.custom_vjp
def _written(x):
    """``x``, written to memory before it is read. The cotangent is left
    alone: that of a sum is an array of ones, which would be written too."""
    return jax.lax.optimization_barrier(x)


_written.defvjp(lambda x: (_written(x), None), lambda _, ct: (ct,))


def row_sums(entries):
    """``[1]``: the sum of the per-entry energies of one conformation, over
    all the arrays ``[1, n]`` of ``entries``.

    The arrays of one dtype are joined before they are summed. An
    accelerator runs a kernel for each array it writes and one more for each
    reduction, and for the short lists of one small structure those
    launches cost more than the arithmetic: joined, the lists are written
    by one kernel and reduced by one. An array of more than ``_JOIN_BYTES``
    is summed on its own, because a gradient program holds its entries in
    memory already and the join would copy them.
    """
    total, small = 0, {}
    for x in entries:
        if x.size * x.dtype.itemsize > _JOIN_BYTES:
            total = total + x.sum(-1)
        else:
            small.setdefault(x.dtype, []).append(x)
    for xs in small.values():
        joined = xs[0] if len(xs) == 1 else jnp.concatenate(xs, 1)
        if len(xs) > 1 and jax.default_backend() != "cpu":
            # Written before they are summed: a reduction that evaluates the
            # entries of every list takes several times as long.
            joined = _written(joined)
        total = total + joined.sum(-1)
    return total


def fast_nonbonded(static: S2Static) -> Callable:
    """Return ``fn(arrays, coords_PN3, weights=None)``: ``{ScoreType: [P]}``
    for all 9 channels, or with ``weights``, a mapping from score type to
    weight, their weighted total ``[P]``.

    ``arrays`` comes from :func:`s2_arrays`. ``fn`` reads the structure only
    through ``arrays``, so compiling it with ``arrays`` as an argument gives
    code that every structure with equally shaped arrays reuses.
    Differentiable in ``coords_PN3``. The gradient of the weighted total is
    the cheap one: see :func:`_make_ljlk_elec_sorted`.

    ``fn.entries(arrays, coords_PN3, weights)`` gives the per-entry energies
    of the weighted total, arrays ``[P, n]`` whose entries sum to it. For
    one conformation :func:`row_sums` adds them up, with those of other
    terms where a caller has them. Several conformations keep one sum per
    list: their lists are long, and the launches of the kernels are a small
    part of their time.
    """
    ljlk_elec, lkball = _make_ljlk_elec_sorted(static), _make_lkball(static.kt)
    hbond_edges = _make_hbond(static.hb_globals)

    def hbond(arrays, c):
        return hbond_edges(c, arrays["hb"])  # [P, E]

    def entries(arrays, coords_PN3, weights):
        c = jnp.asarray(coords_PN3)
        w = lambda types: jnp.stack([jnp.asarray(weights.get(st, 0.0), c.dtype) for st in types])
        out = [ljlk_elec(c, arrays["lj"], w(_LJ4), True), *lkball(c, arrays["lk"], w(_LK4), True)]
        return out + [weights[_HB] * hbond(arrays, c)] if _HB in weights else out

    def fast(arrays, coords_PN3, weights=None):
        c = jnp.asarray(coords_PN3)
        if weights is not None and c.shape[0] == 1:
            return row_sums(entries(arrays, c, weights))
        groups = {
            _LJ4: lambda w: ljlk_elec(c, arrays["lj"], w),
            _LK4: lambda w: lkball(c, arrays["lk"], w),
        }
        return _channels_or_total(groups, {_HB: hbond(arrays, c).sum(axis=-1)}, weights, c.dtype)

    def prepare(arrays):
        """``arrays`` as the energy wants them where they are read many
        times: on a CPU, which holds the parameters of every pair of the
        lists, the constants that follow from them take their place. The
        energy makes them at every call otherwise."""
        lj, lk = ljlk_elec.prepare(arrays["lj"]), lkball.prepare(arrays["lk"])
        return {**arrays, "lj": lj, "lk": lk}

    fast.entries, fast.prepare = entries, prepare
    return fast


def fast_nonbonded_folded(static: S2Static) -> Callable:
    """Return ``fn(arrays, coords, weights=None)`` for the lists of several
    structures on one set of atoms, ``coords`` ``[n, 3]``.

    ``arrays`` holds the lists of :func:`s2_arrays` of all the structures,
    one after the other, with the atoms of each structure at an offset.
    Every list is cut into equal chunks, and no chunk holds entries of two
    structures: ``"structure"`` of the lists ``"lj"``, ``"lk"]["A"``,
    ``"lk"]["B"`` and ``"hb"`` has the length of the number of chunks. A
    gather then reads one flat array through one index, where a stack of
    structures reads a batch of arrays through a batch of indices.

    The result is per chunk: ``{ScoreType: [C]}``, or with ``weights`` the
    triple of the weighted total of LJ, LK and electrostatics, that of
    lk_ball with the chunks of its list A before those of B, and the
    unweighted hbond energy. Differentiable in ``coords``.
    """
    ljlk_elec, lkball = _make_ljlk_elec_sorted(static), _make_lkball(static.kt)
    hbond_edges = _make_hbond(static.hb_globals)

    def fast(arrays, coords, weights=None):
        c = coords.reshape(-1, 3)
        hb = hbond_edges(c[None], arrays["hb"])
        hb = hb.reshape(arrays["hb"]["structure"].shape[0], -1).sum(axis=-1)
        groups = {
            _LJ4: lambda w: ljlk_elec(c[None], arrays["lj"], w)[0],
            _LK4: lambda w: lkball(c[None], arrays["lk"], w)[0],
        }
        if weights is None:
            return _channels_or_total(groups, {_HB: hb}, None, c.dtype)
        w = lambda types: jnp.stack([jnp.asarray(weights.get(st, 0.0), c.dtype) for st in types])
        return groups[_LJ4](w(_LJ4)), groups[_LK4](w(_LK4)), hb

    return fast
