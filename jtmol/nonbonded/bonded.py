"""The bonded terms of the list engine on internal coordinates.

cartbonded, genbonded, the backbone torsions, dunbrack and the disulfides are
functions of distances, angles and dihedrals between two, three and four
atoms. :func:`arrays` lists every such coordinate of a pose in one flat atom
index, the distances first, then the angles, then the dihedrals.
:func:`bonded_energy` gathers the coordinates through that index once,
measures all distances, all angles and all dihedrals, and hands slices of the
three results to the arithmetic of each term, which is the arithmetic the
terms of :mod:`jtmol.score` use.

Evaluated term by term, every list of every term is a gather, a few arrays
and a reduction of its own, and in the gradient a scatter or a table sum of
its own. An accelerator launches a kernel for each, and those launches cost
more than the arithmetic. Here the lists share the gather, the measurement
and the sum of the forces onto atoms.

The same function serves ``K`` conformations of one pose and a stack of ``S``
different poses: the index and the parameters carry a leading axis of length
one or ``S``, and the gathers read the coordinates of all poses as one flat
array. It also serves the lists of several poses laid end to end on one set
of atoms, each list cut into the same number of equal slots with no slot
holding entries of two poses: the energies then come per slot.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.score.backbone_torsion.backbone_torsion_energy_term import _torsion_energies
from jtmol.score.backbone_torsion.omega import OmegaParams
from jtmol.score.cartbonded.potentials import bond_angle_E, bond_length_E, hxltorsion_E
from jtmol.score.common.geom import dihedral_angle, distance, pt_interior_angle
from jtmol.score.common.take import (
    in_rows,
    paired,
    run_sums,
    settled,
    stable_argsort,
    sum_terms,
    take_points,
    unpaired,
)
from jtmol.score.disulfide.potentials import disulfide_internal_E
from jtmol.score.dunbrack.dunbrack_energy_term import (
    DunbrackTermState,
    _library_torsions,
    _resolve_uaids_to_atom_indices,
    _score_residue,
)
from jtmol.score.genbonded.potentials import gen_improper_E, gen_proper_E
from jtmol.score.score_types import ScoreType

_CART, _GEN = "CartBondedEnergyTerm", "GenBondedEnergyTerm"
_BB, _DUN = "BackboneTorsionEnergyTerm", "DunbrackEnergyTerm"
_DIS, _REF = "DisulfideEnergyTerm", "RefEnergyTerm"
# The terms this module evaluates, by class name.
TERMS = (_CART, _GEN, _BB, _DUN, _DIS, _REF)

# Every list of internal coordinates: its part of the state, its name, the
# atoms of an entry and the score type that makes it worth listing (None for
# a list every score type of its term reads). The flat index holds the lists
# of two atoms in this order, then those of three, then those of four.
_LISTS = (
    ("cart", "length", 2, ScoreType.cart_lengths),
    ("cart", "angle", 3, ScoreType.cart_angles),
    ("cart", "torsion", 4, ScoreType.cart_torsions),
    ("cart", "improper", 4, ScoreType.cart_impropers),
    ("cart", "hxltorsion", 4, ScoreType.cart_hxltorsions),
    ("gen", "bond_length", 2, ScoreType.gen_bond_length),
    ("gen", "bond_angle", 3, ScoreType.gen_bond_angle),
    ("gen", "torsion", 4, ScoreType.gen_torsions),
    ("gen", "improper", 4, ScoreType.gen_torsions),
    ("gen", "inter_torsion", 4, ScoreType.gen_torsions),
    ("bb", "torsion", 4, None),
    ("dun", "torsion", 4, None),
    ("dis", "length", 2, None),
    ("dis", "angle", 3, None),
    ("dis", "torsion", 4, None),
)
# Fields of the dunbrack state that are tables of the library. Every pose
# scored with one database shares them.
_DUN_TABLES = (
    "rot_neglnprob_table", "rot_mean_table", "rot_sdev_table", "rotind2tableind", "bb_start",
    "bb_step", "bb_period", "semirot_table", "semirot_index_for_aa", "semirot_rotind2tableind",
    "semirot_start", "semirot_step", "semirot_period",
)  # fmt: skip
# Its fields by block type, which belong to a palette. :func:`arrays` reads
# them per block.
_DUN_PER_TYPE = (
    "aa_table_ind", "n_chi_per_type", "n_rotameric_chi_per_type", "is_semirotameric_per_type",
    "mirror_per_type",
)  # fmt: skip


def fields(state) -> dict:
    """The fields of a term state, which is a mapping or an attrs object."""
    return state if isinstance(state, dict) else vars(state)


def tables(parts: dict) -> dict:
    """The arrays of the bonded state that every pose of a database shares:
    the spline tables of the backbone torsions and the dunbrack library.
    ``parts`` maps the class name of a term to the fields of its state."""
    out = {}
    if _BB in parts:
        f = parts[_BB]
        out["bb"] = {
            "rama": f["rama_table"],
            "rama_start": f["rama_bbstart"],
            "rama_step": f["rama_bbstep"],
            "sigma": f["omega_params"].k_table,
            "mu": f["omega_params"].omega0_table,
            "omega_start": f["omega_params"].bbstart,
            "omega_step": f["omega_params"].bbstep,
        }
    if _DUN in parts and not parts[_DUN]["empty"]:
        out["dun"] = {name: parts[_DUN][name] for name in _DUN_TABLES}
    return out


def listed(state: dict) -> set:
    """The score types whose lists ``state`` holds, among those that have a
    list of their own."""
    return {st for part, name, _, st in _LISTS if st is not None and name in state.get(part, {})}


# Entries of a row of the table of the reverse pass.
_ROW = 8


def host_table(cap: Optional[Callable] = None) -> Callable:
    """``table(idx, n)`` for :func:`arrays` on the host: the positions of the
    flat index ``idx`` that read an atom, atom by atom in rows of ``_ROW``
    slots (:func:`~jtmol.score.common.take.in_rows`): ``rows [1, R, _ROW]``,
    -1 in unused slots, ``run [1, n, 2]`` and the counter ``run_k``.
    ``cap("bonded_rows", count)`` and ``cap("bonded_run", count)`` give the
    padded number of rows and length of the longest run."""

    def table(idx, n):
        at = np.flatnonzero(idx >= 0)
        slot, owner, run = in_rows(np.bincount(idx[at], minlength=n), _ROW)
        n_rows, longest = owner.size, int(run[:, 1].max(initial=0))
        if cap is not None:
            n_rows, longest = cap("bonded_rows", n_rows), cap("bonded_run", longest)
        rows = np.full(n_rows * _ROW, -1, np.int32)
        rows[slot] = at[stable_argsort(idx[at], n)]
        return {
            "rows": rows.reshape(1, n_rows, _ROW),
            "run": run[None],
            "run_k": np.arange(longest, dtype=np.int32)[None],
        }

    return table


def arrays(parts: dict, pose: dict, types, table: Optional[Callable] = None, xp=np) -> dict:
    """The arrays :func:`bonded_energy` reads for one pose, apart from the
    shared :func:`tables`.

    ``parts`` maps the class name of a term to the fields of its padded
    state, each with a leading pose axis of length one. ``pose`` holds
    ``block_type_ind [1, B]``, ``block_coord_offset [1, B]``, ``connections
    [1, B, C, 2]``, the atom count ``n_atoms`` and the palette's
    ``conn_atoms``. ``types`` are the weighted score types: a list that only
    unweighted types read is left out. ``table(idx, n_atoms)`` builds the
    table of the reverse pass, see :func:`host_table`; without it the
    gradient scatters. ``xp`` is the array module, ``numpy`` on the host and
    ``jax.numpy`` inside a compiled setup.

    An entry that scores nothing has -1 for all of its atoms.
    """
    bti = pose["block_type_ind"]
    real = bti >= 0
    lists, out = {}, {}
    # On the host the fields are read as numpy arrays, a field at a time: a
    # state also holds tables of a hundred megabytes that stay where they are.
    read = lambda name, *keys: [
        np.asarray(parts[name][k]) if xp is np else parts[name][k] for k in keys
    ]

    def keep(part, name, atoms, on=None):
        """List ``atoms [1, ..., k]``, the entries marked ``on`` if given."""
        if on is not None:
            atoms = xp.where(on[..., None], atoms, -1)
        lists[(part, name)] = atoms.reshape(1, -1, atoms.shape[-1])

    for term, rows in ((_CART, _LISTS[:5]), (_GEN, _LISTS[5:10])):
        for part, name, _, st in rows:
            if term not in parts or st not in types:
                continue
            atoms, params = read(term, f"{name}_atoms", f"{name}_params")
            # the padding entries of cartbonded hold -1 already
            keep(part, name, atoms, None if term == _CART else read(term, f"{name}_mask")[0])
            out.setdefault(part, {})[name] = params
    if _BB in parts:
        *torsions, rama, omega, mirror = read(
            _BB, "phi_atom_idx", "psi_atom_idx", "omega_atom_idx",
            "aa_rama_idx", "aa_omega_idx", "mirror",
        )  # fmt: skip
        keep("bb", "torsion", xp.stack(torsions, axis=2))  # [1, B, 3, 4]
        out["bb"] = {"rama": rama, "omega": omega, "mirror": mirror}
    if _DUN in parts and not parts[_DUN]["empty"]:
        uaids = read(_DUN, "dihedral_uaids")[0][xp.where(real, bti, 0)]  # [1, B, 6, 4, 3]
        atoms, found = _resolve_uaids_to_atom_indices(
            uaids, bti, pose["block_coord_offset"], pose["connections"], pose["conn_atoms"],
            None, xp=xp,
        )  # fmt: skip
        keep("dun", "torsion", atoms, found.all(axis=-1))
        out["dun"] = {"real": real}
        for name, per_type in zip(_DUN_PER_TYPE, read(_DUN, *_DUN_PER_TYPE)):
            out["dun"][name] = per_type[xp.where(real, bti, 0)]
    if _DIS in parts and parts[_DIS]["ca_idx"].shape[1]:
        ca, cb, sg, is_cys, partner_sg, mirror = read(
            _DIS, "ca_idx", "cb_idx", "sg_idx", "is_cys", "partner_sg", "mirror"
        )
        slot = xp.arange(ca.shape[1])
        # A pair is scored once, at the lower of its two cysteines.
        bonded = (
            is_cys[:, :, None]
            & is_cys[:, None, :]
            & (partner_sg[:, :, None] == sg[:, None, :])
            & (slot[:, None] < slot[None, :])
        )
        on, partner = bonded.any(axis=2), bonded.argmax(axis=2)
        other = lambda x: xp.take_along_axis(x, partner, axis=1)
        ca_j, cb_j, sg_j = other(ca), other(cb), other(sg)
        entry = lambda *atoms: xp.where(on[..., None], xp.stack(atoms, axis=-1), -1)
        keep("dis", "length", entry(sg, sg_j))
        keep("dis", "angle", xp.concatenate([entry(cb, sg, sg_j), entry(cb_j, sg_j, sg)], axis=1))
        keep(
            "dis", "torsion",
            xp.concatenate(
                [entry(cb, sg, sg_j, cb_j), entry(ca, cb, sg, sg_j), entry(ca_j, cb_j, sg_j, sg)],
                axis=1,
            ),
        )  # fmt: skip
        out["dis"] = {"mirror_i": mirror, "mirror_j": other(mirror)}
    if _REF in parts:
        values = read(_REF, "ref_values")[0][xp.where(real, bti, 0)]
        # The reference energy of the pose. A float64 sum of these float32
        # values is exact, so the host and the compiled setup agree on it.
        total = xp.where(real, values, 0.0).astype(np.float64).sum(axis=1)
        out["ref"] = total.astype(np.float32)

    ordered = [
        lists[(part, name)][..., a]
        for k in (2, 3, 4)
        for a in range(k)
        for part, name, atoms, _ in _LISTS
        if atoms == k and (part, name) in lists
    ]
    idx = xp.concatenate(ordered, axis=1) if ordered else xp.zeros((1, 0))
    out["idx"] = idx.astype(np.int32)
    if table is not None:
        out["tab"] = table(out["idx"][0], pose["n_atoms"])
    return out


def _lengths(state: dict) -> dict:
    """Entries of each list of ``state``, by ``(part, name)``."""
    out = {}
    for name, params in state.get("cart", {}).items():
        out[("cart", name)] = params.shape[-2]
    for name, params in state.get("gen", {}).items():
        per_block = 1 if name == "inter_torsion" else params.shape[-3]
        out[("gen", name)] = per_block * params.shape[-2]
    if "bb" in state:
        out[("bb", "torsion")] = 3 * state["bb"]["mirror"].shape[-1]
    if "dun" in state:
        out[("dun", "torsion")] = 6 * state["dun"]["real"].shape[-1]
    if "dis" in state:
        n_cys = state["dis"]["mirror_i"].shape[-1]
        out.update({("dis", "length"): n_cys, ("dis", "angle"): 2 * n_cys})
        out[("dis", "torsion")] = 3 * n_cys
    return out


_MEASURES = {2: distance, 3: pt_interior_angle, 4: dihedral_angle}


def _points(c, at, kinds):
    """The atoms of the coordinates of ``kinds``, ``(atoms, entries)`` of
    each, from ``c [n, 3]`` at ``at [P, M]``: per kind, atom and component
    an array ``[P, entries]``."""
    out, start = [], 0
    for k, total in kinds:
        rows = [at[:, start + a * total : start + (a + 1) * total] for a in range(k)]
        if jax.default_backend() == "cpu":
            points = take_points(c, rows)
        else:
            points = tuple(tuple(c[i][..., d] for d in range(3)) for i in rows)
        out.append(points)
        start += k * total
    return out


@partial(jax.custom_vjp, nondiff_argnums=(0,))
def _measured(kinds, c, at, tab):
    """The internal coordinates ``[P, entries]`` of every kind of ``kinds``
    for the coordinates ``c [P, n, 3]``, read at ``at [P, M]``. ``tab`` holds
    the positions of ``at`` that read an atom, see :func:`host_table`."""
    points = _points(c.reshape(-1, 3), at, kinds)
    return tuple(_MEASURES[k](*p) for (k, _), p in zip(kinds, points))


def _measured_fwd(kinds, c, at, tab):
    made = []
    for (k, _), p in zip(kinds, _points(c.reshape(-1, 3), at, kinds)):
        value, pull = jax.vjp(lambda *p: _MEASURES[k](*p), *p)
        made.append((value, pull(jnp.ones_like(value))))
    # One kernel per kind writes the coordinates and their derivatives. Left
    # alone, the derivatives are computed for every slot of the table.
    made = jax.lax.optimization_barrier(made)
    return tuple(value for value, _ in made), ([d for _, d in made], tab)


def _measured_bwd(kinds, res, ct):
    derivatives, tab = res
    # the components of the force at every position of the index
    flat = [
        jnp.concatenate([t * p[d] for t, atoms in zip(ct, derivatives) for p in atoms], axis=1)
        for d in range(3)
    ]
    flat = jax.lax.optimization_barrier(paired(flat))
    n_poses, size = flat[0].shape
    # A reduction along the rows with the gathers inside it, so that nothing
    # of the size of the rows is written.
    rows = tab["rows"]
    at = jnp.maximum(rows, 0) + size * jnp.arange(n_poses, dtype=rows.dtype)[:, None, None]
    sums = sum_terms([jnp.where(rows >= 0, x.reshape(-1)[at], 0) for x in flat], 2)
    sums = run_sums(unpaired(sums), tab["run"], tab["run_k"][0])
    return jnp.stack(sums, -1), None, None


_measured.defvjp(_measured_fwd, _measured_bwd)


@jax.custom_vjp
def _held_back(x):
    """``x``, whose cotangent is written out before anything reads it."""
    return x


_held_back.defvjp(lambda x: (x, None), lambda _, ct: (jax.lax.optimization_barrier(ct),))


def _columns(x):
    """The columns of ``x [P, rows, n]``, a tuple of ``n`` arrays. Off the
    CPU one kernel writes their cotangents, each an array of its own. As one
    array they would come from a kernel that takes a branch per column."""
    columns = tuple(x[..., k] for k in range(x.shape[-1]))
    return columns if jax.default_backend() == "cpu" else _held_back(columns)


def bonded_energy(terms) -> Callable:
    """Return ``fn(state, coords)``: ``{ScoreType: [P]}`` of the bonded terms
    among ``terms`` for ``coords [..., n, 3]``, ``P`` coordinate sets in all.

    ``state`` holds :func:`arrays` under their names and :func:`tables` under
    ``"tables"``. Its arrays may carry further leading axes of length one or
    of the lengths of ``coords``, as the arrays of a stack of poses do. With
    ``"slot"`` in ``state``, an array of the length of the number of slots,
    ``coords`` is one set and the result is ``{ScoreType: [slots]}``.
    Differentiable in ``coords``.

    ``fn.entries(state, coords)`` gives ``{ScoreType: arrays}``, the
    per-entry energies ``[P, entries]`` that sum to each score type, for
    :func:`jtmol.nonbonded.fast.row_sums` to add up with those of other
    terms.
    """
    by_name = {type(term).__name__: term for term in terms}
    disulfide = by_name[_DIS]._cached_params() if _DIS in by_name else None

    def lists(state: dict, coords) -> tuple:
        """Per score type, the arrays ``[P, entries]`` that sum to it and
        the dtype the dense term returns it in, None for that of the sum."""
        n = coords.shape[-2]
        c = coords.reshape(-1, n, 3)
        n_poses = c.shape[0]
        # an array of the state with its last ``rank`` axes and one pose axis
        lead = lambda x, rank: x.reshape(
            (math.prod(x.shape[: x.ndim - rank]),) + x.shape[x.ndim - rank :]
        )
        # a value per block, for every coordinate set
        per_block = lambda x: jnp.broadcast_to(lead(x, 1), (n_poses, x.shape[-1]))

        idx = lead(state["idx"], 1)
        # The rows of all the poses, laid end to end. Padding entries read atom 0.
        at = jnp.maximum(idx, 0) + n * jnp.arange(n_poses, dtype=idx.dtype)[:, None]

        lengths = _lengths(state)
        of_kind = {
            k: [(part, name) for part, name, atoms, _ in _LISTS if atoms == k] for k in (2, 3, 4)
        }
        of_kind = {k: [key for key in keys if key in lengths] for k, keys in of_kind.items()}
        kinds = tuple((k, sum(lengths[key] for key in keys)) for k, keys in of_kind.items() if keys)
        # Held in memory: every list of the kind and the reverse pass read
        # them, and each of them would otherwise measure them again.
        if "tab" in state:
            ranks = {"rows": 2, "run": 2, "run_k": 1}
            tab = {name: lead(x, ranks[name]) for name, x in state["tab"].items()}
            values = jax.lax.optimization_barrier(_measured(kinds, c, at, tab))
        else:
            points = _points(c.reshape(-1, 3), at, kinds)
            values = [
                jax.lax.optimization_barrier(settled(_MEASURES[k](*p)))
                for (k, _), p in zip(kinds, points)
            ]
        q, on, start = {}, {}, 0
        for (k, total), value in zip(kinds, values):
            # an entry is marked by its first atom
            scored, first = idx[:, start : start + total] >= 0, 0
            start += k * total
            # The derivatives of the dihedrals that no table reads depend on
            # the measurement alone. Held, they are ready when those of the
            # table terms come out of their chain of kernels.
            plain = value
            if k == 4 and jax.default_backend() != "cpu":
                n_plain = sum(lengths[key] for key in of_kind[k] if key[0] in ("cart", "gen"))
                plain = _held_back(value[:, :n_plain])
            for key in of_kind[k]:
                source = plain if key[0] in ("cart", "gen") else value
                q[key], on[key] = (
                    source[:, first : first + lengths[key]],
                    scored[:, first : first + lengths[key]],
                )
                first += lengths[key]

        # per score type: arrays [P, entries] that sum to it, and the dtype
        # the dense term returns it in
        parts: dict = {}
        cast: dict = {}

        def add(st, part, name, energy, dtype=None):
            parts.setdefault(st, []).append(jnp.where(on[(part, name)], energy, 0.0))
            cast[st] = dtype

        for part, name, _, st in _LISTS[:5]:
            if (part, name) in q:
                p = lead(state["cart"][name], 2)
                p = tuple(p[..., i] for i in range(p.shape[-1]))
                form = {"length": bond_length_E, "angle": bond_angle_E}.get(name, hxltorsion_E)
                add(st, part, name, form(q[(part, name)], *p))
        for part, name, _, st in _LISTS[5:10]:
            if (part, name) in q:
                p = state["gen"][name]
                p = p.reshape((-1, lengths[(part, name)], p.shape[-1]))
                p = tuple(p[..., i] for i in range(p.shape[-1]))
                v = q[(part, name)]
                if name == "bond_length":
                    energy = bond_length_E(v, *p)
                elif name == "bond_angle":
                    energy = bond_angle_E(v, *p)
                elif name == "improper":
                    energy = gen_improper_E(v, *p)
                else:  # an inter-residue torsion carries an improper as well
                    energy = gen_proper_E(v, *p[:5])
                    if name == "inter_torsion":
                        energy = energy + gen_improper_E(v, *p[5:])
                add(st, part, name, energy)

        if "bb" in state:
            b, t = state["bb"], state["tables"]["bb"]
            n_blocks = b["mirror"].shape[-1]
            phi, psi, omega = _columns(q[("bb", "torsion")].reshape(n_poses, n_blocks, 3))
            found = jnp.broadcast_to(
                on[("bb", "torsion")].reshape(-1, n_blocks, 3), (n_poses, n_blocks, 3)
            )
            omega_params = OmegaParams(
                k_table=t["sigma"], omega0_table=t["mu"],
                bbstart=t["omega_start"], bbstep=t["omega_step"],
            )  # fmt: skip
            residue = lambda phi, psi, omega, bb_ok, omega_ok, rama, om, mirror: _torsion_energies(
                phi, psi, omega, bb_ok, omega_ok, rama, om, mirror,
                t["rama"], t["rama_start"], t["rama_step"], omega_params,
            )  # fmt: skip
            rama, omega = jax.vmap(jax.vmap(residue))(
                phi, psi, omega,
                found[..., 0] & found[..., 1], found[..., 2],
                per_block(b["rama"]), per_block(b["omega"]),
                per_block(b["mirror"]).astype(c.dtype),
            )  # fmt: skip
            parts[ScoreType.rama], parts[ScoreType.omega] = [rama], [omega]
            cast[ScoreType.rama] = cast[ScoreType.omega] = jnp.float32

        if "dun" in state:
            d = {name: per_block(x) for name, x in state["dun"].items()}
            n_blocks = d["real"].shape[1]
            measured = jnp.broadcast_to(
                on[("dun", "torsion")].reshape(-1, n_blocks, 6), (n_poses, n_blocks, 6)
            )
            torsions, counted = _library_torsions(
                q[("dun", "torsion")].reshape(n_poses, n_blocks, 6), measured, d["mirror_per_type"]
            )
            if jax.default_backend() != "cpu":
                torsions = _columns(torsions)
            library = DunbrackTermState(
                empty=False, dihedral_uaids=None, **dict.fromkeys(_DUN_PER_TYPE),
                **state["tables"]["dun"],
            )  # fmt: skip
            residue = jax.vmap(_score_residue, in_axes=(0,) * 7 + (None,))
            rot, rotdev, semirot = jax.vmap(residue, in_axes=(0,) * 7 + (None,))(
                torsions, counted, d["real"], d["aa_table_ind"], d["n_chi_per_type"],
                d["n_rotameric_chi_per_type"], d["is_semirotameric_per_type"], library,
            )  # fmt: skip
            parts[ScoreType.dunbrack_rot] = [rot]
            parts[ScoreType.dunbrack_rotdev] = [rotdev]
            parts[ScoreType.dunbrack_semirot] = [semirot]

        if "dis" in state:
            d = state["dis"]
            n_cys = d["mirror_i"].shape[-1]
            angle = q[("dis", "angle")].reshape(n_poses, 2, n_cys)
            torsion = q[("dis", "torsion")].reshape(n_poses, 3, n_cys)
            energy = disulfide_internal_E(
                q[("dis", "length")], angle[:, 0], angle[:, 1],
                torsion[:, 0], torsion[:, 1], torsion[:, 2], disulfide,
                lead(d["mirror_i"], 1).astype(c.dtype), lead(d["mirror_j"], 1).astype(c.dtype),
            )  # fmt: skip
            add(ScoreType.disulfide, "dis", "length", energy, jnp.float32)

        return parts, cast

    def fn(state: dict, coords) -> dict:
        parts, cast = lists(state, coords)
        n_out = state["slot"].shape[0] if "slot" in state else math.prod(coords.shape[:-2])
        out = {}
        for st, pieces in parts.items():
            pieces = [piece.reshape(n_out, -1) for piece in pieces]
            total = jnp.sum(pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces, 1), axis=1)
            out[st] = total if cast.get(st) is None else total.astype(cast[st])
        if "ref" in state:
            out[ScoreType.ref] = jnp.broadcast_to(state["ref"].reshape(-1), (n_out,))
        return out

    def entries(state: dict, coords) -> dict:
        parts, cast = lists(state, coords)
        # Each entry in the dtype the dense term returns its sum in, so that
        # a gradient leaves the term in that precision as well.
        parts = {
            st: [x if cast.get(st) is None else x.astype(cast[st]) for x in pieces]
            for st, pieces in parts.items()
        }
        if "ref" in state:
            n_poses = math.prod(coords.shape[:-2])
            parts[ScoreType.ref] = [jnp.broadcast_to(state["ref"].reshape(-1, 1), (n_poses, 1))]
        return parts

    fn.entries = entries
    return fn
