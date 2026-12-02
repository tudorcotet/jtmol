"""Side-chain chi sampling from the Dunbrack rotamer library.

Ported from ``tmol.pack.rotamer.dunbrack``. For every allowed block type the
library knows, at every block where this sampler is enabled:

1. measure the block's phi and psi (a missing one, at a chain end, reads the
   library at its neutral value: phi -60, psi +60 degrees);
2. take the library's rotamers in decreasing probability at the phi/psi bin,
   interpolate each probability at the exact phi/psi, and keep rotamers while
   the probability accumulated before them is at most 0.98;
3. expand each kept rotamer over the residue type's own chi samples (proton
   chi such as the serine hydroxyl) and, where the task asks for it, over one
   standard deviation either side of a library chi;
4. interpolate the library's mean (and standard deviation) for each chi.

Probabilities, means and standard deviations are interpolated with periodic
bicubic B-splines on the library's 10 degree phi/psi grid.
"""

from __future__ import annotations

import math
from functools import cached_property
from typing import Any, Optional, Tuple

import attr
import numpy as np

from jtmol.database.chemical import l_base_name
from jtmol.pack.rotamer.kinforest import coord_dihedrals
from jtmol.pack.rotamer.samplers import (
    ConformerSampler,
    _allowed_for_sampler,
    chi_moving_roots,
    is_proton_chi,
)

PROB_CUMSUM_LIMIT = np.float32(0.98)


# --------------------------------------------------------------------------- #
# Periodic cubic B-splines.                                                    #
# --------------------------------------------------------------------------- #


def _bspline3_coeffs_axis(arr: np.ndarray, axis: int) -> np.ndarray:
    """Periodic cubic B-spline prefilter along one axis.

    Same recursion as ``jtmol.score.dunbrack.potentials._bspline3_coeffs_1d``,
    run over all stripes at once.
    """
    c = np.moveaxis(np.asarray(arr, dtype=np.float64), axis, -1).copy()
    n = c.shape[-1]
    if n <= 1:
        return np.moveaxis(c, -1, axis)
    pole = math.sqrt(3.0) - 2.0
    c *= (1.0 - pole) * (1.0 - 1.0 / pole)
    horizon = int(math.ceil(math.log(4 * np.finfo(np.float64).eps) / math.log(abs(pole))))

    zn = pole
    s = c[..., 0].copy()
    for i in range(1, min(horizon, n)):
        s += zn * c[..., n - i]
        zn *= pole
    c[..., 0] = s if horizon < n else s / (1.0 - zn)
    for j in range(1, n):
        c[..., j] += pole * c[..., j - 1]

    zn = pole
    s = c[..., n - 1].copy()
    for i in range(min(horizon, n)):
        s += zn * c[..., i]
        zn *= pole
    c[..., n - 1] = s * (-pole) if horizon < n else s * (-pole / (1.0 - zn))
    for j in range(n - 2, -1, -1):
        c[..., j] = pole * (c[..., j + 1] - c[..., j])
    return np.moveaxis(c, -1, axis)


def bspline3_coeffs_2d(tables: np.ndarray) -> np.ndarray:
    """Bicubic coefficients for tables whose last two axes are (phi, psi)."""
    return _bspline3_coeffs_axis(_bspline3_coeffs_axis(tables, -2), -1)


def _columns_last(tables: np.ndarray) -> np.ndarray:
    """Bicubic coefficients of tables ``[n, phi, psi, columns]``."""
    coeffs = bspline3_coeffs_2d(np.moveaxis(tables, -1, 1))
    return np.ascontiguousarray(np.moveaxis(coeffs, 1, -1))


def _weights(f: np.ndarray) -> np.ndarray:
    w3 = f**3 / 6.0
    w0 = 1.0 / 6.0 + 0.5 * f * (f - 1.0) - w3
    w2 = f + w0 - 2.0 * w3
    return np.stack([w0, 1.0 - w0 - w2 - w3, w2, w3], axis=-1)


def bspline3_interpolate_2d(coeffs: np.ndarray, point: np.ndarray, rows: np.ndarray, at):
    """Rows of ``[n, ni, nj, columns]`` periodic coefficient tables at grid points.

    Entry ``k`` of the result is row ``rows[k]`` at the grid point ``at[point[k]]``.
    """
    ni, nj = coeffs.shape[1:3]
    base = np.floor(at).astype(np.int64)
    wi, wj = _weights(at[:, 0] - base[:, 0]), _weights(at[:, 1] - base[:, 1])
    weights = (wi[:, :, None] * wj[:, None, :]).reshape(-1, 16)
    ii = (base[:, :1] - 1 + np.arange(4)) % ni
    jj = (base[:, 1:] - 1 + np.arange(4)) % nj
    cell = (ii[:, :, None] * nj + jj[:, None, :]).reshape(-1, 16)
    values = np.take(coeffs.reshape(-1, coeffs.shape[-1]), rows[:, None] * ni * nj + cell[point], 0)
    return np.einsum("kwc,kw->kc", values, weights[point])  # of [k, 16, columns]


# --------------------------------------------------------------------------- #
# Library and block-type tables.                                               #
# --------------------------------------------------------------------------- #


class _Libraries:
    """The tables of every amino acid, one after another, with spline
    coefficients built on first use.

    Every table is on the same grid of phi and psi.
    """

    def __init__(self, dun_db: Any):
        libraries = tuple(dun_db.rotameric_libraries or ())
        libraries += tuple(dun_db.semi_rotameric_libraries or ())
        self.index = {lib.table_name: k for k, lib in enumerate(libraries)}
        self._data = data = [lib.rotameric_data for lib in libraries]
        if not data:
            return
        self.n_chi = np.array([d.rotamers.shape[1] for d in data])
        self.n_rotamers = np.array([d.rotamer_probabilities.shape[0] for d in data])
        self.first = np.cumsum(self.n_rotamers) - self.n_rotamers
        start, step = (
            np.radians(np.array([getattr(d, f"backbone_dihedral_{x}") for d in data], np.float64))
            for x in ("start", "step")
        )
        self.bb_start, self.bb_step = start[0], step[0]
        if (start != start[0]).any() or (step != step[0]).any():
            raise NotImplementedError("rotamer libraries on different grids of phi and psi")
        # By table and bin, the rotamers in decreasing probability, padded.
        grid = data[0].prob_sorted_rot_inds.shape[:2]
        self.ranked = np.zeros((len(data), *grid, self.n_rotamers.max()), dtype=np.int64)
        for k, d in enumerate(data):
            n = self.n_rotamers[k]
            self.ranked[k, ..., :n] = np.asarray(d.prob_sorted_rot_inds)[..., :n]

    def _coefficients(self, name: str, change: Any) -> np.ndarray:
        tables = []
        for d in self._data:
            table = change(np.array(getattr(d, name), dtype=np.float64))
            table = table.reshape(*table.shape[:3], -1)
            room = int(self.n_chi.max()) - table.shape[3] if name != "rotamer_probabilities" else 0
            tables.append(np.pad(table, [(0, 0)] * 3 + [(0, room)]))
        return _columns_last(np.concatenate(tables))

    @cached_property
    def prob(self) -> np.ndarray:  # [n_rot, n_phi, n_psi, 1]
        return self._coefficients("rotamer_probabilities", lambda p: np.where(p == 0, 1e-6, p))

    @cached_property
    def mean(self) -> np.ndarray:  # [n_rot, n_phi, n_psi, n_chi], radians
        # One angular branch per table, so neighbouring grid points do not
        # differ by a full turn.
        return self._coefficients(
            "rotamer_means", lambda m: np.radians(np.where(m < -120, m + 360, m))
        )

    @cached_property
    def sdev(self) -> np.ndarray:
        return self._coefficients("rotamer_stdvs", np.radians)

    def lookup(self, phi_psi: np.ndarray):
        """Grid coordinates and bins of (phi, psi) pairs."""
        missing = np.array([-math.pi / 3, math.pi / 3])
        phi_psi = np.where(np.isnan(phi_psi), missing, phi_psi)
        at = ((phi_psi - self.bb_start) % (2 * math.pi)) / self.bb_step
        at = np.where(at >= (2 * math.pi / self.bb_step + 0.5).astype(np.int64), 0.0, at)
        return at, at.astype(np.int64)


@attr.s(auto_attribs=True, frozen=True, slots=True)
class _BlockTypeChi:
    """What this sampler builds for one block type."""

    library: Optional[str]  # table name, or None
    chi_defining_atom: np.ndarray  # int[n_chi]: third atom of each chi, -1 if unset
    samples: tuple  # per chi: the residue type's own samples in radians, or None
    # A D-amino acid reads the library of its L form at the mirror image of
    # its backbone and takes the mirror image of the library's chi.
    mirrored: bool = False


# The libraries of each database, with the database so that its id stays taken.
_LIBRARIES: dict = {}


def _libraries(dun_db: Any) -> _Libraries:
    """The database's libraries, shared by every sampler of it.

    A task usually gets a sampler of its own, and the spline coefficients of
    a library take longer to build than a small protein's rotamers.
    """
    entry = _LIBRARIES.get(id(dun_db))
    if entry is None:
        if len(_LIBRARIES) >= 16:
            _LIBRARIES.clear()
        entry = _LIBRARIES[id(dun_db)] = dun_db, _Libraries(dun_db)
    return entry[1]


class DunbrackChiSampler(ConformerSampler):
    """Sample amino-acid side chains from the Dunbrack libraries of a database."""

    def __init__(self, dun_db: Any):
        self.dun_db = dun_db
        self._table_for_residue = {m.residue_name: m.dun_table_name for m in dun_db.dun_lookup}
        self._libraries = _libraries(dun_db)
        self._bt_cache: dict = {}

    def _library_for_rt(self, rt: Any) -> Optional[str]:
        """Table a residue type reads: its own, that of the L form it mirrors,
        else its ``dunbrack_reference``."""
        for name in (
            rt.base_name,
            l_base_name(rt),
            getattr(rt, "dunbrack_reference", None),
        ):
            table = self._table_for_residue.get(name)
            if table in self._libraries.index:
                return table
        return None

    def defines_rotamers_for_rt(self, rt: Any) -> bool:
        polymer = rt.properties.polymer
        if not polymer.is_polymer or polymer.polymer_type != "amino_acid":
            return False
        if self._library_for_rt(rt) is not None:
            return True
        # No library, but heavy-atom chi of its own to turn.
        return any(not is_proton_chi(rt, cs) for cs in rt.chi_samples)

    def first_sc_atoms_for_rt(self, rt: Any) -> Tuple[str, ...]:
        """The atom chi1 turns, which is where the side chain starts."""
        if self._library_for_rt(rt) is None:
            roots: dict = {}
            for cs in rt.chi_samples:
                for at in chi_moving_roots(rt, cs.chi_dihedral):
                    roots[at] = None
            return tuple(roots)
        return tuple(t.c.atom for t in rt.torsions if t.name == "chi1")

    def _block_type_chi(self, rt: Any) -> _BlockTypeChi:
        cached = self._bt_cache.get(rt.name)
        if cached is not None:
            return cached
        table = self._library_for_rt(rt)
        libraries = self._libraries
        n_lib_chi = int(libraries.n_chi[libraries.index[table]]) if table is not None else 0
        n_chi = max([n_lib_chi] + [int(cs.chi_dihedral[3:]) for cs in rt.chi_samples])
        chi_defining_atom = np.full(n_chi, -1, dtype=np.int64)
        for i in range(n_lib_chi):
            chi_defining_atom[i] = rt.torsion_to_uaids[f"chi{i + 1}"][2][0]
        samples = [None] * n_chi
        for cs in rt.chi_samples:
            i = int(cs.chi_dihedral[3:]) - 1
            chi_defining_atom[i] = rt.torsion_to_uaids[cs.chi_dihedral][2][0]
            # Every residue is treated as buried: each sample, then each
            # expansion below and above it.
            expanded = []
            for sample in cs.samples:
                expanded.append(sample)
                for expansion in cs.expansions:
                    expanded += [sample - expansion, sample + expansion]
            samples[i] = np.radians(np.array(expanded, dtype=np.float64))
        info = _BlockTypeChi(
            table,
            chi_defining_atom,
            tuple(samples),
            mirrored=rt.properties.polymer.sidechain_chirality == "d",
        )
        self._bt_cache[rt.name] = info
        return info

    def _backbone_dihedrals(self, pose_stack, coords, pose, block, names) -> np.ndarray:
        """Dihedrals ``[n, len(names)]`` of blocks in radians; NaN where an atom
        is missing."""
        pbt = pose_stack.packed_block_types
        offsets = np.asarray(pose_stack.block_coord_offset)
        conns = np.asarray(pose_stack.inter_residue_connections)
        types = np.asarray(pose_stack.block_type_ind)
        atom, conn, n_bonds = np.moveaxis(_torsion_atoms(pbt, names)[types[pose, block]], -1, 0)
        p, b = (np.broadcast_to(x[:, None, None], atom.shape) for x in (pose, block))
        # Atoms of a neighbour are found through the connection to it.
        other, other_conn = np.moveaxis(conns[p, b, np.maximum(conn, 0)], -1, 0)
        other = np.where(conn >= 0, other, -1)
        down = _downstream_atoms(pbt)[types[p, other], other_conn, np.maximum(n_bonds, 0)]
        there = np.where(other >= 0, offsets[p, other] + down, -1)
        at = np.where(atom >= 0, offsets[p, b] + atom, there)
        xyz = coords[p, np.maximum(at, 0)].astype(np.float64)
        xyz[(at < 0).any(axis=-1)] = np.nan
        flat = xyz.reshape(-1, 4, 3)
        return coord_dihedrals(*(flat[:, k] for k in range(4))).reshape(len(pose), len(names))

    def _base_rotamers(self, table, mirrored, phi_psi, with_sdevs) -> tuple:
        """The library rotamers of every entry of a list: a library, whether it
        is read at the mirror image, and a (phi, psi) pair.

        Returns by rotamer its entry, in their order, and its means and, if
        asked for, standard deviations of the libraries' chi.
        """
        lib = self._libraries
        # A missing phi or psi stays NaN and takes the library's default.
        sign = np.where(mirrored, -1.0, 1.0)[:, None]
        at, bins = lib.lookup(sign * phi_psi)
        n_rotamers = lib.n_rotamers[table]
        is_rotamer = np.arange(lib.ranked.shape[-1]) < n_rotamers[:, None]
        rows = lib.first[table][:, None] + lib.ranked[table, bins[:, 0], bins[:, 1]]
        probs = np.zeros(rows.shape, dtype=np.float32)
        entry = np.nonzero(is_rotamer)[0]
        probs[is_rotamer] = bspline3_interpolate_2d(lib.prob, entry, rows[is_rotamer], at)[:, 0]
        before = np.zeros(rows.shape, dtype=np.float32)
        before[:, 1:] = np.cumsum(probs, axis=1, dtype=np.float32)[:, :-1]
        # Those before the first that is past the limit, as many as are within it.
        n_kept = np.sum(is_rotamer & (before <= PROB_CUMSUM_LIMIT), axis=1)
        kept = np.arange(rows.shape[1]) < n_kept[:, None]
        entry, rows = np.nonzero(kept)[0], rows[kept]
        means = sign[entry] * bspline3_interpolate_2d(lib.mean, entry, rows, at)
        sdevs = bspline3_interpolate_2d(lib.sdev, entry, rows, at) if with_sdevs else None
        return entry, means, sdevs

    def _expanded(self, info, block, all_means, all_sdevs, chi_expansion) -> tuple:
        """Chi values ``[n_rotamers, n_chi]`` of one block type from its library
        rotamers, which belong to ``block``, and the block of each row."""
        n_chi = info.chi_defining_atom.shape[0]
        n_lib_chi = 0
        if info.library is not None:
            n_lib_chi = int(self._libraries.n_chi[self._libraries.index[info.library]])

        # Per-chi choices for the expansion product; the last chi varies fastest.
        choices = []
        for i in range(n_chi):
            if i < n_lib_chi:
                means = all_means[:, i]
                if chi_expansion[i] if i < len(chi_expansion) else 0:
                    sdevs = all_sdevs[:, i]
                    choices.append(np.stack([means - sdevs, means, means + sdevs], axis=1))
                else:
                    choices.append(means[:, None])
            elif info.samples[i] is not None and info.samples[i].size:
                choices.append(np.broadcast_to(info.samples[i], (len(block), info.samples[i].size)))
            else:
                choices.append(np.zeros((len(block), 1)))
        if not choices:
            return np.zeros((len(block), 0)), block
        grids = np.meshgrid(*[np.arange(c.shape[1]) for c in choices], indexing="ij")
        chi = np.stack(
            [c[:, g.reshape(-1)] for c, g in zip(choices, grids)], axis=-1
        )  # [n_base, n_expansions, n_chi]
        return chi.reshape(-1, n_chi), np.repeat(block, chi.shape[1])

    def create_samples_for_poses(self, pose_stack, task, built_rotamer_counts=None):
        bts = pose_stack.packed_block_types.active_block_types
        types = task.cons_bt_block_type
        builds = np.zeros(len(bts), dtype=bool)
        for t in np.unique(types):
            builds[t] = self.defines_rotamers_for_rt(bts[t])
        buildable = np.nonzero(_allowed_for_sampler(task, self) & builds[types])[0]
        n_rots = np.zeros(len(types), dtype=np.int32)

        # Considered block types of one block type and expansion are sampled together.
        pose, block = task.cons_bt_pose[buildable], task.cons_bt_block[buildable]
        n_blocks = task.per_block_orig_block_type.shape[1]
        blocks, block_of = np.unique(pose * n_blocks + block, return_inverse=True)
        phi_psi = self._backbone_dihedrals(
            pose_stack, np.asarray(pose_stack.coords), blocks // n_blocks, blocks % n_blocks,
            ("phi", "psi"),
        )  # fmt: skip
        expansion = task.per_block_chi_expansion[
            pose, block, task.cons_bt_which_block_type[buildable]
        ]
        infos = {int(t): self._block_type_chi(bts[t]) for t in np.unique(types[buildable])}
        table = np.full(len(bts), -1, dtype=np.int64)
        mirrored = np.zeros(len(bts), dtype=bool)
        for t, info in infos.items():
            table[t] = -1 if info.library is None else self._libraries.index[info.library]
            mirrored[t] = info.mirrored
        table, mirrored = table[types[buildable]], mirrored[types[buildable]]
        has = np.nonzero(table >= 0)[0]
        entry, all_means, all_sdevs = np.zeros(0, dtype=np.int64), None, None
        if len(has):
            entry, all_means, all_sdevs = self._base_rotamers(
                table[has], mirrored[has], phi_psi[block_of[has]], bool(expansion.any())
            )
            entry = has[entry]
        kind = np.concatenate([types[buildable][:, None], expansion], axis=1)
        kinds, kind_of = np.unique(kind, axis=0, return_inverse=True)
        kind_of = kind_of.reshape(-1)
        chis, atoms, gbts = [], [], []
        for k, (t, *chi_expansion) in enumerate(kinds):
            info = infos[int(t)]
            rows, means, sdevs = np.nonzero(kind_of[entry] == k)[0], None, None
            if info.library is None:
                of = np.nonzero(kind_of == k)[0]
            else:
                of, means = entry[rows], all_means[rows]
                sdevs = all_sdevs[rows] if all_sdevs is not None else None
            chi, of = self._expanded(info, of, means, sdevs, chi_expansion)
            chis.append(chi)
            atoms.append(np.broadcast_to(info.chi_defining_atom, chi.shape))
            gbts.append(buildable[of])

        max_n_chi = max([c.shape[1] for c in chis], default=1)

        def _pad(arrays, fill, dtype):
            out = [
                np.concatenate([a, np.full((a.shape[0], max_n_chi - a.shape[1]), fill)], axis=1)
                for a in arrays
            ]
            return (
                np.concatenate(out).astype(dtype) if out else np.zeros((0, max_n_chi), dtype=dtype)
            )

        gbt = np.concatenate(gbts) if gbts else np.zeros(0, dtype=np.int64)
        order = np.argsort(gbt, kind="stable")
        gbt = gbt[order]
        np.add.at(n_rots, gbt, 1)
        return (
            n_rots,
            gbt,
            dict(
                chi_defining_atom_for_rotamer=_pad(atoms, -1, np.int64)[order],
                chi_for_rotamers=_pad(chis, 0.0, np.float64)[order],
            ),
        )


def _torsion_atoms(pbt, names) -> np.ndarray:
    """``[n_types, len(names), 4, 3]``: the atoms of torsions, each as an atom, a
    connection and the bonds past it, -1 where there is none."""
    cached = pbt.__dict__.get("_pack_torsion_atoms", {})
    if names not in cached:
        table = np.full((pbt.n_types, len(names), 4, 3), -1, dtype=np.int64)
        for t, rt in enumerate(pbt.active_block_types):
            for d, name in enumerate(names):
                for k, uaid in enumerate(rt.torsion_to_uaids.get(name) or ()):
                    table[t, d, k] = uaid
        cached = {**cached, names: table}
        object.__setattr__(pbt, "_pack_torsion_atoms", cached)
    return cached[names]


def _downstream_atoms(pbt) -> np.ndarray:
    """``atom_downstream_of_conn`` of every block type, ``[n_types, conn, bonds]``."""
    cached = pbt.__dict__.get("_pack_downstream_atoms")
    if cached is None:
        tables = [np.asarray(rt.atom_downstream_of_conn) for rt in pbt.active_block_types]
        shape = [max([x.shape[i] for x in tables if x.size] + [1]) for i in range(2)]
        cached = np.full((len(tables), *shape), -1, dtype=np.int64)
        for t, x in enumerate(tables):
            if x.size:
                cached[t, : x.shape[0], : x.shape[1]] = x
        object.__setattr__(pbt, "_pack_downstream_atoms", cached)
    return cached


def create_dunbrack_sampler_from_database(param_db: Any) -> DunbrackChiSampler:
    """A Dunbrack sampler reading the libraries of a parameter database."""
    return DunbrackChiSampler(param_db.scoring.dunbrack)


__all__ = ["DunbrackChiSampler", "create_dunbrack_sampler_from_database"]
