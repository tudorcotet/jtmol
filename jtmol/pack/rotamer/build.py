"""Build the rotamer set for a packing task.

Ported from ``tmol.pack.rotamer._build_rotamers``. Every sampler of the task
reports its conformers per considered block type; they are merged so that all
rotamers of a block are contiguous (ordered by considered block type, then by
sampler, then by the sampler's own order), and their coordinates are built by
folding residue-local kinematic trees:

* degrees of freedom start at the block type's ideal geometry;
* the atoms the sampler does not rebuild take the input residue's degrees of
  freedom, matched across block types by backbone fingerprint;
* a sampler that only moves hydrogens or flips a terminal group instead
  takes every degree of freedom of the input residue;
* each sampled chi is written to the ``phi_c`` of its third atom, then
  corrected by a trial fold so the dihedral comes out at the requested value;
* conformers that are the input residue copy its coordinates exactly.
"""

from __future__ import annotations

from functools import cached_property, lru_cache, partial
from typing import Any, Optional

import attr
import jax
import jax.numpy as jnp
import numpy as np

from jtmol.numeric import dihedrals
from jtmol.pack.padding import padded_size
from jtmol.pack.rotamer.fingerprint import dof_copy_atoms
from jtmol.pack.rotamer.kinforest import atoms_below, coord_dihedrals, rotamer_kinforest
from jtmol.types import as_jnp


@attr.s(auto_attribs=True, frozen=True, eq=False)
class _Built:
    """Coordinates that a compiled function made, and what rotamers share."""

    xyz: jax.Array  # float32[>= n_rots, width, 3], zero past the atoms of a rotamer
    n_atoms: np.ndarray  # int64[n_rots]
    # Rotamers with one ``conformer`` (int64[n_rots], numbered in the order of
    # the blocks) differ only in their sampled ``chi`` (float64[n_rots, n_chi])
    # on the atoms ``chi_atom`` (int64[n_rots, n_chi], -1 for none).
    conformer: np.ndarray
    chi: np.ndarray
    chi_atom: np.ndarray

    @cached_property
    def flat(self) -> np.ndarray:
        real = np.arange(self.xyz.shape[1]) < self.n_atoms[:, None]
        return np.asarray(self.xyz)[: len(real)][real]


@attr.s(auto_attribs=True, frozen=True, eq=False)
class RotamerSet:
    """Coordinates and pose/block indexing of the rotamers of a task.

    Rotamers are numbered globally; those of one block are contiguous, and a
    rotamer's atoms are ``coords[coord_offset_for_rot[r]:][:n_atoms]`` in its
    block type's atom order.
    """

    n_rots_for_pose: np.ndarray  # int64[n_poses]
    rot_offset_for_pose: np.ndarray  # int64[n_poses]
    n_rots_for_block: np.ndarray  # int64[n_poses, max_n_blocks]
    rot_offset_for_block: np.ndarray  # int64[n_poses, max_n_blocks]
    pose_for_rot: np.ndarray  # int64[n_rots]
    block_type_ind_for_rot: np.ndarray  # int64[n_rots]
    block_ind_for_rot: np.ndarray  # int64[n_rots]
    coord_offset_for_rot: np.ndarray  # int64[n_rots]
    _coords: Any  # float32[n_rot_atoms, 3], or the :class:`_Built` that has them

    @property
    def n_rotamers_total(self) -> int:
        return int(self.block_ind_for_rot.shape[0])

    @property
    def built(self) -> Optional[_Built]:
        """None for coordinates from elsewhere: nothing is known of what rotamers share."""
        return self._coords if isinstance(self._coords, _Built) else None

    @property
    def coords(self) -> np.ndarray:
        return self._coords if self.built is None else self.built.flat

    @cached_property
    def n_atoms_for_rot(self) -> np.ndarray:  # int64[n_rots]
        if self.built is not None:
            return self.built.n_atoms
        return np.diff(self.coord_offset_for_rot, append=len(self.coords))

    @cached_property
    def padded(self) -> Any:
        """The coordinates with a row of ``width`` atoms per rotamer, zero past
        its atoms, and the numbers of atoms, both with rows of no rotamer at the end."""

        @lru_cache(1)
        def of_width(width: int) -> tuple:
            n, n_atoms = self.n_rotamers_total, self.n_atoms_for_rot
            if self.built is not None:
                xyz = self.built.xyz
            else:
                xyz = np.zeros((padded_size("rotamers", n, 64), width, 3), dtype=np.float32)
                xyz[np.arange(width) < _filled_up(n_atoms, len(xyz))[:, None]] = self.coords
                xyz = as_jnp(xyz)
            return xyz, jax.device_put(_filled_up(n_atoms.astype(np.int32), len(xyz)))

        return of_width


def _exclusive_cumsum(x: np.ndarray) -> np.ndarray:
    return np.cumsum(x) - x


def _turns_its_fourth_atom(kf, third: int, fourth: int) -> bool:
    """Whether writing ``phi_c`` on a chi's third atom moves its fourth.

    A chi that closes a ring measures an atom upstream of the one carrying its
    degree of freedom, so nothing written there can set the dihedral.
    """
    target, node = kf.kinforest_idx[third], kf.kinforest_idx[fourth]
    while node > 0:
        node = kf.parent[node]
        if node == target:
            return True
    return False


@attr.s(auto_attribs=True, frozen=True, slots=True)
class _Trees:
    """The kinematic trees of some block types, a row each.

    ``arrays`` are those of the compiled functions, by atom in tree order
    (KFO) where not said otherwise:

    * ``parent``, ``frame_x``, ``frame_y``, ``frame_z``: in KFO; the root is
      its own parent;
    * ``above[k]``: the atom ``2**k`` bonds up the tree, the width for none;
    * ``id``: block-type atom; ``place``, by block-type atom: in KFO;
    * ``real``, by block-type atom;
    * ``ideal``: bond degrees of freedom of the ideal geometry, and ``root``
      the frame there;
    * ``chi4[atom]``, by block-type atom: the four atoms of the chi whose third
      atom is ``atom`` when a trial fold can measure it, else -1. For a
      ring-closing chi ``correction[atom]`` is the difference between the chi
      and ``phi_c`` in the ideal geometry, which is all that can be known about it.
    """

    row: np.ndarray  # int[n_types], -1 for a type that is not here
    arrays: dict
    place: np.ndarray  # as in ``arrays``


def _trees(pbt: Any, types: np.ndarray) -> _Trees:
    """The trees of the block types ``types`` (sorted), cached on ``pbt`` by
    precision."""
    cache = pbt.__dict__.get("_pack_trees")
    if cache is None:
        cache = {}
        object.__setattr__(pbt, "_pack_trees", cache)
    key = types.tobytes(), jax.config.jax_enable_x64
    if key in cache:
        return cache[key]
    bts = pbt.active_block_types
    n_rows = padded_size("trees", len(types), 8)
    width = min(-(-max(bts[t].n_atoms for t in types) // 8) * 8, pbt.max_n_atoms)
    shape = (n_rows, width)
    ints = {
        name: np.zeros(shape, dtype=np.int32)
        for name in ("parent", "frame_x", "frame_y", "frame_z", "id", "place")
    }
    real = np.zeros(shape, dtype=bool)
    ideal, root = np.zeros((*shape, 4)), np.zeros((n_rows, 4, 3))
    chi4 = np.full((*shape, 4), -1, dtype=np.int32)
    correction = np.zeros(shape)
    depth = 0
    for row, t in enumerate(types):
        rt = bts[t]
        kf, n = rotamer_kinforest(rt), rt.n_atoms
        for name in ("frame_x", "frame_y", "frame_z", "id"):
            ints[name][row, :n] = getattr(kf, name)
        ints["parent"][row, :n] = np.maximum(kf.parent, 0)
        ints["place"][row, :n] = kf.kinforest_idx
        real[row, :n] = True
        ideal[row, :n], root[row] = kf.dofs_ideal, kf.root_ht_ideal[:, :3]
        depth = max(depth, int(kf.depth.max()))
        xyz = np.asarray(rt.ideal_coords, dtype=np.float64)[rt.at_to_icoor_ind]
        for name, uaids in rt.torsion_to_uaids.items():
            four = [int(u[0]) for u in uaids]
            if not name.startswith("chi") or min(four) < 0:
                continue
            if _turns_its_fourth_atom(kf, four[2], four[3]):
                chi4[row, four[2]] = four
            else:
                correction[row, four[2]] = (
                    coord_dihedrals(*xyz[four]) - kf.dofs_ideal[kf.kinforest_idx[four[2]], 3]
                )
    above = np.full((max(depth.bit_length(), 4), n_rows, width), width, dtype=np.int32)
    above[0] = np.where(np.arange(width) > 0, ints["parent"], width)
    for k in range(1, len(above)):
        ended = np.concatenate([above[k - 1], np.full((n_rows, 1), width, np.int32)], axis=1)
        above[k] = np.take_along_axis(ended, above[k - 1], axis=1)
    arrays = dict(
        ints, above=above, real=real, ideal=ideal, root=root, chi4=chi4, correction=correction
    )
    row_of = np.full(pbt.n_types, -1, dtype=np.int64)
    row_of[types] = np.arange(len(types))
    arrays = {name: as_jnp(x) for name, x in arrays.items()}
    cache[key] = _Trees(row_of, arrays, ints["place"])
    return cache[key]


# --------------------------------------------------------------------------- #
# Kinematics of rows of trees (the compiled side of ``kinforest``).            #
# --------------------------------------------------------------------------- #


def _frames(coords, tree):
    """Frames ``[n, width, 4, 3]`` of trees from coordinates in KFO: x along
    atom less ``frame_y``, z along x cross what leads to ``frame_z``."""

    def at(name):
        return jnp.take_along_axis(coords, tree[name][..., None], axis=1)

    def unit(v):
        return v / jnp.linalg.norm(v, axis=-1, keepdims=True)

    a, b, c = at("frame_x"), at("frame_y"), at("frame_z")
    x = unit(a - b)
    z = unit(jnp.cross(x, c - a))
    y = unit(jnp.cross(z, x))
    return jnp.stack([x, y, z, coords], axis=-2)


def _measure(coords, tree):
    """Bond degrees of freedom and root frames of trees from coordinates in
    KFO. NaN where an atom they depend on is not resolved."""
    hts = _frames(coords, tree)
    up = jnp.take_along_axis(hts, tree["parent"][..., None, None], axis=1)
    rows = jnp.einsum("...ij,...kj->...ik", hts[..., :3, :], up[..., :3, :])
    shift = jnp.einsum("...j,...kj->...k", hts[..., 3, :] - up[..., 3, :], up[..., :3, :])
    singular = jnp.abs(rows[..., 0, 0] - 1.0) < 1e-6
    sine = jnp.sqrt(rows[..., 1, 0] ** 2 + rows[..., 2, 0] ** 2)
    phi_p = jnp.where(singular, 0.0, jnp.arctan2(rows[..., 0, 2], rows[..., 0, 1]))
    theta = jnp.where(singular, 0.0, jnp.arctan2(sine, rows[..., 0, 0]))
    phi_c = jnp.where(
        singular,
        jnp.arctan2(rows[..., 1, 2], rows[..., 1, 1]),
        jnp.arctan2(-rows[..., 2, 0], -rows[..., 1, 0]),
    )
    d = jnp.linalg.norm(shift, axis=-1)
    return jnp.stack([phi_p, theta, d, phi_c], axis=-1), hts[:, 0]


def _fold(dofs, root, above):
    """Coordinates ``[n, width, 3]`` in KFO of trees from their bond degrees of
    freedom and root frames. ``above`` is that of :class:`_Trees`, by tree."""
    phi_p, theta, d, phi_c = (dofs[..., i] for i in range(4))
    cpp, spp, cpc, spc = jnp.cos(phi_p), jnp.sin(phi_p), jnp.cos(phi_c), jnp.sin(phi_c)
    cth, sth = jnp.cos(theta), jnp.sin(theta)
    # Row-vector transforms: three rows of the rotation and the translation.
    parts = [
        [cth, cpp * sth, spp * sth],
        [-cpc * sth, cpc * cpp * cth - spc * spp, cpp * spc + cpc * cth * spp],
        [spc * sth, -cpp * cth * spc - cpc * spp, cpc * cpp - cth * spc * spp],
        [d * cth, d * cpp * sth, d * spp * sth],
    ]
    frames = jnp.stack([jnp.stack(row, axis=-1) for row in parts], axis=-2)
    frames = frames.at[:, 0].set(root)
    n, width = dofs.shape[:2]
    tree = jnp.arange(n)[:, None]
    # An atom's transform is the product of those up the tree: every round
    # doubles how far up it reaches.
    for up in above:
        there = frames[tree, jnp.minimum(up, width - 1)]
        turned = jnp.einsum("...ij,...jk->...ik", frames, there[..., :3, :])
        turned = turned.at[..., 3, :].add(there[..., 3, :])
        frames = jnp.where((up < width)[..., None, None], turned, frames)
    return frames[..., 3, :]


@partial(jax.jit, static_argnums=0)
def _rotamer_coords(width, trees, inputs, copies, rots, first):
    """Coordinates ``float32[n, width, 3]`` of rotamers, by block-type atom.

    Args:
        trees: ``arrays`` of :class:`_Trees`.
        inputs: ``coords`` of the input residues, by block-type atom, and their ``tree``.
        copies: by kind of copying and atom in KFO, the atom of the input
            residue whose degrees of freedom it takes, -1 for none.
        rots: of each rotamer its ``tree``, ``input`` residue, kind of
            ``copy``, whether it is the input residue (``same``), its
            ``conformer``, and by chi the ``chi`` and its ``chi_atom`` (-1 for none).
        first: a rotamer of each conformer.
    """
    tree = {name: x[inputs["tree"]] for name, x in trees.items() if name not in ("above",)}
    kfo = jnp.take_along_axis(inputs["coords"], tree["id"][..., None], axis=1)
    measured, hts = _measure(kfo, tree)

    kind, source = copies[rots["copy"]], rots["input"]
    n, m = rots["chi"].shape
    row = jnp.arange(n)[:, None]
    dofs = trees["ideal"][rots["tree"]]
    # Atoms of the input residue that are not resolved keep the ideal geometry.
    taken = measured[source[:, None], jnp.maximum(kind, 0)]
    take = (kind >= 0)[..., None] & jnp.isfinite(taken)
    dofs = jnp.where(take.at[:, 0].set(False), taken, dofs)
    root = trees["root"][rots["tree"]]
    take = (kind[:, 0] >= 0) & jnp.isfinite(hts).all(axis=(-1, -2))[source]
    root = jnp.where(take[:, None, None], hts[source], root)

    # Sampled chi go on the phi_c of the atom that defines them.
    atom = jnp.maximum(rots["chi_atom"], 0)
    place = trees["place"][rots["tree"][:, None], atom]
    slot = jnp.where(rots["chi_atom"] >= 0, place, dofs.shape[1])
    written = rots["chi"] - trees["correction"][rots["tree"][:, None], atom]
    dofs = dofs.at[row, slot, 3].set(written, mode="drop")

    # phi_c differs from the chi dihedral by an offset that depends on the
    # rotamer's own geometry, so it is measured from a trial fold. A dihedral
    # does not change when its upstream frame turns, so one pass fixes them
    # all, and the rotamers that differ in sampled chi only share the offset:
    # one of them is folded.
    above = jnp.swapaxes(trees["above"], 0, 1)

    def ups(of):
        return jnp.swapaxes(above[rots["tree"][of]], 0, 1)

    trial = _fold(dofs[first], root[first], ups(first))
    group = rots["conformer"]
    four = trees["chi4"][rots["tree"][:, None], atom]
    valid = (rots["chi_atom"] >= 0) & (four >= 0).all(axis=-1)
    places = trees["place"][rots["tree"][:, None, None], jnp.maximum(four, 0)]
    xyz = trial[group[:, None, None], places]
    found = dihedrals.coord_dihedrals(*(xyz[:, :, k] for k in range(4)))
    # What the folded one's phi_c is, at the same place of its tree.
    folded = dofs[first[group][:, None], jnp.minimum(slot, dofs.shape[1] - 1), 3]
    turned = written + found - folded
    delta = (rots["chi"] - turned + jnp.pi) % (2 * jnp.pi) - jnp.pi
    dofs = dofs.at[row, jnp.where(valid, slot, dofs.shape[1]), 3].add(delta, mode="drop")

    xyz = _fold(dofs, root, jnp.swapaxes(above[rots["tree"]], 0, 1))
    xyz = xyz[row, trees["place"][rots["tree"]]].astype(jnp.float32)
    same = inputs["coords"][source].astype(jnp.float32)
    xyz = jnp.where(rots["same"][:, None, None], same, xyz)
    xyz = jnp.where(trees["real"][rots["tree"]][..., None], xyz, 0.0)
    return jnp.pad(xyz, ((0, 0), (0, width - xyz.shape[1]), (0, 0)))


# --------------------------------------------------------------------------- #
# Which degrees of freedom a rotamer takes from its input residue.             #
# --------------------------------------------------------------------------- #


class _Copies:
    """Kinds of copying, a row each: by atom of the rotamer, in KFO, the atom
    of the input residue it takes its degrees of freedom from, -1 for none."""

    def __init__(self, pbt, samplers, types):
        self.bts, self.samplers, self.chem_db = pbt.active_block_types, samplers, pbt.chem_db
        cache = pbt.__dict__.get("_pack_copies")
        if cache is None:
            cache = {}
            object.__setattr__(pbt, "_pack_copies", cache)
        self.cache, self.rows, self.row_of = cache, [], {}
        # What :func:`dof_copy_atoms` reads of a sampler, by block type.
        self.roots = {
            int(t): tuple(
                tuple(sorted(set(s.first_sc_atoms_for_rt(self.bts[t]))))
                if s.defines_rotamers_for_rt(self.bts[t])
                else None
                for s in samplers
            )
            for t in types
        }

    def _row(self, key, build):
        if key not in self.row_of:
            if key not in self.cache:
                self.cache[key] = build()
            self.row_of[key] = len(self.rows)
            self.rows.append(self.cache[key])
        return self.row_of[key]

    def retained(self, src: int, tgt: int, sampler: int) -> int:
        """What sampler number ``sampler`` does not rebuild, matched by fingerprint."""
        key = ("retained", src, tgt, self.roots[src], self.roots[tgt][sampler])
        return self._row(key, lambda: self._retained(src, tgt, sampler))

    def _retained(self, src, tgt, sampler):
        src_atoms, tgt_atoms = dof_copy_atoms(
            self.bts[src], self.bts[tgt], self.samplers[sampler], self.samplers, self.chem_db
        )
        row = np.full(self.bts[tgt].n_atoms, -1, dtype=np.int32)
        if len(src_atoms):
            src_kfo = rotamer_kinforest(self.bts[src]).kinforest_idx[src_atoms]
            tgt_kfo = rotamer_kinforest(self.bts[tgt]).kinforest_idx[tgt_atoms]
            alike = (src_kfo == 0) == (tgt_kfo == 0)
            row[tgt_kfo[alike]] = src_kfo[alike]
        return row

    def everything(self, src: int, tgt: int, below: int) -> int:
        """Every degree of freedom, atoms matched by position in the tree, which
        also pairs the atoms that two tautomers share. The atoms below
        block-type atom ``below`` (-1: none) keep the ideal geometry."""
        return self._row(("all", src, tgt, below), lambda: self._everything(src, tgt, below))

    def _everything(self, src, tgt, below):
        n, n_src = self.bts[tgt].n_atoms, self.bts[src].n_atoms
        row = np.where(np.arange(n) < n_src, np.arange(n), -1).astype(np.int32)
        if below >= 0:
            row[1:][atoms_below(self.bts[tgt], below)[1:]] = -1
        return row

    def table(self, width) -> np.ndarray:
        table = np.full((padded_size("copies", len(self.rows), 8), width), -1, dtype=np.int32)
        for k, row in enumerate(self.rows):
            table[k, : len(row)] = row
        return table


def _filled_up(x, n, fill=0):
    out = np.full((n, *x.shape[1:]), fill, dtype=x.dtype)
    out[: len(x)] = x
    return out


def _distinct(columns) -> tuple:
    """``(first, inverse)`` of the distinct rows of integer columns, which are
    not negative."""
    code = np.zeros(len(columns[0]), dtype=np.int64)
    for x in columns:
        code = code * (int(x.max(initial=0)) + 1) + x
    _, first, inverse = np.unique(code, return_index=True, return_inverse=True)
    return first, inverse.reshape(-1)


def build_rotamers(pose_stack: Any, task: Any) -> RotamerSet:
    """Coordinates and indexing for every conformer the task's samplers build.

    Args:
        pose_stack: input poses; they supply the backbone and current conformers.
        task: a :class:`~jtmol.pack.packer_task.SetPackerTask`.
    """
    samplers = tuple(task.conformer_samplers)
    pbt = pose_stack.packed_block_types
    n_poses, max_n_blocks = task.per_block_orig_block_type.shape

    # Samplers that fill gaps run last and see what the others built.
    samples = [None] * len(samplers)
    for i, sampler in enumerate(samplers):
        if not sampler.samples_after_other_samplers:
            samples[i] = sampler.create_samples_for_poses(pose_stack, task)
    built = sum((s[0] for s in samples if s is not None), np.zeros(1, dtype=np.int64))
    for i, sampler in enumerate(samplers):
        if sampler.samples_after_other_samplers:
            samples[i] = sampler.create_samples_for_poses(
                pose_stack, task, built_rotamer_counts=built
            )

    # Merge: considered block type, then sampler, then the sampler's row.
    sampler_for_row = np.concatenate(
        [np.full(len(s[1]), i, dtype=np.int64) for i, s in enumerate(samples)]
    )
    gbt_for_row = np.concatenate([np.asarray(s[1], dtype=np.int64) for s in samples])
    order = np.argsort(gbt_for_row * len(samplers) + sampler_for_row, kind="stable")
    gbt_for_rot = gbt_for_row[order]
    new_ind = np.empty_like(order)
    new_ind[order] = np.arange(len(order))
    row_starts = _exclusive_cumsum(np.array([len(s[1]) for s in samples]))
    rots_for_sampler = [new_ind[start : start + len(s[1])] for start, s in zip(row_starts, samples)]

    type_for_rot = task.cons_bt_block_type[gbt_for_rot].astype(np.int64)
    pose_for_rot = task.cons_bt_pose[gbt_for_rot].astype(np.int64)
    block_for_rot = task.cons_bt_block[gbt_for_rot].astype(np.int64)
    n_rots = len(order)

    # The input residues, one tree per real block.
    orig_types = task.per_block_orig_block_type
    real_pose, real_block = np.nonzero(orig_types >= 0)
    real_types = orig_types[real_pose, real_block].astype(np.int64)
    orig_elem = np.full((n_poses, max_n_blocks), -1, dtype=np.int64)
    orig_elem[real_pose, real_block] = np.arange(len(real_pose))
    is_used = np.zeros(pbt.n_types, dtype=bool)
    is_used[type_for_rot] = is_used[real_types] = True
    used = np.nonzero(is_used)[0]
    trees = _trees(pbt, used)
    width = trees.place.shape[1]

    ideal_below = np.full(n_rots, -1, dtype=np.int64)
    same = np.zeros(n_rots, dtype=bool)
    copy = np.zeros(n_rots, dtype=np.int32)
    n_chi = max(
        [np.shape(s[2].get("chi_for_rotamers", np.zeros((0, 0))))[1] for s in samples], default=0
    )
    n_chi = padded_size("chi", n_chi, 6)
    chi_atom, chi = np.full((n_rots, n_chi), -1, dtype=np.int64), np.zeros((n_rots, n_chi))
    copies = _Copies(pbt, samplers, used)
    source = orig_elem[pose_for_rot, block_for_rot]
    for si in range(len(samplers)):
        data, rots = samples[si][2], rots_for_sampler[si]
        if len(rots) == 0:
            continue
        if data.get("copy_input_coordinates", False):
            same[rots] = True
            continue
        src, tgt = real_types[source[rots]], type_for_rot[rots]
        below = np.full(len(rots), -1, dtype=np.int64)
        if data.get("copy_all_input_dofs", False):
            below = np.asarray(data["ideal_below_atom_for_rotamer"], dtype=np.int64)
            ideal_below[rots] = below
            first, kind = _distinct([src, tgt, below + 1])
            rows = [copies.everything(int(src[k]), int(tgt[k]), int(below[k])) for k in first]
        else:
            first, kind = _distinct([src, tgt])
            rows = [copies.retained(int(src[k]), int(tgt[k]), si) for k in first]
        copy[rots] = np.array(rows, dtype=np.int32)[kind]
        atoms = np.asarray(data["chi_defining_atom_for_rotamer"], dtype=np.int64)
        values = np.asarray(data["chi_for_rotamers"], dtype=np.float64)
        chi_atom[rots, : atoms.shape[1]] = atoms
        chi[rots, : atoms.shape[1]] = np.where(atoms >= 0, values, 0.0)

    first, conformer = _distinct([gbt_for_rot, sampler_for_row[order], ideal_below + 1])
    n = padded_size("rotamers", n_rots, 64)
    n_inputs = padded_size("input residues", len(real_pose), 16)
    offset = np.asarray(pose_stack.block_coord_offset, dtype=np.int64)[real_pose, real_block]
    pose_coords = np.asarray(pose_stack.coords)
    at = np.minimum(offset[:, None] + np.arange(width), pose_coords.shape[1] - 1)
    n_atoms = np.asarray(pbt.n_atoms)
    xyz = pose_coords[real_pose[:, None], at].astype(np.float64)
    xyz[np.arange(width) >= n_atoms[real_types][:, None]] = 0.0
    inputs = {
        "coords": _filled_up(xyz, n_inputs),
        "tree": _filled_up(trees.row[real_types].astype(np.int32), n_inputs),
    }
    rots = {
        "tree": _filled_up(trees.row[type_for_rot].astype(np.int32), n),
        "input": _filled_up(np.maximum(source, 0).astype(np.int32), n),
        "copy": _filled_up(copy, n),
        "same": _filled_up(same, n),
        "conformer": _filled_up(conformer.astype(np.int32), n),
        "chi": _filled_up(chi, n),
        "chi_atom": _filled_up(chi_atom.astype(np.int32), n, -1),
    }
    first = _filled_up(first.astype(np.int32), padded_size("conformers", len(first), 32))
    coords = _rotamer_coords(
        pbt.max_n_atoms, trees.arrays, inputs, copies.table(width), rots, first
    )

    n_atoms_for_rot = n_atoms[type_for_rot].astype(np.int64)
    n_rots_for_pose = np.bincount(pose_for_rot, minlength=n_poses)
    n_rots_for_block = np.bincount(
        pose_for_rot * max_n_blocks + block_for_rot, minlength=n_poses * max_n_blocks
    )
    return RotamerSet(
        n_rots_for_pose=n_rots_for_pose,
        rot_offset_for_pose=_exclusive_cumsum(n_rots_for_pose),
        n_rots_for_block=n_rots_for_block.reshape(n_poses, max_n_blocks),
        rot_offset_for_block=_exclusive_cumsum(n_rots_for_block).reshape(n_poses, max_n_blocks),
        pose_for_rot=pose_for_rot,
        block_type_ind_for_rot=type_for_rot,
        block_ind_for_rot=block_for_rot,
        coord_offset_for_rot=_exclusive_cumsum(n_atoms_for_rot),
        coords=_Built(coords, n_atoms_for_rot, conformer, chi, chi_atom),
    )


__all__ = ["RotamerSet", "build_rotamers"]
