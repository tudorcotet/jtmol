"""Conformers that differ only in hydrogen placement.

Ported from ``tmol.pack.rotamer._opth_sampler``. Heavy atoms keep their input
positions, with two exceptions that exchange atoms an electron density map
cannot tell apart:

* a residue with proton chi (SER, THR, TYR, CYS) gets one conformer per
  combination of its proton chi samples;
* ASN, GLN and HIS get the input conformation and the one with the terminal
  amide or ring turned by 180 degrees;
* HIS and HIS_D additionally get both conformers of the other tautomer.

A conformer takes every degree of freedom of the input residue. Where a flip
or a tautomer change applies, the atoms below the flipped chi are rebuilt
from ideal geometry.
"""

from __future__ import annotations

import itertools
from typing import Any, Tuple

import attr
import numpy as np

from jtmol.database.chemical import l_base_name
from jtmol.pack.rotamer.kinforest import atoms_below, coord_dihedrals, rotamer_kinforest
from jtmol.pack.rotamer.samplers import (
    ConformerSampler,
    _allowed_for_sampler,
    chi_moving_roots,
    is_proton_chi,
)

_FLIP_CHI = {"ASN": "chi2", "GLN": "chi3", "HIS": "chi2"}
_HIS_TAUTOMERS = frozenset(("HIS", "HIS_D"))


@attr.s(auto_attribs=True, frozen=True, slots=True)
class _BlockTypeInfo:
    proton_chi: tuple  # per proton chi: (chi-defining atom, samples in radians)
    flip_chi: Any  # name of the flipped chi, or None
    flip_atoms: Any  # its four atoms, or None
    is_his: bool  # exchanges with the other tautomer


class OptHSampler(ConformerSampler):
    """Sample proton chi, and with ``flip_NHQ`` amide and ring flips.

    It must not share a block with a Dunbrack sampler, whose rotamers already
    enumerate the proton chi.
    """

    def __init__(self, flip_NHQ: bool = True):
        self.flip_NHQ = flip_NHQ
        self._cache: dict = {}

    def _info(self, rt: Any) -> _BlockTypeInfo:
        cached = self._cache.get(rt.name)
        if cached is not None:
            return cached
        # A D residue flips on the axis of the L form it mirrors.
        base = l_base_name(rt)
        flip_chi = _FLIP_CHI.get(base.split("_")[0])
        uaids = rt.torsion_to_uaids.get(flip_chi)
        flip_atoms = None
        if uaids is not None and all(u[0] >= 0 for u in uaids):
            four = [int(u[0]) for u in uaids]
            kf = rotamer_kinforest(rt)
            moved = atoms_below(rt, four[2])
            # A flip cannot move an atom bonded to another block.
            if not any(moved[kf.kinforest_idx[rt.atom_to_idx[c.atom]]] for c in rt.connections):
                flip_atoms = four
        proton_chi = []
        for cs in sorted(rt.chi_samples, key=lambda cs: int(cs.chi_dihedral[3:])):
            if not is_proton_chi(rt, cs):
                continue
            # Each sample, then each expansion below and above it.
            expanded = []
            for sample in cs.samples:
                expanded.append(sample)
                for expansion in cs.expansions:
                    expanded += [sample - expansion, sample + expansion]
            proton_chi.append(
                (int(rt.torsion_to_uaids[cs.chi_dihedral][2][0]), np.radians(expanded))
            )
        # There is no chi sample budget (upstream caps at 100 expanded, 1000
        # plain samples). The amino acids enumerate at most 18; a residue
        # with many hydroxyls, such as a sugar, enumerates far more.
        info = _BlockTypeInfo(
            proton_chi=tuple(proton_chi),
            flip_chi=flip_chi if flip_atoms is not None else None,
            flip_atoms=flip_atoms,
            is_his=flip_atoms is not None and base in _HIS_TAUTOMERS,
        )
        self._cache[rt.name] = info
        return info

    def defines_rotamers_for_rt(self, rt: Any) -> bool:
        info = self._info(rt)
        return bool(info.proton_chi) or (self.flip_NHQ and info.flip_atoms is not None)

    def first_sc_atoms_for_rt(self, rt: Any) -> Tuple[str, ...]:
        """Roots of the chi this sampler turns: every proton chi and the flipped chi."""
        info = self._info(rt)
        chis = [cs.chi_dihedral for cs in rt.chi_samples if is_proton_chi(rt, cs)]
        if self.flip_NHQ and info.flip_chi is not None:
            chis.append(info.flip_chi)
        roots: dict = {}
        for chi in chis:
            for at in chi_moving_roots(rt, chi):
                roots[at] = None
        return tuple(roots)

    def _check_no_dunbrack(self, task: Any) -> None:
        mine = task.per_block_conformer_sampler_allowed[
            :, :, task.conformer_sampler_index[id(self)]
        ]
        for i, sampler in enumerate(task.conformer_samplers):
            if type(sampler).__name__ != "DunbrackChiSampler":
                continue
            if (mine & task.per_block_conformer_sampler_allowed[:, :, i]).any():
                raise RuntimeError(
                    "OptHSampler and DunbrackChiSampler cannot both be assigned "
                    "to the same block. DunbrackChiSampler already samples proton "
                    "chi angles as part of each library rotamer."
                )

    def create_samples_for_poses(self, pose_stack, task, built_rotamer_counts=None):
        self._check_no_dunbrack(task)
        bts = pose_stack.packed_block_types.active_block_types
        coords = np.asarray(pose_stack.coords, dtype=np.float64)
        offsets = np.asarray(pose_stack.block_coord_offset, dtype=np.int64)
        orig = task.per_block_orig_block_type

        n_rots = np.zeros(task.cons_bt_pose.shape[0], dtype=np.int32)
        # Per conformer: considered block type, chi atoms, chi values, and the
        # atom below which ideal geometry is used (-1: none).
        rows = []
        for gbt in np.nonzero(_allowed_for_sampler(task, self))[0]:
            pose, block = int(task.cons_bt_pose[gbt]), int(task.cons_bt_block[gbt])
            t, t_orig = int(task.cons_bt_block_type[gbt]), int(orig[pose, block])
            info, orig_info = self._info(bts[t]), self._info(bts[t_orig])
            before = len(rows)
            if orig_info.proton_chi:
                if t == t_orig:
                    atoms = [atom for atom, _ in info.proton_chi]
                    # The first chi varies fastest.
                    for values in itertools.product(
                        *[samples for _, samples in reversed(info.proton_chi)]
                    ):
                        rows.append((gbt, atoms, list(reversed(values)), -1))
            elif self.flip_NHQ and orig_info.flip_atoms is not None:
                tautomer = t != t_orig and orig_info.is_his and info.is_his
                if t == t_orig or tautomer:
                    four = offsets[pose, block] + np.asarray(orig_info.flip_atoms)
                    chi = float(coord_dihedrals(*coords[pose, four]))
                    atom = info.flip_atoms[2]
                    # The other tautomer's ring is rebuilt at the input chi.
                    rows.append((gbt, [atom], [chi], atom) if tautomer else (gbt, [], [], -1))
                    rows.append((gbt, [atom], [chi + np.pi], atom))
            n_rots[gbt] = len(rows) - before

        width = max([len(r[1]) for r in rows], default=0) or 1
        chi_atoms = np.full((len(rows), width), -1, dtype=np.int64)
        chi = np.zeros((len(rows), width))
        for i, (_, atoms, values, _) in enumerate(rows):
            chi_atoms[i, : len(atoms)] = atoms
            chi[i, : len(values)] = values
        return (
            n_rots,
            np.array([r[0] for r in rows], dtype=np.int64),
            dict(
                chi_defining_atom_for_rotamer=chi_atoms,
                chi_for_rotamers=chi,
                copy_all_input_dofs=True,
                ideal_below_atom_for_rotamer=np.array([r[3] for r in rows], dtype=np.int64),
            ),
        )


__all__ = ["OptHSampler"]
