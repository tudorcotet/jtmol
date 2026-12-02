"""Move maps: which degrees of freedom a minimizer may change.

Port of ``tmol/kinematics/_move_map.py`` and of the minimizer-map kernel in
``tmol/kinematics/compiled/compiled.impl.hh``.

:class:`CartesianMoveMap` selects atoms for Cartesian minimization.
:class:`MoveMap` selects torsions, jumps and single atom degrees of freedom
for kinematic minimization, and :class:`MinimizerMap` resolves it against a
kinematic forest into one flag per degree of freedom.

A move map is set up before minimization and never traced, so its arrays are
numpy arrays that the setters change in place, as upstream's do.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import attrs
import numpy as np

from .datatypes import BondDOFTypes, KinematicModuleData

n_movable_bond_dof_types = 4  # phi_p, theta, d, phi_c
n_movable_jump_dof_types = 6  # RBx, RBy, RBz, RBdel_alpha, RBdel_beta, RBdel_gamma

Selection = Union[np.ndarray, int]


@attrs.define
class CartesianMoveMap:
    """Move map for Cartesian minimization.

    Args:
        coord_mask: ``bool[n_poses, max_n_atoms_per_pose]``, True for atoms
            that are free to move. ``None`` frees every atom.
    """

    coord_mask: Optional[np.ndarray] = None


class MoveMap:
    """Hierarchical internal-coordinate degrees of freedom for a pose stack.

    Each setting comes as a value array and a mask array of the same shape;
    the mask records that the value was set. The most specific setting that
    was set wins: a single named torsion, then a single mainchain or
    sidechain torsion, then all mainchain or sidechain torsions of a block,
    then the ``move_all_*`` flags. Jumps resolve the same way from single
    degree of freedom to whole jump to ``move_all_jumps``. Atom degrees of
    freedom override everything else.

    Root jumps are addressed by the block they land on and are separate from
    numbered jumps, which are addressed by jump index.
    """

    def __init__(
        self,
        n_poses: int,
        max_n_blocks: int,
        max_n_named_torsions: int,
        max_n_atoms_per_block: int,
    ) -> None:
        self.move_all_jumps = False
        self.move_all_root_jumps = False
        self.move_all_mc = False
        self.move_all_sc = False
        self.move_all_named_torsions = False
        # also free the bond length and angles of every free torsion's atom
        self.non_ideal = False

        def pair(name, *shape):
            for suffix in ("", "_mask"):
                setattr(
                    self,
                    f"move_{name}{suffix}",
                    np.zeros((n_poses, max_n_blocks) + shape, dtype=bool),
                )

        # every torsion of a class, per block; jumps are indexed like blocks
        for name in ("jumps", "root_jumps", "mcs", "scs", "named_torsions"):
            pair(name)
        # one torsion of a class, per block
        for name in ("mc", "sc", "named_torsion"):
            pair(name, max_n_named_torsions)
        # one degree of freedom
        pair("jump_dof", n_movable_jump_dof_types)
        pair("root_jump_dof", n_movable_jump_dof_types)
        pair("atom_dof", max_n_atoms_per_block, n_movable_bond_dof_types)

    @classmethod
    def from_pose_stack(cls, ps: Any) -> "MoveMap":
        """A move map sized for ``ps`` with all movement disabled."""
        max_n_torsions = max(bt.n_torsions for bt in ps.packed_block_types.active_block_types)
        return cls(ps.n_poses, ps.max_n_blocks, max_n_torsions, ps.max_n_atoms_per_block)

    def _set(self, name: str, value: bool, *selection) -> None:
        """Index with the leading selections that were given; set value and mask.

        Selections follow numpy indexing: an int and ``None`` for the rest
        addresses a whole pose, a full-shape boolean array as the first
        selection addresses its True entries, and equal-length integer arrays
        address individual entries.
        """
        index = tuple(s for s in selection if s is not None)
        if len(index) not in (1, len(selection)):
            raise ValueError("give the pose selection alone or every selection")
        index = index[0] if len(index) == 1 else index
        getattr(self, f"move_{name}")[index] = value
        getattr(self, f"move_{name}_mask")[index] = True

    def set_move_all_jump_dofs_for_jump(
        self, pose_selection: Selection, jump_selection: Optional[Selection] = None, value: bool = True
    ) -> None:  # fmt: skip
        self._set("jumps", value, pose_selection, jump_selection)

    def set_move_all_jump_dofs_for_root_jump(
        self, pose_selection: Selection, root_jump_selection: Optional[Selection] = None, value: bool = True
    ) -> None:  # fmt: skip
        self._set("root_jumps", value, pose_selection, root_jump_selection)

    def set_move_all_mc_tors_for_blocks(
        self, pose_selection: Selection, block_selection: Optional[Selection] = None, value: bool = True
    ) -> None:  # fmt: skip
        self._set("mcs", value, pose_selection, block_selection)

    def set_move_all_sc_tors_for_blocks(
        self, pose_selection: Selection, block_selection: Optional[Selection] = None, value: bool = True
    ) -> None:  # fmt: skip
        self._set("scs", value, pose_selection, block_selection)

    def set_move_all_named_torsions_for_blocks(
        self, pose_selection: Selection, block_selection: Optional[Selection] = None, value: bool = True
    ) -> None:  # fmt: skip
        self._set("named_torsions", value, pose_selection, block_selection)

    def set_move_mc_tor_for_blocks(
        self,
        pose_selection: Selection,
        block_selection: Optional[Selection] = None,
        tor_selection: Optional[Selection] = None,
        value: bool = True,
    ) -> None:
        """``tor_selection`` counts among the block's mainchain torsions."""
        self._set("mc", value, pose_selection, block_selection, tor_selection)

    def set_move_sc_tor_for_blocks(
        self,
        pose_selection: Selection,
        block_selection: Optional[Selection] = None,
        dof_selection: Optional[Selection] = None,
        value: bool = True,
    ) -> None:
        """``dof_selection`` counts among the block's sidechain torsions."""
        self._set("sc", value, pose_selection, block_selection, dof_selection)

    def set_move_named_torsion_for_blocks(
        self,
        pose_selection: Selection,
        block_selection: Optional[Selection] = None,
        tor_selection: Optional[Selection] = None,
        value: bool = True,
    ) -> None:
        """``tor_selection`` indexes the block type's torsion list."""
        self._set("named_torsion", value, pose_selection, block_selection, tor_selection)

    def set_move_jump_dof_for_jumps(
        self,
        pose_selection: Selection,
        jump_selection: Optional[Selection] = None,
        dof_selection: Optional[Selection] = None,
        value: bool = True,
    ) -> None:
        self._set("jump_dof", value, pose_selection, jump_selection, dof_selection)

    def set_move_jump_dof_for_root_jumps(
        self,
        pose_selection: Selection,
        root_jump_selection: Optional[Selection] = None,
        dof_selection: Optional[Selection] = None,
        value: bool = True,
    ) -> None:
        self._set("root_jump_dof", value, pose_selection, root_jump_selection, dof_selection)

    def set_move_atom_dof_for_blocks(
        self,
        pose_selection: Selection,
        block_selection: Optional[Selection] = None,
        atom_selection: Optional[Selection] = None,
        dof_selection: Optional[Selection] = None,
        value: bool = True,
    ) -> None:
        """Set single bond degrees of freedom (phi_p, theta, d, phi_c) of atoms.

        These settings override every torsion-level setting.
        """
        self._set("atom_dof", value, pose_selection, block_selection, atom_selection, dof_selection)

    @property
    def n_poses(self) -> int:
        return self.move_jumps.shape[0]

    @property
    def max_n_jumps(self) -> int:
        return self.move_jumps.shape[1]

    @property
    def max_n_blocks(self) -> int:
        return self.move_mcs.shape[1]

    @property
    def max_n_named_torsions(self) -> int:
        return self.move_named_torsion.shape[2]

    @property
    def max_n_atoms_per_block(self) -> int:
        return self.move_atom_dof.shape[2]

    def __eq__(self, other) -> bool:
        if not isinstance(other, MoveMap):
            return NotImplemented
        return all(np.array_equal(v, getattr(other, k)) for k, v in vars(self).items())

    __hash__ = None


def _first(value, mask, fallback):
    """Resolve a settings hierarchy: the first (value, mask) pair that is set."""
    for v, m in zip(value, mask):
        if m:
            return bool(v)
    return fallback


class MinimizerMap:
    """Per-degree-of-freedom movement mask of a kinematic forest.

    ``dof_mask`` is ``bool[n_nodes, 9]`` in the node order of ``kmd.forest``.

    A named torsion a-b-c-d is carried by the ``phi_c`` of whichever of b and
    c is the child of the other in the forest. A torsion whose central bond
    is not an edge of the forest, as at the cut of a cyclic polymer, has no
    degree of freedom and is skipped.
    """

    def __init__(self, pose_stack: Any, kmd: KinematicModuleData, mm: MoveMap) -> None:
        node_id = np.asarray(kmd.forest.id)
        parent = np.asarray(kmd.forest.parent)
        bti = np.asarray(pose_stack.block_type_ind)
        offset = np.asarray(pose_stack.block_coord_offset)
        irc = np.asarray(pose_stack.inter_residue_connections)
        block_types = pose_stack.packed_block_types.active_block_types
        n_poses, n_blocks = bti.shape
        max_n_atoms = pose_stack.max_n_atoms_per_pose
        phi_c = int(BondDOFTypes.phi_c)

        node_of = np.full(n_poses * max_n_atoms, -1, dtype=np.int64)
        node_of[node_id[1:]] = np.arange(1, len(node_id))
        by_atom = np.zeros((n_poses * max_n_atoms, 9), dtype=bool)

        def resolve(p, b, uaid):
            """Node of an atom named relative to block ``b``, or -1."""
            atom, conn, bond_sep = (int(v) for v in uaid)
            if atom < 0:
                if conn < 0:
                    return -1
                b, other_conn = irc[p, b, conn]
                if b < 0 or bti[p, b] < 0:
                    return -1
                atom = block_types[bti[p, b]].atom_downstream_of_conn[other_conn, bond_sep]
            return node_of[p * max_n_atoms + offset[p, b] + atom]

        # Plain Python loop over blocks and torsions.
        for p, b in zip(*np.nonzero(bti >= 0)):
            bt = block_types[bti[p, b]]
            for tor in range(bt.n_torsions):
                at2 = resolve(p, b, bt.ordered_torsions[tor][1])
                at3 = resolve(p, b, bt.ordered_torsions[tor][2])
                if at2 < 0 or at3 < 0:
                    continue
                if parent[at3] == at2:
                    carrier = at3
                elif parent[at2] == at3:
                    carrier = at2
                else:
                    continue
                which = bt.which_mcsc_torsion[tor]
                kind, kinds, move_all = (
                    ("mc", "mcs", mm.move_all_mc)
                    if bt.is_torsion_mc[tor]
                    else ("sc", "scs", mm.move_all_sc)
                )
                setting = _first(
                    (
                        mm.move_named_torsion[p, b, tor],
                        getattr(mm, f"move_{kind}")[p, b, which],
                        getattr(mm, f"move_{kinds}")[p, b],
                    ),
                    (
                        mm.move_named_torsion_mask[p, b, tor],
                        getattr(mm, f"move_{kind}_mask")[p, b, which],
                        getattr(mm, f"move_{kinds}_mask")[p, b],
                    ),
                    move_all or mm.move_all_named_torsions,
                )
                dofs = [phi_c, 0, 1, 2] if mm.non_ideal else [phi_c]
                by_atom[node_id[carrier], dofs] = setting

        def set_jump(atom, dof_value, dof_mask, jump_value, jump_mask, move_all):
            for dof in range(n_movable_jump_dof_types):
                by_atom[atom, dof] = _first(
                    (dof_value[dof], jump_value), (dof_mask[dof], jump_mask), move_all
                )

        atom_for_jump = np.asarray(kmd.pose_stack_atom_for_jump)
        for p, j in zip(*np.nonzero(atom_for_jump[:, :, 0] >= 0)):
            b, atom = atom_for_jump[p, j]
            set_jump(
                p * max_n_atoms + offset[p, b] + atom,
                mm.move_jump_dof[p, j], mm.move_jump_dof_mask[p, j],
                mm.move_jumps[p, j], mm.move_jumps_mask[p, j],
                mm.move_all_jumps,
            )  # fmt: skip
        atom_for_root_jump = np.asarray(kmd.pose_stack_atom_for_root_jump)
        for p, b in zip(*np.nonzero(atom_for_root_jump >= 0)):
            set_jump(
                p * max_n_atoms + offset[p, b] + atom_for_root_jump[p, b],
                mm.move_root_jump_dof[p, b], mm.move_root_jump_dof_mask[p, b],
                mm.move_root_jumps[p, b], mm.move_root_jumps_mask[p, b],
                mm.move_all_root_jumps,
            )  # fmt: skip

        for p, b, atom, dof in zip(*np.nonzero(mm.move_atom_dof_mask)):
            if bti[p, b] >= 0 and atom < block_types[bti[p, b]].n_atoms:
                by_atom[p * max_n_atoms + offset[p, b] + atom, dof] = mm.move_atom_dof[
                    p, b, atom, dof
                ]

        self.dof_mask = by_atom[np.maximum(node_id, 0)] & ~np.asarray(kmd.keep_atom_fixed)
        self.dof_mask[0] = False


__all__ = ["CartesianMoveMap", "MinimizerMap", "MoveMap"]
