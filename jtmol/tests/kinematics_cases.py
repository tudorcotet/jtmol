"""Fold forests and move-map settings shared by the kinematics test and its
reference generator (``scripts/protocol_parity/tmol_kinematics_reference.py``).

Pure Python: the setter calls below run unchanged on a tmol ``MoveMap`` and
on a jtmol one.
"""

from __future__ import annotations

# Fold forests for 1UBQ (76 residues) as [type, start, end, index] rows with
# tmol 1.0.0 edge types: 0 polymer, 1 jump, 2 root jump. None: the
# reasonable fold forest.
FOLD_FORESTS = {
    "reasonable": None,
    "jump": [[2, -1, 0, -1], [0, 0, 40, -1], [1, 40, 41, 0], [0, 41, 75, -1]],
    "mid_root": [[2, -1, 30, -1], [0, 30, 0, -1], [0, 30, 75, -1]],
    "jump_two_roots": [
        [2, -1, 0, -1], [0, 0, 40, -1], [1, 0, 60, 0],
        [0, 60, 75, -1], [2, -1, 41, -1], [0, 41, 59, -1],
    ],
}  # fmt: skip


def _default(mm):
    mm.move_all_mc = True
    mm.move_all_sc = True
    mm.move_all_jumps = True


def _none(mm):
    pass


def _named_nonideal(mm):
    mm.move_all_named_torsions = True
    mm.non_ideal = True


def _jumps(mm):
    mm.move_all_root_jumps = True
    mm.move_all_jumps = True
    mm.set_move_jump_dof_for_jumps(0, 0, 2, False)
    mm.set_move_jump_dof_for_root_jumps(0, 0, 4, False)


def _mixed(mm):
    mm.move_all_sc = True
    mm.set_move_all_mc_tors_for_blocks(0, list(range(10, 20)), True)
    mm.set_move_all_sc_tors_for_blocks(0, 15, False)
    mm.set_move_mc_tor_for_blocks(0, 12, 1, False)
    mm.set_move_sc_tor_for_blocks(0, 15, 0, True)
    mm.set_move_named_torsion_for_blocks(0, 30, 3, False)
    mm.set_move_named_torsion_for_blocks(0, 50, 0, True)
    mm.set_move_all_named_torsions_for_blocks(0, 70, True)
    mm.set_move_all_jump_dofs_for_root_jump(0, 0, True)
    mm.set_move_all_jump_dofs_for_jump(0, 0, True)
    # bond length, angle and phi_p of single atoms
    for dof in range(3):
        mm.set_move_atom_dof_for_blocks(0, 5, 4, dof, True)
    mm.set_move_atom_dof_for_blocks(0, 33, 2, 2, True)


MOVE_MAPS = {
    "default": _default,
    "none": _none,
    "named_nonideal": _named_nonideal,
    "jumps": _jumps,
    "mixed": _mixed,
}

# Synthetic connectivity for the fold-forest edge builder. Block types:
# 0 mid-chain (conn 0 down, 1 up), 1 mid-chain with a branch (conn 2),
# 2 branch residue (conn 0 down, 1 up), 3 residue with a non-kinematic
# connection (conn 2). ``bonds`` lists (block, conn, block, conn).
_UP = [1, 1, 1, 1]
_DOWN = [0, 0, 0, 0]
_N_CONN = [2, 3, 2, 3]
_KINEMATIC = [[1, 1, 0], [1, 1, 1], [1, 1, 0], [1, 1, 0]]


def _polymer(blocks):
    return [(a, 1, b, 0) for a, b in zip(blocks[:-1], blocks[1:])]


CONNECTIVITY = {
    # chain break inside one chain: a jump; a second chain: a root jump
    "break_and_two_chains": dict(
        types=[0] * 9,
        bonds=_polymer([0, 1, 2]) + _polymer([3, 4, 5]) + _polymer([6, 7, 8]),
        chains=["A"] * 6 + ["B"] * 3,
    ),
    # cyclic peptide, broken at the bond entering its lowest residue
    "cyclic": dict(types=[0] * 5, bonds=_polymer([0, 1, 2, 3, 4, 0]), chains=["A"] * 5),
    # a two-residue branch on residue 2 of a five-residue chain, and a
    # non-kinematic bond between residues 0 and 4
    "branch": dict(
        types=[3, 0, 1, 0, 3, 2, 2],
        bonds=_polymer([0, 1, 2, 3, 4]) + _polymer([5, 6]) + [(2, 2, 5, 0), (0, 2, 4, 2)],
        chains=["A"] * 5 + ["B"] * 2,
    ),
    "padded": dict(
        types=[0, 0, 0, -1, -1], bonds=_polymer([0, 1, 2]), chains=["A"] * 3 + [None] * 2
    ),
}


def connectivity_arrays(case):
    """``(bti, irc, up_c, down_c, kinematic_c, n_conn, chain_id)`` as lists."""
    n = len(case["types"])
    irc = [[[-1, -1] for _ in range(3)] for _ in range(n)]
    for a, ca, b, cb in case["bonds"]:
        irc[a][ca] = [b, cb]
        irc[b][cb] = [a, ca]
    return case["types"], irc, _UP, _DOWN, _KINEMATIC, _N_CONN, case["chains"]
