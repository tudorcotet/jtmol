"""Build a pose from a sequence string, with ideal geometry and an extended backbone.

Counterpart of ``tmol.io._pose_stack_from_sequence`` and of the sequence
grammar in ``tmol.pose._sequence``, one string per pose:

    A          protein one-letter code
    a          DNA one-letter code
    X[NAME]    explicit block type, e.g. A[ALA:nterm], a[RA], C[CYD--dslf-1]
    :          chain break

Upstream also reads ``X(SMILES)`` ligands. A SMILES token in a sequence
raises ValueError here.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import attrs
import jax.numpy as jnp
import numpy as np

from jtmol.chemical.constants import one2three
from jtmol.io.pose_stack_construction import _DOWN_TERMINUS_TAGS, _UP_TERMINUS_TAGS
from jtmol.pose.pose_stack_builder import PoseStackBuilder
from jtmol.pose.util import _measure_torsions, _torsion_atom_inds

# Backbone torsions, in degrees, of a beta strand, B-form DNA and A-form RNA,
# keyed by backbone type as in tmol 1.0.0.
EXTENDED_BACKBONE_TORSIONS = {
    "alpha_aa": {"phi": -135.0, "psi": 135.0, "omega": 180.0},
    "dna": {
        "alpha": -30.0,
        "beta": 136.0,
        "gamma": 31.0,
        "epsilon": -141.0,
        "zeta": -161.0,
        "chi1": -98.0,
    },
    "rna": {
        "alpha": -68.0,
        "beta": 178.0,
        "gamma": 54.0,
        "epsilon": -153.0,
        "zeta": -71.0,
        "chi1": -158.0,
    },
}

# A lower-case letter is a DNA nucleotide; RNA is written a[RA].
_DNA_ONE_LETTER = {"a": "DA", "c": "DC", "g": "DG", "t": "DT"}


def _tokenize(seq: str) -> Tuple[List[str], List[int]]:
    """Block type names (without termini variants) and chain lengths of one string."""
    names: List[str] = []
    chain_lengths: List[int] = []
    n_in_chain = 0
    i = 0
    while i < len(seq):
        c = seq[i]
        i += 1
        if c == ":":
            if n_in_chain == 0:
                raise ValueError(f"empty chain at position {i - 1} of {seq!r}")
            chain_lengths.append(n_in_chain)
            n_in_chain = 0
            continue
        if not c.isalpha():
            raise ValueError(f"invalid character {c!r} at position {i - 1} of {seq!r}")
        if i < len(seq) and seq[i] == "(":
            raise ValueError("ligands from SMILES are not supported")
        if i < len(seq) and seq[i] == "[":
            end = seq.find("]", i)
            if end <= i + 1:
                raise ValueError(f"empty or unbalanced '[' at position {i} of {seq!r}")
            names.append(seq[i + 1 : end])
            i = end + 1
        elif c in one2three:
            names.append(one2three[c])
        elif c in _DNA_ONE_LETTER:
            names.append(_DNA_ONE_LETTER[c])
        else:
            raise ValueError(f"unknown one-letter code {c!r}")
        n_in_chain += 1
    if n_in_chain == 0:
        raise ValueError(f"empty chain at the end of {seq!r}")
    chain_lengths.append(n_in_chain)
    return names, chain_lengths


def _apply_termini(names: List[str], chain_lengths: List[int], pbt: Any) -> None:
    """In place: give each chain's first and last residue its terminal variant."""
    by_name = {bt.name: bt for bt in pbt.active_block_types}
    patched = {}
    for name in by_name:
        base, _, suffixes = name.partition(":")
        if suffixes:
            patched[(base, frozenset(suffixes.split(":")))] = name
    start = 0
    for chain_len in chain_lengths:
        last = start + chain_len - 1
        for pos in {start, last}:
            name = names[pos]
            if ":" in name or "--" in name:
                continue
            wanted = set()
            for at_end, conn, variants in (
                (pos == start, by_name[name].down_connection_ind, _DOWN_TERMINUS_TAGS),
                (pos == last, by_name[name].up_connection_ind, _UP_TERMINUS_TAGS),
            ):
                if at_end and conn != -1:
                    wanted.add(
                        next(
                            (v for v in variants if (name, frozenset({v})) in patched),
                            variants[0],
                        )
                    )
            names[pos] = patched.get((name, frozenset(wanted)), name)
        start += chain_len


def extended_pose_stack_from_sequences(
    seqs: Union[str, Sequence[str]],
    packed_block_types: Optional[Any] = None,
    termini: bool = True,
) -> Any:
    """Build a PoseStack from sequences with ideal geometry and extended
    backbone torsions (phi -135, psi 135, omega 180; B-form for DNA and
    A-form for RNA).

    Chains of one pose are laid along x, 6 A apart. Upstream's ``device``,
    ``param_db`` and ``context`` arguments have no counterpart;
    ``packed_block_types`` selects residue types other than the default set.
    """
    if isinstance(seqs, str):
        seqs = [seqs]
    if packed_block_types is None:
        from jtmol.io.canonical_ordering import default_packed_block_types

        packed_block_types = default_packed_block_types()
    names, chain_lengths = [], []
    for seq in seqs:
        seq_names, seq_chains = _tokenize(seq)
        if termini:
            _apply_termini(seq_names, seq_chains, packed_block_types)
        names.append(seq_names)
        chain_lengths.append(seq_chains)
    pose_stack = PoseStackBuilder.from_block_type_names(packed_block_types, names, chain_lengths)
    coords = _ideal_chained_coords(pose_stack)
    coords = _set_ideal_backbone_torsions(pose_stack, coords)
    coords = _separate_chains(pose_stack, coords)
    return attrs.evolve(pose_stack, coords=jnp.asarray(coords, dtype=jnp.float32))


def _blocks(pose_stack):
    """(pose, block, block type, atom offset) of every real block."""
    pbt = pose_stack.packed_block_types
    bti = np.asarray(pose_stack.block_type_ind)
    offsets = np.asarray(pose_stack.block_coord_offset)
    for pose, block in zip(*np.nonzero(bti >= 0)):
        yield (
            int(pose),
            int(block),
            pbt.active_block_types[int(bti[pose, block])],
            int(offsets[pose, block]),
        )


def _ideal_chained_coords(pose_stack) -> np.ndarray:
    """Each block's ideal coordinates, placed on the up connection of the
    block it is bonded to."""
    pbt = pose_stack.packed_block_types
    bti = np.asarray(pose_stack.block_type_ind)
    irc = np.asarray(pose_stack.inter_residue_connections)
    coords = np.zeros(pose_stack.coords.shape, dtype=np.float64)
    placed: Dict[Tuple[int, int], np.ndarray] = {}
    for pose, block, bt, offset in _blocks(pose_stack):
        local = np.asarray(bt.ideal_coords, dtype=np.float64)
        prev_block, prev_conn = -1, -1
        if bt.down_connection_ind != -1:
            prev_block, prev_conn = (int(v) for v in irc[pose, block, bt.down_connection_ind])
        if 0 <= prev_block < block:
            prev_bt = pbt.active_block_types[int(bti[pose, prev_block])]
            if prev_conn == prev_bt.up_connection_ind:
                rot, trans = _junction_transform(
                    bt, local, prev_bt, prev_conn, placed[pose, prev_block]
                )
                local = local @ rot.T + trans
        placed[pose, block] = local
        coords[pose, offset : offset + bt.n_atoms] = local[np.asarray(bt.at_to_icoor_ind)]
    return coords


def _unit(v):
    return v / np.linalg.norm(v)


def _build_coordinate(parent, grandparent, great_grandparent, d, theta, phi):
    """Place an atom at distance ``d`` from ``parent``, with ``theta`` the
    angle off the grandparent-to-parent axis and ``phi`` the rotation about
    it, measured from the side of the great-grandparent."""
    x_axis = _unit(parent - grandparent)
    z_axis = _unit(np.cross(x_axis, _unit(great_grandparent - grandparent)))
    y_axis = np.cross(z_axis, x_axis)
    return parent + d * (
        math.cos(theta) * x_axis
        + math.sin(theta) * math.cos(phi) * y_axis
        + math.sin(theta) * math.sin(phi) * z_axis
    )


def _junction_transform(bt, local, prev_bt, prev_conn, prev_coords):
    """Rotation and translation that put ``local`` on the previous block's
    up connection with the junction torsion extended."""
    mainchain = prev_bt.properties.polymer.mainchain_atoms
    conn_atom = prev_bt.connections[prev_conn].atom
    ref = prev_coords[prev_bt.icoors_index[mainchain[mainchain.index(conn_atom) - 1]]]
    anchor = prev_coords[prev_bt.icoors_index[conn_atom]]
    hinge = prev_coords[prev_bt.icoors_index[prev_bt.connections[prev_conn].name]]

    mc = bt.properties.polymer.mainchain_atoms
    src = np.array(
        [
            local[bt.icoors_index[bt.connections[bt.down_connection_ind].name]],
            local[bt.icoors_index[mc[0]]],
            local[bt.icoors_index[mc[1]]],
        ]
    )
    dist = np.linalg.norm(src[2] - src[1])
    u, v = src[0] - src[1], src[2] - src[1]
    angle = math.acos(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))
    torsion = math.radians(_junction_torsion_value(prev_bt, prev_conn))
    dst = np.array(
        [
            anchor,
            hinge,
            _build_coordinate(hinge, anchor, ref, dist, math.pi - angle, torsion),
        ]
    )
    return _rigid_transform(src, dst)


def _junction_torsion_value(prev_bt, prev_conn) -> float:
    """Target, in degrees, of the torsion whose last two atoms lie across
    ``prev_conn`` (omega for a peptide bond)."""
    targets = EXTENDED_BACKBONE_TORSIONS.get(prev_bt.properties.polymer.backbone_type, {})
    for tor in prev_bt.torsions:
        uaids = prev_bt.torsion_to_uaids[tor.name]
        if (
            uaids[0][1] == -1
            and uaids[1][1] == -1
            and uaids[2][1] == prev_conn
            and uaids[3][1] == prev_conn
        ):
            return targets.get(tor.name, 180.0)
    return 180.0


def _rigid_transform(src, dst):
    src_center, dst_center = src.mean(axis=0), dst.mean(axis=0)
    u, _, vt = np.linalg.svd((src - src_center).T @ (dst - dst_center))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rot, dst_center - rot @ src_center


def _bond_graph(pose_stack, pose) -> List[List[int]]:
    """Neighbours of each atom of one pose over bonds within residues and
    over inter-residue connections."""
    pbt = pose_stack.packed_block_types
    bti = np.asarray(pose_stack.block_type_ind)[pose]
    offsets = np.asarray(pose_stack.block_coord_offset)[pose]
    irc = np.asarray(pose_stack.inter_residue_connections)[pose]
    neighbours: List[List[int]] = [[] for _ in range(pose_stack.coords.shape[1])]
    for block in np.flatnonzero(bti >= 0):
        bt = pbt.active_block_types[int(bti[block])]
        for a, b in np.asarray(bt.bond_indices):
            neighbours[offsets[block] + a].append(int(offsets[block] + b))
        for conn, (partner, partner_conn) in enumerate(irc[block, : len(bt.connections)]):
            if partner < 0:
                continue
            other = pbt.active_block_types[int(bti[partner])]
            neighbours[offsets[block] + bt.atom_to_idx[bt.connections[conn].atom]].append(
                int(offsets[partner] + other.atom_to_idx[other.connections[partner_conn].atom])
            )
    return neighbours


def _set_ideal_backbone_torsions(pose_stack, coords: np.ndarray) -> np.ndarray:
    """Turn each backbone torsion to its extended value.

    A torsion a-b-c-d is changed by rotating, about the b-c axis, every atom
    on one side of that bond. Upstream changes the same torsions in a
    kinematic tree rooted at the jump atom of each chain's first residue, so
    the side that moves is the one away from that atom: the c side, except
    for a torsion of the first residue that lies before its jump atom (gamma
    of a nucleotide, whose jump atom is C1').
    """
    requests, targets = [], []
    for pose, block, bt, _ in _blocks(pose_stack):
        wanted = EXTENDED_BACKBONE_TORSIONS.get(bt.properties.polymer.backbone_type)
        if wanted is None:
            continue
        for j, tor in enumerate(bt.torsions):
            if tor.name in wanted:
                requests.append((pose, block, j, tor.name))
                targets.append(wanted[tor.name])
    if not requests:
        return coords
    inds = _torsion_atom_inds(pose_stack, requests)
    current = _measure_torsions(attrs.evolve(pose_stack, coords=coords), requests, False)
    deltas = np.radians(np.asarray(targets)) - current
    graphs: Dict[int, List[List[int]]] = {}
    roots: Dict[int, set] = {}
    coords = coords.copy()

    def side(pose, c, b):
        """Atoms reached from ``c`` without crossing ``b``, ``c`` included."""
        reached, stack = {c}, [c]
        while stack:
            for nb in graphs[pose][stack.pop()]:
                if nb != b and nb not in reached:
                    reached.add(nb)
                    stack.append(nb)
        return reached

    for delta, (pose, a, b, c, d) in zip(deltas, inds):
        # nan: the torsion reaches a residue that is not there
        if np.isnan(delta):
            continue
        if pose not in graphs:
            graphs[pose] = _bond_graph(pose_stack, pose)
            roots[pose] = _chain_root_atoms(pose_stack, pose)
        b, c = int(b), int(c)
        moving = side(pose, c, b)
        if roots[pose] & moving:
            # Turning the b side by the same angle about the reversed axis
            # changes the torsion by the same amount.
            b, c = c, b
            moving = side(pose, c, b)
        moving.discard(c)
        atoms = np.fromiter(moving, dtype=np.int64)
        axis = _unit(coords[pose, c] - coords[pose, b])
        rel = coords[pose, atoms] - coords[pose, c]
        # Rodrigues rotation by delta about the b-to-c axis.
        coords[pose, atoms] = coords[pose, c] + (
            rel * math.cos(delta)
            + np.cross(axis, rel) * math.sin(delta)
            + np.outer(rel @ axis, axis) * (1 - math.cos(delta))
        )
    return coords


def _chain_root_atoms(pose_stack, pose) -> set:
    """The jump atom of each residue that has no residue before it."""
    irc = np.asarray(pose_stack.inter_residue_connections)[pose]
    roots = set()
    for p, block, bt, offset in _blocks(pose_stack):
        if p == pose and (
            bt.down_connection_ind == -1 or irc[block, bt.down_connection_ind, 0] < 0
        ):
            roots.add(offset + int(bt.default_jump_connection_atom_index))
    return roots


def _separate_chains(pose_stack, coords: np.ndarray, separation: float = 6.0) -> np.ndarray:
    """Slide each chain along x so no two chains overlap."""
    chain_id = np.asarray(pose_stack.chain_id)
    coords = coords.copy()
    for pose in range(pose_stack.n_poses):
        atoms_for_chain: Dict[int, List[np.ndarray]] = {}
        for p, block, bt, offset in _blocks(pose_stack):
            if p == pose:
                atoms_for_chain.setdefault(int(chain_id[pose, block]), []).append(
                    np.arange(offset, offset + bt.n_atoms)
                )
        if len(atoms_for_chain) < 2:
            continue
        next_x = 0.0
        for chain in sorted(atoms_for_chain):
            atoms = np.concatenate(atoms_for_chain[chain])
            shift = next_x - coords[pose, atoms, 0].min()
            coords[pose, atoms, 0] += shift
            next_x = coords[pose, atoms, 0].max() + separation
    return coords


__all__ = ["EXTENDED_BACKBONE_TORSIONS", "extended_pose_stack_from_sequences"]
