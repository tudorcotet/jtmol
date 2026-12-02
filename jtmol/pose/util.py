"""Read-only queries on a PoseStack: sequence, labels and named torsions.

Counterpart of ``tmol.pose._util``. Index results that upstream returns as
torch tensors are JAX arrays here.
"""

from __future__ import annotations

import re
from typing import Any, List

import jax.numpy as jnp
import numpy as np

from jtmol.chemical.constants import one2three
from jtmol.numeric.dihedrals import coord_dihedrals

_ONE_LETTER = {three: one for one, three in one2three.items()}


def get_sequence(pose_stack: Any, pose: int = 0) -> str:
    """One-letter sequence of one pose's real (non-padding) blocks.

    A block whose three-letter code has no one-letter equivalent (a ligand,
    an ion, a non-canonical residue) appears as ``"X"``.
    """
    pbt = pose_stack.packed_block_types
    bti = np.asarray(pose_stack.block_type_ind)[pose]
    return "".join(
        _ONE_LETTER.get(pbt.active_block_types[int(i)].name3, "X") for i in bti[bti >= 0]
    )


def _mask_by_type(pose_stack, predicate) -> jnp.ndarray:
    pbt = pose_stack.packed_block_types
    by_type = np.array([predicate(bt) for bt in pbt.active_block_types], dtype=bool)
    bti = np.asarray(pose_stack.block_type_ind)
    return jnp.asarray((bti >= 0) & by_type[np.where(bti >= 0, bti, 0)])


def get_ligand_mask(pose_stack: Any) -> jnp.ndarray:
    """``bool[n_poses, max_n_blocks]``, true where a block is not a polymer
    residue (a ligand or an ion). Padding blocks are false."""
    return _mask_by_type(pose_stack, lambda bt: not bt.properties.polymer.is_polymer)


def get_polymer_type_mask(pose_stack: Any, polymer_type) -> jnp.ndarray:
    """``bool[n_poses, max_n_blocks]``, true where a block's polymer type
    equals ``polymer_type`` (``"amino_acid"``, ``"nucleic_acid"``, or ``None``
    for a non-polymer). Padding blocks are false."""
    return _mask_by_type(pose_stack, lambda bt: bt.properties.polymer.polymer_type == polymer_type)


def residue_label(pose_stack: Any, pose: int, block: int) -> str:
    """ "chain resnum name3" for one block."""
    info = pose_stack.pdb_info
    name3 = pose_stack.block_type(pose, block).name3
    return f"{info.chain_labels[pose, block]} {int(info.residue_labels[pose, block])} {name3}"


def atom_label(pose_stack: Any, pose: int, atom: int) -> str:
    """ "chain resnum name3 atom" for a per-pose atom index."""
    real = np.asarray(pose_stack.block_type_ind)[pose] >= 0
    offsets = np.asarray(pose_stack.block_coord_offset)[pose]
    block = int(np.flatnonzero((offsets <= atom) & real)[-1])
    name = pose_stack.block_type(pose, block).atoms[atom - int(offsets[block])].name
    return f"{residue_label(pose_stack, pose, block)} {name}"


_RESIDUE_ID = re.compile(r"^(?P<number>\d+)(?P<insertion_code>[A-Za-z]*)$")


def block_for_residue_label(pose_stack: Any, pose_index: int, chain: str, residue_id: str) -> int:
    """Block index of one (chain, author residue label).

    ``residue_id`` is a residue number as a string, with an optional PDB
    insertion-code suffix (``"12"`` or ``"12A"``). Raises ValueError if no
    block in the pose matches.
    """
    match = _RESIDUE_ID.match(residue_id)
    if not match:
        raise ValueError(f"invalid residue id: {residue_id!r}")
    info = pose_stack.pdb_info
    matches = np.flatnonzero(
        (info.chain_labels[pose_index] == chain)
        & (info.residue_labels[pose_index] == int(match.group("number")))
        & (info.residue_insertion_codes[pose_index] == match.group("insertion_code"))
    )
    if len(matches) == 0:
        raise ValueError(
            f"no block found for chain {chain!r} residue {residue_id!r} in pose {pose_index}"
        )
    return int(matches[0])


def blocks_for_residue_labels(
    pose_stack: Any, pose_index: int, chain: str, residue_numbers: Any
) -> jnp.ndarray:
    """Block index of each (chain, author residue number) label in a batch.

    ``residue_numbers`` may have any shape; the result has the same shape.
    Entries with no matching block resolve to ``-1``.
    """
    info = pose_stack.pdb_info
    chain_mask = info.chain_labels[pose_index] == chain
    queries = np.asarray(residue_numbers)
    matches = (info.residue_labels[pose_index] == queries[..., None]) & chain_mask
    return jnp.asarray(np.where(matches.any(axis=-1), matches.argmax(axis=-1), -1))


def atom_for_residue_label(
    pose_stack: Any, pose_ind: int, chain_id: str, res_id: str, atom_id: str
) -> jnp.ndarray:
    """``[pose, block, atom]`` for one atom addressed by its PDB labels.

    ``res_id`` is as for :func:`block_for_residue_label`; ``atom_id`` is the
    residue's atom name. Raises ValueError if no block matches or the block's
    residue type has no atom by that name.
    """
    block = block_for_residue_label(pose_stack, pose_ind, chain_id, res_id)
    block_type = pose_stack.block_type(pose_ind, block)
    if atom_id not in block_type.atom_to_idx:
        raise ValueError(
            f"residue type {block_type.name} (chain {chain_id!r} residue "
            f"{res_id!r} in pose {pose_ind}) has no atom {atom_id!r}"
        )
    return jnp.asarray([pose_ind, block, int(block_type.atom_to_idx[atom_id])], dtype=jnp.int32)


def constraint_atoms_for_labels(pose_stack: Any, atoms) -> jnp.ndarray:
    """``int32[len(atoms), 3]`` rows of ``[pose, block, atom]`` for 1 to 4
    ``(pose_ind, chain_id, res_id, atom_id)`` labels, one per constraint slot."""
    if not 1 <= len(atoms) <= 4:
        raise ValueError(f"atoms must specify 1 to 4 atoms, got {len(atoms)}")
    return jnp.stack([atom_for_residue_label(pose_stack, *label) for label in atoms])


def get_torsion_names(pose_stack: Any, pose: int, block: int) -> List[str]:
    """Names of the torsions defined on a block's type, in database order."""
    if int(pose_stack.block_type_ind[pose, block]) == -1:
        raise ValueError(f"block {block} of pose {pose} is not a real block")
    return [tor.name for tor in pose_stack.block_type(pose, block).torsions]


def get_named_torsions(pose_stack: Any, poses=None, blocks=None, names=None, degrees: bool = True):
    """Measure named torsions.

    Returns a single float when ``poses``, ``blocks`` and ``names`` are all
    scalars, a {name: value} dict when only ``names`` is left open, and
    otherwise a list of lists of such dicts indexed [pose][block]. A torsion
    that reaches an absent neighbouring residue measures as nan.
    """
    requests = _torsion_requests(pose_stack, poses, blocks, names)
    values = _measure_torsions(pose_stack, requests, degrees)

    if _is_scalar(poses) and _is_scalar(blocks):
        if _is_scalar(names):
            return float(values[0])
        return {name: value for (_, _, _, name), value in zip(requests, values.tolist())}

    out = [[{} for _ in range(pose_stack.max_n_blocks)] for _ in range(pose_stack.n_poses)]
    for (pose, block, _, name), value in zip(requests, values.tolist()):
        out[pose][block][name] = value
    return out


def _is_scalar(x):
    return isinstance(x, (int, np.integer, str))


def _as_list(x, default):
    if x is None:
        return list(default)
    return [x] if _is_scalar(x) else list(x)


def _torsion_requests(pose_stack, poses, blocks, names):
    """Expand a selection into (pose, block, torsion index, name) tuples."""
    pbt = pose_stack.packed_block_types
    bti = np.asarray(pose_stack.block_type_ind)

    pose_list = _as_list(poses, range(pose_stack.n_poses))
    block_list = _as_list(blocks, range(pose_stack.max_n_blocks))
    name_list = None if names is None else _as_list(names, ())

    paired = poses is not None and blocks is not None
    if paired and not _is_scalar(poses) and not _is_scalar(blocks):
        if len(pose_list) != len(block_list):
            raise ValueError("poses and blocks must be the same length")
        pairs = list(zip(pose_list, block_list))
    else:
        pairs = [(p, b) for p in pose_list for b in block_list]

    paired_names = None
    if name_list is not None and len(name_list) == len(pairs) and len(pairs) > 1:
        paired_names = name_list

    requests = []
    for i, (pose, block) in enumerate(pairs):
        bt_ind = int(bti[pose, block])
        if bt_ind == -1:
            if blocks is None:
                continue
            raise ValueError(f"block {block} of pose {pose} is not a real block")
        bt = pbt.active_block_types[bt_ind]
        tor_inds = {tor.name: j for j, tor in enumerate(bt.torsions)}
        if paired_names is not None:
            wanted = [paired_names[i]]
        elif name_list is not None:
            wanted = name_list
        else:
            wanted = list(tor_inds)
        for name in wanted:
            if name not in tor_inds:
                if name_list is None or blocks is None:
                    continue
                raise ValueError(f"block type {bt.name} has no torsion {name!r}")
            requests.append((pose, block, tor_inds[name], name))
    return requests


def _resolve_uaid(pose_stack, bti, offsets, irc, pose, block, uaid):
    """Atom index within a pose for a uaid, or -1 if unresolvable."""
    atom, conn, sep = int(uaid[0]), int(uaid[1]), int(uaid[2])
    if conn == -1:
        if atom == -1:
            return -1
        target_block, local = block, atom
    else:
        target_block, target_conn = (int(v) for v in irc[pose, block, conn])
        if target_block == -1:
            return -1
        bt = pose_stack.packed_block_types.active_block_types[int(bti[pose, target_block])]
        local = int(bt.atom_downstream_of_conn[target_conn, sep])
        if local == -1:
            return -1
    return int(offsets[pose, target_block]) + local


def _torsion_atom_inds(pose_stack, requests) -> np.ndarray:
    """``int64[n, 5]`` rows of (pose, atom a, b, c, d); -1 where unresolved."""
    pbt = pose_stack.packed_block_types
    bti = np.asarray(pose_stack.block_type_ind)
    offsets = np.asarray(pose_stack.block_coord_offset)
    irc = np.asarray(pose_stack.inter_residue_connections)
    inds = np.full((len(requests), 5), -1, dtype=np.int64)
    for i, (pose, block, tor_ind, _) in enumerate(requests):
        uaids = pbt.active_block_types[int(bti[pose, block])].ordered_torsions[tor_ind]
        inds[i, 0] = pose
        for j in range(4):
            inds[i, j + 1] = _resolve_uaid(pose_stack, bti, offsets, irc, pose, block, uaids[j])
    return inds


def _measure_torsions(pose_stack, requests, degrees) -> np.ndarray:
    inds = _torsion_atom_inds(pose_stack, requests)
    values = np.full(len(requests), np.nan)
    ok = (inds != -1).all(axis=1)
    if ok.any():
        coords = np.asarray(pose_stack.coords, dtype=np.float64)
        a, b, c, d = (coords[inds[ok, 0], inds[ok, j]] for j in range(1, 5))
        values[ok] = np.asarray(coord_dihedrals(a, b, c, d), dtype=np.float64)
    return np.degrees(values) if degrees else values


__all__ = [
    "atom_for_residue_label",
    "atom_label",
    "block_for_residue_label",
    "blocks_for_residue_labels",
    "constraint_atoms_for_labels",
    "get_ligand_mask",
    "get_named_torsions",
    "get_polymer_type_mask",
    "get_sequence",
    "get_torsion_names",
    "residue_label",
]
