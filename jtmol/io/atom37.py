"""A pose from atom37 coordinates, differentiable in them.

Counterpart of ``tmol.io._pose_stack_from_atom37``. Residue types, chains
and declared bonds fix the pose's topology; no distance is consulted, so the
same topology comes out whatever the coordinates are, and the function can be
traced by ``jax.grad`` and ``jax.jit``. Atoms the layout has no slot for
(hydrogens, a C-terminal OXT) are built from the atoms it has.

Upstream takes its chemistry from a ``PoseBuildContext``; here the canonical
ordering and packed block types are passed directly, and default to the
canonical amino acids. A heavy atom the layout has a slot for must be given:
upstream rebuilds a missing side chain with its packer, which this does not.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

# Slot order of AtomWorks' unified atom37 encoding, which upstream uses.
ATOM37_NAMES = (
    "N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG", "CD",
    "CD1", "CD2", "ND1", "ND2", "OD1", "OD2", "SD", "CE", "CE1", "CE2", "CE3",
    "NE", "NE1", "NE2", "OE1", "OE2", "CH2", "NH1", "NH2", "OH", "CZ", "CZ2",
    "CZ3", "NZ", "OXT",
)  # fmt: skip


_CHAIN_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def _terminus_only_atoms(packed_block_types: Any) -> dict:
    """Per three-letter code, the atoms only a terminus variant has."""
    patched, plain = {}, {}
    for bt in packed_block_types.active_block_types:
        into = patched if ":" in bt.name else plain
        into.setdefault(bt.name3, set()).update(a.name for a in bt.atoms)
    return {name3: atoms - plain.get(name3, set()) for name3, atoms in patched.items()}


def atom37_slot_map_for_ordering(
    canonical_ordering: Any,
    atom_names_by_slot: Optional[Mapping[str, Sequence[str]]] = None,
    *,
    packed_block_types: Optional[Any] = None,
) -> np.ndarray:
    """``int[n_residue_types, n_slots]``: the canonical atom each slot holds.

    -1 marks a slot the residue type does not use. ``atom_names_by_slot``
    gives the atom name in each slot per three-letter code, with an empty
    name for an unused slot; by default every residue type takes the atoms of
    :data:`ATOM37_NAMES` that it has.

    Atoms only a terminus variant has (OXT) are left unmapped and are always
    built: which residues are termini follows from the chains, and a slot
    that is filled on some residues and not on others would make the
    topology depend on the coordinates. ``packed_block_types`` says which
    atoms those are; the canonical amino acids' by default. Upstream's
    ``device`` argument has no counterpart.
    """
    from jtmol.io.canonical_ordering import default_packed_block_types

    terminus_only = _terminus_only_atoms(packed_block_types or default_packed_block_types())
    classes = canonical_ordering.restype_io_equiv_classes
    n_slots = max(
        (len(names) for names in (atom_names_by_slot or {}).values()),
        default=len(ATOM37_NAMES),
    )
    slot_map = np.full((len(classes), n_slots), -1, dtype=np.int64)
    for i, name3 in enumerate(classes):
        if atom_names_by_slot is None:
            names = ATOM37_NAMES
        else:
            names = atom_names_by_slot.get(name3, ())
        own = canonical_ordering.restypes_ordered_atom_names[name3]
        for slot, atom in enumerate(names):
            if atom in own and atom not in terminus_only.get(name3, ()):
                slot_map[i, slot] = canonical_ordering.atom_index(name3, atom)
    return slot_map


def pose_stack_from_atom37(
    atom37_coords: Any,
    res_types: Any,
    chain_id: Any,
    *,
    canonical_ordering: Optional[Any] = None,
    packed_block_types: Optional[Any] = None,
    slot_map: Optional[np.ndarray] = None,
    disulfides: Optional[Any] = None,
    cyclic_bonds: Optional[Any] = None,
    res_not_connected: Optional[Any] = None,
) -> Any:
    """Build a PoseStack whose coordinates are a JAX function of ``atom37_coords``.

    Args:
        atom37_coords: ``[n_poses, n_tokens, n_slots, 3]``. May be a tracer.
        res_types: ``int[n_poses, n_tokens]`` index into
            ``canonical_ordering.restype_io_equiv_classes``; -1 marks padding.
        chain_id: ``int[n_poses, n_tokens]`` chain index per token. The first
            and last residue of each chain take terminus variants.
        canonical_ordering, packed_block_types: The residue types to build
            from; the canonical amino acids by default.
        slot_map: From :func:`atom37_slot_map_for_ordering`; the standard
            layout by default.
        disulfides: ``(pose, residue, residue)`` rows. None are searched for.
        cyclic_bonds: ``(pose, up residue, down residue)`` head-to-tail
            closures. None are searched for.
        res_not_connected: ``bool[n_poses, n_tokens, 2]``, true where a
            residue's down or up polymer connection is left unbonded.

    ``res_types``, ``chain_id`` and the declared bonds must be concrete
    arrays. Upstream's ``no_optH`` and ``context`` arguments have no
    counterpart, and ``covalent_bonds`` is not supported.
    """
    from jtmol.io.build_missing_leaf_atoms import (
        build_missing_leaf_atoms,
        missing_leaf_atom_plan,
    )
    from jtmol.io.canonical_ordering import (
        default_canonical_ordering,
        default_packed_block_types,
    )
    from jtmol.io.pose_stack_construction import _unfilled_pose_stack

    co = canonical_ordering or default_canonical_ordering()
    pbt = packed_block_types or default_packed_block_types()
    if slot_map is None:
        slot_map = atom37_slot_map_for_ordering(co, packed_block_types=pbt)
    res_types = np.asarray(res_types, dtype=np.int64)
    n_poses, n_tokens, n_slots = atom37_coords.shape[:3]
    if slot_map.shape[1] < n_slots:
        raise ValueError(
            f"slot map covers {slot_map.shape[1]} slots but coordinates supply {n_slots}"
        )

    real = res_types >= 0
    canonical_atom = slot_map[np.where(real, res_types, 0)][:, :, :n_slots]
    routed = (canonical_atom >= 0) & real[..., None]
    unroutable = real & ~routed.any(axis=-1)
    if unroutable.any():
        named = sorted({co.restype_io_equiv_classes[i] for i in res_types[unroutable]})
        raise ValueError(
            f"the slot map routes no atom of residue type(s) {', '.join(named[:8])}; "
            "supply a slot_map that covers them"
        )
    pose_ind, token_ind, slot_ind = np.nonzero(routed)
    if not isinstance(atom37_coords, jax.core.Tracer):
        bad = ~np.isfinite(np.asarray(atom37_coords)[pose_ind, token_ind, slot_ind]).all(-1)
        if bad.any():
            p, t, s = pose_ind[bad][0], token_ind[bad][0], slot_ind[bad][0]
            raise ValueError(
                f"atom37_coords is not finite at pose {p} token {t} slot {s} "
                f"({co.restype_io_equiv_classes[res_types[p, t]]}); every atom "
                "the layout has a slot for must be given"
            )

    # slot of each canonical atom, to read the pose's atoms back out of atom37
    shape = (n_poses, n_tokens, co.max_n_canonical_atoms)
    slot_of = np.full(shape, -1, dtype=np.int64)
    slot_of[pose_ind, token_ind, canonical_atom[routed]] = slot_ind
    chain_id = np.asarray(chain_id, dtype=np.int64)
    chain_labels = np.array(
        [
            [_CHAIN_LABELS[c] if 0 <= c < len(_CHAIN_LABELS) else str(c) for c in row]
            for row in chain_id
        ],
        dtype=object,
    )
    # Inside jit the pose's index arrays would be staged as tracers; they are
    # constants of the topology, so they are evaluated now.
    with jax.ensure_compile_time_eval():
        pose_stack, missing, source = _unfilled_pose_stack(
            {
                # the topology is built without reference to any coordinate
                "coords": np.zeros(shape + (3,), dtype=np.float32),
                "atom_is_present": slot_of >= 0,
                "res_types": res_types,
                "chain_id": chain_id,
                "chain_labels": chain_labels,
                "canonical_ordering": co,
                "disulfides": disulfides,
                "cyclic_bonds": cyclic_bonds,
                "res_not_connected": res_not_connected,
            },
            pbt,
            chain_id=None,
            res_num=None,
            find_additional_disulfides=False,
            find_additional_cyclic_closures=False,
            cyclic_closure_cutoff=0.0,
        )
        plan = missing_leaf_atom_plan(pose_stack, missing)
    pose, atom = np.nonzero(source[..., 0] >= 0)
    token, canonical = source[pose, atom].T
    atom37_coords = jnp.asarray(atom37_coords)
    coords = jnp.zeros(pose_stack.coords.shape, dtype=atom37_coords.dtype)
    coords = coords.at[pose, atom].set(atom37_coords[pose, token, slot_of[pose, token, canonical]])
    return pose_stack.replace(coords=build_missing_leaf_atoms(coords, plan))


__all__ = ["ATOM37_NAMES", "atom37_slot_map_for_ordering", "pose_stack_from_atom37"]
