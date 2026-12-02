"""Coordinates for atoms an input leaves out, built from internal coordinates.

Counterpart of ``tmol.io.details._build_missing_leaf_atoms``. A leaf atom is
one no other atom is built from: a hydrogen, a carbonyl or carboxyl oxygen.
Each missing leaf is placed from three atoms that are present, at the bond
length, angle and dihedral its residue type records, so all of them are built
in one step and the result is a differentiable function of the atoms given.

Which atoms to build from is decided once per pose in numpy
(:func:`missing_leaf_atom_plan`). The placement
(:func:`build_missing_leaf_atoms`) is JAX for coordinates that are traced and
numpy for an array.

Upstream also re-places a lone hydrogen on an atom that carries a
non-polymer connection from that atom's neighbours. No residue type here has
such a hydrogen, so that step is absent.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.pose.util import _resolve_uaid
from jtmol.types import as_jnp


class LeafAtomFrames(NamedTuple):
    """Per atom of a block type: whether it is a leaf, the three atoms it is
    built from as unresolved atom ids ``[n_atoms, 3, 3]`` and its
    ``(phi, theta, d)``; then the same for when the first choice is absent."""

    is_leaf: np.ndarray
    ancestors: np.ndarray
    geom: np.ndarray
    ancestors_backup: np.ndarray
    geom_backup: np.ndarray


class LeafAtomPlan(NamedTuple):
    """Atoms to build, as ``(pose, atom)`` indices into ``PoseStack.coords``,
    the parent, grandparent and great-grandparent of each (same pose) and its
    ``(phi, theta, d)``."""

    pose: np.ndarray
    atom: np.ndarray
    ancestors: np.ndarray
    geom: np.ndarray
    #: ``bool[n_poses, max_n_blocks]``: blocks whose missing atoms are left
    #: for the rotamer packer, or None when nothing was to be left for it.
    packer_blocks: Any = None


def atom_is_hydrogen(block_type: Any, chem_db: Any) -> np.ndarray:
    element = {t.name: t.element for t in chem_db.atom_types}
    return np.array([element[a.atom_type] == "H" for a in block_type.atoms], dtype=bool)


def _leaf_atom_mask(bt: Any, is_h: np.ndarray) -> np.ndarray:
    n = len(bt.atoms)
    icoor_is_parent = np.zeros(len(bt.icoors), dtype=bool)
    icoor_is_parent[bt.icoors_ancestors[:, 0]] = True
    is_parent = icoor_is_parent[bt.at_to_icoor_ind]
    # The last heavy atom of a named torsion (OD1 of ASP, OE1 of GLU) parents
    # nothing, yet building it at an ideal dihedral would invent a rotamer.
    fourth = bt.ordered_torsions[:, 3, 0]
    is_fourth = np.zeros(n, dtype=bool)
    is_fourth[fourth[fourth != -1]] = True
    is_leaf = ~(is_parent | (is_fourth & ~is_h))
    # three unconnected atoms give no frame to build in
    if n == 3 and not bt.connections:
        is_leaf[:] = False
    return is_leaf


def leaf_atom_frames(bt: Any, is_h: np.ndarray) -> LeafAtomFrames:
    """The frames each atom of ``bt`` is built in when it is missing."""
    n = len(bt.atoms)
    is_leaf = _leaf_atom_mask(bt, is_h)
    ancestors = np.full((n, 3, 3), -1, dtype=np.int32)
    geom = np.zeros((n, 3))
    ancestors_backup = np.full((n, 3, 3), -1, dtype=np.int32)
    geom_backup = np.zeros((n, 3))
    frames = LeafAtomFrames(is_leaf, ancestors, geom, ancestors_backup, geom_backup)
    # water: one heavy atom gives no frame for its hydrogens
    if n <= 3 and not bt.connections:
        return frames

    def uaid(name):
        if name in bt.connection_to_cidx or name in ("up", "down"):
            return (-1, bt.connection_to_cidx.get(name, -1), 0)
        return (bt.atom_to_idx[name], -1, -1)

    def flagged(mask, name):
        return name in bt.atom_to_idx and bool(mask[bt.atom_to_idx[name]])

    def icoor_of(name):
        return bt.icoors[bt.icoors_index[name]]

    cap_phi_offsets: dict = {}
    torsion_defining = set(bt.ordered_torsions[:, 3, 0].tolist())
    for j, atom in enumerate(bt.atoms):
        own = icoor_of(atom.name)
        ic = own
        parent, grand_parent = uaid(ic.parent), uaid(ic.grand_parent)
        phi, theta, d = ic.phi, np.pi - ic.theta, ic.d

        # A dihedral measured from another hydrogen (HB2 from HB1) is carried
        # back to the first reference that is not a leaf, so that no built
        # atom depends on another built atom.
        if flagged(is_h, ic.great_grand_parent):
            seen = {atom.name}
            while flagged(is_leaf, ic.great_grand_parent):
                if ic.great_grand_parent in seen:
                    break
                seen.add(ic.great_grand_parent)
                ic = icoor_of(ic.great_grand_parent)
                phi += ic.phi
        great_grand_parent = uaid(ic.great_grand_parent)

        # A cap with one heavy atom (NH2) has no third atom of its own; the
        # reference is taken one bond into the residue it is bonded to.
        if grand_parent[1] >= 0 and great_grand_parent == parent:
            great_grand_parent = (-1, grand_parent[1], 1)
            if is_h[j]:
                phi += cap_phi_offsets.setdefault(parent, np.pi - phi)

        backup = None
        phi_backup = phi
        if ic.great_grand_parent not in bt.atom_to_idx:
            # The reference is in a neighbouring residue (the amide H is
            # measured from the previous C). Without that neighbour, measure
            # from what the connection's own record is measured from.
            while ic.great_grand_parent not in bt.atom_to_idx:
                backup = ic.great_grand_parent
                ic = icoor_of(backup)
                phi_backup += ic.phi
        elif not flagged(is_h, ic.great_grand_parent):
            # The reference is a heavy leaf that may itself be missing (OXT is
            # measured from O), or a CB that HA shares its axis with.
            seen_backup = set()
            while True:
                reference = ic.great_grand_parent
                candidate = icoor_of(reference)
                fixed_axis = (
                    candidate.parent == own.parent
                    and candidate.grand_parent == own.grand_parent
                    and bt.atom_to_idx.get(reference, -1) not in torsion_defining
                )
                if not (flagged(is_leaf, reference) or fixed_axis):
                    break
                backup = reference
                if backup in seen_backup:
                    break
                seen_backup.add(backup)
                ic = candidate
                phi_backup += ic.phi

        ancestors[j] = (parent, grand_parent, great_grand_parent)
        geom[j] = (phi, theta, d)
        if backup is not None:
            ancestors_backup[j] = (parent, grand_parent, uaid(ic.great_grand_parent))
            geom_backup[j] = (phi_backup, theta, d)
    return frames


def missing_leaf_atom_plan(
    pose_stack: Any, missing: np.ndarray, packer_atoms: Any = None
) -> LeafAtomPlan:
    """Choose the atoms each missing atom of ``pose_stack`` is built from.

    ``missing`` is ``bool[n_poses, max_n_atoms_per_pose]``. Raises ValueError
    naming every missing atom that is not a leaf, or whose reference atoms
    are missing or lie across a connection that is not bonded.

    ``packer_atoms``, given a block type, marks the atoms rotamer packing
    places. A block whose missing non-leaf atoms are all among them is
    reported in the plan's ``packer_blocks`` instead of raising, and its
    leaves with no present references are left for the packer too.
    """
    pbt = pose_stack.packed_block_types
    bti = np.asarray(pose_stack.block_type_ind)
    offsets = np.asarray(pose_stack.block_coord_offset)
    irc = np.asarray(pose_stack.inter_residue_connections)
    frames_for_type: dict = {}
    packer_atoms_for_type: dict = {}
    packer_blocks = None if packer_atoms is None else np.zeros(bti.shape, dtype=bool)
    rows, non_leaf, no_frame = [], [], []
    for p, b in zip(*np.nonzero(bti >= 0)):
        t = int(bti[p, b])
        bt = pbt.active_block_types[t]
        off = int(offsets[p, b])
        block_missing = np.flatnonzero(missing[p, off : off + len(bt.atoms)])
        if len(block_missing) == 0:
            continue
        if t not in frames_for_type:
            frames_for_type[t] = leaf_atom_frames(bt, atom_is_hydrogen(bt, pbt.chem_db))
        frames = frames_for_type[t]
        missing_non_leaf = block_missing[~frames.is_leaf[block_missing]]
        for_packer = False
        if packer_atoms is not None and len(missing_non_leaf):
            if t not in packer_atoms_for_type:
                packer_atoms_for_type[t] = np.asarray(packer_atoms(bt), dtype=bool)
            for_packer = bool(packer_atoms_for_type[t][missing_non_leaf].all())
            packer_blocks[p, b] = for_packer
        for a in block_missing:
            where = f"atom {bt.atoms[a].name} on residue {b} {bt.name} on pose {p}"
            if not frames.is_leaf[a]:
                if not for_packer:
                    # upstream's wording, which callers match on
                    non_leaf.append(f"Error: missing non-leaf {where} real res? True")
                continue
            for uaids, geom in (
                (frames.ancestors[a], frames.geom[a]),
                (frames.ancestors_backup[a], frames.geom_backup[a]),
            ):
                anc = [_resolve_uaid(pose_stack, bti, offsets, irc, p, b, u) for u in uaids]
                if min(anc) >= 0 and not missing[p, anc].any():
                    rows.append((p, off + a, anc, geom))
                    break
            else:
                if not for_packer:
                    no_frame.append(f"Error: no present atoms to build {where} from")
    # a leaf whose references are among the missing non-leaf atoms is not news
    if non_leaf or no_frame:
        raise ValueError("\n".join(non_leaf or no_frame))
    pose, atom, ancestors, geom = zip(*rows) if rows else ((), (), (), ())
    return LeafAtomPlan(
        np.asarray(pose, dtype=np.int64),
        np.asarray(atom, dtype=np.int64),
        np.asarray(ancestors, dtype=np.int64).reshape(-1, 3),
        np.asarray(geom, dtype=np.float64).reshape(-1, 3),
        packer_blocks,
    )


def build_coordinate(parent, grand_parent, great_grand_parent, d, theta, phi, xp=jnp):
    """Place an atom ``d`` from ``parent`` at bond angle ``theta`` and
    dihedral ``phi`` about the parent to grandparent axis, with ``xp`` numpy
    or ``jax.numpy``.

    The frame is upstream's ``build_coordinate``: x along grandparent to
    parent, z normal to the plane of the three atoms.
    """
    x = parent - grand_parent
    x = x / xp.linalg.norm(x, axis=-1, keepdims=True)
    z = xp.cross(x, great_grand_parent - grand_parent)
    # Collinear references leave the plane undefined; any normal to x does.
    collinear = xp.sum(z * z, axis=-1, keepdims=True) == 0
    along_x = xp.abs(x[..., :1]) == 1
    other = xp.where(along_x, xp.array([0.0, 1.0, 0.0]), xp.array([1.0, 0.0, 0.0]))
    z = xp.where(collinear, xp.cross(x, other.astype(x.dtype)), z)
    z = z / xp.linalg.norm(z, axis=-1, keepdims=True)
    y = xp.cross(z, x)
    d, theta, phi = (xp.asarray(v, dtype=x.dtype)[..., None] for v in (d, theta, phi))
    bend = xp.pi - theta
    return parent + d * (
        xp.cos(bend) * x + xp.sin(bend) * xp.cos(phi) * y + xp.sin(bend) * xp.sin(phi) * z
    )


def build_missing_leaf_atoms(coords, plan: LeafAtomPlan):
    """``coords`` (``[n_poses, n_atoms, 3]``) with the atoms of ``plan`` placed."""
    if len(plan.atom) == 0:
        return coords
    d, theta, phi = plan.geom[:, 2], plan.geom[:, 1], plan.geom[:, 0]
    if isinstance(coords, jax.core.Tracer):
        anc = coords[plan.pose[:, None], plan.ancestors]
        built = build_coordinate(anc[:, 0], anc[:, 1], anc[:, 2], d, theta, phi)
        return coords.at[plan.pose, plan.atom].set(built)
    # On the host in double precision: operations compiled for an accelerator
    # round differently from one process to the next.
    out = np.array(coords)
    anc = out[plan.pose[:, None], plan.ancestors].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        built = build_coordinate(anc[:, 0], anc[:, 1], anc[:, 2], d, theta, phi, xp=np)
    out[plan.pose, plan.atom] = built
    return as_jnp(out)


__all__ = [
    "LeafAtomFrames",
    "LeafAtomPlan",
    "atom_is_hydrogen",
    "build_coordinate",
    "build_missing_leaf_atoms",
    "leaf_atom_frames",
    "missing_leaf_atom_plan",
]
