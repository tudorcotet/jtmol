"""Residue-local kinematic trees and their degrees of freedom.

Ported from ``tmol.pack.rotamer._single_residue_kinforest``. Each block type
gets one tree rooted at its default jump atom (CA for amino acids). The tree
follows a spanning tree of the bond graph in which the central bonds of named
torsions are preferred, so a chi is the ``phi_c`` degree of freedom of its
third atom and turning it carries everything downstream.

A tree is measured once per block type, in numpy; rotamers are folded by the
compiled functions of :mod:`~jtmol.pack.rotamer.build`. The transforms follow
``jtmol.kinematics.operations`` (row-vector homogeneous transforms).
"""

from __future__ import annotations

from typing import Any

import attr
import numpy as np
from scipy.sparse import csgraph

from jtmol.kinematics.fold_forest import _bond_csgraph


@attr.s(auto_attribs=True, frozen=True, slots=True)
class RotamerKinforest:
    """One block type's tree. KFO is the tree (breadth-first) atom order."""

    kinforest_idx: np.ndarray  # int[n_atoms], block-type atom -> KFO
    id: np.ndarray  # int[n_atoms], KFO -> block-type atom
    parent: np.ndarray  # int[n_atoms], KFO parent in KFO; -1 at the root
    frame_x: np.ndarray  # int[n_atoms], KFO
    frame_y: np.ndarray
    frame_z: np.ndarray
    depth: np.ndarray  # int[n_atoms], bonds from the root, KFO
    dofs_ideal: np.ndarray  # float64[n_atoms, 4] bond dofs of the ideal geometry
    root_ht_ideal: np.ndarray  # float64[4, 4] root frame of the ideal geometry


# --------------------------------------------------------------------------- #
# Transforms (batched over the leading axis).                                  #
# --------------------------------------------------------------------------- #


def inv_bond_transform(ht: np.ndarray) -> np.ndarray:
    """Local bond transforms ``[n, 4, 4]`` back to ``[n, 4]`` bond dofs."""
    singular = np.abs(ht[:, 0, 0] - 1.0) < 1e-6
    phi_p = np.where(singular, 0.0, np.arctan2(ht[:, 0, 2], ht[:, 0, 1]))
    theta = np.where(
        singular,
        0.0,
        np.arctan2(np.sqrt(ht[:, 1, 0] ** 2 + ht[:, 2, 0] ** 2), ht[:, 0, 0]),
    )
    phi_c = np.where(
        singular,
        np.arctan2(ht[:, 1, 2], ht[:, 1, 1]),
        np.arctan2(-ht[:, 2, 0], -ht[:, 1, 0]),
    )
    d = np.linalg.norm(ht[:, 3, :3], axis=-1)
    return np.stack([phi_p, theta, d, phi_c], axis=-1)


def hts_from_frames(ori, a, b, c) -> np.ndarray:
    """Frames with x along ``a - b`` and z along ``x cross (c - a)``, at ``ori``.

    Atoms with unresolved (NaN) coordinates give NaN frames, which the caller
    filters on.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        x = a - b
        x = x / np.linalg.norm(x, axis=-1, keepdims=True)
        z = np.cross(x, c - a)
        z = z / np.linalg.norm(z, axis=-1, keepdims=True)
        y = np.cross(z, x)
        y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    ht = np.zeros(ori.shape[:-1] + (4, 4))
    ht[..., 0, :3] = x
    ht[..., 1, :3] = y
    ht[..., 2, :3] = z
    ht[..., 3, :3] = ori
    ht[..., 3, 3] = 1.0
    return ht


def ht_inv(ht: np.ndarray) -> np.ndarray:
    """Inverse of rigid row-vector transforms ``[n, 4, 4]``."""
    out = np.zeros_like(ht)
    rt = np.swapaxes(ht[:, :3, :3], 1, 2)
    out[:, :3, :3] = rt
    out[:, 3, :3] = -np.einsum("ni,nij->nj", ht[:, 3, :3], rt)
    out[:, 3, 3] = 1.0
    return out


def measure_dofs(coords, parent, frame_x, frame_y, frame_z):
    """Bond dofs and frames of a forest from its coordinates.

    All arrays are in KFO over the whole forest; ``parent`` is -1 at each
    tree's root. Returns ``(dofs [n, 4], hts [n, 4, 4])``; a root's row of
    ``dofs`` is meaningless and its frame is its rigid-body placement.
    """
    hts = hts_from_frames(coords, coords[frame_x], coords[frame_y], coords[frame_z])
    is_root = parent < 0
    local = np.einsum("nij,njk->nik", hts, ht_inv(hts[np.where(is_root, 0, parent)]))
    with np.errstate(invalid="ignore"):
        dofs = inv_bond_transform(local)
    return dofs, hts


def coord_dihedrals(a, b, c, d) -> np.ndarray:
    """Signed dihedral angles in radians for stacked points ``[n, 3]``."""
    b0, b1, b2 = a - b, c - b, d - c
    with np.errstate(invalid="ignore", divide="ignore"):
        b1n = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - np.sum(b0 * b1n, axis=-1, keepdims=True) * b1n
    w = b2 - np.sum(b2 * b1n, axis=-1, keepdims=True) * b1n
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1n, v) * w, axis=-1)
    return np.arctan2(y, x)


# --------------------------------------------------------------------------- #
# Tree construction.                                                           #
# --------------------------------------------------------------------------- #


def rotamer_kinforest(rt: Any) -> RotamerKinforest:
    """The block type's tree, built on first use and cached on the block type."""
    cached = getattr(rt, "rotamer_kinforest", None)
    if cached is not None:
        return cached
    n_atoms = rt.n_atoms
    bonds = np.asarray(rt.bond_indices, dtype=np.int64).reshape(-1, 2)
    tor_atoms = np.array(
        [
            (uaids[1][0], uaids[2][0])
            for uaids in rt.torsion_to_uaids.values()
            if uaids[1][0] >= 0 and uaids[2][0] >= 0
        ],
        dtype=np.int64,
    ).reshape(-1, 2)
    # Bonds at the centre of a named torsion weigh less, so the spanning tree
    # keeps them and each torsion maps to one degree of freedom.
    graph = _bond_csgraph(bonds, -1, n_atoms) + _bond_csgraph(tor_atoms, -0.125, n_atoms)
    tree = csgraph.minimum_spanning_tree(graph.tocsr())
    jump_atom = rt.default_jump_connection_atom_index
    kfo_2_to, preds = csgraph.breadth_first_order(
        tree, jump_atom, directed=False, return_predecessors=True
    )
    kfo_2_to = kfo_2_to.astype(np.int64)
    if kfo_2_to.shape[0] != n_atoms:
        raise ValueError(f"{rt.name}: bonds do not connect every atom to {jump_atom}")
    to_2_kfo = np.empty(n_atoms, dtype=np.int64)
    to_2_kfo[kfo_2_to] = np.arange(n_atoms)

    parent = np.zeros(n_atoms, dtype=np.int64)
    parent[1:] = to_2_kfo[preds[kfo_2_to[1:]]]
    arange = np.arange(n_atoms)
    frame_x = arange.copy()
    frame_y = parent.copy()
    frame_z = parent[parent]

    # The root frame is spanned by two of its neighbours. Mainchain atoms are
    # preferred because they hold still across rotamers.
    names = [a.name for a in rt.atoms]
    polymer = getattr(getattr(rt, "properties", None), "polymer", None)
    mc_atoms = set(getattr(polymer, "mainchain_atoms", None) or ())

    def sort_key(i):
        return (names[kfo_2_to[i]] not in mc_atoms, i)

    root_children = np.nonzero((parent == 0) & (arange > 0))[0]
    if mc_atoms:
        root_children = sorted(root_children, key=sort_key)
    if len(root_children) == 0:
        c1 = c2 = 0
    elif len(root_children) >= 2:
        c1, c2 = int(root_children[0]), int(root_children[1])
    else:
        c1 = int(root_children[0])
        c1_children = np.nonzero(parent == c1)[0]
        if mc_atoms:
            c1_children = sorted(c1_children, key=sort_key)
        c2 = int(c1_children[0]) if len(c1_children) else 0
    frame_x[0], frame_y[0], frame_z[0] = c1, 0, c2
    frame_z[c1] = c2
    frame_z[(parent == 0) & (arange > 0) & (arange != c1)] = c1

    depth = np.zeros(n_atoms, dtype=np.int64)
    for i in range(1, n_atoms):  # breadth-first order: parents come first
        depth[i] = depth[parent[i]] + 1
    parent[0] = -1

    ideal = np.asarray(rt.ideal_coords, dtype=np.float64)[rt.at_to_icoor_ind][kfo_2_to]
    dofs_ideal, hts = measure_dofs(ideal, parent, frame_x, frame_y, frame_z)
    kf = RotamerKinforest(
        kinforest_idx=to_2_kfo,
        id=kfo_2_to,
        parent=parent,
        frame_x=frame_x,
        frame_y=frame_y,
        frame_z=frame_z,
        depth=depth,
        dofs_ideal=dofs_ideal,
        root_ht_ideal=hts[0],
    )
    object.__setattr__(rt, "rotamer_kinforest", kf)
    return kf


def sidechain_atoms(rt: Any, sc_roots) -> np.ndarray:
    """Mask over block-type atoms: the ``sc_roots`` and everything below them."""
    kf = rotamer_kinforest(rt)
    is_sc = np.zeros(rt.n_atoms, dtype=bool)
    is_sc[[rt.atom_to_idx[name] for name in sc_roots]] = True
    for k in range(1, rt.n_atoms):  # parents come first in KFO
        if is_sc[kf.id[kf.parent[k]]]:
            is_sc[kf.id[k]] = True
    return is_sc


def atoms_below(rt: Any, atom: int) -> np.ndarray:
    """Mask over tree positions (KFO): the nodes below block-type atom ``atom``."""
    kf = rotamer_kinforest(rt)
    top = kf.kinforest_idx[atom]
    below = np.zeros(rt.n_atoms, dtype=bool)
    for k in range(1, rt.n_atoms):  # parents come first in KFO
        below[k] = kf.parent[k] == top or below[kf.parent[k]]
    return below
