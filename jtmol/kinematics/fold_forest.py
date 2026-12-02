"""Fold forests and the atom-level kinematic forests built from them.

Port of ``tmol/kinematics/_fold_forest.py`` and of the parts of
``tmol/kinematics/_scan_ordering.py`` and ``compiled/compiled.impl.hh`` that
turn a fold forest into a :class:`KinForest`.

A :class:`FoldForest` describes, for every pose of a :class:`PoseStack`, a
rooted spanning tree over the pose's blocks. :meth:`FoldForest.kinematic_data`
refines it to a tree over atoms: inside a block the tree follows the
block type's bonds outward from the atom the block is entered at, and blocks
are joined atom to atom along the fold-forest edges.

The atom tree, node types, reference frames and the degrees of freedom held
fixed next to a jump match tmol 1.0.0. The node order does not: nodes are
numbered breadth first so that every parent precedes its children, which the
forward-kinematics scan relies on.
"""

from __future__ import annotations

import enum
from typing import Any, List, Optional, Tuple

import attrs
import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from jtmol.types import Array, as_jnp, pytree_dataclass


class EdgeType(enum.IntEnum):
    """Kinds of directed connections in a fold forest."""

    polymer = 0
    jump = 1
    root_jump = 2
    chemical = 3


def _pbt_up_down_conn_arrays(pbt: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Per-block-type up and down connection indices, -1 where absent."""
    up = [int(getattr(rt, "up_connection_ind", -1)) for rt in pbt.active_block_types]
    down = [int(getattr(rt, "down_connection_ind", -1)) for rt in pbt.active_block_types]
    return np.asarray(up, dtype=np.int64), np.asarray(down, dtype=np.int64)


def _build_pose_fold_forest(
    bti_p, irc_p, up_c, down_c, kinematic_c, n_conn, chain_id_p
) -> List[List[int]]:
    """Fold-forest edges of one pose from its chemical connectivity.

    Backbone (up/down) connections give a disjoint union of linear chains and
    cycles. A cyclic polymer is broken at the bond entering its lowest-index
    residue. Every other kinematic connection joins two chains and becomes a
    chemical edge; non-kinematic ones (a disulfide) are left out.

    Returns ``[type, start, end, index]`` rows.
    """
    n_res = len(bti_p)
    rows = np.arange(n_res)
    real_mask = bti_p >= 0
    if not real_mask.any():
        return []

    # r's up connection points at s, and it is a polymer bond only if it
    # lands on s's down connection.
    bt_safe = np.where(real_mask, bti_p, 0)
    uc_r = up_c[bt_safe]
    uc_safe = np.maximum(uc_r, 0)
    succ_raw = irc_p[rows, uc_safe, 0]
    succ_cs = irc_p[rows, uc_safe, 1]
    s_safe = np.maximum(succ_raw, 0)
    dc_s = down_c[np.maximum(bti_p[s_safe], 0)]
    valid = real_mask & (uc_r >= 0) & (succ_raw >= 0) & real_mask[s_safe] & (succ_cs == dc_s)
    poly_succ = np.full(n_res, -1, dtype=np.int64)
    poly_pred = np.full(n_res, -1, dtype=np.int64)
    valid_r = np.where(valid)[0]
    valid_s = succ_raw[valid]
    poly_succ[valid_r] = valid_s
    poly_pred[valid_s] = valid_r

    # linear chains, walked from each residue without a predecessor
    chains = []
    visited = np.zeros(n_res, dtype=bool)
    for r in np.where(real_mask & (poly_pred < 0))[0]:
        cur = r = int(r)
        while poly_succ[cur] >= 0:
            visited[cur] = True
            cur = int(poly_succ[cur])
        visited[cur] = True
        chains.append((r, cur))

    # every residue still unvisited lies on a cycle
    for r in np.where(real_mask & ~visited)[0]:
        r = int(r)
        if visited[r]:
            continue
        cycle = []
        cur = r
        while not visited[cur]:
            visited[cur] = True
            cycle.append(cur)
            cur = int(poly_succ[cur])
        n_term = min(cycle)
        chains.append((n_term, int(poly_pred[n_term])))

    chains = sorted(chains, key=lambda c: c[0])
    chem_parent = _chemical_spanning_forest(
        chains, poly_succ, bti_p, irc_p, up_c, down_c, kinematic_c, n_conn, real_mask
    )

    # Every edge must start at a block some other edge ends at, so a polymer
    # edge is split wherever a chemical edge leaves from its middle.
    branch_blocks = {parent_res for parent_res, _, _ in chem_parent.values()}

    result = []
    jump_idx = 0
    for ci, (start, end) in enumerate(chains):
        if ci in chem_parent:
            parent_res, parent_conn, entry = chem_parent[ci]
            result.append([int(EdgeType.chemical), parent_res, entry, parent_conn])
        else:
            entry = start
            prev = start - 1
            if prev >= 0 and bti_p[prev] >= 0 and chain_id_p[prev] == chain_id_p[start]:
                # Only true jumps are numbered; a root jump is identified by
                # its downstream block.
                result.append([int(EdgeType.jump), prev, start, jump_idx])
                jump_idx += 1
            else:
                result.append([int(EdgeType.root_jump), -1, start, -1])
        # polymer edges run outward from the entry residue in both directions
        for run_end in (start, end):
            if entry == run_end:
                continue
            step = 1 if entry < run_end else -1
            a = entry
            for b in range(entry + step, run_end + step, step):
                if b in branch_blocks and b != run_end:
                    result.append([int(EdgeType.polymer), a, b, -1])
                    a = b
            result.append([int(EdgeType.polymer), a, run_end, -1])
    return result


def _chemical_spanning_forest(
    chains, poly_succ, bti_p, irc_p, up_c, down_c, kinematic_c, n_conn, real_mask
):
    """Which chemical bond, if any, builds each polymer chain.

    Chains are contracted to nodes and the kinematic non-polymer bonds between
    them are spanned breadth first from each component's lowest-index chain.
    A bond reaching a chain already visited would close a cycle and is
    dropped.

    Returns a map from chain index to (parent residue, connection on it, the
    residue it builds).
    """
    chain_of = np.full(len(real_mask), -1, dtype=np.int64)
    for ci, (start, end) in enumerate(chains):
        cur = start
        chain_of[cur] = ci
        while cur != end:
            cur = int(poly_succ[cur])
            chain_of[cur] = ci

    incident = [[] for _ in chains]
    for r in np.where(real_mask)[0]:
        r = int(r)
        bt = int(bti_p[r])
        polymer = {int(up_c[bt]), int(down_c[bt])}
        for c in range(int(n_conn[bt])):
            if c in polymer or not kinematic_c[bt, c]:
                continue
            partner = int(irc_p[r, c, 0])
            if partner < 0 or not real_mask[partner]:
                continue
            incident[chain_of[r]].append((r, c, partner))
    for bonds in incident:
        bonds.sort()

    chem_parent = {}
    seen = np.zeros(len(chains), dtype=bool)
    for ci in range(len(chains)):
        if seen[ci]:
            continue
        seen[ci] = True
        queue = [ci]
        while queue:
            cur = queue.pop(0)
            for r, c, partner in incident[cur]:
                child = int(chain_of[partner])
                if seen[child]:
                    continue
                seen[child] = True
                chem_parent[child] = (r, c, partner)
                queue.append(child)
    return chem_parent


# ---------------------------------------------------------------------------
# Atom tree inside one block
# ---------------------------------------------------------------------------


def _bond_csgraph(bonds, weight, n_atoms):
    weights = np.full(bonds.shape[0], weight, dtype=np.float32)
    return sparse.csr_matrix((weights, (bonds[:, 0], bonds[:, 1])), shape=(n_atoms, n_atoms))


def _tree_bond_indices(bt):
    """The block type's bonds plus one tree-only edge into each unbonded fragment.

    A block type may hold several molecules, such as a ligand and a
    counter-ion. Its icoors place each further fragment from an atom of
    another; that pair is the edge the kinematic tree follows.
    """
    bonds = np.asarray(bt.bond_indices, dtype=np.int64).reshape(-1, 2)

    def components(edges):
        graph = sparse.csr_matrix(
            (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
            shape=(bt.n_atoms, bt.n_atoms),
        )
        return csgraph.connected_components(graph, directed=False)

    n_fragments, fragment = components(bonds)
    if n_fragments == 1:
        return bonds
    joins = []
    for i in range(bt.n_atoms):
        parent_icoor = bt.icoors_ancestors[bt.at_to_icoor_ind[i], 0]
        parent = bt.atom_to_idx.get(bt.icoors[parent_icoor].name)
        if parent is not None and fragment[parent] != fragment[i]:
            joins += [(i, parent), (parent, i)]
    edges = np.concatenate([bonds, np.array(joins, dtype=np.int64).reshape(-1, 2)])
    if components(edges)[0] != 1:
        raise ValueError(
            f"{bt.name}: its atoms form {n_fragments} unbonded fragments and its "
            "icoors do not place each one from another, so no kinematic tree "
            "reaches them all"
        )
    return edges


def _block_tree(bt, entry_atom: int) -> np.ndarray:
    """Parent of each atom of ``bt`` in the tree rooted at ``entry_atom``.

    The tree is a spanning tree of the bond graph in which the central bond
    of every named torsion is preferred, so that a ring is never cut at a
    bond a torsion turns about. The entry atom's own entry is negative.
    """
    tor_bonds = np.array(
        [
            (uaids[1][0], uaids[2][0])
            for uaids in bt.torsion_to_uaids.values()
            if uaids[1][0] >= 0 and uaids[2][0] >= 0
        ],
        dtype=np.int64,
    ).reshape(-1, 2)
    graph = _bond_csgraph(_tree_bond_indices(bt), -1, bt.n_atoms) + _bond_csgraph(
        tor_bonds, -0.125, bt.n_atoms
    )
    spanning_tree = csgraph.minimum_spanning_tree(graph.tocsr())
    _, preds = csgraph.breadth_first_order(
        spanning_tree, entry_atom, directed=False, return_predecessors=True
    )
    return preds


# ---------------------------------------------------------------------------
# FoldForest
# ---------------------------------------------------------------------------


@pytree_dataclass
@attrs.define(frozen=True, slots=False)
class FoldForest:
    """The fold trees of the poses in a :class:`PoseStack`.

    An edge is ``(type, start, end, index)``. ``type`` is an
    :class:`EdgeType`. A polymer edge spans a contiguous run of blocks, each
    joined to the next through its up and down connections. A jump edge joins
    any two blocks and carries a jump index, unique and ascending from 0. A
    root-jump edge joins the virtual root at the origin to its ``end`` block;
    its ``start`` and ``index`` are -1. A chemical edge joins two blocks
    through one non-polymeric bond and stores, in ``index``, the connection on
    its start block that leads to its end block.

    Fields:
        edges: ``int32[n_poses, max_n_edges, 4]``, unused rows filled with -1.
        n_edges: ``int32[n_poses]``.
    """

    edges: Array
    n_edges: Array

    @property
    def n_poses(self) -> int:
        return int(self.edges.shape[0])

    @property
    def max_n_edges(self) -> int:
        return int(self.edges.shape[1])

    @classmethod
    def reasonable_fold_forest(cls, pose_stack: Any) -> "FoldForest":
        """A fold forest for each pose from its backbone connectivity.

        Each chain is rooted with a root jump to its first residue. A gap
        inside a chain becomes a jump from the residue before the gap to the
        residue after it. A cyclic polymer is broken at the bond entering its
        lowest-index residue. Every remaining kinematic connection becomes a
        chemical edge, except one that would close a cycle.

        Chains are told apart by ``pose_stack.pdb_info.chain_labels``. Without it
        every polymer segment counts as its own chain and gets a root jump.
        """
        irc = np.asarray(pose_stack.inter_residue_connections, dtype=np.int64)
        bti = np.asarray(pose_stack.block_type_ind, dtype=np.int64)
        pbt = pose_stack.packed_block_types
        up_c, down_c = _pbt_up_down_conn_arrays(pbt)
        n_conn = np.asarray(pbt.n_conn, dtype=np.int64)
        kinematic_c = np.zeros((pbt.n_types, pbt.max_n_conn), dtype=bool)
        for i, bt in enumerate(pbt.active_block_types):
            for ind, conn in enumerate(bt.connections):
                # Connections without the flag are treated as non-kinematic,
                # so that a disulfide is never mistaken for a branch.
                kinematic_c[i, ind] = getattr(conn, "kinematic", False)

        pdb_info = getattr(pose_stack, "pdb_info", None)
        chain_labels = getattr(pdb_info, "chain_labels", None)
        n_poses, n_blocks = bti.shape

        def chain_id(p):
            if chain_labels is None:
                return np.arange(n_blocks)
            labels = list(chain_labels[p])
            return np.array(labels + [None] * (n_blocks - len(labels)), dtype=object)

        all_pose_edges = [
            _build_pose_fold_forest(bti[p], irc[p], up_c, down_c, kinematic_c, n_conn, chain_id(p))
            for p in range(n_poses)
        ]
        max_n_edges = max((len(e) for e in all_pose_edges), default=1)
        edges = np.full((n_poses, max_n_edges, 4), -1, dtype=np.int64)
        for p, edges_p in enumerate(all_pose_edges):
            if edges_p:
                edges[p, : len(edges_p)] = edges_p
        return cls.from_edges(edges)

    @classmethod
    def from_edges(cls, edges: Any) -> "FoldForest":
        """Construct a fold forest from a padded ``[pose, edge, 4]`` edge array.

        Unused entries have -1 in their edge-type column.
        """
        edges = np.asarray(edges, dtype=np.int64)
        return cls(
            edges=as_jnp(edges, dtype=jnp.int32),
            n_edges=as_jnp(np.sum(edges[:, :, 0] != -1, axis=1), dtype=jnp.int32),
        )

    # ---------------- validation ----------------

    def validate(self, n_blocks_per_pose: Optional[Any] = None) -> None:
        """Check fold-forest integrity.

        Raises
        ------
        ValueError
            If any pose's fold forest contains out-of-range blocks,
            cycles, unreachable blocks, or malformed jump indices.

        Parameters
        ----------
        n_blocks_per_pose:
            Optional ``[n_poses]`` array of per-pose block counts. If
            ``None``, inferred from the largest block index appearing in
            any edge (which is only safe when there are no padding blocks
            beyond the last referenced block).
        """
        edges = np.asarray(self.edges, dtype=np.int64)
        n_poses, max_n_edges, _ = edges.shape

        if n_blocks_per_pose is None:
            # Fallback: use per-pose max referenced block + 1.
            nb = np.zeros(n_poses, dtype=np.int64)
            for p in range(n_poses):
                mx = -1
                for j in range(max_n_edges):
                    if edges[p, j, 0] == -1:
                        continue
                    mx = max(mx, int(edges[p, j, 1]), int(edges[p, j, 2]))
                nb[p] = mx + 1
            n_blocks = nb
        else:
            n_blocks = np.asarray(n_blocks_per_pose, dtype=np.int64).reshape(-1)

        errors: List[str] = []

        # -- Step 1: mark implicit polymer bonds, check out-of-range. --
        max_n_blocks = int(n_blocks.max()) if n_blocks.size else 0
        # connections[p, a, b] counts polymer/jump edges landing at (a,b).
        connections = np.zeros(
            (n_poses, max(max_n_blocks, 1), max(max_n_blocks, 1)),
            dtype=np.int64,
        )

        for p in range(n_poses):
            for j in range(max_n_edges):
                row = edges[p, j]
                t = int(row[0])
                if t == -1:
                    continue
                s, e = int(row[1]), int(row[2])
                if t == int(EdgeType.root_jump):
                    # root-jump: start should be -1, end must be in range
                    if e >= n_blocks[p] or e < 0:
                        errors.append(
                            f"FOLD FOREST ERROR: Bad root-jump edge {j} "
                            f"in pose {p} gives end index {e} out of range; "
                            f"(n_blocks[{p}] = {n_blocks[p]})"
                        )
                    continue
                if s >= n_blocks[p] or s < 0:
                    errors.append(
                        f"FOLD FOREST ERROR: Bad edge {j} in pose {p} "
                        f"gives start index {s} out of range; "
                        f"(n_blocks[{p}] = {n_blocks[p]})"
                    )
                if e >= n_blocks[p] or e < 0:
                    errors.append(
                        f"FOLD FOREST ERROR: Bad edge {j} in pose {p} "
                        f"gives end index {e} out of range; "
                        f"(n_blocks[{p}] = {n_blocks[p]})"
                    )
                if errors:
                    continue
                if t == int(EdgeType.polymer):
                    increment = 1 if s < e else -1
                    for k in range(s, e, increment):
                        connections[p, k, k + increment] += 1

        if errors:
            raise ValueError("\n".join(errors))

        # -- Step 2: absorb jump/chemical edges, collect roots. --
        roots = np.full((n_poses, max(max_n_edges, 1)), -1, dtype=np.int64)
        n_roots = np.zeros(n_poses, dtype=np.int64)
        for p in range(n_poses):
            for j in range(max_n_edges):
                row = edges[p, j]
                t = int(row[0])
                if t == int(EdgeType.jump) or t == int(EdgeType.chemical):
                    r1, r2 = int(row[1]), int(row[2])
                    if 0 <= r1 < max_n_blocks and 0 <= r2 < max_n_blocks:
                        connections[p, r1, r2] += 1
                elif t == int(EdgeType.root_jump):
                    r2 = int(row[2])
                    roots[p, n_roots[p]] = r2
                    n_roots[p] += 1

        # -- Step 3: BFS each forest. --
        for p in range(n_poses):
            nb_p = int(n_blocks[p])
            color = np.zeros(max(max_n_blocks, 1), dtype=np.int64)
            queue: List[int] = []
            for j in range(int(n_roots[p])):
                r = int(roots[p, j])
                if r < 0:
                    break
                if color[r] == 1:
                    errors.append(
                        f"FOLD FOREST ERROR: Cycle detected in pose {p} "
                        f"at block {r} (duplicate root)"
                    )
                    break
                queue.append(r)
                color[r] = 1
            found_cycle = False
            while queue and not found_cycle:
                focused = queue.pop(0)
                for j in range(max_n_blocks):
                    c = int(connections[p, focused, j])
                    if c == 0:
                        continue
                    if c > 1 or color[j] == 1:
                        errors.append(f"FOLD FOREST ERROR: Cycle detected in pose {p} at block {j}")
                        found_cycle = True
                        break
                    color[j] = 1
                    queue.append(j)
            for j in range(nb_p):
                if color[j] != 1:
                    errors.append(f"FOLD FOREST ERROR: Block {j} unreachable in pose {p}")

        # -- Step 4: jumps numbered contiguously from 0, no repeats. --
        for p in range(n_poses):
            seen: dict = {}
            n_jumps = 0
            for j in range(max_n_edges):
                row = edges[p, j]
                if int(row[0]) != int(EdgeType.jump):
                    continue
                n_jumps += 1
                idx = int(row[3])
                if idx < 0 or idx >= max_n_edges:
                    errors.append(
                        f"FOLD FOREST ERROR: Jump [p={row[0]}, s={row[1]}, "
                        f"e={row[2]}, ind={row[3]}] in pose {p} has "
                        f"negative jump index"
                        if idx < 0
                        else f"FOLD FOREST ERROR: Jump edge {j} in pose {p} "
                        f"has out-of-range jump index {idx}"
                    )
                    continue
                if idx in seen:
                    errors.append(
                        f"FOLD FOREST ERROR: Jump [p={row[0]}, s={row[1]}, "
                        f"e={row[2]}, ind={row[3]}] in pose {p} has "
                        f"repeated jump index with edge {seen[idx]}"
                    )
                    continue
                seen[idx] = j
            # Ensure indices are 0..n_jumps-1 (contiguous).
            for idx in seen:
                if idx >= n_jumps:
                    errors.append(
                        f"FOLD FOREST ERROR: Jump edge {seen[idx]} in "
                        f"pose {p} has a non-contiguous-starting-at-0 "
                        f"jump index (n jumps total: {n_jumps})"
                    )

        if errors:
            raise ValueError("\n".join(errors))

    # ---------------- kinforest construction ----------------

    def kinematic_data(self, pose_stack: Any):
        """Build the atom-level kinematic forest and its bookkeeping.

        Returns:
            forest: the :class:`KinForest`; node 0 is the root.
            keep_dof_fixed: ``bool[n_nodes, 9]`` degrees of freedom that
                duplicate a jump's and must never be minimized.
            atom_for_jump: ``int32[n_poses, max_n_jumps, 2]`` block and atom
                of the node carrying each numbered jump, -1 where absent.
            atom_for_root_jump: ``int32[n_poses, max_n_blocks]`` atom carrying
                the root jump of each root-jump block, -1 elsewhere.
        """
        from jtmol.kinematics.datatypes import BondDOFTypes, KinForest, NodeType

        edges = np.asarray(self.edges, dtype=np.int64)
        bti = np.asarray(pose_stack.block_type_ind, dtype=np.int64)
        bco = np.asarray(pose_stack.block_coord_offset, dtype=np.int64)
        irc = np.asarray(pose_stack.inter_residue_connections, dtype=np.int64)
        block_types = pose_stack.packed_block_types.active_block_types
        n_poses, n_blocks = bti.shape
        max_n_atoms = int(pose_stack.max_n_atoms_per_pose)

        # Tree over pose atoms, addressed by their index into the flattened
        # coordinates. -1: child of the root. -2: not part of the forest.
        parent_id = np.full(n_poses * max_n_atoms, -2, dtype=np.int64)
        jump_id = np.zeros(n_poses * max_n_atoms, dtype=bool)
        n_jumps = int((edges[:, :, 0] == EdgeType.jump).sum(axis=1).max(initial=0))
        atom_for_jump = np.full((n_poses, max(n_jumps, 1), 2), -1, dtype=np.int32)
        atom_for_root_jump = np.full((n_poses, n_blocks), -1, dtype=np.int32)
        trees: dict = {}

        def atom_id(p, b, atom):
            return p * max_n_atoms + int(bco[p, b]) + int(atom)

        def conn_atom(p, b, conn):
            return int(block_types[bti[p, b]].ordered_connection_atoms[conn])

        def jump_atom(p, b):
            return int(block_types[bti[p, b]].default_jump_connection_atom_index)

        def place(p, b, entry, entry_parent, is_jump=False):
            """Hang block ``b``, entered at atom ``entry``, below ``entry_parent``."""
            if bti[p, b] < 0 or parent_id[atom_id(p, b, entry)] != -2:
                raise ValueError(
                    f"fold forest reaches block {b} of pose {p} twice, or it is not a real block"
                )
            key = (int(bti[p, b]), entry)
            if key not in trees:
                trees[key] = _block_tree(block_types[key[0]], entry)
            preds = trees[key]
            first = atom_id(p, b, 0)
            parent_id[first : first + len(preds)] = first + preds
            parent_id[first + entry] = entry_parent
            jump_id[first + entry] = is_jump

        for p in range(n_poses):
            for kind, start, end, index in edges[p]:
                if kind == EdgeType.root_jump:
                    place(p, end, jump_atom(p, end), -1, is_jump=True)
                    atom_for_root_jump[p, end] = jump_atom(p, end)
                elif kind == EdgeType.jump:
                    above = atom_id(p, start, jump_atom(p, start))
                    place(p, end, jump_atom(p, end), above, is_jump=True)
                    atom_for_jump[p, index] = (end, jump_atom(p, end))
                elif kind == EdgeType.polymer:
                    step = 1 if start < end else -1
                    for b in range(start + step, end + step, step):
                        bt, bt_prev = block_types[bti[p, b]], block_types[bti[p, b - step]]
                        if step == 1:
                            enter, leave = bt.down_connection_ind, bt_prev.up_connection_ind
                        else:
                            enter, leave = bt.up_connection_ind, bt_prev.down_connection_ind
                        above = atom_id(p, b - step, conn_atom(p, b - step, leave))
                        place(p, b, conn_atom(p, b, enter), above)
                elif kind == EdgeType.chemical:
                    partner, partner_conn = irc[p, start, index]
                    if partner != end:
                        raise ValueError(
                            f"chemical edge {start}->{end} of pose {p}: connection "
                            f"{index} of block {start} leads to block {partner}"
                        )
                    above = atom_id(p, start, conn_atom(p, start, index))
                    place(p, end, conn_atom(p, end, partner_conn), above)
            unreached = [
                b for b in range(n_blocks) if bti[p, b] >= 0 and parent_id[atom_id(p, b, 0)] == -2
            ]
            if unreached:
                raise ValueError(f"fold forest does not reach blocks {unreached} of pose {p}")

        # Number the nodes breadth first with siblings in atom order.
        # Plain Python loops over atoms; this is the setup of the kinforest.
        ids = np.nonzero(parent_id != -2)[0]
        children_by_id: dict = {-1: []}
        for i in ids:
            children_by_id.setdefault(int(parent_id[i]), []).append(int(i))
        order = [-1]
        for i in order:
            order.extend(children_by_id.get(i, ()))
        node_of = {atom: node for node, atom in enumerate(order)}
        n_nodes = len(order)
        node_id = np.asarray(order, dtype=np.int64)
        parent = np.zeros(n_nodes, dtype=np.int64)
        parent[1:] = [node_of[int(parent_id[i])] for i in order[1:]]
        is_jump = np.zeros(n_nodes, dtype=bool)
        is_jump[1:] = jump_id[node_id[1:]]
        children = [[node_of[c] for c in children_by_id.get(i, ())] for i in order]

        # Frames: a bonded atom is oriented by itself, its parent and its
        # grandparent. A jump atom has no bonded ancestors, so it and its
        # children are oriented by two of its descendants, c1 and c2.
        frame_x = np.arange(n_nodes)
        frame_y = parent.copy()
        frame_z = parent[parent]

        def bonded_children(i):
            return [c for c in children[i] if not is_jump[c]]

        def stub_atoms(jump):
            while True:
                kids = bonded_children(jump)
                grand = bonded_children(kids[0]) if kids else []
                if grand:
                    return kids[0], grand[0]
                if len(kids) > 1:
                    return kids[0], kids[1]
                if parent[jump] == jump:
                    return -1, -1  # a lone atom, such as a metal ion
                jump = parent[jump]

        for i in np.nonzero(is_jump)[0]:
            kids = bonded_children(i)
            own_stub = len(kids) > 1 or (len(kids) == 1 and bonded_children(kids[0]))
            if parent[i] == 0 or own_stub:
                c1, c2 = stub_atoms(i)
                if c1 < 0:
                    continue
                frame_x[i], frame_y[i], frame_z[i] = c1, i, c2
                frame_x[c1], frame_y[c1], frame_z[c1] = c1, i, c2
                for child in kids:
                    if child != c1:
                        frame_x[child], frame_y[child], frame_z[child] = child, i, c1
            else:
                c1, c2 = stub_atoms(parent[i])
                if c1 < 0:
                    continue
                frame_x[i], frame_y[i], frame_z[i] = c1, i, c2
                for child in kids:
                    frame_x[child], frame_y[child], frame_z[child] = c1, i, c2

        # Degrees of freedom of the atoms that define a jump's frame repeat
        # the jump's own rotation and stay fixed.
        phi_p, theta, phi_c = BondDOFTypes.phi_p, BondDOFTypes.theta, BondDOFTypes.phi_c
        keep = np.zeros((n_nodes, 9), dtype=bool)
        keep[is_jump, 6:] = True
        for atom in range(1, n_nodes):
            if is_jump[atom]:
                continue
            above = parent[atom]
            if is_jump[above]:
                if frame_y[above] == atom:
                    keep[atom, [theta, phi_p]] = True
                elif frame_z[above] == atom:
                    keep[atom, phi_p] = True
            elif is_jump[parent[above]] and frame_z[parent[above]] == atom:
                keep[above, phi_c] = True
                keep[atom, phi_p] = True

        doftype = np.where(is_jump, int(NodeType.jump), int(NodeType.bond))
        doftype[0] = int(NodeType.root)
        forest = KinForest(
            id=as_jnp(node_id, dtype=jnp.int32),
            doftype=as_jnp(doftype, dtype=jnp.int32),
            parent=as_jnp(parent, dtype=jnp.int32),
            frame_x=as_jnp(frame_x, dtype=jnp.int32),
            frame_y=as_jnp(frame_y, dtype=jnp.int32),
            frame_z=as_jnp(frame_z, dtype=jnp.int32),
        )
        return forest, keep, atom_for_jump, atom_for_root_jump


__all__ = ["EdgeType", "FoldForest"]
