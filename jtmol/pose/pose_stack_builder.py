"""PoseStackBuilder - helpers to construct a ``PoseStack`` from higher-level inputs.

Upstream reference: ``tmol/pose/pose_stack_builder.py``. This module bridges
**numpy arrays of block-type indices / coordinates** into a
:class:`jtmol.pose.pose_stack.PoseStack`.

Entry points:

- :meth:`PoseStackBuilder.from_block_types_and_coords` - packs a list of
  poses, each given as a block-type array and a flat coordinate array. Chain
  adjacency gives the peptide-bond ``inter_residue_connections``; disulfides,
  cyclic closures and other covalent bonds are wired from the optional
  arguments. ``inter_block_bondsep`` is the shortest path through the
  resulting connection graph, clamped to ``MAX_SIG_BOND_SEPARATION`` (6).
- :meth:`PoseStackBuilder.from_block_type_names` - a zero-coordinate stack
  from per-pose block type names.
- :meth:`PoseStackBuilder.from_poses` - concatenates pose stacks of different
  sizes into one padded stack.

The builders work in numpy and cast to ``jax.numpy`` only when assembling the
final ``PoseStack``, which keeps array creation out of a traced graph.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import attrs
import numpy as np

from jtmol.chemical.constants import MAX_SIG_BOND_SEPARATION
from jtmol.types import as_jnp


def _as_np_int(arr, dtype=np.int32) -> np.ndarray:
    """Coerce input to a contiguous numpy array of the given int dtype."""
    a = np.asarray(arr)
    if a.dtype != dtype:
        a = a.astype(dtype)
    return np.ascontiguousarray(a)


class PoseStackBuilder:
    """Static namespace of constructors for :class:`PoseStack`."""

    # ------------------------------------------------------------------
    # Primary builder
    # ------------------------------------------------------------------
    @classmethod
    def from_block_types_and_coords(
        cls,
        pbt: Any,
        block_type_inds_per_pose: Sequence[np.ndarray],
        coords_per_pose: Sequence[np.ndarray],
        chain_id_per_pose: Sequence[Sequence[Any]],
        res_num_per_pose: Sequence[Sequence[int]],
        disulfide_pairs_per_pose: Optional[Sequence[Sequence[Tuple[int, int]]]] = None,
        res_not_connected_per_pose: Optional[Sequence[np.ndarray]] = None,
        cyclic_closures_per_pose: Optional[Sequence[Sequence[Tuple[int, int]]]] = None,
        covalent_bonds_per_pose: Optional[Sequence[Sequence[tuple]]] = None,
        extra_connections_per_pose: Optional[Sequence[Sequence[Tuple[int, int, int, int]]]] = None,
    ) -> Any:
        """Build a :class:`PoseStack` from per-pose numpy arrays.

        ``covalent_bonds_per_pose`` lists, per pose, bonds between residues
        that are neither polymer bonds nor disulfides, as ``(block_i,
        atom_name_i, block_j, atom_name_j)``. Each end is wired to the
        ``conj_`` connection its block type has at that atom.

        Parameters
        ----------
        pbt :
            A ``PackedBlockTypes``-like object with at least ``n_atoms``,
            ``max_n_atoms``, and ``max_n_conn`` attributes populated.
        block_type_inds_per_pose :
            List of length ``n_poses``. Each element is a 1D ``int`` numpy
            array of length ``n_blocks_this_pose`` giving the block-type
            index within ``pbt`` for each residue. Values < 0 are treated
            as padding and ignored.
        coords_per_pose :
            List of length ``n_poses``. Each element is a
            ``(n_atoms_this_pose, 3)`` numpy array. ``n_atoms_this_pose``
            must equal the sum of ``pbt.n_atoms[block_type_inds_per_pose[p]]``
            over non-padding blocks.
        chain_id_per_pose :
            List of length ``n_poses``. Each element is a sequence of
            length ``n_blocks_this_pose`` containing chain IDs (anything
            hashable; typically a ``str`` like ``"A"`` or an ``int``).
            These give both the integer ``PoseStack.chain_id`` and the
            ``PDBInfo.chain_labels`` strings.
        res_num_per_pose :
            List of length ``n_poses``. Each element is a sequence of
            length ``n_blocks_this_pose`` of integer residue numbers for
            the ``PDBInfo`` record.
        res_not_connected_per_pose :
            Optional; per pose a ``bool[n_blocks, 2]`` array. ``[i, 0]``
            leaves residue ``i`` unbonded to the residue before it and
            ``[i, 1]`` to the residue after it, for a gap inside one chain.
        cyclic_closures_per_pose :
            Optional; per pose, ``(up_res, down_res)`` pairs. The up
            connection of ``up_res`` is bonded to the down connection of
            ``down_res``, closing a head-to-tail cycle.
        extra_connections_per_pose :
            Optional; per pose, ``(res, conn, res, conn)`` rows. Each bonds
            the named connection of one residue to that of another, as a
            metal's site to its donor atom.

        Returns
        -------
        PoseStack
            A ``PoseStack`` with the ``inter_residue_connections`` and
            ``inter_block_bondsep`` tensors filled in from the connection
            graph described in the module docstring.
        """
        # Imported here, which keeps the module-level imports to attrs and
        # numpy.
        import jax.numpy as jnp

        from jtmol.pose.pose_stack import PoseStack
        from jtmol.pose.pdb_info import PDBInfo

        n_poses = len(block_type_inds_per_pose)
        if n_poses == 0:
            raise ValueError("from_block_types_and_coords: got zero poses")

        # Normalise inputs to numpy early.
        block_type_inds_per_pose = [_as_np_int(bti) for bti in block_type_inds_per_pose]
        coords_per_pose = [np.asarray(c, dtype=np.float32) for c in coords_per_pose]

        n_blocks_per_pose = np.asarray(
            [len(bti) for bti in block_type_inds_per_pose], dtype=np.int32
        )
        max_n_blocks = int(n_blocks_per_pose.max()) if n_poses > 0 else 0

        n_atoms_per_bt = np.asarray(pbt.n_atoms, dtype=np.int32)
        # Polymeric residues need at least 2 connection slots (down, up).
        max_n_conn = max(pbt.max_n_conn, 2)

        # ------------------------------------------------------------------
        # Allocate output arrays (numpy here, cast to jax at the end).
        # ------------------------------------------------------------------
        block_type_ind = np.full((n_poses, max_n_blocks), -1, dtype=np.int32)

        # Sum up atom counts to pack coords into an
        # [n_poses, max_n_atoms_per_pose, 3] slab.
        n_atoms_per_block = np.zeros((n_poses, max_n_blocks), dtype=np.int32)
        for p, bti in enumerate(block_type_inds_per_pose):
            n_b = len(bti)
            block_type_ind[p, :n_b] = bti
            real_mask = bti >= 0
            safe = np.where(real_mask, bti, 0)
            counts = n_atoms_per_bt[safe]
            counts = np.where(real_mask, counts, 0)
            n_atoms_per_block[p, :n_b] = counts

        # exclusive cumsum along the block axis = start offsets
        cumsum = np.cumsum(n_atoms_per_block, axis=1, dtype=np.int32)
        block_coord_offset = cumsum - n_atoms_per_block
        total_atoms_per_pose = (
            cumsum[:, -1] if max_n_blocks > 0 else np.zeros((n_poses,), dtype=np.int32)
        )
        max_n_atoms_per_pose = int(total_atoms_per_pose.max()) if n_poses > 0 else 0

        # Pack coords.
        coords = np.zeros((n_poses, max_n_atoms_per_pose, 3), dtype=np.float32)
        for p, c in enumerate(coords_per_pose):
            expected = int(total_atoms_per_pose[p])
            if c.shape[0] != expected:
                raise ValueError(
                    f"coords_per_pose[{p}] has shape {c.shape} but the sum of "
                    f"pbt.n_atoms over its block_type_inds is {expected}."
                )
            if c.shape[0] > 0:
                coords[p, : c.shape[0]] = c

        # ------------------------------------------------------------------
        # chain_id (integer) - remap per-pose chain labels to 0..k-1.
        # The remap is per pose, so pose A's "A" and pose B's "A" may
        # independently be chain 0 without implying they're the same
        # physical chain.
        # ------------------------------------------------------------------
        chain_id_int = np.full((n_poses, max_n_blocks), -1, dtype=np.int32)
        chain_labels_per_pose: List[List[str]] = []
        for p in range(n_poses):
            labels = list(chain_id_per_pose[p])
            if len(labels) != n_blocks_per_pose[p]:
                raise ValueError(
                    f"chain_id_per_pose[{p}] has len {len(labels)} but "
                    f"expected {n_blocks_per_pose[p]} matching the block "
                    f"count."
                )
            seen: dict = {}
            int_labels = np.full((n_blocks_per_pose[p],), -1, dtype=np.int32)
            for i, lab in enumerate(labels):
                if block_type_ind[p, i] < 0:
                    continue
                if lab not in seen:
                    seen[lab] = len(seen)
                int_labels[i] = seen[lab]
            chain_id_int[p, : n_blocks_per_pose[p]] = int_labels
            chain_labels_per_pose.append([str(x) for x in labels])

        # ------------------------------------------------------------------
        # inter_residue_connections
        #
        # Shape: [n_poses, max_n_blocks, max_n_conn, 2]
        # Last-dim: (other_block, other_conn). Sentinel -1 means "no
        # connection here".
        #
        # Rule: for every pair of consecutive residues in the same chain
        # with increasing residue numbers, wire the earlier residue's
        # "up" connection to the later residue's "down" connection (and
        # vice versa). Per-block-type connection indices are looked up
        # dynamically: a base residue has ``down`` at slot 0 and
        # ``up`` at slot 1, but an ``:nterm`` variant only has ``up``
        # (which then becomes slot 0), etc.
        # ------------------------------------------------------------------
        inter_residue_connections = np.full(
            (n_poses, max_n_blocks, max_n_conn, 2), -1, dtype=np.int32
        )

        abt_lookup = pbt.active_block_types

        def _up_down_for_bt(bt_ind: int) -> Tuple[int, int]:
            # -1 where the block type has no such connection (a terminus,
            # an ion, a free ligand).
            bt = abt_lookup[bt_ind]
            return bt.down_connection_ind, bt.up_connection_ind

        for p in range(n_poses):
            nb_p = int(n_blocks_per_pose[p])
            if nb_p == 0:
                continue

            chain_p = chain_id_int[p, :nb_p]
            bti_p = block_type_ind[p, :nb_p]

            # Scan consecutive block slots. If two real residues share a
            # chain, they are "directly connected" by a peptide bond.
            #
            # A gap in residue numbering alone does not break the bond.
            # Only a chain change or a ``res_not_connected`` flag does,
            # as in upstream's ``determine_chain_ending_status``.
            for i in range(nb_p - 1):
                j = i + 1
                if bti_p[i] < 0 or bti_p[j] < 0:
                    continue
                if chain_p[i] != chain_p[j] or chain_p[i] < 0:
                    continue
                if res_not_connected_per_pose is not None:
                    nc = res_not_connected_per_pose[p]
                    if nc[i][1] or nc[j][0]:
                        continue
                _, up_i = _up_down_for_bt(int(bti_p[i]))
                down_j, _ = _up_down_for_bt(int(bti_p[j]))
                if up_i < 0 or down_j < 0:
                    # One side is a terminal variant with no matching
                    # connection -- skip the wiring.
                    continue
                inter_residue_connections[p, i, up_i, 0] = j
                inter_residue_connections[p, i, up_i, 1] = down_j
                inter_residue_connections[p, j, down_j, 0] = i
                inter_residue_connections[p, j, down_j, 1] = up_i
            for i, j in (cyclic_closures_per_pose or [()] * n_poses)[p]:
                _, up_i = _up_down_for_bt(int(bti_p[i]))
                down_j, _ = _up_down_for_bt(int(bti_p[j]))
                inter_residue_connections[p, i, up_i] = (j, down_j)
                inter_residue_connections[p, j, down_j] = (i, up_i)

        # ------------------------------------------------------------------
        # Disulfide-bond inter-residue connections (CYD-SG to CYD-SG).
        #
        # The peptide-bond wiring above hits ``down`` / ``up`` connection
        # slots; CYD additionally carries a ``dslf`` connection on its
        # SG atom (slot index 2 for mid-chain CYD, 1 for terminal CYD
        # variants). When the caller passes ``disulfide_pairs_per_pose``
        # each (i, j) pair is wired so cart-bonded sees the SG-SG bond
        # and bondsep counts it as one chemical bond (not "infinity").
        # ------------------------------------------------------------------
        def _dslf_conn_for_bt(bt_ind: int) -> int:
            """The ``dslf`` connection index of a block type, or -1."""
            return abt_lookup[bt_ind].connection_to_cidx.get("dslf", -1)

        for p in range(n_poses):
            if disulfide_pairs_per_pose is None:
                continue
            pairs = disulfide_pairs_per_pose[p] if p < len(disulfide_pairs_per_pose) else ()
            nb_p = int(n_blocks_per_pose[p])
            for i, j in pairs:
                if i < 0 or j < 0 or i >= nb_p or j >= nb_p:
                    continue
                bt_i = int(block_type_ind[p, i])
                bt_j = int(block_type_ind[p, j])
                if bt_i < 0 or bt_j < 0:
                    continue
                dslf_i = _dslf_conn_for_bt(bt_i)
                dslf_j = _dslf_conn_for_bt(bt_j)
                if dslf_i < 0 or dslf_j < 0:
                    # One of the two CYDs doesn't carry a dslf
                    # connection slot - would happen if the variant
                    # promotion fell back to vanilla CYS. Skip the
                    # wiring; cart-bonded will still see a long SG-SG
                    # "non-bond" distance, but at least the
                    # peptide-backbone is intact.
                    continue
                inter_residue_connections[p, i, dslf_i, 0] = j
                inter_residue_connections[p, i, dslf_i, 1] = dslf_j
                inter_residue_connections[p, j, dslf_j, 0] = i
                inter_residue_connections[p, j, dslf_j, 1] = dslf_i

        def _conj_conn_for_bt(bt_ind: int, atom_name: str) -> int:
            for k, c in enumerate(abt_lookup[bt_ind].connections):
                if c.name.startswith("conj_") and c.atom == atom_name:
                    return k
            return -1

        for p, bonds in enumerate(covalent_bonds_per_pose or ()):
            for i, atom_i, j, atom_j in bonds:
                conn_i = _conj_conn_for_bt(int(block_type_ind[p, i]), atom_i)
                conn_j = _conj_conn_for_bt(int(block_type_ind[p, j]), atom_j)
                if conn_i < 0 or conn_j < 0:
                    raise ValueError(
                        f"no connection for the bond between residue {i} {atom_i} "
                        f"and residue {j} {atom_j}"
                    )
                inter_residue_connections[p, i, conn_i] = (j, conn_j)
                inter_residue_connections[p, j, conn_j] = (i, conn_i)

        for p, rows in enumerate(extra_connections_per_pose or ()):
            for i, conn_i, j, conn_j in rows:
                inter_residue_connections[p, i, conn_i] = (j, conn_j)
                inter_residue_connections[p, j, conn_j] = (i, conn_i)

        inter_block_bondsep = cls._inter_block_bondsep_from_connections(
            pbt, block_type_ind, inter_residue_connections
        )

        pdb_info = PDBInfo.default(block_type_ind, chain_id_int, max_n_atoms_per_pose)
        for p in range(n_poses):
            nb_p = int(n_blocks_per_pose[p])
            pdb_info.chain_labels[p, :nb_p] = chain_labels_per_pose[p]
            pdb_info.residue_labels[p, :nb_p] = np.asarray(res_num_per_pose[p], dtype=np.int64)

        # ------------------------------------------------------------------
        # Cast to jax arrays and assemble the PoseStack.
        # ------------------------------------------------------------------
        block_coord_offset_j = as_jnp(np.asarray(block_coord_offset, dtype=np.int32))
        block_coord_offset64_j = as_jnp(np.asarray(block_coord_offset, dtype=np.int64))

        return PoseStack(
            packed_block_types=pbt,
            coords=jnp.asarray(coords, dtype=jnp.float32),
            block_coord_offset=block_coord_offset_j,
            block_coord_offset64=block_coord_offset64_j,
            inter_residue_connections=jnp.asarray(inter_residue_connections, dtype=jnp.int32),
            inter_block_bondsep=jnp.asarray(inter_block_bondsep, dtype=jnp.int32),
            block_type_ind=jnp.asarray(block_type_ind, dtype=jnp.int32),
            pdb_info=pdb_info,
            chain_id=jnp.asarray(chain_id_int, dtype=jnp.int32),
        )

    @staticmethod
    def _inter_block_bondsep_from_connections(
        pbt: Any, block_type_ind: np.ndarray, inter_residue_connections: np.ndarray
    ) -> np.ndarray:
        """Bond separations between the connection points of every block pair.

        ``int32[n_poses, max_n_blocks, max_n_blocks, max_n_conn, max_n_conn]``,
        from the block types' own connection-to-connection path lengths and
        the wired ``inter_residue_connections``.
        """
        block_type_ind = np.asarray(block_type_ind)
        inter_residue_connections = np.asarray(inter_residue_connections)
        n_poses, max_n_blocks, max_n_conn = inter_residue_connections.shape[:3]
        abt_lookup = pbt.active_block_types
        # ------------------------------------------------------------------
        # inter_block_bondsep
        #
        # Shape: [n_poses, max_n_blocks, max_n_blocks, max_n_conn, max_n_conn].
        # Encodes the bond separation between every pair of inter-residue
        # connection points across every pair of residues. Upstream
        # populates this via:
        #   1. intra-block conn-to-conn distance for the (k, k) diagonal
        #      from ``bt.intrares_path_distance[conn_atom_a, conn_atom_b]``
        #      (e.g. PRO down->up = 2, ALA down->up = 3),
        #   2. value 1 for directly-bonded conn pairs (peptide bonds, dslf),
        #   3. all-pairs-shortest-path (Floyd-Warshall) propagating sums of
        #      the above through the inter-residue connection graph.
        # Unused conn slots (above ``n_conn`` for a block type) stay at
        # MAX_SIG_BOND_SEPARATION (== 6). This mirrors upstream's
        # ``PoseStackBuilder._calculate_interblock_bondsep_from_connectivity_graph``,
        # which the count_pair scaling of fa_elec / fa_ljatr / etc. reads.
        # ------------------------------------------------------------------
        inter_block_bondsep = np.full(
            (n_poses, max_n_blocks, max_n_blocks, max_n_conn, max_n_conn),
            MAX_SIG_BOND_SEPARATION,
            dtype=np.int32,
        )

        # Per-block intra-block conn-to-conn distances, looked up from the
        # block type's ``intrares_path_distance`` (an [n_atoms, n_atoms]
        # bondsep matrix). Indexed by the *connection* slot index, which
        # maps to the underlying atom index via ``bt.connections[c].atom``.
        def _conn_atom_indices(bt: Any) -> List[int]:
            atom_to_idx = {a.name: i for i, a in enumerate(bt.atoms)}
            return [int(atom_to_idx.get(c.atom, -1)) for c in bt.connections]

        for p in range(n_poses):
            for k in range(max_n_blocks):
                bt_ind = int(block_type_ind[p, k])
                if bt_ind < 0:
                    continue
                bt = abt_lookup[bt_ind]
                conn_atoms_for_bt = _conn_atom_indices(bt)
                n_conn_bt = len(conn_atoms_for_bt)
                ipd_arr = np.asarray(bt.intrares_path_distance, dtype=np.int32)
                for ci in range(n_conn_bt):
                    ai = conn_atoms_for_bt[ci]
                    if ai < 0 or ai >= ipd_arr.shape[0]:
                        continue
                    for cj in range(n_conn_bt):
                        aj = conn_atoms_for_bt[cj]
                        if aj < 0 or aj >= ipd_arr.shape[1]:
                            continue
                        d = int(ipd_arr[ai, aj])
                        if d < 0 or d > MAX_SIG_BOND_SEPARATION:
                            d = MAX_SIG_BOND_SEPARATION
                        inter_block_bondsep[p, k, k, ci, cj] = d

        # A wired connection is one chemical bond: a polymer bond, a
        # disulfide, a covalent attachment or a cut between ligand fragments.
        for p, i, ci in zip(*np.nonzero(inter_residue_connections[..., 0] >= 0)):
            j, cj = inter_residue_connections[p, i, ci]
            inter_block_bondsep[p, i, j, ci, cj] = 1

        # All-pairs-shortest-path over the inter-residue connection graph
        # to propagate multi-hop bondseps. Each "node" is a (block, conn)
        # pair; the edge weight from (i, ca) to (j, cb) is the value already
        # written above. Floyd-Warshall runs on the flat (B * C)-sized
        # graph per pose, clamping to MAX_SIG_BOND_SEPARATION.
        if max_n_blocks > 0 and max_n_conn > 0:
            BC = max_n_blocks * max_n_conn
            for p in range(n_poses):
                # Flatten [B, B, C, C] to [B*C, B*C] for the APSP loop.
                # Mapping: pconn_index = block_index * max_n_conn + conn_index.
                flat = (
                    inter_block_bondsep[p]
                    .transpose(0, 2, 1, 3)  # [B, C, B, C]
                    .reshape(BC, BC)
                    .copy()
                )
                # Mark "unreal" pconn slots (above n_conn for a block, or
                # for padding blocks) so APSP doesn't route through them.
                # The diagonal tells them apart: real pconn slots
                # have flat[i, i] == 0 (set above), padding has 6.
                real_pconn = np.flatnonzero(flat.diagonal() == 0)
                # Floyd-Warshall over the real slots only: an ion's six site
                # connections widen every block's slot count.
                sub = flat[np.ix_(real_pconn, real_pconn)]
                for k_node in range(len(real_pconn)):
                    fk = sub[:, k_node : k_node + 1] + sub[k_node : k_node + 1, :]
                    np.minimum(sub, fk, out=sub)
                flat[np.ix_(real_pconn, real_pconn)] = sub
                np.minimum(flat, MAX_SIG_BOND_SEPARATION, out=flat)
                inter_block_bondsep[p] = flat.reshape(
                    max_n_blocks, max_n_conn, max_n_blocks, max_n_conn
                ).transpose(0, 2, 1, 3)

        return inter_block_bondsep

    @classmethod
    def from_block_type_names(
        cls,
        packed_block_types: Any,
        sequences: Sequence[Sequence[str]],
        chain_lengths: Sequence[Sequence[int]],
    ) -> Any:
        """Construct a zero-coordinate PoseStack from per-pose block type names.

        ``chain_lengths`` gives, per pose, the number of residues in each
        chain. A name may carry a disulfide as ``"CYD--dslf-label"``, where
        ``label`` pairs up the two partners. Upstream accepts any connection
        name in that position; ``dslf`` is the only non-polymer connection
        the residue types here have.
        """
        index = {bt.name: i for i, bt in enumerate(packed_block_types.active_block_types)}
        block_types, chains, numbers, disulfides = [], [], [], []
        for names, lengths in zip(sequences, chain_lengths):
            if sum(lengths) != len(names):
                raise ValueError("chain_lengths must sum to the number of residues")
            types, partners = [], {}
            for pos, name in enumerate(names):
                base, _, link = name.partition("--")
                if base not in index:
                    raise ValueError(f"unknown block type {base!r}")
                types.append(index[base])
                if link:
                    conn, _, label = link.partition("-")
                    if conn != "dslf":
                        raise ValueError(f"unsupported connection {conn!r} in {name!r}")
                    partners.setdefault(label, []).append(pos)
            if any(len(pair) != 2 for pair in partners.values()):
                raise ValueError("each connection label must appear exactly twice")
            block_types.append(np.asarray(types, dtype=np.int32))
            chains.append([chr(ord("A") + c) for c, n in enumerate(lengths) for _ in range(n)])
            numbers.append(list(range(1, len(names) + 1)))
            disulfides.append([tuple(pair) for pair in partners.values()])
        n_atoms = np.asarray(packed_block_types.n_atoms)
        return cls.from_block_types_and_coords(
            packed_block_types,
            block_types,
            [np.zeros((int(n_atoms[t].sum()), 3), dtype=np.float32) for t in block_types],
            chains,
            numbers,
            disulfide_pairs_per_pose=disulfides,
        )

    @classmethod
    def from_poses(cls, pose_stacks: Sequence[Any]) -> Any:
        """Concatenate pose stacks of different sizes into one padded stack.

        The counterpart of upstream's ``PoseStackBuilder.from_poses``. The
        inputs may hold different palettes of one parameter database, as a
        protein and a structure with a metal site do; the stack takes their
        union (:func:`~jtmol.pose.packed_block_types.union_palette`). Poses
        keep their own topology: padding blocks get type ``-1``, padding atoms
        sit at the origin and padding connections stay unconnected, so no
        energy term sees them.
        """
        import jax.numpy as jnp

        from jtmol.pose.pdb_info import PDBInfo
        from jtmol.pose.pose_stack import PoseStack

        from jtmol.pose.packed_block_types import union_palette

        pbt, new_type = union_palette([ps.packed_block_types for ps in pose_stacks])

        fields = [
            tuple(
                np.asarray(getattr(ps, name))
                for name in (
                    "coords",
                    "block_type_ind",
                    "block_coord_offset",
                    "inter_residue_connections",
                    "inter_block_bondsep",
                )
            )
            for ps in pose_stacks
        ]
        n_poses = sum(f[0].shape[0] for f in fields)
        n_atoms = max(f[0].shape[1] for f in fields)
        n_blocks = max(f[1].shape[1] for f in fields)
        n_conn = max(f[3].shape[2] for f in fields)

        coords = np.zeros((n_poses, n_atoms, 3), dtype=np.float32)
        block_type_ind = np.full((n_poses, n_blocks), -1, dtype=np.int32)
        block_coord_offset = np.zeros((n_poses, n_blocks), dtype=np.int32)
        connections = np.full((n_poses, n_blocks, n_conn, 2), -1, dtype=np.int32)
        bondsep = np.full(
            (n_poses, n_blocks, n_blocks, n_conn, n_conn),
            MAX_SIG_BOND_SEPARATION,
            dtype=np.int32,
        )
        row = 0
        for (xyz, bti, bco, irc, ibs), remap in zip(fields, new_type):
            p, a, b, c = xyz.shape[0], xyz.shape[1], bti.shape[1], irc.shape[2]
            rows = slice(row, row + p)
            coords[rows, :a] = xyz
            block_type_ind[rows, :b] = np.where(bti >= 0, remap[np.maximum(bti, 0)], -1)
            block_coord_offset[rows, :b] = bco
            connections[rows, :b, :c] = irc
            bondsep[rows, :b, :b, :c, :c] = ibs
            row += p

        # Chain ids and labels are carried when every input has them.
        chain_id = None
        if all(ps.chain_id is not None for ps in pose_stacks):
            chain_id = np.full((n_poses, n_blocks), -1, dtype=np.int32)
        pdb_info = None
        if chain_id is not None and all(ps.pdb_info is not None for ps in pose_stacks):
            pdb_info = PDBInfo.default(block_type_ind, chain_id, n_atoms)
        row = 0
        for ps in pose_stacks:
            p, b = ps.block_type_ind.shape
            rows = slice(row, row + p)
            row += p
            if chain_id is not None:
                chain_id[rows, :b] = np.asarray(ps.chain_id)
            if pdb_info is not None:
                for name, value in attrs.asdict(ps.pdb_info, recurse=False).items():
                    getattr(pdb_info, name)[rows, : value.shape[1]] = value

        return PoseStack(
            packed_block_types=pbt,
            coords=jnp.asarray(coords),
            block_coord_offset=jnp.asarray(block_coord_offset),
            block_coord_offset64=jnp.asarray(block_coord_offset, dtype=jnp.int64),
            inter_residue_connections=jnp.asarray(connections),
            inter_block_bondsep=jnp.asarray(bondsep),
            block_type_ind=jnp.asarray(block_type_ind),
            pdb_info=pdb_info,
            chain_id=None if chain_id is None else jnp.asarray(chain_id),
        )


__all__ = [
    "PoseStackBuilder",
    "MAX_SIG_BOND_SEPARATION",
]
