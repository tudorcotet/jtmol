"""Cartesian-bonded energy term (pure JAX).

Upstream reference: :mod:`tmol.score.cartbonded._cartbonded_energy_term` and
``potentials/cartbonded_pose_score.impl.hh``.

The ``cart_bonded`` family puts harmonic penalties on bond lengths, bond
angles and improper torsions, a cosine on proper torsions and a sum of three
cosines on hydroxyl torsions. Parameters come from ``cartbonded.yaml``.

Parameter rows are keyed by atom names in one of three namespaces:

* the residue the row is listed under (an exact patched name such as
  ``ALA:nterm`` if the database has one, otherwise the base name),
* ``wildcard``, which matches the atom name in any residue type,
* a leading ``+`` on the atom name, which marks an atom on the far side of a
  residue connection, in any residue type.

Setup enumerates subgraphs and resolves each to a parameter row:

1. Within a block type: every bonded 2-, 3- and 4-atom path, plus the
   impropers centred on any atom that is the centre (``atm3``) of an improper
   row somewhere in the database. Each is looked up by residue names, then
   by wildcard names, forward then reversed.
2. Across a connection, from each of the two sides in turn: the 34 paths of
   ``_CON_PATH_INDICES`` and the impropers centred on the connection atom.
   The near side is looked up by residue names, then by wildcard names; the
   far side always by ``+`` names. A torsion or improper is left to the
   generic-bonded term unless its central atoms have Rosetta atom types.

A subgraph without a row is not scored. A four-atom subgraph is counted in
the channel its row belongs to (torsion, improper or hydroxyl torsion).
"""

from __future__ import annotations

from itertools import permutations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.score.common.geom import (
    distance,
    dihedral_angle,
    pt_interior_angle,
)
from jtmol.score.common.take import take, take_arrays
from jtmol.score.energy_term import EnergyTerm
from jtmol.score.score_types import ScoreType
from jtmol.types import pytree_dataclass

from jtmol.score.cartbonded.potentials import (
    bond_angle_E,
    bond_length_E,
    hxltorsion_E,
)


# --------------------------------------------------------------------------- #
# Precomputed per-pose-stack state (pytree)                                    #
# --------------------------------------------------------------------------- #


@pytree_dataclass
class CartBondedTermState:
    """Coordinate-independent CartBonded tables for a :class:`PoseStack`.

    One padded list of subgraphs per pose and channel; ``E`` is the pad
    width of that channel. Atom indices are into the pose's coordinate
    array, ``-1`` in padding.
    """

    length_atoms: jnp.ndarray  # int32[P, E, 2]
    length_params: jnp.ndarray  # float[P, E, 2] (x0, K)
    length_mask: jnp.ndarray  # bool[P, E]

    angle_atoms: jnp.ndarray  # int32[P, E, 3]
    angle_params: jnp.ndarray  # float[P, E, 2] (x0, K)
    angle_mask: jnp.ndarray  # bool[P, E]

    # Torsion-shaped channels: params are (k1, k2, k3, phi1, phi2, phi3).
    torsion_atoms: jnp.ndarray  # int32[P, E, 4]
    torsion_params: jnp.ndarray  # float[P, E, 6]
    torsion_mask: jnp.ndarray  # bool[P, E]

    improper_atoms: jnp.ndarray  # int32[P, E, 4]
    improper_params: jnp.ndarray  # float[P, E, 6]
    improper_mask: jnp.ndarray  # bool[P, E]

    hxltorsion_atoms: jnp.ndarray  # int32[P, E, 4]
    hxltorsion_params: jnp.ndarray  # float[P, E, 6]
    hxltorsion_mask: jnp.ndarray  # bool[P, E]

    # Per channel, the slots of ``*_atoms`` that read each atom of the pose
    # and which of them are real: int32 and bool ``[P, N, W]``. They carry
    # the reverse pass of the coordinate gather
    # (:func:`jtmol.score.common.take.take`) and are absent on a CPU backend.
    length_tab: Optional[jnp.ndarray] = None
    length_valid: Optional[jnp.ndarray] = None
    angle_tab: Optional[jnp.ndarray] = None
    angle_valid: Optional[jnp.ndarray] = None
    torsion_tab: Optional[jnp.ndarray] = None
    torsion_valid: Optional[jnp.ndarray] = None
    improper_tab: Optional[jnp.ndarray] = None
    improper_valid: Optional[jnp.ndarray] = None
    hxltorsion_tab: Optional[jnp.ndarray] = None
    hxltorsion_valid: Optional[jnp.ndarray] = None


# --------------------------------------------------------------------------- #
# Database lookup helpers                                                      #
# --------------------------------------------------------------------------- #


def _bond_atom_map(bond_indices: np.ndarray, n_atoms: int) -> Dict[int, List[int]]:
    """Build a ``{atom -> [neighbour atoms]}`` adjacency map.

    Mirrors the ``bondmap`` built in the upstream ``find_subgraphs``.
    Accepts both directed (each edge listed once) and undirected
    (both directions present) bond index arrays.
    """
    adj: Dict[int, List[int]] = {i: [] for i in range(n_atoms)}
    for i in range(bond_indices.shape[0]):
        a, b = int(bond_indices[i, 0]), int(bond_indices[i, 1])
        if 0 <= a < n_atoms and 0 <= b < n_atoms:
            if b not in adj[a]:
                adj[a].append(b)
            if a not in adj[b]:
                adj[b].append(a)
    return adj


def _find_intra_subgraphs(
    adj: Dict[int, List[int]], improper_roots_local: Sequence[int]
) -> Tuple[
    List[Tuple[int, int]],
    List[Tuple[int, int, int]],
    List[Tuple[int, int, int, int]],
    List[Tuple[int, int, int, int]],
]:
    """Enumerate intra-residue subgraphs from a bond adjacency map.

    Returns ``(lengths, angles, torsions, impropers)`` - each a list of
    local-atom-index tuples. The enumeration logic mirrors upstream
    ``CartBondedEnergyTerm.find_subgraphs``:

    * Lengths ``(a, b)`` with ``a < b``.
    * Angles  ``(a, b, c)`` with ``a < c`` (canonicalized).
    * Torsions ``(a, b, c, d)`` with ``a != c``, ``b != d``, ``a < d``.
    * Impropers: for every local index ``a3`` in ``improper_roots_local``,
      every 3-permutation of its neighbours ``(a1, a2, a4)``.
    """
    lengths: List[Tuple[int, int]] = []
    angles: List[Tuple[int, int, int]] = []
    torsions: List[Tuple[int, int, int, int]] = []
    impropers: List[Tuple[int, int, int, int]] = []

    atoms = sorted(adj.keys())

    for a1 in atoms:
        for a2 in adj[a1]:
            if a1 < a2:
                lengths.append((a1, a2))

    for a1 in atoms:
        for a2 in adj[a1]:
            for a3 in adj[a2]:
                if a1 >= a3:
                    continue
                angles.append((a1, a2, a3))

    for a1 in atoms:
        for a2 in adj[a1]:
            for a3 in adj[a2]:
                if a1 == a3:
                    continue
                for a4 in adj[a3]:
                    if a2 == a4:
                        continue
                    if a1 >= a4:
                        continue
                    torsions.append((a1, a2, a3, a4))

    for a3 in improper_roots_local:
        neighbours = list(adj.get(a3, ()))
        for a1, a2, a4 in permutations(neighbours, 3):
            impropers.append((a1, a2, a3, a4))

    return lengths, angles, torsions, impropers


# Marks an atom in a cartbonded.yaml row as being on the far side of a
# residue connection.
CROSS_RES_PREFIX = "+"
WILDCARD = "wildcard"

# The channels, in the order of the ``type`` field of the parameter rows.
_CHANNELS = ("length", "angle", "torsion", "improper", "hxltorsion")

# An atom's name in a parameter namespace: (residue name | WILDCARD |
# CROSS_RES_PREFIX, atom name).
_AtomId = Tuple[str, str]
# (channel index, parameter values)
_Row = Tuple[int, Tuple[float, ...]]


def _improper_root_atom_names(cart_db: Any) -> set:
    """Atom names that are the centre (``atm3``) of any improper row."""
    return {
        imp.atm3.lstrip(CROSS_RES_PREFIX)
        for params in cart_db.residue_params.values()
        for imp in params.improper_parameters
    }


def _param_table(cart_db: Any) -> Dict[Tuple[_AtomId, ...], _Row]:
    """Every parameter row of the database, keyed by its atoms' ids.

    Within a residue a later row replaces an earlier one with the same atoms.
    """
    table: Dict[Tuple[_AtomId, ...], _Row] = {}
    for res, params in cart_db.residue_params.items():
        for p in (
            *params.length_parameters,
            *params.angle_parameters,
            *params.torsion_parameters,
            *params.improper_parameters,
            *params.hxltorsion_parameters,
        ):
            names = [getattr(p, f) for f in ("atm1", "atm2", "atm3", "atm4") if hasattr(p, f)]
            key = tuple(
                (CROSS_RES_PREFIX, n[len(CROSS_RES_PREFIX) :])
                if n.startswith(CROSS_RES_PREFIX)
                else (res, n)
                for n in names
            )
            values = (p.x0, p.K) if p.type < 2 else (p.k1, p.k2, p.k3, p.phi1, p.phi2, p.phi3)
            table[key] = (p.type, values)
    return table


# --------------------------------------------------------------------------- #
# Connection-spanning paths                                                    #
# --------------------------------------------------------------------------- #
#
# ``atom_paths_from_conn[conn]`` lists paths that start at the connection
# atom: path 0 has one atom, paths 1-3 two, paths 4-12 three. Joining a
# reversed path of one block to a path of its partner gives a subgraph
# across the bond. Each row is (category, near-side path, far-side path).


_CON_PATH_INDICES: List[Tuple[int, int, int]] = [
    # category 0 = length
    (0, 0, 0),
    # category 1 = angle
    (1, 0, 1),
    (1, 0, 2),
    (1, 0, 3),
    (1, 1, 0),
    (1, 2, 0),
    (1, 3, 0),
    # category 2 = torsion
    (2, 0, 4),
    (2, 0, 5),
    (2, 0, 6),
    (2, 0, 7),
    (2, 0, 8),
    (2, 0, 9),
    (2, 0, 10),
    (2, 0, 11),
    (2, 0, 12),
    (2, 1, 1),
    (2, 1, 2),
    (2, 1, 3),
    (2, 2, 1),
    (2, 2, 2),
    (2, 2, 3),
    (2, 3, 1),
    (2, 3, 2),
    (2, 3, 3),
    (2, 4, 0),
    (2, 5, 0),
    (2, 6, 0),
    (2, 7, 0),
    (2, 8, 0),
    (2, 9, 0),
    (2, 10, 0),
    (2, 11, 0),
    (2, 12, 0),
]


def _path_atoms(path: np.ndarray) -> Tuple[int, ...]:
    """Extract the non-``-1`` atom indices from a length-3 path row.

    ``atom_paths_from_conn`` rows are right-padded with ``-1``; real
    atom indices fill the leading slots only.
    """
    return tuple(int(a) for a in path if int(a) != -1)


# --------------------------------------------------------------------------- #
# Padded table construction                                                    #
# --------------------------------------------------------------------------- #


def _pad_atoms(
    per_type: Sequence[Sequence[Sequence[int]]], k: int
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Turn ``per_type[bt][entry][k]`` into a padded [n_types, max, k] array.

    Returns the padded array, a boolean real-vs-pad mask, and the pad
    width. Empty slots get ``-1`` so accidental gathers fail loudly.
    """
    n_types = len(per_type)
    max_len = max((len(x) for x in per_type), default=0)
    max_len = max(max_len, 1)  # avoid zero-width arrays in jax
    atoms = np.full((n_types, max_len, k), -1, dtype=np.int32)
    mask = np.zeros((n_types, max_len), dtype=bool)
    for i, entries in enumerate(per_type):
        for j, atom_tuple in enumerate(entries):
            atoms[i, j, :] = atom_tuple
            mask[i, j] = True
    return atoms, mask, max_len


def _pad_params(per_type: Sequence[Sequence[Sequence[float]]], k: int) -> np.ndarray:
    """Pad per-block-type param lists to ``[n_types, max, k]``."""
    n_types = len(per_type)
    max_len = max((len(x) for x in per_type), default=0)
    max_len = max(max_len, 1)
    params = np.zeros((n_types, max_len, k), dtype=np.float64)
    for i, entries in enumerate(per_type):
        for j, p in enumerate(entries):
            params[i, j, :] = p
    return params


# Atoms and parameters per entry of each channel.
_K_ATOMS = (2, 3, 4, 4, 4)
_K_PARAMS = (2, 2, 6, 6, 6)


def _entry_arrays(entries: Sequence[tuple], ch: int, cross: bool = False) -> tuple:
    """The entries of one channel as arrays ``[m, k]``: their atoms, with
    ``cross`` which of them sit on the second block, and their parameters.
    The setup of a pose shifts whole arrays by a block offset, where shifting
    tuples one by one took most of its time."""
    m, k = len(entries), _K_ATOMS[ch]
    atoms = np.array([e[0] for e in entries], dtype=np.int32).reshape(m, k)
    params = np.zeros((m, _K_PARAMS[ch]), dtype=np.float64)
    for j, e in enumerate(entries):
        params[j, :] = e[-1]
    if cross:
        return atoms, np.array([e[1] for e in entries], dtype=bool).reshape(m, k), params
    return atoms, params


def _pad_rows(per_pose: Sequence[Sequence[np.ndarray]], k: int, fill, dtype) -> np.ndarray:
    """Join the ``[m, k]`` pieces of each pose and pad the poses to one
    length, ``[n_poses, max, k]``. Empty slots get ``fill``."""
    rows = [np.concatenate(x) if x else np.zeros((0, k), dtype) for x in per_pose]
    # at least one slot: jax has no use for zero-width arrays
    out = np.full((len(rows), max([len(r) for r in rows] + [1]), k), fill, dtype=dtype)
    for i, r in enumerate(rows):
        out[i, : len(r)] = r
    return out


# --------------------------------------------------------------------------- #
# Energy term                                                                  #
# --------------------------------------------------------------------------- #


# Database-derived tables, keyed by the ``id`` of the cartbonded and
# genbonded databases. Each entry holds both databases too, which keeps their
# ids from being reused.
_DB_CACHES: Dict[Tuple[int, int], Tuple] = {}


class CartBondedEnergyTerm(EnergyTerm):
    """Cartesian-bonded harmonic and periodic penalties.

    Provides :attr:`ScoreType.cart_lengths`, :attr:`ScoreType.cart_angles`,
    :attr:`ScoreType.cart_torsions`, :attr:`ScoreType.cart_impropers` and
    :attr:`ScoreType.cart_hxltorsions`.
    """

    def __init__(self, param_db: Any):
        super().__init__(param_db=param_db)
        self.cart_database = param_db.scoring.cartbonded
        self._connection_records = {
            (r.block_type1, r.connection1, r.block_type2, r.connection2): r
            for r in getattr(self.cart_database, "connection_params", ())
        }
        self.improper_roots = _improper_root_atom_names(self.cart_database)
        self.rosetta_typed = frozenset(param_db.scoring.genbonded.rosetta_typed)
        # The parameter rows, and the per-block-type and per-connection tables
        # (see subgraph_tables), follow from the databases alone, so every
        # term built on them shares one copy.
        key = (id(self.cart_database), id(param_db.scoring.genbonded))
        if key not in _DB_CACHES:
            _DB_CACHES[key] = (
                self.cart_database,
                param_db.scoring.genbonded,
                _param_table(self.cart_database),
                {},
            )
        self._params, self._bt_cache = _DB_CACHES[key][2:]

    def subgraph_tables(self, block_types: Tuple) -> Tuple[Dict, Dict]:
        """The subgraphs found so far inside the types ``block_types`` of a
        palette and across their connections, by position of the type."""
        # The entry holds the block types, so their id stays their own.
        return self._bt_cache.setdefault(id(block_types), (block_types, {}, {}))[1:]

    def score_types_provided(self) -> List[ScoreType]:
        return [
            ScoreType.cart_lengths,
            ScoreType.cart_angles,
            ScoreType.cart_torsions,
            ScoreType.cart_impropers,
            ScoreType.cart_hxltorsions,
        ]

    # --------------------------------------------------------------- #
    # Setup                                                            #
    # --------------------------------------------------------------- #

    def _parameter_name(self, rt: Any) -> str:
        """The residue namespace a block type's rows are read from."""
        records = self.cart_database.residue_params
        # A fragment's preparation carries its source ligand's whole record.
        # Equal records share the source's namespace, so a path across a cut
        # finds the source ligand's rows.
        if getattr(rt, "is_ligand_fragment", False) and records.get(rt.name) == records.get(
            rt.base_name
        ):
            return rt.base_name
        return rt.name if rt.name in records else rt.base_name

    def _near_ids(self, rt: Any) -> List[List[_AtomId]]:
        """The atoms' ids in the residue namespace and in the wildcard one.

        An atom with a ``cartbonded_reference`` also borrows the wildcard rows
        of the atom it names, after the rows for its own name.
        """
        res = self._parameter_name(rt)
        tables = [
            [(res, a.name) for a in rt.atoms],
            [(WILDCARD, a.name) for a in rt.atoms],
        ]
        if any(a.cartbonded_reference for a in rt.atoms):
            tables.append([(WILDCARD, a.cartbonded_reference or a.name) for a in rt.atoms])
        return tables

    def _intra_subgraphs(self, rt: Any) -> List[List[Tuple[Tuple[int, ...], Tuple]]]:
        """Per channel, the ``(local atoms, values)`` of one block type."""
        adj = _bond_atom_map(rt.bond_indices, rt.n_atoms)
        roots = [rt.atom_to_idx[n] for n in self.improper_roots if n in rt.atom_to_idx]
        id_tables = self._near_ids(rt)

        out: List[List] = [[] for _ in _CHANNELS]
        for subgraphs in _find_intra_subgraphs(adj, roots):
            for atoms in subgraphs:
                for ids in id_tables:
                    key = tuple(ids[a] for a in atoms)
                    row = self._params.get(key) or self._params.get(key[::-1])
                    if row is not None:
                        out[row[0]].append((atoms, row[1]))
                        break
        return out

    def _connection_subgraphs(
        self, rt_a: Any, conn_a: int, rt_b: Any, conn_b: int
    ) -> List[List[Tuple[Tuple[int, ...], Tuple[bool, ...], Tuple]]]:
        """Per channel, the subgraphs across a connection seen from block a.

        Each entry is ``(local atoms, atom is on block b, values)``. The
        caller evaluates both orientations of a connection.
        """
        paths_a = rt_a.atom_paths_from_conn[conn_a]
        paths_b = rt_b.atom_paths_from_conn[conn_b]
        id_tables = self._near_ids(rt_a)
        cross_tables = [[(CROSS_RES_PREFIX, a.name) for a in rt_b.atoms]]
        if getattr(rt_a, "is_ligand_fragment", False) and getattr(
            rt_b, "is_ligand_fragment", False
        ):
            # two fragments are first looked up as atoms of one residue
            cross_tables.insert(0, self._near_ids(rt_b)[0])
        if any(a.cartbonded_reference for a in rt_b.atoms):
            cross_tables.append(
                [(CROSS_RES_PREFIX, a.cartbonded_reference or a.name) for a in rt_b.atoms]
            )

        def rosetta(rt: Any, atom: int) -> bool:
            return rt.atoms[atom].atom_type in self.rosetta_typed

        out: List[List] = [[] for _ in _CHANNELS]

        # A connection record owns the bond and the angles through it for its
        # exact pair of residue types, in either orientation. Its rows are
        # added from the record's own first block. Torsions and impropers
        # keep the ordinary lookup.
        name_a, name_b = rt_a.connections[conn_a].name, rt_b.connections[conn_b].name
        record = self._connection_records.get((rt_a.name, name_a, rt_b.name, name_b))
        owned = record is not None or (
            (rt_b.name, name_b, rt_a.name, name_a) in self._connection_records
        )
        if record is not None:
            # both orientations of a pair of identical ends add the rows
            share = 0.5 if (rt_a.name, name_a) == (rt_b.name, name_b) else 1.0
            for channel, groups in enumerate((record.length_parameters, record.angle_parameters)):
                for g in groups:
                    names = [g.atm1, g.atm2] + ([g.atm3] if channel else [])
                    on_b = tuple(n.startswith(CROSS_RES_PREFIX) for n in names)
                    atoms = tuple(
                        int(
                            (rt_b if b else rt_a).atom_to_idx[
                                n[len(CROSS_RES_PREFIX) :] if b else n
                            ]
                        )
                        for n, b in zip(names, on_b)
                    )
                    out[channel].append((atoms, on_b, (g.x0, g.K * share)))

        def emit(atoms: Tuple[int, ...], on_b: Tuple[bool, ...]) -> None:
            if owned and len(atoms) < 4:
                return
            for cross_b in cross_tables:
                for ids in id_tables:
                    key = tuple(cross_b[a] if b else ids[a] for a, b in zip(atoms, on_b))
                    row = self._params.get(key)
                    if row is not None:
                        out[row[0]].append((atoms, on_b, row[1]))
                        return

        for _cat, pa_i, pb_i in _CON_PATH_INDICES:
            path_a = _path_atoms(paths_a[pa_i])
            path_b = _path_atoms(paths_b[pb_i])
            if not path_a or not path_b:
                continue
            atoms = path_a[::-1] + path_b
            on_b = (False,) * len(path_a) + (True,) * len(path_b)
            if len(atoms) == 4 and not all(
                rosetta(rt_b if on_b[i] else rt_a, atoms[i]) for i in (1, 2)
            ):
                continue
            emit(atoms, on_b)

        # Impropers centred on the connection atom: its two neighbours in
        # block a and the connection atom of block b, in every order, with
        # the centre in the third position.
        centre = int(paths_a[0][0])
        partner = int(paths_b[0][0])
        if centre != -1 and partner != -1 and rosetta(rt_a, centre):
            nbrs = [int(paths_a[p][1]) for p in (1, 2, 3) if paths_a[p][1] != -1]
            if len(nbrs) == 2:
                items = ((nbrs[0], False), (nbrs[1], False), (partner, True))
                for x, y, z in permutations(items):
                    emit(
                        (x[0], y[0], centre, z[0]),
                        (x[1], y[1], False, z[1]),
                    )
        return out

    def setup_for_pose_stack(self, pose_stack: Any, pbt: Any = None) -> CartBondedTermState:
        """Resolve every subgraph of every pose to atom indices and values."""
        if pbt is None:
            pbt = pose_stack.packed_block_types
        bts = pbt.active_block_types
        intra, across = self.subgraph_tables(bts)

        block_type_ind = np.asarray(pose_stack.block_type_ind)  # [P, B]
        block_coord_offset = np.asarray(pose_stack.block_coord_offset)  # [P, B]
        irc = np.asarray(pose_stack.inter_residue_connections)  # [P, B, C, 2]
        n_poses, n_blocks = block_type_ind.shape

        # atoms[channel][pose] and values[channel][pose]: lists of [m, k] arrays.
        atoms = [[[] for _ in range(n_poses)] for _ in _CHANNELS]
        values = [[[] for _ in range(n_poses)] for _ in _CHANNELS]

        for pose in range(n_poses):
            for block_i in range(n_blocks):
                bt_i = int(block_type_ind[pose, block_i])
                if bt_i < 0:
                    continue
                off_i = int(block_coord_offset[pose, block_i])

                if bt_i not in intra:
                    intra[bt_i] = [
                        _entry_arrays(entries, ch)
                        for ch, entries in enumerate(self._intra_subgraphs(bts[bt_i]))
                    ]
                for ch, (sg, params) in enumerate(intra[bt_i]):
                    atoms[ch][pose].append(sg + off_i)
                    values[ch][pose].append(params)

                for conn_i in range(irc.shape[2]):
                    block_j = int(irc[pose, block_i, conn_i, 0])
                    conn_j = int(irc[pose, block_i, conn_i, 1])
                    # Each connection is handled once, from its lower block.
                    if block_j < 0 or block_i >= block_j:
                        continue
                    bt_j = int(block_type_ind[pose, block_j])
                    if bt_j < 0:
                        continue
                    off_j = int(block_coord_offset[pose, block_j])
                    # A slot that is not a connection of its block type
                    # carries no bonded parameters.
                    if conn_i >= len(bts[bt_i].atom_paths_from_conn) or conn_j >= len(
                        bts[bt_j].atom_paths_from_conn
                    ):
                        continue

                    for bt_a, conn_a, off_a, bt_b, conn_b, off_b in (
                        (bt_i, conn_i, off_i, bt_j, conn_j, off_j),
                        (bt_j, conn_j, off_j, bt_i, conn_i, off_i),
                    ):
                        key = (bt_a, conn_a, bt_b, conn_b)
                        if key not in across:
                            across[key] = [
                                _entry_arrays(entries, ch, cross=True)
                                for ch, entries in enumerate(
                                    self._connection_subgraphs(bts[bt_a], conn_a, bts[bt_b], conn_b)
                                )
                            ]
                        for ch, (sg, on_b, params) in enumerate(across[key]):
                            atoms[ch][pose].append(np.where(on_b, sg + off_b, sg + off_a))
                            values[ch][pose].append(params)

        # device_put, not jnp.asarray: the latter compiles a conversion for
        # every new array shape, and these lengths differ for each structure.
        fields: Dict[str, jnp.ndarray] = {}
        for ch, name in enumerate(_CHANNELS):
            a = _pad_rows(atoms[ch], _K_ATOMS[ch], -1, np.int32)
            m = a[:, :, 0] >= 0
            fields[f"{name}_atoms"] = jax.device_put(a)
            fields[f"{name}_params"] = jax.device_put(
                _pad_rows(values[ch], _K_PARAMS[ch], 0.0, np.float64)
            )
            fields[f"{name}_mask"] = jax.device_put(m)
            n_atoms = pose_stack.coords.shape[1]
            tables = [
                take_arrays(a[pose], n_atoms, int(m[pose].sum()), compact=False)
                for pose in range(n_poses)
            ]
            if "tab" in tables[0]:
                width = max(t["tab"].shape[1] for t in tables)
                for part in ("tab", "valid"):
                    stacked = np.zeros((n_poses, n_atoms, width), tables[0][part].dtype)
                    for pose, t in enumerate(tables):
                        stacked[pose, :, : t[part].shape[1]] = t[part]
                    fields[f"{name}_{part}"] = jax.device_put(stacked)
        return CartBondedTermState(**fields)

    # --------------------------------------------------------------- #
    # Evaluation                                                       #
    # --------------------------------------------------------------- #

    def __call__(
        self,
        pose_stack: Any,
        term_state: CartBondedTermState,
        coords_override: Optional[jax.Array] = None,
    ) -> Dict[ScoreType, jax.Array]:
        coords = pose_stack.coords if coords_override is None else coords_override

        def xyz(name: str) -> jax.Array:
            """Coordinates [P, E, k, 3] of a channel's atoms [P, E, k]; padding
            reads atom 0 and is masked by the caller."""
            atoms = jnp.maximum(getattr(term_state, f"{name}_atoms"), 0)
            tab = getattr(term_state, f"{name}_tab")
            if tab is None:
                return jax.vmap(lambda c, a: c[a])(coords, atoms)
            valid = getattr(term_state, f"{name}_valid")
            return jax.vmap(lambda c, a, t, v: take(c, {"idx": a, "tab": t, "valid": v}))(
                coords, atoms, tab, valid
            )

        def total(energy: jax.Array, mask: jax.Array) -> jax.Array:
            return jnp.sum(jnp.where(mask, energy, 0.0), axis=1)

        st = term_state

        lx = xyz("length")
        cart_lengths = total(
            bond_length_E(
                distance(lx[..., 0, :], lx[..., 1, :]),
                st.length_params[..., 0],
                st.length_params[..., 1],
            ),
            st.length_mask,
        )

        ax = xyz("angle")
        cart_angles = total(
            bond_angle_E(
                pt_interior_angle(ax[..., 0, :], ax[..., 1, :], ax[..., 2, :]),
                st.angle_params[..., 0],
                st.angle_params[..., 1],
            ),
            st.angle_mask,
        )

        def cos3(name: str) -> jax.Array:
            x = xyz(name)
            params, mask = getattr(st, f"{name}_params"), getattr(st, f"{name}_mask")
            phi = dihedral_angle(x[..., 0, :], x[..., 1, :], x[..., 2, :], x[..., 3, :])
            return total(hxltorsion_E(phi, *(params[..., i] for i in range(6))), mask)

        return {
            ScoreType.cart_lengths: cart_lengths,
            ScoreType.cart_angles: cart_angles,
            ScoreType.cart_torsions: cos3("torsion"),
            ScoreType.cart_impropers: cos3("improper"),
            ScoreType.cart_hxltorsions: cos3("hxltorsion"),
        }


__all__ = ["CartBondedEnergyTerm", "CartBondedTermState"]
