"""Generic-bonded torsion energy term (pure JAX).

Upstream reference: :mod:`tmol.score.genbonded.genbonded_energy_term`.

Provides one score type - :attr:`ScoreType.gen_torsions` - which sums:

1. **Proper torsions**: every 4-atom subgraph ``(a, b, c, d)`` reachable
   in the intra-block bond graph, scored with the bare-cosine 4-period
   form (see :func:`jtmol.score.genbonded.potentials.gen_proper_E`).
2. **Improper torsions**: for every atom with exactly 3 neighbors, one
   harmonic ``k * (theta - delta)^2`` penalty.

Parameter lookup is by atom *chemical type* (e.g. ``CS``, ``C*``, ``X``)
via the :class:`GenBondedDatabase` hierarchy walker, and by the order and
ring membership of the central bond, which the residue type carries.

The Rosetta terms (rama, omega, dunbrack, cartbonded) own a proper torsion
whose two central atoms both have Rosetta atom types, and an improper whose
centre has one; those are not scored here, so the term is zero on canonical
protein residues. A torsion through a linear (sp) centre is not scored: its
dihedral is undefined.

Inter-residue **proper torsions** (4-atom subgraphs spanning a peptide
bond) are emitted alongside the intra-block ones. Enumeration mirrors
the cartbonded ``_inter_residue_subgraphs_for_pair`` helper: walk
``atom_paths_from_conn`` on both residues, join ``reversed(path_A) +
path_B``, keep size-4 tuples. The only swap is the param-lookup function
-- atom-type tuple via :meth:`GenBondedDatabase.find_torsion_params`
instead of atom-name tuple. Impropers are intra-residue by definition
(an improper is rooted at a single atom with exactly three neighbours,
all on the same residue) so no inter-block impropers are emitted.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.chemical.restypes import BondType
from jtmol.score.common.geom import dihedral_angle, distance, pt_interior_angle
from jtmol.score.energy_term import EnergyTerm
from jtmol.score.score_types import ScoreType
from jtmol.score.genbonded.potentials import gen_improper_E, gen_proper_E
from jtmol.score.cartbonded.cartbonded_energy_term import (
    _CON_PATH_INDICES,
    _bond_atom_map,
    _find_intra_subgraphs,
    _pad_atoms,
    _pad_params,
    _path_atoms,
)
from jtmol.score.cartbonded.potentials import bond_angle_E, bond_length_E
from jtmol.types import as_jnp, pytree_dataclass


# --------------------------------------------------------------------------- #
# Harmonic bond-stretch / bond-angle params for generic (ligand) atoms.      #
# These are jtmol's own values derived from standard physical constants,     #
# NOT transcribed from Rosetta's generic_potential tables, and not fitted    #
# to data.                                                                   #
# --------------------------------------------------------------------------- #

# Single-bond covalent radii, Å (Cordero et al., Dalton Trans. 2008,
# doi:10.1039/b801115j). Ideal bond length d0 = r(elemA) + r(elemB).
# Every bond uses the single-bond radii sum, whatever its order, so
# double/triple bonds get a too-long d0 and a nonzero strain penalty.
_COVALENT_RADIUS: Dict[str, float] = {
    "H": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "Br": 1.20,
    "I": 1.39,
}

# Ideal bond angle theta0 (degrees) by the atom's *generic parent* type
# (= ``gen_db.hierarchy_for(atom_type)[0]``), which encodes hybridization:
# sp3 -> 109.5, sp2 -> 120, sp -> 180. Halogens / hydrogens are terminal
# (never an angle apex) so they are intentionally absent; an apex whose
# parent is not listed drops the angle rather than inventing strain.
_THETA0_DEG_BY_GENERIC: Dict[str, float] = {
    # sp3
    "CS": 109.5,
    "NG3": 109.5,
    "OG3": 109.5,
    "Ohx": 109.5,
    "Sth": 109.5,
    "SG3": 109.5,
    "SG5": 109.5,
    "PG3": 109.5,
    "PG5": 109.5,
    # sp2
    "CD": 120.0,
    "CR": 120.0,
    "NG2": 120.0,
    "OG2": 120.0,
    "Oad": 120.0,
    "Oat": 120.0,
    "Ofu": 120.0,
    "SG2": 120.0,
    # sp
    "CT": 180.0,
    "NG1": 180.0,
}

# Standard stiff force constants: a single global value per category (not
# per element pair / hybridization), not fitted. Length k matches the
# cart_bonded harmonic scale (~300 kcal/mol/Å²); angle k a standard
# ~80 kcal/mol/rad². bond_length_E / bond_angle_E carry a 0.5 prefactor,
# so the full k is passed here.
_GEN_BOND_LENGTH_K: float = 300.0
_GEN_BOND_ANGLE_K: float = 80.0


# --------------------------------------------------------------------------- #
# Rosetta `calculate_offset`: zero the energy floor when DB offset is 0       #
# --------------------------------------------------------------------------- #


def _calculate_offset(k1: float, k2: float, k3: float, k4: float) -> float:
    """Match Rosetta's ``GenTorsionParams::calculate_offset``.

    If two or more of ``(k1, k2, k3)`` are non-zero, scan the energy at
    5-degree intervals and return the negation of the minimum so the
    potential floors at zero. Otherwise return 0 (the energy already has
    a single well at zero by construction).

    A non-zero database ``offset`` overrides this entirely; callers gate
    on ``abs(db_offset) < 1e-6`` before invoking.
    """
    nk = sum(1 for k in (k1, k2, k3) if abs(k) > 1e-6)
    if nk <= 1:
        return 0.0
    t = np.arange(-180.0, 180.0, 5.0) * (np.pi / 180.0)
    e = (
        k1 * (1.0 + np.cos(t))
        + k2 * (1.0 + np.cos(2.0 * t))
        + k3 * (1.0 + np.cos(3.0 * t))
        + k4 * (1.0 + np.cos(4.0 * t))
    )
    for k in (k1, k2, k3, k4):
        if k < 0.0:
            e = e + (-2.0 * k)
    return float(-e.min())


# --------------------------------------------------------------------------- #
# Per-pose-stack precomputed state                                            #
# --------------------------------------------------------------------------- #


@pytree_dataclass
class GenBondedTermState:
    """Padded per-block-type tables, materialized to per-pose.

    Shape legend: ``P`` = n_poses, ``B`` = max_n_blocks,
    ``T`` / ``I`` = per-category pad widths.
    """

    # Proper torsions - 4 atoms + (k1, k2, k3, k4, offset).
    torsion_atoms: jnp.ndarray  # int32[P, B, T, 4]
    torsion_params: jnp.ndarray  # float32[P, B, T, 5]
    torsion_mask: jnp.ndarray  # bool[P, B, T]

    # Impropers - 4 atoms + (k, delta).
    improper_atoms: jnp.ndarray  # int32[P, B, I, 4]
    improper_params: jnp.ndarray  # float32[P, B, I, 2]
    improper_mask: jnp.ndarray  # bool[P, B, I]

    # Generic harmonic bond lengths - 2 atoms + (d0, k).
    bond_length_atoms: jnp.ndarray  # int32[P, B, L, 2]
    bond_length_params: jnp.ndarray  # float32[P, B, L, 2]
    bond_length_mask: jnp.ndarray  # bool[P, B, L]

    # Generic harmonic bond angles - 3 atoms + (theta0, k).
    bond_angle_atoms: jnp.ndarray  # int32[P, B, A, 3]
    bond_angle_params: jnp.ndarray  # float32[P, B, A, 2]
    bond_angle_mask: jnp.ndarray  # bool[P, B, A]

    # Inter-residue proper torsions spanning a peptide-bond connection.
    # Shape ``[P, IT, ...]`` -- one entry per pose per cross-block
    # 4-atom subgraph. Emitted only for ``block_i < block_j`` to avoid
    # double counting, mirroring cartbonded's inter-block tables.
    inter_torsion_atoms: jnp.ndarray  # int32[P, IT, 4]
    inter_torsion_params: jnp.ndarray  # float32[P, IT, 7] (k1,k2,k3,k4,offset, improper k,delta)
    inter_torsion_mask: jnp.ndarray  # bool[P, IT]


# --------------------------------------------------------------------------- #
# Per-block-type setup                                                        #
# --------------------------------------------------------------------------- #


def _find_improper_subgraphs(
    adj: Dict[int, List[int]],
) -> List[Tuple[int, int, int, int]]:
    """Atoms with exactly 3 neighbors → ``(center, n1, n2, n3)`` sorted.

    Mirrors upstream ``find_improper_subgraphs``.
    """
    out: List[Tuple[int, int, int, int]] = []
    for center, nb in adj.items():
        if len(nb) == 3:
            n1, n2, n3 = sorted(nb)
            out.append((center, n1, n2, n3))
    return out


def _chem_type(atom: Any) -> str:
    """The type an atom is looked up by in the generic-bonded database."""
    return atom.atom_type if atom.genbonded_type is None else atom.genbonded_type


def _linear_centers(rt: Any) -> frozenset:
    """Acyclic two-coordinate atoms with a triple bond or two double bonds.

    Ring atoms are excluded: they cannot be linear, and an aromatic ring may
    be written with every bond DOUBLE.
    """
    orders: Dict[int, List[Optional[int]]] = {}
    for (a, _b), order in rt.bond_to_type.items():
        ring = rt.bond_to_ringness[(a, _b)]
        orders.setdefault(a, []).append(None if ring else order)
    return frozenset(
        a
        for a, o in orders.items()
        if len(o) == 2 and None not in o and (BondType.TRIPLE in o or o.count(BondType.DOUBLE) == 2)
    )


def _subgraphs_for_block_type(
    rt: Any,
    gen_db: Any,
    na_bonds: frozenset = frozenset(),
) -> Tuple[
    List[Tuple[Tuple[int, int, int, int], Tuple[float, float, float, float, float]]],
    List[Tuple[Tuple[int, int, int, int], Tuple[float, float]]],
]:
    """Enumerate + resolve intra-block proper torsions and impropers.

    Returns ``(propers, impropers)`` where each entry is a
    ``(local_atom_tuple, param_tuple)`` pair. Subgraphs without a DB
    match are dropped (mirrors upstream hash-miss behavior).
    """
    n_atoms = rt.n_atoms
    bond_indices = rt.bond_indices
    if bond_indices is None:
        bond_indices = np.zeros((0, 2), dtype=np.int32)

    adj = _bond_atom_map(bond_indices, n_atoms)

    # Proper torsions: reuse cartbonded's enumeration (a<d canonical,
    # a!=c, b!=d). The improper_roots set is empty; impropers are
    # enumerated separately by neighbor count.
    _l, _a, torsions_sg, _imp = _find_intra_subgraphs(adj, [])
    impropers_sg = _find_improper_subgraphs(adj)

    chem_types = [_chem_type(a) for a in rt.atoms]
    rosetta = [a.atom_type in gen_db.rosetta_typed for a in rt.atoms]
    linear = _linear_centers(rt)

    propers_out: List[
        Tuple[Tuple[int, int, int, int], Tuple[float, float, float, float, float]]
    ] = []
    for atoms in torsions_sg:
        _i, j, k, _l = atoms
        if j in linear or k in linear or (rosetta[j] and rosetta[k]):
            continue
        # na_torsion claims its torsions by name; the glycosidic bond of a
        # modified nucleotide is mixed-typed, which the atom types miss
        if frozenset((int(j), int(k))) in na_bonds:
            continue
        entry = gen_db.find_torsion_params(
            *(chem_types[a] for a in atoms),
            rt.bond_to_type[(j, k)],
            rt.bond_to_ringness[(j, k)],
        )
        if entry is None:
            continue
        off = entry.offset
        if abs(off) < 1e-6:
            off = _calculate_offset(entry.k1, entry.k2, entry.k3, entry.k4)
        propers_out.append((atoms, (entry.k1, entry.k2, entry.k3, entry.k4, off)))

    impropers_out: List[Tuple[Tuple[int, int, int, int], Tuple[float, float]]] = []
    for atoms in impropers_sg:
        if rosetta[atoms[0]]:
            continue
        entry = gen_db.find_improper_params(*(chem_types[a] for a in atoms))
        if entry is None:
            continue
        impropers_out.append((atoms, (entry.k, entry.delta)))

    return propers_out, impropers_out


def _bond_angle_subgraphs_for_block_type(
    rt: Any,
    generic_types: set,
    element_of: Dict[str, str],
    theta0_rad_of: Dict[str, float],
) -> Tuple[
    List[Tuple[Tuple[int, int], Tuple[float, float]]],
    List[Tuple[Tuple[int, int, int], Tuple[float, float]]],
]:
    """Enumerate intra-block generic harmonic bond lengths + angles.

    Returns ``(lengths, angles)`` where each entry is a
    ``(local_atom_tuple, param_tuple)`` pair -- ``(d0, k)`` for lengths,
    ``(theta0, k)`` for angles.

    A subgraph is emitted only if every one of its atoms has a generic
    (ligand) atom type, one of ``generic_types``. Atoms with Rosetta atom
    types are covered by cart_bonded.
    """
    n_atoms = rt.n_atoms
    bond_indices = rt.bond_indices
    if bond_indices is None:
        bond_indices = np.zeros((0, 2), dtype=np.int32)
    adj = _bond_atom_map(bond_indices, n_atoms)
    lengths_sg, angles_sg, _t, _i = _find_intra_subgraphs(adj, [])

    atom_types = [a.atom_type for a in rt.atoms]

    lengths_out: List[Tuple[Tuple[int, int], Tuple[float, float]]] = []
    for i, j in lengths_sg:
        ti, tj = atom_types[i], atom_types[j]
        if ti not in generic_types or tj not in generic_types:
            continue
        ri = _COVALENT_RADIUS.get(element_of.get(ti, ""))
        rj = _COVALENT_RADIUS.get(element_of.get(tj, ""))
        if ri is None or rj is None:
            continue
        lengths_out.append(((i, j), (ri + rj, _GEN_BOND_LENGTH_K)))

    angles_out: List[Tuple[Tuple[int, int, int], Tuple[float, float]]] = []
    for i, j, k in angles_sg:
        if (
            atom_types[i] not in generic_types
            or atom_types[j] not in generic_types
            or atom_types[k] not in generic_types
        ):
            continue
        theta0 = theta0_rad_of.get(atom_types[j])  # apex is the middle atom
        if theta0 is None:
            continue
        angles_out.append(((i, j, k), (theta0, _GEN_BOND_ANGLE_K)))

    return lengths_out, angles_out


def _omega_connection(block_type) -> int:
    """The connection whose bond this block type's omega spans, or -1.

    A residue that names no ``rama_reference`` scores no omega.
    """
    if getattr(block_type, "rama_reference", None) is None:
        return -1
    torsion = block_type.torsion_to_uaids.get("omega")
    if torsion is None:
        return -1
    atom_index, connection, _offset = torsion[2]
    return int(connection) if atom_index < 0 else -1


def _inter_residue_subgraphs_for_pair(
    rt_A: Any,
    rt_B: Any,
    conn_A: int,
    conn_B: int,
    gen_db: Any,
    source: Any = None,
    source_propers: Optional[Dict[Tuple[int, ...], Tuple[float, ...]]] = None,
) -> List[Tuple[Tuple[int, ...], Tuple[bool, ...], Tuple[float, ...]]]:
    """Enumerate cross-block proper-torsion subgraphs across one connection.

    ``source`` is the ligand both blocks are fragments of, if they are, and
    ``source_propers`` its own torsions by atom indices: a torsion across the
    cut then takes the parameters it has in the whole ligand.

    Mirrors :func:`jtmol.score.cartbonded.cartbonded_energy_term._inter_residue_subgraphs_for_pair`
    but specialized to genbonded: only size-4 (proper torsion) subgraphs,
    no length / angle / improper variants, and parameters resolved by
    atom *type* via :meth:`GenBondedDatabase.find_torsion_params` (which
    already walks the hierarchy + bond-bin multiplicity scoring).

    Returns a list of ``(local_atoms, is_on_B, params)`` triples.
    ``is_on_B[i]`` is ``True`` if ``local_atoms[i]`` indexes into residue
    B (else residue A); the caller adds the matching ``block_coord_offset``
    when materializing to global atom indices.

    Subgraphs without a matching DB entry are dropped (hash-miss).
    """
    paths_A = rt_A.atom_paths_from_conn[conn_A]
    paths_B = rt_B.atom_paths_from_conn[conn_B]

    chem_A = [_chem_type(a) for a in rt_A.atoms]
    chem_B = [_chem_type(a) for a in rt_B.atoms]
    rosetta_A = [a.atom_type in gen_db.rosetta_typed for a in rt_A.atoms]
    rosetta_B = [a.atom_type in gen_db.rosetta_typed for a in rt_B.atoms]

    def source_index(atom: int, on_B: bool) -> int:
        """An atom's index in the ligand its block is a fragment of."""
        rt = rt_B if on_B else rt_A
        if source is None:
            return atom
        return source.atom_to_idx[rt.atoms[atom].name]

    out: List[Tuple[Tuple[int, ...], Tuple[bool, ...], Tuple[float, ...]]] = []
    seen: set = set()
    # The omega term claims the torsion about its connection by name. That
    # bond can join a Rosetta-typed atom to a ligand-typed one, which the atom
    # types below do not detect.
    claimed = conn_A == _omega_connection(rt_A) or conn_B == _omega_connection(rt_B)

    for cat, pa_i, pb_i in _CON_PATH_INDICES:
        if cat != 2:  # only torsions (cat 0 = length, 1 = angle)
            continue
        path_A = _path_atoms(paths_A[pa_i])
        path_B = _path_atoms(paths_B[pb_i])
        if not path_A or not path_B:
            continue
        rev_A = path_A[::-1]
        atoms = rev_A + path_B
        if len(atoms) != 4:
            continue
        is_on_B = tuple([False] * len(rev_A) + [True] * len(path_B))
        key = (atoms, is_on_B)
        if key in seen:
            continue
        seen.add(key)
        j, k = atoms[1], atoms[2]
        if (rosetta_B[j] if is_on_B[1] else rosetta_A[j]) and (
            rosetta_B[k] if is_on_B[2] else rosetta_A[k]
        ):
            continue
        if claimed and is_on_B[1] != is_on_B[2]:
            continue
        # The central bond is the connection, or a bond inside one block.
        if is_on_B[1] != is_on_B[2]:
            bond = (
                int(rt_A.connection_bond_types[conn_A]),
                bool(rt_A.connection_bond_in_ring[conn_A]),
            )
        else:
            rt = rt_B if is_on_B[1] else rt_A
            bond = (rt.bond_to_type[(j, k)], rt.bond_to_ringness[(j, k)])
        if source is not None:
            in_source = tuple(source_index(a, b) for a, b in zip(atoms, is_on_B))
            # the whole ligand lists a torsion from its lower-indexed end
            if in_source[0] > in_source[3]:
                atoms, is_on_B, in_source = atoms[::-1], is_on_B[::-1], in_source[::-1]
            params = source_propers.get(in_source) or source_propers.get(in_source[::-1])
            if params is not None:
                out.append((atoms, is_on_B, (*params, 0.0, 0.0)))
                continue
        types = tuple(chem_B[a] if b else chem_A[a] for a, b in zip(atoms, is_on_B))
        entry = gen_db.find_torsion_params(*types, *bond)
        if entry is None:
            continue
        off = entry.offset
        if abs(off) < 1e-6:
            off = _calculate_offset(entry.k1, entry.k2, entry.k3, entry.k4)
        out.append((atoms, is_on_B, (entry.k1, entry.k2, entry.k3, entry.k4, off, 0.0, 0.0)))

    # An improper crosses the connection when its centre is the connection
    # atom of either block: a ligand-typed atom with two neighbours in its own
    # block and the partner's connection atom as the third. Its row carries
    # (k, delta) in the last two columns.
    for centre_rt, other_rt, centre_paths, other_paths, centre_on_B in (
        (rt_A, rt_B, paths_A, paths_B, False),
        (rt_B, rt_A, paths_B, paths_A, True),
    ):
        centre = int(centre_paths[0][0])
        partner = int(other_paths[0][0])
        if centre < 0 or partner < 0:
            continue
        if centre_rt.atoms[centre].atom_type in gen_db.rosetta_typed:
            continue
        local = [
            int(centre_paths[i][1])
            for i in (1, 2, 3)
            if centre_paths[i][0] >= 0 and centre_paths[i][1] >= 0
        ]
        if len(local) != 2:
            continue
        # neighbours in the order of their index in their own block type, or
        # in the ligand both blocks are fragments of
        neighbours = sorted(
            [(local[0], centre_on_B), (local[1], centre_on_B), (partner, not centre_on_B)],
            key=lambda item: source_index(*item),
        )
        atoms = (centre, *(a for a, _ in neighbours))
        is_on_B = (centre_on_B, *(b for _, b in neighbours))
        entry = gen_db.find_improper_params(
            *(_chem_type((rt_B if b else rt_A).atoms[a]) for a, b in zip(atoms, is_on_B))
        )
        if entry is not None:
            out.append((atoms, is_on_B, (0.0, 0.0, 0.0, 0.0, 0.0, entry.k, entry.delta)))

    return out


# --------------------------------------------------------------------------- #
# Energy term                                                                 #
# --------------------------------------------------------------------------- #


# Per-database palette-table caches, keyed by ``id``. Each entry holds the
# database too, which keeps its id from being reused.
_BT_CACHES: Dict[int, tuple] = {}


class GenBondedEnergyTerm(EnergyTerm):
    """Generic-bonded torsions + impropers (one score type: gen_torsions).

    Parameters
    ----------
    param_db
        A :class:`jtmol.database.ParameterDatabase` exposing
        ``scoring.genbonded`` as a
        :class:`~jtmol.database.scoring.genbonded.GenBondedDatabase`.
    """

    def __init__(self, param_db: Any):
        super().__init__(param_db=param_db)
        self.gen_database = param_db.scoring.genbonded
        # The harmonic bond and angle channels cover generic atom types only.
        self._generic_types = (
            set(self.gen_database.atom_hierarchy) - self.gen_database.rosetta_typed
        )
        self._element_of = {at.name: at.element for at in param_db.chemical.atom_types}
        # theta0 keyed by specific atom type -> radians, resolved through
        # the generic parent (hierarchy_for[0], e.g. "Nad" -> "NG2" -> sp2).
        deg2rad = np.pi / 180.0
        self._theta0_rad_of: Dict[str, float] = {}
        for atype in self._generic_types:
            parent = self.gen_database.hierarchy_for(atype)[0]
            theta0_deg = _THETA0_DEG_BY_GENERIC.get(parent)
            if theta0_deg is not None:
                self._theta0_rad_of[atype] = theta0_deg * deg2rad
        # By id(active_block_types), with the block types so that their id
        # stays their own; shared by every term built on one database.
        self._bt_cache: Dict[int, Tuple[Any, Dict[str, Any]]] = _BT_CACHES.setdefault(
            id(self.gen_database), (self.gen_database, {})
        )[1]

    def score_types_provided(self) -> List[ScoreType]:
        return [
            ScoreType.gen_torsions,
            ScoreType.gen_bond_length,
            ScoreType.gen_bond_angle,
        ]

    # --------------------------------------------------------------- #
    def _build_pbt_tables(self, pbt: Any) -> Dict[str, Any]:
        key = id(pbt.active_block_types)
        cached = self._bt_cache.get(key)
        if cached is not None:
            return cached[1]

        per_type_torsion_atoms: List[List[Tuple[int, int, int, int]]] = []
        per_type_torsion_params: List[List[Tuple[float, ...]]] = []
        per_type_improper_atoms: List[List[Tuple[int, int, int, int]]] = []
        per_type_improper_params: List[List[Tuple[float, ...]]] = []
        per_type_blen_atoms: List[List[Tuple[int, int]]] = []
        per_type_blen_params: List[List[Tuple[float, ...]]] = []
        per_type_bang_atoms: List[List[Tuple[int, int, int]]] = []
        per_type_bang_params: List[List[Tuple[float, ...]]] = []

        from jtmol.score.na_torsion.na_torsion_energy_term import scored_torsion_bonds

        element_for = {at.name: at.element for at in pbt.chem_db.atom_types}
        for rt in pbt.active_block_types:
            propers, impropers = _subgraphs_for_block_type(
                rt, self.gen_database, scored_torsion_bonds(rt, element_for)
            )
            per_type_torsion_atoms.append([a for a, _ in propers])
            per_type_torsion_params.append([p for _, p in propers])
            per_type_improper_atoms.append([a for a, _ in impropers])
            per_type_improper_params.append([p for _, p in impropers])

            blens, bangs = _bond_angle_subgraphs_for_block_type(
                rt, self._generic_types, self._element_of, self._theta0_rad_of
            )
            per_type_blen_atoms.append([a for a, _ in blens])
            per_type_blen_params.append([p for _, p in blens])
            per_type_bang_atoms.append([a for a, _ in bangs])
            per_type_bang_params.append([p for _, p in bangs])

        torsion_atoms, torsion_mask, _ = _pad_atoms(per_type_torsion_atoms, 4)
        torsion_params = _pad_params(per_type_torsion_params, 5)
        improper_atoms, improper_mask, _ = _pad_atoms(per_type_improper_atoms, 4)
        improper_params = _pad_params(per_type_improper_params, 2)
        blen_atoms, blen_mask, _ = _pad_atoms(per_type_blen_atoms, 2)
        blen_params = _pad_params(per_type_blen_params, 2)
        bang_atoms, bang_mask, _ = _pad_atoms(per_type_bang_atoms, 3)
        bang_params = _pad_params(per_type_bang_params, 2)

        tables = {
            "torsion_atoms": torsion_atoms,
            "torsion_params": torsion_params,
            "torsion_mask": torsion_mask,
            "improper_atoms": improper_atoms,
            "improper_params": improper_params,
            "improper_mask": improper_mask,
            "bond_length_atoms": blen_atoms,
            "bond_length_params": blen_params,
            "bond_length_mask": blen_mask,
            "bond_angle_atoms": bang_atoms,
            "bond_angle_params": bang_params,
            "bond_angle_mask": bang_mask,
            # filled by _inter_torsions as poses need each connection
            "inter_torsions_by_pair": {},
            "source_propers": {},
        }
        self._bt_cache[key] = pbt.active_block_types, tables
        return tables

    def _inter_torsions(self, pbt: Any, tables: Dict[str, Any], key: Tuple[int, ...]):
        """Torsions and impropers across the connection ``(bt_A, conn_A, bt_B,
        conn_B)``, built when a pose first has it.

        A palette holds hundreds of block types and a pose joins few of them.
        """
        by_pair = tables["inter_torsions_by_pair"]
        if key not in by_pair:
            bt_A, conn_A, bt_B, conn_B = key
            rt_A, rt_B = pbt.active_block_types[bt_A], pbt.active_block_types[bt_B]
            # A slot that is not a connection of its block type carries no
            # bonded parameters.
            if conn_A >= len(rt_A.connections) or conn_B >= len(rt_B.connections):
                by_pair[key] = []
                return by_pair[key]
            # Fragments of one ligand score a torsion across a cut with the
            # parameters it has in the whole ligand.
            source = None
            if (
                getattr(rt_A, "is_ligand_fragment", False)
                and getattr(rt_B, "is_ligand_fragment", False)
                and rt_A.base_name == rt_B.base_name
            ):
                source = next(
                    (bt for bt in pbt.active_block_types if bt.name == rt_A.base_name),
                    None,
                )
            propers = None
            if source is not None:
                propers = tables["source_propers"].get(source.name)
                if propers is None:
                    propers = tables["source_propers"][source.name] = dict(
                        _subgraphs_for_block_type(source, self.gen_database)[0]
                    )
            by_pair[key] = _inter_residue_subgraphs_for_pair(
                rt_A, rt_B, conn_A, conn_B, self.gen_database, source, propers
            )
        return by_pair[key]

    # --------------------------------------------------------------- #
    def setup_for_pose_stack(self, pose_stack: Any, pbt: Any = None) -> GenBondedTermState:
        if pbt is None:
            pbt = pose_stack.packed_block_types
        tables = self._build_pbt_tables(pbt)

        block_type_ind = np.asarray(pose_stack.block_type_ind)  # [P, B]
        block_coord_offset = np.asarray(pose_stack.block_coord_offset)  # [P, B]

        P, _B = block_type_ind.shape

        def _gather(atoms_bt: np.ndarray, params_bt: np.ndarray, mask_bt: np.ndarray):
            safe_bt = np.where(block_type_ind >= 0, block_type_ind, 0)
            real_block = block_type_ind >= 0
            atoms_pb = atoms_bt[safe_bt]
            params_pb = params_bt[safe_bt]
            mask_pb = mask_bt[safe_bt] & real_block[:, :, None]
            offsets = block_coord_offset[:, :, None, None]
            valid = atoms_pb >= 0
            atoms_global = np.where(valid, atoms_pb + offsets, -1).astype(np.int32)
            return atoms_global, params_pb.astype(np.float32), mask_pb.astype(bool)

        t_atoms, t_params, t_mask = _gather(
            tables["torsion_atoms"], tables["torsion_params"], tables["torsion_mask"]
        )
        i_atoms, i_params, i_mask = _gather(
            tables["improper_atoms"],
            tables["improper_params"],
            tables["improper_mask"],
        )
        bl_atoms, bl_params, bl_mask = _gather(
            tables["bond_length_atoms"],
            tables["bond_length_params"],
            tables["bond_length_mask"],
        )
        ba_atoms, ba_params, ba_mask = _gather(
            tables["bond_angle_atoms"],
            tables["bond_angle_params"],
            tables["bond_angle_mask"],
        )

        # ---------- Inter-residue materialization ------------------- #
        irc = np.asarray(pose_stack.inter_residue_connections)  # [P, B, C, 2]

        inter_T_atoms_per_pose: List[List[Tuple[int, int, int, int]]] = []
        inter_T_params_per_pose: List[List[Tuple[float, ...]]] = []

        B = block_type_ind.shape[1]
        for pose in range(P):
            T_atoms: List[Tuple[int, int, int, int]] = []
            T_params: List[Tuple[float, ...]] = []
            for block_i in range(B):
                bt_i = int(block_type_ind[pose, block_i])
                if bt_i < 0:
                    continue
                n_conn_i = irc.shape[2]
                for conn_i in range(n_conn_i):
                    block_j = int(irc[pose, block_i, conn_i, 0])
                    conn_j = int(irc[pose, block_i, conn_i, 1])
                    if block_j < 0 or block_i >= block_j:
                        continue
                    bt_j = int(block_type_ind[pose, block_j])
                    if bt_j < 0:
                        continue
                    torsions_hit = self._inter_torsions(pbt, tables, (bt_i, conn_i, bt_j, conn_j))
                    if not torsions_hit:
                        continue
                    off_i = int(block_coord_offset[pose, block_i])
                    off_j = int(block_coord_offset[pose, block_j])
                    for atoms, is_on_B, params in torsions_hit:
                        g = tuple((a + off_j) if b else (a + off_i) for a, b in zip(atoms, is_on_B))
                        T_atoms.append(g)
                        T_params.append(params)
            inter_T_atoms_per_pose.append(T_atoms)
            inter_T_params_per_pose.append(T_params)

        max_len = max((len(x) for x in inter_T_atoms_per_pose), default=0)
        max_len = max(max_len, 1)
        inter_T_atoms = np.full((P, max_len, 4), -1, dtype=np.int32)
        inter_T_params = np.zeros((P, max_len, 7), dtype=np.float32)
        inter_T_mask = np.zeros((P, max_len), dtype=bool)
        for p, (atoms_l, params_l) in enumerate(
            zip(inter_T_atoms_per_pose, inter_T_params_per_pose)
        ):
            for j, (a, pa) in enumerate(zip(atoms_l, params_l)):
                inter_T_atoms[p, j, :] = a
                inter_T_params[p, j, :] = pa
                inter_T_mask[p, j] = True

        return GenBondedTermState(
            torsion_atoms=as_jnp(t_atoms),
            torsion_params=as_jnp(t_params),
            torsion_mask=as_jnp(t_mask),
            improper_atoms=as_jnp(i_atoms),
            improper_params=as_jnp(i_params),
            improper_mask=as_jnp(i_mask),
            bond_length_atoms=as_jnp(bl_atoms),
            bond_length_params=as_jnp(bl_params),
            bond_length_mask=as_jnp(bl_mask),
            bond_angle_atoms=as_jnp(ba_atoms),
            bond_angle_params=as_jnp(ba_params),
            bond_angle_mask=as_jnp(ba_mask),
            inter_torsion_atoms=as_jnp(inter_T_atoms),
            inter_torsion_params=as_jnp(inter_T_params),
            inter_torsion_mask=as_jnp(inter_T_mask),
        )

    # --------------------------------------------------------------- #
    def __call__(
        self,
        pose_stack: Any,
        term_state: GenBondedTermState,
        coords_override: Optional[jax.Array] = None,
    ) -> Dict[ScoreType, jax.Array]:
        coords = pose_stack.coords if coords_override is None else coords_override

        def _take_atoms(atoms: jax.Array) -> jax.Array:
            """``coords`` at ``atoms`` (``[P, M]``, ``-1`` in padding slots).

            Padding is sent out of range, where the gather reads zeros and
            the scatter-add of the reverse pass skips the slot. Clamping it
            to atom 0 would add every padded slot's zero cotangent to one
            address, which is slow on a GPU.
            """
            safe = jnp.where(atoms >= 0, atoms, coords.shape[1])
            idx = safe[:, :, None].repeat(3, axis=-1)
            return jnp.take_along_axis(coords, idx, axis=1, mode="fill", fill_value=0.0)

        def _gather_xyz(global_atoms: jax.Array) -> jax.Array:
            P, B, K, k = global_atoms.shape
            return _take_atoms(global_atoms.reshape(P, B * K * k)).reshape(P, B, K, k, 3)

        # Proper torsions ------------------------------------------- #
        ta = term_state.torsion_atoms
        txyz = _gather_xyz(ta)
        t_theta = dihedral_angle(txyz[..., 0, :], txyz[..., 1, :], txyz[..., 2, :], txyz[..., 3, :])
        tp = term_state.torsion_params
        t_E = gen_proper_E(
            t_theta,
            tp[..., 0],
            tp[..., 1],
            tp[..., 2],
            tp[..., 3],
            tp[..., 4],
        )
        t_E = jnp.where(term_state.torsion_mask, t_E, 0.0)
        proper_sum = jnp.sum(t_E, axis=(1, 2))  # [P]

        # Impropers ------------------------------------------------- #
        ia = term_state.improper_atoms
        ixyz = _gather_xyz(ia)
        i_theta = dihedral_angle(ixyz[..., 0, :], ixyz[..., 1, :], ixyz[..., 2, :], ixyz[..., 3, :])
        ip = term_state.improper_params
        i_E = gen_improper_E(i_theta, ip[..., 0], ip[..., 1])
        i_E = jnp.where(term_state.improper_mask, i_E, 0.0)
        imp_sum = jnp.sum(i_E, axis=(1, 2))  # [P]

        # Generic harmonic bond lengths ----------------------------- #
        bla = term_state.bond_length_atoms
        blxyz = _gather_xyz(bla)
        bl_d = distance(blxyz[..., 0, :], blxyz[..., 1, :])
        blp = term_state.bond_length_params
        bl_E = bond_length_E(bl_d, blp[..., 0], blp[..., 1])
        bl_E = jnp.where(term_state.bond_length_mask, bl_E, 0.0)
        bond_length_sum = jnp.sum(bl_E, axis=(1, 2))  # [P]

        # Generic harmonic bond angles ------------------------------ #
        baa = term_state.bond_angle_atoms
        baxyz = _gather_xyz(baa)
        ba_theta = pt_interior_angle(baxyz[..., 0, :], baxyz[..., 1, :], baxyz[..., 2, :])
        bap = term_state.bond_angle_params
        ba_E = bond_angle_E(ba_theta, bap[..., 0], bap[..., 1])
        ba_E = jnp.where(term_state.bond_angle_mask, ba_E, 0.0)
        bond_angle_sum = jnp.sum(ba_E, axis=(1, 2))  # [P]

        # Inter-residue proper torsions ----------------------------- #
        ita = term_state.inter_torsion_atoms  # [P, E, 4]
        inter_sum = jnp.zeros((coords.shape[0],), dtype=proper_sum.dtype)
        if ita.shape[1] > 0:
            P_, E_, k_ = ita.shape
            ixyz = _take_atoms(ita.reshape(P_, E_ * k_)).reshape(P_, E_, k_, 3)
            it_theta = dihedral_angle(
                ixyz[..., 0, :],
                ixyz[..., 1, :],
                ixyz[..., 2, :],
                ixyz[..., 3, :],
            )
            itp = term_state.inter_torsion_params
            it_E = gen_proper_E(
                it_theta,
                itp[..., 0],
                itp[..., 1],
                itp[..., 2],
                itp[..., 3],
                itp[..., 4],
            ) + gen_improper_E(it_theta, itp[..., 5], itp[..., 6])
            it_E = jnp.where(term_state.inter_torsion_mask, it_E, 0.0)
            inter_sum = jnp.sum(it_E, axis=1)

        return {
            ScoreType.gen_torsions: proper_sum + imp_sum + inter_sum,
            ScoreType.gen_bond_length: bond_length_sum,
            ScoreType.gen_bond_angle: bond_angle_sum,
        }


__all__ = ["GenBondedEnergyTerm", "GenBondedTermState"]
