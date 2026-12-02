"""Conversion between biotite AtomArrays and PoseStacks.

Counterpart of ``tmol.io._pose_stack_from_biotite``:
:func:`pose_stack_from_atom_array` and :func:`atom_array_from_pose_stack`.
Residue and atom names are mapped into a canonical form
(:func:`canonical_form_from_biotite`), from which
``jtmol.io.pose_stack_construction`` picks residue types and builds missing
hydrogens. The rotamer packer then rebuilds amino-acid side chains with
missing heavy atoms and, unless ``no_optH`` is set, places the hydrogens
whose position the input leaves open.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import attr
import biotite.structure as struc
import numpy as np

from jtmol.io.canonical_ordering import default_canonical_ordering, default_packed_block_types

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------- #
# BiotitePoseBuildContext (upstream PR #361)                             #
# --------------------------------------------------------------------- #


@attr.s(auto_attribs=True, frozen=True, slots=True)
class BiotitePoseBuildContext:
    """Frozen container threaded through the biotite -> PoseStack pipeline.

    Mirrors the upstream ``tmol.io.pose_stack_from_biotite.BiotitePoseBuildContext``
    dataclass of PR #361. Holds the (possibly ligand-extended)
    chemical database + canonical-ordering + packed-block-types triple
    plus the structured canonical-form dict that
    :func:`pose_stack_from_canonical_form` consumes.

    Fields
    ------
    chem_db:
        :class:`jtmol.database.chemical.ChemicalDatabase` - extended
        with ligand atom_types + residues if ``ligand_params_files``
        was supplied to :func:`build_context_from_biotite`.
    canonical_ordering:
        :class:`jtmol.io.canonical_ordering.CanonicalOrdering`: the
        default ordering, extended by the residue types of the ligand
        params files unless the caller supplied one.
    packed_block_types:
        :class:`jtmol.pose.packed_block_types.PackedBlockTypes`,
        extended the same way.
    canonical_form:
        The canonical-form dict returned by
        :func:`canonical_form_from_biotite` (numpy arrays keyed by
        ``chain_id`` / ``res_types`` / ``coords`` / etc.).
    ligand_params_files:
        Tuple of :class:`jtmol.ligand.params_file.LigandParamsFile`
        objects parsed from ``ligand_params_files``, or ``()``. Held so
        downstream callers can pick up per-atom partial charges and
        bonded params without re-parsing.
    """

    chem_db: Any
    canonical_ordering: Any
    packed_block_types: Any
    canonical_form: Dict[str, Any]
    ligand_params_files: Tuple[Any, ...] = ()


# --------------------------------------------------------------------- #
# CanonicalForm construction                                             #
# --------------------------------------------------------------------- #


def canonical_form_from_biotite(
    biotite_structure: Any,
    *,
    co: Optional[Any] = None,
    missing_density_distance_threshold: float = 2.4,
) -> Dict[str, Any]:
    """Convert a biotite ``AtomArray`` / ``AtomArrayStack`` to a canonical-form dict.

    The returned dict mirrors the upstream :class:`tmol.io.canonical_form.CanonicalForm`
    field layout as plain numpy arrays:

    * ``chain_id``        -- ``int32[n_poses, n_res]``
    * ``res_types``       -- ``int32[n_poses, n_res]``   (index into
      ``co.restype_io_equiv_classes``)
    * ``coords``          -- ``float32[n_poses, n_res, max_n_canonical_atoms, 3]``
    * ``chain_labels``    -- ``object[n_poses, n_res]``
    * ``res_labels``      -- ``int32[n_poses, n_res]``
    * ``residue_insertion_codes`` -- ``object[n_poses, n_res]``
    * ``atom_occupancy``  -- ``float32[n_poses, n_res, max_n_canonical_atoms]`` or None
    * ``atom_b_factor``   -- ``float32[n_poses, n_res, max_n_canonical_atoms]`` or None
    * ``res_not_connected`` -- ``bool[n_poses, n_res, 2]``
    """
    if co is None:
        co = default_canonical_ordering()

    # Normalise AtomArrayStack -> single stack with shape [n_poses, ...]
    if isinstance(biotite_structure, struc.AtomArrayStack):
        n_poses = int(biotite_structure.coord.shape[0])
        template = biotite_structure[0]
    else:
        n_poses = 1
        template = biotite_structure

    known_residues = set(getattr(co, "restype_io_equiv_classes", ()) or ())
    restype_to_index = {
        name: i for i, name in enumerate(getattr(co, "restype_io_equiv_classes", ()) or ())
    }
    max_n_atoms = int(getattr(co, "max_n_canonical_atoms", 0) or 0)

    starts = struc.get_residue_starts(template, add_exclusive_stop=True).tolist()
    res_slices = zip(starts[:-1], starts[1:])

    # Filter out residues whose 3lc isn't known to the canonical ordering.
    valid_residues: List[Tuple[int, int, str]] = []
    for start, end in res_slices:
        res_name = str(template.res_name[start])
        if res_name == "HOH":
            continue
        if res_name not in known_residues:
            logger.warning("Unrecognised residue name %r; skipping", res_name)
            continue
        valid_residues.append((start, end, res_name))

    n_res = len(valid_residues)

    # Allocate outputs.
    coords = np.full((n_poses, n_res, max(max_n_atoms, 1), 3), np.nan, dtype=np.float32)
    res_types = np.zeros((n_poses, n_res), dtype=np.int32)
    chain_id_int = np.zeros((n_poses, n_res), dtype=np.int32)
    chain_labels = np.empty((n_poses, n_res), dtype=object)
    res_labels = np.zeros((n_poses, n_res), dtype=np.int32)
    ins_codes = np.empty((n_poses, n_res), dtype=object)
    chain_labels[:] = ""
    ins_codes[:] = ""

    # Get biotite arrays in a shape-uniform way.
    if isinstance(biotite_structure, struc.AtomArrayStack):
        all_coords = np.asarray(biotite_structure.coord, dtype=np.float32)
        # Annotations come from the template (they're identical across poses).
    else:
        all_coords = np.asarray(template.coord, dtype=np.float32)[np.newaxis, :]
    atom_names_arr = np.asarray(template.atom_name)
    chain_id_arr = np.asarray(template.chain_id)
    res_id_arr = np.asarray(template.res_id)
    ins_code_arr = np.asarray(getattr(template, "ins_code", np.array([""] * len(template))))
    b_factor_arr = np.asarray(
        getattr(template, "b_factor", np.zeros(len(template), dtype=np.float32)),
        dtype=np.float32,
    )
    occ_arr = np.asarray(
        getattr(template, "occupancy", np.ones(len(template), dtype=np.float32)),
        dtype=np.float32,
    )
    has_bfactor = hasattr(template, "b_factor")
    has_occupancy = hasattr(template, "occupancy")

    b_factors = (
        np.zeros((n_poses, n_res, max(max_n_atoms, 1)), dtype=np.float32) if has_bfactor else None
    )
    occupancy = (
        np.ones((n_poses, n_res, max(max_n_atoms, 1)), dtype=np.float32) if has_occupancy else None
    )

    chain_label_to_int: Dict[str, int] = {}
    for i_res, (start, end, res_name) in enumerate(valid_residues):
        res_types[:, i_res] = restype_to_index.get(res_name, 0)
        chain_str = str(chain_id_arr[start])
        chain_labels[:, i_res] = chain_str
        if chain_str not in chain_label_to_int:
            chain_label_to_int[chain_str] = len(chain_label_to_int)
        chain_id_int[:, i_res] = chain_label_to_int[chain_str]
        try:
            res_labels[:, i_res] = int(res_id_arr[start])
        except (TypeError, ValueError):
            res_labels[:, i_res] = 0
        ins_codes[:, i_res] = str(ins_code_arr[start]) if start < len(ins_code_arr) else ""

        # Map each atom of the residue into the canonical slot for res_name.
        for k in range(start, end):
            at_name = str(atom_names_arr[k])
            canon_idx = co.atom_index(res_name, at_name)
            if canon_idx < 0 or canon_idx >= max_n_atoms:
                continue
            for p in range(n_poses):
                coords[p, i_res, canon_idx] = all_coords[p, k]
            if b_factors is not None:
                b_factors[:, i_res, canon_idx] = float(b_factor_arr[k])
            if occupancy is not None:
                occupancy[:, i_res, canon_idx] = float(occ_arr[k])

    # res_not_connected based on same-chain consecutive residues.
    res_not_connected = np.zeros((n_poses, n_res, 2), dtype=bool)
    if n_res > 0:
        res_not_connected[:, 0, 0] = True
        res_not_connected[:, -1, 1] = True
        for i in range(n_res - 1):
            same_chain = chain_id_int[0, i] == chain_id_int[0, i + 1]
            if not same_chain:
                res_not_connected[:, i, 1] = True
                res_not_connected[:, i + 1, 0] = True

    if missing_density_distance_threshold > 0 and n_res > 1:
        _break_polymer_gaps(
            res_not_connected,
            chain_id_int[0],
            [name for _, _, name in valid_residues],
            coords,
            co,
            missing_density_distance_threshold,
        )

    return {
        "chain_id": chain_id_int,
        "res_types": res_types,
        "coords": coords,
        "chain_labels": chain_labels,
        "res_labels": res_labels,
        "residue_insertion_codes": ins_codes,
        "atom_occupancy": occupancy,
        "atom_b_factor": b_factors,
        "disulfides": None,
        "res_not_connected": res_not_connected,
        "covalent_bonds": [_covalent_bonds_from_biotite(template, valid_residues, co)] * n_poses,
        "metal_coordination": _declared_metal_bonds(template, valid_residues, co, n_poses),
    }


def _covalent_bonds_from_biotite(template: Any, valid_residues, co: Any) -> List[tuple]:
    """Bonds between residues that are not polymer bonds, as ``(residue, atom
    name, residue, atom name)`` over the kept residues.

    A polymer bond joins one residue's ``up`` atom to another's ``down``
    atom. Bonds to hydrogens and to metals are not attachments. Pose
    construction leaves a bond between two cysteine SG atoms to disulfide
    detection.
    """
    bonds = getattr(template, "bonds", None)
    ports = getattr(co, "polymer_conn_inds", None)
    if bonds is None or ports is None:
        return []
    residue_of = np.full(len(template), -1, dtype=np.int64)
    for i, (start, end, _) in enumerate(valid_residues):
        residue_of[start:end] = i
    classes = list(co.restype_io_equiv_classes)

    def port(res_name: str, table) -> Optional[str]:
        index = table[classes.index(res_name)]
        return co.restypes_ordered_atom_names[res_name][index] if index >= 0 else None

    def canonical(res_name: str, atom_name: str) -> str:
        index = co.atom_index(res_name, atom_name)
        return co.restypes_ordered_atom_names[res_name][index] if index >= 0 else atom_name

    element = np.char.upper(template.element.astype(str))
    # a bond to a metal is a coordination bond however the input types it
    is_metal = _is_metal(template)
    out = []
    for a, b, bond_type in bonds.as_array():
        ra, rb = int(residue_of[a]), int(residue_of[b])
        if ra < 0 or rb < 0 or ra == rb or "H" in (element[a], element[b]):
            continue
        if is_metal[a] or is_metal[b]:
            continue
        if int(bond_type) == int(struc.BondType.COORDINATION):
            continue
        res_a, res_b = valid_residues[ra][2], valid_residues[rb][2]
        name_a = canonical(res_a, str(template.atom_name[a]))
        name_b = canonical(res_b, str(template.atom_name[b]))
        if (
            name_a == port(res_a, ports.up_atom_for_co_restype)
            and name_b == port(res_b, ports.down_atom_for_co_restype)
        ) or (
            name_b == port(res_b, ports.up_atom_for_co_restype)
            and name_a == port(res_a, ports.down_atom_for_co_restype)
        ):
            continue
        out.append((ra, name_a, rb, name_b))
    return out


def _is_metal(template: Any) -> np.ndarray:
    """Per atom, whether its element is one the metal table coordinates."""
    from jtmol.database.chemical import metal_table

    metals = [ion["element"].upper() for ion in metal_table()["ions"]]
    return np.isin(np.char.upper(np.asarray(template.element, dtype=str)), metals)


def _declared_metal_bonds(template, valid_residues, co, n_poses) -> np.ndarray:
    """``(pose, metal residue, donor residue, donor canonical atom)`` for each
    bond the input declares between a metal and another residue: a PDB's
    CONECT record or a CIF's metalc row. The site is left to detection."""
    if template.bonds is None or not len(valid_residues):
        return np.zeros((0, 4), dtype=np.int64)
    is_metal = _is_metal(template)
    if not is_metal.any():
        return np.zeros((0, 4), dtype=np.int64)
    res_of_atom = np.full(template.array_length(), -1, dtype=np.int64)
    for i_res, (start, end, _) in enumerate(valid_residues):
        res_of_atom[start:end] = i_res
    rows = set()
    for atom1, atom2, _ in template.bonds.as_array():
        if is_metal[atom2] and not is_metal[atom1]:
            atom1, atom2 = atom2, atom1
        if not is_metal[atom1] or is_metal[atom2]:
            continue
        metal, donor = int(res_of_atom[atom1]), int(res_of_atom[atom2])
        if metal < 0 or donor < 0 or metal == donor:
            continue
        donor_atom = co.atom_index(valid_residues[donor][2], str(template.atom_name[atom2]))
        if donor_atom >= 0:
            rows.add((metal, donor, donor_atom))
    return np.array(
        [(p, *row) for p in range(n_poses) for row in sorted(rows)], dtype=np.int64
    ).reshape(-1, 4)


def _break_polymer_gaps(
    res_not_connected: np.ndarray,
    chain_id: np.ndarray,
    res_names: Sequence[str],
    coords: np.ndarray,
    co: Any,
    threshold: float,
) -> None:
    """In place: unbond neighbours whose connection atoms are too far apart.

    The test is upstream's: the last mainchain atom of residue ``i`` (C) and
    the first of residue ``i + 1`` (N), further apart than ``threshold`` in
    every pose. A pair with either atom unresolved stays bonded.
    """
    mainchain = co.restypes_mainchain_atoms
    for i in range(len(res_names) - 1):
        if chain_id[i] != chain_id[i + 1]:
            continue
        mc_i, mc_j = mainchain.get(res_names[i]), mainchain.get(res_names[i + 1])
        if not mc_i or not mc_j:
            continue
        up = coords[:, i, co.atom_index(res_names[i], mc_i[-1])]
        down = coords[:, i + 1, co.atom_index(res_names[i + 1], mc_j[0])]
        # NaN distances compare False, which keeps an unresolved pair bonded.
        if np.all(np.linalg.norm(up - down, axis=-1) > threshold):
            res_not_connected[:, i, 1] = True
            res_not_connected[:, i + 1, 0] = True


# --------------------------------------------------------------------- #
# End-to-end builder                                                     #
# --------------------------------------------------------------------- #


def _derived_types_for_param_db(
    chem_db: Any,
    ligand_params_files: Sequence[Any],
    *,
    strict_atom_types: bool = False,
) -> Tuple[Any, Tuple[Any, ...], Tuple[str, ...]]:
    """Return ``(extended_chem_db, parsed_params_files, ligand_3lcs)``.

    Delegates to :func:`jtmol.ligand.params_io.extend_db_from_yaml` and
    returns the per-residue ``name3`` values so callers can extend their
    canonical-ordering palettes. It reads ``.tmol`` YAML files and types
    no atoms itself, so it does not need RDKit.
    """
    from jtmol.ligand.params_io import extend_db_from_yaml

    extended, parsed = extend_db_from_yaml(
        chem_db, ligand_params_files, strict_atom_types=strict_atom_types
    )
    ligand_3lcs: List[str] = []
    seen: set = set()
    for lp in parsed:
        for res in lp.residues:
            if res.name3 not in seen:
                seen.add(res.name3)
                ligand_3lcs.append(res.name3)
    return extended, parsed, tuple(ligand_3lcs)


def _extended_co_pbt_for_ligands(
    parsed_files: Sequence[Any],
) -> Tuple[Any, Any]:
    """Return ``(canonical_ordering, packed_block_types)`` extended with
    the ligand restypes parsed from ``parsed_files``.

    The protein half reproduces the default 20-AA (+ termini variant)
    palette exactly; the ligand restypes are appended on top. The
    generic-potential ligand atom types are in ``chemical.yaml``
    (upstream PR #361), so the default patched chem-db resolves them and
    building the ligand ``RefinedResidueType`` (icoors -> ideal coords)
    and packing it needs no extra atom-type bookkeeping.
    """
    from jtmol.chemical.patched_chemdb import default_patched_chemdb
    from jtmol.chemical.restypes import _refined_from_raw
    from jtmol.io.canonical_ordering import CanonicalOrdering
    from jtmol.pose.packed_block_types import PackedBlockTypes

    ligand_raws = [res for lp in parsed_files for res in lp.residues]

    # Canonical ordering: default protein residues + ligand residues.
    patched = default_patched_chemdb()
    base_pbt = PackedBlockTypes.default()
    canonical_set = {bt.name3 for bt in base_pbt.active_block_types}
    protein_res = [r for r in patched.residues if getattr(r, "name3", None) in canonical_set]

    class _MiniDb:
        __slots__ = ("residues",)

    mini = _MiniDb()
    mini.residues = tuple(protein_res) + tuple(ligand_raws)
    co = CanonicalOrdering.from_chemdb(mini)

    # PackedBlockTypes: the default palette, then ligands.
    ligand_refined = [_refined_from_raw(r) for r in ligand_raws]

    # Carry per-atom partial charges (parsed from the ``.tmol`` elec
    # block) on each ligand RefinedResidueType so the fa_elec term picks
    # them up via ``_charges_for_block_type``. Keyed {res_name: {atom: q}}.
    ligand_charges: Dict[str, Dict[str, float]] = {}
    for lp in parsed_files:
        for (res_name, atom_name), q in getattr(lp, "atom_charges", {}).items():
            ligand_charges.setdefault(res_name, {})[atom_name] = float(q)
    for rr in ligand_refined:
        q = ligand_charges.get(rr.name) or ligand_charges.get(rr.name3)
        if q:
            rr.elec_partial_charges = q

    pbt = PackedBlockTypes.from_restypes(
        base_pbt.chem_db,
        list(base_pbt.active_block_types) + ligand_refined,
    )
    return co, pbt


def build_context_from_biotite(
    biotite_structure: Any,
    *,
    canonical_ordering: Optional[Any] = None,
    packed_block_types: Optional[Any] = None,
    chem_db: Optional[Any] = None,
    missing_density_distance_threshold: float = 2.4,
    prepare_ligands: bool = False,
    ligand_ph: float = 7.0,
    strict_atom_types: bool = False,
    ligand_params_files: Optional[Sequence[Any]] = None,
) -> "BiotitePoseBuildContext":
    """Build a :class:`BiotitePoseBuildContext` from a biotite structure.

    The context for a structure whose ligands come from params files. The
    signature follows upstream PR #361:

    * ``ligand_params_files`` - list of ``.xtal-lig.mmff94.tmol`` YAML
      files. When supplied, the returned context's ``chem_db`` is
      extended with the parsed atom_types + residues. Needs no RDKit.
    * ``prepare_ligands`` - ``True`` raises ``NotImplementedError``. This
      function reads params files only; :func:`build_context_from_atom_array`
      prepares ligands.
    * ``ligand_ph`` / ``strict_atom_types`` - ``ligand_ph`` is unused;
      ``strict_atom_types`` is forwarded to
      :func:`extend_db_from_yaml`.
    """

    if prepare_ligands:
        # This context reads params files only.
        raise NotImplementedError(
            "build_context_from_biotite reads ligand params files and does "
            "not prepare ligands. Call build_context_from_atom_array(..., "
            "prepare_ligands=True), which needs RDKit and Open Babel "
            "(pip install 'jtmol[ligand]'), or pass ligand_params_files=[...]."
        )

    parsed_files: Tuple[Any, ...] = ()
    extra_3lcs: Tuple[str, ...] = ()
    if ligand_params_files:
        chem_db, parsed_files, extra_3lcs = _derived_types_for_param_db(
            chem_db,
            ligand_params_files,
            strict_atom_types=strict_atom_types,
        )

    if parsed_files:
        # Extend co/pbt so the ligand 3lc enters the canonical ordering
        # and the ligand restype lands in the packed block types
        # (upstream PR #361). Caller-supplied co/pbt take precedence.
        ext_co, ext_pbt = _extended_co_pbt_for_ligands(parsed_files)
        co = canonical_ordering or ext_co
        pbt = packed_block_types or ext_pbt
    else:
        co = canonical_ordering or default_canonical_ordering()
        pbt = packed_block_types or default_packed_block_types()

    cf = canonical_form_from_biotite(
        biotite_structure,
        co=co,
        missing_density_distance_threshold=missing_density_distance_threshold,
    )

    if chem_db is None:
        from jtmol.database.chemical import ChemicalDatabase as _CD

        chem_db = _CD.get_default()

    return BiotitePoseBuildContext(
        chem_db=chem_db,
        canonical_ordering=co,
        packed_block_types=pbt,
        canonical_form=cf,
        ligand_params_files=parsed_files,
    )


@attr.s(auto_attribs=True, frozen=True)
class PoseBuildContext:
    """What pose construction needs besides coordinates, for reuse across
    structures that share the same prepared residues.

    ``generated_names`` holds the names of the residue types added to the
    default database.
    """

    canonical_ordering: Any
    packed_block_types: Any
    parameter_database: Any
    fragment_definitions: Tuple[Any, ...] = ()
    cut_covalent_partners: frozenset = frozenset()
    generated_names: frozenset = frozenset()


_LIGAND_HYDROGENS = ("names", "input", "rebuild")


def _with_input_hydrogens(biotite_structure: Any, ph: float, chemdb: Any) -> Any:
    """The structure with the atoms its residues outside ``chemdb`` declare
    and lack: heavy atoms of the component at NaN, and hydrogens at ``ph``."""
    from jtmol.io.protonation import (
        _database_forms,
        _with_atomworks_hydrogens,
        _with_declared_atoms,
    )

    from jtmol.ligand._atomworks_compat import component_template

    forms = _database_forms(chemdb)
    structure = _with_atomworks_hydrogens(
        _with_declared_atoms(biotite_structure, forms), ph=ph, forms=forms
    )
    # Upstream's reader hands preparation the component definitions of the
    # input. Here they are the dictionary's, with its leaving-atom flags.
    template = structure[0] if isinstance(structure, struc.AtomArrayStack) else structure
    registry = {}
    for name in sorted(set(template.res_name.tolist())):
        component = component_template(name)
        if component is not None:
            registry[str(name).upper()] = component
    if structure is biotite_structure:
        structure = structure.copy()
    structure._custom_ccd_registry = registry
    return structure


def build_context_from_atom_array(
    biotite_structure: Any,
    param_db: Optional[Any] = None,
    prepare_ligands: bool = False,
    ligand_ph: float = 7.4,
    strict_atom_types: bool = False,
    strict_ligands: bool = True,
    ligand_params_files: Optional[Sequence[str]] = None,
    chem_comp_types: Optional[dict] = None,
    ligand_seed: Optional[int] = None,
    ligand_hydrogens: str = "names",
) -> PoseBuildContext:
    """Build the structure-independent construction context.

    Counterpart of ``tmol.io.build_context_from_atom_array``. With
    ``prepare_ligands`` the residues of ``biotite_structure`` that the
    database does not hold are parameterised by
    :func:`jtmol.ligand.prepare_ligands` and added to a copy of ``param_db``.
    The block types are the default palette, the metal ions and clusters the
    structure holds, and every residue type preparation added.
    """
    if ligand_hydrogens not in _LIGAND_HYDROGENS:
        raise ValueError(f"ligand_hydrogens must be one of {_LIGAND_HYDROGENS}")
    from jtmol.database import ParameterDatabase
    from jtmol.io.canonical_ordering import CanonicalOrdering
    from jtmol.pose.packed_block_types import PackedBlockTypes

    base_db = param_db or ParameterDatabase.get_default()
    db = base_db
    fragment_definitions: Tuple[Any, ...] = ()
    cut_partners: frozenset = frozenset()
    if prepare_ligands:
        from jtmol.ligand import prepare_ligands as _prepare_ligands

        structure = _with_input_hydrogens(biotite_structure, ligand_ph, db.chemical)
        db, _, fragment_definitions, cut_partners = _prepare_ligands(
            structure,
            param_db=db,
            ph=ligand_ph,
            strict_atom_types=strict_atom_types,
            params_files=ligand_params_files,
            strict_ligands=strict_ligands,
            return_fragment_definitions=True,
            return_cut_partners=True,
            chem_comp_types=chem_comp_types,
            seed=ligand_seed,
            input_hydrogen_names=ligand_hydrogens != "rebuild",
        )
    elif ligand_params_files:
        from jtmol.ligand import inject_params_files

        db = inject_params_files(db, ligand_params_files, strict_atom_types=strict_atom_types)

    default_names = {r.name for r in ParameterDatabase.get_default().chemical.residues}
    palette = {bt.name for bt in default_packed_block_types().active_block_types}
    generated = frozenset(r.name for r in db.chemical.residues if r.name not in default_names)
    # Metal ions and clusters stay out of the default palette; the ones this
    # structure holds join it, as in a load without preparation.
    template = (
        biotite_structure[0]
        if isinstance(biotite_structure, struc.AtomArrayStack)
        else biotite_structure
    )
    present = set(np.unique(np.asarray(template.res_name, dtype=str)).tolist())
    # Preparation evolves residue types in place of rebuilding them, so the
    # derived tables of a generated type are recomputed from its raw fields.
    from jtmol.chemical.restypes import _refined_from_raw

    active = [
        _refined_from_raw(r) if r.name in generated else r
        for r in db.chemical.residues
        if r.name in generated
        or r.name in palette
        or (r.metal_sites and r.io_equiv_class in present)
    ]

    class _Residues:
        residues = tuple(active)

    return PoseBuildContext(
        canonical_ordering=CanonicalOrdering.from_chemdb(_Residues),
        packed_block_types=PackedBlockTypes.from_restypes(db.chemical, active),
        parameter_database=db,
        fragment_definitions=tuple(fragment_definitions),
        cut_covalent_partners=frozenset(cut_partners),
        generated_names=generated,
    )


def _without_regenerated_hydrogens(biotite_structure: Any, context: PoseBuildContext):
    """The structure without the hydrogens of residue types that regenerate
    them, so that construction rebuilds them from the types' internal
    coordinates."""
    regenerated = sorted(
        {
            bt.io_equiv_class
            for bt in context.packed_block_types.active_block_types
            if bt.hydrogens_regenerated
        }
    )
    template = (
        biotite_structure[0]
        if isinstance(biotite_structure, struc.AtomArrayStack)
        else biotite_structure
    )
    drop = np.isin(template.res_name, regenerated) & np.isin(
        np.char.upper(template.element.astype(str)), ("H", "D")
    )
    return biotite_structure[..., ~drop] if drop.any() else biotite_structure


def _with_metal_classes(biotite_structure: Any, co: Any, pbt: Any) -> Tuple[Any, Any]:
    """``(co, pbt)`` widened by the metal ions and clusters the structure holds.

    They are outside the default palette, so a structure without metals is
    packed no wider than before.
    """
    template = (
        biotite_structure[0]
        if isinstance(biotite_structure, struc.AtomArrayStack)
        else biotite_structure
    )
    names = set(np.unique(np.asarray(template.res_name, dtype=str)).tolist())
    metals = {
        r.io_equiv_class
        for r in pbt.chem_db.residues
        if r.metal_sites and r.io_equiv_class in names
    }
    if not metals:
        return co, pbt
    from jtmol.io.canonical_ordering import full_canonical_ordering

    return full_canonical_ordering(), pbt.with_residue_classes(metals)


def pose_stack_from_atom_array(
    biotite_structure: Any,
    *,
    canonical_ordering: Optional[Any] = None,
    packed_block_types: Optional[Any] = None,
    missing_density_distance_threshold: float = 2.4,
    ligand_params_files: Optional[Sequence[Any]] = None,
    no_optH: bool = False,
    packer_seed: Optional[int] = None,
    param_db: Optional[Any] = None,
    prepare_ligands: bool = False,
    ligand_ph: float = 7.4,
    strict_atom_types: bool = False,
    strict_ligands: bool = True,
    chem_comp_types: Optional[dict] = None,
    ligand_seed: Optional[int] = None,
    ligand_hydrogens: str = "names",
    return_context: bool = False,
    context: Optional[PoseBuildContext] = None,
    **kwargs: Any,
):
    """Build a :class:`PoseStack` from a biotite ``AtomArray`` / ``AtomArrayStack``.

    Counterpart of ``tmol.pose_stack_from_atom_array``. Upstream's ``device``
    argument has no counterpart. Waters and residues the canonical ordering
    does not know are dropped; a ligand enters through
    ``ligand_params_files`` or, with ``prepare_ligands``, is parameterised
    by :func:`jtmol.ligand.prepare_ligands`. Metal ions and clusters of the
    database are read without a parameter file: the palette is widened by
    the ones the structure holds and each is coordinated as
    ``pose_stack_from_canonical_form`` describes.

    Parameters
    ----------
    biotite_structure:
        Input ``AtomArray`` (single model) or ``AtomArrayStack`` (NMR).
    canonical_ordering:
        Optional :class:`CanonicalOrdering`. Defaults to
        :func:`~jtmol.io.canonical_ordering.default_canonical_ordering`.
    packed_block_types:
        Optional :class:`PackedBlockTypes`. Defaults to
        :func:`~jtmol.io.canonical_ordering.default_packed_block_types`.
    missing_density_distance_threshold:
        Å threshold above which an adjacent-residue connection is treated
        as broken. Set to 0 to disable. Default 2.4.
    no_optH:
        True keeps the input's hydrogens and builds each missing one from
        its residue type's ideal internal coordinates. False, the default as
        upstream's, then packs the hydrogens: hydroxyl and thiol hydrogens,
        ASN, GLN and HIS flips and HIS tautomers are chosen by
        :class:`~jtmol.pack.rotamer.OptHSampler` under the beta2016 score
        function. Either way an amino acid with missing side-chain heavy
        atoms gets its side chain rebuilt from Dunbrack rotamers. Packing
        compiles the rotamer energies on first use, which takes minutes.
    packer_seed:
        Seed of the packer that places hydrogens and rebuilds side chains.
    **kwargs:
        Forwarded to ``jtmol.io.pose_stack_construction.pose_stack_from_canonical_form``.

    Returns
    -------
    PoseStack
        A ``PoseStack`` built from the canonical form.
    """
    from jtmol.io.pose_stack_construction import pose_stack_from_canonical_form

    if context is not None and (param_db is not None or prepare_ligands or ligand_params_files):
        raise ValueError(
            "Pass either context= or param_db=/prepare_ligands/ligand_params_files, "
            "not both; the context already carries its parameter database."
        )
    if context is not None or prepare_ligands or param_db is not None or return_context:
        if context is None:
            context = build_context_from_atom_array(
                biotite_structure,
                param_db=param_db,
                prepare_ligands=prepare_ligands,
                ligand_ph=ligand_ph,
                strict_atom_types=strict_atom_types,
                strict_ligands=strict_ligands,
                ligand_params_files=ligand_params_files,
                chem_comp_types=chem_comp_types,
                ligand_seed=ligand_seed,
                ligand_hydrogens=ligand_hydrogens,
            )
        structure = _with_input_hydrogens(
            biotite_structure, ligand_ph, context.parameter_database.chemical
        )
        # A fragment keeps the hydrogen coordinates it is given, so the ligand
        # is cut before the hydrogens of regenerating types are dropped.
        fragment_mapping = None
        if context.fragment_definitions:
            from jtmol.ligand._fragmentation import _expand_fragmented_ligands

            structure, fragment_mapping = _expand_fragmented_ligands(
                structure, context.fragment_definitions
            )
        if ligand_hydrogens != "input":
            structure = _without_regenerated_hydrogens(structure, context)
        co = context.canonical_ordering
        cf = canonical_form_from_biotite(
            structure,
            co=co,
            missing_density_distance_threshold=missing_density_distance_threshold,
        )
        pose, block_has_missing_atoms = pose_stack_from_canonical_form(
            {**cf, "canonical_ordering": co},
            context.packed_block_types,
            packer_atoms=_PackerAtoms(context.parameter_database),
            **kwargs,
        )
        if fragment_mapping is not None:
            from jtmol.ligand._fragmentation import _apply_fragment_connections

            pose = _apply_fragment_connections(pose, fragment_mapping)
        if block_has_missing_atoms.any() or not no_optH:
            mapping = pose.split_block_mapping
            pose = _pack_at_load(
                pose,
                block_has_missing_atoms,
                no_optH,
                packer_seed,
                context.parameter_database,
            ).replace(split_block_mapping=mapping)
        return (pose, context) if return_context else pose

    # A ligand's residue type has to be in the canonical ordering and the
    # packed block types before its atoms can be mapped.
    if ligand_params_files:
        ctx = build_context_from_biotite(
            biotite_structure,
            canonical_ordering=canonical_ordering,
            packed_block_types=packed_block_types,
            missing_density_distance_threshold=missing_density_distance_threshold,
            ligand_params_files=ligand_params_files,
        )
        cf, pbt, co = ctx.canonical_form, ctx.packed_block_types, ctx.canonical_ordering
    else:
        co = canonical_ordering or default_canonical_ordering()
        pbt = packed_block_types or default_packed_block_types()
        if canonical_ordering is None and packed_block_types is None:
            co, pbt = _with_metal_classes(biotite_structure, co, pbt)
        cf = canonical_form_from_biotite(
            biotite_structure,
            co=co,
            missing_density_distance_threshold=missing_density_distance_threshold,
        )
    # the construction resolves the integer res_types through the ordering
    pose_stack, block_has_missing_atoms = pose_stack_from_canonical_form(
        {**cf, "canonical_ordering": co},
        pbt,
        packer_atoms=_PackerAtoms(),
        **kwargs,
    )
    if not block_has_missing_atoms.any() and no_optH:
        return pose_stack
    return _pack_at_load(pose_stack, block_has_missing_atoms, no_optH, packer_seed)


class _PackerAtoms:
    """Given a block type, the atoms rotamer packing places: the side chain
    of an amino acid a Dunbrack or fixed-conformer sampler covers."""

    def __init__(self, param_db: Any = None):
        self.param_db = param_db

    def __call__(self, bt: Any) -> np.ndarray:
        from jtmol.pack.rotamer.kinforest import sidechain_atoms

        placed = np.zeros(bt.n_atoms, dtype=bool)
        for sampler in _load_samplers(self.param_db):
            if sampler.defines_rotamers_for_rt(bt):
                placed |= sidechain_atoms(bt, sampler.first_sc_atoms_for_rt(bt))
        return placed


_OPTH_CONSTANT_TERMS = ("disulfide", "omega", "rama", "ref", "na_torsion", "na_torsion_well")


# Samplers and score functions by ``id`` of their parameter database. Each
# entry holds the database too, which keeps its id from being reused.
# The last few databases only; a session that alternates between more
# prepared contexts than this rebuilds them.
_PACKING: dict = {}
_PACKING_KEPT = 4


def _packing_for(param_db: Any) -> dict:
    from jtmol.database import ParameterDatabase

    param_db = param_db or ParameterDatabase.get_default()
    entry = _PACKING.get(id(param_db))
    if entry is None:
        while len(_PACKING) >= _PACKING_KEPT:
            _PACKING.pop(next(iter(_PACKING)))
        entry = _PACKING[id(param_db)] = {"param_db": param_db}
    return entry


def _load_samplers(param_db: Any = None):
    """The Dunbrack and fixed-conformer samplers shared by every load from
    one parameter database."""
    entry = _packing_for(param_db)
    if "samplers" not in entry:
        from jtmol.pack.rotamer import (
            FixedAAChiSampler,
            create_dunbrack_sampler_from_database,
        )

        entry["samplers"] = (
            create_dunbrack_sampler_from_database(entry["param_db"]),
            FixedAAChiSampler(),
        )
    return entry["samplers"]


def _load_score_function(for_opth_only: bool, param_db: Any = None):
    """beta2016; for hydrogen placement alone, without the terms that no
    hydrogen placement, flip or tautomer changes."""
    entry = _packing_for(param_db)
    if ("sfxn", for_opth_only) not in entry:
        from jtmol.score import beta2016_score_function
        from jtmol.score.score_types import ScoreType

        sfxn = beta2016_score_function(param_db=entry["param_db"])
        if for_opth_only:
            for name in _OPTH_CONSTANT_TERMS:
                sfxn.set_weight(ScoreType[name], 0.0)
        entry[("sfxn", for_opth_only)] = sfxn
    return entry[("sfxn", for_opth_only)]


def _pack_at_load(pose_stack, block_has_missing_atoms, no_optH, packer_seed, param_db: Any = None):
    from jtmol.pack.build_missing_sidechains import build_missing_sidechains

    packed = build_missing_sidechains(
        pose_stack,
        _load_score_function(not block_has_missing_atoms.any(), param_db),
        _load_samplers(param_db)[0],
        block_has_missing_atoms,
        no_optH=no_optH,
        seed=packer_seed,
    )
    if not bool(np.isfinite(np.asarray(packed.coords)).all()):
        raise ValueError("the packer left atoms without coordinates")
    return packed


def atom_array_from_pose_stack(pose_stack: Any, merge_fragments: bool = True) -> Any:
    """Convert a PoseStack to an AtomArray, or an AtomArrayStack for several poses.

    Ligand fragments get their original residue identity back unless
    ``merge_fragments`` is false.

    Counterpart of ``tmol.atom_array_from_pose_stack``. Atoms keep each block
    type's order and carry the labels, occupancies and B-factors of
    ``pose_stack.pdb_info``. Bonds within a residue take their order from
    biotite's component dictionary and are of unknown order where it has no
    entry; inter-residue connections are single bonds, a metal's bond to its
    donor among them, which is how a written file carries the coordination
    back. A residue type's virtual atoms (a metal's site directions) are
    left out. Poses of a stack must share residue types and connections.
    """
    import biotite.structure.info as info

    pbt = pose_stack.packed_block_types
    bti = np.asarray(pose_stack.block_type_ind)
    irc = np.asarray(pose_stack.inter_residue_connections)
    if not (np.all(bti == bti[:1]) and np.all(irc == irc[:1])):
        raise ValueError(
            "poses with different residue types or connections cannot share "
            "one AtomArrayStack; convert them one at a time"
        )
    n_poses = bti.shape[0]
    offsets = np.asarray(pose_stack.block_coord_offset)[0]
    pdb_info = pose_stack.pdb_info
    if pdb_info is None:
        from jtmol.io.chain_deduction import chain_inds_for_pose_stack
        from jtmol.pose.pdb_info import PDBInfo

        chain_id = pose_stack.chain_id
        if chain_id is None:
            chain_id = chain_inds_for_pose_stack(pose_stack)
        pdb_info = PDBInfo.default(bti, chain_id, int(pose_stack.coords.shape[1]))
    element_for_type = {t.name: t.element for t in pbt.chem_db.atom_types}

    atom_ind, fields, bonds = [], [], []
    # per block, where each of its written atoms lands; a virtual atom (a
    # metal's site direction) is not written
    written = {}
    for block in np.flatnonzero(bti[0] >= 0):
        bt = pbt.active_block_types[int(bti[0, block])]
        virtual = set(bt.properties.virtual)
        written[block] = {}
        for i, atom in enumerate(bt.atoms):
            if atom.name in virtual:
                continue
            written[block][atom.name] = len(atom_ind)
            atom_ind.append(offsets[block] + i)
            fields.append(
                (
                    atom.name,
                    element_for_type[atom.atom_type],
                    bt.name3,
                    str(pdb_info.chain_labels[0, block]),
                    int(pdb_info.residue_labels[0, block]),
                    str(pdb_info.residue_insertion_codes[0, block]),
                    not bt.properties.polymer.is_polymer,
                )
            )
        orders = info.bonds_in_residue(bt.name3)
        for a, b, *_ in bt.bonds:
            if a in virtual or b in virtual:
                continue
            order = orders.get((a, b), orders.get((b, a), struc.BondType.ANY))
            bonds.append((written[block][a], written[block][b], int(order)))
    for block in written:
        bt = pbt.active_block_types[int(bti[0, block])]
        for conn, (partner, partner_conn) in enumerate(irc[0, block, : len(bt.connections)]):
            if partner < 0 or (partner, partner_conn) <= (block, conn):
                continue
            other = pbt.active_block_types[int(bti[0, partner])]
            bonds.append(
                (
                    written[block][bt.connections[conn].atom],
                    written[partner][other.connections[partner_conn].atom],
                    int(struc.BondType.SINGLE),
                )
            )

    atom_ind = np.asarray(atom_ind, dtype=np.int64)
    coords = np.asarray(pose_stack.coords, dtype=np.float32)[:, atom_ind]
    if n_poses == 1:
        result = struc.AtomArray(len(atom_ind))
        result.coord = coords[0]
    else:
        result = struc.AtomArrayStack(n_poses, len(atom_ind))
        result.coord = coords
    names = ("atom_name", "element", "res_name", "chain_id", "res_id", "ins_code", "hetero")
    for name, values in zip(names, zip(*fields)):
        result.set_annotation(name, np.asarray(values))
    result.set_annotation("occupancy", pdb_info.atom_occupancy[0, atom_ind])
    result.set_annotation("b_factor", pdb_info.atom_b_factor[0, atom_ind])
    result.bonds = struc.BondList(len(atom_ind), np.asarray(bonds, dtype=np.int64).reshape(-1, 3))
    mapping = pose_stack.split_block_mapping
    if merge_fragments and mapping is not None and mapping.entries:
        from jtmol.ligand._fragmentation import recombine_fragmented_ligands

        result = recombine_fragmented_ligands(result, pose_stack)
    return result


def pose_stack_from_biotite(biotite_structure: Any, **kwargs: Any):
    """:func:`pose_stack_from_atom_array` with ``no_optH=True`` as the
    default: the input's hydrogens stay where they are.
    """
    kwargs.setdefault("no_optH", True)
    return pose_stack_from_atom_array(biotite_structure, **kwargs)


__all__ = [
    "pose_stack_from_atom_array",
    "atom_array_from_pose_stack",
    "pose_stack_from_biotite",
    "canonical_form_from_biotite",
    "BiotitePoseBuildContext",
    "build_context_from_biotite",
]
