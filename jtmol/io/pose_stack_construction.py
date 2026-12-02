"""Construct a ``PoseStack`` from a canonical-form dict.

Upstream reference: ``tmol/io/pose_stack_construction.py`` (torch, with
helper modules in ``tmol/io/details/`` doing disulfide resolution, HIS
tautomer resolution, left-justification, missing-atom building, etc.).

jtmol does a lean version of those details:

* Chain termini are detected from per-residue ``chain_id`` (when the
  canonical-form dict carries one) and the first / last residue of each
  chain is promoted to the matching ``:nterm`` / ``:cterm`` variant
  block type (e.g. ``MET`` -> ``MET:nterm``, ``GLY`` -> ``GLY:cterm``).
  Single-residue "chains" use the ``:cterm:nterm`` variant when it
  exists in the palette. Termini resolution requires the palette to
  contain the variant block types -- the default palette does, via
  :meth:`jtmol.pose.packed_block_types.PackedBlockTypes.default`.
* HIS tautomer detection: for each HIS residue, inspect which of HD1/HE2
  are provided and assign either HIS (NE2-protonated, default), HIS_D
  (ND1-protonated) or HIS_POS (both protonated). Mirrors upstream's
  ``resolve_his_tautomerization``.
* Disulfide detection: if two CYS residues' SG atoms are within 2.5 Å of
  each other, both are promoted to CYD. Mirrors upstream's
  ``find_disulfides``. D-cysteines pair like L ones, with each other and
  with L ones.
* Metal coordination: each ion's geometry type, its donors and its site
  virtual atoms (``jtmol.io.metal_detection``).
* Protonation states read from the hydrogens present: the deprotonated
  forms and the neutral amino terminus.
* An atom the input lacks is built if it is a leaf, that is, if no other
  atom is built from it: a hydrogen, a backbone O, an OXT. The common case
  is H1/H2/H3 of the N-term variant and OXT of the C-term variant. Each is
  placed from three present atoms at its residue type's internal
  coordinates (``jtmol.io.build_missing_leaf_atoms``). A missing atom that
  is not a leaf raises ``ValueError``.
* ``left_justify_canonical_form`` has no analogue: the residues are
  taken in the layout the caller provides.

The primary API:

    pose_stack_from_canonical_form(
        canonical_form_dict,
        packed_block_types,
        chain_id=None,
        res_num=None,
    ) -> PoseStack

with ``canonical_form_dict`` having:
- ``"coords"``: ``float32[n_poses, max_n_res, max_n_can_atoms, 3]``
- ``"atom_is_present"`` (optional): ``bool[n_poses, max_n_res, max_n_can_atoms]``
  -- overrides the NaN-sniffing fallback. An atom is treated as "present"
  iff ``atom_is_present[p, r, a]`` is True.
- ``"res_name"`` (or ``"res_names"``): ``list[list[str]]`` of 3-letter
  codes. If omitted, ``"res_types"`` (an int array of
  canonical-ordering indices) is used, combined with the provided
  :class:`CanonicalOrdering` (passed via the dict under the key
  ``"canonical_ordering"``).
- ``"chain_id"`` (optional): ``int[n_poses, max_n_res]`` per-residue
  chain index. Used for termini detection; if absent, the ``chain_id``
  kwarg (per-pose sequences) is used, or else a single chain is assumed.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import logging

import numpy as np

from jtmol.pose.pdb_info import DEFAULT_ATOM_B_FACTOR, DEFAULT_ATOM_OCCUPANCY
from jtmol.types import as_jnp

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #


def _normalise_res_names(
    cf: Dict[str, Any],
    n_poses: int,
    max_n_res: int,
) -> List[List[str]]:
    """Pull per-residue 3-letter names from the canonical-form dict.

    Prefers ``"res_name"`` / ``"res_names"`` when provided. Falls back to
    resolving ``"res_types"`` (integer indices) through a
    :class:`CanonicalOrdering` stored under ``"canonical_ordering"``.
    Padding positions come back as the empty string.
    """

    if "res_name" in cf or "res_names" in cf:
        raw = cf.get("res_name", cf.get("res_names"))
        if isinstance(raw, np.ndarray):
            res_names = [[str(x) if x is not None else "" for x in row] for row in raw.tolist()]
        else:
            res_names = [[str(x) if x is not None else "" for x in row] for row in raw]
        # Pad rows to max_n_res.
        for row in res_names:
            while len(row) < max_n_res:
                row.append("")
        return res_names

    if "res_types" in cf:
        types = np.asarray(cf["res_types"])
        co = cf.get("canonical_ordering", None)
        if co is None or not hasattr(co, "restype_io_equiv_classes"):
            raise ValueError(
                "pose_stack_from_canonical_form: got res_types but no "
                "canonical_ordering to resolve them. Either pass "
                "'res_name' directly or include 'canonical_ordering'."
            )
        classes = list(co.restype_io_equiv_classes)
        out: List[List[str]] = []
        for p in range(n_poses):
            row: List[str] = []
            for r in range(max_n_res):
                idx = int(types[p, r])
                row.append(classes[idx] if 0 <= idx < len(classes) else "")
            out.append(row)
        return out

    raise ValueError(
        "pose_stack_from_canonical_form: canonical_form_dict must include "
        "'res_name' (list[list[str]]) or 'res_types' (+ 'canonical_ordering')."
    )


def _bt_name_index(pbt: Any) -> Dict[str, int]:
    """Map every block-type ``name`` (including variants like
    ``"MET:nterm"``) to its index in ``pbt.active_block_types``.
    """
    mapping: Dict[str, int] = {}
    for i, bt in enumerate(getattr(pbt, "active_block_types", ()) or ()):
        name = getattr(bt, "name", None)
        if name is not None:
            mapping[str(name)] = i
    return mapping


def _bt_name3_index(pbt: Any) -> Dict[str, int]:
    """Map ``name3`` -> first-matching *base* block-type index in ``pbt``.

    The default palette includes termini variants. The base residue
    (``name == name3``) wins over any variant, so non-terminal residues
    resolve to the un-patched block type.
    """
    mapping: Dict[str, int] = {}
    # First pass: base (un-patched) residues, which have name == name3.
    for i, bt in enumerate(getattr(pbt, "active_block_types", ()) or ()):
        n3 = getattr(bt, "name3", None) or getattr(bt, "name", None)
        name = getattr(bt, "name", None)
        if n3 is None or name is None:
            continue
        if str(name) == str(n3):
            mapping.setdefault(str(n3), i)
    # Second pass: anything else that hasn't been registered yet.
    for i, bt in enumerate(getattr(pbt, "active_block_types", ()) or ()):
        n3 = getattr(bt, "name3", None) or getattr(bt, "name", None)
        if n3 is not None and str(n3) not in mapping:
            mapping[str(n3)] = i
    return mapping


def _build_variant_lookup(pbt: Any, bt_name_index: Dict[str, int]) -> Dict[str, Dict[str, int]]:
    """Return ``{base_name: {variant_tag: bt_ind}}`` where ``variant_tag``
    is one of ``""``, ``"nterm"``, ``"cterm"``, ``"cterm:nterm"``.

    ``base_name`` is the colon-prefix of the block type name, so
    ``HIS_POS:cterm`` contributes to ``{"HIS_POS": {"cterm": ...}}``.
    Missing variants simply don't appear in the inner dict -- callers
    fall back to the base block type.
    """
    out: Dict[str, Dict[str, int]] = {}
    for name, i in bt_name_index.items():
        parts = name.split(":")
        base = parts[0]
        tag = ":".join(parts[1:])  # "" for base, "cterm:nterm" for both, etc.
        out.setdefault(base, {})[tag] = i
    return out


def _build_name3_special_case_lookup(pbt: Any) -> Dict[str, Dict[str, str]]:
    """Return ``{name3: {special_case_key: base_name}}``.

    Used to pick a base-name (``HIS_POS``, ``HIS_D``, ``HIS``, ``CYS``,
    ``CYD``, ...) for a residue whose 3-letter code is ``name3``. The
    inner keys are those of ``jtmol.database.chemical.special_case_key``:

    - ``"default"``       -- base type (e.g. HIS, CYS)
    - ``"cyd"``           -- CYD (disulfide CYS)
    - ``"hisd"``          -- HIS_D (ND1 protonated)
    - ``"hispos"``        -- HIS_POS (both NE2 and ND1 protonated)
    - ``"dep"``           -- the form without its titratable hydrogen
    - a geometry name     -- a metal ion's type for that coordination geometry

    A D residue's forms take the keys of the L forms they mirror. For
    residues that only have one base (ALA, GLY, ...) the inner dict is
    ``{"default": "ALA"}`` etc.
    """
    # Map from base_name -> name3 (3-letter code that the base belongs to)
    # using the block-type metadata that ships with the palette.
    from jtmol.database.chemical import special_case_key

    bases_for_name3: Dict[str, List[str]] = {}
    key_of_base: Dict[str, str] = {}
    for bt in getattr(pbt, "active_block_types", ()) or ():
        n3 = getattr(bt, "name3", None) or getattr(bt, "name", None)
        base = getattr(bt, "base_name", None) or getattr(bt, "name", None)
        if getattr(bt, "is_ligand_fragment", False):
            # a fragment's base name is the ligand it was cut from
            base = bt.name
        if n3 is None or base is None:
            continue
        n3 = str(n3)
        base = str(base)
        # Only *base* (no-termini) rows, so that none is added twice.
        if ":" in str(getattr(bt, "name", "")):
            continue
        bases_for_name3.setdefault(n3, [])
        if base not in bases_for_name3[n3]:
            bases_for_name3[n3].append(base)
            key_of_base[base] = special_case_key(bt)

    out: Dict[str, Dict[str, str]] = {}
    for n3, bases in bases_for_name3.items():
        entry: Dict[str, str] = {}
        for base in bases:
            entry.setdefault(key_of_base[base], base)
        # A metal ion has one type per geometry and no default form.
        entry.setdefault("default", bases[0])
        out[n3] = entry
    return out


# The patches that cap the down (N-terminal, 5') and up (C-terminal, 3')
# ends of a chain, as in upstream's CanonicalOrdering.
_DOWN_TERMINUS_TAGS = ("nterm", "na5prime")
_UP_TERMINUS_TAGS = ("cterm", "na3prime")


def _variant_bt_for_terminus(
    variants: Dict[str, int],
    is_nterm: bool,
    is_cterm: bool,
    has_phosphate: bool = False,
) -> Optional[int]:
    """Pick the right block-type index for a (nterm, cterm) state.

    ``has_phosphate`` says the input gives the residue a P atom: a 5'
    nucleotide then keeps its phosphate (``na5primephos``), which is the
    variant upstream selects for those atoms.

    Returns ``None`` if no suitable variant exists (caller should
    fall back to the base block type).
    """
    tags = {tag for key in variants for tag in key.split(":") if tag}
    down = next((tag for tag in _DOWN_TERMINUS_TAGS if tag in tags), None)
    if has_phosphate and "na5primephos" in tags:
        down = "na5primephos"
    up = next((tag for tag in _UP_TERMINUS_TAGS if tag in tags), None)
    wanted = {tag for tag, on in ((down, is_nterm), (up, is_cterm)) if on and tag}
    if not wanted:
        return None  # non-terminal -> use base
    for key, bt_ind in variants.items():
        if set(key.split(":")) == wanted:
            return bt_ind
    # A single-residue chain whose type has no both-ends variant.
    for tag in (up, down):
        if tag in variants:
            return variants[tag]
    return None


def _variant_bt_for_attachments(
    pbt: Any,
    variants: Dict[str, int],
    atoms: set,
    is_nterm: bool,
    is_cterm: bool,
) -> Optional[int]:
    """The form of a residue whose ``conj_`` connections sit at exactly
    ``atoms``, or None.

    Among those, the form with the most terminus patches the residue's place
    in its chain allows. A residue attached through its own chain-end atom
    has no terminus form there, so the plain form is taken.
    """
    allowed = ({"nterm"} if is_nterm else set()) | ({"cterm"} if is_cterm else set())
    best, best_score = None, -1
    for tag, bt_ind in variants.items():
        block_type = pbt.active_block_types[bt_ind]
        attached = {c.atom for c in block_type.connections if c.name.startswith("conj_")}
        termini = set(tag.split(":")) & {"nterm", "cterm"}
        if attached != atoms or not termini <= allowed:
            continue
        if len(termini) > best_score:
            best, best_score = bt_ind, len(termini)
    return best


def _canonical_to_variant_map(
    co_atom_names: Tuple[str, ...],
    co_aliases: Dict[str, str],
    bt_atoms: Tuple[str, ...],
    bt_aliases: Dict[str, str],
) -> np.ndarray:
    """Map each canonical atom-slot index to the variant block-type's
    atom-slot index (``-1`` when the canonical atom doesn't exist in
    the variant).

    ``co_atom_names`` gives the canonical atom name at each canonical
    slot (this is ``CanonicalOrdering.restypes_ordered_atom_names[n3]``).
    ``co_aliases`` maps alternate canonical names to the canonical
    name (used when callers query via an alias).

    ``bt_atoms`` is the variant block type's own atom-name ordering;
    ``bt_aliases`` is its ``aliases_map``. The returned array has
    length ``len(bt_atoms)``, and each entry is the canonical
    slot to read from for that variant-atom position.
    """
    can_name_to_idx: Dict[str, int] = {n: i for i, n in enumerate(co_atom_names)}
    # Aliases: make the canonical name for each alias resolve to the
    # same slot; don't override existing mappings.
    for alias, canonical in co_aliases.items():
        if alias not in can_name_to_idx and canonical in can_name_to_idx:
            can_name_to_idx[alias] = can_name_to_idx[canonical]

    n_bt_atoms = len(bt_atoms)
    variant_to_canonical = np.full(n_bt_atoms, -1, dtype=np.int32)
    for j, name in enumerate(bt_atoms):
        if name in can_name_to_idx:
            variant_to_canonical[j] = can_name_to_idx[name]
        elif name in bt_aliases:
            canon_name = bt_aliases[name]
            if canon_name in can_name_to_idx:
                variant_to_canonical[j] = can_name_to_idx[canon_name]
    return variant_to_canonical


def _resolve_his_spcase(
    res_name: str,
    co_atom_names: Tuple[str, ...],
    atom_is_present_row: np.ndarray,
    coords_row: np.ndarray,
) -> str:
    """Return ``"default"`` / ``"hisd"`` / ``"hispos"`` for a HIS residue.

    Reproduces upstream's ``resolve_his_tautomerization`` branching:

    1. HD1 present and HE2 absent       -> HIS_D (``"hisd"``)
    2. HE2 present and HD1 absent       -> HIS   (``"default"``)
    3. Both HD1 and HE2 present         -> HIS_POS (``"hispos"``)
    4. HN present with ND1 and NE2      -> assign to whichever of ND1/NE2
       is closer to HN (HIS_D vs HIS).
    5. NH/NN/HN/CG all present          -> assign to whichever of NH/NN is
       closer to CG (HIS_D vs HIS).
    6. Otherwise                        -> HIS (arbitrary default).

    ``co_atom_names`` is the canonical-ordering atom-name tuple for the
    HIS equivalence class (includes HD1 / HE2 / HN / NH / NN / CG).
    """
    if res_name != "HIS":
        return "default"
    name_to_slot = {n: i for i, n in enumerate(co_atom_names)}

    def _has(atom: str) -> bool:
        slot = name_to_slot.get(atom, -1)
        if slot < 0 or slot >= atom_is_present_row.shape[0]:
            return False
        return bool(atom_is_present_row[slot])

    hd1 = _has("HD1")
    he2 = _has("HE2")
    hn = _has("HN")
    nd1 = _has("ND1")
    ne2 = _has("NE2")
    nh = _has("NH")
    nn = _has("NN")
    cg = _has("CG")

    if hd1 and he2:
        return "hispos"
    if hd1 and not he2:
        return "hisd"
    if he2 and not hd1:
        return "default"
    if hn and not hd1 and not he2 and nd1 and ne2:
        s_hn = name_to_slot["HN"]
        s_nd1 = name_to_slot["ND1"]
        s_ne2 = name_to_slot["NE2"]
        d_nd1 = float(np.sum((coords_row[s_nd1] - coords_row[s_hn]) ** 2))
        d_ne2 = float(np.sum((coords_row[s_ne2] - coords_row[s_hn]) ** 2))
        return "hisd" if d_nd1 < d_ne2 else "default"
    if nh and nn and hn and cg:
        s_nh = name_to_slot["NH"]
        s_nn = name_to_slot["NN"]
        s_cg = name_to_slot["CG"]
        d_nh = float(np.sum((coords_row[s_nh] - coords_row[s_cg]) ** 2))
        d_nn = float(np.sum((coords_row[s_nn] - coords_row[s_cg]) ** 2))
        # If NH is closer to CG, NH is ND1 (ND1-protonated -> HIS_D).
        # If NN is closer to CG, NN is ND1 (NE2-protonated -> HIS).
        return "hisd" if d_nh < d_nn else "default"
    # No discriminators -> NE2-protonated HIS.
    return "default"


def _resolve_disulfide_pairs(
    real_r_inds: List[int],
    real_name3s: List[str],
    sg_slots: Dict[str, int],
    atom_is_present: np.ndarray,
    coords: np.ndarray,
    pose_idx: int,
    cutoff_dis: float = 2.5,
    declared: Sequence[Tuple[int, int]] = (),
    find_additional: bool = True,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Return ``(paired_flags, pairs)`` for CYS residues at this pose.

    * ``paired_flags`` is a list-of-ints (0/1) indexed by ``real_r_inds``
      that is True for CYS residues that should be promoted to CYD.
    * ``pairs`` is a list of ``(k_i, k_j)`` tuples giving the
      block-index-among-real-residues of the two halves of each
      disulfide. These are needed downstream to wire the ``dslf``
      inter-residue connection so the cart-bonded SG-SG bond term sees
      the disulfide as a real bond (otherwise 1cgi etc. blow up the
      ``cart_lengths`` term with ~1.95 Å SG-SG distances treated as
      "unbonded").

    Greedy nearest-neighbour matching: walks the CYS residues in order
    and pairs each unpaired CYS with the closest unpaired CYS whose SG
    is within ``cutoff_dis``. Mirrors upstream's ``find_disulf_numba``.
    """
    paired = [0] * len(real_r_inds)
    pairs: List[Tuple[int, int]] = list(declared)
    for k in (k for pair in pairs for k in pair):
        if paired[k]:
            raise ValueError(
                f"residue {k} of pose {pose_idx} is in more than one declared disulfide"
            )
        paired[k] = 1
    # ``sg_slots`` gives the SG slot of each cysteine class, L and D.
    cys_ks = [k for k, n3 in enumerate(real_name3s) if n3 in sg_slots]
    if not find_additional or len(cys_ks) < 2:
        return paired, pairs

    cutoff2 = cutoff_dis * cutoff_dis
    for i_idx, k_i in enumerate(cys_ks):
        if paired[k_i]:
            continue
        r_i = real_r_inds[k_i]
        sg_i = sg_slots[real_name3s[k_i]]
        if not bool(atom_is_present[pose_idx, r_i, sg_i]):
            continue
        c_i = coords[pose_idx, r_i, sg_i]
        best_j = -1
        best_d2 = None
        for j_idx in range(i_idx + 1, len(cys_ks)):
            k_j = cys_ks[j_idx]
            if paired[k_j]:
                continue
            r_j = real_r_inds[k_j]
            sg_j = sg_slots[real_name3s[k_j]]
            if not bool(atom_is_present[pose_idx, r_j, sg_j]):
                continue
            c_j = coords[pose_idx, r_j, sg_j]
            d2 = float(np.sum((c_i - c_j) ** 2))
            if d2 < cutoff2 and (best_d2 is None or d2 < best_d2):
                best_d2 = d2
                best_j = k_j
        if best_j >= 0:
            paired[k_i] = 1
            paired[best_j] = 1
            pairs.append((k_i, best_j))
    return paired, pairs


# Upstream's order of a class's forms on its variant axis. CYD and HIS_D
# share a rank and never share a class.
_FORM_RANK = {"default": 0, "cyd": 1, "hisd": 1, "hispos": 2, "dep": 4}

_NEUTRAL_TERMINUS = "nterm_neutral"


class _ClassForms:
    """What the forms of one io class say about its hydrogens and donors."""

    def __init__(self):
        # special_case_key -> canonical indices of its hydrogens, over every
        # terminus variant, and of the atoms that can donate to a metal
        self.hydrogens: Dict[str, set] = {}
        self.donates: Dict[str, set] = {}
        # canonical index of each hydrogen's heavy atom
        self.parent: Dict[int, int] = {}
        # canonical indices of the connection atoms
        self.linked: set = set()
        # canonical index of a backbone nitrogen that carries one hydrogen
        self.amine: Optional[int] = None
        self.is_metal = False
        self.is_polymer = False
        # base names of the class's types, a D type under its L name
        self.l_bases: set = set()

    def finish(self):
        hydrogens = self.hydrogens
        self.all_h = sorted(set().union(*hydrogens.values())) if hydrogens else []
        dep = hydrogens.get("dep", set())
        self.titratable = sorted(
            set().union(*(h for k, h in hydrogens.items() if k != "dep")) - dep
            if "dep" in hydrogens
            else ()
        )
        self.expecting = {
            k for k, h in hydrogens.items() if k != "dep" and h & set(self.titratable)
        }
        shared = set.intersection(*hydrogens.values()) if hydrogens else set()
        # A connection atom's hydrogen count depends on what it is bonded to.
        self.shared = sorted(h for h in shared if self.parent.get(h) not in self.linked)


_CLASS_FORMS: Dict[Tuple[int, int], Tuple[Any, Any, Dict[str, _ClassForms]]] = {}


def _class_forms(co: Any, chem_db: Any) -> Dict[str, _ClassForms]:
    """Per io class of ``co``, the hydrogens and metal donors of its forms."""
    hit = _CLASS_FORMS.get((id(co), id(chem_db)))
    if hit is not None:
        return hit[2]
    from jtmol.database.chemical import l_base_name, special_case_key

    atom_type = {at.name: at for at in chem_db.atom_types}
    out: Dict[str, _ClassForms] = {}
    for res in chem_db.residues:
        index = co.restypes_atom_index_mapping.get(res.io_equiv_class)
        if index is None:
            continue
        forms = out.setdefault(res.io_equiv_class, _ClassForms())
        tags = res.name.split(":")[1:]
        key = special_case_key(res)
        forms.l_bases.add(l_base_name(res))
        forms.is_metal |= bool(res.metal_sites)
        forms.is_polymer |= bool(res.properties.polymer.is_polymer)
        forms.linked.update(index[c.atom] for c in res.connections if c.atom in index)
        element = {}
        for a in res.atoms:
            at = atom_type.get(a.atom_type)
            if a.name not in index or at is None:
                continue
            element[a.name] = at.element
            # A neutral amino terminus is chosen from the count on its
            # nitrogen, not from this table.
            if key not in _FORM_RANK or _NEUTRAL_TERMINUS in tags:
                continue
            if at.element == "H":
                forms.hydrogens.setdefault(key, set()).add(index[a.name])
            if at.is_metal_donor:
                forms.donates.setdefault(key, set()).add(index[a.name])
        on = {}
        for a, b, *_ in res.bonds:
            for h, heavy in ((a, b), (b, a)):
                if element.get(h) == "H" and element.get(heavy, "H") != "H":
                    forms.parent[index[h]] = index[heavy]
                    on[heavy] = on.get(heavy, 0) + 1
        if (
            key == "default"
            and not tags
            and res.properties.polymer.backbone_type == "alpha_aa"
            and forms.amine is None
        ):
            down = {c.name: c.atom for c in res.connections}.get("down")
            if on.get(down) == 1:
                forms.amine = index[down]
    for forms in out.values():
        forms.finish()
    _CLASS_FORMS[(id(co), id(chem_db))] = (co, chem_db, out)
    return out


def _form_from_hydrogens(forms: _ClassForms, key: str, present: np.ndarray):
    """A residue's form read from the hydrogens it presents.

    Returns ``(key, has_h, complete)``. A residue that presents every
    hydrogen its forms share and none of the titratable ones is deprotonated;
    one presenting fewer keeps ``key``, since a file that draws only some
    hydrogens says nothing by leaving one out. This is upstream's
    ``_select_protonation_variants``.
    """
    has_h = bool(present[forms.all_h].any())
    complete = bool(present[forms.shared].all())
    if key in forms.expecting and has_h and complete and not present[forms.titratable].any():
        key = "dep"
    return key, has_h, complete


def _neutral_terminus_patches(chem_db: Any, classes: Sequence[str]):
    """The neutral amino terminus patch, scoped to each base type of ``classes``.

    The database's patch applies to no type, so its forms exist only for an
    input that asks for them.
    """
    import attr

    if not classes:
        return ()
    patch = next(v for v in chem_db.variants if v.display_name == _NEUTRAL_TERMINUS)
    return tuple(
        attr.evolve(
            patch,
            name=f"{patch.name}_{res.name}",
            applies_to=attr.evolve(patch.applies_to, base_names=(res.name,)),
        )
        for res in chem_db.residues
        if res.name == res.base_name and res.io_equiv_class in classes
    )


_PATCHED_PBTS: Dict[Tuple[int, Tuple[str, ...]], Tuple[Any, Any]] = {}
_MAX_PATCHED_PBTS = 32


def _with_patches(pbt: Any, patches: Sequence[Any]) -> Any:
    """``pbt`` extended by the residue forms ``patches`` make; one object per
    sequence of patches, so inputs needing the same forms share a palette."""
    known = {v.name for v in pbt.chem_db.variants}
    # In the order the patches were made, which is the order of the tags in a
    # patched type's name.
    patches = {v.name: v for v in patches if v.name not in known}
    names = tuple(patches)
    if not names:
        return pbt
    hit = _PATCHED_PBTS.get((id(pbt), names))
    if hit is None:
        chem_db = pbt.chem_db.with_variants_applied(patches.values())
        added = chem_db.residues[len(pbt.chem_db.residues) :]
        hit = (pbt, type(pbt).from_restypes(chem_db, [*pbt.active_block_types, *added]))
        _PATCHED_PBTS[(id(pbt), names)] = hit
        # A sweep over many structures would otherwise keep every palette;
        # a pose holds its own, so the oldest can go.
        if len(_PATCHED_PBTS) > _MAX_PATCHED_PBTS:
            del _PATCHED_PBTS[next(iter(_PATCHED_PBTS))]
    return hit[1]


# --------------------------------------------------------------------------- #
# Main entry point                                                             #
# --------------------------------------------------------------------------- #


def pose_stack_from_canonical_form(
    canonical_form_dict: Dict[str, Any],
    packed_block_types: Any,
    chain_id: Optional[Sequence[Sequence[Any]]] = None,
    res_num: Optional[Sequence[Sequence[int]]] = None,
    find_additional_disulfides: bool = True,
    find_additional_cyclic_closures: bool = True,
    cyclic_closure_cutoff: float = 2.0,
    find_additional_metal_coordination: bool = True,
    packer_atoms: Optional[Any] = None,
) -> Any:
    """Build a :class:`PoseStack` from a canonical-form dict.

    See the module docstring for the expected keys. Atoms the input lacks
    are built from their residue type's internal coordinates
    (``jtmol.io.build_missing_leaf_atoms``); a missing atom that other atoms
    are built from raises ValueError.

    With ``packer_atoms`` (given a block type, a mask of the atoms rotamer
    packing places), a block missing only such atoms does not raise. The
    return value is then ``(pose_stack, block_has_missing_atoms)``; the
    atoms left for the packer hold NaN.

    Termini detection uses ``canonical_form_dict["chain_id"]`` when
    present; otherwise falls back to the ``chain_id`` kwarg. If neither
    is supplied, every residue is treated as belonging to the same
    chain "A" and only the first / last overall residues are tagged as
    terminal.

    ``canonical_form_dict["disulfides"]`` and ``["cyclic_bonds"]`` declare
    bonds as ``(pose, residue, residue)`` rows; for a cyclic bond the first
    residue's up connection meets the second's down connection. With
    ``find_additional_disulfides``, unpaired CYS whose SG atoms lie within
    2.5 A are bonded too. With ``find_additional_cyclic_closures``, a chain
    whose last residue's up atom (C) lies within ``cyclic_closure_cutoff`` of
    its first residue's down atom (N) is closed head to tail: the two
    residues are bonded and neither takes a terminus variant. This is
    upstream's ``_find_cyclic_closures`` rule.

    A residue's protonation state follows the hydrogens it presents: one
    with its other hydrogens and without its titratable one is built
    deprotonated (CYS_DEP, HIS_DEP, LYS_DEP, TYR_DEP), and a chain's first
    residue with two hydrogens on its nitrogen takes the neutral amino
    terminus.

    Each metal ion takes the residue type of the coordination geometry its
    donors fit best, and every donor atom is joined to the site it fills
    (``jtmol.io.metal_detection``). ``canonical_form_dict["metal_coordination"]``
    declares bonds as ``(pose, metal residue, donor residue, donor canonical
    atom)`` rows, which hold whatever their length; with
    ``find_additional_metal_coordination`` every donor in range is bonded as
    well. The pose's packed block types are ``packed_block_types`` extended
    by the residue forms the input needs: a donor with a connection for its
    metal, a neutral amino terminus.
    """
    from jtmol.io.build_missing_leaf_atoms import (
        build_missing_leaf_atoms,
        missing_leaf_atom_plan,
    )

    pose_stack, missing, _ = _unfilled_pose_stack(
        canonical_form_dict,
        packed_block_types,
        chain_id,
        res_num,
        find_additional_disulfides,
        find_additional_cyclic_closures,
        cyclic_closure_cutoff,
        find_additional_metal_coordination,
    )
    plan = missing_leaf_atom_plan(pose_stack, missing, packer_atoms)
    coords = build_missing_leaf_atoms(pose_stack.coords, plan)
    if packer_atoms is None:
        return pose_stack.replace(coords=coords)
    unbuilt = missing.copy()
    unbuilt[plan.pose, plan.atom] = False
    if unbuilt.any():
        coords = np.array(coords)
        coords[unbuilt] = np.nan
        coords = as_jnp(coords)
    return pose_stack.replace(coords=coords), plan.packer_blocks


def _unfilled_pose_stack(
    canonical_form_dict,
    packed_block_types,
    chain_id,
    res_num,
    find_additional_disulfides,
    find_additional_cyclic_closures,
    cyclic_closure_cutoff,
    find_additional_metal_coordination=True,
):
    """The pose of a canonical form before its missing atoms are built.

    Returns the pose, with zeros for the atoms the input lacks,
    ``missing`` (``bool[n_poses, n_atoms]``) marking them, and ``source``
    (``int[n_poses, n_atoms, 2]``), the (residue, canonical atom) each atom
    was read from, -1 where it has none.
    """
    # Imported here, not at module level.
    from jtmol.pose.pose_stack_builder import PoseStackBuilder

    pbt = packed_block_types
    cf = canonical_form_dict

    # ------------------------------------------------------------------
    # Shapes
    # ------------------------------------------------------------------
    coords = np.asarray(cf["coords"], dtype=np.float32)
    if coords.ndim != 4 or coords.shape[-1] != 3:
        raise ValueError(
            f"coords must be [n_poses, max_n_res, max_n_can_atoms, 3]; got shape {coords.shape}."
        )
    n_poses, max_n_res, max_n_can_atoms, _ = coords.shape

    # atom_is_present falls back to "is finite / not NaN".
    if "atom_is_present" in cf and cf["atom_is_present"] is not None:
        atom_is_present = np.asarray(cf["atom_is_present"], dtype=bool)
        if atom_is_present.shape != (n_poses, max_n_res, max_n_can_atoms):
            raise ValueError(
                "atom_is_present shape mismatches coords; "
                f"got {atom_is_present.shape} vs "
                f"({n_poses}, {max_n_res}, {max_n_can_atoms})."
            )
    else:
        atom_is_present = np.all(np.isfinite(coords), axis=-1)

    res_names = _normalise_res_names(cf, n_poses, max_n_res)

    bt_name_index = _bt_name_index(pbt)
    name3_to_bt = _bt_name3_index(pbt)
    variant_lookup = _build_variant_lookup(pbt, bt_name_index)
    name3_spcase_lookup = _build_name3_special_case_lookup(pbt)

    n_atoms_per_bt = np.asarray(pbt.n_atoms, dtype=np.int32)

    # Canonical ordering (for per-residue atom names / aliases). Prefer
    # an explicit override from the caller.
    co = cf.get("canonical_ordering", None)
    if co is None:
        from jtmol.io.canonical_ordering import default_canonical_ordering

        co = default_canonical_ordering()
    co_atom_names_map = getattr(co, "restypes_ordered_atom_names", None)
    # CanonicalOrdering stores aliases as part of the index mapping, not
    # as a standalone alt_name->canonical dict. Construct one now.
    co_alias_maps: Dict[str, Dict[str, str]] = {}
    if co_atom_names_map is not None:
        idx_map = getattr(co, "restypes_atom_index_mapping", {})
        for n3, names in co_atom_names_map.items():
            name_to_idx: Dict[str, int] = {n: i for i, n in enumerate(names)}
            aliases: Dict[str, str] = {}
            for alt_name, idx in idx_map.get(n3, {}).items():
                if alt_name in name_to_idx:
                    continue  # primary canonical name
                if 0 <= idx < len(names):
                    aliases[alt_name] = names[idx]
            co_alias_maps[n3] = aliases

    # Cache per-variant "variant-atom -> canonical-atom" index maps:
    # one computation per (name3, variant_tag) pair.
    canon_map_cache: Dict[int, np.ndarray] = {}

    def _map_for_bt(bt_ind: int) -> np.ndarray:
        cached = canon_map_cache.get(bt_ind)
        if cached is not None:
            return cached
        bt = pbt.active_block_types[bt_ind]
        n3 = getattr(bt, "name3", None) or getattr(bt, "name", "")
        co_names = co_atom_names_map.get(n3, tuple()) if co_atom_names_map is not None else tuple()
        co_aliases = co_alias_maps.get(n3, {})
        bt_atom_names = tuple(a.name for a in bt.atoms)
        bt_aliases = dict(getattr(bt, "aliases_map", {}) or {})
        m = _canonical_to_variant_map(co_names, co_aliases, bt_atom_names, bt_aliases)
        canon_map_cache[bt_ind] = m
        return m

    # ------------------------------------------------------------------
    # Per-pose chain id lookup (for termini detection).
    # ------------------------------------------------------------------
    cf_chain_id_arr: Optional[np.ndarray] = None
    if "chain_id" in cf and cf["chain_id"] is not None:
        cf_chain_id_arr = np.asarray(cf["chain_id"], dtype=np.int64)
        if cf_chain_id_arr.ndim == 1:
            cf_chain_id_arr = cf_chain_id_arr[None, :]
        if cf_chain_id_arr.shape[0] != n_poses:
            cf_chain_id_arr = None

    # ------------------------------------------------------------------
    # Resolve block_type_ind per (pose, residue)
    # ------------------------------------------------------------------
    block_type_inds_per_pose: List[np.ndarray] = []
    coords_per_pose: List[np.ndarray] = []
    source_per_pose: List[np.ndarray] = []
    chain_per_pose: List[List[Any]] = []
    resnum_per_pose: List[List[int]] = []
    # Disulfide pairs collected per pose: list-of-tuples ``(k_i, k_j)``
    # giving the two CYD half indices in the *real-residue* list (i.e.
    # the same index space as ``block_type_inds_per_pose[p]``). Passed
    # through to PoseStackBuilder so the dslf inter-residue connection
    # gets wired before bondsep is computed.
    disulfide_pairs_per_pose: List[List[Tuple[int, int]]] = []
    covalent_per_pose: List[List[tuple]] = []
    not_connected_per_pose: List[np.ndarray] = []
    metal_conns_per_pose: List[List[Tuple[int, int, int, int]]] = []
    placed_per_pose: List[np.ndarray] = []
    cyclic_per_pose: List[List[Tuple[int, int]]] = []
    ins_codes_per_pose: List[List[str]] = []
    occupancy_per_pose: List[np.ndarray] = []
    b_factor_per_pose: List[np.ndarray] = []

    chain_input_is_per_pose = chain_id is not None and len(chain_id) == n_poses
    resnum_input_is_per_pose = res_num is not None and len(res_num) == n_poses

    def _default_chain_row(p: int, n_real: int) -> List[str]:
        return ["A"] * n_real

    def _default_resnum_row(p: int, n_real: int) -> List[int]:
        return list(range(1, n_real + 1))

    from jtmol.io.metal_detection import donor_patches

    class_forms = _class_forms(co, pbt.chem_db)
    # The cysteine classes, L and D, which pair with each other alike.
    sg_slots = {
        n3: co.atom_index(n3, "SG")
        for n3, forms in class_forms.items()
        if "CYS" in forms.l_bases and co.atom_index(n3, "SG") >= 0
    }
    # What each pose's residues were decided to be, and the residue forms
    # those decisions need that the palette lacks.
    decided: list = []
    patches: list = []

    for p in range(n_poses):
        # -- First pass: collect the 'real' residue indices (those with
        #    a known name3) and their per-residue chain id.
        real_r_inds: List[int] = []
        real_chain_ids: List[int] = []
        real_name3s: List[str] = []
        for r in range(max_n_res):
            name3 = res_names[p][r].strip() if res_names[p] and r < len(res_names[p]) else ""
            if name3 == "" or name3 not in name3_to_bt:
                continue
            real_r_inds.append(r)
            real_name3s.append(name3)
            if cf_chain_id_arr is not None:
                real_chain_ids.append(int(cf_chain_id_arr[p, r]))
            else:
                real_chain_ids.append(0)

        real_res_count = len(real_r_inds)

        # -- Determine termini flags per real residue index.
        is_nterm_flags: List[bool] = [False] * real_res_count
        is_cterm_flags: List[bool] = [False] * real_res_count
        # A non-polymer residue (an ion listed in a protein's chain) is no
        # terminus itself and ends the polymer on either side of it.
        is_polymer = [n3 not in class_forms or class_forms[n3].is_polymer for n3 in real_name3s]
        polymer_break = [False] * max(real_res_count - 1, 0)
        if real_res_count > 0:
            is_nterm_flags[0] = is_polymer[0]
            is_cterm_flags[-1] = is_polymer[-1]
            for k in range(1, real_res_count):
                polymer_break[k - 1] = not (is_polymer[k] and is_polymer[k - 1])
                if real_chain_ids[k] != real_chain_ids[k - 1] or polymer_break[k - 1]:
                    is_nterm_flags[k] = is_polymer[k]
                    is_cterm_flags[k - 1] = is_polymer[k - 1]

        k_of_r = {r: k for k, r in enumerate(real_r_inds)}

        def _declared(key):
            """Rows of this pose in a declared-bond table, as pairs of k."""
            rows = cf.get(key)
            if rows is None:
                return []
            rows = np.asarray(rows, dtype=np.int64).reshape(-1, 3)
            return [(k_of_r[int(a)], k_of_r[int(b)]) for q, a, b in rows if q == p]

        cyclic_p: List[Tuple[int, int]] = _declared("cyclic_bonds")
        if find_additional_cyclic_closures:
            starts = [k for k in range(real_res_count) if is_nterm_flags[k]]
            for first, stop in zip(starts, starts[1:] + [real_res_count]):
                last = stop - 1
                mc_first = co.restypes_mainchain_atoms.get(real_name3s[first])
                mc_last = co.restypes_mainchain_atoms.get(real_name3s[last])
                if last == first or not mc_first or not mc_last:
                    continue
                # a declared closure takes precedence
                if any(up == last or down == first for up, down in cyclic_p):
                    continue
                down = coords[p, real_r_inds[first], co.atom_index(real_name3s[first], mc_first[0])]
                up = coords[p, real_r_inds[last], co.atom_index(real_name3s[last], mc_last[-1])]
                # an unresolved atom gives nan, which fails the comparison
                if np.linalg.norm(up - down) < cyclic_closure_cutoff:
                    cyclic_p.append((last, first))
        for last, first in cyclic_p:
            is_nterm_flags[first] = False
            is_cterm_flags[last] = False

        # A gap inside a chain leaves the two residues unbonded but does
        # not make them termini.
        nc = cf.get("res_not_connected")
        nc_p = (
            np.asarray(nc, dtype=bool)[p][real_r_inds]
            if nc is not None
            else np.zeros((real_res_count, 2), dtype=bool)
        )
        for k, broken in enumerate(polymer_break):
            if broken:
                nc_p[k, 1] = nc_p[k + 1, 0] = True

        # -- Special-case variant selection: HIS tautomer, disulfide CYD.
        # Defaults to the name3's "default" base (CYS, HIS, ALA, ...).
        spcase_key_per_k: List[str] = ["default"] * real_res_count

        # HIS tautomer resolution -- mirrors upstream resolve_his_tautomerization.
        # A D-histidine is resolved as its L form is.
        for k in range(real_res_count):
            forms = class_forms.get(real_name3s[k])
            if forms is None or "HIS" not in forms.l_bases:
                continue
            r = real_r_inds[k]
            spcase_key_per_k[k] = _resolve_his_spcase(
                "HIS",
                co_atom_names_map[real_name3s[k]],
                atom_is_present[p, r],
                coords[p, r],
            )

        # Disulfide resolution -- mirrors upstream find_disulfides.
        disulfide_flags, disulfide_pairs_p = _resolve_disulfide_pairs(
            real_r_inds,
            real_name3s,
            sg_slots,
            atom_is_present,
            coords,
            p,
            declared=_declared("disulfides"),
            find_additional=find_additional_disulfides,
        )
        for k, flag in enumerate(disulfide_flags):
            if flag:
                spcase_key_per_k[k] = "cyd"

        # -- Bonds to other residues that are neither polymer bonds nor
        #    disulfides, as (residue, atom name, residue, atom name).
        covalent_p = [
            (k_of_r[int(ri)], str(ai), k_of_r[int(rj)], str(aj))
            for ri, ai, rj, aj in (cf.get("covalent_bonds") or [()] * n_poses)[p]
            if int(ri) in k_of_r and int(rj) in k_of_r
        ]
        # a bond between the SG atoms of two cysteines, L or D, is a disulfide
        covalent_p = [
            bond
            for bond in covalent_p
            if not (
                bond[1] == bond[3] == "SG"
                and real_name3s[bond[0]] in sg_slots
                and real_name3s[bond[2]] in sg_slots
            )
        ]
        conj_atoms_per_k: List[set] = [set() for _ in range(real_res_count)]
        for ki, ai, kj, aj in covalent_p:
            conj_atoms_per_k[ki].add(ai)
            conj_atoms_per_k[kj].add(aj)
        # -- Metals: each ion's geometry and the donors on its sites. A
        #    disulfide cysteine cannot donate.
        assignments: list = []
        if any(class_forms[n3].is_metal for n3 in real_name3s if n3 in class_forms):
            from jtmol.io.metal_detection import find_metal_geometries

            rt_p = np.full(max_n_res, -1, dtype=np.int64)
            rt_p[real_r_inds] = [co.restype_index(n3) for n3 in real_name3s]
            excluded = np.zeros(max_n_res, dtype=bool)
            excluded[[real_r_inds[k] for k, f in enumerate(disulfide_flags) if f]] = True
            required: Dict[Tuple[int, int], set] = {}
            rows = cf.get("metal_coordination")
            for q, metal, donor, atom in (
                np.asarray(rows, dtype=np.int64).reshape(-1, 4) if rows is not None else ()
            ):
                if q == p:
                    required.setdefault((0, int(metal)), set()).add((int(donor), int(atom)))
            metal_forms, assignments = find_metal_geometries(
                co,
                pbt.chem_db,
                rt_p[None],
                np.where(atom_is_present[p][..., None], coords[p], np.nan)[None],
                excluded_donor_residues=excluded[None],
                find_additional=find_additional_metal_coordination,
                required_donors=required,
            )
            for (_, r), key in metal_forms.items():
                spcase_key_per_k[k_of_r[r]] = key
            patches.extend(donor_patches(co, pbt.chem_db, rt_p[None], assignments))

        # -- Protonation follows the hydrogens present.
        has_h = [False] * real_res_count
        neutral_nterm = [False] * real_res_count
        for k in range(real_res_count):
            forms = class_forms.get(real_name3s[k])
            if forms is None or forms.is_metal:
                continue
            present = atom_is_present[p, real_r_inds[k]]
            spcase_key_per_k[k], has_h[k], complete = _form_from_hydrogens(
                forms, spcase_key_per_k[k], present
            )
            # An amine keeping two hydrogens is a neutral amino terminus.
            if is_nterm_flags[k] and forms.amine is not None and has_h[k] and complete:
                on_amine = [h for h in forms.all_h if forms.parent.get(h) == forms.amine]
                neutral_nterm[k] = int(present[on_amine].sum()) == 2
        patches.extend(
            _neutral_terminus_patches(
                pbt.chem_db, {real_name3s[k] for k, f in enumerate(neutral_nterm) if f}
            )
        )

        # -- A donor without hydrogens takes the first form whose atoms donate.
        donor_atoms: Dict[int, List[int]] = {}
        for _, got in assignments:
            for r, atom in got.donor_atoms:
                donor_atoms.setdefault(k_of_r[r], []).append(atom)
        for k, atoms in donor_atoms.items():
            donates = class_forms[real_name3s[k]].donates
            if has_h[k] or set(atoms) <= donates.get(spcase_key_per_k[k], set()):
                continue
            options = sorted(
                (v for v, can in donates.items() if set(atoms) <= can),
                key=_FORM_RANK.__getitem__,
            )
            if options:
                spcase_key_per_k[k] = options[0]

        decided.append(
            (
                real_r_inds,
                real_name3s,
                is_nterm_flags,
                is_cterm_flags,
                k_of_r,
                cyclic_p,
                nc_p,
                spcase_key_per_k,
                disulfide_pairs_p,
                assignments,
                neutral_nterm,
                donor_atoms,
                covalent_p,
                conj_atoms_per_k,
            )
        )

    # The residue forms this input needs beyond the palette it was given.
    if patches:
        pbt = _with_patches(pbt, patches)
        bt_name_index = _bt_name_index(pbt)
        name3_to_bt = _bt_name3_index(pbt)
        variant_lookup = _build_variant_lookup(pbt, bt_name_index)
        name3_spcase_lookup = _build_name3_special_case_lookup(pbt)
        n_atoms_per_bt = np.asarray(pbt.n_atoms, dtype=np.int32)
        canon_map_cache.clear()

    for p in range(n_poses):
        (
            real_r_inds,
            real_name3s,
            is_nterm_flags,
            is_cterm_flags,
            k_of_r,
            cyclic_p,
            nc_p,
            spcase_key_per_k,
            disulfide_pairs_p,
            assignments,
            neutral_nterm,
            donor_atoms,
            covalent_p,
            conj_atoms_per_k,
        ) = decided[p]
        real_res_count = len(real_r_inds)

        # -- Pick block-type index per real residue (variant-aware).
        bt_inds_p: List[int] = []
        uncoordinated: set = set()
        for k in range(real_res_count):
            n3 = real_name3s[k]
            # Resolve base name (HIS / HIS_D / HIS_POS / CYS / CYD / ...).
            spcase_entry = name3_spcase_lookup.get(n3, {})
            base_name = spcase_entry.get(spcase_key_per_k[k], spcase_entry.get("default", n3))
            variant_dict = variant_lookup.get(base_name, {})
            if conj_atoms_per_k[k]:
                chosen = _variant_bt_for_attachments(
                    pbt,
                    variant_dict,
                    conj_atoms_per_k[k],
                    is_nterm_flags[k],
                    is_cterm_flags[k],
                )
                if chosen is None:
                    raise ValueError(
                        f"no form of {base_name} has connections at {sorted(conj_atoms_per_k[k])}"
                    )
                bt_inds_p.append(int(chosen))
                continue
            p_ind = co.restypes_atom_index_mapping.get(n3, {}).get("P")
            chosen = _variant_bt_for_terminus(
                variant_dict,
                is_nterm_flags[k],
                is_cterm_flags[k],
                has_phosphate=p_ind is not None and bool(atom_is_present[p, real_r_inds[k], p_ind]),
            )
            if chosen is None:
                # Fall back to the base (mid-chain) variant of this base_name.
                chosen = variant_dict.get("", None)
            if chosen is None:
                # Last-resort fallback: the default base for this name3.
                chosen = name3_to_bt[n3]
            if neutral_nterm[k] or k in donor_atoms:
                tags = set(pbt.active_block_types[chosen].name.split(":")[1:])
                if neutral_nterm[k]:
                    tags = tags - {"nterm"} | {_NEUTRAL_TERMINUS}
                n_metals: Dict[int, int] = {}
                for atom in donor_atoms.get(k, ()):
                    n_metals[atom] = n_metals.get(atom, 0) + 1
                for atom, n in n_metals.items():
                    name = co.restypes_ordered_atom_names[n3][atom]
                    tags.add(f"metal_{name}" if n == 1 else f"metal{n}_{name}")
                form = next(
                    (
                        i
                        for key, i in variant_dict.items()
                        if set(filter(None, key.split(":"))) == tags
                    ),
                    None,
                )
                if form is None and k in donor_atoms:
                    # The protonation state the input gives wins: a neutral
                    # TYR has no donor form, so its metal bond is dropped.
                    logger.warning(
                        "pose %d: %s %d cannot coordinate a metal in its given "
                        "protonation state; left uncoordinated",
                        p,
                        pbt.active_block_types[chosen].name,
                        k,
                    )
                    uncoordinated.add(k)
                elif form is not None:
                    chosen = form
            bt_inds_p.append(int(chosen))

        # -- Join each donor to the site of its metal that it fills.
        from jtmol.database.chemical import site_connections
        from jtmol.io.metal_detection import metal_connection_rows, place_site_virtuals

        metal_conns_p: List[Tuple[int, int, int, int]] = []
        filled: set = set()
        for _, metal_r, site, donor_r, atom in metal_connection_rows(assignments):
            k_m, k_d = k_of_r[metal_r], k_of_r[donor_r]
            if k_d in uncoordinated:
                continue
            metal_bt = pbt.active_block_types[bt_inds_p[k_m]]
            donor_bt = pbt.active_block_types[bt_inds_p[k_d]]
            name = co.restypes_ordered_atom_names[real_name3s[k_d]][atom]
            sites = site_connections(metal_bt)
            if site >= len(sites):
                logger.warning(
                    "%s has %d sites; %s %s left uncoordinated",
                    metal_bt.name,
                    len(sites),
                    donor_bt.name,
                    name,
                )
                continue
            # an atom bridging several metals has a connection for each
            donor_conn = next(
                i
                for i, c in enumerate(donor_bt.connections)
                if c.atom == name and not c.kinematic and (k_d, i) not in filled
            )
            filled.add((k_d, donor_conn))
            metal_conns_p.append((k_m, metal_bt.connection_to_cidx[sites[site]], k_d, donor_conn))
        metal_conns_per_pose.append(metal_conns_p)

        # -- Lay each residue's atoms out in its block type's order. Atoms
        #    the input lacks stay at zero until the pose exists, when they
        #    are built from the atoms bonded to them.
        n_atoms_this_pose = int(sum(n_atoms_per_bt[bi] for bi in bt_inds_p))
        coords_flat = np.zeros((n_atoms_this_pose, 3), dtype=np.float32)
        source_flat = np.full((n_atoms_this_pose, 2), -1, dtype=np.int64)
        occupancy_p: List[np.ndarray] = []
        b_factor_p: List[np.ndarray] = []
        idx_ptr = 0
        block_start: List[int] = []
        for k in range(real_res_count):
            r = real_r_inds[k]
            bt_ind = bt_inds_p[k]
            n_bt_atoms = int(n_atoms_per_bt[bt_ind])
            block_start.append(idx_ptr)
            can = np.asarray(_map_for_bt(bt_ind)[:n_bt_atoms], dtype=np.int64)
            in_range = (can >= 0) & (can < max_n_can_atoms)
            var_present = in_range & atom_is_present[p, r, np.where(in_range, can, 0)]
            block = slice(idx_ptr, idx_ptr + n_bt_atoms)
            coords_flat[block][var_present] = coords[p, r, can[var_present]]
            source_flat[block][var_present, 0] = r
            source_flat[block][var_present, 1] = can[var_present]
            idx_ptr += n_bt_atoms

            # An atom the input lacks takes the first default when the input
            # gives the field at all, as upstream does; else the second.
            for name, default, unset, out in (
                ("atom_occupancy", 1.0, DEFAULT_ATOM_OCCUPANCY, occupancy_p),
                ("atom_b_factor", 0.0, DEFAULT_ATOM_B_FACTOR, b_factor_p),
            ):
                vals = np.full(
                    n_bt_atoms,
                    default if cf.get(name) is not None else unset,
                    dtype=np.float32,
                )
                if cf.get(name) is not None:
                    src = np.asarray(cf[name])[p, r]
                    vals[var_present] = src[can[var_present]]
                out.append(vals)

        # A free ion's site virtuals have no bonded atoms to be built from;
        # they follow the fitted geometry.
        placed_flat = np.zeros(n_atoms_this_pose, dtype=bool)
        for (_, metal_r), got in assignments:
            k = k_of_r[metal_r]
            bt = pbt.active_block_types[bt_inds_p[k]]
            block = slice(block_start[k], block_start[k] + len(bt.atoms))
            was_missing = source_flat[block, 0] < 0
            still_missing = was_missing.copy()
            place_site_virtuals(bt, coords_flat[block], still_missing, got)
            placed_flat[block] = was_missing & ~still_missing

        block_type_inds_per_pose.append(np.asarray(bt_inds_p, dtype=np.int32))
        coords_per_pose.append(coords_flat)
        source_per_pose.append(source_flat)
        placed_per_pose.append(placed_flat)

        # Chain / resnum rows: derive from cf preferentially, else kwargs,
        # else synthesise.
        if "chain_labels" in cf and cf["chain_labels"] is not None:
            cl_raw = cf["chain_labels"]
            cl_arr = np.asarray(cl_raw, dtype=object)
            if cl_arr.ndim == 1:
                cl_arr = cl_arr[None, :]
            chain_row = [str(cl_arr[p, ri]) for ri in real_r_inds]
        elif chain_input_is_per_pose:
            row = list(chain_id[p])
            if len(row) < real_res_count:
                row = row + ["A"] * (real_res_count - len(row))
            chain_row = row[:real_res_count]
        else:
            chain_row = _default_chain_row(p, real_res_count)
        chain_per_pose.append(chain_row)

        res_labels = cf.get("res_labels", cf.get("res_num"))
        if res_labels is not None:
            rn_raw = np.asarray(res_labels)
            if rn_raw.ndim == 1:
                rn_raw = rn_raw[None, :]
            resnum_row = [int(rn_raw[p, ri]) for ri in real_r_inds]
        elif resnum_input_is_per_pose:
            row = list(res_num[p])
            if len(row) < real_res_count:
                row = row + list(range(len(row) + 1, real_res_count + 1))
            resnum_row = [int(x) for x in row[:real_res_count]]
        else:
            resnum_row = _default_resnum_row(p, real_res_count)
        resnum_per_pose.append(resnum_row)

        disulfide_pairs_per_pose.append(disulfide_pairs_p)
        covalent_per_pose.append(covalent_p)
        not_connected_per_pose.append(nc_p)
        cyclic_per_pose.append(cyclic_p)
        ins_raw = cf.get("residue_insertion_codes", cf.get("res_ins_codes"))
        ins_codes_per_pose.append(
            [str(np.asarray(ins_raw, dtype=object)[p, ri]) for ri in real_r_inds]
            if ins_raw is not None
            else [""] * real_res_count
        )
        occupancy_per_pose.append(np.concatenate(occupancy_p or [np.zeros(0)]))
        b_factor_per_pose.append(np.concatenate(b_factor_p or [np.zeros(0)]))

    # ------------------------------------------------------------------
    # Delegate to PoseStackBuilder.from_block_types_and_coords
    # ------------------------------------------------------------------
    pose_stack = PoseStackBuilder.from_block_types_and_coords(
        pbt=pbt,
        block_type_inds_per_pose=block_type_inds_per_pose,
        coords_per_pose=coords_per_pose,
        chain_id_per_pose=chain_per_pose,
        res_num_per_pose=resnum_per_pose,
        disulfide_pairs_per_pose=disulfide_pairs_per_pose,
        res_not_connected_per_pose=not_connected_per_pose,
        cyclic_closures_per_pose=cyclic_per_pose,
        covalent_bonds_per_pose=covalent_per_pose,
        extra_connections_per_pose=metal_conns_per_pose,
    )
    info = pose_stack.pdb_info
    for p in range(n_poses):
        info.residue_insertion_codes[p, : len(ins_codes_per_pose[p])] = ins_codes_per_pose[p]
        n_atoms_p = len(occupancy_per_pose[p])
        info.atom_occupancy[p, :n_atoms_p] = occupancy_per_pose[p]
        info.atom_b_factor[p, :n_atoms_p] = b_factor_per_pose[p]

    max_n_atoms = int(pose_stack.coords.shape[1])
    source = np.full((n_poses, max_n_atoms, 2), -1, dtype=np.int64)
    missing = np.zeros((n_poses, max_n_atoms), dtype=bool)
    for p, src in enumerate(source_per_pose):
        source[p, : len(src)] = src
        missing[p, : len(src)] = (src[:, 0] < 0) & ~placed_per_pose[p]
    return pose_stack, missing, source


__all__ = ["pose_stack_from_canonical_form"]
