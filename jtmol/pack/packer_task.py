"""Packer palette and task: which residue types and conformers each block may take.

Ported from ``tmol.pack._packer_task``. A :class:`PackerPalette` decides which
block types are *considered* at a position given the type that is there; a
:class:`PackerTask` holds a mask over those considered types that can only be
narrowed, the conformer samplers, and the per-chi expansion levels.
:class:`SetPackerTask` freezes a task into the flat index arrays the rotamer
builder reads.

Everything here is host-side numpy: tasks are built once per packing run and
never traced.
"""

from __future__ import annotations

from typing import Any, Collection, Optional

import attr
import numpy as np

# Residue types in this protonation state are only selected by metal
# detection, so the palette never offers them as replacements.
DEPROTONATED_STATE = "negatively_charged"

DEFAULT_CHI_SAMPLE_EXPANDED_LIMIT = 100
DEFAULT_CHI_SAMPLE_LIMIT = 1000


def _set_compare(x, y) -> bool:
    return len(x) == len(y) and all(v in y for v in x)


@attr.s(auto_attribs=True, frozen=True, slots=True)
class PackerPaletteAnnotation:
    """Block-type by block-type compatibility tables cached on the block types."""

    max_n_allowed: int
    n_allowed_block_types_for_block_type: np.ndarray  # int64[n_types]
    allowed_block_types_for_block_type: np.ndarray  # int64[n_types, max_n_allowed]
    allowed_block_type_is_orig: np.ndarray  # bool[n_types, max_n_allowed]
    restrict_to_repacking_masks: np.ndarray  # bool[n_types, max_n_allowed]


def _mainchain_elements(block_type, element_for_atom_type):
    """Element of each mainchain atom, in mainchain order.

    Two block types exchange backbone degrees of freedom atom by atom along
    the mainchain, so their mainchains must agree position by position.
    """
    types = {atom.name: atom.atom_type for atom in block_type.atoms}
    return tuple(
        element_for_atom_type[types[name]]
        for name in (block_type.properties.polymer.mainchain_atoms or ())
    )


def _backbone_signatures(pbt):
    """Mainchain elements and applied terminal patches for each block type."""
    chem_db = pbt.chem_db
    element_for_atom_type = {at.name: at.element for at in chem_db.atom_types}
    terminal_patches = {
        patch.display_name
        for patch in getattr(chem_db, "variants", ())
        if {"<{down}>", "<{up}>"}.intersection(patch.remove_atoms)
    }
    return [
        (
            _mainchain_elements(bt, element_for_atom_type),
            frozenset(bt.name.split(":")[1:]) & terminal_patches,
        )
        for bt in pbt.active_block_types
    ]


def _exchangeable(orig_bt, alt_bt, orig_backbone, alt_backbone) -> bool:
    """Whether two block types can replace one another, protonation aside."""
    op, ap = orig_bt.properties, alt_bt.properties
    return (
        ap.polymer.is_polymer == op.polymer.is_polymer
        and ap.polymer.polymer_type == op.polymer.polymer_type
        and ap.polymer.backbone_type == op.polymer.backbone_type
        and alt_bt.connections == orig_bt.connections
        and getattr(alt_bt, "conjugation_context", None)
        == getattr(orig_bt, "conjugation_context", None)
        and orig_backbone == alt_backbone
        and _set_compare(ap.chemical_modifications, op.chemical_modifications)
        and _set_compare(ap.connectivity, op.connectivity)
    )


def _annotate_packed_block_types_for_palette(
    pbt, noncanonical_design: bool = False
) -> PackerPaletteAnnotation:
    attr_name = (
        "noncanonical_packer_palette_annotations"
        if noncanonical_design
        else "default_packer_palette_annotations"
    )
    cached = getattr(pbt, attr_name, None)
    if cached is not None:
        return cached
    bts = pbt.active_block_types
    backbones = _backbone_signatures(pbt)
    allowed = [[] for _ in bts]
    is_orig = [[] for _ in bts]
    rtr = [[] for _ in bts]
    selected_by_detection = [
        bool(getattr(bt, "metal_sites", ()))
        or bt.properties.protonation.protonation_state == DEPROTONATED_STATE
        for bt in bts
    ]
    groups: dict = {}
    for j, bt in enumerate(bts):
        polymer = bt.properties.polymer
        key = (
            polymer.is_polymer,
            polymer.polymer_type,
            polymer.backbone_type,
            bt.properties.protonation.protonation_state,
            len(bt.connections),
            backbones[j],
        )
        groups.setdefault(key, []).append(j)
    group_of = {j: members for members in groups.values() for j in members}
    for i, orig_bt in enumerate(bts):
        o_poly = orig_bt.properties.polymer
        for j in group_of[i]:
            alt_bt = bts[j]
            a_poly = alt_bt.properties.polymer
            if i != j and (selected_by_detection[i] or selected_by_detection[j]):
                continue
            if (
                not noncanonical_design
                and not alt_bt.properties.is_canonical
                and alt_bt.name3 != orig_bt.name3
            ):
                continue
            if _exchangeable(orig_bt, alt_bt, backbones[i], backbones[j]):
                o_chi, a_chi = o_poly.sidechain_chirality, a_poly.sidechain_chirality
                is_aa = o_poly.polymer_type == "amino_acid"
                ok = (
                    a_chi == o_chi
                    # glycine <-> L amino acid
                    or (is_aa and {o_chi, a_chi} == {"l", "achiral"})
                    # D amino acid -> glycine, one way only
                    or (is_aa and o_chi == "d" and a_chi == "achiral")
                    or (noncanonical_design and is_aa)
                )
            else:
                ok = i == j
            if ok:
                allowed[i].append(j)
                is_orig[i].append(j == i)
                rtr[i].append(alt_bt.name3 == orig_bt.name3)

    max_n_allowed = max(len(lst) for lst in allowed)

    def _pad(lists, fill, dtype):
        return np.array([lst + [fill] * (max_n_allowed - len(lst)) for lst in lists], dtype=dtype)

    annotation = PackerPaletteAnnotation(
        max_n_allowed=max_n_allowed,
        n_allowed_block_types_for_block_type=np.array(
            [len(lst) for lst in allowed], dtype=np.int64
        ),
        allowed_block_types_for_block_type=_pad(allowed, -1, np.int64),
        allowed_block_type_is_orig=_pad(is_orig, False, bool),
        restrict_to_repacking_masks=_pad(rtr, False, bool),
    )
    object.__setattr__(pbt, attr_name, annotation)
    return annotation


class PackerPalette:
    """Which residue types may replace each original residue type.

    The default palette offers, at an L amino acid or glycine, every canonical
    L amino acid and glycine that shares its backbone chemistry, connections
    and terminal patches, in the neutral protonation states.

    Args:
        noncanonical_design: Also offer noncanonical residue types and
            opposite-chirality amino acids as replacements. Off by default, so
            a noncanonical type is considered only where the input has it.
    """

    def __init__(self, noncanonical_design: bool = False):
        self.noncanonical_design = noncanonical_design

    def block_types_from_original(self, pbt, orig: np.ndarray):
        """Considered block types for each pose and block.

        Returns the number of choices ``[n_poses, n_blocks]``, the padded
        choice indices ``[n_poses, n_blocks, max_n_allowed]`` (-1 padding) and
        a mask marking the original block type among them.
        """
        ann = _annotate_packed_block_types_for_palette(pbt, self.noncanonical_design)
        real = orig >= 0
        safe = np.where(real, orig, 0)
        n = np.where(real, ann.n_allowed_block_types_for_block_type[safe], 0)
        considered = np.where(real[..., None], ann.allowed_block_types_for_block_type[safe], -1)
        is_orig = real[..., None] & ann.allowed_block_type_is_orig[safe]
        return n, considered, is_orig

    def create_restrict_to_repacking_mask(self, pbt, orig: np.ndarray) -> np.ndarray:
        """Considered choices that keep each block's three-letter name."""
        ann = _annotate_packed_block_types_for_palette(pbt, self.noncanonical_design)
        real = orig >= 0
        return real[..., None] & ann.restrict_to_repacking_masks[np.where(real, orig, 0)]

    def default_conformer_samplers(self):
        """Samplers every task starts with.

        Every block needs one rotamer even when it is not packed, because the
        background is scored against the rotamers. The fallback sampler copies
        the input conformation wherever no other sampler built anything.
        """
        from jtmol.pack.rotamer.samplers import FallbackSampler

        return [FallbackSampler()]


class PackerTask:
    """Residue identities, conformer samplers and movable blocks for one packing run.

    ``per_block_is_block_type_allowed[pose, block, k]`` says whether the
    ``k``-th considered block type of that block may be built. It starts all
    true and can only be narrowed.

    Note on ordering: :meth:`restrict_to_repacking`,
    :meth:`restrict_absent_name3s` and :meth:`disable_packing_by_block_mask`
    do not edit ``per_block_is_block_type_allowed`` in place. Each one binds
    the attribute to a new array. Code that keeps a reference to the array
    taken before one of these calls holds the old, wider mask and does not see
    the restriction; read the attribute from the task after the last
    restriction instead. Upstream behaves the same way.
    """

    def __init__(self, pose_stack: Any, palette: Optional[PackerPalette] = None):
        palette = palette if palette is not None else PackerPalette()
        self.pose_stack = pose_stack
        self.pbt = pose_stack.packed_block_types
        orig = np.asarray(pose_stack.block_type_ind, dtype=np.int64)
        self.is_real_block = orig != -1
        self.per_block_orig_block_type = orig.copy()
        (
            self.per_block_n_considered_block_types,
            self.per_block_considered_block_types,
            self.per_block_considered_block_types_is_orig,
        ) = palette.block_types_from_original(self.pbt, orig)
        self.restrict_to_repacking_masks = palette.create_restrict_to_repacking_mask(self.pbt, orig)
        self.per_block_is_block_type_allowed = np.ones_like(
            self.per_block_considered_block_types, dtype=bool
        )
        # Each sampler object owns one mask column, keyed by identity.
        self.conformer_samplers = list(
            {id(s): s for s in palette.default_conformer_samplers()}.values()
        )
        self.conformer_sampler_index = {id(s): i for i, s in enumerate(self.conformer_samplers)}
        n_poses, n_blocks, max_cons = self.per_block_considered_block_types.shape
        self.per_block_conformer_sampler_allowed = np.ones(
            (n_poses, n_blocks, len(self.conformer_samplers)), dtype=bool
        )
        self.per_block_chi_expansion = np.zeros((n_poses, n_blocks, max_cons, 4), dtype=np.int32)
        self._bump_check = False

    def restrict_to_repacking(self, block_mask: Optional[np.ndarray] = None) -> None:
        """Restrict blocks to block types with their original three-letter name.

        With no ``block_mask`` every block is restricted; otherwise only the
        true ``[pose, block]`` entries are. Rebinds
        ``per_block_is_block_type_allowed`` (see the class docstring).
        """
        restriction = self.restrict_to_repacking_masks
        if block_mask is not None:
            block_mask = np.asarray(block_mask, dtype=bool)
            assert block_mask.shape == self.per_block_is_block_type_allowed.shape[:2]
            restriction = restriction | ~block_mask[..., None]
        self.per_block_is_block_type_allowed = self.per_block_is_block_type_allowed & restriction

    def restrict_absent_name3s(
        self, name3s: Collection[str], block_mask: Optional[np.ndarray] = None
    ) -> None:
        """Restrict blocks to block types whose three-letter name is in ``name3s``.

        Rebinds ``per_block_is_block_type_allowed`` (see the class docstring).

        Raises:
            ValueError: a block selected by ``block_mask`` had allowed block
                types and none of them has one of ``name3s``.
        """
        matches = np.array([bt.name3 in name3s for bt in self.pbt.active_block_types], dtype=bool)
        considered = self.per_block_considered_block_types
        restriction = (considered >= 0) & matches[np.maximum(considered, 0)]
        if block_mask is not None:
            block_mask = np.asarray(block_mask, dtype=bool)
            assert block_mask.shape == self.per_block_is_block_type_allowed.shape[:2]
            had_choice = self.per_block_is_block_type_allowed.any(axis=-1)
            restriction = restriction | ~block_mask[..., None]
        allowed = self.per_block_is_block_type_allowed & restriction
        if block_mask is not None:
            emptied = block_mask & had_choice & ~allowed.any(axis=-1)
            if emptied.any():
                pose, block = (int(i) for i in np.argwhere(emptied)[0])
                orig = self.pbt.active_block_types[int(self.per_block_orig_block_type[pose, block])]
                raise ValueError(
                    f"pose {pose} block {block} ({orig.name}): no allowed block type "
                    f"has a name3 in {sorted(name3s)}"
                )
        self.per_block_is_block_type_allowed = allowed

    def disable_packing_by_block_mask(self, block_mask: np.ndarray) -> None:
        """Freeze the true ``[pose, block]`` entries at their input conformation.

        Rebinds ``per_block_is_block_type_allowed`` (see the class docstring).
        """
        block_mask = np.asarray(block_mask, dtype=bool)
        assert block_mask.shape == self.per_block_is_block_type_allowed.shape[:2]
        self.per_block_is_block_type_allowed = (
            self.per_block_is_block_type_allowed & ~block_mask[..., None]
        )

    def add_conformer_sampler(self, sampler) -> None:
        """Enable a sampler at every block, registering it once by identity."""
        index = self.conformer_sampler_index.get(id(sampler))
        if index is not None:
            self.per_block_conformer_sampler_allowed[:, :, index] = True
            return
        self.add_conformer_sampler_by_block_mask(sampler, np.ones_like(self.is_real_block))

    def add_conformer_sampler_by_block_mask(self, sampler, block_mask) -> None:
        """Enable a sampler at the masked blocks, extending any earlier selection."""
        block_mask = np.asarray(block_mask, dtype=bool)
        assert block_mask.shape == self.per_block_n_considered_block_types.shape[:2]
        index = self.conformer_sampler_index.get(id(sampler))
        if index is not None:
            self.per_block_conformer_sampler_allowed[:, :, index] |= block_mask
            return
        self.conformer_samplers.append(sampler)
        self.conformer_sampler_index[id(sampler)] = len(self.conformer_samplers) - 1
        self.per_block_conformer_sampler_allowed = np.concatenate(
            [self.per_block_conformer_sampler_allowed, block_mask[..., None]], axis=-1
        )

    def disable_sampler_by_block_mask(self, sampler, block_mask) -> None:
        """Stop one sampler building rotamers at the masked blocks."""
        index = self.conformer_sampler_index[id(sampler)]
        self.per_block_conformer_sampler_allowed[:, :, index] &= ~np.asarray(block_mask, dtype=bool)

    def or_expand_chi(self, chi_ind: int) -> None:
        """Add samples one standard deviation either side of a library chi."""
        self.per_block_chi_expansion[:, :, :, chi_ind] = 1

    def or_expand_chi_to(self, chi_ind: int, sample_level: int) -> None:
        """Raise a chi's expansion level without lowering it."""
        self.per_block_chi_expansion[:, :, :, chi_ind] = np.maximum(
            self.per_block_chi_expansion[:, :, :, chi_ind], sample_level
        )

    def or_bump_check(self, setting: bool = True) -> None:
        """Enable bump checking; later calls cannot disable it."""
        self._bump_check |= bool(setting)

    @property
    def bump_check(self) -> bool:
        """Whether rotamers that clash with every background choice are dropped.

        A rotamer is dropped when its best possible energy (its one-body
        energy plus, for each neighbouring block, its best pair energy with
        any rotamer there) is above 5 while another rotamer at the block is
        below 5.
        """
        return self._bump_check


class SetPackerTask:
    """A finished task as flat index arrays over considered block types.

    ``cons_bt_*`` list every considered block type at every real block (the
    "global block types" the samplers build for, allowed or not, because a
    frozen block still needs one rotamer). ``is_cons_bt_allowed`` marks the
    allowed subset.
    """

    @classmethod
    def from_packer_task(cls, task: PackerTask) -> "SetPackerTask":
        st = cls()
        for name in (
            "pbt",
            "is_real_block",
            "per_block_orig_block_type",
            "per_block_considered_block_types",
            "per_block_n_considered_block_types",
            "per_block_considered_block_types_is_orig",
            "restrict_to_repacking_masks",
            "per_block_is_block_type_allowed",
            "conformer_samplers",
            "conformer_sampler_index",
            "per_block_conformer_sampler_allowed",
            "per_block_chi_expansion",
            "bump_check",
        ):
            setattr(st, name, getattr(task, name))
        max_n_blocks = st.per_block_considered_block_types.shape[1]
        pose, block, which = np.nonzero(st.per_block_considered_block_types != -1)
        st.cons_bt_pose, st.cons_bt_block, st.cons_bt_which_block_type = (
            pose,
            block,
            which,
        )
        st.cons_bt_block_type = st.per_block_considered_block_types[pose, block, which]
        st.global_block_ind_for_considered_block_types = max_n_blocks * pose + block
        st.is_cons_bt_allowed = st.per_block_is_block_type_allowed[pose, block, which]
        return st


__all__ = ["PackerPalette", "PackerTask", "SetPackerTask"]
