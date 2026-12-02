"""Electrostatics parameter containers and per-atom charge assignment.

Port of :mod:`tmol.score.elec.params` to JAX.

This module exposes

* :class:`ElecGlobalParams` - a pytree holding the five sigmoidal-
  dielectric / cutoff scalars (``D``, ``D0``, ``S``, ``min_dis``,
  ``max_dis``), loaded from :class:`jtmol.database.scoring.elec.ElecDatabase`.
* :func:`elec_global_params_from_database` - builds the above from a
  database object.
* :func:`atom_charges_for_pose_stack` - produces a
  ``float32[n_poses, max_n_atoms_per_pose]`` array of per-atom partial
  charges, with 0 for atoms missing from the database.

The database stores partial charges keyed by ``(residue_name,
atom_name)``, with optional patch specialisation (e.g.
``ALA:cterm``). The resolution rule mirrors upstream:

1. Parse ``block_type.name`` into ``base:patch1[:patch2]``; the
   unpatched basename is always tried last.
2. If the base residue is missing from the DB, all atoms get charge 0.
3. Otherwise, for each atom walk the patch list in order and return
   the first hit; if no patch hit, fall back to the unpatched entry.

Everything happens in numpy on the host -- charges are static per
block type, so a JAX scan would gain nothing.
"""

from __future__ import annotations

from typing import Any, Dict

import jax
import numpy as np

from jtmol.score.common.palette import kept_on
from jtmol.types import as_jnp, pytree_dataclass


# --------------------------------------------------------------------- #
# Global parameters                                                      #
# --------------------------------------------------------------------- #


@pytree_dataclass
class ElecGlobalParams:
    """Sigmoidal-dielectric constants and distance cutoffs.

    All fields are 0-D ``jax.Array`` scalars so the whole object is a
    pytree leaf bundle that flows naturally through ``jit`` / ``vmap``.
    """

    D: jax.Array  # dielectric asymptote at large distance
    D0: jax.Array  # dielectric limit at zero distance
    S: jax.Array  # sigmoid steepness
    min_dis: jax.Array  # lower cutoff for the flat / short-fade region
    max_dis: jax.Array  # upper cutoff (energy = 0 beyond here)


def elec_global_params_from_database(elec_db: Any) -> ElecGlobalParams:
    """Construct :class:`ElecGlobalParams` from an ``ElecDatabase``.

    Accepts either the :mod:`jtmol.database.scoring.elec`
    ``ElecGlobalParams`` attrs class or any duck-typed object with the
    same five attributes.
    """

    gp = elec_db.global_parameters
    scalar = lambda x: as_jnp(np.asarray(x, dtype=np.float32))
    return ElecGlobalParams(
        D=scalar(gp.elec_sigmoidal_die_D),
        D0=scalar(gp.elec_sigmoidal_die_D0),
        S=scalar(gp.elec_sigmoidal_die_S),
        min_dis=scalar(gp.elec_min_dis),
        max_dis=scalar(gp.elec_max_dis),
    )


# --------------------------------------------------------------------- #
# Partial-charge lookup                                                  #
# --------------------------------------------------------------------- #


def _partial_charges_dict(elec_db: Any) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Turn ``elec_db.atom_charge_parameters`` into a nested dict
    ``{res: {atom_name: {patch: charge}}}`` where ``patch == ''`` means
    "unpatched".
    """

    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for row in elec_db.atom_charge_parameters:
        base, _, patch = row.res.partition(":")
        out.setdefault(base, {}).setdefault(row.atom, {})[patch] = float(row.charge)
    return out


class ElecParamResolver:
    """Upstream's name for the charge lookup; only its order is used here."""

    @staticmethod
    def _lookup_order(name):
        """Exact variant, terminal-conjugation tag, individual patches, then base.

        A generated terminal N-conjugation patch has a two-tag display name and
        can coexist with unrelated patches.
        """
        base, _, patches = name.partition(":")
        tags = patches.split(":") if patches else []
        terminal_conjugations = (
            ":".join(tags[i : i + 2])
            for i in range(len(tags) - 1)
            if "nterm" in tags[i : i + 2]
            and any(tag.startswith("conj_") for tag in tags[i : i + 2])
        )
        return base, tuple(dict.fromkeys((patches, *terminal_conjugations, *tags, "")))


def _charges_for_block_type(
    block_type: Any,
    partial_charges: Dict[str, Dict[str, Dict[str, float]]],
) -> np.ndarray:
    """Per-atom partial charges for one block type, as ``float32[n_atoms]``.

    Atoms absent from the DB return 0.0 (silently). That matches the
    upstream treatment of virtual atoms.
    """

    atoms = tuple(block_type.atoms)
    out = np.zeros(len(atoms), dtype=np.float32)

    # Restype-carried charges (e.g. a ligand RefinedResidueType built
    # from a ``.tmol`` params file) take precedence over the elec-DB
    # lookup. Canonical residues never set this attribute, so their
    # charges are byte-unchanged. Mirrors upstream.
    restype_charges = getattr(block_type, "elec_partial_charges", None)
    if restype_charges is not None:
        for i, atm in enumerate(atoms):
            atm_name = getattr(atm, "name", atm)
            if atm_name in restype_charges:
                out[i] = np.float32(restype_charges[atm_name])
        return out

    res, patches = ElecParamResolver._lookup_order(str(block_type.name))

    res_table = partial_charges.get(res)
    if res_table is None:
        return out

    for i, atm in enumerate(atoms):
        atm_name = getattr(atm, "name", atm)
        atom_table = res_table.get(atm_name)
        if atom_table is None:
            # Atom not in DB: upstream raises; here its charge is zero.
            continue
        for variant in patches:
            if variant in atom_table:
                out[i] = np.float32(atom_table[variant])
                break
    return out


def atom_charges_for_pose_stack(
    pose_stack: Any,
    packed_block_types: Any,
    elec_db: Any,
) -> jax.Array:
    """Assign a partial charge to every atom slot of a ``PoseStack``.

    Parameters
    ----------
    pose_stack:
        A :class:`~jtmol.pose.pose_stack.PoseStack` -- read:
        ``block_type_ind``, ``block_coord_offset``, and the shape of
        ``coords``.
    packed_block_types:
        The matching ``PackedBlockTypes`` palette. Must match the one
        stored on ``pose_stack``.
    elec_db:
        An ``ElecDatabase`` (or anything with ``atom_charge_parameters``
        of the same shape).

    Returns
    -------
    ``float32[n_poses, max_n_atoms_per_pose]``
        Row-major, with zero padding for non-real atom slots and for
        atoms missing from the charge DB.
    """
    per_type_charges = np.asarray(palette_tables(packed_block_types, elec_db)[0])

    # Use the pose-level index cache shared across every term so a
    # single ``pose_atom_block_index`` trace is reused.
    from jtmol.score.common.count_pair import scatter_many_per_atom

    (charges,) = scatter_many_per_atom(
        (per_type_charges,), pose_stack, packed_block_types, defaults=(0.0,)
    )
    return charges


# --------------------------------------------------------------------- #
# Count-pair representative mapping                                      #
# --------------------------------------------------------------------- #


def _cp_reps_dict(elec_db: Any) -> Dict[str, Dict[str, Dict[str, str]]]:
    """Parse ``atom_cp_reps_parameters`` into
    ``{res: {outer_atom: {patch: inner_atom}}}``.

    See the upstream comment in :mod:`tmol.score.elec.params` for the
    subtle "last-write-wins" semantics of overlapping entries; iterating
    in declared order and overwriting keeps that behaviour.
    """

    out: Dict[str, Dict[str, Dict[str, str]]] = {}
    for row in elec_db.atom_cp_reps_parameters:
        tag = row.res.split(":")
        assert len(tag) <= 2, "Each cp-rep mapping can only be specialized by one patch: " + row.res
        if len(tag) == 1:
            base, patch = tag[0], ""
        else:
            base, patch = tag[0], tag[1]
        out.setdefault(base, {}).setdefault(row.atm_outer, {})[patch] = row.atm_inner
    return out


def representative_mapping_for_block_type(
    block_type: Any, cp_reps: Dict[str, Dict[str, Dict[str, str]]]
) -> np.ndarray:
    """``int32[n_atoms]`` remap ``atom -> representative_atom`` for one BT.

    An atom with no remap points at itself. This is the count-pair
    representative logic: pretend a closer atom is actually at the
    position of a specific further-out atom, so short-range
    interactions get correctly scaled.
    """

    n = len(block_type.atoms)
    mapping = np.arange(n, dtype=np.int32)

    name = str(block_type.name)
    res, *patches = name.split(":")
    patches.append("")

    res_table = cp_reps.get(res)
    if res_table is None:
        return mapping

    atom_to_idx = getattr(block_type, "atom_to_idx", None)
    if atom_to_idx is None:
        atom_to_idx = {a.name: i for i, a in enumerate(block_type.atoms)}

    for outer_name in atom_to_idx.keys():
        patch_table = res_table.get(outer_name)
        if patch_table is None:
            continue

        inner_name = None
        for v in patches:
            if v in patch_table:
                inner_name = patch_table[v]
                break
        if inner_name is None:
            continue
        if inner_name not in atom_to_idx:
            raise KeyError(
                "Invalid elec cp mapping: " + res + " " + outer_name + "->" + str(inner_name)
            )
        # "inner" is really the far atom used as outer's representative
        mapping[atom_to_idx[inner_name]] = atom_to_idx[outer_name]

    return mapping


def palette_tables(pbt: Any, elec_db: Any) -> tuple:
    """``(charges, intra, inter)`` of the block types of ``pbt``, kept on the
    palette by database.

    ``charges`` is ``float32[n_types, max_n_atoms]``, zero for atoms missing
    from the database. ``intra`` and ``inter`` are ``int32[n_types,
    max_n_atoms, max_n_atoms]``: at ``[t, a, b]`` the number of bonds between
    the count-pair representatives of the atoms ``a`` and ``b`` of a block
    type, and between ``a`` and the representative of ``b``, for the
    separations inside a block and across blocks.
    """
    build = lambda: _palette_tables(pbt, elec_db)
    return kept_on(pbt, ("elec", id(elec_db)), build, elec_db)


def _palette_tables(pbt: Any, elec_db: Any) -> tuple:
    partial_charges = _partial_charges_dict(elec_db)
    cp_reps = _cp_reps_dict(elec_db)

    n_types = int(pbt.n_types)
    max_n_atoms = int(pbt.max_n_atoms)

    charges = np.zeros((n_types, max_n_atoms), dtype=np.float32)
    inter = np.zeros((n_types, max_n_atoms, max_n_atoms), dtype=np.int32)
    intra = np.zeros((n_types, max_n_atoms, max_n_atoms), dtype=np.int32)

    # Fall back to the PBT-packed path_distance if a block type has no
    # ``path_distance`` attribute of its own.
    packed_pd = np.asarray(pbt.intrares_path_distance)

    for i, bt in enumerate(pbt.active_block_types):
        rc = _charges_for_block_type(bt, partial_charges)
        charges[i, : rc.shape[0]] = rc

        rep = representative_mapping_for_block_type(bt, cp_reps)
        n = rep.shape[0]

        pd = getattr(bt, "path_distance", None)
        if pd is None:
            pd = packed_pd[i, :n, :n]
        pd = np.asarray(pd, dtype=np.int32)[:n, :n]

        inter[i, :n, :n] = pd[:, rep]
        intra[i, :n, :n] = pd[rep][:, rep]

    return as_jnp(charges), as_jnp(intra), as_jnp(inter)


__all__ = [
    "ElecGlobalParams",
    "elec_global_params_from_database",
    "atom_charges_for_pose_stack",
    "representative_mapping_for_block_type",
]
