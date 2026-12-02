"""Dimorphite-DL's protonation state of a small molecule at one pH, and the
site rules that decide it."""

from __future__ import annotations

from rdkit import Chem, rdBase

from jtmol.extern.dimorphite_dl.dimorphite_dl import (
    ProtSubstructFuncs,
    protonate_mol_variants,
)

__all__ = ["protonate_at_ph", "site_rules"]


def protonate_at_ph(mol: Chem.Mol, ph: float, *, max_variants: int = 128):
    """The first Dimorphite-DL state of ``mol`` at ``ph``, atoms in input order.

    A site whose pKa is within 0.1 standard deviations of ``ph`` takes both
    states, and ``max_variants`` bounds the states kept after each site.
    ``mol`` is not modified. Returns ``None`` if it cannot be neutralised.
    """
    with rdBase.BlockLogs():
        variants = protonate_mol_variants(
            mol, min_ph=ph, max_ph=ph, pka_precision=0.1, max_variants=max_variants
        )
    return variants[0] if variants else None


def site_rules():
    """The site rules in priority order: name, SMARTS, and per site its match
    index, pKa mean and standard deviation."""
    return tuple(
        (name, smarts, sites)
        for name, smarts, _, sites in ProtSubstructFuncs._compiled_substructures()
    )
