"""Top-level ``jtmol.database`` package.

This module aggregates the chemical and scoring databases into a single
:class:`ParameterDatabase` - the unified handle most downstream code
(score functions, packers, relax protocols) consumes.

Upstream reference: :mod:`tmol.database.__init__`.

The design mirrors upstream:

* :class:`ChemicalDatabase` - raw YAML-sourced residue / atom / variant
  definitions (see :mod:`jtmol.database.chemical`).
* :class:`PatchedChemicalDatabase` - the "refined" view used by scoring
  / packing code, produced by ``PatchedChemicalDatabase.from_chem_db``
  (see :mod:`jtmol.chemical.patched_chemdb`).
* :class:`ScoringDatabase` - all scoring-term YAMLs bundled together
  (see :mod:`jtmol.database.scoring`).

``ParameterDatabase`` then pairs the patched chemical db with the scoring
db. The two most common entry points are:

* :meth:`ParameterDatabase.get_default` - memoized load of the default
  YAMLs shipped under ``default/`` next to this file. This is what
  :func:`jtmol.score.beta2016_score_function` uses when no database
  is passed in explicitly.
* :meth:`ParameterDatabase.from_file` - load from an arbitrary directory
  that contains ``chemical/`` and ``scoring/`` sub-directories in the
  same layout as ``default/``.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, ClassVar, Optional

import attr

from jtmol.database.chemical import ChemicalDatabase
from jtmol.database.scoring import ScoringDatabase

# jtmol.chemical depends on this package, so PatchedChemicalDatabase is
# imported inside the methods that build one.
if TYPE_CHECKING:
    from jtmol.chemical.patched_chemdb import PatchedChemicalDatabase


@attr.s(auto_attribs=True, slots=False)
class ParameterDatabase:
    """Aggregate of chemical + scoring parameter databases.

    Fields
    ------
    scoring:
        A :class:`ScoringDatabase` - every scoring-term YAML bundled
        into one record.
    chemical:
        A :class:`PatchedChemicalDatabase` - the refined, variant-aware
        view of the raw :class:`ChemicalDatabase`.

    Use :meth:`get_default` for the built-in defaults, or
    :meth:`from_file` to load from a custom directory.
    """

    scoring: ScoringDatabase
    chemical: "PatchedChemicalDatabase"

    # The database ``get_default`` returns, parsed once per process.
    _default: ClassVar[Optional["ParameterDatabase"]] = None

    @classmethod
    def get_default(cls) -> "ParameterDatabase":
        """Return the default :class:`ParameterDatabase` (memoized).

        Loads YAMLs from ``jtmol/database/default/`` the first time
        it is called and caches the result on the class. Subsequent
        calls return the same instance - this is important because the
        default chemical database is large (hundreds of residue types)
        and should not be re-parsed on every score-function build.
        """
        if cls._default is None:
            from jtmol.chemical.patched_chemdb import default_patched_chemdb

            # The pose loaders read the chemical half through
            # default_patched_chemdb. Sharing that object parses and patches
            # the residue types once per process, not twice.
            cls._default = cls(
                scoring=_scoring_from_file(
                    os.path.join(os.path.dirname(__file__), "default", "scoring")
                ),
                chemical=default_patched_chemdb(),
            )
        return cls._default

    @classmethod
    def from_file(cls, path: str) -> "ParameterDatabase":
        """Load a ``ParameterDatabase`` from a directory.

        ``path`` must contain two sub-directories:

        * ``chemical/`` - passed to
          :meth:`ChemicalDatabase.from_file`, then wrapped with
          :meth:`PatchedChemicalDatabase.from_chem_db`.
        * ``scoring/`` - passed to :meth:`ScoringDatabase.from_file`.

        The layout mirrors upstream ``tmol/database/default/``.
        """
        chem_path = os.path.join(path, "chemical")
        scoring_path = os.path.join(path, "scoring")

        from jtmol.chemical.patched_chemdb import patched_chemdb_from_file

        return cls(
            scoring=_scoring_from_file(scoring_path),
            chemical=patched_chemdb_from_file(chem_path),
        )


def _scoring_from_file(path: str) -> ScoringDatabase:
    """``ScoringDatabase.from_file(path)``, read back from :mod:`jtmol.cache`
    when that is on and holds it."""
    from jtmol.cache import load_or_build

    return load_or_build("scoring", path, lambda: ScoringDatabase.from_file(path), ScoringDatabase)


def _inject_residue_params(
    param_db: ParameterDatabase,
    residue_types,
    atom_types=None,
    partial_charges=None,
    cartbonded_params=None,
    variants=None,
    connection_params=None,
) -> ParameterDatabase:
    """A new ParameterDatabase with residue types added; ``param_db`` is unchanged.

    ``partial_charges`` is ``{res_name: {atom: charge}}`` and
    ``cartbonded_params`` is ``{res_name: CartRes}``. ``variants`` are patches
    the new residues bring; they also patch partners already in the database.
    ``connection_params`` are ``ConnectionCartRes`` records.
    """
    from jtmol.database.scoring.elec import PartialCharges

    chemical = param_db.chemical
    new_atom_types = chemical.atom_types
    if atom_types:
        existing = {at.name for at in new_atom_types}
        new_atom_types = (
            *new_atom_types,
            *(at for at in atom_types if at.name not in existing),
        )
    if variants:
        chemical = attr.evolve(chemical, atom_types=new_atom_types)
        chemical = chemical.with_variants_applied(variants)
    chemical = chemical.with_added_residues(residue_types, atom_types=new_atom_types)

    elec = param_db.scoring.elec
    if partial_charges:
        elec = attr.evolve(
            elec,
            atom_charge_parameters=(
                *elec.atom_charge_parameters,
                *(
                    PartialCharges(res=res, atom=atom, charge=charge)
                    for res, charges in partial_charges.items()
                    for atom, charge in charges.items()
                ),
            ),
        )

    cart = param_db.scoring.cartbonded
    if cartbonded_params or connection_params:
        cart = type(cart).from_cartres_dict(
            {**cart.residue_params, **(cartbonded_params or {})},
            tuple(dict.fromkeys((*cart.connection_params, *(connection_params or ())))),
        )

    return attr.evolve(
        param_db,
        scoring=attr.evolve(param_db.scoring, elec=elec, cartbonded=cart),
        chemical=chemical,
    )


__all__ = [
    "ParameterDatabase",
    "ChemicalDatabase",
    "ScoringDatabase",
]
