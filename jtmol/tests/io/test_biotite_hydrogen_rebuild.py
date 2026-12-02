"""``pose_stack_from_biotite`` rebuilds missing hydrogens.

The test strips the hydrogens from 1ubq, builds the pose through the
biotite entry point, and asserts that ``fa_ljrep`` stays below 1000 (a
hydrogen left at the origin raises it to ~1e7) and that every non-bonded
term is within 1.0 of the pose ``pose_stack_from_pdb`` builds.
"""

from __future__ import annotations

import numpy as np

_PDB = "jtmol/tests/data/1ubq.pdb"
_NONBONDED = ("fa_ljatr", "fa_ljrep", "fa_lk", "fa_elec", "hbond")


def _terms(sfxn, ps):
    return {s.name: float(np.asarray(v).sum()) for s, v in sfxn.score_by_term(ps).items()}


def test_biotite_rebuilds_hydrogens_matches_pdb_path():
    import biotite.structure as struc
    import biotite.structure.io.pdb as pdb
    import jtmol
    from jtmol.io.pose_stack_from_biotite import pose_stack_from_biotite

    atoms = pdb.PDBFile.read(_PDB).get_structure(model=1)
    atoms = atoms[struc.filter_amino_acids(atoms)]
    atoms = atoms[atoms.element != "H"]  # strip H; the biotite path rebuilds it

    sfxn = jtmol.beta2016_score_function()
    tb = _terms(sfxn, pose_stack_from_biotite(atoms))
    tp = _terms(sfxn, jtmol.pose_stack_from_pdb(_PDB))

    # H-at-origin inflates fa_ljrep to ~1e7+. Rebuilt H keeps it in the low
    # hundreds, as on the pdb path.
    assert tb["fa_ljrep"] < 1000.0, (
        f"fa_ljrep={tb['fa_ljrep']:.0f} -- hydrogens not rebuilt (left at origin)"
    )
    for t in _NONBONDED:
        assert abs(tb[t] - tp[t]) < 1.0, (
            f"{t}: biotite {tb[t]:.2f} vs pdb {tp[t]:.2f} -- H-rebuild parity broken"
        )
