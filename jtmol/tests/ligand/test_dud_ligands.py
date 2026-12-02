"""Two DUD ligands scored from their reference ``.tmol`` params against
Rosetta's score file, as tmol 1.0.0's ``test_dud_ligands.py`` does.

For an isolated ligand Rosetta's intra-residue terms are tmol's pair terms.
The score files hold weighted energies to three decimals.
"""

import pathlib

import numpy as np
import pytest

pytest.importorskip("rdkit")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import biotite.structure.io as bio  # noqa: E402

import jtmol  # noqa: E402
from jtmol.database import ParameterDatabase  # noqa: E402
from jtmol.io.pose_stack_from_biotite import pose_stack_from_atom_array  # noqa: E402
from jtmol.ligand import load_params_file  # noqa: E402
from jtmol.ligand._registry import _inject_ligand_preparations  # noqa: E402

DATA = pathlib.Path(__file__).parent.parent / "data" / "dud_ligands"
ROSETTA_TERMS = {
    "fa_intra_atr_xover4": "fa_ljatr",
    "fa_intra_rep_xover4": "fa_ljrep",
    "fa_intra_sol_xover4": "fa_lk",
    "fa_intra_elec": "fa_elec",
    "gen_bonded": "gen_torsions",
}


@pytest.mark.parametrize("name", ["ZINC00330141", "ZINC00392003"])
def test_ligand_energies_match_rosetta(name):
    (preparation,) = load_params_file(DATA / f"{name}.tmol")
    db = _inject_ligand_preparations(ParameterDatabase.get_default(), [preparation])
    pose = pose_stack_from_atom_array(bio.load_structure(str(DATA / f"{name}_in.pdb")), param_db=db)
    sfxn = jtmol.beta2016_score_function(param_db=db)
    energies = {
        term.name: float(np.asarray(value)[0]) for term, value in sfxn.score_by_term(pose).items()
    }
    rows = [
        line.split()
        for line in (DATA / f"{name}.sc").read_text().splitlines()
        if line.startswith("SCORE:")
    ]
    rosetta = dict(zip(rows[0][1:], rows[1][1:]))
    for rosetta_term, term in ROSETTA_TERMS.items():
        assert energies.get(term, 0.0) == pytest.approx(
            float(rosetta.get(rosetta_term, 0.0)), abs=1e-3
        ), term
