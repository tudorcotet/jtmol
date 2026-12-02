"""beta_jan25 energy function: the Haddox et al. 2025 LJ refit of beta_nov16.

Asserts the 15 refit parameters (fa_rep weight + LJ radius/well-depth of the
clashing carbon/hydrogen atom types, aliphatic carbons uncoupled), and that
score functions of two databases coexist in one process: the tables a palette
keeps are those of the database that asks for them.
"""

from __future__ import annotations

import attrs
import numpy as np
import pytest

import jtmol
from jtmol.pack import SetPackerTask, build_rotamers, rotamer_energies
from jtmol.score import _BETA_JAN25_FA_REP, _BETA_JAN25_LJ
from jtmol.score.common import take
from jtmol.tests.test_pack import _task

_PDB = "jtmol/tests/data/1ubq.pdb"


def _terms(sfxn, ps):
    return {s.name: float(np.asarray(v).sum()) for s, v in sfxn.score_by_term(ps).items()}


def test_beta_jan25_params_are_the_published_15():
    # 7 atom types x (radius, well-depth) = 14, plus the fa_rep weight = 15.
    assert _BETA_JAN25_FA_REP == 0.6191  # beta_nov16: 0.55
    assert len(_BETA_JAN25_LJ) == 7
    assert _BETA_JAN25_LJ["CH3"] == (2.06, 0.064)
    assert _BETA_JAN25_LJ["CH0"] == (2.04, 0.075)
    assert _BETA_JAN25_LJ["Caro"] == (2.02, 0.070)  # Rosetta aroC
    # aliphatic carbons uncoupled (distinct radii), unlike beta_nov16.
    radii = {_BETA_JAN25_LJ[c][0] for c in ("CH0", "CH1", "CH2", "CH3")}
    assert len(radii) > 1


def test_beta_jan25_is_more_repulsive_and_isolated():
    ps = jtmol.pose_stack_from_pdb(_PDB)
    t16 = _terms(jtmol.beta2016_score_function(), ps)
    t25 = _terms(jtmol.beta_jan25_score_function(), ps)

    # the LJ-parameter refit propagates (not just the weight): the RAW
    # repulsion (before weighting) is higher, and attraction changes too.
    assert t25["fa_ljrep"] / 0.6191 > t16["fa_ljrep"] / 0.55 + 1.0
    assert abs(t25["fa_ljatr"] - t16["fa_ljatr"]) > 1.0

    # switching back to beta_nov16 on the SAME pose reproduces it exactly:
    # the per-parameter-set annotation cache must re-annotate correctly.
    t16b = _terms(jtmol.beta2016_score_function(), ps)
    assert abs(sum(t16b.values()) - sum(t16.values())) < 1e-3

    # the process-default parameter database is untouched by building jan25.
    from jtmol.database import ParameterDatabase

    ch3 = next(
        p
        for p in ParameterDatabase.get_default().scoring.ljlk.atom_type_parameters
        if p.name == "CH3"
    )
    assert abs(ch3.lj_radius - 2.01176) < 1e-5  # still the beta_nov16 value


def _other_database(db):
    """``db`` with other charges and donors, without rotamer libraries and with
    other atom types under the rule of the ligands."""
    scoring = db.scoring
    charges = tuple(
        attrs.evolve(p, charge=0.5 * p.charge) for p in scoring.elec.atom_charge_parameters
    )
    donors = tuple(d for d in scoring.hbond.donor_atom_types if d.d != "Nbb")
    rosetta_typed = scoring.genbonded.rosetta_typed - {"CH2", "CH1", "CAbb", "Nbb", "CObb"}
    return attrs.evolve(
        db,
        scoring=attrs.evolve(
            scoring,
            elec=attrs.evolve(scoring.elec, atom_charge_parameters=charges),
            hbond=attrs.evolve(scoring.hbond, donor_atom_types=donors),
            dunbrack=attrs.evolve(scoring.dunbrack, dun_lookup=()),
            genbonded=attrs.evolve(scoring.genbonded, rosetta_typed=rosetta_typed),
        ),
    )


def _everything(sfxn, pose, batch):
    """The energy of ``pose`` along every path, on both forms of the lists."""
    out = {"dense": float(sfxn(pose)[0])}
    for tables in (False, True):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(take, "use_tables", lambda: tables)
            out["fast", tables] = float(jtmol.fast_scorer(pose, sfxn=sfxn)(pose.coords)[0])
            if batch:
                out["batch", tables] = jtmol.batch_scorer([pose, pose], sfxn)()[1]
    rotamers = build_rotamers(pose, SetPackerTask.from_packer_task(_task(pose, sfxn)))
    energies = rotamer_energies(sfxn, pose, rotamers)
    for st, one in energies.one_body.items():
        out["one body", st.name] = float(np.abs(one).sum())
    for st, two in energies.two_body.items():
        out["two body", st.name] = float(abs(two).sum())
    return out


@pytest.mark.parametrize("other", ["beta_jan25", "other tables"])
def test_score_functions_of_two_databases_share_a_palette(other):
    """Each scores on a palette that the other has used, before or after it,
    what it scores on a palette of its own."""
    pose = jtmol.pose_stack_from_pdb("jtmol/tests/data/pack_peptide.pdb")
    pbt = pose.packed_block_types

    def on_fresh_palette():
        palette = type(pbt).from_restypes(pbt.chem_db, pbt.active_block_types)
        return pose.replace(packed_block_types=palette)

    run = lambda sfxn, pose: _everything(sfxn, pose, batch=other == "beta_jan25")
    default = jtmol.beta2016_score_function().param_db
    databases = [
        default,
        jtmol.beta_jan25_score_function().param_db
        if other == "beta_jan25"
        else _other_database(default),
    ]
    sfxns = []
    for db in databases:
        sfxn = jtmol.ScoreFunction(db)
        for name in ("fa_ljatr", "fa_ljrep", "fa_lk", "fa_elec", "hbond", "lk_ball_iso", "lk_ball"):
            sfxn.set_weight(jtmol.ScoreType[name], 1.0)
        sfxn.set_weight(jtmol.ScoreType.dunbrack_rot, 1.0)
        sfxns.append(sfxn)
    alone = [run(sfxn, on_fresh_palette()) for sfxn in sfxns]
    assert abs(alone[0]["dense"] - alone[1]["dense"]) > 0.01
    for order in ((0, 1), (1, 0)):
        shared = on_fresh_palette()
        for k in order:
            got = run(sfxns[k], shared)
            assert got.keys() == alone[k].keys()
            for path, value in got.items():
                assert value == pytest.approx(alone[k][path], rel=1e-6, abs=1e-6), (order, k, path)
        assert got["fast", False] == pytest.approx(got["dense"], rel=1e-5)
        assert got["fast", True] == pytest.approx(got["dense"], rel=1e-5)
