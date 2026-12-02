"""Agreement with tmol 1.0.0 on a 14-residue peptide, and the rules behind it.

``data/1lu6_tmol.pdb`` is PDB entry 1LU6 as written by tmol 1.0.0, with every
hydrogen, so both codes score the same atoms at the same coordinates. The
reference energies below were computed by tmol 1.0.0 on that file in float64.
``scripts/parity_vs_tmol.py`` runs the same comparison on larger structures.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import jtmol
from jtmol.database import ParameterDatabase
from jtmol.score import SCORE_FUNCTIONS_DIR
from jtmol.score.score_function import ScoreFunction
from jtmol.score.score_types import ScoreType

DATA = os.path.join(os.path.dirname(__file__), "data")
PEPTIDE = os.path.join(DATA, "1lu6_tmol.pdb")

# Unweighted per-term energies from tmol 1.0.0, beta2016.sfxn.
TMOL_1_0_BETA2016 = {
    "fa_ljatr": -38.58963267536227,
    "fa_ljrep": 7.030183411994908,
    "fa_lk": 40.10879710896119,
    "fa_elec": -17.834584439448495,
    "hbond": -6.351467198735387,
    "cart_lengths": 0.5740407183416367,
    "cart_angles": 0.019266302964054658,
    "cart_torsions": 0.28620612887048885,
    "cart_impropers": 0.015275977293678149,
    "cart_hxltorsions": 2.353835057878624,
    "disulfide": 0.0,
    "rama": -4.822157892771203,
    "omega": 0.24203433675943245,
    "dunbrack_rot": 9.927392546765015,
    "dunbrack_rotdev": 1.098253030431147,
    "dunbrack_semirot": 10.177748723638524,
    "lk_ball_iso": 48.37506050898228,
    "lk_ball": 13.517808621991042,
    "lk_bridge": 0.4416286290566135,
    "lk_bridge_uncpl": 1.8090826977272552,
    "ref": 9.240572929382324,
    "gen_torsions": 0.0,
    "na_torsion": 0.0,
    "na_torsion_well": 0.0,
    "metal_coordination": 0.0,
}
# Weighted totals from tmol 1.0.0.
TMOL_1_0_BETA2016_TOTAL = -1.912081936673968
TMOL_1_0_BETA_SOFT_TOTAL = 1.6524529204145215
# Unweighted, from tmol 1.0.0 with beta_soft.sfxn.
TMOL_1_0_BETA_SOFT = {"fa_ljrep": 3.3795086583733536, "ref": 13.292200088500977}


@pytest.fixture(scope="module")
def peptide():
    return jtmol.pose_stack_from_pdb(PEPTIDE)


def _unweighted(sfxn, pose):
    weights = sfxn.weights
    return {
        st.name: float(np.asarray(v).sum()) / weights[st]
        for st, v in sfxn.score_by_term(pose).items()
    }


def test_beta2016_terms_match_tmol_1_0(peptide):
    sfxn = jtmol.beta2016_score_function()
    assert {st.name for st in sfxn.active_score_types()} == set(TMOL_1_0_BETA2016)
    mine = _unweighted(sfxn, peptide)
    for name, ref in TMOL_1_0_BETA2016.items():
        assert mine[name] == pytest.approx(ref, abs=1e-3, rel=1e-4), name
    total = float(np.asarray(sfxn(peptide)).sum())
    assert total == pytest.approx(TMOL_1_0_BETA2016_TOTAL, abs=5e-3)


def test_beta_soft_matches_tmol_1_0(peptide):
    sfxn = ScoreFunction.from_sfxn_file(os.path.join(SCORE_FUNCTIONS_DIR, "beta_soft.sfxn"))
    mine = _unweighted(sfxn, peptide)
    for name, ref in TMOL_1_0_BETA_SOFT.items():
        assert mine[name] == pytest.approx(ref, abs=1e-3, rel=1e-4), name
    # The soft wall and the reference energies are the only differences.
    for name in ("fa_ljatr", "fa_lk", "rama", "cart_angles"):
        assert mine[name] == pytest.approx(TMOL_1_0_BETA2016[name], abs=1e-3, rel=1e-4)
    total = float(np.asarray(sfxn(peptide)).sum())
    assert total == pytest.approx(TMOL_1_0_BETA_SOFT_TOTAL, abs=5e-3)


def test_default_weights_come_from_the_sfxn_file():
    sfxn = jtmol.beta2016_score_function()
    assert sfxn.get_weight(ScoreType.rama) == 1.0
    assert sfxn.get_weight(ScoreType.cart_hxltorsions) == 1.0
    # jtmol's own channels stay available but are not in upstream's file.
    assert sfxn.get_weight(ScoreType.gen_bond_length) == 0.0
    sfxn.set_weight(ScoreType.gen_bond_length, 0.5)
    assert ScoreType.gen_bond_length in sfxn.active_score_types()


def test_residue_types_carry_bond_order_and_ring_flag():
    chem = ParameterDatabase.get_default().chemical
    by_name = {r.name: r for r in chem.residues}
    # 312 residue types in tmol 1.0.0's patched default database.
    assert len(chem.residues) == 312
    for name in ("DA", "RU:na3prime", "DALA", "ZN_tetrahedral", "SF4", "AIB", "HIS_DEP"):
        assert name in by_name

    his = by_name["HIS"]
    idx = his.atom_to_idx
    assert his.bond_to_type[(idx["C"], idx["O"])] == 2  # DOUBLE
    assert his.bond_to_type[(idx["CG"], idx["ND1"])] == 4  # AROMATIC
    assert his.bond_to_ringness[(idx["CG"], idx["ND1"])]
    assert not his.bond_to_ringness[(idx["CA"], idx["CB"])]
    assert his.connection_bond_types.tolist() == [4, 4]  # peptide bonds

    # The nucleic acid residues write bond orders as integers.
    dc = by_name["DC"]
    assert dc.bond_to_type[(dc.atom_to_idx["C2"], dc.atom_to_idx["O2"])] == 2


def test_third_atom_bonded_to_the_root_is_placed_from_the_root():
    by_name = {r.name: r for r in ParameterDatabase.get_default().chemical.residues}
    # Water: both hydrogens hang off the oxygen. Coordinates from tmol 1.0.0.
    np.testing.assert_allclose(
        by_name["HOH"].ideal_coords,
        [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.239987, 0.926627, 0.0]],
        atol=1e-6,
    )
    # Cobalt hexammine has two ligands collinear with the metal.
    assert np.isfinite(by_name["NCO"].ideal_coords).all()


def test_backbone_lookup_is_read_from_the_binary_tables():
    # CYD and HIS_POS are rows of rama.zip and omega_bbdep.zip only; the
    # YAML lookups do not list them.
    scoring = ParameterDatabase.get_default().scoring
    rama = {(r.res_middle, r.res_upper): r.table_id for r in scoring.rama.rama_lookup}
    assert rama[("CYD", "_")] == "CYS"
    assert rama[("HIS_POS", "PRO")] == "HIS_prepro"
    omega = {r.res_middle for r in scoring.omega_bbdep.bbdep_omega_lookup}
    assert {"CYD", "HIS_POS", "AIB"} <= omega


def test_missing_rotamer_wells_take_a_defined_neighbour():
    from jtmol.score.dunbrack.dunbrack_energy_term import _fill_missing_wells

    # Two chi, wells indexed 3 * bin(chi1) + bin(chi2); -1 is undefined.
    ri2ti = np.array([0, -1, 1, -1, -1, -1, 2, -1, -1], dtype=np.int32)
    probs = np.zeros((3, 2, 2))
    probs[1] = 0.9  # table row 1 is the most probable rotamer
    _fill_missing_wells(ri2ti, 2, probs)
    # Well 4 has no defined neighbour in either chi and takes row 1.
    assert ri2ti.tolist() == [0, 0, 1, 0, 1, 1, 2, 2, 2]


def test_hydroxyl_donor_sets_sigma_whichever_atom_accepts():
    from jtmol.score.lk_ball.potentials import LK_BALL_DEFAULTS, lj_sigma

    # i: amide nitrogen donor. j: hydroxyl oxygen, donor and acceptor.
    sigma = lj_sigma(
        1.8,
        1.5,
        is_donor_i=1.0,
        is_donor_j=1.0,
        is_hydroxyl_i=0.0,
        is_hydroxyl_j=1.0,
        is_polarh_i=0.0,
        is_polarh_j=0.0,
        is_acceptor_i=0.0,
        is_acceptor_j=1.0,
    )
    assert float(sigma) == pytest.approx(LK_BALL_DEFAULTS.lj_hbond_OH_donor_dis)


def test_proline_nitrogen_is_a_donor_to_the_lk_ball_pair_potential():
    """An acceptor oxygen against the nitrogen of a proline.

    ``data/tmol1/gln_pro_contact.tmol1.pdb`` is residues 30 to 32 and 36 to
    38 of 1UBQ as written by tmol 1.0.0, with a rotamer of GLN 31 whose OE1
    is 2.2 A from the N of PRO 37. The atom type of that nitrogen is flagged
    a donor, which sets the separation the pair potential uses, although it
    has no hydrogen and builds no water.
    """
    pose = jtmol.pose_stack_from_pdb(os.path.join(DATA, "tmol1", "gln_pro_contact.tmol1.pdb"))
    sfxn = ScoreFunction(ParameterDatabase.get_default())
    for st in (ScoreType.lk_ball_iso, ScoreType.lk_ball):
        sfxn.set_weight(st, 1.0)
    mine = _unweighted(sfxn, pose)
    # Unweighted, from tmol 1.0.0. Without the donor flag both are 0.03 lower.
    assert mine["lk_ball_iso"] == pytest.approx(22.58674780808547, abs=3e-3)
    assert mine["lk_ball"] == pytest.approx(7.996029117992276, abs=3e-3)


def test_missing_density_leaves_residues_unconnected(tmp_path):
    # Without residue 7 the C of residue 6 is 4.3 A from the N of residue 8.
    gapped = tmp_path / "gapped.pdb"
    with open(PEPTIDE) as src:
        gapped.write_text(
            "".join(line for line in src if line.startswith("ATOM") and int(line[22:26]) != 7)
        )
    pose = jtmol.pose_stack_from_pdb(str(gapped))
    conn = np.asarray(pose.inter_residue_connections)[0]
    bts = pose.packed_block_types.active_block_types
    bti = np.asarray(pose.block_type_ind)[0]
    assert [bts[i].name for i in bti[5:7]] == ["TRP", "ARG"]
    assert conn[5, bts[bti[5]].up_connection_ind, 0] == -1
    assert conn[6, bts[bti[6]].down_connection_ind, 0] == -1
    assert conn[4, bts[bti[4]].up_connection_ind, 0] == 5
