"""Agreement with tmol 1.0.0 on metals, D-amino acids, AIB and deprotonated residues.

``data/tmol1/chem_mix.tmol1.pdb`` holds six chains, moved apart, taken from
upstream's fixtures and written by tmol 1.0.0 with every hydrogen:

* A: the peptide NNQQNY of 1YJO with its zinc, bonded to O and OXT of the
  C-terminal tyrosine;
* B: residues 20 to 47 of the mirror image of 6DMZ (``ncaa_fixtures/6dmz_mod_d``):
  D residues with two disulfides, two D-cysteines whose partners were cut
  away, a D-proline and a D-histidine;
* C: the AIB helix of 9BZT;
* D, E: two stretches of 1UBQ without H3 of the amino terminus, HZ3 of LYS 6,
  HH of TYR 59 and HE2 of HIS 68;
* F: THR-CYS-LEU of 1R21 without the thiol hydrogen.

The reference values below were computed by tmol 1.0.0 on that file in
float64: the residue type of each block, the unweighted energy of each term
of beta2016, and the gradient of metal_coordination.

``data/tmol1/pcluster.tmol1.pdb``, at the end of this file, is a metal
cluster with the cysteines that hold it.
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jtmol
from jtmol.score.score_types import ScoreType

PDB = os.path.join(os.path.dirname(__file__), "data", "tmol1", "chem_mix.tmol1.pdb")

TMOL_1_0_BLOCK_TYPES = [
    "ASN:nterm",
    "ASN",
    "GLN",
    "GLN",
    "ASN",
    "TYR:cterm:metal_O:metal_OXT",
    "ZN_trigonal_bipyramidal",
    "DCYD:nterm",
    "GLY",
    "DASN",
    "DVAL",
    "DCYD",
    "DARG",
    "DTHR",
    "DGLU",
    "GLY",
    "DPHE",
    "DPRO",
    "GLY",
    "GLY",
    "DARG",
    "DCYS_DEP",
    "DARG",
    "GLY",
    "DPHE",
    "DARG",
    "DARG",
    "DARG",
    "DCYD",
    "DPHE",
    "DCYD",
    "DTHR",
    "DTHR",
    "DHIS",
    "DCYS_DEP:cterm",
    "LEU:nterm",
    "AIB",
    "ALA",
    "AIB",
    "LEU",
    "AIB",
    "GLN",
    "AIB",
    "LEU:cterm",
    "MET:nterm_neutral",
    "GLN",
    "ILE",
    "PHE",
    "VAL",
    "LYS_DEP",
    "THR",
    "LEU:cterm",
    "ASP:nterm",
    "TYR_DEP",
    "ASN",
    "ILE",
    "GLN",
    "LYS",
    "GLU",
    "SER",
    "THR",
    "LEU",
    "HIS_DEP",
    "LEU:cterm",
    "THR:nterm",
    "CYS_DEP",
    "LEU:cterm",
]

TMOL_1_0_BETA2016 = {
    "fa_ljatr": -201.99936910278794,
    "fa_ljrep": 59.13028885825325,
    "fa_lk": 168.5413044526117,
    "fa_elec": -37.91812706933699,
    "hbond": -21.834042547366995,
    "cart_lengths": 93.32533553695401,
    "cart_angles": 94.61639813160728,
    "cart_torsions": 141.90787935908398,
    "cart_impropers": 22.087076929640947,
    "cart_hxltorsions": 24.112456126668448,
    "disulfide": -1.7743713243469215,
    "rama": 7.971274291674791,
    "omega": 8.249131305639786,
    "dunbrack_rot": 63.15853682686675,
    "dunbrack_rotdev": 90.48325746724723,
    "dunbrack_semirot": 78.3746021077897,
    "lk_ball_iso": 229.58933858090143,
    "lk_ball": 72.35919851970218,
    "lk_bridge": 0.7279012075427616,
    "lk_bridge_uncpl": 3.949280154530583,
    "ref": 18.102766036987305,
    "metal_coordination": 19.636597574088967,
}

# d(metal_coordination)/dx from torch.autograd.grad, by (block, atom name).
# The site virtuals V3 to V5 face no donor and feel only the fan.
TMOL_1_0_METAL_GRADIENT = {
    (5, "O"): [-1.2143976444125888, 1.422929137423223, 7.938918022131082],
    (5, "OXT"): [-29.324090979639188, -2.4009603594721423, 26.178427722340274],
    (6, "ZN"): [16.035468588552764, -2.1042325701691067, -29.701445332939368],
    (6, "V1"): [1.888432940951353, -1.0564381475420317, -7.137464630588757],
    (6, "V2"): [12.616658758648132, 4.138745589550241, 2.7213904121514356],
    (6, "V3"): [0.00024080158914300948, -0.00035385769170806844, 0.0003114495457353646],
    (6, "V4"): [-0.0006813512446723996, 0.0006124134553511099, 0.00015927275914267753],
    (6, "V5"): [-0.0016311144449422355, -0.00030220555382560847, -0.0002969153995446679],
}


@pytest.fixture(scope="module")
def pose():
    return jtmol.pose_stack_from_pdb(PDB)


def _block_types(pose):
    pbt = pose.packed_block_types
    return [pbt.active_block_types[i] for i in np.asarray(pose.block_type_ind)[0]]


def test_residue_types_match_tmol_1_0(pose):
    assert [bt.name for bt in _block_types(pose)] == TMOL_1_0_BLOCK_TYPES


def test_metal_sites_are_bonded_to_their_donors(pose):
    bts = _block_types(pose)
    irc = np.asarray(pose.inter_residue_connections)[0]
    zn = TMOL_1_0_BLOCK_TYPES.index("ZN_trigonal_bipyramidal")
    donors = set()
    for site in bts[zn].metal_sites[0].site_connections:
        other, conn = irc[zn, bts[zn].connection_to_cidx[site]]
        if other >= 0:
            assert not bts[other].connections[conn].kinematic
            donors.add((int(other), bts[other].connections[conn].atom))
    assert donors == {(zn - 1, "O"), (zn - 1, "OXT")}
    # atoms bonded through a metal are counted as bonded: O-Zn-OXT is two bonds
    sep = np.asarray(pose.inter_block_bondsep)[0]
    o, oxt = (bts[zn - 1].connection_to_cidx[c] for c in ("metal_O", "metal_OXT"))
    assert sep[zn - 1, zn - 1, o, oxt] == 2


def test_beta2016_terms_match_tmol_1_0(pose):
    sfxn = jtmol.beta2016_score_function()
    weights = sfxn.weights
    mine = {
        st.name: float(np.asarray(v).sum()) / weights[st]
        for st, v in sfxn.score_by_term(pose).items()
    }
    for name, ref in TMOL_1_0_BETA2016.items():
        assert mine[name] == pytest.approx(ref, abs=1e-3, rel=1e-4), name


def test_metal_coordination_gradient_matches_tmol_1_0(pose):
    from jtmol.database import ParameterDatabase
    from jtmol.score.metal import MetalCoordinationEnergyTerm

    term = MetalCoordinationEnergyTerm(ParameterDatabase.get_default())
    state = term.setup_for_pose_stack(pose)
    grad = np.asarray(
        jax.grad(
            lambda c: jnp.sum(term(pose, state, coords_override=c)[ScoreType.metal_coordination])
        )(pose.coords)
    )[0]
    bts = _block_types(pose)
    offsets = np.asarray(pose.block_coord_offset)[0]
    expected = np.zeros_like(grad)
    for (block, atom), value in TMOL_1_0_METAL_GRADIENT.items():
        expected[offsets[block] + bts[block].atom_to_idx[atom]] = value
    assert np.allclose(grad, expected, atol=2e-3)

    # and against a central difference along a random direction
    c = np.asarray(pose.coords, dtype=np.float64)
    d = np.random.default_rng(0).normal(size=c.shape)
    d[0, np.abs(grad).max(axis=-1) == 0] = 0.0
    h = 1e-3

    def energy(x):
        e = term(pose, state, coords_override=jnp.asarray(x, dtype=jnp.float32))
        return float(e[ScoreType.metal_coordination][0])

    fd = (energy(c + h * d) - energy(c - h * d)) / (2 * h)
    assert fd == pytest.approx(float((grad * d[0]).sum()), rel=2e-2, abs=1e-2)


# --------------------------------------------------------------------------- #
# The P-cluster of nitrogenase (7ADR, ``metal_fixtures/clf_nitrogenase_7adr``)
# with its six cysteines, each cut out as a residue of its own: a metal
# cluster, two cysteines whose sulfur bridges two irons, and site virtuals of
# two irons that face the same sulfur.
# --------------------------------------------------------------------------- #

P_CLUSTER = os.path.join(os.path.dirname(__file__), "data", "tmol1", "pcluster.tmol1.pdb")

TMOL_1_0_P_CLUSTER_TYPES = [
    "CYS_DEP:cterm:nterm:metal_SG",
    "CYS_DEP:cterm:nterm:metal2_SG",
    "CYS_DEP:cterm:nterm:metal_SG",
    "CYS_DEP:cterm:nterm:metal_SG",
    "CYS_DEP:cterm:nterm:metal2_SG",
    "CYS_DEP:cterm:nterm:metal_SG",
    "CLF",
]

# Unweighted, from tmol 1.0.0. fa_lk and fa_ljrep hold the cluster's own
# iron pairs four bonds apart at full weight, and nothing from its virtuals.
TMOL_1_0_P_CLUSTER = {
    "fa_ljatr": -4.9247988300585686,
    "fa_ljrep": 0.1625799856232713,
    "fa_lk": 6.93407065391081,
    "fa_elec": -4.126530262909567,
    "cart_lengths": 10.632209110364654,
    "cart_angles": 4.869494800535346,
    "cart_impropers": 0.2659830186031475,
    "metal_coordination": 57.244750820380084,
}


def test_p_cluster_matches_tmol_1_0():
    from jtmol.database import ParameterDatabase
    from jtmol.score.cartbonded.cartbonded_energy_term import CartBondedEnergyTerm
    from jtmol.score.elec.elec_energy_term import ElecEnergyTerm
    from jtmol.score.ljlk.ljlk_energy_term import LJLKEnergyTerm
    from jtmol.score.metal import MetalCoordinationEnergyTerm

    pose = jtmol.pose_stack_from_pdb(P_CLUSTER)
    assert [bt.name for bt in _block_types(pose)] == TMOL_1_0_P_CLUSTER_TYPES

    db = ParameterDatabase.get_default()
    mine = {}
    for cls in (
        LJLKEnergyTerm,
        ElecEnergyTerm,
        CartBondedEnergyTerm,
        MetalCoordinationEnergyTerm,
    ):
        term = cls(db)
        for st, value in term(pose, term.setup_for_pose_stack(pose)).items():
            mine[st.name] = float(np.asarray(value)[0])
    for name, ref in TMOL_1_0_P_CLUSTER.items():
        assert mine[name] == pytest.approx(ref, abs=1e-3, rel=1e-4), name
