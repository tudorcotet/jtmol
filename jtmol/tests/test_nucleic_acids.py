"""Nucleic acids load and score as in tmol 1.0.0.

The three inputs under ``data/nucleic`` are pieces of upstream's fixtures as
tmol 1.0.0 wrote them, with every atom: four base pairs of the 1BNA DNA
duplex (one strand keeps its 5' phosphate), six nucleotides of the 3ZP8 RNA
and seven residues of the 1YSA protein with the nine nucleotides they touch.
The block types, the unweighted energies of ``beta2016.sfxn`` and the
gradients are tmol 1.0.0's on those files, computed in float64.
"""

from __future__ import annotations

import os

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

import jtmol
from jtmol.database import ParameterDatabase
from jtmol.io.pose_stack_from_sequence import extended_pose_stack_from_sequences
from jtmol.pose.pose_stack_builder import PoseStackBuilder
from jtmol.pose.util import get_named_torsions, get_torsion_names
from jtmol.score.na_torsion import NaTorsionEnergyTerm
from jtmol.score.score_types import ScoreType

DATA = os.path.join(os.path.dirname(__file__), "data", "nucleic")

# From tmol 1.0.0: block type of each residue, atom count, unweighted energies.
TMOL_1_0 = {
    "dna_4bp": {
        "blocks": [
            "DC:na5prime",
            "DG",
            "DC",
            "DG:na3prime",
            "DC:na5primephos",
            "DG",
            "DC",
            "DG:na3prime",
        ],
        "n_atoms": 253,
        "energies": {
            "fa_ljatr": -90.91759866660865,
            "fa_ljrep": 32.42680544951044,
            "fa_lk": 38.514400779015446,
            "fa_elec": -24.426918849550994,
            "hbond": -20.896969916208377,
            "cart_lengths": 9.794792048894955,
            "cart_angles": 85.16873879979423,
            "cart_torsions": 1.6590604972510992,
            "cart_impropers": 0.0,
            "cart_hxltorsions": 0.0,
            "disulfide": 0.0,
            "rama": 0.0,
            "omega": 0.0,
            "dunbrack_rot": 0.0,
            "dunbrack_rotdev": 0.0,
            "dunbrack_semirot": 0.0,
            "lk_ball_iso": 54.3157911160224,
            "lk_ball": 15.261104043553896,
            "lk_bridge": 0.04339540000375612,
            "lk_bridge_uncpl": 0.9103122015717353,
            "ref": 0.0,
            "gen_torsions": 0.0,
            "na_torsion": 114.38779060302545,
            "na_torsion_well": 16.763773384572954,
            "metal_coordination": 0.0,
        },
    },
    "rna_6nt": {
        "blocks": ["RA:na5primephos", "RA", "RU", "RA", "RG", "RG:na3prime"],
        "n_atoms": 199,
        "energies": {
            "fa_ljatr": -45.00300753352298,
            "fa_ljrep": 6.48982407188824,
            "fa_lk": 11.548287350610947,
            "fa_elec": -1.1232994522220088,
            "hbond": -1.1098576126481339,
            "cart_lengths": 102.27299420619501,
            "cart_angles": 7.327283943260431,
            "cart_torsions": 0.39383785920935166,
            "cart_impropers": 0.0,
            "cart_hxltorsions": 4.03627956431753,
            "disulfide": 0.0,
            "rama": 0.0,
            "omega": 0.0,
            "dunbrack_rot": 0.0,
            "dunbrack_rotdev": 0.0,
            "dunbrack_semirot": 0.0,
            "lk_ball_iso": 9.974483563850292,
            "lk_ball": -0.059342186174028644,
            "lk_bridge": 0.04712375454465052,
            "lk_bridge_uncpl": 1.780633699609695,
            "ref": 0.0,
            "gen_torsions": 0.0,
            "na_torsion": 42.367089315077095,
            "na_torsion_well": 15.995159265697104,
            "metal_coordination": 0.0,
        },
    },
    "protein_dna_small": {
        "blocks": [
            "DC:na5primephos",
            "DT",
            "DC",
            "DA:na3prime",
            "DG:na5primephos",
            "DG",
            "DA",
            "DT",
            "DG:na3prime",
            "LEU:nterm",
            "LYS",
            "ARG",
            "ALA",
            "ARG",
            "ASN",
            "THR:cterm",
        ],
        "n_atoms": 421,
        "energies": {
            "fa_ljatr": -134.19691156326707,
            "fa_ljrep": 62.70492115536385,
            "fa_lk": 64.70146059884615,
            "fa_elec": -24.98670572025536,
            "hbond": -16.051193537957605,
            "cart_lengths": 24.462468370179153,
            "cart_angles": 96.10047360594386,
            "cart_torsions": 0.7949802902871529,
            "cart_impropers": 1.2753323721732537,
            "cart_hxltorsions": 2.3438629954583363,
            "disulfide": 0.0,
            "rama": 2.949188753840763,
            "omega": 5.870837375685291,
            "dunbrack_rot": 15.70583865517417,
            "dunbrack_rotdev": 59.36695763366185,
            "dunbrack_semirot": 4.03390306251185,
            "lk_ball_iso": 88.07327408919053,
            "lk_ball": 23.725925949324548,
            "lk_bridge": 0.28403899432554053,
            "lk_bridge_uncpl": 3.8135715048108594,
            "ref": -3.466238260269165,
            "gen_torsions": 0.0,
            "na_torsion": 41.76187103691717,
            "na_torsion_well": 5.072176908072766,
            "metal_coordination": 0.0,
        },
    },
}

TAGS = list(TMOL_1_0)

# From tmol 1.0.0: get_named_torsions, in degrees, of the first two residues
# of the RNA, in the order of get_torsion_names. The first keeps its 5'
# phosphate and so has no alpha.
TMOL_1_0_RNA_TORSIONS = [
    {
        "beta": -131.2808,
        "gamma": 50.9836,
        "delta": 146.0286,
        "epsilon": -120.4896,
        "zeta": 95.864,
        "chi1": -80.6063,
        "chi2": 179.9833,
        "nu0": -23.9869,
        "nu1": 37.3412,
        "nu4": 0.5632,
    },
    {
        "alpha": -178.936,
        "beta": 146.9455,
        "gamma": -2.7168,
        "delta": 146.4209,
        "epsilon": -109.7281,
        "zeta": -66.511,
        "chi1": -114.833,
        "chi2": 160.0089,
        "nu0": -23.1071,
        "nu1": 37.0735,
        "nu4": -0.6126,
    },
]


@pytest.fixture(scope="module")
def poses():
    # The files hold tmol's hydrogens and the references are tmol's values
    # for them, so the hydrogens are kept.
    return {
        tag: jtmol.pose_stack_from_file(os.path.join(DATA, tag + ".pdb"), no_optH=True)
        for tag in TAGS
    }


@pytest.fixture(scope="module")
def sfxn():
    return jtmol.beta2016_score_function()


@pytest.fixture(scope="module")
def stack(poses):
    # One stack for the three inputs, so that each term is traced once.
    return PoseStackBuilder.from_poses([poses[tag] for tag in TAGS])


def _blocks(pose):
    types = pose.packed_block_types.active_block_types
    return [types[i] for i in np.asarray(pose.block_type_ind)[0] if i >= 0]


@pytest.mark.parametrize("tag", TAGS)
def test_blocks_and_connections_match_tmol_1_0(poses, tag):
    pose, ref = poses[tag], TMOL_1_0[tag]
    blocks = _blocks(pose)
    assert [bt.name for bt in blocks] == ref["blocks"]
    assert sum(bt.n_atoms for bt in blocks) == ref["n_atoms"]

    # Within a chain each residue's up connection meets the next one's down
    # connection; a terminus variant has lost the connection on its free side.
    conn = np.asarray(pose.inter_residue_connections)[0]
    for i, bt in enumerate(blocks):
        tags = bt.name.split(":")[1:]
        has_down = not {"nterm", "na5prime", "na5primephos"} & set(tags)
        has_up = not {"cterm", "na3prime"} & set(tags)
        assert ("down" in bt.connection_to_cidx) == has_down
        assert ("up" in bt.connection_to_cidx) == has_up
        if has_up:
            nxt = blocks[i + 1]
            assert conn[i, bt.connection_to_cidx["up"]].tolist() == [
                i + 1,
                nxt.connection_to_cidx["down"],
            ]
            assert conn[i + 1, nxt.connection_to_cidx["down"]].tolist() == [
                i,
                bt.connection_to_cidx["up"],
            ]


def test_five_prime_end_keeps_a_phosphate_the_input_has(poses):
    blocks = _blocks(poses["dna_4bp"])
    assert blocks[0].name == "DC:na5prime" and "P" not in blocks[0].atom_to_idx
    assert blocks[4].name == "DC:na5primephos" and "OP3" in blocks[4].atom_to_idx


@pytest.mark.parametrize("ext", [".pdb", ".cif"])
def test_poses_round_trip_through_files(poses, tmp_path, ext):
    for tag, pose in poses.items():
        path = str(tmp_path / (tag + ext))
        jtmol.file_from_pose_stack(pose, path)
        back = jtmol.pose_stack_from_file(path)
        assert np.array_equal(back.block_type_ind, pose.block_type_ind), tag
        assert np.array_equal(back.inter_residue_connections, pose.inter_residue_connections), tag
        np.testing.assert_allclose(back.coords, pose.coords, atol=1e-3, err_msg=tag)


def test_terms_match_tmol_1_0(stack, sfxn):
    weights = sfxn.weights
    mine = {st.name: np.asarray(v) / weights[st] for st, v in sfxn.score_by_term(stack).items()}
    for pose, tag in enumerate(TAGS):
        ref = TMOL_1_0[tag]["energies"]
        assert set(mine) == set(ref)
        for name, value in ref.items():
            assert float(mine[name][pose]) == pytest.approx(value, abs=1e-3, rel=1e-5), (tag, name)


def test_default_score_function_weights_the_torsion_term_as_upstream(sfxn):
    assert sfxn.get_weight(ScoreType.na_torsion) == 1.0
    assert sfxn.get_weight(ScoreType.na_torsion_well) == 1.0


def test_gradients_match_tmol_1_0(stack, sfxn):
    # torch.autograd.grad of each unweighted term on the DNA, from tmol 1.0.0.
    ref = np.load(os.path.join(DATA, "dna_4bp_tmol_1_0_grad.npz"))
    dna = TAGS.index("dna_4bp")
    n_atoms = TMOL_1_0["dna_4bp"]["n_atoms"]
    coords = jnp.asarray(stack.coords, dtype=jnp.float64)
    checked = set()
    for term in sfxn.terms:
        channels = [st for st in term.score_types_provided() if st.name in ref.files]
        if not channels:
            continue
        state = term.setup_for_pose_stack(stack)

        def dna_energies(c, term=term, state=state, channels=channels):
            out = term(stack, state, coords_override=c)
            return jnp.stack([out[st][dna] for st in channels])

        grads = np.asarray(jax.jacrev(dna_energies)(coords))
        for st, grad in zip(channels, grads):
            np.testing.assert_allclose(
                grad[dna, :n_atoms], ref[st.name], atol=1e-3, rtol=1e-4, err_msg=st.name
            )
            # the DNA's energy does not depend on the other poses
            assert not np.delete(grad, dna, axis=0).any(), st.name
            checked.add(st.name)
    assert checked == set(ref.files)
    assert {"na_torsion", "na_torsion_well", "hbond", "lk_ball", "fa_elec"} <= checked


def test_torsion_term_is_zero_without_nucleotides():
    pose = jtmol.pose_stack_from_file(
        os.path.join(os.path.dirname(__file__), "data", "1lu6_tmol.pdb")
    )
    term = NaTorsionEnergyTerm(ParameterDatabase.get_default())
    out = term(pose, term.setup_for_pose_stack(pose))
    assert set(out) == {ScoreType.na_torsion, ScoreType.na_torsion_well}
    assert all(np.asarray(v).tolist() == [0.0] for v in out.values())


def test_backbone_torsions_are_named_and_measured_as_upstream(poses):
    pose = poses["rna_6nt"]
    for block, ref in enumerate(TMOL_1_0_RNA_TORSIONS):
        assert get_torsion_names(pose, 0, block) == list(ref)
        measured = get_named_torsions(pose, 0, block)
        for name, value in ref.items():
            assert (measured[name] - value + 180.0) % 360.0 - 180.0 == pytest.approx(
                0.0, abs=1e-3
            ), name
    # alpha to zeta are mainchain torsions; chi and the sugar torsions are not.
    assert [bool(x) for x in pose.block_type(0, 1).is_torsion_mc] == [True] * 6 + [False] * 5


# From tmol 1.0.0's extended_pose_stack_from_sequences: the block types, and
# the coordinates of two atoms of the last residue.
TMOL_1_0_SEQUENCES = {
    "acgt": (
        ["DA:na5prime", "DC", "DG", "DT:na3prime"],
        {"O3'": [1.5862, 20.0894, 0.7664], "N3": [-1.4307, 14.407, 2.2621]},
    ),
    "a[RA]c[RC]g[RG]u[RU]": (
        ["RA:na5prime", "RC", "RG", "RU:na3prime"],
        {"O3'": [-6.9981, 12.2765, 12.2337], "N3": [-8.3029, 8.8078, 6.8299]},
    ),
    "ACD:acgt": (
        ["ALA:nterm", "CYS", "ASP:cterm", "DA:na5prime", "DC", "DG", "DT:na3prime"],
        {"O3'": [19.8322, 20.0894, 0.7664], "N3": [16.8153, 14.407, 2.2621]},
    ),
}


@pytest.mark.parametrize("seq", list(TMOL_1_0_SEQUENCES))
def test_sequences_build_as_in_tmol_1_0(seq):
    names, atoms = TMOL_1_0_SEQUENCES[seq]
    pose = extended_pose_stack_from_sequences(seq)
    blocks = _blocks(pose)
    assert [bt.name for bt in blocks] == names
    offset = int(np.asarray(pose.block_coord_offset)[0, len(blocks) - 1])
    coords = np.asarray(pose.coords)[0]
    for atom, xyz in atoms.items():
        np.testing.assert_allclose(
            coords[offset + blocks[-1].atom_to_idx[atom]], xyz, atol=1e-3, err_msg=atom
        )


def test_pucker_weights_with_x64_on_after_a_trace_with_x64_off():
    from jtmol.score.na_torsion.na_torsion_energy_term import pucker_weights

    ring = jnp.asarray(np.random.default_rng(0).normal(size=(2, 5, 3)), jnp.float32)
    program = jax.jit(lambda r: pucker_weights(r, 1.0))  # kept for its trace
    jax.config.update("jax_enable_x64", False)
    try:
        traced = program(ring)
    finally:
        jax.config.update("jax_enable_x64", True)
    np.testing.assert_allclose(pucker_weights(ring, 1.0), traced, rtol=1e-5)
