"""Metal sites, D residues and nucleic acids on the other scoring paths.

data/tmol1/zn_sites.tmol1.pdb is a GLY dipeptide with four zinc ions,
written by tmol 1.0.0 with every hydrogen. Two ions share the first carbonyl
oxygen, 60 degrees apart, so the metal energy has all three parts: the site
fans, the filled sites and the wall between bridged metals. The other two sit
on the two oxygens of the C-terminal carboxylate, four bonds from each other,
where LJ/LK and electrostatics count a pair of ions at full weight.
data/tmol1/zn_sites_block_pairs.json holds every nonzero entry of the
unweighted block-pair tensor tmol 1.0.0 computes for it with beta2016.sfxn in
float64. The PDB keeps three decimals of the coordinates tmol scored.
"""

from __future__ import annotations

import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jtmol
from jtmol.pose.pose_stack_builder import PoseStackBuilder
from jtmol.score.score_function import ScoreFunctionState
from jtmol.score.score_types import ScoreType

DATA = os.path.join(os.path.dirname(__file__), "data")
ZN_SITES = os.path.join(DATA, "tmol1", "zn_sites.tmol1.pdb")
PEPTIDE = os.path.join(DATA, "1lu6_tmol.pdb")
CHEM_MIX = os.path.join(DATA, "tmol1", "chem_mix.tmol1.pdb")
P_CLUSTER = os.path.join(DATA, "tmol1", "pcluster.tmol1.pdb")
DNA = os.path.join(DATA, "nucleic", "dna_4bp.pdb")


def _tmol_block_pairs(name):
    with open(os.path.join(DATA, "tmol1", name)) as f:
        ref = json.load(f)
    dense = np.zeros((len(ref["score_types"]), ref["n_blocks"], ref["n_blocks"]))
    for k, st in enumerate(ref["score_types"]):
        for i, j, value in ref["entries"][st]:
            dense[k, i, j] = value
    return ref, dense


@pytest.fixture(scope="module")
def sfxn():
    return jtmol.beta2016_score_function()


@pytest.fixture(scope="module")
def zn_sites():
    return jtmol.pose_stack_from_pdb(ZN_SITES)


def test_block_pairs_of_a_metal_site_match_tmol_1_0(zn_sites, sfxn):
    ref, theirs = _tmol_block_pairs("zn_sites_block_pairs.json")
    types = zn_sites.packed_block_types.active_block_types
    assert [types[i].name for i in np.asarray(zn_sites.block_type_ind)[0]] == ref["block_types"]

    module = sfxn.render_block_pair_scoring_module(zn_sites)
    coords = jnp.asarray(zn_sites.coords, dtype=jnp.float64)
    mine = np.asarray(module(coords, sum_terms=False, apply_weights=False))[:, 0]
    # jtmol's two generic bonded channels have no counterpart in tmol
    rows = [module.score_types.index(ScoreType[name]) for name in ref["score_types"]]
    mine = mine[rows]
    np.testing.assert_allclose(mine, theirs, atol=1e-3)

    # A fan inside each ion, a site between each ion and its donor's residue,
    # the bridge between the two ions on one oxygen.
    metal = mine[ref["score_types"].index("metal_coordination")]
    assert set(zip(*np.nonzero(np.abs(metal) > 1e-6))) == {
        (0, 2), (0, 3), (1, 4), (1, 5), (2, 3)
    }  # fmt: skip
    assert metal[2, 3] == pytest.approx(0.4764807071679343, abs=1e-3)
    # the two ions four bonds apart repel at full weight
    elec = mine[ref["score_types"].index("fa_elec")]
    assert elec[4, 5] == pytest.approx(13.422423441112318, abs=1e-3)


def test_a_protein_stacks_with_a_metal_site(zn_sites, sfxn):
    peptide = jtmol.pose_stack_from_pdb(PEPTIDE)
    assert peptide.packed_block_types is not zn_sites.packed_block_types
    stack = PoseStackBuilder.from_poses([peptide, zn_sites])
    # the wider palette already holds every type, so it is the stack's
    assert stack.packed_block_types is zn_sites.packed_block_types
    names = [bt.name for bt in stack.packed_block_types.active_block_types]
    for pose, single in enumerate((peptide, zn_sites)):
        own = single.packed_block_types.active_block_types
        bti = np.asarray(single.block_type_ind)[0]
        stacked = np.asarray(stack.block_type_ind)[pose, : len(bti)]
        assert [names[i] for i in stacked] == [own[i].name for i in bti]

    weights = sfxn.weights
    mine = {st.name: np.asarray(v) / weights[st] for st, v in sfxn.score_by_term(stack).items()}
    # tmol 1.0.0's energy of each term is the sum of its block pairs
    for pose, name in enumerate(("1lu6_block_pairs.json", "zn_sites_block_pairs.json")):
        ref, theirs = _tmol_block_pairs(name)
        for st, value in zip(ref["score_types"], theirs.sum(axis=(1, 2))):
            assert float(mine[st][pose]) == pytest.approx(value, abs=2e-3), (name, st)


def test_palettes_that_each_lack_a_type_are_joined():
    from jtmol.pose.packed_block_types import PackedBlockTypes, union_palette

    default = PackedBlockTypes.default()
    zinc = default.with_residue_classes(["ZN"])
    calcium = default.with_residue_classes(["CA"])
    union, new_type = union_palette([zinc, calcium, default])
    names = [bt.name for bt in union.active_block_types]
    assert len(names) == len(set(names))
    for palette, index in zip((zinc, calcium, default), new_type):
        assert [names[i] for i in index] == [bt.name for bt in palette.active_block_types]
    # one object per set of palettes
    assert union_palette([calcium, zinc, default])[0] is union


def _chains(path, keep):
    with open(path) as f:
        return "".join(
            line for line in f if line[:6] not in ("ATOM  ", "HETATM") or line[21] in keep
        )


@pytest.mark.parametrize(
    "structure",
    [
        pytest.param(lambda: P_CLUSTER, id="metal_cluster"),
        pytest.param(lambda: ZN_SITES, id="ions_four_bonds_apart"),
        # the zinc peptide and the D residues with their disulfides
        pytest.param(lambda: _chains(CHEM_MIX, "AB"), id="zinc_and_d_residues"),
        pytest.param(lambda: DNA, id="dna"),
    ],
)
def test_fast_scorer_matches_the_dense_score_function(structure, sfxn):
    pose = jtmol.pose_stack_from_pdb(structure())
    coords = jnp.asarray(pose.coords, dtype=jnp.float64)
    scorer = jtmol.fast_scorer(pose, coords, sfxn)
    value, grad = scorer.value_and_grad(coords)
    dense = float(sfxn(pose, coords_override=coords)[0])
    assert float(value) == pytest.approx(dense, rel=1e-6, abs=1e-6)
    assert grad.shape == coords.shape and bool(jnp.isfinite(grad).all())


def test_metal_rows_are_padded_for_shared_compilation(zn_sites):
    from jtmol.nonbonded import full_score
    from jtmol.score.metal import MetalCoordinationEnergyTerm

    term = MetalCoordinationEnergyTerm(jtmol.ParameterDatabase.get_default())
    state = term.setup_for_pose_stack(zn_sites)
    exact = float(term(zn_sites, state)[ScoreType.metal_coordination][0])
    assert exact == pytest.approx(1.3472801819801383, abs=1e-3)  # tmol 1.0.0

    padded = full_score._pad_rest_state(
        ScoreFunctionState(term_states=[state]),
        full_score._cap(64, 8),
    ).term_states[0]
    assert state["site_atoms"].shape == (4, 3) and padded["site_atoms"].shape == (8, 3)
    assert state["bridge_atoms"].shape == (1, 2) and padded["bridge_atoms"].shape == (4, 2)
    coords = jnp.asarray(zn_sites.coords, dtype=jnp.float64)

    def energy(c):
        return term(zn_sites, padded, coords_override=c)[ScoreType.metal_coordination][0]

    value, grad = jax.value_and_grad(energy)(coords)
    assert float(value) == pytest.approx(exact, abs=1e-6)
    assert bool(jnp.isfinite(grad).all())


def test_rotamer_energies_of_metal_sites_sum_to_the_pose_score(zn_sites):
    from jtmol.pack import (
        IncludeCurrentSampler,
        PackerPalette,
        PackerTask,
        SetPackerTask,
        build_rotamers,
        rotamer_energies,
    )

    metal_only = jtmol.ScoreFunction(jtmol.ParameterDatabase.get_default())
    metal_only.set_weight(ScoreType.metal_coordination, 1.0)
    task = PackerTask(zn_sites, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(IncludeCurrentSampler())
    rs = build_rotamers(zn_sites, SetPackerTask.from_packer_task(task))
    energies = rotamer_energies(metal_only, zn_sites, rs)

    # The input conformation is each block's last rotamer. The fans are in
    # the ions' own energies, the sites between an ion and its donor's block,
    # and the wall between the bridged ions is charged to the lower of them.
    current = (rs.rot_offset_for_block + rs.n_rots_for_block - 1)[0]
    st = ScoreType.metal_coordination
    one_body = energies.one_body[st][current]
    two_body = np.asarray(energies.two_body[st][current][:, current].todense())
    assert one_body[2] == pytest.approx(0.4764807071679343, abs=1e-3)  # tmol 1.0.0
    assert two_body[0, 2] == pytest.approx(0.697223450291296, abs=1e-3)  # tmol 1.0.0
    assert one_body.sum() + two_body.sum() == pytest.approx(
        1.3472801819801383,
        abs=1e-3,  # tmol 1.0.0
    )


# Rotamers per block that tmol 1.0.0 builds for a repack of chem_mix.tmol1.pdb
# with Dunbrack, fixed-conformer and include-current samplers. The D residues
# are in blocks 7 to 34 and read the L libraries at their mirrored backbone.
TMOL_1_0_REPACK_ROTAMERS = [
    27, 31, 71, 78, 27, 73, 1, 4, 2, 25, 3, 4, 55, 55, 33, 2, 12, 3, 2, 2, 46, 3,
    39, 2, 14, 37, 35, 50, 3, 13, 3, 55, 55, 49, 4, 5, 2, 2, 2, 8, 2, 69, 2, 6,
    18, 71, 7, 13, 4, 41, 37, 6, 15, 14, 18, 7, 68, 44, 27, 55, 55, 7, 27, 6, 37,
    3, 6,
]  # fmt: skip


def test_repack_rotamers_of_d_residues_and_a_metal_site_match_tmol_1_0():
    from jtmol.pack import (
        FixedAAChiSampler,
        IncludeCurrentSampler,
        PackerPalette,
        PackerTask,
        SetPackerTask,
        build_rotamers,
        create_dunbrack_sampler_from_database,
    )

    pose = jtmol.pose_stack_from_pdb(CHEM_MIX)
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(
        create_dunbrack_sampler_from_database(jtmol.ParameterDatabase.get_default())
    )
    task.add_conformer_sampler(FixedAAChiSampler())
    task.add_conformer_sampler(IncludeCurrentSampler())
    rs = build_rotamers(pose, SetPackerTask.from_packer_task(task))
    assert rs.n_rots_for_block.tolist() == [TMOL_1_0_REPACK_ROTAMERS]
