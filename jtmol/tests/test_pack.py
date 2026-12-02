"""Packer tests: task, rotamers, rotamer energies, annealer, packing, mutation.

The reference numbers were produced by tmol 1.0.0 on the same inputs with the
scripts in ``scripts/pack_parity``. The structure is residues 1 to 6 of 1UBQ
(MQIFVK), completed and written by tmol 1.0.0, so both libraries read the
same atoms.
"""

from __future__ import annotations

import itertools
import os
import threading
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import sparse

import jtmol
from jtmol.pack import (
    FixedAAChiSampler,
    IncludeCurrentSampler,
    PackerPalette,
    PackerTask,
    SetPackerTask,
    build_energy_tables,
    build_rotamers,
    create_dunbrack_sampler_from_database,
    mutate_residue,
    mutate_to_sequence,
    pack_rotamers,
    rotamer_energies,
    run_simulated_annealing,
)
from jtmol.pack.annealer import energy_of_assignment
from jtmol.score.score_types import ScoreType

_PEPTIDE = os.path.join(os.path.dirname(__file__), "data", "pack_peptide.pdb")


@pytest.fixture(scope="module")
def pose():
    return jtmol.pose_stack_from_pdb(_PEPTIDE)


@pytest.fixture(scope="module")
def sfxn():
    return jtmol.beta2016_score_function()


@pytest.fixture(scope="module")
def light_sfxn(sfxn):
    """Lennard-Jones, solvation, Dunbrack and reference energies only.

    Packing and mutation are checked with it because each energy term costs a
    compilation.
    """
    light = jtmol.ScoreFunction(sfxn.param_db)
    for st in (
        ScoreType.fa_ljatr,
        ScoreType.fa_ljrep,
        ScoreType.fa_lk,
        ScoreType.dunbrack_rot,
        ScoreType.dunbrack_rotdev,
        ScoreType.dunbrack_semirot,
        ScoreType.ref,
    ):
        light.set_weight(st, sfxn.get_weight(st))
    return light


def _task(pose, sfxn, design_block=None):
    """Repack every block, or design at one block and repack the rest."""
    task = PackerTask(pose, PackerPalette())
    repack = np.ones((pose.n_poses, pose.max_n_blocks), dtype=bool)
    if design_block is not None:
        repack[0, design_block] = False
    task.restrict_to_repacking(repack)
    task.add_conformer_sampler(create_dunbrack_sampler_from_database(sfxn.param_db))
    task.add_conformer_sampler(FixedAAChiSampler())
    task.add_conformer_sampler(IncludeCurrentSampler())
    return task


@pytest.fixture(scope="module")
def repack_rotamers(pose, sfxn):
    return build_rotamers(pose, SetPackerTask.from_packer_task(_task(pose, sfxn)))


def _names(pose):
    bts = pose.packed_block_types.active_block_types
    return [bts[t].name3 for t in np.asarray(pose.block_type_ind)[0] if t >= 0]


def _block_coords(pose, block):
    offset = np.asarray(pose.block_coord_offset)[0, block]
    n_atoms = pose.packed_block_types.active_block_types[
        int(np.asarray(pose.block_type_ind)[0, block])
    ].n_atoms
    return np.asarray(pose.coords)[0, offset : offset + n_atoms]


def _changed_blocks(before, after):
    return [
        b
        for b, (x, y) in enumerate(zip(_names(before), _names(after)))
        if x != y or not np.array_equal(_block_coords(before, b), _block_coords(after, b))
    ]


# --------------------------------------------------------------------------- #
# Task.                                                                        #
# --------------------------------------------------------------------------- #


def test_restrictions_rebind_the_allowed_array(pose):
    task = PackerTask(pose, PackerPalette())
    before = task.per_block_is_block_type_allowed
    task.restrict_to_repacking()
    # The array taken earlier still holds the unrestricted mask.
    assert before.all()
    assert task.per_block_is_block_type_allowed is not before
    assert not task.per_block_is_block_type_allowed.all()
    held = task.per_block_is_block_type_allowed
    task.disable_packing_by_block_mask(np.ones((1, pose.max_n_blocks), dtype=bool))
    assert task.per_block_is_block_type_allowed is not held
    assert not task.per_block_is_block_type_allowed.any()


def _n_allowed(task):
    """Allowed block types per block, counted over the considered ones.

    Slots past a block's considered types are padding, and the padded width
    depends on which residue types the database holds.
    """
    considered = task.per_block_considered_block_types != -1
    return (task.per_block_is_block_type_allowed & considered).sum(-1).tolist()


def test_task_matches_tmol(pose, sfxn):
    task = _task(pose, sfxn)
    # tmol 1.0.0: 21 considered block types per block, one allowed when
    # repacking and all 21 at a designed block.
    assert task.per_block_n_considered_block_types.tolist() == [[21] * 6]
    assert _n_allowed(task) == [[1] * 6]
    assert _n_allowed(_task(pose, sfxn, design_block=2)) == [[1, 1, 21, 1, 1, 1]]


# --------------------------------------------------------------------------- #
# Rotamers.                                                                    #
# --------------------------------------------------------------------------- #


def test_rotamer_counts_match_tmol(pose, sfxn, repack_rotamers):
    # tmol 1.0.0 builds these numbers of rotamers per block.
    assert repack_rotamers.n_rots_for_block.tolist() == [[18, 71, 7, 13, 4, 34]]
    design = build_rotamers(pose, SetPackerTask.from_packer_task(_task(pose, sfxn, design_block=2)))
    assert design.n_rots_for_block.tolist() == [[18, 71, 586, 13, 4, 34]]
    names = [bt.name for bt in pose.packed_block_types.active_block_types]
    at_block = design.block_type_ind_for_rot[design.block_ind_for_rot == 2]
    counts = {names[t]: int((at_block == t).sum()) for t in np.unique(at_block)}
    # tmol 1.0.0, rotamers per block type at the designed block.
    assert counts == {
        "ALA": 1, "ARG": 51, "ASN": 28, "ASP": 16, "CYS": 9, "GLN": 71, "GLU": 44,
        "GLY": 1, "HIS": 25, "HIS_D": 25, "ILE": 7, "LEU": 8, "LYS": 49, "MET": 19,
        "PHE": 14, "PRO": 1, "SER": 54, "THR": 54, "TRP": 22, "TYR": 84, "VAL": 3,
    }  # fmt: skip


def test_expanded_chi_and_stacked_poses_match_tmol(pose, sfxn, repack_rotamers):
    from jtmol.pose import repeat_pose_stack

    # tmol 1.0.0 with or_expand_chi(0) and or_expand_chi(1).
    task = _task(pose, sfxn)
    task.or_expand_chi(0)
    task.or_expand_chi(1)
    expanded = build_rotamers(pose, SetPackerTask.from_packer_task(task))
    assert expanded.n_rots_for_block.tolist() == [[154, 631, 55, 109, 10, 298]]

    # Each pose of a stack gets the rotamers it gets alone.
    two = repeat_pose_stack(pose, 2)
    stacked = build_rotamers(two, SetPackerTask.from_packer_task(_task(two, sfxn)))
    assert stacked.n_rots_for_block.tolist() == [[18, 71, 7, 13, 4, 34]] * 2
    n = repack_rotamers.coords.shape[0]
    assert stacked.pose_for_rot.tolist() == [0] * 147 + [1] * 147
    assert np.array_equal(stacked.coords[:n], repack_rotamers.coords)
    assert np.array_equal(stacked.coords[n:], repack_rotamers.coords)


# --------------------------------------------------------------------------- #
# Annealer.                                                                    #
# --------------------------------------------------------------------------- #


def _small_table():
    """Seven blocks, one with a single rotamer, random energies."""
    rng = np.random.default_rng(0)
    n_rots = np.array([3, 4, 1, 5, 3, 4, 2])
    block_for_rot = np.repeat(np.arange(len(n_rots)), n_rots)
    n = len(block_for_rot)
    e1 = rng.normal(size=n).astype(np.float32).astype(np.float64)
    e2 = np.triu(rng.normal(size=(n, n)) * (rng.random((n, n)) < 0.5), 1)
    e2 = e2.astype(np.float32).astype(np.float64)
    e2[block_for_rot[:, None] == block_for_rot[None, :]] = 0
    e2[np.ix_(block_for_rot == 0, block_for_rot == 5)] = 0
    return n_rots, block_for_rot, e1, e2


def test_annealer_finds_the_optimum_of_a_small_table():
    n_rots, block_for_rot, e1, e2 = _small_table()
    offsets = np.cumsum(n_rots) - n_rots
    best_energy, best = np.inf, None
    for combo in itertools.product(*[range(k) for k in n_rots]):
        rots = offsets + np.array(combo)
        energy = e1[rots].sum() + sum(e2[i, j] for i, j in itertools.combinations(rots, 2))
        if energy < best_energy:
            best_energy, best = energy, combo
    tables, fixed = build_energy_tables(block_for_rot, e1, sparse.csr_matrix(e2))
    assert fixed.tolist() == [-1, -1, 7, -1, -1, -1, -1]
    scores, assignments = run_simulated_annealing(tables, seed=1)
    molten = [c for c, k in zip(best, n_rots) if k > 1]
    assert assignments[0].tolist() == molten
    assert scores[0] + tables.background_energy == pytest.approx(best_energy, abs=1e-4)
    # tmol 1.0.0's annealer on this table: the same assignment and energy.
    assert molten == [2, 0, 1, 2, 1, 0]
    assert best_energy == pytest.approx(-6.78268, abs=1e-4)
    # 128 trajectories leave 80 ranked assignments, lowest first.
    assert scores.shape == (80,) and np.all(np.diff(scores) >= 0)
    again, _ = run_simulated_annealing(tables, seed=1)
    assert np.array_equal(again, scores)


@pytest.mark.parametrize("partitionable", [True, False])
def test_a_seed_gives_one_result_whatever_the_tables_are_padded_to(
    monkeypatch, request, partitionable
):
    from jtmol.pack import annealer, padding

    def anneal(n_res):
        rng = np.random.default_rng(n_res)
        block = np.repeat(np.arange(n_res), 8)
        near = np.triu(rng.random((n_res, n_res)) < 0.4, 1)[np.ix_(block, block)]
        pair = sparse.csr_matrix(3 * rng.normal(size=near.shape) * near)
        tables, _ = build_energy_tables(block, 3 * rng.normal(size=len(block)), pair)
        found = run_simulated_annealing(tables, seed=7, n_trajectories=4)
        return annealer._padded_rotamers(tables.n_rots), *found

    before = jax.config.jax_threefry_partitionable
    request.addfinalizer(lambda: jax.config.update("jax_threefry_partitionable", before))
    jax.config.update("jax_threefry_partitionable", partitionable)
    monkeypatch.setattr(padding, "_SIZES", type(padding._SIZES)(list))
    size, scores, assignments = anneal(48)
    anneal(61)
    other_size, other_scores, other_assignments = anneal(48)
    assert size != other_size
    np.testing.assert_allclose(other_scores, scores, rtol=1e-5)
    np.testing.assert_array_equal(other_assignments, assignments)


def test_moves_are_offered_one_by_one_and_uphill_moves_pass_by_metropolis():
    """The loop over single moves and the one over windows of moves agree with
    a plain loop, whatever the float width, and accept uphill moves."""
    from jtmol.pack import annealer

    rng = np.random.default_rng(1)
    n_rots = rng.integers(2, 6, 30)
    block_for_rot = np.repeat(np.arange(30), n_rots)
    n = len(block_for_rot)
    near = np.triu(rng.random((30, 30)) < 0.2, 1)
    e2 = rng.normal(size=(n, n)) * near[np.ix_(block_for_rot, block_for_rot)]
    tables, _ = build_energy_tables(block_for_rot, rng.normal(size=n), sparse.csr_matrix(e2))
    t, size = annealer._device_tables(tables)
    t = jax.tree_util.tree_map(jnp.asarray, t)
    starts = np.zeros((8, size["res"]), dtype=np.int32)
    starts[:, :30] = rng.integers(0, n_rots, (8, 30))
    rot = jnp.asarray(rng.integers(0, n, (8, 300)), jnp.int32)
    threshold = jnp.asarray(-np.log(rng.random((8, 300))), jnp.float32)
    found = annealer._sweep(t, jnp.asarray(starts), rot, threshold, 290, 1)
    for waves in (1, 2, 5):
        windows = annealer._sweep_window(
            annealer._by_pair(t), jnp.asarray(starts), rot, threshold, 290, waves
        )
        assert all(np.array_equal(a, b) for a, b in zip(found[:2], windows[:2]))
        np.testing.assert_allclose(found[2], windows[2], atol=1e-5)
    offsets = np.cumsum(n_rots) - n_rots
    for lane in range(8):
        cur = starts[lane, :30].copy()
        energy, uphill = energy_of_assignment(tables, cur), 0
        for i in range(290):
            move = cur.copy()
            move[block_for_rot[rot[lane, i]]] = rot[lane, i] - offsets[block_for_rot[rot[lane, i]]]
            new = energy_of_assignment(tables, move)
            accept = (move != cur).any() and new - energy < threshold[lane, i]
            assert accept == found[1][lane, i]
            if accept:
                uphill += new > energy
                cur, energy = move, new
        assert np.array_equal(cur, found[0][lane, :30])
        assert uphill > 10

    # An annealed walk ends lower than a greedy one,
    # which a walk that accepts no uphill move is.
    keys = jax.random.split(jax.random.PRNGKey(0), 16)
    walks = [
        annealer._totals(
            t, annealer._anneal(t, keys, jnp.zeros((16, size["res"]), jnp.int32), *hl, 4.0, 1)
        )
        for hl in ((3.0, 0.1), (1e-6, 1e-6))
    ]
    assert walks[0].mean() < walks[1].mean() - 0.1


def test_bump_check_matches_tmol():
    _, block_for_rot, e1, e2 = _small_table()
    # Three rotamers made very bad; the last leaves its block with one rotamer.
    e1 = 4.0 * e1
    e1[[1, 9, 20]] += 60.0
    tables, fixed = build_energy_tables(
        block_for_rot, e1, sparse.csr_matrix(4.0 * e2), bump_check=True
    )
    # tmol 1.0.0 on the same table keeps these rotamers and background blocks.
    assert tables.rot_to_orig_rot.tolist() == [
        0, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    ]  # fmt: skip
    assert fixed.tolist() == [-1, -1, 7, -1, -1, -1, 21]


# --------------------------------------------------------------------------- #
# Rotamer energies.                                                            #
# --------------------------------------------------------------------------- #

# tmol 1.0.0, repacking the peptide: sums of the unweighted one-body energies
# over the 147 rotamers and of the two-body energies over all rotamer pairs.
# Only score types whose whole-pose energies agree between the two libraries
# are listed.
_TMOL_ENERGY_SUMS = {
    "fa_ljatr": (-85.77665, -4702.06708),
    "fa_ljrep": (293.04589, 97318.95193),
    "hbond": (-0.96494, 0.0),
    "omega": (0.0, 202.85362),
    "dunbrack_rot": (214.75614, 0.0),
    "dunbrack_rotdev": (6.16812, 0.0),
    "dunbrack_semirot": (507.29472, 0.0),
    "lk_bridge": (0.02405, 4.39661),
    "lk_bridge_uncpl": (0.24886, 31.61365),
    "ref": (-76.48210, 0.0),
}


@pytest.fixture(scope="module")
def repack_energies(pose, sfxn, repack_rotamers):
    return rotamer_energies(sfxn, pose, repack_rotamers)


def test_rotamer_energies_match_tmol(repack_energies, repack_rotamers):
    """Sums per score type against tmol 1.0.0.

    The two libraries' rotamer coordinates differ by up to 1e-3 A, which the
    steep repulsive energies turn into a few parts in 1e4, hence the relative
    tolerance. ``scripts/pack_parity/compare_energies.py`` compares entry by
    entry on identical coordinates.
    """
    n = repack_rotamers.n_rotamers_total
    by_name_1b = {st.name: e for st, e in repack_energies.one_body.items()}
    by_name_2b = {st.name: e for st, e in repack_energies.two_body.items()}
    for name, (one, two) in _TMOL_ENERGY_SUMS.items():
        mine_one = by_name_1b.get(name, np.zeros(n)).sum()
        mine_two = by_name_2b[name].sum() if name in by_name_2b else 0.0
        assert mine_one == pytest.approx(one, rel=1e-3, abs=1e-3), name
        assert mine_two == pytest.approx(two, rel=1e-3, abs=1e-3), name


def test_rotamer_energies_sum_to_the_whole_pose_score(pose, sfxn, repack_rotamers, repack_energies):
    """The tables, read at the input conformation, give the pose's own score."""
    rs = repack_rotamers
    # The input conformation is each block's last rotamer.
    current = (rs.rot_offset_for_block + rs.n_rots_for_block - 1)[0]
    for block, rot in enumerate(current):
        start = rs.coord_offset_for_rot[rot]
        mine = rs.coords[start : start + len(_block_coords(pose, block))]
        assert np.array_equal(mine, _block_coords(pose, block))
    weights = sfxn.weights
    for st, whole in sfxn.score_by_term(pose).items():
        table = repack_energies.one_body.get(st, np.zeros(rs.n_rotamers_total))[current].sum()
        if st in repack_energies.two_body:
            table += repack_energies.two_body[st][current][:, current].sum()
        assert weights[st] * table == pytest.approx(float(np.asarray(whole).sum()), abs=1e-3), st


def test_a_rotamer_set_of_similar_size_runs_the_compiled_code_of_the_first(
    pose, sfxn, repack_rotamers, repack_energies
):
    """No table function and no annealing phase is traced for the second set."""
    from jtmol.pack import annealer, rotamer_scoring

    def anneal(rs, energies):
        e1, e2 = energies.weighted(sfxn.weights)
        tables, _ = build_energy_tables(rs.block_ind_for_rot, e1, e2)
        run_simulated_annealing(tables, seed=0, n_trajectories=4)
        return tables

    anneal(repack_rotamers, repack_energies)
    assert {name for name, _ in rotamer_scoring.n_traces} == {
        "poses", "residues", "waters", "job", "own",
    }  # fmt: skip
    assert set(annealer.n_traces) == {"hitemp", "lotemp", "quench"}
    before = dict(rotamer_scoring.n_traces), dict(annealer.n_traces)

    # Two neighbouring blocks frozen: fewer rotamers and other block pairs.
    task = _task(pose, sfxn)
    frozen = np.zeros((pose.n_poses, pose.max_n_blocks), dtype=bool)
    frozen[0, [3, 4]] = True
    task.disable_packing_by_block_mask(frozen)
    rs = build_rotamers(pose, SetPackerTask.from_packer_task(task))
    assert rs.n_rots_for_block[0].tolist()[3:5] == [1, 1]
    n_first = repack_rotamers.n_rotamers_total
    assert n_first / 2 < rs.n_rotamers_total < n_first
    energies = rotamer_energies(sfxn, pose, rs)
    tables = anneal(rs, energies)
    assert (dict(rotamer_scoring.n_traces), dict(annealer.n_traces)) == before

    # Without the pairs of two one-rotamer blocks the packer sees the same
    # tables; only the energy among the background blocks is gone.
    lean = rotamer_energies(sfxn, pose, rs, skip_fixed_pairs=True)
    lean_tables = anneal(rs, lean)
    assert (dict(rotamer_scoring.n_traces), dict(annealer.n_traces)) == before
    np.testing.assert_allclose(lean_tables.energy1b, tables.energy1b, atol=1e-5)
    np.testing.assert_allclose(lean_tables.energy2b, tables.energy2b, atol=1e-5)
    assert np.array_equal(lean_tables.neighbors, tables.neighbors)
    block = rs.block_ind_for_rot
    both_fixed = np.isin(block, [3, 4])[:, None] & np.isin(block, [3, 4])[None, :]
    for st, table in energies.two_body.items():
        dropped = table.toarray() - lean.two_body[st].toarray()
        assert np.abs(dropped[~both_fixed]).max() < 1e-5, st
    full = sum(abs(t.toarray()[both_fixed]).sum() for t in energies.two_body.values())
    left = sum(abs(t.toarray()[both_fixed]).sum() for t in lean.two_body.values())
    assert full > 1.0 and left == 0.0

    # Any number of trajectories runs the phases compiled for the first.
    scores, _ = run_simulated_annealing(tables, seed=0, n_trajectories=40)
    assert scores.shape == (25,)
    assert (dict(rotamer_scoring.n_traces), dict(annealer.n_traces)) == before


def test_weighted_rotamer_energies_are_the_weighted_sums_of_the_tables(
    pose, sfxn, repack_rotamers, repack_energies
):
    from jtmol.pack import rotamer_scoring

    before = dict(rotamer_scoring.n_traces)
    one, two = repack_energies.weighted(sfxn.weights)
    mine_one, mine_two = rotamer_scoring.weighted_rotamer_energies(sfxn, pose, repack_rotamers)
    assert dict(rotamer_scoring.n_traces) == before
    np.testing.assert_allclose(mine_one, one, atol=1e-4)
    # Clashing atoms have energies of hundreds, summed in single precision.
    assert (abs(mine_two - two) - 1e-6 * abs(two)).max() < 1e-4
    assert mine_two.count_nonzero() == two.count_nonzero() > 1000


def test_options_set_after_a_first_use_change_the_energies(pose, sfxn, repack_rotamers):
    from jtmol.pack.rotamer_scoring import weighted_rotamer_energies

    def score_function(**options):
        out = jtmol.ScoreFunction(sfxn.param_db)
        for st in (ScoreType.fa_ljatr, ScoreType.fa_ljrep, ScoreType.ref):
            out.set_weight(st, 1.0)
        out.set_options(options)
        return out

    weights = {name: 1.0 for name in sfxn.param_db.scoring.ref.weights}
    used = score_function()
    usual = weighted_rotamer_energies(used, pose, repack_rotamers)
    for options in ({"soft_rep": True}, {"ref_weights": weights}, {}):
        used.set_options(options)
        one, two = weighted_rotamer_energies(used, pose, repack_rotamers)
        fresh = weighted_rotamer_energies(score_function(**options), pose, repack_rotamers)
        np.testing.assert_allclose(one, fresh[0], atol=1e-5)
        assert abs(two - fresh[1]).max() < 1e-5
        assert bool(options) == (np.abs(one - usual[0]).max() > 0.1)


def test_the_packer_does_not_depend_on_the_callers_x64(pose, light_sfxn, repack_rotamers):
    from jtmol.pack.rotamer_scoring import weighted_rotamer_energies

    def found():
        one, two = weighted_rotamer_energies(light_sfxn, pose, repack_rotamers)
        packed = jtmol.pack_rotamers(pose, light_sfxn, _task(pose, light_sfxn), seed=2**32 + 7)
        return one, two, np.asarray(packed.coords)

    one, two, coords = found()
    with jax.enable_x64(False):
        again = found()
    np.testing.assert_allclose(again[0], one, atol=1e-4)
    assert (abs(again[1] - two) - 1e-6 * abs(two)).max() < 1e-4
    np.testing.assert_allclose(again[2], coords, atol=1e-4)


def test_jobs_of_any_length_give_the_same_energies(
    monkeypatch, pose, sfxn, repack_rotamers, repack_energies
):
    """Jobs whose lists overflow run again with longer ones, and a pair of
    blocks too long for a job is shared out between several."""
    from jtmol.pack import site_tiles
    from jtmol.pack.rotamer_scoring import weighted_rotamer_energies

    usual = dict(site_tiles._JOB[True])
    short = dict(usual, map=64, x=48, h=32, n=32, s=16, l=256, m=256, b=256, rank=32, rows=64)
    monkeypatch.setitem(site_tiles._JOB, True, short)
    monkeypatch.setattr(site_tiles, "_MOST", 1)
    monkeypatch.setattr(site_tiles, "_MEMORY", threading.local())
    for _ in range(2):
        one, two = weighted_rotamer_energies(sfxn, pose, repack_rotamers)
        want_one, want_two = repack_energies.weighted(sfxn.weights)
        np.testing.assert_allclose(one, want_one, atol=1e-4)
        assert (abs(two - want_two) - 1e-6 * abs(want_two)).max() < 1e-4
        assert two.count_nonzero() == want_two.count_nonzero()


def test_the_layout_for_an_accelerator_gives_the_same_energies(
    monkeypatch, pose, sfxn, repack_rotamers, repack_energies
):
    from jtmol.pack import site_tiles
    from jtmol.pack.rotamer_scoring import weighted_rotamer_energies

    lists = dict(x=2048, h=512, n=512, s=0, l=512, m=512, b=256)
    sizes = dict(site_tiles._JOB[False], map=8192, **lists, rows=2048, out=2048, rank=1024, edge=64)
    monkeypatch.setitem(site_tiles._JOB, True, sizes)
    monkeypatch.setattr(site_tiles, "_CPU", site_tiles._DEVICE)
    monkeypatch.setattr(site_tiles, "_MEMORY", threading.local())
    one, two = weighted_rotamer_energies(sfxn, pose, repack_rotamers)
    want_one, want_two = repack_energies.weighted(sfxn.weights)
    np.testing.assert_allclose(one, want_one, atol=1e-4)
    assert (abs(two - want_two) - 1e-6 * abs(want_two)).max() < 1e-4


@pytest.fixture
def accelerator(monkeypatch):
    """Runs the code for an accelerator, with lists of lengths for a peptide."""
    from jtmol.pack import site_tiles

    lists = dict(x=2048, h=512, n=512, s=0, l=512, m=512, b=256)
    sizes = dict(site_tiles._JOB[False], map=8192, **lists, rows=2048, out=2048, rank=1024, edge=64)
    monkeypatch.setitem(site_tiles._JOB, False, sizes)
    monkeypatch.setattr(site_tiles, "_MEMORY", threading.local())
    return lambda: monkeypatch.setattr(jax, "default_backend", lambda: "gpu")


def test_the_code_for_an_accelerator_packs_alike(monkeypatch, accelerator, pose, sfxn):
    """Two poses with other blocks frozen in each, packed by the code for a CPU
    and by the code that leaves the energies on the device."""
    from jtmol.pack import annealer
    from jtmol.pose import repeat_pose_stack

    two = repeat_pose_stack(pose, 2)
    frozen = np.zeros((2, pose.max_n_blocks), dtype=bool)
    frozen[0, [1, 2]] = frozen[1, 3] = True

    def packed():
        task = _task(two, sfxn)
        task.disable_packing_by_block_mask(frozen)
        return np.asarray(jtmol.pack_rotamers(two, sfxn, task, seed=3).coords)

    here = packed()
    monkeypatch.setattr(annealer, "WAVES", dict.fromkeys(annealer.WAVES, 1))
    accelerator()
    assert np.array_equal(packed(), here)


def test_metal_sites_on_an_accelerator(monkeypatch, accelerator, sfxn):
    from jtmol.pack import rotamer_scoring, site_tiles
    from jtmol.pack.rotamer_scoring import weighted_rotamer_energies

    zinc = jtmol.pose_stack_from_pdb(
        os.path.join(os.path.dirname(__file__), "data", "tmol1", "zn_sites.tmol1.pdb")
    )
    rs = build_rotamers(zinc, SetPackerTask.from_packer_task(_task(zinc, sfxn)))

    def tables(*score_types):
        light = jtmol.ScoreFunction(sfxn.param_db)
        for st in score_types:
            light.set_weight(st, 1.0)
        return weighted_rotamer_energies(light, zinc, rs)

    others = ScoreType.fa_ljatr, ScoreType.disulfide
    one, two = tables(*others, ScoreType.metal_coordination)
    assert abs(two - tables(*others)[1]).max() > 0.5
    accelerator()
    for _ in range(2):
        again = tables(*others, ScoreType.metal_coordination)
        np.testing.assert_allclose(again[0], one, atol=1e-3, rtol=1e-5)
        assert (abs(again[1] - two) - 1e-5 * abs(two)).max() < 1e-3
        # and with the indices of a longer table
        for module in (rotamer_scoring, site_tiles):
            monkeypatch.setattr(module, "index_type", lambda n: np.int64)


def test_constraints_are_scored_per_rotamer(pose, repack_rotamers):
    from jtmol.pack.rotamer_scoring import _constraint_energies
    from jtmol.score.constraint import ConstraintEnergyTerm

    rs = repack_rotamers
    block = 2  # ILE
    bt = pose.packed_block_types.active_block_types[int(np.asarray(pose.block_type_ind)[0, block])]
    atom = [a.name for a in bt.atoms].index("CD1")
    target = _block_coords(pose, block)[atom]
    # A coordinate constraint on one side-chain atom, and a distance
    # constraint between side-chain atoms of two blocks.
    constraints = (
        jtmol.ConstraintSet.create_empty(1)
        .add_constraints(
            ConstraintEnergyTerm.harmonic_coordinate,
            np.array([[[0, block, atom]]], dtype=np.int32),
            np.array([[0.0, *target, 0.5]], dtype=np.float32),
        )
        .add_constraints(
            ConstraintEnergyTerm.harmonic,
            np.array([[[0, 1, 6], [0, 4, 6]]], dtype=np.int32),
            np.array([[6.0, 1.0]], dtype=np.float32),
        )
    )
    one, two = _constraint_energies(pose.replace(constraint_set=constraints), rs)
    energy = one[ScoreType.constraint]
    at_block = rs.block_ind_for_rot == block
    moved = rs.coords[rs.coord_offset_for_rot[at_block] + atom] - target
    assert energy.shape == (rs.n_rotamers_total,)
    assert np.allclose(energy[at_block], (moved**2).sum(axis=1) / 0.25, atol=1e-3)
    assert np.all(energy[~at_block] == 0.0)
    assert energy[at_block].max() > 1.0 and energy[at_block].min() < 1e-6

    pairs = two[ScoreType.constraint].tocoo()
    assert set(rs.block_ind_for_rot[pairs.row]) == {1}
    assert set(rs.block_ind_for_rot[pairs.col]) == {4}
    assert pairs.nnz == rs.n_rots_for_block[0, 1] * rs.n_rots_for_block[0, 4]
    gap = np.linalg.norm(
        rs.coords[rs.coord_offset_for_rot[pairs.row] + 6]
        - rs.coords[rs.coord_offset_for_rot[pairs.col] + 6],
        axis=1,
    )
    assert np.allclose(pairs.data, (gap - 6.0) ** 2, atol=1e-3)


@pytest.mark.parametrize("atom", [0, 6])  # of the backbone and of the side chain
def test_coordinates_that_are_no_numbers_are_refused(accelerator, pose, light_sfxn, atom):
    from jtmol.pack.rotamer_scoring import weighted_rotamer_energies

    broken = np.array(pose.coords)
    broken[0, int(np.asarray(pose.block_coord_offset)[0, 2]) + atom] = np.nan
    broken = pose.replace(coords=jnp.asarray(broken))
    task = _task(broken, light_sfxn)
    frozen = np.zeros((1, pose.max_n_blocks), dtype=bool)
    frozen[0, 2] = True
    task.disable_packing_by_block_mask(frozen)
    with pytest.raises(ValueError, match="block 2 of pose 0 are not all finite"):
        jtmol.pack_rotamers(broken, light_sfxn, task, seed=0)
    rs = build_rotamers(broken, SetPackerTask.from_packer_task(task))
    alone = jtmol.ScoreFunction(light_sfxn.param_db)
    alone.set_weight(ScoreType.ref, 1.0)  # without a term of atom pairs
    accelerator()
    for sfxn in (alone, light_sfxn):
        with pytest.raises(ValueError, match="block 2 of pose 0 are not all finite"):
            weighted_rotamer_energies(sfxn, broken, rs)


def test_caches_of_other_databases_are_dropped(monkeypatch, pose, light_sfxn, repack_rotamers):
    from jtmol.pack import rotamer_scoring, site_tiles
    from jtmol.pack.rotamer import dunbrack_sampler

    class Library:
        def __init__(self, dun_db):
            pass

    monkeypatch.setattr(dunbrack_sampler, "_Libraries", Library)
    limits = [
        (rotamer_scoring, "_COMPILED", 256),
        (rotamer_scoring, "_PER_POSE", 256),
        (rotamer_scoring, "_WARM", 4096),
        (site_tiles, "_STARTED", 4096),
        (dunbrack_sampler, "_LIBRARIES", 16),
    ]
    for module, name, limit in limits:
        full = range(limit) if name == "_WARM" else [(k, None) for k in range(limit)]
        monkeypatch.setattr(module, name, type(getattr(module, name))(full))
    create_dunbrack_sampler_from_database(light_sfxn.param_db)
    for _ in range(2):
        rotamer_scoring.weighted_rotamer_energies(light_sfxn, pose, repack_rotamers)
    for module, name, limit in limits:
        assert 0 < len(getattr(module, name)) < limit, name


def _two_poses(start, energy):
    """Two poses of three blocks with 3, 2 and 2 rotamers, blocks 0 and 1 of each an edge."""
    from jtmol.pack.site_tiles import Edges

    counts = np.array([[3, 2, 2]] * 2)
    offset = np.cumsum(counts.reshape(-1)).reshape(2, 3) - counts
    rs = types.SimpleNamespace(
        n_rotamers_total=14, n_rots_for_block=counts, rot_offset_for_block=offset,
        rot_offset_for_pose=np.array([0, 7]), pose_for_rot=np.repeat([0, 1], 7),
        block_ind_for_rot=np.tile(np.repeat([0, 1, 2], [3, 2, 2]), 2),
    )  # fmt: skip
    edges = Edges(
        np.array([0, 3]), np.array([1, 4]), np.array(start), np.array([4, 4]), energy,
        np.ones(2, dtype=bool),
    )  # fmt: skip
    return rs, edges


def test_pair_energies_past_32_bits(monkeypatch, pose, light_sfxn, repack_rotamers):
    from jtmol.pack import padding
    from jtmol.pack.annealer import energy_tables_of_pose
    from jtmol.pack.rotamer_scoring import weighted_rotamer_energies

    begin = 2**31 + 8  # of the energies of the second pose; the array takes no memory
    rs, edges = _two_poses([0, begin], np.broadcast_to(np.float32(1.5), begin + 9))
    tables, _ = energy_tables_of_pose(rs, 1, np.zeros(14), edges)
    assert tables.pair_offset[:2, 0].tolist() == [0, 0]
    assert tables.energy2b[:8].tolist() == [1.5] * 8 and not tables.energy2b[8:].any()
    assert energy_of_assignment(tables, [2, 1, 0]) == 1.5
    # One pose with more is refused, whichever way its energies are made.
    rs, edges = _two_poses([0, 8], np.broadcast_to(np.float32(1.5), begin))
    edges.low[:], edges.high[:], edges.start[1] = [3, 3], [4, 5], 2**31 - 4
    with pytest.raises(ValueError, match="pair energies"):
        energy_tables_of_pose(rs, 1, np.zeros(14), edges)
    monkeypatch.setattr(padding, "MAX_PAIR_ENERGIES", 1000)
    for call in (
        lambda: weighted_rotamer_energies(light_sfxn, pose, repack_rotamers),
        lambda: build_energy_tables(
            np.repeat([0, 1], 40), np.zeros(80), sparse.csr_matrix(np.eye(80, k=40))
        ),
    ):
        with pytest.raises(ValueError, match="pair energies"):
            call()


def test_sparse_pair_energies_stay_with_their_pose():
    from jtmol.pack import site_tiles
    from jtmol.pack.annealer import energy_tables_of_pose

    rs, edges = _two_poses([0, 8], np.arange(1, 18, dtype=np.float32) * (np.arange(17) < 16))
    table = np.zeros((14, 14))
    table[1, 5], table[4, 6], table[8, 12], table[7, 10] = 10.0, 20.0, 30.0, 40.0
    want = site_tiles.to_sparse(rs, edges).toarray() + table
    found = site_tiles.with_sparse(rs, edges, sparse.csr_matrix(table))
    np.testing.assert_array_equal(site_tiles.to_sparse(rs, found).toarray(), want)
    for k in (0, 1):
        tables, _ = energy_tables_of_pose(rs, k, np.zeros(14), found)
        direct, _ = build_energy_tables(rs.block_ind_for_rot[:7], np.zeros(7), want[7 * k :][:7, 7 * k :][:, :7])  # fmt: skip
        for a in itertools.product(range(3), range(2), range(2)):
            assert energy_of_assignment(tables, a) == energy_of_assignment(direct, a)
        assert tables.energy2b[-1] == 0.0


# --------------------------------------------------------------------------- #
# Packing and mutation.                                                        #
# --------------------------------------------------------------------------- #


def _total(sfxn, pose):
    return float(np.asarray(sfxn(pose)).sum())


def test_pack_rotamers_lowers_the_energy_and_keeps_the_backbone(pose, light_sfxn):
    packed = pack_rotamers(pose, light_sfxn, seed=0)
    assert _names(packed) == _names(pose)
    assert _total(light_sfxn, packed) < _total(light_sfxn, pose)
    for block in range(6):
        # N, CA and C lead every amino acid's atom list.
        assert np.allclose(
            _block_coords(packed, block)[:3], _block_coords(pose, block)[:3], atol=2e-3
        )
    assert _changed_blocks(pose, packed)


def test_mutate_residue_changes_one_block(pose, light_sfxn):
    before = np.asarray(pose.coords).copy()
    mutant = mutate_residue(pose, 0, 2, "TRP", light_sfxn, seed=0)
    assert _names(mutant) == ["MET", "GLN", "TRP", "PHE", "VAL", "LYS"]
    assert _changed_blocks(pose, mutant) == [2]
    # Per-atom labels follow the new atom count.
    assert mutant.pdb_info.atom_b_factor.shape == np.asarray(mutant.coords).shape[:2]
    assert np.array_equal(np.asarray(pose.coords), before)
    assert _names(pose)[2] == "ILE"


def test_mutate_to_sequence(pose, light_sfxn):
    # The last block is a C-terminal variant and must stay one.
    mutant = mutate_to_sequence(pose, 0, "MQAFVR", light_sfxn, seed=0)
    assert _names(mutant) == ["MET", "GLN", "ALA", "PHE", "VAL", "ARG"]
    assert _changed_blocks(pose, mutant) == [2, 5]
    last = int(np.asarray(mutant.block_type_ind)[0, 5])
    assert pose.packed_block_types.active_block_types[last].name == "ARG:cterm"
    assert mutate_to_sequence(pose, 0, "MQIFVK", light_sfxn) is pose
    with pytest.raises(ValueError):
        mutate_to_sequence(pose, 0, "MQIFV", light_sfxn)
    with pytest.raises(ValueError):
        mutate_to_sequence(pose, 0, "MQIFVX", light_sfxn)


# --------------------------------------------------------------------------- #
# Hydrogen placement.                                                          #
# --------------------------------------------------------------------------- #

# tmol 1.0.0's OptHSampler on 1UBQ loaded with no_optH=True: conformers at the
# blocks it samples (hydroxyls 18, TYR 6, amide flips 2, HIS 2 per tautomer).
_OPTH_ROTAMER_COUNTS = {
    1: 2, 6: 18, 8: 18, 11: 18, 13: 18, 19: 18, 21: 18, 24: 2, 30: 2, 39: 2,
    40: 2, 48: 2, 54: 18, 56: 18, 58: 6, 59: 2, 61: 2, 64: 18, 65: 18, 67: 4,
}  # fmt: skip
# HIS 68: block type, then ND1, NE2 and the ring NH hydrogen of each conformer.
_OPTH_HIS = [
    ("HIS", [[23.853, 36.432, 17.781], [22.045, 35.455, 17.173], [21.136, 35.281, 16.768]]),
    ("HIS", [[22.880, 34.342, 17.828], [22.408, 36.330, 17.183], [21.913, 37.119, 16.794]]),
    ("HIS_D", [[23.855, 36.450, 17.778], [22.023, 35.498, 17.204], [24.568, 37.148, 17.846]]),
    ("HIS_D", [[22.880, 34.342, 17.828], [22.408, 36.330, 17.183], [22.754, 33.380, 18.071]]),
]  # fmt: skip


def test_opth_rotamers_match_tmol():
    from jtmol.pack.rotamer import OptHSampler

    ubq = jtmol.pose_stack_from_pdb(os.path.join(os.path.dirname(_PEPTIDE), "1ubq.pdb"))
    bts = ubq.packed_block_types.active_block_types
    bti = np.asarray(ubq.block_type_ind)
    opth = OptHSampler()
    covered = np.array([opth.defines_rotamers_for_rt(bt) for bt in bts])[bti]
    task = PackerTask(ubq, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler_by_block_mask(opth, covered)
    task.disable_packing_by_block_mask(~covered)
    rs = build_rotamers(ubq, SetPackerTask.from_packer_task(task))

    counts = rs.n_rots_for_block[0]
    assert {int(b): int(counts[b]) for b in np.nonzero(counts > 1)[0]} == _OPTH_ROTAMER_COUNTS
    assert rs.n_rotamers_total == 262

    first = int(rs.rot_offset_for_block[0, 67])
    for rot, (name, xyz) in zip(range(first, first + 4), _OPTH_HIS):
        bt = bts[rs.block_type_ind_for_rot[rot]]
        assert bt.name == name
        atoms = [bt.atom_to_idx[a] for a in ("ND1", "NE2", "HE2" if name == "HIS" else "HD1")]
        assert np.allclose(
            rs.coords[rs.coord_offset_for_rot[rot] + np.array(atoms)], xyz, atol=2e-3
        )

    # A Dunbrack sampler enumerates the proton chi itself.
    task.add_conformer_sampler(
        create_dunbrack_sampler_from_database(jtmol.ParameterDatabase.get_default())
    )
    with pytest.raises(RuntimeError):
        build_rotamers(ubq, SetPackerTask.from_packer_task(task))


# tmol 1.0.0's default load of opth_peptide.pdb (1UBQ residues 62 to 68 with
# no hydrogens and the LYS side chain cut after CB), the same for packer
# seeds 0 to 3: block types, then (block, atom, position) of a rebuilt side
# chain, two hydroxyl hydrogens and the histidine ring.
_LOADED_TYPES = ["GLN:nterm", "LYS", "GLU", "SER", "THR", "LEU", "HIS_D:cterm"]
_LOADED_ATOMS = [
    (0, "NE2", [15.472, 22.868, 7.616]),
    (1, "CG", [22.238, 25.319, 3.263]),
    (1, "NZ", [22.654, 23.680, -0.186]),
    (3, "HG", [20.728, 27.676, 9.193]),
    (4, "HG1", [21.844, 34.119, 10.174]),
    (6, "ND1", [23.855, 36.450, 17.778]),
    (6, "HD1", [24.568, 37.148, 17.846]),
]


def test_default_load_places_hydrogens_and_rebuilds_a_side_chain():
    path = os.path.join(os.path.dirname(_PEPTIDE), "opth_peptide.pdb")
    loaded = jtmol.pose_stack_from_file(path, packer_seed=0)
    bts = loaded.packed_block_types.active_block_types
    types = [bts[t] for t in np.asarray(loaded.block_type_ind)[0]]
    assert [bt.name for bt in types] == _LOADED_TYPES
    assert np.isfinite(np.asarray(loaded.coords)).all()
    for block, atom, xyz in _LOADED_ATOMS:
        got = _block_coords(loaded, block)[types[block].atom_to_idx[atom]]
        assert np.allclose(got, xyz, atol=1e-2), (block, atom, got)

    # Keeping the input's hydrogens still rebuilds the incomplete side chain.
    kept = jtmol.pose_stack_from_file(path, no_optH=True, packer_seed=0)
    assert np.isfinite(np.asarray(kept.coords)).all()
    assert _names(kept)[1] == "LYS"


# --------------------------------------------------------------------------- #
# Disulfides.                                                                  #
# --------------------------------------------------------------------------- #


def test_a_stretched_disulfide_is_still_scored(sfxn):
    # A rotamer that pulls a bonded cysteine away must pay for it: the term
    # follows the bond, not the S-S distance. tmol 1.0.0 gives -1.15609 for
    # the 1JBL peptide as read and 45.42007 with SG of residue 11 moved 2 A
    # along -x, which stretches the bond to 3.88 A.
    path = os.path.join(os.path.dirname(_PEPTIDE), "tmol1", "cyclic_1jbl.tmol1.pdb")
    cyclic = jtmol.pose_stack_from_pdb(path)
    term = next(t for t in sfxn.terms if type(t).__name__ == "DisulfideEnergyTerm")
    state = term.setup_for_pose_stack(cyclic)
    coords = np.asarray(cyclic.coords).copy()
    assert np.isclose(float(term(cyclic, state)[ScoreType.disulfide][0]), -1.15609, atol=1e-4)
    sg = (
        int(np.asarray(cyclic.block_coord_offset)[0, 10])
        + cyclic.block_type(0, 10).atom_to_idx["SG"]
    )
    coords[0, sg, 0] -= 2.0
    stretched = term(cyclic, state, coords_override=coords)[ScoreType.disulfide]
    assert np.isclose(float(stretched[0]), 45.42007, atol=1e-3)


# --------------------------------------------------------------------------- #
# Nucleic acids.                                                               #
# --------------------------------------------------------------------------- #


def test_nucleotides_keep_their_conformation_in_a_repack(sfxn):
    # tmol 1.0.0's rotamer counts for the default repack task on a
    # protein-DNA pose: one conformer, the input one, for each nucleotide.
    path = os.path.join(os.path.dirname(_PEPTIDE), "nucleic", "protein_dna_small.pdb")
    complex_ = jtmol.pose_stack_from_pdb(path)
    rs = build_rotamers(complex_, SetPackerTask.from_packer_task(_task(complex_, sfxn)))
    assert rs.n_rots_for_block.tolist() == [[1] * 9 + [5, 48, 42, 2, 55, 24, 55]]
    for block in range(9):
        rot = int(rs.rot_offset_for_block[0, block])
        start = int(rs.coord_offset_for_rot[rot])
        mine = _block_coords(complex_, block)
        assert np.array_equal(rs.coords[start : start + len(mine)], mine)


def test_chunks_on_threads_run_under_the_x64_setting_of_the_caller():
    from jtmol.pack.rotamer_scoring import _map_chunks

    x64 = lambda k: jax.config.jax_enable_x64
    with jax.enable_x64(False):
        assert _map_chunks(x64, [(k,) for k in range(3)], object())() == [False] * 3
