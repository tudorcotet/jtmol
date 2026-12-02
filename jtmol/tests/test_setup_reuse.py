"""A scorer of a topology that was set up before takes the setup of the earlier
one. It has to come out as the scorer that is set up from nothing: every array
equal bit by bit, and so the energies and gradients.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import attrs
import jax
import numpy as np
import pytest

import jtmol
from jtmol.io.pose_stack_from_sequence import extended_pose_stack_from_sequences
from jtmol.nonbonded import device_setup, full_score
from jtmol.pose.constraint_set import ConstraintSet
from jtmol.score.common import take as take_module
from jtmol.score.constraint.constraint_energy_term import ConstraintEnergyTerm
from jtmol.score.score_types import ScoreType

DATA = os.path.join(os.path.dirname(__file__), "data")


@pytest.fixture(scope="module")
def peptide():
    return jtmol.pose_stack_from_pdb(os.path.join(DATA, "pack_peptide.pdb"))


@pytest.fixture(scope="module")
def sfxn():
    return jtmol.beta2016_score_function()


@pytest.fixture(autouse=True)
def empty():
    """Every test starts without a setup, in any engine."""
    for engine in full_score._ENGINES.values():
        engine.setups.clear()


def moved(pose, n, scale, seed=0):
    base = np.asarray(pose.coords)
    noise = np.random.default_rng(seed).normal(size=(n,) + base.shape[1:])
    return (base + scale * noise).astype(base.dtype)


def from_nothing(*args, **kwargs):
    """The scorer and no setup of its engine to take."""
    for engine in full_score._ENGINES.values():
        engine.setups.clear()
    return jtmol.fast_scorer(*args, **kwargs)


def assert_same(a, b, score_at=None):
    assert a.sizes == b.sizes
    if a._is_prepared or b._is_prepared:
        a.prepared(), b.prepared()
    mine, theirs = (jax.tree_util.tree_flatten_with_path(s.args) for s in (a, b))
    assert mine[1] == theirs[1]
    for (path, x), (_, y) in zip(mine[0], theirs[0]):
        x, y, name = np.asarray(x), np.asarray(y), jax.tree_util.keystr(path)
        assert x.dtype == y.dtype, name
        np.testing.assert_array_equal(x, y, err_msg=name)
    for x, y in zip(a.list_range, b.list_range):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    if score_at is not None:
        for x, y in zip(a.value_and_grad(score_at), b.value_and_grad(score_at)):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def nothing_compiled():
    """No list builder of a scorer is compiled."""
    device_setup.lists_program.cache_clear()
    device_setup.topology_program.cache_clear()


def no_setup(monkeypatch):
    """Nothing may be set up from here on."""

    def refuse(*args, **kwargs):
        raise AssertionError("a topology was set up again")

    monkeypatch.setattr(full_score._Engine, "rest_arguments", refuse)


def no_host_lists(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the host built lists")

    monkeypatch.setattr(full_score, "setup_s2", refuse)


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("tables", [False, True], ids=["scatters", "gather_tables"])
@pytest.mark.parametrize("n", [1, 3])
@pytest.mark.parametrize(
    "builder, shapes",
    # the host builds the lists that have no padding
    [
        ("host", "padded"),
        ("host", "exact"),
        ("host", "wide"),
        ("device", "padded"),
        ("device", "wide"),
    ],
)
def test_a_second_scorer_equals_the_first(
    peptide, sfxn, monkeypatch, x64, tables, n, builder, shapes
):
    monkeypatch.setattr(take_module, "use_tables", lambda: tables)
    if builder == "host":
        nothing_compiled()
    kwargs = {"exact_shapes": shapes == "exact"}
    if shapes == "wide":
        kwargs["n_pad"] = full_score.bucket(2 * peptide.coords.shape[1])
    with jax.enable_x64(x64):
        first, second = moved(peptide, n, 0.1), moved(peptide, n, 0.1, seed=1)
        expected = from_nothing(peptide, second, sfxn, **kwargs)
        earlier = from_nothing(peptide, first, sfxn, **kwargs)
        if builder == "device":
            earlier.rebuild(first)
        if builder == "device" and x64:
            no_host_lists(monkeypatch)
        no_setup(monkeypatch)
        pose = peptide.replace(coords=jax.device_put(second[:1]))
        got = jtmol.fast_scorer(pose, second, sfxn, **kwargs)
        if x64:
            assert (got.needs is not None) == (builder == "device")
        # the coordinates of the pose are those of the pose it was given
        np.testing.assert_array_equal(np.asarray(got._pose.coords)[:, : got.n_atoms], second[:1])
        got.args = (expected.args[0], *got.args[1:])
        assert_same(got, expected, second if x64 and n == 1 and not tables else None)


@pytest.mark.parametrize("skin", [0.5, full_score.STATIC_SKIN])
def test_a_list_of_another_skin_is_not_taken(peptide, sfxn, skin):
    expected = from_nothing(peptide, None, sfxn, skin=skin)
    from_nothing(peptide, None, sfxn).rebuild(peptide.coords)
    assert_same(jtmol.fast_scorer(peptide, None, sfxn, skin=skin), expected)


def test_lists_of_other_lengths_equal_those_of_the_host(pose_stack_1ubq, sfxn):
    """The program that has run is for shorter lists, and for longer ones."""
    pose, base = pose_stack_1ubq, np.asarray(pose_stack_1ubq.coords)
    nothing_compiled()
    for first, second in ((base, base / 1.5), (base / 1.5, base)):
        expected = from_nothing(pose, second, sfxn)
        earlier = from_nothing(pose, first, sfxn)
        earlier.rebuild(first)
        got = jtmol.fast_scorer(pose, second, sfxn)
        assert got.sizes != earlier.sizes
        assert_same(got, expected)
    # the programs for both lengths are there, so the device built the last
    assert got.needs is not None


def test_conformations_without_a_hydrogen_bond(peptide, sfxn):
    far = np.asarray(peptide.coords) * 20
    for coords in (far, np.asarray(peptide.coords)):
        expected = from_nothing(peptide, coords, sfxn)
        from_nothing(peptide, None, sfxn).rebuild(peptide.coords)
        assert_same(jtmol.fast_scorer(peptide, coords, sfxn), expected)
        assert ("hb" in expected.sizes) == (coords is not far)
        # and from a scorer that has no list of hydrogen bonds
        from_nothing(peptide, far, sfxn)
        assert_same(jtmol.fast_scorer(peptide, coords, sfxn), expected)


SAME_LENGTH = ("MQIFVK", "MQLFVK", "MQFIVK", "QMIFVK", "MAIFVK")


@pytest.mark.parametrize("warm", [False, True], ids=["host", "device"])
def test_sequences_of_one_length_and_atom_count(sfxn, warm):
    poses = [extended_pose_stack_from_sequences(s) for s in SAME_LENGTH]
    assert len({p.coords.shape for p in poses[:4]}) == 1
    expected = [from_nothing(p, None, sfxn) for p in poses]
    full_score._ENGINES.clear()
    nothing_compiled()
    for pose in poses:
        scorer = jtmol.fast_scorer(pose, None, sfxn)
        if warm:
            scorer.rebuild(pose.coords)
    engine = scorer._engine
    assert len(engine.setups) == len(poses)
    for pose, reference in zip(poses, expected):
        got = jtmol.fast_scorer(pose, None, sfxn)
        assert (got.needs is not None) == warm
        assert got._engine is engine
        assert_same(got, reference)
    assert len({float(s(p.coords)[0]) for s, p in zip(expected, poses)}) == len(poses)


def test_every_array_of_the_topology_tells_poses_apart(peptide, sfxn):
    jtmol.fast_scorer(peptide, None, sfxn)
    cut = np.array(peptide.inter_residue_connections)
    cut[0, 2, 1] = cut[0, 3, 0] = -1
    far = np.array(peptide.inter_block_bondsep)
    far[0, 2, 3] = far[0, 3, 2] = 6
    for field, value in (("inter_residue_connections", cut), ("inter_block_bondsep", far)):
        changed = peptide.replace(**{field: jax.device_put(value)})
        got = jtmol.fast_scorer(changed, None, sfxn)
        assert_same(got, from_nothing(changed, None, sfxn))
        jtmol.fast_scorer(peptide, None, sfxn)
        # arrays a caller writes to in place
        own = np.array(getattr(peptide, field))
        pose = peptide.replace(**{field: own})
        before = jtmol.fast_scorer(pose, None, sfxn)
        own[...] = value
        got = jtmol.fast_scorer(pose, None, sfxn)
        assert got._setup is not before._setup
        assert_same(got, from_nothing(changed, None, sfxn))


def test_options_weights_and_databases(peptide):
    plain = jtmol.beta2016_score_function()
    jtmol.fast_scorer(peptide, None, plain).rebuild(peptide.coords)

    weighted = jtmol.beta2016_score_function()
    weighted.set_weight(ScoreType.fa_ljrep, 0.2)
    weighted.set_weight(ScoreType.ref, 3.0)
    fewer = jtmol.beta2016_score_function()
    fewer.set_weight(ScoreType.hbond, 0.0)
    fewer.set_weight(ScoreType.cart_angles, 0.0)
    option = jtmol.beta2016_score_function()
    option.set_options({"some_option": 1})
    other_db = jtmol.beta2016_score_function(param_db=_other_database())
    expected = [from_nothing(peptide, None, s) for s in (plain, weighted, fewer, option, other_db)]
    for _ in range(2):
        for s, reference in zip((plain, weighted, fewer, option, other_db), expected):
            got = jtmol.fast_scorer(peptide, None, s)
            assert_same(got, reference, peptide.coords)
    energies = [float(s(peptide.coords)[0]) for s in expected]
    assert energies[0] == energies[3] and len(set(energies)) == 4


def _other_database():
    db = jtmol.ParameterDatabase.get_default()
    types = tuple(
        attrs.evolve(x, lj_wdepth=0.5 * x.lj_wdepth) for x in db.scoring.ljlk.atom_type_parameters
    )
    ljlk = attrs.evolve(db.scoring.ljlk, atom_type_parameters=types)
    return attrs.evolve(db, scoring=attrs.evolve(db.scoring, ljlk=ljlk))


def test_scorers_of_one_topology_do_not_see_each_other(peptide, sfxn):
    reference = from_nothing(peptide, None, sfxn)
    energy = np.asarray(reference(peptide.coords))
    first, second = (jtmol.fast_scorer(peptide, None, sfxn) for _ in range(2))
    assert first._setup is second._setup
    other = jtmol.beta2016_score_function()
    other.set_weight(ScoreType.fa_ljatr, 0.1)
    first.set_weights(other)
    assert float(first(peptide.coords)[0]) != float(energy[0])
    np.testing.assert_array_equal(np.asarray(second(peptide.coords)), energy)
    # the containers of its arguments are its own
    first.args[1]["bonded"].clear()
    first.args[2]["lj"].clear()
    np.testing.assert_array_equal(np.asarray(second(peptide.coords)), energy)
    np.testing.assert_array_equal(
        np.asarray(jtmol.fast_scorer(peptide, None, sfxn)(peptide.coords)), energy
    )


def test_constraints_are_told_apart_by_value(peptide):
    sfxn = jtmol.beta2016_score_function()
    sfxn.set_weight(ScoreType.constraint, 1.0)
    atoms = np.array([[[0, 1], [3, 1]], [[1, 1], [4, 1]]])

    def constrained(means):
        params = np.array([[m, 0.5] for m in means], dtype=np.float32)
        made = ConstraintSet.create_empty(1).add_constraints(
            ConstraintEnergyTerm.harmonic, atoms, params
        )
        return peptide.replace(constraint_set=made)

    poses = [peptide, constrained((8.0, 9.0)), constrained((8.0, 10.0)), constrained((8.0, 9.0))]
    expected = [from_nothing(p, None, sfxn) for p in poses]
    made = [jtmol.fast_scorer(p, None, sfxn) for p in poses]
    assert made[1]._setup is made[3]._setup and len({id(s._setup) for s in made}) == 3
    energies = []
    for got, reference in zip(made, expected):
        assert_same(got, reference)
        energies.append(float(got(peptide.coords)[0]))
        assert energies[-1] == float(reference(peptide.coords)[0])
    assert len(set(energies)) == 3
    # a set whose arrays are written to in place
    poses[1].constraint_set.constraint_params[:, 0] = (8.0, 10.0)
    again = jtmol.fast_scorer(poses[1], None, sfxn)
    assert float(again(peptide.coords)[0]) == energies[2]


def test_coordinates_that_are_not_finite_fail_as_on_a_first_scorer(peptide, sfxn):
    coords = np.array(peptide.coords)
    coords[0, 3] = np.nan
    with pytest.raises(ValueError):
        from_nothing(peptide, coords, sfxn)
    jtmol.fast_scorer(peptide, None, sfxn).rebuild(peptide.coords)
    with pytest.raises(ValueError):
        jtmol.fast_scorer(peptide, coords, sfxn)


def test_a_structure_with_atoms_that_were_missing(sfxn, tmp_path):
    """Atoms that a file lacks are placed when it is read, so the pose has the
    topology of the whole structure and other coordinates."""
    text = open(os.path.join(DATA, "pack_peptide.pdb")).read().splitlines()
    path = tmp_path / "cut.pdb"
    path.write_text("\n".join(x for x in text if x[12:16].strip() not in ("CZ", "HZ", "O")))
    whole = jtmol.pose_stack_from_pdb(os.path.join(DATA, "pack_peptide.pdb"))
    cut = jtmol.pose_stack_from_pdb(str(path))
    expected = from_nothing(cut, None, sfxn)
    first = from_nothing(whole, None, sfxn)
    got = jtmol.fast_scorer(cut, None, sfxn)
    assert got._setup is first._setup
    assert_same(got, expected, cut.coords)


def test_under_grad_and_after_a_trace(peptide, sfxn):
    """A scorer made while a function is differentiated neither takes nor
    leaves a setup, and one that a traced function asks for its lists leaves
    no tracer."""
    reference = from_nothing(peptide, None, sfxn)
    value, grad = reference.value_and_grad(peptide.coords)
    fresh = lambda c: jtmol.fast_scorer(peptide, None, sfxn)(c).sum()
    for _ in range(2):
        got = jax.grad(fresh)(peptide.coords)
        np.testing.assert_allclose(np.asarray(got), np.asarray(grad), rtol=1e-4, atol=1e-4)
    scorer = jtmol.fast_scorer(peptide, None, sfxn)

    def traced(c):
        scorer.device_topology()
        return scorer.energy_fn(*scorer.args, scorer.pad(c)).sum()

    jax.jit(traced)(peptide.coords)
    assert not any(
        isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(jax.tree.leaves(scorer._setup.topo))
    )
    scorer.rebuild(peptide.coords)
    assert_same(jtmol.fast_scorer(peptide, None, sfxn), reference)


def test_the_setups_kept_are_bounded(sfxn, monkeypatch):
    nothing_compiled()
    monkeypatch.setattr(full_score, "_MAX_SETUPS", 3)
    poses = [extended_pose_stack_from_sequences(s) for s in SAME_LENGTH]
    made = [from_nothing(poses[0], None, sfxn)]
    engine = made[0]._engine
    made += [jtmol.fast_scorer(p, None, sfxn) for p in poses[1:3]]
    jtmol.fast_scorer(poses[0], None, sfxn)  # used last
    made += [jtmol.fast_scorer(p, None, sfxn) for p in poses[3:]]
    kept = [id(s) for s in engine.setups.values()]
    assert kept == [id(made[k]._setup) for k in (0, 3, 4)]
    # and by what they hold
    size = max(s.n_bytes for s in engine.setups.values())
    before = made[0]._setup.n_bytes
    made[0].device_topology()
    assert made[0]._setup.n_bytes > before > 0
    monkeypatch.setattr(full_score, "_MAX_SETUP_BYTES", int(1.5 * size))
    jtmol.fast_scorer(poses[1], None, sfxn)
    assert len(engine.setups) == 1
    monkeypatch.setattr(full_score, "_MAX_SETUP_BYTES", 0)
    before_it = list(engine.setups.values())
    expected = made[2](poses[2].coords)
    got = jtmol.fast_scorer(poses[2], None, sfxn)
    # one that is larger than the bound takes the place of none
    assert list(engine.setups.values()) == before_it
    np.testing.assert_array_equal(np.asarray(got(poses[2].coords)), np.asarray(expected))
    # the lengths a setup remembers are bounded too
    for n in range(1, 12):
        got = got.rebuild(moved(poses[2], n, 0.01))
    assert len(got._setup.lists) == 8


def test_threads_that_set_up_the_same_poses(sfxn):
    poses = [extended_pose_stack_from_sequences(s) for s in SAME_LENGTH]
    expected = [np.asarray(from_nothing(p, None, sfxn)(p.coords)) for p in poses]
    from_nothing(poses[0], None, sfxn)

    def one(k):
        pose = poses[k % len(poses)]
        return np.asarray(jtmol.fast_scorer(pose, None, sfxn)(pose.coords))

    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(one, range(8 * len(poses))))
    for k, energy in enumerate(got):
        np.testing.assert_array_equal(energy, expected[k % len(poses)])


@pytest.mark.parametrize("n", [1, 3])
def test_a_fresh_minimization_repeats_the_first(peptide, sfxn, n, monkeypatch):
    """Off the CPU, where the loop builds its own lists: the second and third
    call take the setup of the first and end at the same coordinates, and the
    third compiles nothing."""
    from jtmol.optimization import fast_min, minimizers

    class OffCpu:
        default_backend = staticmethod(lambda: "gpu")

        def __getattr__(self, name):
            return getattr(jax, name)

    monkeypatch.setattr(fast_min, "jax", OffCpu())
    monkeypatch.setattr(fast_min, "_SIZES", {})
    monkeypatch.setattr(minimizers, "_poses_alone", lambda: False)
    stack = peptide
    if n > 1:
        stack = jtmol.PoseStackBuilder.from_poses([peptide] * n)
        stack = stack.replace(coords=jax.device_put(moved(peptide, n, 0.05)))
    run = lambda: np.asarray(
        jtmol.run_cart_min(stack, sfxn, optimizer_kwargs={"max_iter": 5}).coords
    )
    first = run()
    no_setup(monkeypatch)
    no_host_lists(monkeypatch)
    for _ in range(2):
        np.testing.assert_array_equal(run(), first)


def test_a_stack_of_structures_sets_each_up_once(sfxn, monkeypatch):
    poses = [extended_pose_stack_from_sequences(s) for s in SAME_LENGTH[:3]]
    stack = jtmol.PoseStackBuilder.from_poses(poses)
    run = lambda: np.asarray(
        jtmol.run_cart_min(stack, sfxn, optimizer_kwargs={"max_iter": 3}).coords
    )
    first = run()
    no_setup(monkeypatch)
    np.testing.assert_array_equal(run(), first)


@pytest.mark.parametrize("exact", [False, True])
def test_a_setup_in_host_memory_equals_one_on_the_device(sfxn, monkeypatch, exact):
    """Off the CPU the second pose of a palette is set up in host memory. The
    two are one device here, so this is a test of what is moved where."""
    monkeypatch.setattr(take_module, "use_tables", lambda: True)
    nothing_compiled()
    poses = [extended_pose_stack_from_sequences(s) for s in SAME_LENGTH[:3]]
    expected = [from_nothing(p, None, sfxn, exact_shapes=exact) for p in poses]

    class OffCpu:
        default_backend = staticmethod(lambda: "gpu")

        def __getattr__(self, name):
            return getattr(jax, name)

    expected[0]._engine.palettes.clear()
    monkeypatch.setattr(full_score, "jax", OffCpu())
    made = [jtmol.fast_scorer(p, None, sfxn, exact_shapes=exact) for p in poses]
    assert [s._setup.on_host for s in made] == [False, True, True]
    again = [jtmol.fast_scorer(p, None, sfxn, exact_shapes=exact) for p in poses]
    for got in (made, again):
        for scorer, reference in zip(got, expected):
            assert_same(scorer, reference)
            # the tables all poses share
            for group in ("lj", "lk"):
                assert scorer.args[2][group]["pairs"] is reference.args[2][group]["pairs"]
    with jax.default_device(jax.devices("cpu")[0]):
        # a caller who names a device gets the setup there
        assert not jtmol.fast_scorer(poses[0], None, sfxn)._setup.on_host


def test_exact_shapes_of_a_structure_as_large_as_a_padded_one(peptide, sfxn):
    """A structure without padding beside one that is padded to its size."""
    larger = extended_pose_stack_from_sequences("MQIFVKMQ")
    n_pad = larger.coords.shape[1]
    expected = from_nothing(larger, None, sfxn, exact_shapes=True)
    padded = from_nothing(peptide, None, sfxn, n_pad=n_pad)
    padded.rebuild(peptide.coords)
    full = jtmol.fast_scorer(larger, None, sfxn)
    for _ in range(2):
        got = jtmol.fast_scorer(larger, None, sfxn, exact_shapes=True)
        assert got.needs is None and full._setup is not got._setup
        assert_same(got, expected)
        assert jtmol.fast_scorer(peptide, None, sfxn, n_pad=n_pad).needs is not None


def test_the_lengths_a_setup_keeps_are_not_those_of_a_scorer(peptide, sfxn):
    expected = from_nothing(peptide, None, sfxn)
    scorer = from_nothing(peptide, None, sfxn)
    scorer.rebuild(peptide.coords)
    for _ in range(3):
        scorer.sizes["half"] = 1
        scorer = jtmol.fast_scorer(peptide, None, sfxn)
        assert scorer.needs is not None
        assert_same(scorer, expected)
