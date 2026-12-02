"""Parity of the fast S2 nonbonded path against the generic substrate.

:func:`jtmol.nonbonded.fast.fast_nonbonded` computes what
:func:`jtmol.nonbonded.multipose.s2_energies` does: it sums the ljlk and elec
forces without a colliding scatter (custom_vjp) and evaluates lk_ball on the
bridge-split edge/water decomposition. The forward math is the same, so both
the per-channel energy and the weighted-total gradient must match the
substrate to float reduction order.

Runs at ``float64`` on CPU, with no GPU or tmol dependency. Timings are
in ``benchmarks/``; this file tests correctness only.
"""

from __future__ import annotations

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

# Official beta2016 nonbonded weights - signs matter for the gradient check
# (lk_ball_iso/bridge/bridge_uncpl are negative), so a channel-swapped bug that
# an unweighted sum would hide still shows up.
_WEIGHTS = {
    "fa_ljatr": 1.0,
    "fa_ljrep": 0.55,
    "fa_lk": 1.0,
    "fa_elec": 1.0,
    "lk_ball_iso": -0.38,
    "lk_ball": 0.92,
    "lk_bridge": -0.33,
    "lk_bridge_uncpl": -0.33,
    "hbond": 1.0,
}


def _fast(bundle):
    """``fn(coords_PN3, weights=None)``: :func:`fast_nonbonded` on the arrays
    of ``bundle``."""
    from functools import partial

    from jtmol.nonbonded.fast import fast_nonbonded, s2_arrays, s2_static

    return partial(fast_nonbonded(s2_static(bundle)), s2_arrays(bundle))


@pytest.fixture(scope="module")
def s2_setup(pdb_1ubq):
    """Build an S2 bundle (P=4 perturbed 1ubq) + fast/generic scorers."""
    import jtmol
    from jtmol.database import ParameterDatabase
    from jtmol.nonbonded.multipose import setup_s2, s2_energies
    from jtmol.score.score_types import ScoreType

    ps = jtmol.pose_stack_from_pdb(pdb_1ubq)
    db = ParameterDatabase.get_default()
    base = np.asarray(ps.coords[0], dtype=np.float64)
    rng = np.random.default_rng(0)
    coords = jnp.asarray(np.stack([base + rng.normal(size=base.shape) * 0.3 for _ in range(4)]))

    bundle = setup_s2(ps, np.asarray(coords), db)
    fast = _fast(bundle)
    weights = {getattr(ScoreType, k): w for k, w in _WEIGHTS.items()}
    return {
        "coords": coords,
        "ref_fn": lambda c: s2_energies(bundle, c),
        "fast_fn": fast,
        "channels": list(weights),
        "weights": weights,
    }


def test_fast_nonbonded_value_parity(s2_setup):
    """Every channel's per-pose energy matches the generic substrate."""
    ref = s2_setup["ref_fn"](s2_setup["coords"])
    got = s2_setup["fast_fn"](s2_setup["coords"])
    for st in s2_setup["channels"]:
        r, g = np.asarray(ref[st]), np.asarray(got[st])
        rel = float(np.abs(r - g).max() / (np.abs(r).max() + 1e-12))
        assert rel < 1e-6, f"{st.name} value parity failed: rel {rel:.2e}"


def test_fast_nonbonded_grad_parity(s2_setup):
    """The weighted-total gradient w.r.t. coords matches the generic substrate."""
    coords = s2_setup["coords"]
    weights = s2_setup["weights"]

    def total(fn, c):
        e = fn(c)
        return sum(jnp.sum(e[st]) * w for st, w in weights.items())

    gref = np.asarray(jax.grad(lambda c: total(s2_setup["ref_fn"], c))(coords))
    gfast = np.asarray(jax.grad(lambda c: total(s2_setup["fast_fn"], c))(coords))
    rel = float(np.abs(gref - gfast).max() / (np.abs(gref).max() + 1e-12))
    assert rel < 1e-4, f"weighted-total grad parity failed: rel {rel:.2e}"


@pytest.mark.parametrize("tables", [False, True])
def test_weighted_total_matches_the_generic_substrate(pdb_1ubq, monkeypatch, tables):
    """The weighted total of the pair channels has the value, the gradient
    and the Hessian-vector product of the generic substrate, and of its own
    channels, weighted channel by channel, with the incident table and with
    sorted segment sums. Its derivative with respect to a weight is the sum
    of that channel."""
    import jtmol
    import jtmol.score.common.take as take_module
    from jtmol.database import ParameterDatabase
    from jtmol.nonbonded.multipose import setup_s2, s2_energies
    from jtmol.score.score_types import ScoreType

    monkeypatch.setattr(take_module, "use_tables", lambda: tables)
    ps = jtmol.pose_stack_from_pdb(pdb_1ubq)
    base = np.asarray(ps.coords[0], dtype=np.float64)
    rng = np.random.default_rng(5)
    coords = jnp.asarray(np.stack([base + rng.normal(size=base.shape) * 0.2 for _ in range(2)]))
    bundle = setup_s2(ps, np.asarray(coords), ParameterDatabase.get_default())
    fast = _fast(bundle)
    channels = [getattr(ScoreType, k) for k in _WEIGHTS]
    w = jnp.asarray(list(_WEIGHTS.values()))
    v = jnp.asarray(rng.normal(size=coords.shape))

    total = lambda c, w=w: jnp.sum(fast(c, dict(zip(channels, w))))
    weighted = lambda fn: lambda c: sum(jnp.sum(fn(c)[st]) * w[k] for k, st in enumerate(channels))
    both = lambda f: jax.jit(lambda c: (f(c), *jax.jvp(jax.grad(f), (c,), (v,))))(coords)
    got = both(total)
    # The substrate differs from the fast path by 1e-8 of a value; the
    # channels of the fast path weighted one by one differ by rounding.
    for ref, rtols in (
        (both(weighted(lambda c: s2_energies(bundle, c))), (1e-6, 1e-5, 1e-5)),
        (both(weighted(fast)), (1e-12, 1e-9, 1e-9)),
    ):
        for x, y, rtol in zip(got, ref, rtols):
            scale = float(np.abs(np.asarray(y)).max())
            np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=0, atol=rtol * scale)

    per_channel = fast(coords)
    by_weight = jax.grad(lambda w: total(coords, w))(w)
    np.testing.assert_allclose(
        np.asarray(by_weight), [float(jnp.sum(per_channel[st])) for st in channels], rtol=1e-12
    )


def test_fast_scorer_matches_dense_score_function(pdb_1ubq, monkeypatch):
    """``jtmol.fast_scorer`` reproduces the dense total energy and gradient,
    whether its conformations go one to a call or all in one."""
    import jtmol
    from jtmol.nonbonded import full_score

    ps = jtmol.pose_stack_from_pdb(pdb_1ubq)
    sfxn = jtmol.beta2016_score_function()
    base = np.asarray(ps.coords, dtype=np.float64)
    rng = np.random.default_rng(1)
    coords = jnp.asarray(np.concatenate([base, base + rng.normal(size=base.shape) * 0.1]))

    scorer = jtmol.fast_scorer(ps, coords, sfxn)
    dense = [float(sfxn(ps, coords_override=coords[i : i + 1])[0]) for i in range(2)]
    np.testing.assert_allclose(np.asarray(scorer(coords)), dense, rtol=1e-6)

    _, grad = scorer.value_and_grad(coords)
    dense_grad = jax.grad(lambda c: jnp.sum(sfxn(ps, coords_override=c)))(coords[1:2])
    np.testing.assert_allclose(np.asarray(grad[1]), np.asarray(dense_grad[0]), rtol=1e-4, atol=1e-6)

    assert not scorer.is_stale(coords)
    assert scorer.is_stale(coords + 0.6), "0.6 Å exceeds skin / 2"

    # One thread makes one call of both conformations.
    monkeypatch.setattr(full_score, "_WORKERS", 1)
    np.testing.assert_allclose(np.asarray(scorer(coords)), dense, rtol=1e-6)
    _, together = scorer.value_and_grad(coords)
    # the gradient is float32
    np.testing.assert_allclose(np.asarray(together), np.asarray(grad), rtol=1e-4, atol=1e-5)


def test_fast_scorer_shares_compiled_code_in_one_size_cell(pdb_1ubq):
    """Two structures in one atom-count cell compile once and score correctly."""
    import jtmol
    from jtmol.nonbonded import full_score
    from jtmol.nonbonded.fast import s2_arrays
    from jtmol.nonbonded.multipose import setup_s2

    with open(pdb_1ubq) as fh:
        lines = fh.read().splitlines()
    # 1ubq without its last four residues: another topology, 58 atoms smaller.
    shorter = "\n".join(
        line for line in lines if not (line.startswith("ATOM") and int(line[22:26]) > 72)
    )
    poses = [jtmol.pose_stack_from_pdb(pdb_1ubq), jtmol.pose_stack_from_pdb(shorter)]
    sizes = [ps.coords.shape[1] for ps in poses]
    assert sizes[0] != sizes[1]
    assert full_score.bucket(sizes[0] + 5) == full_score.bucket(sizes[1] + 5)

    sfxn = jtmol.beta2016_score_function()
    engine = full_score._engine(sfxn)
    traces_before = engine.n_traces
    for ps in poses:
        coords = jnp.asarray(ps.coords, dtype=jnp.float64)
        scorer = jtmol.fast_scorer(ps, coords, sfxn)
        value, grad = scorer.value_and_grad(coords)
        dense = float(sfxn(ps, coords_override=coords)[0])
        np.testing.assert_allclose(float(value), dense, rtol=1e-6)
        assert grad.shape == coords.shape and bool(jnp.isfinite(grad).all())

        # Padding adds nothing: the gradient on the padding atoms is exactly
        # zero, and each pair channel equals the one from unpadded arrays.
        padded = scorer.pad(coords)
        _, full = engine.value_and_grad(*scorer.packed(), scorer.args[3], padded)
        assert not np.asarray(full[:, scorer.n_atoms :]).any()
        unpadded = s2_arrays(setup_s2(ps, np.asarray(coords), sfxn.param_db))
        exact = engine._pair_fn(engine.prepare(unpadded), coords)
        got = engine._pair_fn(scorer.prepared()[2], padded)
        for st, ref in exact.items():
            np.testing.assert_allclose(np.asarray(got[st]), np.asarray(ref), rtol=1e-10, atol=1e-10)

    # A list rebuilt after the atoms move reuses the compiled code too.
    moved = coords + 0.05
    scorer.rebuild(moved).value_and_grad(moved)
    # No trace at all where this cell was scored before: on a CPU a scorer
    # of several conformations runs the code of one.
    assert engine.n_traces - traces_before <= 1


def test_pair_list_count_pair_matches_the_dense_matrices(pdb_1ubq):
    """The per-pair bond separations equal the ``[N, N]`` matrices on every pair."""
    import jtmol
    from jtmol.database import ParameterDatabase
    from jtmol.score.common import count_pair
    from jtmol.score.elec.elec_energy_term import pair_bonded_path_length
    from jtmol.score.elec.params import palette_tables

    ps = jtmol.pose_stack_from_pdb(pdb_1ubq)
    pbt = ps.packed_block_types
    elec_db = ParameterDatabase.get_default().scoring.elec
    n = ps.coords.shape[1]
    i, j = np.divmod(np.arange(n * n), n)

    dense = np.asarray(count_pair.pairwise_bonded_path_length(ps, pbt))[0]
    np.testing.assert_array_equal(count_pair.bonded_path_length_at(ps, pbt, i, j), dense[i, j])

    dense = np.asarray(pair_bonded_path_length(ps, pbt, elec_db))[0]
    got = count_pair.bonded_path_length_direct_at(ps, pbt, *palette_tables(pbt, elec_db)[1:], i, j)
    np.testing.assert_array_equal(got, dense[i, j])


def test_bonded_pair_table_matches_the_per_pair_lookups(pdb_1ubq):
    """The table of bonded pairs gives every pair the separations of the
    per-pair lookups, including the pairs it leaves out."""
    import jtmol
    from jtmol.database import ParameterDatabase
    from jtmol.nonbonded.multipose import _bonded_pair_separations, _bonded_pair_table
    from jtmol.score.common import count_pair
    from jtmol.score.elec.params import palette_tables

    ps = jtmol.pose_stack_from_pdb(pdb_1ubq)
    pbt = ps.packed_block_types
    db = ParameterDatabase.get_default()
    rosetta_typed = db.scoring.genbonded.rosetta_typed
    n = ps.coords.shape[1]
    i, j = np.triu_indices(n, k=1)

    table = _bonded_pair_table(ps, pbt, db.scoring)
    assert 0 < table[0].size < i.size // 10, "the table holds the bonded pairs only"
    got = _bonded_pair_separations(table, i, j, n)

    lk = count_pair.bonded_path_length_at(ps, pbt, i, j)
    el = count_pair.bonded_path_length_direct_at(
        ps, pbt, *palette_tables(pbt, db.scoring.elec)[1:], i, j
    )
    np.testing.assert_array_equal(got[:, 0], lk)
    np.testing.assert_array_equal(
        got[:, 1], count_pair.ligand_count_pair_at(ps, pbt, rosetta_typed, lk, i, j)
    )
    np.testing.assert_array_equal(
        got[:, 2], count_pair.ligand_count_pair_at(ps, pbt, rosetta_typed, el, i, j)
    )


def test_energy_program_under_transformations(monkeypatch):
    """On a GPU a compiled energy carries a compiler option, which jax takes
    only outside other compiled functions: a call under a transformation of
    jax has to go without it."""
    from jtmol.nonbonded import full_score

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    program = full_score.energy_program(lambda n, x: (x**n).sum(), lambda n, x: x, static_argnums=0)
    monkeypatch.undo()
    f, x = lambda x: program(2, x), jnp.arange(3.0)
    assert float(f(x)) == float(jax.jit(f)(x)) == float(jax.jit(lambda y: f(x) + y)(0.0)) == 5.0
    for grad in (jax.grad(f)(x), jax.jit(jax.grad(f))(x), jax.vjp(f, x)[1](1.0)[0]):
        np.testing.assert_array_equal(grad, 2 * x)
    np.testing.assert_array_equal(jax.jvp(jax.grad(f), (x,), (x,))[1], 2 * x)
    np.testing.assert_array_equal(jax.vmap(f)(jnp.stack([x, x])), [5.0, 5.0])


@pytest.fixture(scope="module")
def peptide():
    import jtmol
    from pathlib import Path

    return jtmol.pose_stack_from_pdb(
        str(Path(jtmol.__file__).parent / "tests/data/pack_peptide.pdb")
    )


@pytest.fixture(scope="module")
def peptide_scorer(peptide):
    import jtmol

    coords = np.asarray(peptide.coords, dtype=np.float64)
    return jtmol.fast_scorer(peptide, coords), coords


def test_programs_take_coordinates_without_padding(peptide_scorer):
    """Coordinates without the padding atoms give the energy of the padded
    ones and its gradient without the rows of the padding atoms."""
    scorer, coords = peptide_scorer
    call = lambda name, c, *rest: getattr(scorer._engine, name)(
        *scorer.packed(), scorer.args[3], c, *rest
    )
    padded = np.asarray(scorer.pad(coords))
    assert padded.shape[1] > coords.shape[1]
    np.testing.assert_array_equal(call("energy", coords), call("energy", padded))
    value, grad = call("value_and_grad", coords)
    ref_value, ref_grad = call("value_and_grad", padded)
    assert grad.shape == coords.shape and float(value) == float(ref_value)
    np.testing.assert_array_equal(grad, np.asarray(ref_grad)[:, : coords.shape[1]])


def test_first_atom_count_of_a_layout_is_not_padded(peptide_scorer, monkeypatch):
    from jtmol import cache

    scorer, coords = peptide_scorer
    layout = scorer.packed()[0]
    device = jnp.asarray(coords)
    n, n_pad = coords.shape[1], scorer.pad(coords).shape[1]
    taken = lambda c: scorer._taken(c).shape[1]
    monkeypatch.setattr(scorer._engine, "first", {})
    assert taken(device) == n_pad  # a CPU pads without a compiled call
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert taken(device) == n and scorer._taken(device) is device
    host = scorer._taken(coords)
    assert host.shape[1] == n and not np.shares_memory(host, coords)
    assert taken(scorer.pad(coords)) == n_pad
    assert jax.eval_shape(scorer._taken, device).shape[1] == n_pad  # traced
    monkeypatch.setattr(cache, "_dir", "somewhere")
    assert taken(device) == n_pad  # processes share the padded program
    monkeypatch.setattr(cache, "_dir", None)
    monkeypatch.setitem(scorer._engine.first, layout, n + 1)
    assert taken(device) == n_pad  # another atom count was here first


def test_accelerator_form_matches_cpu_form(peptide_scorer, monkeypatch):
    """The energy as traced for an accelerator, with its gradient and its
    Hessian times a vector, against the form a CPU compiles."""
    scorer, coords = peptide_scorer
    x = jnp.asarray(scorer.pad(coords))
    energy = lambda c: scorer.energy_fn(*scorer.args, c).sum()
    direction = jnp.asarray(np.random.default_rng(0).normal(size=x.shape))

    def everything(c):
        (value, grad), (_, product) = jax.jvp(jax.value_and_grad(energy), (c,), (direction,))
        return value, grad, product

    ref = jax.jit(everything)(x)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    program = jax.jit(lambda c: everything(c))
    for got, want in zip(program(x), ref):
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6 * float(jnp.abs(want).max()))


def test_results_apart_from_the_temporaries(peptide_scorer, monkeypatch):
    """The form of a compiled gradient on a GPU, where its results are added
    to arrays made at the start of the program."""
    from jtmol.nonbonded import full_score

    scorer, coords = peptide_scorer
    args = (*scorer.packed(), scorer.args[3])
    total = lambda p, r, a, w, c: scorer.energy_fn(p, r, a, w, c).sum()
    value, grad = scorer._engine.value_and_grad(*args, coords)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    program = full_score._packed(jax.value_and_grad(total, argnums=4), lambda *_: None, summed=True)
    for c in (coords, np.asarray(scorer.pad(coords))):
        got_value, got_grad = program(*args, c)
        assert got_value.shape == value.shape and got_grad.shape == c.shape
        np.testing.assert_allclose(got_value, value, rtol=1e-6)
        np.testing.assert_allclose(got_grad[:, : grad.shape[1]], grad, atol=1e-4)


def test_calls_on_threads_run_under_the_settings_of_the_caller():
    """JAX keeps ``enable_x64`` and ``default_device`` per thread."""
    from jtmol.nonbonded import full_score

    device = jax.devices()[0]
    seen = lambda _: (jax.config.jax_enable_x64, jax.config.jax_default_device)
    run = lambda: set(full_score.side_by_side(seen, range(4), {}, lambda k: k))
    assert run() == {(True, None)}
    with jax.enable_x64(False), jax.default_device(device):
        assert run() == {(False, device)}


def test_conformations_on_threads_have_the_energy_of_one_alone(pdb_1ubq, monkeypatch):
    """With x64 on for this thread only. Without it the hydrogen-bond energy
    is another number."""
    import jtmol
    from jtmol.nonbonded import full_score

    monkeypatch.setattr(full_score, "_WORKERS", 2)
    pose = jtmol.pose_stack_from_pdb(pdb_1ubq)
    sfxn = jtmol.ScoreFunction(jtmol.beta2016_score_function().param_db)
    sfxn.set_weight(jtmol.ScoreType.hbond, 1.0)
    coords = np.asarray(pose.coords, np.float64)
    both = np.repeat(coords, 2, axis=0)
    jax.config.update("jax_enable_x64", False)
    try:
        with jax.enable_x64(True):
            alone = jtmol.fast_scorer(pose, coords, sfxn)(coords)
            energies = jtmol.fast_scorer(pose, both, sfxn)(both)
    finally:
        jax.config.update("jax_enable_x64", True)
    assert energies.dtype == alone.dtype == np.float64
    np.testing.assert_allclose(energies, np.repeat(alone, 2), rtol=1e-9)


def test_coordinates_of_another_shape_are_refused(peptide_scorer):
    """Another atom count would be scored with padding atoms for atoms."""
    scorer, coords = peptide_scorer
    n_pad = scorer.pad(coords).shape[1]
    wrong = [
        coords[:, :-1],
        np.concatenate([coords, np.zeros((1, 1, 3))], axis=1),
        np.zeros((1, n_pad + 3, 3)),
        coords[0],
        coords[:0],
    ]
    calls = (scorer, scorer.value_and_grad, scorer.value_grad_valid, scorer.pad, scorer.is_stale)
    for x in wrong:
        for call in calls:
            with pytest.raises(ValueError, match="the scorer was built for"):
                call(x)
    for x in wrong:
        with pytest.raises(ValueError, match="at least one conformation|was built for"):
            scorer.rebuild(x)
    with pytest.raises(ValueError, match="the scorer was built for"):
        jax.eval_shape(scorer, jnp.asarray(wrong[0]))


def test_a_list_is_not_called_valid_for_a_conformation_it_was_not_built_for(
    peptide_scorer, monkeypatch
):
    """On threads, where each takes its rows of the reference: more
    conformations than the list was built from, the last one far away."""
    from jtmol.nonbonded import full_score

    scorer, coords = peptide_scorer
    squeezed = coords.mean(axis=1) + 0.5 * (coords - coords.mean(axis=1))
    both = np.concatenate([coords, squeezed])
    monkeypatch.setattr(full_score, "_WORKERS", 2)
    energies, _, valid = scorer.value_grad_valid(both)
    assert not valid and energies.shape == (2,)
    assert scorer.is_stale(both) and not scorer.is_stale(np.repeat(coords, 2, axis=0))
    of_both = scorer.rebuild(np.repeat(coords, 2, axis=0))
    assert of_both.value_grad_valid(np.repeat(coords, 2, axis=0))[2]
    assert not of_both.value_grad_valid(both)[2]
    assert of_both.value_grad_valid(coords)[2]  # within range of both
    for test in (of_both.value_grad_valid, of_both.is_stale):
        with pytest.raises(ValueError, match="list was built from 2"):
            test(np.repeat(coords, 3, axis=0))
    np.testing.assert_allclose(of_both(np.repeat(coords, 3, axis=0)), np.repeat(energies[:1], 3))


def test_the_reference_does_not_change_with_the_array_it_was_given(peptide_scorer):
    """A CPU takes an aligned array without a copy."""
    scorer, coords = peptide_scorer
    room = np.zeros(coords.size + 64)
    at = next(k for k in range(64) if room[k:].ctypes.data % 64 == 0)
    given = room[at : at + coords.size].reshape(coords.shape)
    given[:] = coords
    rebuilt = scorer.rebuild(given)
    given += 5.0 * np.random.default_rng(0).normal(size=coords.shape)
    assert rebuilt.is_stale(given) and not rebuilt.is_stale(coords)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_coordinates_that_are_not_finite(peptide, peptide_scorer, value):
    """They are stale and no list is built there, whatever was built or scored
    before. The energy at a NaN is NaN."""
    import jtmol

    scorer, coords = peptide_scorer
    for atoms in (3, slice(None)):
        bad = coords.copy()
        bad[0, atoms, 0] = value
        assert scorer.is_stale(bad) and not scorer.value_grad_valid(bad)[2]
        if np.isnan(value):
            assert np.isnan(scorer(bad)).all() and np.isnan(scorer.value_and_grad(bad)[0])
        with pytest.raises(ValueError, match="not finite"):
            scorer.rebuild(bad)
        with pytest.raises(ValueError, match="not finite"):
            jtmol.fast_scorer(peptide, bad)


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_score_function_without_weights(peptide, peptide_scorer, backend, monkeypatch):
    import jtmol

    _, coords = peptide_scorer
    empty = jtmol.ScoreFunction(jtmol.beta2016_score_function().param_db)
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    made = jtmol.fast_scorer(peptide, coords, empty)
    assert float(made(coords)[0]) == 0.0
    value, grad = made.value_and_grad(jnp.asarray(coords))
    assert float(value) == 0.0 and grad.shape == coords.shape and not np.any(grad)


def test_sizes_a_scorer_cannot_have(peptide, peptide_scorer):
    import jtmol

    pose, (_, coords) = peptide, peptide_scorer
    with pytest.raises(ValueError, match="n_pad"):
        jtmol.fast_scorer(pose, coords, n_pad=coords.shape[1])
    none = pose.replace(coords=pose.coords[:, :0], block_type_ind=pose.block_type_ind[:, :0])
    with pytest.raises(ValueError, match="no atoms"):
        jtmol.fast_scorer(none)


def test_engines_are_asked_for_by_many_threads(monkeypatch):
    """More engines than are kept, asked for by threads that take turns often."""
    import sys
    from concurrent.futures import ThreadPoolExecutor

    import jtmol
    from jtmol.nonbonded import full_score

    db = jtmol.beta2016_score_function().param_db
    monkeypatch.setattr(full_score, "_ENGINES", {})

    def churn(thread):
        for i in range(200):
            sfxn = jtmol.ScoreFunction(db)
            sfxn.set_options({"none": (7 * thread + i) % 23})
            assert full_score._engine(sfxn).rest.options == sfxn.options

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(churn, range(8)))
    finally:
        sys.setswitchinterval(interval)
    assert len(full_score._ENGINES) == 8


def test_an_engine_is_bound_before_another_thread_uses_it(monkeypatch):
    import threading
    from types import SimpleNamespace

    import jtmol
    from jtmol.nonbonded import full_score

    engine = full_score._Engine(jtmol.ScoreFunction(jtmol.beta2016_score_function().param_db))
    started, go = threading.Event(), threading.Event()

    def slow(static):
        started.set()
        go.wait(10)

    monkeypatch.setattr(full_score, "fast_nonbonded_folded", slow)
    monkeypatch.setattr(full_score, "s2_static", lambda bundle: SimpleNamespace(lj_globals=0, kt=0))
    monkeypatch.setattr(full_score, "pair_types", lambda *_: None)
    made = SimpleNamespace(prepare=lambda arrays: arrays)
    monkeypatch.setattr(full_score, "fast_nonbonded", lambda static: made)
    first = threading.Thread(target=engine.bind, args=(None,))
    first.start()
    started.wait(10)
    seen = []
    second = threading.Thread(
        target=lambda: (engine.bind(None), seen.append(hasattr(engine, "pair_folded")))
    )
    second.start()
    second.join(0.2)
    go.set()
    first.join()
    second.join()
    assert seen == [True]


_IN_A_TRACE = """
import sys, jax, numpy as np
import jtmol

pose = jtmol.pose_stack_from_pdb(sys.argv[1])
x = pose.coords
calls = {
    "jit": lambda: jax.jit(lambda c: jtmol.fast_scorer(pose)(c))(x)[0],
    "grad": lambda: jax.grad(lambda c: jtmol.fast_scorer(pose)(c).sum())(x)[0, 0, 0],
    "eager": lambda: jtmol.fast_scorer(pose)(x)[0],
    "dense": lambda: jax.jit(lambda c: jtmol.beta2016_score_function()(pose, coords_override=c))(x)[0],
}
print(" ".join(repr(float(calls[name]())) for name in sys.argv[2:]))
"""


@pytest.mark.parametrize(
    "order", [("grad", "eager", "jit"), ("jit", "eager", "grad"), ("eager", "jit", "grad")]
)
def test_a_scorer_built_inside_a_trace(order, peptide_scorer):
    """In a fresh process, where the first use of jtmol is inside the trace,
    and after a call outside one: nothing traced is kept."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    import jtmol

    root = Path(jtmol.__file__).parent.parent
    pdb = root / "jtmol" / "tests" / "data" / "pack_peptide.pdb"
    env = {**os.environ, "PYTHONPATH": str(root)}
    out = subprocess.run(
        [sys.executable, "-c", _IN_A_TRACE, str(pdb), *order, "dense"],
        env=env, capture_output=True, text=True,
    )  # fmt: skip
    assert out.returncode == 0, out.stderr[-2000:]
    got = dict(zip(order, map(float, out.stdout.split())))
    scorer, coords = peptide_scorer
    energy, grad = scorer.value_and_grad(np.asarray(coords, np.float32))
    assert got["jit"] == pytest.approx(float(energy), rel=1e-5)
    assert got["eager"] == pytest.approx(float(energy), rel=1e-5)
    assert got["grad"] == pytest.approx(float(grad[0, 0, 0]), rel=1e-4, abs=1e-4)


def test_a_list_is_not_built_from_traced_coordinates(peptide, peptide_scorer):
    import jtmol

    scorer, coords = peptide_scorer
    with pytest.raises(ValueError, match="outside jit"):
        jax.jit(lambda c: jtmol.fast_scorer(peptide, c)(c))(coords)
    with pytest.raises(ValueError, match="outside jit"):
        jax.grad(lambda c: scorer.rebuild(c)(c).sum())(coords)
