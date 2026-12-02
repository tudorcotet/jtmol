"""Gathers with a table transpose (`jtmol.score.common.take`).

The tables are built off the CPU only, so these tests switch them on by hand
and hold each user of them equal to its plain-gather form.
"""

from __future__ import annotations

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from jtmol.score.common import take as take_module  # noqa: E402
from jtmol.score.common.take import take, take_arrays  # noqa: E402

N_RESIDUES = 12


@pytest.mark.parametrize(
    "n, idx_shape, trailing, compact",
    [
        (50, (400,), (3,), True),
        (50, (30, 3), (4, 3), True),
        (7, (0,), (3,), True),
        (50, (30, 3), (3,), False),
    ],
)
def test_take_gradient_matches_plain_gather(n, idx_shape, trailing, compact):
    """``take`` reads like ``x[idx]`` and its VJP equals plain autodiff."""
    rng = np.random.default_rng(0)
    idx = rng.integers(0, max(n // 3, 1), size=idx_shape)  # most rows are never read
    x = jnp.asarray(rng.normal(size=(n,) + trailing))
    w = jnp.asarray(rng.normal(size=idx_shape + trailing))
    t = jax.tree.map(jnp.asarray, take_arrays(idx, n, tables=True, compact=compact))
    assert "tab" in t and ("back" in t) == compact

    np.testing.assert_array_equal(np.asarray(take(x, t)), np.asarray(x[idx]))
    got = jax.grad(lambda x: jnp.sum(take(x, t) ** 2 * w))(x)
    ref = jax.grad(lambda x: jnp.sum(x[idx] ** 2 * w))(x)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-12, atol=1e-12)
    batched = jax.vmap(jax.grad(lambda x: jnp.sum(take(x, t) ** 2 * w)))(jnp.stack([x, 2 * x]))
    np.testing.assert_allclose(np.asarray(batched[1]), 2 * np.asarray(ref), rtol=1e-12, atol=1e-12)


def test_take_table_leaves_out_list_padding_and_pads_to_the_cap():
    """Entries past ``n_valid`` carry no cotangent, so the table skips them."""
    rng = np.random.default_rng(1)
    n, n_valid = 40, 300
    idx = np.concatenate([rng.integers(0, 20, size=n_valid), np.full(100, 39)])
    w = jnp.asarray(np.concatenate([rng.normal(size=(n_valid, 3)), np.zeros((100, 3))]))
    x = jnp.asarray(rng.normal(size=(n, 3)))
    t = take_arrays(idx, n, n_valid, cap=lambda what, count: count + 5, tables=True)
    exact = take_arrays(idx, n, n_valid, tables=True)
    assert t["tab"].shape == tuple(s + 5 for s in exact["tab"].shape)
    assert exact["tab"].shape[1] < 100, "the 100 padding entries would make one row that wide"
    t = jax.tree.map(jnp.asarray, t)
    got = jax.grad(lambda x: jnp.sum(take(x, t) ** 2 * w))(x)
    ref = jax.grad(lambda x: jnp.sum(x[idx] ** 2 * w))(x)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-12, atol=1e-12)


@pytest.fixture(scope="module")
def pose(pdb_1ubq, tmp_path_factory):
    import jtmol

    path = tmp_path_factory.mktemp("take") / "head.pdb"
    with open(pdb_1ubq) as f:
        head = [line for line in f if line.startswith("ATOM") and int(line[22:26]) <= N_RESIDUES]
    path.write_text("".join(head))
    return jtmol.pose_stack_from_pdb(str(path))


def test_cartbonded_with_tables_equals_plain_gathers(pose, monkeypatch):
    import jtmol
    from jtmol.score.cartbonded.cartbonded_energy_term import CartBondedEnergyTerm

    term = CartBondedEnergyTerm(jtmol.beta2016_score_function().param_db)
    coords = jnp.asarray(pose.coords, dtype=jnp.float64)
    plain = term.setup_for_pose_stack(pose)
    monkeypatch.setattr(take_module, "use_tables", lambda: True)
    tabled = term.setup_for_pose_stack(pose)
    assert plain.length_tab is None and tabled.length_tab is not None

    def total(state, c):
        return sum(jnp.sum(v) for v in term(pose, state, coords_override=c).values())

    for st, value in term(pose, tabled, coords_override=coords).items():
        ref = term(pose, plain, coords_override=coords)[st]
        np.testing.assert_allclose(np.asarray(value), np.asarray(ref), rtol=1e-12)
    got = jax.grad(lambda c: total(tabled, c))(coords)
    ref = jax.grad(lambda c: total(plain, c))(coords)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-9, atol=1e-9)


def test_fast_scorer_with_tables_equals_plain_gathers(pose, monkeypatch):
    """Both with shared padded shapes and with exact ones."""
    import jtmol

    sfxn = jtmol.beta2016_score_function()
    base = np.asarray(pose.coords, dtype=np.float64)
    rng = np.random.default_rng(2)
    coords = jnp.asarray(np.concatenate([base, base + rng.normal(size=base.shape) * 0.1]))
    value, grad = jtmol.fast_scorer(pose, coords, sfxn).value_and_grad(coords)

    monkeypatch.setattr(take_module, "use_tables", lambda: True)
    for exact_shapes in (False, True):
        scorer = jtmol.fast_scorer(pose, coords, sfxn, exact_shapes=exact_shapes)
        lj = scorer.args[2]["lj"]
        assert "idx" in lj and "back" in lj and "ei" not in lj and "ip" not in lj
        assert "back" in scorer.args[2]["lk"]["A"] and "back" in scorer.args[2]["lk"]["B"]
        assert "tab" in scorer.args[2]["hb"]["atoms"]
        got_value, got_grad = scorer.value_and_grad(coords)
        # The parameters are float32 whatever the coordinates are, and without
        # tables the constants made of them are too.
        np.testing.assert_allclose(float(got_value), float(value), rtol=1e-8)
        np.testing.assert_allclose(np.asarray(got_grad), np.asarray(grad), rtol=1e-6, atol=1e-5)


def test_padding_adds_exactly_zero_through_the_tables(pose, monkeypatch):
    """Padding entries of the rows have weight zero and the tables leave out
    those of the other lists. That is exact only if they carry no cotangent,
    so the padded scorer must give the padding atoms a gradient of exactly
    zero and each pair channel the energy and the gradient of the unpadded
    lists."""
    import jtmol

    monkeypatch.setattr(take_module, "use_tables", lambda: True)
    sfxn = jtmol.beta2016_score_function()
    coords = jnp.asarray(pose.coords, dtype=jnp.float64)
    scorer = jtmol.fast_scorer(pose, coords, sfxn)
    exact = jtmol.fast_scorer(pose, coords, sfxn, exact_shapes=True)
    engine, n = scorer._engine, scorer.n_atoms
    padded = scorer.pad(coords)
    assert padded.shape[1] > n
    assert scorer.args[2]["lj"]["idx"].shape[0] > exact.args[2]["lj"]["idx"].shape[0]

    _, full = engine.value_and_grad(*scorer.packed(), scorer.args[3], padded)
    assert not np.asarray(full[:, n:]).any()

    got = jax.jacobian(lambda c: jnp.stack(list(engine._pair_fn(scorer.args[2], c).values())))(
        padded
    )
    ref = jax.jacobian(lambda c: jnp.stack(list(engine._pair_fn(exact.args[2], c).values())))(
        coords
    )
    assert not np.asarray(got[..., n:, :]).any()
    np.testing.assert_allclose(np.asarray(got[..., :n, :]), np.asarray(ref), rtol=1e-9, atol=1e-9)
    for st, value in engine._pair_fn(exact.args[2], coords).items():
        np.testing.assert_allclose(
            np.asarray(engine._pair_fn(scorer.args[2], padded)[st]), np.asarray(value), rtol=1e-12
        )

    # Forward over reverse goes through the table sums as through the lists.
    v = jnp.asarray(np.random.default_rng(3).normal(size=coords.shape))
    total = lambda s, c: jnp.sum(s._engine.energy_fn(*s.args, c))
    got = jax.jvp(
        jax.grad(lambda c: total(scorer, c)), (padded,), (scorer.pad(v) * (padded < 500),)
    )[1]
    ref = jax.jvp(jax.grad(lambda c: total(exact, c)), (coords,), (v,))[1]
    np.testing.assert_allclose(np.asarray(got[:, :n]), np.asarray(ref), rtol=1e-8, atol=1e-8)
