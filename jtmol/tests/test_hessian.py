"""Hessian normal-mode selection (`jtmol.analysis.hessian`).

B-factors / entropy are built from the **soft** low-frequency internal
modes, not the stiff end. The ``λ > 1e-3·λ_max`` cutoff of `stiff_modes`
sits *above* every soft mode (λ_max is a stiff bond stretch), so it keeps
the stiff end, which carries almost none of the B-factor signal.

Uses a synthetic Hessian with a known spectrum so the selection is
checked deterministically in milliseconds.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

from jtmol.analysis.hessian import (  # noqa: E402
    bfactors,
    soft_modes,
    stiff_modes,
    vibrational_entropy,
)

# Known spectrum: 2 negative (saddle), 6 near-zero rigid-body, 4 soft
# physical, 3 stiff. n=15 (divisible by 3 for the B-factor reshape).
_NEG = [-1.0, -0.05]
_RIGID = [1e-6, 2e-6, 3e-6, 4e-6, 5e-6, 6e-6]
_SOFT = [0.1, 0.3, 0.7, 1.5]
_STIFF = [50.0, 200.0, 1000.0]
_SPECTRUM = np.array(_NEG + _RIGID + _SOFT + _STIFF)


def _synthetic_hessian() -> np.ndarray:
    """H = Q diag(spectrum) Qᵀ with a fixed (deterministic) rotation Q."""
    n = _SPECTRUM.size
    a = np.cos(np.outer(np.arange(1, n + 1), np.arange(1, n + 1)))  # full rank
    q, _ = np.linalg.qr(a)
    return (q * _SPECTRUM) @ q.T


def test_soft_modes_drops_rigid_and_negative() -> None:
    e, v = soft_modes(_synthetic_hessian())
    e = np.asarray(e)
    # 15 modes - 2 negative - 6 rigid-body = 7 kept (soft + stiff), soft-first.
    assert e.size == len(_SOFT) + len(_STIFF)
    assert np.all(e > 1e-8), "kept a negative / rigid mode"
    assert np.all(np.diff(e) >= 0), "not softest-first"
    assert np.allclose(np.sort(e), _SOFT + _STIFF, rtol=1e-6, atol=1e-6)
    assert np.asarray(v).shape == (15, 7)


def test_soft_modes_k_takes_softest() -> None:
    e, _ = soft_modes(_synthetic_hessian(), k=3)
    assert np.allclose(np.sort(np.asarray(e)), _SOFT[:3], rtol=1e-6, atol=1e-6)


def test_stiff_modes_keep_wrong_end() -> None:
    # The stiff cutoff λ>1e-3·λ_max = 1.0 keeps only λ>=1.0 and EXCLUDES the
    # soft modes that carry the B-factor signal.
    e, _ = stiff_modes(_synthetic_hessian())
    e = np.asarray(e)
    assert e.min() >= 1.0
    assert not np.any(e < 1.0), "stiff_modes leaked a soft mode"
    # the softest physical mode (0.1) must be absent
    assert not np.any(np.isclose(e, 0.1))


def test_bfactors_finite_and_positive() -> None:
    b = np.asarray(bfactors(_synthetic_hessian()))
    assert b.shape == (5,)  # M = 15 // 3
    assert np.all(np.isfinite(b)) and np.all(b > 0)


def test_soft_modes_dominate_bfactors() -> None:
    # The stiff modes (λ>=50) contribute ~1/λ ≈ 0 next to the soft modes'
    # 1/0.1: dropping them barely moves the B-factors, i.e. the soft end
    # carries essentially all the fluctuation signal.
    h = _synthetic_hessian()
    b_soft = np.asarray(bfactors(h, k=len(_SOFT))).mean()  # 4 soft only
    b_all = np.asarray(bfactors(h)).mean()  # soft + stiff
    assert abs(b_soft - b_all) / b_all < 0.05


def test_vibrational_entropy_finite() -> None:
    s = float(vibrational_entropy(_synthetic_hessian()))
    assert np.isfinite(s)


def test_neighbor_list_hessian_matches_dense() -> None:
    """The neighbour-list Hessian equals the one from the dense score function.

    The dense path differentiates every pair with plain autodiff, so this also
    checks the second derivative through the ``custom_vjp`` of the list
    engine's LJ/LK/elec backward. Residues 1-8 of 1ubq are an extended strand,
    so most pairs lie beyond the cutoff and are absent from the list.
    """
    import os
    import tempfile

    import jtmol
    from jtmol.analysis.hessian import energy_hessian

    pdb = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "1ubq.pdb")
    with open(pdb) as f:
        atoms = [ln for ln in f if ln.startswith("ATOM") and int(ln[22:26]) <= 8]
    with tempfile.TemporaryDirectory() as tmp:
        frag = os.path.join(tmp, "frag.pdb")
        with open(frag, "w") as f:
            f.writelines(atoms)
        ps = jtmol.pose_stack_from_pdb(frag)
    sfxn = jtmol.beta2016_score_function()

    h_list, idx_list = energy_hessian(sfxn, ps)
    h_dense, idx_dense = energy_hessian(sfxn, ps, neighbor_list=False)
    h_list, h_dense = np.asarray(h_list), np.asarray(h_dense)

    assert np.array_equal(np.asarray(idx_list), np.asarray(idx_dense))
    assert h_list.shape == h_dense.shape == (3 * idx_list.shape[0],) * 2
    # The LK channels hold float32 per-atom parameters, which leaves the two
    # paths about 1e-7 apart in those channels in energy, gradient and Hessian
    # alike. The other channels agree to 1e-15.
    rel = np.linalg.norm(h_list - h_dense) / np.linalg.norm(h_dense)
    assert rel < 1e-6, f"list vs dense Hessian: relative Frobenius {rel:.2e}"

    # A Hessian at another point reuses the compiled product.
    from jtmol.nonbonded import full_score

    engine = full_score._engine(sfxn)
    traces = engine.n_traces
    moved = np.asarray(ps.coords) + 0.01 * np.random.default_rng(0).normal(size=ps.coords.shape)
    h_moved, _ = energy_hessian(sfxn, ps, coords=moved)
    assert engine.n_traces == traces
    assert not np.allclose(np.asarray(h_moved), h_list)
