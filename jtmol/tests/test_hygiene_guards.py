"""Tests of behaviours that no energy value shows."""

from __future__ import annotations

import collections
import sys
from concurrent.futures import ThreadPoolExecutor

import jax.numpy as jnp
import numpy as np
import pytest

from jtmol.score.common import count_pair

_PDB = "jtmol/tests/data/1ubq.pdb"


def test_bpl_cache_is_bounded_lru():
    from jtmol.score.common import count_pair as cp

    c = collections.OrderedDict()
    for i in range(3 * cp._CACHE_CAP):
        cp._cache_put(c, i, i)
    assert len(c) <= cp._CACHE_CAP, "cache is unbounded -> leaks [N,N] arrays"
    last = 3 * cp._CACHE_CAP - 1
    assert last in c and 0 not in c, "LRU should keep newest, evict oldest"


def test_cache_entry_keeps_its_owner_alive():
    # Python reuses an id once its object is collected, so an id-keyed entry
    # has to hold the object or a later pose stack can hit a dead one's entry.
    import gc
    import weakref

    from jtmol.score.common import count_pair as cp

    class Owner:
        pass

    owner = Owner()
    ref = weakref.ref(owner)
    c = collections.OrderedDict()
    cp._cache_put(c, id(owner), "topology", (owner,))
    del owner
    gc.collect()
    assert ref() is not None, "entry dropped its owner, so the id can be reused"
    assert cp._cache_get(c, id(ref())) == "topology"


def test_bonded_tables_are_not_those_of_a_palette_that_is_gone():
    """The bonded energies of one pose on permutations of its palette, each
    dropped before the next is made, so that a later palette can be given the
    address of an earlier one."""
    import gc

    import jtmol
    from jtmol.pose.packed_block_types import PackedBlockTypes

    pose = jtmol.pose_stack_from_pdb("jtmol/tests/data/pack_peptide.pdb")
    sfxn = jtmol.ScoreFunction(jtmol.beta2016_score_function().param_db)
    sfxn.set_weight(jtmol.ScoreType.cart_lengths, 1.0)
    sfxn.set_weight(jtmol.ScoreType.gen_torsions, 1.0)
    types = np.asarray(pose.block_type_ind)
    used = np.unique(types)
    everything = pose.packed_block_types.active_block_types

    def energy(k):
        order = np.roll(used, k)
        palette = PackedBlockTypes.from_restypes(
            pose.packed_block_types.chem_db, [everything[i] for i in order]
        )
        position = {t: i for i, t in enumerate(order)}
        own = np.vectorize(position.get)(types).astype(np.int32)
        on_palette = pose.replace(packed_block_types=palette, block_type_ind=jnp.asarray(own))
        state = sfxn.setup_for_pose_stack(on_palette)
        atoms = [
            np.asarray(s.length_atoms) for s in state.term_states if hasattr(s, "length_atoms")
        ]
        return float(sfxn(on_palette, state=state)[0]), np.sort(atoms[0].ravel())

    expected, atoms = energy(0)
    for k in range(1, 12):
        # what holds poses, and with them their palettes, in a long run passes on
        count_pair._POSE_INDEX_CACHE.clear()
        gc.collect()
        got, got_atoms = energy(k)
        np.testing.assert_array_equal(got_atoms, atoms)
        assert got == pytest.approx(expected, rel=1e-6)


def test_tables_by_id_keep_their_owners():
    """Owners that the caller drops at once: as long as an entry is kept under
    its address, no other owner can get that address."""
    from types import SimpleNamespace

    import attrs

    import jtmol
    from jtmol.score.genbonded.genbonded_energy_term import GenBondedEnergyTerm
    from jtmol.score.hbond.params import pair_tables

    db = jtmol.beta2016_score_function().param_db
    term = GenBondedEnergyTerm(db)
    addresses = set()
    for k in range(10):
        palette = SimpleNamespace(
            active_block_types=tuple(db.chemical.residues[k : k + 2]), chem_db=db.chemical
        )
        term._build_pbt_tables(palette)
        addresses.add(id(palette.active_block_types))
        del palette
    assert len(addresses) == 10

    addresses = set()
    for _ in range(10):
        chemical = attrs.evolve(db.chemical)
        pair_tables(db.scoring.hbond, chemical)
        addresses.add(id(chemical))
        del chemical
    assert len(addresses) == 10


def test_cached_tables_have_the_precision_they_are_asked_for_in():
    """Tables first made with x64 off are not those of a caller that has it on."""
    import attrs
    import jax

    import jtmol
    from jtmol.nonbonded import device_setup, full_score
    from jtmol.pack.rotamer_scoring import _state
    from jtmol.pose.packed_block_types import PackedBlockTypes
    from jtmol.score.hbond.params import pair_tables

    pose = jtmol.pose_stack_from_pdb("jtmol/tests/data/pack_peptide.pdb")
    sfxn = jtmol.ScoreFunction(jtmol.beta2016_score_function().param_db)
    sfxn.set_weight(jtmol.ScoreType.cart_lengths, 1.0)
    db, palette = sfxn.param_db, pose.packed_block_types
    # a database and a palette that nothing has used before
    chemical = attrs.evolve(palette.chem_db)
    palette = PackedBlockTypes.from_restypes(chemical, palette.active_block_types[:20])

    def made():
        engine = full_score._engine(sfxn)
        device_setup.plain_block_types(engine, palette)
        bonded = device_setup.rest_tables(engine, palette, [])["CartBondedEnergyTerm"]
        return (
            pair_tables(db.scoring.hbond, chemical)[1].AHdist_poly,
            device_setup.palette_tables(palette, db)["hb_ahdist"],
            _state(sfxn.terms[0], pose).length_params,
            bonded["length"]["inside"]["params"],
        )

    full_score._ENGINES.clear()
    with jax.enable_x64(False):
        assert {x.dtype for x in made()} == {np.dtype(np.float32)}
        energy = sfxn.jitted(pose)
    assert {x.dtype for x in made()} == {np.dtype(np.float64)}
    assert sfxn.jitted(pose) is not energy
    with jax.enable_x64(False):
        assert {x.dtype for x in made()} == {np.dtype(np.float32)}
        assert sfxn.jitted(pose) is energy
        with pytest.warns(UserWarning, match="jax_enable_x64"):
            pair_tables(db.scoring.hbond, attrs.evolve(chemical))


def test_setup_inside_a_trace_leaves_nothing_of_the_trace_behind():
    """A pose on a palette that nothing has scored before can be scored first
    under ``jit``, and the tables kept for it serve a second trace and an eager
    call."""
    import jax

    import jtmol

    pose = jtmol.pose_stack_from_pdb("jtmol/tests/data/pack_peptide.pdb")
    sfxn = jtmol.ScoreFunction(jtmol.beta2016_score_function().param_db)
    for name in ("fa_ljrep", "fa_elec", "hbond"):
        sfxn.set_weight(jtmol.ScoreType[name], 1.0)
    pbt = pose.packed_block_types
    palette = type(pbt).from_restypes(pbt.chem_db, pbt.active_block_types)
    pose = pose.replace(packed_block_types=palette)
    energy = lambda c: sfxn(pose, coords_override=c)
    first = jax.jit(lambda c: energy(c))(pose.coords)
    np.testing.assert_allclose(jax.jit(lambda c: energy(c))(pose.coords), first, rtol=1e-6)
    np.testing.assert_allclose(energy(pose.coords), first, rtol=1e-6)
    gradient = jax.grad(lambda c: sfxn(pose.replace(coords=c))[0])(pose.coords)
    np.testing.assert_allclose(gradient, sfxn.jitted_grad(pose)(pose.coords), rtol=1e-4, atol=1e-4)


def test_compiled_energies_follow_the_weights():
    import jtmol

    pose = jtmol.pose_stack_from_pdb("jtmol/tests/data/pack_peptide.pdb")
    sfxn = jtmol.ScoreFunction(jtmol.beta2016_score_function().param_db)
    sfxn.set_weight(jtmol.ScoreType.cart_lengths, 1.0)
    c = pose.coords
    energy, grad = sfxn.jitted(pose)(c), sfxn.jitted_grad(pose)(c)
    sfxn.jitted_value_and_grad(pose)
    sfxn.set_weight(jtmol.ScoreType.cart_lengths, 1.0)
    assert sfxn.jitted(pose) is sfxn.jitted(pose)
    sfxn.set_weight(jtmol.ScoreType.cart_lengths, 3.0)
    np.testing.assert_allclose(sfxn.jitted(pose)(c), 3 * energy, rtol=1e-5)
    np.testing.assert_allclose(sfxn.jitted_grad(pose)(c), 3 * grad, rtol=1e-5)
    np.testing.assert_allclose(sfxn.jitted_value_and_grad(pose)(c)[0], 3 * energy, rtol=1e-5)


def _on_threads(call, n=8):
    """``call(k)`` on ``n`` threads that take turns often."""
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(n) as pool:
            return list(pool.map(call, range(n)))
    finally:
        sys.setswitchinterval(interval)


def test_bounded_caches_keep_nothing_traced():
    import jax

    cache = collections.OrderedDict()
    jax.jit(lambda x: count_pair._cache_put(cache, 0, x) or x)(1.0)
    assert not cache


def test_bounded_caches_serve_threads_that_evict_each_others_entries(monkeypatch):
    from types import SimpleNamespace

    from jtmol.pack import rotamer_scoring

    monkeypatch.setattr(count_pair, "_CACHE_CAP", 2)
    cache = collections.OrderedDict()

    def churn(thread):
        for k in range(3000):
            key = (thread + k) % 5
            if count_pair._cache_get(cache, key) is None:
                count_pair._cache_put(cache, key, key)

    _on_threads(churn)

    monkeypatch.setattr(rotamer_scoring, "_STATES", {k: None for k in range(256)})
    terms = [
        SimpleNamespace(setup_for_pose_stack=lambda topo: topo, param_db=None) for _ in range(300)
    ]

    def states(thread):
        for k in range(2000):
            # every new term past 256 clears the states of the others
            assert rotamer_scoring._state(terms[(37 * thread + k) % 300], "topo") == "topo"

    _on_threads(states)


def test_check_finite_raises_not_masks():
    import jtmol

    sf = jtmol.beta2016_score_function()
    ps = jtmol.pose_stack_from_pdb(_PDB)
    bad = ps.coords.at[0, 10, 0].set(jnp.nan)
    # default: does NOT raise (zero host-sync cost), NaN propagates visibly
    r = sf(ps, coords_override=bad)
    assert not bool(jnp.all(jnp.isfinite(r)))
    # opt-in guard: RAISES at the source rather than masking to 0
    with pytest.raises(ValueError, match="non-finite"):
        sf(ps, coords_override=bad, check_finite=True)


def test_minimizer_refuses_neighbor_list_sfxn():
    import jtmol
    from jtmol.optimization.minimizers import run_cart_min

    sf = jtmol.beta2016_score_function(use_neighbor_list=True)
    ps = jtmol.pose_stack_from_pdb(_PDB)
    with pytest.raises(ValueError, match="neighbor"):
        run_cart_min(ps, sf, optimizer_kwargs={"max_iter": 1})
