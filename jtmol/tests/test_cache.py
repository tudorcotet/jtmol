"""The on-disk caches of :mod:`jtmol.cache`."""

import functools
import gc
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from unittest import mock

import jax
import numpy as np
import pytest

import jtmol
from jtmol import cache

# Scores a structure through fast_scorer and reports how many compilations JAX
# looked up in its persistent cache, how many it found there, and how often
# the scoring database was parsed from its files.
_SCRIPT = """
import json, sys
from jax import monitoring

n = {"requests": 0, "hits": 0, "parsed": 0}

def on_event(event, **kwargs):
    n["requests"] += event == "/jax/compilation_cache/compile_requests_use_cache"
    n["hits"] += event == "/jax/compilation_cache/cache_hits"

monitoring.register_event_listener(on_event)

import jtmol
from jtmol.database.scoring import ScoringDatabase

parse = ScoringDatabase.from_file.__func__

def counted(cls, path):
    n["parsed"] += 1
    return parse(cls, path)

ScoringDatabase.from_file = classmethod(counted)

import numpy as np

exec(sys.argv[3])
pose = jtmol.pose_stack_from_pdb(sys.argv[1])
coords = np.asarray(pose.coords, dtype=sys.argv[2])
scorer = jtmol.fast_scorer(pose, coords)
energy, grad = scorer.value_and_grad(coords)
n["traced"] = scorer._engine.n_traces
n["committed"] = bool(energy.committed or grad.committed)
if sys.argv[4:]:
    import jax
    c = jax.numpy.asarray(coords)
    by_jax = jax.grad(lambda c: scorer(c)[0])(c)
    each = jax.vmap(lambda c: scorer(c)[0])(jax.numpy.stack([c, c + 0.01]))
    n["transformed"] = float(abs(by_jax - grad).max()), float(abs(each[0] - energy))
print(json.dumps({**n, "energy": float(energy), "grad": float(abs(grad).sum())}))
"""


def _score_in_new_process(
    cache_dir: Path, dtype: str = "float32", before: str = "", *more: str
) -> dict:
    root = Path(jtmol.__file__).parents[1]
    env = {**os.environ, "PYTHONPATH": str(root), "JTMOL_COMPILE_CACHE": str(cache_dir)}
    pdb = root / "jtmol" / "tests" / "data" / "pack_peptide.pdb"
    out = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(pdb), dtype, before, *more],
        env=env, capture_output=True, text=True,
    )  # fmt: skip
    assert out.returncode == 0, out.stderr
    return {**json.loads(out.stdout.splitlines()[-1]), "stderr": out.stderr}


def test_second_process_compiles_and_parses_nothing(tmp_path):
    from jax._src import compilation_cache

    cold = _score_in_new_process(tmp_path)
    assert cold["hits"] < cold["requests"]
    assert cold["parsed"] == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["programs", "tables", "xla"]
    assert cold["traced"] == 1
    where = str(cache._PACKAGE.parent).encode()
    for entry in tmp_path.glob("*/*"):
        blob = entry.read_bytes()
        if entry.parent.name == "xla":
            blob = compilation_cache.decompress_executable(pickle.loads(blob[64:]))
        assert where not in blob, entry

    warm = _score_in_new_process(tmp_path)
    assert warm["requests"] > 0
    assert warm["hits"] == warm["requests"]
    assert warm["parsed"] == 0
    # The program is read back as traced, and its results are as free to move
    # between devices as those of a traced one.
    assert warm["traced"] == 0
    assert not (cold["committed"] or warm["committed"])
    assert warm["energy"] == pytest.approx(cold["energy"], rel=1e-6)
    assert warm["grad"] == pytest.approx(cold["grad"], rel=1e-6)

    single = set((tmp_path / "xla").iterdir())
    # A transformed call differentiates and maps the program as if traced.
    again = _score_in_new_process(tmp_path, "float32", "", "transformed")
    assert max(again["transformed"]) < 1e-3

    # Another dtype is another program: it is compiled, not read back.
    double = _score_in_new_process(tmp_path, "float64")
    assert double["hits"] < double["requests"]
    assert double["energy"] == pytest.approx(cold["energy"], rel=1e-5)

    # Damaged entries are built again from the sources and replaced: a
    # database with a flipped bit, an executable and a trace cut short.
    (entry,) = (tmp_path / "tables").glob("scoring-*.pkl")
    blob = bytearray(entry.read_bytes())
    blob[len(blob) // 2] ^= 0xFF
    entry.write_bytes(blob)
    executable = max(single, key=lambda p: p.stat().st_size)
    executable.write_bytes(executable.read_bytes()[:-100])
    for program in (tmp_path / "programs").iterdir():
        program.write_bytes(program.read_bytes()[:-100])
    repaired = _score_in_new_process(tmp_path)
    assert repaired["parsed"] == 1
    assert repaired["requests"] - repaired["hits"] == 1 and repaired["traced"] == 1
    assert "damaged jtmol cache entry" in repaired["stderr"]
    assert repaired["energy"] == pytest.approx(cold["energy"], rel=1e-6)
    assert repaired["grad"] == pytest.approx(cold["grad"], rel=1e-6)
    again = _score_in_new_process(tmp_path)
    assert again["parsed"] == 0 and again["hits"] == again["requests"]
    assert "damaged" not in again["stderr"]


def test_changed_process_traces_again(tmp_path):
    """A stored trace is not used for a program the process has changed."""
    base = _score_in_new_process(tmp_path)
    assert _score_in_new_process(tmp_path)["traced"] == 0
    changed = {
        # another database, read from the files and changed afterwards
        "import attr; from jtmol.database import ParameterDatabase as P; db = P.get_default(); "
        "s = db.scoring; g = attr.evolve(s.elec.global_parameters, elec_sigmoidal_die_D=60.0); "
        "db.scoring = attr.evolve(s, elec=attr.evolve(s.elec, global_parameters=g))": True,
        # a function of the caller in place of one of jtmol, and a method
        "import jtmol.nonbonded.bonded as b; f = b.bond_length_E; "
        "b.bond_length_E = lambda *a: 2.0 * f(*a)": True,
        "import functools, jtmol.nonbonded.bonded as b; f = b.bond_length_E; "
        "b.bond_length_E = functools.wraps(f)(lambda *a: 2.0 * f(*a))": True,
        "import jtmol.nonbonded.full_score as fs; fs._Engine.describe = lambda *a: 'mine'": False,
        # a constant of a module of jtmol
        "import jtmol.nonbonded.multipose as m; m._FULL_CUTOFF = m._FULL_CUTOFF + 1e-9": False,
    }
    for before, moves in changed.items():
        out = _score_in_new_process(tmp_path, before=before)
        assert out["traced"] == 1, before
        assert moves == (abs(out["energy"] - base["energy"]) > 1e-3), before


class _Callable:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args):
        return 2.0 * self.fn(*args)


def test_what_a_caller_puts_into_a_module_is_seen(monkeypatch):
    from jtmol.nonbonded import bonded, fast, full_score
    from jtmol.score.common import geom, take
    from jtmol.score.ljlk.ljlk_energy_term import LJLKEnergyTerm

    usual = cache._runtime_digest()
    assert usual is not None and usual == cache._runtime_digest()
    f = bonded.bond_length_E
    angle = geom.dihedral_angle.fun
    other_rule = jax.custom_jvp(angle)
    other_rule.defjvp(lambda primals, tangents: (angle(*primals), 0.0))
    foreign = [
        (bonded, "bond_length_E", functools.wraps(f)(lambda *a: 2.0 * f(*a))),
        (bonded, "bond_length_E", functools.partial(f, scale=2.0)),
        (bonded, "bond_length_E", mock.MagicMock(side_effect=f)),
        (bonded, "bond_length_E", _Callable(f)),
        (bonded, "bond_length_E", jax.jit(lambda *a: 2.0 * f(*a))),
        (bonded, "bond_length_E", jax.jit(functools.wraps(f)(lambda *a: 2.0 * f(*a)))),
        (bonded, "bond_length_E", jax.vmap(f)),
        (bonded, "bond_length_E", functools.lru_cache(lambda *a: 2.0 * f(*a))),
        (bonded, "dihedral_angle", other_rule),
        (bonded, "jnp", mock.MagicMock()),
        (full_score, "_Engine", _Callable),
        (LJLKEnergyTerm, "__init__", functools.wraps(LJLKEnergyTerm.__init__)(lambda *a: None)),
        (LJLKEnergyTerm, "soft", property(lambda self: True)),
        (fast.S2Static, "__repr__", functools.wraps(fast.S2Static.__repr__)(lambda self: "")),
    ]
    for owner, name, value in foreign:
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, value, raising=False)
            assert cache._runtime_digest() is None, (name, value)
    # What functions remember between calls is no part of them.
    with monkeypatch.context() as patch:
        for found in ({}, {"a key": object()}, {1: "a value"}):
            patch.setattr(full_score, "_ENGINES", found)
            assert cache._runtime_digest() == usual
    # Objects of jtmol in other places, and constants, have names of their own.
    for owner, name, value in (
        (bonded, "bond_length_E", bonded.bond_angle_E),
        (take, "IN_RANGE", {**take.IN_RANGE, "mode": "clip"}),
        (f, "__defaults__", (5.0,)),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, value)
            assert cache._runtime_digest() not in (usual, None), name
    assert cache._runtime_digest() == usual


_EDITED = """
import os, sys, jtmol
before, after, folder = sys.argv[1:]
exec(before)
assert os.path.realpath(jtmol.__file__).startswith(os.getcwd())
with open(os.path.join(os.path.dirname(jtmol.__file__), "score", "cartbonded", "potentials.py"), "a") as f:
    f.write("# edited")
exec(after)
from jtmol import cache
cache.enable_compile_cache(folder)
assert cache._runtime_digest() is None
assert cache.load_or_build("edited", cache._PACKAGE / "database", lambda: "built", str) == "built"
assert not os.listdir(os.path.join(folder, "tables"))
"""


def test_source_that_is_edited_during_a_process(tmp_path):
    """The process uses no entry of the caches, whichever part it had imported."""
    package = cache._PACKAGE
    ignore = shutil.ignore_patterns("tests", "__pycache__")
    for k, before in enumerate(("import jtmol.cache", "import jtmol.types")):
        root = tmp_path / str(k)
        shutil.copytree(package, root / "jtmol", ignore=ignore)
        env = {**os.environ, "PYTHONPATH": str(root), "JTMOL_COMPILE_CACHE": ""}
        out = subprocess.run(
            [sys.executable, "-c", _EDITED, before, "import jtmol.score", str(root / "cache")],
            env=env, cwd=root, capture_output=True, text=True,
        )  # fmt: skip
        assert out.returncode == 0, out.stderr
        assert "files of jtmol changed" in out.stderr


def test_unusable_directory_leaves_the_caches_off(tmp_path):
    before = cache._dir, jax.config.jax_compilation_cache_dir
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    (tmp_path / "file").write_text("")
    for path in (shared, shared / "a" / "below", tmp_path / "file" / "below"):
        with pytest.warns(UserWarning, match="caches stay off"):
            assert cache.enable_compile_cache(path) is None
        assert (cache._dir, jax.config.jax_compilation_cache_dir) == before
        shutil.rmtree(shared / "a", ignore_errors=True)
    assert list(shared.iterdir()) == []

    # A process told to use such a directory scores without a cache.
    off = _score_in_new_process(shared)
    assert off["hits"] == 0 and off["parsed"] == 1
    assert np.isfinite(off["energy"])
    assert "caches stay off" in off["stderr"]
    assert list(shared.iterdir()) == []


def test_store_checks_replaces_and_prunes(tmp_path, monkeypatch):
    from jax._src import compilation_cache

    try:
        cache._install_store(tmp_path)
        store = compilation_cache._cache
        store.put("a", b"first")
        assert store.get("a") == b"first" and store.get("b") is None
        (entry,) = tmp_path.iterdir()
        entry.write_bytes(entry.read_bytes()[:-1])
        with pytest.warns(UserWarning, match="damaged"):
            assert store.get("a") is None
        store.put("a", b"second")
        assert store.get("a") == b"second"
        # A write that fails is a warning, and the entry stays as it was.
        monkeypatch.setattr(
            cache.os, "replace", lambda *_: (_ for _ in ()).throw(OSError(28, "full"))
        )
        with pytest.warns(UserWarning, match="could not write"):
            store.put("a", b"third")
        monkeypatch.undo()
        assert store.get("a") == b"second"
        assert [p.name for p in tmp_path.iterdir()] == ["a.pkl"]

        # Above the limit, the entries read longest ago go first.
        store.put("b", b"x" * 1000)
        store.put("c", b"x" * 1000)
        os.utime(tmp_path / "a.pkl", (1, 1))
        os.utime(tmp_path / "b.pkl", (2, 2))
        store.get("a")
        monkeypatch.setattr(cache, "MAX_XLA_BYTES", 1500)
        cache._install_store(tmp_path)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.pkl", "c.pkl"]
    finally:
        compilation_cache.reset_cache()


class _Table(dict):
    pass


def _entry(key, value):
    payload = pickle.dumps(value)
    return key + hashlib.sha256(payload).digest() + payload


def test_directories_are_private(tmp_path, monkeypatch):
    mask = os.umask(0)
    try:
        assert cache._unusable(tmp_path / "a" / "b" / "c") is None
    finally:
        os.umask(mask)
    for folder in ("a", "a/b", "a/b/c"):
        assert (tmp_path / folder).stat().st_mode & 0o777 == 0o700
    (tmp_path / "a").chmod(0o1777)  # each may only delete what is their own there
    assert cache._unusable(tmp_path / "a" / "b" / "c") is None
    (tmp_path / "a").chmod(0o770)
    assert str(tmp_path / "a") in cache._unusable(tmp_path / "a" / "b" / "c")

    # An entry is checked when it is read.
    key = bytes(32)
    path = tmp_path / "entry.pkl"
    cache._write(path, key, "value")
    assert cache._read(path, key, bool) == "value"
    path.chmod(0o666)
    with pytest.warns(UserWarning, match="others can write"):
        assert cache._read(path, key, bool) is None
    path.chmod(0o600)
    tmp_path.chmod(0o777)
    with pytest.warns(UserWarning, match="others can write"):
        assert cache._read(path, key, bool) is None
    tmp_path.chmod(0o700)
    user = os.geteuid()
    monkeypatch.setattr(os, "geteuid", lambda: user + 1)
    with pytest.warns(UserWarning, match="belongs to another user"):
        assert cache._read(path, key, bool) is None


def test_zero_means_off(tmp_path):
    root = Path(jtmol.__file__).parents[1]
    env = {**os.environ, "PYTHONPATH": str(root), "JTMOL_COMPILE_CACHE": "0"}
    code = "import jtmol; from jtmol import cache; "
    code += "print(cache._dir, jtmol.enable_compile_cache(), cache._dir)"
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, cwd=tmp_path, capture_output=True, text=True
    )
    assert out.stdout.split() == ["None"] * 3, out.stderr
    assert list(tmp_path.iterdir()) == []


def test_program_of_another_type_is_traced_again(tmp_path, monkeypatch):
    (tmp_path / "programs").mkdir()
    monkeypatch.setattr(cache, "_dir", tmp_path)
    n_calls = []

    def add_one(x):
        n_calls.append(1)
        return x + 1

    def run():
        n_calls.clear()
        fn = jax.jit(cache.stored(add_one, lambda *_: "add_one"))
        assert fn(np.float32(1.0)) == 2.0
        return len(n_calls)

    assert (run(), run()) == (1, 0)
    (path,) = (tmp_path / "programs").iterdir()
    intact = path.read_bytes()
    program, out = pickle.loads(intact[64:])
    for wrong in (12345, ("x", "y"), None, (program, []), (program, ["x"])):
        path.write_bytes(_entry(intact[:32], wrong))
        with pytest.warns(UserWarning, match="damaged"):
            assert run() == 1
        assert run() == 0


def test_the_files_a_database_was_read_from(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "table.txt").write_text("1")
    (tmp_path / "tables").mkdir()

    def read():
        return _Table(value=(source / "table.txt").read_text())

    def load(build=read):
        return cache.load_or_build("entry", source, build, _Table)

    assert cache.origin(load()) is None  # off
    monkeypatch.setattr(cache, "_dir", tmp_path)
    first = load()
    key = cache.origin(first)
    assert key is not None
    (source / "table.txt").write_text("2")
    assert cache.origin(first) == key  # not that of the files as they are now
    second = load()
    assert second == {"value": "2"} and cache.origin(second) not in (key, None)

    def slow():
        table = read()
        (source / "table.txt").write_text("4")
        return table

    (source / "table.txt").write_text("3")
    assert cache.origin(load(slow)) is None
    (source / "table.txt").write_text("3")
    assert load() == {"value": "3"} and load(slow) == {"value": "3"}

    # A database that nobody holds is forgotten.
    ids = id(first), id(second)
    del first, second
    gc.collect()
    assert not set(ids) & set(cache._ORIGINS)


def test_stale_or_damaged_entry_is_rebuilt(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "table.txt").write_text("1")
    (tmp_path / "tables").mkdir()
    monkeypatch.setattr(cache, "_dir", tmp_path)
    builds = []

    def build():
        builds.append(1)
        return {"value": (source / "table.txt").read_text()}

    def load():
        return cache.load_or_build("entry", source, build, dict)

    assert load() == {"value": "1"} and len(builds) == 1
    assert load() == {"value": "1"} and len(builds) == 1  # read back

    (entry,) = (tmp_path / "tables").iterdir()
    intact = entry.read_bytes()

    entry.write_bytes(intact[:-1] + bytes([intact[-1] ^ 1]))  # one flipped bit
    with pytest.warns(UserWarning, match="damaged"):
        assert load() == {"value": "1"}
    assert len(builds) == 2
    assert entry.read_bytes() == intact  # replaced by a good entry

    entry.write_bytes(intact[:40])  # cut short
    assert load() == {"value": "1"} and len(builds) == 3
    entry.write_bytes(_entry(intact[:32], 12345))  # of another type
    with pytest.warns(UserWarning, match="damaged"):
        assert load() == {"value": "1"}
    assert builds.pop() and len(builds) == 3

    (source / "table.txt").write_text("2")  # the source changed
    assert load() == {"value": "2"} and len(builds) == 4
    assert load() == {"value": "2"} and len(builds) == 4

    monkeypatch.setattr(cache, "_dir", None)  # off: always built, nothing read
    assert load() == {"value": "2"} and len(builds) == 5
