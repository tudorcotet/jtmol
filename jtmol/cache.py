"""On-disk caches for work a new process would otherwise repeat.

:func:`enable_compile_cache` turns on three caches under one directory:

``xla/``
    JAX's persistent compilation cache. It holds the XLA executable of every
    function jtmol or the caller compiles. JAX keys an entry by the traced
    program (its operations, shapes, dtypes and constants), the jaxlib
    version, the backend, the XLA flags, the compile options and the device
    topology. A change of jtmol's source, of a database or of a dtype that
    changes a program therefore changes its key. A new process still traces
    each function in Python and reads the executable back.
``programs/``
    The large programs of jtmol as traced, so that a new process does not
    trace them either. See :func:`stored`.
``tables/``
    The parsed parameter databases, pickled. An entry is used only when it
    was written for the same database files and the same jtmol source.

``programs/`` and ``tables/`` are neither read nor written by a process whose
jtmol source or databases changed on disk after it imported jtmol, because
what it runs is then not what its files say.

All are off until the switch is on, either through this function or through
the environment variable ``JTMOL_COMPILE_CACHE`` (a directory, ``1`` for
:func:`default_dir`, or ``0`` for off), which ``import jtmol`` reads.

Every entry is written to a temporary file and renamed into place, and
starts with a checksum of the rest. Processes can therefore share the
directory: a reader finds a whole entry or none, and an entry that fails its
checksum is built again and replaced.

The directory is trusted. Reading it runs code: a process that can write
there can make a process that reads it run anything. A directory that
belongs to another user, or that group or others can write to, is not used:
the caches stay off, with a warning. The same holds for every directory above
it, except that those may belong to root and may, like ``/tmp``, let others
write as long as each can delete only what is their own (the sticky bit).
Every read checks again that the entry and its directory are the user's own
and that nobody else can write to them.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import os
import pickle
import stat
import sys
import tempfile
import types
import warnings
import weakref
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar, Union

import numpy

import jtmol

T = TypeVar("T")

ENV = "JTMOL_COMPILE_CACHE"
_PACKAGE = Path(__file__).resolve().parent

# The directory in use, or None while the caches are off.
_dir: Optional[Path] = None

# The directories above the package in the name of a source file.
_ABOVE = r"^.*[/\\](?=jtmol[/\\])"

# Bytes kept in ``xla/`` and in ``programs/``. Above it,
# :func:`enable_compile_cache` deletes the entries that were read longest ago.
MAX_XLA_BYTES = 2**30


def default_dir() -> Path:
    """``$XDG_CACHE_HOME/jtmol``, or ``~/.cache/jtmol`` without that variable."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "jtmol"


def _foreign(status: os.stat_result) -> Optional[str]:
    """Why a file or directory may hold what another user wrote, or None."""
    if hasattr(os, "geteuid") and status.st_uid != os.geteuid():
        return "it belongs to another user"
    if os.name == "posix" and status.st_mode & 0o022:
        return "group or others can write to it"
    return None


def _unusable(folder: Path) -> Optional[str]:
    """Why ``folder`` cannot hold a cache, or None after making sure it exists."""
    try:
        for missing in [p for p in (folder, *folder.parents) if not p.exists()][::-1]:
            missing.mkdir(mode=0o700, exist_ok=True)
        why = _foreign(folder.stat())
        above = [(parent, parent.stat()) for parent in folder.parents]
    except OSError as error:
        return str(error)
    if why is not None:
        return why
    for parent, status in above:
        if hasattr(os, "geteuid") and status.st_uid not in (0, os.geteuid()):
            return f"{parent} belongs to another user"
        if os.name == "posix" and status.st_mode & 0o022 and not status.st_mode & stat.S_ISVTX:
            return f"group or others can write to {parent}"
    if not os.access(folder, os.R_OK | os.W_OK | os.X_OK):
        return "it cannot be written to"
    return None


def enable_compile_cache(path: Union[str, os.PathLike, None] = None) -> Optional[Path]:
    """Keep compiled functions and parsed databases in ``path`` between processes.

    Call it before the first score function or pose is built; what the
    process compiled or parsed earlier is not written. ``path`` defaults to
    ``$JTMOL_COMPILE_CACHE``, then to :func:`default_dir`. Nothing is written
    outside it. Returns the directory. Without a ``path`` and with
    ``JTMOL_COMPILE_CACHE=0`` the function does nothing and returns None.

    A directory that cannot be created or written, that belongs to another
    user, or that group or others can write to is not used, nor one below a
    directory of which that is so: the function warns, leaves the caches as
    they were and returns None.

    The setting is process-wide in JAX, so functions the caller compiles are
    cached there too. The executables are held to ``MAX_XLA_BYTES``: this
    call deletes the ones read longest ago when they exceed it, on a JAX
    that lets jtmol keep the store. The traced programs are held to the same
    size. The directory can be deleted at any time.
    """
    global _dir
    if path is None:
        path = os.environ.get(ENV)
        if path == "0":
            return None
        if not path or path == "1":
            path = default_dir()
    root = Path(path).expanduser().resolve()
    for folder in (root, root / "tables", root / "xla", root / "programs"):
        why = _unusable(folder)
        if why:
            warnings.warn(f"jtmol's caches stay off, because {folder} is not usable: {why}")
            return None

    import jax
    from jax.experimental.compilation_cache import compilation_cache

    # JAX opens its cache directory once per process. The reset makes it open
    # this one when it already holds another.
    compilation_cache.reset_cache()
    jax.config.update("jax_compilation_cache_dir", str(root / "xla"))
    _install_store(root / "xla")
    _prune(root / "programs")
    # JAX's default stores only compilations of a second or more. A first use
    # is mostly smaller ones, about 1,900 in a first pack_rotamers.
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    if jax.config.jax_hlo_source_file_canonicalization_regex is None:
        # Programs name the source files of jtmol without the directory it is in.
        jax.config.update("jax_hlo_source_file_canonicalization_regex", _ABOVE)
    try:
        # With XLA's own GPU caches on, JAX puts their paths into the key of
        # every entry, and a directory that is moved or copied never hits.
        jax.config.update("jax_persistent_cache_enable_xla_caches", "none")
    except AttributeError:  # JAX before the option existed has no such paths
        pass
    _dir = root
    return root


def _files(root: Path) -> list:
    """Every file under ``root``."""
    found, seen = [], set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in seen:  # by a link
            dirnames.clear()
            continue
        seen.add(real)
        dirnames[:] = sorted(d for d in dirnames if d not in ("tests", "__pycache__"))
        found += [os.path.join(dirpath, name) for name in sorted(filenames)]
    return found


def _hash_tree(root: Path, h) -> None:
    """Feed the relative name, size and bytes of every file under ``root`` to ``h``."""
    for file in _files(root):
        h.update(f"{os.path.relpath(file, root)}\0{os.stat(file).st_size}\0".encode())
        with open(file, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)


def _listing() -> dict:
    """The time of the last change and the size of every file of jtmol."""
    found = {}
    for file in _files(_PACKAGE):
        with contextlib.suppress(OSError):
            status = os.stat(file)
            found[file] = status.st_mtime_ns, status.st_size
    return found


# The files this process runs, as long as they stay as they are here.
_LISTING = _listing()
if any(time > jtmol._IMPORTED_AT for time, _ in _LISTING.values()):
    _LISTING = {}  # modules of jtmol may have been imported before the change


@functools.lru_cache(maxsize=None)
def _digest_of_files() -> bytes:
    h = hashlib.sha256(repr((jtmol.__version__, sys.version_info[:2], numpy.__version__)).encode())
    _hash_tree(_PACKAGE, h)
    return h.digest()


def _package_digest() -> Optional[bytes]:
    """Digest of the jtmol source this process runs and of the databases
    shipped with it, or None when the files changed after they were imported."""
    digest = _digest_of_files() if _listing() == _LISTING else None
    # again, for a change while the files were read
    if digest is None or _listing() != _LISTING:
        warnings.warn(
            "the files of jtmol changed after this process imported it, so it uses neither the"
            " traces nor the databases in the jtmol cache"
        )
        return None
    return digest


def _read(path: Path, key: bytes, valid: Callable) -> Any:
    """The value :func:`_write` put at ``path`` under ``key``, or None.

    A value that is not ``valid`` counts as damaged.
    """
    try:
        with open(path, "rb") as f:
            why = _foreign(os.stat(path.parent)) or _foreign(os.fstat(f.fileno()))
            if why is not None:
                warnings.warn(f"not reading the jtmol cache entry {path}: {why}")
                return None
            blob = f.read()
    except OSError:
        return None
    if blob[:32] != key:
        return None
    try:
        if hashlib.sha256(blob[64:]).digest() != blob[32:64]:
            raise ValueError("checksum mismatch")
        value = pickle.loads(blob[64:])
        if not valid(value):
            raise TypeError(f"it holds a {type(value).__name__}")
        return value
    except Exception as error:
        warnings.warn(f"rebuilding the damaged jtmol cache entry {path}: {error}")
        return None


def _write(path: Path, key: bytes, value: Any) -> None:
    tmp = None
    try:
        payload = pickle.dumps(value, protocol=4)
        fd, tmp = tempfile.mkstemp(dir=path.parent)
        with os.fdopen(fd, "wb") as f:
            f.write(key + hashlib.sha256(payload).digest() + payload)
        # Atomic, so a reader never sees a half-written entry.
        os.replace(tmp, path)
    except Exception as error:
        if tmp is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
        # The text names the directory and the cause only, so that a full
        # disk warns once and not for every entry.
        why = getattr(error, "strerror", None) or error
        warnings.warn(f"could not write to the jtmol cache {path.parent}: {why}")


def _install_store(folder: Path) -> None:
    """Make JAX keep its executables in ``folder`` through :func:`_read` and
    :func:`_write`.

    JAX's own store writes an entry in place, so a second process can read
    half of it, keeps an entry that does not load for ever, and has no size
    limit unless every read takes a file lock. When this JAX has no place to
    put another store, its own stays in use.
    """
    try:
        from jax._src import compilation_cache
        from jax._src.compilation_cache_interface import CacheInterface
    except ImportError:
        return
    if not hasattr(compilation_cache, "_cache_initialized"):
        return

    class Store(CacheInterface):
        _path = folder

        @staticmethod
        def _entry(key: str) -> tuple:
            return folder / f"{key}.pkl", hashlib.sha256(key.encode()).digest()

        def get(self, key: str) -> Optional[bytes]:
            path, digest = self._entry(key)
            value = _read(path, digest, lambda x: isinstance(x, bytes))
            if value is not None:
                with contextlib.suppress(OSError):
                    os.utime(path)  # the time of the last read orders the deletions
            return value

        def put(self, key: str, value: bytes) -> None:
            _write(*self._entry(key), value)

    _prune(folder)
    compilation_cache._cache = Store()
    compilation_cache._cache_initialized = True


def _prune(folder: Path) -> None:
    """Delete the entries read longest ago while ``folder`` exceeds its size."""
    # Other processes write and delete here meanwhile, so a file can be gone
    # by the time it is looked at.
    entries = []
    for entry in os.scandir(folder):
        with contextlib.suppress(OSError):
            entries.append((entry.stat().st_mtime, entry.stat().st_size, entry.path))
    excess = sum(size for _, size, _ in entries) - MAX_XLA_BYTES
    for _, size, file in sorted(entries):
        if excess <= 0:
            break
        with contextlib.suppress(OSError):
            os.unlink(file)
        excess -= size


def source_name(path: Union[str, os.PathLike]) -> str:
    """A name of a database file: relative to the package for one shipped with
    jtmol, so that an entry does not hold where jtmol is installed."""
    path = Path(path).resolve()
    return path.relative_to(_PACKAGE).as_posix() if _PACKAGE in path.parents else str(path)


def load_or_build(
    name: str, source: Union[str, os.PathLike], build: Callable[[], T], kind: type[T]
) -> T:
    """``build()``, a ``kind``, or the pickle an earlier process kept of it.

    ``source`` is the directory ``build`` reads. An entry is used only if it
    was written for the same bytes in ``source`` by the same jtmol source,
    Python and numpy versions, and if its checksum holds. Anything else is
    built again and replaces the entry. With the caches off this is ``build()``.
    """
    source = Path(source).resolve()
    key = None if _dir is None else _source_key(source)
    if key is None:
        return build()
    # One file per name and source directory, so a changed database replaces
    # its entry and the directory does not grow with every edit.
    where = hashlib.sha256(str(source).encode()).hexdigest()[:16]
    path = _dir / "tables" / f"{name}-{where}.pkl"

    value = _read(path, key, lambda x: isinstance(x, kind))
    if value is None:
        value = build()
        if _source_key(source) != key:  # the files changed while they were read
            return value
        _write(path, key, value)
    with contextlib.suppress(TypeError):  # an object without weak references
        gone = functools.partial(_ORIGINS.pop, id(value))
        _ORIGINS[id(value)] = weakref.ref(value, gone), key
    return value


# By the id of a database that is alive, a reference to it and the key it was
# read under.
_ORIGINS: dict = {}


def _source_key(source: Path) -> Optional[bytes]:
    """Digest of jtmol's source and of the database files in ``source``."""
    package = _package_digest()
    if package is None:
        return None
    h = hashlib.sha256(package)
    if _PACKAGE not in source.parents:
        _hash_tree(source, h)
    return h.digest()


def origin(database: Any) -> Optional[bytes]:
    """Digest of the files a database was read from and of the code that read
    them, or None for an object that :func:`load_or_build` did not return
    while the caches were on."""
    known, key = _ORIGINS.get(id(database), (lambda: None, None))
    return key if known() is database else None


# Packages of jtmol that functions of :func:`stored` are written in.
_TRACED = tuple(
    f"jtmol.{name}" for name in ("nonbonded", "numeric", "optimization", "score", "types")
)
# Packages whose objects their modules hold.
_KNOWN = (
    {"jax", "jaxlib", "numpy", "scipy", "attr", "attrs", "yaml", "networkx", "jtmol"}
    | set(sys.stdlib_module_names)
) - {"unittest"}
_PLAIN = (bool, int, float, complex, str, bytes, type(None))
# Callables without Python code.
_NATIVE = (
    types.BuiltinFunctionType, types.WrapperDescriptorType, types.MethodDescriptorType,
    types.ClassMethodDescriptorType,
)  # fmt: skip


class _ForeignCode(Exception):
    """An object in a module of jtmol that the files of jtmol do not put there."""


def _from_known(name: Any) -> bool:
    name = str(name)
    # jtmol.tests is no part of the digest of the source
    return name.partition(".")[0] in _KNOWN and not name.startswith("jtmol.tests")


def _names_function(fn: types.FunctionType, method: bool) -> list:
    """What names a function of a module, or with ``method`` of a class there."""
    code, module = fn.__code__, str(fn.__module__)
    wraps, plain = hasattr(fn, "__wrapped__"), not fn.__closure__
    if Path(code.co_filename).is_relative_to(_PACKAGE) and _from_known(module):
        # What a closure holds does not show in its name, but for that of super().
        plain = plain or (method and code.co_freevars == ("__class__",))
        good = plain and not wraps
    elif module.startswith(("jtmol", "namedtuple_")):
        # dataclasses, attrs and namedtuple write such methods in no file
        made = code.co_filename.startswith("<") and not wraps
        made = made or code.co_filename == dataclasses.__file__
        good = method and made and fn.__name__.startswith("__")
    else:
        good = _from_known(module) and (method or (plain and not wraps))
    if not good:
        raise _ForeignCode
    defaults = (*(fn.__defaults__ or ()), *(fn.__kwdefaults__ or {}).values())
    values = [repr(x) for x in defaults if isinstance(x, _PLAIN)]
    return [module, fn.__qualname__, code.co_firstlineno, values]


def _names(value: Any, method: bool = False) -> list:
    """What tells an object in a module of jtmol apart from others that the
    trace of a function may read there."""
    import jax

    if isinstance(value, _PLAIN):
        return [repr(value)]
    if isinstance(value, types.FunctionType):
        return _names_function(value, method)
    if isinstance(value, (staticmethod, classmethod)):
        return _names(value.__func__, method)
    if isinstance(value, (property, functools.cached_property)):
        parts = [getattr(value, name, None) for name in ("fget", "fset", "fdel", "func")]
        return [x for part in parts for x in _names(part, method)]
    if isinstance(value, (numpy.ndarray, numpy.generic, jax.Array)):
        value = numpy.asarray(value)
        return [str(value.dtype), value.shape, value.tobytes()]
    if isinstance(value, tuple):
        return [x for item in value for x in _names(item, method)]
    kind = type(value)
    if not (_from_known(kind.__module__) or isinstance(value, type)):
        raise _ForeignCode
    if isinstance(value, (type, types.ModuleType)):
        name = value.__module__ if isinstance(value, type) else value.__name__
        if not _from_known(name):
            raise _ForeignCode
        return [name, getattr(value, "__qualname__", None)]
    if isinstance(value, (dict, list, set, frozenset)):
        # Constants, and what functions remember between calls, which is no
        # part of what they are.
        items = list(value.values()) if isinstance(value, dict) else list(value)
        if not items:
            return []  # the same as after the first entry
        if isinstance(value, dict) and all(
            isinstance(k, str) and isinstance(x, _PLAIN) for k, x in value.items()
        ):
            return [repr(sorted(value.items(), key=lambda item: item[0]))]
        functions = [
            x for x in items if type(x).__name__ in ("function", "custom_jvp", "custom_vjp")
        ]
        return [x for fn in functions for x in _names(fn, method)]
    module = getattr(value, "__module__", None)
    native = isinstance(value, _NATIVE) and (module is None or _from_known(module))
    if callable(value) and not native:
        if kind.__module__ == "typing":
            return [repr(value)]
        # The decorators of jax and lru_cache hold the functions they were given.
        held = [getattr(value, name, None) for name in ("__wrapped__", "fun", "jvp", "fwd", "bwd")]
        held = [x for x in held if x is not None]
        if not held or not all(isinstance(x, types.FunctionType) for x in held):
            raise _ForeignCode
        return [kind.__name__, *(x for fn in held for x in _names(fn))]
    return [kind.__module__, kind.__qualname__, getattr(value, "__name__", None)]


def _runtime_digest() -> Optional[bytes]:
    """Digest of what the trace of a function of jtmol depends on besides its
    arguments and closure, or None when jtmol's code in this process is not
    that of its files.

    It covers the source and the databases, the versions of JAX, the backend
    and the device, JAX's configuration, and what the modules of ``_TRACED``
    and their classes hold, which a caller can assign to. A caller's function
    or callable object there, whatever it wraps, gives None: what it does
    cannot be told from its name.
    """
    import jax
    import jaxlib

    package = _package_digest()
    if package is None:
        return None
    device = jax.devices()[0]
    parts: list = [
        jax.__version__, jaxlib.__version__, jax.default_backend(), device.device_kind,
        device.client.platform_version, os.environ.get("XLA_FLAGS", ""),
    ]  # fmt: skip
    skipped = ("cache", "cpp", "log", "profile", "coordinat", "explain")
    parts += [
        (name, repr(value))
        for name, value in sorted(jax.config.values.items())
        if not any(word in name for word in skipped)
    ]
    try:
        for name in sorted(sys.modules):
            if not name.startswith(_TRACED) or sys.modules[name] is None:
                continue
            for key, value in sorted(vars(sys.modules[name]).items()):
                if key.startswith("__"):
                    continue
                parts.append((name, key, _names(value)))
                if isinstance(value, type) and value.__module__ == name:
                    for member, held in sorted(vars(value).items()):
                        parts.append((name, key, member, _names(held, True)))
    except _ForeignCode:
        return None
    return hashlib.sha256(package + repr(parts).encode()).digest()


def structure(treedef: Any) -> Any:
    """A by-value description of a ``PyTreeDef``, or None for one with a node
    whose static data has no such description.

    A pose stack is described by the number of its arrays. Its static data
    is the palette, of which a function of :func:`stored` reads nothing.
    """
    data = treedef.node_data()
    if data is None:
        return "leaf" if treedef.num_leaves else "none"
    kind, static = data
    if kind.__qualname__ == "PoseStack":
        return "PoseStack", treedef.num_leaves
    if not (kind in (dict, list, tuple, type(None)) or static is None):
        return None
    children = [structure(child) for child in treedef.children()]
    return None if None in children else (kind.__qualname__, repr(static), children)


@functools.lru_cache(maxsize=None)
def _call_program() -> Optional[Callable]:
    """``call(*leaves, program=exported, fn=fn)`` for a trace of ``fn``, or
    None for a JAX that does not have what it takes.

    A primitive of its own, because JAX takes the results of one that calls
    an exported program as committed to the device, which those of a traced
    function are not. A transformation of the trace transforms ``fn``.
    """
    import jax

    try:
        from jax._src.export._export import _call_exported_lowering
        from jax.core import ShapedArray
        from jax.extend.core import Primitive
        from jax.interpreters import ad, batching
        from jax.interpreters.mlir import register_lowering
    except ImportError:
        return None
    call = Primitive("stored_program")
    call.multiple_results = True
    call.def_abstract_eval(
        lambda *_, program, fn: [
            ShapedArray(a.shape, a.dtype, a.weak_type) for a in program.out_avals
        ]
    )
    register_lowering(
        call, lambda ctx, *args, program, fn: _call_exported_lowering(ctx, *args, exported=program)
    )

    def jvp(primals, tangents, program, fn):
        return jax.jvp(fn, tuple(primals), tuple(map(ad.instantiate_zeros, tangents)))

    def batch(args, dims, program, fn):
        out = jax.vmap(fn, in_axes=tuple(dims))(*args)
        return out, [0] * len(out)

    ad.primitive_jvps[call] = jvp
    batching.primitive_batchers[call] = batch
    return call.bind


def _is_program(value: Any) -> bool:
    """Whether ``value`` is what :func:`stored` writes."""
    import jax

    kinds = jax.export.Exported, jax.tree_util.PyTreeDef
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], kinds[0])
        and isinstance(value[1], list)
        and [isinstance(x, kinds[1]) for x in value[1]] == [True]
    )


def stored(fn: Callable, describe: Callable) -> Callable:
    """``fn`` for ``jax.jit``, with its trace kept between processes.

    With the caches off this is ``fn``. With them on, JAX's trace of ``fn``
    reads the traced program from ``programs/`` when an earlier process left
    it there, and otherwise traces ``fn`` as an exported program and leaves
    that. Both compile the same program, so the executable is found in
    ``xla/`` as well.

    ``describe(*args)`` returns a value whose ``repr`` names everything the
    trace of ``fn`` reads besides the arguments, their structure and what
    :func:`_runtime_digest` covers. None has ``fn`` traced as if the caches
    were off, and so have an argument structure that :func:`structure` does
    not describe and code that is not that of jtmol's files. ``fn`` must read nothing of a pose stack but its arrays.
    """

    def body(*args):
        name = None if _dir is None else describe(*args)
        if name is None:
            return fn(*args)
        import jax

        leaves, treedef = jax.tree.flatten(args)
        shape = structure(treedef)
        runtime = None if shape is None else _runtime_digest()
        call = None if runtime is None else _call_program()
        if call is None:
            return fn(*args)
        specs = [jax.ShapeDtypeStruct(x.shape, x.dtype, weak_type=x.weak_type) for x in leaves]
        key = hashlib.sha256(runtime + repr((name, shape, specs)).encode()).digest()
        path = _dir / "programs" / f"{key.hex()}.pkl"
        program, out = _read(path, key, _is_program) or (None, [])

        def flat(*leaves):
            result, tree = jax.tree.flatten(fn(*jax.tree.unflatten(treedef, leaves)))
            out[:] = [tree]
            return result

        if program is None:
            program = jax.export.export(jax.jit(flat))(*specs)
            # without its derivative, which is a local function of JAX
            program = dataclasses.replace(program, _get_vjp=None)
            if _package_digest() is not None:  # a module may have been imported meanwhile
                _write(path, key, (program, out))
        else:
            with contextlib.suppress(OSError):
                os.utime(path)
        return jax.tree.unflatten(out[0], call(*leaves, program=program, fn=flat))

    return body


__all__ = [
    "ENV",
    "default_dir",
    "enable_compile_cache",
    "load_or_build",
    "origin",
    "source_name",
    "stored",
    "structure",
]
