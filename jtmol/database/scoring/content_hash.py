"""Content-derived identity for parameter records.

The id is used as a cache key and as a provenance stamp, so it must change
whenever the contents change.
"""

import hashlib

import attr
import numpy


def _content_hash(*parts) -> str:
    """A sha256 over attrs records, arrays and scalars, in the order given."""
    digest = hashlib.sha256()
    for part in parts:
        _update(digest, part)
    return digest.hexdigest()


def _update(digest, value) -> None:
    if isinstance(value, numpy.ndarray):
        digest.update(b"tensor:")
        _update(digest, (tuple(value.shape), str(value.dtype)))
        _write(digest, numpy.ascontiguousarray(value).tobytes())
    elif attr.has(type(value)):
        digest.update(b"attrs:")
        _write(digest, type(value).__qualname__.encode())
        for field in attr.fields(type(value)):
            _write(digest, field.name.encode())
            _update(digest, getattr(value, field.name))
    elif isinstance(value, (tuple, list)):
        digest.update(b"sequence:")
        digest.update(len(value).to_bytes(8, "big"))
        for item in value:
            _update(digest, item)
    elif value is None or isinstance(value, (str, bytes, bool, int, float)):
        digest.update(b"scalar:")
        _write(digest, repr(value).encode())
    else:
        # repr truncates large arrays and orders sets differently per run, so
        # it cannot stand in for contents.
        raise TypeError(f"content hashing does not describe {type(value).__name__}")


def _write(digest, data):
    """Frame each byte string so distinct adjacent values cannot alias."""
    digest.update(len(data).to_bytes(8, "big"))
    digest.update(data)
