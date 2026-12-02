"""Shared type helpers for jtmol.

Replaces tmol's `tmol.types.torch.Tensor[...]`, `TensorGroup`, and
`attrs`-based frozen dataclasses with JAX-friendly pytrees backed by
`jax.tree_util.register_pytree_node_class`.

The key idea: in JAX you want your container objects to be pytrees so
`jit`, `vmap`, `grad`, and `lax.scan` can flow through them. The
`@pytree_dataclass` decorator turns an `attrs.define` class
into a registered pytree. All array fields become "children" (leaves), all
non-array fields become "aux" (static) metadata.
"""

from __future__ import annotations

from typing import Any

import attrs
import jax
import jax.numpy as jnp
import numpy as np

# Type aliases used throughout the package. They are intentionally loose:
# JAX arrays, numpy arrays, and Python scalars all satisfy them.
Array = jax.Array | np.ndarray


def is_array(x: Any) -> bool:
    return isinstance(x, (jax.Array, np.ndarray))


def _same_static(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if is_array(a) or is_array(b):
        return False
    try:
        return bool(a == b)
    except Exception:
        # A nested record holding arrays has no single truth value.
        return False


class _Static:
    """Aux data of a pytree, compared without evaluating arrays.

    JAX compares aux data when it looks up a compiled function. Static fields
    can hold arrays (index tables, nested parameter records), and ``==`` on
    those raises. Two aux tuples are the same here when each entry is the
    same object, or equal and not an array. A different array object counts
    as different, which costs a retrace and never a wrong cache hit.
    """

    __slots__ = ("mask", "values")

    def __init__(self, mask, values):
        self.mask = mask
        self.values = values

    def __eq__(self, other):
        return (
            type(other) is _Static
            and self.mask == other.mask
            and all(_same_static(a, b) for a, b in zip(self.values, other.values))
        )

    def __hash__(self):
        return hash(self.mask)


def pytree_dataclass(cls):
    """Decorator: turn an attrs class into a registered JAX pytree.

    Array-valued fields are children; everything else is aux data.
    The set of array fields is determined *per instance* so classes with
    optional array fields still work.
    """

    if not hasattr(cls, "__attrs_attrs__"):
        cls = attrs.define(slots=False)(cls)

    field_names = tuple(f.name for f in cls.__attrs_attrs__)

    def tree_flatten(obj):
        values = [getattr(obj, n) for n in field_names]
        child_mask = tuple(is_array(v) for v in values)
        children = tuple(v for v, m in zip(values, child_mask) if m)
        aux_values = tuple(v for v, m in zip(values, child_mask) if not m)
        return children, _Static(child_mask, aux_values)

    def tree_unflatten(aux, children):
        child_mask, aux_values = aux.mask, aux.values
        c_iter = iter(children)
        a_iter = iter(aux_values)
        kw = {}
        for name, is_child in zip(field_names, child_mask):
            kw[name] = next(c_iter) if is_child else next(a_iter)
        return cls(**kw)

    jax.tree_util.register_pytree_node(cls, tree_flatten, tree_unflatten)
    return cls


def as_jnp(x, dtype=None):
    """Coerce array-like to a jax.Array.

    Host data goes to the device as it is, without compiling anything.
    ``jnp.asarray`` compiles a conversion for each shape that comes in
    another dtype, and an array built from a 64-bit numpy array always does
    while JAX keeps to 32 bits.
    """
    if isinstance(x, np.ndarray) or (dtype is not None and isinstance(x, (bool, int, float))):
        # a copy, because a device array can share the memory of the host's
        return jax.device_put(np.array(x, dtype=dtype))
    if dtype is None:
        return jnp.asarray(x)
    return jnp.asarray(x, dtype=dtype)


__all__ = [
    "Array",
    "is_array",
    "pytree_dataclass",
    "as_jnp",
]
