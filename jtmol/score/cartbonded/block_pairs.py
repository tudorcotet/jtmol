"""Block-pair energies of the Cartesian-bonded term.

Upstream reference: ``cartbonded_pose_score.impl.hh``. A subgraph inside one
block goes on the diagonal; a subgraph across a connection belongs to the two
connected blocks.
"""

from __future__ import annotations

from typing import Any

import attrs
import jax
import jax.numpy as jnp

from jtmol.score.cartbonded.cartbonded_energy_term import _CHANNELS
from jtmol.score.scoring_module import blocks_spanned, one_at_a_time, scatter


def _fields(channel: str) -> tuple[str, str, str]:
    return f"{channel}_atoms", f"{channel}_params", f"{channel}_mask"


def setup(term: Any, pose_stack: Any, skin: float) -> dict[str, Any]:
    state = term.setup_for_pose_stack(pose_stack)
    blocks = {}
    for channel in _CHANNELS:
        atoms, _, mask = (getattr(state, f) for f in _fields(channel))
        blocks[channel] = tuple(jnp.asarray(b) for b in blocks_spanned(pose_stack, atoms, mask))
    return {"state": state, "blocks": blocks}


def energies(term: Any, pose_stack: Any, state: dict[str, Any], coords: jax.Array) -> jax.Array:
    full = state["state"]
    # One masked subgraph in every channel; a channel is then filled with one
    # of its own subgraphs at a time.
    blank = {}
    for channel in _CHANNELS:
        atoms, params, mask = _fields(channel)
        blank[atoms] = getattr(full, atoms)[:, :1]
        blank[params] = getattr(full, params)[:, :1]
        blank[mask] = jnp.zeros_like(getattr(full, mask)[:, :1])
    blank = attrs.evolve(full, **blank)

    rows = []
    for channel, score_type in zip(_CHANNELS, term.score_types_provided()):
        fields = _fields(channel)

        def one(item, fields=fields, score_type=score_type):
            sub = attrs.evolve(blank, **{f: v[:, None] for f, v in zip(fields, item)})
            return term(pose_stack, sub, coords_override=coords)[score_type][None]

        per_item = one_at_a_time(one, tuple(getattr(full, f) for f in fields))
        rows.append(scatter(per_item, *state["blocks"][channel], pose_stack.max_n_blocks)[0])
    return jnp.stack(rows)
