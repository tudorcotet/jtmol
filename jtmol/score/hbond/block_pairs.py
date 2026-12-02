"""Block-pair energies of the hydrogen-bond term.

Upstream reference: ``hbond_pose_score.impl.hh``. A hydrogen bond belongs to
the pair of blocks of its donor and its acceptor, whichever of the two donates.
"""

from __future__ import annotations

from typing import Any

import attrs
import jax
import jax.numpy as jnp
import numpy as np

from jtmol.score.score_types import ScoreType
from jtmol.score.scoring_module import (
    atom_blocks,
    neighbour_pairs,
    one_at_a_time,
    pad_pairs,
    scatter,
)

_DONOR = ("donor_H_atom", "donor_heavy_atom", "donor_type")
_ACCEPTOR = (
    "acceptor_atom",
    "acceptor_base",
    "acceptor_base0",
    "acceptor_type",
    "acceptor_hybridization",
)


def _slot_of_atom(atoms: np.ndarray, n_atoms: int) -> np.ndarray:
    """Donor or acceptor slot of every atom, ``-1`` for atoms without one."""
    slots = np.nonzero(atoms >= 0)[0]
    if len(np.unique(atoms[slots])) != len(slots):
        raise NotImplementedError("an atom fills more than one donor or acceptor slot")
    slot = np.full(n_atoms, -1, dtype=np.int64)
    slot[atoms[slots]] = slots
    return slot


def setup(term: Any, pose_stack: Any, skin: float) -> dict[str, Any]:
    params = term.setup_for_pose_stack(pose_stack)
    atom_params = params.atom_params
    hydrogens = np.asarray(atom_params.donor_H_atom)
    acceptors = np.asarray(atom_params.acceptor_atom)
    n_poses, n_atoms = pose_stack.coords.shape[:2]

    # The energy is zero from max_ah_dist on, measured from H to the acceptor.
    takes_part = np.zeros((n_poses, n_atoms), dtype=bool)
    for p in range(n_poses):
        takes_part[p, hydrogens[p][hydrogens[p] >= 0]] = True
        takes_part[p, acceptors[p][acceptors[p] >= 0]] = True
    near = neighbour_pairs(
        pose_stack.coords, takes_part, float(params.global_params.max_ah_dist), skin
    )

    candidates = []
    for p, (i, j) in enumerate(near):
        donor = _slot_of_atom(hydrogens[p], n_atoms)
        acceptor = _slot_of_atom(acceptors[p], n_atoms)
        d = np.concatenate([donor[i], donor[j]])
        a = np.concatenate([acceptor[j], acceptor[i]])
        keep = (d >= 0) & (a >= 0)
        candidates.append((d[keep], a[keep]))
    d, a, mask = pad_pairs(candidates)

    pose = np.arange(n_poses)[:, None]
    per_pair = {f: np.asarray(getattr(atom_params, f))[pose, d] for f in _DONOR}
    per_pair.update({f: np.asarray(getattr(atom_params, f))[pose, a] for f in _ACCEPTOR})
    block, _ = atom_blocks(pose_stack)
    return {
        "params": attrs.evolve(params, donor_acceptor_bond_sep=None),
        "pairs": type(atom_params)(**{f: jnp.asarray(v) for f, v in per_pair.items()}),
        "bond_sep": jnp.asarray(np.asarray(params.donor_acceptor_bond_sep)[pose, d, a]),
        "mask": jnp.asarray(mask),
        "block_i": jnp.asarray(block[pose, np.maximum(per_pair["donor_H_atom"], 0)]),
        "block_j": jnp.asarray(block[pose, np.maximum(per_pair["acceptor_atom"], 0)]),
    }


def energies(term: Any, pose_stack: Any, state: dict[str, Any], coords: jax.Array) -> jax.Array:
    def one(item):
        pair, bond_sep = item
        sub = attrs.evolve(
            state["params"],
            atom_params=jax.tree_util.tree_map(lambda v: v[:, None], pair),
            donor_acceptor_bond_sep=bond_sep[:, None, None],
        )
        return term(pose_stack, sub, coords_override=coords)[ScoreType.hbond][None]

    per_pair = one_at_a_time(one, (state["pairs"], state["bond_sep"]))
    per_pair = jnp.where(state["mask"], per_pair, 0.0)
    return scatter(per_pair, state["block_i"], state["block_j"], pose_stack.max_n_blocks)
