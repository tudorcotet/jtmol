"""Rendered scoring modules: whole-pose and per-block-pair energies.

Upstream reference: ``WholePoseScoringModule`` and ``BlockPairScoringModule``
in :mod:`tmol.score._score_function`. A module is rendered once for a pose
stack and is then a function of coordinates that composes with ``jit``,
``vmap`` and ``grad``.

The block-pair tensor stores each pair of blocks once, at ``[lower block,
upper block]``; the energy inside one block is on the diagonal. Which pair an
energy belongs to is decided per term, in the ``block_pairs`` module next to
that term. Each of those modules has

``setup(term, pose_stack, skin) -> state``
    Everything that does not depend on coordinates, as a pytree.
``energies(term, pose_stack, state, coords) -> [n_score_types, P, B, B]``
    Unweighted energies, one row per entry of ``term.score_types_provided()``.

Most of them evaluate the term's own whole-pose code on a state that holds a
single item (one subgraph, one residue, one atom pair) and ``vmap`` that over
the items, so the block-pair energies cannot drift from the whole-pose ones.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable

import attrs
import jax
import jax.numpy as jnp
import numpy as np

from jtmol.score.common.count_pair import pose_atom_block_index
from jtmol.score.score_types import ScoreType

# Term class name -> module with ``setup`` and ``energies``.
_BLOCK_PAIRS_FOR_TERM: dict[str, str] = {
    "LJLKEnergyTerm": "jtmol.score.ljlk.block_pairs",
    "ElecEnergyTerm": "jtmol.score.elec.block_pairs",
    "HBondEnergyTerm": "jtmol.score.hbond.block_pairs",
    "LKBallEnergyTerm": "jtmol.score.lk_ball.block_pairs",
    "CartBondedEnergyTerm": "jtmol.score.cartbonded.block_pairs",
    "GenBondedEnergyTerm": "jtmol.score.genbonded.block_pairs",
    "BackboneTorsionEnergyTerm": "jtmol.score.backbone_torsion.block_pairs",
    "DisulfideEnergyTerm": "jtmol.score.disulfide.block_pairs",
    "DunbrackEnergyTerm": "jtmol.score.dunbrack.block_pairs",
    "RefEnergyTerm": "jtmol.score.ref.block_pairs",
    "NaTorsionEnergyTerm": "jtmol.score.na_torsion.block_pairs",
    "ConstraintEnergyTerm": "jtmol.score.constraint.block_pairs",
    "MetalCoordinationEnergyTerm": "jtmol.score.metal.block_pairs",
}

# Terms whose energies are all on the diagonal (upstream's ``n_bodies() == 1``).
_DIAGONAL_TERMS = frozenset({"DunbrackEnergyTerm", "RefEnergyTerm", "NaTorsionEnergyTerm"})


# ---------------------------------------------------------------------- #
# Helpers shared by the per-term ``block_pairs`` modules.                #
# ---------------------------------------------------------------------- #


def atom_blocks(pose_stack: Any) -> tuple[np.ndarray, np.ndarray]:
    """Block index ``[P, N]`` and real mask ``[P, N]`` of every atom slot."""
    pbt = pose_stack.packed_block_types
    block, _, real = pose_atom_block_index(
        jnp.asarray(pose_stack.block_type_ind, dtype=jnp.int32),
        jnp.asarray(pose_stack.block_coord_offset, dtype=jnp.int32),
        jnp.asarray(pbt.n_atoms, dtype=jnp.int32),
        int(pose_stack.coords.shape[1]),
    )
    return np.asarray(block), np.asarray(real)


def blocks_spanned(pose_stack: Any, atoms: Any, valid: Any = None) -> tuple[np.ndarray, np.ndarray]:
    """Lowest and highest block among the atoms ``[P, E, k]`` of each item.

    ``-1`` atoms are ignored. Items with ``valid`` False get block 0; their
    energy is zero, so where they are added does not matter.
    """
    atoms = np.asarray(atoms)
    block, _ = atom_blocks(pose_stack)
    of_atom = np.take_along_axis(
        block, np.maximum(atoms, 0).reshape(atoms.shape[0], -1), axis=1
    ).reshape(atoms.shape)
    lo = np.where(atoms >= 0, of_atom, np.iinfo(np.int32).max).min(axis=-1)
    hi = np.where(atoms >= 0, of_atom, 0).max(axis=-1)
    keep = (atoms >= 0).any(axis=-1)
    if valid is not None:
        keep &= np.asarray(valid)
    return (
        np.where(keep, lo, 0).astype(np.int32),
        np.where(keep, hi, 0).astype(np.int32),
    )


def one_at_a_time(evaluate: Callable[[Any], jax.Array], items: Any) -> jax.Array:
    """``evaluate`` on each item along axis 1 of the leaves of ``items``.

    ``evaluate`` receives the pytree with that axis removed and returns
    ``[T, P]``; the result is ``[T, P, E]``.
    """
    return jax.vmap(evaluate, in_axes=1, out_axes=-1)(items)


def scatter(energies: jax.Array, block_i: Any, block_j: Any, n_blocks: int) -> jax.Array:
    """Sum item energies ``[T, P, E]`` into ``[T, P, B, B]``.

    Each item goes to ``[min(block_i, block_j), max(block_i, block_j)]``.
    """
    n_types, n_poses, _ = energies.shape
    block_i, block_j = jnp.asarray(block_i), jnp.asarray(block_j)
    lo, hi = jnp.minimum(block_i, block_j), jnp.maximum(block_i, block_j)
    flat = (jnp.arange(n_poses)[:, None] * n_blocks + lo) * n_blocks + hi
    out = jnp.zeros((n_types, n_poses * n_blocks * n_blocks), dtype=energies.dtype)
    out = out.at[:, flat.reshape(-1)].add(energies.reshape(n_types, -1))
    return out.reshape(n_types, n_poses, n_blocks, n_blocks)


def on_diagonal(per_block: jax.Array) -> jax.Array:
    """``[T, P, B]`` energies of single blocks as ``[T, P, B, B]``."""
    return per_block[..., None] * jnp.eye(per_block.shape[-1], dtype=per_block.dtype)


def neighbour_pairs(
    coords: Any, atom_mask: Any, cutoff: float, skin: float
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per pose, the atom pairs ``i < j`` within ``cutoff + skin``.

    ``coords`` is ``[P, N, 3]`` and ``atom_mask`` ``[P, N]`` selects the atoms
    to pair.
    """
    from jtmol.nonbonded.verlet import build_verlet_list

    pairs = []
    for c, m in zip(np.asarray(coords, dtype=np.float64), np.asarray(atom_mask)):
        vl = build_verlet_list(c, cutoff, skin, atom_is_real=m.astype(bool))
        pairs.append((np.asarray(vl.pairs_i), np.asarray(vl.pairs_j)))
    return pairs


def pad_pairs(
    pairs: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-pose index pairs as ``(i, j, mask)``, each ``[P, E]``.

    Padding repeats the pose's first pair so that a masked entry is still an
    ordinary geometry with a finite gradient.
    """
    n_pairs = max(1, max(len(i) for i, _ in pairs))
    i = np.zeros((len(pairs), n_pairs), dtype=np.int32)
    j = np.zeros_like(i)
    mask = np.zeros(i.shape, dtype=bool)
    for p, (pi, pj) in enumerate(pairs):
        if len(pi):
            i[p], j[p] = pi[0], pj[0]
            i[p, : len(pi)], j[p, : len(pi)] = pi, pj
            mask[p, : len(pi)] = True
    return i, j, mask


def per_atom_fields(state: Any, n_poses: int, n_atoms: int) -> dict[str, jax.Array]:
    """The fields of an attrs term state that are laid out ``[P, N, ...]``."""
    return {
        f.name: getattr(state, f.name)
        for f in attrs.fields(type(state))
        if getattr(getattr(state, f.name), "shape", ())[:2] == (n_poses, n_atoms)
    }


def edge_list_setup(term: Any, pose_stack: Any, cutoff: float, skin: float) -> dict[str, Any]:
    """State for a term with a ``_call_edge_list`` path (LJ/LK, elec).

    The count-pair separation of each pair is read from the term's own setup,
    which is then dropped apart from its per-atom parameters.
    """
    dense = term.setup_for_pose_stack(pose_stack)
    i, j, mask = pad_pairs(neighbour_pairs(pose_stack.coords, dense.atom_is_real, cutoff, skin))
    bpl = np.asarray(dense.bonded_path_length)
    pose = np.arange(i.shape[0])[:, None]
    block, _ = atom_blocks(pose_stack)
    return {
        "base": attrs.evolve(
            dense,
            bonded_path_length=None,
            neighbor_idx=None,
            neighbor_mask=None,
            bpl_neighbor=None,
            edge_i=None,
            edge_j=None,
            edge_bpl=None,
        ),
        "i": jnp.asarray(i),
        "j": jnp.asarray(j),
        "bpl": jnp.asarray(bpl[pose, i, j]),
        "mask": jnp.asarray(mask),
        "block_i": jnp.asarray(block[pose, i]),
        "block_j": jnp.asarray(block[pose, j]),
    }


def edge_list_energies(
    term: Any, pose_stack: Any, state: dict[str, Any], coords: jax.Array
) -> jax.Array:
    """Block-pair energies of a term with a ``_call_edge_list`` path."""
    types = term.score_types_provided()
    base = state["base"]
    n_poses, n_atoms = coords.shape[:2]

    def one_pose(c, atom_fields, i, j, bpl):
        single = attrs.evolve(base, **{k: v[None] for k, v in atom_fields.items()})

        def one_edge(i, j, bpl):
            out = term._call_edge_list(
                c[None],
                attrs.evolve(single, edge_i=i[None], edge_j=j[None], edge_bpl=bpl[None]),
            )
            return jnp.stack([out[st][0] for st in types])

        return jax.vmap(one_edge, out_axes=-1)(i, j, bpl)

    per_edge = jax.vmap(one_pose, out_axes=1)(
        coords,
        per_atom_fields(base, n_poses, n_atoms),
        state["i"],
        state["j"],
        state["bpl"],
    )
    per_edge = jnp.where(state["mask"], per_edge, 0.0)
    return scatter(per_edge, state["block_i"], state["block_j"], pose_stack.max_n_blocks)


# ---------------------------------------------------------------------- #
# Rendered modules.                                                      #
# ---------------------------------------------------------------------- #


def _scores_nothing(term: Any, pose_stack: Any) -> bool:
    """True if the term's setup finds nothing to score on the pose stack.

    A state that has arrays, all of them empty, holds no atom to read: a
    nucleic-acid term on a protein, a metal term on a pose without metals. A
    state without any array says nothing, because such a term may read the
    pose stack directly.
    """
    leaves = jax.tree_util.tree_leaves(term.setup_for_pose_stack(pose_stack))
    return bool(leaves) and all(np.size(leaf) == 0 for leaf in leaves)


class WholePoseScoringModule:
    """Energies of whole poses as a function of coordinates.

    ``module(coords)`` returns the weighted total ``[n_poses]``. With
    ``sum_terms=False`` it returns ``[n_score_types, n_poses]`` in the order of
    :meth:`ScoreFunction.all_score_types`; with ``apply_weights=False`` the
    energies are unweighted. The weights are those of the score function at
    the time of rendering.
    """

    def __init__(self, sfxn: Any, pose_stack: Any):
        self.score_types = sfxn.all_score_types()
        self.weights = jnp.asarray([sfxn.get_weight(st) for st in self.score_types])[:, None]
        terms = sfxn.terms
        self._state = sfxn.setup_for_pose_stack(pose_stack)

        def unweighted(state, coords):
            by_type: dict[ScoreType, jax.Array] = {}
            for term, term_state in zip(terms, state.term_states):
                by_type.update(term(pose_stack, term_state, coords_override=coords))
            return jnp.stack([by_type[st] for st in self.score_types])

        self._unweighted = jax.jit(unweighted)

    def unweighted_scores(self, coords: jax.Array) -> jax.Array:
        return self._unweighted(self._state, coords)

    def __call__(
        self, coords: jax.Array, sum_terms: bool = True, apply_weights: bool = True
    ) -> jax.Array:
        scores = self.unweighted_scores(coords)
        if apply_weights:
            scores = scores * self.weights.astype(scores.dtype)
        return scores.sum(axis=0) if sum_terms else scores


class BlockPairScoringModule:
    """Energies of every pair of blocks as a function of coordinates.

    ``module(coords)`` returns weighted energies ``[n_poses, n_blocks,
    n_blocks]``; with ``sum_terms=False``, ``[n_score_types, n_poses, n_blocks,
    n_blocks]`` in the order of :meth:`ScoreFunction.all_score_types`. A pair
    is stored once, at ``[lower block, upper block]``, so the tensor sums to
    the whole-pose energy.

    The LJ/LK, electrostatic, lk_ball and hydrogen-bond terms are evaluated on
    neighbour lists built from the coordinates of the pose stack at rendering.
    They hold every pair within the term's cutoff plus ``skin``, so the
    energies are exact until an atom has moved more than ``skin / 2`` from
    those coordinates; :meth:`is_stale` tests for that. Render a new module
    from a pose stack with the new coordinates when it returns True.
    """

    def __init__(
        self,
        sfxn: Any,
        pose_stack: Any,
        interaction_only: bool = False,
        skin: float = 1.0,
    ):
        self.score_types = sfxn.all_score_types()
        self.weights = jnp.asarray([sfxn.get_weight(st) for st in self.score_types])[
            :, None, None, None
        ]
        self.skin = float(skin)
        # Score types of unweighted terms that have no block-pair module.
        self.unscored_types: list[ScoreType] = []
        self._ref = jnp.asarray(pose_stack.coords)
        n_blocks = pose_stack.max_n_blocks

        row = {st: k for k, st in enumerate(self.score_types)}
        rendered = []  # (term, energies function, rows of its score types)
        states = []
        for term in sfxn.terms:
            name = type(term).__name__
            if interaction_only and name in _DIAGONAL_TERMS:
                continue
            if name not in _BLOCK_PAIRS_FOR_TERM:
                if _scores_nothing(term, pose_stack):
                    continue
                types = term.score_types_provided()
                if any(sfxn.get_weight(st) != 0.0 for st in types):
                    raise NotImplementedError(
                        f"{name} has no block-pair energies; add a block_pairs "
                        "module for it to jtmol.score.scoring_module."
                    )
                self.unscored_types.extend(types)
                continue
            module = importlib.import_module(_BLOCK_PAIRS_FOR_TERM[name])
            states.append(module.setup(term, pose_stack, self.skin))
            rows = np.array([row[st] for st in term.score_types_provided()])
            rendered.append((term, module.energies, rows))
        self._states = states

        def unweighted(states, coords):
            parts = [
                energies(term, pose_stack, state, coords)
                for (term, energies, _), state in zip(rendered, states)
            ]
            dtype = jnp.result_type(coords.dtype, *parts)
            out = jnp.zeros((len(self.score_types), coords.shape[0], n_blocks, n_blocks), dtype)
            for (_, _, rows), part in zip(rendered, parts):
                out = out.at[rows].set(part.astype(dtype))
            return out

        self._unweighted = jax.jit(unweighted)

    def unweighted_scores(self, coords: jax.Array) -> jax.Array:
        return self._unweighted(self._states, coords)

    def __call__(
        self, coords: jax.Array, sum_terms: bool = True, apply_weights: bool = True
    ) -> jax.Array:
        if not apply_weights and self.unscored_types:
            names = ", ".join(st.name for st in self.unscored_types)
            raise NotImplementedError(f"no unweighted block-pair energies for {names}")
        scores = self.unweighted_scores(coords)
        if apply_weights:
            scores = scores * self.weights.astype(scores.dtype)
        return scores.sum(axis=0) if sum_terms else scores

    def score_interactions(
        self,
        coords: jax.Array,
        block_pair_indices: Any,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> jax.Array:
        """Sum the entries ``(block_i, block_j)`` listed in ``block_pair_indices``.

        ``block_pair_indices`` is ``[n_pairs, 2]`` and applies to every pose.
        Returns ``[n_poses]``, or ``[n_score_types, n_poses]`` with
        ``sum_terms=False``.
        """
        block_pair_indices = jnp.asarray(block_pair_indices)
        if block_pair_indices.ndim != 2 or block_pair_indices.shape[1] != 2:
            raise ValueError("block_pair_indices must have shape [n_pairs, 2]")
        if not jnp.issubdtype(block_pair_indices.dtype, jnp.integer):
            raise TypeError("block_pair_indices must have an integer dtype")
        scores = self(coords, sum_terms=sum_terms, apply_weights=apply_weights)
        return scores[..., block_pair_indices[:, 0], block_pair_indices[:, 1]].sum(axis=-1)

    def is_stale(self, coords: jax.Array) -> bool:
        """True once any atom has moved more than ``skin / 2`` since rendering,
        or has a NaN coordinate."""
        moved = jnp.linalg.norm(jnp.asarray(coords) - self._ref, axis=-1)
        return not bool(jnp.max(moved) <= 0.5 * self.skin)


__all__ = ["BlockPairScoringModule", "WholePoseScoringModule"]
