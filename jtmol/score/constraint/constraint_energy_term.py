"""Constraint energy term.

Port of ``tmol/score/constraint/_constraint_energy_term.py``. Scores the
:class:`~jtmol.pose.constraint_set.ConstraintSet` attached to a pose stack and
reports the per-pose sum under ``ScoreType.constraint``. The four functional
forms are static methods of :class:`ConstraintEnergyTerm`; any JAX-traceable
callable with the same signature can be used instead.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from jtmol.score.common.geom import _safe_norm, dihedral_angle
from jtmol.score.energy_term import EnergyTerm
from jtmol.score.score_types import ScoreType
from jtmol.types import pytree_dataclass


@pytree_dataclass
class ConstraintState:
    """Constraints of one pose stack, sorted so each function owns a slice.

    pose: ``int32[n]`` pose of each constraint.
    atom_index: ``int32[n, 4]`` index into the pose's coordinate slab; 0 in
        unused slots.
    params: ``float32[n, n_params]``.
    function_slices: ``(function, start, stop)`` row ranges.
    """

    pose: np.ndarray
    atom_index: np.ndarray
    params: np.ndarray
    function_slices: tuple


class ConstraintEnergyTerm(EnergyTerm):
    """Score the constraints attached to a pose stack."""

    def __init__(self, param_db: Any = None):
        super().__init__(param_db=param_db)

    def score_types_provided(self) -> list[ScoreType]:
        return [ScoreType.constraint]

    # ---- functional forms: (coords [n, 4, 3], params [n, n_params]) -> [n]

    @staticmethod
    def harmonic(atoms, params):
        """Distance between two atoms. params: mean, standard deviation."""
        dist = _safe_norm(atoms[:, 0] - atoms[:, 1])
        return ((dist - params[:, 0]) / params[:, 1]) ** 2

    @staticmethod
    def harmonic_coordinate(atoms, params):
        """Distance of one atom from a fixed point.

        params: target distance, target x, y, z, standard deviation.
        """
        dist = _safe_norm(atoms[:, 0] - params[:, 1:4])
        return ((dist - params[:, 0]) / params[:, 4]) ** 2

    @staticmethod
    def bounded(atoms, params):
        """Flat between two bounds, harmonic outside, linear far above.

        params: lower bound, upper bound, standard deviation, rswitch.
        """
        lb, ub, sd, rswitch = (params[:, i] for i in range(4))
        dist = _safe_norm(atoms[:, 0] - atoms[:, 1])
        ub2 = ub + 0.5 * sd
        below = ((lb - dist) / sd) ** 2
        above = ((dist - ub) / sd) ** 2
        linear = 2 * rswitch * ((dist - ub) / sd) - rswitch**2
        ret = jnp.where(dist > ub2, linear, 0.0)
        ret = jnp.where((ub < dist) & (dist <= ub2), above, ret)
        return jnp.where(dist < lb, below, ret)

    @staticmethod
    def circularharmonic(atoms, params):
        """Harmonic in a torsion angle, periodic in 2 pi.

        params: mean (radians), standard deviation, constant offset.
        """
        x0, sd, offset = (params[:, i] for i in range(3))
        angle = dihedral_angle(atoms[:, 0], atoms[:, 1], atoms[:, 2], atoms[:, 3])
        delta = (angle - x0) / (2 * math.pi)
        # round half away from zero
        turns = jnp.trunc(delta + jnp.sign(delta) * 0.5)
        z = (delta - turns) * (2 * math.pi) / sd
        return z * z + offset

    # ---- setup and evaluation

    def setup_for_pose_stack(self, pose_stack: Any, pbt: Any = None) -> ConstraintState:
        del pbt
        cs = getattr(pose_stack, "constraint_set", None)
        if cs is None or cs.n_constraints == 0:
            return ConstraintState(
                pose=np.zeros((0,), np.int32),
                atom_index=np.zeros((0, 4), np.int32),
                params=np.zeros((0, 1), np.float32),
                function_slices=(),
            )
        order = np.argsort(cs.constraint_function_inds, kind="stable")
        fn_inds = cs.constraint_function_inds[order]
        atoms = cs.constraint_atoms[order]
        real = atoms[:, :, 0] >= 0
        offset = np.asarray(pose_stack.block_coord_offset)[
            np.maximum(atoms[:, :, 0], 0), np.maximum(atoms[:, :, 1], 0)
        ]
        bounds = np.searchsorted(fn_inds, np.arange(len(cs.constraint_functions) + 1))
        return ConstraintState(
            pose=atoms[:, 0, 0].astype(np.int32),
            atom_index=np.where(real, offset + atoms[:, :, 2], 0).astype(np.int32),
            params=cs.constraint_params[order],
            function_slices=tuple(
                (fn, int(bounds[i]), int(bounds[i + 1]))
                for i, fn in enumerate(cs.constraint_functions)
                if bounds[i + 1] > bounds[i]
            ),
        )

    def __call__(
        self,
        pose_stack: Any,
        term_state: ConstraintState,
        coords_override: Optional[jax.Array] = None,
    ) -> dict[ScoreType, jax.Array]:
        coords = pose_stack.coords if coords_override is None else coords_override
        n_poses = coords.shape[0]
        if not term_state.function_slices:
            return {ScoreType.constraint: jnp.zeros((n_poses,), dtype=jnp.float32)}
        pose = jnp.asarray(term_state.pose)
        atoms = coords[pose[:, None], jnp.asarray(term_state.atom_index)]  # [n, 4, 3]
        params = jnp.asarray(term_state.params, dtype=coords.dtype)
        scores = jnp.concatenate(
            [
                fn(atoms[start:stop], params[start:stop])
                for fn, start, stop in term_state.function_slices
            ]
        )
        per_pose = jax.ops.segment_sum(scores, pose, num_segments=n_poses)
        return {ScoreType.constraint: per_pose.astype(jnp.float32)}


__all__ = ["ConstraintEnergyTerm", "ConstraintState"]
