"""FastRelax: repeated side-chain packing and minimization.

Port of ``tmol/relax/_fast_relax.py``. Each repeat walks the MonomerRelax2019
schedule, which ramps the repulsive weight ``fa_ljrep`` from a small fraction
to its full value while an active constraint weight is ramped down. After
each repeat the lower-scoring of the new and the best conformation so far is
kept independently for every pose of the stack.
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Callable, Optional, Sequence, Union

import jax.numpy as jnp
import numpy as np

from jtmol.kinematics.fold_forest import FoldForest
from jtmol.kinematics.move_map import CartesianMoveMap, MoveMap
from jtmol.optimization.minimizers import CartesianMinimizer, KinematicMinimizer
from jtmol.score.score_types import ScoreType

RelaxScheduleEntry = Union[float, int, dict]

# Jack Maguire's tuned MonomerRelax2019 schedule. Fractions scale the score
# function's initial fa_rep and constraint weights at each pack-minimize
# stage; min_rtol is the stage's minimizer relative tolerance.
DEFAULT_RELAX_SCHEDULE = [
    {"fa_rep_pack_frac": 0.040, "fa_rep_min_frac": 0.051, "cst_frac": 1.0, "min_rtol": 0.01},
    {"fa_rep_pack_frac": 0.265, "fa_rep_min_frac": 0.280, "cst_frac": 0.5, "min_rtol": 0.01},
    {"fa_rep_pack_frac": 0.559, "fa_rep_min_frac": 0.581, "cst_frac": 0.0, "min_rtol": 0.01},
    {"fa_rep_pack_frac": 1.000, "fa_rep_min_frac": 1.000, "cst_frac": 0.0, "min_rtol": 5e-4},
]  # fmt: skip

# Kinematic relax convergence: one small relative step at max |gradient| below
# 1 kcal/mol per degree (expressed per radian); rtol is overridden per stage.
KINEMATIC_RELAX_LBFGS_OPTIONS = {
    "rtol": 0.01,
    "atol": None,
    "patience": 1,
    "gradtol": 180.0 / np.pi,
}


def _normalize_schedule(
    schedule: Sequence[RelaxScheduleEntry],
    constrain: bool = False,
    ramp_constraints: bool = False,
) -> list:
    """Turn schedule entries into ``(pack, minimize, constraint, min_rtol)`` rows.

    An entry is a number, used for both fa_rep fractions, or a dict with
    ``fa_rep_pack_frac``, ``fa_rep_min_frac`` and optionally ``cst_frac`` and
    ``min_rtol``. Without ``cst_frac`` an active constraint weight is either
    held, or ramped from 1 to 0 over the first half of the schedule.
    """

    def constraint_fraction(step_index: int) -> float:
        if not constrain:
            return 0.0
        if not ramp_constraints:
            return 1.0
        n_steps = len(schedule)
        if step_index > n_steps // 2:
            return 0.0
        return 1 - step_index / (n_steps / 2)

    normalized = []
    for i, entry in enumerate(schedule):
        if isinstance(entry, (int, float)):
            normalized.append((float(entry), float(entry), constraint_fraction(i), None))
        elif isinstance(entry, dict):
            constraint = float(entry["cst_frac"]) if "cst_frac" in entry else constraint_fraction(i)
            min_rtol = entry.get("min_rtol")
            normalized.append(
                (
                    float(entry["fa_rep_pack_frac"]),
                    float(entry["fa_rep_min_frac"]),
                    constraint,
                    None if min_rtol is None else float(min_rtol),
                )
            )
        else:
            raise ValueError(
                "Schedule entry must be a number or a dict with keys"
                " 'fa_rep_pack_frac', 'fa_rep_min_frac', and optionally 'cst_frac'"
                f" and 'min_rtol', got {type(entry)}"
            )
    return normalized


class CartesianRelaxMinimizer:
    """FastRelax minimization of atom coordinates.

    Reuses the compiled scorer while the pose topology is unchanged.

    Args:
        move_map: atoms free to move; ``None`` frees every atom.
    """

    def __init__(self, move_map: Optional[CartesianMoveMap] = None):
        if move_map is None:
            move_map = CartesianMoveMap()
        if not isinstance(move_map, CartesianMoveMap):
            raise TypeError(
                f"CartesianRelaxMinimizer needs a CartesianMoveMap, got "
                f"{type(move_map).__name__}; use KinematicRelaxMinimizer for a MoveMap"
            )
        self.move_map = move_map
        self.minimizer = CartesianMinimizer()

    def release_retained_state(self) -> None:
        self.minimizer.release_retained_state()

    def __call__(
        self, pose_stack: Any, sfxn: Any, *, verbose: bool = False, rtol: Optional[float] = None
    ) -> Any:  # fmt: skip
        # Cartesian relax keeps the L-BFGS default convergence.
        del rtol
        return self.minimizer(
            pose_stack,
            sfxn,
            coord_mask=self.move_map.coord_mask,
            verbose=verbose,
            optimizer_kwargs={"verbose": verbose},
        )


class KinematicRelaxMinimizer:
    """FastRelax minimization of kinematic DOFs (torsions and jumps).

    Reuses the compiled scorer while the pose topology is unchanged.

    Args:
        move_map: torsions and jumps free to move; ``None`` frees every
            mainchain and sidechain torsion and every jump.
        fold_forest: kinematic tree; ``None`` uses
            :meth:`FoldForest.reasonable_fold_forest` of each minimized stack.
    """

    def __init__(
        self,
        move_map: Optional[MoveMap] = None,
        fold_forest: Optional[FoldForest] = None,
    ):
        if move_map is not None and not isinstance(move_map, MoveMap):
            raise TypeError(
                f"KinematicRelaxMinimizer needs a MoveMap, got "
                f"{type(move_map).__name__}; use CartesianRelaxMinimizer for a "
                "CartesianMoveMap"
            )
        self.move_map = move_map
        self.fold_forest = fold_forest
        self.minimizer = KinematicMinimizer()

    def release_retained_state(self) -> None:
        self.minimizer.release_retained_state()

    def __call__(
        self, pose_stack: Any, sfxn: Any, *, verbose: bool = False, rtol: Optional[float] = None
    ) -> Any:  # fmt: skip
        move_map = self.move_map
        if move_map is None:
            move_map = MoveMap.from_pose_stack(pose_stack)
            move_map.move_all_mc = True
            move_map.move_all_sc = True
            move_map.move_all_jumps = True
        fold_forest = self.fold_forest
        if fold_forest is None:
            fold_forest = FoldForest.reasonable_fold_forest(pose_stack)
        options = dict(KINEMATIC_RELAX_LBFGS_OPTIONS, verbose=verbose)
        if rtol is not None:
            options["rtol"] = rtol
        return self.minimizer(
            pose_stack, sfxn, fold_forest, move_map, verbose=verbose, optimizer_kwargs=options
        )


def _pack(pose_stack, sfxn, packer_palette, task_operations, verbose):
    """Repack the side chains. The only place FastRelax calls the packer."""
    from jtmol.pack.packer import pack_rotamers
    from jtmol.pack.packer_task import PackerTask

    task = PackerTask(pose_stack, packer_palette)
    for operation in task_operations:
        operation(task)
    return pack_rotamers(pose_stack, sfxn, task, verbose)


def _set_weight(sfxn, score_type, weight: float) -> None:
    # Setting a weight registers the score type's term, so a zero constraint
    # weight is not written to a score function that has no constraint term.
    if weight != sfxn.get_weight(score_type):
        sfxn.set_weight(score_type, weight)


def fast_relax(
    pose_stack: Any,
    sfxn: Any,
    *,
    minimizer: Optional[Callable] = None,
    packer_palette: Optional[Any] = None,
    task_operations: Optional[Sequence[Callable]] = None,
    num_repeats: int = 2,
    ramp_constraints: Optional[bool] = None,
    schedule: Optional[Sequence[RelaxScheduleEntry]] = None,
    release_between_stages: bool = True,
    verbose: bool = False,
) -> Any:
    """Relax poses through repeated side-chain packing and minimization.

    Args:
        pose_stack: input poses.
        sfxn: packing and minimization score function. Constraints are active
            only when its constraint weight is nonzero.
        minimizer: a :class:`CartesianRelaxMinimizer` (the default, every atom
            free), a :class:`KinematicRelaxMinimizer`, or any callable
            ``(pose_stack, sfxn, *, verbose, rtol=None) -> pose_stack``. If it
            has ``release_retained_state()``, that is called after each stage
            when ``release_between_stages`` is set.
        packer_palette: residue types available to the packer. Defaults to
            a :class:`~jtmol.pack.packer_task.PackerPalette`.
        task_operations: callables that configure each stage's
            :class:`~jtmol.pack.packer_task.PackerTask` in place. By default
            every residue is repacked with Dunbrack rotamers, the fixed
            conformer of residues with no heavy-atom chi, and its current
            conformation.
        num_repeats: number of complete pack-minimize ramps.
        ramp_constraints: ramp an active constraint weight to zero. Defaults
            to true; the input weight is restored after relaxation.
        schedule: numeric fa_rep fractions or dictionaries with separate
            pack, minimize, and optional constraint fractions and
            ``min_rtol``. Defaults to :data:`DEFAULT_RELAX_SCHEDULE`.
        release_between_stages: drop the minimizer's score-function setup and
            compiled energy after each stage. This frees memory during
            packing and costs a setup and a compilation per stage; turn it
            off when that cost dominates, as it does for small poses.
        verbose: print timing information for each step.

    Returns:
        The best-scoring relaxed poses across all repeats.
    """
    if schedule is None:
        schedule = DEFAULT_RELAX_SCHEDULE

    constraint_weight_start = sfxn.get_weight(ScoreType.constraint)
    use_constraints = constraint_weight_start != 0
    if not use_constraints and ramp_constraints:
        warnings.warn(
            "ramp_constraints is True but sfxn's 'constraint' weight is 0;"
            " no constraints will be used.",
            stacklevel=2,
        )
    if ramp_constraints is None:
        ramp_constraints = True

    steps = _normalize_schedule(schedule, use_constraints, ramp_constraints)
    if not steps:
        raise ValueError("Relax schedule must contain at least one step.")
    final_min_frac = steps[-1][1]
    if abs(final_min_frac - 1.0) > 1e-6:
        warnings.warn(
            f"Final schedule step has fa_rep min fraction {final_min_frac:.4f}, not 1.0!",
            stacklevel=2,
        )

    if task_operations is None:
        from jtmol.pack.packer import repack_operation

        task_operations = [repack_operation(sfxn.param_db)]

    fa_rep_start = float(sfxn.get_weight(ScoreType.fa_ljrep))
    best_score = sfxn(pose_stack)
    best_ps = pose_stack
    if minimizer is None:
        minimizer = CartesianRelaxMinimizer()

    ps = pose_stack
    try:
        for _ in range(num_repeats):
            for pack_frac, min_frac, cst_frac, min_rtol in steps:
                ps = _relax_pack_min_step(
                    pose_stack=ps,
                    sfxn=sfxn,
                    packer_palette=packer_palette,
                    fa_rep_pack_weight=pack_frac * fa_rep_start,
                    fa_rep_min_weight=min_frac * fa_rep_start,
                    cst_weight=cst_frac * constraint_weight_start,
                    task_operations=task_operations,
                    minimizer=minimizer,
                    verbose=verbose,
                    release_between_stages=release_between_stages,
                    min_rtol=min_rtol,
                )
            best_ps, best_score = _accept_best(sfxn, best_ps, best_score, ps, verbose)
            ps = best_ps
    finally:
        # The score function is the caller's: leave its weights as they came.
        _set_weight(sfxn, ScoreType.fa_ljrep, fa_rep_start)
        _set_weight(sfxn, ScoreType.constraint, constraint_weight_start)
    return ps


def _relax_pack_min_step(
    pose_stack,
    sfxn,
    packer_palette,
    fa_rep_pack_weight: float,
    fa_rep_min_weight: float,
    cst_weight: float,
    task_operations,
    minimizer,
    verbose: bool,
    release_between_stages: bool = True,
    min_rtol: Optional[float] = None,
):
    """One weighted packing and minimization stage."""
    start_time = time.perf_counter()
    _set_weight(sfxn, ScoreType.fa_ljrep, fa_rep_pack_weight)
    _set_weight(sfxn, ScoreType.constraint, cst_weight)
    if verbose:
        print(
            f"packing with fa_rep of {fa_rep_pack_weight: .2f} and constraint"
            f" weight of {cst_weight: .2f}"
        )
    packed_pose_stack = _pack(pose_stack, sfxn, packer_palette, task_operations, verbose)
    pack_time = time.perf_counter()

    _set_weight(sfxn, ScoreType.fa_ljrep, fa_rep_min_weight)
    if verbose:
        print(
            f"minimizing with fa_rep of {fa_rep_min_weight: .2f} and constraint"
            f" weight of {cst_weight: .2f}"
        )
    stage_kwargs = {} if min_rtol is None else {"rtol": min_rtol}
    minimized_pose_stack = minimizer(packed_pose_stack, sfxn, verbose=verbose, **stage_kwargs)
    if release_between_stages:
        release_retained_state = getattr(minimizer, "release_retained_state", None)
        if release_retained_state is not None:
            release_retained_state()
    if verbose:
        end_time = time.perf_counter()
        print(
            f"pack-min {end_time - start_time: .2f} packing"
            f" {pack_time - start_time: .2f} min {end_time - pack_time: .2f}"
        )
    return minimized_pose_stack


def _accept_best(sfxn, best_pose_stack, best_pose_score, candidate_pose_stack, verbose=False):
    """Keep the lower-scoring conformation independently for each pose.

    Returns the updated best poses and their scores, ``[n_poses]``.
    """
    candidate_score = sfxn(candidate_pose_stack)
    better = np.asarray(candidate_score < best_pose_score)
    if not better.any():
        return best_pose_stack, best_pose_score
    if verbose:
        print("accepting new best scores")
        print(f" old best score: {np.asarray(best_pose_score)[better]}")
        print(f" new best score: {np.asarray(candidate_score)[better]}")

    def select(name):
        best = jnp.asarray(getattr(best_pose_stack, name))
        candidate = jnp.asarray(getattr(candidate_pose_stack, name))
        if name == "coords":
            # a packed block type can change a pose's atom count
            width = max(best.shape[1], candidate.shape[1])
            best = jnp.pad(best, ((0, 0), (0, width - best.shape[1]), (0, 0)))
            candidate = jnp.pad(candidate, ((0, 0), (0, width - candidate.shape[1]), (0, 0)))
        mask = better.reshape((-1,) + (1,) * (best.ndim - 1))
        return jnp.where(mask, candidate, best)

    new_best = best_pose_stack.replace(
        **{
            name: select(name)
            for name in ("coords", "block_coord_offset", "block_coord_offset64", "block_type_ind")
        }
    )
    return new_best, jnp.where(better, candidate_score, best_pose_score)


__all__ = [
    "DEFAULT_RELAX_SCHEDULE",
    "KINEMATIC_RELAX_LBFGS_OPTIONS",
    "CartesianRelaxMinimizer",
    "KinematicRelaxMinimizer",
    "fast_relax",
]
