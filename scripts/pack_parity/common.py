"""Shared loading for the jtmol side of the packer parity scripts."""

import json
import os
import pathlib

import numpy as np

import jtmol
from jtmol.pack.packer_task import PackerPalette, PackerTask
from jtmol.pack.rotamer import (
    FixedAAChiSampler,
    IncludeCurrentSampler,
    create_dunbrack_sampler_from_database,
)


# The parameter database of the pose ``load`` built, when the environment
# variable LIGAND_PARAMS asked for ligand preparation (see tmol_dump.py).
PARAM_DB = None


def _load_pose(path):
    global PARAM_DB
    ligand_params = os.environ.get("LIGAND_PARAMS")
    if ligand_params is None:
        return jtmol.pose_stack_from_file(path, no_optH=True)
    kw = {"ligand_params_files": [ligand_params]} if ligand_params else {"ligand_seed": 0}
    pose, context = jtmol.pose_stack_from_file(
        path, no_optH=True, prepare_ligands=True, return_context=True, **kw
    )
    PARAM_DB = context.parameter_database
    return pose


def load(ref_dir, pdb):
    """Pose with tmol's exact coordinates, the same task, and the reference arrays."""
    ref_dir = pathlib.Path(ref_dir)
    ref = {
        name: np.load(ref_dir / f"{name}.npz")
        for name in ("task", "rotamers", "graph", "term_energies")
        if (ref_dir / f"{name}.npz").exists()
    }
    tnames = json.loads((ref_dir / "block_type_names.json").read_text())
    tatoms = json.loads((ref_dir / "atom_names.json").read_text())
    # Several files, separated by commas, make one stack with a pose per file.
    poses = [_load_pose(p) for p in str(pdb).split(",")]
    pose = poses[0] if len(poses) == 1 else jtmol.PoseStackBuilder.from_poses(poses)
    pbt = pose.packed_block_types
    names = [bt.name for bt in pbt.active_block_types]
    # Same block types in the same atom order, so tmol's coordinates drop in.
    mine = [[names[i] if i >= 0 else "" for i in row] for row in np.asarray(pose.block_type_ind)]
    theirs = [[tnames[i] if i >= 0 else "" for i in row] for row in ref["task"]["block_type_ind"]]
    assert mine == theirs, "block types differ"
    for bt in pbt.active_block_types:
        assert [a.name for a in bt.atoms] == tatoms[bt.name], bt.name
    pose = pose.replace(coords=np.asarray(ref["task"]["coords"], dtype=np.float32))
    return pose, ref, names, tnames


def add_test_constraints(pose):
    """The constraints ``tmol_dump.py`` adds for a mode with ``+cst``."""
    from jtmol.score.constraint import (
        ConstraintEnergyTerm,
        create_mainchain_coordinate_constraints,
    )

    pose = create_mainchain_coordinate_constraints(pose)
    cs = pose.constraint_set.add_constraints(
        ConstraintEnergyTerm.harmonic,
        np.array([[[0, 2, 4], [0, 2, 7]], [[0, 1, 6], [0, 4, 6]]], dtype=np.int32),
        np.array([[2.0, 0.5], [6.0, 1.0]], dtype=np.float32),
    )
    return pose.replace(constraint_set=cs)


def make_task(pose, mode, param_db=None):
    from jtmol.database import ParameterDatabase

    param_db = param_db or PARAM_DB or ParameterDatabase.get_default()
    mode, *flags = mode.split("+")
    task = PackerTask(pose, PackerPalette())
    if "ex" in flags:
        task.or_expand_chi(0)
        task.or_expand_chi(1)
    if mode == "opth":
        from jtmol.pack.rotamer import OptHSampler

        opth = OptHSampler()
        task.restrict_to_repacking()
        bti = np.asarray(pose.block_type_ind)
        defines = np.array(
            [opth.defines_rotamers_for_rt(bt) for bt in pose.packed_block_types.active_block_types]
        )
        covered = (bti >= 0) & defines[np.maximum(bti, 0)]
        task.add_conformer_sampler_by_block_mask(opth, covered)
        task.disable_packing_by_block_mask((bti >= 0) & ~covered)
        return task
    if mode == "repack":
        task.restrict_to_repacking()
    else:
        blocks = [int(b) for b in mode.split(":")[1].split(",")]
        mask = np.ones((pose.n_poses, pose.max_n_blocks), dtype=bool)
        mask[0, blocks] = False
        task.restrict_to_repacking(mask)
    task.add_conformer_sampler(create_dunbrack_sampler_from_database(param_db))
    task.add_conformer_sampler(FixedAAChiSampler())
    task.add_conformer_sampler(IncludeCurrentSampler())
    return task


def rotamer_map(rs, ref_rot, names, tnames):
    """Index of tmol's rotamer for each jtmol rotamer.

    Rotamers of a block are grouped by block type, and the two libraries
    number block types differently, so match per (block, type name) in order.
    """
    out = np.full(rs.n_rotamers_total, -1, dtype=np.int64)
    n_ref = len(ref_rot["block_ind_for_rot"])
    ref_pose = ref_rot["pose_for_rot"] if "pose_for_rot" in ref_rot.files else np.zeros(n_ref, int)
    theirs = {}
    for r, (p, b, t) in enumerate(
        zip(ref_pose, ref_rot["block_ind_for_rot"], ref_rot["block_type_ind_for_rot"])
    ):
        theirs.setdefault((int(p), int(b), tnames[t]), []).append(r)
    mine = {}
    for r, (p, b, t) in enumerate(
        zip(rs.pose_for_rot, rs.block_ind_for_rot, rs.block_type_ind_for_rot)
    ):
        mine.setdefault((int(p), int(b), names[t]), []).append(r)
    assert set(mine) == set(theirs), "rotamers at different blocks or of different types"
    for key, rots in mine.items():
        assert len(rots) == len(theirs[key]), key
        out[rots] = theirs[key]
    return out


def with_reference_coords(rs, ref_rot, rmap, pbt):
    """The rotamer set with tmol's coordinates, to compare energies on equal input."""
    import attr

    coords = rs.coords.copy()
    n_atoms = np.asarray(pbt.n_atoms)[rs.block_type_ind_for_rot]
    owner = np.repeat(np.arange(rs.n_rotamers_total), n_atoms)
    atom = np.arange(owner.shape[0]) - rs.coord_offset_for_rot[owner]
    coords[rs.coord_offset_for_rot[owner] + atom] = ref_rot["coords"][
        ref_rot["coord_offset_for_rot"][rmap[owner]] + atom
    ]
    return attr.evolve(rs, coords=coords)


def reference_tables(term_energies, score_type, rmap):
    """tmol's one-body vector and dense two-body table, in jtmol's rotamer numbering."""
    ind, val = term_energies[score_type + "_ind"], term_energies[score_type + "_val"]
    n = len(rmap)
    inv = np.empty(n, dtype=np.int64)
    inv[rmap] = np.arange(n)
    r1, r2 = inv[ind[1]], inv[ind[2]]
    one = np.zeros(n)
    diag = r1 == r2
    np.add.at(one, r1[diag], val[diag])
    two = np.zeros((n, n), dtype=np.float32)
    lo, hi = np.minimum(r1, r2)[~diag], np.maximum(r1, r2)[~diag]
    np.add.at(two, (lo, hi), val[~diag])
    return one, two
