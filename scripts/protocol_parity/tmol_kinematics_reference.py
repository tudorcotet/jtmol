"""Record tmol 1.0.0 kinematic forests, minimizer maps and fold-forest edges.

Run with a Python that has tmol 1.0.0, from the repository root::

    python scripts/protocol_parity/tmol_kinematics_reference.py \
        jtmol/tests/data/1ubq.pdb jtmol/tests/data/kinematics_tmol1.json

Everything is keyed by atom index into the flattened pose coordinates, so the
reader does not depend on the order of the kinematic nodes. Cases come from
``jtmol/tests/kinematics_cases.py``.
"""

import importlib.util
import json
import pathlib
import sys

import numpy
import torch
import tmol
from tmol.kinematics import PoseStackKinematicsModule
from tmol.kinematics._fold_forest import FoldForest, _build_pose_fold_forest
from tmol.kinematics._move_map import MinimizerMap, MoveMap

root = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "kinematics_cases", root / "jtmol" / "tests" / "kinematics_cases.py"
)
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)

pose = tmol.pose_stack_from_file(sys.argv[1], torch.device("cpu"))
out = {"n_atoms": int(pose.coords.shape[1]), "forests": {}, "edges": {}}

for name, edges in cases.FOLD_FORESTS.items():
    if edges is None:
        ff = FoldForest.reasonable_fold_forest(pose)
    else:
        ff = FoldForest.from_edges(numpy.array(edges, dtype=numpy.int64)[None])
    kmd = PoseStackKinematicsModule(pose, ff).kmd
    forest = kmd.forest
    node_id = forest.id.numpy()
    order = numpy.argsort(node_id)[1:]  # nodes by atom index, without the root

    def atoms(nodes):
        return node_id[nodes.numpy()[order]].tolist()

    def pairs(mask):
        return [[int(node_id[n]), int(d)] for n, d in numpy.argwhere(mask) if n > 0]

    masks = {}
    for mm_name, configure in cases.MOVE_MAPS.items():
        mm = MoveMap.from_pose_stack(pose)
        configure(mm)
        masks[mm_name] = pairs(MinimizerMap(pose, kmd, mm).dof_mask.numpy())
    out["forests"][name] = {
        "edges": ff.edges[0].tolist(),
        "parent": atoms(forest.parent),
        "frame_x": atoms(forest.frame_x),
        "frame_y": atoms(forest.frame_y),
        "frame_z": atoms(forest.frame_z),
        "doftype": forest.doftype.numpy()[order].tolist(),
        "keep_fixed": pairs(kmd.keep_atom_fixed.numpy()),
        "masks": masks,
    }
    print(name, {k: len(v) for k, v in masks.items()})

for name, case in cases.CONNECTIVITY.items():
    bti, irc, up, down, kinematic, n_conn, chains = cases.connectivity_arrays(case)
    out["edges"][name] = _build_pose_fold_forest(
        numpy.array(bti),
        numpy.array(irc),
        numpy.array(up),
        numpy.array(down),
        numpy.array(kinematic, dtype=bool),
        numpy.array(n_conn),
        numpy.array(chains, dtype=object),
    )
    print(name, out["edges"][name])

pathlib.Path(sys.argv[2]).write_text(json.dumps(out))
