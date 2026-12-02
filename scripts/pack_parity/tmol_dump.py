"""Dump tmol 1.0.0 packer intermediates for one structure.

Run with the tmol interpreter:
    python tmol_dump.py <pdb>[,<pdb>...] <outdir> [repack|design:<block>,<block>,...|opth]

Several files, separated by commas, make one stack with a pose per file.

``opth`` is the hydrogen-placement task of a load with ``no_optH=False``,
built on the pose loaded with ``no_optH=True``. ``+cst`` after the mode
adds coordinate constraints on the mainchain, one harmonic constraint
within a block and one between two blocks, and gives the constraint term a
weight. ``+ex`` expands chi 1 and chi 2 of every Dunbrack rotamer.

With the environment variable ``LIGAND_PARAMS`` the residues outside the
database are prepared at load: from that params file, or by tmol itself
(``ligand_seed=0``) when the variable is empty, and the pose keeps its input
hydrogens in every mode. ``common.py`` reads the same variable.

Writes the packer task, the rotamer set, the per-term sparse rotamer energies
and the interaction graph, with block types named so the reader does not
depend on upstream's block-type numbering.
"""

import json
import os
import pathlib
import sys

import numpy as np
import torch
import tmol
from tmol.pack._packer_task import PackerPalette, PackerTask, SetPackerTask
from tmol.pack._pack_rotamers import _calculate_packer_energies
from tmol.pack.rotamer._build_rotamers import build_rotamers
from tmol.pack.rotamer._fixed_aa_chi_sampler import FixedAAChiSampler
from tmol.pack.rotamer._include_current_sampler import IncludeCurrentSampler
from tmol.pack.rotamer.dunbrack._dunbrack_chi_sampler import (
    create_dunbrack_sampler_from_database,
)

pdb, out = sys.argv[1], pathlib.Path(sys.argv[2])
mode = sys.argv[3] if len(sys.argv) > 3 else "repack"
mode, *flags = mode.split("+")
constrained = "cst" in flags
out.mkdir(parents=True, exist_ok=True)
dev = torch.device("cpu")
torch.set_num_threads(4)

ligand_params = os.environ.get("LIGAND_PARAMS")
param_db = None
if ligand_params is None:
    poses = [tmol.pose_stack_from_file(p, dev, no_optH=mode == "opth") for p in pdb.split(",")]
else:
    kw = {"ligand_params_files": [ligand_params]} if ligand_params else {"ligand_seed": 0}
    pose, context = tmol.pose_stack_from_file(
        pdb, dev, no_optH=True, prepare_ligands=True, return_context=True, **kw
    )
    poses, param_db = [pose], context.parameter_database
if len(poses) == 1:
    pose = poses[0]
else:
    from tmol.pose._pose_stack_builder import PoseStackBuilder

    pose = PoseStackBuilder.from_poses(poses, dev)
sfxn = tmol.beta2016_score_function(dev, param_db=param_db)
if constrained:
    import attrs
    from tmol.score._score_types import ScoreType
    from tmol.score.constraint._constraint_energy_term import ConstraintEnergyTerm
    from tmol.score.constraint._utility import create_mainchain_coordinate_constraints

    pose = create_mainchain_coordinate_constraints(pose)
    # The same atom indices as common.add_test_constraints on the jtmol side.
    cs = pose.constraint_set.add_constraints(
        ConstraintEnergyTerm.harmonic,
        torch.tensor([[[0, 2, 4], [0, 2, 7]], [[0, 1, 6], [0, 4, 6]]], dtype=torch.int32),
        torch.tensor([[2.0, 0.5], [6.0, 1.0]]),
    )
    pose = attrs.evolve(pose, constraint_set=cs)
    sfxn.set_weight(ScoreType.constraint, 1.0)
pbt = pose.packed_block_types
names = [bt.name for bt in pbt.active_block_types]

task = PackerTask(pose, PackerPalette())
if mode == "opth":
    from tmol.pack.rotamer._opth_sampler import OptHSampler

    opth = OptHSampler()
    task.restrict_to_repacking()
    real = pose.block_type_ind64 >= 0
    covered = real & opth.defines_rotamers_for_bts(pbt, pose.block_type_ind64.clamp_min(0))
    task.add_conformer_sampler_by_block_mask(opth, covered)
    task.disable_packing_by_block_mask(real & ~covered)
elif mode == "repack":
    task.restrict_to_repacking()
else:
    blocks = [int(b) for b in mode.split(":")[1].split(",")]
    mask = torch.ones((pose.n_poses, pose.max_n_blocks), dtype=torch.bool)
    mask[0, blocks] = False
    task.restrict_to_repacking(mask)
if mode != "opth":
    task.add_conformer_sampler(create_dunbrack_sampler_from_database(sfxn._param_db, dev))
    task.add_conformer_sampler(FixedAAChiSampler())
    task.add_conformer_sampler(IncludeCurrentSampler())
if "ex" in flags:
    task.or_expand_chi(0)
    task.or_expand_chi(1)

np.savez(
    out / "task.npz",
    block_type_ind=pose.block_type_ind.numpy(),
    n_considered=task.per_block_n_considered_block_types.numpy(),
    considered=task.per_block_considered_block_types.numpy(),
    is_orig=task.per_block_considered_block_types_is_orig.numpy(),
    rtr_mask=task.restrict_to_repacking_masks.numpy(),
    allowed=task.per_block_is_block_type_allowed.numpy(),
    coords=pose.coords.numpy(),
    block_coord_offset=pose.block_coord_offset.numpy(),
)
(out / "block_type_names.json").write_text(json.dumps(names))
(out / "atom_names.json").write_text(
    json.dumps({bt.name: [a.name for a in bt.atoms] for bt in pbt.active_block_types})
)

set_task = SetPackerTask.from_packer_task(task)
pose, rs = build_rotamers(pose, set_task, pbt.chem_db)
np.savez(
    out / "rotamers.npz",
    n_rots_for_block=rs.n_rots_for_block.numpy(),
    rot_offset_for_block=rs.rot_offset_for_block.numpy(),
    pose_for_rot=rs.pose_for_rot.numpy(),
    block_ind_for_rot=rs.block_ind_for_rot.numpy(),
    block_type_ind_for_rot=rs.block_type_ind_for_rot.numpy(),
    coord_offset_for_rot=rs.coord_offset_for_rot.numpy(),
    coords=rs.coords.numpy(),
)
print("rotamers", rs.n_rotamers_total, "atoms", rs.coords.shape[0])

# Per-term unweighted sparse rotamer energies.
sfxn.pre_work_initialization(pose)
terms = {}
for term in sfxn.all_terms():
    module = term.render_rotamer_scoring_module(pose, rs)
    scores, indices = module.forward(rs.coords)
    sts = [st.name for st in term.score_types()]
    for i, st in enumerate(sts):
        terms[st + "_val"] = scores[i].detach().numpy()
        terms[st + "_ind"] = indices.detach().numpy()
    print(type(term).__name__, sts, tuple(scores.shape))
np.savez(out / "term_energies.npz", **terms)
(out / "weights.json").write_text(
    json.dumps({st.name: float(w) for st, w in zip(sfxn.all_score_types(), sfxn.weights_tensor())})
)

(
    tables,
    rotamer_for_nonmolten_block,
    n_molten,
    bc_rot_offset_for_molten_block,
    bc_rot_to_orig_rot,
    _collapse,
    bg_bg,
    _t2,
    _t3,
) = _calculate_packer_energies(pose, sfxn, rs, set_task)
np.savez(
    out / "graph.npz",
    pose_n_res=tables.pose_n_res.numpy(),
    pose_n_rotamers=tables.pose_n_rotamers.numpy(),
    nrotamers_for_res=tables.nrotamers_for_res.numpy(),
    oneb_offsets=tables.oneb_offsets.numpy(),
    res_for_rot=tables.res_for_rot.numpy(),
    chunk_size=tables.chunk_size,
    neighbor_row_offsets=tables.neighbor_row_offsets.numpy(),
    neighbor_blocks=tables.neighbor_blocks.numpy(),
    neighbor_chunk_offset_offsets=tables.neighbor_chunk_offset_offsets.numpy(),
    chunk_offsets=tables.chunk_offsets.numpy(),
    energy1b=tables.energy1b.numpy(),
    energy2b=tables.energy2b.numpy(),
    rotamer_for_nonmolten_block=rotamer_for_nonmolten_block.numpy(),
    bc_rot_to_orig_rot=bc_rot_to_orig_rot.numpy(),
    bg_bg=bg_bg.numpy(),
)
torch.save(tables, out / "tables.pt")
print("molten blocks", int(n_molten[0]), "1b", tables.energy1b.shape, "2b", tables.energy2b.shape)
