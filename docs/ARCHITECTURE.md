# Architecture

jtmol is a JAX port of [tmol](https://github.com/RosettaCommons/tmol). It
replaces PyTorch and the C++/CUDA kernels with `jit`, `vmap`, `lax.scan` and
`jax.grad`, so the package has no compiled extensions and gradients come from
differentiating the forward pass.

## Package layout

```
jtmol/
  types/        pytree helpers (@pytree_dataclass over attrs classes)
  database/     ChemicalDatabase + ScoringDatabase YAML loaders
  chemical/     RefinedResidueType, ideal_coords, all_bonds, patched_chemdb
  pose/         PoseStack, PackedBlockTypes, PoseStackBuilder
  kinematics/   KinForest / KinDOF, forward_kin / inverse_kin, FoldForest
  score/        beta_nov2016_cart energy terms and ScoreFunction
  nonbonded/    pair terms on a Verlet neighbour list (the fast path)
  io/           structure files, AtomArray conversion, pose construction
  ligand/       ligand params from .tmol, MOL2 or SMILES
  optimization/ L-BFGS with an Armijo line search, one history per pose
  pack/         Rotamer packer and sequence design
  relax/        FastRelax protocol
  analysis/     Hessians, normal modes, gradient-norm quality score
```

### `jtmol.types`

`@pytree_dataclass` wraps an `attrs.define` class and registers it with
`jax.tree_util`. Array fields are children (leaves). Everything else is static
aux. Every container below passes through `jit`, `vmap`, `grad` and `lax.scan`
because of this one mechanism.

### `jtmol.database`

`ParameterDatabase` holds a `ScoringDatabase` and a patched
`ChemicalDatabase`, loaded from upstream's YAML tree in
`database/default/`. `get_default()` caches the parse. `ScoringDatabase`
bundles the parameters of each term (LJLK, hbond, elec, dunbrack, rama,
omega, cartbonded, genbonded, disulfide, na_torsion, metal_coordination,
ref).

### `jtmol.chemical`

`RefinedResidueType` extends the raw YAML record with derived lookup
tables (bond lists, path distances via `scipy.sparse.csgraph`, ideal
coords built from internal coords).

### `jtmol.pose`

`PoseStack` is a frozen pytree of `coords`, `block_coord_offset`,
`inter_residue_connections`, `inter_block_bondsep`, and
`block_type_ind` with a `PackedBlockTypes` palette. Immutable: every
update returns a new `PoseStack`. `PackedBlockTypes` flattens the
residue-type palette into block-indexed arrays and is itself a pytree.

### `jtmol.kinematics`

`KinForest` and `KinDOF` are pytrees. `forward_kin` composes per-atom
4x4 homogeneous transforms down the tree one depth generation at a time,
with `lax.scan` over the generations and `vmap` within one. `inverse_kin`
is `vmap`-parallel across atoms. Gradients come from `jax.grad`.

### `jtmol.score`

`ScoreFunction` holds weights and lazily imports terms. Each term
implements `setup_for_pose_stack` and `__call__`. Subpackages: `ljlk`,
`elec`, `hbond`, `lk_ball`, `dunbrack`, `backbone_torsion` (rama +
omega), `cartbonded`, `genbonded`, `disulfide`, `ref`, `na_torsion`, `metal`,
`constraint`. `beta2016_score_function()` reads the 25 weights of upstream's
`beta2016.sfxn` at tmol v1.0.0. `gen_bond_length` and `gen_bond_angle` are
jtmol's own channels and have no weight there. `scoring_module.py` renders
whole-pose and block-pair scoring modules. Each term's block-pair rule is in
the `block_pairs.py` next to it.

### `jtmol.nonbonded`

`ScoreFunction` evaluates pair terms over all N² atom pairs. This package
evaluates the same nine pair channels on a Verlet list with a skin, for one
topology with many conformations (`setup_s2`). `jtmol.fast_scorer` combines
it with the remaining channels into one compiled function.
`jtmol.batch_scorer` lays the lists of many different structures end to
end, as the lists of one large set of atoms, and scores them in one compiled
call. On an accelerator, compiled calls also build their lists
(`device_setup.py`).

### `jtmol.io`, `optimization`, `pack`, `relax`

Structure files in and out through biotite AtomArrays. L-BFGS with an
Armijo line search and a separate history per pose. Rotamer packer with
sequence design. FastRelax on the MonomerRelax2019 schedule wrapping pack +
min.
