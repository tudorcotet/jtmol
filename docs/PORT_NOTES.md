# jtmol and upstream tmol

jtmol reproduces the energy function of tmol v1.0.0, tagged on 11 November
2026: the same residue types, the same score terms and the same parameter
database. Upstream here means that tag.

## Which one to use

Use tmol when you need one of the features the next section lists as absent,
or when a process does little work before it ends: tmol has no compile step,
so on a GPU host a new process gets its first result two to five times sooner
unless jtmol's compile cache holds the programs. Once compiled, jtmol scores,
minimizes and packs faster on an NVIDIA GPU and on a server CPU. On a Mac,
where tmol uses the GPU through Metal and JAX cannot, tmol is ahead only on
minimizing many conformations at once ([Speed](#speed)).

Use jtmol when throughput decides, and when the energy has to sit inside a
JAX program: as a loss next to a JAX model, under `vmap`, or when you need
second derivatives. `fast_scorer` takes reverse mode, Hessian-vector
products and `jax.hessian`, and the dense `ScoreFunction` forward mode
(`jax.jvp`) as well. tmol's compiled kernels return a stored first
derivative, so it has no Hessians or Hessian-vector products.

Energies agree with tmol 1.0.0 term by term on the same coordinates, for
proteins, nucleic acids, metal sites, D-amino acids and deprotonated
residues. [PARITY.md](PARITY.md) has the numbers.

## In tmol 1.0, absent from jtmol

| Feature | Where it lives upstream |
|---|---|
| A metal chelated inside a ligand (the iron of a heme) split out as an ion of its own | `io/_pose_stack_from_biotite.py` (`_with_chelated_metals_split`) |
| Metal geometries and sites declared by the caller (`metal_sites`), and adding or removing one coordination bond of a built pose | `io/_pose_stack_construction.py`, `io/_metal_coordination.py` |
| atom37 input for residues outside the canonical amino acids, bound to a reference structure | `io/_pose_stack_from_atomworks.py` (`pose_stack_from_atom37_and_topology`), `io/_pose_stack_from_biotite.py` (`prepare_atom37_pose_builder`) |
| Unresolved atoms kept as NaN placeholders, and protonation at a pH, through AtomWorks | `io/_atomworks_reader.py`, `io/_protonation.py` |
| Notebook viewers (`view`, `overlay_view`, `switchable_view`, `selection_gallery`) | `io/_visualize.py` |
| Apple Metal offload and CUDA graph capture | `score/_mps_offload.py`, `render_whole_pose_scoring_module(cuda_graph=...)` |

Structure input and output follow tmol 1.0.0: `pose_stack_from_file`,
`pose_stack_from_atom_array`, `atom_array_from_file`,
`atom_array_from_pose_stack`, `file_from_pose_stack` and
`file_from_atom_array` read PDB, mmCIF, binary CIF, MOL2 and SDF and write PDB
and mmCIF, through biotite. MOL2 also needs RDKit. `jtmol.io.structure_io`
lists the differences from tmol's readers. `pose_stack_from_file` and
`pose_stack_from_atom_array` pack at load as tmol's do: hydroxyl and thiol
hydrogens, ASN, GLN and HIS flips and HIS tautomers are chosen under the score
function unless `no_optH=True`, and an amino-acid side chain with missing
heavy atoms is rebuilt from Dunbrack rotamers. `pose_stack_from_pdb` and
`pose_stack_from_biotite` keep `no_optH=True` as their default. Packing
compiles on first use, about half a minute on a CPU or a GPU host, and a
second load in the same process takes a fraction of a second.
`jtmol.io.pose_stack_from_atom37` builds a pose from atom37 coordinates and is
differentiable in them, under `jit` too. The atoms the layout has no slot for
are built by `jtmol/io/build_missing_leaf_atoms.py`, the same code that builds
the hydrogens a file leaves out. `scripts/io_parity_*.py` compare poses and
files between the two programs.

DNA and RNA load and score as in tmol 1.0.0. The default palette holds the
eight nucleotides with their 5' and 3' terminus variants, and
`jtmol/score/na_torsion` provides `na_torsion` and `na_torsion_well`.
`jtmol/tests/test_nucleic_acids.py` holds tmol 1.0.0's block types, energies
and gradients for a DNA duplex, an RNA strand and a protein-DNA interface.
`extended_pose_stack_from_sequences` reads lower-case DNA letters and `a[RA]`
for RNA. The packer's nucleotide rotamer sampler is not part of this.

## In jtmol, absent from tmol

| Feature | Where it lives |
|---|---|
| Hessians, Hessian-vector products, normal modes, B-factors, vibrational entropy | `jtmol/analysis/hessian.py` |
| Pair terms on a Verlet neighbour list, exposed as `jtmol.fast_scorer` | `jtmol/nonbonded/` |
| The same for a batch of different structures, `jtmol.batch_scorer` | `jtmol/nonbonded/batch.py` |
| `beta_jan25_score_function`, with seven refit LJ atom types | `jtmol/score/__init__.py` |
| A gradient-norm quality score for a structure | `jtmol/analysis/quality.py` |
| `gen_bond_length` and `gen_bond_angle` channels for generic atoms | `jtmol/score/genbonded/` |

The two generalized-bonded channels carry unfitted force constants and have
no weight in the default score function. They are zero on the 20 amino acids
and act only on ligand atoms.

## In both, built differently

**Packer.** Both pack and design through a `PackerPalette` and `PackerTask`,
Dunbrack, fixed-amino-acid, include-current and hydrogen-placement (`OptH`)
rotamers, one-body and two-body rotamer energies from the full score function,
and a seeded multi-trajectory annealer. `mutate_residue`, `mutate_to_sequence`
and `build_missing_sidechains` sit on top. tmol scores rotamer pairs in
compiled kernels. jtmol takes each energy from the score function's own
terms, evaluated on small poses cut out of the rotamer set or, for the
atom-pair terms, on the term's pair kernel over distinct atoms. jtmol has no
samplers for nucleic acids or covalently joined groups, and no cap on the
number of chi samples of a residue. In a repack of a protein-DNA complex a
nucleotide keeps its input conformation, as it does in tmol when the task
has no nucleic-acid sampler. `scripts/pack_parity` holds the scripts that
compare the two packers stage by stage.

**Minimizers.** Both offer `run_cart_min` and `run_kin_min` with the same
arguments and the same L-BFGS: an Armijo line search and a separate history,
step length and convergence test per pose. `jtmol/tests/test_lbfgs_armijo.py`
checks the optimizer against tmol 1.0.0 evaluation by evaluation. tmol's
optimizers are `torch.optim` classes, and jtmol's take no parameters at
construction and run through `optimizer.minimize(closure, x0)`. jtmol has no
`cuda_graph` and no `value_only_line_search` option. jtmol's functions take
`fast`, on by default, which minimizes on the neighbour-list energy inside
one compiled program (see Speed) and gives the same result as the dense score
function. `jtmol/tests/test_lbfgs_compiled.py` holds that program to the same
tmol 1.0.0 trajectories as the host optimizer.

**FastRelax.** Both follow the MonomerRelax2019 schedule with the same
arguments, the same default repacking task and keep the best pose per pose.

**MoveMap.** Both have the same setters and resolve them the same way
(`jtmol/tests/test_fold_forest_move_map.py` compares the resulting masks on
four fold forests). jtmol frees a named torsion only when its central bond
is an edge of the kinematic tree, so the torsion across the cut of a cyclic
polymer frees nothing. That case has not been compared with tmol.

**Constraints.** Both attach a `ConstraintSet` to the pose stack and score
harmonic, harmonic-coordinate, bounded and circular-harmonic functions
through the `constraint` score type. Inside the packer both score a
constraint within one block on each of its rotamers and one between two
blocks on each pair of their rotamers, and leave out a constraint that spans
more blocks.

**Fold forest.** Both build the same edges from backbone connectivity, and
every other kinematic connection becomes a chemical edge. A disulfide and a
metal's bond to its donor are not kinematic, so an ion is reached by a jump.
Chains are told apart by `pdb_info.chain_labels`.

**Soft repulsion.** Both have the `soft_rep` option, which moves the point
where the LJ wall turns linear, and both ship `beta_soft.sfxn`. jtmol also
has `soft_core_rep`, which caps `fa_ljrep` per pair.

**Score functions.** Both read weights and options from `.sfxn` files
(`ScoreFunction.from_sfxn_file`), and `beta2016_score_function` loads
`beta2016.sfxn`.

**Energies per residue pair.** Both render a block-pair scoring module with
`ScoreFunction.render_block_pair_scoring_module`, which stores each pair of
residues once, at `[lower block, upper block]`, and every term has
block-pair energies, `na_torsion` and `metal_coordination` included.
jtmol's module evaluates the pair terms on neighbour lists built when it is
rendered, so its energies hold until an atom has moved more than half the
skin. `is_stale` tests for that.

**Ligands and modified residues.** `prepare_ligands=True` parameterizes small
molecules, modified amino acids in a chain, and ligands, conjugates and
glycans bonded to the protein, as tmol 1.0.0 does: from the structure's
bonds, CIF, MOL2 or SMILES, with protonation at a chosen pH, generated bonded
parameters, chi torsions, terminal forms, conjugation patches and connection
records. It needs RDKit and Open Babel, which the `ligand` extra installs. Atom
types, bonds, connections, internal-coordinate trees and charges agree with
tmol on the fixtures compared, and so do the energy terms that do not depend
on the generated conformer. tmol refines that conformer in float32 torch and
jtmol in numpy, so a seeded conformer differs slightly, and with it the ideal
bond lengths and angles of a prepared residue (median 0.007 Å and 0.6
degrees) and its `cart_lengths` and `cart_angles`. With tmol's exported
params file every term agrees on the fixtures compared. A ligand annotated
with `tmol_fragment_id` is cut into fragment blocks and
`calculate_fragment_interactions` scores each against a partner, as in tmol.
The packer repacks a prepared amino acid from the library its reference
names and its own chi samples. See [LIGANDS.md](LIGANDS.md).

**Metal ions.** The 29 ion residue types, the metal clusters and the
`metal_coordination` term are tmol 1.0.0's. At load each ion takes the
residue type of the coordination geometry its donors fit best
(`ZN_tetrahedral`, `ZN_trigonal_bipyramidal`, ...), every donor atom is
joined to the site it fills through a connection patched onto the donor's
residue type (`HIS:metal_ND1`, `CYS_DEP:metal2_SG`), and the site virtual
atoms are placed along the fitted directions (`jtmol/io/metal_detection.py`).
A bond the file declares between a metal and another residue (a PDB CONECT
record, a CIF metalc row) holds whatever its length. Ions and clusters are
outside the default palette: `PackedBlockTypes.with_residue_classes` adds
the ones a structure holds, and the donor forms are made per input. In the
packer a filled site is a pair energy of the metal's residue and the
donor's, so a rotamer that moves a donor atom pays for it.

**D-amino acids, AIB and protonation states.** The 26 D types and AIB are in
the default palette. A D residue reads the rama, omega, Dunbrack and
disulfide statistics of its L form at mirrored torsions, which is what
tmol's mirrored tables hold, and the packer builds its rotamers from the L
library in the same way. A residue's protonation state follows the
hydrogens it presents: one that has its other hydrogens and lacks the
titratable one is built as `CYS_DEP`, `HIS_DEP`, `LYS_DEP` or `TYR_DEP`,
and a chain's first residue with two hydrogens on its nitrogen takes the
neutral amino terminus (`:nterm_neutral`).

**Batching.** Both pad structures of different sizes into one `PoseStack`
with `PoseStackBuilder.from_poses`. Structures whose palettes differ, as a
protein and a structure with a metal site, are stacked on the union of their
palettes. jtmol also batches conformations of one topology with `vmap`.
`jtmol.batch_scorer` scores different structures on neighbour lists, all of
them in one compiled call up to `max_atoms` padded atoms (see
[Speed](#batches-of-different-structures)).

**Requirements.** tmol needs Python 3.12, PyTorch 2.11, AtomWorks and RDKit,
and ships compiled wheels for Linux and Apple Silicon. jtmol needs Python 3.11
and JAX 0.10.2, and RDKit and Open Babel only to prepare ligands and modified
residues. It does not use AtomWorks.

**Licence.** Both are BSD-3-Clause.

## Deviations from upstream

Each of these is a place where jtmol does something other than tmol 1.0.0 on
the same input.

**FastRelax constraint ramp.** tmol 1.0.0 reads the starting constraint
weight as a view of its weight tensor, so its ramp fractions compound and the
repeats after the first run unconstrained (upstream PR
RosettaCommons/tmol#656). jtmol scales the starting weight in every repeat
and restores it, which is what tmol documents.

**FastRelax and `fa_ljrep`.** jtmol restores the `fa_ljrep` weight on exit.
tmol leaves it at the last stage's value, which is the starting weight only
when the schedule ends at full repulsion, as the default schedule does.

**MoveMap.** tmol 1.0.0 applies an atom-level setting to `phi_p`, `theta`
and `d` and not to `phi_c` (the loop in `kinematics/compiled/compiled.impl.hh`
stops at three). jtmol applies all four.

**Names of metal donor forms.** jtmol makes the donor forms per input, so the
name of a doubly patched type follows the order of that input's donors. tmol
keeps one growing set of patches for the process, so its name for the same
type can depend on the structures loaded before. The residue types
themselves are the same.

**Protonation of a residue without hydrogens.** jtmol gives it its default
form, except a metal donor, which takes the first form whose atom can donate.
tmol asks AtomWorks for the state at pH 7.4. jtmol reads files through
biotite and has no pKa model.

**Structure files.** jtmol reads through biotite and not AtomWorks, so the
first alternate location is kept, unresolved atoms are not added as
placeholders, and `.zst` files are not read.

**Missing heavy atoms of a nucleotide.** jtmol builds one from the residue
type's internal coordinates when no other atom is built from it (OP3 of a 5'
phosphate) and raises `ValueError` otherwise. tmol grows such atoms with a
search that avoids clashes (`io/details/_build_missing_context.py`), which
jtmol does not have.

**Kinematic tree numbering.** jtmol builds the same atom tree, reference
frames and fixed degrees of freedom as tmol 1.0.0
(`jtmol/tests/test_fold_forest_move_map.py`) but numbers the nodes breadth
first, so that every parent index is lower than its child's. Upstream
partitions the tree into scan paths for a segmented GPU scan, and jtmol scans it
one depth generation at a time, which needs no compiled kernel.

**Packer bump check.** jtmol takes a rotamer's best pair energy with a
neighbouring block over every rotamer there, counting a pair with no stored
energy as zero. tmol takes it over the 16 by 16 blocks of its table that
hold stored pairs. jtmol's pair table is sparse and has no such blocks.

**Constraints on rotamers of another residue type.** A constraint names an
atom by its index within a block, and inside the packer that index is used in
every rotamer of the block. A rotamer of another residue type with fewer
atoms gets no energy in jtmol, where tmol reads past the end of the rotamer.

**Bridged metals in the packer.** The wall between two metals that hold one
donor atom of a third residue is charged to one of the two metals at its
value in the input pose, where tmol stores it as a pair energy of the two.
The two agree while no rotamer moves a metal, and jtmol has no sampler that
does.

## Speed

Where each library is faster, default beta2016 score function, against
tmol 1.0.0 in its fastest mode:

| Task | Faster | By |
|---|---|---|
| Score on a GPU, warm | jtmol | level on the energy of one or four structures, 1.3 to 8.5 times otherwise |
| Score on a CPU, warm | jtmol | 1.5 to 5.5 times |
| Minimize, warm | jtmol | 2.0 to 3.2 times on a GPU, 1.6 to 3.4 times on a CPU |
| Pack rotamers, warm | jtmol | 1.4 to 3.5 times on a GPU, 1.5 to 2.0 times on a CPU |
| First result in a new process | tmol | 2 to 5 times on a GPU host, 1.1 to 2.3 times on a laptop, and level or slower once jtmol's compile cache is filled |
| Score, minimize and pack on an Apple laptop | both | jtmol 1.1 to 3.6 times on scoring, on minimizing one structure and on repacking, tmol with Metal 1.4 times on minimizing 16 conformations at once |

Timings are warm medians and exclude compilation unless a table says
otherwise. "Gradient" is the energy and its coordinate gradient in one call.
GPU timings vary by up to 30% between hosts with the same card, so each
table comes from one container that ran both libraries. tmol has two modes
on a GPU: eager, and the replay of a captured CUDA graph
(`render_whole_pose_scoring_module(..., cuda_graph=True)`). The tables give
both, and the comparisons above take the faster.

### Scoring

jtmol scores through `jtmol.fast_scorer` and `jtmol.batch_scorer`, tmol
through `render_whole_pose_scoring_module`, both with the coordinates and
the results on the device. Milliseconds per call, energy / gradient, on an
NVIDIA A100-SXM4-80GB:

| Workload | jtmol | tmol, graph replay | tmol, eager |
|---|---:|---:|---:|
| One structure (1UBQ, 1,231 atoms) | 0.31 / 0.35 | 0.29 / 0.45 | 0.82 / 1.54 |
| 128 conformations of 1UBQ, 0.1 Å noise | 0.78 / 2.09 | 2.94 / 4.58 | 3.32 / 4.88 |
| 1UBQ, 1QYS, 2OOB and 1CGI in one batch | 0.32 / 0.53 | 0.34 / 0.80 | 1.48 / 2.12 |

The energy of one structure, or of four, is level: JAX spends about 0.1 ms
dispatching any compiled call, and the whole tmol call takes 0.29 to 0.34 ms.

On a CPU, both pinned to the same 16 cores, tmol with 16 threads, and with
one thread each:

| Workload | jtmol | tmol | jtmol, one thread | tmol, one thread |
|---|---:|---:|---:|---:|
| One structure | 2.8 / 6.3 | 7.9 / 16.0 | 2.6 / 6.4 | 7.6 / 12.5 |
| 16 conformations | 9.9 / 15.1 | 24.4 / 58.2 | 49 / 111 | 106 / 169 |
| 4 different structures | 6.6 / 15.5 | 18.5 / 46.6 | 11.0 / 27.0 | 55.6 / 87.9 |
| 16 structures of about 95 residues | 8.5 / 15.9 | 29.4 / 66.5 | 32 / 73 | 138 / 219 |
| 64 structures of about 95 residues | 18.1 / 43.0 | 100 / 197 | | |
| 16 structures of 54 to 370 residues | 11.0 / 28.0 | 39.4 / 84.4 | 43 / 100 | 195 / 308 |
| 64 structures of 54 to 370 residues | 29.4 / 72.2 | 162 / 329 | | |

On a CPU jtmol splits a call into parts that run side by side on threads.

tmol optimizes hydrogen placement when it loads a structure and
`pose_stack_from_pdb` does not, so each row is the same workload for both
and not the same energy.

`ScoreFunction`, the dense path, evaluates every atom pair and takes about
300 ms for the gradient of 1UBQ on a laptop CPU.

`fast_scorer` pads its arrays to sizes on a geometric grid of ratio 1.25 in
the atom count. Structures whose atom counts share a cell run one compiled
function, and so does a rebuilt neighbour list or a reweighted score
function. `fast_scorer(..., exact_shapes=True)` leaves the padding out and
compiles for that structure alone.

Reverse mode turns a gather into a scatter-add, which is slow on a GPU. The
pair terms and the cartbonded term sum their forces onto atoms through
per-atom tables of the list entries at each atom, one gather and one sum
(`jtmol/score/common/take.py`). On a CPU the scatter is the faster of the
two, so the tables are built on other backends only. On a GPU the energy
and gradient of up to 2^17 atoms run as one CUDA graph whose kernels XLA
schedules side by side.

A rebuilt neighbour list reads the count-pair separations of its pairs from
a table of the pairs fewer than six bonds apart, built once per topology. A
scorer for a structure whose chemistry the process has seen reuses all that
does not depend on the coordinates and only builds its lists.

```bash
python benchmarks/bench_fast_vs_tmol.py --backend jtmol --out jtmol.json
python benchmarks/bench_fast_vs_tmol.py --backend tmol --device cuda --out tmol.json
python benchmarks/bench_fast_vs_tmol.py --compare jtmol.json tmol.json
```

Each backend runs in its own environment: tmol 1.0 pins biotite 2.0.0 and
jtmol is tested on biotite 1.x.

### Minimization

`run_cart_min`, `run_kin_min` and the FastRelax minimizers hold the energy,
its gradient and the whole L-BFGS iteration in one compiled program
(`jtmol/optimization/lbfgs_compiled.py`), which also builds the neighbour
lists. Each evaluation also returns a test that no atom has moved more than
half the skin from a reference of the list. An evaluation that fails the
test is discarded, the list is built again at that point and the evaluation
is repeated, so every energy the optimizer uses is the dense one.
Conformations of one topology share one list, the union of theirs. A stack
of different structures has one list per pose. One compilation serves every
structure in a size bucket.

Wall time of a `run_cart_min` call, 100 iterations on 1UBQ, in seconds. Every
call builds a new minimizer, as a user's call does. The 16 and 128 poses are
1UBQ with 0.1 Å of noise, in one stack.

| Hardware | Poses | jtmol | tmol, graph replay | tmol, eager |
|---|---:|---:|---:|---:|
| NVIDIA A100 | 1 | 0.072 | 0.232 | 0.403 |
| NVIDIA A100 | 16 | 0.171 | 0.348 | 0.447 |
| NVIDIA A100 | 128 | 0.603 | 1.185 | 1.208 |
| 16 CPU cores | 1 | 1.01 | | 2.95 |
| 16 CPU cores | 16 | 3.10 | | 10.64 |
| one CPU thread | 1 | 1.30 | | 2.11 |

Through the dense score function the same 100 iterations take minutes.

### Packing

A warm `pack_rotamers` in seconds, jtmol and tmol 1.0.0 in one container
each for the CPU and the GPU rows, both pinned to the same 16 cores on the
CPU. "Design" lets every fourth residue of 1UBQ
(11,889 rotamers) or every sixteenth of 1CGI (15,808) change type, and
repacking has 2,080 and 7,323 rotamers.

| Hardware | Task | jtmol | tmol |
|---|---|---:|---:|
| NVIDIA A100 | repack 1UBQ | 0.087 | 0.119 |
| NVIDIA A100 | repack 1CGI | 0.184 | 0.256 |
| NVIDIA A100 | design 1UBQ | 0.53 | 1.26 |
| NVIDIA A100 | design 1CGI | 0.39 | 1.36 |
| 16 CPU cores | repack 1UBQ | 0.29 | 0.43 |
| 16 CPU cores | repack 1CGI | 0.90 | 1.45 |
| 16 CPU cores | design 1UBQ | 5.25 | 10.39 |
| 16 CPU cores | design 1CGI | 3.57 | 6.36 |
| one CPU thread | repack 1UBQ | 2.41 | 3.98 |

With one thread tmol anneals a single trajectory on another schedule and
jtmol the whole funnel. On the GPU the rotamers are folded, their distinct
atoms found, every energy computed and the assignment annealed without
leaving the device, while the host samples the rotamer library and lists
the blocks that are near. A task of similar size and each FastRelax stage reuse
the compiled code.

### Batches of different structures

`jtmol.batch_scorer(poses)` lays the lists of the structures end to end, with
the atoms of each at an offset, so that they are the lists of one large set
of atoms, and one compiled program scores them in one launch. A call holds
structures of any sizes, at most `max_atoms` (2^19) padded atoms, and a
larger batch is dealt into calls of equal shapes. Every list is cut into equal
chunks, a structure fills whole chunks, and the energy of a structure is the
sum of its chunks. The lengths of the lists follow from two numbers on a
size grid, so batches whose totals fall in the same cells share compiled
code however their sizes are mixed. The scorer evaluates the coordinates it
was built from and no others, so its lists carry no skin. Each energy and
gradient equals `fast_scorer` on that structure alone to floating-point
reduction order (`jtmol/tests/test_batch_scorer.py`), and padding adds
exactly zero.

On an accelerator the arrays of the structures are built by compiled calls
from their block types, connections and coordinates
(`jtmol/nonbonded/device_setup.py`), after one structure of each size cell
has been set up on the host to give their layout. A structure those calls do
not serve, such as one with a metal site or a nucleotide, is set up on the
host.

tmol pads the same poses into one `PoseStack` with
`PoseStackBuilder.from_poses` and scores it with
`render_whole_pose_scoring_module`.

The inputs are sequence variants of single-chain test proteins of upstream,
redesigned at a random fifth of their positions and repacked by
`tmol.mutate_to_sequence`, with hydrogens, not minimized. "One size" is 1QYS
and 5UMR, 92 and 97 residues, about 1,540 atoms each. "Mixed" is eleven
proteins of 54 to 370 residues taken in turn.

NVIDIA A100-SXM4-80GB, milliseconds per batch, energy / gradient:

| Batch | jtmol | tmol, graph replay | tmol, eager |
|---|---:|---:|---:|
| One size, 16 | 0.44 / 0.64 | 0.58 / 1.18 | 1.37 / 2.08 |
| One size, 64 | 0.62 / 1.34 | 2.02 / 3.20 | 2.69 / 3.87 |
| One size, 256 | 1.18 / 3.67 | 7.69 / 11.42 | 9.65 / 12.51 |
| One size, 512 | 2.30 / 7.44 | 15.97 / 22.79 | 16.77 / 24.82 |
| Mixed, 16 | 0.46 / 0.74 | 0.85 / 1.60 | 1.48 / 3.05 |
| Mixed, 64 | 0.72 / 1.75 | 3.49 / 5.34 | 4.32 / 6.05 |
| Mixed, 256 | 1.96 / 6.24 | 14.03 / 20.66 | 14.22 / 22.21 |
| Mixed, 512 | 3.20 / 11.14 | 28.33 / 41.47 | 27.11 / 44.83 |

Setup of a batch of new structures, from loaded poses to a scorer that can be
called, and device memory. jtmol's setup is that of a process that has
scored a batch before, with its first energy and gradient included. The
first batch of a process compiles, 23 to 49 s. jtmol's memory is the peak
of the process up to that batch, tmol's that of the batch.

| Batch | jtmol setup | tmol setup | jtmol memory | tmol memory |
|---|---:|---:|---:|---:|
| One size, 16 | 0.04 s | 0.05 s | 0.29 GiB | 0.10 GiB |
| One size, 64 | 0.06 s | 0.08 s | 0.62 GiB | 0.13 GiB |
| One size, 256 | 0.15 s | 0.22 s | 0.93 GiB | 0.28 GiB |
| One size, 512 | 0.23 s | 0.42 s | 1.70 GiB | 0.46 GiB |
| Mixed, 16 | 0.07 s | 0.69 s | 1.70 GiB | 0.14 GiB |
| Mixed, 64 | 0.14 s | 0.10 s | 1.70 GiB | 0.26 GiB |
| Mixed, 256 | 0.30 s | 0.31 s | 1.78 GiB | 0.74 GiB |
| Mixed, 512 | 0.48 s | 0.59 s | 3.22 GiB | 1.40 GiB |

```bash
python benchmarks/bench_batch_vs_tmol.py --make-inputs DIR --scaffold-dir TMOL/tmol/tests/data/pdb
python benchmarks/bench_batch_vs_tmol.py --backend jtmol --pdb-dir DIR --out jtmol.json
python benchmarks/bench_batch_vs_tmol.py --backend tmol --device cuda --pdb-dir DIR --out tmol.json
python benchmarks/bench_batch_vs_tmol.py --compare jtmol.json tmol.json
```

The first command runs in the tmol environment and writes the input files.

### First use in a new process

Compiled code and the parsed parameter database live in the process, so a new
process pays for both again. `jtmol.enable_compile_cache(path)`, or the
environment variable `JTMOL_COMPILE_CACHE` (a directory, `1` for
`~/.cache/jtmol`, or `0` for off), keeps them in a directory: JAX's persistent
compilation cache, with the XLA executable of every compiled function, the
traces of the large programs, and a pickle of the chemical and of the scoring
database. A database entry carries a digest of the jtmol source and of the
database files and a checksum of its payload. An entry that fails either is
built again from the files and replaced. A process whose jtmol files change on
disk after it imported them uses neither the traces nor the databases there.

Seconds of a whole new process on an NVIDIA A100 with 24 host cores, from
`import` to the result, all in one container: tmol 1.0.0, jtmol with the
cache off (the default), with an empty directory and with a filled one.

| Workflow | tmol | jtmol | empty | filled | programs |
|---|---:|---:|---:|---:|---:|
| 1UBQ: energy, then gradient | 17.2 | 34.5 | 35.3 | 5.4 | 7 |
| 16 structures of mixed sizes: energy, then gradient | 18.2 | 61.6 | 67.8 | 17.9 | 10 |
| `run_cart_min`, 1UBQ, 100 iterations | 15.9 | 42.9 | 44.1 | 8.6 | 10 |
| the same with 16 poses | 16.8 | 80.7 | 83.3 | 12.8 | 11 |
| `pack_rotamers`, 1UBQ | 15.8 | 50.8 | 52.7 | 14.9 | 32 |

Without a filled directory most of those seconds are XLA's: 22 s of 34.5 for
one structure, 60 of 81 for the 16 poses. XLA's fusion passes look at a
whole fused computation for each operation they add to it, so they cost in
proportion to the sum over the fusions of the square of their operations. A
formula written with fewer operations compiles faster by that square, which
is why the spline tables are read through `jtmol.numeric.bspline.spline_at`.
With tmol, 6 to 10 s of each process are the read of its chemical database.

With a filled directory every compilation is read from disk. The programs
of `fast_scorer`, of `batch_scorer` with its compiled setup and of the
minimizer's loop on Cartesian coordinates are not traced either: the
directory holds them as JAX exports them. The key of such a trace is the
jtmol source, the databases, the versions of JAX, the device, JAX's
configuration, the score types and options, the shapes of the arguments and
the values of the module constants of the scoring code. A process that
replaced a function of that code by one of its own, or by a wrapper, partial,
mock or other callable object, or that changed a database after reading it,
traces as it would without the directory. Structures with
metal, nucleic-acid or constraint rows, the packer and the other functions
are traced again in each process. A structure in the same size cell as an
earlier one reads that one's entries, and the directory can be moved.

The directory holds 36 to 40 MB after any of these runs, 34 MB of it the two
databases. `ScoreFunction.jitted_value_and_grad` adds 15 MB per structure,
because the dense path compiles the topology in as constants. The
executables and the traces are each held to 1 GiB when the caches are turned
on, and the directory can be deleted at any time.

The key of an executable is the traced program together with the jaxlib
version, the backend and the device kind, so a GPU process writes entries of
its own beside the CPU ones and shares the database pickles. A float64
program gets entries of its own. A program with a host callback is not
stored, which is why the minimizer prints each failed line search only with
`verbose=True`. The switch sets JAX's minimum compile time for an entry to
zero, because the packer's compilations are short and many, and turns off
XLA's GPU autotuning cache, because JAX puts that cache's path into every
key.

The switch is off by default. The directory is trusted, since reading an
entry runs code, and it should be private to one user: one that another user
owns or can write to, or that is below such a directory without the sticky
bit (a `/tmp` without it, for example), leaves the caches off with a
warning. An executable names the processor it was compiled for, so keep one
directory per kind of machine.

### On an Apple laptop

JAX runs on the CPU of a Mac only, since Apple's Metal plugin for JAX does
not run with JAX 0.10. tmol keeps its poses on the CPU there and by default
sends the pair terms, the packer's interaction graph and the annealing to the
GPU through Metal, and `TMOL_MPS_OFFLOAD=0` keeps all of it on the CPU. The
tables give tmol both ways, on an Apple M5 Pro with 5 performance and 10
efficiency cores and 48 GB, with other applications open but idle.

Warm, milliseconds per call, energy / gradient:

| Workload | jtmol | tmol, Metal | tmol, CPU |
|---|---:|---:|---:|
| One structure (1UBQ) | 0.70 / 2.27 | 1.33 / 3.33 | 1.94 / 3.64 |
| 16 conformations of 1UBQ, 0.1 Å noise | 4.40 / 8.77 | 4.65 / 11.9 | 15.2 / 26.8 |
| 1UBQ, 1QYS, 2OOB and 1CGI in one batch | 1.62 / 5.48 | 5.84 / 12.4 | 11.6 / 20.9 |

Warm, seconds per call:

| Task | jtmol | tmol, Metal | tmol, CPU |
|---|---:|---:|---:|
| 100 L-BFGS iterations, 1UBQ | 0.37 | 0.65 | 0.60 |
| the same, 16 noisy copies in one stack | 3.67 | 2.68 | 4.79 |
| `pack_rotamers`, repack of 1UBQ | 0.14 | 0.19 | 0.61 |

Minimizing 16 copies at once is the one warm task where tmol's GPU comes
out ahead.

Seconds of a whole new process, from `import` to the result, the mean of two:

| Workflow | jtmol | jtmol, cache filled | tmol, Metal | tmol, CPU |
|---|---:|---:|---:|---:|
| 1UBQ: energy and gradient | 5.7 | 1.6 | 5.5 | 5.1 |
| `run_cart_min`, 1UBQ, one iteration | 12.1 | 2.8 | 5.5 | 5.2 |
| `pack_rotamers`, 1UBQ | 9.1 | 4.4 | 5.7 | 5.7 |
| read 2OOB | 7.5 | 3.4 | 5.1 | 4.8 |
| 16 structures of about 95 residues: energy, then gradient | 11.0 | 3.6 | 7.7 | 6.4 |
