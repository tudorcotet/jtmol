# jtmol

Rosetta's `beta_nov2016_cart` energy function in pure JAX, ported from
[tmol](https://github.com/RosettaCommons/tmol).

tmol implements the energy function in PyTorch with hand-written C++ and CUDA
kernels. jtmol rewrites it as JAX functions, with no compiled extensions, so
the energy can be differentiated, batched and composed like any other JAX
code: `jax.grad` works through all of it, `vmap` batches it, and it can sit in
the same computation as a JAX structure model. The dense score function also
takes forward mode (`jax.jvp`) and second derivatives. The neighbour-list
scorer takes reverse mode, Hessian-vector products and `jax.hessian`, but
not `jax.jvp`.

jtmol reproduces tmol v1.0.0 term by term: proteins, DNA and RNA, metal ions
and clusters, D-amino acids and deprotonated residues, modified residues,
ligands and glycans, with a packer that repacks and designs, the minimizers
and FastRelax. Once compiled, it scores, minimizes and packs faster than
tmol 1.0.0 in its fastest mode, on a GPU and on a CPU. On a Mac, where tmol
sends its heaviest work to the GPU through Metal and JAX has only the CPU,
tmol stays ahead only on minimizing many conformations at once. tmol has no
compile step, so on a GPU host a new process gets its first result two to
five times sooner than with jtmol, unless jtmol's compile cache holds the
programs from an earlier run. [`docs/PORT_NOTES.md`](docs/PORT_NOTES.md)
compares the two and says when to use which.

## Install

jtmol needs Python 3.11 or later and JAX 0.10.2 or later.

```bash
git clone https://github.com/tudorcotet/jtmol
cd jtmol
uv pip install -e .          # or: pip install -e .
```

On a GPU, install the matching JAX build first, for example
`pip install "jax[cuda12]"`. Preparing ligands and modified residues needs
RDKit and Open Babel: `uv pip install -e '.[ligand]'`.

## Quick start

Run this from the repository root. It scores the bundled ubiquitin structure
and takes the gradient with respect to its coordinates.

```python
import jtmol

pose = jtmol.pose_stack_from_pdb("jtmol/tests/data/1ubq.pdb")
scorer = jtmol.fast_scorer(pose)

energy, grad = scorer.value_and_grad(pose.coords)
print(float(energy))    # 254.55
print(grad.shape)       # (1, 1231, 3)
```

The first scorer in a process loads the parameter database and builds the
library tables, and the first call for a structure size compiles. Both are
paid once. The scorer pads its arrays to sizes on a grid that follows from
the atom count, so a second structure of similar size reuses the compiled
code and needs only its own setup, a fraction of a second for a protein of
this size. A warm call for the energy and gradient of 1UBQ takes about 0.35 ms
on an NVIDIA A100 and 6 ms on 16 CPU cores.
`jtmol.fast_scorer(pose, exact_shapes=True)` leaves the padding out, at the
price of compiling for that structure alone.

Building a scorer, or importing the hydrogen-bond term, turns on
`jax_enable_x64` for the whole process, because the hydrogen-bond polynomials
need float64. From then on, JAX arrays created without an explicit dtype in
the same process are float64, so code that shares the process with jtmol and
expects float32 should pass the dtype.

## Usage

### Two ways to score

`jtmol.fast_scorer(pose)` evaluates the pair terms on a neighbour list. It is
the fast path, and it is exact as long as no atom has moved more than 0.5 Å
from the coordinates it was built with. `scorer.is_stale(coords)` tells you
when that happens, and `scorer.rebuild(coords)` returns a scorer with a fresh
list that reuses the compiled code.

`jtmol.beta2016_score_function()` returns a `ScoreFunction` that evaluates
every atom pair. On ubiquitin it is more than 20 times slower for energy and
gradient on a laptop CPU, and it stays exact however far the atoms move.

```python
sfxn = jtmol.beta2016_score_function()

total = sfxn(pose)                           # [n_poses]
by_term = sfxn.score_by_term(pose)           # {ScoreType: [n_poses]}, weighted
score = sfxn.jitted(pose)                    # compiled coords -> [n_poses]
value_and_grad = sfxn.jitted_value_and_grad(pose)
```

Calling `sfxn(pose)` directly runs uncompiled and is slow. Use `jitted` or
`jitted_value_and_grad` for anything you call more than once.

### Many conformations of one structure

```python
import jax

keys = jax.random.split(jax.random.PRNGKey(0), 64)
coords = jax.numpy.concatenate(
    [pose.coords + 0.05 * jax.random.normal(k, pose.coords.shape) for k in keys]
)                                             # [64, 1231, 3]

scorer = jtmol.fast_scorer(pose, coords)
energies = scorer(coords)                     # [64]
```

### Several structures in one batch

```python
poses = [jtmol.pose_stack_from_pdb(p) for p in ("a.pdb", "b.pdb")]

scorer = jtmol.batch_scorer(poses)
energies = scorer()                           # [2], numpy
energies, grads = scorer.value_and_grad()     # grads[i] is [n_atoms_i, 3]
```

`batch_scorer` is `fast_scorer` for many different structures. It lays the
lists of all of them end to end, as the lists of one large set of atoms, and
scores them in one compiled call, or in several of equal shapes beyond
`max_atoms` padded atoms. The lengths of the lists are rounded to a grid, so
a loop that scores a new batch every round reuses the compiled code however
the sizes are mixed. Each result equals `fast_scorer` on that structure alone
to floating-point reduction order. The scorer evaluates the coordinates the
poses were built with and no others.

`PoseStackBuilder.from_poses` pads structures into one stack for the dense
`ScoreFunction`, `energies = sfxn(stack)`. It also stacks structures whose
residue types differ, such as a protein and a structure with a metal site.

### Energies per residue pair

```python
pairs = sfxn.render_block_pair_scoring_module(pose)
by_pair = pairs(pose.coords)                  # [n_poses, n_blocks, n_blocks]
```

Each pair of residues is stored once, at `[lower block, upper block]`, and
the energy inside a residue is on the diagonal.

### Minimize

```python
minimized = jtmol.run_cart_min(pose, sfxn)
jtmol.write_pose_stack_pdb(minimized, "out.pdb")
```

A pose stack is minimized on neighbour lists, in one compiled program that
holds the energy, its gradient and the whole L-BFGS iteration. The list is
checked at every point the optimizer evaluates. An evaluation that has outrun
it is thrown away, the list is built again at that point and the evaluation
is repeated, so each energy the optimizer uses is the dense one. A hundred
L-BFGS iterations on 1UBQ take 0.07 s on an NVIDIA A100 and 1.0 s on 16 CPU
cores, where tmol takes 0.23 s and 2.95 s and the dense score function
minutes.
Conformations of one topology share a list, different structures in a stack
have one each, and every pose keeps its own L-BFGS history and convergence
test. `fast=False` uses the dense score function, as do score functions with
`soft_core_rep` or `soft_rep`. `run_kin_min` takes the same argument.

### Second derivatives

```python
from jtmol.analysis import hvp

matvec, atom_idx = hvp(sfxn, pose)            # v -> H @ v, never forms H
```

`jtmol.analysis` also has `energy_hessian`, `soft_modes`, `bfactors` and
`vibrational_entropy`. `hvp` and `energy_hessian` evaluate the pair terms on a
neighbour list built at the pose's coordinates, so one product costs O(N),
and they compile once for structures of similar size.
`neighbor_list=False` differentiates the dense score function instead.

## Performance

Once compiled, jtmol is faster than tmol 1.0.0 at scoring, minimizing and
packing on an NVIDIA GPU and on a server CPU. The tables compare it with tmol
in its fastest mode: on a GPU that is
`render_whole_pose_scoring_module(..., cuda_graph=True)`, which replays a
captured CUDA graph, or tmol's eager mode where that was faster.

Milliseconds per call on an NVIDIA A100, default score function, compilation
excluded, results left on the device:

| Workload | jtmol energy | tmol energy | jtmol energy + gradient | tmol energy + gradient |
|---|---:|---:|---:|---:|
| One structure (1UBQ, 1,231 atoms) | 0.31 | 0.29 | 0.35 | 0.45 |
| 128 conformations of 1UBQ | 0.78 | 2.94 | 2.09 | 4.58 |
| 4 different structures in one batch | 0.32 | 0.34 | 0.53 | 0.80 |
| 64 different structures of about 95 residues | 0.62 | 2.02 | 1.34 | 3.20 |
| 512 different structures of about 95 residues | 2.30 | 16.0 | 7.44 | 22.8 |
| 512 different structures of 54 to 370 residues | 3.20 | 27.1 | 11.1 | 41.5 |

On one structure, or four, the energy alone is level: JAX spends about 0.1 ms
dispatching any compiled call. Timings vary by up to 30% between GPU hosts
with the same card.

Other tasks on 1UBQ, in seconds, each from a new minimizer or packer call:

| Task | jtmol | tmol |
|---|---:|---:|
| 100 L-BFGS iterations, A100 | 0.072 | 0.232 |
| 100 L-BFGS iterations, 128 noisy copies in one stack, A100 | 0.60 | 1.19 |
| 100 L-BFGS iterations, 16 CPU cores | 1.01 | 2.95 |
| `pack_rotamers`, repack, A100 | 0.087 | 0.119 |
| `pack_rotamers`, design at every fourth residue, A100 | 0.53 | 1.26 |
| `pack_rotamers`, repack, 16 CPU cores | 0.29 | 0.43 |
| `pack_rotamers`, design at every fourth residue, 16 CPU cores | 5.25 | 10.39 |

On a CPU, with both pinned to the same 16 cores, jtmol scores one structure
in 2.8 ms (6.3 ms with the gradient), where tmol takes 7.9 ms (16.0 ms), and
64 structures of mixed sizes in 29 ms (72 ms), where tmol takes 162 ms
(329 ms).

On an Apple M5 Pro laptop, JAX runs on the CPU only, while tmol by default
sends its pair terms, the packer's interaction graph and the annealing to the
GPU through Metal. There jtmol scores 1UBQ in 0.70 ms (2.27 ms with the
gradient) against tmol's 1.33 ms (3.33 ms), four different structures in
1.62 ms (5.48 ms) against 5.84 ms (12.4 ms), and 16 conformations of 1UBQ in
4.40 ms (8.77 ms) against 4.65 ms (11.9 ms). It also repacks 1UBQ in 0.14 s
against 0.19 s, and tmol is ahead only on minimizing those 16 conformations
at once, 2.7 s against 3.7 s.

jtmol compiles on the first call for each array shape, and tmol has no compile
step, so a new process reaches its first result sooner with tmol. Seconds of a
whole new process on an A100, from `import` to the result:

| Workflow | tmol | jtmol | jtmol, compile cache filled |
|---|---:|---:|---:|
| 1UBQ: energy, then gradient | 17.2 | 34.5 | 5.4 |
| 16 structures of mixed sizes: energy, then gradient | 18.2 | 61.6 | 17.9 |
| `run_cart_min`, 1UBQ | 15.9 | 42.9 | 8.6 |
| `run_cart_min`, 16 poses | 16.8 | 80.7 | 12.8 |
| `pack_rotamers`, 1UBQ | 15.8 | 50.8 | 14.9 |

`jtmol.enable_compile_cache()`, or `JTMOL_COMPILE_CACHE=<dir>` in the
environment, keeps the compiled functions, the traces of the large ones and
the parsed parameter database in a directory (`~/.cache/jtmol` by default),
which gives the last column. It is off by default, because it also keeps the
functions the caller compiles, and the directory must be private to one user
because reading it runs code.

[`docs/PORT_NOTES.md`](docs/PORT_NOTES.md#speed) has the full tables, memory,
setup times, and what the cache does not cover. Reproduce the scoring tables
with `benchmarks/bench_fast_vs_tmol.py` and `benchmarks/bench_batch_vs_tmol.py`,
whose docstrings have the commands.

## Parity with tmol 1.0.0

On identical coordinates the largest gap between a term of the default score
function in jtmol and in tmol 1.0.0 is 0.0001 on 1UBQ, 1QYS, 3PLC, 1R21 and
the complex 1CGI. Structures with DNA and RNA, metal ions and clusters,
D-amino acids and deprotonated residues build the same residue types as in
tmol, and their terms agree within 4e-4. Prepared ligands, modified residues
and glycans take tmol's atom types, charges and connections, and their terms
agree within 1e-3 apart from the cases [`docs/LIGANDS.md`](docs/LIGANDS.md)
lists. The packer builds tmol's rotamers and rotamer energies, and
`pose_stack_from_file` places tmol's hydrogens. The tests hold tmol's
energies, gradients and energies per pair of residues for small structures of
each kind. The tables are in [`docs/PARITY.md`](docs/PARITY.md).

## Package layout

| Module | Contents |
|---|---|
| `jtmol.pose` | `PoseStack` and `PackedBlockTypes` as JAX pytrees, `PoseStackBuilder` |
| `jtmol.score` | The energy terms, `ScoreFunction` and the whole-pose and block-pair scoring modules |
| `jtmol.nonbonded` | Pair terms on a neighbour list, behind `fast_scorer` |
| `jtmol.optimization` | L-BFGS in Cartesian and kinematic coordinates |
| `jtmol.kinematics` | Fold forest, forward and inverse kinematics |
| `jtmol.pack`, `jtmol.relax` | Rotamer packing, sequence design and FastRelax |
| `jtmol.analysis` | Hessians, normal modes, a gradient-norm quality score |
| `jtmol.io`, `jtmol.ligand` | Structure files in (PDB, mmCIF, binary CIF, MOL2, SDF) and out (PDB, mmCIF), poses from a sequence or atom37 coordinates, preparation of ligands, modified residues and glycans |

## Documentation

| Page | Read it for |
|---|---|
| [`docs/PORT_NOTES.md`](docs/PORT_NOTES.md) | What jtmol and tmol 1.0 each have, and how their energies differ |
| [`docs/PARITY.md`](docs/PARITY.md) | Per-term agreement with tmol 1.0.0 |
| [`docs/LIGANDS.md`](docs/LIGANDS.md) | Scoring a protein-ligand complex |
| [`docs/PHYSICS.md`](docs/PHYSICS.md) | What each energy channel computes |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | How the package is organized |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Conventions, and how to add an energy term |

The scripts in [`examples/`](examples/) run end to end on the bundled
structure: minimization, `vmap` over conformations, the gradient of the
energy inside a larger JAX function, and a dense against neighbour-list
timing.

## Credit

The physics, parameters, residue definitions and rotamer libraries are those
of tmol and Rosetta. If you use jtmol in published work, cite them:

- tmol: <https://github.com/RosettaCommons/tmol>
- `beta_nov2016`: Park *et al.*, *J. Chem. Theory Comput.* 2016, 12, 6201-6212.
- The Rosetta all-atom energy function: Alford *et al.*,
  *J. Chem. Theory Comput.* 2017, 13, 3031-3048.

## Licence

BSD-3-Clause, as tmol 1.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
