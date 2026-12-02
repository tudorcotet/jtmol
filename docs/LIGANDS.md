# Ligands and modified residues

jtmol parameterizes the residues of a structure that its database does not
hold, as tmol 1.0.0 does with `prepare_ligands=True`: small molecules,
modified amino acids inside a chain, and ligands, conjugates and glycans
bonded to the protein. A ligand can be cut into fragments that score as
separate blocks. See [Ligand fragments](#ligand-fragments).

Preparation needs RDKit and Open Babel, which the `ligand` extra installs:

```bash
uv pip install -e '.[ligand]'
```

Without Open Babel, preparing a residue raises an error that names the
extra. Reading a prepared `.tmol` params file needs neither package.

## Load and score

```python
import jtmol

pose, context = jtmol.pose_stack_from_file(
    "complex.cif", prepare_ligands=True, ligand_seed=0, return_context=True
)
sfxn = jtmol.beta2016_score_function(param_db=context.parameter_database)
energy = sfxn(pose)
```

The score function has to be built from `context.parameter_database`. The
default database has no atom charges or bonded parameters for a prepared
residue.

`prepare_ligands=True` runs these steps on every residue the database does
not name:

1. Heavy atoms the component's dictionary entry declares and the structure
   lacks are added at NaN, from the Chemical Component Dictionary bundled with
   biotite.
2. A residue without hydrogens gets them at `ligand_ph` (default 7.4) from
   Dimorphite-DL.
3. A SMILES is derived from the residue's bonds. Bonds must carry their
   orders: a CIF with a bond table, a component the dictionary knows, MOL2 or
   SDF.
4. Open Babel parses the SMILES. A conformer is embedded by distance
   geometry (`ligand_seed` fixes it) and relaxed with 50 steps of Open
   Babel's MMFF94, and Open Babel assigns MMFF94 partial charges.
5. Atoms get Rosetta generic-potential types, the residue gets an
   internal-coordinate tree, chi torsions with their samples, and cart_bonded
   lengths and angles measured from the conformer.
6. The residue type, its charges and its bonded parameters go into a copy of
   the parameter database.

A residue that is part of a polymer chain is prepared with its neighbours
replaced by caps and keeps its `down` and `up` connections, its backbone
torsions and the references to the canonical residue whose Ramachandran and
rotamer tables it borrows. Its N- and C-terminal forms are generated with it.

A residue bonded to another residue outside the polymer backbone (a ligand on
a side chain, a sugar on its neighbour, a side chain closing a ring) gets a
`conj_<atom>` connection at each bonded atom. Its partner in the database
gets a patched form with the same kind of connection (`LYS:conj_NZ`), and the
bond and the angles through it get their own `ConnectionCartRes` record.

The pose is built on the default palette (the amino acids, the D-amino acids
and AIB, the nucleotides), the metal ions the structure holds and the
prepared residue types. As in a load without preparation, an amino acid with
missing side-chain atoms gets its side chain rebuilt by the packer, and
unless `no_optH=True` the hydrogens of hydroxyls, amides and histidines are
placed by the packer too, with the score function of the prepared database.

Hydrogens of a prepared residue follow `ligand_hydrogens`. The default,
`"names"`, keeps the input's hydrogen names and rebuilds every hydrogen
coordinate from the residue type. `"input"` keeps the input's hydrogen
coordinates, and `"rebuild"` also names hydrogens after their parents.

To reuse the preparation across structures, build the context once:

```python
from jtmol.io import build_context_from_atom_array, pose_stack_from_atom_array

context = build_context_from_atom_array(first, prepare_ligands=True, ligand_seed=0)
poses = [pose_stack_from_atom_array(s, context=context) for s in structures]
```

## Params files

`jtmol.ligand.prepare_ligands(atom_array, params_output="lig.tmol")` writes
what it prepared, and `ligand_params_files=["lig.tmol"]` together with
`prepare_ligands=True`, or `jtmol.ligand.inject_params_file(param_db, path)`,
reads it back. The format is tmol's, versions 1 to 5, so a file written by
tmol 1.0.0 loads here.

Single ligands have their own entry points, each returning a new
`(ParameterDatabase, CanonicalOrdering)`:
`prepare_ligand_from_cif`, `prepare_ligand_from_mol2` and
`prepare_ligand_from_smiles`.

`pose_stack_from_atom_array(atoms, ligand_params_files=[...])` without
`prepare_ligands` loads a `.tmol` file, attaches its charges to the residue
type and does not score cart_bonded terms on the ligand. `mol2_to_params`
and `smiles_to_params` write such a file with RDKit alone. Use
`write_params_from_mol2` or `prepare_ligands(..., params_output=...)` to
write the params file tmol 1.0.0 writes.

## Agreement with tmol 1.0.0

The reference is tmol 1.0.0 with Open Babel 3.1.1 and `ligand_seed=0`. For
each fixture both programs build their residue types from the same file,
jtmol scores the coordinates tmol scored, and the beta2016 energies are
compared term by term.

**What agrees.** Block types, atom names and order, atom types, bonds with
their orders and ring flags, connections, torsion names, the
internal-coordinate tree, chi sample labels and partial charges, on every
fixture in the tables below except the cases named there. With those equal,
`fa_ljatr`, `fa_ljrep`, `fa_lk`, `fa_elec`, `hbond`, `lk_ball`,
`gen_torsions`, the backbone and rotamer terms and the cart_bonded torsions
agree with tmol within 2e-5.

**What does not.** The ideal lengths and angles of the generated cart_bonded
parameters, and the internal-coordinate values, are measured from the
generated conformer. tmol refines the embedded conformer with torch's LBFGS
in float32 before Open Babel relaxes it. jtmol runs the same refinement in
numpy (`_conformer_generation.py`, `_lbfgs.py`). The distance bounds and the
starting embedding are identical to 1e-14, the objective and its gradient
equal torch's to float32 rounding, and the LBFGS port equals torch's to 6e-16
in float64. In float32 the rounding is amplified by the refinement, which is
not convex: on the hivrt ligand the refined coordinates differ from tmol's by
0.007 Å, and on S-adenosyl-homocysteine the two runs settle in different
conformers (1.9 Å apart). The measured lengths and angles follow: on 36
ligands they differ from tmol's by at most 0.042 Å and 3.6 degrees (median
0.007 Å and 0.6 degrees), and none is equal. `cart_lengths` and
`cart_angles` of a prepared residue therefore differ from tmol's by a few
hundredths of a kcal/mol, up to 0.7 on the fixtures below. When jtmol reads
the params file tmol exported, every term agrees, the bonded ones included.

### Small molecules

Energies of a ligand alone, on tmol's coordinates, jtmol minus tmol.

| Fixture | Atoms | Largest gap, other terms | cart_lengths | cart_angles |
|---|---|---|---|---|
| `hivrt_lg1.bond_table_only.cif` | 44 | 6.5e-6 | +0.005 | -0.034 |
| `sah.bonds_present.cif` | 46 | 6.5e-6 | +0.005 | +0.71 |
| `vww.bonds_present.cif` | 59 | 1.8e-5 | +0.042 | -0.023 |
| `hivrt_lg1` with tmol's exported params | 44 | 6.6e-6 | +2.0e-6 | -4.5e-7 |

The S-adenosyl-homocysteine (`sah`) and glutathione conjugate (`vww`)
fixtures hold heavy atoms only.
Both programs protonate them to the same state: an ammonium and a
carboxylate on the amino-acid end.

Residue types were also compared on the 22 ligand CIFs under
`protein_ligand_test/cif_inputs` that tmol 1.0.0 can prepare (it fails on
the other seven) and the 15 DUD ligand CIFs. jtmol read 21 and 15 of them.
`ace.ligand.cif.zst` is compressed, which jtmol's reader does not open.

| Compared on 36 ligands | Equal to tmol |
|---|---|
| atom names, order and atom types | 36 |
| bonds, connections, torsion names | 36 |
| internal-coordinate tree | 36 |
| chi sample labels | 36 |
| partial charges | 35 |

The one charge difference is the p38 ligand. Open Babel's MMFF94 charges do
not sum to its formal charge, so both programs fall back to Open Babel's EEM
charges, which depend on the conformer (largest difference 0.005 e).

Scoring from reference params files also agrees with numbers that do not
come from tmol. Two DUD ligands, loaded from their `.tmol` files, agree with
Rosetta's score files within 4.8e-4 on the five terms tmol's own test
compares. The CDK2 complex (280 residues, 4,582 atoms), loaded through
`prepare_ligands=True` with the fixture's params file, reproduces the 16
non-zero per-term interface and ligand energies pinned in tmol's
`test_ligand_receptor_perterm_baseline.py` within 4.4e-6.

### Modified residues
 Peptides and nucleic acids with a residue prepared at load, jtmol's own
preparation, on tmol's coordinates. The residue types of all nine fixtures
have tmol's atoms, atom types, bonds, connections, torsions and Ramachandran
and rotamer references (19 residue types, terminal forms included).

| Fixture | Prepared | Atoms | Largest gap, other terms | cart_lengths | cart_angles |
|---|---|---|---|---|---|
| `phosphopeptide_5ema.cif` | SEP | 106 | 8.3e-6 | -0.067 | -0.004 |
| `collagen_hyp_1bkv.cif` | HYP, HYP:nterm | 358 | 8.6e-5 (`omega`) | +0.017 | +0.092 |
| `capped_peptide_ace_nme.cif` | ACE, NME | 22 | 8.0e-7 | +0.002 | +0.001 |
| `chromophore_nrq_3svu.cif` | NRQ | 106 | 1.2e-5 (`gen_torsions`) | -0.067 | +0.085 |
| `nmethyl_peptide_6mvz.cif` | MLE, MLE:nterm | 87 | 1.5e-5 (`cart_torsions`) | +0.008 | +0.015 |
| `gamma_peptide_1gac.cif` | FGA, next to two D-alanines | 70 | 1.8e-5 (`rama`) | +0.022 | +0.033 |
| `beta_peptide_3c3g.cif` | eight beta residues | 586 | 1.6e-4 (`omega`) | +0.025 | +0.003 |
| `na_dna_8og_183d.cif` | 8OG (8-oxoguanine nucleotide) | 316 | 1.5e-5 (`na_torsion`) | -0.027 | +0.063 |
| `na_dna_5mc_1d17.cif` | 5CM (5-methylcytosine nucleotide) | 195 | `lk_ball_iso` -0.010, `lk_ball` +0.004; others within 1e-5 | -0.003 | -0.013 |

The chromophore's backbone atoms are not named N, CA and C. Its `rama` and
`omega` agree because the backbone-torsion term reads each residue type's
`phi`, `psi` and `omega` torsions and its `rama_reference`, as tmol does.

The gamma and beta residues have ligand-typed atoms joined to their
neighbours by polymer bonds. LJ and LK then read each block type's path
distances as tmol's kernels do, with three- and four-bond paths between
ligand-typed atoms counted as five, also from an atom to its block's
connection atoms. The first residue of the beta peptide lacks side-chain
atoms, which the packer rebuilds at load.

A modified nucleotide is scored by `na_torsion` on the tables of the
canonical base it resembles, and `gen_torsions` leaves those bonds to it. The
`lk_ball` gap of the methylcytosine fixture is all on the pair of the first
residue, the prepared one, and the nucleotide bonded to it. Its cause is
not known.

On seven ligands of `protein_ligand_test`, `write_params_from_mol2` gives
tmol's atoms, atom types, bonds and chi labels on all seven and tmol's charges
on six (the seventh is the p38 ligand above). It rejects `fxa.lig.mol2` with
the same error as tmol, an undefined bond order.

Terminal forms of a prepared residue carry tmol's charges. tmol computes
them after its atom typer has turned the terminal molecule's amide bonds into
double bonds, which looks like a defect in tmol, and jtmol follows it.

### Covalent ligands, conjugates and glycans

The residue types and the connection records of all five covalent fixtures
equal tmol's: atoms, atom types, bonds, connections, torsions and charges of
every attached residue and of its patched partner, and the same
`ConnectionCartRes` keys with identical lengths and angles.

| Fixture | Attached forms compared | Connection records |
|---|---|---|
| `lys_biotin_1bdo.cif` | `LYS:conj_NZ`, `BTN:conj_C11` | 8 of 8 |
| `peptide_inhibitor_7zv5.cif` | `CYS:conj_SG`, `HSV:conj_C`, `ACE` | 8 of 8 |
| `oglycan_sia_1g1s.cif` | `THR:conj_OG1`, six sugar forms, `TYS`, `TYS:nterm` | 9 of 9 |
| `nglycan_tree_1ax2.cif` | `ASN:conj_ND2`, eight sugar forms (`BMA` with three branch sites) | 11 of 11 |
| `lactam_cyclic_7ag5.cif` | `DNP:conj_NG`, `PRO:conj_C`, `CPI`, `2RA` | 8 of 8 |

Energies, jtmol's own preparation on tmol's coordinates:

| Fixture | Atoms | Largest gap, other terms | cart_lengths | cart_angles |
|---|---|---|---|---|
| `peptide_inhibitor_7zv5.cif` | 81 | 6.3e-6 (`omega`) | -0.006 | +0.018 |
| `lys_biotin_1bdo.cif` | 1,252 | 8.2e-4 (`omega`) | +0.003 | +0.006 |
| `nglycan_tree_1ax2.cif` | 3,848 | 2.8e-4 (`lk_ball_iso`, of -535.7) | -0.103 | +0.116 |
| `lactam_cyclic_7ag5.cif` | 138 | 9.5e-6 (`omega`) | +0.020 | +0.007 |
| `oglycan_sia_1g1s.cif` | 396 | `lk_ball_iso` -0.092, `lk_ball` +0.096; others within 1e-4 | -0.052 | +0.004 |

The N-glycan row is the dense whole-pose score of the structure tmol wrote,
hydrogens included, loaded with `no_optH=True`, which keeps the histidine
tautomers tmol chose.

The lactam's two D-residues, `CPI` and `2RA`, take D-proline and D-serine as
their Ramachandran and rotamer references, as in tmol.

The sulfotyrosine of the O-glycan fixture lacks side-chain atoms, which the
packer rebuilds at load. The fixture's `lk_ball` gap is all on pairs of the
glycosylated threonine (`THR:conj_OG1`). Its cause is not known.

With tmol's exported params file in place of jtmol's own preparation, every
term agrees, the cart_bonded terms included:

| Fixture | Largest gap over all terms |
|---|---|
| `peptide_inhibitor_7zv5.cif` | 6.3e-6 (`omega`) |
| `lys_biotin_1bdo.cif` | 8.2e-4 (`omega`) |
| `lactam_cyclic_7ag5.cif` | 9.5e-6 |
| `nglycan_tree_1ax2.cif` | 2.8e-4 (`lk_ball_iso`) |
| `chromophore_nrq_3svu.cif` | 1.2e-5 |
| `nmethyl_peptide_6mvz.cif` | 1.5e-5 |
| `collagen_hyp_1bkv.cif` | 8.6e-5 (`omega`) |

A params file that tmol exported for a conjugate guards its corrections with
a hash of the residue it expects. jtmol computes the same hash, so the file
loads.

## Ligand fragments

An integer `tmol_fragment_id` annotation on a ligand's atoms cuts it into
fragments, as in tmol. Each fragment becomes its own block, named
`LIG.1`, `LIG.2` and so on, joined to its neighbours through `conn_`
connections at the cut bonds. The layout rules are tmol's: every ligand atom
has a positive id, a fragment is connected and has at least three heavy atoms
and at most four cuts, no atom takes part in two cuts, no torsion crosses two
cuts, and no cut touches a hydrogen-bond acceptor.

```python
import numpy as np
import jtmol
from jtmol.ligand import FRAGMENT_ID_ANNOTATION

structure.set_annotation(FRAGMENT_ID_ANNOTATION, fragment_ids)  # 0 off the ligand
pose, context = jtmol.pose_stack_from_atom_array(
    structure, prepare_ligands=True, return_context=True
)
sfxn = jtmol.beta2016_score_function(param_db=context.parameter_database)

partner = np.asarray(pose.block_type_ind) >= 0
for entry in pose.split_block_mapping.entries:
    partner[entry.pose_ind, entry.block_ind] = False
result = jtmol.calculate_fragment_interactions(pose, partner, sfxn=sfxn)
# result.scores: [n_terms, n_poses, n_fragments]
```

`pose.split_block_mapping` records, for each fragment block, the ligand it
came from and where its atoms sit in that ligand.
`jtmol.atom_array_from_pose_stack` writes the fragments back as the original
residue unless `merge_fragments=False`, and
`jtmol.recombine_fragmented_ligands` does the same to a structure exported
that way.

A fragmented ligand scores as the whole one. cart_bonded reads a fragment's
rows from the ligand's own record, on both sides of a cut, and gen_torsions
gives a torsion across a cut the parameters it has in the whole ligand.

Compared with tmol 1.0.0 on a 26-residue pocket of its
`protein_ligand_test/ada` complex, the ligand cut at two bridge bonds
(`jtmol/tests/ligand/test_fragmented_ligands.py`): the block types,
connections and split-block mapping are tmol's, every term agrees within
6.3e-5, and the per-fragment interaction energies (4.396, 13.983 and -6.134
summed over terms) agree within 3.4e-6 per term. In jtmol the fragmented and
the whole ligand differ by 1.1e-3 on `lk_ball` (of 33.87), as they do in
tmol, and by less than 1e-5 on every other term.

## Packing

The packer reads a prepared residue type like any other. A modified amino
acid takes the rotamer library its `dunbrack_reference` names and adds its
own `chi_samples` for the chi the library does not cover. Its proton chi are
sampled when hydrogens are placed. A free ligand is not an amino acid and
keeps its input conformation, as in tmol.

Compared with tmol 1.0.0 through `scripts/pack_parity` (set `LIGAND_PARAMS`
to a params file, or to nothing to prepare at load), both sides reading
tmol's params file. A one-body or two-body rotamer energy agrees when it is
within 1e-3 + 1e-5 |E| of tmol's:

| Structure | Task | Rotamers, jtmol and tmol | Largest coordinate difference | Rotamer energies |
|---|---|---|---|---|
| pocket of the `ada` complex with its ligand | repack | 531 and 531 | 1.5e-5 Å | all agree |
| same | hydrogen placement | 76 and 76 | 1.3e-5 Å | all agree |
| phosphoserine heptapeptide (`5ema`) | repack | 347 and 347 (244 for SEP) | 2.9e-6 Å | all agree |

A prepared complex also runs through `render_block_pair_scoring_module`
(each term within 1e-5 of the dense score), `fast_scorer` (total within
4e-5), `run_cart_min` and `pack_rotamers`.

jtmol's packer has neither tmol's cap on the number of rotamers a residue's
own chi samples may enumerate nor its sampler that packs a glycan or ligand
together with the side chain it is bonded to. A residue with many sampled
chi enumerates them all here, and a conjugated group is packed block by
block.

## In place of AtomWorks and torch

tmol's preparation calls AtomWorks and, for the conformer, torch. jtmol
depends on neither.

| tmol 1.0.0 | jtmol |
|---|---|
| torch LBFGS and autograd refine the embedded conformer in float32 | the same objectives and gradients in numpy, minimized by a port of torch's LBFGS (`_lbfgs.py`) |
| AtomWorks completes residues from the component dictionary and supplies leaving-atom flags | biotite's bundled dictionary |
| AtomWorks protonation | Dimorphite-DL on each group of connected residues outside the database |

Open Babel is called where tmol calls it: SMILES parsing, the MMFF94
relaxation, MMFF94 and EEM charges, SYBYL atom and bond types in the MOL2
record, and rereading a MOL2 block RDKit cannot sanitize.

## What is not covered

* **Merging fragments back into one block.** jtmol has no counterpart of
  tmol's `_unsplit_pose_stack`, which only tmol's tests call. Fragments are
  merged on export. `calculate_fragment_interactions` does not accept the
  mapping type of tmol's older fragment interface.
* **Residues given by one or two atoms.** Completion from the dictionary
  needs three heavy atoms that the entry names, and nothing here places a
  whole residue from one atom. `glycan_nag_pair.cif`, two sugars of one atom
  each, is not prepared.
* **Protonation of database residues at a pH.** tmol asks AtomWorks for the
  state of every residue without hydrogens. jtmol protonates residues outside
  the database at `ligand_ph` and leaves the others to hydrogen placement at
  load.
* **Hydrogens at flat or inverted centres.** tmol places a lone hydrogen of a
  prepared residue from its parent's neighbours. jtmol builds it from the
  stored dihedral.
* **Missing heavy atoms outside amino-acid side chains.** The packer
  rebuilds a side chain its samplers cover. A missing atom elsewhere that
  other atoms are built from still raises.
