# Parity with tmol 1.0.0

jtmol is compared with tmol v1.0.0 term by term on identical atoms. Both
score the unweighted terms of `beta2016.sfxn` in float64. A term agrees when
the two energies are within 1e-3 absolute or 1e-5 relative.

## Proteins, exact coordinates

`scripts/parity_vs_tmol.py` has tmol load each PDB, score it and write the
atoms it scored with their coordinates at full precision. jtmol loads those
atoms, takes the coordinates and scores. The energies of 1UBQ:

| Term | jtmol | tmol 1.0.0 | diff |
|---|---:|---:|---:|
| cart_angles | 182.6671 | 182.6671 | 0.0000 |
| cart_hxltorsions | 19.9015 | 19.9015 | 0.0000 |
| cart_impropers | 15.0259 | 15.0259 | 0.0000 |
| cart_lengths | 37.7944 | 37.7945 | -0.0001 |
| cart_torsions | 24.6997 | 24.6997 | 0.0000 |
| disulfide | 0.0000 | 0.0000 | 0.0000 |
| dunbrack_rot | 70.6497 | 70.6497 | 0.0000 |
| dunbrack_rotdev | 240.3102 | 240.3101 | 0.0000 |
| dunbrack_semirot | 89.2766 | 89.2766 | 0.0000 |
| fa_elec | -146.6252 | -146.6252 | 0.0000 |
| fa_ljatr | -415.4492 | -415.4492 | 0.0000 |
| fa_ljrep | 229.2508 | 229.2508 | 0.0000 |
| fa_lk | 301.0035 | 301.0035 | 0.0000 |
| gen_torsions | 0.0000 | 0.0000 | 0.0000 |
| hbond | -60.0213 | -60.0213 | 0.0000 |
| lk_ball | 171.8550 | 171.8550 | 0.0000 |
| lk_ball_iso | 420.9607 | 420.9607 | 0.0000 |
| lk_bridge | 1.5315 | 1.5315 | 0.0000 |
| lk_bridge_uncpl | 9.9105 | 9.9105 | 0.0000 |
| metal_coordination | 0.0000 | 0.0000 | 0.0000 |
| na_torsion | 0.0000 | 0.0000 | 0.0000 |
| na_torsion_well | 0.0000 | 0.0000 | 0.0000 |
| omega | 4.1002 | 4.1003 | 0.0000 |
| rama | -4.5828 | -4.5828 | 0.0000 |
| ref | -41.2750 | -41.2750 | 0.0000 |

The largest gap over the terms, per structure:

| Structure | Atoms | Largest gap | Term |
|---|---:|---:|---|
| 1ubq | 1231 | 0.0001 | cart_lengths |
| 1qys | 1477 | 0.0000 |  |
| 3plc | 820 | 0.0000 |  |
| 1R21 | 1615 | 0.0000 |  |
| 1CGI | 4428 | 0.0001 | cart_angles |

1CGI is a complex of two chains. The others are single chains, and 3PLC has
disulfides. The gradient of every term agrees within 1.3e-4 on 1UBQ, 3PLC
and the DNA duplex 1BNA (`scripts/parity_vs_tmol.py --grad`).

## Other chemistry

For these structures jtmol reads the PDB file tmol 1.0.0 wrote, which keeps
three decimals of the coordinates, and both score that file. jtmol builds the
same residue types as tmol on every one of them. In the name of a doubly
patched metal donor the two tags can come in another order (see
[PORT_NOTES.md](PORT_NOTES.md)).

| Structure | Atoms | Largest gap over the terms | `metal_coordination` |
|---|---:|---:|---:|
| the 1YJO zinc peptide, D residues with disulfides, AIB helix, deprotonated LYS, TYR, HIS and CYS | 1057 | 4.9e-05 | 19.6366 |
| the mirror image of 6DMZ, 41 D residues | 732 | 3.4e-05 | 0.0000 |
| the mirror image of 1UBQ, with deprotonated residues | 1227 | 5.9e-05 | 0.0000 |
| AIB helix (9BZT) | 139 | 1.1e-05 | 0.0000 |
| 1UBQ with deprotonated LYS, TYR and HIS | 1227 | 5.9e-05 | 0.0000 |
| zinc on a C-terminal carboxylate (1YJO) | 106 | 9.0e-06 | 19.6366 |
| four zinc ions on a dipeptide, two of them on one oxygen | 37 | 7.5e-06 | 1.3473 |
| iron on four cysteines, three sodium ions | 833 | 1.3e-05 | 2.0316 |
| two Fe4S4 clusters (2FDN) | 747 | 6.5e-05 | 47.7521 |
| two Fe4S4 clusters (1FDN) | 747 | 4.8e-05 | 42.2835 |
| Fe2S2 cluster (6E6R) | 839 | 6.5e-05 | 37.3219 |
| blue copper site and a sodium ion (2OV0) | 1608 | 8.2e-05 | 4.5516 |
| nitrogenase P-cluster on six cysteines (7ADR) | 1819 | 9.8e-05 | 57.2448 |
| oxo-bridged di-iron cluster (2MHR) | 1933 | 8.7e-05 | 4.7315 |
| copper, zinc and sodium ions (3F7L) | 2162 | 7.3e-05 | 24.2541 |
| magnesium ion and a magnesium fluoride cluster (6H8Z) | 3402 | 1.5e-04 | 327.0461 |
| two CuA centres and two zinc ions (2CUA) | 3938 | 2.4e-04 | 81.6524 |
| tetrahedral zinc (3KS3) | 4059 | 1.6e-04 | 0.5827 |
| calcium ion (2FVY) | 4633 | 3.4e-04 | 1.9982 |
| Z-DNA with cobalt hexammine (1DN8) | 159 | 2.4e-04 | 0.0000 |
| protein with DNA, RNA and two magnesium ions (2G8F) | 2552 | 5.1e-05 | 38.2829 |
| RNA with five magnesium ions (7EOH without its GDP cap and its ligand) | 1579 | 5.6e-05 | 1.0639 |

The two modified residues of 7EOH need ligand preparation and are left out
of this table. [LIGANDS.md](LIGANDS.md) covers prepared residues.

## Packer and loads with hydrogen placement

For a repack with Dunbrack, fixed-conformer and include-current samplers on
the atoms tmol 1.0.0 scored, jtmol builds tmol's rotamers, and every entry of
the one-body and two-body rotamer energy tables of every term agrees within
1e-3 absolute or 1e-5 relative:

| Structure | Rotamers jtmol / tmol | Largest coordinate gap (Å) | Energy entries that disagree |
|---|---:|---:|---:|
| zinc on a C-terminal carboxylate (1YJO) | 308 / 308 | 3.8e-06 | 0 |
| the mirror image of 6DMZ, all D residues | 1308 / 1308 | 6.7e-06 | 0 |

A default load places hydrogens with the packer. The deposited files have
no hydrogens. jtmol and tmol 1.0.0 place them at the same positions, and
tmol scores the structure jtmol loaded the same as the one it loaded
itself:

| Structure | Hydrogens within 0.01 Å of tmol's | Total in tmol, jtmol's load / tmol's load |
|---|---:|---:|
| zinc on a C-terminal carboxylate (1YJO) | 45 of 45 | 30.314 / 30.314 |
| iron on four cysteines | 392 of 392 | 19.129 / 19.129 |
| the mirror image of 6DMZ, all D residues | 356 of 356 | 93.382 / 93.382 |

## Gradients and the other scoring paths

The tests under `jtmol/tests/` hold reference values computed by tmol 1.0.0:

| Test file | Compared with tmol 1.0.0 |
|---|---|
| `test_tmol_1_0_parity.py` | energies of a peptide with `beta2016.sfxn` and `beta_soft.sfxn` |
| `test_nucleic_acids.py` | residue types, energies and the gradient of every term on DNA, RNA and a protein-DNA interface |
| `test_chem_res_parity.py` | residue types and energies with metals, D residues, AIB and deprotonated residues; the gradient of `metal_coordination` |
| `test_block_pair.py`, `test_metal_scoring_paths.py` | energies per pair of residues, on a peptide and on metal sites |
| `test_metal_scoring_paths.py` | a protein stacked with a metal-site structure; repack rotamers of D residues and of a metal site |
| `test_pack.py` | the packer task, rotamers and rotamer energies of a peptide; hydrogens placed at load |

`jtmol.fast_scorer` is tested against the dense `ScoreFunction` in
`test_nonbonded_fast.py` and, for a metal cluster, ions, D residues and DNA,
in `test_metal_scoring_paths.py`.

## Reproducing the tables

tmol pins a biotite that jtmol is not tested on, so each program runs in its
own environment and they exchange files:

```bash
python scripts/parity_vs_tmol.py --backend tmol  --out DIR            # tmol's environment
python scripts/parity_vs_tmol.py --backend jtmol --out DIR            # jtmol's environment
```

With `--grad` both sides also write and compare the gradient of every term.
`scripts/block_pair_parity_vs_tmol.py` does the same for the energies per
pair of residues, and `scripts/pack_parity/` holds the scripts for the
packer and for loads.
