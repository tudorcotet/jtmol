# Physics: Rosetta `beta_nov2016_cart`

`jtmol` evaluates the full Rosetta `beta_nov2016_cart` all-atom
energy function. Each term is a channel in `ScoreType`.
`beta2016_score_function()` reads its weights from upstream's
`beta2016.sfxn`. Parameters are loaded from upstream's YAML files in
`database/default/scoring/`, as of tmol v1.0.0.

References:
- Park, Bradley, Greisen, Liu, Mulligan, Kim, Baker, DiMaio. *JCTC*
  2016, 12(12), 6201-6212: `beta_nov2016` optimization.
- Alford, Leaver-Fay, Jeliazkov *et al.* *JCTC* 2017,
  13(6), 3031-3048: "The Rosetta All-Atom Energy Function".

## Pair terms

- **`fa_ljatr` / `fa_ljrep`**: 12-6 LJ split into attractive /
  repulsive channels, shifted to cap the repulsive wall, faded to
  zero with a cubic-Hermite polynomial between 4.5 and 6.0 Å.
- **`fa_lk`**: isotropic Lazaridis-Karplus desolvation: pairwise
  Gaussian-in-distance with per-atom-type volumes, lambdas, and
  `dG_free`. Symmetrised.
- **`lk_ball` / `lk_ball_iso` / `lk_bridge` / `lk_bridge_uncpl`**: anisotropic
  LK with explicit water sites along donor/acceptor hydrogen-bonding axes.
  `lk_ball_iso` subtracts the isotropic reference so only the anisotropic
  correction is counted.
- **`fa_elec`**: sigmoidal-dielectric Coulombic
  `eiej * (C1/(d*eps(d)) - C2)` with
  `eps(d) = D - 0.5*(D-D0)*(2 + 2*d*S + d^2*S^2)*exp(-d*S)`. Cubic-
  Hermite fades at `min_dis` and `max_dis`. `C1 = 322.0637`.

Count-pair: path_length > 4 -> 1.0, == 4 -> 0.2, < 4 -> 0.0.

## Hydrogen bonding (`hbond`)

Four measurements: AH distance, AHD angle, BAH angle, and a
hybridization-dependent chi (B0-B-A-H): each scored by a
polynomial of degree 10 bounded in its own x-range with y clamps.
sp2/sp3/ring hybridization selects the chi polynomial. Donor /
acceptor types select tables from `hbond.yaml`.

## Backbone torsion

- **`rama`**: bicubic periodic B-spline interpolation of a per-amino-acid
  `[n_phi, n_psi]` Ramachandran grid (typically 36x36 at 10 degrees).
- **`omega`**: backbone-dependent harmonic spring around
  `omega0(phi, psi)` with `k(phi, psi)`, interpolated the same way.

## Rotamer library (Dunbrack)

- **`dunbrack_rot`**: `-ln P(rotamer | phi, psi)`.
- **`dunbrack_rotdev`**: per-chi Gaussian penalty with bbdep
  mean/sigma: `(chi - mean)^2 / (2 sigma^2)`.
- **`dunbrack_semirot`**: for PHE, TYR, HIS, ASN, ASP, GLN, GLU,
  TRP a 3-D `(phi, psi, chi_last)` log-probability table.

## Cartesian bonded

- **`cart_lengths`**: `0.5 k (d - d0)^2`.
- **`cart_angles`**: `0.5 k (theta - theta0)^2`.
- **`cart_torsions`**: `0.5 k (1 + cos(n phi - phi0))`.
- **`cart_impropers`**: harmonic in improper angle.
- **`cart_hxltorsions`**: three-cosine sum for hydroxyl torsions.

## Other

- **`disulfide`**: S-S distance, two CA-CB-S-S' angles, a CB-S-S-CB
  dihedral (two von Mises peaks), two CA-CB-S-S dihedrals (three
  peaks each).
- **`ref`**: 1-body per-residue reference energy from `ref.yaml`.
- **`gen_torsions`**: torsions between generic atom types, which only
  ligands have. Zero on the 20 amino acids.
- **`gen_bond_length` / `gen_bond_angle`**: harmonic bond and angle terms
  for generic atoms. These two are jtmol's own, carry unfitted force
  constants, have no weight in the default score function, and are zero on
  the 20 amino acids.
- **`na_torsion` / `na_torsion_well`**: each backbone, sugar and glycosidic
  torsion of a DNA or RNA nucleotide sits in a harmonic well around a mean
  that depends on the nucleotide's conformational state. `na_torsion` sums
  the harmonic parts and `na_torsion_well` charges each state its `-ln P`.
  Zero without nucleotides.
- **`metal_coordination`**: per filled metal site, a harmonic on the
  metal-donor distance, a harmonic on the donor's displacement off the
  site's direction, and a well depth. Per ion, harmonics that keep its site
  directions in their ideal geometry. Per pair of metals bonded to one donor
  atom, a wall below the smallest metal-donor-metal angle. Zero without
  metals.
