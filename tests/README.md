# jtmol top-level tests

The test in this directory scores a panel of PDBs through the public API.
Per-term gradients and the comparisons with tmol 1.0.0 live under
`jtmol/tests/` (covered by `pytest.ini`'s default `testpaths`); this
directory holds a regression check that needs the upstream tmol checkout at
`./tmol` only for some of its PDB inputs.

Run it through pytest or standalone:

```bash
PYTHONPATH=. python -m pytest tests/test_panel_snapshot.py -v
# or
PYTHONPATH=. python tests/test_panel_snapshot.py
```

## `test_panel_snapshot.py`: regression snapshot of every channel

Loads a panel of twelve structures (`1ubq`, `1qys`, `1r21`, `3plc`, `6DMZ_A`,
five single chains of 15 to 200 residues, and the complexes `1CGI` and
`7OPB`), scores each with `beta2016_score_function` at unit weights on every
weighted channel (the 25 score types of `beta2016.sfxn`), and records every
per-term energy in `snapshots/panel_energies.csv`.

Without a snapshot the test writes the CSV and passes. With one it scores
the panel again and asserts every value against the CSV to `atol=1e-3,
rtol=1e-4`; a changed term, a new channel or a missing channel fails with a
diff per row. After the eager pass the score function is compiled with
`jax.jit` and called twice; the two calls must agree bit for bit and match
the eager total to float32 tolerance. A structure in the CSV that does not load fails
the test, so the eight read from the tmol checkout need it at `./tmol`.

### Re-snapshot when an energy change is intentional

```bash
rm tests/snapshots/panel_energies.csv
PYTHONPATH=. python tests/test_panel_snapshot.py   # writes new snapshot
git diff tests/snapshots/panel_energies.csv         # review the deltas
git add tests/snapshots/panel_energies.csv
git commit -m "re-snapshot: <reason>"
```

When an energy changes on purpose, update the CSV in the same commit so
the diff shows the change.
