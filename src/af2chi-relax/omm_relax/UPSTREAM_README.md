# omm/relax

AlphaFold 2's amber relax - the step that fixes a prediction's clashes and bond geometry before it is published -
natively on the GPU, the same procedure as `alphafold.relax.AmberRelaxation` with `run_alphafold.py`'s settings, with
no Python, OpenMM or PDBFixer at run time.

It works today, in two ways: `cf-af2 --relax` relaxes the fold it has just made, and `omm/omm-relax` relaxes any
predicted protein PDB.

## Quick start

`cf-af2` links the relax in when it is built (`./build.sh` at the top of the checkout). `omm-relax` is built by hand
(`-arch=native` builds for this machine's GPU; or give a compute capability, `-arch=sm_80` for an A100):

```
nvcc -O3 -std=c++17 -arch=native -Iomm/relax -o omm/omm-relax omm/relax/relax_main.cu omm/relax/lbfgs/lbfgs.cpp
```

```
./cf-af2 --sequence=... --out=fold.pdb --relax                   # fold, then relax: fold_relaxed.pdb
omm/omm-relax --pdb=fold.pdb --out=fold_relaxed.pdb
```

## Input and output

In: a predicted protein structure as PDB. Out: the relaxed PDB, hydrogens included, each atom's B-factor its residue's
CA B-factor in the prediction (with `cf-af2`, the residue's pLDDT).

## Options (`omm-relax`)

| Flag | Default | Meaning |
|---|---|---|
| `--pdb=<in.pdb>` | required | the prediction |
| `--out=<out.pdb>` | required | the relaxed structure |
| `--max-outer=N` | 3 | relax passes at most; each releases the residues still violating from their restraints |
| `--max-iterations=N` | 0 | L-BFGS iterations a pass; 0 is no limit (AlphaFold's `run_alphafold.py`; ColabFold uses 2000) |
| `--tolerance=<kJ/mol/nm>` | 9.99976 | the minimizer's stopping tolerance: AlphaFold's 2.39 kcal/mol/nm. ColabFold's fork is 99.9976 |
| `--seed=N` | 0 | seeds the random tilt of each added hydrogen |

`cf-af2 --relax` runs it with the defaults.

## What it does, step for step as AlphaFold's

| AlphaFold 2 (alphafold/relax) | here |
|---|---|
| `clean_protein`: PDBFixer adds the C-terminal OXT (and moves it in its soft force field), then hydrogens at pH 7 (Modeller: HIS by the H-bond test, CYX in a disulfide; each hydrogen started along its bonds with a random tilt and moved alone in Modeller's force field); one-residue chains removed | `cleanup.h`, the same rules, terms and minimizer settings (the tilt seeded: `--seed`); the hydrogens' force field and their L-BFGS on the GPU |
| amber99sb (`createSystem`, NoCutoff, HBonds constraints) | `relax.h` from `amber99sb.inc`, which `gen_amber99sb.py` writes by having OpenMM parameterise every amber99sb protein template; the impropers matched on the real atom order with OpenMM's own rules |
| heavy atoms restrained at 10 kcal/mol/A^2 to the cleaned positions | the same (`relax_gpu.cuh`: every pair on the GPU, no cutoff) |
| `LocalEnergyMinimizer` at 2.39 kcal/mol (10 kJ/mol/nm), no iteration limit | `minimize.h`: OpenMM 8.6's CPU-platform minimizer (liblbfgs's L-BFGS, run on the GPU by `lbfgs_gpu.cuh`; constraints as stiffening springs, then SHAKE) |
| `find_structural_violations` (bonds and angles at 12 sigma, clashes at 1.5 A, within-residue bounds); up to 3 passes, violating residues released from their restraints, hydrogens placed afresh each pass | `violations.h` (tables from `alphafold.common.residue_constants`: `gen_af2_violations.py`; the clash check on the GPU), `pipeline.h` |
| the relaxed PDB with hydrogens, each atom's B-factor its residue's CA B-factor in the prediction | the same |

## Against AlphaFold's own

The reference is google-deepmind/alphafold's own relax (main, 8815b46; `af2_reference.py --deepmind-relax=<its
alphafold/relax>`), on OpenMM 8.6.1's CPU platform. Its tolerance is 2.39 kcal/mol in every release and 2.39
kcal/mol/nm since its 2025-09-02 unit fix - the same number, 10 kJ/mol/nm; ColabFold's fork of the relax converts it
per A, 10x looser (`omm-relax --tolerance=99.9976` for that). AlphaFold's relax is not deterministic - Modeller's
hydrogen tilt is unseeded - so the bar is its own spread. On cf-af2 predictions:

| | 6MRR | 1BRS (2 chains) | 1TIM | 5CAJ | BPTI (3 disulfides) |
|---|---:|---:|---:|---:|---:|
| heavy atoms from AlphaFold's relaxed | 0.022 A | 0.028 | 0.024 | 0.024 | 0.041 |
| AlphaFold's runs from that one | 0.031-0.045 | | | 0.026-0.076 | |
| final energy, kcal/mol | -2054.9 | -5256.9 | -4619.5 | -6081.3 | -1113.6 |
| AlphaFold's | -2048.3, -2054.3, -2054.9 | -5241.1 | -4629.6 | -6069.6, -6086.3, -6087.6 | -1128.7 |
| passes, violations left (AlphaFold's) | 1, 0 (1, 0) | 1, 0 (1, 0) | 1, 0 (1, 0) | 1, 0 (1, 0) | 1, 0 (1, 0) |
| time, in cf-af2 (its CUDA context up) | 24 ms | 87 ms | 99 ms | 131 ms | 21 ms |
| time, `omm-relax` (CUDA start-up included) | 0.18 s | 0.25 s | 0.26 s | 0.35 s | 0.17 s |
| AlphaFold's time (CPU) | 6.4 s | 10.2 s | 11.5 s | 15.2 s | 6.0 s |

The force field is exact: every term count matches OpenMM's `createSystem` and the forces agree to 2e-9. The
violation check gives the same residues as AlphaFold's on every structure tried.

## Limits

- AlphaFold run with `use_gpu=True` minimizes with OpenMM's GPU minimizer, a different implementation; this one
  follows OpenMM's CPU platform.
- The run is not bit-reproducible: forces are summed by atomics, and the hydrogens' capped minimization amplifies the
  last bits (three runs of one input, one seed: heavy atoms 0.001-0.006 A apart, inside AlphaFold's own spread).
- Proteins only, as AlphaFold 2's relax.

## Checking it

`af2_reference.py` runs AlphaFold's own relax on the same prediction (it needs `alphafold`, OpenMM and PDBFixer):

```
python omm/relax/af2_reference.py --pdb=fold.pdb --out=fold-af2-relaxed.pdb [--cpu]
```

Compare its heavy atoms with `omm-relax`'s; AlphaFold's own runs differ from each other by a few hundredths of an
angstrom (table above). `test_ff.cpp` holds the force field to OpenMM's energies (`af2_terms.py`).

## Credits

The procedure and its settings are AlphaFold 2's (google-deepmind/alphafold, `alphafold/relax`); the force field is
amber99sb as OpenMM parameterises it. `lbfgs/` is liblbfgs (Copyright (c) 1990 Jorge Nocedal, 2007-2010 Naoaki
Okazaki), under the permission notice in its files.

Development notes: [dev/omm.md](../../dev/omm.md).
