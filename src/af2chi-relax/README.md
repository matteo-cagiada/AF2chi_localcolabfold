# af2chi-relax: AF2χ's ensemble relax on the GPU

`libaf2chi_relax.so` relaxes each AF2χ ensemble member natively on the GPU. It replaces the PDBFixer + OpenMM relax
(`colabfold/relax_sc.py`, `colabfold/amber_minimize.py`) that took 2–6 s per member, about 80 % of an AF2χ run.

It is [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda)'s `omm/relax` with AF2χ's χ restraints added:

- **From `omm/relax`:** AlphaFold 2's amber relax re-implemented in CUDA, with no OpenMM or PDBFixer at run time. It
  covers PDBFixer's cleaning and Modeller's hydrogens, amber99sb in vacuum with no cutoff, and HBonds constraints.
  Heavy atoms are restrained to their cleaned positions, minimized with L-BFGS, and then up to three passes release
  the residues that still violate.
- **Added by AF2χ** (`chi_restraints.h`): χ1/χ2 torsion restraints, k (1 − cos(φ − χ)) with k = 10000 kJ/mol.
  They are the same terms `amber_minimize._add_dihedral_restraints` adds to the OpenMM System, and they are
  appended to every pass's System.

AF2χ's settings are kept: heavy-atom stiffness from `--relax-stiffness` (default 0.5 kcal/mol/Å²), a minimizer
tolerance of 2.39 kcal/mol/nm, no iteration limit, and 3 outer passes.

## Build

Requires an NVIDIA GPU with compute capability 7.5 or newer, and the CUDA toolkit 12.x (`nvcc`).

```bash
bash src/af2chi-relax/build.sh                       # libaf2chi_relax.so for this machine's GPU
ARCH="80 90" bash src/af2chi-relax/build.sh out.so   # for given compute capabilities
```

`NVCC=` and `CCBIN=` (the host C++ compiler) choose the compilers when they are not on the PATH.
`patcher_colabfold_linux.sh` builds it next to `colabfold/relax_native.py`, with the nvcc and g++ that
`install_colabbatch_linux.sh` puts in `colabfold-conda`. Set `AF2CHI_RELAX_LIB` to use a library somewhere else.

## Use

`colabfold_batch --relax-backend {auto,native,openmm}`:

- `auto` (the default) uses the native relax when the library loads and sees a GPU, else OpenMM.
- With `auto`, the environment variable `AF2CHI_RELAX_BACKEND=native|openmm` can choose instead.
- The choice is written to the log: `Relax backend: ...`.

## Checks

| check | needs | what it holds |
|---|---|---|
| `tests/test_native_relax.py` | the library, an NVIDIA GPU, numpy (no AF2χ install) | the relax runs on this GPU: AF2χ-style members (χ1/χ2 drawn from fitted populations, side chains turned to them) relaxed with those χ restraints; time per member and per stage of the relax, χ against target, AF2χ's clash count and RMSD acceptance, the relax's own statistics. `--with-jax` (in AF2χ's environment) runs it with JAX holding the GPU as `colabfold_batch` leaves it. Ubiquitin is included in `tests/data/` |
| `tests/check_chi_restraints.py` with `tests/test_chi_restraints.cpp` | a C++ compiler, OpenMM (no GPU) | the native χ restraints against AF2χ's OpenMM ones, atom by atom: the same terms, energies to 1e-10, forces to 1e-6 kJ/mol/nm |
| `tests/test_chi_restraints --errors` | a C++ compiler | refusals: a χ on a residue without one, a missing χ atom, targets for the wrong number of residues |
| `tests/check_pipeline_copy.py` | Python | `relaxWithChi` is `omm/relax`'s `relaxProtein` plus the restraints (run after updating `omm_relax/`) |
| `tools/bench_relax_backends.py` | the AF2χ environment and a GPU | both backends on the same sampled members: time, χ against target, heavy-atom RMSD between them, acceptance |

```bash
bash src/af2chi-relax/build.sh
python src/af2chi-relax/tests/test_native_relax.py              # ubiquitin, 20 members
python src/af2chi-relax/tests/test_native_relax.py --pdb fold_unrelaxed_rank_001_*.pdb --pops fold_rank_001_sc_pops_fitted.json -n 100 --out relaxed/
localcolabfold/colabfold-conda/bin/python src/af2chi-relax/tests/test_native_relax.py --with-jax
```

From af2chi-relax 3 a relax fails if an energy or a force is not finite: the minimizer stops ("an energy or a force
is not finite"), the energy after minimizing is not finite, or a terminal OXT cannot be placed. AF2χ rejects that
attempt. Before, such a relax could loop forever, or return its starting structure as a success (see
[Vendored code](#vendored-code-omm_relax)). AF2χ warns when it loads an older library.

From af2chi-relax 2 the library times its stages (`af2chi_relax_timings`, `relax_native.last_timings()`): reading,
cleaning and hydrogens (every pass), force field and restraints, GPU set-up (buffers, CUDA graph, first evaluation),
minimizing, the violation check, writing.

For comparison, `test_native_relax.py` on ubiquitin with AF2χ's OpenMM relax (CPU, OpenMM 8.4) standing in for the
native one, 6 members: χ1/χ2 end a median 0.11° from their targets (max 0.7°), backbone RMSD 0.40–0.47 Å, all 6
clash-free and accepted, 1.2–3.4 s per member.

```bash
cd src/af2chi-relax/tests
c++ -std=c++17 -O2 -DOMM_RELAX_THROW -I.. -o test_chi_restraints test_chi_restraints.cpp
python check_chi_restraints.py --test-binary ./test_chi_restraints <relaxed members>.pdb
./test_chi_restraints --errors <a relaxed member>.pdb
python check_pipeline_copy.py
```

## Vendored code (`omm_relax/`)

- **Source:** `omm/relax/` of sokrypton/colabfold-cuda at commit `704870d21d4a3d0269f1f48f2109ad1bc4242e1d`.
- **Files:** `relax.h`, `cleanup.h`, `minimize.h`, `violations.h`, `pipeline.h`, `relax_gpu.cuh`, `lbfgs_gpu.cuh`,
  `amber99sb.inc`, `af2_violations.inc`, `lbfgs/`. Upstream's README is kept as `UPSTREAM_README.md`.
- **Licences:** colabfold-cuda's code is Beerware (`omm_relax/LICENSE`). `lbfgs/` is liblbfgs, under the MIT-style
  notice in its own files.
- **Changes to the copy:**
  - In `relax.h`, `fail()` throws `std::runtime_error` when `OMM_RELAX_THROW` is defined, instead of `exit(1)`, so an
    error raises in Python rather than ending the process.
  - In `lbfgs_gpu.cuh` and `lbfgs/lbfgs.cpp` (marked `AF2chi:`), an energy or gradient that is not finite stops the
    minimizer instead of passing its tests. Every comparison with NaN is false, so before this a NaN energy made the
    L-BFGS loop run forever. The line search treats such a trial as a step too long and halves it. The GPU minimizer
    returns `LBFGSERR_NOTFINITE` (-2000, not a liblbfgs code) if the starting point has no finite energy or gradient,
    if a new search direction is not finite, or if its line search gives up on a trial that is not finite. It then
    goes back to the last valid point. colabfold-cuda fixed the same loop later, in its own way (`50820ec`).
  - In `minimize.h`, a pass that returns `LBFGSERR_NOTFINITE` ends the minimization (no stiffer constraints), and
    `af2chi_relax.cu` fails on it. In `cleanup.h`, the placement of a terminal OXT fails if its energy is not finite;
    before, the OXT stayed where it started.

To update the copy:

1. Copy the files again.
2. Re-apply the `fail()` change, and the non-finite checks (all marked `AF2chi:`) unless upstream's minimizer now
   stops on a NaN energy and reports it.
3. Run `tests/check_pipeline_copy.py`. If `relaxProtein` changed, bring `af2chi_relax.cu`'s `relaxWithChi` in step.
4. Run the restraint checks.

## Known differences from the OpenMM relax

- **Minimizer.** The minimizer is OpenMM 8.6's CPU-platform L-BFGS, run on the GPU. AF2χ's OpenMM path minimizes with
  whichever OpenMM the environment has: 7.7 in the localColabFold 1.5.5 install, on the CPU platform unless
  `--use-gpu-relax` is set. The two cannot agree to the last digit. How close they come, measured with
  `tools/bench_relax_backends.py`, has not been checked yet.
- **Hydrogens.** The initial hydrogen tilt is seeded (by attempt number), where OpenMM's is random.
- **Reproducibility.** Forces are summed with atomics, so a run is not bit-reproducible.
