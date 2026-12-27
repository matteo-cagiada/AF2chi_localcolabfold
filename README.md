# AF2χ for localColabFold

## 📝 About

Implementation of AF2χ ([Cagiada M., Thomasen F.E., et al., bioRxiv 2025](https://www.biorxiv.com)) using [localColabFold](https://github.com/YoshitakaMo/localcolabfold) as base code for AF2 ([Jumper J., et al., Nature 2021](https://www.nature.com/articles/s41586-021-03819-2)).

AF2χ is a tool to predict side-chain heterogeneity using AlphaFold2 and its internal side-chain representations. AF2χ outputs side-chain χ-angle distributions and structural ensembles around the predicted AF2 structure.

The code in this repository allows you to run AF2χ by downloading localColabFold, patching its code, and adding the additional AF2χ functionality to the original localColabFold implementation.

---

AF2χ is currently available for Linux. It is built on [ColabFold](https://github.com/sokrypton/ColabFold) 1.6.3 (`main`, `commit: 1b5ff19cd16515b6e7d888d0ebeb3f4872ea66d9` - December 2026), with its faster AF2 kernels ([colabfold-kernels](https://pypi.org/project/colabfold-kernels)), AlphaFold [2.3.23](https://pypi.org/project/alphafold-colabfold), jax ≥ 0.6.2 and OpenMM ≥ 8.5. Earlier releases of AF2χ used ColabFold [v1.5.5](https://github.com/matteo-cagiada/ColabFold-sc) and AlphaFold 2.3.7.

### 📂 Repository layout

| Path | Purpose |
| --- | --- |
| `install_colabbatch_linux.sh` | installs the localColabFold version AF2χ is built on |
| `patcher_colabfold_linux.sh` | copies the AF2χ code and parameters into that installation |
| `src/` | the AF2χ code and rotamer parameters applied by the patcher |
| `src/af2chi-relax/` | the native GPU relax of the ensemble (CUDA, built by the patcher); see its README |
| `tools/bench_relax_backends.py` | compares the native and OpenMM relax on the same ensemble members |
| `tools/check_population_fit.py` | compares the χ-population fit with the original fit on stored AF2 angles |
| `tools/traj2af2chi.py` | builds a template ensemble (mmCIF) from a trajectory or PDB files |
| `tools/environment.yml`, `install_af2chi_tools.sh` | small separate environment for the tools |
| `Containerfile` | container recipe: builds the image by running the two scripts above |
| `af2chi-entrypoint.sh` | container entrypoint (prepares the weights directory) |
| `run_af2chi.sh` | run the container with docker, podman or apptainer |

## ✨ What's new (December 2026 update)

- **ColabFold 1.6.3.** AF2χ now runs on ColabFold 1.6.3 with its faster AF2 kernels, AlphaFold 2.3.23, current jax and OpenMM 8. The installer and the container were updated accordingly; reinstall with `install_colabbatch_linux.sh` and patch again.

- **Ensemble relax on the GPU (`--relax-backend`).** Relaxing each ensemble member was most of an AF2χ run (2–6 s per member with OpenMM on the CPU). AF2χ can now relax members natively on the GPU with [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda)'s port of AlphaFold's amber relax, with AF2χ's χ1/χ2 restraints added (`src/af2chi-relax`). The patcher builds it when `nvcc` is available. `--relax-backend auto` (the default) uses it when it is built and a GPU is visible, else the OpenMM relax as before; `native` or `openmm` choose explicitly. The log states which one ran.

- **Faster χ-population fitting.** The MaxEnt reweighting of the χ distributions is solved exactly in the two parameters its solution depends on, for all residues at once, instead of with SLSQP over the 36 bin weights. It takes under a second per protein instead of 30–80 s. On 19 stored AF2χ runs (2,315 residue-χ fits) the fitted distributions match the previous fit to a median of 2·10⁻⁷ per bin, and to within 2·10⁻² where the previous optimiser stopped short of the minimum (prolines with χ uncertainty under 2°).

- **One structure per template, in order (`--n-struct-ensemble -1`).** With a template ensemble, AF2χ can now build its ensemble on the templates one by one, in file-name order, instead of drawing them at random: structure *i* is built on template *i*. A file `{fasta_name}_sidechain_ensemble_backbones.tsv` now records the template each structure was built on, in both modes. See [One structure per template](#-one-structure-per-template-in-order).

- **Force-field atom names in `traj2af2chi.py`.** The converter now also renames the heavy atoms that CHARMM, GROMOS, OPLS and GROMACS name differently from AF2: Ile `CD` becomes `CD1`, and the C-terminal `OT1`/`OT2` (CHARMM) or `OC1`/`OC2` (GROMACS) become `O`/`OXT`. Before, AF2 lost these atoms from the templates, and with them the Ile χ2 angle and the C-terminal ψ. Rebuild template ensembles made from CHARMM or GROMACS files.

- **Fix: residues built on a line, and a relax that could hang. Pull and run the patcher again.** When a residue's CA–C bond lay exactly along z, AF2χ built that residue with all its atoms on a line through its CA. With coordinates in steps of 0.01 Å, as in xtc files, this happens to about one residue in 140,000, or one structure in 600 for a protein of 230 residues. The relax then hung at 100 % CPU with no message (the last residue of a chain, or a Trp, Asp or Glu, whose energy became NaN), or it ended and the structure was accepted with that residue damaged, often mirrored at its CA, without a warning. AF2χ now moves such a C by 0.001 Å before it builds the residue. Ensembles built before this fix from trajectory frames, or from other coordinates rounded to 0.01 Å, may hold such residues. In addition, the native relax no longer loops when an energy or a force becomes NaN for any other reason: it fails, and AF2χ rejects that attempt with a warning naming the file and draws again. Ten failed relaxes in a row stop the run. Part of the fix is in the compiled library (`libaf2chi_relax.so`), so `git pull` alone is not enough: run `./patcher_colabfold_linux.sh` again, with `nvcc` available and without `AF2CHI_SKIP_NATIVE_RELAX=1`, at a time when no AF2χ run is using the installation. If AF2χ loads an older library, the log warns `... is older than this AF2chi expects`.

- **Fix: D residues from side chains drawn into each other. Pull and run the patcher again.** AF2χ draws χ1/χ2 for each residue on its own, so a side chain (often a Trp or Tyr ring) could be built through another residue's CB or backbone. The relax then pushed that CB through: about 5 % of the structures came out with a D residue (a mirrored CA), or a Thr or Ile with a mirrored CB, and the clash and RMSD filters did not catch it. This happened on any backbone, AF2's prediction or a template. AF2χ now checks each structure it builds with the clash rule of `--clash-threshold` and, before the relax, draws the side chains involved again from their populations, up to 50 times each, keeping a draw that overlaps nothing. After the relax it rejects any structure in which a CA, or the CB of a Thr or Ile, changed hand, and draws again. On two test proteins (299 structures) the structures with a D residue went from 6.4 % to none, and fewer were rejected for clashes. The redraw takes about 5–15 ms per structure for proteins of 58–129 residues and 25–140 ms for two-chain complexes of 284–632 residues, on one CPU core. It moves some χ populations of the ensemble away from the fitted distributions, most for arginines. The log gives the side chains redrawn and every structure rejected for a mirrored residue. Ensembles made before this fix may contain D residues.
- **Fix: disulfides kept.** χ1 was drawn for each Cys on its own, so the two SG of a disulfide often ended up apart, and the relax bonds two SG only when they start within 3 Å: 26–46 % of the structures of BPTI and lysozyme had a broken disulfide. AF2χ now takes as a disulfide every Cys pair whose SG atoms are within 2.5 Å in any input template (two free thiols do not come that close), or in the AF2 prediction when the structures are built on AF2's backbone, and closes it in every structure whose backbone lets the two SG meet, also where a template frame had it open: frames of a simulation, and more so back-mapped ones, often have SG 3–4 Å apart. The χ1 of the two Cys are drawn together, weighting each pair of χ1 bins by their populations and by the geometry of the bridge it builds, and the redraw leaves these Cys alone. On BPTI and lysozyme (200 structures each) no structure has a broken disulfide, from 26 % and 46 %; the same in complexes, for disulfides within and between chains. The log names the disulfides and, for a template ensemble, in how many templates each was closed.

## ✨ What's new (Sept-Oct 2026 update)

This release adds three things over the first version of AF2χ:

- **Complexes are now supported.** Side-chain prediction and ensemble generation work on multi-chain systems, not only monomers. Pass a complex the same way you would in ColabFold (chains separated by `:` in the FASTA, or a multi-chain template), and AF2χ handles the per-chain backbones and χ-angle bookkeeping for you.

- **Ensemble-based generation (`--generate-from-templates`).** Instead of building the structural ensemble around a single AF2 backbone, AF2χ can take a *conformational ensemble* of templates and sample backbones from it, reweighting the side-chain distributions on top. This lets you propagate backbone heterogeneity (from MD, NMR models, or multiple crystal forms) into the side-chain ensemble. See the `--af2chi-ensemble` preset below.

- **Stricter clash checking.** Generated structures are now screened with a more strict heavy-atom clash detector that ignores pairs fixed by peptide geometry (1,2 bonds and 1,3 neighbours, including the proline ring) and disulfide-bonded SG pairs, so real side-chain clashes are no longer masked by bonded contacts.

- **One-flag presets.** `--af2chi-backbone` and `--af2chi-ensemble` expand into the full, tested option sets for the two standard AF2χ configurations. See [Standard configurations](#-standard-configurations).

- **A trajectory converter.** `tools/traj2af2chi.py` turns an MD trajectory, a multi-model PDB, or a folder of PDB files into an AF2-compatible mmCIF ensemble in one step, ready for `--af2chi-ensemble`. See [Helper tools](#-helper-tools-building-a-template-ensemble).

- **A container image.** A prebuilt OCI image is published on the GitHub Container Registry and runs under Docker, Podman or Apptainer, with the AlphaFold2 weights kept outside the image and downloaded on first use. See [AF2χ in a container](#-af2χ-in-a-container).

## ⚙️ Installing AF2χ

### 🔹 Install localColabFold

To start, clone the repository on your local machine and navigate in the repository directory:

```bash
git clone https://github.com/matteo-cagiada/AF2chi_localcolabfold.git

cd AF2chi_localcolabfold
```

Next, you need to install a localColabFold version compatible with AF2χ. We provide an installation script `install_colabbatch_linux.sh` in the repository, which installs our tested version of localColabFold. The script is a modified version of the original installation script from the localColabFold repository, with adjustments to dependencies to maximise compatibility.

**N.B.:** LocalColabFold works with **CUDA >= 12.0**. If you encounter dependency issues, refer to the [localColabFold](https://github.com/YoshitakaMo/localcolabfold) documentation for troubleshooting.

The script also installs the CUDA compiler (`cuda-nvcc`, CUDA 12.8) and a C++ compiler into the environment, which the patcher uses to build AF2χ's native GPU relax.

```bash
# Use install_colabbatch_linux.sh to install localColabFold
./install_colabbatch_linux.sh
```

#### 📁 Installation Directory

**By default** `install_colabbatch_linux.sh` installs localColabFold in the directory where the script is executed. If you prefer a different location, move the script to your desired directory before running it.

---

### 🔹 Applying the AF2χ Patch

#### ✅ If localColabFold is installed in the default `af2chi_localcolabfold` directory:

```bash
# Apply the patch to the default installed localColabFold version
./patcher_colabfold_linux.sh
```

#### ✅ If localColabFold is installed in a different directory:

Run the patcher script and provide the path to the localColabFold folder (localcolabfold) as an argument:

```bash
# Apply the patch to localColabFold in a custom location
./patcher_colabfold_linux.sh <path-to-colab-conda>
```

##### Example Usage

If localColabFold is installed in `/users/your_username/home/bin/`, the command line would be:

```bash
./patcher_colabfold_linux.sh /users/your_username/home/bin/localcolabfold/
```

The patcher will replace the file in the localcolabfold installation and add the AF2χ data dependencies and parameters.

It then builds the native GPU relax (`libaf2chi_relax.so`) for the GPU it sees, or for compute capability 7.5–9.0 when it sees none. If no `nvcc` is found, or the build fails, the patcher says so and AF2χ relaxes with OpenMM instead. To build it later, or for other GPUs, see [`src/af2chi-relax/README.md`](src/af2chi-relax/README.md).

---

## 🚀 Inference with AF2χ

AF2χ inference is similar to the original localColabfold implementation.

➡️ **Activate conda enviroment:**
You need first to make the inference command `colabfold_batch` available: to do this you can either:

1. add localColabFold to the enviromental variable list:

```bash
# For bash or zsh
# e.g. export PATH="/<path_to_folder>/localcolabfold/colabfold-conda/bin:$PATH"
export PATH="/<path_to_folder>/localcolabfold/colabfold-conda/bin:$PATH"
```

2. or activate the localColabFold enviroment directly with conda :

```bash
conda activate  /<path_to_folder>/localcolabfold/colabfold-conda
```

You can now run the main localColabFold inference script `colabfold_batch`.

➡️ **Running inference**

`colabfold_batch` provides many options. To see all the options available use the help command:

```bash
colabfold_batch --help
```

AF2χ options are displayed in the AF2chi section, here reported:

```
AF2chi:

  --af2chi              run af2chi to predict sidechain populations and generate a structural
                        ensemble with sidechain predictions (default: False)
  --af2chi-backbone TEMPLATE_PATH
                        Standard AF2chi run on a single backbone (preset, see below)
                        (default: None)
  --af2chi-ensemble TEMPLATE_PATH
                        Standard AF2chi run reweighting a template ensemble (preset, see below)
                        (default: None)
  --no-reweight         run af2chis production on prior library, don't apply re-weighting
                        (default: False)
  --no-ensemble         do not create ensemble of pdb with sidechain predictions, only save the
                        sidechain chi distributions (default: False)
  --no-save-distributions
                        do not save the sidechain chi distributions (default: False)
  --struct-weight STRUCT_WEIGHT
                        run af2sidechains with specified struct-weight (0.85 is default)
                        (default: 0.85)
  --n-struct-ensemble N_STRUCT_ENSEMBLE
                        number of structures to generate in the af2chi ensemble (100 is default).
                        With a template ensemble each structure is built on a template drawn at
                        random; -1 instead builds one structure per template, in file-name order
                        (needs --af2chi-ensemble or --generate-from-templates). (default: 100)
  --custom-prior CUSTOM_PRIOR
                        path to custom distribution to use as prior in af2sidechains
                        (default: None)
  --generate-from-templates
                        Use templates to generate backbones for af2chi ensemble.
                        (default: False)
  --clash-threshold CLASH_THRESHOLD
                        Heavy-atom clash cutoff: atoms clash if distance < FACTOR*(r_i+r_j).
                        Higher = stricter. Usable range: 0.65-0.80. Side chains that overlap
                        by this rule after building are drawn again before the relax.
                        (default: 0.8)
  --relax-backend {auto,native,openmm}
                        Relax of the AF2chi ensemble: 'native' runs colabfold-cuda's GPU relax
                        (libaf2chi_relax.so), 'openmm' the original PDBFixer + OpenMM relax, 'auto'
                        native when it is built and a GPU is visible, else openmm. (default: auto)

```

The different options allow you to run the AF2χ pipeline either partially or fully. You can also adjust several parameters, including the number of output structures in the final ensemble.

---

## 🎛 Standard configurations

We tested AF2χ in three configurations. The last two have a **one-flag preset** that expands to the full option set, so you only need to give the template folder.

### 1. AF2χ with standard AF2 inference

This setup uses full MSA and no structural templates as input to the model. It is recommended when the native structure of your protein is unknown.

```bash
colabfold_batch --af2chi <input_fasta> <output_folder>
```

### 2. AF2χ around a single template backbone — `--af2chi-backbone`

Based on [Roney & Ovchinnikov, 2022](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.129.238101), this configuration uses the query sequence together with a custom structure template and no MSA. It samples χ-angle distributions and generates a structural ensemble around the input template, and is the recommended setup when you have a structure you want to describe.

```bash
colabfold_batch --af2chi-backbone ../templates/ <input_fasta> <output_folder>
```

which is equivalent to:

```bash
colabfold_batch --af2chi --templates --custom-template-path ../templates/ \
  --msa-mode single_sequence --model-order 1,2 --n-struct-ensemble 100 \
  <input_fasta> <output_folder>
```

### 3. AF2χ reweighting a template ensemble — `--af2chi-ensemble`

Here the template folder contains a **conformational ensemble** rather than a single structure. Backbones are drawn from the ensemble and the side-chain distributions are reweighted on top of them, so backbone heterogeneity is carried into the final side-chain ensemble.

```bash
colabfold_batch --af2chi-ensemble ../templates/ <input_fasta> <output_folder>
```

which is equivalent to:

```bash
colabfold_batch --af2chi --templates --custom-template-path ../templates/ \
  --msa-mode single_sequence --model-order 1,2 --generate-from-templates \
  --n-struct-ensemble 100 <input_fasta> <output_folder>
```

#### 🔹 One structure per template, in order

By default each structure of the ensemble is built on a template drawn at random from the folder, so a template can be used several times or not at all. To build exactly one structure on each template instead, in order, pass `--n-struct-ensemble -1`:

```bash
colabfold_batch --af2chi-ensemble ../templates/ --n-struct-ensemble -1 \
  <input_fasta> <output_folder>
```

With 50 templates this gives 50 structures: `{fasta_name}_sidechain_ensemble_relaxed_0.pdb` is built on the first template in file-name order, `..._1.pdb` on the second, and so on. For a folder made by `tools/traj2af2chi.py`, file-name order is the frame order (`x001.cif` → `relaxed_0`). If a structure is rejected by the clash or RMSD filters, AF2χ draws new side chains on the same template, up to 3 attempts; a template that fails all 3 is left out, with a warning in the log, and its number is missing from the file names. `-1` needs a template ensemble, so it works only with `--af2chi-ensemble` or `--generate-from-templates`.

In both modes, `{fasta_name}_sidechain_ensemble_backbones.tsv`, next to the `sidechain_ensemble` folder, records which template each structure was built on:

```
structure	backbone	template	attempts
1ubq_sidechain_ensemble_relaxed_0.pdb	0	x001.cif	1
1ubq_sidechain_ensemble_relaxed_1.pdb	1	x002.cif	2
none	2	x003.cif	3
```

`backbone` is the template's 0-based position in file-name order and `attempts` the number of attempts the structure took. With `-1` there is one row per template, and `none` marks a template that was left out.

### 🔧 Customising a preset

Everything a preset sets is a **default**: pass the option yourself and your value is used instead. For example, a smaller ensemble:

```bash
colabfold_batch --af2chi-ensemble ../templates/ --n-struct-ensemble 50 \
  <input_fasta> <output_folder>
```

The presets always enable `--af2chi`, `--templates` and (for `--af2chi-ensemble`) `--generate-from-templates`, and they own the template path, so `--custom-template-path` and `--pdb-hit-file` cannot be combined with them. Everything else — `--msa-mode`, `--model-order`, `--n-struct-ensemble`, `--struct-weight`, `--clash-threshold`, `--no-reweight`, … — is yours to override. Every override is written to `log.txt`.

⚠️ **Options are not adjusted for each other.** If you change `--msa-mode` away from `single_sequence`, the model order stays at the preset value `1,2` and AF2χ only warns you about it. Models 1 and 2 are the template-aware ones; with a real MSA you usually want `--model-order 3,4,5`:

```bash
colabfold_batch --af2chi-backbone ../templates/ \
  --msa-mode mmseqs2_uniref_env --model-order 3,4,5 <input_fasta> <output_folder>
```

### ⚠️ Template input

1. AF2 accepts only mmCIF (.cif) files as input templates. You can download .cif files directly from the RCSB PDB. If you have. a.pdb you NEED to convert to .cif first.
    
3. **Folder & naming:** the template files must be placed inside their own folder and named using 4 lowercase letters/numbers, following classic PDB naming conventions.

4. **Multiple templates & complexes:** there are no restrictions on the number of input templates, however if either  `--af2chi-ensemble` or  `generate-from-templates` is not set AF2 will automatically use the first compatible structure that aligns with the query sequence. Complex structures can also be used as templates.

**For `--af2chi-ensemble`:** every conformer of your ensemble goes in the same folder, one file per conformer, each with its own 4-character name. AF2χ reports how many backbones it loaded at the start of ensemble generation: check that number matches your ensemble size, since a conformer that fails to parse is skipped with a warning.

**Building the folder automatically:** if your ensemble comes from MD, from NMR models, or from any set of PDB files, use `tools/traj2af2chi.py` instead of converting by hand — see the next section.

### 🧬 Complexes

AF2χ now supports multi-chain systems. Provide the complex as you would in ColabFold (chains separated by `:` in the FASTA file) and, if you are using templates, a multi-chain template structure. Both presets work on complexes. Refer to the ColabFold documentation for the details of complex input formatting.

---

## 🧰 Helper tools: building a template ensemble

`tools/traj2af2chi.py` converts a trajectory, a multi-model PDB, or a folder of PDB files into the mmCIF ensemble that `--af2chi-ensemble` expects. It handles the AF2-specific requirements for you: 4-character lowercase names, the metadata block AF2's template featurizer needs, and the residue naming that MD force fields get wrong from AF2's point of view.

### 🔹 Installing the tools environment

The converter needs **MDAnalysis** for trajectory input. Keep it out of the AF2χ environment: MDAnalysis brings its own numpy/scipy constraints, and the AF2χ environment has a carefully pinned jax / OpenMM stack that is not worth disturbing for a script that runs once per ensemble.

```bash
# creates ./af2chi-tools-env with python, MDAnalysis and Biopython
./install_af2chi_tools.sh

# or, if you prefer to drive conda yourself
conda env create -f tools/environment.yml
```

The installer uses whatever it finds (micromamba, mamba or conda) and downloads a local micromamba if there is none. It needs no root access and does not touch your base environment.

**PDB input needs nothing extra.** MDAnalysis is imported only when you pass a trajectory, so `-p` works inside the AF2χ environment itself, which already has Biopython.

### 🔹 Usage

```bash
conda activate ./af2chi-tools-env

# every 10th frame of a trajectory, protein only, frames superimposed
python tools/traj2af2chi.py -x traj.xtc -t topol.tpr -s 10 --align -o templates/

# a frame range
python tools/traj2af2chi.py -x traj.xtc -t topol.gro --start 1000 --stop 2000 -s 5 -o templates/

# NMR models or any multi-model PDB
python tools/traj2af2chi.py -p models.pdb -o templates/

# a folder of single-structure PDB files
python tools/traj2af2chi.py -p pdbs/ -o templates/
```

Then run AF2χ on the result:

```bash
colabfold_batch --af2chi-ensemble templates/ input.fasta results/
```

Main options:

| Option | Meaning |
| --- | --- |
| `-x/--traj`, `-t/--top` | trajectory and topology (`.xtc/.trr/.dcd`, `.tpr/.gro/.pdb/.psf`) |
| `-p/--pdb` | PDB file (single or multi-model) or directory of PDB files |
| `-o/--output` | output directory for the mmCIF ensemble (default `templates/`) |
| `--start`, `--stop`, `-s/--step`, `--frames` | frame selection |
| `--select` | MDAnalysis selection string (default `protein`) |
| `--align` | superimpose all frames on the first selected frame (CA atoms) |
| `--prefix` | first character of the output names (default `x` → `x001.cif`) |
| `--no-resname-fix` | keep MD residue and atom names as they are |
| `--overwrite` | write into a directory that already holds `.cif` files |

### 🔹 What it handles for you

- **MD residue names.** `HID`, `HIE`, `HIP`, `HSD`, `HSE`, `CYX`, `ASH`, `GLH`, `LYN`, `MSE` and friends are renamed to their standard equivalents in the coordinates, not just in the sequence header — AF2's template parser reads the coordinate residue names, and an unknown one costs you the template. Selenomethionine's `SE` atom becomes `SD`, and capping groups (`ACE`, `NME`, `NMA`, `NH2`) are dropped. Every change is reported once.
- **MD atom names.** AF2 places a template atom by its name, so a heavy atom with a force-field name is lost, and every torsion that uses it. Ile's `CD` (CHARMM, GROMOS, OPLS) becomes `CD1`, which defines Ile χ2, and the C-terminal `OT1`/`OT2` (CHARMM) and `OC1`/`OC2` (GROMACS) become `O`/`OXT`. Hydrogen names are left alone: AF2 templates have no hydrogens.
- **Complexes.** Identical chains are collapsed into a single mmCIF entity, different chains get their own, as AF2 expects. If your topology has no chain IDs, the script warns you, since AF2 would otherwise read a multi-chain system as one long chain.
- **Consistency checks.** It refuses to write into a directory that already contains `.cif` files (AF2χ would use those as templates too), warns if a member has a different sequence from the first one, and warns above 200 templates, where the template search step starts to dominate the runtime.

⚠️ `--align` loads the selected frames into memory. For long trajectories, subsample with `--step` first. Alignment is cosmetic as far as AF2χ is concerned — the ensemble is valid either way — but it makes the output easier to inspect.

⚠️ Names are limited to 999 structures (`x001`–`x999`), which is far more than a useful template ensemble. Use `--step` to subsample.

---

## 🧬 Output of AF2χ

AF2χ generates χ-angle distributions and then samples from these distributions to generate a structural ensemble.

Along with the localColabFold output, the standard output of AF2χ includes:

- The final χ-angle distributions for χ1 and χ2, for the highest ranked model (using AF2 ranking), saved as a dictionary in a JSON file: `{fasta_name}_rank_001_sc_distributions_fitted.json`. For each residue, the χ-angle population is reported as a discrete probability distribution with 36 bins, ranging from 0 to 360 (10-degree binning).

```
Example of {fasta_name}_rank_001_sc_distributions_fitted.json

{
    "chi1": { ### distribution for χ1
        "MET1": [  ### target residues
            2.2316944008858687e-05, ### prob for the 10-degree bin (from 0 to 10 degrees)
            0.00031300707341209516,
            0.003013823938645255,
            0.018280426832940892,
            0.06929143379141825
            ....
            ....
            0.16224556084048378,
            0.2354311056946399,
            0.2115453774166867 ### prob last 10-degree bin (from 350 to 360 degrees)
            ]
            ....
            ....

        "THR102": [ ## second target residue
            0.11728960066637872,
            0.04026974898543387,
            ....
            ....
            0.008523468473728073,
            0.0011102230062327329,
            9.19117342736029e-0]
    }

  "chi2": { ### distribution for χ2
      "MET1":[....]
      .....
    }
}
```

- The structural ensemble, saved as PDB files in the subfolder `sidechain_ensemble`. The standard ensemble size is 100 structures.

- When the ensemble is built on a template ensemble (`--af2chi-ensemble` or `--generate-from-templates`), the template each structure was built on, in `{fasta_name}_sidechain_ensemble_backbones.tsv` (see [One structure per template](#-one-structure-per-template-in-order)).

Additional AF2χ options available during inference may modify or remove some of these outputs, in particular:

- `--no-ensemble` and `--no-save-distributions` will remove both the final ensemble and the JSON file from the output.

- `--no-reweight` will generate χ-angle populations using the prior distribution, returning these in the dictionary: `{fasta_name}_rank_001_sc_distributions_prior.json`, and generate the structural ensemble using the prior distributions.

### 📄 Reading the log

Ensemble generation reports its settings in `log.txt` (and on screen), which is the quickest way to confirm a run did what you intended:

```
INFO Generating ensemble of 100 structures for 1ubq
INFO Backbone source: template ensemble (37 backbones, sampled uniformly)
INFO Clash threshold: 0.8
...
INFO Ensemble: 14.2 side chains redrawn per attempt, overlaps left in 31 attempt(s); 0 attempt(s) rejected for a mirrored CA or Thr/Ile CB
INFO Ensemble creation complete - 100 structures - acceptance rate: 68.5% - total_tentatives: 146
```

For a protein with disulfides a line such as `Disulfides (from the input templates): CYS22-CYS96 (closed in 31 of 37), ...` names them; a warning counts any that no χ1 could close on its backbone.

Side chains built into another residue are drawn again before the relax; "overlaps left" counts the structures in which some overlap remained after the redraw (the relax usually resolves it). A structure whose relax mirrored a residue is rejected and named in a line `Ensemble: attempt rejected, the relax mirrored ...`.

A low acceptance rate means many sampled structures were rejected by the clash or RMSD filters. Lowering `--clash-threshold` (towards `0.65`) relaxes the clash criterion; note that generation stops after `3 × --n-struct-ensemble` attempts, so a very low acceptance rate can produce a smaller ensemble than requested. With `--n-struct-ensemble -1` the limit is 3 attempts per template, and the log names each template left out.

---

## 📦 AF2χ in a container

A prebuilt image is published on the GitHub Container Registry. It is a standard OCI image, so it runs under **Docker**, **Podman** and **Apptainer/Singularity** alike — nothing about it is Docker-specific.

The AlphaFold2 weights are **not** inside the image. They are downloaded on the first run into a directory of your choice and reused afterwards, exactly as in a native install.

### 🔹 Get the image

```bash
# Docker
docker pull ghcr.io/matteo-cagiada/af2chi:1.0

# Podman
podman pull ghcr.io/matteo-cagiada/af2chi:1.0

# Apptainer / Singularity (clusters): converts it to a single .sif file
apptainer build af2chi.sif docker://ghcr.io/matteo-cagiada/af2chi:1.0
```

### 🔹 Run it

The simplest way is the wrapper script in this repository. It mounts the current directory into the container and passes everything through to `colabfold_batch`:

```bash
./run_af2chi.sh --cache /path/to/weights --af2chi-backbone templates/ input.fasta results/
./run_af2chi.sh --cache /path/to/weights --af2chi-ensemble templates/ input.fasta results/
./run_af2chi.sh --cache /path/to/weights --af2chi input.fasta results/
```

> ⚠️ **Two things worth knowing the first time.**
>
> 1. **Paths are relative to the directory you launch from**, which is what the container sees as its working directory. Pointing outside it (`../UBQ/input.fasta`, or `--data /shared/weights`) is fine — the wrapper notices, binds that location too, and says so — but the tidiest setup is to launch from a directory that holds the inputs, the templates and the output location.
> 2. **Pick the engine explicitly if you have more than one.** Autodetection prefers Podman, so on a machine with both Podman and Apptainer installed, pass `--engine apptainer` to use the `.sif`.

A worked example. From a directory holding the repository, the inputs and the image side by side:

```
.
├── AF2chi_localcolabfold/      # the repository, with run_af2chi.sh
│   └── af2_weights/            # the weights cache (created on first run)
├── af2chi.sif                  # the image
└── UBQ/
    ├── templates/
    └── rcsb_pdb_1UBI.fasta
```

```bash
AF2chi_localcolabfold/run_af2chi.sh \
    --engine apptainer \
    --cache AF2chi_localcolabfold/af2_weights \
    --af2chi-backbone UBQ/templates/ UBQ/rcsb_pdb_1UBI.fasta UBQ/results
```

Every path is relative to the directory you launched from, exactly as in a native install. `--image` is not needed here: with `--engine apptainer` the wrapper looks for `./af2chi.sif`, and for the other engines it defaults to the published image. Writing `colabfold_batch` before the AF2χ options is also accepted, if you prefer being explicit.

| Wrapper option | Meaning |
| --- | --- |
| `--cache PATH` | where the AlphaFold2 weights are kept on the host (downloaded there on first use) |
| `--image REF` | image reference, or path to a `.sif` (default: `./af2chi.sif` for Apptainer, the published image otherwise) |
| `--engine NAME` | `docker`, `podman` or `apptainer`. Autodetection prefers Podman, so set this when several are installed |
| `--mount HOST:CONT` | make another host directory visible inside the container, repeatable |
| `--cpu` | run without a GPU |
| `--dry-run` | print the command instead of running it |

Wrapper options come **before** the `colabfold_batch` options. Each also has an environment-variable form (`AF2CHI_CACHE`, `AF2CHI_IMAGE`, `AF2CHI_ENGINE`, `AF2CHI_GPU`).

<details>
<summary>The same, without the wrapper</summary>

**Docker**

```bash
docker run --rm --gpus all \
    -u "$(id -u):$(id -g)" \
    -v /path/to/weights:/cache \
    -v "$PWD":/work -w /work \
    ghcr.io/matteo-cagiada/af2chi:1.0 \
    --af2chi-backbone templates/ input.fasta results/
```

**Podman** (identical apart from the GPU flag and the SELinux `:z` suffix)

```bash
podman run --rm --device nvidia.com/gpu=all \
    -v /path/to/weights:/cache:z \
    -v "$PWD":/work:z -w /work \
    ghcr.io/matteo-cagiada/af2chi:1.0 \
    --af2chi-backbone templates/ input.fasta results/
```

**Apptainer / Singularity**

```bash
apptainer run --nv \
    -B /path/to/weights:/cache \
    -B "$PWD":/work --pwd /work \
    af2chi.sif \
    --af2chi-backbone templates/ input.fasta results/
```

`/cache` and `/work` are paths *inside* the container; the host side is yours to choose. The current directory is mounted as `/work`, so relative paths behave as in a native install — and, for the same reason, files outside it are not reachable unless you bind them as well.

</details>

### 🔹 AlphaFold2 weights

Three ways to provide them:

1. **Let the first run download them** (default). Whatever you mount at `/cache`, or pass to `--cache`, receives the ~4 GB download once and is reused afterwards.
2. **Use weights you already have.** Mount them read-only and pass ColabFold's own flag: `--data /weights`. `/cache` is then unused.
3. **Bake them into the image**: build with `--build-arg BAKE_PARAMS=true` for a self-contained image needing no mount (~4 GB larger).

### 🔹 GPU support

| Engine | Host requirement | Flag |
| --- | --- | --- |
| Docker | NVIDIA Container Toolkit | `--gpus all` |
| Podman | NVIDIA Container Toolkit + `nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml` | `--device nvidia.com/gpu=all` |
| Apptainer | NVIDIA driver only | `--nv` |

On clusters where you cannot install the container toolkit, use Apptainer: `--nv` needs nothing beyond the driver that is already there.

### 🔹 Podman: first-time setup

Rootless Podman works well on clusters, but a few host settings usually need fixing once. Run the checks first and only apply the fixes you need.

```bash
podman info --format '{{.Host.IDMappings}}'     # must list UID/GID map entries
podman info --format '{{.Store.GraphRoot}}'     # where images are stored
podman info --format '{{.Host.CgroupManager}}'
```

**No ID mappings / `newuidmap` errors.** Your account has no subordinate UID range, and rootless containers cannot start without one. Only an administrator can add it:

```bash
sudo usermod --add-subuids 100000-165535 --add-subgids 100000-165535 <user>
```

**`lsetxattr ... operation not supported`, or a warning that the backing store is a network file system.** Podman's `overlay` driver needs extended attributes, which NFS, Lustre and GPFS do not provide. Point the image store at local disk:

```bash
mkdir -p ~/.config/containers
cat > ~/.config/containers/storage.conf <<'EOF'
[storage]
driver = "overlay"
graphroot = "/local/scratch/$USER/containers"
runroot   = "/local/scratch/$USER/containers-run"
EOF
podman system reset -f
```

Allow ~15 GB there. If no local disk is available, `driver = "vfs"` works on network storage at the cost of roughly double the space and a slower pull.

**`lstat /run/user/<uid>: no such file or directory`.** The session has no systemd user runtime directory:

```bash
export XDG_RUNTIME_DIR="/local/scratch/$USER/podman-run"
mkdir -p "$XDG_RUNTIME_DIR" && chmod 700 "$XDG_RUNTIME_DIR"
```

Add that to your shell profile. `loginctl enable-linger "$USER"` is the cleaner fix where it is permitted.

**`The cgroupv2 manager is set to systemd but there is no systemd user session`.** Harmless, but silenced with:

```bash
cat >> ~/.config/containers/containers.conf <<'EOF'
[engine]
cgroup_manager = "cgroupfs"
events_logger = "file"
EOF
```

**`Repo not found` on `registry.access.redhat.com`.** Podman resolved a short image name against its default registries. Always give the fully qualified reference, `ghcr.io/matteo-cagiada/af2chi:1.0`, not `af2chi:1.0`.

**No way to configure the GPU.** `--device nvidia.com/gpu=all` needs the NVIDIA Container Toolkit and a CDI spec, both of which require root on the host. If you cannot get them, build or convert the image once and run it with Apptainer, whose `--nv` needs only the driver:

```bash
apptainer build af2chi.sif docker://ghcr.io/matteo-cagiada/af2chi:1.0
```

### 🔹 Building the image yourself

```bash
git clone https://github.com/matteo-cagiada/AF2chi_localcolabfold.git
cd AF2chi_localcolabfold
podman build -t af2chi:1.0 .        # or: docker build -t af2chi:1.0 .
```

`Containerfile` runs this repository's own `install_colabbatch_linux.sh` and `patcher_colabfold_linux.sh` inside the image, so a container installation matches a native one. The build finishes with a check that the AF2χ options are present, so a patch that failed to apply fails the build instead of surfacing later.

To hand the image to someone without a registry:

```bash
podman save --format oci-archive    -o af2chi-1.0.oci.tar    af2chi:1.0  # Apptainer, Podman
podman save --format docker-archive -o af2chi-1.0.docker.tar af2chi:1.0  # docker load
```

(`docker load` does not read OCI archives, which is why there are two formats.)

---

## 🛠 Troubleshooting

### 🔹 Common Issues & Fixes

#### ❌ Issue: AF2/openMM GCC Library Errors When Running localColabFold

✅ **Fix:** Ensure that the `colabfold-conda` library path is included in your `LD_LIBRARY_PATH` environment variable. To check, print its current value:

```bash
echo $LD_LIBRARY_PATH
```

If the path is missing, prepend the library location with:

```bash
export LD_LIBRARY_PATH=/<path_to_your_installation>/localcolabfold/colabfold-conda/lib/
```

If issues persist, you may need to install the correct version of **GCC** (the missing library is usually specified in the error message). For more information, refer to the [GCC installation guide](https://gcc.gnu.org/install/).

#### ❌ Issue: the log says `Relax backend: openmm ... native relax unavailable`

✅ **Fix:** the native GPU relax was not built, or it sees no GPU. The message gives the reason. Build it with `NVCC=/path/to/nvcc bash src/af2chi-relax/build.sh <site-packages>/colabfold/libaf2chi_relax.so`, or point `AF2CHI_RELAX_LIB` at a library built elsewhere. `--relax-backend native` makes AF2χ stop with this reason instead of falling back to OpenMM.

#### ❌ Issue: GPU Memory Conflicts with Multiple GPUs / Defining a Specific GPU for AF2χ

✅ **Fix:** By default, **AF2χ** (via localColabFold) attempts to utilize all available GPUs, which can cause issues on certain systems. To ensure AF2χ runs on a specific GPU, use the following commands before execution:

```bash
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export CUDA_VISIBLE_DEVICES=N  # Replace N with the GPU index (e.g., 0, 1, etc.)
```

#### ❌ Issue: The ensemble is smaller than `--n-struct-ensemble`

✅ **Fix:** Generation stops after `3 × --n-struct-ensemble` attempts (with `-1`, after 3 attempts on each template). Check the acceptance rate in `log.txt`: if it is low, relax the clash criterion with a lower `--clash-threshold` (e.g. `0.7`), or check that the input template is not strained.

#### ❌ Issue: `--af2chi-ensemble` loads fewer backbones than expected

✅ **Fix:** The number of loaded backbones is logged at the start of ensemble generation. A mismatch means some conformers were skipped: check that every file is a valid mmCIF, named with 4 lowercase characters, and matches the query sequence.

#### ❌ Issue (container): the input file or template folder "does not exist" inside the container

✅ **Fix:** Only the directory you launched from is mounted, so a path reaching outside it is invisible to AF2χ. `run_af2chi.sh` detects and binds such paths for you; if you are calling the engine directly, either launch from a directory containing every input and output, or add the other location yourself (`-v /host/path:/host/path` for Docker and Podman, `-B` for Apptainer).

#### ❌ Issue (container): the wrapper uses Podman when you wanted Apptainer

✅ **Fix:** Autodetection prefers Podman. Pass `--engine apptainer` (or set `AF2CHI_ENGINE=apptainer`), which also makes `./af2chi.sif` the default image.

#### ❌ Issue (container): `lsetxattr ... operation not supported` when pulling with Podman

✅ **Fix:** Podman's image store is on a network filesystem, which does not support extended attributes. Move it to local disk, or switch to the `vfs` driver — see [Podman: first-time setup](#-podman-first-time-setup).

#### ❌ Issue (container): `unresolvable CDI devices nvidia.com/gpu=all`

✅ **Fix:** Podman needs a CDI spec generated from the NVIDIA Container Toolkit: `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`. Without root access on the machine, use Apptainer instead, whose `--nv` needs only the driver.

#### ❌ Issue (container): the weights are downloaded again on every run

✅ **Fix:** Nothing writable is mounted at `/cache`, so they land inside the container and are lost when it exits. Pass `--cache /path/to/weights` (or `-v /path:/cache`) pointing at a directory that persists.

#### ❌ Issue: `traj2af2chi.py` says MDAnalysis is not installed

✅ **Fix:** Trajectory input needs the tools environment: run `./install_af2chi_tools.sh` and activate it. PDB input (`-p`) needs only Biopython and works in the AF2χ environment as it is.

#### ❌ Issue: templates from MD are ignored by AF2, or the sequence does not match

✅ **Fix:** Usually residue naming. Let `traj2af2chi.py` do the conversion rather than converting by hand: it renames force-field residue variants (`HID`, `CYX`, `MSE`, …) to the standard names AF2 expects. If you used `--no-resname-fix`, drop it. Check also that the FASTA sequence matches the template sequence printed by the converter.

#### ❌ Issue: a multi-chain template is read as a single chain

✅ **Fix:** The MD topology has no chain IDs. `traj2af2chi.py` warns when this happens. Set chain IDs before converting, for example in MDAnalysis:

```python
u.select_atoms("segid A").atoms.chainIDs = "A"
u.select_atoms("segid B").atoms.chainIDs = "B"
```

---

## 📝 Reference this work:

If you use our model please cite:

Cagiada, M., Thomasen, F.E., Ovchinnikov S., Deane C.M & Lindorff-Larsen, K. (2025). AF2χ: Predicting protein side-chain rotamer distributions with AlphaFold2. In bioRxiv (p. 2024.05.21.595203). <https://doi.org/10.1101/2024.05.21.595203>

```
@ARTICLE{Cagiada2025-ax,
  title    = "AF2χ: Predicting protein side-chain rotamer distributions with AlphaFold2",
  author   = "Cagiada, Matteo and Thomasen, F. Emil and Ovchinnikov, Sergey and Deane, Charlotte M. and Lindorff-Larsen, Kresten",
  journal  = "bioRxiv",
  pages    = "",
  month    =  ,
  year     =  ,
  language = "en"
```

Also if you use this localColab implementation remember to cite:

- Mirdita M, Schütze K, Moriwaki Y, Heo L, Ovchinnikov S and Steinegger M. ColabFold - Making protein folding accessible to all. Nature Methods (2022) doi:10.1038/s41592-022-01488-1
- If you're using AlphaFold, please also cite:
Jumper et al. "Highly accurate protein structure prediction with AlphaFold." Nature (2021) doi: 10.1038/s41586-021-03819-2
- If you're using AlphaFold-multimer, please also cite:
Evans et al. "Protein complex prediction with AlphaFold-Multimer." BioRxiv (2022) doi: 10.1101/2021.10.04.463034v2

## 🙌 Acknowledgements

We are grateful to Yann Vander Meersche and Tatiana Galochkina for providing the data on the computational performance of the ATLAS MD simulations used in our analyses. We thank Alexander Korsunsky for helpful feedback during the revision process and for pointing out corrections that improved the manuscript quality. We thank Daniel Keedy and the Keedy lab (CUNY Advanced Science Research Center) for their PREreview and for their helpful comments on structural validity, which improved the manuscript. The research was supported by the PRISM (Protein Interactions and Stability in Medicine and Genomics) centre funded by the Novo Nordisk Foundation (NNF18OC0033950, to K.L.-L.) and a Novo Nordisk Foundation Postdoctoral Fellowship (NNF23OC0082912; to MC).  We acknowledge access to computational resources via a grant from the Carlsberg Foundation (CF21-0392; to K.L.-L.) and from the ROBUST Resource for Biomolecular Simulations (supported by the Novo Nordisk Foundation grant no.
NF18OC0032608; to K.L-L.).

---

## 📜 License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.

## 📬 Contact

For questions or support with this repository, please use the GitHub issue tab or reach out to us via email:

📧 Matteo Cagiada: <matteo.cagiada@bio.ku.dk>

📧 Emil Thomasen: <fe.thomasen@bio.ku.dk>

📧 Kresten Lindorff-Larsen: <lindorff@bio.ku.dk>
