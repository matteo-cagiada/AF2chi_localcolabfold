#!/usr/bin/env python
"""Compare AF2chi's two relax backends on the same ensemble members: native (colabfold-cuda omm/relax on the GPU,
libaf2chi_relax.so) and openmm (PDBFixer + OpenMM, the original).

Ensemble members are built the way AF2chi builds them: chi1/chi2 drawn from the fitted populations
(create_pdb_ensemble.sample_sidechains), atoms placed from the backbone frames and torsions with AlphaFold's own
functions (generate_structure_multimer), then relaxed by relax_sidechains with each backend in turn. For each member it
reports the time, how far each backend leaves chi1/chi2 from their targets, the heavy-atom RMSD between the two
backends' structures, and AF2chi's acceptance test (no clash, RMSD to the unrelaxed member under the threshold).

Run it inside the AF2chi environment (colabfold-conda), on an AF2chi output folder:

    python tools/bench_relax_backends.py --run-dir results/ -n 20
    python tools/bench_relax_backends.py --pdb fold.pdb --pops fold_rank_001_sc_distributions_fitted.json -n 20
    python tools/bench_relax_backends.py --run-dir results/ --backends openmm --openmm-gpu     # one backend only

The backbone and backbone torsions come from the rank-1 unrelaxed prediction; only chi1/chi2 are sampled.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


def find_inputs(run_dir: Path):
    pdbs = sorted(run_dir.glob("*_unrelaxed_rank_001_*.pdb"))
    pops = sorted(run_dir.glob("*_rank_001_sc_distributions_fitted.json")) or sorted(run_dir.glob("*_rank_001_sc_pops_fitted.json"))
    if not pdbs or not pops:
        sys.exit(f"{run_dir}: need *_unrelaxed_rank_001_*.pdb and *_rank_001_sc_distributions_fitted.json")
    return pdbs[0], pops[0]


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))


def heavy_atoms(pdb_text):
    """{(chain, resnum, atom name): xyz} for the heavy atoms of PDB text."""
    out = {}
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            element = line[76:78].strip() or line[12:16].strip()[0]
            if element != "H":
                out[(line[21], int(line[22:26]), line[12:16].strip())] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, help="an AF2chi output folder")
    ap.add_argument("--pdb", type=Path, help="the unrelaxed rank-1 prediction (instead of --run-dir)")
    ap.add_argument("--pops", type=Path, help="its *_sc_distributions_fitted.json (instead of --run-dir)")
    ap.add_argument("-n", "--members", type=int, default=10)
    ap.add_argument("--backends", default="native,openmm")
    ap.add_argument("--openmm-gpu", action="store_true", help="OpenMM on its CUDA platform (AF2chi's --use-gpu-relax)")
    ap.add_argument("--stiffness", type=float, default=0.5, help="kcal/mol/A^2 (AF2chi's --relax-stiffness default)")
    ap.add_argument("--clash-threshold", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep", type=Path, help="write every relaxed member here")
    a = ap.parse_args()

    import jax.numpy as jnp
    from alphafold.common import residue_constants
    from alphafold.common.protein import from_pdb_string, to_pdb
    from alphafold.model import all_atom
    from colabfold import af2sidechains_multi as af2chi

    pdb_path, pops_path = (a.pdb, a.pops) if a.pdb else find_inputs(a.run_dir)
    backends = [b.strip() for b in a.backends.split(",") if b.strip()]
    prot = from_pdb_string(pdb_path.read_text())
    pops = json.loads(pops_path.read_text())
    n = len(prot.aatype)
    sequence = ["".join(residue_constants.restypes_with_x[t] for t in prot.aatype)]
    print(f"{pdb_path.name}: {n} residues, {len(set(prot.chain_index.tolist()))} chain(s); populations {pops_path.name}")

    config = af2chi.get_config(n_struct_ensemble=a.members, use_gpu_relax=a.openmm_gpu)
    features = {"aatype": prot.aatype, "residue_index": prot.residue_index - 1, "asym_id": prot.chain_index}
    mask = residue_constants.STANDARD_ATOM_MASK[prot.aatype]
    builder = af2chi.create_pdb_ensemble(config, {"input_features": features, "sc_atom_mask": mask}, Path(tempfile.mkdtemp()), None, is_complex=True)
    (frames,), (aatype,) = builder.backbone_r3_creation(prot.atom_positions[None], is_complex=True)
    angles = np.array(all_atom.atom37_to_torsion_angles(
        aatype=jnp.array(prot.aatype)[None], all_atom_pos=jnp.array(prot.atom_positions)[None],
        all_atom_mask=jnp.array(prot.atom_mask)[None])["torsion_angles_sin_cos"][0])
    rng = np.random.default_rng(a.seed)
    rmsd_threshold = 1 + np.log(np.sqrt(n / 100))
    # the restrained chis (res_chis.csv), with their four atoms (AlphaFold's chi definitions, the same as AF2chi's)
    has_chi = {r.restype: (bool(r.chi1), bool(r.chi2)) for r in config.res_has_chi.itertuples()}
    chi_atoms = []
    for i, t in enumerate(prot.aatype):
        name = residue_constants.restype_1to3.get(residue_constants.restypes_with_x[t], "UNK")
        for c in range(2):
            if has_chi.get(name, (False, False))[c]:
                chi_atoms.append((i, c, [residue_constants.atom_order[x] for x in residue_constants.chi_angles_atoms[name][c]]))

    rows = {b: [] for b in backends}
    pair_rmsd = []
    if a.keep:
        a.keep.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(a.members):
            sampled = builder.sample_sidechains(sequence, angles, pops, rng)
            member = builder.generate_structure_multimer(aatype, frames, jnp.array(sampled))
            unrelaxed = to_pdb(af2chi.class_to_np(member))
            unrelaxed_path = Path(tmp, f"m{k}_unrelaxed.pdb"); unrelaxed_path.write_text(unrelaxed)
            heavy = {}
            for b in backends:
                config.relax_backend = b
                t0 = time.perf_counter()
                relaxed = af2chi.relax_sidechains(pdb_lines=unrelaxed, sampled_angles=sampled, config=config,
                                                  use_gpu=a.openmm_gpu, max_iterations=0, stiffness=a.stiffness, seed=k)
                dt = time.perf_counter() - t0
                path = Path(tmp, f"m{k}_{b}.pdb"); path.write_text(relaxed)
                if a.keep:
                    (a.keep / f"member{k}_{b}.pdb").write_text(relaxed)
                rel = from_pdb_string(relaxed)
                dev = []
                for i, c, ix in chi_atoms:
                    target = np.arctan2(sampled[i, 3 + c, 0], sampled[i, 3 + c, 1])
                    got = dihedral(*rel.atom_positions[i, ix])
                    dev.append(abs(np.angle(np.exp(1j * (got - target)))))
                clashes = af2chi.count_clashes(path, a.clash_threshold)
                rmsd = af2chi.compute_rmsd_to_reference_biopython(unrelaxed_path.resolve(), path.resolve())
                accepted = clashes == 0 and rmsd < rmsd_threshold
                rows[b].append((dt, np.degrees(np.max(dev)), np.degrees(np.mean(dev)), clashes, rmsd, accepted))
                heavy[b] = heavy_atoms(relaxed)
                print(f"  member {k:3d} {b:7s} {dt:7.3f} s  chi dev mean {np.degrees(np.mean(dev)):5.2f} max {np.degrees(np.max(dev)):6.2f} deg"
                      f"  clashes {clashes:3d}  RMSD {rmsd:.3f} A  {'accepted' if accepted else 'rejected'}", flush=True)
            if len(backends) == 2:
                common = heavy[backends[0]].keys() & heavy[backends[1]].keys()
                d = np.array([heavy[backends[0]][x] - heavy[backends[1]][x] for x in common])
                pair_rmsd.append(np.sqrt((d ** 2).sum(1).mean()))
                print(f"  member {k:3d} heavy-atom RMSD {backends[0]} vs {backends[1]}: {pair_rmsd[-1]:.3f} A ({len(common)} atoms)")

    print("\nsummary (the first member's time includes start-up and is left out of the median)")
    for b, r in rows.items():
        t = np.array([x[0] for x in r])
        print(f"  {b:7s} time median {np.median(t[1:] if len(t) > 1 else t):.3f} s (first {t[0]:.3f} s)"
              f"  chi dev mean {np.mean([x[2] for x in r]):.2f} deg, worst {np.max([x[1] for x in r]):.2f} deg"
              f"  accepted {sum(x[5] for x in r)}/{len(r)}  clash-free {sum(x[3] == 0 for x in r)}/{len(r)}")
    if pair_rmsd:
        print(f"  heavy-atom RMSD {backends[0]} vs {backends[1]}: median {np.median(pair_rmsd):.3f} A, max {np.max(pair_rmsd):.3f} A")


if __name__ == "__main__":
    main()
