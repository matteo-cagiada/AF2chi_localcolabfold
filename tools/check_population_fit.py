#!/usr/bin/env python
"""Check AF2chi's chi-population fit (maxent_fit_batch) against the original fit (maxent_fit_reference).

For each run it builds the priors and targets the way AF2chi does, from the stored AF2 side-chain angles
(*_rank_001_sc_angles.npy, (8, N, 7, 2)) and the rank-1 unrelaxed PDB. It then fits every residue's chi1 and chi2
both ways and reports:

- the time each fit takes;
- the largest difference in any bin between the two fitted distributions, and in their circular means;
- with --per-theta, the MaxEnt objective both fits reach at every theta. The batched fit should reach a value at or
  below the original's (lower is better). This doubles the time the original fit takes.

    python tools/check_population_fit.py RUN_DIR [RUN_DIR ...]            # folders with the files above
    python tools/check_population_fit.py --struct-weight 0.85 -j 8 --per-theta RUN_DIR

The original fit is slow (about 0.5 s per residue and chi); -j runs it in that many processes.
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np


def reference_fit(args):
    from colabfold.af2sidechains_multi import maxent_fit_reference
    return maxent_fit_reference(*args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--struct-weight", type=float, default=0.85)
    ap.add_argument("-j", "--jobs", type=int, default=1)
    ap.add_argument("--per-theta", action="store_true", help="also compare the objective at every theta")
    a = ap.parse_args()

    from alphafold.common import residue_constants
    from alphafold.common.protein import from_pdb_string
    from colabfold import af2sidechains_multi as af2chi

    ang = np.deg2rad(np.arange(5, 360, 10.0))
    F = np.stack([np.sin(ang), np.cos(ang)], 1)

    def objective(w, w0, target_deg, err_deg, theta):
        m = np.arctan2(w @ F[:, 0], w @ F[:, 1])
        d = np.angle(np.exp(1j * (m - np.deg2rad(target_deg))))
        return 0.5 * (d / np.deg2rad(err_deg)) ** 2 / theta + np.sum(w * np.log(w / w0))

    worst_dw = 0.0
    n_worse = n_all = 0
    for run in a.runs:
        angles = sorted(run.glob("*_rank_001_sc_angles.npy"))
        pdbs = sorted(run.glob("*_unrelaxed_rank_001_*.pdb"))
        if not angles or not pdbs:
            print(f"{run}: no *_rank_001_sc_angles.npy and *_unrelaxed_rank_001_*.pdb, skipped", file=sys.stderr)
            continue
        x = np.load(angles[0])
        prot = from_pdb_string(pdbs[0].read_text())
        sequence = "".join(residue_constants.restypes_with_x[t] for t in prot.aatype)
        cfg = af2chi.get_config(struct_weight=a.struct_weight)
        pops = af2chi.af2sidechain_pops(cfg)
        t_new = t_ref = 0.0
        dws, dms = [], []
        for chi in ("chi1", "chi2"):
            mean, std, last = pops.af2chi(x, cfg.dict_chi2layer[chi])
            res_list = pops.res_list_with_sel_chi(af2chi.seq2seq(sequence), chi)
            if not res_list:
                continue
            prior = pops.create_combined_prior(res_list, chi, last, cfg.sigmas_restype, cfg.struct_weight,
                                               cfg.rot_lib, cfg.dihedral_angles)
            idx = np.array([int(r[3:]) - 1 for r in res_list])
            w0 = np.array([prior[r] for r in res_list], dtype=np.float64)
            w0[w0 == 0] = 1e-32
            target, err = np.rad2deg(mean[idx]), 2.0 * np.rad2deg(std[idx])

            t0 = time.perf_counter()
            new = af2chi.maxent_fit_batch(w0, cfg.dihedral_angles, target, err, cfg.thetas)
            t_new += time.perf_counter() - t0

            jobs = [(w0[i].copy(), cfg.dihedral_angles, target[i], err[i], cfg.thetas) for i in range(len(res_list))]
            t0 = time.perf_counter()
            if a.jobs > 1:
                with Pool(a.jobs) as pool:
                    ref = np.array(pool.map(reference_fit, jobs))
            else:
                ref = np.array([reference_fit(j) for j in jobs])
            t_ref += time.perf_counter() - t0

            for i in range(len(res_list)):
                dws.append(np.abs(new[i] - ref[i]).max())
                mn, mr = (np.rad2deg(np.arctan2(w @ F[:, 0], w @ F[:, 1])) for w in (new[i], ref[i]))
                dms.append(abs((mn - mr + 180) % 360 - 180))
                # the objective of both at every theta: the batched fit should be at or below the original
                if a.per_theta and err[i] > 0:
                    for th in cfg.thetas:
                        wn = af2chi.maxent_fit_batch(w0[i:i + 1], cfg.dihedral_angles, target[i:i + 1], err[i:i + 1], [th])[0]
                        wr = af2chi.maxent_fit_reference(w0[i].copy(), cfg.dihedral_angles, target[i], err[i], [th])
                        ln, lr = objective(wn, w0[i], target[i], err[i], th), objective(wr, w0[i], target[i], err[i], th)
                        n_all += 1
                        n_worse += ln > lr + 1e-9 * max(1.0, abs(lr))
        worst_dw = max(worst_dw, max(dws))
        print(f"{run}: {len(dws)} residue-chis, original {t_ref:.1f} s, batched {t_new:.2f} s; "
              f"max|dw| median {np.median(dws):.1e} max {np.max(dws):.1e}; mean shift max {np.max(dms):.3f} deg", flush=True)
    print(f"\nlargest |dw| {worst_dw:.1e}" + (f"; batched objective above the original's in {n_worse}/{n_all} (residue, theta) fits"
                                              if a.per_theta else ""))


if __name__ == "__main__":
    main()
