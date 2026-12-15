#!/usr/bin/env python
"""Tests AF2chi's native relax (libaf2chi_relax.so) on this machine's GPU, without the rest of AF2chi.

Needs numpy and the library built with build.sh. No JAX, AlphaFold, OpenMM or PDBFixer.

Each ensemble member is made the way AF2chi makes one: chi1/chi2 of every residue that has them are drawn from the
fitted populations (bin centres, as create_pdb_ensemble.sample_sidechains draws them), the prediction's side chains are
rotated to those angles, and the result is relaxed with the same angles as its restraint targets. For each member it
reports:
  - the time of the relax (the first call, which also starts CUDA, is timed separately);
  - how far chi1/chi2 end from their targets: with k = 10000 kJ/mol they should end within about a degree;
  - AF2chi's acceptance test: count_clashes (heavy atoms closer than 0.8 x the sum of their vdW radii) is 0, and the
    backbone (N, CA, C) RMSD to the unrelaxed member after superposition is under 1 + ln(sqrt(L/100));
  - the relax's own numbers: energies, passes, energy evaluations, residues still violating, and how many chi
    restraints it added;
  - where the relax's time goes (af2chi-relax 2 on): cleaning and hydrogens, force field, GPU set-up, minimizing,
    violation check, reading and writing, as medians over the members.

    bash ../build.sh                                   # builds ../libaf2chi_relax.so for this GPU
    python test_native_relax.py                        # ubiquitin (data/), 20 members
    python test_native_relax.py -n 100 --out relaxed/  # keep every member, e.g. for check_chi_restraints.py
    python test_native_relax.py --pdb fold_unrelaxed_rank_001_*.pdb --pops fold_rank_001_sc_pops_fitted.json
    python test_native_relax.py --pdb fold.pdb         # no populations: rotamer wells (-60, 180, 60) +- 10 degrees
    python test_native_relax.py --with-jax             # with JAX holding the GPU as colabfold_batch leaves it
                                                       # (run with AF2chi's python: needs jax with CUDA)

The library is ../libaf2chi_relax.so unless --lib or AF2CHI_RELAX_LIB says otherwise.
Exit status 1 when the library does not load, a relax fails, or a result is not finite or incomplete; numbers outside
what is expected are printed as CHECK lines without failing.
"""
import argparse
import csv
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RELAX_NATIVE = REPO / "src/colabfold-conda-files/colabfold/relax_native.py"
RES_CHIS = REPO / "src/af2chi-params/res_chis.csv"
DEFAULT_LIB = HERE.parent / "libaf2chi_relax.so"
DEFAULT_PDB = HERE / "data/ubq_unrelaxed_rank_001.pdb"
DEFAULT_POPS = HERE / "data/ubq_rank_001_sc_pops_fitted.json"

BIN_CENTRES = [5 + 10 * i for i in range(36)]  # degrees, AF2chi's config.dihedral_angles
WELLS = (-60.0, 180.0, 60.0)

# chi1/chi2 atoms, as chi_restraints.h and AF2chi's _get_chi_dihedral_atoms define them
CHI_ATOMS = {
    "VAL": [("N", "CA", "CB", "CG1")],
    "LEU": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "ILE": [("N", "CA", "CB", "CG1"), ("CA", "CB", "CG1", "CD1")],
    "THR": [("N", "CA", "CB", "OG1")],
    "SER": [("N", "CA", "CB", "OG")],
    "MET": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "SD")],
    "CYS": [("N", "CA", "CB", "SG")],
    "PRO": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD")],
    "PHE": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "TYR": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "TRP": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "HIS": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "ND1")],
    "LYS": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD")],
    "ARG": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD")],
    "ASP": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")],
    "GLU": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD")],
    "ASN": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")],
    "GLN": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD")],
}
NOT_MOVED_BY_CHI1 = {"N", "CA", "C", "O", "OXT", "CB"}
# the atoms chi2 turns (beyond its third atom); chi1 turns every side-chain atom past CB, as AF2's frames do
MOVED_BY_CHI2 = {
    "LEU": {"CD1", "CD2"}, "ILE": {"CD1"}, "MET": {"SD", "CE"}, "PRO": {"CD"},
    "PHE": {"CD1", "CD2", "CE1", "CE2", "CZ"}, "TYR": {"CD1", "CD2", "CE1", "CE2", "CZ", "OH"},
    "TRP": {"CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"}, "HIS": {"ND1", "CD2", "CE1", "NE2"},
    "LYS": {"CD", "CE", "NZ"}, "ARG": {"CD", "NE", "CZ", "NH1", "NH2"}, "ASP": {"OD1", "OD2"},
    "GLU": {"CD", "OE1", "OE2"}, "ASN": {"OD1", "ND2"}, "GLN": {"CD", "OE1", "NE2"},
}
# count_clashes (af2sidechains_multi.py)
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "F": 1.47, "P": 1.80, "CL": 1.75, "MG": 1.73}
ADJACENT_BACKBONE_PAIRS = {frozenset(p) for p in (("C", "N"), ("O", "N"), ("CA", "N"), ("C", "CA"), ("C", "CD"))}


class Structure:
    """The ATOM/HETATM lines of a PDB's first model, its coordinates, and its residues in order."""

    def __init__(self, text, heavy_only=False):
        self.lines = []
        for line in text.splitlines():
            if line.startswith("ENDMDL"):
                break
            if line.startswith(("ATOM", "HETATM")):
                if heavy_only and (line[76:78].strip() or line[12:16].strip().lstrip("0123456789")[:1]).upper() == "H":
                    continue  # the relax adds its own hydrogens
                self.lines.append(line)
        self.xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in self.lines])
        self.names = [l[12:16].strip() for l in self.lines]
        self.elements = [(l[76:78].strip() or l[12:16].strip().lstrip("0123456789")[:1]).upper() for l in self.lines]
        self.residues = []  # [(chain, resnum, resname, {atom name: index})]
        key = None
        for i, l in enumerate(self.lines):
            k = (l[21], l[22:27])
            if k != key:
                self.residues.append((l[21], int(l[22:26]), l[17:20], {}))
                key = k
            self.residues[-1][3].setdefault(self.names[i], i)
        self.residue_of = np.empty(len(self.lines), dtype=int)
        for r, (_, _, _, atoms) in enumerate(self.residues):
            for i in atoms.values():
                self.residue_of[i] = r

    def pdb(self, xyz):
        out = [l[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + l[54:] for l, (x, y, z) in zip(self.lines, xyz)]
        return "\n".join(out) + "\nEND\n"

    def heavy(self):
        return np.array([e != "H" for e in self.elements])


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def rotate(xyz, idx, origin, axis, angle_deg):
    """Rotates xyz[idx] about the axis through origin by angle_deg (right hand)."""
    k = axis / np.linalg.norm(axis)
    t = np.radians(angle_deg)
    p = xyz[idx] - origin
    xyz[idx] = origin + p * np.cos(t) + np.cross(k, p) * np.sin(t) + np.outer(p @ k, k) * (1 - np.cos(t))


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def chi_definitions(s, has_chi):
    """[(residue, c, the four atom indices, the indices chi c turns)] for every chi AF2chi restrains in s."""
    out = []
    for r, (chain, num, name, atoms) in enumerate(s.residues):
        for c, quad in enumerate(CHI_ATOMS.get(name, [])):
            if not has_chi.get(name, (False, False))[c]:
                continue
            if any(a not in atoms for a in quad):
                sys.exit(f"{name} {num} chain {chain}: no {[a for a in quad if a not in atoms]} for its chi{c + 1}")
            moved = MOVED_BY_CHI2[name] if c == 1 else {a for a in atoms if a not in NOT_MOVED_BY_CHI1}
            moved = [atoms[a] for a in atoms if a in moved and s.elements[atoms[a]] != "H"]
            out.append((r, c, [atoms[a] for a in quad], moved))
    return out


def sample_targets(s, chis, pops, rng):
    """(n_res, 2) chi1/chi2 targets in degrees, NaN for none: from the populations, as AF2chi samples, or rotamer wells."""
    targets = np.full((len(s.residues), 2), np.nan)
    for r, c, _, _ in chis:
        name = s.residues[r][2]
        if pops is not None:
            key = f"{name}{r + 1}"  # AF2chi's keys: residue name and position in the (joined) sequence, from 1
            p = np.asarray(pops[f"chi{c + 1}"][key], dtype=float)
            targets[r, c] = BIN_CENTRES[rng.choice(len(p), p=p / p.sum())]
        else:
            targets[r, c] = WELLS[rng.integers(3)] + rng.uniform(-10, 10)
    return targets


def build_member(s, chis, targets):
    """The prediction with each sampled chi set by turning its side chain, as AF2chi builds members from frames."""
    xyz = s.xyz.copy()
    for r, c, quad, moved in chis:  # chi1 before chi2 within each residue: chi2 does not move chi1's atoms
        now = dihedral(*xyz[quad])
        rotate(xyz, moved, xyz[quad[2]], xyz[quad[2]] - xyz[quad[1]], wrap(targets[r, c] - now))
        got = dihedral(*xyz[quad])
        assert abs(wrap(got - targets[r, c])) < 1e-3, f"building residue {r + 1} chi{c + 1}: {got} for {targets[r, c]}"
    return xyz


def count_clashes(s, xyz, factor=0.8):
    """af2sidechains_multi.count_clashes: heavy-atom pairs closer than factor x their vdW radii sum, between residues."""
    keep = np.array([e in VDW for e in s.elements])
    idx = np.nonzero(keep)[0]
    p, rad = xyz[idx], np.array([VDW[s.elements[i]] for i in idx])
    res = s.residue_of[idx]
    chain = np.array([s.residues[r][0] for r in res])
    num = np.array([s.residues[r][1] for r in res])
    n = 0
    for a in range(len(idx)):
        d = np.linalg.norm(p[a + 1:] - p[a], axis=1)
        close = np.nonzero((d < factor * (rad[a] + rad[a + 1:])) & (res[a + 1:] != res[a]))[0] + a + 1
        for b in close:
            na, nb = s.names[idx[a]], s.names[idx[b]]
            if chain[a] == chain[b] and abs(num[a] - num[b]) == 1 and frozenset((na, nb)) in ADJACENT_BACKBONE_PAIRS:
                continue
            if na == "SG" and nb == "SG" and np.linalg.norm(p[a] - p[b]) > 1.88:
                continue
            n += 1
    return n


def backbone_rmsd(ref, ref_xyz, out, out_xyz):
    """compute_rmsd_to_reference_biopython: N, CA, C RMSD after superposing on them."""
    pairs = [(ra[a], ob[a]) for (_, _, _, ra), (_, _, _, ob) in zip(ref.residues, out.residues)
             for a in ("N", "CA", "C") if a in ra and a in ob]
    P = ref_xyz[[i for i, _ in pairs]]
    Q = out_xyz[[j for _, j in pairs]]
    P0, Q0 = P - P.mean(0), Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(Q0.T @ P0)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return float(np.sqrt((((Q0 @ U @ D @ Vt) - P0) ** 2).sum() / len(pairs)))


def start_jax_like_colabfold():
    """JAX on the GPU as colabfold_batch leaves it for the ensemble: batch.py's unified memory and memory fraction
    (unless already set), and a computation run so that its memory pool is allocated. Returns an array to keep alive."""
    for k, v in {"TF_FORCE_UNIFIED_MEMORY": "1", "XLA_PYTHON_CLIENT_MEM_FRACTION": "4.0"}.items():
        os.environ.setdefault(k, v)
    import jax
    import jax.numpy as jnp
    x = jnp.ones((2048, 2048), dtype=jnp.float32)
    (x @ x).block_until_ready()
    dev = jax.devices()[0]
    desc = f"jax {jax.__version__} on {dev.platform} ({dev.device_kind})"
    stats = dev.memory_stats() if hasattr(dev, "memory_stats") else None
    if stats:
        desc += f", memory pool {stats.get('bytes_limit', 0) / 2**30:.1f} GiB, {stats.get('bytes_in_use', 0) / 2**20:.0f} MiB in use"
    names = ("TF_FORCE_UNIFIED_MEMORY", "XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_ALLOCATOR")
    print(desc + "; " + ", ".join(f"{k}={os.environ[k]}" for k in names if k in os.environ))
    if dev.platform != "gpu":
        print("CHECK: jax is not on the GPU here, so --with-jax tests nothing")
    return x


def load_relax_native(lib):
    if lib:
        os.environ["AF2CHI_RELAX_LIB"] = str(Path(lib).resolve())
    elif "AF2CHI_RELAX_LIB" not in os.environ:
        os.environ["AF2CHI_RELAX_LIB"] = str(DEFAULT_LIB)
    spec = importlib.util.spec_from_file_location("relax_native", RELAX_NATIVE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdb", type=Path, default=None, help=f"an unrelaxed prediction (default: {DEFAULT_PDB.name})")
    ap.add_argument("--pops", type=Path, default=None,
                    help="its *_sc_pops_fitted.json / *_sc_distributions_fitted.json (default: ubiquitin's with the "
                         "default PDB; none with --pdb, which samples rotamer wells)")
    ap.add_argument("-n", "--members", type=int, default=20)
    ap.add_argument("--stiffness", type=float, default=0.5, help="kcal/mol/A^2 (AF2chi's --relax-stiffness default)")
    ap.add_argument("--clash-threshold", type=float, default=0.8, help="AF2chi's default")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lib", type=Path, help=f"the library (default: $AF2CHI_RELAX_LIB, else {DEFAULT_LIB})")
    ap.add_argument("--out", type=Path, help="write each member, unrelaxed and relaxed, here")
    ap.add_argument("--with-jax", action="store_true",
                    help="start JAX on the GPU first, with colabfold_batch's memory settings (needs AF2chi's environment)")
    a = ap.parse_args()
    keep = start_jax_like_colabfold() if a.with_jax else None  # noqa: F841 (holds JAX's memory during the test)

    pdb_path = a.pdb or DEFAULT_PDB
    pops_path = a.pops if a.pops or a.pdb else DEFAULT_POPS
    rn = load_relax_native(a.lib)
    ok, why = rn.available()
    print(f"library: {why}")
    if not ok:
        sys.exit("FAIL: the native relax is not available")

    with open(RES_CHIS) as f:
        has_chi = {row["restype"]: (row["chi1"] == "True", row["chi2"] == "True") for row in csv.DictReader(f)}
    s = Structure(pdb_path.read_text(), heavy_only=True)
    chis = chi_definitions(s, has_chi)
    pops = json.loads(pops_path.read_text()) if pops_path else None
    L = len(s.residues)
    rmsd_threshold = 1 + np.log(np.sqrt(L / 100))
    print(f"input: {pdb_path.name}, {L} residues, {len(chis)} chi restraints per member, targets from "
          f"{pops_path.name if pops_path else 'rotamer wells'}; acceptance: 0 clashes, backbone RMSD < {rmsd_threshold:.2f} A")
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)

    failures, checks = [], []

    def relax(text, targets, seed):
        t0 = time.perf_counter()
        out_text, stats = rn.relax_pdb(text, None if targets is None else np.radians(wrap(targets)),
                                       stiffness=a.stiffness, seed=seed)
        return out_text, stats, time.perf_counter() - t0

    # 1. AlphaFold's plain relax of the prediction; the first call also creates the CUDA context
    try:
        _, stats, dt = relax(s.pdb(s.xyz), None, 0)
        print(f"plain relax (first call, CUDA start-up included): {dt:.2f} s, energy {stats['initial_energy']:.1f} -> "
              f"{stats['final_energy']:.1f} kcal/mol, passes {stats['passes']}, residues violating {stats['residues_with_violations']}")
    except rn.NativeRelaxError as e:
        sys.exit(f"FAIL: plain relax: {e}")

    # 2. AF2chi's ensemble members
    rng = np.random.default_rng(a.seed)
    heavy_in = s.heavy()
    rows = []
    stage_times = []
    print(f"\n{'member':>6} {'time s':>7} {'chi dev med':>11} {'max':>6} {'bb RMSD':>8} {'clashes':>9} "
          f"{'accept':>6} {'passes':>6} {'evals':>6} {'viol':>4} {'E start':>10} {'E end':>10}")
    print("(chi deviation in degrees, RMSD in A, clashes before -> after the relax, energies of the last pass in kcal/mol)")
    for m in range(a.members):
        targets = sample_targets(s, chis, pops, rng)
        xyz_in = build_member(s, chis, targets)
        text_in = s.pdb(xyz_in)
        try:
            text_out, stats, dt = relax(text_in, targets, m)
        except rn.NativeRelaxError as e:
            failures.append(f"member {m}: {e}")
            print(f"{m:>6} FAILED: {e}")
            continue
        timings = rn.last_timings() if hasattr(rn, "last_timings") else None
        if timings:
            stage_times.append((dt, timings))
        o = Structure(text_out)
        if a.out:
            (a.out / f"member_{m:03d}_unrelaxed.pdb").write_text(text_in)
            (a.out / f"member_{m:03d}_relaxed.pdb").write_text(text_out)

        problems = []
        if len(o.residues) != L:
            problems.append(f"{len(o.residues)} residues out of {L}")
        missing = [(s.residues[r][2], s.residues[r][1], n) for r, (_, _, _, atoms) in enumerate(s.residues)
                   if r < len(o.residues) for n, i in atoms.items() if heavy_in[i] and n not in o.residues[r][3]]
        if missing:
            problems.append(f"heavy atoms missing from the output: {missing[:5]}")
        if not np.isfinite(o.xyz).all() or not all(np.isfinite([stats["initial_energy"], stats["final_energy"]])):
            problems.append("non-finite coordinates or energies")
        if stats["chi_restraints"] != len(chis):
            problems.append(f"{stats['chi_restraints']} chi restraints added, {len(chis)} expected")
        if problems:
            failures.append(f"member {m}: " + "; ".join(problems))
            print(f"{m:>6} FAILED: " + "; ".join(problems))
            continue

        dev = np.array([abs(wrap(dihedral(*o.xyz[[o.residues[r][3][a] for a in CHI_ATOMS[s.residues[r][2]][c]]])
                                 - targets[r, c])) for r, c, _, _ in chis])
        rmsd = backbone_rmsd(s, xyz_in, o, o.xyz)
        c_in, c_out = count_clashes(s, xyz_in, a.clash_threshold), count_clashes(o, o.xyz, a.clash_threshold)
        accepted = c_out == 0 and rmsd < rmsd_threshold
        rows.append((dt, dev, rmsd, c_out, accepted, stats))
        print(f"{m:>6} {dt:>7.3f} {np.median(dev):>11.2f} {dev.max():>6.1f} {rmsd:>8.3f} {c_in:>4}->{c_out:<4} "
              f"{'yes' if accepted else 'no':>6} {stats['passes']:>6} {stats['evaluations']:>6} {stats['residues_with_violations']:>4} "
              f"{stats['initial_energy']:>10.1f} {stats['final_energy']:>10.1f}")
        if stats["final_energy"] > stats["initial_energy"]:
            checks.append(f"member {m}: energy went up ({stats['initial_energy']:.1f} -> {stats['final_energy']:.1f})")
        if dev.max() > 10:
            worst = chis[int(dev.argmax())]
            res = s.residues[worst[0]]
            checks.append(f"member {m}: {res[2]} {res[1]} chi{worst[1] + 1} ends {dev.max():.1f} deg from its target")

    print()
    if rows:
        times = np.array([r[0] for r in rows])
        devs = np.concatenate([r[1] for r in rows])
        print(f"relaxed {len(rows)}/{a.members} members: {np.median(times) * 1000:.0f} ms median, "
              f"{times.min() * 1000:.0f}-{times.max() * 1000:.0f} ms")
        print(f"chi deviation from target: median {np.median(devs):.2f} deg, 95th percentile "
              f"{np.percentile(devs, 95):.2f}, max {devs.max():.1f}")
        print(f"backbone RMSD to unrelaxed member: median {np.median([r[2] for r in rows]):.3f} A; "
              f"clash-free {sum(r[3] == 0 for r in rows)}/{len(rows)}; accepted {sum(r[4] for r in rows)}/{len(rows)}")
        evals = [r[5]["evaluations"] for r in rows]
        print(f"energy evaluations per relax: median {np.median(evals):.0f}, {min(evals)}-{max(evals)}; "
              f"passes: {sorted(set(r[5]['passes'] for r in rows))}")
        if stage_times:
            med = {k: np.median([t[k] for _, t in stage_times]) * 1000 for k in stage_times[0][1]}
            named = ("clean", "system", "gpu_setup", "minimize", "violations", "read", "write")
            other = np.median([t["total"] - sum(t[k] for k in named) for _, t in stage_times]) * 1000
            call = np.median([dt for dt, _ in stage_times]) * 1000
            print("relax stages, median ms per member: " + ", ".join(f"{k.replace('_', ' ')} {med[k]:.1f}" for k in named)
                  + f", other {other:.1f}; total {med['total']:.1f} in the library, {call:.1f} for the Python call")
        else:
            print("relax stages: not timed (the library predates af2chi-relax 2: rebuild it with build.sh)")
        if np.median(devs) > 2:
            checks.append(f"median chi deviation {np.median(devs):.2f} deg (expected under about 1 deg at k = 10000 kJ/mol)")
    for c in checks:
        print(f"CHECK: {c}")
    for f in failures:
        print(f"FAIL: {f}")
    if failures:
        sys.exit(1)
    print("OK" if not checks else "OK (with CHECK lines above)")


if __name__ == "__main__":
    main()
