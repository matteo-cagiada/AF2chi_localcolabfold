"""Holds the native chi restraints (chi_restraints.h) to AF2chi's OpenMM ones (amber_minimize.py).

For each complete structure (a relaxed PDB: heavy atoms, OXT and hydrogens) it draws random chi1/chi2 targets for every
residue that has them (res_chis.csv), then compares, atom by atom:
  - AF2chi's own _add_dihedral_restraints (taken from colabfold/amber_minimize.py as it is, not re-typed), on an OpenMM
    System that holds only that force, evaluated on the Reference platform in double precision;
  - the restraints chi_restraints.h appends, evaluated by test_chi_restraints (no GPU needed).

    python check_chi_restraints.py --test-binary ./test_chi_restraints a.pdb [b.pdb ...]

Needs openmm and numpy and pandas (no JAX, no alphafold). Exit status 0 when every structure agrees.
"""
import argparse
import ast
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import openmm
from openmm import app, unit, PeriodicTorsionForce

REPO = Path(__file__).resolve().parents[3]
AMBER_MINIMIZE = REPO / "src/colabfold-conda-files/colabfold/amber_minimize.py"
RES_CHIS = REPO / "src/af2chi-params/res_chis.csv"


def af2chi_restraint_functions():
    """_get_chi_dihedral_atoms and _add_dihedral_restraints, compiled from amber_minimize.py's own source."""
    tree = ast.parse(AMBER_MINIMIZE.read_text())
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("_get_chi_dihedral_atoms", "_add_dihedral_restraints")]
    assert len(wanted) == 2, "amber_minimize.py no longer defines both restraint functions"
    ns = {"np": np, "unit": unit, "PeriodicTorsionForce": PeriodicTorsionForce}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(AMBER_MINIMIZE), "exec"), ns)
    return ns["_add_dihedral_restraints"]


class Config:  # the two fields _add_dihedral_restraints reads
    res_has_chi = pd.read_csv(RES_CHIS, index_col=0)
    dict_chi2layer = {"chi1": 3, "chi2": 4}


def check(pdb_path, test_binary, rng, add_restraints):
    pdb = app.PDBFile(str(pdb_path))
    residues = list(pdb.topology.residues())
    has = {r.restype: (bool(r.chi1), bool(r.chi2)) for r in Config.res_has_chi.itertuples()}

    # random targets; AF2chi's sampled_angles layout: [residue, torsion (chi1 at 3, chi2 at 4), (sin, cos)]
    chi = rng.uniform(-np.pi, np.pi, size=(len(residues), 2))
    sampled = np.zeros((len(residues), 7, 2))
    sampled[:, 3:5, 0], sampled[:, 3:5, 1] = np.sin(chi), np.cos(chi)
    targets = np.full((len(residues), 2), np.nan)
    for k, r in enumerate(residues):
        for c in range(2):
            if has.get(r.name, (False, False))[c]:
                targets[k, c] = np.arctan2(sampled[k, 3 + c, 0], sampled[k, 3 + c, 1])

    # AF2chi's OpenMM restraints alone, in double precision
    system = openmm.System()
    for a in pdb.topology.atoms():
        system.addParticle(a.element.mass if a.element is not None else 1.0)
    add_restraints(system, pdb, sampled, Config)
    ctx = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(pdb.positions)
    st = ctx.getState(getEnergy=True, getForces=True)
    e_ref = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    f_ref = st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    n_ref = system.getForce(0).getNumTorsions()

    with tempfile.TemporaryDirectory() as tmp:
        tfile, ofile = Path(tmp, "targets.txt"), Path(tmp, "out.txt")
        tfile.write_text("".join(f"{a:.17g} {b:.17g}\n" for a, b in targets))
        subprocess.run([test_binary, str(pdb_path), str(tfile), str(ofile)], check=True, capture_output=True)
        lines = ofile.read_text().splitlines()
    n_atoms, n_native, e_native = lines[0].split()
    f_native = np.array([[float(v) for v in l.split()[1:]] for l in lines if l.startswith("F ")])

    df = np.abs(f_native - f_ref).max()
    de = abs(float(e_native) - e_ref)
    ok = int(n_atoms) == len(f_ref) and int(n_native) == n_ref and de < 1e-6 * max(1.0, abs(e_ref)) and df < 1e-6 * max(1.0, np.abs(f_ref).max())
    print(f"{'ok  ' if ok else 'FAIL'} {pdb_path.name}: {len(residues)} residues, restraints {n_native} native / {n_ref} AF2chi, "
          f"energy {float(e_native):.4f} / {e_ref:.4f} kJ/mol, max |dF| {df:.2e} kJ/mol/nm")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-binary", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("pdbs", nargs="+", type=Path)
    a = ap.parse_args()
    add_restraints = af2chi_restraint_functions()
    rng = np.random.default_rng(a.seed)
    results = [check(p, a.test_binary, rng, add_restraints) for p in a.pdbs]
    print(f"{sum(results)}/{len(results)} agree")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
