"""
relax_native.py
===============
AF2chi's side-chain relax natively on the GPU: a ctypes binding of ``libaf2chi_relax.so`` (``src/af2chi-relax`` in
the AF2chi repository), which is colabfold-cuda's ``omm/relax`` - AlphaFold 2's amber relax re-implemented in CUDA -
with AF2chi's chi1/chi2 torsion restraints.

It does what ``colabfold.relax_sc.AmberRelaxation`` (PDBFixer + OpenMM) does for AF2chi: the prediction cleaned and
protonated, amber99sb in vacuum with no cutoff, heavy atoms restrained at ``stiffness``, the sampled chi1/chi2 held by
a periodic torsion (n = 1, k = 10000 kJ/mol), L-BFGS to 2.39 kcal/mol/nm, and up to three passes that release the
residues still violating. It needs an NVIDIA GPU, and no OpenMM or PDBFixer.

The library is looked up in ``$AF2CHI_RELAX_LIB``, then next to this file.
"""

from __future__ import annotations

import ctypes
import os
import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

LIBRARY_NAME = "libaf2chi_relax.so"
KCAL = 4.184  # kJ per kcal
TIMING_KEYS = ("read", "clean", "system", "gpu_setup", "minimize", "violations", "write", "total")
LIBRARY_VERSION = 3  # the af2chi-relax version this file goes with (3: a non-finite energy fails instead of looping)

_lib = None
_load_error: Optional[str] = None


class NativeRelaxError(RuntimeError):
    """The native relax could not be loaded, or failed on a structure."""


def _pad_end(pdb: str) -> str:
    """omm's writer ends the PDB with a bare 'END'; Biopython's PDBParser knows only 'END   ' and warns on every file
    (af2sidechains_multi.count_clashes parses each member). Pad it to 80 columns, as AlphaFold's to_pdb writes it."""
    lines = pdb.splitlines()
    if lines and lines[-1].strip() == "END":
        lines[-1] = "END".ljust(80)
    return "\n".join(lines) + "\n"


def library_path() -> Path:
    env = os.environ.get("AF2CHI_RELAX_LIB")
    return Path(env) if env else Path(__file__).resolve().parent / LIBRARY_NAME


def _load():
    global _lib, _load_error
    if _lib is not None:
        return _lib
    if _load_error is not None:
        raise NativeRelaxError(_load_error)
    path = library_path()
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as e:
        _load_error = f"cannot load {path}: {e}"
        raise NativeRelaxError(_load_error) from None
    lib.af2chi_relax_version.restype = ctypes.c_char_p
    lib.af2chi_relax_last_error.restype = ctypes.c_char_p
    lib.af2chi_relax_device_count.restype = ctypes.c_int
    lib.af2chi_relax.restype = ctypes.c_int
    lib.af2chi_relax.argtypes = [
        ctypes.c_char_p,                    # pdb
        ctypes.c_int,                       # n_res
        ctypes.POINTER(ctypes.c_double),    # chi (n_res x 2) or NULL
        ctypes.c_double,                    # stiffness, kcal/mol/A^2
        ctypes.c_double,                    # tolerance, kJ/mol/nm
        ctypes.c_int,                       # max_outer
        ctypes.c_int,                       # max_iterations
        ctypes.c_double,                    # k_chi, kJ/mol
        ctypes.c_uint,                      # seed
        ctypes.POINTER(ctypes.c_double),    # stats (8)
        ctypes.POINTER(ctypes.c_void_p),    # out
    ]
    lib.af2chi_relax_free.restype = None
    lib.af2chi_relax_free.argtypes = [ctypes.c_void_p]
    if hasattr(lib, "af2chi_relax_timings"):  # (af2chi-relax 2 on)
        lib.af2chi_relax_timings.restype = ctypes.c_int
        lib.af2chi_relax_timings.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    _lib = lib
    return lib


def available() -> Tuple[bool, str]:
    """(True, description) if the library loads and sees a GPU, else (False, the reason)."""
    try:
        lib = _load()
    except NativeRelaxError as e:
        return False, str(e)
    n = lib.af2chi_relax_device_count()
    if n < 0:
        return False, lib.af2chi_relax_last_error().decode()
    if n == 0:
        return False, "no CUDA device visible"
    return True, f"{lib.af2chi_relax_version().decode()} at {library_path()}, {n} GPU(s)"


def library_version() -> int:
    """The loaded library's af2chi-relax version number (af2chi_relax_version), 0 when it cannot be read."""
    m = re.match(r"af2chi-relax (\d+)", _load().af2chi_relax_version().decode())
    return int(m.group(1)) if m else 0


def last_timings() -> Optional[dict]:
    """Seconds the last successful relax_pdb call on this thread spent per stage (TIMING_KEYS: reading, cleaning and
    hydrogens, force field and restraints, GPU set-up, minimizing, violation check, writing, total); None when the
    library predates the timers."""
    lib = _load()
    if not hasattr(lib, "af2chi_relax_timings"):
        return None
    out = (ctypes.c_double * len(TIMING_KEYS))()
    lib.af2chi_relax_timings(out, len(TIMING_KEYS))
    return dict(zip(TIMING_KEYS, list(out)))


def chi_targets(resnames, sampled_angles: np.ndarray, res_has_chi, dict_chi2layer) -> np.ndarray:
    """The chi1/chi2 targets AF2chi restrains, per residue: (n_res, 2) radians, NaN where there is none.

    Mirrors amber_minimize._add_dihedral_restraints: a residue gets a chiN restraint when ``res_has_chi`` says its type
    has chiN; the target is atan2(sin, cos) of ``sampled_angles[residue, dict_chi2layer['chiN']]``.

    resnames:        three-letter residue names in the structure's residue order
    sampled_angles:  (n_res, 7, 2) sin/cos per torsion, as create_pdb_ensemble.sample_sidechains returns them
    res_has_chi:     the res_chis.csv table (columns restype, chi1, chi2, ...)
    dict_chi2layer:  {"chi1": 3, "chi2": 4}
    """
    sampled_angles = np.asarray(sampled_angles, dtype=np.float64)
    if len(resnames) != sampled_angles.shape[0]:
        raise ValueError(f"{len(resnames)} residues but sampled angles for {sampled_angles.shape[0]}")
    has = {row.restype: (bool(row.chi1), bool(row.chi2)) for row in res_has_chi.itertuples()}
    out = np.full((len(resnames), 2), np.nan)
    for c, chi in enumerate(("chi1", "chi2")):
        layer = dict_chi2layer[chi]
        rows = np.array([has.get(r, (False, False))[c] for r in resnames], dtype=bool)
        out[rows, c] = np.arctan2(sampled_angles[rows, layer, 0], sampled_angles[rows, layer, 1])
    return out


def relax_pdb(
    pdb: str,
    targets: Optional[np.ndarray] = None,
    *,
    stiffness: float,
    tolerance: float = 2.39,
    max_outer_iterations: int = 3,
    max_iterations: int = 0,
    k_chi: float = 10000.0,
    seed: int = 0,
) -> Tuple[str, dict]:
    """Relax one predicted structure on the GPU; returns (relaxed PDB text with hydrogens, stats).

    pdb:        the prediction as PDB text (heavy atoms)
    targets:    (n_res, 2) chi1/chi2 targets in radians in the PDB's residue order, NaN for none (chi_targets);
                None for AlphaFold's plain relax
    stiffness:  heavy-atom restraint, kcal/mol/A^2
    tolerance:  the minimizer's, kcal/mol/nm (AF2chi's amber_minimize uses 2.39 kcal/mol/nm)
    k_chi:      the chi restraints' force constant, kJ/mol
    """
    lib = _load()
    if targets is None:
        n_res, chi = 0, None
    else:
        t = np.ascontiguousarray(targets, dtype=np.float64)
        if t.ndim != 2 or t.shape[1] != 2:
            raise ValueError(f"targets must be (n_res, 2), got {t.shape}")
        n_res, chi = t.shape[0], t.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    stats = (ctypes.c_double * 8)()
    out = ctypes.c_void_p()
    rc = lib.af2chi_relax(pdb.encode(), n_res, chi, float(stiffness), float(tolerance) * KCAL,
                          int(max_outer_iterations), int(max_iterations), float(k_chi), int(seed) & 0xFFFFFFFF,
                          stats, ctypes.byref(out))
    if rc != 0:
        raise NativeRelaxError(lib.af2chi_relax_last_error().decode())
    try:
        text = _pad_end(ctypes.string_at(out.value).decode())
    finally:
        lib.af2chi_relax_free(out)
    keys = ("initial_energy", "final_energy", "rmsd", "passes", "evaluations",
            "residues_with_violations", "residues_excluded", "chi_restraints")
    info = dict(zip(keys, list(stats)))
    for k in keys[3:]:
        info[k] = int(info[k])
    return text, info
