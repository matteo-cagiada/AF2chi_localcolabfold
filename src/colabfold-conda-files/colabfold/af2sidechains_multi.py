"""
af2sidechains_multi.py
======================
Utilities for computing sidechain chi-angle populations from AlphaFold2
predictions and generating relaxed structural ensembles.

Main components
---------------
* ``get_config``            – Build a :class:`ml_collections.ConfigDict` with all
                              runtime parameters.
* ``af2sidechain_pops``     – Compute per-residue chi-angle populations from AF2
                              angle predictions via MaxEnt reweighting.
* ``create_pdb_ensemble``   – Sample sidechain conformers from fitted populations
                              and produce an Amber-relaxed PDB ensemble.
* ``TemplateStore``         – Load mmCIF template files and expose them as
                              AlphaFold-compatible feature arrays.

Supporting functions
--------------------
* ``relax_sidechains``      – Wrapper around Amber relaxation.
* ``compute_rmsd_to_reference_biopython`` – Backbone RMSD via Biopython.
* ``count_clashes``         – Steric-clash counter using a KD-tree.
* ``report_clashes``         – Steric-clash checker. Not in use in main code at the moment
* Various small helpers: ``get_config``, ``class_to_np``, ``seq2seq``, etc.
"""

import os
import time ##sc
import warnings
import logging ##sc
from dataclasses import dataclass, field, replace as dataclass_replace ##sc
from pathlib import Path
from typing import Any, Dict, Mapping, Optional
import json

import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import pandas as pd
from ml_collections import ConfigDict
from scipy.optimize import minimize
from scipy.spatial import cKDTree ##sc
from scipy.stats import circmean, circstd

from Bio import PDB
from Bio.Data import IUPACData
from Bio.PDB import MMCIFParser, PDBParser, Superimposer
from Bio.PDB.Atom import Atom

from alphafold.common import residue_constants
from alphafold.common.protein import Protein, from_pdb_string, to_pdb
from alphafold.model import geometry, quat_affine, r3
from alphafold.model.all_atom import (
    atom14_to_atom37,
    atom37_to_frames,
    frames_and_literature_positions_to_atom14_pos,
    torsion_angles_to_frames,
)
from alphafold.model.all_atom_multimer import (
    atom14_to_atom37 as atom14_to_atom37_multimer,
    frames_and_literature_positions_to_atom14_pos as frames_and_literature_positions_to_atom14_pos_multimer,
    torsion_angles_to_frames as torsion_angles_to_frames_multimer,
)
from alphafold.model.geometry.rigid_matrix_vector import Rigid3Array

import colabfold.relax_sc as relax
import colabfold.relax_native as relax_native ##sc native GPU relax (colabfold-cuda omm/relax)
from colabfold.download import default_data_dir

logger = logging.getLogger(__name__) ##sc

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

FeatureDict = Mapping[str, np.ndarray]
ModelOutput = Mapping[str, Any]  # Nested dict returned by the AF2 model.


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def get_config(
    path_rot_lib: str = None,
    path_rot_sigmas: str = None,
    path_chi_checks: str = None,
    struct_weight: float = 0.85,
    n_struct_ensemble: int = 100,
    use_gpu_relax: bool = True,
    relax_backend: str = "auto",
) -> ConfigDict:
    """Build and return a :class:`ml_collections.ConfigDict` with all runtime parameters.

    Parameters
    ----------
    path_rot_lib:
        Path to a custom rotamer library (.json or .csv).  When *None* the
        bundled Top8000 library is used.
    path_rot_sigmas:
        Path to a JSON file containing per-residue chi-angle standard
        deviations.  Falls back to the bundled file when *None*.
    path_chi_checks:
        Path to a CSV that lists which chi angles exist for each residue
        type.  Falls back to the bundled file when *None*.
    struct_weight:
        Weight given to the AF2 structural prior when combining it with the
        rotamer library prior (0 – 1).
    n_struct_ensemble:
        Number of structures to generate in the ensemble.
    use_gpu_relax:
        Run the OpenMM relax on the CUDA platform (openmm backend only).
    relax_backend:
        ``"native"`` (libaf2chi_relax.so, colabfold-cuda's omm/relax on the GPU),
        ``"openmm"`` (PDBFixer + OpenMM, the original AF2chi relax) or
        ``"auto"`` (native when the library loads and sees a GPU, else openmm).
        With ``"auto"`` the environment variable ``AF2CHI_RELAX_BACKEND`` can
        choose instead.

    Returns
    -------
    ConfigDict
        Fully populated configuration object.
    """
    
    config = ConfigDict()

    config.dihedral_angles = [10 * i for i in range(36)]
    config.layers = [1, 2, 3, 4, 5, 6]

    config.struct_weight = struct_weight
    config.thetas = np.geomspace(1, 10000, num=20)
    config.dihedral_angles = [5 + (10 * i) for i in range(36)]
    config.n_struct_ensemble = int(n_struct_ensemble)
    config.pool_cpus = max(os.cpu_count(), int(os.cpu_count() / 4))

    #set default af2chi param dir
    default_af2chi_param_dir = os.path.join(default_data_dir, "af2chi-params")

    ## setup gpu/cpu relaxation
    config.use_gpu_relax = use_gpu_relax
    config.relax_backend = relax_backend

    #if path_rot_lib != None:
    #    config.rot_lib = pd.read_csv(path_rot_lib, index_col=0)
    if path_rot_lib is not None:
        if path_rot_lib.endswith(".json"):
            with open(path_rot_lib) as f:
                config.rot_lib = json.load(f)
        else:
            config.rot_lib = pd.read_csv(path_rot_lib, index_col=0)
        
        config.top8000 = pd.read_csv(
                os.path.join(default_af2chi_param_dir,"Top8000_rebinned_all_chi_distributions.csv"),
                index_col=0)
        config.custom_rotamer_lib = True
    else:
        config.rot_lib = pd.read_csv(
                os.path.join(default_af2chi_param_dir,"Top8000_rebinned_all_chi_distributions.csv"),
            index_col=0,
        )
        config.custom_rotamer_lib = False

    if path_rot_sigmas != None:
        with open(path_rot_sigmas) as f:
            config.sigmas_restype = json.load(f)
    else:
        with open(
            os.path.join(default_af2chi_param_dir,"Top8000_all_chi_sigmas.json")
        ) as f:
            config.sigmas_restype = json.load(f)

    if path_chi_checks != None:
        config.res_has_chi = pd.read_csv(path_chi_checks, index_col=0)
    else:
        config.res_has_chi = pd.read_csv(
            os.path.join(default_af2chi_param_dir,"res_chis.csv"),
            index_col=0,
        )

    config.dict_chi2layer = {
        "chi1": 3,
        "chi2": 4,
    }

    return config

# ---------------------------------------------------------------------------
# Small utility helpers
# ---------------------------------------------------------------------------

def class_to_np(c):
    """Return a copy of *c* with all JAX arrays converted to NumPy arrays.

    Parameters
    ----------
    c:
        An object whose ``__dict__`` may contain :class:`jax.numpy.ndarray`
        values (possibly nested inside plain dicts).

    Returns
    -------
    object
        A new lightweight object with the same attributes, but every
        ``jnp.ndarray`` replaced by a ``np.ndarray``.
    """
    class _Dict2Obj:
        def __init__(self, d):
            for k, v in _jnp_to_np(d).items():
                setattr(self, k, v)

    return _Dict2Obj(c.__dict__)


def _jnp_to_np(output: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively convert JAX arrays to NumPy arrays inside a dict.

    Parameters
    ----------
    output:
        A (possibly nested) dictionary that may contain
        :class:`jax.numpy.ndarray` leaves.

    Returns
    -------
    dict
        The same dictionary with all ``jnp.ndarray`` values replaced by
        ``np.ndarray``.
    """
    for k, v in output.items():
        if isinstance(v, dict):
            output[k] = _jnp_to_np(v)
        elif isinstance(v, jnp.ndarray):
            output[k] = np.array(v)
    return output


def slice_batch(batch: dict, i: int) -> dict:
    """Return the *i*-th element of every array in *batch*.

    Parameters
    ----------
    batch:
        Dictionary mapping string keys to arrays whose first axis indexes
        batch elements.
    i:
        Batch index to select.

    Returns
    -------
    dict
        Dictionary with the same keys, each value being ``batch[k][i]``.
    """
    return {k: v[i] for k, v in batch.items()}


def seq2seq(sequence: str) -> list:
    """Convert a one-letter amino-acid sequence to a list of three-letter residue IDs.

    Parameters
    ----------
    sequence:
        One-letter amino-acid sequence string (e.g. ``"ACDEF"``).

    Returns
    -------
    list of str
        Three-letter residue identifiers with 1-based position appended,
        e.g. ``["ALA1", "CYS2", "ASP3", ...]``.
    """
    return [
        f"{IUPACData.protein_letters_1to3[aa].upper()}{i + 1}"
        for i, aa in enumerate(sequence)
    ]


# ---------------------------------------------------------------------------
# OpenMM patch
# ---------------------------------------------------------------------------

def patch_openmm():
    """Apply the AlphaFold disulphide-bond patch to OpenMM 7.7.1.

    This replicates the fix from the official AlphaFold Docker patch
    (licensed CC-0) targeting OpenMM PR #3203.  It replaces
    ``app.Topology.createDisulfideBonds`` with a corrected implementation
    that prevents a single atom from participating in multiple disulphide
    bonds.
    """
    from openmm import app
    from openmm.unit import nanometers, sqrt

    def createDisulfideBonds(self, positions):
        def isCyx(res):
            names = [atom.name for atom in res._atoms]
            return "SG" in names and "HG" not in names

        def isDisulfideBonded(atom):
            for b in self._bonds:
                if atom in b and b[0].name == "SG" and b[1].name == "SG":
                    return True
            return False

        cyx = [res for res in self.residues() if res.name == "CYS" and isCyx(res)]
        atomNames = [[atom.name for atom in res._atoms] for res in cyx]

        for i in range(len(cyx)):
            sg1 = cyx[i]._atoms[atomNames[i].index("SG")]
            pos1 = positions[sg1.index]
            candidate_distance, candidate_atom = 0.3 * nanometers, None

            for j in range(i):
                sg2 = cyx[j]._atoms[atomNames[j].index("SG")]
                pos2 = positions[sg2.index]
                delta = [x - y for (x, y) in zip(pos1, pos2)]
                distance = sqrt(
                    delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]
                )
                if distance < candidate_distance and not isDisulfideBonded(sg2):
                    candidate_distance = distance
                    candidate_atom = sg2

            if candidate_atom:
                self.addBond(sg1, candidate_atom)

    app.Topology.createDisulfideBonds = createDisulfideBonds


# ---------------------------------------------------------------------------
# Amber relaxation wrapper
# ---------------------------------------------------------------------------

RELAX_BACKENDS = ("auto", "native", "openmm")
_resolved_relax_backends: Dict[str, str] = {}


def resolve_relax_backend(requested: str = "auto") -> str:
    """The relax backend to use: ``"native"`` or ``"openmm"``.

    ``requested`` is the config's (``--relax-backend``). ``"auto"`` lets the
    environment variable ``AF2CHI_RELAX_BACKEND`` choose, and otherwise takes
    the native relax when libaf2chi_relax.so loads and sees a GPU, else
    OpenMM. ``"native"`` raises if the native relax is unavailable. The
    choice is logged once and kept for the process.
    """
    requested = (requested or "auto").lower()
    if requested == "auto":
        requested = os.environ.get("AF2CHI_RELAX_BACKEND", "auto").lower()
    if requested not in RELAX_BACKENDS:
        raise ValueError(f"relax backend must be one of {RELAX_BACKENDS}, got {requested!r}")
    if requested in _resolved_relax_backends:
        return _resolved_relax_backends[requested]
    if requested == "openmm":
        chosen = "openmm"
        logger.info("Relax backend: openmm (PDBFixer + OpenMM)")
    else:
        ok, why = relax_native.available()
        if ok:
            chosen = "native"
            logger.info(f"Relax backend: native GPU relax ({why})")
            if relax_native.library_version() < relax_native.LIBRARY_VERSION:
                logger.warning(f"{relax_native.library_path()} is older than this AF2chi expects (af2chi-relax "
                               f"{relax_native.LIBRARY_VERSION}) and can hang if an energy becomes NaN: "
                               "run patcher_colabfold_linux.sh again to rebuild it")
        elif requested == "native":
            raise RuntimeError(f"relax backend 'native' requested but unavailable: {why}")
        else:
            chosen = "openmm"
            logger.info(f"Relax backend: openmm (PDBFixer + OpenMM); native relax unavailable: {why}")
    _resolved_relax_backends[requested] = chosen
    return chosen


def relax_sidechains(
    pdb_filename=None,
    sampled_angles=None,
    config=None,
    pdb_lines=None,
    pdb_obj=None,
    use_gpu: bool = True,
    max_iterations: int = 0,
    stiffness: float = 1.0,
    seed: int = 0,
):
    """Run Amber sidechain relaxation on a protein structure.

    Exactly one of *pdb_filename*, *pdb_lines*, or *pdb_obj* must be
    supplied; they are tried in that order of priority.

    Parameters
    ----------
    pdb_filename:
        Path to a PDB file on disk.
    sampled_angles:
        Sampled torsion angles forwarded to the custom Amber relaxer.
    config:
        Runtime configuration (forwarded to the relaxer). Its
        ``relax_backend`` picks the backend (see :func:`resolve_relax_backend`).
    pdb_lines:
        PDB file content as a string.
    pdb_obj:
        Pre-parsed :class:`alphafold.common.protein.Protein` object.
    use_gpu:
        Whether to run OpenMM on the GPU (openmm backend only).
    max_iterations:
        Maximum number of Amber minimisation steps (0 = until convergence).
    stiffness:
        Force-constant (kcal/mol/Å²) applied to positional restraints.
    seed:
        Seeds the hydrogens' placement (native backend only; OpenMM's is unseeded).

    Returns
    -------
    str
        Relaxed structure as a PDB-format string.
    """
    if pdb_obj is None:
        if pdb_lines is None:
            pdb_lines = Path(pdb_filename).read_text()
        pdb_obj = from_pdb_string(pdb_lines)

    backend = resolve_relax_backend(getattr(config, "relax_backend", "auto") if config is not None else "auto")

    if backend == "native":
        targets = None
        if sampled_angles is not None:
            resnames = [
                residue_constants.restype_1to3.get(residue_constants.restypes[a], "UNK") if a < len(residue_constants.restypes) else "UNK"
                for a in np.asarray(pdb_obj.aatype)
            ]
            targets = relax_native.chi_targets(resnames, sampled_angles, config.res_has_chi, config.dict_chi2layer)
        # the same text the OpenMM path relaxes (amber_minimize.clean_protein writes the Protein with to_pdb)
        relaxed_pdb_lines, _ = relax_native.relax_pdb(
            to_pdb(pdb_obj),
            targets,
            stiffness=stiffness,
            tolerance=2.39,
            max_outer_iterations=3,
            max_iterations=max_iterations,
            seed=seed,
        )
        # the check AmberRelaxation.process makes on its output
        relax.utils.assert_equal_nonterminal_atom_types(
            from_pdb_string(relaxed_pdb_lines).atom_mask, pdb_obj.atom_mask
        )
        return relaxed_pdb_lines

    patch_openmm()

    amber_relaxer = relax.AmberRelaxation(
        max_iterations=max_iterations,
        tolerance=2.39,
        stiffness=stiffness,
        exclude_residues=[],
        max_outer_iterations=3,
        use_gpu=use_gpu,
        sampled_angles=sampled_angles,
        config=config,
    )

    relaxed_pdb_lines, _, _ = amber_relaxer.process(prot=pdb_obj)
    return relaxed_pdb_lines


# ---------------------------------------------------------------------------
# MaxEnt reweighting of the chi distributions
# ---------------------------------------------------------------------------
#
# For each residue and each theta in config.thetas the populations w over the 36 bins (angles a_i) minimise
#
#     L(w) = [0.5 chi2(w) - theta S(w || w0)] / theta,     S(w || w0) = -sum_i w_i log(w_i / w0_i),
#     chi2(w) = (d(circular mean of w, target) / err)^2,
#
# with sum w = 1; the theta kept is the largest with chi2 <= 1, else the one with the least chi2. The original code
# (maxent_fit_reference) minimises over all 36 weights with SLSQP from w0, on finite differences. Here the same
# minimum is found in two dimensions: L depends on w only through S and the circular mean, and setting dL/dw_i to
# zero under sum w = 1 gives
#
#     log(w_i / w0_i) = const - (d / (theta err^2 R)) sin(a_i - m)       (m, R: the mean direction and length of w)
#
# so the minimiser is w(lam) = w0 exp(lam_1 sin a + lam_2 cos a) / Z for some lam in R^2. L(lam) is minimised by
# Newton's method from lam = 0 (w = w0, where SLSQP starts too), for every residue and theta at once.


def _wrap_angle(x):
    """x wrapped to [-pi, pi)."""
    return (x + np.pi) % (2 * np.pi) - np.pi


def _maxent_terms(lam, log_w0, F, target, k, hessian=True):
    """L(lam) and, if hessian, its gradient and Hessian; all batched over the leading axis.

    lam (B, 2); log_w0 (B, n); F (n, 2): sin a, cos a of the bins; target (B,) radians; k (B,) = 1 / (theta err^2).
    """
    z = log_w0 + lam @ F.T
    zmax = z.max(axis=1, keepdims=True)
    e = np.exp(z - zmax)
    Z = e.sum(axis=1, keepdims=True)
    w = e / Z
    lse = (zmax + np.log(Z))[:, 0]
    E = w @ F                                        # (B, 2): sum w sin a, sum w cos a
    u, v = E[:, 0], E[:, 1]
    m = np.arctan2(u, v)
    d = _wrap_angle(m - target)
    kl = np.einsum("bi,bi->b", w, z - lse[:, None] - log_w0)   # sum w log(w / w0), as log w = z - lse(z)
    L = kl + 0.5 * k * d * d
    if not hessian:
        return L, w
    R2 = u * u + v * v
    dev = F[None, :, :] - E[:, None, :]              # (B, n, 2)
    wd = w[:, :, None] * dev
    C = np.einsum("bnj,bnl->bjl", wd, dev)            # covariance of f under w
    K3 = np.einsum("bnj,bnl,bnq->bjlq", wd, dev, dev) # its third cumulant
    h = np.stack([v, -u], axis=1) / R2[:, None]       # d m / d E
    gm = np.einsum("bjl,bl->bj", C, h)                # d m / d lam
    grad = np.einsum("bjl,bl->bj", C, lam) + (k * d)[:, None] * gm
    R4 = R2 * R2
    HE = np.empty((len(u), 2, 2))                     # d2 m / dE2
    HE[:, 0, 0] = -2 * u * v / R4
    HE[:, 1, 1] = 2 * u * v / R4
    HE[:, 0, 1] = HE[:, 1, 0] = (u * u - v * v) / R4
    Hm = np.einsum("bjlq,bq->bjl", K3, h) + np.einsum("bjp,bpq,bql->bjl", C, HE, C)
    H = (C + np.einsum("bjlq,bq->bjl", K3, lam)
         + k[:, None, None] * (np.einsum("bj,bl->bjl", gm, gm) + d[:, None, None] * Hm))
    return L, w, grad, H


def maxent_fit_batch(w0, dihedral_angles, target_deg, err_deg, thetas, max_iter: int = 200) -> np.ndarray:
    """The MaxEnt-reweighted populations of many residues' chi (see above).

    w0:               (R, n) prior populations over the bins (zeros are taken as 1e-32, as the original does)
    dihedral_angles:  (n,) bin centres, degrees
    target_deg:       (R,) the AF2 internal layers' circular mean, degrees
    err_deg:          (R,) its uncertainty (twice their circular std), degrees
    thetas:           the regularisation values scanned

    Residues whose err is not positive or whose fit does not converge are fitted by maxent_fit_reference.
    Returns (R, n).
    """
    w0 = np.array(w0, dtype=np.float64, ndmin=2)
    w0[w0 == 0.0] = 1e-32
    R, n = w0.shape
    a = np.deg2rad(np.asarray(dihedral_angles, dtype=np.float64))
    F = np.stack([np.sin(a), np.cos(a)], axis=1)
    target_deg = np.broadcast_to(np.asarray(target_deg, dtype=np.float64), (R,))
    err_deg = np.broadcast_to(np.asarray(err_deg, dtype=np.float64), (R,))
    target, err = np.deg2rad(target_deg), np.deg2rad(err_deg)
    thetas = np.asarray(thetas, dtype=np.float64)
    T = len(thetas)

    out = np.empty((R, n))
    ok_res = np.isfinite(target) & np.isfinite(err) & (err > 0)
    E0 = w0 @ F
    ok_res &= (E0 ** 2).sum(1) > 1e-20               # w0 has a mean direction
    idx = np.flatnonzero(ok_res)

    if len(idx):
        # one problem per (residue, theta)
        log_w0 = np.repeat(np.log(w0[idx]), T, axis=0)
        tgt = np.repeat(target[idx], T)
        k = 1.0 / (np.tile(thetas, len(idx)) * np.repeat(err[idx], T) ** 2)
        B = len(tgt)
        lam = np.zeros((B, 2))
        active = np.ones(B, bool)
        converged = np.zeros(B, bool)
        for _ in range(max_iter):
            ia = np.flatnonzero(active)
            if not len(ia):
                break
            L, w, g, H = _maxent_terms(lam[ia], log_w0[ia], F, tgt[ia], k[ia])
            # Newton step on H made positive definite (2x2: shift by the smallest eigenvalue when needed)
            tr = H[:, 0, 0] + H[:, 1, 1]
            det = H[:, 0, 0] * H[:, 1, 1] - H[:, 0, 1] ** 2
            disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0.0))
            lmin = tr / 2 - disc
            scale = np.maximum(np.abs(tr), 1e-300)
            shift = np.where(lmin > 1e-10 * scale, 0.0, -lmin + 1e-6 * scale)
            H = H + shift[:, None, None] * np.eye(2)
            det = H[:, 0, 0] * H[:, 1, 1] - H[:, 0, 1] ** 2
            step = -np.stack([H[:, 1, 1] * g[:, 0] - H[:, 0, 1] * g[:, 1],
                              H[:, 0, 0] * g[:, 1] - H[:, 0, 1] * g[:, 0]], axis=1) / det[:, None]
            slope = (g * step).sum(1)
            # Newton decrement: done when the predicted decrease is at the level of rounding in L
            done = -slope <= 1e-14 * np.maximum(1.0, np.abs(L))
            converged[ia[done]] = True
            active[ia[done]] = False
            keep = ~done
            ia, L, step, slope = ia[keep], L[keep], step[keep], slope[keep]
            # backtracking (Armijo)
            t = np.ones(len(ia))
            pending = np.ones(len(ia), bool)
            for _ in range(60):
                ip = np.flatnonzero(pending)
                if not len(ip):
                    break
                trial = lam[ia[ip]] + t[ip, None] * step[ip]
                Lt, _ = _maxent_terms(trial, log_w0[ia[ip]], F, tgt[ia[ip]], k[ia[ip]], hessian=False)
                good = Lt <= L[ip] + 1e-4 * t[ip] * slope[ip]
                lam[ia[ip[good]]] = trial[good]
                pending[ip[good]] = False
                t[ip[~good]] *= 0.5
            # no decrease along the Newton direction: at the minimum to rounding
            stalled = ia[pending]
            converged[stalled] = True
            active[stalled] = False

        _, w = _maxent_terms(lam, log_w0, F, tgt, k, hessian=False)
        w = np.maximum(w, 1e-32)                      # the original's lower bound
        w /= w.sum(1, keepdims=True)
        m = np.arctan2(w @ F[:, 0], w @ F[:, 1])
        chi2 = (_wrap_angle(m - tgt) ** 2 * k * np.tile(thetas, len(idx))).reshape(len(idx), T)
        w = w.reshape(len(idx), T, n)
        conv = converged.reshape(len(idx), T).all(1)
        for j, r in enumerate(idx):
            if not conv[j]:
                ok_res[r] = False
                continue
            sel = np.flatnonzero(chi2[j] <= 1.0)
            out[r] = w[j, sel[-1] if len(sel) else int(np.argmin(chi2[j]))]

    for r in np.flatnonzero(~ok_res):
        out[r] = maxent_fit_reference(w0[r].copy(), dihedral_angles, target_deg[r], err_deg[r], thetas)
    return out


def maxent_fit(w0, dihedral_angles, target_deg, err_deg, thetas) -> np.ndarray:
    """maxent_fit_batch for one residue."""
    return maxent_fit_batch(np.asarray(w0)[None], dihedral_angles, [target_deg], [err_deg], thetas)[0]


def maxent_fit_reference(w0, dihedral_angles, target_deg, err_deg, thetas) -> np.ndarray:
    """The original AF2chi MaxEnt fit (SLSQP on finite differences), unchanged."""
    warnings.filterwarnings("ignore")

    def maxent_loss(w1, w0, dihedral_angles, dihedral_avg_AF, dihedral_avg_AF_err, theta):
        dihedral_avg_calc = np.rad2deg(circweightedmean(np.deg2rad(dihedral_angles), weights=w1))
        chisquare = eval_chisquare(dihedral_avg_calc, dihedral_avg_AF, dihedral_avg_AF_err)
        L = 0.5 * chisquare - theta * (-np.sum(w1 * np.log(w1 / w0)))
        return L / theta

    def eval_chisquare(angle1, angle2, angle_err):
        return np.square(diff_angles(np.deg2rad(angle1), np.deg2rad(angle2)) / np.deg2rad(angle_err))

    def diff_angles(angle1, angle2):
        return np.angle(np.exp(1j * (angle1 - angle2)))

    def circweightedmean(angles, weights=None):
        if weights is None:
            weights = np.ones(len(angles))
        weights_norm = weights / np.sum(weights)
        if np.all(weights_norm == weights_norm[0]):
            sin_avg, cos_avg = 0.0, 0.0
        else:
            sin_avg = np.sum(weights_norm * np.sin(angles))
            cos_avg = np.sum(weights_norm * np.cos(angles))
        return np.arctan2(sin_avg, cos_avg)

    bnds = ((1e-32, 1),) * len(w0)
    constraints = ({"type": "eq", "fun": lambda x: np.sum(x) - 1},)

    fitted_pops_vs_theta = []
    chisquare_vs_theta = np.zeros(len(thetas))
    for j, theta in enumerate(thetas):
        args = (w0, dihedral_angles, target_deg, err_deg, theta)
        min_result = minimize(maxent_loss, w0, args=args, bounds=bnds, constraints=constraints,
                              method="SLSQP", options={"ftol": 1e-12})
        weights_fit = min_result["x"]
        weights_fit /= np.sum(weights_fit)
        chisquare_vs_theta[j] = eval_chisquare(
            np.rad2deg(circweightedmean(np.deg2rad(dihedral_angles), weights=weights_fit)),
            target_deg,
            err_deg,
        )
        fitted_pops_vs_theta.append(weights_fit)

    if np.any(chisquare_vs_theta <= 1.0):
        idx = np.argwhere(chisquare_vs_theta <= 1.0).flatten()[-1]
    else:
        idx = np.argmin(chisquare_vs_theta)
    return np.array(fitted_pops_vs_theta[idx])


# ---------------------------------------------------------------------------
# Chi-angle population calculator
# ---------------------------------------------------------------------------

class af2sidechain_pops:
    """Compute per-residue chi-angle populations from AlphaFold2 predictions.

    The class uses a MaxEnt reweighting scheme to fit discrete rotamer
    populations so that the ensemble-average chi angle is consistent with
    the mean predicted by each of AF2's internal recycling layers.

    Parameters
    ----------
    config:
        Configuration object returned by :func:`get_config`.
    is_complex:
        Set to *True* when the target is a multimeric complex; selects the
        multimer code path for angle extraction.
    """

    def __init__(self, config, is_complex: bool = False):
        self.config = config
        self.is_complex = is_complex

    def __call__(self, sequence: list, angles: np.ndarray, chi_sel: str):
        """Compute chi populations for all residues that have *chi_sel*.

        Parameters
        ----------
        sequence:
            List of one-letter amino-acid codes for each chain.
        angles:
            Predicted torsion angles from AF2, shape ``(layers, N, 7, 2)``.
        chi_sel:
            Which chi angle to process (``"chi1"``, ``"chi2"``, …).

        Returns
        -------
        tuple[dict, dict]
            ``(fitted_pops, prior_pops)`` — both are dicts mapping
            three-letter residue IDs (e.g. ``"ALA5"``) to lists of bin
            probabilities.
        """

        chi_internal_layers_mean, chi_internal_layers_std, chi_final_layer = (
            self.af2chi(angles, self.config.dict_chi2layer[chi_sel])
        )

        fitted_pops, prior_pops = self.eval_chi_populations(
            seq2seq("".join(sequence)),
            chi_sel,
            chi_internal_layers_mean,
            chi_internal_layers_std,
            chi_final_layer,
        )

        return fitted_pops, prior_pops

    # ------------------------------------------------------------------
    # Internal angle-extraction methods
    # ------------------------------------------------------------------

    def af2chi(
        self, angles: np.ndarray, layer_chi: int
    ) -> tuple:
        """Extract per-layer circular statistics for a given chi angle.

        Parameters
        ----------
        angles:
            AF2 predicted angles, shape ``(layers, N, 7, 2)`` where the
            last two dimensions represent (sin, cos).
        layer_chi:
            Index of the chi angle within the AF2 internal representation
            (e.g. 3 for chi1).

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            ``(mean, std, final_layer_values)`` – circular mean and standard
            deviation across the internal recycling layers, plus the raw
            angles from the final layer.
        """
        chi_internal_layers = self.extract_chi_angles(
            angles, layer_chi, self.config.layers, is_last=False
        ).astype(np.float64)

        chi_internal_layers_mean = circmean(
            chi_internal_layers, low=0, high=2 * np.pi, axis=0
        )
        chi_internal_layers_std = circstd(
            chi_internal_layers, low=0, high=2 * np.pi, axis=0
        )
        chi_final_layer = self.extract_chi_angles(
            angles, layer_chi, is_last=True
        ).flatten()

        return chi_internal_layers_mean, chi_internal_layers_std, chi_final_layer

    def extract_chi_angles(
        self,
        angles: np.ndarray,
        layer_chi: int,
        layers: list = [],
        is_last: bool = False,
    ) -> np.ndarray:
        """Convert AF2 (sin, cos) angle pairs to circular-mean chi values.

        Parameters
        ----------
        angles:
            AF2 predicted angles, shape ``(layers, N, 7, 2)``.
        layer_chi:
            Chi-angle index within the angle tensor.
        layers:
            List of recycling-layer indices to extract from.  Ignored when
            *is_last* is *True*.
        is_last:
            When *True* only the final layer (index ``-1``) is extracted.

        Returns
        -------
        np.ndarray
            Chi angles in radians, shape ``(len(layers), N)``.
        """
        if is_last:
            layers = [-1]

        chi_angles = []
        for layer in layers:
            raw = np.arctan2(
                angles[layer][:, layer_chi, 0],
                angles[layer][:, layer_chi, 1],
            ).reshape(-1, 1)
            chi_angles.append(
                circmean(raw, low=0, high=2 * np.pi, axis=1)
            )

        return np.array(chi_angles)

    # ------------------------------------------------------------------
    # Population-fitting pipeline
    # ------------------------------------------------------------------

    def eval_chi_populations(
        self,
        sequence: list,
        chi_sel: str,
        chi_internal_layers_mean: np.ndarray,
        chi_internal_layers_std: np.ndarray,
        chi_final_layer: np.ndarray,
    ) -> dict:
        """Fit chi populations for all residues with the selected chi angle.

        Parameters
        ----------
        sequence:
            List of three-letter residue IDs (e.g. ``["ALA1", "CYS2", …]``).
        chi_sel:
            Chi angle label (e.g. ``"chi1"``).
        chi_internal_layers_mean:
            Circular mean over internal layers, shape ``(N,)``.
        chi_internal_layers_std:
            Circular std over internal layers, shape ``(N,)``.
        chi_final_layer:
            Chi values from the final AF2 layer, shape ``(N,)``.

        Returns
        -------
        tuple[dict, dict]
            ``(fitted_pops_residues, prior_pops_residues)`` keyed by
            three-letter residue IDs.
        """
        res_list = self.res_list_with_sel_chi(sequence, chi_sel)

        if self.config.custom_rotamer_lib:
            print("Using custom rotamer library")
            prior_comb = self.create_custom_combined_prior(
                res_list,
                chi_sel,
                chi_final_layer,
                sigmas_restype=self.config.sigmas_restype,
                structure_weight=0.1,
                rot_lib=self.config.rot_lib,
                dihedral_angles=self.config.dihedral_angles,
            )
        else:
            prior_comb = self.create_combined_prior(
                res_list,
                chi_sel,
                chi_final_layer,
                sigmas_restype=self.config.sigmas_restype,
                structure_weight=self.config.struct_weight,
                rot_lib=self.config.rot_lib,
                dihedral_angles=self.config.dihedral_angles,
            )

        fitted_pops_residues, prior_pops_residues = {}, {}
        if not res_list:
            return fitted_pops_residues, prior_pops_residues

        # all residues in one batched fit (maxent_fit_batch); maxent_rw_populations fits one
        resnums = np.array([int(res[3:]) for res in res_list])
        w0 = np.array([prior_comb[res] for res in res_list], dtype=np.float64)
        w0[w0 == 0.0] = 1e-32  # weights cannot be exactly zero in MaxEnt
        fitted = maxent_fit_batch(
            w0,
            self.config.dihedral_angles,
            np.rad2deg(chi_internal_layers_mean[resnums - 1]),
            2.0 * np.rad2deg(chi_internal_layers_std[resnums - 1]),
            self.config.thetas,
        )
        for res, w_fit, w_prior in zip(res_list, fitted, w0):
            fitted_pops_residues[res] = list(w_fit)
            prior_pops_residues[res] = list(w_prior)

        return fitted_pops_residues, prior_pops_residues

    # ------------------------------------------------------------------
    # Prior construction
    # ------------------------------------------------------------------

    def create_custom_combined_prior(
        self,
        sequence: list,
        chi_sel: str,
        chi_final_layer: np.ndarray,
        sigmas_restype: dict,
        structure_weight: float,
        rot_lib: dict,
        dihedral_angles: list,
    ) -> dict:
        """Build a combined prior from a custom rotamer library and the AF2 structure.

        Parameters
        ----------
        sequence:
            Three-letter residue ID list.
        chi_sel:
            Chi angle label.
        chi_final_layer:
            AF2 final-layer chi values, shape ``(N,)``.
        sigmas_restype:
            Per-residue chi standard deviations.
        structure_weight:
            Weight for the structural (Gaussian) component (0–1).
        rot_lib:
            Custom rotamer library keyed by chi label then residue ID.
        dihedral_angles:
            Bin centres (degrees) for the discrete distribution.

        Returns
        -------
        dict
            Normalised prior distribution for each residue in *sequence*.
        """
        def gaussian(x, a, mu, sigma):
            return a / (sigma * np.sqrt(2 * np.pi)) * np.exp(
                -0.5 * (np.square(x - mu) / np.square(sigma))
            )

        prior_combined = {}
        for residue in sequence:
            restype = residue[:3]
            chi_final_layer_deg = np.rad2deg(
                circmean(
                    chi_final_layer[int(residue[3:]) - 1].reshape(-1, 1),
                    low=0,
                    high=2 * np.pi,
                    axis=1,
                )
            )
            w0_structure = gaussian(
                dihedral_angles, 1, chi_final_layer_deg, sigmas_restype[restype + "_" + chi_sel]
            )
            w0_structure /= np.sum(w0_structure)
            w0_rot_lib = np.array(rot_lib[chi_sel][residue])
            w0_comb = structure_weight * w0_structure + (1 - structure_weight) * w0_rot_lib
            w0_comb /= np.sum(w0_comb)
            prior_combined[residue] = w0_comb

        return prior_combined

    def create_custom_combined_top8000_prior(
        self,
        sequence: list,
        chi_sel: str,
        chi_final_layer: np.ndarray,
        sigmas_restype: dict,
        structure_weight: float,
        rot_lib: dict,
        dihedral_angles: list,
        top8000: dict,
    ) -> dict:
        """Build a combined prior mixing a custom library with the Top8000 database.

        Parameters
        ----------
        sequence:
            Three-letter residue ID list.
        chi_sel:
            Chi angle label.
        chi_final_layer:
            AF2 final-layer chi values, shape ``(N,)``.
        sigmas_restype:
            Per-residue chi standard deviations (unused in this variant).
        structure_weight:
            Weight for the Top8000 component (0–1).
        rot_lib:
            Custom rotamer library keyed by chi label then residue ID.
        dihedral_angles:
            Bin centres (degrees) for the discrete distribution.
        top8000:
            Top8000 reference distributions keyed by ``"<RESTYPE>_<chi>"``.

        Returns
        -------
        dict
            Normalised prior distribution for each residue in *sequence*.
        """
        prior_combined = {}
        for residue in sequence:
            restype = residue[:3]
            w0_rot_lib = np.array(rot_lib[chi_sel][residue])
            w0_top8000 = np.array(top8000[restype + "_" + chi_sel])
            w0_top8000 /= np.sum(w0_top8000)
            w0_comb = structure_weight * w0_top8000 + (1 - structure_weight) * w0_rot_lib
            w0_comb /= np.sum(w0_comb)
            prior_combined[residue] = w0_comb

        return prior_combined

    def create_combined_prior(
        self,
        sequence: list,
        chi_sel: str,
        chi_final_layer: np.ndarray,
        sigmas_restype: dict,
        structure_weight: float,
        rot_lib: dict,
        dihedral_angles: list,
    ) -> dict:
        """Build a combined prior from the Top8000 rotamer library and the AF2 structure.

        Parameters
        ----------
        sequence:
            Three-letter residue ID list.
        chi_sel:
            Chi angle label.
        chi_final_layer:
            AF2 final-layer chi values, shape ``(N,)``.
        sigmas_restype:
            Per-residue chi standard deviations.
        structure_weight:
            Weight for the structural (Gaussian) component (0–1).
        rot_lib:
            Top8000 rotamer library keyed by ``"<RESTYPE>_<chi>"``.
        dihedral_angles:
            Bin centres (degrees) for the discrete distribution.

        Returns
        -------
        dict
            Normalised prior distribution for each residue in *sequence*.
        """
        def gaussian(x, a, mu, sigma):
            return a / (sigma * np.sqrt(2 * np.pi)) * np.exp(
                -0.5 * (np.square(x - mu) / np.square(sigma))
            )

        prior_combined = {}
        for residue in sequence:
            restype = residue[:3]
            chi_final_layer_deg = np.rad2deg(
                circmean(
                    chi_final_layer[int(residue[3:]) - 1].reshape(-1, 1),
                    low=0,
                    high=2 * np.pi,
                    axis=1,
                )
            )
            w0_structure = gaussian(
                dihedral_angles, 1, chi_final_layer_deg, sigmas_restype[restype + "_" + chi_sel]
            )
            w0_structure /= np.sum(w0_structure)
            w0_rot_lib = np.array(rot_lib[restype + "_" + chi_sel])
            w0_rot_lib /= np.sum(w0_rot_lib)
            w0_comb = structure_weight * w0_structure + (1 - structure_weight) * w0_rot_lib
            w0_comb /= np.sum(w0_comb)
            prior_combined[residue] = w0_comb

        return prior_combined

    # ------------------------------------------------------------------
    # Residue filtering
    # ------------------------------------------------------------------

    def res_list_with_sel_chi(self, sequence: list, chi_sel: str) -> list:
        """Return the subset of residues that possess *chi_sel*.

        Parameters
        ----------
        sequence:
            Three-letter residue ID list.
        chi_sel:
            Chi angle label (e.g. ``"chi2"``).

        Returns
        -------
        list of str
            Residue IDs from *sequence* whose residue type has *chi_sel*.
        """
        return [
            res
            for res in sequence
            if self.config.res_has_chi.query(f'restype == "{res[:3]}"')[chi_sel].values[0]
        ]

    # ------------------------------------------------------------------
    # MaxEnt reweighting
    # ------------------------------------------------------------------

    def maxent_rw_populations(
        self,
        res: str,
        chi_internal_layers_mean: np.ndarray,
        chi_internal_layers_std: np.ndarray,
        prior_combined: dict,
        config: ml_collections.ConfigDict,
    ) -> list:
        """Fit a discrete rotamer distribution using MaxEnt reweighting.

        The optimisation finds the population vector *w* that minimises the
        relative entropy with respect to *prior_combined[res]* while
        satisfying ``chi2 ≤ 1`` against the AF2-predicted mean and
        uncertainty (see :func:`maxent_fit`).

        Parameters
        ----------
        res:
            Three-letter residue ID (e.g. ``"SER42"``).
        chi_internal_layers_mean:
            Circular mean over internal layers for all residues, shape ``(N,)``.
        chi_internal_layers_std:
            Circular std over internal layers for all residues, shape ``(N,)``.
        prior_combined:
            Combined prior distributions keyed by residue ID.
        config:
            Runtime configuration (provides ``thetas``, ``dihedral_angles``).

        Returns
        -------
        list
            ``[res, fitted_populations, prior_populations]``
        """
        resnum = int(res[3:])
        chi_avg_target = np.rad2deg(chi_internal_layers_mean[resnum - 1])
        chi_err_target = 2.0 * float(np.rad2deg(chi_internal_layers_std[resnum - 1]))

        if np.any(prior_combined[res] == np.nan):  # (never true: kept as the original has it)
            return [res, prior_combined[res], prior_combined[res]]

        w0 = prior_combined[res]
        # Weights cannot be exactly zero in MaxEnt.
        w0[w0 == 0.0] = 1e-32

        fitted = maxent_fit(w0, config.dihedral_angles, chi_avg_target, chi_err_target, config.thetas)
        return [res, fitted, np.array(w0)]


# ---------------------------------------------------------------------------
# PDB ensemble generator
# ---------------------------------------------------------------------------

def _duration(seconds: float) -> str: ##sc
    """'42 s', '3 min 05 s' or '1 h 02 min', for the progress lines in the log.""" ##sc
    s = int(round(seconds)) ##sc
    if s < 60: ##sc
        return f"{s} s" ##sc
    if s < 3600: ##sc
        return f"{s // 60} min {s % 60:02d} s" ##sc
    return f"{s // 3600} h {s % 3600 // 60:02d} min" ##sc


def move_c_off_z(ca_xyz, c_xyz): ##sc
    """Returns c_xyz with the C of every residue whose CA-C bond lies exactly along z moved 0.001 A along x, and
    how many were moved.

    quat_affine.make_canonical_transform divides by the length of the bond's x-y projection. When it is 0, the
    residue's frame is not a rotation, and the residue is built with all its atoms on a line through its CA:
    the relax then hangs (last residue of a chain), gives NaN (Trp, Asp, Glu) or returns the residue mirrored.
    With coordinates in steps of 0.01 A, as in xtc files, it happens to about one residue in 140,000.
    Moving C by 0.001 A turns that residue's frame by about 0.04 degrees; every other residue is unchanged.
    """
    along_z = (np.abs((c_xyz - ca_xyz)[..., :2]) < 1e-4).all(-1)
    if not along_z.any():
        return c_xyz, 0
    c_xyz = np.array(c_xyz, copy=True)
    c_xyz[along_z, 0] += 1e-3
    return c_xyz, int(along_z.sum())


def template_psi(angles, positions): ##sc
    """Returns angles (residues, 7, 2: sine and cosine) with each residue's psi taken from this template, positions
    (residues, atoms, 3) in atom37 order, and how many residues kept the predicted psi.

    A residue is built from its N, CA and C; its O is then placed by turning about CA-C by psi. The network predicts
    one psi for all templates, so on a template whose psi is far from it the O starts on the wrong side of the peptide
    bond. Here psi is the template's own, from N, CA, C and the next residue's N. Where there is no peptide bond to the
    next residue (a chain end, a gap, missing atoms), the predicted psi stays.
    """
    angles = np.array(angles, copy=True)
    x = np.asarray(positions, dtype=np.float64)
    n, ca, c, after = x[:-1, 0], x[:-1, 1], x[:-1, 2], x[1:, 0]
    u, v, w = ca - n, c - ca, after - c
    m, k = np.cross(u, v), np.cross(v, w)
    psi = np.arctan2(np.linalg.norm(v, axis=-1) * (u * k).sum(-1), (m * k).sum(-1))
    length = lambda d: np.linalg.norm(d, axis=-1)
    bonded = np.flatnonzero((length(u) > 0.5) & (length(v) > 0.5) & (length(w) > 0.5) & (length(w) < 2.5))
    angles[bonded, 2, 0] = np.sin(psi[bonded])
    angles[bonded, 2, 1] = np.cos(psi[bonded])
    return angles, len(angles) - len(bonded)


def _cross(a, b): ##sc
    """np.cross(a, b) for a (3,) and b (3,) or (n, 3): the same products and differences, without np.cross's overhead
    (most of the redraw's time on 3-vectors)."""
    return np.stack([a[1] * b[..., 2] - a[2] * b[..., 1], a[2] * b[..., 0] - a[0] * b[..., 2],
                     a[0] * b[..., 1] - a[1] * b[..., 0]], axis=-1)


def _dihedral_deg(p0, p1, p2, p3): ##sc
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - np.dot(b0, b1) * b1, b2 - np.dot(b2, b1) * b1
    return np.degrees(np.arctan2(np.dot(_cross(b1, v), w), np.dot(v, w)))


def _rotate(xyz, idx, origin, axis, angle_deg): ##sc
    """Turns xyz[idx] about the axis through origin by angle_deg (right hand), in place."""
    k = axis / np.linalg.norm(axis)
    t = np.radians(angle_deg)
    p = xyz[idx] - origin
    xyz[idx] = origin + p * np.cos(t) + _cross(k, p) * np.sin(t) + np.outer(p @ k, k) * (1 - np.cos(t))


class SideChainRedraw: ##sc
    """Redraws sampled side chains that are built into another residue, before the relax.

    chi1/chi2 are drawn for each residue on its own, so a side chain (often a Trp or Tyr ring) can be built through
    another residue's CB or backbone. The relax, started from there, pushes that CB through: the residue comes out
    with a mirrored CA (a D residue), or Thr/Ile with a mirrored CB, in about 5 % of structures.

    An overlap is a pair that count_clashes would count at the same threshold (heavy atoms of two residues closer
    than threshold x the sum of their vdW radii; not the fixed backbone pairs of adjacent residues, not SG-SG beyond
    1.88 A) with at least one atom on a sampled side chain (the atoms chi1 turns). A side chain on another residue's
    backbone or CB is redrawn; of two side chains, one at random. A redrawn residue draws chi1/chi2 again from its
    fitted populations, up to TRIES times, and keeps the first draw whose side chain overlaps nothing, else the
    least bad one, its present state included, so a redraw never makes the structure worse. Rounds repeat until no
    overlap is left, no redraw helps or MAX_ROUNDS is reached.

    The side chains are turned in place about their chi1 and chi2 bonds, as AlphaFold's frames build them, so the
    structure is the one the frames would build from the new angles. Residues passed as *fixed* (the Cys of a
    disulfide, drawn by :class:`DisulfideDraw`) are kept as drawn and count as fixed atoms, like a backbone.
    """

    TRIES = 50
    MAX_ROUNDS = 20
    RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}  # count_clashes' radii for protein atoms
    ADJACENT_BACKBONE_PAIRS = {frozenset(p) for p in (("C", "N"), ("O", "N"), ("CA", "N"), ("C", "CA"), ("C", "CD"))}
    NEIGHBOUR_CA = 20.0  # A: residues whose CAs are farther apart cannot overlap (CA to side-chain tip <= 7.5 A)

    def __init__(self, aatype, atom_mask, chain_index, residue_index, has_chi: dict, fitted_pops: dict,
                 bins_deg, threshold: float, chi2layer: dict):
        """aatype, atom_mask (n_res, 37), chain_index, residue_index: the built structure's (they are the same for
        every member); has_chi: {restype: {"chi1": bool, "chi2": bool}}; fitted_pops: {"chi1": {"MET1": pops}, ...};
        bins_deg: the bin centres (config.dihedral_angles); chi2layer: config.dict_chi2layer."""
        rc = residue_constants
        aatype = np.asarray(aatype)
        names3 = [rc.restype_1to3.get(rc.restypes[a], "UNK") if a < len(rc.restypes) else "UNK" for a in aatype]
        res, a37 = np.nonzero(np.asarray(atom_mask) > 0)
        element = np.array([rc.atom_types[a][0] for a in a37])
        keep = np.isin(element, list(self.RADII))
        self.res, self.a37 = res[keep], a37[keep]
        self.names = [rc.atom_types[a] for a in self.a37]
        self.radius = np.array([self.RADII[e] for e in element[keep]])
        self.chain = np.asarray(chain_index)[self.res]
        self.num = np.asarray(residue_index)[self.res]
        self.n_res = len(aatype)
        self.bins = np.asarray(bins_deg, dtype=float)
        self.threshold = float(threshold)
        self.chi2layer = chi2layer
        flat = {(int(r), int(a)): i for i, (r, a) in enumerate(zip(self.res, self.a37))}
        self.chis = {}  # residue -> [(chi name, populations, 4 atom indices, indices it turns)], chi1 first
        self.sampled = np.zeros(len(self.res), dtype=bool)
        for r, name in enumerate(names3):
            groups = {atom: g for atom, g, _ in rc.rigid_group_atom_positions.get(name, [])}
            for c, chi in enumerate(("chi1", "chi2")):
                if not has_chi.get(name, {}).get(chi) or c >= len(rc.chi_angles_atoms.get(name, [])):
                    continue
                quad = [flat.get((r, rc.atom_order[a])) for a in rc.chi_angles_atoms[name][c]]
                moved = [flat[(r, rc.atom_order[a])] for a, g in groups.items() if g >= 4 + c and (r, rc.atom_order[a]) in flat]
                key = f"{name}{r + 1}"
                if None in quad or not moved or key not in fitted_pops[chi]:
                    break
                p = np.clip(np.asarray(fitted_pops[chi][key], dtype=float), 0, None)
                self.chis.setdefault(r, []).append((chi, p / p.sum(), quad, moved))
                if c == 0:
                    self.sampled[moved] = True
        self.side = {r: v[0][3] for r, v in self.chis.items()}
        # the cumulative populations: a bin drawn as cdf.searchsorted(rng.random(), "right") is the one rng.choice(p=p)
        # draws from the same random number (numpy's Generator.choice does exactly this)
        self.cdf = {r: [np.cumsum(p) / np.cumsum(p)[-1] for _, p, _, _ in v] for r, v in self.chis.items()}
        self.res_atoms = [np.nonzero(self.res == r)[0] for r in range(self.n_res)]
        self.is_sg = np.array([n == "SG" for n in self.names])
        self.mobile = self.sampled  # the side-chain atoms that can be redrawn (not those of fixed residues)
        self._built = None  # while a call runs: {(residue, angles): its side chain built from them}

    def __call__(self, positions, sampled_angles, rng, fixed=()):
        """Returns (positions, sampled_angles, stats): new arrays with the redrawn side chains and their chi1/chi2,
        and {"overlaps": at the start, "left": at the end, "redrawn": residues redrawn}. fixed: residues kept as drawn."""
        self.mobile = self.sampled.copy()
        for r in fixed:
            if r in self.side:
                self.mobile[self.side[r]] = False
        xyz = np.asarray(positions, dtype=np.float64)[self.res, self.a37]
        self._base = xyz.copy()
        ao = residue_constants.atom_order
        ca = np.asarray(positions, dtype=np.float64)[:, ao["CA"]]
        self._near = cKDTree(ca).query_ball_point(ca, self.NEIGHBOUR_CA)
        self._others = {}
        # chi1 and chi2 turn a side chain about axes through its CB, so each of its atoms stays as far from the CB
        # as it was built: _badness leaves out the atoms that can never come near enough to overlap
        self._centre = np.where((np.asarray(positions)[:, ao["CB"]] != 0).any(axis=1)[:, None],
                                np.asarray(positions, dtype=np.float64)[:, ao["CB"]], ca)
        self._from_centre = np.linalg.norm(xyz - self._centre[self.res], axis=1)
        self._built = {}
        try:
            return self._redraw(positions, sampled_angles, rng, xyz)
        finally:
            self._built = None

    def _redraw(self, positions, sampled_angles, rng, xyz):
        targets = {r: [np.degrees(np.arctan2(*np.asarray(sampled_angles)[r, self.chi2layer[chi]])) for chi, _, _, _ in v]
                   for r, v in self.chis.items()}
        start = {r: list(t) for r, t in targets.items()}
        redrawn, first = set(), None
        for _ in range(self.MAX_ROUNDS):
            ov = self.overlaps(xyz)
            if first is None:
                first = len(ov)
            if not ov:
                break
            pick = set()
            for a, b in ov:
                sa, sb = self.mobile[a], self.mobile[b]
                if sa and sb:
                    pick.add(self.res[a] if rng.random() < 0.5 else self.res[b])
                else:
                    pick.add(self.res[a] if sa else self.res[b])
            improved = False
            for r in rng.permutation(sorted(pick)):
                now = self._badness(xyz, r)
                if now[0] == 0:
                    continue
                best, best_t = now, list(targets[r])
                cdfs = self.cdf[r]
                for _ in range(self.TRIES):
                    t = [self.bins[cdf.searchsorted(rng.random(), side="right")] for cdf in cdfs]
                    self._build(xyz, r, t)
                    b = self._badness(xyz, r)
                    if b < best:
                        best, best_t = b, t
                    if b[0] == 0:
                        break
                targets[r] = best_t
                self._build(xyz, r, best_t)
                if best < now:
                    improved = True
                    redrawn.add(int(r))
            if not improved:
                break
        # not those drawn back to where they started (angles compared modulo 360: atan2 gives 185 as -175)
        redrawn = [r for r in redrawn if max(abs((a - b + 180.0) % 360.0 - 180.0) for a, b in zip(targets[r], start[r])) > 1e-6]
        out_pos = np.array(positions, dtype=np.float64, copy=True)
        out_ang = np.array(sampled_angles, copy=True)
        for r in redrawn:
            out_pos[r, self.a37[self.res_atoms[r]]] = xyz[self.res_atoms[r]]
            for (chi, _, _, _), t in zip(self.chis[r], targets[r]):
                out_ang[r, self.chi2layer[chi]] = np.sin(np.radians(t)), np.cos(np.radians(t))
        return out_pos.astype(np.asarray(positions).dtype), out_ang, {
            "overlaps": first or 0, "left": len(self.overlaps(xyz)), "redrawn": len(redrawn)}

    def overlaps(self, xyz):
        """[(atom, atom)]: the overlapping pairs with at least one atom on a side chain that can be redrawn."""
        pairs = cKDTree(xyz).query_pairs(self.threshold * 2 * max(self.RADII.values()), output_type="ndarray")
        i, j = pairs[:, 0], pairs[:, 1]
        keep = (self.res[i] != self.res[j]) & (self.mobile[i] | self.mobile[j])
        i, j = i[keep], j[keep]
        d = np.linalg.norm(xyz[i] - xyz[j], axis=1)
        keep = d < self.threshold * (self.radius[i] + self.radius[j])
        out = []
        for a, b, dist in zip(i[keep], j[keep], d[keep]):
            na, nb = self.names[a], self.names[b]
            if (self.chain[a] == self.chain[b] and abs(self.num[a] - self.num[b]) == 1
                    and frozenset((na, nb)) in self.ADJACENT_BACKBONE_PAIRS):
                continue
            if na == "SG" and nb == "SG" and dist > 1.88:
                continue
            out.append((a, b))
        return out

    def _badness(self, xyz, r):
        """(overlaps of residue r's sampled side chain, their summed depth below the limit)"""
        side = self.side[r]
        cached = self._others.get(r)
        if cached is None:
            other = np.concatenate([self.res_atoms[s] for s in self._near[r] if s != r])
            # kept: an atom that can come within reach of r's side chain (which stays within `far` of r's CB): one
            # that cannot move, by where it is; one on a side chain that can be redrawn, by its own CB and distance
            reach = self.threshold * 2 * max(self.RADII.values()) + 0.01
            far = self._from_centre[side].max()
            mob = self.mobile[other]
            gap = np.where(mob, np.linalg.norm(self._centre[self.res[other]] - self._centre[r], axis=1) - self._from_centre[other],
                           np.linalg.norm(xyz[other] - self._centre[r], axis=1))
            other = other[gap <= far + reach]
            cached = self._others[r] = (other, self.radius[side][:, None] + self.radius[other][None, :],
                                        self.is_sg[side][:, None] & self.is_sg[other][None, :])
        other, radii, sg = cached
        d = np.linalg.norm(xyz[other][None, :, :] - xyz[side][:, None, :], axis=2)
        ratio = d / radii
        bad = ratio < self.threshold
        if bad.any():
            bad &= ~(sg & (d > 1.88))
        return int(bad.sum()), float((self.threshold - ratio)[bad].sum())

    def _build(self, xyz, r, targets):
        """Sets residue r's chi1/chi2 to targets (degrees), turning its side chain from the built one."""
        side = self.side[r]
        if self._built is not None:  # (during a call the rest of residue r does not move: the same angles build the same)
            key = (int(r), tuple(float(t) for t in targets))
            done = self._built.get(key)
            if done is not None:
                xyz[side] = done
                return
        xyz[side] = self._base[side]
        for (_, _, quad, moved), t in zip(self.chis[r], targets):
            now = _dihedral_deg(*xyz[quad])
            _rotate(xyz, moved, xyz[quad[2]], xyz[quad[2]] - xyz[quad[1]], (t - now + 180.0) % 360.0 - 180.0)
        if self._built is not None:
            self._built[key] = xyz[side]


def disulfide_pairs(aatype, positions, max_distance: float = 2.5): ##sc
    """[(i, j)]: the Cys residues whose SG atoms are within max_distance A in *positions* (atom37), each Cys in one
    pair at most, closest first. None when a Cys has no SG there (all zeros: a template without side chains)."""
    cys = np.nonzero(np.asarray(aatype) == residue_constants.restype_order["C"])[0]
    if len(cys) < 2:
        return []
    sg = np.asarray(positions, dtype=np.float64)[cys, residue_constants.atom_order["SG"]]
    if (np.abs(sg).sum(axis=1) < 1e-6).any():
        return None
    d = np.linalg.norm(sg[:, None] - sg[None, :], axis=2)
    pairs, used = [], set()
    for a, b in sorted(zip(*np.triu_indices(len(cys), 1)), key=lambda ab: d[ab]):
        if d[a, b] <= max_distance and a not in used and b not in used:
            pairs.append((int(cys[a]), int(cys[b])))
            used |= {a, b}
    return pairs


class DisulfideDraw: ##sc
    """Draws the chi1 of the two Cys of each disulfide together, so that the bridge is built.

    chi1 is drawn for each residue on its own, so the two SG of a disulfide often end up apart, and the relax bonds
    two SG only when they start within 3 A: 26-46 % of structures had a broken disulfide. For each bridge, every pair
    of chi1 bins is scored by the bridge geometry it builds (SG-SG 2.04 A, CB-SG-SG 104 deg, CB-SG-SG-CB +-90 deg),
    and one pair with SG-SG under 3 A is drawn with weight pops_i x pops_j x exp(-score / 2). When the populations
    put no weight on such pairs, the geometry alone decides; a bridge the backbone cannot close is left as drawn.
    """

    IDEAL = (2.04, 104.0, 90.0)  # SG-SG (A), CB-SG-SG (deg), |CB-SG-SG-CB| (deg)
    WIDTH = (0.2, 10.0, 20.0)
    MAX_SG_SG = 3.0              # A: the relax bonds two SG within 0.3 nm (Topology.createDisulfideBonds)

    def __init__(self, fitted_pops: dict, bins_deg, chi1_layer: int):
        self.pops = fitted_pops["chi1"]
        self.bins = np.asarray(bins_deg, dtype=float)
        self.layer = chi1_layer
        self.left_open = 0  # disulfides no chi1 pair could close (the backbone keeps the two SG apart)

    def _sg_by_bin(self, x):
        """SG positions (n_bins, 3) for every chi1 bin, turned about CA-CB from the built SG; x: N, CA, CB, SG."""
        n, ca, cb, sg = x
        k = (cb - ca) / np.linalg.norm(cb - ca)
        t = np.radians(self.bins - _dihedral_deg(n, ca, cb, sg))[:, None]
        p = sg - cb
        return cb + p * np.cos(t) + np.cross(k, p) * np.sin(t) + np.outer(1 - np.cos(t), np.dot(p, k) * k)

    def __call__(self, positions, sampled_angles, pairs, rng):
        """Returns (positions, sampled_angles), new arrays with the chi1 and SG of each bridged Cys pair set."""
        ao = residue_constants.atom_order
        pos = np.array(positions, dtype=np.float64, copy=True)
        ang = np.array(sampled_angles, copy=True)
        for i, j in pairs:
            xi, xj = (pos[r, [ao["N"], ao["CA"], ao["CB"], ao["SG"]]] for r in (i, j))
            si, sj = self._sg_by_bin(xi), self._sg_by_bin(xj)            # (n_bins, 3)
            v = sj[None, :, :] - si[:, None, :]                          # SG_i -> SG_j for every bin pair
            d = np.linalg.norm(v, axis=2)
            ui, uj = xi[2] - si, xj[2] - sj                              # SG -> CB
            a1 = np.degrees(np.arccos(np.clip(np.einsum("ak,abk->ab", ui, v) / (np.linalg.norm(ui, axis=1)[:, None] * d), -1, 1)))
            a2 = np.degrees(np.arccos(np.clip(np.einsum("bk,abk->ab", uj, -v) / (np.linalg.norm(uj, axis=1)[None, :] * d), -1, 1)))
            n1, n2 = np.cross(-ui[:, None, :], v), np.cross(v, uj[None, :, :])   # planes CB_i SG_i SG_j, SG_i SG_j CB_j
            cosd = np.einsum("abk,abk->ab", n1, n2) / (np.linalg.norm(n1, axis=2) * np.linalg.norm(n2, axis=2))
            dih = np.degrees(np.arccos(np.clip(cosd, -1, 1)))           # |CB-SG-SG-CB|
            (d0, a0, h0), (wd, wa, wh) = self.IDEAL, self.WIDTH
            score = ((d - d0) / wd) ** 2 + ((a1 - a0) / wa) ** 2 + ((a2 - a0) / wa) ** 2 + ((dih - h0) / wh) ** 2
            ok = d < self.MAX_SG_SG
            if not ok.any():
                self.left_open += 1
                continue
            name_i, name_j = f"CYS{i + 1}", f"CYS{j + 1}"
            with np.errstate(divide="ignore"):
                logp = (np.log(np.asarray(self.pops[name_i], dtype=float))[:, None]
                        + np.log(np.asarray(self.pops[name_j], dtype=float))[None, :]) if name_i in self.pops and name_j in self.pops else 0.0
            logw = np.where(ok, logp - score / 2, -np.inf)
            if not np.isfinite(logw).any():
                logw = np.where(ok, -score / 2, -np.inf)
            w = np.exp(logw - logw.max())
            a, b = np.unravel_index(rng.choice(w.size, p=(w / w.sum()).ravel()), w.shape)
            pos[i, ao["SG"]], pos[j, ao["SG"]] = si[a], sj[b]
            ang[i, self.layer] = np.sin(np.radians(self.bins[a])), np.cos(np.radians(self.bins[a]))
            ang[j, self.layer] = np.sin(np.radians(self.bins[b])), np.cos(np.radians(self.bins[b]))
        return pos.astype(np.asarray(positions).dtype), ang


def mirrored_residues(aatype, ref_positions, ref_mask, positions, mask) -> list: ##sc
    """[(residue index, "CA" or "CB")]: residues whose CA, or the CB of Thr and Ile, has the other hand in
    *positions* than in *ref_positions* (atom37 arrays of the same residues)."""
    ao, order = residue_constants.atom_order, residue_constants.restype_order
    ref_positions, positions = np.asarray(ref_positions), np.asarray(positions)
    ref_mask, mask, aatype = np.asarray(ref_mask), np.asarray(mask), np.asarray(aatype)

    def hand(p, centre, a, b, c):
        u, v, w = p[:, a] - p[:, centre], p[:, b] - p[:, centre], p[:, c] - p[:, centre]
        return np.sign(np.einsum("ij,ij->i", np.cross(u, v), w))

    out = []
    for restype, atoms in ((None, ("CA", "N", "C", "CB")), ("T", ("CB", "OG1", "CG2", "CA")), ("I", ("CB", "CG1", "CG2", "CA"))):
        idx = [ao[a] for a in atoms]
        ok = (ref_mask[:, idx] > 0).all(1) & (mask[:, idx] > 0).all(1)
        if restype is not None:
            ok &= aatype == order[restype]
        bad = ok & (hand(ref_positions, *idx) != hand(positions, *idx))
        out += [(int(r), atoms[0]) for r in np.nonzero(bad)[0]]
    return out


class create_pdb_ensemble:
    """Generate a relaxed PDB ensemble by sampling sidechain conformers.

    For each ensemble member the method:

    1. Randomly selects a backbone from the pool (if multiple templates are
       available), or, with ``config.n_struct_ensemble == -1``, takes the
       backbones one by one in input order.
    2. Samples chi1/chi2 angles from the fitted population distributions.
    3. Builds atomic coordinates via AlphaFold's frame-based reconstruction,
       with the chi1 of the two Cys of each disulfide drawn together
       (:class:`DisulfideDraw`; a disulfide is a Cys pair bonded in any input
       template, or in the AF2 prediction when building on AF2's backbone).
    4. Redraws side chains built into another residue (:class:`SideChainRedraw`).
    5. Runs Amber relaxation.
    6. Accepts the structure if it passes clash and RMSD filters and every CA
       (and the CB of Thr and Ile) keeps its hand through the relax.

    Parameters
    ----------
    config:
        Runtime configuration returned by :func:`get_config`.
    results:
        Dictionary containing ``"input_features"``, ``"sc_atom_mask"``,
        ``"template_all_atom_mask"``, and ``"template_aatype"`` as produced
        by the AF2 pipeline.
    result_dir:
        :class:`~pathlib.Path` to the output directory.  A sub-directory
        ``sidechain_ensemble`` will be created inside it.
    ref_pdb_path:
        Path to the reference PDB used for RMSD filtering when *use_ref* is
        *True*.
    is_complex:
        Select the multimer code path when *True*.
    stiffness:
        Force constant (kcal/mol/Å²) for Amber positional restraints.
    use_ref:
        When *True* RMSD is computed against *ref_pdb_path*; when *False*
        RMSD is computed between the non-relaxed and relaxed versions.
    """

    def __init__(
        self,
        config,
        results,
        result_dir,
        ref_pdb_path,
        is_complex: bool = False,
        stiffness: float = 1.0,
        use_ref: bool = True,
        clash_threshold: float = 0.8
    ):
        self.config = config
        self.pdb_input_features = results["input_features"]
        self.mask_atom = results["sc_atom_mask"]
        self.result_dir = result_dir.joinpath("sidechain_ensemble")
        self.sampler = np.random.default_rng()
        self.reference_pdb_path = ref_pdb_path
        self.is_complex = is_complex
        self.stiffness = stiffness
        self.use_ref = use_ref
        self.clash_threshold = clash_threshold
        self.relax_attempts = 0  # seeds the native relax's hydrogen placement, one seed per attempt
        self.relax_failures_in_a_row = 0  ##sc native relax errors since the last relax that worked
        self.timings = {"build": 0.0, "redraw": 0.0, "clash": 0.0, "relax": 0.0, "rmsd": 0.0}  ##sc seconds over all attempts
        self._redraw = None  ##sc the SideChainRedraw of this structure, made at the first attempt
        self._disulfide = None  ##sc the DisulfideDraw of this structure, made at the first attempt with a disulfide
        self.redraw_totals = {"redrawn": 0, "left": 0}  ##sc side chains redrawn, attempts with overlaps left
        self.mirrored_rejections = 0  ##sc attempts rejected for a mirrored CA or Thr/Ile CB
        self._has_chi = None  ##sc {restype: {"chi1": bool, "chi2": bool}}, read from config.res_has_chi once
        self._atom37_builders = {}  ##sc the jitted frames + torsions -> atom37 positions (monomer, multimer), compiled at first use

    def __call__(
        self,
        sequence: list,
        backbone: jnp.ndarray,
        angles: jnp.ndarray,
        fitted_pops: dict,
        jobname: str,
        backbone_names: list = None,
    ) -> list:
        """Generate the ensemble and write relaxed PDB files to disk.

        With ``config.n_struct_ensemble`` set to a number N, each attempt draws
        a backbone at random from the input backbones, until N structures pass.
        With ``config.n_struct_ensemble == -1`` the input backbones are used in
        order instead, one structure each: structure *i* is built on backbone
        *i* (``..._sidechain_ensemble_relaxed_{i}.pdb``). A rejected attempt is
        repeated on the same backbone with new side-chain samples, up to
        ``ATTEMPTS_PER_BACKBONE`` times; a backbone that never passes is left
        out and named in the log.

        When the backbones come from a template ensemble (``use_ref`` False),
        ``<jobname>_sidechain_ensemble_backbones.tsv`` next to the ensemble
        folder records the backbone each structure was built on.

        Parameters
        ----------
        sequence:
            List of one-letter amino-acid codes for each chain.
        backbone:
            Predicted backbone frames, shape compatible with
            :meth:`backbone_r3_creation`.
        angles:
            Predicted torsion angles from AF2, shape ``(layers, N, 7, 2)``.
        fitted_pops:
            Per-chi, per-residue population distributions as returned by
            :class:`af2sidechain_pops`.
        jobname:
            Base name used to construct output PDB file names.
        backbone_names:
            Names of the input backbones (the template files), in the order of
            *backbone*, for the record; ``backbone_0``, ``backbone_1``, ... when
            *None*.

        Returns
        -------
        list of bool
            One entry per attempted structure; *True* means accepted.
        """
        r3_bb_list, aatype_list = self.backbone_r3_creation(backbone, self.is_complex)
        n_bb = len(r3_bb_list) ##sc
        if backbone_names is None or len(backbone_names) != n_bb: ##sc
            backbone_names = [f"backbone_{i}" for i in range(n_bb)] ##sc

        # a template that failed to parse is left all zeros: nothing to build on ##sc
        empty = self._empty_backbones(backbone, n_bb) ##sc
        usable = [i for i in range(n_bb) if i not in empty] ##sc
        for b in sorted(empty): ##sc
            logger.warning(f"Ensemble: backbone {b} ({backbone_names[b]}) has no coordinates (did it fail to parse?), left out") ##sc
        if not usable: ##sc
            raise RuntimeError("Ensemble: none of the input backbones has coordinates") ##sc

        if not os.path.exists(self.result_dir):
            os.makedirs(self.result_dir)

        angles = angles[-1, ...]
        ensemble = 0
        production_pool = []
        in_order = self.config.n_struct_ensemble == -1 ##sc one structure per input backbone, in order
        n_target = len(usable) if in_order else self.config.n_struct_ensemble ##sc
        max_size_try = 3 * n_target
        records = [] ##sc (structure index or None, backbone index, attempts), for the backbone record

        logger.info(f"Generating ensemble of {n_target} structures for {jobname}" ##sc
                    + (", one per input backbone, in input order" if in_order else "")) ##sc
        if self.use_ref: ##sc
            logger.info("Backbone source: single template backbone (AF2 prediction, RMSD measured against the input template)") ##sc
        elif in_order: ##sc
            logger.info(f"Backbone source: template ensemble ({len(usable)} backbones, used in order, " ##sc
                        f"up to {self.ATTEMPTS_PER_BACKBONE} attempts each)") ##sc
        else: ##sc
            logger.info(f"Backbone source: template ensemble ({len(usable)} backbones, sampled uniformly)") ##sc
        logger.info(f"Clash threshold: {self.clash_threshold}") ##sc
        bridges = self._disulfides(backbone, aatype_list, usable) ##sc
        frame_angles = self._template_angles(backbone, angles, usable) ##sc

        t_start = time.perf_counter() ##sc
        if in_order: ##sc
            for b in range(n_bb): ##sc
                if b in empty: ##sc
                    records.append((None, b, 0)) ##sc
                    continue ##sc
                for attempt in range(1, self.ATTEMPTS_PER_BACKBONE + 1): ##sc
                    production_pool.append( ##sc
                        self.ensemble_creation_iteration( ##sc
                            sequence, aatype_list[b], r3_bb_list[b], frame_angles[b], fitted_pops, jobname, b, self.use_ref, ##sc
                            self.clash_threshold, bridges[b] ##sc
                        ) ##sc
                    ) ##sc
                    if production_pool[-1]: ##sc
                        break ##sc
                if production_pool[-1]: ##sc
                    ensemble += 1 ##sc
                    records.append((b, b, attempt)) ##sc
                    self._log_progress(ensemble, n_target, len(production_pool), t_start) ##sc
                else: ##sc
                    records.append((None, b, attempt)) ##sc
                    logger.warning(f"Ensemble: backbone {b} ({backbone_names[b]}) rejected {attempt} times, left out") ##sc
        else: ##sc
            attempts = 0 ##sc since the last accepted structure
            while ensemble < n_target:
                if len(usable) > 1: ##sc
                    b = usable[self.sampler.integers(0, len(usable), endpoint=False)] ##sc
                else: ##sc
                    b = usable[0] ##sc

                production_pool.append(
                    self.ensemble_creation_iteration(
                        sequence, aatype_list[b], r3_bb_list[b], frame_angles[b], fitted_pops, jobname, ensemble, self.use_ref, ##sc
                        self.clash_threshold, ##sc
                        bridges[b] ##sc
                    )
                )
                attempts += 1 ##sc
                if production_pool[-1]:
                    records.append((ensemble, b, attempts)) ##sc
                    attempts = 0 ##sc
                    ensemble += 1
                    self._log_progress(ensemble, n_target, len(production_pool), t_start) ##sc
                if len(production_pool) > max_size_try:
                    logger.warning(f"Ensemble: stopped at the limit of {max_size_try} attempts with {ensemble}/{n_target} structures") ##sc
                    break

        total = time.perf_counter() - t_start ##sc
        n_try = max(len(production_pool), 1) ##sc
        tm = {k: v / n_try for k, v in self.timings.items()} ##sc
        logger.info(f"Ensemble: {ensemble}/{n_target} structures in {_duration(total)}, {len(production_pool)} attempts; " ##sc
                    f"per attempt {total / n_try:.2f} s: relax {tm['relax']:.2f} s, building {tm['build']:.2f} s, " ##sc
                    f"redraw {tm['redraw']:.3f} s, clash and chirality checks {tm['clash']:.2f} s, RMSD {tm['rmsd']:.2f} s") ##sc
        logger.info(f"Ensemble: {self.redraw_totals['redrawn'] / n_try:.1f} side chains redrawn per attempt, " ##sc
                    f"overlaps left in {self.redraw_totals['left']} attempt(s); " ##sc
                    f"{self.mirrored_rejections} attempt(s) rejected for a mirrored CA or Thr/Ile CB") ##sc
        if self._disulfide is not None and self._disulfide.left_open: ##sc
            logger.warning(f"Ensemble: {self._disulfide.left_open} disulfide(s) left open in all: on those backbones " ##sc
                           f"no chi1 brings the two SG within {DisulfideDraw.MAX_SG_SG} A") ##sc
        if not self.use_ref: ##sc
            self._write_backbone_record(jobname, records, backbone_names) ##sc
        return production_pool

    # A backbone that fails this many times in a row is left out of an in-order ##sc
    # ensemble (n_struct_ensemble == -1): the same 3 attempts per structure that ##sc
    # cap a random-order ensemble at 3 x n_struct_ensemble attempts. ##sc
    ATTEMPTS_PER_BACKBONE = 3 ##sc

    # A native relax that fails is a rejected attempt; this many failures in a ##sc
    # row stop the run instead, since the cause is then not one structure (a GPU ##sc
    # error, an input the relax cannot take). ##sc
    MAX_RELAX_FAILURES_IN_A_ROW = 10 ##sc

    def _disulfides(self, backbone, aatype_list, usable) -> dict: ##sc
        """{backbone index: [(Cys, Cys)]}: the disulfides to close on each backbone; logged once.

        With template backbones (atoms), a Cys pair is a disulfide if its SG atoms are within 2.5 A in any template:
        two free thiols do not come that close, while frames of a simulation, and more so back-mapped ones, often
        leave a bond open (SG 3-4 A). The disulfide is then closed on every backbone that lets the two SG meet
        (:class:`DisulfideDraw`). With AF2's backbone, or templates without SG atoms, the AF2 prediction's are used.
        """
        arr = np.asarray(backbone)
        atoms = arr.ndim == 4 and arr.shape[-2:] == (residue_constants.atom_type_num, 3)
        seen, n_frames = {}, 0
        for b in (usable if atoms else []):
            pairs = disulfide_pairs(aatype_list[b], arr[b])
            if pairs is not None:  # None: a template without SG atoms
                n_frames += 1
                for pair in pairs:
                    seen[pair] = seen.get(pair, 0) + 1
        if n_frames:
            pairs, used = [], set()
            for pair, n in sorted(seen.items(), key=lambda kv: (-kv[1], kv[0])):  # a Cys in two pairs: the more frequent
                if used.isdisjoint(pair):
                    pairs.append(pair)
                    used |= set(pair)
            pairs = sorted(pairs)
            source = "the input template" + ("s" if n_frames > 1 else "")
            closed = lambda pair: f" (closed in {seen[pair]} of {n_frames})" if n_frames > 1 else ""
        else:
            ref = Path(self.reference_pdb_path) if self.reference_pdb_path else None
            p = from_pdb_string(ref.read_text()) if ref is not None and ref.exists() else None
            pairs = sorted(disulfide_pairs(p.aatype, p.atom_positions) or []) if p is not None else []
            source, closed = "the AF2 prediction", lambda pair: ""
        if pairs:
            logger.info(f"Disulfides (from {source}): " ##sc
                        + ", ".join(f"CYS{i + 1}-CYS{j + 1}{closed((i, j))}" for i, j in pairs)
                        + "; the chi1 of each pair are drawn together, on every backbone")
        return {b: pairs for b in usable}

    def _template_angles(self, backbone, angles, usable) -> dict: ##sc
        """{backbone index: angles}: with template backbones (atoms), each template's own psi, which places the O
        (:func:`template_psi`); with AF2's backbone, the predicted angles, which belong to it. Logged once."""
        arr = np.asarray(backbone)
        if arr.ndim != 4 or arr.shape[-2:] != (residue_constants.atom_type_num, 3):
            return {b: angles for b in usable}
        out, kept, turned = {}, 0, 0
        for b in usable:
            out[b], k = template_psi(angles, arr[b])
            kept = max(kept, k)
            d = np.arctan2(out[b][:, 2, 0], out[b][:, 2, 1]) - np.arctan2(angles[:, 2, 0], angles[:, 2, 1])
            turned += int((np.abs(np.angle(np.exp(1j * d))) > np.pi / 2).sum())
        logger.info(f"Backbone O: placed with each template's own psi (from N, CA, C and the next N), not the predicted one; "
                    f"on average it differs from the predicted psi by more than 90 deg in {turned / len(usable):.1f} residue(s) "
                    f"per template; up to {kept} residue(s) per template, at chain ends or gaps, keep the predicted psi")
        return out

    @staticmethod
    def _empty_backbones(backbone, n_bb: int) -> set: ##sc
        """Indices of template backbones with no coordinates at all.

        TemplateStore leaves a template that fails to parse as zeros. Only
        Cartesian template positions ``(T, N, atoms, 3)`` can be empty; AF2's
        own backbone frames never are.
        """
        bb = np.asarray(backbone)
        if bb.ndim != 4 or bb.shape[-1] != 3 or bb.shape[0] != n_bb:
            return set()
        return {i for i in range(n_bb) if not np.any(bb[i])}

    @staticmethod
    def _log_progress(ensemble: int, n_target: int, n_attempts: int, t_start: float): ##sc
        """Progress in the log: the first structure, half of them (the end is logged by the caller)."""
        half = (n_target + 1) // 2
        elapsed = time.perf_counter() - t_start
        if ensemble == 1 and n_target > 1:
            logger.info(f"Ensemble: first structure accepted after {n_attempts} attempt(s), {elapsed:.1f} s; "
                        f"at this rate {_duration(elapsed * n_target)} for {n_target}, high as the first includes start-up")
        elif ensemble == half and ensemble < n_target:
            logger.info(f"Ensemble: {ensemble}/{n_target} structures after {n_attempts} attempts, "
                        f"{_duration(elapsed)}; about {_duration(elapsed / ensemble * (n_target - ensemble))} to go")

    def _write_backbone_record(self, jobname: str, records: list, backbone_names: list): ##sc
        """Write which input backbone each structure was built on.

        One row per structure, in the order they were made; in an in-order
        ensemble one row per input backbone, with ``none`` for a backbone left
        out. ``backbone`` is the 0-based index in input (file-name) order,
        ``attempts`` the attempts this structure took (for a left-out backbone,
        the attempts that failed).
        """
        path = self.result_dir.parent.joinpath(f"{jobname}_sidechain_ensemble_backbones.tsv")
        lines = ["structure\tbackbone\ttemplate\tattempts"]
        for index, b, attempts in records:
            structure = "none" if index is None else f"{jobname}_sidechain_ensemble_relaxed_{index}.pdb"
            lines.append(f"{structure}\t{b}\t{backbone_names[b]}\t{attempts}")
        path.write_text("\n".join(lines) + "\n")
        logger.info(f"Ensemble: backbone of each structure written to {path}")

    # ------------------------------------------------------------------
    # Backbone → rigid-body frames
    # ------------------------------------------------------------------

    def backbone_r3_creation(
        self,
        backbone: np.ndarray,
        is_complex: bool = False,
    ) -> tuple:
        """Convert backbone coordinate arrays to AF2 rigid-body frame objects.

        Accepts backbones in five formats:

        * ``(N, 7)``       – quaternion + translation (monomer, single template).
        * ``(T, N, 7)``    – multiple templates, quaternion form (monomer).
        * ``(N, 3, 4)``    – rotation matrix + translation (multimer, single
                             template).  This is the compact rigid-frame format
                             produced by AF2-multimer's structure module:
                             ``backbone[:, :3, :3]`` is the 3×3 rotation matrix
                             and ``backbone[:, :, 3]`` is the translation vector.
        * ``(T, N, 3, 4)`` – multiple templates of the same format.
        * ``(T, N, atoms, 3)`` – raw Cartesian atom coordinates; N, CA, C
                                  (indices 0, 1, 2) are used to compute the
                                  local frame via Gram-Schmidt.

        Parameters
        ----------
        backbone:
            Backbone representation (see above).
        is_complex:
            When *True* constructs :class:`geometry.Rigid3Array` objects
            (multimer path); otherwise constructs :class:`r3.Rigids`.

        Returns
        -------
        tuple[list, list]
            ``(r3_list, aatype_list)`` — one rigid-body object and one
            aatype array per template.
        """
        from alphafold.model.geometry import rigid_matrix_vector as geom_rigid
        from alphafold.model.geometry import rotation_matrix as geom_rot
        from alphafold.model.geometry import vector as geom_vec

        backbone = np.array(backbone)

        # ------------------------------------------------------------------
        # Normalise to at least 3-D so every branch below sees (T, N, ...).
        # A 2-D array is the single-template monomer case (N, 7).
        # A 3-D array with last two dims (3, 4) is the single-template
        # multimer compact format (N, 3, 4) — lift to (1, N, 3, 4) here
        # so it is handled identically to the multi-template (T, N, 3, 4)
        # case in the 4-D branch below.
        # ------------------------------------------------------------------
        if backbone.ndim == 2:
            backbone = backbone[None, ...]          # (N, 7)    → (1, N, 7)
        elif backbone.ndim == 3 and backbone.shape[-2:] == (3, 4):
            backbone = backbone[None, ...]          # (N, 3, 4) → (1, N, 3, 4)

        backbone_4d_complex = None   # sentinel used in the per-template loop

        # ------------------------------------------------------------------ #
        # 4-D input — two sub-cases disambiguated by the last-two-dim shape:  #
        #   (T, N, 3, 4)    → multimer compact rotation+translation           #
        #   (T, N, atoms, 3) → raw Cartesian, need Gram-Schmidt frames        #
        # ------------------------------------------------------------------ #
        if backbone.ndim == 4 and backbone.shape[-2:] == (3, 4):
            # (T, N, 3, 4): AF2-multimer compact rigid-frame format.
            # backbone[t, n, :3, :3] = 3×3 rotation matrix (rows = basis vecs)
            # backbone[t, n, :,  3]  = translation vector
            rot_mat     = backbone[:, :, :3, :3]  # (T, N, 3, 3)
            translation = backbone[:, :, :, 3]    # (T, N, 3)
            backbone_4d_complex = (rot_mat, translation)
            backbone = None   # consumed

        elif backbone.ndim == 4:
            # (T, N, n_atoms, 3): raw Cartesian atom coordinates.
            # Derive rigid frames from N (0), CA (1), C (2) via
            # make_transform_from_reference (Gram-Schmidt).
            n_xyz  = backbone[:, :, 0, :]  # (T, N, 3)
            ca_xyz = backbone[:, :, 1, :]  # (T, N, 3)
            c_xyz  = backbone[:, :, 2, :]  # (T, N, 3)

            num_templates, n_res = backbone.shape[:2]

            c_xyz, moved = move_c_off_z(ca_xyz, c_xyz) ##sc
            if moved: ##sc
                logger.info(f"CA-C bond along z in {moved} residue(s): C moved by 0.001 A for its frame") ##sc

            rotation_flat, translation_flat = quat_affine.make_transform_from_reference(
                n_xyz=n_xyz.reshape(-1, 3),
                ca_xyz=ca_xyz.reshape(-1, 3),
                c_xyz=c_xyz.reshape(-1, 3),
            )

            if is_complex:
                rotation_mat = rotation_flat.reshape(num_templates, n_res, 3, 3)
                translation  = translation_flat.reshape(num_templates, n_res, 3)
                backbone_4d_complex = (rotation_mat, translation)
                backbone = None
            else:
                quat_flat  = quat_affine.rot_to_quat(rotation_flat, unstack_inputs=True)
                backbone_7 = jnp.concatenate([quat_flat, translation_flat], axis=-1)
                backbone   = backbone_7.reshape(num_templates, n_res, 7)

        # ------------------------------------------------------------------ #
        # 3-D input: (T, N, 7) — quaternion + translation, monomer only.     #
        # ------------------------------------------------------------------ #
        elif backbone.ndim == 3:
            pass  # backbone already correct; backbone_4d_complex stays None

        else:
            raise ValueError(
                f"Backbone must have 2, 3, or 4 dimensions, got {backbone.ndim}"
            )

        # ------------------------------------------------------------------ #
        # Per-template loop                                                    #
        # ------------------------------------------------------------------ #
        r3_list     = []
        aatype_list = []

        num_templates = (
            backbone_4d_complex[0].shape[0]
            if backbone_4d_complex is not None
            else backbone.shape[0]
        )

        for i in range(num_templates):

            if is_complex:
                if backbone_4d_complex is not None:
                    rot_i   = jnp.array(backbone_4d_complex[0][i], dtype=jnp.float32)  # (N, 3, 3)
                    trans_i = jnp.array(backbone_4d_complex[1][i], dtype=jnp.float32)  # (N, 3)
                    rot3 = geom_rot.Rot3Array.from_array(rot_i)
                    vec3 = geom_vec.Vec3Array(
                        x=trans_i[..., 0],
                        y=trans_i[..., 1],
                        z=trans_i[..., 2],
                    )
                    r3_bb = geom_rigid.Rigid3Array(rotation=rot3, translation=vec3)
                else:
                    # backbone is (T, N, 7) but is_complex=True
                    r3_bb = geom_rigid.Rigid3Array.from_array(
                        jnp.array(backbone[i]).astype(jnp.float32)
                    )
                aatype = jnp.array(self.pdb_input_features["aatype"])

            else:
                # Monomer path
                quat_bb = quat_affine.QuatAffine.from_tensor(jnp.array(backbone[i]))
                r3_bb   = r3.rigids_from_quataffine(quat_bb)

                pdb_aatype = self.pdb_input_features.get("aatype")
                if pdb_aatype is None:
                    aatype = jnp.array([])
                elif isinstance(pdb_aatype, (list, tuple, np.ndarray)) and len(pdb_aatype) > i:
                    aatype = jnp.array(pdb_aatype[i])
                else:
                    aatype = jnp.array(pdb_aatype[0])

            r3_list.append(r3_bb)
            aatype_list.append(aatype)

        return r3_list, aatype_list

    def ensemble_creation_iteration(
        self,
        sequence: list,
        aatype: np.ndarray,
        r3_bb: jnp.ndarray,
        angles: jnp.ndarray,
        fitted_pops: dict,
        jobname: str,
        ensemble: int,
        use_ref: bool,
        clash_overlap_threhold:float,
        bridges: list = () ##sc
    ) -> bool:
        """Generate, relax, and validate a single ensemble member.

        Parameters
        ----------
        sequence:
            List of one-letter amino-acid codes.
        aatype:
            Integer amino-acid type array, shape ``(N,)``.
        r3_bb:
            Backbone rigid-body frames for this template.
        angles:
            Final-layer torsion angles, shape ``(N, 7, 2)``.
        fitted_pops:
            Per-chi population distributions.
        jobname:
            Base name for output files.
        ensemble:
            Index of this ensemble member (used in file names).
        use_ref:
            When *True* RMSD is computed against the reference structure.
        bridges:
            The disulfides of this backbone, [(Cys, Cys)] residue indices.

        Returns
        -------
        bool
            *True* if the structure was accepted (no clashes, RMSD within
            threshold); *False* otherwise.
        """
        t0 = time.perf_counter() ##sc
        sampled_angles = self.sample_sidechains(sequence, angles, fitted_pops, self.sampler)
        jnp_sampled_angles = jnp.array(sampled_angles)

        if self.is_complex:
            structure = self.generate_structure_multimer(aatype, r3_bb, jnp_sampled_angles)
        else:
            structure = self.generate_structure(aatype, r3_bb, jnp_sampled_angles)
        if bridges: ##sc
            if self._disulfide is None: ##sc
                self._disulfide = DisulfideDraw(fitted_pops, self.config.dihedral_angles, self.config.dict_chi2layer["chi1"]) ##sc
            positions, sampled_angles = self._disulfide(structure.atom_positions, sampled_angles, bridges, self.sampler) ##sc
            structure = dataclass_replace(structure, atom_positions=positions) ##sc
        t_built = time.perf_counter() ##sc
        structure, sampled_angles, redraw = self._redraw_overlaps(structure, sampled_angles, fitted_pops, clash_overlap_threhold, ##sc
                                                                  {r for pair in bridges for r in pair}) ##sc
        t_redrawn = time.perf_counter() ##sc

        pdb_lines = to_pdb(class_to_np(structure))

        unrelaxed_path = self.result_dir.joinpath(
            jobname + f"_sidechain_ensemble_{ensemble}.pdb"
        )
        relaxed_path = self.result_dir.joinpath(
            jobname + f"_sidechain_ensemble_relaxed_{ensemble}.pdb"
        )

        Path(unrelaxed_path).write_text(pdb_lines)
        t1 = time.perf_counter() ##sc
        clashes_unrelaxed = count_clashes(unrelaxed_path,clash_overlap_threhold) ##sc
        t2 = time.perf_counter() ##sc

        try: ##sc
            relaxed_pdb_lines = relax_sidechains(
                pdb_lines=pdb_lines,
                sampled_angles=sampled_angles,
                config=self.config,
                use_gpu=getattr(self.config, "use_gpu_relax", True),
                max_iterations=0,
                stiffness=self.stiffness,
                seed=self.relax_attempts,
            )
        except relax_native.NativeRelaxError as e: ##sc a rejected attempt, not the end of the run
            os.remove(unrelaxed_path) ##sc
            self.relax_failures_in_a_row += 1 ##sc
            if self.relax_failures_in_a_row >= self.MAX_RELAX_FAILURES_IN_A_ROW: ##sc
                raise relax_native.NativeRelaxError( ##sc
                    f"the relax failed on {self.relax_failures_in_a_row} attempts in a row, last on {unrelaxed_path.name}: {e}") from e ##sc
            logger.warning(f"Ensemble: relax failed on {unrelaxed_path.name}, attempt rejected: {e}") ##sc
            return False ##sc
        finally: ##sc
            self.relax_attempts += 1
        self.relax_failures_in_a_row = 0 ##sc
        Path(relaxed_path).write_text(relaxed_pdb_lines)
        t3 = time.perf_counter() ##sc

        check_clashes = count_clashes(relaxed_path,clash_overlap_threhold)
        relaxed = from_pdb_string(relaxed_pdb_lines) ##sc
        mirrored = mirrored_residues(structure.aatype, structure.atom_positions, structure.atom_mask, ##sc
                                     relaxed.atom_positions, relaxed.atom_mask) ##sc
        t4 = time.perf_counter() ##sc

        if use_ref:
            # RMSD to the input template structure
            rmsd = compute_rmsd_to_reference_biopython(
                self.reference_pdb_path, relaxed_path.resolve()
            )
        else:
            # ensemble backbones: RMSD to the non-relaxed structure
            rmsd = compute_rmsd_to_reference_biopython(
                unrelaxed_path.resolve(), relaxed_path.resolve()
            )

        os.remove(unrelaxed_path)
        t5 = time.perf_counter() ##sc
        for step, dt in (("build", t1 - t0 - (t_redrawn - t_built)), ("redraw", t_redrawn - t_built), ##sc
                         ("clash", t2 - t1 + t4 - t3), ("relax", t3 - t2), ("rmsd", t5 - t4)): ##sc
            self.timings[step] += dt ##sc
        self.redraw_totals["redrawn"] += redraw["redrawn"] ##sc
        self.redraw_totals["left"] += redraw["left"] > 0 ##sc

        rmsd_threshold = 1 + np.log(np.sqrt(len("".join(sequence)) / 100))
        accepted = check_clashes == 0 and rmsd < rmsd_threshold and not mirrored ##sc
        if mirrored: ##sc
            self.mirrored_rejections += 1 ##sc
            names = [f"{residue_constants.restype_1to3.get(residue_constants.restypes[structure.aatype[r]], 'UNK')}" ##sc
                     f"{structure.residue_index[r]}:{atom}" for r, atom in mirrored] ##sc
            logger.info(f"Ensemble: attempt rejected, the relax mirrored {', '.join(names)}") ##sc
        # one line per attempt, shown with --debug-logging ##sc
        logger.debug(f"Ensemble attempt {self.relax_attempts}: {redraw['overlaps']} overlaps after building, " ##sc
                     f"{redraw['redrawn']} side chains redrawn, {redraw['left']} left; " ##sc
                     f"clashes {clashes_unrelaxed} before relax, {check_clashes} after; mirrored {len(mirrored)}; " ##sc
                     f"RMSD {rmsd:.2f} A (threshold {rmsd_threshold:.2f}); {'accepted' if accepted else 'rejected'}; " ##sc
                     f"{t5 - t0:.2f} s, redraw {t_redrawn - t_built:.3f} s, relax {t3 - t2:.2f} s") ##sc
        if not accepted: ##sc
            os.remove(relaxed_path)
        return accepted ##sc

    def _redraw_overlaps(self, structure, sampled_angles, fitted_pops, threshold, fixed=()): ##sc
        """The structure and its sampled angles with the side chains built into another residue redrawn
        (:class:`SideChainRedraw`, at the clash threshold; the residues in *fixed* kept as drawn), and the redraw's stats."""
        if self._redraw is None or self._redraw.threshold != threshold:
            self._redraw = SideChainRedraw(structure.aatype, structure.atom_mask, structure.chain_index,
                                           structure.residue_index, self._has_chi, fitted_pops,
                                           self.config.dihedral_angles, threshold, self.config.dict_chi2layer)
        positions, sampled_angles, stats = self._redraw(structure.atom_positions, sampled_angles, self.sampler, fixed)
        return dataclass_replace(structure, atom_positions=positions), sampled_angles, stats

    # ------------------------------------------------------------------
    # Sidechain sampling
    # ------------------------------------------------------------------

    def sample_sidechains(
        self,
        sequence: list,
        angles: np.ndarray,
        fitted_pops: dict,
        sampler,
    ) -> np.ndarray:
        """Sample chi1 and chi2 angles from the fitted population distributions.

        Parameters
        ----------
        sequence:
            List of one-letter amino-acid codes.
        angles:
            Torsion-angle array to be modified in-place, shape ``(N, 7, 2)``.
        fitted_pops:
            Per-chi population distributions.
        sampler:
            :class:`numpy.random.Generator` instance.

        Returns
        -------
        np.ndarray
            Modified copy of *angles* with sampled chi values.
        """
        sampled_angles = angles.copy()
        sequence = seq2seq("".join(sequence))
        if self._has_chi is None: ##sc the table once, not a pandas query per residue and chi (~1 ms each)
            self._has_chi = {row.restype: {"chi1": bool(row.chi1), "chi2": bool(row.chi2)} ##sc
                             for row in self.config.res_has_chi.itertuples()} ##sc

        for res in sequence:
            for chi in ["chi1", "chi2"]:
                if self._has_chi[res[:3]][chi]: ##sc
                    pops = fitted_pops[chi][res]
                    sampled_bin = sampler.choice(len(pops), p=pops)
                    sampled_chi = np.deg2rad(self.config.dihedral_angles[sampled_bin])
                    idx = int(res[3:]) - 1
                    sampled_angles[idx, self.config.dict_chi2layer[chi], 0] = np.sin(sampled_chi)
                    sampled_angles[idx, self.config.dict_chi2layer[chi], 1] = np.cos(sampled_chi)

        return sampled_angles

    # ------------------------------------------------------------------
    # Structure building
    # ------------------------------------------------------------------

    def generate_structure(
        self,
        aatype: jnp.ndarray,
        backbone: r3.Rigids,
        angles: jnp.ndarray,
    ) -> Protein:
        """Build monomer atom coordinates from backbone frames and torsion angles.

        Parameters
        ----------
        aatype:
            Integer amino-acid type array, shape ``(N,)``.
        backbone:
            Monomer backbone rigid-body frames.
        angles:
            Torsion angles, shape ``(N, 7, 2)``.

        Returns
        -------
        Protein
            AlphaFold ``Protein`` object with 37-atom representation.
        """
        if "monomer" not in self._atom37_builders: ##sc compiled once: eager JAX sends every small op to the GPU on its own
            features = slice_batch(self.pdb_input_features, 0) ##sc

            @jax.jit ##sc
            def build(aatype, backbone, angles): ##sc
                all_frames_to_global = torsion_angles_to_frames(aatype, backbone, angles)
                pred_positions = frames_and_literature_positions_to_atom14_pos(
                    aatype, all_frames_to_global
                )
                atom14_pred_positions = r3.vecs_to_tensor(pred_positions)
                return atom14_to_atom37(atom14_pred_positions, features) ##sc

            self._atom37_builders["monomer"] = build ##sc
        atom37_pred_positions = self._atom37_builders["monomer"](aatype, backbone, angles) ##sc
        return self.from_predicted_atoms(
            self.pdb_input_features,
            np.array(atom37_pred_positions),
            np.array(self.mask_atom),
        )

    def generate_structure_multimer(
        self,
        aatype: jnp.ndarray,
        backbone: geometry.Rigid3Array,
        angles: jnp.ndarray,
    ) -> Protein:
        """Build multimer atom coordinates from backbone frames and torsion angles.

        Parameters
        ----------
        aatype:
            Integer amino-acid type array, shape ``(N,)``.
        backbone:
            Multimer backbone :class:`geometry.Rigid3Array`.
        angles:
            Torsion angles, shape ``(N, 7, 2)``.

        Returns
        -------
        Protein
            AlphaFold ``Protein`` object with 37-atom representation.
        """
        if "multimer" not in self._atom37_builders: ##sc compiled once: eager JAX sends every small op to the GPU on its own
            @jax.jit ##sc
            def build(aatype, backbone, angles): ##sc
                all_frames_to_global = torsion_angles_to_frames_multimer(aatype, backbone, angles)
                atom14_pred_positions = frames_and_literature_positions_to_atom14_pos_multimer(
                    aatype, all_frames_to_global
                )
                return atom14_to_atom37_multimer(atom14_pred_positions.to_array(), aatype) ##sc

            self._atom37_builders["multimer"] = build ##sc
        atom37_pred_positions = self._atom37_builders["multimer"](aatype, backbone, angles) ##sc
        return self.from_predicted_atoms(
            self.pdb_input_features,
            np.array(atom37_pred_positions),
            np.array(self.mask_atom),
            remove_leading_feature_dimension=False,
        )

    def from_predicted_atoms(
        self,
        features: FeatureDict,
        final_atom_positions: np.ndarray,
        final_atom_mask: np.ndarray,
        b_factors: Optional[np.ndarray] = None,
        remove_leading_feature_dimension: bool = True,
    ) -> Protein:
        """Assemble a :class:`Protein` from feature arrays and predicted atom positions.

        Adapted from ``alphafold.common.protein``.

        Parameters
        ----------
        features:
            Model input feature dictionary.
        final_atom_positions:
            Predicted all-atom coordinates, shape ``(N, 37, 3)``.
        final_atom_mask:
            Atom presence mask, shape ``(N, 37)``.
        b_factors:
            Optional B-factor array.  Defaults to all zeros.
        remove_leading_feature_dimension:
            When *True* the leading batch dimension is stripped from feature
            arrays (monomer mode); set to *False* for multimer mode.

        Returns
        -------
        Protein
            Fully populated :class:`Protein` instance.
        """
        def _maybe_remove_leading_dim(arr: np.ndarray) -> np.ndarray:
            return arr[0] if remove_leading_feature_dimension else arr

        if "asym_id" in features:
            chain_index = _maybe_remove_leading_dim(features["asym_id"])
        else:
            chain_index = np.zeros_like(_maybe_remove_leading_dim(features["aatype"]))

        if b_factors is None:
            b_factors = np.zeros_like(final_atom_mask)

        return Protein(
            aatype=_maybe_remove_leading_dim(features["aatype"]),
            atom_positions=final_atom_positions,
            atom_mask=final_atom_mask,
            residue_index=_maybe_remove_leading_dim(features["residue_index"]) + 1,
            chain_index=chain_index,
            b_factors=b_factors,
        )

    def seq2aatype(self, sequence: str) -> list:
        """Convert a one-letter sequence to a list of three-letter residue codes.

        Parameters
        ----------
        sequence:
            One-letter amino-acid sequence.

        Returns
        -------
        list of str
            Three-letter codes as JAX string array.
        """
        return jnp.array(
            [f"{IUPACData.protein_letters_1to3[aa].upper()}" for aa in sequence]
        )


# ---------------------------------------------------------------------------
# RMSD calculation
# ---------------------------------------------------------------------------

def compute_rmsd_to_reference_biopython(reference_pdb, target_pdb) -> float:
    """Compute backbone RMSD between two PDB structures using Biopython.

    The two structures are superimposed on their backbone atoms (N, CA, C)
    before computing the RMSD.

    Parameters
    ----------
    reference_pdb:
        Path to the reference PDB file.
    target_pdb:
        Path to the target PDB file.

    Returns
    -------
    float
        RMSD value in ångströms.
    """
    def extract_backbone_atoms(structure):
        """Extract N, CA, and C atoms from all standard residues."""
        backbone_atoms = []
        for model in structure:
            for chain in model:
                for residue in chain:
                    if residue.id[0] == " ":
                        for atom in residue:
                            if atom.id in ["N", "CA", "C"]:
                                backbone_atoms.append(atom)
        return backbone_atoms

    def compute_rmsd(ref_atoms, target_atoms) -> float:
        """Compute RMSD between two lists of Biopython Atom objects."""
        assert len(ref_atoms) == len(target_atoms), "Atom sets must have the same length"
        diff = np.array([a1.coord - a2.coord for a1, a2 in zip(ref_atoms, target_atoms)])
        return np.sqrt((diff ** 2).sum() / len(ref_atoms))

    parser = PDBParser(QUIET=True)

    ref_structure    = parser.get_structure("reference", reference_pdb)
    ref_atoms        = extract_backbone_atoms(ref_structure)

    target_structure = parser.get_structure("target", target_pdb)
    target_atoms     = extract_backbone_atoms(target_structure)

    super_imposer = Superimposer()
    super_imposer.set_atoms(ref_atoms, target_atoms)
    super_imposer.apply(target_structure.get_atoms())

    return compute_rmsd(ref_atoms, target_atoms)


# ---------------------------------------------------------------------------
# Clash detection
# ---------------------------------------------------------------------------

def count_clashes(structure_path, clash_cutoff: float = 0.65) -> int: # default 0.65 
    """Count steric clashes in a PDB structure using a KD-tree.

    Clashes within the same residue, across peptide bonds, and in
    disulphide bridges are excluded.

    Parameters
    ----------
    structure_path:
        Path to the PDB file.
    clash_cutoff:
        Fraction of the sum of van-der-Waals radii below which two atoms
        are considered clashing.

    Returns
    -------
    int
        Number of unique clashing atom pairs.
    """
    atom_radii = {
        "C":  1.70,
        "N":  1.55,
        "O":  1.52,
        "S":  1.80,
        "F":  1.47,
        "P":  1.80,
        "CL": 1.75,
        "MG": 1.73,
    }
    # Backbone pairs between sequence-adjacent residues that are fixed by ##sept26
    # peptide geometry (1,2 bond + 1,3 neighbours). These are not clashes.
    backbone_bonded_pairs = {
        frozenset(("C",  "N")),    # 1,2 peptide bond
        frozenset(("O",  "N")),    # 1,3: O(i)···N(i+1)
        frozenset(("CA", "N")),    # 1,3: CA(i)···N(i+1)
        frozenset(("C",  "CA")),   # 1,3: C(i)···CA(i+1)
        frozenset(("C",  "CD")),   # 1,3: C(i)···CD(Pro i+1)  — proline ring closes on N
    }
    clash_cutoffs = {
        f"{i}_{j}": clash_cutoff * (atom_radii[i] + atom_radii[j])
        for i in atom_radii
        for j in atom_radii
    }

    sloppyparser = PDB.PDBParser()
    structure = sloppyparser.get_structure("struct", structure_path)

    atoms  = [x for x in structure.get_atoms() if x.element in atom_radii]
    coords = np.array([a.coord for a in atoms], dtype="d")
    kdt    = PDB.kdtrees.KDTree(coords)

    clashes = []
    for atom_1 in atoms:
        kdt_search = kdt.search(
            np.array(atom_1.coord, dtype="d"), max(clash_cutoffs.values())
        )
        potential_clash = [(a.index, a.radius) for a in kdt_search]

        for ix, atom_distance in potential_clash:
            atom_2 = atoms[ix]
            
            if atom_1.parent is atom_2.parent:
                continue

            res1, res2 = atom_1.parent, atom_2.parent
            same_chain = res1.parent.id == res2.parent.id
            adjacent = same_chain and abs(res1.id[1] - res2.id[1]) == 1

            # Skip fixed backbone geometry across adjacent residues (1,2 and 1,3).
            if adjacent and frozenset((atom_1.name, atom_2.name)) in backbone_bonded_pairs:
                continue

            # Skip disulphide bridges (SG–SG bond, not a clash).
            if (atom_2.name == "SG" and atom_1.name == "SG"
                    and atom_distance > 1.88):
                continue

            if atom_distance < clash_cutoffs[atom_2.element + "_" + atom_1.element]:
                clashes.append((atom_1, atom_2))

    return len(clashes) // 2

## helper function to detect bonded clashes. It's off by default.
def report_clashes(structure_path, clash_cutoff: float = 0.75):
    """Like count_clashes, but prints the identity of every clashing pair."""
    import numpy as np
    from Bio import PDB

    atom_radii = {"C":1.70,"N":1.55,"O":1.52,"S":1.80,"F":1.47,"P":1.80,"CL":1.75,"MG":1.73}
    cutoffs = {f"{i}_{j}": clash_cutoff*(atom_radii[i]+atom_radii[j])
               for i in atom_radii for j in atom_radii}

    backbone_bonded_pairs = {
        frozenset(("C",  "N")),    # 1,2 peptide bond
        frozenset(("O",  "N")),    # 1,3: O(i)···N(i+1)
        frozenset(("CA", "N")),    # 1,3: CA(i)···N(i+1)
        frozenset(("C",  "CA")),   # 1,3: C(i)···CA(i+1)
        frozenset(("C",  "CD")),   # 1,3: C(i)···CD(Pro i+1)  — proline ring closes on N
    }

    struct = PDB.PDBParser(QUIET=True).get_structure("s", structure_path)
    atoms = [a for a in struct.get_atoms() if a.element in atom_radii]
    coords = np.array([a.coord for a in atoms], dtype="d")
    kdt = PDB.kdtrees.KDTree(coords)
    max_cut = max(cutoffs.values())

    def tag(atom):
        res = atom.parent
        chain = res.parent.id
        return f"{chain}/{res.resname}{res.id[1]}:{atom.name}"

    seen = set()
    clashes = []
    for i, a1 in enumerate(atoms):
        for hit in kdt.search(np.array(a1.coord, dtype="d"), max_cut):
            j = hit.index
            if j <= i:
                continue                      # each pair once, skip self
            a2 = atoms[j]

            if a1.parent is a2.parent:        # intra-residue
                continue
            res1, res2 = a1.parent, a2.parent
            same_chain = res1.parent.id == res2.parent.id
            adjacent = same_chain and abs(res1.id[1] - res2.id[1]) == 1
            if adjacent and frozenset((a1.name, a2.name)) in backbone_bonded_pairs:
                continue
            if a1.name == "SG" and a2.name == "SG" and hit.radius > 1.88:
                continue

            cut = cutoffs[a2.element + "_" + a1.element]
            if hit.radius < cut:
                clashes.append((tag(a1), tag(a2), hit.radius, cut))

    print(f"\n=== {len(clashes)} clash(es) in {structure_path} (cutoff={clash_cutoff}) ===")
    for t1, t2, d, cut in sorted(clashes, key=lambda x: x[2]):
        overlap = cut - d
        print(f"  {t1:22s} <-> {t2:22s}  dist={d:5.2f}  cut={cut:5.2f}  overlap={overlap:4.2f}")
    return clashes

# ---------------------------------------------------------------------------
# Template feature store
# ---------------------------------------------------------------------------

@dataclass
class TemplateStore:
    """Load mmCIF templates and expose them as AlphaFold-compatible feature arrays.

    Builds and holds template features directly from mmCIF files,
    independently of ColabFold's ``get_msa_and_templates`` /
    ``generate_input_feature`` pipeline.

    Usage
    -----
    ::

        store = TemplateStore.build(
            template_dir           = "/path/to/cif/files",
            query_seqs_unique      = query_seqs_unique,
            query_seqs_cardinality = query_seqs_cardinality,
            is_complex             = is_complex,
        )

        # Inspect arrays
        positions = store.atom_positions   # (N, L_total, 37, 3)
        mask      = store.atom_mask        # (N, L_total, 37)
        seq       = store.chain_seq(tmpl=0, chain=0)

        # Use in the model
        store.inject_into(input_features)  # replace pipeline templates
        store.suppress_in(input_features)  # zero-mask pipeline templates

    Parameters
    ----------
    query_seqs_unique:
        List of unique chain sequences (one-letter codes).
    query_seqs_cardinality:
        How many copies of each unique sequence appear in the complex.
    is_complex:
        Whether the target is a multimeric complex.
    """

    # --- inputs ---
    query_seqs_unique:      list
    query_seqs_cardinality: list
    is_complex:             bool

    # --- derived, populated by __post_init__ and build() ---
    chains:            list      = field(init=False, default_factory=list)
    chain_lengths:     list      = field(init=False, default_factory=list)
    offsets:           np.ndarray = field(init=False, default=None)
    L_total:           int       = field(init=False, default=0)
    features:          dict      = field(init=False, default_factory=dict)
    per_template_info: list      = field(init=False, default_factory=list)

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def __post_init__(self):
        """Pre-compute the concatenated chain layout from unique seqs + cardinality."""
        self.chains = []
        for seq, card in zip(self.query_seqs_unique, self.query_seqs_cardinality):
            self.chains.extend([seq] * card)
        self.chain_lengths = [len(s) for s in self.chains]
        self.L_total       = sum(self.chain_lengths)
        self.offsets       = np.cumsum([0] + self.chain_lengths[:-1]).astype(int)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        template_dir:           "str | Path",
        query_seqs_unique:      list,
        query_seqs_cardinality: list,
        is_complex:             bool = False,
    ) -> "TemplateStore":
        """Construct a :class:`TemplateStore` by parsing all ``.cif`` files in a directory.

        Parameters
        ----------
        template_dir:
            Directory containing one or more mmCIF (``.cif``) template files.
        query_seqs_unique:
            List of unique chain sequences.
        query_seqs_cardinality:
            Copies of each unique chain in the complex.
        is_complex:
            Enable multi-chain template matching when *True*.

        Returns
        -------
        TemplateStore
            Fully populated store with ``features`` ready for injection.

        Raises
        ------
        ValueError
            If no ``.cif`` files are found in *template_dir*.
        """
        store     = cls(query_seqs_unique, query_seqs_cardinality, is_complex)
        cif_files = sorted(Path(template_dir).glob("*.cif"))
        N         = len(cif_files)
        n_chains  = len(store.chains)

        if N == 0:
            raise ValueError(f"No .cif files found in {template_dir}")

        all_atom_positions = np.zeros((N, store.L_total, 37, 3), dtype=np.float32)
        all_atom_mask      = np.zeros((N, store.L_total, 37),    dtype=np.float32)
        template_aatype    = np.full( (N, store.L_total), 20,    dtype=np.int32)
        domain_names       = []

        parser = MMCIFParser(QUIET=True)

        for i, cif_file in enumerate(cif_files):
            info = {
                "name":       cif_file.stem,
                "file":       cif_file,
                "chain_seqs": [""] * n_chains,
            }
            try:
                structure    = parser.get_structure("t", str(cif_file))
                model        = next(structure.get_models())
                mmcif_chains = list(model.get_chains())

                if not is_complex:
                    # Monomer: first chain only, always placed at offset 0.
                    seq = store._fill_chain(
                        chain          = mmcif_chains[0],
                        atom_positions = all_atom_positions[i],
                        atom_mask      = all_atom_mask[i],
                        aatype         = template_aatype[i],
                        offset         = 0,
                        length         = store.chain_lengths[0],
                    )
                    info["chain_seqs"][0] = seq

                else:
                    # Multimer: match each mmCIF chain to the best query slot
                    # by sequence identity.
                    used_query_slots = set()

                    for mmcif_chain in mmcif_chains:
                        tmpl_seq = cls._extract_sequence(mmcif_chain)
                        if not tmpl_seq:
                            continue

                        best_slot, best_score = cls._best_matching_chain(
                            tmpl_seq, store.chains, used_query_slots
                        )

                        if best_slot is None:
                            print(
                                f"[TemplateStore] {cif_file.name}: template chain "
                                f"{mmcif_chain.id!r} (len {len(tmpl_seq)}) "
                                f"could not be matched to any query chain — skipping"
                            )
                            continue

                        used_query_slots.add(best_slot)
                        offset = int(store.offsets[best_slot])
                        length = store.chain_lengths[best_slot]

                        seq = store._fill_chain(
                            chain          = mmcif_chain,
                            atom_positions = all_atom_positions[i],
                            atom_mask      = all_atom_mask[i],
                            aatype         = template_aatype[i],
                            offset         = offset,
                            length         = length,
                        )
                        info["chain_seqs"][best_slot] = seq

            except Exception as e:
                print(f"[TemplateStore] Warning: skipping {cif_file.name}: {e}")

            domain_names.append(cif_file.stem.encode())
            store.per_template_info.append(info)

        store.features = {
            "template_all_atom_positions": all_atom_positions,
            "template_all_atom_mask":      all_atom_mask,
            "template_aatype":             template_aatype,
            "template_domain_names":       np.array(domain_names),
            "template_sum_probs":          np.zeros((N, 1), dtype=np.float32),
        }
        return store

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_sequence(chain) -> str:
        """Extract the one-letter sequence from a Biopython chain.

        Parameters
        ----------
        chain:
            A :class:`Bio.PDB.Chain.Chain` object.

        Returns
        -------
        str
            One-letter amino-acid sequence; unknown residues map to ``"X"``.
        """
        residues = [r for r in chain.get_residues() if r.id[0] == " "]
        seq = [
            residue_constants.restype_3to1.get(r.get_resname().strip(), "X")
            for r in residues
        ]
        return "".join(seq)

    @staticmethod
    def _best_matching_chain(
        tmpl_seq:     str,
        query_chains: list,
        exclude:      set,
        min_identity: float = 0.30,
    ) -> tuple:
        """Match a template chain sequence to the closest available query chain slot.

        Parameters
        ----------
        tmpl_seq:
            One-letter sequence of the template chain.
        query_chains:
            List of unique query-chain sequences.
        exclude:
            Set of slot indices already assigned.
        min_identity:
            Minimum sequence identity required for a valid match.

        Returns
        -------
        tuple[int | None, float]
            ``(best_slot, identity)`` — ``best_slot`` is *None* if no chain
            meets the *min_identity* threshold.
        """
        best_slot   = None
        best_score  = 0.0
        best_lscore = 0.0

        for slot_idx, query_seq in enumerate(query_chains):
            if slot_idx in exclude:
                continue

            len_t = len(tmpl_seq)
            len_q = len(query_seq)
            if len_t == 0 or len_q == 0:
                continue

            min_len  = min(len_t, len_q)
            max_len  = max(len_t, len_q)
            matches  = sum(t == q for t, q in zip(tmpl_seq[:min_len], query_seq[:min_len]))
            identity = matches / max_len
            lscore   = 1.0 - abs(len_t - len_q) / max_len

            if identity > best_score or (
                identity == best_score and lscore > best_lscore
            ):
                best_score  = identity
                best_lscore = lscore
                best_slot   = slot_idx

        if best_score < min_identity:
            return None, 0.0

        return best_slot, best_score

    @staticmethod
    def _fill_chain(
        chain,
        atom_positions: np.ndarray,
        atom_mask:      np.ndarray,
        aatype:         np.ndarray,
        offset:         int,
        length:         int,
    ) -> str:
        """Populate per-residue arrays in-place for one chain.

        Parameters
        ----------
        chain:
            Biopython chain to read from.
        atom_positions:
            All-atom coordinate array to fill, shape ``(L_total, 37, 3)``.
        atom_mask:
            Atom presence mask to fill, shape ``(L_total, 37)``.
        aatype:
            Integer amino-acid type array to fill, shape ``(L_total,)``.
        offset:
            Residue index in the concatenated sequence where this chain starts.
        length:
            Maximum number of residues to process from this chain.

        Returns
        -------
        str
            One-letter sequence extracted from the mmCIF chain.
        """
        residues = [r for r in chain.get_residues() if r.id[0] == " "]
        seq = []

        for local_idx, residue in enumerate(residues):
            if local_idx >= length:
                break

            global_idx = offset + local_idx
            resname    = residue.get_resname().strip()
            one_letter = residue_constants.restype_3to1.get(resname, "X")
            seq.append(one_letter)
            aatype[global_idx] = residue_constants.restype_order.get(one_letter, 20)

            for atom in residue.get_atoms():
                atom_name = atom.get_name().strip()
                if atom_name in residue_constants.atom_order:
                    atom_idx = residue_constants.atom_order[atom_name]
                    atom_positions[global_idx, atom_idx] = atom.get_vector().get_array()
                    atom_mask[global_idx, atom_idx] = 1.0

        return "".join(seq)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def atom_positions(self) -> np.ndarray:
        """All-atom coordinates for every template, shape ``(N, L_total, 37, 3)``."""
        return self.features["template_all_atom_positions"]

    @property
    def atom_mask(self) -> np.ndarray:
        """Atom presence mask for every template, shape ``(N, L_total, 37)``."""
        return self.features["template_all_atom_mask"]

    @property
    def n_templates(self) -> int:
        """Number of templates currently stored."""
        return len(self.per_template_info)

    def chain_seq(self, tmpl: int, chain: int) -> str:
        """Return the one-letter sequence for *chain* of template *tmpl*.

        Parameters
        ----------
        tmpl:
            Template index (0-based).
        chain:
            Chain slot index (0-based).
        """
        return self.per_template_info[tmpl]["chain_seqs"][chain]

    def template_name(self, tmpl: int) -> str:
        """Return the stem of the source mmCIF file for template *tmpl*."""
        return self.per_template_info[tmpl]["name"]

    def slice_chain(self, tmpl: int, chain: int) -> tuple:
        """Return atom positions and mask sliced to the residue range of one chain.

        Parameters
        ----------
        tmpl:
            Template index (0-based).
        chain:
            Chain slot index (0-based).

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(positions, mask)`` with shapes ``(L_chain, 37, 3)`` and
            ``(L_chain, 37)`` respectively.
        """
        start = int(self.offsets[chain])
        end   = start + self.chain_lengths[chain]
        return (
            self.atom_positions[tmpl, start:end],
            self.atom_mask[tmpl, start:end],
        )

    # ------------------------------------------------------------------
    # Integration with ColabFold input features
    # ------------------------------------------------------------------

    def inject_into(self, input_features: dict) -> dict:
        """Replace template keys in *input_features* with this store's arrays.

        Call this to make the model use your custom templates instead of
        whatever ``generate_input_feature`` produced.  Modifies
        *input_features* in-place and returns it.

        Parameters
        ----------
        input_features:
            ColabFold/AlphaFold input-feature dictionary.

        Returns
        -------
        dict
            The same dictionary with template features replaced.
        """
        for key in [
            "template_all_atom_positions",
            "template_all_atom_mask",
            "template_aatype",
            "template_domain_names",
            "template_sum_probs",
        ]:
            if key in self.features:
                input_features[key] = self.features[key]
        return input_features

    def suppress_in(self, input_features: dict) -> dict:
        """Zero out template keys so the model ignores pipeline templates.

        The store still holds the real data for inspection.  Modifies
        *input_features* in-place and returns it.

        Parameters
        ----------
        input_features:
            ColabFold/AlphaFold input-feature dictionary.

        Returns
        -------
        dict
            The same dictionary with template features zeroed.
        """
        input_features["template_all_atom_mask"][:] = 0
        input_features["template_all_atom_positions"][:] = 0
        if "template_pseudo_beta_mask" in input_features:
            input_features["template_pseudo_beta_mask"][:] = 0
        if "template_aatype" in input_features:
            input_features["template_aatype"][:] = 20
        return input_features

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self.n_templates

    def __repr__(self) -> str:
        names = [info["name"] for info in self.per_template_info]
        return (
            f"TemplateStore("
            f"n_templates={self.n_templates}, "
            f"L_total={self.L_total}, "
            f"chains={len(self.chains)}, "
            f"templates={names})"
        )
