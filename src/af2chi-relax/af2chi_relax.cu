// libaf2chi_relax.so: AF2chi's side-chain relax natively on the GPU, for colabfold/relax_native.py (ctypes).
//
// It is colabfold-cuda's omm/relax (vendored in omm_relax/, see VENDOR.md) - AlphaFold 2's amber relax as
// alphafold.relax.AmberRelaxation runs it: PDBFixer's cleaning and Modeller's hydrogens, amber99sb in vacuum with no
// cutoff, HBonds constraints, heavy atoms restrained to their cleaned positions, L-BFGS, and up to max_outer passes
// that release the residues still violating - with AF2chi's chi1/chi2 torsion restraints (chi_restraints.h) added to
// every pass's System, as colabfold/amber_minimize.py adds them to every OpenMM System it builds.
//
// Build: build.sh (nvcc). Errors raise in Python (OMM_RELAX_THROW: omm's fail() throws, caught at this C API).
#define OMM_RELAX_THROW
#include "omm_relax/pipeline.h"
#include "omm_relax/lbfgs/lbfgs.cpp"   // (liblbfgs, MIT: one unit with the relax, as omm's relax_lib.cu has it)
#include "chi_restraints.h"
#include <chrono>
#include <cstring>

#define AF2CHI_RELAX_VERSION "af2chi-relax 3 (colabfold-cuda omm/relax 704870d)"   // (3: fails when an energy or a force is not finite)

namespace af2chi {
using namespace omm_relax;

// where one call's time goes (seconds), for af2chi_relax_timings
struct StageTimes { double read = 0, clean = 0, system = 0, gpuSetup = 0, minimize = 0, violations = 0, write = 0, total = 0; };
inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// omm_relax::relaxProtein (omm_relax/pipeline.h) with these additions, marked below: each pass's System gets the chi
// restraints before it goes to the GPU, and a pass fails if the minimizer stopped on an energy or a force that is not
// finite, or if it ends with a non-finite energy. Keep the rest in step with pipeline.h when the vendored copy is
// updated (tests/check_pipeline_copy.py).
// (AF2chi also adds the stage timers, T)
inline RelaxResult relaxWithChi(const Structure& prediction, const RelaxOptions& opt, const ChiTargets& targets, double kChi, int& restraints, StageTimes& T) {
    for (const auto& ch : prediction.chains) for (const Residue& R : ch) if (R.atoms.empty()) fail("residue " + R.name + " " + R.id + " has no atoms: AlphaFold's relax takes only well-defined residues");
    std::vector<double> bres; for (const auto& ch : prediction.chains) for (const Residue& R : ch) { const int k = R.find("CA"); bres.push_back(k >= 0 ? R.atoms[k].bfactor : R.atoms[0].bfactor); }
    RelaxResult out; CleanInfo ci;
    double t = now();
    Structure clean = cleanProtein(prediction, opt.seed, ci);
    T.clean += now() - t;
    std::set<int> exclude;
    double violations = 1e30; unsigned seed = opt.seed;
    const double kR = opt.stiffness * 4.184 * 100, tol = opt.tolerance;   // kJ/mol/nm^2, kJ/mol/nm
    restraints = 0;
    for (int iter = 0; violations > 0 && iter < opt.maxOuter; iter++) {
        t = now();
        System S = buildSystem(clean);
        restraints = addChiRestraints(S, clean, targets, kChi);   // AF2chi: the chi1/chi2 restraints
        std::vector<char> rs(S.n); for (int i = 0; i < S.n; i++) rs[i] = S.heavy[i] && !exclude.count(S.resOf[i]);
        T.system += now() - t; t = now();
        GpuSystem G; G.setup(S, rs, S.x, kR);
        std::vector<double> x = S.x, f(3 * S.n);
        out.einit = G.evaluate(x.data(), f.data()) / 4.184;
        T.gpuSetup += now() - t; t = now();
        MinimizeStats st; minimize(S, G, x, tol, opt.maxIterations, st); out.evaluations += st.evaluations;
        if (st.status == LBFGSERR_NOTFINITE) fail("an energy or a force is not finite, the minimizer stopped (pass " + std::to_string(iter + 1) + ")");   // AF2chi: else the start comes back as a success
        out.efinal = G.evaluate(x.data(), f.data()) / 4.184;
        if (!std::isfinite(out.efinal)) fail("the energy is not finite after minimizing (pass " + std::to_string(iter + 1) + ")");   // AF2chi: else NaN coordinates come back as a success
        T.minimize += now() - t; t = now();
        double r2 = 0; for (int i = 0; i < 3 * S.n; i++) r2 += (x[i] - S.x[i]) * (x[i] - S.x[i]); out.rmsd = std::sqrt(r2 / S.n) * 10;
        Structure minimized = clean; { int k = 0; for (auto& ch : minimized.chains) for (auto& R : ch) for (auto& a : R.atoms) { for (int m = 0; m < 3; m++) a.x[m] = x[3 * k + m]; k++; } }
        roundPdb(minimized);
        out.relaxed = minimized; out.passes = iter + 1;
        Structure prot = heavyOnly(minimized);
        ViolationReport v = findViolations(prot);
        out.violations = v.perResidue; out.violatingResidues = v.residues; violations = v.fraction;
        for (size_t r = 0; r < v.perResidue.size(); r++) if (v.perResidue[r]) exclude.insert(r);
        out.excluded = exclude.size();
        T.violations += now() - t;
        if (violations > 0 && iter + 1 < opt.maxOuter) { t = now(); CleanInfo c2; clean = cleanProtein(prot, ++seed, c2); T.clean += now() - t; }
    }
    { int r = 0; for (auto& ch : out.relaxed.chains) for (auto& R : ch) { for (auto& a : R.atoms) a.bfactor = bres[r]; r++; } }
    return out;
}

}  // namespace af2chi

namespace {
thread_local std::string lastError;
thread_local af2chi::StageTimes lastTimes;
}

extern "C" {

const char* af2chi_relax_version() { return AF2CHI_RELAX_VERSION; }
const char* af2chi_relax_last_error() { return lastError.c_str(); }

// CUDA devices this process sees; -1 when the CUDA runtime cannot be used (the message in af2chi_relax_last_error)
int af2chi_relax_device_count() {
    int n = 0; const cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess) { lastError = std::string("CUDA: ") + cudaGetErrorString(e); return -1; }
    return n;
}

// Relaxes one predicted structure.
//   pdb            the prediction as PDB text (heavy atoms, as alphafold.common.protein.to_pdb writes it)
//   n_res, chi     n_res x 2 doubles, row-major: chi1 and chi2 of each residue in the PDB's residue order, radians,
//                  NaN for no restraint; chi = NULL for no chi restraints (AlphaFold's own relax)
//   stiffness      heavy-atom restraint, kcal/mol/A^2 (AlphaFold 10; AF2chi's --relax-stiffness, default 0.5)
//   tolerance      the minimizer's, kJ/mol/nm (AlphaFold's 2.39 kcal/mol/nm = 9.99976)
//   max_outer      passes at most (3); max_iterations: L-BFGS iterations a pass, 0 none
//   k_chi          the chi restraints' k, kJ/mol (AF2chi 10000)
//   seed           seeds the hydrogens' random tilt
//   stats          8 doubles out: initial and final energy (kcal/mol, the last pass's), RMSD of the last pass (A, all
//                  atoms), passes, energy evaluations, residues with violations, residues excluded, chi restraints
//   out            the relaxed PDB text, hydrogens included (free with af2chi_relax_free)
// Returns 0, or 1 with the reason in af2chi_relax_last_error.
int af2chi_relax(const char* pdb, int n_res, const double* chi, double stiffness, double tolerance, int max_outer,
                 int max_iterations, double k_chi, unsigned seed, double* stats, char** out) {
    using namespace af2chi;
    if (out) *out = nullptr;
    const double t0 = now();
    StageTimes T;
    try {
        if (!pdb || !out || !stats) fail("af2chi_relax: pdb, stats and out are required");
        const Structure prediction = readPdb(pdb);
        ChiTargets targets;
        if (chi) {
            if (n_res < 0) fail("af2chi_relax: negative n_res");
            std::vector<std::array<double, 2>> t(n_res);
            for (int r = 0; r < n_res; r++) t[r] = {chi[2 * r], chi[2 * r + 1]};
            targets = ChiTargets(prediction, std::move(t));
        }
        RelaxOptions o; o.stiffness = stiffness; o.tolerance = tolerance; o.maxOuter = max_outer; o.maxIterations = max_iterations; o.seed = seed;
        int restraints = 0;
        T.read = now() - t0;
        const RelaxResult r = relaxWithChi(prediction, o, targets, k_chi, restraints, T);
        double t = now();
        const std::string text = writePdb(r.relaxed);
        T.write = now() - t;
        char* buf = static_cast<char*>(std::malloc(text.size() + 1));
        if (!buf) fail("af2chi_relax: out of host memory");
        std::memcpy(buf, text.c_str(), text.size() + 1);
        const double s[8] = {r.einit, r.efinal, r.rmsd, (double)r.passes, (double)r.evaluations, (double)r.violatingResidues, (double)r.excluded, (double)restraints};
        std::memcpy(stats, s, sizeof s);
        *out = buf;
        lastError.clear();
        T.total = now() - t0;
        lastTimes = T;
        return 0;
    } catch (const std::exception& e) {
        lastError = e.what();
    } catch (...) {
        lastError = "af2chi_relax: unknown error";
    }
    cudaGetLastError();   // (a failed launch leaves the error sticky for the next call otherwise)
    return 1;
}

void af2chi_relax_free(char* p) { std::free(p); }

// Seconds the last successful af2chi_relax call on this thread spent: reading the PDB and targets, cleaning and
// hydrogens (every pass), building the force field and restraints, GPU set-up (buffers, graph, first evaluation),
// minimizing, the violation check, writing the PDB, and in all. Writes min(n, 8) of them; returns 8.
int af2chi_relax_timings(double* out, int n) {
    const af2chi::StageTimes& T = lastTimes;
    const double v[8] = {T.read, T.clean, T.system, T.gpuSetup, T.minimize, T.violations, T.write, T.total};
    for (int i = 0; i < n && i < 8; i++) out[i] = v[i];
    return 8;
}

}  // extern "C"
