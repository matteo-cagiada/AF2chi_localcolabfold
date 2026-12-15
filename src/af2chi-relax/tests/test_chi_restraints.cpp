// Host-only check of chi_restraints.h (no GPU, no CUDA toolkit): builds omm's amber99sb System for a complete
// structure (heavy atoms, OXT and hydrogens - a relaxed PDB), adds AF2chi's chi restraints for the targets given, and
// writes their energy and forces, for check_chi_restraints.py to compare with AF2chi's OpenMM restraints.
//
//   c++ -std=c++17 -O2 -DOMM_RELAX_THROW -I.. -o test_chi_restraints test_chi_restraints.cpp
//   ./test_chi_restraints <complete.pdb> <targets.txt> <out.txt>      targets: one line per residue, "chi1 chi2" (rad, nan)
//   ./test_chi_restraints --errors <complete.pdb>                     the refusals (exit 0 when each one is raised)
#include "chi_restraints.h"
#include <fstream>
#include <iostream>
#include <iterator>

using namespace omm_relax;

static std::string readFile(const char* p) {
    std::ifstream f(p); if (!f) { std::cerr << "cannot read " << p << "\n"; std::exit(2); }
    return std::string((std::istreambuf_iterator<char>(f)), {});
}
static int residues(const Structure& s) { int n = 0; for (const auto& ch : s.chains) n += ch.size(); return n; }

static int errors(const Structure& s) {
    int failed = 0;
    auto expect = [&](const char* what, auto body) {
        try { body(); std::cerr << "FAIL: no error for " << what << "\n"; failed++; }
        catch (const std::runtime_error& e) { std::cout << "ok: " << what << ": " << e.what() << "\n"; }
    };
    const int n = residues(s);
    // a chi1 target on a glycine (no chi1 defined)
    int gly = -1, r = 0; for (const auto& ch : s.chains) for (const Residue& R : ch) { if (R.name == "GLY" && gly < 0) gly = r; r++; }
    if (gly >= 0) expect("chi1 on GLY", [&] {
        std::vector<std::array<double, 2>> t(n, {NAN, NAN}); t[gly][0] = 1.0;
        System S = buildSystem(s); af2chi::addChiRestraints(S, s, af2chi::ChiTargets(s, t), 1e4);
    });
    // a chi2 target on a leucine missing CD1, the chi's last atom
    Structure m = s; std::vector<std::array<double, 2>> tm(n, {NAN, NAN}); bool leu = false; r = 0;
    for (auto& ch : m.chains) for (Residue& R : ch) { if (!leu && R.name == "LEU") { R.atoms.erase(R.atoms.begin() + R.find("CD1")); tm[r][1] = 1.0; leu = true; } r++; }
    if (leu) expect("missing atom", [&] { System S = buildSystem(s); af2chi::addChiRestraints(S, m, af2chi::ChiTargets(m, tm), 1e4); });
    // targets for the wrong number of residues
    expect("residue count", [&] { af2chi::ChiTargets(s, std::vector<std::array<double, 2>>(n + 1, {NAN, NAN})); });
    return failed;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--errors") return errors(readPdb(readFile(argv[2]))) ? 1 : 0;
    if (argc != 4) { std::cerr << "usage: test_chi_restraints <complete.pdb> <targets.txt> <out.txt> | --errors <complete.pdb>\n"; return 2; }
    const Structure s = readPdb(readFile(argv[1]));
    std::vector<std::array<double, 2>> t; {
        std::ifstream f(argv[2]); std::string a, b;
        while (f >> a >> b) t.push_back({std::stod(a), std::stod(b)});   // (stod reads "nan")
    }
    System S = buildSystem(s);
    const size_t before = S.torsions.size();
    const int added = af2chi::addChiRestraints(S, s, af2chi::ChiTargets(s, t), 10000.0);
    std::vector<double> f(3 * S.n, 0.0); double E = 0;
    for (size_t k = before; k < S.torsions.size(); k++) {
        const Torsion& q = S.torsions[k];
        E += torsionTerm(S.x.data(), q.i, q.j, q.l, q.m, q.per, q.phase, q.k, f.data());
    }
    std::ofstream o(argv[3]); o.precision(12);
    o << S.n << " " << added << " " << E << "\n";
    for (size_t k = before; k < S.torsions.size(); k++) { const Torsion& q = S.torsions[k]; o << "T " << q.i << " " << q.j << " " << q.l << " " << q.m << " " << q.phase << "\n"; }
    for (int i = 0; i < S.n; i++) o << "F " << f[3 * i] << " " << f[3 * i + 1] << " " << f[3 * i + 2] << "\n";
    std::cout << "atoms " << S.n << ", restraints " << added << ", energy " << E << " kJ/mol\n";
    return 0;
}
