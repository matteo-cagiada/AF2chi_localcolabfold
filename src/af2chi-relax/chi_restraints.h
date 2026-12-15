// AF2chi: the side-chain torsion restraints AF2chi adds to AlphaFold's amber relax (the Python/OpenMM version is
// colabfold/amber_minimize.py, _add_dihedral_restraints): for every restrained chi, a periodic torsion
//     E = k (1 + cos(phi - (chi + pi))) = k (1 - cos(phi - chi)),   n = 1, k = 10000 kJ/mol,
// on the chi's four atoms, with chi the sampled target. omm/relax's torsion term (relax.h torsionTerm,
// relax_gpu.cuh termTorsion) is OpenMM's PeriodicTorsionForce (k (1 + cos(n phi - phase)), the IUPAC dihedral), so the
// restraints are appended to System::torsions and need no kernel of their own.
//
// Host-only: depends on relax.h's Structure and System, nothing on the GPU (test_chi_restraints.cpp builds it with a
// plain C++ compiler).
#pragma once
#include "omm_relax/relax.h"
#include <array>
#include <cmath>
#include <map>

namespace af2chi {

using omm_relax::Residue;
using omm_relax::Structure;
using omm_relax::System;
using omm_relax::fail;

// the four atoms of each chi, as AF2chi's _get_chi_dihedral_atoms has them (chi3/chi4 kept for completeness)
struct ChiDef { const char* res; int chi; const char* at[4]; };
inline const ChiDef* findChi(const std::string& res, int chi) {
    static const ChiDef defs[] = {
        {"VAL", 1, {"N", "CA", "CB", "CG1"}},
        {"LEU", 1, {"N", "CA", "CB", "CG"}}, {"LEU", 2, {"CA", "CB", "CG", "CD1"}},
        {"ILE", 1, {"N", "CA", "CB", "CG1"}}, {"ILE", 2, {"CA", "CB", "CG1", "CD1"}},
        {"THR", 1, {"N", "CA", "CB", "OG1"}},
        {"SER", 1, {"N", "CA", "CB", "OG"}},
        {"MET", 1, {"N", "CA", "CB", "CG"}}, {"MET", 2, {"CA", "CB", "CG", "SD"}}, {"MET", 3, {"CB", "CG", "SD", "CE"}},
        {"CYS", 1, {"N", "CA", "CB", "SG"}},
        {"PRO", 1, {"N", "CA", "CB", "CG"}}, {"PRO", 2, {"CA", "CB", "CG", "CD"}},
        {"PHE", 1, {"N", "CA", "CB", "CG"}}, {"PHE", 2, {"CA", "CB", "CG", "CD1"}},
        {"TYR", 1, {"N", "CA", "CB", "CG"}}, {"TYR", 2, {"CA", "CB", "CG", "CD1"}},
        {"TRP", 1, {"N", "CA", "CB", "CG"}}, {"TRP", 2, {"CA", "CB", "CG", "CD1"}},
        {"HIS", 1, {"N", "CA", "CB", "CG"}}, {"HIS", 2, {"CA", "CB", "CG", "ND1"}},
        {"LYS", 1, {"N", "CA", "CB", "CG"}}, {"LYS", 2, {"CA", "CB", "CG", "CD"}}, {"LYS", 3, {"CB", "CG", "CD", "CE"}}, {"LYS", 4, {"CG", "CD", "CE", "NZ"}},
        {"ARG", 1, {"N", "CA", "CB", "CG"}}, {"ARG", 2, {"CA", "CB", "CG", "CD"}}, {"ARG", 3, {"CB", "CG", "CD", "NE"}}, {"ARG", 4, {"CG", "CD", "NE", "CZ"}},
        {"ASP", 1, {"N", "CA", "CB", "CG"}}, {"ASP", 2, {"CA", "CB", "CG", "OD1"}},
        {"GLU", 1, {"N", "CA", "CB", "CG"}}, {"GLU", 2, {"CA", "CB", "CG", "CD"}}, {"GLU", 3, {"CB", "CG", "CD", "OE1"}},
        {"ASN", 1, {"N", "CA", "CB", "CG"}}, {"ASN", 2, {"CA", "CB", "CG", "OD1"}},
        {"GLN", 1, {"N", "CA", "CB", "CG"}}, {"GLN", 2, {"CA", "CB", "CG", "CD"}}, {"GLN", 3, {"CB", "CG", "CD", "OE1"}},
    };
    for (const ChiDef& d : defs) if (res == d.res && chi == d.chi) return &d;
    return nullptr;
}

// Targets per residue of the structure handed to the relax (the prediction, before cleaning), in its order:
// targets[r][c] is chi(c+1) of residue r in radians, NaN for no restraint. The cleaning keeps each residue's chain
// and id (it can drop a one-residue chain, and adds OXT and hydrogens), so the cleaned residues are matched to the
// targets by (chain, id); if those are not unique in the input, by position, which then must agree in count.
class ChiTargets {
  public:
    ChiTargets() = default;
    ChiTargets(const Structure& input, std::vector<std::array<double, 2>> targets) : targets_(std::move(targets)) {
        int r = 0;
        for (const auto& ch : input.chains) for (const Residue& R : ch) {
            if (!byKey_.emplace(key(R), r).second) unique_ = false;
            r++;
        }
        if ((size_t)r != targets_.size())
            fail("chi targets for " + std::to_string(targets_.size()) + " residues, the structure has " + std::to_string(r));
    }
    bool empty() const { return targets_.empty(); }
    size_t size() const { return targets_.size(); }
    // the targets of the cleaned residue R, the flat-th residue of the cleaned structure; nullptr if it has none
    const std::array<double, 2>* of(const Residue& R, int flat, size_t cleanedCount) const {
        if (targets_.empty()) return nullptr;
        if (unique_) { auto it = byKey_.find(key(R)); return it == byKey_.end() ? nullptr : &targets_[it->second]; }
        if (cleanedCount != targets_.size()) fail("chi targets: residue (chain, id) pairs repeat and the cleaning changed the residue count");
        return &targets_[flat];
    }

  private:
    static std::pair<std::string, std::string> key(const Residue& R) { return {R.chain, R.id}; }
    std::vector<std::array<double, 2>> targets_;
    std::map<std::pair<std::string, std::string>, int> byKey_;
    bool unique_ = true;
};

// Appends the chi1/chi2 restraints to S, the System buildSystem made from `clean` (its atoms in clean's order).
// Returns how many it added. A target on a residue type or chi without a definition, or on a residue missing one of
// the chi's atoms, is an error, as AF2chi's OpenMM version raises on it.
inline int addChiRestraints(System& S, const Structure& clean, const ChiTargets& targets, double kChi /* kJ/mol */) {
    if (targets.empty()) return 0;
    size_t count = 0; for (const auto& ch : clean.chains) count += ch.size();
    int base = 0, flat = 0, added = 0;
    for (const auto& ch : clean.chains) for (const Residue& R : ch) {
        if (const std::array<double, 2>* t = targets.of(R, flat, count)) {
            for (int c = 0; c < 2; c++) {
                const double chi = (*t)[c];
                if (std::isnan(chi)) continue;
                const ChiDef* d = findChi(R.name, c + 1);
                if (!d) fail("no chi" + std::to_string(c + 1) + " defined for residue " + R.name + " " + R.id + " chain " + R.chain);
                int ix[4];
                for (int k = 0; k < 4; k++) {
                    const int a = R.find(d->at[k]);
                    if (a < 0) fail("residue " + R.name + " " + R.id + " chain " + R.chain + " has no atom " + d->at[k] + " for its chi" + std::to_string(c + 1));
                    ix[k] = base + a;
                }
                S.torsions.push_back({ix[0], ix[1], ix[2], ix[3], 1, chi + M_PI, kChi});
                added++;
            }
        }
        base += R.atoms.size(); flat++;
    }
    if (base != S.n) fail("chi restraints: the System has " + std::to_string(S.n) + " atoms, the structure " + std::to_string(base));
    return added;
}

}  // namespace af2chi
