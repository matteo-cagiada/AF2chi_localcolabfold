"""af2chi_relax.cu's relaxWithChi must be omm/relax's relaxProtein (omm_relax/pipeline.h) plus the chi restraints.

Run after updating the vendored omm_relax/ copy: it prints the code differences (comments, blank lines and the stage
timers - `t = now();`, `T.<stage> += now() - t;` - ignored) and fails if there is any other than the four marked lines.

    python check_pipeline_copy.py
"""
import difflib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
EXPECTED = {"+restraints = 0;", "+restraints = addChiRestraints(S, clean, targets, kChi);",
            '+if (st.status == LBFGSERR_NOTFINITE) fail("an energy or a force is not finite, the minimizer stopped (pass " + std::to_string(iter + 1) + ")");',
            '+if (!std::isfinite(out.efinal)) fail("the energy is not finite after minimizing (pass " + std::to_string(iter + 1) + ")");'}


def body(src, signature):
    i = src.index(signature)
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        depth += src[k] == "{"
        depth -= src[k] == "}"
        if depth == 0:
            return src[j:k + 1]
    raise ValueError(signature)


TIMER = re.compile(r"(\bdouble )?\bt = now\(\);\s*|\bT\.\w+ \+= now\(\) - t;\s*")


def code_lines(text):
    out = []
    for line in text.splitlines():
        line = TIMER.sub("", re.sub(r"\s*//.*$", "", line)).strip()
        if line:
            out.append(line)
    return out


upstream = body((HERE / "omm_relax/pipeline.h").read_text(), "inline RelaxResult relaxProtein")
ours = body((HERE / "af2chi_relax.cu").read_text(), "inline RelaxResult relaxWithChi")
diff = [l for l in difflib.unified_diff(code_lines(upstream), code_lines(ours), lineterm="", n=0)
        if l[:1] in "+-" and not l.startswith(("+++", "---"))]
for l in diff:
    print(l)
unexpected = [l for l in diff if l not in EXPECTED]
print("ok: relaxWithChi is relaxProtein plus the chi restraints and the two non-finite checks" if not unexpected else f"FAIL: {len(unexpected)} unexpected difference(s)")
sys.exit(1 if unexpected else 0)
