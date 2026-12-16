import json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
W3 = ROOT.parent
STRICT = W3 / "analyze_step2_strict.py"
FX = ROOT / "fixtures"

EXPECT = {
    "fx_identical": ("identical", 0),
    "fx_ambiguous": ("ambiguous", 0),
    "fx_collision_g": ("ambiguous", 0),
    "fx_claimdiff": ("identical", 0),
    "fx_zero_collision": ("ambiguous", 0),
    "fx_first_differ": ("mismatch", 0),
    "fx_missing": ("invalid", 3),
    "fx_badbin": ("invalid", 2),
    "fx_record2": ("invalid", 2),
    "fx_misaligned": ("invalid", 2),
    "fx_cut": ("invalid", 2),
}

rows = []
bad = 0
for name, (cls, code) in EXPECT.items():
    out = ROOT / ("report_%s.json" % name)
    r = subprocess.run([sys.executable, str(STRICT), "--attempt-dir", str(FX / name),
                        "--out", str(out)], capture_output=True, text=True)
    d = json.loads(out.read_text())
    ok = (d["class"] == cls and r.returncode == code)
    if not ok:
        bad += 1
    rows.append((name, cls, code, d["class"], r.returncode, "OK" if ok else "FAIL"))

# Decision D1 lock: a G difference made only of one-sided 8383 pairs is a
# collision, not an informative mismatch, so it cannot drive an arm to mismatch.
def primary_pair(name):
    d = json.loads((ROOT / ("report_%s.json" % name)).read_text())
    return d, d["gdn_pairwise_informative"]["warm_repeat_1_vs_warm_repeat_2"]

d_zero, gp_zero = primary_pair("fx_zero_collision")
d_g, gp_g = primary_pair("fx_collision_g")
d_ok, gp_ok = primary_pair("fx_identical")
d1 = (d_zero["class"] == "ambiguous"
      and d_zero["verdict"]["selected_row"] == 5
      and gp_zero["informative_mismatch_count"] == 0
      and gp_zero["zero_state_collision_flagged"] == 1
      and (gp_zero["first_collision"] or {}).get("a") == "8383"
      and d_g["class"] == "ambiguous"
      and gp_g["informative_mismatch_count"] == 1
      and gp_g["zero_state_collision_flagged"] == 0
      and d_ok["class"] == "identical"
      and gp_ok["informative_mismatch_count"] == 0
      and gp_ok["zero_state_collision_flagged"] == 0)
print("d1_zero_state_collision_not_informative", "OK" if d1 else "FAIL")
if not d1:
    bad += 1

for row in rows:
    print("%-14s want=%-10s/%d got=%-10s/%d %s" % row)
print("failures", bad)
sys.exit(1 if bad else 0)
