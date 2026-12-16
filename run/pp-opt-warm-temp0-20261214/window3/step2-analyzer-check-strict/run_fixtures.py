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

for row in rows:
    print("%-14s want=%-10s/%d got=%-10s/%d %s" % row)
print("failures", bad)
sys.exit(1 if bad else 0)
