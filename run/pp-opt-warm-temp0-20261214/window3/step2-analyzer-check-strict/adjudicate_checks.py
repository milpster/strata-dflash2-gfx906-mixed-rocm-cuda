import json, os, sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
W3 = ROOT.parent
sys.path.insert(0, str(W3))
import analyze_step2_strict as S

SAVED = W3 / "boundary_capture_staged_engine_draft_on_2/helper_mt_min_cpu0_retry"
rows = []
bad = 0

def run(name, outcome, want, expect_file=True):
    global bad
    cls = S.adjudicate(outcome)
    ev = outcome.get("step2_out")
    file_ok = (Path(ev).exists() if (expect_file and ev) else True)
    ok = (cls == want and file_ok)
    if not ok:
        bad += 1
    rows.append((name, want, cls, "file_ok" if file_ok else "NO_FILE", "OK" if ok else "FAIL"))

saved_ev = ROOT / "adjudicate_saved.json"
before = sorted(p.name for p in (SAVED / "records").iterdir())
run("saved_baseline", {"variant": "helper_mt_min_cpu0", "dir": str(SAVED),
                       "step2_out": str(saved_ev)}, "mismatch")
after = sorted(p.name for p in (SAVED / "records").iterdir())
print("saved_dir_untouched:", before == after, ("ADDED:" + str(set(after) - set(before))) if before != after else "")

run("fx_identical", {"variant": "v", "dir": str(ROOT / "fixtures/fx_identical"),
                      "step2_out": str(ROOT / "adjudicate_fx_identical.json")}, "identical")
run("fx_ambiguous", {"variant": "v", "dir": str(ROOT / "fixtures/fx_ambiguous"),
                      "step2_out": str(ROOT / "adjudicate_fx_ambiguous.json")}, "ambiguous")
run("fx_missing", {"variant": "v", "dir": str(ROOT / "fixtures/fx_missing"),
                    "step2_out": str(ROOT / "adjudicate_fx_missing.json")}, "invalid")
run("no_dir", {"variant": "v", "step2_out": str(ROOT / "adjudicate_nodir.json")}, "invalid")

cwd_records = (Path.cwd() / "records").exists()
print("cwd_records_created:", cwd_records)

for name, want, cls, fo, st in rows:
    print("%-14s want=%-10s got=%-10s %s %s" % (name, want, cls, fo, st))

d = json.loads((ROOT / "report_fx_claimdiff.json").read_text())
c1 = d["claims"]["chunk1"]["pairs"]["warm_repeat_1_vs_warm_repeat_2"]
print("claimdiff layer0", c1["layer0"]["status"], "layer1", c1["layer1"]["status"],
      "layer2", c1["layer2"]["status"])
l1 = c1["layer1"]["diffs"]
print("claimdiff layer1 fields", [x["field"] for x in l1])
cand = [x for x in l1 if x["field"] == "cand"][0]
print("cand only_in_b", cand["only_in_b"], "changed", [x["expert"] for x in cand["changed"]])
cc = d["claims"]["tok_cross_check"]
print("tok_cross_check warm_repeat_2", cc["warm_repeat_2"])

e = json.loads((ROOT / "report_fx_collision_g.json").read_text())
gp = e["gdn_pairwise_informative"]["warm_repeat_1_vs_warm_repeat_2"]
print("collision mismatches", gp["informative_mismatch_count"], "flagged", gp["zero_state_collision_flagged"],
      "first", gp["first_mismatch"])

ds = json.loads((ROOT / "adjudicate_saved.json").read_text())
print("saved evidence payload class", ds["verdict"]["class"], "keys", sorted(ds.keys()))
print("failures", bad, "cwd_records", cwd_records)
sys.exit(1 if bad else 0)
