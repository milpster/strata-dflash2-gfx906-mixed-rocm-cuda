#!/usr/bin/env python3
"""test_gate_legs.py - CPU-only test of the gate window's machinery. No boot, no GPU, no :8009.

It tests what can be tested without a GPU:
  1. the arm configs: F1 and F2 are the basis A1.json with exactly one argument pair added, and
     their .env is byte-identical to A1's (so no knob moves besides the argument);
  2. gate_leg_metrics.py: the per-leg read, on SYNTHETIC records whose elog slices are written by
     this test - the prompt-summary regex, the raw-offset windowing, and every memory field;
  3. gate_summarize.py: the verdict in all four branches (pass, sha-fail, speed-fail, incomplete),
     with the gate's own numbers asserted, so the reading rule cannot drift;
  4. the gate runner's dry run: six legs, six distinct keys, the exact boot command per leg, and
     the ABSENCE of every dump/trace/route-stats key the oracle excluded.

The dry run is invoked with its quiet check stubbed (prod is live on :8009), exactly as the
rehearsal does: a sed of the qcode line, nothing else.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/srcds/Strata")
BASIS = ROOT / "bench/fault-va/out/castagna-ab-window-2026-12-03/configs/A1.json"
F1 = HERE / "configs/F1-adapt100000.json"
F2 = HERE / "configs/A1-adapt0.json"
METRICS = HERE / "gate_leg_metrics.py"
SUMMARIZE = HERE / "gate_summarize.py"
GATE = HERE / "gate_legs.sh"
RUNNER = HERE / "run_withinboot_repeat.sh"
PY = sys.executable

FAILS = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}{('  -> ' + str(detail)) if detail and not cond else ''}")
    if not cond:
        FAILS.append(name)


def jq(path):
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------- 1. the arm configs
def test_configs():
    basis = jq(BASIS)
    f1, f2 = jq(F1), jq(F2)
    check("F1 .args == A1 .args + [--adapt-every, 100000]",
          f1["args"] == basis["args"] + ["--adapt-every", "100000"],
          f1["args"][len(basis["args"]):])
    check("F2 .args == A1 .args + [--adapt-every, 0]",
          f2["args"] == basis["args"] + ["--adapt-every", "0"],
          f2["args"][len(basis["args"]):])
    check("F1 .env is byte-identical to A1 .env", f1["env"] == basis["env"])
    check("F2 .env is byte-identical to A1 .env", f2["env"] == basis["env"])
    # the rest of the document must not move either: only .args differs
    rest_f1 = {k: v for k, v in f1.items() if k != "args"}
    rest_b = {k: v for k, v in basis.items() if k != "args"}
    check("F1 differs from A1 only in .args", rest_f1 == rest_b)
    check("F2 differs from A1 only in .args", {k: v for k, v in f2.items() if k != "args"} == rest_b)
    check("no dump/trace key in F1", not ({"STRATA_LOGITS_DUMP", "STRATA_SPEC_TRACE",
                                          "STRATA_DUMP_FIRST_LOGITS", "STRATA_ROUTE_STATS"} & set(f1["env"])))
    check("no dump/trace key in F2", not ({"STRATA_LOGITS_DUMP", "STRATA_SPEC_TRACE",
                                          "STRATA_DUMP_FIRST_LOGITS", "STRATA_ROUTE_STATS"} & set(f2["env"])))


# ---------------------------------------------------------------- 2. the per-leg read
SUMMARY = ("strata serve: prompt 119919 tokens = 0 reused + 119919 read in 231285 ms (518.5 tok/s), "
           "526 generated in 15940 ms (33.0 tok/s), drafts accepted 346 of 518, 6 checkpoints helper=reqs=1\n")


def write_leg(td: Path, arm: str, gen_tps: float, sha: str, mem: dict) -> Path:
    """A synthetic leg record + elog with two requests, shaped like ab9_driver.py's output."""
    elog = td / f"{arm}-engine.log"
    # request 0: the summary above with this leg's own gen_tps; request 1: a warm send
    line0 = SUMMARY.replace("(33.0 tok/s)", f"({gen_tps} tok/s)")
    line1 = SUMMARY.replace("(33.0 tok/s)", "(33.9 tok/s)").replace("119919 read", "5 read")
    body0 = ("\x00prefill timing: chunk 1 tokens 16384\n" + line0).encode()
    body1 = ("\x00prefill timing: chunk 1 tokens 16384\n" + line1).encode()
    with open(elog, "wb") as f:
        f.write(b"boot preamble\n")
        s0 = f.tell()
        f.write(body0)
        e0 = f.tell()
        f.write(body1)
        e1 = f.tell()
    rec = {
        "arm": arm, "leg": "tg120k", "kind": "tg", "ctx": 663838, "max_tokens": 1024,
        "sha256": sha, "elog": str(elog), "engine_sha256": "28c31860",
        "requests": [
            {"index": 0, "wall_s": 250.0, "response_sha256": sha,
             "elog_start": s0, "elog_end": e0},
            {"index": 1, "wall_s": 26.6, "response_sha256": sha + "w",
             "elog_start": e0, "elog_end": e1},
        ],
        "mem": mem,
    }
    p = td / f"{arm}-tg120k.json"
    p.write_text(json.dumps(rec, indent=1))
    return p


def test_metrics():
    mem = {"max_rss_mib": 36623, "min_avail_mib": 14552, "max_swap_used_mib": 4472,
           "max_vram_mib": {"card2": 16085, "card3": 15613, "nvidia0": 7145}}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        p = write_leg(td, "B0-L1", 33.1, "a" * 64, mem)
        r = subprocess.run([PY, str(METRICS), "--record", str(p), "--json"],
                           capture_output=True, text=True)
        check("metrics exit 0 on a complete leg", r.returncode == 0, r.stderr)
        m = json.loads(r.stdout)
        check("metrics: gen_tps is request 0's own rate", m["gen_tps"] == 33.1, m["gen_tps"])
        check("metrics: sha from the record", m["sha256"] == "a" * 64)
        check("metrics: req0/req1 digests both kept", m["req0_sha256"] == "a" * 64 and m["req1_sha256"] == "a" * 64 + "w")
        for k, v in mem.items():
            if k == "max_vram_mib":
                check("metrics: per-card vram preserved", m["mem"]["max_vram_mib"] == v, m["mem"]["max_vram_mib"])
            else:
                check(f"metrics: {k} preserved", m["mem"][k] == v, m["mem"][k])
        # ttft = read_ms/1000 + gen_ms/generated/1000 = 231.285 + 15.940/526
        want = round(231.285 + 15.940 / 526, 3)
        check("metrics: ttft_s = read_ms + gen_ms/generated", m["ttft_s"] == want, (m["ttft_s"], want))
        check("metrics: no missing fields", m["missing"] == [], m["missing"])

        # the window is the RAW byte slice: a leg whose slice excludes the summary has no rate
        rec = json.loads(p.read_text())
        rec["requests"][0]["elog_start"] = 0
        rec["requests"][0]["elog_end"] = 14          # only "boot preamble"
        p2 = td / "partial-tg120k.json"
        p2.write_text(json.dumps(rec))
        r2 = subprocess.run([PY, str(METRICS), "--record", str(p2), "--json"], capture_output=True, text=True)
        m2 = json.loads(r2.stdout)
        check("metrics: a slice without the summary reports gen_tps None", m2["gen_tps"] is None)
        check("metrics: ... and exits 3 (a partial leg is never silently filled)", r2.returncode == 3, r2.returncode)
        check("metrics: ... and names what is missing", "gen_tps" in m2["missing"], m2["missing"])


# ---------------------------------------------------------------- 3. the verdict
def run_summary(paths, extra=()):
    args = [PY, str(SUMMARIZE)]
    for p in paths:
        args += ["--record", str(p)]
    args += list(extra)
    r = subprocess.run(args, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def test_summary():
    mem = {"max_rss_mib": 36600, "min_avail_mib": 14000, "max_swap_used_mib": 4472,
           "max_vram_mib": {"card2": 16085}}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # B0 at 33.0, F1 sha-equal and +3.03% -> PASS; F2 sha-different, -5% -> cost bound
        b0a = write_leg(td, "B0-L1", 33.0, "b" * 64, mem)
        b0b = write_leg(td, "B0-L2", 33.0, "b" * 64, mem)
        f1a = write_leg(td, "F1-L1", 34.0, "b" * 64, mem)
        f1b = write_leg(td, "F1-L2", 34.0, "b" * 64, mem)
        f2a = write_leg(td, "F2-L1", 31.35, "c" * 64, mem)
        f2b = write_leg(td, "F2-L2", 31.35, "c" * 64, mem)
        six = [b0a, b0b, f1a, f1b, f2a, f2b]

        rc, out = run_summary(six)
        check("summary: six complete legs exit 0", rc == 0, rc)
        check("summary: F1 PASSES when sha-equal and >= +2.0%", "VERDICT: F1 PASSES the gate" in out, out[-400:])
        check("summary: F1 delta printed", "+3.03%" in out, out[-400:])
        check("summary: F2 named the cost bound", "cost bound" in out, out[-400:])
        check("summary: B0 repeat equality read as EQUAL", "B0   legs 2: request-0 sha EQUAL" in out)
        check("summary: F1 repeat equality read as EQUAL", "F1   legs 2: request-0 sha EQUAL" in out)

        # F1 sha differs -> the sha clause fails even though it is faster
        f1b_bad = write_leg(td, "F1-L2", 34.0, "d" * 64, mem)
        rc, out = run_summary([b0a, b0b, f1a, f1b_bad])
        check("summary: F1 fails the sha clause when one leg differs",
              "sha clause FAIL" in out and "VERDICT: F1 DOES NOT PASS the gate" in out, out[-400:])
        check("summary: the sha-fail branch names the double-cold next step", "double-cold" in out)
        check("summary: F1 repeat equality read as DIFFERS", "F1   legs 2: request-0 sha DIFFERS" in out)

        # F1 sha-equal but slower -> speed clause fails
        f1s_a = write_leg(td, "F1-L1", 33.1, "b" * 64, mem)
        f1s_b = write_leg(td, "F1-L2", 33.1, "b" * 64, mem)
        rc, out = run_summary([b0a, b0b, f1s_a, f1s_b])
        check("summary: F1 fails the speed clause at +0.30%",
              "speed clause FAIL" in out and "VERDICT: F1 DOES NOT PASS the gate" in out, out[-400:])
        check("summary: the slow-but-equal branch names the price of reproducibility",
              "price of reproducibility" in out)

        # incomplete: only B0 present -> no verdict, non-zero exit
        rc, out = run_summary([b0a, b0b])
        check("summary: an absent F1 is INCOMPLETE, not a pass",
              "INCOMPLETE" in out and "PASSES" not in out, out[-300:])
        check("summary: incomplete exits non-zero", rc != 0, rc)

        # a leg with no rate -> incomplete even with all six present
        broken = write_leg(td, "F2-L2", 31.35, "c" * 64, mem)
        rec = json.loads(broken.read_text())
        rec["requests"][0]["elog_end"] = rec["requests"][0]["elog_start"]
        broken.write_text(json.dumps(rec))
        rc, out = run_summary([b0a, b0b, f1a, f1b, f2a, broken])
        check("summary: a leg missing gen_tps makes the table INCOMPLETE",
              "INCOMPLETE" in out and "no gate claim" in out, out[-300:])


# ---------------------------------------------------------------- 4. the dry run
def test_dry_run():
    with tempfile.TemporaryDirectory() as td:
        stub = Path(td) / "gate_dry.sh"
        src = GATE.read_text()
        # the ONLY change: the quiet-check probe, because prod is live on :8009 in this lane.
        stubbed, n = re.subn(r"^qcode=.*$", "qcode=000", src, count=1, flags=re.M)
        check("dry-run stub: exactly one qcode line replaced", n == 1, n)
        stub.write_text(stubbed)
        r = subprocess.run(["bash", str(stub), "--dry-run"], capture_output=True, text=True, cwd=str(ROOT))
        out = r.stdout + r.stderr
        check("dry run exits 0", r.returncode == 0, out[-600:])

        keys = re.findall(r"diag_boot\.sh (?:--dry-run )?([A-Z0-9]+-L[12]) ", out)
        check("dry run names exactly the six keys", sorted(set(keys)) ==
              ["B0-L1", "B0-L2", "F1-L1", "F1-L2", "F2-L1", "F2-L2"], sorted(set(keys)))
        check("dry run prints six legs", out.count("=== DRY leg") == 6, out.count("=== DRY leg"))
        # each leg gets BOTH a diag_boot --dry-run and the real boot line: 12 boot lines total
        boots = re.findall(r"DRY DIAG_W=\S+ bash \S+diag_boot\.sh ", out)
        check("dry run prints 12 diag_boot invocations (dry + real per leg)", len(boots) == 12, len(boots))
        for key in ("B0-L1", "F1-L1", "F2-L1"):
            check(f"dry run prints the exact boot command for {key}",
                  re.search(rf"bash \S+diag_boot\.sh {key} \S+boot-{key}\.json", out) is not None)
        check("dry run passes the trial serve tree to the boot",
              out.count("STRATA_PROD_WORK=" + str(HERE / "trial-serve")) >= 12)
        check("dry run passes the stdout tee target per leg",
              "STRATA_ENGINE_STDOUT_LOG=" in out and "B0-L1-engine.log" in out)
        # the oracle's exclusions, asserted on the printed plan itself
        for bad in ("STRATA_LOGITS_DUMP=", "STRATA_SPEC_TRACE=", "STRATA_DUMP_FIRST_LOGITS=",
                    "STRATA_ROUTE_STATS="):
            check(f"dry run sets no {bad.rstrip('=')}", bad not in out)
        check("dry run prints the one driver call per leg with two bodies",
              out.count("--kind tg --ctx 663838") == 6, out.count("--kind tg --ctx 663838"))
        check("dry run prints the per-leg metrics read", out.count("gate_leg_metrics.py --record") == 6)
        check("dry run prints the gate summary with the oracle's arms",
              "--baseline-arm B0 --candidate-arm F1 --bound-arm F2 --gate-pct 2.0" in out)


# ---------------------------------------------------------------- 5. the dispatcher
def test_dispatcher():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        stub = td / "run_dry.sh"
        src = RUNNER.read_text()
        stubbed, n = re.subn(r"^qcode=.*$", "qcode=000", src, count=1, flags=re.M)
        check("dispatcher stub: one qcode line replaced", n == 1, n)
        stub.write_text(stubbed)
        # the handover runs the real gate script, so point the documented seam at a stubbed copy:
        # prod is live on :8009 here, and the gate's quiet check would (correctly) refuse.
        gate_stub = td / "gate_dry.sh"
        gate_stub.write_text(re.sub(r"^qcode=.*$", "qcode=000", GATE.read_text(), count=1, flags=re.M))
        env = dict(os.environ, STRATA_GATE_SCRIPT=str(gate_stub))
        r = subprocess.run(["bash", str(stub), "--dry-run", "--gate"],
                           capture_output=True, text=True, cwd=str(ROOT), env=env)
        out = r.stdout + r.stderr
        check("--gate --dry-run exits 0", r.returncode == 0, out[-600:])
        check("--gate hands over to the six-leg window", out.count("=== DRY leg") == 6, out.count("=== DRY leg"))
        check("--gate does NOT run the eight-send window", "EIGHT identical sends" not in out)


def main():
    test_configs()
    test_metrics()
    test_summary()
    test_dry_run()
    test_dispatcher()
    print()
    if FAILS:
        print(f"FAILED {len(FAILS)}: {FAILS}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
