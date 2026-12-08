#!/usr/bin/env python3
"""speed_window_gate_proof_20261208.py - dry-run proof of the record-path + FOREIGN-TRAFFIC
gate. NO fire, NO GPU, NO :8009. It recovers the original Dec-08 leg record from git (the
working copy was clobbered by the re-fire), then runs the REAL gate helper:

  (i)   a normal banked leg passes (CLEAN, rc 0)
  (ii)  a synthetic foreign `[strata] done:` line inside the leg range trips the gate
        (FOREIGN-TRAFFIC, rc 2, sibling .INVALID written; the record is left untouched)
  (iii) a second write to the same record path refuses (target-exists failure)

Run from the repo root: python3 bench/fault-va/out/speed_window_gate_proof_20261208.py
"""
import importlib.util
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BASE = os.path.join(ROOT, "bench/fault-va/out/speed-window-20261208")
PROOF = os.path.join(BASE, ".gate-proof")
GATE = os.path.join(ROOT, "bench/fault-va/speed_window_leg_gate.py")
DRIVER = os.path.join(ROOT, "bench/ab-v0210/rpcprof/ab9_driver.py")
BLOG = os.path.join(BASE, "logs/speed-lent2-boot.log")
DONE = re.compile(rb"(?m)^\[strata\] done: ")
BOOT0 = re.compile(rb"(?m)^\[strata\] sampling defaults from the config:")


def recover():
    os.makedirs(PROOF, exist_ok=True)
    rec = os.path.join(PROOF, "dec08-lent2-prefill.json")
    if not os.path.exists(rec):
        blob = subprocess.run(
            ["git", "-C", ROOT, "show",
             "80dda60925:bench/fault-va/out/speed-window-20261208/records/"
             "speed-lent2-speed-lent2-pp80k.json"],
            capture_output=True, check=True).stdout
        with open(rec, "wb") as f:
            f.write(blob)
    return rec


def boot1_prefill_slice(raw):
    """The boot-log slice the runner captures for the prefill driver call in boot #1:
    from the end of the warm done line to the end of the prefill done line."""
    boots = [m.start() for m in BOOT0.finditer(raw)]
    cut = boots[1] if len(boots) > 1 else len(raw)
    spans = []
    for m in DONE.finditer(raw):
        if m.start() >= cut:
            break
        e = raw.find(b"\n", m.start())
        spans.append((m.start(), e + 1 if e >= 0 else len(raw)))
    assert len(spans) >= 2, f"expected warm+prefill done lines in boot#1, got {spans}"
    return spans[0][1], spans[1][1]


def run_gate(record, blog, bs, be):
    return subprocess.run([sys.executable, GATE, "--record", record, "--blog", blog,
                           "--bs", str(bs), "--be", str(be)],
                          capture_output=True, text=True)


def main():
    rec = recover()
    raw = open(BLOG, "rb").read()
    bs, be = boot1_prefill_slice(raw)
    r = json.load(open(rec))
    print(f"record: {os.path.relpath(rec, ROOT)}  arm={r['arm']} requests={len(r['requests'])}")
    print(f"boot#1 prefill call slice: {bs}..{be}\n")

    print("(i) normal banked leg:")
    g = run_gate(rec, BLOG, bs, be)
    print(g.stdout.strip())
    print(f"    rc={g.returncode}")
    assert g.returncode == 0 and "CLEAN" in g.stdout, "normal leg must pass"
    assert not os.path.exists(rec + ".INVALID"), "clean leg must not be marked INVALID"

    print("\n(ii) synthetic foreign `[strata] done:` inside the range:")
    junk = (b"[strata] done: 999 tokens in 1 s (999 tok/s) (length, cancel=False) "
            b"SYNTHETIC FOREIGN\n")
    mid = bs   # the slice starts right after the warm done line: a line boundary
    synth = os.path.join(PROOF, "lent2-boot-with-foreign.log")
    with open(synth, "wb") as f:
        f.write(raw[:mid] + junk + raw[mid:])
    be2 = be + len(junk)
    shutil = __import__("shutil")
    shutil.copyfile(rec, rec + ".foreigncase.json")
    g = run_gate(rec + ".foreigncase.json", synth, bs, be2)
    print(g.stdout.strip())
    print(f"    rc={g.returncode}")
    assert g.returncode == 2 and "FOREIGN-TRAFFIC" in g.stdout, "foreign line must trip"
    inv = rec + ".foreigncase.json.INVALID"
    assert os.path.exists(inv), "gate must write the .INVALID sibling"
    print(f"    .INVALID verdict: {json.load(open(inv))['verdict']} "
          f"(requests=1, done={json.load(open(inv))['done_lines']})")
    # the measured numbers must be untouched by the gate
    assert open(rec + ".foreigncase.json", "rb").read() == open(rec, "rb").read(), \
        "the gate must not rewrite the measured record"

    print("\n(iii) second write to an existing record path:")
    spec = importlib.util.spec_from_file_location("ab9_driver", DRIVER)
    drv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drv)
    target_dir = os.path.join(PROOF, "overwrite")
    target = os.path.join(target_dir, "speed-lent2-speed-lent2-pp80k.json")
    if os.path.exists(target):
        os.remove(target)
    drv.write_leg_record(target, {"first": True}, refuse_existing=True)
    print(f"    first write:  ok -> {os.path.relpath(target, ROOT)}")
    try:
        drv.write_leg_record(target, {"second": True}, refuse_existing=True)
        print("    FAIL: second write overwrote the first")
        return 1
    except SystemExit as e:
        print(f"    second write refused: {e}")
    assert json.load(open(target)) == {"first": True}, "first record must survive"
    print("    first record intact:", json.load(open(target)))

    print("\nPROOF OK: (i) pass, (ii) foreign trips, (iii) overwrite refused.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())