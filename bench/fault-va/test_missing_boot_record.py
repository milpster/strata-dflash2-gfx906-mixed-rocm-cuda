#!/usr/bin/env python3
"""test_missing_boot_record.py - no usable boot record is diagnosed as itself, by provenance.

Bounded fix, 2026-11-26 (second pass, after bench/fault-va/out/gate-review.md):
  * a missing / unreadable boots/<key>.json is never reported as a RESTART;
  * a CLAIM slot with no usable record is a HARD problem only when THIS tree booted the key
    (run/<key>.supervisor.json or logs/<key>-boot.log exists) - a record lost after a real boot;
    a claim key with no trace of a boot here is a RE-KEYED RECORD warning (the 2026-11-25 W4
    metric re-scope was validated that way, and its legs are out of the claim sample anyway);
  * a WARMUP/pilot/unscheduled slot with no record is a WARNING;
  * the restart gate now compares the live generation against the record's own
    final_generation (and the timestamp-scoped supervisor events), never the raw live
    generation alone, so a key reused after its boot raises no false RESTART.

Fixtures only: no boot is run, no GPU is touched, no evidence of a real window is written.
The synthetic out/ lives under bench/fault-va/out/missing-boot-record/ (gitignored).
"""
import contextlib
import io
import json
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
RPC = HERE.parent / "ab-v0210" / "rpcprof"
sys.path.insert(0, str(RPC))
import port_ab_legs as LEGS  # noqa: E402

OUT = HERE / "out" / "missing-boot-record"
SHAPE = "pp239k"
WARMUP = ("W1-A-pp-r0", "W1-B-pp-r0")
CLAIM = ("W1-A-pp-r1", "W1-B-pp-r1")


def build(case, *, drop=(), corrupt=(), generation=None, final_generation=None,
          events=None, log_extra="", boot_log=(), run_state=True):
    """A W1-shaped out/ with records for the warmups and the claims.

    drop=()      boot records to remove ("missing")
    corrupt=()   boot records to truncate to an empty file ("unreadable")
    generation=  live run/<key>.supervisor.json generation (dict or scalar)
    final_generation=  what the boot record says the boot ended at (dict or scalar)
    boot_log=()  keys with a logs/<key>-boot.log (evidence this tree booted them)
    run_state=   False -> no run/<key>.supervisor.json anywhere (a re-keyed tree)
    """
    root = OUT / case
    if root.exists():
        shutil.rmtree(root)
    for bkey in WARMUP + CLAIM:
        arm = bkey.split("-")[1]
        gen = generation.get(bkey) if isinstance(generation, dict) else generation
        fin = final_generation.get(bkey) if isinstance(final_generation, dict) else final_generation
        LEGS._fixture(root, bkey, arm, SHAPE, generation=gen,
                      supervisor_events=events if gen else None,
                      log_extra=log_extra if bkey == CLAIM[0] else "")
        if fin is not None:
            path = root / "boots" / (bkey + ".json")
            record = json.loads(path.read_text())
            record["final_generation"] = fin
            path.write_text(json.dumps(record))
        if bkey in boot_log:
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "logs" / (bkey + "-boot.log")).write_text("boot log\n")
    for bkey in drop:
        (root / "boots" / (bkey + ".json")).unlink()
    for bkey in corrupt:
        (root / "boots" / (bkey + ".json")).write_text("")
    if not run_state:
        for path in (root / "run").glob("*.supervisor.json"):
            path.unlink()
    return root


def run(case, **kw):
    root = build(case, **kw)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = LEGS.check(root, "W1")
    return rc, buf.getvalue()


NOISE = ("boot record has no ended_epoch", "page_cache not collected",
         "evidence kept as recorded")


def show(name, rc, text, *, want_rc, want=(), forbid=()):
    hit = {w: (w in text) for w in want}
    bad = {f: (f in text) for f in forbid}
    ok = rc == want_rc and all(hit.values()) and not any(bad.values())
    print(("PASS " if ok else "FAIL ") + name + ": rc " + str(rc) + " (want " + str(want_rc) + ")")
    for w, found in hit.items():
        print("       " + ("found" if found else "MISSING") + ": " + w)
    for f, found in bad.items():
        if found:
            print("       WRONGLY PRESENT: " + f)
    for line in text.splitlines():
        if not line.startswith(("WARN:", "FAIL:", "VERDICT:")):
            continue
        if line.startswith("WARN:") and any(n in line for n in NOISE):
            continue        # fixture noise, not what a case is about
        print("       | " + line)
    return ok


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []

    # 1 - claim, record missing, this tree booted it (run/ state or a boot log): HARD, no
    #     RESTART. Both claim records are gone, so the window holds 0 claim legs per arm and
    #     there is no imbalance line either - the missing records are the only problem.
    rc, text = run("case1-claim-missing-booted", drop=CLAIM,
                   generation={bkey: 2 for bkey in CLAIM})
    results.append(show("case1 claim missing + booted here -> HARD, no RESTART",
                        rc, text, want_rc=1,
                        want=("FAIL: W1-A-pp-r1: MISSING BOOT RECORD",
                              "This tree booted this key",
                              "engine-sha comparison was SKIPPED",
                              "boot record missing"),
                        forbid=("RESTART",)))

    # 2 - all four claim records missing, no run/ and no boot log (a re-keyed record set):
    #     RE-KEYED RECORD warning, exit 0.
    rc, text = run("case2-claim-missing-rekeyed", drop=CLAIM, run_state=False)
    results.append(show("case2 claim missing + no boot here -> RE-KEYED warning, exit 0",
                        rc, text, want_rc=0,
                        want=("WARN: W1-A-pp-r1: MISSING BOOT RECORD",
                              "RE-KEYED RECORD", "OUT of the claim sample"),
                        forbid=("FAIL:", "RESTART")))

    # 3 - warmup, record missing (run/ generation 2): WARNING, exit 0, no RESTART.
    rc, text = run("case3-warmup-missing", drop=WARMUP,
                   generation={bkey: 2 for bkey in WARMUP})
    results.append(show("case3 warmup missing, gen 2 -> WARNING, exit 0",
                        rc, text, want_rc=0,
                        want=("WARN: W1-A-pp-r0: MISSING BOOT RECORD",
                              "the tuple was checked from the log"),
                        forbid=("FAIL:", "RESTART")))

    # 4 - record present, live generation ABOVE the record's final_generation: RESTART stays.
    rc, text = run("case4-restart-above-recorded",
                   generation={bkey: 3 for bkey in CLAIM},
                   final_generation={bkey: 1 for bkey in CLAIM})
    results.append(show("case4 present + live gen 3 vs recorded 1 -> RESTART, exit 1",
                        rc, text, want_rc=1,
                        want=("RESTART", "the boot record's final_generation 1"),
                        forbid=("MISSING BOOT RECORD", "RE-KEYED")))

    # 5 - record present, live generation EQUAL to the record's: no restart (false positive gone).
    rc, text = run("case5-generation-equal", generation={bkey: 3 for bkey in CLAIM},
                   final_generation={bkey: 3 for bkey in CLAIM})
    results.append(show("case5 present + live gen == recorded -> no restart, exit 0",
                        rc, text, want_rc=0, forbid=("RESTART", "MISSING BOOT RECORD")))

    # 6 - empty (corrupt) record file: UNREADABLE, not absent.
    rc, text = run("case6-corrupt-record", corrupt=(WARMUP[0],))
    results.append(show("case6 empty record -> UNREADABLE, not absent",
                        rc, text, want_rc=0, want=("UNREADABLE BOOT RECORD",),
                        forbid=("MISSING BOOT RECORD", "RESTART")))

    # 7 - record present, GPU fault in the boot's own log segment: GPU FAULT stays.
    rc, text = run("case7-gpu-fault-present",
                   log_extra="Memory access fault by GPU node-1 (Agent handle: 0x1)\n")
    results.append(show("case7 present + Memory access fault -> GPU FAULT, exit 1",
                        rc, text, want_rc=1,
                        want=("GPU FAULT", "GPU memory-access fault line(s)"),
                        forbid=("MISSING BOOT RECORD", "RE-KEYED", "RESTART")))

    print("")
    print(str(sum(results)) + "/" + str(len(results)) + " cases passed (fixtures in "
          + str(OUT) + ")")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
