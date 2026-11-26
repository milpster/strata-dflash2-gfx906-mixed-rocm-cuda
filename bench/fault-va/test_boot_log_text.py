#!/usr/bin/env python3
"""test_boot_log_text.py - a boot must not inherit the NEXT boot's fault from a shared log.

Fixture: one engine log holding two boots. Boot 1 is clean, boot 2 faults. Boot 1's record has no
ended_epoch, which is the case that made --check W8 fail W8-A-pp-r0 on 2026-11-26 for a fault that
belonged to a prime boot reusing the key.
"""
import pathlib, sys, tempfile
sys.path.insert(0, "/mnt/srcds/Strata/bench/ab-v0210/rpcprof")
import port_ab_legs as L

BOOT2_FAULT = "Memory access fault by GPU node-1 (Agent handle: 0xd81bd90) on address 0x7f28065f6000."

def stamp(epoch):
    import datetime
    return datetime.datetime.fromtimestamp(epoch).strftime("%Y-%m-%d %H:%M:%S")

def main():
    tmp = pathlib.Path(tempfile.mkdtemp(dir="/mnt/srcds/Strata/bench/fault-va/out"))
    log = tmp / "KEY.engine.log"
    t0, t1 = 1000000.0, 1000600.0
    text = (
        "%s strata generate: file tier (experts.bin): boot one\n" % stamp(t0)
        + "%s strata generate: still boot one\n" % stamp(t0 + 10)
        + "%s strata generate: file tier (experts.bin): boot two\n" % stamp(t1)
        + "%s strata generate: still boot two\n" % stamp(t1 + 10)
        + BOOT2_FAULT + "\n"
        + "%s strata generate: still boot two, after the fault\n" % stamp(t1 + 20)
    )
    log.write_text(text)
    rec = {"elog": str(log)}
    # boot 1's record: started at t0, NO ended_epoch -> the case that over-read before the fix
    seg1 = L.boot_log_text(rec, {"started_epoch": t0})
    # boot 2's record: started at t1, also no ended_epoch
    seg2 = L.boot_log_text(rec, {"started_epoch": t1})
    faults1 = seg1.count("Memory access fault")
    faults2 = seg2.count("Memory access fault")
    ok = (faults1 == 0 and faults2 == 1
          and "boot two" not in seg1)
    print("  boot 1 segment: %d fault(s), contains boot-two lines: %s" % (
        faults1, "boot two" in seg1))
    print("  boot 2 segment: %d fault(s)" % faults2)
    print("  RESULT: %s" % ("PASS - a boot no longer inherits the next boot's fault" if ok
                            else "FAIL - the segments are still crossing the boundary"))
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
