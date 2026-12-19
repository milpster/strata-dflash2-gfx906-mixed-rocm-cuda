#!/usr/bin/env python3
"""Independent check of PINS.json against the files on disk, plus drift table."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PINS = json.loads((ROOT / "PINS.json").read_text(encoding="utf-8"))

OLD = {
    "runner": "4f987e7e53e353bdf1d712c83f8705a83578932e62ee8e3f02fa481beac662a1",
    "phase0_window": "3b8f5f1b40fcb19750e34aae0fdd9823a0431903a5a95dba7fd4acbd20ffa269",
    "run_arm": "f3b7d9510099b18c03c44855ae327f04d85d17fdb211c071acfff2521326374e",
    "read_solo_trace": "207af72f5186f9f5648db76b5e4e39c687b11bda34fec31984a7233e6bef88e4",
    "solo_trace_selector": "f5f60716759727791a1a43e28ee037141936661ea6f46a26e4e160706dba8041",
    "stage0_engine": "3231978daa65ddda874dba4758ad1fb9156fd5a280cfa103068c50051b70fd3b",
    "stage0_helper": "bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b",
    "loop_two_pass_engine": "188c2852b1651588d929e045e6d0bc6c35bec862fcf30c87f0022cdcf1d63e17",
    "loop_two_pass_helper": "bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b",
    "adapter_safetensors": "021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602",
    "adapter_json": "18abd13b055cfa771783d9141380b9f27cd800b1da2613f620a1fd86eacaf8b7",
}
# write_pins is required too: the generator writes these literals, so an unpinned
# generator could re-bless any edited file.  REQUIRED makes a missing entry a
# failure, where the loop below would only skip it.
REQUIRED = ("launcher", "server", "run_arm", "run_phase0_window", "phase0_window",
            "read_solo_trace", "solo_trace_selector", "selftest_safety",
            "sess_token_compare", "runner", "write_pins")
EXPECT = {
    "stage2_engine": "0a1b7667675b7e61a72d3ba475256b6d85f2000c7bdf52841d9161c51a494ee2",
    "stage2_helper": "bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b",
    "server": "2d6f2f6bcbb38272a95926b93c2693193a1ff62bfd22dd88a818731a53b5a7f1",
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(name):
    e = PINS.get(name)
    assert isinstance(e, dict) and e.get("sha256") and e.get("path"), f"missing entry {name}"
    actual = sha(e["path"])
    assert actual == e["sha256"], f"STALE {name}: disk {actual} != pin {e['sha256']}"
    return e, actual


for name in REQUIRED:
    check(name)
for name, e in PINS.items():
    if isinstance(e, dict) and e.get("path") and e.get("sha256"):
        check(name)
for name, want in EXPECT.items():
    _, actual = check(name)
    assert actual == want, f"{name}: {actual} != {want}"

print("PASS: every required name and every top-level path+sha entry matches disk")
print()
print(f"{'name':22} {'status':12} {'old pin':12} hash")
for name in ("server", "launcher", "run_phase0_window", "runner", "phase0_window",
             "run_arm", "write_pins", "read_solo_trace", "solo_trace_selector",
             "selftest_safety", "sess_token_compare", "stage0_engine", "stage0_helper",
             "loop_two_pass_engine", "loop_two_pass_helper", "adapter_safetensors",
             "adapter_json", "stage2_engine", "stage2_helper"):
    e, actual = check(name)
    old = OLD.get(name)
    status = "NEW" if old is None else ("ok" if old == actual else "STALE->FIXED")
    oldtxt = old[:12] if old else "absent"
    print(f"{name:22} {status:12} {oldtxt:12} {actual}")