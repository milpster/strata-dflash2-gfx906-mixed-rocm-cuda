#!/usr/bin/env python3
"""CPU-only tests for the window driver's two new gates. No GPU, no boot, no port.

Covers:
  * cache_disk_floor() in run-s1s3-ab-window.sh - refuse a boot when the cache
    filesystem is below the floor (the 2026-12-05 tg200k-B leg booted into
    "free-space refusal ... 8100 MiB free" and then served a foreign request).
  * records.py --assert-passes - the foreign-traffic gate. A leg whose elog
    window holds more serve passes than its own request loop accounts for is
    VOID and the command exits 1 (the tg200k-B third-pass pattern).

Both run the SHIPPED code: the shell function is extracted out of the script and
the Python gate is imported, so an edit is exercised rather than a stale copy.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

RPC = pathlib.Path(__file__).resolve().parents[1]
ROOT = RPC.parents[2]
WINDOW = RPC / "run-s1s3-ab-window.sh"
sys.path.insert(0, str(RPC))
import records  # noqa: E402


def extract_function(name: str) -> str:
    """A top-level bash function, exactly as shipped."""
    text = WINDOW.read_text()
    m = re.search(rf"^{name}\(\)\s*\{{.*?^\}}", text, re.S | re.M)
    if not m:
        raise AssertionError(f"{name}() not found in {WINDOW}")
    return m.group(0)


JUDGE = ("strata serve: prompt {p} tokens = {r} reused + {read} read in 50 ms "
         "(2000.0 tok/s), {g} generated in 100 ms (100.0 tok/s)")


class DiskFloorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=str(RPC / "out"))
        self.addCleanup(self.tmp.cleanup)
        self.func = extract_function("cache_disk_floor")

    def run_floor(self, floor_mib: int):
        cache = pathlib.Path(self.tmp.name) / "cache"
        script = (
            "say(){ echo \"$*\"; }\n"
            "die(){ echo \"REFUSING: $*\" >&2; exit 1; }\n"
            f"WINDOW_DISK_FLOOR_MIB={floor_mib}\n"
            + self.func + "\n"
            'cache_disk_floor "$1"\n'
        )
        return subprocess.run(["bash", "-c", script, "cache_disk_floor", str(cache)],
                              capture_output=True, text=True)

    def test_below_floor_refuses_the_boot(self):
        proc = self.run_floor(10 ** 9)  # no filesystem has 1 PiB free
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("CACHE DISK FLOOR FAILED", proc.stderr)
        self.assertIn("free-space refusal", proc.stderr)

    def test_above_floor_passes(self):
        proc = self.run_floor(1)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("MiB free", proc.stdout)
        self.assertNotIn("REFUSING", proc.stderr)


class ForeignTrafficGateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=str(RPC / "out"))
        self.addCleanup(self.tmp.cleanup)
        self.dir = pathlib.Path(self.tmp.name)

    def write_leg(self, arm: str, kind: str, passes, n_requests: int) -> pathlib.Path:
        """A leg record + elog holding exactly `passes` judge lines in its window.

        `passes` is a list of reused counts; the read count is derived so it always
        stays a non-negative integer (a negative read would not match the judge
        pattern at all, which is a fixture bug, not a gate result).
        """
        elog = self.dir / f"{arm}-leg-engine.log"
        body = "boot noise\n" + "\n".join(
            JUDGE.format(p=100, r=r, read=max(1, 100 - r), g=10) for r in passes) + "\n"
        elog.write_text(body)
        start = body.index("strata serve")
        rec = {
            "arm": arm, "leg": "leg", "kind": kind, "ctx": 100, "max_tokens": 10,
            "wall_s": 1.0, "walls": [1.0] * n_requests,
            "requests": [{"index": i} for i in range(n_requests)],
            "sha256": "0" * 64, "elog": str(elog),
            "elog_start": start, "elog_end": len(body),
        }
        path = self.dir / f"{arm}-leg.json"
        path.write_text(json.dumps(rec))
        return path

    def gate(self, *paths):
        argv = [sys.executable, str(RPC / "records.py"), "--assert-passes", *map(str, paths)]
        return subprocess.run(argv, capture_output=True, text=True)

    def test_clean_tg_leg_passes(self):
        p = self.write_leg("S1-A", "tg", [0, 5], n_requests=2)
        proc = self.gate(p)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("ok", proc.stdout)

    def test_clean_prefill_leg_passes_on_its_engine_replay(self):
        # 1 request, 2 passes: the engine's in-request replay. Must NOT be a VOID.
        p = self.write_leg("S1-A", "prefill", [0, 50], n_requests=1)
        proc = self.gate(p)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_third_pass_voids_the_leg(self):
        # The tg200k-B pattern: 2 requests, 3 passes -> VOID, exit 1, extra pass named.
        p = self.write_leg("S3-B", "tg", [0, 535, 5], n_requests=2)
        proc = self.gate(p)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("VOID", proc.stdout)
        self.assertIn("+1 pass", proc.stdout)
        self.assertIn("535 reused", proc.stdout)

    def test_missing_pass_is_also_a_void(self):
        # A leg that lost a pass did not run its loop either; the count must be exact.
        p = self.write_leg("S3-B", "tg", [0], n_requests=2)
        proc = self.gate(p)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("VOID", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)