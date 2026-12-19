#!/usr/bin/env python3
"""CPU-only test for the diag_boot.sh knob proof. No GPU, no boot, no port.

Why this file exists: the knob proof printed "  : ABSENT" when no knob was requested
(vacuous, looks like a failed proof) and a bare "ABSENT" when a requested knob was
missing (a real failure that read as a note). The 12-02 addendum recorded it once and
the 12-05 window was bitten again, so the test runs the SHIPPED function rather than a
copy of it: it extracts knob_proof() out of diag_boot.sh and exercises it on fixtures.

If someone edits the function, this test runs the edited text. That is the point.

Run from bench/ab-v0210/rpcprof (this tests/ dir has NO __init__.py, so the dotted
"python3 -m unittest tests.test_x" form does NOT work here):
  python3 -m unittest discover -s tests -p 'test_diag_boot_knob_proof_cpu.py'
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import tempfile
import unittest

RPC = pathlib.Path(__file__).resolve().parents[1]          # bench/ab-v0210/rpcprof
ROOT = RPC.parents[2]                                       # repo root
DIAG_BOOT = ROOT / "bench/fault-va/out/diagnostic-2026-11-28/diag_boot.sh"


def extract_knob_proof(text: str) -> str:
    """The knob_proof() shell function, exactly as shipped."""
    m = re.search(r"^knob_proof\(\) \{.*?^\}", text, re.S | re.M)
    if not m:
        raise AssertionError(f"knob_proof() not found in {DIAG_BOOT}")
    return m.group(0)


class KnobProofTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(lambda: self.tmp.cleanup())
        self.tmp = tempfile.TemporaryDirectory(dir=str(RPC / "out"))
        self.func = extract_knob_proof(DIAG_BOOT.read_text())

    def run_proof(self, environ_bytes: bytes, *knobs: str):
        envfile = pathlib.Path(self.tmp.name) / "environ"
        envfile.write_bytes(environ_bytes)
        script = self.func + '\nknob_proof "$@"\n'
        proc = subprocess.run(
            ["bash", "-c", script, "knob_proof", str(envfile), *knobs],
            capture_output=True, text=True)
        return proc.returncode, proc.stdout

    def test_no_knobs_requested_is_not_a_failure(self):
        """The 12-05 defect: an empty list must say so, never print a vacuous ABSENT."""
        rc, out = self.run_proof(b"PATH=/usr/bin\0", )
        self.assertEqual(rc, 0, out)
        self.assertIn("no knobs requested", out)
        self.assertNotIn("ABSENT", out)

    def test_requested_knob_present_is_proven(self):
        rc, out = self.run_proof(b"STRATA_PREFILL_HELPER_PIPE=1\0", "STRATA_PREFILL_HELPER_PIPE=1")
        self.assertEqual(rc, 0, out)
        self.assertIn("STRATA_PREFILL_HELPER_PIPE: STRATA_PREFILL_HELPER_PIPE=1", out)
        self.assertNotIn("ABSENT", out)

    def test_requested_knob_absent_fails_loudly(self):
        """A requested knob missing from the environ is a FAIL with a non-zero return."""
        rc, out = self.run_proof(b"PATH=/usr/bin\0", "STRATA_PREFILL_HELPER_PIPE=1")
        self.assertEqual(rc, 1, out)
        self.assertIn("ABSENT - REQUESTED KNOB IS MISSING", out)
        self.assertIn("FAIL, not a proof", out)

    def test_one_missing_among_several_still_fails(self):
        rc, out = self.run_proof(b"A=1\0C=3\0", "A=1", "B=2", "C=3")
        self.assertEqual(rc, 1, out)
        self.assertIn("  B: ABSENT", out)
        self.assertIn("  A: A=1", out)
        self.assertIn("  C: C=3", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)