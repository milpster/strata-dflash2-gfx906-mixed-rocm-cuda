"""The fork's clone keeps its own setup.py and strata_cli/ at the root, with this tree's terminal/ beside them.  That root is where the
fork's setup lives, not state of an old upstream layout, so move_over_old_layout leaves it alone.  A genuine upstream clone whose pull to
the 0.2.16 layout took setup.py and strata_cli/ out of the root still carries its old state over.  Synthetic folders only: nothing is
installed, downloaded or started.
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import setup  # noqa: E402


class ForkLayout(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        c = self.clone = self.tmp / "Strata"
        (c / "engine" / "src").mkdir(parents=True)
        (c / "engine" / "CMakeLists.txt").write_text("project(strata VERSION 0.1.61)\n", encoding="utf-8")
        (c / "engine" / "strata.exe").write_bytes(b"MZ")
        (c / "models").mkdir()
        (c / "models" / "q2.gguf").write_bytes(b"gguf")
        self.exe = c / "engine" / "strata.exe"
        (c / "strata-q2_0.json").write_text(json.dumps({"exe": str(self.exe), "args": ["--model", str(c / "models" / "q2.gguf")]}),
                                          encoding="utf-8")
        (c / "run-q2_0.bat").write_text(f'"{c / "strata.py"}" launch\r\n', encoding="utf-8")
        (c / "terminal").mkdir()
        (c / "terminal" / "setup.py").write_text("# new\n", encoding="utf-8")
        self.root = c / "terminal"

    def fork_root(self):
        (self.clone / "setup.py").write_text("# the fork's own setup\n", encoding="utf-8")
        (self.clone / "strata_cli").mkdir()
        (self.clone / "strata_cli" / "__init__.py").write_text("", encoding="utf-8")

    def run_it(self):
        out = io.StringIO()
        with mock.patch.object(setup, "ROOT", self.root), contextlib.redirect_stdout(out):
            moved = setup.move_over_old_layout()
        return moved, out.getvalue()

    def test_the_fork_root_is_never_carried_into_terminal(self):
        """setup.py and strata_cli/ at the root mark the fork's own clone: its state stays where that setup writes and reads it."""
        self.fork_root()
        moved, out = self.run_it()
        self.assertEqual((moved, out), ([], ""))
        for rel in ("setup.py", "strata_cli/__init__.py", "strata-q2_0.json", "run-q2_0.bat", "models/q2.gguf", "engine/strata.exe"):
            self.assertTrue((self.clone / rel).exists(), rel)
        for rel in ("strata-q2_0.json", "run-q2_0.bat", "models", "engine"):
            self.assertFalse((self.root / rel).exists(), rel)

    def test_an_upstream_clone_after_its_pull_still_moves(self):
        """The 0.2.16 pull takes setup.py and strata_cli/ from the root into terminal/, so a genuine clone reaches this point without them."""
        moved, out = self.run_it()
        self.assertTrue(moved)
        self.assertIn(str(self.root / "strata-q2_0.json"), [str(b) for _, b in moved])
        cfg = json.loads((self.root / "strata-q2_0.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["exe"], str(self.root / "engine" / "strata.exe"))
        self.assertIn(str(self.root), (self.root / "run-q2_0.bat").read_text(encoding="utf-8"))
        self.assertFalse((self.clone / "models").exists())

    def test_one_of_the_two_alone_is_not_the_fork_layout(self):
        """Only the pair means the fork: a root that kept one of them still carries its old state over."""
        (self.clone / "strata_cli").mkdir()
        moved, _ = self.run_it()
        self.assertTrue(moved, "strata_cli/ alone is not the fork's root")
        self.assertTrue((self.root / "strata-q2_0.json").exists())

    def test_setup_py_alone_is_not_the_fork_layout(self):
        """The other half of the pair: a root with only a setup.py (no strata_cli/) is still carried over."""
        (self.clone / "setup.py").write_text("# an old upstream setup\n", encoding="utf-8")
        moved, _ = self.run_it()
        self.assertTrue(moved, "setup.py alone is not the fork's root")
        self.assertTrue((self.root / "strata-q2_0.json").exists(), "the config still moves")
        self.assertFalse((self.clone / "models").exists())


if __name__ == "__main__":
    unittest.main()
