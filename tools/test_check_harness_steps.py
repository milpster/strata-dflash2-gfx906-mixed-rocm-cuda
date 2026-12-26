#!/usr/bin/env python3
"""The check harness runs several pytest commands for one step (py-tools: terminal/tools at terminal/ and tools/ at the
repository root), because the same test module names resolve to different packages from different working directories.
These tests load tools/check and prove that every group runs in its own cwd, that a failure in any group fails the step,
that a group which cannot run is a failure rather than a silent skip, and that a shard slice with no files from a group
that does have files is neutral instead of failing the step."""

import importlib.machinery
import importlib.util
import pathlib
import subprocess
import sys
import tempfile
import textwrap
import unittest

HERE = pathlib.Path(__file__).resolve().parent
CHECK = HERE / "check"

PASSING = """
import os
import pathlib


def test_runs_where_pytest_was_started():
    here = pathlib.Path(__file__).resolve().parent
    pathlib.Path(here / "ran.txt").write_text(os.getcwd())
    assert os.getcwd() == str(here)
"""

FAILING = """
def test_deliberately_fails():
    assert False, "intentional failure"
"""

MARKER = """
import pathlib


def test_marks_a_run():
    here = pathlib.Path(__file__).resolve().parent
    (here / (pathlib.Path(__file__).stem + ".ran")).write_text("x")
"""


def load_harness():
    loader = importlib.machinery.SourceFileLoader("strata_check_harness", str(CHECK))
    spec = importlib.util.spec_from_loader("strata_check_harness", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


@unittest.skipUnless(importlib.util.find_spec("pytest"), "pytest is not installed")
class IsolatedPytestGroups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.check = load_harness()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="check-groups-")
        self.addCleanup(self._tmp.cleanup)
        self.root = pathlib.Path(self._tmp.name)
        self.scratch = self.check.Scratch(str(self.root / "scratch"), keep=False)
        self.ctx = self.check.Ctx(self.scratch, 1.0, 2)

    def write(self, dirname, filename, source):
        d = self.root / dirname
        d.mkdir(parents=True, exist_ok=True)
        (d / filename).write_text(textwrap.dedent(source))
        return d

    def groups(self, *pairs):
        return [(label, [str(self.root / label / ("test_" + label + ".py"))], (), False, str(self.root / label))
                for label in pairs]

    def test_the_registered_py_tools_step_runs_each_tree_from_its_own_directory(self):
        wired = {label: (targets, extra, cwd) for label, targets, extra, need_node, cwd in self.check.STEP_FUNCS["py-tools"].groups}
        self.assertEqual(wired["terminal"], (["terminal/tools/test_*.py"], (), self.check.TERMINAL))
        self.assertEqual(wired["root"], (["tools/test_*.py"], ("--continue-on-collection-errors",), self.check.ROOT))

    def test_every_group_runs_in_its_own_working_directory(self):
        self.write("alpha", "test_alpha.py", PASSING)
        self.write("beta", "test_beta.py", PASSING)
        result = self.check.step_pytest_groups("py-tools", self.groups("alpha", "beta"))(self.ctx)
        self.assertEqual(result.status, "passed", result.reason)
        self.assertEqual((result.passed, result.failed), (2, 0))
        self.assertEqual((self.root / "alpha" / "ran.txt").read_text(), str(self.root / "alpha"))
        self.assertEqual((self.root / "beta" / "ran.txt").read_text(), str(self.root / "beta"))

    def test_a_failure_in_one_group_fails_the_step_but_every_group_still_runs(self):
        self.write("alpha", "test_alpha.py", PASSING)
        self.write("beta", "test_beta.py", FAILING)
        result = self.check.step_pytest_groups("py-tools", self.groups("alpha", "beta"))(self.ctx)
        self.assertEqual(result.status, "failed", result.reason)
        self.assertGreaterEqual(result.failed, 1)
        self.assertTrue((self.root / "alpha" / "ran.txt").exists(), "the passing group must still run")
        self.assertTrue(any(f.startswith("beta: ") for f in result.failures), result.failures)

    def test_a_collection_error_still_runs_the_other_modules_and_fails_the_step(self):
        self.write("root", "test_good.py", PASSING)
        self.write("root", "test_broken.py", "raise RuntimeError('collection blows up at import')\n")
        d = str(self.root / "root")
        group = ("root", [d + "/test_good.py", d + "/test_broken.py"], ("--continue-on-collection-errors",), False, d)
        result = self.check.step_pytest_groups("py-tools", [group])(self.ctx)
        self.assertEqual(result.status, "failed", result.reason)
        self.assertGreaterEqual(result.passed, 1, "the healthy module must still run")
        self.assertGreaterEqual(result.failed, 1, "the collection error must be reported as a failure")

    def test_a_group_that_cannot_run_fails_the_step(self):
        self.write("alpha", "test_alpha.py", PASSING)
        groups = [("alpha", [str(self.root / "alpha" / "test_alpha.py")], (), False, str(self.root / "alpha")),
                  ("missing", [str(self.root / "missing" / "test_missing.py")], (), False, str(self.root))]
        result = self.check.step_pytest_groups("py-tools", groups)(self.ctx)
        self.assertEqual(result.status, "failed", result.reason)
        self.assertIn("did not execute", result.reason)

    def test_an_empty_shard_slice_is_neutral_and_the_other_group_still_runs(self):
        # alpha has one file, beta two: shard 2/2 has no alpha file but one beta file, and that must not fail the step.
        self.write("alpha", "test_alpha.py", PASSING)
        self.write("beta", "test_beta_a.py", PASSING)
        self.write("beta", "test_beta_b.py", PASSING)
        groups = [("alpha", [str(self.root / "alpha" / "test_alpha.py")], (), False, str(self.root / "alpha")),
                  ("beta", [str(self.root / "beta" / "test_beta_a.py"), str(self.root / "beta" / "test_beta_b.py")], (), False,
                   str(self.root / "beta"))]
        ctx = self.check.Ctx(self.scratch, 1.0, 2, (2, 2))
        result = self.check.step_pytest_groups("py-tools", groups)(ctx)
        self.assertEqual(result.status, "passed", result.reason)
        self.assertEqual(result.passed, 1, "beta's one file in this shard runs")
        self.assertFalse((self.root / "alpha" / "ran.txt").exists(), "alpha has no file in this shard")
        self.assertTrue((self.root / "beta" / "ran.txt").exists(), "beta's file in this shard still runs")

    def test_pytest_missing_stays_not_run(self):
        original = self.check.have_module
        self.check.have_module = lambda name: False
        try:
            result = self.check.pytest_invocation(self.ctx, "probe", ["no_such_test_*.py"], cwd=str(self.root))
        finally:
            self.check.have_module = original
        self.assertEqual(result.status, "not run")
        self.assertIn("pytest is not installed", result.reason)

    def test_end_to_end_shard_beyond_one_groups_file_count_is_neutral(self):
        repo = self.root / "repo"
        (repo / "tools").mkdir(parents=True)
        (repo / "tools" / "check").write_text(CHECK.read_text())
        (repo / "terminal" / "tools").mkdir(parents=True)
        (repo / "terminal" / "tools" / "test_alpha.py").write_text(MARKER)
        (repo / "tools" / "test_beta_a.py").write_text(MARKER)
        (repo / "tools" / "test_beta_b.py").write_text(MARKER)
        proc = self.run_harness(repo, "--only", "py-tools", "--shard", "2/2")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertTrue((repo / "tools" / "test_beta_b.ran").exists(), "one root file in this shard runs")
        self.assertFalse((repo / "tools" / "test_beta_a.ran").exists(), "the other root file is outside this shard")
        self.assertFalse((repo / "terminal" / "tools" / "test_alpha.ran").exists(), "terminal has no file in this shard")
        self.assertIn("py-tools", proc.stdout)

    def test_end_to_end_missing_target_is_not_green(self):
        repo = self.root / "repo"
        (repo / "tools").mkdir(parents=True)
        (repo / "tools" / "check").write_text(CHECK.read_text())
        (repo / "tools" / "test_beta.py").write_text(MARKER)
        proc = self.run_harness(repo, "--only", "py-tools")
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("did not execute", proc.stdout)
        self.assertTrue((repo / "tools" / "test_beta.ran").exists())

    def run_harness(self, repo, *args):
        return subprocess.run([sys.executable, str(repo / "tools" / "check"), *args, "--scratch", str(repo / "scratch")],
                              cwd=str(repo), capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main()
