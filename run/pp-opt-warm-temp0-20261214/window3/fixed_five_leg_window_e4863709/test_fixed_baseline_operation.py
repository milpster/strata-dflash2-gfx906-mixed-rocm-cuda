import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import fixed_baseline_operation as op


class FixedBaselineTest(TestCase):
    def setUp(self):
        self.runner = op._load_pinned(op.RUNNER, op.RUNNER_SHA, "integration_runner")
        self.guard = op._load_pinned(op.GUARD, op.GUARD_SHA, "integration_guard")
        fixture = self.enterContext(TemporaryDirectory(dir=Path(__file__).parent))
        self.root = Path(fixture)
        self.out = self.root / "out"
        self.enterContext(patch.object(op, "OUT", self.out))
        self.enterContext(patch.object(op, "ROOT", self.root))
        inherited = {
            "STRATA_DISK_BEST_TRACE": "fixture",
            "STRATA_ROCBLAS_TUNING": "1",
            "STRATA_AI_DIR": "/unapproved/models",
            "STRATA_GFX906_ATTN_QUERY_SWIZZLE": "1",
            "STRATA_PROD_CONFIG": "/unapproved/config.json",
            "BASH_ENV": "/unapproved/startup",
            "HOME": "/unapproved/home",
            "PATH": "/unapproved/bin",
        }
        self.enterContext(patch.dict(os.environ, inherited, clear=True))
        self.parent_environment = dict(os.environ)
        self.parent_argv = sys.argv
        self.parent_cwd = Path.cwd()
        self.expected_environment = {
            "PATH": "/usr/bin:/bin",
            "HOME": "/home/srcds",
            "TERM": "dumb",
            "LC_ALL": "C.UTF-8",
            "LD_LIBRARY_PATH": "/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib",
            "HSA_OVERRIDE_GFX_VERSION": "9.0.6",
            "STRATA_DISK_BEST_TRACE": "fixture",
        }
        r = self.runner
        r.ROOT = self.root
        (self.root / "run").mkdir()
        for name in op.SOCKET_NAMES:
            (self.root / "run" / name).touch()
        self.begin = self.enterContext(patch.object(op, "_load_pinned", side_effect=[self.guard, r]))
        self.preflight = Mock(return_value=b"")
        self.enterContext(patch.object(op, "_pinned_bytes", self.preflight))
        r.staged_binary_pin_problems = Mock(return_value=[])
        r.run_variant = Mock(return_value={"variant": "fastest_looped_speed", "status": "pass"})
        r.drain_ok = Mock(return_value=True)
        r.time = SimpleNamespace(sleep=Mock(), strftime=lambda *_: "fixture")
        r.wait_health = Mock(return_value=(True, "fixture"))
        r.engine_pid = Mock(return_value=123)
        r.proc_sha_and_ticks = Mock(return_value={"sha256": op.PROD_SHA})
        r.socket = SimpleNamespace(socket=Mock(return_value=Mock()), AF_UNIX=1, SOCK_STREAM=1)
        r.log = Mock()
        self.stop_result = 0
        self.ss_results = [0] * 12
        self.tools = []
        self.enterContext(patch.object(op, "subprocess", SimpleNamespace(run=self.command)))
        r.subprocess = SimpleNamespace(run=self.command, DEVNULL=-3, TimeoutExpired=TimeoutError)
        self.restore = Mock(wraps=r.restore_after_drain)
        r.restore_after_drain = self.restore
        r.main = Mock(wraps=r.main)
        r.run_ladder = Mock(wraps=r.run_ladder)
        self.real_prepare = r.prepare
        r.prepare = Mock(side_effect=self.prepare)

    def command(self, argv, **kw):
        self.assertEqual(dict(os.environ), self.expected_environment)
        if argv == [str(op.STOP)]:
            self.assertEqual(kw["cwd"], op.ROOT)
            self.tools.append("stop")
            if len(self.tools) == 1:
                for name in op.SOCKET_NAMES:
                    (self.root / "run" / name).unlink()
            rc = self.stop_result if len(self.tools) == 1 else 0
            return SimpleNamespace(returncode=rc, stdout="stop-all: before=0 after=0 — ALL STOPPED\n", stderr="")
        if argv == ["ss", "-H", "-ltn", "sport = :8009"]:
            self.tools.append("quiet")
            return SimpleNamespace(returncode=self.ss_results.pop(0), stdout="", stderr="")
        if argv[:2] == ["bash", "-c"] and str(self.runner.LAUNCHER) + " --recover" in argv[2]:
            self.assertEqual(argv, ["bash", "-c",
                "env -u STRATA_PROD_WORK -u STRATA_LOG_TOKENS -u STRATA_PROD_BIN"
                " -u STRATA_PROD_CONFIG -u STRATA_DISK_BEST_TRACE"
                f" setsid nohup {self.runner.LAUNCHER} --recover"
                f" > {self.out / 'logs/boot-normal.log'} 2>&1 & echo $!"])
            self.assertEqual(kw["cwd"], str(self.root))
            self.assertNotIn("env", kw)
            self.tools.append("restore-launch")
            self.assertTrue((self.out / "logs").is_dir())
            for name in op.SOCKET_NAMES:
                (self.root / "run" / name).touch()
            (self.out / "logs/boot-normal.log").write_text("mock launcher\n")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        self.fail(f"unexpected non-mocked command {argv!r}")

    def prepare(self, args):
        self.assertEqual(sys.argv, [str(op.RUNNER), "--out", str(self.out), "--drafting", "on",
                                    "--lost-reruns", "0", "--variants", "fastest_looped_speed", "run"])
        self.assertEqual((args.drafting, args.lost_reruns, args.variants), ("on", 0, "fastest_looped_speed"))
        self.assertEqual(Path.cwd(), op.WINDOW)
        self.assertEqual(dict(os.environ), self.expected_environment)
        self.assertEqual(self.runner.LEG_NAMES,
                         ("warmup", "warm_repeat_1", "warm_repeat_2", "warm_repeat_3", "warm_repeat_4"))
        self.assertTrue(self.runner.retry_disabled_for(args.variants, args.lost_reruns))

    def check_once(self, launches=1):
        self.restore.assert_called_once_with()
        self.assertEqual(self.tools.count("restore-launch"), launches)
        self.assertEqual(dict(os.environ), self.parent_environment)
        self.assertIs(sys.argv, self.parent_argv)
        self.assertEqual(Path.cwd(), self.parent_cwd)

    def test_preflight_failure_never_stops(self):
        self.runner.staged_binary_pin_problems.return_value = [{"message": "pin mismatch"}]
        with self.assertRaisesRegex(op.OperationRefused, "pin mismatch"):
            op.execute_fixed_window()
        self.assertEqual(self.tools, [])
        self.restore.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_dangling_output_refused(self):
        self.out.symlink_to(self.root / "missing")
        with self.assertRaisesRegex(op.OperationRefused, "output already exists"):
            op.execute_fixed_window()
        self.assertEqual(self.tools, [])
        self.begin.assert_not_called()

    def test_failed_stop_recovers_once(self):
        self.stop_result = 1
        with self.assertRaisesRegex(self.guard.HandoffError, "standalone stop failed"):
            op.execute_fixed_window()
        self.check_once()
        self.runner.main.assert_not_called()

    def test_failed_ss_with_empty_stdout_never_enters_runner(self):
        self.ss_results[0] = 2
        with self.assertRaisesRegex(self.guard.HandoffError, "quiet check failed"):
            op.execute_fixed_window()
        self.assertEqual(self.tools[:3], ["stop", "quiet", "stop"])
        self.runner.main.assert_not_called()
        self.check_once()

    def test_real_runner_prepare_failure_recovers_once(self):
        self.runner.staged_binary_pin_problems.side_effect = [[], [{"message": "prepare pin mismatch"}]]
        self.runner.prepare = Mock(wraps=self.real_prepare)
        with self.assertRaisesRegex(RuntimeError, "prepare pin mismatch"):
            op.execute_fixed_window()
        self.runner.main.assert_called_once_with()
        self.runner.run_ladder.assert_not_called()
        self.assertTrue((self.out / "logs/boot-normal.log").is_file())
        self.assertTrue((self.out / "records/prepare_refusal.json").is_file())
        self.assertTrue((self.out / "records/restore.json").is_file())
        self.check_once()

    def test_real_runner_finally_restores_once_after_variant_failure(self):
        self.runner.run_variant.side_effect = ValueError("variant failed")
        with self.assertRaisesRegex(ValueError, "variant failed"):
            op.execute_fixed_window()
        self.runner.run_ladder.assert_called_once()
        self.check_once()
        self.assertTrue(json.loads((self.out / "ladder_status.json").read_text())["restore_ok"])

    def test_undrained_refusal_does_not_retry_recovery(self):
        self.runner.drain_ok.side_effect = [True] * 6 + [False] * 2
        with self.assertRaises(self.runner.RestoreRefused):
            op.execute_fixed_window()
        self.assertEqual(self.tools.count("stop"), 3)
        self.check_once(launches=0)
        self.assertNotIn("restore_ok", json.loads((self.out / "ladder_status.json").read_text()))

    def test_restore_normal_return_with_failed_health_is_error(self):
        self.runner.wait_health.return_value = (False, "failed health fixture")
        with self.assertRaisesRegex(op.OperationRefused, "did not verify production"):
            op.execute_fixed_window()
        self.check_once()
        evidence = json.loads((self.out / "records/checked_restore_evidence.json").read_text())
        self.assertIs(evidence["health_probes"][0]["ok"], False)
        self.assertNotIn("restore_ok", json.loads((self.out / "ladder_status.json").read_text()))

    def test_success_does_not_claim_swift_completion(self):
        def measurement(*_):
            self.assertEqual(dict(os.environ), self.expected_environment)
            return {"variant": "fastest_looped_speed", "status": "pass"}

        self.runner.run_variant.side_effect = measurement
        status = op.execute_fixed_window()
        self.check_once()
        self.runner.run_variant.assert_called_once_with("fastest_looped_speed", 0, "on")
        self.assertIs(status["restore_verified"], True)
        self.assertIs(status["swift_completion_verified"], False)
