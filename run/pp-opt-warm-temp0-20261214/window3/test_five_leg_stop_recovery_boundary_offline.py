import ast
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock

from five_leg_stop_recovery_boundary import HandoffError, run_with_stop_recovery


class TestStopRecovery(TestCase):
    def setUp(self):
        self.stop = Mock(return_value=0)
        self.quiet = Mock(return_value=True)
        self.invoke = Mock()
        self.restore = Mock()
        self.calls = Mock()
        for name in ("stop", "quiet", "invoke", "restore"):
            self.calls.attach_mock(getattr(self, name), name)

    def run_boundary(self):
        return run_with_stop_recovery(
            standalone_stop=self.stop, independent_quiet=self.quiet,
            invoke_runner=self.invoke, checked_restore=self.restore,
        )

    def assert_order(self, *expected):
        self.assertEqual([call[0] for call in self.calls.mock_calls], list(expected))

    def test_nonzero_stop_recovers_once_without_quiet_or_runner(self):
        self.stop.return_value = 7
        with self.assertRaisesRegex(HandoffError, "stop failed"):
            self.run_boundary()
        self.assert_order("stop", "restore")

    def test_stop_exception_recovers_once(self):
        self.stop.side_effect = OSError("stop failed to execute")
        with self.assertRaisesRegex(OSError, "failed to execute"):
            self.run_boundary()
        self.assert_order("stop", "restore")

    def test_failed_ss_with_empty_stdout_recovers_once(self):
        self.assert_socket_failure_recovers_once(2, "")

    def test_successful_ss_with_listener_recovers_once(self):
        self.assert_socket_failure_recovers_once(0, "listener")

    def assert_socket_failure_recovers_once(self, code, stdout):
        canonical = Path(__file__).with_name("run_warm_temp0_ladder.boundary_candidate.py")
        tree = ast.parse(canonical.read_text(), filename=str(canonical))
        helpers = {"restore_port_free", "command_output_tail"}
        tree.body = [node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name in helpers]
        ss = Mock(return_value=SimpleNamespace(returncode=code, stdout=stdout, stderr=""))
        ns = {"subprocess": SimpleNamespace(run=ss), "log": Mock()}
        exec(compile(tree, str(canonical), "exec"), ns)
        evidence = {}
        self.quiet.side_effect = lambda: ns["restore_port_free"](evidence)
        with self.assertRaisesRegex(HandoffError, "quiet check failed"):
            self.run_boundary()
        self.assert_order("stop", "quiet", "restore")
        self.assertEqual(evidence["ss"]["exit_code"], code)
        self.assertEqual(ss.call_args.args[0][1:], ["-H", "-ltn", "sport = :8009"])

    def test_exec_failure_recovers_once(self):
        self.invoke.side_effect = OSError("exec failed")
        with self.assertRaisesRegex(OSError, "exec failed"):
            self.run_boundary()
        self.assert_order("stop", "quiet", "invoke", "restore")

    def test_prepare_system_exit_recovers_once(self):
        self.invoke.side_effect = SystemExit(2)
        with self.assertRaises(SystemExit) as raised:
            self.run_boundary()
        self.assertEqual(raised.exception.code, 2)
        self.assert_order("stop", "quiet", "invoke", "restore")

    def test_ctrl_c_after_stop_before_runner_cleanup_recovers_once(self):
        interruption = KeyboardInterrupt()
        self.invoke.side_effect = interruption
        with self.assertRaises(KeyboardInterrupt) as raised:
            self.run_boundary()
        self.assertIs(raised.exception, interruption)
        self.assert_order("stop", "quiet", "invoke", "restore")

    def test_runner_cleanup_can_return_without_repeat(self):
        def runner(recover):
            recover()
            return "measurement status"

        self.invoke.side_effect = runner
        self.assertEqual(self.run_boundary(), "measurement status")
        self.assert_order("stop", "quiet", "invoke", "restore")

    def test_runner_error_after_cleanup_does_not_repeat_restore(self):
        def runner(recover):
            try:
                raise ValueError("measurement failed")
            finally:
                recover()

        self.invoke.side_effect = runner
        with self.assertRaisesRegex(ValueError, "measurement failed"):
            self.run_boundary()
        self.assert_order("stop", "quiet", "invoke", "restore")

    def test_refused_restore_is_not_repeated(self):
        self.restore.side_effect = RuntimeError("refused undrained")
        self.invoke.side_effect = lambda recover: recover()
        with self.assertRaisesRegex(RuntimeError, "refused undrained"):
            self.run_boundary()
        self.assert_order("stop", "quiet", "invoke", "restore")

    def test_runner_cannot_hide_failed_recovery_by_returning(self):
        self.restore.side_effect = RuntimeError("refused undrained")

        def runner(recover):
            try:
                recover()
            except RuntimeError:
                return "not a successful handoff"

        self.invoke.side_effect = runner
        with self.assertRaisesRegex(HandoffError, "did not return successfully"):
            self.run_boundary()
        self.assert_order("stop", "quiet", "invoke", "restore")

    def test_early_failure_and_refused_restore_preserve_both_errors(self):
        self.restore.side_effect = RuntimeError("refused undrained")
        self.invoke.side_effect = OSError("prepare failed")
        with self.assertRaisesRegex(RuntimeError, "refused undrained") as raised:
            self.run_boundary()
        self.assertIsInstance(raised.exception.__context__, OSError)
        self.assert_order("stop", "quiet", "invoke", "restore")

    def test_runner_cannot_repeat_the_recovery_callback(self):
        def runner(recover):
            recover()
            recover()

        self.invoke.side_effect = runner
        with self.assertRaisesRegex(HandoffError, "will not repeat"):
            self.run_boundary()
        self.assert_order("stop", "quiet", "invoke", "restore")

    def test_runner_return_without_cleanup_is_not_success(self):
        with self.assertRaisesRegex(HandoffError, "without entering checked recovery"):
            self.run_boundary()
        self.assert_order("stop", "quiet", "invoke", "restore")


if __name__ == "__main__":
    main()
