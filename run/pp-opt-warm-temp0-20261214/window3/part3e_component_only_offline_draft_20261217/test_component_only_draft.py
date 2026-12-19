import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import component_only_draft as draft


RAW = bytes(786432)
RAW_FNV = draft._fnv(RAW)
INPUT_FNV = "0123456789abcdef"


def load(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != draft.PINS[path]:
        raise AssertionError(f"source pin mismatch: {path}")
    module = ModuleType(path.stem)
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), vars(module))
    return module


class ComponentDraftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        draft.check_pins()

    def setUp(self):
        scratch = self.enterContext(TemporaryDirectory(dir=Path(__file__).resolve().parent))
        self.root = Path(scratch)
        changes = patch.multiple(draft, OUT=self.root / "out", REC=self.root / "rec")
        self.enterContext(changes)
        self.enterContext(patch.dict(draft.os.environ, draft.RUNTIME, clear=True))
        self.guard = load(draft.GUARD)
        self.recovery = load(draft.RECOVERY)
        self.binding = load(draft.BASE_BINDING)
        self.trace = []
        self.launch = Mock(side_effect=self.track("launcher", None))
        self.health = Mock(side_effect=self.track("health", (True, "mock OK")))
        self.port = Mock(side_effect=self.track("port", SimpleNamespace(returncode=0, stdout="", stderr="")))
        self.stop_result = Mock(side_effect=self.track("stop", SimpleNamespace(
            returncode=0, stdout="stop-all: before=0 after=0 — ALL STOPPED\n", stderr="")))
        self.completion = Mock(side_effect=self.track("completion", True))
        self.probe = Mock(side_effect=self.fake_probe)
        self.recovery.ROOT = self.root
        (self.root / "run").mkdir()
        self.recovery.log = Mock()
        self.recovery.proc_sha_and_ticks = Mock(return_value={"pid": 17, "sha256": draft.PINS[draft.PROD_ENGINE]})
        self.recovery.engine_pid = Mock(return_value=17)
        self.recovery.wait_health = self.health
        self.recovery.drain_ok = Mock(side_effect=self.track("drain", True))
        self.recovery.time = SimpleNamespace(sleep=Mock(), strftime=lambda _: "12:00:00")
        self.recovery.subprocess = SimpleNamespace(run=self.recovery_command, DEVNULL=None,
                                                    TimeoutExpired=subprocess.TimeoutExpired)
        self.binding.subprocess = SimpleNamespace(run=self.stop_result)
        self.connect = Mock()
        self.recovery.socket = SimpleNamespace(AF_UNIX=1, SOCK_STREAM=1, socket=lambda *_: SimpleNamespace(
            settimeout=Mock(), close=Mock(), connect=self.connect))
        for socket_name in self.recovery.PROD_RESTORE_SOCKETS:
            (self.root / "run" / socket_name).touch()
        self.guard.main = self.recovery.main = self.binding.execute_fixed_window = Mock(
            side_effect=AssertionError("no runner entrypoint"))
        self.restore = Mock(wraps=self.recovery.restore_after_drain)
        self.recovery.restore_after_drain = self.restore
        self.verify = Mock(wraps=self.recovery.restore_verification_failures)
        self.recovery.restore_verification_failures = self.verify
        self.enterContext(patch.object(draft, "check_pins"))

    def track(self, name, result):
        def call(*args, **kwargs):
            self.trace.append(name)
            return result
        return call

    def recovery_command(self, argv, **kwargs):
        if argv == ["ss", "-H", "-ltn", "sport = :8009"]:
            return self.port(argv, **kwargs)
        if argv[0:2] == ["bash", "-c"] and "--recover" in argv[2]:
            return self.launch(argv, **kwargs)
        raise AssertionError(f"unexpected subprocess: {argv}")

    def fake_probe(self, argv, *, env, fault=None):
        self.trace.append("probe")
        output = Path(argv[-1])
        arm, active, selected = draft.ARMS[self.trace.count("probe") - 1]
        assert output == draft.OUT / arm / "output.bin"
        assert argv == (str(draft.PROBE), "32", "65536", "20", str(output))
        expected = {**draft.RUNTIME, "STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE": "1",
                    "STRATA_GFX906_ATTN_REDUCE12_TRACE": "1"}
        if active:
            expected["STRATA_GFX906_ATTN_QUERY_SWIZZLE"] = "1"
        if selected:
            expected["STRATA_GFX906_ATTN_REDUCE12"] = "1"
        self.assertEqual(env, expected)
        raw = RAW if fault != "bytes" else b"\x01" + RAW[1:]
        output.write_bytes(raw if fault != "short" else raw[:-4])
        digest = "1123456789abcdef" if fault == "inputs" else INPUT_FNV
        out_digest = RAW_FNV if fault not in ("bytes", "digest") else (
            draft._fnv(raw) if fault == "bytes" else "1" * 16)
        out = ("device=Radeon VII arch=gfx906:sramecc+:xnack- nq=32 ctx=65536 cap=256 "
               "page_size=4 batch=32 reps=20 warmups=3\n"
               f"QUERY_SWIZZLE={'1' if active else '<unset>'} LANECELL=<unset> "
               "seed=7161736150524f42 masked_pages=0 masked_selected=0\n"
               f"INPUT_FNV1A64={digest} OUTPUT_FNV1A64={out_digest} "
               "output_floats=196608 output_bytes=786432\n")
        if fault != "pass":
            out += ("PASS finite_written_guards_and_repeat median_ms=1.000000 min_ms=1.000000 "
                    f"max_ms=1.000000 us_per_query=1.000000 output={output}\n")
        err = f"strata attn-query-swizzle: active={1-active if fault == 'active' else active} nq=32 cap=256 kv_mode=1 lane_cell=0\n"
        if (selected and fault != "selection_missing") or fault == "selection_leak":
            err += "strata attn-reduce12: selected=1 query_swizzle=1 kv_mode=1 nq=32 cap=256\n"
        if fault == "sync":
            err += "hipDeviceSynchronize(): mock failure\n"
        return SimpleNamespace(stdout=out.encode(), stderr=err.encode(), returncode=1 if fault == "exit" else 0)

    def exercise(self):
        out, stop = self.recovery.OUT, self.recovery.stop_stack
        result = draft.exercise(guard=self.guard, recovery=self.recovery, stop_binding=self.binding,
                                probe=self.probe, swift_completion=self.completion)
        self.assertIs(self.recovery.OUT, out)
        self.assertIs(self.recovery.stop_stack, stop)
        self.assertTrue((draft.REC / "component_status.json").is_file())
        self.restore.assert_called_once_with(clear_attention=True)
        return result

    def preflight_refuses(self):
        with self.assertRaises(draft.Refused):
            draft.exercise(guard=self.guard, recovery=self.recovery, stop_binding=self.binding,
                           probe=self.probe, swift_completion=self.completion)
        self.assertEqual(self.trace, [])
        self.restore.assert_not_called()

    def test_verified_window(self):
        result = self.exercise()
        self.assertEqual((result["workload"], result["recovery"], result["swift_completion"], result["window"]),
                         ("pass", "verified", "verified", "pass"))
        self.assertEqual(self.trace, ["stop", *(["drain", "port"] * 6), *(["probe"] * 3),
                                      "stop", *(["drain", "port"] * 6), "launcher", *(["health"] * 5), "completion"])
        self.verify.assert_called_once()
        self.assertEqual(len({arm["output_sha256"] for arm in result["arms"]}), 1)
        self.assertEqual(len({arm["input_fnv1a64"] for arm in result["arms"]}), 1)
        self.assertEqual(self.launch.call_args.kwargs["env"], draft.RUNTIME)
        self.assertEqual([call.args[0] for call in self.connect.call_args_list],
                         [str(self.root / "run" / name) for name in self.recovery.PROD_RESTORE_SOCKETS])

    def test_wrong_environment(self):
        draft.os.environ["STRATA_ATTN_MERGE_V2"] = ""
        self.preflight_refuses()

    def test_wrong_stop_binding(self):
        self.binding.__file__ = "unreviewed.py"
        self.preflight_refuses()

    def test_rejected_digest(self):
        draft.check_pins.side_effect = draft.Refused("pin mismatch")
        self.preflight_refuses()

    def test_out_is_dangling_link(self):
        draft.OUT.symlink_to(self.root / "missing")
        self.preflight_refuses()
        self.assertTrue(draft.OUT.is_symlink())
        self.assertFalse(draft.REC.exists())

    def test_rec_is_dangling_link(self):
        draft.REC.symlink_to(self.root / "missing")
        self.preflight_refuses()
        self.assertTrue(draft.REC.is_symlink())
        self.assertFalse(draft.OUT.exists())

    def test_alias_parent(self):
        real = self.root / "real"
        real.mkdir()
        alias = self.root / "alias"
        alias.symlink_to(real)
        with patch.object(draft, "OUT", alias / "out"):
            self.preflight_refuses()

    def test_nonquiet_stop_receipt_goes_to_recovery_without_quiet_or_probe(self):
        self.stop_result.side_effect = [SimpleNamespace(returncode=0, stdout="ambiguous\n", stderr=""),
                                       SimpleNamespace(returncode=0, stdout="stop-all: before=0 after=0 — ALL STOPPED\n", stderr="")]
        result = self.exercise()
        self.assertEqual(result["stop"]["exit_code"], 1)
        self.assertEqual((result["quiet"], result["workload"], result["recovery"], result["window"]),
                         ({}, "not_run", "verified", "failed"))
        self.probe.assert_not_called()
        self.launch.assert_called_once()

    def test_quiet_inspection_error_blocks_probe(self):
        self.port.side_effect = OSError("mock cannot read port")
        result = self.exercise()
        self.assertEqual((result["quiet"]["verified"], result["workload"], result["recovery"], result["window"]),
                         (False, "not_run", "failed", "failed"))
        self.assertIn("mock cannot read port", result["quiet"]["ss"]["error"])
        self.probe.assert_not_called()
        self.launch.assert_not_called()
        self.completion.assert_not_called()

    def test_bad_arm_evidence_and_parity_fail_closed(self):
        cases = {"active": 2, "selection_missing": 3, "selection_leak": 2, "pass": 2, "sync": 2,
                 "exit": 2, "short": 2, "digest": 2, "inputs": 2, "bytes": 2}
        for fault, at in cases.items():
            with self.subTest(fault=fault), patch.multiple(draft, OUT=self.root / fault, REC=self.root / (fault + "-rec")):
                self.trace.clear()
                self.restore.reset_mock()
                self.launch.reset_mock()
                self.probe.reset_mock()
                self.probe.side_effect = lambda argv, *, env: self.fake_probe(
                    argv, env=env, fault=fault if self.trace.count("probe") == at - 1 else None)
                result = self.exercise()
                self.assertEqual((result["workload"], result["recovery"], result["window"]),
                                 ("failed", "verified", "failed"))
                self.assertEqual(self.probe.call_count, at)
                self.assertEqual(result["arms"][-1]["status"], "failed")
                self.launch.assert_called_once()

    def test_restore_hash_failure_preserves_workload(self):
        self.recovery.proc_sha_and_ticks.return_value = {"pid": 17, "sha256": "0" * 64}
        result = self.exercise()
        self.assertEqual((result["workload"], result["recovery"], result["window"]), ("pass", "failed", "failed"))
        self.assertEqual(result["restore_failed_checks"], ["production_engine_sha256"])
        self.assertIn("0" * 64, (draft.REC / "records/restore.json").read_text())
        self.launch.assert_called_once()
        self.completion.assert_not_called()

    def test_restore_rejects_an_old_success_record(self):
        def stale_only(*, clear_attention):
            path = draft.REC / "records/restore.json"
            path.write_text('{"drain":true,"stop_exit_code":0,"engine":{"sha256":"' +
                            draft.PINS[draft.PROD_ENGINE] + '"},"helper_sockets":{' + ','.join(
                                f'"{name}":{{"exists":true,"accepts":true}}'
                                for name in self.recovery.PROD_RESTORE_SOCKETS) + '},"health_probes":[' +
                            ','.join(f'{{"i":{i},"ok":true}}' for i in range(5)) + ']}')
        self.restore.side_effect = stale_only
        result = self.exercise()
        self.verify.assert_called_once_with(None)
        self.assertEqual(result["restore_failed_checks"], ["missing_current_restore_evidence"])
        self.completion.assert_not_called()

    def test_swift_completion_failure_does_not_change_recovery_verdict(self):
        self.completion.side_effect = self.track("completion", False)
        result = self.exercise()
        self.assertEqual((result["workload"], result["recovery"], result["swift_completion"], result["window"]),
                         ("pass", "verified", "failed", "failed"))
        self.completion.assert_called_once()
        self.launch.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)