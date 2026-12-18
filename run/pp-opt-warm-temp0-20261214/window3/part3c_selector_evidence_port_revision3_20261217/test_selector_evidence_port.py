import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import urllib.request
from unittest import TestCase
from unittest.mock import patch

import selector_evidence_port as port

ADAPTER = "/mnt/srcds/Strata/run/pp-opt-isolated-20261212/adapter/ckpt_final.safetensors"
BOOT = (
    "adapter loaded sha256=021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602\n"
    f"strata generate: loop adapter loaded (fixture) from {ADAPTER}\n"
    "loop depth fixed T=2 (adapter declares 1)\n"
    "strata prefill: HIP device 0 gfx906 - fixture\n"
    "strata prefill: HIP device 1 gfx906 - fixture\n"
)
CHILD = dict(pid=987654, stat_start_ticks=99, sha256="d995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2",
             exe="/mnt/srcds/Strata-wt-stack-s123-r2/build-stage-bin/rpcw-hip/strata")
HELPER = "bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b"
QSA = "strata prefill: QSA layers: norm + rope in one pass on, attention gate in the attention epilogue off\n"
AUDITS = ("verify: loop plan audit ok: stage [0,30) visits 2 passes {0,1}\n"
          "verify: loop plan audit ok: stage [30,60) visits 2 passes {0,1}\n")
MARKERS = {
    "0": "",
    "1": "qsa select: FP32 tiled scorer (STRATA_SELECT_SIMT=1), tiles 32/64/32/4\n",
    "2": "qsa select: FP32 tiled scorer (STRATA_SELECT_SIMT=2), tiles simt2 32x128 (#2071)\n",
}
TOOK = [f"strata {tag}: STRATA_PREFILL_ATOMICS=not_allowed: test (the pin took)\n"
        for tag in ("prefill gemm", "loop_adapter")]
OFF = [f"strata {tag}: STRATA_PREFILL_ATOMICS='' is not 'not_allowed': the pin is OFF\n"
       for tag in ("prefill gemm", "loop_adapter")]
ECHO = ("[strata] sampling defaults from the config: temperature=1.0, top_k=20, "
        "top_p=0.95, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0\n")
BOOT_SCAN_LISTS = ("pin_failed", "prefill_pin_took", "loop_pin_took", "on_readback", "claim_batch_1",
                   "claim_batch_armed_lines", "refusal_lines", "split_across_lines", "split_dense_lines",
                   "prefill_pin_off", "loop_pin_off")


class OfflineWindow:
    def __init__(self, out, mode="1", **changes):
        self.out = out
        self.mode = mode
        self.changes = changes
        self.requests = []
        self.calls = []
        self.adir = out / port.ARM
        self.engine_log = self.adir / "logs/engine.log"
        self.server_log = self.adir / "logs/server.log"
        self.tokens = self.adir / "tokens.txt"
        self.id_reads = 0

    def append(self, path, text):
        with path.open("ab") as file:
            file.write(text.encode())

    def boot(self, adir, variant):
        self.calls.append("boot")
        if self.changes.get("boot_crash"):
            raise RuntimeError("fixture boot failed")
        assert (adir, variant) == (self.adir, port.ARM)
        self.engine_log.write_text(BOOT + self.changes.get("prefix", ""))
        self.server_log.write_text(self.changes.get("echo", ECHO))
        scan = {**{key: [] for key in BOOT_SCAN_LISTS}, "warm_flag_supported": False,
                "on_readback_share_zero": False, "on_readback_mtmin_one": False}
        cfg = self.adir / "window-config.json"
        self.config = json.loads(cfg.read_text())
        if self.changes.get("config_drift"):
            cfg.write_text("{}")
        record = {"engine": CHILD, "problems": self.changes.get("boot_problems", []), "pin_scan": scan,
                  "env": {port.ATOMICS: None}, "child_env_capture_ok": True, "helper_disk_sha256": HELPER}
        record.update(self.changes.get("boot_override", {}))
        for key in self.changes.get("boot_omit", ()):
            del record[key]
        return record

    def proc(self, pid):
        assert pid == CHILD["pid"]
        self.id_reads += 1
        if self.id_reads == self.changes.get("changed_at"):
            return {**CHILD, "stat_start_ticks": 100}
        return dict(CHILD)

    def environ(self, pid):
        assert pid == CHILD["pid"]
        if self.changes.get("read_error"):
            raise OSError("fixture child environ unavailable")
        if "raw_env" in self.changes:
            return self.changes["raw_env"]
        env = {port.SELECTOR: self.mode, "HSA_OVERRIDE_GFX_VERSION": "9.0.6",
               "STRATA_POOL_SCAN_RESIST": "1", "STRATA_PREFILL_CPU_SHARE": "auto",
               "STRATA_PREFILL_HELPER": "1", **self.changes.get("env", {})}
        return b"".join(f"{k}={v}\0".encode() for k, v in env.items() if v is not None) + self.changes.get("extra_env", b"")

    def post(self, body):
        i = len(self.requests)
        self.requests.append(body)
        assert i < 5, "sixth request"
        change = self.changes if i == self.changes.get("at", 0) else {}
        marker = change.get("marker", MARKERS[self.mode] if i == 0 else "")
        route = (AUDITS + marker + change.get("qsa", QSA)) if i == 0 else marker
        count = change.get("count", 2)
        draft = change.get("draft", "drafts accepted 1 of 2")
        summary = (f"strata serve: prompt 154734 tokens = 0 reused + 154734 read in 1000 ms (10.0 tok/s), "
                   f"{count} generated in 100 ms (20.0 tok/s), {draft} "
                   f"helper=reqs=1 rows=2 bytes=3 timeouts={change.get('timeouts',0)} fallbacks=0\n")
        self.append(self.engine_log, route + change.get("extra_line", "") + change.get("summary", summary))
        self.append(self.tokens, f"T 0 {20+i}\nT 1 {change.get('last_token',248044)}\n")
        usage = {"completion_tokens": count, "prompt_tokens": 154734, "prompt_tokens_details": {"cached_tokens": 0}}
        if change.get("response_failure"):
            return 500, {}, "fixture response failure", 0.1
        return 200, {"choices": [{"message": {"content": "fixture"}, "finish_reason": change.get("finish", "stop")}],
                     "usage": usage}, "", 0.1

    def health(self, timeout):
        self.calls.append("health")
        if self.calls.count("health") == 1:
            if self.changes.get("tamper_evidence"):
                p = self.adir / "records/leg_warmup.selector-evidence.json"
                if self.changes["tamper_evidence"] == "missing":
                    p.unlink()
                else:
                    p.write_text("{}")
            if self.changes.get("tamper_raw"):
                data = self.engine_log.read_bytes()
                self.engine_log.write_bytes(data.replace(b"1000 ms", b"1001 ms"))
            self.append(self.engine_log, self.changes.get("interleg", ""))
        return (not self.changes.get("health_failed"), "fixture")

    def event(self, name, value):
        self.calls.append(name)
        return value

    def restore(self):
        self.calls.append("restore")
        if self.changes.get("restore_failed"):
            raise RuntimeError("fixture restore failed")

    def callbacks(self):
        return dict(standalone_stop=lambda: self.event("standalone", self.changes.get("standalone", 0)),
                    independent_quiet=lambda: self.event("quiet", self.changes.get("quiet", True)),
                    checked_restore=self.restore, stop_stack=lambda: self.event("stop_stack", 0),
                    boot=self.boot, wait_health=self.health, post_chat_body=self.post,
                    engine_pid=lambda: CHILD["pid"], proc_sha_and_ticks=self.proc, read_environ=self.environ,
                    proc_mem=lambda _: {}, host_mem=lambda: {}, vram_snapshot=lambda: {},
                    newest_server_log=lambda: self.server_log, start_leg_sampler=lambda *_: {},
                    stop_leg_sampler=lambda _: {}, reset_rss_peak=lambda _: None, sleep=lambda _: None)

    def run(self, **overrides):
        return port.execute_selector_window(out=self.out, mode=self.mode, **(self.callbacks() | overrides))

    def saved(self, name="warmup"):
        return json.loads((self.adir / f"records/leg_{name}.selector-evidence.json").read_text())


class PortTest(TestCase):
    def setUp(self):
        fixture = self.enterContext(TemporaryDirectory(prefix="offline_", dir=port.HERE))
        self.out = Path(fixture)
        self.out.rmdir()
        real_run = subprocess.run

        def offline_source_only(args, **kwargs):
            self.assertEqual(args[:2], ["git", "show"], f"unexpected live command: {args!r}")
            return real_run(args, **kwargs)

        self.enterContext(patch.object(subprocess, "run", side_effect=offline_source_only))
        self.enterContext(patch.object(urllib.request, "urlopen", side_effect=AssertionError("live request")))

    def window(self, mode="1", **changes):
        if self.out.exists():
            fixture = self.enterContext(TemporaryDirectory(prefix="offline_", dir=port.HERE))
            self.out = Path(fixture)
            self.out.rmdir()
        return OfflineWindow(self.out, mode, **changes)

    def result(self, window, requests, status="lost"):
        result = window.run()
        self.assertTrue(result["restore_verified"])
        self.assertFalse(result["swift_completion_verified"])
        (variant,) = result["measurement"]["variants"]
        (attempt,) = variant["attempts"]
        self.assertEqual((variant["status"], variant["retries_used"], variant["burns"]), (status, 0, 0))
        self.assertEqual(len(window.requests), requests)
        self.assertEqual(window.calls[:3], ["standalone", "quiet", "boot"])
        self.assertEqual(window.calls[-2:], ["stop_stack", "restore"])
        self.assertEqual(window.calls.count("restore"), 1)
        return attempt

    def refused(self, why, requests=0, mode="1", **changes):
        window = self.window(mode, **changes)
        attempt = self.result(window, requests)
        self.assertIn(why, json.dumps(attempt))
        return window

    def test_modes_and_exact_five_legs(self):
        for mode in ("0", "1", "2"):
            with self.subTest(mode=mode):
                window = self.window(mode)
                attempt = self.result(window, 5, "pass")
                self.assertEqual(window.calls.count("health"), 4)
                self.assertEqual(window.config["env"][port.SELECTOR], mode)
                self.assertTrue(set(port.SELECTOR_ABSENT) <= set(window.config["env_unset"]))
                self.assertTrue(attempt["pin_evidence_gates"]["all_five_atomics_absences_captured"])
                self.assertEqual(set(attempt["verified_leg_gates"]), set(port.LEGS))
                for i, name in enumerate(port.LEGS):
                    self.assertEqual(window.requests[i]["temperature"], 1.0)
                    evidence = window.saved(name)
                    self.assertTrue(evidence["natural_eos"]["ok"])
                    self.assertEqual(evidence["selector_env"]["present"][port.SELECTOR], mode)
                    self.assertTrue(set(port.SELECTOR_ABSENT) <= set(evidence["selector_env"]["absent"]))
                    self.assertEqual(evidence["atomics_env"]["absent"], [port.ATOMICS])
                    self.assertNotIn(port.ATOMICS, evidence["selector_env"]["absent"])
                    span = evidence["evidence"].get("marker_raw_offsets")
                    if i == 0 and mode != "0":
                        self.assertEqual(window.engine_log.read_bytes()[slice(*span)], MARKERS[mode].encode())
                    else:
                        self.assertIsNone(span)

    def test_absence_is_not_empty_zero_or_default(self):
        for key in port.SELECTOR_ABSENT + port.COMMON_ABSENT:
            for value in ("", "0", "default"):
                with self.subTest(key=key, value=value):
                    window = self.refused("selector_env_expected_absent", env={key: value})
                    self.assertIn(key, window.saved()["reason"])

    def test_mode_must_be_explicit_including_zero(self):
        for mode, value in (("0", None), ("0", ""), ("1", "2"), ("2", "1")):
            with self.subTest(mode=mode, value=value):
                self.refused("selector_env_value", mode=mode, env={port.SELECTOR: value})

    def test_wrong_missing_late_duplicate_and_silent_markers(self):
        for mode, marker in (("1", MARKERS["2"]), ("2", MARKERS["1"]), ("2", ""),
                             ("1", MARKERS["1"] * 2), ("0", MARKERS["1"])):
            with self.subTest(mode=mode, marker=marker):
                self.refused("selector_route_evidence", 1, mode, marker=marker)
        self.refused("unexpected late selector marker", 2, marker=MARKERS["1"], at=1)
        self.refused("earlier request or selector evidence", 1, prefix=MARKERS["1"])
        self.refused("out-of-order first SIMT", 1, marker=QSA + MARKERS["1"], qsa="")
        self.refused("unbound_request_evidence", 1, interleg=MARKERS["1"])
        self.refused("unbound_log_offsets", 1, interleg="partial log")
        self.result(self.window(interleg="ordinary log line\n"), 5, "pass")

    def test_route_refusals(self):
        for changes, reason in (({"qsa": ""}, "do not locate run_impl"),
                                ({"summary": ""}, "missing/ambiguous successful prompt summary"),
                                ({"count": 0}, "prompt summary does not match"),
                                ({"extra_line": "strata batch: co-read\n"}, "alternate route"),
                                ({"extra_line": "retry\n"}, "without retries"),
                                ({"prefix": "strata prefill: HIP device 0 gfx906 - repeat\n"}, "gfx906 startup")):
            with self.subTest(reason=reason):
                self.refused(reason, 1, **changes)

    def test_atomics_has_independent_environment_and_log_refusals(self):
        for v in ("", "0", "default", "not_allowed"):
            self.refused("atomics_expected_absent", env={port.ATOMICS: v})
        for line in TOOK + OFF + ["prefill gemm: cublasSetAtomicsMode: cuBLAS status 7\n", "pin FAILED\n"]:
            with self.subTest(line=line):
                self.refused("boot_pin_evidence_contradiction", prefix=line)
                self.refused("atomics_log_contradiction", 1, extra_line=line)
                self.refused("atomics_log_contradiction", 5, extra_line=line, at=4)

    def test_literal_not_allowed_profile_has_no_selector_dependency(self):
        key = port.ATOMICS.encode()
        self.assertEqual(port.atomics_environment({key: b"not_allowed"}, "not_allowed")["present"],
                         {port.ATOMICS: "not_allowed"})
        for env in ({}, {key: b""}, {key: b"0"}, {key: b"NOT_ALLOWED"}, {key: b"not_allowed "}):
            with self.assertRaisesRegex(port.Refusal, "atomics_expected_literal_not_allowed"):
                port.atomics_environment(env, "not_allowed")
        self.assertTrue(all(port.atomics_log_gates("".join(TOOK).encode(), "not_allowed", final=True).values()))
        self.assertFalse(port.atomics_log_gates(TOOK[0].encode(), "not_allowed", final=True)["loop_pin_took_present"])
        for evaluate in (lambda: port.atomics_environment({}, "unexpected"),
                         lambda: port.atomics_log_gates(b"", "unexpected")):
            with self.assertRaisesRegex(port.Refusal, "invalid_atomics_profile"):
                evaluate()

    def test_strict_child_capture_and_identity(self):
        self.refused("child_capture_unavailable", read_error=True)
        for raw in (b"", b"A=1", "A=1\0"):
            self.refused("child_environment_format", raw_env=raw)
        for extra in (b"BROKEN\0", b"=bad\0", b"STRATA_SELECT_SIMT=1\0", b"\0"):
            self.refused("child_environment_entry", extra_env=extra)
        self.refused("child_capture_identity", changed_at=3)
        self.refused("same_process=False", 1, changed_at=4)
        self.refused("boot_evidence_invalid", boot_problems=["fixture"])
        self.refused("request_config_drift", config_drift=True)

    def test_boot_proof_is_mandatory_and_recovers_before_any_post(self):
        for changes, reason in (
            ({"boot_omit": ["child_env_capture_ok"]}, "boot_atomics_capture_missing"),
            ({"boot_override": {"child_env_capture_ok": False}}, "boot_atomics_capture_missing"),
            ({"boot_override": {"env": {}}}, "boot_atomics_key_missing"),
            ({"boot_override": {"env": {port.ATOMICS: "not_allowed"}}}, "boot_atomics_expected_absent"),
            ({"boot_override": {"env": {port.ATOMICS: ""}}}, "boot_atomics_expected_absent"),
            ({"boot_omit": ["pin_scan"]}, "boot_pin_scan_invalid"),
            ({"boot_override": {"pin_scan": {}}}, "boot_pin_scan_invalid"),
            ({"boot_override": {"engine": {**CHILD, "sha256": "wrong"}}}, "boot_evidence_invalid"),
            ({"boot_override": {"helper_disk_sha256": "wrong"}}, "boot_evidence_invalid"),
            ({"boot_omit": ["problems"]}, "boot_evidence_invalid"),
        ):
            with self.subTest(changes=changes):
                window = self.window(**changes)
                attempt = self.result(window, 0)
                self.assertEqual(attempt["status"], "boot_failed")
                self.assertIn(reason, attempt["error"])
                self.assertEqual(window.id_reads, 0)

    def test_contradictory_boot_scan_record_refuses_even_with_clean_log(self):
        scan = {**{key: [] for key in BOOT_SCAN_LISTS}, "warm_flag_supported": False,
                "on_readback_share_zero": False, "on_readback_mtmin_one": False,
                "prefill_pin_took": TOOK[:1]}
        window = self.window(boot_override={"pin_scan": scan})
        attempt = self.result(window, 0)
        self.assertEqual(attempt["status"], "boot_failed")
        self.assertIn("boot_pin_evidence_contradiction", attempt["error"])
        self.assertIn("unexpected_prefill_pin_took_absent", attempt["error"])
        self.assertEqual(window.id_reads, 0)

    def test_individually_passing_boot_scans_must_agree(self):
        scan = {**{key: [] for key in BOOT_SCAN_LISTS}, "warm_flag_supported": True,
                "on_readback": ["fixture ON readback"], "claim_batch_1": ["fixture claim batch 1"],
                "on_readback_share_zero": True, "on_readback_mtmin_one": True}
        window = self.window(boot_override={"pin_scan": scan})
        attempt = self.result(window, 0)
        self.assertEqual(attempt["status"], "boot_failed")
        self.assertIn("boot_pin_evidence_contradiction: returned pin scan disagrees with boot log scan",
                      attempt["error"])
        self.assertEqual(window.id_reads, 0)

    def test_positive_drafts_pass_without_proven_natural_eos(self):
        window = self.window(last_token=100)
        attempt = self.result(window, 5, "pass")
        self.assertFalse(window.saved()["natural_eos"]["ok"])
        self.assertFalse(attempt["early_natural_eos"]["warmup"]["ok"])
        self.assertEqual(attempt["draft_gates_waived_for_early_eos"], [])
        for name in port.LEGS:
            self.assertIn("natural_eos", window.saved(name))

    def test_early_eos_waives_only_positive_draft_count_gates(self):
        attempt = self.result(self.window(draft="drafts accepted 0 of 0"), 5, "pass")
        self.assertEqual(attempt["draft_gates_waived_for_early_eos"], ["warmup"])
        gates = attempt["verified_leg_gates"]["warmup"]
        self.assertEqual({k for k, ok in gates.items() if not ok}, {"drafts_offered_gt0", "drafts_accepted_gt0"})
        for draft in ("drafts unavailable", "drafts accepted 2 of 1"):
            self.refused("warmup:drafts_counts_valid", 5, draft=draft)
        self.refused("warmup:helper_timeouts_zero", 5, draft="drafts accepted 0 of 0", timeouts=1)
        window = self.window(draft="drafts accepted 0 of 0", last_token=100)
        attempt = self.result(window, 5)
        self.assertFalse(window.saved()["natural_eos"]["ok"])
        self.assertEqual(attempt["draft_gates_waived_for_early_eos"], [])
        self.assertEqual(set(attempt["invalid_evidence"]),
                         {"warmup:drafts_offered_gt0", "warmup:drafts_accepted_gt0"})

    def test_baseline_pin_and_retry_vetoes_are_unchanged(self):
        self.refused("pin:refusal_lines_absent", 5, extra_line="strata: --warm-repeat-determinism: read-back mismatch: test\n")
        self.refused("pin:claim_batch_other_than_1_absent", 5, extra_line="strata: prefill helper: claim batch 2 armed\n")
        self.refused("fixture boot failed", boot_crash=True)
        window = self.refused("status=500", 1, response_failure=True)
        leg = json.loads((window.adir / "records/leg_warmup.json").read_text())
        self.assertEqual(leg["http_error"], "fixture response failure")
        self.refused("health lost between legs", 1, health_failed=True)

    def test_final_evidence_rechecks_not_waivable(self):
        self.refused("saved_evidence_unreadable", 5, tamper_evidence="missing")
        self.refused("saved_evidence_drift", 5, tamper_evidence="changed")
        self.refused("request_log_drift", 5, tamper_raw=True)

    def test_callbacks_are_mandatory_before_any_other_action(self):
        window = self.window()
        for name in port.LIFECYCLE + port.RUNTIME:
            with self.subTest(name=name), self.assertRaisesRegex(port.Refusal, f"callbacks_missing: {name}"):
                window.run(**{name: None})
        with self.assertRaisesRegex(port.Refusal, "callbacks_unknown"):
            window.run(rogue=lambda: None)
        self.assertEqual(window.calls, [])
        self.assertFalse(window.out.exists())

    def test_invalid_mode_and_output_are_refused(self):
        for mode in (0, "", "3", None):
            with self.assertRaisesRegex(port.Refusal, "invalid_selector_mode"):
                self.window(mode).run()
        window = self.window()
        cb = window.callbacks()
        with self.assertRaisesRegex(port.Refusal, "output_outside_port"):
            port.execute_selector_window(mode="1", out=port.WINDOW / "outside", **cb)
        window.out.symlink_to(window.out.with_name("no-such-fixture"))
        with self.assertRaisesRegex(port.Refusal, "output_not_fresh"):
            window.run()
        self.assertEqual(window.calls, [])

    def test_recovery_guard_stops_or_recovers_once(self):
        for changes, reason, calls in (
            ({"standalone": 1}, "standalone stop failed", ["standalone", "restore"]),
            ({"quiet": 1}, "independent quiet check failed", ["standalone", "quiet", "restore"]),
            ({"restore_failed": True}, "fixture restore failed", ["standalone", "quiet", "boot", *["health"]*4, "stop_stack", "restore"]),
        ):
            with self.subTest(reason=reason):
                window = self.window(**changes)
                with self.assertRaisesRegex(RuntimeError, reason):
                    window.run()
                self.assertEqual(window.calls, calls)

    def test_preflight_pins_refuse_before_callbacks(self):
        window = self.window()
        with patch.object(port, "BASELINE_SHA", "wrong"), self.assertRaisesRegex(port.Refusal, "pin_mismatch"):
            window.run()
        with patch.object(port, "BASELINE", window.out), self.assertRaisesRegex(port.Refusal, "pin_unreadable"):
            window.run()
        with patch.object(port, "LOOP_SOURCE_SHA", "wrong"), self.assertRaisesRegex(port.Refusal, "selector_source_pin"):
            window.run()
        self.assertEqual(window.calls, [])

    def test_hook_and_config_drift_refuse(self):
        with self.assertRaisesRegex(port.Refusal, "runner_hook_mismatch"):
            port.runner_hooks("def run_legs(): pass\ndef leg_evidence(): pass\n")
        with self.assertRaisesRegex(port.Refusal, "generated_config_drift"):
            port.configure({}, {"log": "old"}, "1", "new")

    def test_missing_or_incomplete_evidence_cannot_pass(self):
        load = port.load_pinned

        def instrument(*args, **kwargs):
            module = load(*args, **kwargs)
            if args[2] == "accepted_selector_runner":
                module.LEG_NAMES = port.LEGS[:-1]
            return module

        window = self.window()
        with patch.object(port, "load_pinned", side_effect=instrument):
            with self.assertRaisesRegex(port.Refusal, "five_leg_regime_mismatch"):
                window.run()
        self.assertEqual(window.calls, [])

        window = self.window()

        def drop_last(*args, **kwargs):
            module = load(*args, **kwargs)
            if args[2] == "accepted_selector_runner":
                actual = module.run_legs
                module.run_legs = lambda *a: actual(*a)[:-1]
            return module

        with patch.object(port, "load_pinned", side_effect=drop_last):
            attempt = self.result(window, 5)
        self.assertIn("incomplete_five_leg_evidence", attempt["error"])

    def test_sixth_candidate_refused_by_evidence_hook_before_post(self):
        window = self.window()
        real_before = port.Evidence.before

        def wrong_leg(evidence, adir, name, *rest):
            return real_before(evidence, adir, "sixth" if name == "warm_repeat_4" else name, *rest)

        with patch.object(port.Evidence, "before", new=wrong_leg):
            attempt = self.result(window, 4)
        self.assertIn("unexpected_request_leg: sixth", attempt["error"])

    def test_evidence_read_errors_are_named(self):
        window = self.window()
        read_bytes = Path.read_bytes

        def blocked_engine_log(path):
            if path == window.engine_log:
                raise OSError("fixture log unreadable")
            return read_bytes(path)

        with patch.object(Path, "read_bytes", new=blocked_engine_log):
            attempt = self.result(window, 0)
        self.assertIn("pre_request_evidence_io", attempt["error"])

        window = self.window()

        def blocked_after_request(path):
            if window.requests and path == window.engine_log:
                raise OSError("fixture log unreadable")
            return read_bytes(path)

        with patch.object(Path, "read_bytes", new=blocked_after_request):
            attempt = self.result(window, 1)
        self.assertIn("post_request_evidence_io", attempt["error"])

    def test_selector_capture_revalidation_refuses_wrong_record(self):
        actual = port.Evidence.capture
        for changed, reason in (({"identity": {**CHILD, "stat_start_ticks": 100}}, "selector_capture_identity"),
                                ({"absent": []}, "selector_capture_mismatch")):
            with self.subTest(reason=reason):
                window = self.window()

                def bad_capture(evidence, before):
                    selector, atomics = actual(evidence, before)
                    return selector | changed, atomics

                with patch.object(port.Evidence, "capture", new=bad_capture):
                    attempt = self.result(window, 1)
                self.assertIn(reason, attempt["error"])

    def test_body_and_staged_binary_pins_refuse(self):
        load = port.load_pinned

        def load_with_fault(fault):
            def instrument(*args, **kwargs):
                module = load(*args, **kwargs)
                if args[2] == "accepted_selector_runner":
                    fault(module)
                return module
            return instrument

        window = self.window()
        with patch.object(port, "load_pinned", side_effect=load_with_fault(lambda runner: setattr(
                runner, "staged_binary_pin_problems", lambda: [{"message": "fixture staged pin mismatch"}]))):
            with self.assertRaisesRegex(port.Refusal, "staged_binary_pin"):
                window.run()
        self.assertEqual(window.calls, [])

        def change_body(runner):
            real = runner.build_chat_body
            runner.build_chat_body = lambda *a: real(*a) | {"max_tokens": 3599}

        with patch.object(port, "load_pinned", side_effect=load_with_fault(change_body)):
            attempt = self.result(window, 0)
        self.assertIn("request_body_digest", attempt["error"])
