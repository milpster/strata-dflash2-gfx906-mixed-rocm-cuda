#!/usr/bin/env python3
"""Offline self-test for the three safety rules (no prod, no HTTP).

1. trace_evidence counts only shared == min(n, T), records shape, and never
   treats a divergent prefix or displaced traffic as a refusal.
2. Capture refuses a source with nlink != 1 and accepts a byte copy, with
   source and destination sha256 equal and nlink 1 on both sides.
3. The runbook records the restore obligation BEFORE the first destructive
   step: if stop_pair raises, the finally block still boots the champion back
   and the run does not report success.
4. The restore stops every --serve engine, not only the window engine: a
   STEP 1 failure can leave the champion engine running with no window engine,
   and the empty-GPU assertion must refuse to boot while any engine survives.
"""
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("p0", HERE / "phase0_window.py")
p0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p0)

fail = 0
def check(ok, msg):
    global fail
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fail += 1

# --- 1. trace evidence ---------------------------------------------------
def trace(T, n, shared, deepest, selected):
    return p0.parse_trace_line(
        f"[disk-best] serial=1 T={T} n={n} shared={shared} K={shared} a=1 b=2 "
        f"ckpts=6 deepest_ckpt={deepest} full=x ckpt=y selected={selected}")

r2 = p0.trace_evidence(trace(156402, 154734, 154734, 154727, 154727),
                       154734, 0, False, "unique-prompt-in-range", "")
check(r2["valid"] and r2["prefix_valid"] and r2["counted"] and r2["cold_discard"]
      and r2["shape"] == "regenerate" and r2["reproduction"],
      "R2 replay: shared==n<T, regenerate, prefix_valid/counted, reproduction (no n-5)")
r2_ok = p0.trace_evidence(trace(156402, 154734, 154734, 154730, 154730),
                          154734, 0, False, "unique-prompt-in-range", "")
check(r2_ok["valid"] and r2_ok["counted"] and r2_ok["reproduction"],
      "R2 replay with deepest >= n-5: reproduction")
r2_hit = p0.trace_evidence(trace(156402, 154734, 154734, 154727, 154727),
                           154734, 154727, True, "unique-prompt-in-range", "")
check(r2_hit["valid"] and not r2_hit["cold_discard"] and not r2_hit["reproduction"],
      "R2 replay with a restore: valid, not cold, not a reproduction")
c1 = p0.trace_evidence(trace(156402, 156437, 156402, 154727, 156402),
                       156437, 0, True, "unique-prompt-in-range", "")
check(c1["valid"] and c1["prefix_valid"] and c1["counted"]
      and c1["shape"] == "continuation" and not c1["reproduction"],
      "C1 continuation: shared==T<n, continuation, counted; restore blocks reproduction")
r2b = p0.trace_evidence(trace(156402, 154734, 1000, 154727, 0),
                        154734, 0, False, "unique-prompt-in-range", "")
check((not r2b["valid"]) and (not r2b["counted"]) and r2b["shape"] == "none"
      and not r2b["reproduction"],
      "R2b edited prefix: shared<min(T,n) is invalid by construction, never a reproduction")
a2_old = p0.trace_evidence(trace(156402, 173368, 1, 154727, 0),
                           173368, 0, False, "unique-prompt-in-range", "")
check(not a2_old["valid"] and not a2_old["counted"],
      "foreign 173k line: shared=1 is invalid, never a refusal")
disp = p0.trace_evidence(trace(156402, 173368, 1, 154727, 0),
                         173368, 0, False, "displaced-by-external-traffic",
                         "the leg's own prompt cannot be matched to its own n")
check((not disp["valid"]) and (not disp["prefix_valid"]) and (not disp["counted"])
      and not disp["reproduction"]
      and disp["invalid"] == "displaced by external traffic",
      "displaced by external traffic: invalid, never counted")

# --- 2. capture copy -----------------------------------------------------
out = HERE / "out" / "selftest-safety"
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True, exist_ok=True)
args = Namespace(max_copy_gib=1.0, min_free_gib=0.0, max_captures=4)
cap = p0.Capture(args, out)

# hardlinked source must be REFUSED
src_link = out / "conv-9.sess"
src_link.write_bytes(b"not a real sess" * 64)
other = out / "conv-9-other-name.bin"
try:
    os.unlink(other)
except OSError:
    pass
os.link(src_link, other)
rec = cap.capture_park("T", {"path": str(src_link), "tokens": 1}, 0, "")
check(rec is None and not (out / "evidence" / "T-conv-9-1t-0.sess").exists(),
      "hardlinked source: capture refused, no evidence file")

# a lone source is copied, sha equal, nlink 1/1
os.unlink(other)
rec = cap.capture_park("T", {"path": str(src_link), "tokens": 1}, 0, "")
check(rec is not None and rec["mode"] == "copy",
      "lone source: byte copy accepted")
if rec:
    check(rec["sha256"] == rec["dest_sha256"],
          "copy: source and destination sha256 equal")
    check(rec["source_nlink"] == 1 and rec["dest_nlink"] == 1,
          "copy: nlink 1 on both sides")
    check(Path(rec["capture"]).stat().st_nlink == 1,
          "copy: evidence file nlink == 1")

# --- 3. restore obligation is recorded before the first destructive step --
# Drive main() with an offline stand-in for Runbook so nothing is stopped or
# booted; the recorded method sequence is the evidence.  SELFTEST_RUNBOOK_RUNNER
# lets this run against a scratch copy of the runbook (used to prove the check
# fails when the assignment is below the stop call).
runner = Path(os.environ.get("SELFTEST_RUNBOOK_RUNNER",
                             HERE / "run_phase0_window.py"))
rspec = importlib.util.spec_from_file_location("rb", runner)
rb = importlib.util.module_from_spec(rspec)
rspec.loader.exec_module(rb)
REAL_PARITY_GATE = rb.Runbook.parity_gate


class FakeRunbook(rb.Runbook):
    """Records runbook steps; never touches a process, port, socket or binary."""
    seq: list = []
    stop_failures = 0
    stop_engine_sets: list = []
    engine_remains_after_stop = False
    window_engine_missing = False
    champion_rc = 0
    champion_raise = False
    legs_rc = 0
    real_parity_probe = False
    champion_meta = None
    last_comparison = None
    last = None

    def __init__(self, execute, out, legs="", repeat=3, window_bin=None,
                 window_sha="", parity_gate=True, parity_script=None,
                 window_args=None):
        self.execute = execute
        self.out = Path(out)
        self.lines: list = []
        self.parity_gate_enabled = parity_gate
        self.parity_script = Path(parity_script) if parity_script else rb.PARITY_SCRIPT
        self.parity_probe: dict = {}
        self.champion_source = "live"
        self.comparison_text = ""
        self.boot_geometry = {}
        FakeRunbook.last = self

    def say(self, text=""):
        self.lines.append(text)

    def window_engine(self):
        if FakeRunbook.window_engine_missing:
            raise rb.StepError(2, "no window engine under the window bin")
        return self.out / "fake-window-engine"

    def preflight(self):
        return {"free_gib": 999.0}

    def snapshot_cache(self):
        FakeRunbook.seq.append("snapshot")

    def stop_pair(self, engines=None):
        FakeRunbook.seq.append("stop_pair")
        FakeRunbook.stop_engine_sets.append(tuple(engines or ()))
        if FakeRunbook.stop_failures > 0:
            FakeRunbook.stop_failures -= 1
            raise rb.StepError(
                3, "processes remain or the supervisor respawned after stop")

    def assert_restore_preconditions(self, engines):
        FakeRunbook.seq.append("restore-precheck")
        if FakeRunbook.engine_remains_after_stop:
            raise rb.StepError(
                5, f"engines still serve before the restore boot: {engines}")

    def parity_gate(self):
        FakeRunbook.seq.append("parity-gate")
        if FakeRunbook.real_parity_probe:
            REAL_PARITY_GATE(self)

    def prepare_window(self):
        FakeRunbook.seq.append("prepare-window")

    def boot(self, traced, window=False):
        FakeRunbook.seq.append("boot-traced" if traced else "restore-boot")
        return 0

    def verify_engine(self, traced, window=False):
        pass

    def verify_window_boot_log(self, log_start):
        FakeRunbook.seq.append("verify-window-boot-log")

    def capture_boot_vram(self):
        FakeRunbook.seq.append("capture-boot-vram")

    def record_prefill_geometry(self, log_start):
        FakeRunbook.seq.append("record-prefill-geometry")

    def run_legs(self):
        FakeRunbook.seq.append("legs")
        return FakeRunbook.legs_rc

    def run_champion_arm(self):
        FakeRunbook.seq.append("champion-arm")
        if FakeRunbook.champion_raise:
            raise rb.StepError(4, "champion arm harness exited 4")
        self.champion_arm_rc = FakeRunbook.champion_rc
        return FakeRunbook.champion_rc

    def compare_arms(self, window_dir, champion_dir):
        FakeRunbook.seq.append("compare")
        self.champion_arm_rc = FakeRunbook.champion_rc
        # Exercise the real metadata: the champion arm must be untraced.
        FakeRunbook.champion_meta = self.arm_meta(None, "champion")
        rc = FakeRunbook.champion_rc
        return {
            "result": "pass" if rc == 0 else "fail",
            "failed_classes": [] if rc == 0 else ["champion_arm_failed"],
            "reason": "" if rc == 0 else "champion arm harness exited %d" % rc,
            "detail": "",
            "deviations": [],
            "requests": {},
            "same_build_control": {},
            "cross_build": {},
            "gates": {},
            "window_arm": self.arm_meta(None, "window"),
            "champion_arm": FakeRunbook.champion_meta,
        }

    def write_comparison(self, result):
        FakeRunbook.seq.append("write-comparison")
        FakeRunbook.last_comparison = result

    def verify_normal_boot(self, log_start):
        FakeRunbook.seq.append("verify-normal-boot")


def drive_main(stop_failures, label, engine_remains_after_stop=False,
               window_engine_missing=False, champion_rc=0, champion_raise=False,
               legs_rc=0, real_parity_probe=False, state="running", extra_args=()):
    FakeRunbook.seq = []
    FakeRunbook.stop_engine_sets = []
    FakeRunbook.stop_failures = stop_failures
    FakeRunbook.engine_remains_after_stop = engine_remains_after_stop
    FakeRunbook.window_engine_missing = window_engine_missing
    FakeRunbook.champion_rc = champion_rc
    FakeRunbook.champion_raise = champion_raise
    FakeRunbook.legs_rc = legs_rc
    FakeRunbook.real_parity_probe = real_parity_probe
    FakeRunbook.champion_meta = None
    FakeRunbook.last_comparison = None
    out = HERE / "out" / "selftest-safety-restore" / label
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "supervisor.json").write_text(json.dumps({"state": state}),
                                         encoding="utf-8")
    real_runbook, real_argv, real_state = rb.Runbook, sys.argv, rb.STATE
    rb.Runbook = FakeRunbook
    rb.STATE = out / "supervisor.json"
    sys.argv = ["run_phase0_window.py", "--execute", "--out", str(out),
                *extra_args]
    try:
        return rb.main()
    finally:
        rb.Runbook, sys.argv, rb.STATE = real_runbook, real_argv, real_state


code_once = drive_main(1, "stop-raises-once")
check(code_once != 0,
      f"stop_pair raises: run does not report success (exit {code_once})")
check("restore-boot" in FakeRunbook.seq and "verify-normal-boot" in FakeRunbook.seq,
      "stop_pair raises: finally still boots the champion back")
check("restore-boot" in FakeRunbook.seq
      and FakeRunbook.seq.index("restore-boot") > FakeRunbook.seq.index("stop_pair"),
      "stop_pair raises: restore runs after the failed stop")
check(any("RESTORE OK" in ln for ln in FakeRunbook.last.lines),
      "stop_pair raises: prints RESTORE OK after the restore")

code_all = drive_main(99, "stop-and-restore-fail")
check(code_all != 0,
      f"restore also fails: run does not report success (exit {code_all})")
check("restore-boot" not in FakeRunbook.seq,
      "restore also fails: no boot is reported as done")
check(any("RESTORE FAILED" in ln and "NOT back on the champion boot" in ln
          for ln in FakeRunbook.last.lines),
      "restore also fails: RESTORE FAILED names the champion boot that is not back")

# --- 4. restore stops the champion engine, not only the window engine ------
# Case A: STEP 1 stop fails while the champion engine is still running and no
# window engine has been booted; the finally restore must target the champion.
code_orphan = drive_main(1, "champion-orphan", window_engine_missing=True)
restore_sets = [s for s in FakeRunbook.stop_engine_sets if s]
check(code_orphan != 0,
      f"champion orphan: run does not report success (exit {code_orphan})")
check(restore_sets and restore_sets[-1] == (rb.ENGINE,),
      "champion orphan: restore is asked to stop exactly the champion engine")
check("restore-precheck" in FakeRunbook.seq and "restore-boot" in FakeRunbook.seq,
      "champion orphan: precheck and restore boot both ran after the champion stop")
check(FakeRunbook.seq.index("restore-precheck") < FakeRunbook.seq.index("restore-boot"),
      "champion orphan: assertion runs before boot(traced=False)")

# Case B: the stop returns but an engine remains; the assertion must refuse to
# boot and the run must not report success.
code_remains = drive_main(0, "engine-remains", engine_remains_after_stop=True,
                          window_engine_missing=True)
check(code_remains != 0,
      f"engine remains: run does not report success (exit {code_remains})")
check("restore-boot" not in FakeRunbook.seq,
      "engine remains: no restore boot is attempted while an engine serves")
check(any("RESTORE FAILED" in ln for ln in FakeRunbook.last.lines),
      "engine remains: RESTORE FAILED is reported")

# --- 4b. STEP 5: champion arm on the untraced restore boot ----------------
code_ok = drive_main(0, "champion-arm-success")
check(code_ok == 0, f"champion arm success: run succeeds (exit {code_ok})")
seq = FakeRunbook.seq
check("restore-boot" in seq and "champion-arm" in seq and "compare" in seq,
      "champion arm success: restore boot, champion arm and compare all ran")
check("restore-boot" in seq and "champion-arm" in seq
      and seq.index("restore-boot") < seq.index("champion-arm"),
      "champion arm success: champion arm runs after the untraced restore boot")
check("verify-normal-boot" in seq
      and seq.index("verify-normal-boot") < seq.index("champion-arm"),
      "champion arm success: champion arm runs after the restore is verified")
check(FakeRunbook.champion_meta is not None
      and FakeRunbook.champion_meta.get("trace_switch") == "unset",
      "champion arm success: champion arm trace_switch is unset")
check(seq.index("champion-arm") < seq.index("compare") < seq.index("write-comparison"),
      "champion arm success: comparison is written after the champion arm")
check(sum(1 for x in seq if x == "restore-boot") == 1,
      "champion arm success: restore boot runs exactly once")
check(any("WINDOW COMPLETE" in ln for ln in FakeRunbook.last.lines),
      "champion arm success: prints WINDOW COMPLETE")

code_fail = drive_main(0, "champion-arm-fail", champion_rc=1)
check(code_fail == 10, f"champion arm failure: exit 10 (got {code_fail})")
seq = FakeRunbook.seq
check(sum(1 for x in seq if x == "restore-boot") == 1,
      "champion arm failure: restore_needed stays False (restore boot once)")
check("verify-normal-boot" in seq,
      "champion arm failure: the restored prod boot is verified and left up")
check(FakeRunbook.last_comparison is not None
      and FakeRunbook.last_comparison.get("failed_classes") == ["champion_arm_failed"],
      "champion arm failure: records class champion_arm_failed")
check(any("WINDOW INCOMPLETE (exit 10; prod left up)" in ln
          for ln in FakeRunbook.last.lines),
      "champion arm failure: prints WINDOW INCOMPLETE (exit 10; prod left up)")

code_raise = drive_main(0, "champion-arm-raise", champion_raise=True)
check(code_raise == 10, f"champion arm StepError: exit 10 (got {code_raise})")
check(any("WINDOW INCOMPLETE (exit 10; prod left up): champion_arm_failed" in ln
          for ln in FakeRunbook.last.lines),
      "champion arm StepError: caught locally, class champion_arm_failed")
check(not any("RUNBOOK FAILED" in ln for ln in FakeRunbook.last.lines),
      "champion arm StepError: never reaches the outer except StepError")
check(sum(1 for x in FakeRunbook.seq if x == "restore-boot") == 1,
      "champion arm StepError: restore boot runs once and prod is left up")

# --- 4b2. --no-step5 omits the comparison and the champion arm -----------
code_no5 = drive_main(0, "step5-omitted", extra_args=("--no-step5",))
check(code_no5 == 0, f"no-step5: run succeeds (exit {code_no5})")
seq = FakeRunbook.seq
check("champion-arm" not in seq and "compare" not in seq,
      "no-step5: neither the champion arm nor the comparison runs")
check("write-comparison" in seq and FakeRunbook.last_comparison is not None
      and FakeRunbook.last_comparison.get("result") == "not-run"
      and FakeRunbook.last_comparison.get("reason") == "omitted: T=2 window",
      "no-step5: records comparison_not_run(omitted: T=2 window)")
omitted = [ln for ln in FakeRunbook.last.lines if ln.startswith("STEP 5")]
check(omitted == ["STEP 5 omitted by --no-step5"],
      f"no-step5: prints only the omission line, got {omitted}")
check(not any("champion engine sha" in ln for ln in FakeRunbook.last.lines),
      "no-step5: no champion-arm line is printed")
check(sum(1 for x in seq if x == "restore-boot") == 1,
      "no-step5: restore_needed stays False (restore boot once)")
check(any("comparison omitted by --no-step5" in ln for ln in FakeRunbook.last.lines),
      "no-step5: the completion message names the omission")

# --- 4c. STEP 1b is a non-gating pack/flag sanity probe ------------------
# A probe that exits non-zero must not stop the run: main() continues to the
# legs, exits 0, and records the mismatch in the probe record and the log.
probe_script = HERE / "out" / "selftest-safety-probe" / "parity.sh"
probe_tokens = HERE / "out" / "selftest-safety-probe" / "tokens.txt"
probe_script.parent.mkdir(parents=True, exist_ok=True)
probe_script.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
probe_tokens.write_text("1 2 3\n", encoding="utf-8")
saved_script = rb.PARITY_SCRIPT
saved_tokens = rb.PARITY_TOKENS
saved_popen = rb.subprocess.Popen

class _FakeProbe:
    """Stand-in for subprocess.Popen: records wait() calls, replays results."""
    def __init__(self, pid, results):
        self.pid = pid
        self.results = list(results)
        self.waits = []
    def wait(self, timeout=None):
        self.waits.append(timeout)
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result

def _fake_popen(calls, probe):
    def popen(argv, **kw):
        calls.append((argv, kw))
        return probe
    return popen

popens = []
mismatch_probe = _FakeProbe(987652, [1])
rb.PARITY_SCRIPT, rb.PARITY_TOKENS = probe_script, probe_tokens
rb.subprocess.Popen = _fake_popen(popens, mismatch_probe)
try:
    code_probe = drive_main(0, "probe-mismatch", real_parity_probe=True)
finally:
    rb.PARITY_SCRIPT, rb.PARITY_TOKENS, rb.subprocess.Popen = (
        saved_script, saved_tokens, saved_popen)
check(code_probe == 0, f"probe mismatch: exit code unchanged (got {code_probe})")
check("parity-gate" in FakeRunbook.seq and "legs" in FakeRunbook.seq
      and FakeRunbook.seq.index("parity-gate") < FakeRunbook.seq.index("legs"),
      "probe mismatch: the run proceeds to the legs after the probe")
probe_json = (HERE / "out" / "selftest-safety-restore" / "probe-mismatch"
              / "parity-gate" / "probe.json")
recorded = json.loads(probe_json.read_text(encoding="utf-8")) if probe_json.is_file() else {}
check(recorded.get("status") == "mismatch" and recorded.get("exit") == 1,
      "probe mismatch: status=mismatch and exit=1 recorded in probe.json")
check(any("[parity-probe] status=mismatch" in ln for ln in FakeRunbook.last.lines),
      "probe mismatch: mismatch recorded in the runbook log")
check(popens and popens[0][1].get("start_new_session") is True,
      "probe mismatch: spawned in its own session")
# a probe that cannot be spawned (PermissionError) is unavailable, not fatal
def _permission(argv, **kw):
    raise PermissionError("probe is not executable")
rb.PARITY_SCRIPT, rb.PARITY_TOKENS = probe_script, probe_tokens
rb.subprocess.Popen = _permission
try:
    code_perm = drive_main(0, "probe-permission", real_parity_probe=True)
finally:
    rb.PARITY_SCRIPT, rb.PARITY_TOKENS, rb.subprocess.Popen = (
        saved_script, saved_tokens, saved_popen)
check(code_perm == 0, f"probe PermissionError: exit code unchanged (got {code_perm})")
perm_json = (HERE / "out" / "selftest-safety-restore" / "probe-permission"
             / "parity-gate" / "probe.json")
perm = json.loads(perm_json.read_text(encoding="utf-8")) if perm_json.is_file() else {}
check(perm.get("status") == "unavailable"
      and "cannot run probe" in (perm.get("detail") or ""),
      "probe PermissionError: recorded unavailable, not a crash")
check(any("[parity-probe] status=unavailable" in ln for ln in FakeRunbook.last.lines),
      "probe PermissionError: unavailable recorded in the runbook log")
# A probe that times out is unavailable, and the whole spawned session dies with it.
timeout_probe = _FakeProbe(987651, [
    rb.subprocess.TimeoutExpired("probe", rb.PROBE_TIMEOUT_S), 0])
popens = []
killpg_calls = []
saved_killpg = rb.os.killpg
rb.PARITY_SCRIPT, rb.PARITY_TOKENS = probe_script, probe_tokens
rb.subprocess.Popen = _fake_popen(popens, timeout_probe)
rb.os.killpg = lambda pid, sig: killpg_calls.append((pid, sig))
try:
    code_timeout = drive_main(0, "probe-timeout", real_parity_probe=True)
finally:
    rb.PARITY_SCRIPT, rb.PARITY_TOKENS, rb.subprocess.Popen = (
        saved_script, saved_tokens, saved_popen)
    rb.os.killpg = saved_killpg
check(code_timeout == 0, f"probe timeout: exit code unchanged (got {code_timeout})")
check(popens and popens[0][1].get("start_new_session") is True,
      "probe timeout: spawned in its own session")
check(timeout_probe.waits == [rb.PROBE_TIMEOUT_S, None],
      f"probe timeout: wait got PROBE_TIMEOUT_S, then reaped (got {timeout_probe.waits})")
check(killpg_calls == [(987651, rb.signal.SIGKILL)],
      f"probe timeout: killed the whole probe session (got {killpg_calls})")
timeout_json = (HERE / "out" / "selftest-safety-restore" / "probe-timeout"
                / "parity-gate" / "probe.json")
tout = json.loads(timeout_json.read_text(encoding="utf-8")) if timeout_json.is_file() else {}
check(tout.get("status") == "unavailable"
      and "timed out after" in (tout.get("detail") or "")
      and "900.0" in (tout.get("detail") or ""),
      "probe timeout: recorded unavailable with the timeout detail")
check(any("[parity-probe] status=unavailable" in ln and "timed out after" in ln
          for ln in FakeRunbook.last.lines),
      "probe timeout: timeout detail recorded in the runbook log")
# Ctrl-C while the probe is parked must kill its session, then propagate so the
# runbook's finally restore still runs.
interrupt_probe = _FakeProbe(987651, [KeyboardInterrupt(), 0])
popens = []
killpg_calls = []
saved_killpg = rb.os.killpg
rb.PARITY_SCRIPT, rb.PARITY_TOKENS = probe_script, probe_tokens
rb.subprocess.Popen = _fake_popen(popens, interrupt_probe)
rb.os.killpg = lambda pid, sig: killpg_calls.append((pid, sig))
raised = False
try:
    try:
        drive_main(0, "probe-interrupt", real_parity_probe=True)
    except KeyboardInterrupt:
        raised = True
finally:
    rb.PARITY_SCRIPT, rb.PARITY_TOKENS, rb.subprocess.Popen = (
        saved_script, saved_tokens, saved_popen)
    rb.os.killpg = saved_killpg
check(raised, "probe interrupt: KeyboardInterrupt still propagates")
check(killpg_calls == [(987651, rb.signal.SIGKILL)],
      f"probe interrupt: killed the whole probe session (got {killpg_calls})")
check(interrupt_probe.waits == [rb.PROBE_TIMEOUT_S, None],
      f"probe interrupt: killed, then reaped (got {interrupt_probe.waits})")
check(popens and popens[0][1].get("start_new_session") is True,
      "probe interrupt: spawned in its own session")
check("restore-boot" in FakeRunbook.seq,
      "probe interrupt: finally restore still boots the champion")

# An unreadable config after the stop is recorded, not a traceback.
bad_cfg = HERE / "out" / "selftest-safety-probe" / "bad-config.json"
bad_cfg.write_text("{not json", encoding="utf-8")
saved_cfg = rb.CONFIG
rb.CONFIG = bad_cfg
try:
    code_cfg = drive_main(0, "probe-bad-config", real_parity_probe=True)
finally:
    rb.CONFIG = saved_cfg
check(code_cfg == 0, f"probe bad config: exit code unchanged (got {code_cfg})")
cfg_json = (HERE / "out" / "selftest-safety-restore" / "probe-bad-config"
            / "parity-gate" / "probe.json")
crec = json.loads(cfg_json.read_text(encoding="utf-8")) if cfg_json.is_file() else {}
check(crec.get("status") == "unavailable"
      and "cannot read config" in (crec.get("detail") or ""),
      "probe bad config: recorded unavailable, not a crash")

# A failed probe.json write is logged, not raised.
write_root = HERE / "out" / "selftest-safety-probe" / "write-fail"
write_root.mkdir(parents=True, exist_ok=True)
(write_root / "parity-gate").write_text("blocked", encoding="utf-8")
wb = rb.Runbook(True, write_root)
wb.parity_probe = {"status": "not-run"}
wb.probe_record("ok")
check(any("probe.json write failed" in ln for ln in wb.lines),
      "probe write failure: reported in the runbook log, not raised")

# A report path that cannot be written is logged, not raised.
report_root = HERE / "out" / "selftest-safety-probe" / "report-dir"
shutil.rmtree(report_root, ignore_errors=True)
(report_root / "runbook-report.txt").mkdir(parents=True)
wb = rb.Runbook(True, report_root)
wb.say("[test] body")
wb.write_report()
check(any("report write failed" in ln for ln in wb.lines),
      "report write failure: logged in the report lines, not raised")

# A bad CONFIG in prepare_window is a preflight StepError(2) before any write.
bad_prepare_cfg = HERE / "out" / "selftest-safety-probe" / "bad-prepare.json"
bad_prepare_cfg.write_text("{not json", encoding="utf-8")
winbin = HERE / "out" / "selftest-safety-probe" / "window-bin"
shutil.rmtree(winbin, ignore_errors=True)
(winbin / "rpcw-hip").mkdir(parents=True)
(winbin / "rpcw-hip" / "strata").write_bytes(b"fake")
(winbin / "rpcw-cuda").mkdir()
(winbin / "rpcw-cuda" / "strata-expert-helper").write_text("fake", encoding="utf-8")
prepare_out = HERE / "out" / "selftest-safety-probe" / "prepare-window"
shutil.rmtree(prepare_out, ignore_errors=True)
saved_cfg = rb.CONFIG
rb.CONFIG = bad_prepare_cfg
prep_raised = None
try:
    rb.Runbook(True, prepare_out, window_bin=winbin).prepare_window()
except rb.StepError as e:
    prep_raised = e
finally:
    rb.CONFIG = saved_cfg
check(prep_raised is not None and prep_raised.code == 2,
      "prepare window bad config: StepError code 2 "
      f"(got {getattr(prep_raised, 'code', None)})")
check(not (prepare_out / "window-config.json").exists(),
      "prepare window bad config: no window-config.json written")

# --- 4c-bis. boot provenance: source config exe/log and the boot log ---------
# A clean arm run must name the engine --window-bin selects.
fake_eng = winbin / "rpcw-hip" / "strata"
exe_problem = rb.source_config_problem(
    {"exe": str(HERE / "some-other-engine")}, fake_eng, HERE / "arm.json")
check("names exe" in exe_problem and "--window-bin selects" in exe_problem,
      "source config exe mismatch: refused before boot")
check(rb.source_config_problem({"exe": str(fake_eng)}, fake_eng,
                               HERE / "arm.json") == "",
      "source config exe match: accepted")
# A diagnostic builds its own probe config with exe = --window-bin.  The arm
# config's different exe is provenance, and the probe config still goes through
# the same refusal, so diagnostic mode cannot silently accept a mismatch.
arm_cfg = {"exe": str(HERE / "probe-engine")}
probe_cfg = rb.diagnostic_probe_config(arm_cfg, fake_eng)
check(probe_cfg["exe"] == str(fake_eng)
      and arm_cfg["exe"] == str(HERE / "probe-engine"),
      "diagnostic probe config: exe is --window-bin; the arm config is unchanged")
check(rb.source_config_problem(probe_cfg, fake_eng, HERE / "arm.json") == "",
      "diagnostic probe config exe match: accepted")
check("names exe" in rb.source_config_problem(
          {"exe": str(HERE / "some-other-engine")}, fake_eng, HERE / "arm.json"),
      "diagnostic mode still refuses an exe mismatch in the config it boots")

diag_out = HERE / "out" / "selftest-safety-probe" / "diag-out"
shutil.rmtree(diag_out, ignore_errors=True)
diag_out.mkdir(parents=True)
arm_log = HERE / "arms" / "split-30" / "logs" / "engine.log"
log_problem = rb.diagnostic_log_problem(str(arm_log), diag_out)
check("not inside the run out dir" in log_problem and "arm log" in log_problem,
      "diagnostic log outside --out: refused before boot")
check(rb.diagnostic_log_problem(str(diag_out / "evidence" / "engine.log"),
                                diag_out) == "",
      "diagnostic log inside --out: accepted")

def _boot_log_case(label, logged_path, window_sha):
    out = HERE / "out" / "selftest-safety-probe" / f"boot-log-{label}"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    log = out / "engine.log"
    log.write_text(f"[strata] 2026-12-11 12:00:00 engine started: {logged_path} "
                   "--serve --port 8009\n", encoding="utf-8")
    (out / "window-config.json").write_text(json.dumps({"log": str(log)}),
                                            encoding="utf-8")
    runbook = rb.Runbook(True, out, window_bin=winbin, window_sha=window_sha)
    return runbook

correct_sha = rb.sha256_file(fake_eng)
runbook = _boot_log_case("correct", fake_eng, correct_sha)
try:
    parsed = runbook.verify_window_boot_log(0)
    ok = parsed.get("sha256") == correct_sha and Path(parsed.get("exe", "")) == fake_eng
except rb.StepError:
    ok = False
check(ok, "boot log: a correct 'engine started' path under --window-bin passes")

runbook = _boot_log_case("outside", HERE / "elsewhere" / "strata", correct_sha)
raised = None
try:
    runbook.verify_window_boot_log(0)
except rb.StepError as e:
    raised = e
check(raised is not None and raised.code == 3 and "outside --window-bin" in str(raised),
      "boot log: a path outside --window-bin is refused after boot "
      f"(got {getattr(raised, 'code', None)})")

runbook = _boot_log_case("wrong-sha", fake_eng, "0" * 64)
raised = None
try:
    runbook.verify_window_boot_log(0)
except rb.StepError as e:
    raised = e
check(raised is not None and raised.code == 3 and "--window-sha" in str(raised),
      "boot log: a path with the wrong sha256 is refused after boot "
      f"(got {getattr(raised, 'code', None)})")

runbook = _boot_log_case("no-line", fake_eng, correct_sha)
(out := runbook.out / "engine.log").write_text("no boot line here\n", encoding="utf-8")
raised = None
try:
    runbook.verify_window_boot_log(0)
except rb.StepError as e:
    raised = e
check(raised is not None and raised.code == 3 and "engine started" in str(raised),
      "boot log: a missing 'engine started' line is refused "
      f"(got {getattr(raised, 'code', None)})")


# --- 4d. STEP 5 re-arms the restore only for a non-serving supervisor ------
state_dir = HERE / "out" / "selftest-safety-probe" / "supervisor-state"
shutil.rmtree(state_dir, ignore_errors=True)
state_dir.mkdir(parents=True)

def _state_file(name, value):
    path = state_dir / name
    path.write_text(json.dumps({"state": value}), encoding="utf-8")
    return path

check(rb.should_rearm_restore(_state_file("running.json", "running"), True) is False,
      "re-arm: running supervisor is serving, no re-arm")
for value in ("recovering", "backoff", "failed"):
    check(rb.should_rearm_restore(_state_file(f"{value}.json", value), True) is True,
          f"re-arm: {value} supervisor re-arms the restore")
check(rb.should_rearm_restore(state_dir / "missing.json", True) is False,
      "re-arm: missing state file is not a re-arm")
unparseable = state_dir / "bad.json"
unparseable.write_text("{not json", encoding="utf-8")
check(rb.should_rearm_restore(unparseable, True) is False,
      "re-arm: unparseable state is not a re-arm")
check(rb.should_rearm_restore(_state_file("failed-dry.json", "failed"), False) is False,
      "re-arm: a dry run never re-arms")

# main() applies that decision: a recovering supervisor re-runs the restore.
code_rearm = drive_main(0, "step5-rearm", champion_rc=10, state="recovering")
check(code_rearm == 10, f"STEP 5 re-arm: exit stays 10 (got {code_rearm})")
check(sum(1 for x in FakeRunbook.seq if x == "restore-boot") == 2,
      "STEP 5 re-arm: the finally restore boots the champion again")
check(any("WINDOW INCOMPLETE (exit 10; prod supervisor recovering; restore re-armed)"
          in ln for ln in FakeRunbook.last.lines),
      "STEP 5 re-arm: the exit message names the re-armed restore")
# --- 5. a long tool stdout keeps its stop line in the runbook log ----------
# Put the stop line in the middle, between a few thousand report lines, so it is
# outside both the kept head and the kept tail.  The runbook must re-append it.
long_stdout = ("report line\n" * 5000
               + "!! CAPACITY ASSERTION FAILED: 1.0 GiB free at a park in A0, "
                 "below the 20 GiB floor\n"
               + "report line\n" * 5000)
runbook = rb.Runbook(True, out, "", 3, rb.BIN_DIR, rb.ENGINE_SHA, False,
                     rb.PARITY_SCRIPT)
runbook.cmd("legs", [sys.executable, "-c",
                     "import sys; sys.stdout.write(%r)" % long_stdout])
check(any("CAPACITY ASSERTION FAILED" in ln for ln in runbook.lines),
      "long stdout: the runbook log keeps the capacity-stop line")

# --- 6. both cards are proven free before an engine start ---------------
# Fake /proc trees and rocm-smi text: no hardware, no prod process is touched.
def make_proc(root, entries):
    """entries: (pid, argv, ppid or None, fd target list)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for pid, argv, ppid, fds in entries:
        entry = root / str(pid)
        (entry / "fd").mkdir(parents=True)
        (entry / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        if ppid is not None:
            (entry / "status").write_text(
                f"Name:\t{Path(argv[0]).name}\nPPid:\t{ppid}\n", encoding="utf-8")
        for i, target in enumerate(fds):
            os.symlink(target, entry / "fd" / str(i))

gpu_root = HERE / "out" / "selftest-gpu-free"
shutil.rmtree(gpu_root, ignore_errors=True)
clean_proc = gpu_root / "proc-clean"
make_proc(clean_proc, [(9001, ["serve/server.py"], 1, ["/dev/null"])])
CLEAN_VRAM = ("device,VRAM Total Memory (B),VRAM Total Used Memory (B)\n"
              "card0,17163091968,12582912\n"
              "card1,17163091968,8388608\n")
runbook = rb.Runbook(False, gpu_root)
runbook.assert_gpus_free(3, proc_root=clean_proc, rocm=lambda: (0, CLEAN_VRAM))
check(any(ln == "[gpu-free] strata holders 0, card0 12 MiB used, card1 8 MiB used"
          for ln in runbook.lines),
      "gpu free: clean cards pass and print the one-line proof")

holder_proc = gpu_root / "proc-kfd-holder"
make_proc(holder_proc, [(424242, ["strata-vision", "--serve"], 1, ["/dev/kfd"])])
held = None
try:
    runbook.assert_gpus_free(3, proc_root=holder_proc, rocm=lambda: (0, CLEAN_VRAM))
except rb.StepError as e:
    held = e
check(held is not None and held.code == 3 and "424242" in str(held)
      and "strata-vision" in str(held),
      "gpu free: a kfd holder fails with its pid and cmdline named")

BUSY_VRAM = ("device,VRAM Total Memory (B),VRAM Total Used Memory (B)\n"
             "card0,17163091968,16777216000\n"
             "card1,17163091968,8388608\n")
busy = None
try:
    runbook.assert_gpus_free(5, proc_root=clean_proc, rocm=lambda: (0, BUSY_VRAM))
except rb.StepError as e:
    busy = e
check(busy is not None and busy.code == 5 and "card0" in str(busy)
      and "16000 MiB" in str(busy),
      "gpu free: a card over the limit fails with its used MiB")

survivor_proc = gpu_root / "proc-survivor"
make_proc(survivor_proc, [
    (8009, ["serve/server.py", "--serve"], 1, []),
    (1773788, ["strata-vision", "--serve"], 8009, ["/dev/kfd"]),
    (1773790, ["strata-expert-helper", "--child"], 8009, []),
])
found = rb.stop_survivors({8009}, proc_root=survivor_proc)
check("strata-vision" in found
      and any("1773788" in row for row in found["strata-vision"]),
      "survivor scan: strata-vision is reported by pid")
check("serve-server-child" in found
      and any("1773790" in row for row in found["serve-server-child"]),
      "survivor scan: a serve-server child is reported")


# --- 7. --diagnostic-replay exit mapping --------------------------------
# A one-leg diagnostic has no drop legs, so the harness drop gate fails by
# construction and returns 3.  With the flag that is the expected outcome and
# the run proceeds to the restore; without it, any nonzero harness exit is still
# a failure exactly as before.  Every other nonzero code is a real failure and
# is refused with the rung named.
diag_args = ("--diagnostic-replay", "--no-step5")
code_diag = drive_main(0, "diagnostic-rc3", legs_rc=3, extra_args=diag_args)
seq = FakeRunbook.seq
check(code_diag == 0, f"diagnostic rc 3: run succeeds (exit {code_diag})")
check("restore-boot" in seq and "verify-normal-boot" in seq,
      "diagnostic rc 3: continues to the restore boot")
check("restore-boot" in seq and seq.index("legs") < seq.index("restore-boot"),
      "diagnostic rc 3: restore runs after the legs")
check(any("expected one-leg diagnostic drop-gate outcome" in ln
          for ln in FakeRunbook.last.lines),
      "diagnostic rc 3: recorded as the expected drop-gate outcome")
check(any("WINDOW COMPLETE" in ln for ln in FakeRunbook.last.lines),
      "diagnostic rc 3: prints WINDOW COMPLETE")

code_live3 = drive_main(0, "live-rc3", legs_rc=3)
check(code_live3 != 0, f"rc 3 without the flag: still a failure (exit {code_live3})")
check(any("legs exited 3" in ln for ln in FakeRunbook.last.lines),
      "rc 3 without the flag: reports legs exited 3")
check("restore-boot" in FakeRunbook.seq,
      "rc 3 without the flag: finally still restores")

for rc, needle in ((4, "engine stopped answering"), (5, "temperature-0 parity"),
                   (7, "trace gate"), (8, "trace attribution"),
                   (9, "capacity stop")):
    code_bad = drive_main(0, f"diagnostic-rc{rc}", legs_rc=rc, extra_args=diag_args)
    check(code_bad != 0, f"diagnostic rc {rc}: refused (exit {code_bad})")
    check(any(f"harness exit {rc}" in ln and needle in ln
              for ln in FakeRunbook.last.lines),
          f"diagnostic rc {rc}: names the rung ({needle})")
    check("restore-boot" in FakeRunbook.seq,
          f"diagnostic rc {rc}: finally restores the champion")

# --- 8. A1 solo-parity marker gate (phase0_window.py) -------------------
# The harness cannot tell an adapter-launched A1 run from a direct invocation,
# so it requires the adapter's recomputed proof.  Exercise the validator and the
# live_run wiring; a missing marker returns 2 before the leg loop.
marker_root = HERE / "out" / "selftest-safety-marker"
shutil.rmtree(marker_root, ignore_errors=True)
marker_root.mkdir(parents=True, exist_ok=True)
print("NOTE: a timed A1 run requires a valid solo-parity marker written by the "
      "comparison path (run_arm.py writes <run out>/solo-parity-ok.json from the "
      "three passed comparisons). The marker is bound to the engine identity: its "
      "pins.engine_sha256 must equal sha256 of the engine the boot log started, so "
      "a marker from another binary cannot authorize it. A missing or mismatched "
      "marker is refused (exit 2), never a dormant gate.")
reader_pin = hashlib.sha256(b"pinned-reader").hexdigest()
engine_pin = hashlib.sha256(b"booted-engine").hexdigest()
ids = [11, 22, 33]
digest = p0.comparison_ids_sha256(ids, list(ids), len(ids))
_INVOCATION = {"reader_sha256": reader_pin,
               "first": {"ids_sha256": "first-ids", "count": len(ids)},
               "second": {"ids_sha256": "second-ids", "count": len(ids)}}
_INVOCATION_SHA = p0.invocation_sha256(_INVOCATION)


def _marker_data(**over):
    comp = {"reader_sha256": reader_pin, "first": list(ids), "second": list(ids),
            "completion_tokens": len(ids), "ids_sha256": digest,
            "reader_invocation": dict(_INVOCATION),
            "reader_invocation_sha256": _INVOCATION_SHA,
            "identical": True, "terminal_identical": True,
            "first_terminal": ids[-1], "second_terminal": ids[-1]}
    comp.update(over)
    return {"schema": 1, "reader_sha256": reader_pin,
            "pins": {"engine_sha256": engine_pin}, "comparisons": [comp]}


def _write_marker(name, data):
    path = marker_root / name / "solo-parity-ok.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


valid_marker = _write_marker("valid", _marker_data())
check(p0.solo_parity_marker_problem(valid_marker, reader_pin, engine_pin) == "",
      "marker valid: accepted")

missing_marker = marker_root / "absent" / "solo-parity-ok.json"
check("missing" in p0.solo_parity_marker_problem(missing_marker, reader_pin, engine_pin),
      "marker absent: refused, names the missing file")

tampered = _write_marker("tampered-bool", _marker_data(identical=False))
tampered_problem = p0.solo_parity_marker_problem(tampered, reader_pin, engine_pin)
check("identical" in tampered_problem and "disagrees" in tampered_problem,
      f"marker tampered boolean: refused, names identical ({tampered_problem})")

wrong_reader = _write_marker("wrong-reader", _marker_data(reader_sha256="deadbeef"))
check("reader_sha256" in p0.solo_parity_marker_problem(wrong_reader, reader_pin, engine_pin),
      "marker wrong reader sha: refused, names reader_sha256")

wrong_top = _marker_data()
wrong_top["reader_sha256"] = "deadbeef"
wrong_top_path = _write_marker("wrong-top-reader", wrong_top)
check("reader_sha256" in p0.solo_parity_marker_problem(wrong_top_path, reader_pin, engine_pin),
      "marker wrong top-level reader sha: refused, names reader_sha256")

wrong_digest = _write_marker("wrong-digest", _marker_data(ids_sha256="deadbeef"))
check("ids_sha256" in p0.solo_parity_marker_problem(wrong_digest, reader_pin, engine_pin),
      "marker wrong ids digest: refused, names ids_sha256")

# ids_sha256 matches but the invocation digest does not: the arrays look right
# while the invocation that produced them is not bound.
wrong_invocation = _write_marker(
    "wrong-invocation-digest", _marker_data(reader_invocation_sha256="deadbeef"))
wrong_invocation_problem = p0.solo_parity_marker_problem(wrong_invocation, reader_pin, engine_pin)
check("reader_invocation_sha256" in wrong_invocation_problem
      and "ids_sha256" not in wrong_invocation_problem,
      "marker wrong invocation digest: refused, names reader_invocation_sha256 "
      f"({wrong_invocation_problem})")

no_arrays = _marker_data()
del no_arrays["comparisons"][0]["first"]
no_arrays_path = _write_marker("no-arrays", no_arrays)
check("arrays are absent" in p0.solo_parity_marker_problem(no_arrays_path, reader_pin, engine_pin),
      "marker arrays absent: refused, names the arrays")

not_ints = _write_marker("not-ints", _marker_data(first=["a", "b", "c"]))
check("not integer lists" in p0.solo_parity_marker_problem(not_ints, reader_pin, engine_pin),
      "marker non-integer arrays: refused, names the arrays")

# The marker must name the engine it was proven on (pins.engine_sha256).  A marker
# left by an earlier engine must not authorize a re-run on a different binary.
no_engine = _marker_data()
del no_engine["pins"]
no_engine_path = _write_marker("no-engine-pin", no_engine)
no_engine_problem = p0.solo_parity_marker_problem(no_engine_path, reader_pin, engine_pin)
check("pins.engine_sha256 is missing" in no_engine_problem,
      f"marker without engine identity: refused, names pins.engine_sha256 "
      f"({no_engine_problem})")

other_data = _marker_data()
other_data["pins"]["engine_sha256"] = "f" * 64
other_engine = _write_marker("other-engine", other_data)
other_problem = p0.solo_parity_marker_problem(other_engine, reader_pin, engine_pin)
check("pins.engine_sha256" in other_problem and "booted engine" in other_problem,
      f"marker for a different engine: refused, names both shas ({other_problem})")

# A timed A1 goes through the gate; the same marker is rejected for a timed run
# and accepted only for a --diagnostic-replay run (which is CLI-only).
gate_out = marker_root / "gate"
gate_out.mkdir(parents=True, exist_ok=True)
(gate_out / "solo-parity-ok.json").write_text(json.dumps(_marker_data()),
                                              encoding="utf-8")
saved_reader = p0.pinned_reader_sha
p0.pinned_reader_sha = lambda: (reader_pin, "")
try:
    check(p0.a1_marker_gate(gate_out, False, engine_pin) == "",
          "A1 gate: a matching marker is accepted for a timed run")
    check(p0.a1_marker_gate(gate_out, False, "0" * 64) != "",
          "A1 gate: a timed A1 on a different engine is refused")
    empty_out = marker_root / "gate-empty"
    empty_out.mkdir(parents=True, exist_ok=True)
    check(p0.a1_marker_gate(empty_out, False, engine_pin) != "",
          "A1 gate: a timed A1 without a marker is refused")
    check(p0.a1_marker_gate(empty_out, True, engine_pin) == "",
          "A1 gate: --diagnostic-replay is exempt (not parity evidence)")
finally:
    p0.pinned_reader_sha = saved_reader

# run_arm writes <run out>/solo-parity-ok.json while the runner passes
# <run out>/records as the harness --out; the parent fallback must find it.
run_out = marker_root / "adapter-run"
records = run_out / "records"
records.mkdir(parents=True, exist_ok=True)
(run_out / "solo-parity-ok.json").write_text(json.dumps(_marker_data()),
                                             encoding="utf-8")
check(p0.solo_parity_marker_path(records) == run_out / "solo-parity-ok.json",
      "marker path: adapter-run parent fallback is found")
direct_out = marker_root / "direct-run"
(direct_out / "sibling").mkdir(parents=True, exist_ok=True)
(marker_root / "solo-parity-ok.json").write_text(json.dumps(_marker_data()),
                                                 encoding="utf-8")
check(p0.solo_parity_marker_path(direct_out) == direct_out / "solo-parity-ok.json",
      "marker path: a non-'records' out dir does not fall back to its parent")


def _drive_live_run(out):
    args = Namespace(base_url="http://127.0.0.1:9", api_key="",
                     log=str(out / "engine.log"), config="",
                     cache_dir=str(out / "cache"), seed=20261208,
                     doc_tokens=1000, small_doc_tokens=1000, max_tokens=16,
                     repeat=1, legs="A1", max_copy_gib=1.0, min_free_gib=0.0,
                     max_captures=1, max_boot_log_gib=1.0)
    engine = out / "fake-engine"
    engine.write_bytes(b"fake engine binary")
    (out / "engine.log").write_text(f"engine started: {engine} --serve\n",
                                    encoding="utf-8")
    saved = (p0.http_json, p0.boot_snapshot, p0.pinned_reader_sha)
    p0.http_json = lambda *a, **k: (200, {"ok": True}, "")
    p0.boot_snapshot = lambda *a, **k: {"engine_start_offsets": [0]}
    p0.pinned_reader_sha = lambda: (reader_pin, "")
    try:
        return p0.live_run(args, out)
    finally:
        p0.http_json, p0.boot_snapshot, p0.pinned_reader_sha = saved


live_out = marker_root / "live-missing"
live_out.mkdir(parents=True, exist_ok=True)
live_rc = _drive_live_run(live_out)
check(live_rc == 2, f"live_run A1 without a marker: refuses with exit 2 (got {live_rc})")

# The authoritative run-directory PINS.json is required: a missing file or key is
# a named refusal, never an empty string that later reads as a mismatch.
saved_pins = p0.SOLO_PARITY_PINS
p0.SOLO_PARITY_PINS = marker_root / "missing-PINS.json"
sha, problem = p0.pinned_reader_sha()
check(sha == "" and "missing-PINS.json" in problem and "cannot read" in problem,
      f"pins: a missing file is refused, naming the file ({problem})")
nokey = marker_root / "no-reader-PINS.json"
nokey.write_text(json.dumps({"purpose": "test"}), encoding="utf-8")
p0.SOLO_PARITY_PINS = nokey
sha, problem = p0.pinned_reader_sha()
check(sha == "" and "no-reader-PINS.json" in problem
      and "read_solo_trace.sha256" in problem,
      f"pins: a missing key is refused, naming the key ({problem})")
p0.SOLO_PARITY_PINS = saved_pins

# --- 9. six-run campaign and per-run incremental disk budgets -----------
# Fixture only: a cache whose four newest .sess files sum to 10 GiB with a 4 GiB
# largest gives park 10 + margin 4.  This is NOT the campaign requirement; the
# real peak is measured at preflight from the production cache.
disk_root = HERE / "out" / "selftest-safety-disk"
shutil.rmtree(disk_root, ignore_errors=True)
cache = disk_root / "cache"
cache.mkdir(parents=True)
for i, size_gib in enumerate((4, 3, 2, 1)):
    with open(cache / f"conv-{i}.sess", "wb") as fh:
        fh.truncate(size_gib * (1 << 30))
fixture = rb.campaign_disk_budget(cache, free=70.0)
check(fixture["park_gib"] == 10.0 and fixture["copy_drift_gib"] == 4.0,
      f"campaign budget: park 10 and copy drift 4 measured from the cache "
      f"(got {fixture['park_gib']} and {fixture['copy_drift_gib']})")
check(fixture["planned_gib"] == 60.64 and fixture["worst_case_gib"] == 69.36,
      f"campaign budget: fixture planned 60.64 and worst case 69.36 GiB "
      f"(got {fixture['planned_gib']} and {fixture['worst_case_gib']})")
check(fixture["removal_gib"] == 77.2 and fixture["no_removal_gib"] == 119.36,
      f"campaign budget: fixture removal 77.2 and no-removal 119.36 GiB "
      f"(got {fixture['removal_gib']} and {fixture['no_removal_gib']})")
check(fixture["capture_sets_gib"] == 15.01,
      f"campaign budget: six planned capture sets sum to 15.01 GiB, not six "
      f"times the old 5.5 constant (got {fixture['capture_sets_gib']})")
check(fixture["window_caches_gib"] == 15.64,
      f"campaign budget: all six planned window caches are counted, not the old "
      f"two (got {fixture['window_caches_gib']})")
check(fixture["need_gib"] == 77.2,
      f"campaign budget: fixture peak is 77.2 GiB (got {fixture['need_gib']})")
refusal = rb.campaign_disk_refusal(fixture)
check("free space elsewhere" in refusal,
      f"campaign refusal: points at free space elsewhere ({refusal[:120]})")
check("never deleted" in refusal and "no-removal path" in refusal,
      "campaign refusal: names the retry and no-removal model without asking for deletion")
check("delete finished copies first" not in refusal.lower(),
      "campaign refusal: does not send the operator to delete finished copies first")
check("rotation" not in refusal.lower(),
      "campaign refusal: keeps no rotation margin")
check(rb.campaign_disk_refusal(rb.campaign_disk_budget(cache, free=80.0)) == "",
      "campaign refusal: a fitting campaign passes")

# The per-run check uses the adapter's require_disk_budget() terms plus any
# window cache actually present: floor 20 + park 10 + margin 4 + copy 6.6 +
# capture reserve 8.0 = 48.6 GiB with no finished window cache.
inc_root = disk_root / "runs"
inc_root.mkdir()
inc = rb.incremental_disk_budget(cache, inc_root, free=49.0)
check(inc["need_gib"] == 48.6,
      f"incremental budget: adapter terms give 48.6 GiB (got {inc['need_gib']})")
check(rb.incremental_disk_refusal(inc) == "",
      "incremental check: a single run that fits passes")

short = rb.incremental_disk_budget(cache, inc_root, free=45.0)
short_refusal = rb.incremental_disk_refusal(short)
check("short 3.60 GiB" in short_refusal,
      f"incremental refusal: names the shortfall ({short_refusal[:160]})")
check("This gate deletes nothing" in short_refusal,
      "incremental refusal: says the gate deletes nothing")
check("free space elsewhere" in short_refusal,
      "incremental refusal: points at free space elsewhere")
check("run that removal step" not in short_refusal,
      "incremental refusal: never tells the operator to run the removal step")
check("copy drift" in short_refusal and "rotation" not in short_refusal.lower(),
      "incremental refusal: labels the margin measure-to-copy drift, not rotation")

missing_cache = rb.incremental_disk_budget(None, inc_root, free=100.0)
missing_cache_refusal = rb.incremental_disk_refusal(missing_cache)
check(missing_cache.get("error") and "conversation cache is missing" in missing_cache_refusal,
      f"incremental check: a missing cache measurement refuses "
      f"({missing_cache_refusal[:120]})")
missing_free = rb.incremental_disk_budget(cache, inc_root, free=None)
missing_free_refusal = rb.incremental_disk_refusal(missing_free)
check(missing_free.get("error") and "cannot measure free space" in missing_free_refusal,
      f"incremental check: a missing free-space measurement refuses "
      f"({missing_free_refusal[:120]})")

# A finished run's window cache still on disk is counted by the per-run check.
present = inc_root / "old-run" / "window-cache"
present.mkdir(parents=True)
with open(present / "blob", "wb") as fh:
    fh.truncate(2 * (1 << 30))
inc2 = rb.incremental_disk_budget(cache, inc_root, free=49.0)
check(inc2["window_caches_gib"] == 2.0 and inc2["window_cache_dirs"] == 1,
      f"incremental check: a present window cache is counted "
      f"(got {inc2['window_caches_gib']} GiB in {inc2['window_cache_dirs']} dirs)")
check(inc2["need_gib"] == 50.6,
      f"incremental budget: 50.6 GiB with a 2 GiB window cache "
      f"(got {inc2['need_gib']})")

# S2: a .sess that disappears between the glob and the stat is a named
# measurement error, never a traceback.
race_cache = disk_root / "race-cache"
race_cache.mkdir()
(race_cache / "conv-gone.sess").symlink_to(disk_root / "vanished")
race_budget = rb.incremental_disk_budget(race_cache, inc_root, free=100.0)
race_error = race_budget.get("error") or ""
check("cannot measure the production cache" in race_error,
      f"park measurement race: refuses with the measurement error ({race_error})")
check("cannot be measured" in rb.incremental_disk_refusal(race_budget),
      "park measurement race: the refusal says the budget cannot be measured")
race_campaign = rb.campaign_disk_budget(race_cache, free=100.0)
check("cannot measure the production cache" in (race_campaign.get("error") or ""),
      "park measurement race: the campaign pre-step refuses too")

# S3: a re-run that already created its own window cache must count it zero times.
rerun_root = disk_root / "rerun" / "runs"
current = rerun_root / "this-run"
(current / "window-cache").mkdir(parents=True)
with open(current / "window-cache" / "blob", "wb") as fh:
    fh.truncate(3 * (1 << 30))
own = rb.incremental_disk_budget(cache, rerun_root, free=100.0, current_out=current)
check(own["window_caches_gib"] == 0.0 and own["window_cache_dirs"] == 0,
      f"re-run: the run's own window cache is counted zero times "
      f"(got {own['window_caches_gib']} GiB in {own['window_cache_dirs']} dirs)")
counted = rb.incremental_disk_budget(cache, rerun_root, free=100.0)
check(counted["window_caches_gib"] == 3.0 and counted["window_cache_dirs"] == 1,
      "re-run: the same cache is counted when it is not the current run")
missing_campaign = rb.campaign_disk_budget(None, free=100.0)
check(rb.campaign_disk_refusal(missing_campaign) != "",
      "campaign pre-step: a missing cache measurement refuses")
notdir_cache = disk_root / "cache-is-a-file"
notdir_cache.write_text("not a cache directory", encoding="utf-8")
missing_park = rb.campaign_disk_budget(notdir_cache, free=100.0)
missing_park_refusal = rb.campaign_disk_refusal(missing_park)
check("conversation cache is missing" in missing_park_refusal
      and "cannot be measured" in missing_park_refusal,
      "park measurement missing: the campaign pre-step refuses, never defaults")

# --- 10. boot geometry: prefill chunk, VRAM and chunk count ----------------
exact = ("strata serve: prompt chunk 16384 -> 8192 tokens so its buffers fit "
         "in every expert cache")
parsed = rb.parse_prefill_chunk(exact)
check(parsed == {"requested": 16384, "used": 8192},
      f"prefill chunk: parses the actual engine line (got {parsed})")
check(rb.parse_prefill_chunk("nothing here") is None,
      "prefill chunk: an absent line is None, not a default")

check(rb.prefill_chunk_count({16384}, 8192)["value"] == 2,
      "chunk count: 16384 prompt at 8192 is 2")
check(rb.prefill_chunk_count({8192}, 8192)["value"] == 1,
      "chunk count: an exact fit is 1")
absent = rb.prefill_chunk_count(set(), 8192)
check(absent["value"] is None and "no prompt length" in absent["reason"],
      "chunk count: no prompt records absence explicitly")
multi = rb.prefill_chunk_count({100, 200}, 8192)
check(multi["value"] is None and "distinct prompt lengths" in multi["reason"],
      "chunk count: multiple prompts record absence explicitly")
nochunk = rb.prefill_chunk_count({16384}, None)
check(nochunk["value"] is None and "no prefill chunk size" in nochunk["reason"],
      "chunk count: no chunk size records absence explicitly")

vram = rb.parse_vram_mib("card0,17163091968,0\ncard1,17163091968,8589934592\n")
check(vram["card0"]["free_mib"] == 16368.0 and vram["card1"]["used_mib"] == 8192.0,
      f"vram: free = total - used per card (got {vram})")

geo_out = HERE / "out" / "selftest-safety-geometry"
shutil.rmtree(geo_out, ignore_errors=True)
(geo_out / "records").mkdir(parents=True)
(geo_out / "window-config.json").write_text(
    json.dumps({"log": str(geo_out / "engine.log")}), encoding="utf-8")
(geo_out / "records" / "run.json").write_text(
    json.dumps({"records": [{"prompt_tokens": 16384}]}), encoding="utf-8")
geo_run = rb.Runbook(True, geo_out)
geo_run.boot_geometry = {
    "vram": {"tool": "rocm-smi", "at": "now",
             "cards": {"card0": {"free_mib": 16368.0},
                       "card1": {"free_mib": 16376.0}}},
    "prefill": {"requested_tokens": 16384, "used_tokens": 8192,
                "source": "test"}}
geo_run.record_boot_geometry()
recorded = json.loads((geo_out / "window-config.json").read_text(encoding="utf-8"))
geo = recorded.get("boot_geometry") or {}
check(geo.get("prefill", {}).get("used_tokens") == 8192
      and geo.get("chunk_count", {}).get("value") == 2,
      f"boot geometry: chunk size and count round-trip "
      f"(got {geo.get('chunk_count')})")
check(geo.get("vram", {}).get("cards", {}).get("card0", {}).get("free_mib") == 16368.0
      and geo.get("vram", {}).get("cards", {}).get("card1", {}).get("free_mib") == 16376.0,
      "boot geometry: free VRAM per card is kept in the window config")

per_run = json.loads((geo_out / "records" / "run.json").read_text(encoding="utf-8"))
per_geo = per_run.get("boot_geometry") or {}
check(per_geo.get("prefill", {}).get("used_tokens") == 8192
      and per_geo.get("chunk_count", {}).get("value") == 2,
      f"boot geometry: the per-run record carries chunk size and count "
      f"(got {per_geo.get('chunk_count')})")
check(per_geo.get("vram", {}).get("cards", {}).get("card0", {}).get("free_mib") == 16368.0
      and per_geo.get("vram", {}).get("cards", {}).get("card1", {}).get("free_mib") == 16376.0,
      "boot geometry: the per-run record carries free VRAM per card")

check(per_geo.get("vram", {}).get("tool") == "rocm-smi"
      and per_geo.get("vram", {}).get("at") == "now"
      and geo.get("vram", {}).get("tool") == "rocm-smi"
      and geo.get("vram", {}).get("at") == "now",
      "boot geometry provenance: the VRAM tool and instant survive in the window config "
      "and per-run record")
check(rb.arm_boot_geometry(geo_out / "records").get("chunk_count", {}).get("value") == 2,
      "arm geometry: run.json boot_geometry is read back for the comparison")

# A chunk-size difference is a wait/copy confounder, never a refusal.
window_geo = {"prefill": {"used_tokens": 8192}}
champion_geo = {"prefill": {"used_tokens": 4096}}
wait = rb.wait_copy_chunk_confounders(window_geo, champion_geo)
check(wait["chunk_size_difference"] and wait["confounders"]
      and wait["confounders"][0]["name"] == "prefill_chunk_size"
      and wait["confounders"][0]["refusal"] is False
      and wait["refusal"] is False,
      f"wait/copy: a chunk-size difference is a confounder, not a refusal "
      f"(got {wait['confounders']})")
same = rb.wait_copy_chunk_confounders({"prefill": {"used_tokens": 8192}},
                                      {"prefill": {"used_tokens": 8192}})
check(not same["confounders"] and not same["chunk_size_difference"],
      "wait/copy: equal chunk sizes add no confounder")
missing_chunk = rb.wait_copy_chunk_confounders(
    {}, {"prefill": {"used_tokens": 8192}})
check(not missing_chunk["confounders"] and missing_chunk["notes"]
      and missing_chunk["refusal"] is False,
      "wait/copy: a missing chunk measurement is a note, not a refusal")

conf_out = HERE / "out" / "selftest-safety-geometry" / "confounder-report"
shutil.rmtree(conf_out, ignore_errors=True)
conf_run = rb.Runbook(False, conf_out)
conf_result = {"window_arm": {}, "champion_arm": {}, "deviations": [],
               "requests": {}, "same_build_control": {}, "cross_build": {},
               "wait_copy": wait, "gates": {}, "result": "pass",
               "failed_classes": [], "detail": ""}
conf_run.write_comparison(conf_result)
conf_text = (conf_out / "comparison.txt").read_text(encoding="utf-8")
check("wait/copy confounders:" in conf_text
      and "prefill_chunk_size" in conf_text
      and "result: pass" in conf_text,
      "wait/copy: the report records the confounder and keeps the pass")

print("SELFTEST", "FAIL" if fail else "PASS", f"({fail} failures)")
sys.exit(1 if fail else 0)
