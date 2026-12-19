from __future__ import annotations

import contextlib
import importlib.util
import inspect
import io
import json
import os
import shutil
import struct
import sys
import time
import types
from argparse import Namespace
from pathlib import Path

W = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3")
RUNNERS = {
    "boundary": Path(__file__).with_name(
        "draft_runner.py" if Path(__file__).name == "draft_test.py"
        else "run_warm_temp0_ladder.boundary_candidate.py"),
    "draft_on": W / "run_warm_temp0_ladder.draft_on.py",
    "part3d": W / "run_part3d_tuned_table_window.py",
}
PRE = W / "retry_spec_pre_snapshots"
VOCAB = 8
ROW = struct.pack("<6q", VOCAB, 1, 0, 0, 0, 42) + struct.pack("<8f", *([0.5] * VOCAB))
SCOPE = sys.argv[1] if len(sys.argv) > 1 else ""
SCRATCH_ROOT = Path(__file__).resolve().parent
# THE FIVE WARM LEGS, in one place, matching the runners' default LEG_NAMES.  The
# fixtures and the file-writing stubs read this instead of repeating a literal
# tuple, and T1 below fails if it stops matching a runner's tuple or that runner's
# purpose map keys.
HARNESS_LEGS = ("warmup", "warm_repeat_1", "warm_repeat_2", "warm_repeat_3",
                "warm_repeat_4")
BOUNDARY_PID = 424242
BOUNDARY_TICKS = 777
EXPECTED_VRAM_CARDS = frozenset({"card2", "card3", "card4", "nvidia0"})
PIN_FULL = {"on_readback": ["--warm-repeat-determinism ON:"],
            "on_readback_share_zero": True, "on_readback_mtmin_one": True,
            "prefill_pin_took": ["strata prefill gemm ... (the pin took)"],
            "loop_pin_took": ["strata loop_adapter ... (the pin took)"],
            "claim_batch_1": ["claim batch read-back 1"],
            "tuned_solution_lines": ["tuned handle ... (the pin took)"],
            "pin_failed": [], "refusal_lines": []}
V_RUNNERS = ("boundary",) if SCOPE == "Vb" else ("boundary", "draft_on", "part3d")

results = []

def check(name: str, ok: bool) -> None:
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name)

def load(path: Path, tag: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(f"wr_{tag}_{abs(hash(str(path)))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.time = types.SimpleNamespace(sleep=lambda s: None, time=time.time,
                                     strftime=time.strftime)
    class _StubTimeoutExpired(Exception):
        pass

    mod.subprocess = types.SimpleNamespace(
        run=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError(f"forbidden subprocess call: {a}")),
        TimeoutExpired=_StubTimeoutExpired)
    mod.urllib = types.SimpleNamespace(
        request=types.SimpleNamespace(
            urlopen=lambda *a, **k: (_ for _ in ()).throw(
                AssertionError(f"forbidden urllib.urlopen call: {a}")),
            Request=lambda *a, **k: (_ for _ in ()).throw(
                AssertionError(f"forbidden urllib.Request call: {a}"))),
        error=types.SimpleNamespace(HTTPError=OSError))
    return mod

def scratch(tag: str) -> Path:
    d = SCRATCH_ROOT / f"scratch_retry_{tag}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    return d

def healthy_peaks() -> dict:
    return {"max_rss_mib": 19_000, "min_avail_mib": 42_000, "max_swap_used_mib": 0,
            "max_vram_mib": dict.fromkeys(sorted(EXPECTED_VRAM_CARDS), 15_000),
            "bound": {"pid": BOUNDARY_PID, "stat_start_ticks": BOUNDARY_TICKS},
            "error": None}


def make_leg(name: str, valid: bool = True, status=200, err: str = "",
             same_process: bool = True, mem_peaks=None) -> dict:
    return {"leg": name, "valid": valid, "http_status": status,
            "http_error": err, "same_process": same_process, "mem": {},
            "token_count": 10, "completion_tokens": 10, "cached_tokens": 0,
            "prompt_tokens": 154734, "retry_markers": [],
            "completed_serve_lines": [], "token_ids_sha256": "x" * 64,
            "payload_sha256": "x" * 64, "prompt_lines": [], "proc_before": {},
            "mem_peaks": healthy_peaks() if mem_peaks is None else mem_peaks}

def write_capture(adir: Path) -> None:
    rec = adir / "records"
    rec.mkdir(parents=True, exist_ok=True)
    (rec / "first-logits.1").write_bytes(b"a" * 64)
    (rec / "first-logits.2").write_bytes(b"b" * 64)
    (rec / "second-token-logits.bin").write_bytes(ROW * 3)
    (rec / "spec-trace.txt").write_text("trace\n")
    for leg in HARNESS_LEGS:
        (rec / f"leg_{leg}.engine-log.txt").write_text("strata prefill: GDN_HASH d=1\n")

def install(mod: types.ModuleType, sc: dict, out: Path, counters: dict) -> None:
    mod.OUT = out
    if hasattr(mod, "ENGINE") and getattr(mod, "ENGINE", None) is None:
        mod.ENGINE = out / "rpcw-hip" / "strata"
        mod.ENGINE_SHA = "a" * 64
        mod.HELPER = out / "rpcw-cuda" / "strata-expert-helper"
    mod.drain_ok = lambda: sc.get("drain_ok", True)
    mod.wait_health = lambda t: (True, "ok")
    mod.http_post_chat = lambda *a, **k: (counters.__setitem__("http", counters["http"] + 1)
                                          or (200, {}, "", 0.0))
    mod.engine_pid = lambda *a, **k: None
    mod.restore = lambda **kw: counters.__setitem__("restore", counters["restore"] + 1)
    if hasattr(mod, "restore_port_free"):
        mod.restore_port_free = lambda evidence: True
    mod.pin_scan = lambda p, **kw: dict(sc.get("pin_scan", {}))
    mod.pin_evidence_gates = lambda b, a, **kw: {"stub": True}
    mod.stop_stack = lambda **kw: (counters.__setitem__("stop", counters["stop"] + 1)
                              or sc.get("stop_stack_rc", 0))

    def boot(adir, variant):
        seq = sc.get("boot_seq")
        b = seq[min(counters["boot_i"], len(seq) - 1)] if seq else sc.get("boot", "ok")
        counters["boot_i"] += 1
        if sc.get("clean_capture"):
            write_capture(adir)
        if sc.get("drop_leg_logs"):
            for leg in HARNESS_LEGS:
                (adir / "records" / f"leg_{leg}.engine-log.txt").unlink(missing_ok=True)
        if b == "port":
            raise mod.PortOccupied("something already serves :8009 before the window boot")
        if b.startswith("bootfail:"):
            raise mod.BootFailed(b.split("bootfail:", 1)[1])
        if b == "exception":
            raise FileNotFoundError("staged engine tree vanished")
        counters["boot"] += 1
        return {"pin_scan": dict(sc.get("pin_scan", {}))}

    def run_legs(adir, variant=None):
        counters["legs"] += 1
        if sc.get("stop_file_after_leg"):
            (mod.OUT / "STOP").touch()
        idx = min(counters["legs"] - 1, len(sc["legs"]) - 1)
        recs = sc["legs"][idx]
        if sc.get("write_leg_logs"):
            (adir / "records").mkdir(parents=True, exist_ok=True)
            for r in recs:
                (adir / f"records/leg_{r['leg']}.engine-log.txt").write_text(
                    sc.get("leg_log_text", "strata serve: prompt 1 tokens = 0\n"))
        if sc.get("leg_log_map"):
            (adir / "records").mkdir(parents=True, exist_ok=True)
            for leg, txt in sc["leg_log_map"].items():
                if txt is None:
                    (adir / "records" / f"leg_{leg}.engine-log.txt").unlink(missing_ok=True)
                else:
                    (adir / "records" / f"leg_{leg}.engine-log.txt").write_text(txt)
        return [dict(r) for r in recs]

    def judge(records, adir):
        seq = sc.get("evidence_seq")
        ev = seq[min(counters["legs"] - 1, len(seq) - 1)] if seq else sc.get("evidence", True)
        return {"one_engine_process_all_legs": {"pass": sc.get("one_proc", True)},
                "evidence": {r["leg"]: {"stub": ev}
                             for r in records},
                "evidence_missing_legs": [],
                "warm_gate_repeat1_vs_repeat2": {"pass": sc.get("gate", True)},
                "repeat_gate_repeat1_vs_repeat2": {"pass": sc.get("gate", True)}}

    mod.boot = boot
    mod.run_legs = run_legs
    mod.judge = judge
    if sc.get("capture"):
        capture_stubs(mod, sc)

def capture_stubs(mod: types.ModuleType, sc: dict) -> None:
    # Make the checkpoint-2 common per-leg gates coherent under the harness
    # stubs: boot identity, proc-bound leg records, readable proc-env, full
    # pin scan.  sc["proc_env"] / sc["leg_log_map"] let a case corrupt one
    # gate on purpose.
    mod.BOUNDARY_CAPTURE = True
    mod.BOUNDARY_VARIANT = sc.get("boundary_variant", "helper_mt_min_cpu0")
    mod.DRAFTING = sc.get("drafting", "on")
    mod.read_proc_environ = lambda pid: dict(sc.get("proc_env", {
        "STRATA_PREFILL_HELPER": "1", "STRATA_PREFILL_CLAIM_TRACE": "1"}))
    real_boot = mod.boot

    def boot_with_identity(adir, variant):
        ident = real_boot(adir, variant)
        ident["pin_scan"] = dict(sc.get("pin_scan_after", PIN_FULL))
        ident.setdefault("engine", {"pid": BOUNDARY_PID,
                                     "stat_start_ticks": BOUNDARY_TICKS})
        ident["expected_vram_cards"] = sorted(EXPECTED_VRAM_CARDS)
        return ident

    mod.boot = boot_with_identity
    real_run_legs = mod.run_legs

    def run_legs_bound(adir, variant=None):
        recs = real_run_legs(adir, variant)
        for r in recs:
            r["proc_before"] = {"pid": BOUNDARY_PID, "stat_start_ticks": BOUNDARY_TICKS}
            r["proc_after"] = {"pid": BOUNDARY_PID, "stat_start_ticks": BOUNDARY_TICKS}
            r.setdefault("same_process", True)
        return recs

    mod.run_legs = run_legs_bound
    mod.pin_scan = lambda p, **kw: dict(sc.get("pin_scan_after", PIN_FULL))

def run_case(runner: str, tag: str, sc: dict, lost_reruns: int = 1) -> tuple[dict, dict]:
    mod = load(RUNNERS[runner], f"{tag}_{runner}")
    counters = {"boot": 0, "boot_i": 0, "legs": 0, "restore": 0, "stop": 0, "http": 0}
    counters["mod"] = mod
    out = scratch(f"{tag}_{runner}")
    install(mod, sc, out, counters)
    if runner == "boundary":
        drafting = sc.get("drafting", "on")
        variant = sc.get("variant", "helper_mt_min_cpu0")
        mod.BOUNDARY_CAPTURE = bool(sc.get("capture"))
        mod.BOUNDARY_VARIANT = variant if sc.get("capture") else None
        mod.DRAFTING = drafting
        args = Namespace(drafting=drafting, lost_reruns=lost_reruns,
                         variants=variant)
    else:
        args = Namespace(lost_reruns=lost_reruns)
    mod.run_ladder(args)
    vj = out / "ladder_verdict.json"
    summary = json.loads(vj.read_text()) if vj.exists() else {"variants": []}
    return summary, counters

def vout(summary: dict) -> dict:
    return summary["variants"][-1] if summary.get("variants") else {"status": "stopped"}

def att_summary(variant_outcome: dict) -> list:
    return [{k: a.get(k) for k in ("attempt", "real_attempt", "fail_class",
                                   "retry_of", "status")}
            for a in variant_outcome.get("attempts", [])]

# FIVE LEGS, read from HARNESS_LEGS: the same count as the runners' default
# LEG_NAMES, because judge() walks every leg name and a short fixture would fail
# the one-engine-process gate for legs it never described.
LEGS_OK = [make_leg(n) for n in HARNESS_LEGS]
LEGS_CRASH = [make_leg("warmup", valid=False, status=503,
                       err="the engine stopped unexpectedly (exit code 139)",
                       same_process=False),
              *[make_leg(n) for n in HARNESS_LEGS[1:]]]
LEGS_TIMEOUT60 = [make_leg("warmup", valid=False, status=None,
                           err="request timed out after 60 s"),
                  *[make_leg(n) for n in HARNESS_LEGS[1:]]]

def scenario_v1():
    return {"legs": [LEGS_OK], "gate": True, "evidence": True,
            "clean_capture": True, "pin_scan": {"tuned_solution_lines": ["x"]}}

def strip_known(d: dict) -> dict:
    d = json.loads(json.dumps(d))
    for k in ("retries_used", "burns", "budgets", "bucket_used", "cap", "last_fail", "dir"):
        d.pop(k, None)
    for a in d.get("attempts", []):
        for k in ("real_attempt", "fail_class", "signature", "retry_of",
                  "gpu_error_lines", "drain", "dir"):
            a.pop(k, None)
    return d

EOS_IDS_UNDER_TEST = (248044, 248046)


NEUTRAL_DEFAULTS = {"min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0,
                    "temperature": 1.0, "top_k": 20, "top_p": 0.95}


def speed_case(tag, sc, *, lost_reruns=0, variant=None, real_restore=False,
               patch=None):
    mod = load(RUNNERS["boundary"], tag)
    counters = dict.fromkeys(("boot", "boot_i", "legs", "restore", "stop", "http"), 0)
    out = scratch(tag)
    real_restore_fn = mod.restore
    real_io = {key: getattr(mod, key) for key in ("run_legs", "pin_scan", "pin_evidence_gates")}
    install(mod, sc, out, counters)
    for key in sc.get("real_io", ()):
        setattr(mod, key, real_io[key])
    order = []
    inner_stop = mod.stop_stack
    inner_restore = real_restore_fn if real_restore else mod.restore

    def stop_ordered(**kw):
        order.append("stop")
        return inner_stop(**kw)

    def restore_ordered(**kw):
        order.append("restore")
        return inner_restore(**kw)

    mod.stop_stack = stop_ordered
    mod.restore = restore_ordered
    if patch is not None:
        patch(mod)
    target = variant or mod.FASTEST_ARM
    args = Namespace(drafting="on", lost_reruns=lost_reruns, variants=target)
    error = None
    try:
        mod.run_ladder(args)
    except BaseException as e:
        error = e
    verdict_path = out / "ladder_verdict.json"
    summary = json.loads(verdict_path.read_text()) if verdict_path.exists() else {}
    return mod, out, summary, counters, error, order


SPEED_ART_ATTEMPT = W / "speed_five_warm_legs_d995df88_lost_reruns_zero_20261216" / "fastest_looped_speed"
SPEED_BOOT_RECORD = json.loads((SPEED_ART_ATTEMPT / "records/boot_identity.json").read_text())


def speed_boot_env():
    # The recorded /proc environ of that run: a None entry means the key was ABSENT
    # on the engine process, so it is dropped rather than carried as a value.
    return {k: v for k, v in SPEED_BOOT_RECORD["env"].items() if v is not None}


def legacy_boot_env():
    # The reproducibility arm's tuple as its own config declares it, i.e. what the
    # legacy variants must still be judged against.
    return {"STRATA_POOL_SCAN_RESIST": "0", "STRATA_PREFILL_ATOMICS": "not_allowed",
            "STRATA_PREFILL_CPU_SHARE": "0", "STRATA_PREFILL_HELPER": "1",
            "STRATA_IQ_MT_MIN": "1", "HSA_OVERRIDE_GFX_VERSION": "9.0.6",
            "LD_LIBRARY_PATH": "/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib",
            "STRATA_LOG_TOKENS": "/dev/null", "STRATA_DISK_BEST_TRACE": "1"}


def boot_decision(tag, variant, envr, *, env_error=None, env_tail=b""):
    """Call the runner's own boot() with mocked I/O.  Returns (problems, identity)."""
    mod = load(RUNNERS["boundary"], tag)
    out = scratch(tag)
    adir = out / variant
    (adir / "logs").mkdir(parents=True, exist_ok=True)
    (adir / "records").mkdir(parents=True, exist_ok=True)
    shutil.copy(SPEED_ART_ATTEMPT / "logs/engine.log", adir / "logs/engine.log")
    markers = (SPEED_ART_ATTEMPT / "records/boot_log_markers.txt").read_text()
    echo = dict(SPEED_BOOT_RECORD["speed_startup_gates"]["server_defaults_echo_normalised"])
    health_body = SPEED_BOOT_RECORD["health"]["body"]

    mod.OUT = out
    mod.BOUNDARY_CAPTURE = False
    mod.DRAFTING = "on"
    mod.STEP2_SEQUENCE = False
    mod.ENGINE_ENV = {}

    probes = {"n": 0}

    def wait_health(deadline_s):
        probes["n"] += 1
        # first call is the "is a port already serving" probe; it must be negative
        return (False, "port free") if probes["n"] == 1 else (True, "ok")

    mod.wait_health = wait_health
    mod.server_pid = lambda: None
    if SCOPE == "part3e":
        mod.warm_flag_supported = lambda: SPEED_BOOT_RECORD["pin_scan"]["warm_flag_supported"]
    mod.engine_pid = lambda expected=None, _p=424242: _p
    mod.proc_sha_and_ticks = lambda pid: {"pid": pid,
                                          "exe": os.path.realpath(mod.ENGINE),
                                          "sha256": mod.ENGINE_SHA,
                                          "stat_start_ticks": 5089053}
    pinned = {str(mod.ENGINE): mod.ENGINE_SHA, str(mod.HELPER): mod.HELPER_SHA,
              str(mod.ROCBLAS): mod.ROCBLAS_SHA}
    real_sha = mod.sha256_file
    mod.sha256_file = lambda p: pinned.get(str(p)) or real_sha(p)

    environ_blob = b"".join(f"{k}={v}".encode() + b"\0" for k, v in envr.items())
    maps_text = f"7f00-7f01 r-xp 00000000 00:00 0 {mod.ROCBLAS.parent}/librocblas.so.4\n"
    real_open = open

    def fake_open(path, *a, **k):
        p = str(path)
        if p.endswith("/environ"):
            if env_error is not None:
                raise env_error
            return io.BytesIO(environ_blob + env_tail)
        if p.endswith("/maps"):
            return io.StringIO(maps_text)
        return real_open(path, *a, **k)

    mod.open = fake_open
    mod.http_get = lambda url, timeout=5.0: (200, health_body)
    mod.newest_server_log = lambda: adir / "logs/server.log"
    mod.read_server_sampling_echo = lambda log_path: dict(echo)

    def fake_run(cmd, **kwargs):
        if isinstance(cmd, list) and any("tail -c 200000" in str(c) for c in cmd):
            return types.SimpleNamespace(returncode=0, stdout=markers, stderr="")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    mod.subprocess = types.SimpleNamespace(run=fake_run, DEVNULL=None,
                                          TimeoutExpired=type("T", (Exception,), {}))
    try:
        identity = mod.boot(adir, variant)
        return identity.get("problems", []), identity
    except mod.BootFailed as e:
        try:
            saved = json.loads((adir / "records/boot_identity.json").read_text())
        except (OSError, ValueError):
            saved = {}
        return saved.get("problems", [str(e)]), saved
    finally:
        shutil.rmtree(out, ignore_errors=True)



def eos_serve_line(drafts):
    base = ("strata serve: prompt 154734 tokens = 0 reused + 154734 read "
            "helper=reqs=3 rows=9 bytes=99 timeouts=0 fallbacks=0")
    if drafts is None:
        return base
    return f"{base} drafts accepted {drafts[0]} of {drafts[1]}"


def eos_leg(name, ids, *, finish="stop", count=None, drafts=(0, 0), sent=None,
            body_fields=None):
    n = len(ids) if count is None else count
    fields = (list(body_fields) if body_fields is not None
              else ["model", "messages", "max_tokens", "temperature", "stream",
                    "chat_template_kwargs"])
    return {"leg": name, "valid": True, "purpose": "speed", "same_process": True,
            "retry_markers": [],
            "prompt_tokens": 154734, "cached_tokens": 0,
            "token_count": n, "completion_tokens": n, "finish_reason": finish,
            "completed_serve_lines": [eos_serve_line(drafts)],
            "sampling": {
                "request_as_sent": dict(
                    {"temperature": 1.0, "max_tokens": 3600, "stream": False}
                    if sent is None else sent),
                "request_body_fields": fields,
                "server_defaults_echo_normalised": dict(NEUTRAL_DEFAULTS),
                "config_defaults_as_read": dict(NEUTRAL_DEFAULTS),
                "config_defaults_read_ok": True,
                "shared_settings_nonempty": False}}


def eos_patch(ids_by_leg, *, corrupt=(), drop=()):
    def patch(m):
        def judge(records, adir):
            rec = adir / "records"
            rec.mkdir(parents=True, exist_ok=True)
            ev = {}
            for r in records:
                name = r["leg"]
                intended = ",".join(map(str, ids_by_leg[name]))
                r["token_ids_sha256"] = m.hashlib.sha256(
                    intended.encode()).hexdigest()
                if name not in drop:
                    text = (",".join(map(str, [999999] + ids_by_leg[name]))
                            if name in corrupt else intended)
                    (rec / f"leg_{name}.token-ids.txt").write_text(text)
                ev[name] = m.leg_evidence(r, adir)
            return {"one_engine_process_all_legs": {"pass": True},
                    "evidence": ev, "evidence_missing_legs": [],
                    "warm_gate_repeat1_vs_repeat2": {"pass": True},
                    "repeat_gate_repeat1_vs_repeat2": {"pass": True}}
        m.judge = judge
    return patch


def eos_ids_for(last_id, n=12):
    return [100 + i for i in range(n - 1)] + [last_id]


def eos_case(tag, legs, ids_by_leg, **patch_kw):
    sc = dict(scenario_v1(), legs=[legs])
    return speed_case(tag, sc, patch=eos_patch(ids_by_leg, **patch_kw))


def eos_verdict(tag, legs, ids_by_leg, **patch_kw):
    mod, out, summary, counters, error, _ = eos_case(tag, legs, ids_by_leg, **patch_kw)
    v = vout(summary)
    att = v["attempts"][0] if v.get("attempts") else {}
    return mod, out, v, att, error


ALL_OK_EOS = {n: eos_ids_for(248046) for n in HARNESS_LEGS}

def mock_part3e_restore(mod, out, *, failure=None):
    mod.ROOT = out
    socket_names = ("prod-iq3xxs-ud-mixed.sock", "prod-iq3xxs-ud-mixed2.sock")
    run_dir = out / "run"
    run_dir.mkdir()
    for name in socket_names:
        if failure != "socket_missing" or name != socket_names[1]:
            (run_dir / name).touch()
    launches, probes, connections = [], [], []
    mod.subprocess.DEVNULL = None
    mod.subprocess.run = lambda cmd, **kw: launches.append((cmd, kw))
    prior_pid, prior_identity, prior_health = mod.engine_pid, mod.proc_sha_and_ticks, mod.wait_health
    mod.engine_pid = lambda expected=None: 17 if expected == mod.PROD_ENGINE else prior_pid()
    mod.proc_sha_and_ticks = lambda pid: ({"pid": pid, "sha256": (
        "0" * 64 if failure == "engine" else mod.PROD_ENGINE_SHA)}
        if pid == 17 else prior_identity(pid))

    def health(deadline):
        if not launches:
            return prior_health(deadline)
        probes.append(deadline)
        ok = failure != "health" or len(probes) < 5
        return ok, "mock healthy" if ok else "mock final probe failed"

    def connect(path):
        connections.append(path)
        if failure == "socket_refused" and path == str(run_dir / socket_names[1]):
            raise OSError("mock helper connection refused")

    mod.wait_health = health
    mod.socket = types.SimpleNamespace(AF_UNIX=1, SOCK_STREAM=1, socket=lambda *a:
        types.SimpleNamespace(settimeout=lambda _: None, connect=connect, close=lambda: None))
    return launches, probes, connections

def part3e_cases():
    target = load(RUNNERS["boundary"], "part3e")
    arms = {
        "part3e_swizzle": {"STRATA_GFX906_ATTN_QUERY_SWIZZLE": "1"},
        "part3e_swizzle_reduce12": {"STRATA_GFX906_ATTN_QUERY_SWIZZLE": "1",
                                   "STRATA_GFX906_ATTN_REDUCE12": "1"},
        "part3e_lanecell": {"STRATA_ATTN_LANECELL": "1"},
    }
    keys = set().union(*arms.values()) | {"STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE",
                                          "STRATA_GFX906_ATTN_REDUCE12_TRACE",
                                          "STRATA_ATTN_MERGE_V2"}
    boot_identities = {}
    for arm, expected in arms.items():
        out = scratch(arm + "_prepare")
        target.OUT = out
        target.warm_flag_supported = lambda: False
        target.staged_binary_pin_problems = lambda: []
        target.pinned_parser_option_literals = lambda: (None, "mock")
        target.shutil = types.SimpleNamespace(copytree=lambda *a, **kw: None)
        target.sha256_file = lambda p: {target.ENGINE: target.ENGINE_SHA,
                                       target.ROCBLAS: target.ROCBLAS_SHA}.get(p) or real_sha(p)
        args = Namespace(variants=arm, drafting="on", lost_reruns=0)
        target.prepare(args)
        adir = target.attempt_dir(arm, 0)
        cfg = json.loads((adir / "window-config.json").read_text())
        # Compare to the generated speed basis, not an old child-env record.
        basis_dir = out / "generated_speed_basis"
        basis_dir.mkdir()
        basis_cfg = target.variant_config(target.FASTEST_ARM, "on", basis_dir)
        check(f"3E_{arm}_prepare_exact_config_and_presence_unsets",
              set(p.stem for p in (out / "configs").glob("*.json")) == {arm}
              and not keys.intersection(basis_cfg["env"])
              and not keys.intersection(basis_cfg["env_unset"])
              and cfg["env"] == {**basis_cfg["env"], **expected}
              and set(cfg["env_unset"]) == set(basis_cfg["env_unset"]) | (keys - expected.keys())
              and not set(cfg["env"]) & set(cfg["env_unset"]))
        real_config = target.variant_config

        def bad_config(variant, drafting, path):
            bad = real_config(variant, drafting, path)
            bad["env_unset"].append(next(iter(expected)))
            (path / "window-config.json").write_text(json.dumps(bad))
            return bad

        def missing_merge_unset(variant, drafting, path):
            bad = real_config(variant, drafting, path)
            bad["env_unset"].remove("STRATA_ATTN_MERGE_V2")
            (path / "window-config.json").write_text(json.dumps(bad))
            return bad

        target.variant_config = missing_merge_unset
        try:
            target.prepare(args)
        except RuntimeError as e:
            check(f"3E_{arm}_prepare_requires_merge_v2_unset",
                  "config env_unset lacks STRATA_ATTN_MERGE_V2" in str(e))
        else:
            check(f"3E_{arm}_prepare_requires_merge_v2_unset", False)

        target.variant_config = bad_config
        try:
            target.prepare(args)
        except RuntimeError as e:
            check(f"3E_{arm}_prepare_rejects_overlap", "env and env_unset overlap" in str(e))
        else:
            check(f"3E_{arm}_prepare_rejects_overlap", False)
        finally:
            target.variant_config = real_config
            shutil.rmtree(out)

        env = {**speed_boot_env(), **expected}
        problems, identity = boot_decision(arm + "_boot", arm, env)
        boot_identities[arm] = identity
        check(f"3E_{arm}_boot_captures_exact_environment",
              not problems and identity.get("child_env_capture_ok") is True
              and {k: identity["env"][k] for k in keys} == {k: expected.get(k) for k in keys}
              and identity["env"]["STRATA_PREFILL_ATOMICS"] is None
              and not any(p in problems for p in old_pair))
        for k in sorted(keys):
            wrong = {**env, k: "0" if k in expected else ""}
            problems, _ = boot_decision(arm + "_boot_env_mismatch", arm, wrong)
            check(f"3E_{arm}_boot_rejects_{k}", any(k in p for p in problems))
        problems, _ = boot_decision(arm + "_bad_capture", arm, env, env_tail=b"incomplete")
        check(f"3E_{arm}_rejects_malformed_capture", any("environment capture failed" in p for p in problems))

    arm = next(iter(arms))
    identity = boot_identities[arm]
    for suffix, overrides in (("two_arms", ["--variants", ",".join(arms)]),
                              ("repeat_same_arm", ["--variants", f"{arm},{arm}"]),
                              ("retry_enabled", ["--lost-reruns", "1"]),
                              ("drafting_off", ["--drafting", "off"]),
                              ("trace_mode", ["--require-trace-coverage"]),
                              ("diagnostic_override", ["--engine-env", "STRATA_ATTN_LANECELL=1"]),
                              ("boundary_mode", ["--untimed-boundary-capture"])):
        original = sys.argv
        target.prepare = lambda *a: (_ for _ in ()).throw(AssertionError("must refuse before prepare"))
        sys.argv = ["draft_runner.py", "--out", str(SCRATCH_ROOT / "unused_3e_output"),
                    "--variants", arm, "--lost-reruns", "0", *overrides, "run"]
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                target.main()
        except SystemExit as e:
            check(f"3E_selection_rejects_{suffix}", e.code == 2)
        else:
            check(f"3E_selection_rejects_{suffix}", False)
        finally:
            sys.argv = original

    stages = ("verify: loop plan audit ok: stage [0,30) visits 2 passes {0,1}\n"
              "verify: loop plan audit ok: stage [30,48) visits 2 passes {0,1}\n")
    for case in ("five_legs", "audit_missing", "engine_drift", "start_ticks_drift", "pin_off_boot", "pin_off_after",
                 "boot_rejected", "restore_unverified"):
        requests = []
        launches = []
        pin_line = "strata loop_adapter: STRATA_PREFILL_ATOMICS='' is not 'not_allowed': the pin is OFF\n"

        def patch(mod):
            nonlocal launches
            eos_patch(ALL_OK_EOS)(mod)
            mod.warm_flag_supported = lambda: False
            real_legs = mod.run_legs
            mod.build_msgs = lambda: []
            mod.FROZEN_PAYLOAD_SHA = mod.hashlib.sha256(b"[]").hexdigest()
            mod.engine_pid = lambda *a: identity["engine"]["pid"]
            def engine_snapshot(pid):
                info = dict(identity["engine"])
                if case == "engine_drift" and len(requests) == 3:
                    info["sha256"] = "0" * 64
                if case == "start_ticks_drift":
                    info["stat_start_ticks"] += 1
                return info

            mod.proc_sha_and_ticks = engine_snapshot
            mod.proc_mem = mod.host_mem = mod.vram_snapshot = lambda *a: {}
            mod.newest_server_log = lambda: None
            mod.read_server_sampling_echo = lambda *a: dict(NEUTRAL_DEFAULTS)
            mod.shared_settings_nonempty = lambda *a: False
            mod.start_leg_sampler = lambda *a: None
            mod.stop_leg_sampler = lambda *a: healthy_peaks()
            mod.cleanup_sess = lambda *a: None

            def safe_open(path, *a, **kw):
                if str(path).startswith("/proc/"):
                    if not str(path).endswith("/clear_refs"):
                        raise AssertionError(f"unexpected per-leg proc read: {path}")
                    return io.StringIO()
                return open(path, *a, **kw)

            mod.open = safe_open

            def boot(adir, variant):
                if case == "boot_rejected":
                    raise mod.BootFailed("mocked attention boot refusal")
                log = adir / "logs/engine.log"
                log.write_text(pin_line if case == "pin_off_boot" else "")
                boot_pin = mod.pin_scan(log, variant=variant)
                log.write_text("")
                return dict(identity, pin_scan=boot_pin)

            def run_legs(adir, variant):
                def post(body):
                    idx = len(requests)
                    requests.append(body)
                    with (adir / "tokens.txt").open("a") as tokens:
                        tokens.writelines(f"T {n}\n" for n in ALL_OK_EOS[HARNESS_LEGS[idx]])
                    with (adir / "logs/engine.log").open("a") as log:
                        if idx == 0 and case != "audit_missing":
                            log.write(stages)
                        log.write(eos_serve_line((0, 0)) + "\n")
                        if idx == len(HARNESS_LEGS) - 1 and case == "pin_off_after":
                            log.write(pin_line)
                    return 200, {"choices": [{"message": {"content": "mock"}, "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": 154734, "completion_tokens": 12}}, "", 1.0
                mod.post_chat_body = post
                return real_legs(adir, variant)

            mod.boot = boot
            mod.run_legs = run_legs
            mod.pinned_parser_option_literals = lambda: (None, "mock")
            launches, _, _ = mock_part3e_restore(
                mod, mod.OUT, failure="engine" if case == "restore_unverified" else None)

        sc = dict(scenario_v1(), real_io=("run_legs", "pin_scan", "pin_evidence_gates"))
        if case == "boot_rejected":
            sc["stop_stack_rc"] = 1
        mod, out, summary, _, error, order = speed_case("3e_" + case, sc, variant=arm,
            patch=patch, real_restore=True)
        verdict = vout(summary)
        attempts = verdict.get("attempts", [])
        att = attempts[0] if attempts else {}
        status = json.loads((out / "ladder_status.json").read_text())
        check(f"3E_{case}_one_attempt_checked_restore",
              len(attempts) == 1 and verdict.get("retry_disabled") is True
              and order[0] == "stop" and order[-1] == "restore"
              and len(launches) == (0 if case == "boot_rejected" else 1)
              and (isinstance(error, mod.RestoreRefused)
                   and summary.get("restore", {}).get("failed_check") == "stop_all"
                   if case == "boot_rejected" else isinstance(error, mod.RestoreUnverified)
                   if case == "restore_unverified" else summary.get("restore_ok") is True))
        if case == "five_legs":
            check("3E_five_legs_boot_bound_and_eos_only_waiver",
                  error is None and verdict.get("status") == "pass" and len(requests) == 5
                  and all(r["temperature"] == 1.0 for r in requests)
                  and all(att.get("attention_boot_binding", {}).values())
                  and bool(att.get("attention_boot_binding"))
                  and att.get("draft_gates_waived_for_early_eos") == sorted(HARNESS_LEGS)
                  and att["pin_evidence_gates"]["attention_verified_child_env_atomics_absent"] is True)
        elif case == "audit_missing":
            check("3E_missing_first_leg_audit_refuses_before_leg_two",
                  len(requests) == 1 and verdict.get("status") == "lost"
                  and "loop plan audit" in att.get("error", ""))
        elif case in ("engine_drift", "start_ticks_drift"):
            check(f"3E_{case}_vs_boot_refused", len(requests) == 5 and verdict.get("status") == "lost"
                  and "attention:leg_engine_matches_boot" in att.get("invalid_evidence", []))
        elif case.startswith("pin_off"):
            check(f"3E_{case}_contradicts_verified_absence", len(requests) == 5
                  and verdict.get("status") == "lost"
                  and "pin:unexpected_loop_pin_off_absent" in att.get("invalid_evidence", []))
        elif case == "restore_unverified":
            restore_record = json.loads((out / "records/restore.json").read_text())
            check("3E_unverified_restore_preserves_measurement_and_raw_evidence",
                  len(requests) == 5 and verdict.get("status") == "pass"
                  and status == summary and status.get("measurement_status") == "measurement_complete"
                  and status.get("status") == "restore_unverified" and "restore_ok" not in status
                  and status["restore"]["failed_checks"] == ["production_engine_sha256"]
                  and restore_record["engine"]["sha256"] == "0" * 64
                  and restore_record["drain"] is True and restore_record["stop_exit_code"] == 0
                  and len(restore_record["health_probes"]) == 5)
        else:
            check("3E_zero_legs_never_claim_measurement", not requests and verdict.get("status") == "lost"
                  and status.get("status") == "restore_refused"
                  and mod.faithful_measurement_status({**summary, "status": None})[0] == "measurement_not_reached")
        shutil.rmtree(out)

    for failure, expected in (
            (None, None),
            ("socket_missing", "helper_socket:prod-iq3xxs-ud-mixed2.sock"),
            ("socket_refused", "helper_socket:prod-iq3xxs-ud-mixed2.sock"),
            ("health", "five_health_probes"),
            ("missing", "missing_current_restore_evidence"),
            ("stale", "missing_current_restore_evidence")):
        tag = f"3e_restore_{failure or 'verified'}"
        out = scratch(tag)
        restore_mod = load(RUNNERS["boundary"], tag)
        restore_mod.OUT = out
        restore_mod.os = types.SimpleNamespace(environ={**dict.fromkeys(keys, "1"), "KEEP_ME": "yes"})
        stops = []
        restore_mod.stop_stack = lambda **kw: stops.append(kw) or 0
        restore_mod.restore_drain_ok = lambda evidence: True
        launches, probes, connections = mock_part3e_restore(restore_mod, out, failure=failure)
        record_path = out / "records/restore.json"
        if failure in ("missing", "stale"):
            restore_mod.restore = lambda **kw: launches.append(kw)
        if failure == "stale":
            restore_mod.write_restore_record(verified_record)
        summary = {"variants_order": [arm], "measurement_status": "measurement_complete"}
        error = None
        try:
            restore_mod.restore_with_summary(summary)
        except restore_mod.RestoreUnverified as exc:
            error = exc
        check(f"{tag}_runs_one_drain_and_one_restore", len(stops) == len(launches) == 1)
        if failure is None:
            verified_record = json.loads(record_path.read_text())
            check("3E_checked_restore_requires_five_probes_pin_and_both_sockets_and_scrubs_env",
                  error is None and summary.get("restore_ok") is True
                  and "--recover" in launches[0][0][-1] and launches[0][1]["env"] == {"KEEP_ME": "yes"}
                  and keys <= restore_mod.os.environ.keys() and probes == [300] * 5
                  and connections == [str(out / "run" / name) for name in restore_mod.PROD_RESTORE_SOCKETS]
                  and verified_record["engine_sha_ok"] is True
                  and verified_record["drain"] is True and verified_record["stop_exit_code"] == 0)
        else:
            check(f"{tag}_cannot_mark_restore_verified",
                  isinstance(error, restore_mod.RestoreUnverified)
                  and summary.get("status") == "restore_unverified" and "restore_ok" not in summary
                  and summary["restore"]["failed_checks"] == [expected]
                  and summary["measurement_status"] == "measurement_complete")
            if failure == "stale":
                check("3E_stale_success_record_is_not_reused_or_overwritten",
                      json.loads(record_path.read_text()) == verified_record)
            elif failure == "missing":
                check("3E_missing_record_is_not_fabricated", not record_path.exists())
            else:
                raw = json.loads(record_path.read_text())
                expected_socket = {"exists": failure != "socket_missing", "accepts": failure == "health"}
                check(f"{tag}_preserves_raw_diagnostics",
                      raw["helper_sockets"]["prod-iq3xxs-ud-mixed2.sock"] == expected_socket
                      and raw["health_probes"][-1]["ok"] is (failure != "health"))
        shutil.rmtree(out)
    problems, legacy = boot_decision("3e_legacy_boot", "helper_mt_min_cpu0", legacy_boot_env())
    legacy_gates = target.pin_evidence_gates({"warm_flag_supported": False}, {})
    check("3E_legacy_keys_and_positive_pin_requirements_unchanged",
          not any(p in problems for p in old_pair) and not keys.intersection(legacy.get("env", {}))
          and "child_env_capture_ok" not in legacy
          and not legacy_gates["prefill_pin_took_present"] and not legacy_gates["loop_pin_took_present"]
          and "attention_verified_child_env_atomics_absent" not in legacy_gates)


if SCOPE == "part3e":
    real_sha = load(RUNNERS["boundary"], "part3e_sha").sha256_file
    old_pair = ["STRATA_POOL_SCAN_RESIST != 0", "STRATA_PREFILL_ATOMICS != not_allowed"]
    part3e_cases()
    print(f"TOTAL {len(results)} checks, {sum(ok for _, ok in results)} passed, "
          f"{sum(not ok for _, ok in results)} failed")
    sys.exit(0 if all(ok for _, ok in results) else 1)

# The plain runner's sampling gates, exercised through the runner's own functions
# only: no runner change was made to make this test easier.  Since the operator's
# instruction of 2026-12-16 ("make sure to measure all speeds at temp 1 and default
# sampling params") a leg DECLARES a purpose and the purpose fixes the required
# temperature: speed is exactly 1.0, determinism is exactly 0.0.  Both are exact
# equality against a named constant and both fail closed.  Penalties stay gated for
# both purposes; top_p, top_k and min_p stay recorded only; max_tokens stays
# recorded only; stream is gone from the gates as a transport property.  The
# config's raw block is recorded for comparison but is NOT a gate, because the
# server normalises it (aliases folded, floats cast, nulls dropped) before use.
PLAIN = W / "run_warm_temp0_ladder.py"
plain = load(PLAIN, "plain_sampling")
plain_src = PLAIN.read_text()

# The sampling block the server is expected to normalise to: temperature 1.0 as
# the DEFAULTS layer, the three truncation keys as they are, and the penalties
# neutral.  Used as the normalised echo in these checks.


# Each leg's purpose is declared with its name and there are exactly two values.
# The zero constant is untouched and the one constant is added beside it, neither
# repurposed; the required-temperature table is what both purposes read.
check("S1_plain_leg_purpose_declared_with_exactly_two_values",
      plain.LEG_PURPOSES == (plain.LEG_PURPOSE_SPEED, plain.LEG_PURPOSE_DETERMINISM)
      and len(plain.LEG_PURPOSES) == 2
      and plain.REGIME_REQUEST_TEMPERATURE == 0.0
      and plain.REGIME_SPEED_REQUEST_TEMPERATURE == 1.0
      and plain.LEG_PURPOSE_REQUIRED_TEMPERATURE == {
          plain.LEG_PURPOSE_SPEED: 1.0, plain.LEG_PURPOSE_DETERMINISM: 0.0}
      and set(plain.LEG_PURPOSES_BY_NAME) == set(plain.LEG_NAMES)
      and all(v in plain.LEG_PURPOSES for v in plain.LEG_PURPOSES_BY_NAME.values())
      and all(plain.leg_purpose_for(n) == plain.LEG_PURPOSES_BY_NAME[n]
              for n in plain.LEG_NAMES))

# The body is built FROM the declared purpose, so temperature follows declaration
# and not the reverse.  A speed leg passes at one, a determinism leg passes at
# zero, and each FAILS when handed the other purpose's temperature: that is the
# whole point of declaring the purpose instead of inferring it.
plain_speed_sent = plain.request_sampling_as_sent(plain.build_chat_body(
    [{"role": "user", "content": "x"}], plain.REQUEST_MAX_TOKENS, plain.LEG_PURPOSE_SPEED))
plain_det_sent = plain.request_sampling_as_sent(plain.build_chat_body(
    [{"role": "user", "content": "x"}], plain.REQUEST_MAX_TOKENS,
    plain.LEG_PURPOSE_DETERMINISM))
speed_ok = plain.leg_sampling_gates(plain_speed_sent, dict(NEUTRAL_DEFAULTS), False,
                                    plain.LEG_PURPOSE_SPEED)
det_ok = plain.leg_sampling_gates(plain_det_sent, dict(NEUTRAL_DEFAULTS), False,
                                  plain.LEG_PURPOSE_DETERMINISM)
speed_at_det_temp = plain.leg_sampling_gates(dict(plain_speed_sent, temperature=0.0),
                                             dict(NEUTRAL_DEFAULTS), False,
                                             plain.LEG_PURPOSE_SPEED)
det_at_speed_temp = plain.leg_sampling_gates(dict(plain_det_sent, temperature=1.0),
                                             dict(NEUTRAL_DEFAULTS), False,
                                             plain.LEG_PURPOSE_DETERMINISM)
check("S2_plain_speed_requires_one_and_determinism_requires_zero",
      plain_speed_sent.get("temperature") == 1.0
      and plain_det_sent.get("temperature") == 0.0
      and all(speed_ok.values()) and all(det_ok.values())
      and [k for k, ok in speed_at_det_temp.items() if not ok]
      == ["request_temperature_matches_leg_purpose"]
      and [k for k, ok in det_at_speed_temp.items() if not ok]
      == ["request_temperature_matches_leg_purpose"])

# Fail-closed on the three ways this can go wrong: a temperature the record does
# not carry, one that will not compare as a number, and a purpose that was never
# declared.  None of them may pass, and none may be coerced into a pass.
def raises(fn, exc) -> bool:
    try:
        fn()
    except exc:
        return True
    return False

missing_temp = plain.leg_sampling_gates({"max_tokens": 3600}, dict(NEUTRAL_DEFAULTS),
                                        False, plain.LEG_PURPOSE_SPEED)
str_temp = plain.leg_sampling_gates({"temperature": "1.0"}, dict(NEUTRAL_DEFAULTS),
                                    False, plain.LEG_PURPOSE_SPEED)
check("S3_plain_missing_unparseable_temperature_and_undeclared_purpose_fail_closed",
      missing_temp["request_temperature_matches_leg_purpose"] is False
      and str_temp["request_temperature_matches_leg_purpose"] is False
      and raises(lambda: plain.leg_sampling_gates(plain_speed_sent, dict(NEUTRAL_DEFAULTS),
                                                  False, "measured"), ValueError)
      and raises(lambda: plain.leg_purpose_for("no_such_leg"), ValueError)
      and raises(lambda: plain.build_chat_body([], 10, "measured"), KeyError))

# The operator asked for DEFAULT sampling params at temperature one, so a speed leg
# additionally requires neutral penalties and no penalty_last_n set while penalties
# are on.  The neutral-value tests are the ones already here, not a second notion of
# neutral.  The request must still CARRY its temperature: that key is how the leg
# declares its own temperature, so omitting it must fail rather than pass.
speed_pen_on = plain.leg_sampling_gates(
    plain_speed_sent, dict(NEUTRAL_DEFAULTS, repetition_penalty=1.2), False,
    plain.LEG_PURPOSE_SPEED)
speed_lastn_on = plain.leg_sampling_gates(
    plain_speed_sent, dict(NEUTRAL_DEFAULTS, repetition_penalty=1.2, penalty_last_n=64),
    False, plain.LEG_PURPOSE_SPEED)
speed_lastn_neutral = plain.leg_sampling_gates(
    plain_speed_sent, dict(NEUTRAL_DEFAULTS, penalty_last_n=64), False,
    plain.LEG_PURPOSE_SPEED)
check("S4_plain_speed_requires_default_sampling_parameters",
      speed_pen_on["penalties_neutral"] is False
      and [k for k, ok in speed_pen_on.items() if not ok] == ["penalties_neutral"]
      and speed_lastn_on["penalty_last_n_absent_while_penalties_on"] is False
      and speed_lastn_neutral["penalty_last_n_absent_while_penalties_on"] is True
      and all(speed_lastn_neutral.values())
      and plain.leg_sampling_gates({}, dict(NEUTRAL_DEFAULTS), False,
                                   plain.LEG_PURPOSE_SPEED)
      ["request_temperature_matches_leg_purpose"] is False
      and plain_speed_sent.get("temperature") == 1.0)

# A TRUNCATION KEY ADDED OR ALTERED IN THE CONFIG VOIDS A SPEED LEG.  This is the
# property the pre-temp-1 runner had and the temp-1 fix dropped: recording top_p,
# top_k and min_p alone let a top_k of 1 or a top_p of 0.5 pass every gate green
# while the leg was effectively greedy at temperature one and the report still said
# "default sampling params".  The gate compares the server's NORMALISED echo with
# the recorded defaults, for SPEED legs only: at temperature zero truncation cannot
# remove rank 1, so a DETERMINISM leg keeps its old reasoning and is still not gated
# on these keys.  max_tokens stays recorded only for both purposes.
plain_trunc_topk1 = plain.leg_sampling_gates(
    plain_speed_sent, dict(NEUTRAL_DEFAULTS, top_k=1), False, plain.LEG_PURPOSE_SPEED)
plain_trunc_topp = plain.leg_sampling_gates(
    plain_speed_sent, dict(NEUTRAL_DEFAULTS, top_p=0.5), False, plain.LEG_PURPOSE_SPEED)
plain_trunc_minp = plain.leg_sampling_gates(
    plain_speed_sent, dict(NEUTRAL_DEFAULTS, min_p=0.05), False, plain.LEG_PURPOSE_SPEED)
plain_trunc_all = plain.leg_sampling_gates(
    plain_speed_sent, dict(NEUTRAL_DEFAULTS, top_p=0.5, top_k=40, min_p=0.05), False,
    plain.LEG_PURPOSE_SPEED)
plain_trunc_det = plain.leg_sampling_gates(
    plain_det_sent, dict(NEUTRAL_DEFAULTS, top_k=1), False,
    plain.LEG_PURPOSE_DETERMINISM)
plain_trunc_noecho = plain.leg_sampling_gates(
    plain_speed_sent, {}, False, plain.LEG_PURPOSE_SPEED)
check("S5_plain_truncation_key_added_or_altered_in_the_config_voids_a_speed_leg",
      [k for k, ok in plain_trunc_topk1.items() if not ok]
      == ["truncation_keys_match_recorded_defaults"]
      and [k for k, ok in plain_trunc_topp.items() if not ok]
      == ["truncation_keys_match_recorded_defaults"]
      and [k for k, ok in plain_trunc_minp.items() if not ok]
      == ["truncation_keys_match_recorded_defaults"]
      and [k for k, ok in plain_trunc_all.items() if not ok]
      == ["truncation_keys_match_recorded_defaults"]
      and plain_trunc_noecho["truncation_keys_match_recorded_defaults"] is False
      and "truncation_keys_match_recorded_defaults" not in plain_trunc_det
      and all(plain_trunc_det.values())
      and all(plain.leg_sampling_gates(dict(plain_speed_sent, max_tokens=8192),
                                       dict(NEUTRAL_DEFAULTS), False,
                                       plain.LEG_PURPOSE_SPEED).values())
      and all(plain.leg_sampling_gates(dict(plain_det_sent, max_tokens=8192),
                                       dict(NEUTRAL_DEFAULTS), False,
                                       plain.LEG_PURPOSE_DETERMINISM).values())
      and plain_speed_sent.get("max_tokens") == plain.REQUEST_MAX_TOKENS
      and "seed" not in plain_speed_sent
      and plain.TRUNCATION_KEYS_GATED_FOR_SPEED == ("top_p", "top_k", "min_p")
      and plain.truncation_keys_match_recorded_defaults(dict(NEUTRAL_DEFAULTS)) is True
      and plain.truncation_keys_match_recorded_defaults(None) is False
      and plain.truncation_keys_match_recorded_defaults({}) is False)

# AN UNEXPECTED SENT FIELD VOIDS A LEG, for every purpose.  This restores, as a
# KEY-SET test, what the old exact-dictionary check gave: the body builder emits
# only temperature, max_tokens, stream, chat_template_kwargs, model and messages,
# so a truncation key, a penalty, a seed or any other field arriving inside the
# request is not a legitimate variation and fails closed.  It costs nothing on the
# real request, which carries none of them.
plain_extra_topk = plain.leg_sampling_gates(
    dict(plain_speed_sent, top_k=20), dict(NEUTRAL_DEFAULTS), False,
    plain.LEG_PURPOSE_SPEED)
plain_extra_pres = plain.leg_sampling_gates(
    dict(plain_speed_sent, presence_penalty=0.0), dict(NEUTRAL_DEFAULTS), False,
    plain.LEG_PURPOSE_SPEED)
plain_extra_freq = plain.leg_sampling_gates(
    dict(plain_det_sent, frequency_penalty=0.0), dict(NEUTRAL_DEFAULTS), False,
    plain.LEG_PURPOSE_DETERMINISM)
plain_extra_seed = plain.leg_sampling_gates(
    dict(plain_speed_sent, seed=0), dict(NEUTRAL_DEFAULTS), False,
    plain.LEG_PURPOSE_SPEED)
plain_body_keys = set(plain.build_chat_body([], plain.REQUEST_MAX_TOKENS,
                                            plain.LEG_PURPOSE_SPEED))
check("S13_plain_unexpected_sent_field_voids_a_leg",
      [k for k, ok in plain_extra_topk.items() if not ok]
      == ["sent_fields_within_permitted_set"]
      and [k for k, ok in plain_extra_pres.items() if not ok]
      == ["sent_fields_within_permitted_set"]
      and [k for k, ok in plain_extra_freq.items() if not ok]
      == ["sent_fields_within_permitted_set"]
      # A seed is not in the intended set either, so it fails closed too: the test
      # is a subset test against the whole allowed key set, not only against the
      # five named sampling fields.
      and [k for k, ok in plain_extra_seed.items() if not ok]
      == ["sent_fields_within_permitted_set"]
      and plain.SENT_FIELDS_NOT_PERMITTED
      == ("top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty")
      and plain_body_keys
      == {"model", "messages", "max_tokens", "temperature", "stream",
          "chat_template_kwargs"}
      and set(plain.ALLOWED_REQUEST_BODY_FIELDS) == plain_body_keys
      and not (plain_body_keys & set(plain.SENT_FIELDS_NOT_PERMITTED))
      and all(plain.leg_sampling_gates(plain_speed_sent, dict(NEUTRAL_DEFAULTS),
                                       False, plain.LEG_PURPOSE_SPEED).values()))

# A DETERMINISM leg's requirements are unchanged: penalties still gated, an absent
# or empty server echo still fails CLOSED, and a non-empty shared-settings layer is
# still refused.  Nothing here was relaxed to make room for the speed purpose.
det_noecho = plain.leg_sampling_gates(plain_det_sent, {}, False,
                                      plain.LEG_PURPOSE_DETERMINISM)
det_shared = plain.leg_sampling_gates(plain_det_sent, dict(NEUTRAL_DEFAULTS), True,
                                      plain.LEG_PURPOSE_DETERMINISM)
det_pen = plain.leg_sampling_gates(plain_det_sent,
                                   dict(NEUTRAL_DEFAULTS, presence_penalty=0.5), False,
                                   plain.LEG_PURPOSE_DETERMINISM)
check("S6_plain_determinism_penalties_echo_and_shared_settings_unchanged",
      [k for k, ok in det_noecho.items() if not ok]
      == ["server_sampling_defaults_echo_parsed"]
      and [k for k, ok in det_shared.items() if not ok]
      == ["shared_settings_absent_or_empty"]
      and [k for k, ok in det_pen.items() if not ok] == ["penalties_neutral"]
      and all(plain.leg_sampling_gates(plain_det_sent, {"repetition_penalty": 1.0},
                                       False, plain.LEG_PURPOSE_DETERMINISM).values()))

# THE CONSEQUENCE OF THE OPERATOR'S CHANGE, ASSERTED.  At temperature one a fixed
# generation cap does not produce a fixed token count, so token-count equality
# across legs is no longer a valid assertion for a speed leg and is scoped to
# determinism legs only.  A speed pair with different ids and different lengths
# still passes; a determinism pair with different ids still fails.
S7_DIR = scratch("s7_plain_judge")
(S7_DIR / "records").mkdir(parents=True, exist_ok=True)

def plain_leg(name: str, purpose: str, ids: list) -> dict:
    (S7_DIR / f"records/leg_{name}.token-ids.txt").write_text(",".join(map(str, ids)))
    return {"leg": name, "purpose": purpose, "prompt_lines": [("p", "0", "1")],
            "done_line_count": 1, "retry_markers": [], "same_process": True,
            "proc_before": {"pid": 41, "stat_start_ticks": 7},
            "proc_after": {"pid": 41, "stat_start_ticks": 7},
            "token_count": len(ids), "completion_tokens": len(ids), "cached_tokens": 0,
            "payload_sha256": plain.FROZEN_PAYLOAD_SHA, "token_ids_sha256": "t" * 64}

def plain_judge(purpose: str, ids_a: list, ids_b: list) -> dict:
    recs = [plain_leg("warmup", purpose, ids_a),
            plain_leg("warm_repeat_1", purpose, ids_a),
            plain_leg("warm_repeat_2", purpose, ids_b),
            plain_leg("warm_repeat_3", purpose, ids_b),
            plain_leg("warm_repeat_4", purpose, ids_b)]
    return plain.judge(recs, S7_DIR)["warm_gate_repeat1_vs_repeat2"]

speed_pair = plain_judge(plain.LEG_PURPOSE_SPEED, [1, 2, 3], [4, 5])
det_pair = plain_judge(plain.LEG_PURPOSE_DETERMINISM, [1, 2, 3], [4, 5])
det_same = plain_judge(plain.LEG_PURPOSE_DETERMINISM, [1, 2, 3], [1, 2, 3])
check("S7_plain_token_count_equality_scoped_to_determinism_legs",
      speed_pair["token_identity_required"] is False
      and speed_pair["byte_identical"] is False
      and speed_pair["counts"] == [3, 2]
      and speed_pair["pass"] is True
      and "speed pair" in speed_pair["token_identity_scope"]
      and det_pair["token_identity_required"] is True
      and det_pair["byte_identical"] is False
      and det_pair["pass"] is False
      and det_same["pass"] is True)

# The messages-only payload sha guard and the token-id comparison are untouched, the
# whole-body sha is still recorded under its unpinned name, and the frozen 699-token
# / 2e24229a reference is still EMITTED and never enforced: a speed leg with one
# token passes the warm gate while its count_match against the reference is False.
plain_judge_ref = plain.judge([plain_leg(n, plain.LEG_PURPOSE_SPEED, [1])
                               for n in HARNESS_LEGS],
                              S7_DIR)
check("S8_plain_payload_sha_guard_intact_and_frozen_token_reference_emitted_only",
      plain.FROZEN_PAYLOAD_SHA
      == "1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581"
      and plain.FROZEN_TOKEN_COUNT == 699
      and plain.FROZEN_TOKEN_SHA.startswith("2e24229a")
      and 'r["payload_sha256"] == FROZEN_PAYLOAD_SHA' in plain_src
      and 'json.dumps(msgs, sort_keys=True)' in plain_src
      and "la == lb" in plain_src
      and '"request_body_sha256_unpinned_record": body_sha' in plain_src
      and '"request_body_sha256_comparison": "none"' in plain_src
      and '"request_body_sha256": body_sha' not in plain_src
      and plain_judge_ref["warm_gate_repeat1_vs_repeat2"]["pass"] is True
      and plain_judge_ref["vs_frozen_699"]["warmup"]["count_match"] is False
      and "emitted only" in plain_judge_ref["vs_frozen_699"]["warmup"]["count_match_scope"]
      and "vs_frozen_699" not in json.dumps(
          plain_judge_ref["warm_gate_repeat1_vs_repeat2"]))

# Both runners declare the purpose before the body exists, record it in the leg
# record beside the gates it was judged against, and take the temperature from the
# purpose table rather than a literal.
boundary_src = RUNNERS["boundary"].read_text()
check("S9_purpose_declared_recorded_and_read_from_the_purpose_table",
      "purpose = leg_purpose_for(name)" in plain_src
      and "purpose = leg_purpose_for(name)" in boundary_src
      and "LEG_PURPOSE_REQUIRED_TEMPERATURE[purpose]" in plain_src
      and "LEG_PURPOSE_REQUIRED_TEMPERATURE[purpose]" in boundary_src
      and '"purpose": purpose' in plain_src
      and '"purpose": purpose' in boundary_src
      and '"purpose_required_temperature"' in plain_src
      and '"purpose_required_temperature"' in boundary_src
      and '"temperature": 0.0, "stream": False' not in plain_src
      and '"temperature": 0.0, "stream": False' not in boundary_src)

# The boundary runner's sampling gates live inside leg_evidence, beside
# usage_prompt_154734.  It is exercised through that function itself, with the leg
# record shape run_legs writes.  Each purpose is judged against its declared
# requirement, and an undeclared purpose is invalid evidence rather than a default.
BOUNDARY_SAMPLING = load(RUNNERS["boundary"], "boundary_sampling")
# T1: THE LEG TUPLE AND THE PURPOSE MAP MUST AGREE IN EVERY RUNNER THAT HAS BOTH.
# This is the check the two statements never had: it is not satisfied by a name
# being present in one and absent from the other, by a leg with no purpose, by a
# purpose that is not a declared value, or by a runner whose tuple drifted from the
# five-warm-leg shape the operator's repetition rule needs.  It reads the runners
# themselves, so a future edit to either statement alone fails here.
PURPOSE_MAP_RUNNERS = {"plain": plain, "boundary": BOUNDARY_SAMPLING}
def leg_purpose_disagreement(mod) -> list:
    # Returns the reasons the tuple and the map disagree, so a failure prints the
    # cause instead of a bare False.
    reasons = []
    names = list(getattr(mod, "LEG_NAMES", ()))
    purposes = dict(getattr(mod, "LEG_PURPOSES_BY_NAME", {}))
    if set(purposes) != set(names):
        reasons.append(f"key set differs: missing={sorted(set(names) - set(purposes))} "
                       f"extra={sorted(set(purposes) - set(names))}")
    if len(set(names)) != len(names):
        reasons.append("duplicate leg name in the tuple")
    for n in names:
        if n not in purposes:
            reasons.append(f"leg {n!r} has no declared purpose")
        elif purposes[n] not in getattr(mod, "LEG_PURPOSES", ()):
            reasons.append(f"leg {n!r} declares unknown purpose {purposes[n]!r}")
    if tuple(names) != HARNESS_LEGS:
        reasons.append(f"tuple {tuple(names)!r} is not the five warm legs")
    return reasons

check("T1_leg_tuple_and_purpose_map_agree_in_every_runner",
      all(not leg_purpose_disagreement(m) for m in PURPOSE_MAP_RUNNERS.values())
      and all(len(m.LEG_NAMES) == 5 and m.LEG_NAMES[0] == "warmup"
              for m in PURPOSE_MAP_RUNNERS.values())
      and all(m.leg_purpose_for(n) == m.LEG_PURPOSE_SPEED
              for m in PURPOSE_MAP_RUNNERS.values() for n in m.LEG_NAMES))

bs_dir = scratch("s10_boundary_sampling")
(bs_dir / "records").mkdir(parents=True, exist_ok=True)
(bs_dir / "records/leg_warmup.token-ids.txt").write_text("1,2,3")
bs_ids_sha = BOUNDARY_SAMPLING.sha256_file(bs_dir / "records/leg_warmup.token-ids.txt")
# THE SERVE LINE THIS PIN REALLY PRINTS.  The warm_repeat_determinism/helper_busy
# suffix is printed by --warm-repeat-determinism, which the pinned engine does not
# parse, so its log carries no such suffix and the capability-named gate is the one
# that proves the absence.  A fixture that kept the suffix would describe a pin the
# window does not run, and would fail the gate for the wrong reason.
SERVE_LINE_OK = ("strata serve: prompt 154734 tokens = 0 reused + 154734 read "
                 "helper=reqs=3 rows=9 bytes=99 timeouts=0 fallbacks=0 "
                 "drafts accepted 1 of 2")

def boundary_leg(purpose="speed", sent=None, echo=None, shared_nonempty=False,
                 cfg=None) -> dict:
    # The shape run_legs writes: the declared purpose, the request as sent, the
    # server's normalised defaults echo (the gated view), the raw config block
    # (recorded only), and the shared-settings state.  sent=None means the speed
    # request at temperature one.
    return {"leg": "warmup", "purpose": purpose, "same_process": True,
            "retry_markers": [], "prompt_tokens": 154734, "cached_tokens": 0,
            "token_count": 3, "completion_tokens": 3, "token_ids_sha256": bs_ids_sha,
            "completed_serve_lines": [SERVE_LINE_OK],
            "sampling": {
                "request_as_sent": dict({"temperature": 1.0, "max_tokens": 3600,
                                         "stream": False} if sent is None else sent),
                "server_defaults_echo_normalised":
                    dict(NEUTRAL_DEFAULTS) if echo is None else echo,
                "config_defaults_as_read": dict(
                    NEUTRAL_DEFAULTS if cfg is None else cfg),
                "config_defaults_read_ok": True,
                "shared_settings_nonempty": shared_nonempty,
                "effective": {"status": "not_yet_verified"}}}

bs_speed = BOUNDARY_SAMPLING.leg_evidence(boundary_leg(), bs_dir)
bs_det = BOUNDARY_SAMPLING.leg_evidence(
    boundary_leg(purpose="determinism", sent={"temperature": 0.0, "max_tokens": 3600}),
    bs_dir)
bs_speed_at_zero = BOUNDARY_SAMPLING.leg_evidence(
    boundary_leg(sent={"temperature": 0.0, "max_tokens": 3600, "stream": False}), bs_dir)
bs_det_at_one = BOUNDARY_SAMPLING.leg_evidence(
    boundary_leg(purpose="determinism", sent={"temperature": 1.0, "max_tokens": 3600}),
    bs_dir)
bs_undeclared = BOUNDARY_SAMPLING.leg_evidence({**boundary_leg(), "purpose": None}, bs_dir)
bs_missing_temp = BOUNDARY_SAMPLING.leg_evidence(
    boundary_leg(sent={"max_tokens": 3600, "stream": False}), bs_dir)
check("S10_boundary_temperature_required_per_declared_purpose",
      all(bs_speed.values())
      and bs_speed["leg_purpose_declared"] is True
      and bs_speed["request_temperature_matches_leg_purpose"] is True
      and all(bs_det.values())
      and [k for k, ok in bs_speed_at_zero.items() if not ok]
      == ["request_temperature_matches_leg_purpose"]
      and [k for k, ok in bs_det_at_one.items() if not ok]
      == ["request_temperature_matches_leg_purpose"]
      and bs_undeclared["leg_purpose_declared"] is False
      and bs_undeclared["request_temperature_matches_leg_purpose"] is False
      and bs_missing_temp["request_temperature_matches_leg_purpose"] is False)

# What voids on a speed leg.  A penalty that is on voids, and so does
# penalty_last_n beside a penalty that is on.  A TRUNCATION KEY ALTERED IN THE
# CONFIG NOW VOIDS TOO, which is the change the oracle required: recording them
# alone let top_k of 1 or top_p of 0.5 pass every gate while the report still said
# default sampling.  A truncation key pushed INTO THE REQUEST voids through the
# field-set gate instead, for every purpose.  An absent or empty echo still fails
# CLOSED, and now also fails the truncation gate, because "no proof of the three
# keys" is not a match.  A non-empty shared settings file voids.  A DETERMINISM leg
# is still NOT gated on the truncation keys: at temperature zero truncation cannot
# remove rank 1.
bs_pen = BOUNDARY_SAMPLING.leg_evidence(
    boundary_leg(echo=dict(NEUTRAL_DEFAULTS, repetition_penalty=1.2)), bs_dir)
bs_lastn = BOUNDARY_SAMPLING.leg_evidence(
    boundary_leg(echo=dict(NEUTRAL_DEFAULTS, repetition_penalty=1.2, penalty_last_n=64)),
    bs_dir)
bs_trunc_cfg = BOUNDARY_SAMPLING.leg_evidence(
    boundary_leg(echo=dict(NEUTRAL_DEFAULTS, top_p=0.5), cfg=dict(NEUTRAL_DEFAULTS, top_p=0.5)),
    bs_dir)
bs_trunc_cfg_k1 = BOUNDARY_SAMPLING.leg_evidence(
    boundary_leg(echo=dict(NEUTRAL_DEFAULTS, top_k=1), cfg=dict(NEUTRAL_DEFAULTS, top_k=1)),
    bs_dir)
bs_trunc_req = BOUNDARY_SAMPLING.leg_evidence(
    boundary_leg(sent={"temperature": 1.0, "top_p": 0.9, "top_k": 40, "max_tokens": 8192}),
    bs_dir)
bs_det_trunc = BOUNDARY_SAMPLING.leg_evidence(
    boundary_leg(purpose="determinism", sent={"temperature": 0.0, "max_tokens": 3600},
                 echo=dict(NEUTRAL_DEFAULTS, top_k=1, top_p=0.5, min_p=0.05)), bs_dir)
bs_noecho = BOUNDARY_SAMPLING.leg_evidence(boundary_leg(echo={}), bs_dir)
bs_shared = BOUNDARY_SAMPLING.leg_evidence(boundary_leg(shared_nonempty=True), bs_dir)
bs_alias = BOUNDARY_SAMPLING.leg_evidence(
    boundary_leg(echo={"repetition_penalty": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}),
    bs_dir)
check("S11_boundary_speed_penalty_and_truncation_void_echo_fails_closed",
      bs_pen.get("penalties_neutral") is False
      and [k for k, ok in bs_pen.items() if not ok] == ["penalties_neutral"]
      and bs_lastn.get("penalty_last_n_absent_while_penalties_on") is False
      # A TRUNCATION KEY ALTERED IN THE CONFIG IS CAUGHT BY TWO INDEPENDENT GATES,
      # and both are asserted.  this fixture rewrites the config's own defaults block
      # (top_p 0.5 / top_k 1), so the normalised echo gate voids it AND the
      # whole-block comparison against the thinking set voids it.  Naming only one
      # would let the other be deleted without this test noticing.
      and [k for k, ok in bs_trunc_cfg.items() if not ok]
      == ["truncation_keys_match_recorded_defaults",
          "config_sampling_block_matches_thinking_set"]
      and [k for k, ok in bs_trunc_cfg_k1.items() if not ok]
      == ["truncation_keys_match_recorded_defaults",
          "config_sampling_block_matches_thinking_set"]
      # THIS FIXTURE PUSHES TRUNCATION INTO THE REQUEST AND ALSO DRIFTS THE CAP
      # (max_tokens 8192), so TWO gates void it: the field-set gate catches the
      # truncation keys and the cap gate catches the 8192.  Both are named, so
      # neither can be deleted without this check noticing.
      and [k for k, ok in bs_trunc_req.items() if not ok]
      == ["sent_fields_within_permitted_set", "request_cap_3600_and_stream_false"]
      and bs_trunc_req.get("truncation_keys_match_recorded_defaults") is True
      and "truncation_keys_match_recorded_defaults" not in bs_det_trunc
      and all(bs_det_trunc.values())
      and bs_noecho.get("server_sampling_defaults_echo_parsed") is False
      and [k for k, ok in bs_noecho.items() if not ok]
      == ["server_sampling_defaults_echo_parsed",
          "truncation_keys_match_recorded_defaults"]
      and bs_shared.get("shared_settings_absent_or_empty") is False
      and [k for k, ok in bs_shared.items() if not ok] == ["shared_settings_absent_or_empty"]
      and all(bs_alias.values())
      and BOUNDARY_SAMPLING.TRUNCATION_KEYS_GATED_FOR_SPEED == ("top_p", "top_k", "min_p")
      and BOUNDARY_SAMPLING.RECORDED_EXPECTED_CONFIG_SAMPLING_DEFAULTS["temperature"] == 1.0)

# The boundary judge scopes token identity the same way, the invalidity is still
# generic over every gate key, and the whole-body hash is still recorded under its
# unpinned name beside the untouched payload-sha guard.
def boundary_judge_leg(name: str, purpose: str, ids: list) -> dict:
    (bs_dir / f"records/leg_{name}.token-ids.txt").write_text(",".join(map(str, ids)))
    return {"leg": name, "purpose": purpose, "prompt_lines": [("p", "0", "1")],
            "done_line_count": 1, "retry_markers": [], "same_process": True,
            "proc_before": {"pid": 41, "stat_start_ticks": 7, "sha256": "s"},
            "proc_after": {"pid": 41, "stat_start_ticks": 7, "sha256": "s"},
            "token_count": len(ids), "completion_tokens": len(ids), "cached_tokens": 0,
            "payload_sha256": BOUNDARY_SAMPLING.FROZEN_PAYLOAD_SHA,
            "token_ids_sha256": "t" * 64, "completed_serve_lines": [SERVE_LINE_OK],
            "mem_peaks": {}, "sampling": {"request_as_sent": {"temperature": 1.0},
                                          "server_defaults_echo_normalised":
                                              dict(NEUTRAL_DEFAULTS),
                                          "shared_settings_nonempty": False}}

def boundary_pair(purpose: str, ids_a: list, ids_b: list) -> dict:
    recs = [boundary_judge_leg("warmup", purpose, ids_a),
            boundary_judge_leg("warm_repeat_1", purpose, ids_a),
            boundary_judge_leg("warm_repeat_2", purpose, ids_b),
            boundary_judge_leg("warm_repeat_3", purpose, ids_b),
            boundary_judge_leg("warm_repeat_4", purpose, ids_b)]
    return BOUNDARY_SAMPLING.judge(recs, bs_dir)

bs_speed_pair = boundary_pair("speed", [1, 2, 3], [4, 5])
bs_det_pair = boundary_pair("determinism", [1, 2, 3], [4, 5])
bs_ref = bs_speed_pair["vs_frozen_699"]["warmup"]
check("S12_boundary_token_count_scoped_any_false_gate_invalid_and_sources_recorded",
      bs_speed_pair["warm_gate_repeat1_vs_repeat2"]["token_identity_required"] is False
      and bs_speed_pair["warm_gate_repeat1_vs_repeat2"]["byte_identical"] is False
      and bs_speed_pair["warm_gate_repeat1_vs_repeat2"]["pass"] is True
      and bs_det_pair["warm_gate_repeat1_vs_repeat2"]["pass"] is False
      and bs_ref["count_match"] is False
      and "emitted only" in bs_ref["count_match_scope"]
      and "vs_frozen_699" not in json.dumps(
          bs_speed_pair["warm_gate_repeat1_vs_repeat2"])
      and 'for leg, gates in verdict["evidence"].items()' in boundary_src
      and 'for k, ok in gates.items() if not ok' in boundary_src
      and "la == lb" in boundary_src
      and 'r["payload_sha256"] == FROZEN_PAYLOAD_SHA' in boundary_src
      and '"request_body_sha256_unpinned_record": body_sha' in boundary_src
      and '"request_body_sha256_comparison": "none"' in boundary_src
      and '"request_body_sha256": body_sha' not in boundary_src
      and '"server_defaults_echo_normalised": normalised_defaults' in boundary_src
      and '"shared_settings_nonempty": shared_nonempty' in boundary_src
      and '"effective": dict(effective_sampling)' in boundary_src
      and 'status": "not_yet_verified' in boundary_src)

# B-cases: permanent synthetic coverage of the boundary capture gates
# (checkpoint 1+2 behavior), selectable with `python3 test_window_runner_transient_retry.py B`.
if SCOPE in ("B", ""):
    r = "boundary"

    cfg_dir = scratch("b1_cfg")
    (cfg_dir / "records").mkdir(parents=True, exist_ok=True)
    mod = load(RUNNERS[r], "b1_env")
    mod.OUT = cfg_dir
    mod.BOUNDARY_CAPTURE = True
    mod.BOUNDARY_VARIANT = "ple_per_token_mt_min_cpu0"
    ctrl = mod.variant_config("ple_per_token_mt_min_cpu0", "on", cfg_dir)["env"]
    mod.BOUNDARY_VARIANT = "helper_mt_min_cpu0"
    base = mod.variant_config("helper_mt_min_cpu0", "on", cfg_dir / "records")["env"]
    expected = dict(base)
    expected.update(mod.boundary_env(cfg_dir))
    expected["STRATA_PLE_BATCH"] = "0"
    check("B1_env_control_copy_plus_one_key",
          ctrl == expected and ctrl.get("STRATA_PLE_BATCH") == "0"
          and ctrl.get("STRATA_PREFILL_CLAIM_TRACE") == "1")

    off_dir = scratch("b2_cfg")
    (off_dir / "records").mkdir(parents=True, exist_ok=True)
    mod.BOUNDARY_VARIANT = "prefill_helper_off_mt_min_cpu0"
    offc = mod.variant_config("prefill_helper_off_mt_min_cpu0", "on", off_dir)["env"]
    expected_off = dict(base)
    expected_off.update(mod.boundary_env(off_dir))
    expected_off["STRATA_PREFILL_HELPER"] = "0"
    check("B2_env_helper_off_copy_plus_one_key",
          offc == expected_off and offc.get("STRATA_PREFILL_HELPER") == "0")

    def cli(argv, *, module=None):
        cli_mod = module if module is not None else load(RUNNERS[r], "boundary_cli")

        def forbidden(*args, **kwargs):
            raise AssertionError("CLI fixture reached a live operation")

        def prepare_fixture(args):
            assert argv[-1] == "prepare", "CLI admitted a run that should be refused"
            cfg_dir = cli_mod.OUT / "configs"
            cfg_dir.mkdir()
            for variant in args.variants.split(","):
                adir = cli_mod.attempt_dir(variant, 0)
                (adir / "logs").mkdir(parents=True)
                (adir / "records").mkdir()
                cfg = cli_mod.variant_config(variant, args.drafting, adir)
                (cfg_dir / f"{variant}.json").write_text(json.dumps(cfg))

        if module is None:
            cli_mod.prepare = prepare_fixture
            for name in ("run_ladder", "boot", "restore", "run_legs", "run_variant",
                         "http_post_chat", "http_get", "wait_health", "stop_stack"):
                setattr(cli_mod, name, forbidden)
        output = io.StringIO()
        saved_argv = sys.argv
        try:
            sys.argv = [str(RUNNERS[r]), *argv]
            with contextlib.redirect_stdout(output):
                try:
                    cli_mod.main()
                    status = 0
                except SystemExit as exc:
                    status = exc.code
        finally:
            sys.argv = saved_argv
        return types.SimpleNamespace(returncode=status, stdout=output.getvalue(), mod=cli_mod)

    def fresh_cli_dir(tag):
        d = scratch(tag)
        (d / "run_console.log").touch()
        return d

    d1 = fresh_cli_dir("b3_cli1")
    r1 = cli(["--out", str(d1), "--variants", "ple_per_token_mt_min_cpu0",
              "--drafting", "on", "prepare"])
    d2 = fresh_cli_dir("b3_cli2")
    r2 = cli(["--out", str(d2), "--variants", "prefill_helper_off_mt_min_cpu0",
              "--drafting", "off", "run"])
    check("B3_cli_timed_refuses_boundary_controls",
          r1.returncode == 2 and "REFUSING boundary study controls" in r1.stdout
          and r2.returncode == 2 and "REFUSING boundary study controls" in r2.stdout)

    d3 = fresh_cli_dir("b4_cli1")
    r3 = cli(["--untimed-boundary-capture", "--out", str(d3),
              "--variants", "ple_per_token_mt_min_cpu0", "--drafting", "on", "prepare"])
    cfg3 = json.loads((d3 / "configs" / "ple_per_token_mt_min_cpu0.json").read_text()) \
        if r3.returncode == 0 else {}
    d4 = fresh_cli_dir("b4_cli2")
    r4 = cli(["--untimed-boundary-capture", "--out", str(d4),
              "--variants", "prefill_helper_off_mt_min_cpu0", "--drafting", "on", "prepare"])
    cfg4 = json.loads((d4 / "configs" / "prefill_helper_off_mt_min_cpu0.json").read_text()) \
        if r4.returncode == 0 else {}
    check("B4_cli_boundary_accepts_controls_draft_on",
          r3.returncode == 0 and cfg3.get("env", {}).get("STRATA_PLE_BATCH") == "0"
          and r4.returncode == 0 and cfg4.get("env", {}).get("STRATA_PREFILL_HELPER") == "0")

    d5 = fresh_cli_dir("b5_cli")
    r5 = cli(["--untimed-boundary-capture", "--out", str(d5),
              "--variants", "ple_per_token_mt_min_cpu0", "--drafting", "off", "prepare"])
    d6 = fresh_cli_dir("b5_cli2")
    r6 = cli(["--out", str(d6), "--variants", "helper_no_spec_mt_min",
              "--drafting", "off", "prepare"])
    check("B5_cli_old_shapes_preserved",
          r5.returncode == 2 and "one eligible variant only" in r5.stdout
          and r6.returncode == 0 and (d6 / "configs" / "helper_no_spec_mt_min.json").exists())

    mod = load(RUNNERS[r], "b6_gates")
    mod.OUT = scratch("b6_gates")
    mod.BOUNDARY_CAPTURE = True
    mod.BOUNDARY_VARIANT = "helper_mt_min_cpu0"
    mod.DRAFTING = "on"
    mod.read_proc_environ = lambda pid: {"STRATA_PREFILL_HELPER": "1",
                                         "STRATA_PREFILL_CLAIM_TRACE": "1"}
    gdir = scratch("b6_legdir")
    (gdir / "records").mkdir(parents=True, exist_ok=True)
    rec = {"leg": "warmup", "same_process": True,
           "proc_before": {"pid": BOUNDARY_PID, "stat_start_ticks": BOUNDARY_TICKS},
           "proc_after": {"pid": BOUNDARY_PID, "stat_start_ticks": BOUNDARY_TICKS}}
    ident = {"engine": {"pid": BOUNDARY_PID, "stat_start_ticks": BOUNDARY_TICKS},
             "pin_scan": dict(PIN_FULL)}
    (gdir / "records" / "leg_warmup.engine-log.txt").write_text("clean\n")
    g_ok, _ = mod.boundary_leg_gates(gdir, "helper_mt_min_cpu0", [dict(rec)], ident, {})
    check("B6_gate_binding_env_readbacks_pin",
          g_ok["warmup"]["leg_bound_to_boot"]
          and g_ok["warmup"]["proc_env_strata_prefill_helper"]
          and g_ok["warmup"]["proc_env_strata_prefill_claim_trace"]
          and g_ok["warmup"]["warm_on_share_zero"]
          and g_ok["warmup"]["warm_on_mtmin_one"]
          and g_ok["warmup"]["prompt_gemm_pin_took"])

    rec_bad = dict(rec)
    rec_bad["proc_before"] = {"pid": BOUNDARY_PID, "stat_start_ticks": BOUNDARY_TICKS + 1}
    rec_bad["proc_after"] = rec_bad["proc_before"]
    g_tick, _ = mod.boundary_leg_gates(gdir, "helper_mt_min_cpu0", [rec_bad], ident, {})
    ident_loop_only = {"engine": {"pid": BOUNDARY_PID, "stat_start_ticks": BOUNDARY_TICKS},
                       "pin_scan": {"on_readback": ["--warm-repeat-determinism ON:"],
                                    "on_readback_share_zero": True,
                                    "on_readback_mtmin_one": True,
                                    "prefill_pin_took": [],
                                    "loop_pin_took": ["strata loop_adapter ... (the pin took)"],
                                    "claim_batch_1": ["claim batch read-back 1"],
                                    "pin_failed": [], "refusal_lines": []}}
    g_pin, _ = mod.boundary_leg_gates(gdir, "helper_mt_min_cpu0", [dict(rec)], ident_loop_only, {})
    check("B7_gate_negatives_tick_and_loop_pin",
          not g_tick["warmup"]["leg_bound_to_boot"]
          and not g_pin["warmup"]["prompt_gemm_pin_took"])

    mod.BOUNDARY_VARIANT = "prefill_helper_off_mt_min_cpu0"
    mod.read_proc_environ = lambda pid: {"STRATA_PREFILL_HELPER": "0",
                                         "STRATA_PREFILL_CLAIM_TRACE": "1"}
    (gdir / "records" / "leg_warmup.engine-log.txt").write_text(
        "strata claim-trace: layer=0\n")
    g_tr, _ = mod.boundary_leg_gates(gdir, "prefill_helper_off_mt_min_cpu0",
                                     [dict(rec)], ident, {})
    (gdir / "records" / "leg_warmup.engine-log.txt").unlink()
    g_unread, _ = mod.boundary_leg_gates(gdir, "prefill_helper_off_mt_min_cpu0",
                                         [dict(rec)], ident, {})
    check("B8_helper_off_fail_closed",
          not g_tr["warmup"]["claim_trace_absent_helper_off"]
          and not g_unread["warmup"]["leg_log_readable"]
          and not g_unread["warmup"]["claim_trace_absent_helper_off"])

    sc_miss = dict(scenario_v1(), capture=True, clean_capture=True,
                   leg_log_map=dict.fromkeys(HARNESS_LEGS, None))
    summary_miss, c_miss = run_case(r, "b9", sc_miss)
    v_miss = vout(summary_miss)
    att_miss = att_summary(v_miss)
    check("B9_draft_on_missing_leg_logs_fresh_attempt",
          v_miss["status"] == "lost"
          and att_miss[0]["fail_class"] == "invalid_evidence"
          and att_miss[1]["retry_of"] == {"attempt": 0, "fail_class": "invalid_evidence"}
          and att_miss[1]["real_attempt"] is True
          and c_miss["boot"] == 2 and c_miss["legs"] == 2)

    serve_line = "strata serve: prompt 154734 tokens = 699 reused + 0 read, drafts accepted 0 of 0\n"
    sc_off = dict(scenario_v1(), capture=True, clean_capture=True,
                  drafting="off", variant="helper_no_spec_mt_min",
                  leg_log_map=dict.fromkeys(HARNESS_LEGS, serve_line),
                  legs=[[make_leg(n) for n in HARNESS_LEGS]])
    summary_off, c_off = run_case(r, "b10", sc_off)
    v_off = vout(summary_off)
    att_off = v_off["attempts"][-1]
    check("B10_draft_off_capture_common_gate_clean_pass",
          v_off["status"] == "pass" and att_off.get("status") == "pass"
          and att_off["boundary_leg_gates"]["warmup"]["leg_bound_to_boot"] is True
          and att_off["boundary_leg_gates"]["warmup"]["leg_log_readable"] is True
          and "pin_evidence_gates" not in att_off and "capture_evidence_gates" not in att_off)

    sc_timed = dict(scenario_v1(), gate=False)
    summary_timed, c_timed = run_case(r, "b11", sc_timed)
    v_timed = vout(summary_timed)
    att_timed = v_timed["attempts"][-1]
    check("B11_timed_routing_unaffected_mismatch",
          v_timed["status"] == "completed_mismatch"
          and att_timed.get("status") == "mismatch"
          and "boundary_leg_gates" not in att_timed
          and "pin_scan_after" not in att_timed)

    mod = load(RUNNERS[r], "b12_seq")
    check("B12_step2_next_arm_transitions",
          mod.step2_next_arm("mismatch", "helper_mt_min_cpu0") == "prefill_helper_off_mt_min_cpu0"
          and mod.step2_next_arm("mismatch", "prefill_helper_off_mt_min_cpu0") == "ple_per_token_mt_min_cpu0"
          and mod.step2_next_arm("mismatch", "ple_per_token_mt_min_cpu0") is None
          and mod.step2_next_arm("identical", "helper_mt_min_cpu0") is None
          and mod.step2_next_arm("invalid", "prefill_helper_off_mt_min_cpu0") is None
          and mod.step2_next_arm("ambiguous", "helper_mt_min_cpu0") is None
          and mod.step2_next_arm("cut", "ple_per_token_mt_min_cpu0") is None
          and mod.step2_next_arm("unknown", "helper_mt_min_cpu0") is None
          and mod.step2_next_arm("mismatch", None) is None
          and not hasattr(mod, "step2_arm_class"))

    def trace_line(layer):
        return (f"strata claim-trace: layer={layer} tok=154734 pairs=614480 rows=100 sel=40 "
                "cand=[0/c9/r1/h1/s1/x1,3/c4/r0/h0/s1/x0]")

    cov_dir = scratch("b13_cov")
    cov_rec = {"leg": "warmup", "same_process": True,
               "proc_before": {"pid": BOUNDARY_PID, "stat_start_ticks": BOUNDARY_TICKS},
               "proc_after": {"pid": BOUNDARY_PID, "stat_start_ticks": BOUNDARY_TICKS}}
    cov_ident = {"engine": {"pid": BOUNDARY_PID, "stat_start_ticks": BOUNDARY_TICKS},
                 "pin_scan": dict(PIN_FULL), "started_lines": ["strata --serve --gpu 0"]}
    mod.STEP2_TRACE_COVERAGE = True
    expected_ids = mod.step2_expected_trace_layers()

    def cov_gates(lines_by_leg, identity=cov_ident, variant="helper_mt_min_cpu0"):
        rec_dir = cov_dir / "records"
        rec_dir.mkdir(parents=True, exist_ok=True)
        for leg, lines in lines_by_leg.items():
            p = rec_dir / f"leg_{leg}.engine-log.txt"
            if lines is None:
                p.unlink(missing_ok=True)
            else:
                p.write_text("".join(lines))
        return mod.boundary_leg_gates(cov_dir, variant,
                                      [dict(cov_rec, leg=leg) for leg in lines_by_leg],
                                      identity, {})

    full_set = {"warmup": [trace_line(x) + "\n" for x in expected_ids]}
    g_full, c_full = cov_gates(full_set)
    check("B13_coverage_complete_set_passes",
          g_full["warmup"]["step2_claim_range_known"] is True
          and g_full["warmup"]["step2_trace_layers_complete"] is True
          and c_full["warmup_claim_trace_missing_layers"] == []
          and c_full["warmup_claim_trace_expected_layers"] == list(expected_ids))

    miss_set = {"warmup": [trace_line(x) + "\n" for x in expected_ids[:-1]]}
    g_miss, c_miss = cov_gates(miss_set)
    check("B13_coverage_missing_layer_fails_closed",
          g_miss["warmup"]["step2_trace_layers_complete"] is False
          and c_miss["warmup_claim_trace_missing_layers"] == [expected_ids[-1]])

    bad_set = {"warmup": [trace_line(x) + "\n" for x in expected_ids] + ["strata claim-trace: layer=garbage\n"]}
    g_bad, c_bad = cov_gates(bad_set)
    check("B13_coverage_malformed_line_fails_closed",
          g_bad["warmup"]["step2_trace_layers_complete"] is False
          and len(c_bad["warmup_claim_trace_malformed_lines"]) == 1
          and c_bad["warmup_claim_trace_malformed_lines"][0].startswith("strata claim-trace: layer=garbage"))

    unk_set = {"warmup": [trace_line(x) + "\n" for x in expected_ids] + [trace_line(9999) + "\n"]}
    g_unk, c_unk = cov_gates(unk_set)
    check("B13_coverage_unexpected_layer_fails_closed",
          g_unk["warmup"]["step2_trace_layers_complete"] is False
          and c_unk["warmup_claim_trace_unexpected_layers"] == [9999])

    bad_cand = {"warmup": [trace_line(0).replace("/r1/", "/r9/") + "\n"
                           + "".join(trace_line(x) + "\n" for x in expected_ids[1:])]}
    g_cand, c_cand = cov_gates(bad_cand)
    check("B13_coverage_malformed_cand_field_fails_closed",
          g_cand["warmup"]["step2_trace_layers_complete"] is False
          and c_cand["warmup_claim_trace_missing_layers"] == [0]
          and len(c_cand["warmup_claim_trace_malformed_lines"]) == 1)

    repeat_set = {"warmup": [trace_line(x) + "\n" for x in expected_ids]
                  + [trace_line(0) + "\n"]}
    g_rep, _ = cov_gates(repeat_set)
    check("B13_coverage_repeated_visits_legitimate",
          g_rep["warmup"]["step2_trace_layers_complete"] is True)

    mod.STEP2_TRACE_COVERAGE = False
    g_off, _ = cov_gates({"warmup": [trace_line(0) + "\n"]})
    check("B13_coverage_default_off_no_gate",
          "step2_trace_layers_complete" not in g_off["warmup"])
    g_off_helper, _ = mod.boundary_leg_gates(
        cov_dir, "prefill_helper_off_mt_min_cpu0",
        [dict(cov_rec, leg="warmup")], cov_ident, {})
    check("B13_coverage_helper_off_absence_gate_unchanged",
          g_off_helper["warmup"]["claim_trace_absent_helper_off"] is False)
    mod.STEP2_TRACE_COVERAGE = True
    g_ho_cov, _ = mod.boundary_leg_gates(
        cov_dir, "prefill_helper_off_mt_min_cpu0",
        [dict(cov_rec, leg="warmup")], cov_ident, {})
    check("B13_coverage_helper_off_never_gets_coverage_gate",
          "step2_trace_layers_complete" not in g_ho_cov["warmup"])

    # Boot excerpt copied byte for byte from the saved real boot log
    # (sequence_20261215_2/helper_mt_min_cpu0_retry/logs/engine.log lines
    # 11, 19, 24, 26, 29, 54, 55, null bytes stripped). Two CUDA0 lines carry
    # the first-stage range, so a reader that demands one primary line fails.
    across = "strata generate: layer split across 2 GPUs: CUDA0, then CUDA1 (split 30)"
    dense = "strata generate: layer split: CUDA0 loads the dense weights of layers 0-29 only"
    secondary = "strata generate: layer split: CUDA1 loads the dense weights of layers 30-47 only"
    holds_short = "strata generate: layer split: CUDA1 holds its weights; 13.98 GiB free (its session follows the split search)"
    holds_session = "strata generate: layer split: CUDA1 holds its weights, session [30, 48) and the head; 11.65 GiB free"
    runs_secondary = ("strata generate: layer split: CUDA1 runs layers 30-47, expert cache 5102 slots "
                      "(10.14 GiB), 5102 of its 9216 profiled pairs; slot 0 verified")
    runs_primary = "strata generate: layer split: CUDA0 runs layers 0-29"
    boot_excerpt = [across, dense, secondary, holds_short, holds_session,
                    runs_secondary, runs_primary]
    started = "strata --serve --gpu 0,1 --layer-split 30"
    engine_log = cov_dir / "logs/engine.log"
    engine_log.parent.mkdir()
    engine_log.write_text("".join(ln + "\n" for ln in boot_excerpt))
    split_pin = {**mod.pin_scan(engine_log), **PIN_FULL}
    split_ident = dict(cov_ident, pin_scan=split_pin, started_lines=[started])

    excerpt_range = mod.step2_claim_range(split_pin, [started])
    check("B13_split_real_boot_excerpt_resolves_first_stage_range",
          excerpt_range["known"] and (excerpt_range["lo"], excerpt_range["hi"]) == (0, 29)
          and dense in excerpt_range["source"] and across in excerpt_range["source"])

    # A supervisor respawn appends a second complete boot to the same engine log.
    # The split scan reads the last boot only, so a valid second boot still
    # resolves instead of refusing on a duplicate "layer split across" line.
    # The log carries the full "[strata] ... engine started: <args>" line; the
    # args alone are what step2_claim_range reads for the --layer-split value.
    started_line = f"[strata] 2026-12-14 19:10:38 engine started: /x/strata {started}"

    def scan_boots(tag, *boots):
        p = cov_dir / f"logs/{tag}.log"
        p.write_text("".join(ln + "\n" for ln in [x for b in boots for x in [started_line, *b]]))
        return mod.step2_claim_range(mod.pin_scan(p), [started] * len(boots))

    two_boots = scan_boots("two_complete_boots", boot_excerpt, boot_excerpt)
    check("B13_split_two_complete_boots_resolve_last_boot_range",
          two_boots["known"] and (two_boots["lo"], two_boots["hi"]) == (0, 29)
          and dense in two_boots["source"] and across in two_boots["source"])

    # The rule is "the last boot only", not "any boot will do": a last boot that
    # lost its range carrier must still refuse rather than borrow the earlier one.
    no_dense_last = scan_boots("last_boot_without_dense", boot_excerpt,
                               [ln for ln in boot_excerpt if ln != dense])
    check("B13_split_last_boot_without_dense_line_refuses",
          not no_dense_last["known"]
          and "dense-weights" in no_dense_last["reason"])

    # Disagreement inside the last boot still refuses; a second boot never
    # launders a broken first range carrier into an accepted one.
    disagreeing_last = scan_boots("last_boot_disagrees", boot_excerpt,
                                  [ln for ln in boot_excerpt if ln != runs_primary] + [
                                      "strata generate: layer split: CUDA0 runs layers 0-28"])
    check("B13_split_last_boot_disagreement_refuses",
          not disagreeing_last["known"]
          and ("disagrees" in disagreeing_last["reason"]
               or "duplicate" in disagreeing_last["reason"]))

    def split_trace(layer):
        return (f"strata claim-trace: layer={layer} tok=16384 pairs=163840 rows=253 sel=199 "
                "cand=[0/c897/r0/h0/s1/x0]\n")

    chunk = [split_trace(x) for x in [*range(30), *range(16, 30)]]
    leg_lines = chunk * 10
    g_split, c_split = cov_gates({"warmup": leg_lines, "warm_repeat_1": leg_lines,
                                 "warm_repeat_2": leg_lines + chunk}, split_ident)
    check("B13_split_real_pattern_passes_and_visit_counts_do_not_gate",
          all(g["step2_claim_range_known"] and g["step2_trace_layers_complete"] for g in g_split.values())
          and c_split["warmup_claim_trace_lines"] == 440
          and c_split["warmup_claim_trace_expected_layers"] == list(range(30))
          and c_split["warmup_claim_trace_split_range"]["source"] == [across, dense]
          and c_split["warmup_claim_trace_visit_counts"] == {x: 10 if x < 16 else 20 for x in range(30)}
          and c_split["warm_repeat_2_claim_trace_visit_counts"][16] == 22)
    g_split_miss, c_split_miss = cov_gates(
        {"warmup": [ln for ln in leg_lines if ln != split_trace(29)]}, split_ident)
    check("B13_split_missing_first_stage_layer_fails",
          not g_split_miss["warmup"]["step2_trace_layers_complete"]
          and c_split_miss["warmup_claim_trace_missing_layers"] == [29])
    g_split_extra, c_split_extra = cov_gates({"warmup": leg_lines + [split_trace(31)]}, split_ident)
    check("B13_split_second_stage_layer_fails",
          not g_split_extra["warmup"]["step2_trace_layers_complete"]
          and c_split_extra["warmup_claim_trace_unexpected_layers"] == [31])
    g_single, c_single = cov_gates({"warmup": [split_trace(x) for x in expected_ids]})
    check("B13_no_split_single_gpu_uses_whole_table",
          g_single["warmup"]["step2_claim_range_known"]
          and g_single["warmup"]["step2_trace_layers_complete"]
          and c_single["warmup_claim_trace_expected_layers"] == list(expected_ids))
    g_split_malformed, _ = cov_gates({"warmup": leg_lines + ["strata claim-trace: torn line\n"]}, split_ident)
    check("B13_split_malformed_trace_marker_fails", not g_split_malformed["warmup"]["step2_trace_layers_complete"])
    g_split_off, _ = cov_gates({"warmup": [], "warm_repeat_1": leg_lines}, split_ident,
                               "prefill_helper_off_mt_min_cpu0")
    check("B13_split_helper_off_still_requires_zero_traces",
          g_split_off["warmup"]["claim_trace_absent_helper_off"]
          and not g_split_off["warm_repeat_1"]["claim_trace_absent_helper_off"]
          and all("step2_claim_range_known" not in g for g in g_split_off.values()))
    g_split_off_marker, c_split_off_marker = cov_gates(
        {"warmup": ["strata claim-trace: torn line\n"],
         "warm_repeat_1": ["strata claim-trace: layer=garbage\n"]},
        split_ident, "prefill_helper_off_mt_min_cpu0")
    check("B13_split_helper_off_counts_any_trace_marker",
          not g_split_off_marker["warmup"]["claim_trace_absent_helper_off"]
          and not g_split_off_marker["warm_repeat_1"]["claim_trace_absent_helper_off"]
          and c_split_off_marker["warmup_claim_trace_marker_lines"] == 1
          and c_split_off_marker["warm_repeat_1_claim_trace_marker_lines"] == 1)
    g_split_unknown, _ = cov_gates({"warmup": leg_lines}, dict(split_ident, started_lines=[]))
    check("B13_split_unknown_range_fails_coverage_gate",
          not g_split_unknown["warmup"]["step2_claim_range_known"]
          and g_split_unknown["warmup"]["step2_trace_layers_complete"] is False)
    # An unknown range must not pass on an empty leg log either: with no
    # expected layers the missing list is empty, so only the range gate stops it.
    g_unknown_empty, _ = cov_gates({"warmup": []}, dict(split_ident, started_lines=[]))
    check("B13_split_unknown_range_fails_even_with_empty_leg_log",
          not g_unknown_empty["warmup"]["step2_claim_range_known"]
          and g_unknown_empty["warmup"]["step2_trace_layers_complete"] is False)
    mod.STEP2_TRACE_COVERAGE = False
    mod.SINGLE_ARM_TRACE_COVERAGE = True
    g_single_known, c_single_known = cov_gates({"warmup": leg_lines}, split_ident)
    g_single_unknown, _ = cov_gates({"warmup": leg_lines}, dict(split_ident, started_lines=[]))
    g_single_unknown_empty, _ = cov_gates({"warmup": []}, dict(split_ident, started_lines=[]))
    check("B13_split_single_arm_flag_unknown_range_fails_closed",
          g_single_known["warmup"]["step2_claim_range_known"]
          and (g_single_known["warmup"]["step2_claim_range_known"],
               c_single_known["warmup_claim_trace_expected_layers"]) == (True, list(range(30)))
          and g_single_known["warmup"]["step2_trace_layers_complete"] is True
          and not g_single_unknown["warmup"]["step2_claim_range_known"]
          and g_single_unknown["warmup"]["step2_trace_layers_complete"] is False
          and g_single_unknown_empty["warmup"]["step2_trace_layers_complete"] is False)
    mod.SINGLE_ARM_TRACE_COVERAGE = False
    mod.STEP2_TRACE_COVERAGE = True
    g_split_unreadable, _ = cov_gates({"warmup": None}, split_ident)
    check("B13_split_unreadable_leg_log_fails_coverage_gate",
          g_split_unreadable["warmup"]["leg_log_readable"] is False
          and g_split_unreadable["warmup"]["step2_claim_range_known"] is True
          and g_split_unreadable["warmup"]["step2_trace_layers_complete"] is False)
    check("B13_split_missing_unreadable_or_disagreeing_boot_lines_are_unknown",
          all(not mod.step2_claim_range(dict(split_pin, split_dense_lines=lines), [started])["known"]
              for lines in ([secondary], [dense.replace("0-29", "bad"), secondary],
                            [dense.replace("0-29", "0-28"), secondary]))
          and not mod.step2_claim_range(split_pin, ["strata --serve"])["known"])

    def excerpt_range(*, dense_lines=None, across_lines=None, started_line=started):
        return mod.step2_claim_range(
            dict(split_pin,
                 split_dense_lines=boot_excerpt[1:] if dense_lines is None else dense_lines,
                 split_across_lines=[across] if across_lines is None else across_lines),
            [started_line])

    ok_range = excerpt_range()
    check("B13_split_real_excerpt_range_carriers_must_agree",
          ok_range["known"]
          and ok_range["source"] == [across, dense]
          and not excerpt_range(dense_lines=[dense, dense] + boot_excerpt[2:])["known"]
          and not excerpt_range(dense_lines=boot_excerpt[1:] + [runs_primary])["known"]
          and not excerpt_range(dense_lines=[dense, secondary.replace("30-47", "30-46")]
                                + boot_excerpt[3:])["known"]
          and not excerpt_range(across_lines=[across, across])["known"]
          and not excerpt_range(across_lines=[])["known"]
          and not excerpt_range(started_line="strata --serve --gpu 0,1 --layer-split 31")["known"])

    boot_mod = load(RUNNERS[r], "b13_split_boot")
    boot_mod.STEP2_SEQUENCE = True
    boot_mod.wait_health = lambda timeout: (timeout == 900, "offline stub")
    boot_mod.engine_pid = lambda: BOUNDARY_PID
    boot_mod.server_pid = lambda: None
    boot_mod.proc_sha_and_ticks = lambda pid: {"sha256": boot_mod.ENGINE_SHA,
                                               "exe": str(boot_mod.ENGINE.resolve())}
    boot_mod.open = lambda path, *args: (
        io.BytesIO(b"STRATA_POOL_SCAN_RESIST=0\0STRATA_PREFILL_ATOMICS=not_allowed\0"
                   b"HSA_OVERRIDE_GFX_VERSION=9.0.6\0STRATA_LOG_TOKENS=stub\0"
                   b"LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib")
        if str(path) == f"/proc/{BOUNDARY_PID}/environ"
        else io.StringIO(str(boot_mod.ROCBLAS.parent)) if str(path) == f"/proc/{BOUNDARY_PID}/maps"
        else open(path, *args))
    boot_mod.sha256_file = lambda path: boot_mod.HELPER_SHA
    boot_mod.variant_gates = lambda *args: []
    boot_mod.http_get = lambda *args: (200, "offline stub")
    boot_mod.pin_scan = lambda path, **kw: {**mod.pin_scan(path), **PIN_FULL}
    boot_mod.log = lambda *args: None
    boot_mod.subprocess.DEVNULL = None
    boot_mod.subprocess.run = lambda *args, **kwargs: types.SimpleNamespace(
        stdout=f"[strata] engine started: {started.replace('split 30', 'split 31')}\n")
    boot_error = None
    try:
        boot_mod.boot(cov_dir, "helper_mt_min_cpu0")
    except boot_mod.BootFailed as e:
        boot_error = str(e)
    boot_identity = json.loads((cov_dir / "records/boot_identity.json").read_text())
    check("B13_split_boot_refuses_started_arg_disagreement",
          boot_error == "step-2 claim range unknown: split 30 disagrees with started --layer-split ['31']"
          and not boot_identity["step2_claim_range"]["known"])

    # Sequence flag: an unreadable carrier set must refuse at boot, never reach
    # the legs.  The failure comes from boot()'s range check (identity is
    # written first, the refusal is raised afterwards).
    boot_mod.subprocess.run = lambda *args, **kwargs: types.SimpleNamespace(
        stdout=f"[strata] engine started: {started}\n")
    boot_mod.pin_scan = lambda path, **kw: {**mod.pin_scan(path), **PIN_FULL,
                                      "split_dense_lines": [dense.replace("0-29", "bad")]}
    boot_error_unknown = None
    try:
        boot_mod.boot(cov_dir, "helper_mt_min_cpu0")
    except boot_mod.BootFailed as e:
        boot_error_unknown = str(e)
    boot_identity_unknown = json.loads((cov_dir / "records/boot_identity.json").read_text())
    check("B13_split_boot_refuses_unknown_range_under_sequence_flag",
          boot_error_unknown == "step-2 claim range unknown: 0 CUDA0 dense-weights lines, expected exactly 1"
          and not boot_identity_unknown["step2_claim_range"]["known"])
    mod.STEP2_TRACE_COVERAGE = False

    # B14: opt-in step-2 sequence driver, driven by an injected adjudicator
    # (no analyzer API assumed).  run_variant and restore are stubs; the
    # in-process CLI/lifecycle tripwires from load() still forbid real ops.
    def b14_module(stub_restore=True, stub_drain_io=True):
        m = load(RUNNERS[r], "b14_seq")
        m.OUT = scratch("b14_seq")
        m.BOUNDARY_CAPTURE = True
        m.DRAFTING = "on"
        m.STEP2_TRACE_COVERAGE = False
        m.BOUNDARY_VARIANT = "helper_mt_min_cpu0"
        restores = []
        m.drain_ok = lambda: True
        if stub_drain_io:
            m.restore_port_free = lambda evidence: True
            m.stop_stack = lambda **kw: 0
        if stub_restore:
            m.restore = lambda **kwargs: restores.append(kwargs)
        return m, restores

    def b14_run(m, outcomes, classify):
        m.run_variant = lambda variant, lr, d: outcomes[variant]
        return m.run_step2_sequence(type("A", (), {"lost_reruns": 1})(), classify)

    chain = {"helper_mt_min_cpu0": {"status": "diagnostic_complete", "dir": "d0"},
             "prefill_helper_off_mt_min_cpu0": {"status": "diagnostic_complete", "dir": "d1"},
             "ple_per_token_mt_min_cpu0": {"status": "diagnostic_complete", "dir": "d2"}}
    m14, res14 = b14_module()
    s14 = b14_run(m14, chain, lambda oc: "mismatch")
    check("B14_sequence_full_chain_restore_once",
          s14["status"] == "sequence_complete"
          and [a["variant"] for a in s14["arms"]] == ["helper_mt_min_cpu0",
                                                       "prefill_helper_off_mt_min_cpu0",
                                                       "ple_per_token_mt_min_cpu0"]
          and all(a["class"] == "mismatch" for a in s14["arms"])
          and len(res14) == 1)

    m14b, res14b = b14_module()
    s14b = b14_run(m14b, {"helper_mt_min_cpu0": {"status": "diagnostic_complete", "dir": "d0"}},
                   lambda oc: "identical")
    check("B14_sequence_identical_stops_after_baseline",
          s14b["status"] == "stopped_identical"
          and len(s14b["arms"]) == 1 and s14b["arms"][0]["class"] == "identical"
          and len(res14b) == 1)

    m14c, res14c = b14_module()
    def raise_stop(variant, lr, d):
        raise m14c.StopRequested()
    m14c.run_variant = raise_stop
    s14c = m14c.run_step2_sequence(type("A", (), {"lost_reruns": 1})(),
                                   lambda oc: "mismatch")
    check("B14_sequence_stop_requested_records_and_restores",
          s14c["status"] == "stopped"
          and s14c["arms"] == [{"variant": "helper_mt_min_cpu0", "status": "stopped"}]
          and len(res14c) == 1)

    m14d, res14d = b14_module()
    def raise_err(variant, lr, d):
        raise RuntimeError("boom")
    m14d.run_variant = raise_err
    err14 = None
    try:
        m14d.run_step2_sequence(type("A", (), {"lost_reruns": 1})(), lambda oc: "mismatch")
    except RuntimeError as e:
        err14 = str(e)
    check("B14_sequence_exception_propagates_and_restores",
          err14 == "boom" and len(res14d) == 1)

    m14e, res14e = b14_module()
    m14e.BOUNDARY_CAPTURE = False
    guard14 = None
    try:
        m14e.run_step2_sequence(type("A", (), {"lost_reruns": 1})(), lambda oc: "mismatch")
    except RuntimeError as e:
        guard14 = str(e)
    check("B14_sequence_requires_capture_draft_on",
          guard14 is not None and "requires untimed boundary capture" in guard14
          and len(res14e) == 0)

    for failure in ("unreadable", "wrong_sha"):
        m14pin, res14pin = b14_module()
        if failure == "unreadable":
            m14pin.STEP2_READER = m14pin.OUT / "missing_reader.py"
            message = "reader missing or unreadable:"
        else:
            m14pin.STEP2_READER_SHA256 = "0" * 64
            message = "reader sha256 mismatch:"
        pin_error = ""
        try:
            b14_run(m14pin, {}, lambda oc: "mismatch")
        except RuntimeError as e:
            pin_error = str(e)
        check(f"B14_sequence_reader_{failure}_refused_before_first_arm",
              pin_error.startswith(message) and not res14pin)

    prep_pin = load(RUNNERS[r], "b14_prepare_pin")
    prep_pin.KNOWN_VARIANTS = ()
    prep_pin.shutil = types.SimpleNamespace(copytree=lambda *a, **k: None)
    prep_pin.OUT = scratch("b14_prepare_pin")
    for path, message in ((prep_pin.ENGINE, "window engine sha mismatch"),
                          (prep_pin.ROCBLAS, "custom rocblas sha mismatch")):
        def mismatched_sha(p):
            return "0" * 64 if p == path else prep_pin.ENGINE_SHA
        prep_pin.sha256_file = mismatched_sha
        pin_error = ""
        try:
            prep_pin.prepare(Namespace(drafting="on"))
        except RuntimeError as e:
            pin_error = str(e)
        check(f"B14_prepare_{path.name}_pin_is_explicit_error", pin_error == message)

    def b14_status(out_dir):
        return json.loads((out_dir / "ladder_status.json").read_text())

    m14running, _ = b14_module()
    observed_running = []
    def observe_running(variant, lr, drafting):
        observed_running.append(b14_status(m14running.OUT))
        return chain[variant]

    m14running.run_variant = observe_running
    m14running.run_step2_sequence(Namespace(lost_reruns=1), lambda oc: "identical")
    check("B14_sequence_running_status_persisted_before_first_arm",
          observed_running == [{"step2": True, "arms": [], "status": "running"}])

    for already_drained in (True, False):
        m14drain, restores = b14_module()
        drain_calls = []
        m14drain.stop_stack = lambda **kw: drain_calls.append("stop") or 0
        m14drain.drain_ok = lambda: drain_calls.append("check") or (
            already_drained or drain_calls.count("stop") == 2)
        b14_run(m14drain, chain, lambda oc: "identical")
        check(f"B14_sequence_restore_drain_already_{already_drained}",
              drain_calls == (([] if already_drained else ["stop", "check"])
                              + ["stop"] + ["check"] * 6)
              and restores == [{"drain": True, "stop_exit_code": 0}])

    m14fail, _ = b14_module(stub_restore=False)
    m14fail.drain_ok = lambda: False
    drain_error = ""
    try:
        b14_run(m14fail, chain, lambda oc: "identical")
    except RuntimeError as e:
        drain_error = str(e)
    restore_path = m14fail.OUT / "records/restore.json"
    check("B14_failed_drain_records_refusal_without_launch",
          drain_error == "restore refused: window stack did not drain"
          and json.loads(restore_path.read_text()) == {
              "stop_exit_code": 0, "drain": False, "status": "refused_undrained",
              "failures": [{"attempt": i, "stop_exit_code": 0, "failed_check": "stack", "sample": 0}
                           for i in range(2)]})

    m14restore, _ = b14_module(stub_restore=False)
    m14restore.ROOT = m14restore.OUT
    m14restore.wait_health = lambda timeout: (False, "offline stub")
    m14restore.engine_pid = lambda *args: None
    restore_calls = []
    m14restore.subprocess.DEVNULL = None
    m14restore.subprocess.run = lambda *args, **kwargs: restore_calls.append(1)
    restore_path = m14restore.OUT / "records/restore.json"
    m14restore.restore()
    manual_restore = json.loads(restore_path.read_text())
    m14restore.restore(drain=True)
    checked_restore = json.loads(restore_path.read_text())
    check("B14_restore_records_drain_only_when_supplied",
          "drain" not in manual_restore and checked_restore["drain"] is True and len(restore_calls) == 2)

    def restore_gate_case(sequence, stop_rc, port_returns, fault=None, port_rc=0, port_stderr="",
                          timed=False, stop_error=None, arm_class="identical"):
        m, _ = b14_module(stub_restore=False, stub_drain_io=False)
        m.ROOT = m.OUT
        m.wait_health = lambda timeout: (True, "offline stub")
        m.engine_pid = lambda *args: None
        m.prepare = lambda args: None
        m.time.strftime = lambda fmt: "00:00:00"

        def fake_variant(variant, *args):
            if fault == "run":
                raise RuntimeError("arm failed")
            return dict(chain[variant], variant=variant, step2_class=arm_class)

        m.run_variant = fake_variant
        events = []
        messages = []
        m.log = messages.append
        port_samples = 0
        restore_kwargs = []
        before_recovery = []
        real_restore = m.restore
        restore_path = m.OUT / "records/restore.json"

        def observe_restore(**kwargs):
            restore_kwargs.append(kwargs)
            if not timed:
                before_recovery.append(b14_status(m.OUT))
            return real_restore(**kwargs)

        m.restore = observe_restore

        class StopTimeout(m.subprocess.TimeoutExpired):
            stdout = b"partial output"
            stderr = b"partial error"

        stop_exception = {"oserror": OSError("stop not runnable"),
                          "timeout": StopTimeout("stop timed out")}.get(stop_error)

        def fake_run(cmd, **kwargs):
            nonlocal port_samples
            if cmd == ["bash", "-c", str(m.STOP_ALL)]:
                before_recovery.append(b14_status(m.OUT))
                events.append("stop")
                if fault in ("cleanup", "launch"):
                    restore_path.parent.mkdir(parents=True, exist_ok=True)
                    restore_path.write_text(json.dumps({"drain": True, "stop_exit_code": 0}))
                port_samples = 0
                if stop_exception is not None:
                    raise stop_exception
                return types.SimpleNamespace(returncode=stop_rc, stdout="x" * 2000 + "stop tail",
                                             stderr="stop diagnostic")
            if cmd == ["ss", "-H", "-ltn", "sport = :8009"]:
                events.append("port")
                port_samples += 1
                if port_samples == 2:
                    return types.SimpleNamespace(returncode=port_rc, stderr=port_stderr,
                                                 stdout="LISTEN" if port_returns else "")
                return types.SimpleNamespace(
                    returncode=0, stderr="", stdout="")
            if cmd[:2] == ["bash", "-c"] and f"{m.LAUNCHER} --recover" in cmd[2]:
                events.append("launch")
                if fault == "launch":
                    raise OSError("launcher failed")
                return types.SimpleNamespace(returncode=0)
            raise AssertionError(f"unexpected restore command: {cmd}")

        m.subprocess.DEVNULL = None
        m.subprocess.run = fake_run
        m.time.sleep = lambda seconds: events.append(seconds)

        def fake_drain():
            events.append("stack")
            if fault == "cleanup":
                raise RuntimeError("cleanup failed")
            return True

        m.drain_ok = fake_drain
        saved_argv = sys.argv
        m.BOUNDARY_CAPTURE = not timed
        sys.argv = [str(RUNNERS[r]), "--out", str(m.OUT),
                    "--variants", "helper_mt_min_cpu0", "run"]
        if not timed:
            sys.argv.insert(1, "--untimed-boundary-capture")
        if sequence:
            sys.argv.insert(1, "--step2-sequence")
        error = None
        try:
            m.main()
        except (RuntimeError, OSError) as e:
            error = e
        finally:
            sys.argv = saved_argv
        baseline = "helper_mt_min_cpu0"
        if sequence:
            arms = [dict(chain[v], variant=v, **{"class": arm_class})
                    for v in (chain if arm_class == "mismatch" else (baseline,))]
            measurement = "sequence_complete" if arm_class == "mismatch" else f"stopped_{arm_class}"
            verdict_data = {"step2": True, "arms": [] if fault == "run" else arms}
        else:
            measurement = "measurement_complete"
            verdict_data = {"drafting": "on", "lost_reruns": 1, "variants_order": [baseline],
                            "variants": [] if fault == "run" else [dict(chain[baseline], variant=baseline,
                                                                         step2_class=arm_class)],
                            "diagnostic": {"kind": "untimed_boundary_capture", "variant": baseline,
                                           "eligible_for_gate": False, "eligible_for_speed": False,
                                           "usable_as_gate": False, "usable_for_speed": False}}
        if fault == "run":
            measurement = "run_error"
        measured = dict(verdict_data, status=measurement, measurement_status=measurement)
        prior_ok = bool(before_recovery) and all(snapshot == measured for snapshot in before_recovery)
        verdict_path = m.OUT / "ladder_verdict.json"
        # An arm failure still ends in a successful restore, so its marker is
        # present; a restore failure is where it must be absent.
        if sequence and fault == "run":
            return (not verdict_path.exists() and str(error) == "arm failed"
                    and prior_ok and b14_status(m.OUT) == dict(measured, restore_ok=True))
        verdict = json.loads(verdict_path.read_text())
        if fault:
            if fault == "run":
                return (str(error) == "arm failed" and prior_ok
                        and b14_status(m.OUT) == dict(measured, restore_ok=True)
                        and verdict == dict(verdict_data, status="run_error", restore_ok=True))
            error_type, message = {"launch": (OSError, "launcher failed"),
                                   "cleanup": (RuntimeError, "cleanup failed")}[fault]
            expected_status = dict(measured, status="restore_error",
                                   restore={"status": "restore_error", "error": f"{error_type.__name__}: {message}"})
            return (type(error) is error_type and str(error) == message and prior_ok
                    and verdict == expected_status and b14_status(m.OUT) == expected_status
                    and json.loads(restore_path.read_text()) == expected_status["restore"])
        doc = json.loads(restore_path.read_text())
        if timed:
            return (error is None and events == ["launch"] + [30] * 4 and restore_kwargs == [{}]
                    and "drain" not in doc and "stop_exit_code" not in doc)
        if stop_rc or stop_exception:
            expected = ["stop", 30, "stop"]
        elif port_returns or port_rc:
            failed = ["stop", "stack", "port", 1, "stack", "port"]
            expected = failed + [30] + failed
        else:
            expected = ["stop"] + ["stack", "port", 1] * 5 + ["stack", "port", "launch"] + [30] * 4
        refused = bool(stop_rc or stop_exception or port_returns or port_rc)
        expected_failures = []
        if refused:
            for attempt in range(2):
                failure = {"attempt": attempt, "stop_exit_code": stop_rc,
                           "failed_check": "stop_all" if stop_rc or stop_exception else "port",
                           "stop_all": {"stdout_tail": "x" * 1991 + "stop tail",
                                        "stderr_tail": "stop diagnostic"}}
                if stop_exception:
                    failure["stop_all"] = {"error": f"{type(stop_exception).__name__}: {stop_exception}"}
                    if stop_error == "timeout":
                        failure["stop_all"].update(stdout_tail="partial output", stderr_tail="partial error")
                elif not stop_rc:
                    failure.update(sample=1, ss={"exit_code": port_rc, "stderr_tail": port_stderr,
                                                 "stdout_tail": "LISTEN" if port_returns else ""})
                expected_failures.append(failure)
        if refused:
            expected_status = dict(measured, status="restore_refused",
                                   restore={"status": "restore_refused", "stop_exit_code": stop_rc,
                                            "drain": False, "failed_check": expected_failures[-1]["failed_check"]})
            expected_verdict = expected_status
            expected_doc = {"stop_exit_code": stop_rc, "drain": False, "status": "refused_undrained",
                            "failures": expected_failures}
            error_ok = isinstance(error, m.RestoreRefused)
        else:
            # A successful restore leaves its positive marker in the status and
            # in the verdict, beside the measurement status.
            expected_status = dict(measured, restore_ok=True)
            expected_verdict = (expected_status if sequence
                                else dict(verdict_data, restore_ok=True))
            expected_doc = {"stop_exit_code": 0, "drain": True, "engine": None, "engine_sha_ok": False,
                            "health_probes": [{"i": i, "ok": True, "why": "offline stub", "at": "00:00:00"}
                                              for i in range(5)],
                            "helper_sockets": {k: {"exists": False, "accepts": False} for k in
                                               ("prod-iq3xxs-ud-mixed.sock", "prod-iq3xxs-ud-mixed2.sock")}}
            error_ok = error is None
        return (events == expected and doc == expected_doc and error_ok
                and (not port_stderr or refused or f"restore: ss warning: {port_stderr}" in messages)
                and prior_ok and verdict == expected_verdict and b14_status(m.OUT) == expected_status)

    check("B14_both_untimed_restore_sites_require_successful_stop_and_quiet_port",
          all(restore_gate_case(sequence, stop_rc, port_returns)
              for sequence in (True, False)
              for stop_rc, port_returns in ((0, False), (23, False), (0, True))))
    check("B14_untimed_terminal_files_preserve_cleanup_launch_and_arm_errors",
          all(restore_gate_case(sequence, 0, False, fault=fault)
              for sequence in (True, False) for fault in ("launch", "cleanup", "run")))
    check("B14_sequence_completion_is_on_disk_before_and_after_healthy_restore",
          restore_gate_case(True, 0, False, arm_class="mismatch"))
    check("B14_sequence_refusal_keeps_measurement_status_in_both_files",
          restore_gate_case(True, 23, False, arm_class="ambiguous"))
    check("B14_port_check_stderr_is_recorded_but_only_rc_and_stdout_decide",
          restore_gate_case(False, 0, False, port_stderr="advisory")
          and restore_gate_case(False, 0, False, port_rc=1, port_stderr="command failed"))
    check("B14_timed_ladder_calls_plain_restore_without_drain",
          restore_gate_case(False, 0, False, timed=True))
    check("B14_unrunnable_stop_records_null_exit_and_refuses_before_launcher",
          all(restore_gate_case(False, None, False, stop_error=error)
              for error in ("oserror", "timeout")))

    m14f, res14f = b14_module()
    m14f.OUT = scratch("b14_persist_chain")
    s14f = b14_run(m14f, chain, lambda oc: "mismatch")
    st14f = b14_status(m14f.OUT)
    check("B14_sequence_terminal_status_persisted_complete",
          s14f["status"] == "sequence_complete" and st14f["status"] == "sequence_complete"
          and len(st14f["arms"]) == 3 and len(res14f) == 1)

    m14g, res14g = b14_module()
    m14g.OUT = scratch("b14_persist_stop")
    s14g = b14_run(m14g, {"helper_mt_min_cpu0": {"status": "diagnostic_complete", "dir": "d0"}},
                   lambda oc: "identical")
    st14g = b14_status(m14g.OUT)
    check("B14_sequence_terminal_status_persisted_early_stop",
          s14g["status"] == "stopped_identical" and st14g["status"] == "stopped_identical"
          and len(st14g["arms"]) == 1 and len(res14g) == 1)

    m14h, res14h = b14_module()
    def never_adjudicate(oc):
        raise AssertionError("callback reached for a non-admissible outcome")
    s14h = b14_run(m14h, {"helper_mt_min_cpu0": {"status": "lost", "dir": None}},
                   never_adjudicate)
    check("B14_sequence_lost_stops_unclassified_no_callback",
          s14h["status"] == "stopped_unknown"
          and s14h["arms"][0]["status"] == "lost"
          and s14h["arms"][0]["class"] == "unknown"
          and len(res14h) == 1)

    m14i, res14i = b14_module()
    s14i = b14_run(m14i,
                   {"helper_mt_min_cpu0": {"status": "diagnostic_complete", "dir": None}},
                   lambda oc: "mismatch")
    check("B14_sequence_envelope_requires_dir",
          s14i["status"] == "stopped_unknown"
          and s14i["arms"][0]["class"] == "unknown" and len(res14i) == 1)

    m14j, res14j = b14_module()
    s14j = b14_run(m14j, chain, lambda oc: None)
    check("B14_sequence_none_callback_fails_closed",
          s14j["status"] == "stopped_adjudication_unsupported"
          and s14j["arms"][0]["class"] is None and len(res14j) == 1)

    m14k, res14k = b14_module()
    s14k = b14_run(m14k, chain, lambda oc: "banana")
    check("B14_sequence_bogus_class_fails_closed",
          s14k["status"] == "stopped_adjudication_unsupported"
          and s14k["arms"][0]["class"] == "banana" and len(res14k) == 1)

    # B15: step2 adapter (classify/adjudicate/CLI flag).  The pinned offline
    # reader never really runs here: subprocess is a stub that fabricates the
    # report.json the reader would write; the real reader file is read only
    # for its sha256.
    def b15_report(adir, row, issues=None):
        rep = adir / "records/step2_analysis/report.json"
        rep.parent.mkdir(parents=True, exist_ok=True)
        rep.write_text(json.dumps({
            "verdict": {"selected_row": row, "F": "match", "S": "match", "G": "match"},
            "issues": ["reader note"] if issues is None else issues}))

    def b15_subprocess(m, behaviors):
        calls = {"n": 0, "cmds": []}
        class _B15TimeoutExpired(Exception):
            pass
        def fake(cmd, capture_output=True, text=True, timeout=None):
            i = calls["n"]
            calls["n"] += 1
            calls["cmds"].append(list(cmd))
            adir = Path(cmd[cmd.index("--attempt-dir") + 1])
            b = behaviors[min(i, len(behaviors) - 1)]
            if b == "rc1":
                return types.SimpleNamespace(returncode=1, stdout="", stderr="reader exploded")
            if b == "noreport":
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
            if b == "raw":
                (adir / "records/step2_analysis").mkdir(parents=True, exist_ok=True)
                (adir / "records/step2_analysis/report.json").write_text("{not json")
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
            b15_report(adir, b)
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")
        m.subprocess = types.SimpleNamespace(run=fake, TimeoutExpired=_B15TimeoutExpired)
        return calls

    m15 = load(RUNNERS[r], "b15")
    row_cls = {}
    for row in (1, 2, 3, 4, 5, 6, 0, 7, -1, "x"):
        d15r = scratch(f"b15_row_{row}")
        (d15r / "records").mkdir(parents=True)
        b15_subprocess(m15, [row])
        row_cls[row] = m15.step2_classify(d15r)
    check("B15_classify_row_mapping",
          all(row_cls[k]["class"] == "mismatch" for k in (1, 2, 3))
          and row_cls[4]["class"] == "ambiguous" and row_cls[5]["class"] == "ambiguous"
          and row_cls[6]["class"] == "identical"
          and all(row_cls[k]["class"] == "invalid" for k in (0, 7, -1, "x")))
    check("B15_classify_row_detail_fields_recorded",
          row_cls[2]["row"] == 2
          and row_cls[2]["verdict"] == {"F": "match", "S": "match", "G": "match"}
          and row_cls[2]["issues"] == ["reader note"]
          and row_cls[4]["issues"] == ["reader note"])

    real_layout_dir = scratch("b15_real_layout")
    (real_layout_dir / "records").mkdir(parents=True)
    for name15 in HARNESS_LEGS:
        (real_layout_dir / "records" / f"leg_{name15}.engine-log.txt").write_text("")
    real_report = {"verdict": {"selected_row": 6, "F": "match", "S": "match",
                               "G": "match", "S_near_tie": False,
                               "G_differ_kinds": [], "G_sublabels": [],
                               "primary_pair": "warmup_vs_warm_repeat_1",
                               "table": []},
                   "issues": [], "record_count": 3,
                   "split_record_files": [], "F": {}, "S": {}, "S_near_tie": {},
                   "S_per_record": {}, "G": {}, "spec_trace": None,
                   "inputs": {}}
    (real_layout_dir / "records" / "step2_analysis").mkdir(parents=True)
    (real_layout_dir / "records" / "step2_analysis" / "report.json").write_text(
        json.dumps(real_report))
    def real_layout_fake(cmd, capture_output=True, text=True, timeout=None):
        assert timeout == 600
        assert "--split-dir" in cmd and "--out" in cmd and "--attempt-dir" in cmd
        for name in HARNESS_LEGS:
            assert "--engine-log" in cmd
            assert str(real_layout_dir / "records" / f"leg_{name}.engine-log.txt") in cmd
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    m15rl = load(RUNNERS[r], "b15_real_layout")
    m15rl.subprocess = types.SimpleNamespace(run=real_layout_fake)
    res15rl = m15rl.step2_classify(real_layout_dir)
    check("B15_classify_real_reader_layout_pinned",
          res15rl["class"] == "identical" and res15rl["row"] == 6
          and res15rl["verdict"] == {"F": "match", "S": "match", "G": "match"}
          and res15rl["issues"] == [])

    m15s = load(RUNNERS[r], "b15_sha")
    m15s.STEP2_READER_SHA256 = "0" * 64
    res15s = m15s.step2_classify(scratch("b15_sha_dir"))
    check("B15_classify_wrong_sha_fails_closed",
          res15s["class"] == "invalid" and res15s["row"] is None
          and res15s["issues"][0].startswith("reader sha256 mismatch"))

    m15s.STEP2_READER = scratch("b15_unreadable_reader") / "missing_reader.py"
    unreadable_reader = m15s.step2_classify(scratch("b15_unreadable_attempt"))
    check("B15_classify_unreadable_reader_fails_closed",
          unreadable_reader["class"] == "invalid" and unreadable_reader["row"] is None
          and unreadable_reader["issues"][0].startswith("reader missing or unreadable:"))

    b15_subprocess(m15, ["rc1"])
    res15rc = m15.step2_classify(scratch("b15_rc"))
    b15_subprocess(m15, ["noreport"])
    res15nr = m15.step2_classify(scratch("b15_norep"))
    b15_subprocess(m15, ["raw"])
    res15rw = m15.step2_classify(scratch("b15_raw"))
    check("B15_classify_reader_failure_missing_and_unreadable",
          res15rc["class"] == "invalid" and "reader exit 1" in res15rc["issues"][0]
          and res15nr["class"] == "invalid" and res15nr["issues"][0].startswith("report missing")
          and res15rw["class"] == "invalid" and res15rw["issues"][0].startswith("report missing"))

    check("B15_adjudicate_stored_or_unknown",
          m15.step2_adjudicate({"step2_class": "mismatch"}) == "mismatch"
          and m15.step2_adjudicate({"step2_class": "ambiguous"}) == "ambiguous"
          and m15.step2_adjudicate({}) == "unknown")

    def b15_run(tag, behaviors, pre=None):
        sc15 = dict(scenario_v1(), capture=True, clean_capture=True)
        m15r = load(RUNNERS[r], f"{tag}_run")
        counters15 = {"boot": 0, "boot_i": 0, "legs": 0, "restore": 0, "stop": 0, "http": 0}
        out15 = scratch(f"{tag}_run_out")
        install(m15r, sc15, out15, counters15)
        m15r.STEP2_SEQUENCE = True
        if pre:
            pre(m15r)
        b15_subprocess(m15r, behaviors)
        args15 = Namespace(drafting="on", lost_reruns=1, variants="helper_mt_min_cpu0")
        m15r.run_ladder(args15)
        vj15 = out15 / "ladder_verdict.json"
        return (json.loads(vj15.read_text()) if vj15.exists() else {}), counters15

    # The reader's class is report-only (2026-12-15 16:44 ruling, restated as
    # gate-fix review note O6): a reader failure is recorded on the arm, never
    # read as a mismatch and never spends a second boot on a retry.
    s15a, c15a = b15_run("b15a", ["rc1", 6])
    v15a = vout(s15a)
    a15a = v15a["attempts"]
    ev15a = json.loads((Path(a15a[0]["dir"]) / "records/evidence.json").read_text())
    check("B15_run_reader_failure_recorded_report_only_no_retry",
          len(a15a) == 1
          and a15a[0].get("step2_class") == "invalid"
          and bool(a15a[0].get("step2_invalid"))
          and a15a[0].get("fail_class") is None
          and ev15a.get("step2_invalid") == a15a[0]["step2_invalid"]
          and v15a["status"] == "diagnostic_complete"
          and c15a["boot"] == 1 and c15a["restore"] == 1)

    # On the real sequence path a wrong reader sha is refused by the pin
    # pre-flight before the first boot (B14_sequence_reader_wrong_sha_refused_
    # before_first_arm).  Here, reaching the classifier, it is recorded as an
    # invalid class on one attempt instead of costing a boot.
    s15b, c15b = b15_run("b15b", ["rc1", 6],
                         pre=lambda m: setattr(m, "STEP2_READER_SHA256", "0" * 64))
    v15b = vout(s15b)
    a15b = v15b["attempts"]
    check("B15_run_wrong_sha_recorded_report_only_single_attempt",
          len(a15b) == 1
          and a15b[0].get("step2_class") == "invalid"
          and any("sha256 mismatch" in x for x in (a15b[0].get("step2_invalid") or []))
          and v15b["status"] == "diagnostic_complete"
          and c15b["boot"] == 1)

    s15c, c15c = b15_run("b15c", ["noreport", 6])
    v15c = vout(s15c)
    a15c = v15c["attempts"]
    check("B15_run_missing_report_recorded_report_only_single_attempt",
          len(a15c) == 1
          and a15c[0].get("step2_class") == "invalid"
          and any("report missing" in x for x in (a15c[0].get("step2_invalid") or []))
          and v15c["status"] == "diagnostic_complete"
          and c15c["boot"] == 1 and c15c["restore"] == 1)

    s15d, c15d = b15_run("b15d", [4])
    v15d = vout(s15d)
    a15d = v15d["attempts"]
    check("B15_run_ambiguous_stops_single_attempt",
          v15d["status"] == "diagnostic_complete"
          and len(a15d) == 1 and a15d[0].get("step2_class") == "ambiguous"
          and c15d["boot"] == 1 and c15d["restore"] == 1)

    s15e, c15e = b15_run("b15e", [1])
    v15e = vout(s15e)
    check("B15_run_mismatch_completes_restore_once",
          v15e["status"] == "diagnostic_complete"
          and v15e["attempts"][-1].get("step2_class") == "mismatch"
          and c15e["boot"] == 1 and c15e["restore"] == 1)

    m15f, restores15f = b14_module()
    chain15f = {"helper_mt_min_cpu0": {"status": "diagnostic_complete", "dir": "d0", "step2_class": "mismatch"},
                "prefill_helper_off_mt_min_cpu0": {"status": "diagnostic_complete", "dir": "d1", "step2_class": "mismatch"},
                "ple_per_token_mt_min_cpu0": {"status": "diagnostic_complete", "dir": "d2", "step2_class": "identical"}}
    m15f.run_variant = lambda variant, lr, d: chain15f[variant]
    s15f = m15f.run_step2_sequence(type("A", (), {"lost_reruns": 1})(), m15f.step2_adjudicate)
    check("B15_sequence_chain_via_adapter_restores_once",
          s15f["status"] == "stopped_identical"
          and [a["class"] for a in s15f["arms"]] == ["mismatch", "mismatch", "identical"]
          and len(restores15f) == 1)

    m15g, restores15g = b14_module()
    m15g.run_variant = lambda variant, lr, d: {
        "status": "diagnostic_complete", "dir": "d0", "step2_class": "ambiguous"}
    s15g = m15g.run_step2_sequence(type("A", (), {"lost_reruns": 1})(), m15g.step2_adjudicate)
    check("B15_sequence_ambiguous_stops_via_adapter",
          s15g["status"] == "stopped_ambiguous"
          and s15g["arms"][0]["class"] == "ambiguous" and len(restores15g) == 1)

    m15h, restores15h = b14_module()
    def boom_adjudicate(oc):
        raise RuntimeError("adjudicator exploded")
    m15h.run_variant = lambda variant, lr, d: {
        "status": "diagnostic_complete", "dir": "d0"}
    err15h = None
    try:
        m15h.run_step2_sequence(type("A", (), {"lost_reruns": 1})(), boom_adjudicate)
    except RuntimeError as e:
        err15h = str(e)
    st15h = json.loads((m15h.OUT / "ladder_status.json").read_text())
    check("B15_sequence_adjudicate_error_persists_then_reraises",
          err15h == "adjudicator exploded"
          and st15h["status"] == "stopped_adjudication_error"
          and len(st15h["arms"]) == 1
          and st15h["arms"][0]["variant"] == "helper_mt_min_cpu0"
          and st15h["arms"][0]["class"] == "unknown"
          and "adjudicator exploded" in st15h["arms"][0]["adjudication_error"]
          and len(restores15h) == 1)

    m15i, restores15i = b14_module()
    def stop_adjudicate(oc):
        raise m15i.StopRequested("stop during adjudication")
    m15i.run_variant = lambda variant, lr, d: {
        "status": "diagnostic_complete", "dir": "d0"}
    err15i = None
    try:
        m15i.run_step2_sequence(type("A", (), {"lost_reruns": 1})(), stop_adjudicate)
    except m15i.StopRequested as e:
        err15i = str(e)
    st15i = json.loads((m15i.OUT / "ladder_status.json").read_text())
    check("B15_sequence_adjudicate_stop_persists_then_reraises",
          "stop during adjudication" in err15i
          and st15i["status"] == "stopped_adjudication_error"
          and len(st15i["arms"]) == 1
          and "stop during adjudication" in st15i["arms"][0]["adjudication_error"]
          and len(restores15i) == 1)

    # Report-only must not become advance: an invalid class stops the sequence
    # unclassified after exactly one arm, even though "invalid" is a class the
    # sequence understands.  Only an adjudicated mismatch advances.
    m15j, restores15j = b14_module()
    calls15j = []
    m15j.run_variant = lambda variant, lr, d: (
        calls15j.append(variant) or
        {"status": "diagnostic_complete", "dir": "d0", "step2_class": "invalid"})
    s15j = m15j.run_step2_sequence(type("A", (), {"lost_reruns": 1})(), m15j.step2_adjudicate)
    check("B15_sequence_invalid_stops_without_advancing",
          s15j["status"] == "stopped_invalid"
          and [a["class"] for a in s15j["arms"]] == ["invalid"]
          and [a["variant"] for a in s15j["arms"]] == ["helper_mt_min_cpu0"]
          and calls15j == ["helper_mt_min_cpu0"]
          and len(restores15j) == 1)

    d15h = fresh_cli_dir("b15_cli_nocapture")
    r15h = cli(["--step2-sequence", "--out", str(d15h), "--drafting", "on", "prepare"])
    d15i = fresh_cli_dir("b15_cli_draftoff")
    r15i = cli(["--untimed-boundary-capture", "--step2-sequence", "--out", str(d15i),
                "--variants", "helper_mt_min_cpu0", "--drafting", "off", "prepare"])
    d15j = fresh_cli_dir("b15_cli_ok")
    r15j = cli(["--untimed-boundary-capture", "--step2-sequence", "--out", str(d15j),
                "--variants", "helper_mt_min_cpu0", "--drafting", "on", "prepare"])
    check("B15_cli_flag_legality",
          r15h.returncode == 2 and "REFUSING --step2-sequence" in r15h.stdout
          and r15i.returncode == 2 and "drafting off" in r15i.stdout
          and r15j.returncode == 0 and r15j.mod.STEP2_SEQUENCE is True
          and r15j.mod.STEP2_TRACE_COVERAGE is True
          and (d15j / "configs" / "helper_mt_min_cpu0.json").exists())

    m15z = load(RUNNERS[r], "b15_httpget")
    raised15z = None
    try:
        m15z.urllib.request.urlopen("http://127.0.0.1:8009/health", timeout=5.0)
    except AssertionError as e:
        raised15z = str(e)
    got15z = m15z.http_get("http://127.0.0.1:8009/health")
    check("B15_harness_http_get_cannot_reach_port",
          raised15z is not None and "forbidden urllib.urlopen call" in raised15z
          and got15z[0] is None and "forbidden urllib.urlopen call" in got15z[1])

    def single_arm_cli(out, *options, variant="helper_mt_min_cpu0"):
        return ["--out", str(out), "--untimed-boundary-capture", "--variants", variant, *options, "run"]

    def cli_refusal(argv, reason):
        try:
            cli(argv)
        except RuntimeError as e:
            return reason in str(e)
        return False

    def cli_mode_refusal(argv, option, reason):
        # The engine-env and coverage guards refuse like every other mode
        # guard: REFUSING on stdout, exit 2, and the failed condition named.
        res = cli(argv)
        return (res.returncode == 2 and f"REFUSING {option}:" in res.stdout
                and reason in res.stdout)

    env_dir = fresh_cli_dir("engine_env_refusal")
    for tag, pairs, variant, reason in (
        ("malformed", ["MISSING_EQUALS"], "helper_mt_min_cpu0", "requires KEY=VALUE"),
        ("invalid_name", ["Mixed-Case=1"], "helper_mt_min_cpu0", "upper-case environment name"),
        ("pinned", ["STRATA_CLAIM_BATCH=1"], "helper_mt_min_cpu0", "warm-repeat-determinism"),
        ("tuning", ["STRATA_ROCBLAS_TUNING=1"], "helper_mt_min_cpu0", "warm-repeat-determinism"),
        ("stripped", ["STRATA_DFLASH_DEBUG=1"], "helper_mt_min_cpu0", "stripped by the launcher"),
        ("runtime", ["LD_PRELOAD=1"], "helper_mt_min_cpu0", "reserved for the runtime"),
        ("base_conflict", ["STRATA_POOL_SCAN_RESIST=1"], "helper_mt_min_cpu0", "existing config value"),
        ("variant_conflict", ["STRATA_PLE_BATCH=1"], "ple_per_token_mt_min_cpu0", "existing config value"),
        ("capture_conflict", ["STRATA_PREFILL_CLAIM_TRACE=0"], "helper_mt_min_cpu0", "existing config value"),
        ("env_unset", ["STRATA_LOOP_ALLOC_CD=1"], "helper_mt_min_cpu0", "configured env_unset"),
        ("outside_absolute", [f"ROCBLAS_LOG_TRACE_PATH={env_dir / 'trace.txt'}"],
         "helper_mt_min_cpu0", "inside the attempt output directory"),
        ("outside_relative", ["STRATA_DBG_FEAT=../trace"], "helper_mt_min_cpu0", "inside the attempt output directory"),
        ("duplicate", ["ROCBLAS_DEVICE_MEMORY_SIZE=1", "ROCBLAS_DEVICE_MEMORY_SIZE=2"],
         "helper_mt_min_cpu0", "conflicting values"),
    ):
        check(f"B16_engine_env_refuses_{tag}_before_prepare",
              cli_refusal(single_arm_cli(env_dir, *(f"--engine-env={p}" for p in pairs), variant=variant), reason))

    env_arg = "--engine-env=ROCBLAS_DEVICE_MEMORY_SIZE=33554432"
    env_argv = single_arm_cli(env_dir, env_arg)
    engine_env_option = "--engine-env"
    check("B16_engine_env_refuses_other_modes_before_prepare",
          all(cli_mode_refusal(argv, engine_env_option, reason) for argv, reason in (
              ([a for a in env_argv if a != "--untimed-boundary-capture"],
               "needs --untimed-boundary-capture"),
              (env_argv[:-1] + ["prepare"], "needs the run command, got 'prepare'"),
              (env_argv[:-1] + ["restore"], "needs the run command, got 'restore'"),
              (env_argv[:-1] + ["--step2-sequence", "run"], "not legal with --step2-sequence"),
              (env_argv[:-1] + ["--drafting", "off", "--variants", "helper_no_spec_mt_min", "run"],
               "needs --drafting on, got 'off'"),
              (env_argv[:-1] + ["--variants", "helper_mt_min_cpu0,ple_per_token_mt_min_cpu0", "run"],
               "needs exactly one draft-on capture variant"),
          )))

    STUB_PROVENANCE = {"ok": True, "engine_sha256": "e" * 64, "helper_sha256": "h" * 64,
                       "pin_dir": "/pin", "pin_sums_sha256": "s" * 64,
                       "source_worktree": "/mnt/srcds/Strata-wt-x",
                       "source_worktree_head": "0" * 40}

    def offline_single_arm(tag, options, *, variant="helper_mt_min_cpu0", proc_env=None,
                           identity=None, leg_logs=None, provenance=None, legs=None):
        m = load(RUNNERS[r], tag)
        out = fresh_cli_dir(tag)
        ambient_env = {**os.environ, "ROCBLAS_DEVICE_MEMORY_SIZE": "ambient",
                       "STRATA_DBG_FEAT": "ambient", "STRATA_PREFILL_ISSUER": "ambient"}
        m.os = types.SimpleNamespace(**{**vars(os), "environ": ambient_env})
        counters = dict.fromkeys(("boot", "boot_i", "legs", "restore", "stop", "http"), 0)
        sc = dict(scenario_v1(), capture=True, leg_log_map=leg_logs)
        if legs is not None:
            sc["legs"] = [legs]
        if proc_env is not None:
            sc["proc_env"] = proc_env
        real_restore = m.restore
        real_boot = m.boot
        install(m, sc, out, counters)
        fake_boot = m.boot
        m.boot = lambda adir, v: {**fake_boot(adir, v), **(identity or {})}
        m.prepare = lambda args: None
        m.binary_provenance = lambda: dict(STUB_PROVENANCE if provenance is None else provenance)
        m.ROOT = out
        m.restore = real_restore
        m.wait_health = lambda _: (False, "offline stub")
        m.subprocess.DEVNULL = None
        commands = []

        def fake_spawn(cmd, **kwargs):
            commands.append((cmd, kwargs))
            return types.SimpleNamespace(returncode=0)

        m.subprocess.run = fake_spawn
        result = cli(single_arm_cli(out, *options, variant=variant), module=m)
        assert result.returncode == 0, result.stdout
        verdict = json.loads((out / "ladder_verdict.json").read_text())
        return m, verdict, counters, commands, real_boot

    workspace_key = "ROCBLAS_DEVICE_MEMORY_SIZE"
    debug_key = "STRATA_DBG_FEAT"
    issuer_key = "STRATA_PREFILL_ISSUER"
    start_env = dict(os.environ)
    raw_overrides = {workspace_key: "33554432", debug_key: "records/features", issuer_key: "0"}
    env_options = [f"--engine-env={k}={v}" for k, v in raw_overrides.items()]
    first_attempt = SCRATCH_ROOT / "scratch_retry_engine_env_valid" / "helper_mt_min_cpu0"
    effective_overrides = dict(raw_overrides, STRATA_DBG_FEAT=str(first_attempt / "records/features"))
    proc_on = {"STRATA_PREFILL_HELPER": "1", "STRATA_PREFILL_CLAIM_TRACE": "1"}
    env_mod, env_result, env_calls, commands, real_boot = offline_single_arm(
        "engine_env_valid", env_options, proc_env={**proc_on, **effective_overrides})
    actual_config = json.loads((first_attempt / "window-config.json").read_text())
    expected_config = env_mod.build_variant_config("helper_mt_min_cpu0", "on", first_attempt)
    expected_config["env"].update(effective_overrides)
    env_evidence = json.loads((first_attempt / "records/evidence.json").read_text())
    check("B16_engine_env_config_evidence_and_summary_exact_values",
          actual_config == expected_config and env_result["engine_env"] == raw_overrides
          and b14_status(env_mod.OUT)["engine_env"] == raw_overrides
          and env_evidence["engine_env"] == effective_overrides and env_evidence["bad"] == []
          and vout(env_result)["status"] == "diagnostic_complete"
          and env_calls["boot"] == 1 and dict(os.environ) == start_env
          and all(env_mod.os.environ[k] == "ambient" for k in raw_overrides))

    # Each requested key says whether it changed the config or only restated an
    # existing equal value; the coverage flag sits beside engine_env.
    effect = env_evidence["engine_env_effect"]
    status_doc = b14_status(env_mod.OUT)
    check("B17_engine_env_effect_and_coverage_flag_recorded",
          set(effect) == set(raw_overrides)
          and all(v["changed"] is True and v["effect"] == "changed"
                  and v["previous_value"] is None for v in effect.values())
          and effect[workspace_key]["value"] == "33554432"
          and effect[debug_key]["value"] == effective_overrides[debug_key]
          and effect[debug_key]["requested"] == raw_overrides[debug_key]
          and env_evidence["require_trace_coverage"] is False
          and "require_trace_coverage" not in status_doc
          and "require_trace_coverage" not in vout(env_result)
          and status_doc["engine_env_effect"] == effect
          and vout(env_result)["engine_env_effect"] == effect)

    restate_mod, restate_out = load(RUNNERS[r], "b17_restate"), scratch("b17_restate")
    restate_mod.ENGINE_ENV = {"STRATA_POOL_SCAN_RESIST": "0"}
    restate_cfg = restate_mod.build_variant_config("helper_mt_min_cpu0", "on", restate_out)
    restate_effect = restate_mod.engine_env_effect(
        {"STRATA_POOL_SCAN_RESIST": "0"}, "helper_mt_min_cpu0", restate_out)
    check("B17_engine_env_restating_an_existing_value_is_flagged",
          restate_cfg["env"]["STRATA_POOL_SCAN_RESIST"] == "0"
          and restate_effect["STRATA_POOL_SCAN_RESIST"]["effect"] == "restated"
          and restate_effect["STRATA_POOL_SCAN_RESIST"]["changed"] is False
          and restate_effect["STRATA_POOL_SCAN_RESIST"]["previous_value"] == "0")

    recovery_clean = (len(commands) == 1 and " --recover " in commands[0][0][-1]
                      and "env -u STRATA_PROD_WORK -u STRATA_LOG_TOKENS -u STRATA_PROD_BIN"
                      " -u STRATA_PROD_CONFIG -u STRATA_DISK_BEST_TRACE" in commands[0][0][-1]
                      and not any(k in commands[0][0][-1] for k in raw_overrides)
                      and commands[0][1]["env"] == {k: v for k, v in start_env.items() if k not in raw_overrides})

    class BootIntercepted(Exception):
        pass

    def capture_boot_spawn(cmd, **kwargs):
        commands.append((cmd, kwargs))
        raise BootIntercepted

    env_mod.subprocess.run = capture_boot_spawn
    try:
        real_boot(first_attempt, "helper_mt_min_cpu0")
    except BootIntercepted:
        pass
    check("B16_engine_env_stays_out_of_both_launcher_environments",
          recovery_clean and len(commands) == 2
          and commands[1][1]["env"]["STRATA_PROD_CONFIG"] == str(first_attempt / "window-config.json")
          and not raw_overrides.keys() & commands[1][1]["env"].keys() and dict(os.environ) == start_env
          and all(env_mod.os.environ[k] == "ambient" for k in raw_overrides))

    bad_mod, bad_env, bad_calls, _, _ = offline_single_arm(
        "engine_env_readback", env_options, proc_env={**proc_on, workspace_key: "33554431", issuer_key: "0"})
    check("B16_engine_env_missing_and_wrong_values_take_evidence_retry",
          vout(bad_env)["status"] == "lost" and bad_calls["boot"] == 2
          and [a["fail_class"] for a in vout(bad_env)["attempts"]] == ["invalid_evidence"] * 2
          and all(set(a["invalid_evidence"]) == {f"leg:{leg}:engine_env:{key}"
                                                for leg in bad_mod.LEG_NAMES for key in (workspace_key, debug_key)}
                  for a in vout(bad_env)["attempts"])
          and all(json.loads((Path(a["dir"]) / "records/evidence.json").read_text())["engine_env"]
                  == dict(raw_overrides, STRATA_DBG_FEAT=str(Path(a["dir"]) / "records/features"))
                  for a in vout(bad_env)["attempts"]))

    coverage_option = "--require-trace-coverage"
    coverage_argv = single_arm_cli(env_dir, coverage_option)
    check("B17_single_arm_coverage_refuses_other_modes_before_prepare",
          all(cli_mode_refusal(argv, coverage_option, reason) for argv, reason in (
              ([a for a in coverage_argv if a != "--untimed-boundary-capture"],
               "needs --untimed-boundary-capture"),
              (coverage_argv[:-1] + ["prepare"], "needs the run command, got 'prepare'"),
              (coverage_argv[:-1] + ["--step2-sequence", "run"], "not legal with --step2-sequence"),
              (coverage_argv[:-1] + ["--drafting", "off", "--variants", "helper_no_spec_mt_min", "run"],
               "needs --drafting on, got 'off'"),
              (coverage_argv[:-1] + ["--variants", "helper_mt_min_cpu0,ple_per_token_mt_min_cpu0", "run"],
               "needs exactly one draft-on capture variant"),
          )))

    first_stage = [x for x in expected_ids if 0 <= x < 30]
    complete_trace = "".join(split_trace(x) for x in first_stage)
    gdn_line = "strata prefill: GDN_HASH d=1\n"
    full_logs = dict.fromkeys(env_mod.LEG_NAMES, gdn_line + complete_trace)
    cov_mod, cov_summary, cov_calls, _, _ = offline_single_arm(
        "single_arm_coverage_full", [env_arg, coverage_option], proc_env={**proc_on, workspace_key: "33554432"},
        identity=split_ident, leg_logs=full_logs)
    cov_receipt = json.loads((cov_mod.OUT / "helper_mt_min_cpu0/records/evidence.json").read_text())
    check("B17_single_arm_helper_on_requires_full_boot_range_on_all_three_legs",
          cov_mod.SINGLE_ARM_TRACE_COVERAGE and not cov_mod.STEP2_SEQUENCE and not cov_mod.STEP2_TRACE_COVERAGE
          and cov_calls["boot"] == 1 and vout(cov_summary)["status"] == "diagnostic_complete"
          and set(cov_receipt["boundary_leg_gates"]) == set(cov_mod.LEG_NAMES)
          and all(g["step2_claim_range_known"] and g["step2_trace_layers_complete"]
                  for g in cov_receipt["boundary_leg_gates"].values())
          and all(cov_receipt["boundary_leg_counts"][f"{leg}_claim_trace_expected_layers"] == first_stage
                  for leg in cov_mod.LEG_NAMES))

    for kind, text, boot_identity in (
        ("missing", "".join(split_trace(x) for x in first_stage[:-1]), split_ident),
        ("extra", complete_trace + split_trace(31), split_ident),
        ("malformed", complete_trace + "strata claim-trace: torn line\n", split_ident),
        ("unknown_range", complete_trace, dict(split_ident, started_lines=[])),
    ):
        _, summary, calls, _, _ = offline_single_arm(
            f"single_arm_coverage_{kind}", [coverage_option], proc_env=proc_on,
            identity=boot_identity, leg_logs=dict(full_logs, warm_repeat_2=gdn_line + text))
        outcome = vout(summary)
        check(f"B17_single_arm_helper_on_{kind}_takes_evidence_retry",
              outcome["status"] == "lost" and calls["boot"] == 2
              and [a["fail_class"] for a in outcome["attempts"]] == ["invalid_evidence"] * 2
              and all("leg:warm_repeat_2:step2_trace_layers_complete" in a["invalid_evidence"]
                      for a in outcome["attempts"]))

    dup_ident = dict(split_ident,
                     pin_scan=dict(split_pin, split_dense_lines=boot_excerpt[1:] + [runs_primary]))
    _, summary, calls, _, _ = offline_single_arm(
        "single_arm_coverage_duplicate_range_carrier", [coverage_option], proc_env=proc_on,
        identity=dup_ident, leg_logs=full_logs)
    outcome = vout(summary)
    check("B17_single_arm_duplicate_range_carrier_takes_evidence_retry",
          outcome["status"] == "lost" and calls["boot"] == 2
          and [a["fail_class"] for a in outcome["attempts"]] == ["invalid_evidence"] * 2
          and all(any(x.endswith(":step2_trace_layers_complete") for x in a["invalid_evidence"])
                  for a in outcome["attempts"]))

    proc_off = dict(proc_on, STRATA_PREFILL_HELPER="0")
    no_trace_logs = dict.fromkeys(env_mod.LEG_NAMES, gdn_line)
    for kind, line in (("absent", ""), ("present", split_trace(0)), ("malformed", "strata claim-trace: torn\n")):
        _, summary, calls, _, _ = offline_single_arm(
            f"single_arm_coverage_off_{kind}", [coverage_option], variant="prefill_helper_off_mt_min_cpu0",
            proc_env=proc_off, leg_logs=dict(no_trace_logs, warm_repeat_2=gdn_line + line))
        outcome = vout(summary)
        if line:
            ok = (outcome["status"] == "lost" and calls["boot"] == 2
                  and [a["fail_class"] for a in outcome["attempts"]] == ["invalid_evidence"] * 2
                  and all(a["invalid_evidence"] == ["leg:warm_repeat_2:claim_trace_absent_helper_off"]
                          for a in outcome["attempts"]))
        else:
            ok = (outcome["status"] == "diagnostic_complete" and calls["boot"] == 1
                  and all(g["claim_trace_absent_helper_off"]
                          for g in outcome["attempts"][0]["boundary_leg_gates"].values()))
        check(f"B17_single_arm_helper_off_trace_{kind}", ok)

    gdn_logs = dict.fromkeys(env_mod.LEG_NAMES, gdn_line * 40)
    gdn_ok_mod, gdn_ok_summary, _, _, _ = offline_single_arm("gdn_prefill_all_legs", [], leg_logs=gdn_logs)
    gdn_ok_ev = json.loads((gdn_ok_mod.OUT / "helper_mt_min_cpu0/records/evidence.json").read_text())
    check("B17_gdn_real_shaped_prefill_passes_all_legs",
          vout(gdn_ok_summary)["status"] == "diagnostic_complete"
          and gdn_ok_ev["capture_gates"]["gdn_prefill_all_legs"]
          and gdn_ok_ev["capture_counts"]["gdn_prefill_lines_per_leg"] == dict.fromkeys(gdn_logs, 40)
          and gdn_ok_ev["capture_counts"]["state_hash_gdn_serve_lines_total"] == 0)
    _, gdn_bad_summary, _, _, _ = offline_single_arm(
        "gdn_state_only_leg", [], leg_logs=dict(gdn_logs, warm_repeat_2="strata serve: STATE_HASH_GDN d=1\n"))
    gdn_bad_attempts = vout(gdn_bad_summary)["attempts"]
    check("B17_gdn_state_only_leg_is_invalid_evidence",
          vout(gdn_bad_summary)["status"] == "lost" and len(gdn_bad_attempts) == 2
          and all(a["fail_class"] == "invalid_evidence"
                  and a["invalid_evidence"] == ["capture:gdn_prefill_all_legs"]
                  and a["capture_evidence_gates"]["state_hash_gdn_all_legs"] for a in gdn_bad_attempts))

    # B18: per-leg memory peaks from the shared ab9 sampler, fail closed.
    mem_dir = scratch("b18_mem")
    mem_rec = {"leg": "warmup", "same_process": True,
               "proc_before": {"pid": BOUNDARY_PID, "stat_start_ticks": BOUNDARY_TICKS},
               "proc_after": {"pid": BOUNDARY_PID, "stat_start_ticks": BOUNDARY_TICKS}}
    mem_ident = {"engine": {"pid": BOUNDARY_PID, "stat_start_ticks": BOUNDARY_TICKS},
                 "pin_scan": dict(PIN_FULL), "started_lines": ["strata --serve --gpu 0"],
                 "expected_vram_cards": sorted(EXPECTED_VRAM_CARDS)}
    (mem_dir / "records").mkdir(parents=True, exist_ok=True)
    (mem_dir / "records/leg_warmup.engine-log.txt").write_text("strata serve: done\n")
    mem_mod = load(RUNNERS[r], "b18_mem")

    def mem_gates(peaks):
        gates, counts = mem_mod.boundary_leg_gates(
            mem_dir, "helper_mt_min_cpu0", [dict(mem_rec, mem_peaks=peaks)], mem_ident, {})
        return gates["warmup"], counts["warmup_mem_peaks"]

    ok_gate, ok_peaks = mem_gates(healthy_peaks())
    # The swap magnitude gate mem_peak_max_swap_zero was removed by operator
    # ruling on 2026-12-16 (operator_waivers_and_test_regime_deviations.txt
    # entry 3) because SwapTotal minus SwapFree is machine-wide, not
    # attributable to the engine. Asserting its absence turns the removal into
    # a tested invariant, so a swap magnitude gate re-added without a ruling
    # fails this check. The numeric presence gate for swap stays: the peak is
    # still recorded, it is just no longer judged by magnitude.
    check("B18_mem_peaks_numeric_on_healthy_leg",
          ok_gate["mem_sampler_ok"] and ok_gate["mem_sampler_bound_to_engine"]
          and ok_gate["mem_peak_rss_mib_numeric"] and ok_gate["mem_peak_min_avail_mib_numeric"]
          and ok_gate["mem_peak_max_swap_used_mib_numeric"]
          and "mem_peak_max_swap_zero" not in ok_gate
          and ok_gate["mem_peak_max_vram_mib_present"]
          and ok_peaks["max_rss_mib"] == 19_000 and ok_peaks["min_avail_mib"] == 42_000
          and ok_peaks["max_swap_used_mib"] == 0
          and set(ok_peaks["max_vram_mib"]) == EXPECTED_VRAM_CARDS)

    for missing_card in ("card3", "nvidia0"):
        incomplete = healthy_peaks()
        del incomplete["max_vram_mib"][missing_card]
        legs = [make_leg(name, mem_peaks=incomplete if name == "warm_repeat_2" else None)
                for name in env_mod.LEG_NAMES]
        _, vram_summary, _, _, _ = offline_single_arm(f"missing_vram_{missing_card}", [], legs=legs)
        vram_outcome = vout(vram_summary)
        check(f"B18_missing_{missing_card}_vram_peak_is_invalid_evidence",
              vram_outcome["status"] == "lost" and len(vram_outcome["attempts"]) == 2
              and all(a["invalid_evidence"] == ["leg:warm_repeat_2:mem_peak_max_vram_mib_present"]
                      for a in vram_outcome["attempts"]))

    drm = mem_dir / "drm"
    for card in sorted(EXPECTED_VRAM_CARDS - {"nvidia0"}):
        counter = drm / card / "device/mem_info_vram_used"
        counter.parent.mkdir(parents=True)
        counter.write_text("unreadable counter value\n")
    vram_probe = load(RUNNERS[r], "b18_vram_probe")
    vram_commands = []

    def fake_nvidia(cmd, **kwargs):
        vram_commands.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout="15360\n")

    vram_probe.subprocess.run = fake_nvidia
    check("B18_boot_vram_inventory_matches_sampler_sources",
          vram_probe.expected_vram_cards(drm) == EXPECTED_VRAM_CARDS
          and vram_commands == [["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]])
    vram_probe.subprocess.run = lambda *a, **k: types.SimpleNamespace(returncode=1, stdout="error\n")
    check("B18_boot_vram_inventory_excludes_failed_nvidia_query",
          vram_probe.expected_vram_cards(drm) == EXPECTED_VRAM_CARDS - {"nvidia0"})

    # A nonzero machine-wide swap peak is recorded but no longer voids a leg.
    # The gate mem_peak_max_swap_zero was removed by operator ruling on
    # 2026-12-16 (operator_waivers_and_test_regime_deviations.txt entry 3): the
    # quantity is machine-wide and cannot be attributed to the engine, and it
    # had voided a leg that produced bit-identical output. This leg keeps a
    # 1 MiB swap peak to prove the peak still reaches the record and the leg
    # still completes, and that the gate key is absent from its gate dict.
    swap_legs = [make_leg(name, mem_peaks=dict(healthy_peaks(), max_swap_used_mib=1 if name == "warm_repeat_2" else 0))
                 for name in env_mod.LEG_NAMES]
    _, swap_summary, _, _, _ = offline_single_arm("nonzero_swap_peak", [], legs=swap_legs)
    swap_outcome = vout(swap_summary)
    swap_attempts = swap_outcome.get("attempts") or []
    swap_attempt = swap_attempts[0] if swap_attempts else {}
    swap_gate = (swap_attempt.get("boundary_leg_gates") or {}).get("warm_repeat_2") or {}
    swap_counts = (swap_attempt.get("boundary_leg_counts") or {}).get("warm_repeat_2_mem_peaks") or {}
    check("B18_nonzero_machine_swap_peak_is_recorded_not_gated",
          swap_outcome["status"] == "diagnostic_complete"
          and len(swap_attempts) == 1
          and bool(swap_gate)
          and not any(e.endswith(":mem_peak_max_swap_zero")
                      for e in swap_attempt.get("invalid_evidence", []))
          and "mem_peak_max_swap_zero" not in swap_gate
          and swap_gate.get("mem_peak_max_swap_used_mib_numeric") is True
          and swap_counts.get("max_swap_used_mib") == 1)

    unbound_gate, _ = mem_gates(dict(healthy_peaks(), bound={"pid": BOUNDARY_PID,
                                                             "stat_start_ticks": BOUNDARY_TICKS + 1}))
    check("B18_mem_peaks_must_bind_the_booted_engine",
          unbound_gate["mem_sampler_ok"] and not unbound_gate["mem_sampler_bound_to_engine"])

    # A sampler that raises leaves an error; start/stop must report it, not hide it.
    real_loader = mem_mod.load_mem_sampler
    mem_mod.load_mem_sampler = lambda: (_ for _ in ()).throw(RuntimeError("sampler unavailable"))
    failed_state = mem_mod.start_leg_sampler(BOUNDARY_PID, mem_ident["engine"])
    failed_peaks = mem_mod.stop_leg_sampler(failed_state)
    mem_mod.load_mem_sampler = real_loader
    failed_gate, _ = mem_gates(failed_peaks)
    check("B18_mem_sampler_failure_is_invalid_evidence",
          failed_peaks["max_rss_mib"] is None
          and "sampler start failed" in (failed_peaks["error"] or "")
          and not failed_gate["mem_sampler_ok"]
          and not failed_gate["mem_peak_rss_mib_numeric"])

    class ReadFails:
        stop_evt = types.SimpleNamespace(set=lambda: None)

        def __getattr__(self, name):
            raise RuntimeError("proc status unreadable")

        def join(self, timeout=None):
            return None

        def is_alive(self):
            return False

    read_state = {"sampler": ReadFails(), "error": None,
                  "bound": {"pid": BOUNDARY_PID, "stat_start_ticks": BOUNDARY_TICKS}}
    read_peaks = mem_mod.stop_leg_sampler(read_state)
    read_gate, _ = mem_gates(read_peaks)
    check("B18_mem_peak_absent_from_sampler_read_fails_closed",
          not read_gate["mem_sampler_ok"] and not read_gate["mem_peak_rss_mib_numeric"])

    def rss_reset_receipt(allow_reset):
        sampler = real_loader()(BOUNDARY_PID)
        calls = []

        def fake_clear_refs(path, mode):
            calls.append((path, mode))
            if not allow_reset:
                raise PermissionError("offline fixture denied clear_refs")
            return contextlib.nullcontext(types.SimpleNamespace(write=lambda value: calls.append(value)))

        with contextlib.ExitStack() as cleanup:
            namespace = sampler.run.__func__.__globals__
            assert "open" not in namespace
            namespace["open"] = fake_clear_refs
            cleanup.callback(namespace.pop, "open")
            sampler._poll = lambda: None
            sampler.stop_evt.set()
            sampler.run()
        sampler.join = lambda timeout: None
        result = mem_mod.stop_leg_sampler({"sampler": sampler})
        return result, calls

    reset_ok, reset_calls = rss_reset_receipt(True)
    reset_failed, denied_calls = rss_reset_receipt(False)
    reset_target = (f"/proc/{BOUNDARY_PID}/clear_refs", "w")
    check("B18_rss_reset_receipt_distinguishes_per_leg_and_cumulative_peaks",
          reset_ok["mem_peak_rss_reset_ok"] is True and reset_calls == [reset_target, "5"]
          and reset_failed["mem_peak_rss_reset_ok"] is False and denied_calls == [reset_target]
          and reset_failed["error"] is None and failed_peaks["mem_peak_rss_reset_ok"] is None)

    # B19: binary provenance from the staged files and the pin SHA256SUMS.
    def prov_fixture(tag, sums_engine, sums_helper, with_link=True, engine_bytes=b"engine-bin"):
        d = scratch(tag)
        (d / "rpcw-hip").mkdir(parents=True, exist_ok=True)
        (d / "rpcw-cuda").mkdir(parents=True, exist_ok=True)
        eng = d / "rpcw-hip/strata"
        helper = d / "rpcw-cuda/strata-expert-helper"
        eng.write_bytes(engine_bytes)
        helper.write_bytes(b"helper-bin")
        import hashlib as _h
        real_eng = _h.sha256(eng.read_bytes()).hexdigest()
        real_helper = _h.sha256(helper.read_bytes()).hexdigest()
        (d / "SHA256SUMS").write_text(
            f"{sums_engine or real_eng}  rpcw-hip/strata\n"
            f"{sums_helper or real_helper}  rpcw-cuda/strata-expert-helper\n")
        if with_link:
            (d / "SOURCE.txt").write_text("/mnt/srcds/Strata-wt-fake-window\n")
        m = load(RUNNERS[r], tag)
        m.ENGINE = eng
        m.ENGINE_SHA = real_eng
        m.HELPER_SHA = real_helper
        m.PIN_DIR = d
        m.PIN_SUMS = d / "SHA256SUMS"
        m.subprocess = types.SimpleNamespace(
            run=lambda *a, **k: types.SimpleNamespace(returncode=1, stdout="", stderr=""),
            DEVNULL=None, SubprocessError=OSError)
        return m, d, real_eng, real_helper

    prov_mod, prov_dir, prov_eng, prov_helper = prov_fixture("b19_provenance_ok", None, None)
    prov = prov_mod.binary_provenance()
    check("B19_binary_provenance_records_staged_and_pin_facts",
          prov["ok"] and prov["engine_sha256"] == prov_eng
          and prov["helper_sha256"] == prov_helper
          and prov["engine_matches_pin_sums"] and prov["helper_matches_pin_sums"]
          and prov["pin_dir"] == str(prov_dir)
          and isinstance(prov["engine_mtime"], int) and isinstance(prov["helper_mtime"], int)
          and prov["pin_sums_sha256"] == __import__("hashlib").sha256(
              (prov_dir / "SHA256SUMS").read_bytes()).hexdigest()
          and prov["source_worktree"] == "/mnt/srcds/Strata-wt-fake-window"
          and prov["source_worktree_basis"] == "declared in the pin directory"
          and prov["source_worktree_head"] is None)

    bad_mod, _, _, _ = prov_fixture("b19_provenance_bad_sums", "0" * 64, None)
    bad_prov = bad_mod.binary_provenance()
    check("B19_binary_provenance_refuses_sha_mismatch",
          not bad_prov["ok"] and bad_prov["engine_matches_pin_sums"] is False
          and any("pin SHA256SUMS" in p for p in bad_prov["problems"]))

    nolink_mod, _, _, _ = prov_fixture("b19_provenance_nolink", None, None, with_link=False)
    nolink_prov = nolink_mod.binary_provenance()
    check("B19_binary_provenance_says_so_without_worktree_link",
          nolink_prov["ok"] and nolink_prov["source_worktree"] is None
          and "records no worktree link" in nolink_prov["source_worktree_basis"])

    oversized_metadata = prov_dir / "00-oversized.txt"
    oversized_metadata.write_bytes(b"/mnt/srcds/Strata-wt-not-the-source\n" + b"x" * (1 << 20))
    check("B19_worktree_discovery_skips_oversized_metadata",
          prov_mod.declared_worktree(prov_dir) == "/mnt/srcds/Strata-wt-fake-window")

    # A pin mismatch must refuse before any prepare or boot, like other refusals.
    refuse_mod = load(RUNNERS[r], "b19_refuse")
    refuse_dir = fresh_cli_dir("b19_refuse")
    tripwires = {"prepare": 0, "boot": 0}
    refuse_mod.prepare = lambda args: tripwires.__setitem__("prepare", tripwires["prepare"] + 1)
    refuse_mod.boot = lambda *a, **k: tripwires.__setitem__("boot", tripwires["boot"] + 1)
    refuse_mod.binary_provenance = lambda: {"ok": False, "problems": ["staged engine deadbeef != pin SHA256SUMS entry cafe"]}
    refuse = cli(single_arm_cli(refuse_dir, variant="helper_mt_min_cpu0"), module=refuse_mod)
    check("B19_binary_provenance_refusal_precedes_prepare_and_boot",
          refuse.returncode == 2 and tripwires == {"prepare": 0, "boot": 0}
          and "REFUSING --untimed-boundary-capture" in refuse.stdout
          and "pin SHA256SUMS" in refuse.stdout)

    # The record reaches evidence.json on a completed capture attempt.
    kept = env_mod.BINARY_PROVENANCE
    env_mod.BINARY_PROVENANCE = {"ok": True, "engine_sha256": "e" * 64,
                                 "helper_sha256": "h" * 64, "pin_dir": "/pin",
                                 "source_worktree": "/mnt/srcds/Strata-wt-x",
                                 "source_worktree_head": "0" * 40}
    _, summary, _, _, _ = offline_single_arm(
        "single_arm_provenance_record", [env_arg], proc_env={**proc_on, workspace_key: "33554432"})
    ev = json.loads((env_mod.OUT / "helper_mt_min_cpu0/records/evidence.json").read_text())
    env_mod.BINARY_PROVENANCE = kept
    check("B19_binary_provenance_in_evidence_and_attempt",
          ev["binary_provenance"]["engine_sha256"] == "e" * 64
          and ev["binary_provenance"]["pin_dir"] == "/pin"
          and vout(summary)["attempts"][0]["binary_provenance"]["source_worktree_head"] == "0" * 40
          and vout(summary)["status"] == "diagnostic_complete")

    # B21: the pack table that decides the expected layers is pinned by sha.
    pin_mod = load(RUNNERS[r], "b21_pack_pin")
    real_table = pin_mod.PACK_TABLE
    real_sha = pin_mod.PACK_TABLE_SHA256
    pin_dir = scratch("b21_pack_pin")
    fake_table = pin_dir / "native_experts.txt"
    fake_table.write_text(real_table.read_text())
    pin_mod.PACK_TABLE = fake_table
    copied_ok = pin_mod.step2_expected_trace_layers() == load(
        RUNNERS[r], "b21_pack_pin_ref").step2_expected_trace_layers()
    fake_table.write_text(real_table.read_text() + "48\n")
    wrong_error = None
    try:
        pin_mod.step2_expected_trace_layers()
    except ValueError as e:
        wrong_error = str(e)
    missing_error = None
    fake_table.unlink()
    try:
        pin_mod.step2_expected_trace_layers()
    except (OSError, ValueError) as e:
        missing_error = type(e).__name__
    check("B21_pack_table_pinned_by_sha",
          real_sha == "313b7a0e4adfdc49d5a3272a9a2c7bf3ac7aa7fa0fa7d055f3bd9b7fb2c5ee97"
          and pin_mod.sha256_file(real_table) == real_sha
          and copied_ok
          and wrong_error is not None and "!= pinned" in wrong_error
          and missing_error in ("FileNotFoundError", "ValueError"))

    # A restore error keeps the same 2000-character bound as the output tails.
    bound_mod = load(RUNNERS[r], "b20_restore_error")
    bound_mod.OUT = scratch("b20_restore_error")

    def long_restore_failure():
        raise RuntimeError("x" * 5000)

    bound_mod.restore_after_drain = long_restore_failure
    bound_summary = {}
    bound_error = None
    try:
        bound_mod.restore_with_summary(bound_summary)
    except RuntimeError as e:
        bound_error = e
    check("B20_restore_error_bounded_to_2000_chars",
          bound_error is not None
          and bound_summary["status"] == "restore_error"
          and len(bound_summary["restore"]["error"]) == 2000
          and bound_summary["restore"]["error"].startswith("RuntimeError: ")
          and "restore_ok" not in bound_summary)

    if SCOPE == "B":
        for d in SCRATCH_ROOT.glob("scratch_retry_*"):
            shutil.rmtree(d, ignore_errors=True)
        print(f"TOTAL {len(results)} checks, {sum(1 for _, o in results if o)} passed, "
              f"{sum(1 for _, o in results if not o)} failed")
        sys.exit(0 if all(o for _, o in results) else 1)

for runner in V_RUNNERS:
    r = runner

    summary, c = run_case(r, "v1", scenario_v1())
    v = vout(summary)
    check(f"V1_{r}_pass_one_attempt", v["status"] == "pass"
          and len(v["attempts"]) == 1 and v["retries_used"] == 0
          and v["burns"] == 0 and c["boot"] == 1 and c["restore"] == 1)

    sc = dict(scenario_v1(), boot_seq=["port", "ok"], legs=[LEGS_CRASH, LEGS_OK])
    summary, c = run_case(r, "v2", sc)
    v = vout(summary)
    atts = att_summary(v)
    check(f"V2_{r}_burn_crash_pass", v["status"] == "pass"
          and len(v["attempts"]) == 3
          and atts[0]["real_attempt"] is False
          and atts[1]["fail_class"] == "transient_engine_crash"
          and atts[2]["retry_of"] == {"attempt": 1, "fail_class": "transient_engine_crash"}
          and v["burns"] == 1 and v["retries_used"] == 1)

    sc = dict(scenario_v1(), legs=[LEGS_CRASH, LEGS_CRASH])
    summary, c = run_case(r, "v3", sc)
    v = vout(summary)
    check(f"V3_{r}_crash_crash_lost", v["status"] == "lost"
          and len(v["attempts"]) == 2
          and v["lost_cause"]["fail_class"] == "transient_engine_crash")

    sc = dict(scenario_v1(), capture=True, boot_seq=["port", "ok"],
              evidence_seq=[False, True], legs=[LEGS_OK, LEGS_OK])
    summary, c = run_case(r, "v4", sc)
    v = vout(summary)
    check(f"V4_{r}_burn_evidence_clean", v["status"] in ("pass", "diagnostic_complete")
          and len(v["attempts"]) == 3
          and att_summary(v)[1]["fail_class"] == "invalid_evidence")

    sc = dict(scenario_v1(), gate=False)
    summary, c = run_case(r, "v5", sc)
    v = vout(summary)
    check(f"V5_{r}_mismatch_single_attempt", v["status"] == "completed_mismatch"
          and len(v["attempts"]) == 1)

    sc = dict(scenario_v1(), boot_seq=["port", "ok"])
    summary, c = run_case(r, "v6a", sc)
    sc2 = dict(scenario_v1(),
               boot="bootfail:identity gate: STRATA_IQ_MT_MIN readback mismatch",
               legs=[LEGS_OK, LEGS_OK])
    summary2, c2 = run_case(r, "v6b", sc2)
    v6a, v6b = vout(summary), vout(summary2)
    check(f"V6_{r}_lost_replay_bucket_only",
          att_summary(v6a)[0]["real_attempt"] is False and v6a["status"] == "pass"
          and v6b["status"] == "lost"
          and att_summary(v6b)[0]["fail_class"] == "deterministic_config_or_gate"
          and v6b["lost_cause"]["fail_class"] == "deterministic_config_or_gate"
          and v6b["retries_used"] == 1 and v6b["burns"] == 0)

    sc = dict(scenario_v1(),
              boot="bootfail:health timeout: timeout; tail: ... No such file or directory")
    summary, c = run_case(r, "v7a", sc)
    v = vout(summary)
    check(f"V7a_{r}_path_config", v["status"] == "lost"
          and att_summary(v)[0]["fail_class"] == "deterministic_path_or_config"
          and v["lost_cause"]["fail_class"] == "deterministic_path_or_config")

    sc = dict(scenario_v1(),
              boot="bootfail:health timeout: timeout; tail: HW Exception by GPU 0")
    summary, c = run_case(r, "v7b", sc)
    v = vout(summary)
    check(f"V7b_{r}_gpu_transient",
          att_summary(v)[0]["fail_class"] == "transient_boot_launch"
          and v["lost_cause"]["fail_class"] == "transient_boot_launch")

    sc = dict(scenario_v1(), boot="bootfail:health timeout: timeout; tail: ")
    summary, c = run_case(r, "v7c", sc)
    v = vout(summary)
    check(f"V7c_{r}_unknown_transient",
          att_summary(v)[0]["fail_class"] == "infra_unknown")

    sc = dict(scenario_v1(), boot="bootfail:engine pid not found")
    summary, c = run_case(r, "v8", sc)
    v = vout(summary)
    check(f"V8_{r}_pid_not_found_transient",
          att_summary(v)[0]["fail_class"] == "infra_unknown")

    sc = dict(scenario_v1(), boot_seq=["exception", "ok"], legs=[LEGS_OK, LEGS_OK])
    summary, c = run_case(r, "v9", sc)
    v = vout(summary)
    check(f"V9_{r}_unexpected_exception_retried", v["status"] == "pass"
          and len(v["attempts"]) == 2
          and att_summary(v)[0]["fail_class"] == "infra_unknown")

    sc = dict(scenario_v1(), stop_stack_rc=1, legs=[LEGS_CRASH])
    summary, c = run_case(r, "v10", sc)
    v = vout(summary)
    check(f"V10_{r}_drain_failed_no_boot", v["status"] == "lost"
          and v["lost_cause"]["fail_class"] == "infra_drain_failed"
          and c["boot"] == 1 and c["restore"] == 1 and c["stop"] == 3)

    sc = dict(scenario_v1(), boot="port")
    summary, c = run_case(r, "v11", sc)
    v = vout(summary)
    check(f"V11_{r}_burn_burn_lost", v["status"] == "lost"
          and len(v["attempts"]) == 2 and c["boot"] == 0
          and v["lost_cause"]["fail_class"] == "port_occupied_burn")

    sc = dict(scenario_v1(), boot_seq=["port", "ok", "port"], legs=[LEGS_CRASH])
    summary, c = run_case(r, "v11b", sc)
    v = vout(summary)
    check(f"V11b_{r}_burn_real_failure_burn_lost", v["status"] == "lost"
          and len(v["attempts"]) == 3
          and att_summary(v)[0]["real_attempt"] is False
          and att_summary(v)[1]["fail_class"] == "transient_engine_crash"
          and att_summary(v)[2]["fail_class"] == "port_occupied_burn"
          and v["lost_cause"]["fail_class"] == "port_occupied_burn"
          and v["burns"] == 1 and v["retries_used"] == 1
          and c["boot"] == 1 and c["restore"] == 1)

    sc = dict(scenario_v1(), capture=True, boot_seq=["port", "ok"],
              evidence_seq=[True, False], legs=[LEGS_CRASH, LEGS_OK, LEGS_OK])
    summary, c = run_case(r, "v12", sc, lost_reruns=0)
    v = vout(summary)
    real = [a for a in v["attempts"] if a.get("real_attempt")]
    check(f"V12_{r}_lost_reruns_0", len(real) == 2 and v["status"] == "lost"
          and v["retries_used"] == 1 and v["burns"] == 1
          and v["lost_cause"]["fail_class"] == "invalid_evidence")

    sc = dict(scenario_v1(), stop_file_after_leg=True, legs=[LEGS_CRASH, LEGS_OK])
    summary, c = run_case(r, "v13", sc)
    check(f"V13_{r}_stop_before_retry", summary.get("status") == "stopped"
          and len(summary.get("variants", [])) == 1
          and summary["variants"][0].get("status") == "stopped"
          and c["restore"] == 1)

    sc = dict(scenario_v1(), legs=[LEGS_TIMEOUT60, LEGS_OK])
    summary, c = run_case(r, "v14", sc)
    v = vout(summary)
    restore_src = inspect.getsource(c["mod"].restore)
    check(f"V14_{r}_timeout60_transient",
          att_summary(v)[0]["fail_class"] == "leg_timeout"
          and v["status"] == "pass" and c["http"] == 0
          and "http_post_chat" not in restore_src)

    sc = dict(scenario_v1(), capture=True,
              boot_seq=["bootfail:identity gate: X",
                        "bootfail:health timeout: tail: HW Exception by GPU 1", "ok"],
              evidence_seq=[False], legs=[LEGS_OK, LEGS_OK, LEGS_OK])
    summary, c = run_case(r, "v15", sc)
    v = vout(summary)
    real = [a for a in v["attempts"] if a.get("real_attempt")]
    classes = att_summary(v)
    check(f"V15_{r}_three_real_attempts", len(real) == 3 and v["status"] == "lost"
          and classes[0]["fail_class"] == "deterministic_config_or_gate"
          and classes[1]["fail_class"] == "transient_boot_launch"
          and classes[2]["fail_class"] == "invalid_evidence"
          and v["lost_cause"]["fail_class"] == "invalid_evidence")

for runner in V_RUNNERS:
    path = RUNNERS[runner]
    src = path.read_text()
    harness_src = Path(__file__).read_text()
    pat_a = "pge" + "rep"
    pat_b = "pki" + "ll"
    check(f"V16_{runner}_no_pattern_kills",
          pat_a not in src and pat_b not in src
          and pat_a not in harness_src and pat_b not in harness_src)

for runner in V_RUNNERS:
    summary, c = run_case(runner, "v17", scenario_v1())
    patched_v = vout(summary)
    pre_path = PRE / RUNNERS[runner].name
    mod = load(pre_path, f"v17pre_{runner}")
    counters = {"boot": 0, "boot_i": 0, "legs": 0, "restore": 0, "stop": 0, "http": 0}
    out = scratch(f"v17pre_{runner}")
    install(mod, scenario_v1(), out, counters)
    if runner == "boundary":
        args = Namespace(drafting="on", lost_reruns=1, variants="helper_mt_min_cpu0")
    else:
        args = Namespace(lost_reruns=1)
    mod.run_ladder(args)
    vj = out / "ladder_verdict.json"
    pre_summary = json.loads(vj.read_text())
    pre_v = vout(pre_summary)
    check(f"V17_{runner}_verdict_fields_identical",
          strip_known(patched_v) == strip_known(pre_v)
          and patched_v["status"] == pre_v["status"] == "pass")

START_ANCHOR = "GPU_MARKERS = ("
END_ANCHOR = "    write_failure_json(adir, att, records)\n    return True\n"

def retry_helper_block(src: str) -> str:
    start = src.index(START_ANCHOR)
    end = src.index(END_ANCHOR, start) + len(END_ANCHOR)
    return src[start:end]

blocks = {name: retry_helper_block(RUNNERS[name].read_text())
          for name in ("boundary", "draft_on", "part3d")}
helper_block = (W / "retry_spec_helper_block.txt").read_text()
check("V18_retry_helper_block_byte_identical_across_runners",
      blocks["boundary"] == blocks["draft_on"] == blocks["part3d"]
      and 'if outcome["burns"] > 0:' in blocks["boundary"]
      and all(b == helper_block for b in blocks.values()))

# =====================================================================
# THE TIMED SPEED ARM'S THREE BLOCKERS, EXERCISED THROUGH THE RUNNER.
# =====================================================================
# These drive the runner's own run_variant/run_ladder/prepare through the file's
# existing stubs.  Nothing live is reached: load() installs a subprocess whose run
# raises, so any lifecycle call would surface as a hard failure rather than a pass.

# BLOCKER 1: ONE MEASUREMENT AT --lost-reruns 0, ON EVERY FAILURE CLASS.
# The same three failures that used to buy a retry.  Each must end after exactly
# one attempt, save the failure, and say why no second attempt happened.
sc_t = dict(scenario_v1(), boot_seq=["bootfail:health timeout"])
mod_t, out_t, sum_t, cnt_t, err_t, _ = speed_case("speed_noretry_transient", sc_t)
v_t = sum_t["variants"][0]
check("X1_speed_arm_transient_failure_takes_no_second_attempt",
      err_t is None and v_t["status"] == "lost" and len(v_t["attempts"]) == 1
      and cnt_t["boot_i"] == 1 and v_t.get("retry_disabled") is True
      and (out_t / mod_t.FASTEST_ARM / "records/failure.json").exists())

sc_e = dict(scenario_v1(), evidence=False)
mod_e, out_e, sum_e, cnt_e, err_e, _ = speed_case("speed_noretry_evidence", sc_e)
v_e = sum_e["variants"][0]
check("X2_speed_arm_evidence_failure_takes_no_second_attempt",
      err_e is None and v_e["status"] == "lost" and len(v_e["attempts"]) == 1
      and v_e["attempts"][0]["status"] == "invalid_evidence"
      and cnt_e["boot_i"] == 1
      and (out_e / mod_e.FASTEST_ARM / "records/failure.json").exists())


def break_payload(m):
    def boom(adir, variant=None):
        raise m.LegInvalid("payload sha deadbeef != frozen value")
    m.run_legs = boom


mod_l, out_l, sum_l, cnt_l, err_l, _ = speed_case("speed_noretry_replay", scenario_v1(),
                                                 patch=break_payload)
v_l = sum_l["variants"][0]
check("X3_speed_arm_lost_replay_failure_takes_no_second_attempt",
      err_l is None and v_l["status"] == "lost" and len(v_l["attempts"]) == 1
      and v_l["attempts"][0]["fail_class"] == "deterministic_data"
      and cnt_l["boot_i"] == 1
      and (out_l / mod_l.FASTEST_ARM / "records/failure.json").exists())

# LEGACY ARMS KEEP THEIR RETRIES: the identical transient failure on the arm this
# window normally runs still buys its one transient retry, so the speed rule did
# not quietly become a general one.
mod_g, _, sum_g, cnt_g, err_g, _ = speed_case(
    "legacy_still_retries", dict(scenario_v1(), boot_seq=["bootfail:health timeout"]),
    lost_reruns=1, variant="helper_mt_min_cpu0")
v_g = sum_g["variants"][0]
check("X4_legacy_arm_still_takes_its_transient_retry",
      err_g is None and len(v_g["attempts"]) == 2 and cnt_g["boot_i"] == 2
      and not v_g.get("retry_disabled"))

# BLOCKER 1b: THE RESTORE PATH.  On both success and failure the stack is stopped
# BEFORE the sanctioned launcher is invoked, the refusal is recorded when the stack
# will not drain, and a restore failure never replays a measurement.
mod_s, out_s, sum_s, cnt_s, err_s, ord_s = speed_case("speed_restore_success",
                                                      scenario_v1())
check("X5_speed_arm_drains_before_restore_on_success",
      err_s is None and ord_s[:1] == ["stop"] and ord_s[-1] == "restore"
      and all(o == "stop" for o in ord_s[:-1])
      and sum_s.get("restore_ok") is True and cnt_s["legs"] == 1)

mod_f, out_f, sum_f, cnt_f, err_f, ord_f = speed_case("speed_restore_failure",
                                                      dict(scenario_v1(), legs=[LEGS_CRASH]))
check("X6_speed_arm_drains_before_restore_on_measurement_failure",
      err_f is None and sum_f["variants"][0]["status"] == "lost"
      and ord_f[:1] == ["stop"] and ord_f[-1] == "restore"
      and all(o == "stop" for o in ord_f[:-1])
      and sum_f.get("restore_ok") is True)

mod_r, out_r, sum_r, cnt_r, err_r, ord_r = speed_case(
    "speed_restore_refused", dict(scenario_v1(), stop_stack_rc=1), real_restore=True)
restore_record = json.loads((out_r / "records/restore.json").read_text())
check("X7_speed_arm_records_drain_refusal_and_never_launches",
      isinstance(err_r, mod_r.RestoreRefused)
      and restore_record.get("status") == "refused_undrained"
      and restore_record.get("drain") is False
      and sum_r.get("status") == "restore_refused"
      and sum_r.get("restore", {}).get("failed_check") == "stop_all"
      and ord_r[-1] == "restore" and all(o == "stop" for o in ord_r[:-1])
      and cnt_r["legs"] == 1
      and len(sum_r["variants"][0]["attempts"]) == 1)

# BLOCKER 2: THE STAGED BYTES ARE PINNED BEFORE ANY LIFECYCLE ACTION.
# A wrong or missing engine or helper must refuse in prepare(), before stop-all,
# boot, drain or restore.  The two long-standing messages are unchanged.
def pin_case(tag, target, mode):
    mod = load(RUNNERS["boundary"], tag)
    out = scratch(tag)
    mod.OUT = out
    mod.KNOWN_VARIANTS = ()
    mod.shutil = types.SimpleNamespace(copytree=lambda *a, **k: None)
    victim = {"engine": mod.ENGINE, "rocblas": mod.ROCBLAS, "helper": mod.HELPER}[target]
    real_sha = mod.sha256_file

    def fake_sha(path):
        if Path(path) == Path(victim):
            if mode == "missing":
                raise FileNotFoundError(2, "No such file or directory", str(path))
            return "0" * 64
        return real_sha(path)

    mod.sha256_file = fake_sha
    error = None
    try:
        mod.prepare(Namespace(drafting="on"))
    except RuntimeError as e:
        error = str(e)
    return mod, out, error


check("X8_staged_helper_is_the_launchers_own_path",
      Path(BOUNDARY_SAMPLING.HELPER)
      == Path(BOUNDARY_SAMPLING.ENGINE.parents[1] / BOUNDARY_SAMPLING.HELPER_REL))

for tag, target, mode, expect in (
    ("pin_engine_wrong", "engine", "wrong", "window engine sha mismatch"),
    ("pin_rocblas_wrong", "rocblas", "wrong", "custom rocblas sha mismatch"),
    ("pin_helper_wrong", "helper", "wrong", "staged expert helper sha mismatch"),
    ("pin_helper_missing", "helper", "missing", "staged helper unreadable"),
):
    mod_p, out_p, err_p = pin_case(tag, target, mode)
    refusal = out_p / "records/prepare_refusal.json"
    problems = json.loads(refusal.read_text())["problems"] if refusal.exists() else []
    check(f"X9_prepare_refuses_{target}_{mode}_before_lifecycle",
          err_p is not None and expect in err_p
          and any(p.get("file") == target for p in problems)
          and not (out_p / "logs").exists()
          and not (out_p / "records/restore.json").exists())

# =====================================================================
# THE REAL BOOT DECISION, DRIVEN OFFLINE ON THE FAILED WINDOW'S OWN EVIDENCE.
# =====================================================================
# boot() is called for real.  Only I/O is mocked: the launcher spawn, the health
# probe, /proc/<pid>/environ and /proc/<pid>/maps, the two health/sha reads it makes
# of the pinned files, and the server-log parse that yields the sampling echo.  The
# engine log, the boot marker grep output, the started line and the recorded
# sampling echo are the FAILED window's own artifacts
# (speed_five_warm_legs_d995df88_lost_reruns_zero_20261216), copied in verbatim, so
# nothing here is a fabricated live result.  Gap, stated: the marker text and the
# sampling echo are replayed from that run's records rather than re-derived from a
# live engine, so this proves the DECISION PATH, not a live boot.
OLD_PAIR = ["STRATA_POOL_SCAN_RESIST != 0", "STRATA_PREFILL_ATOMICS != not_allowed"]

# SB0: THE NEGATIVE TRUTH, READ FROM THE FAILED WINDOW'S OWN SAVED RECORD.
# This is not an assertion about what the defect was remembered to do: it is the
# boot_identity.json the real run wrote, and it carries exactly these two problems
# and nothing else, with the speed arm's own startup proofs already green.  That is
# what "the old digest failed" means concretely, and it is the state SB1 must no
# longer reproduce.
check("SB0_failed_window_record_carries_exactly_the_two_old_tuple_reasons",
      sorted(SPEED_BOOT_RECORD["problems"]) == sorted(OLD_PAIR)
      and SPEED_BOOT_RECORD["variant_gates"] == []
      and SPEED_BOOT_RECORD["started_lines"] != []
      and SPEED_BOOT_RECORD["speed_startup_gates"][
          "sampling_echo_matches_recorded_defaults"] is True)

# SB1: THE EXACT FAILURE THAT STOPPED THE WINDOW.  The saved fastest tuple must boot
# with NO problems.  On the pre-fix runner this check failed with exactly OLD_PAIR
# (SB0 is that record); a correct fix makes boot() reach the speed arm's own gates.
sp_problems, sp_identity = boot_decision("boot_speed_valid", "fastest_looped_speed",
                                        speed_boot_env())
check("SB1_speed_arm_boots_on_its_own_saved_tuple",
      sp_problems == [] and sp_identity.get("env", {}).get("STRATA_POOL_SCAN_RESIST") == "1"
      and sp_identity.get("env", {}).get("STRATA_PREFILL_ATOMICS") is None)

# B2: the legacy tuple is untouched: 0 / not_allowed still boots for a legacy variant.
lg_problems, _ = boot_decision("boot_legacy_valid", "helper_mt_min_cpu0", legacy_boot_env())
check("SB2_legacy_variant_still_boots_on_scan_off_tuple", lg_problems == [])

# B3: and the legacy gate still REFUSES the fastest tuple, so nothing was loosened
# for legacy arms by making the speed arm read its own tuple.
lg_bad = {**legacy_boot_env(), "STRATA_POOL_SCAN_RESIST": "1"}
lg_bad.pop("STRATA_PREFILL_ATOMICS")
lg_bad_problems, _ = boot_decision("boot_legacy_wrong_tuple", "helper_mt_min_cpu0", lg_bad)
check("SB3_legacy_variant_still_refuses_the_scan_on_tuple", lg_bad_problems == OLD_PAIR)

# B4: wrong intended environment on the speed arm is refused, each key named.
for tag, override, needle in (
    ("boot_speed_scan_zero", {"STRATA_POOL_SCAN_RESIST": "0"}, "STRATA_POOL_SCAN_RESIST"),
    ("boot_speed_cpu_share_zero", {"STRATA_PREFILL_CPU_SHARE": "0"}, "STRATA_PREFILL_CPU_SHARE"),
    ("boot_speed_helper_off", {"STRATA_PREFILL_HELPER": "0"}, "STRATA_PREFILL_HELPER"),
):
    probs, _ = boot_decision(tag, "fastest_looped_speed", {**speed_boot_env(), **override})
    check(f"SB4_speed_arm_refuses_{tag.split('_', 2)[2]}",
          probs != [] and any(needle in p for p in probs))

# B5: the two required-absent keys are refused when PRESENT — including the
# present-but-empty form, which is a value in the engine's environ, not absence.
for tag, key, value in (
    ("boot_speed_atomics_present", "STRATA_PREFILL_ATOMICS", "not_allowed"),
    ("boot_speed_atomics_empty", "STRATA_PREFILL_ATOMICS", ""),
    ("boot_speed_mt_min_present", "STRATA_IQ_MT_MIN", "1"),
    ("boot_speed_mt_min_empty", "STRATA_IQ_MT_MIN", ""),
):
    probs, _ = boot_decision(tag, "fastest_looped_speed", {**speed_boot_env(), key: value})
    check(f"SB5_speed_arm_refuses_present_{key.lower()}_{len(value)}",
          probs != [] and any(key in p for p in probs)
          and not any(p in OLD_PAIR for p in probs))

# B6: a MISSING intended key is refused too: absence is only right for the two keys
# the basis does not declare.
for key in ("STRATA_POOL_SCAN_RESIST", "STRATA_PREFILL_CPU_SHARE", "STRATA_PREFILL_HELPER"):
    env = speed_boot_env()
    env.pop(key)
    probs, _ = boot_decision(f"boot_speed_missing_{key.lower()}", "fastest_looped_speed", env)
    check(f"SB6_speed_arm_refuses_missing_{key.lower()}",
          probs != [] and any(key in p for p in probs))


# B7: TOP-LEVEL STATUS IS FAITHFUL TO A LOST, ZERO-LEG ATTEMPT.
# The verdict must NOT read measurement_complete.  Asserted independently of restore
# success, and legacy status contracts are asserted unchanged beside it.
_, r_out, r_summary, r_counts, r_err, _ = speed_case(
    "status_lost_zero_legs", dict(scenario_v1(), boot_seq=["bootfail:health timeout"]))
r_status = json.loads((r_out / "ladder_status.json").read_text())
r_verdict = json.loads((r_out / "ladder_verdict.json").read_text())
check("ST1_lost_zero_leg_attempt_is_not_reported_as_measurement_complete",
      r_err is None and r_counts["legs"] == 0
      and r_summary["variants"][0]["status"] == "lost"
      and len(r_summary["variants"][0]["attempts"]) == 1
      and r_status.get("status") != "measurement_complete"
      and r_status.get("measurement_status") != "measurement_complete"
      and r_verdict.get("measurement_status") != "measurement_complete"
      and r_verdict.get("measurement_status") == r_status.get("measurement_status"))

# B8: the same faithful status survives a RESTORE FAILURE, so it is not a side
# effect of restoring: the refusal and the measurement verdict are both recorded.
f_mod, f_out, f_summary, f_counts, f_err, _ = speed_case(
    "status_lost_restore_refused",
    dict(scenario_v1(), boot_seq=["bootfail:health timeout"], stop_stack_rc=1),
    real_restore=True)
f_verdict = json.loads((f_out / "ladder_verdict.json").read_text())
check("ST2_faithful_status_survives_restore_refusal",
      isinstance(f_err, f_mod.RestoreRefused)
      and f_counts["legs"] == 0
      and f_verdict.get("measurement_status") != "measurement_complete"
      and f_verdict.get("measurement_status") == r_verdict.get("measurement_status")
      and f_verdict.get("status") == "restore_refused")

# ST3: THE LEGACY STATUS CONTRACT IS UNCHANGED, ASSERTED AS IT ACTUALLY IS.
# Probed, not assumed: the legacy plain path writes ladder_status.json WITHOUT any
# status or measurement_status key at all (the capture branch is the one that adds
# them), so the contract to preserve is the ABSENCE of those keys, together with the
# legacy retry still taking its second attempt.  Asserting a label here would have
# been my invention; this asserts what the bytes say.
_, l_out, l_summary, l_counts, l_err, _ = speed_case(
    "status_legacy_unchanged", dict(scenario_v1(), boot_seq=["bootfail:health timeout"]),
    lost_reruns=1, variant="helper_mt_min_cpu0")
l_status = json.loads((l_out / "ladder_status.json").read_text())
l_verdict = json.loads((l_out / "ladder_verdict.json").read_text())
check("ST3_legacy_status_contract_unchanged_no_status_keys",
      l_err is None and l_summary["variants"][0]["status"] == "lost"
      and len(l_summary["variants"][0]["attempts"]) == 2
      and "status" not in l_status and "measurement_status" not in l_status
      and "status" not in l_verdict and "measurement_status" not in l_verdict)

# =====================================================================
# THE EARLY-NATURAL-EOS WAIVER, DRIVEN THROUGH THE REAL SPEED CONSUMER.
# =====================================================================
# A speed leg that ends by itself under the cap has no draft round to count, so the
# two positive draft gates are false by construction.  The waiver lifts EXACTLY those
# two keys, for that case only.  Every case below runs run_variant's FASTEST_ARM
# branch for real: the judge is replaced by one that writes the leg token files and
# calls the runner's OWN leg_evidence, so the gates and the decision are the shipped
# ones and nothing here re-implements them.

# 1. 0 of 0, exact stop, last id EOS: the leg is kept and the waiver is recorded.
mod_e1, out_e1, v_e1, att_e1, err_e1 = eos_verdict(
    "eos_stop_0_of_0", [eos_leg(n, ALL_OK_EOS[n]) for n in HARNESS_LEGS], ALL_OK_EOS)
check("E1_early_eos_0_of_0_keeps_the_leg_and_records_the_waiver",
      err_e1 is None and v_e1["status"] == "pass"
      and att_e1.get("early_natural_eos", {}).get("warmup", {}).get("ok") is True
      and att_e1.get("draft_gates_waived_for_early_eos") == sorted(HARNESS_LEGS)
      and not att_e1.get("invalid_evidence"))

# 2. Both end tokens in the pinned engine's set are accepted; the second one too.
ok_248044 = {n: eos_ids_for(248044) for n in HARNESS_LEGS}
mod_e2, out_e2, v_e2, att_e2, err_e2 = eos_verdict(
    "eos_stop_endoftext", [eos_leg(n, ok_248044[n]) for n in HARNESS_LEGS], ok_248044)
check("E2_both_pinned_eos_ids_are_accepted_248044_and_248046",
      err_e2 is None and v_e2["status"] == "pass"
      and att_e2["early_natural_eos"]["warmup"]["last_token_id"] == 248044
      and all(g["ok"] for g in att_e2["early_natural_eos"].values()))

# 3. 0 accepted with positive offers: the same early end, still kept.
offers = {n: eos_ids_for(248046) for n in HARNESS_LEGS}
mod_e3, out_e3, v_e3, att_e3, err_e3 = eos_verdict(
    "eos_stop_accepted0_offers3",
    [eos_leg(n, offers[n], drafts=(0, 3)) for n in HARNESS_LEGS], offers)
check("E3_early_eos_zero_accepted_with_positive_offers_is_kept",
      err_e3 is None and v_e3["status"] == "pass"
      and att_e3["early_natural_eos"]["warmup"]["ok"] is True)

# 4. A stop that is NOT a natural end (last id outside the set) is still refused.
non_eos = {n: eos_ids_for(1234) for n in HARNESS_LEGS}
mod_e4, out_e4, v_e4, att_e4, err_e4 = eos_verdict(
    "eos_stop_non_eos_last", [eos_leg(n, non_eos[n]) for n in HARNESS_LEGS], non_eos)
check("E4_stop_with_a_non_eos_last_id_does_not_bypass_the_draft_gates",
      err_e4 is None and v_e4["status"] == "lost"
      and att_e4.get("status") == "invalid_evidence"
      and sorted(set(att_e4.get("invalid_evidence") or [])) ==
          sorted(f"{n}:{k}" for n in HARNESS_LEGS
                 for k in ("drafts_accepted_gt0", "drafts_offered_gt0"))
      and att_e4.get("draft_gates_waived_for_early_eos") == []
      and att_e4["early_natural_eos"]["warmup"]["last_token_is_eos"] is False)

# 5. Corrupt token evidence: the saved file no longer matches the record's sha.
mod_e5, out_e5, v_e5, att_e5, err_e5 = eos_verdict(
    "eos_corrupt_tokens", [eos_leg(n, ALL_OK_EOS[n]) for n in HARNESS_LEGS], ALL_OK_EOS,
    corrupt=tuple(HARNESS_LEGS))
check("E5_corrupt_token_evidence_does_not_bypass_the_draft_gates",
      err_e5 is None and v_e5["status"] == "lost"
      and att_e5.get("status") == "invalid_evidence"
      and att_e5["early_natural_eos"]["warmup"]["token_hash_saved_matches"] is False
      and att_e5["early_natural_eos"]["warmup"]["ok"] is False
      and att_e5.get("draft_gates_waived_for_early_eos") == []
      and all(x.endswith(":token_hash_saved_matches")
              or x.endswith(":drafts_counts_valid")
              or x.endswith(":drafts_offered_gt0")
              or x.endswith(":drafts_accepted_gt0")
              for x in att_e5["invalid_evidence"]))

# 6. Missing token vector entirely: refused, and the proof says why.
mod_e6, out_e6, v_e6, att_e6, err_e6 = eos_verdict(
    "eos_missing_tokens", [eos_leg(n, ALL_OK_EOS[n]) for n in HARNESS_LEGS], ALL_OK_EOS,
    drop=tuple(HARNESS_LEGS))
check("E6_missing_token_vector_does_not_bypass_the_draft_gates",
      err_e6 is None and v_e6["status"] == "lost"
      and att_e6["early_natural_eos"]["warmup"]["ok"] is False
      and att_e6["early_natural_eos"]["warmup"]["last_token_id"] is None)

# 7. A request that sent a "stop" field ended from outside, so it is refused.
stop_body = {n: eos_ids_for(248046) for n in HARNESS_LEGS}
mod_e7, out_e7, v_e7, att_e7, err_e7 = eos_verdict(
    "eos_stop_field", [eos_leg(n, stop_body[n], body_fields=[
        "model", "messages", "max_tokens", "temperature", "stream",
        "chat_template_kwargs", "stop"]) for n in HARNESS_LEGS], stop_body)
check("E7_stop_body_field_does_not_bypass_the_draft_gates",
      err_e7 is None and v_e7["status"] == "lost"
      and att_e7["early_natural_eos"]["warmup"]["no_stop_in_sent_request"] is False
      and att_e7["early_natural_eos"]["warmup"]["ok"] is False)

# 8. Capped at the sent cap with 0 of 0: an end AT the cap is not an early end.
capped = {n: eos_ids_for(248046, n=3600) for n in HARNESS_LEGS}
mod_e8, out_e8, v_e8, att_e8, err_e8 = eos_verdict(
    "eos_capped_0_of_0", [eos_leg(n, capped[n]) for n in HARNESS_LEGS], capped)
check("E8_capped_zero_of_zero_does_not_bypass_the_draft_gates",
      err_e8 is None and v_e8["status"] == "lost"
      and att_e8["early_natural_eos"]["warmup"]["count_below_sent_cap"] is False
      and att_e8["early_natural_eos"]["warmup"]["ok"] is False)

# 9. A serve line with no draft clause at all: counts invalid, never waived.
mod_e9, out_e9, v_e9, att_e9, err_e9 = eos_verdict(
    "eos_missing_draft_clause",
    [eos_leg(n, ALL_OK_EOS[n], drafts=None) for n in HARNESS_LEGS], ALL_OK_EOS)
check("E9_missing_draft_clause_does_not_bypass_the_draft_gates",
      err_e9 is None and v_e9["status"] == "lost"
      and att_e9.get("draft_gates_waived_for_early_eos") == []
      and any(x.endswith(":drafts_counts_valid") for x in att_e9["invalid_evidence"]))

# 10. Accepted greater than offered: impossible telemetry is never waived.
mod_e10, out_e10, v_e10, att_e10, err_e10 = eos_verdict(
    "eos_accepted_gt_offered",
    [eos_leg(n, ALL_OK_EOS[n], drafts=(3, 1)) for n in HARNESS_LEGS], ALL_OK_EOS)
check("E10_accepted_greater_than_offered_is_never_waived",
      err_e10 is None and v_e10["status"] == "lost"
      and att_e10.get("draft_gates_waived_for_early_eos") == []
      and any(x.endswith(":drafts_counts_valid") for x in att_e10["invalid_evidence"]))

# 11. A normal capped leg with positive drafts and no early end is unchanged.
pos = {n: eos_ids_for(1234) for n in HARNESS_LEGS}
mod_e11, out_e11, v_e11, att_e11, err_e11 = eos_verdict(
    "eos_normal_positive_leg",
    [eos_leg(n, pos[n], finish="length", drafts=(5, 7)) for n in HARNESS_LEGS], pos)
check("E11_normal_positive_capped_leg_still_passes_unchanged",
      err_e11 is None and v_e11["status"] == "pass"
      and att_e11.get("draft_gates_waived_for_early_eos") == []
      and all(g["ok"] is False for g in att_e11["early_natural_eos"].values()))

# 12. The waiver list and the legacy draft-off branch are intact in source.
eos_src = RUNNERS["boundary"].read_text()
check("E12_waiver_is_scoped_and_the_legacy_draft_off_check_is_intact",
      'DRAFT_POSITIVE_GATES = ("drafts_offered_gt0", "drafts_accepted_gt0")' in eos_src
      and 'ENGINE_EOS_IDS = (248044, 248046)' in eos_src
      and 'drafts accepted 0 of 0' in eos_src
      and 'g["drafts_counts_valid"] = 0 <= accepted <= offered' in eos_src
      and eos_src.count("DRAFT_POSITIVE_GATES") == 3)

for d in SCRATCH_ROOT.glob("scratch_retry_*"):
    shutil.rmtree(d, ignore_errors=True)

print(f"TOTAL {len(results)} checks, {sum(1 for _, o in results if o)} passed, "
      f"{sum(1 for _, o in results if not o)} failed")
sys.exit(0 if all(o for _, o in results) else 1)
