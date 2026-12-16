from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path("/mnt/srcds/Strata")
LADDER = ROOT / "run/pp-opt-warm-temp0-20261214/window3"
FROZEN = ROOT / "run/pp-opt-isolated-20261212"
FROZEN_RUN = FROZEN / "runs/part3b_b_scan_policy_off_2_retry"
LAUNCHER = ROOT / "launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh"
STOP_ALL = ROOT / "stop-all.sh"
ENGINE = Path("/mnt/srcds/Strata-wt-stack-s123-r2/build-stage-bin/rpcw-hip/strata")
ENGINE_SHA = "d995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2"
PROD_ENGINE = ROOT / "run/candidate-pin-20261210-elide-devbuf/rpcw-hip/strata"
PROD_ENGINE_SHA = "54af717a24a0353758252c25ff43c5555fff05c26062f84daae73875f8cd8126"
ROCBLAS = Path("/home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1")
ROCBLAS_SHA = "2689620a99fa1ceafe7e5acbeb9e628ba6e366f64b71210a45e56143b84c9aab"
HEALTH = "http://127.0.0.1:8009/health"
MODEL = "swift-1.5-ud-iq3xxs-managed"
FROZEN_PAYLOAD_SHA = "1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581"
FROZEN_TOKEN_SHA = "2e24229a3f20a8d54b9e3183958675b7fbf20a38180929e3ec96323e4fd9154b"
FROZEN_TOKEN_COUNT = 699
# The test regime's required sampling for the request itself, frozen 2026-12-16.
# The regime is the operator's (the "warm-temp0" in this window's name is the
# temperature-zero requirement), so this dict is stated here and never derived
# from the code that builds the request: if someone edits the request and not
# this dict, the leg must fail as invalid evidence, not pass quietly.  Only the
# fields the request actually carries are listed, and the captured dict is
# compared by equality, so an added top_p/top_k/min_p/seed also fails.
FROZEN_EXPECTED_REQUEST_SAMPLING = {
    "temperature": 0.0,
    "max_tokens": 3600,
    "stream": False,
}
# The per-attempt window-config.json's "sampling" block, frozen 2026-12-16 from
# the window's base run config (run/pp-opt-isolated-20261212, part3b_b_scan).
# This is the DEFAULTS layer and it is expected to DIFFER from the request above:
# the server merges model-card defaults, then this block, then the request, and
# the request's own fields win (serve/server.py _run).  temperature 1.0 here is
# therefore correct even though the request sends 0.0, and it is recorded and
# gated as the defaults the window boots with, not as the request.
FROZEN_EXPECTED_CONFIG_SAMPLING_DEFAULTS = {
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
    "temperature": 1.0,
    "top_k": 20,
    "top_p": 0.95,
}
REQUEST_MAX_TOKENS = 3600
SAMPLING_FIELDS_AS_SENT = ("temperature", "top_p", "top_k", "min_p", "seed",
                           "max_tokens", "stream")
LEG_NAMES = ("warmup", "warm_repeat_1", "warm_repeat_2")
DEFAULT_VARIANTS = "helper_mt_min_frozen,helper_mt_min_cpu0,helper_no_spec_mt_min"
KNOWN_VARIANTS = ("helper_mt_min_frozen", "helper_mt_min_cpu0", "helper_mt_min_only",
                  "helper_no_spec_mt_min",
                  "keep_helper_freeze", "keep_helper_freeze_no_borrow", "helper_off",
                  "freeze_adapt", "freeze_borrow", "no_spec_frozen")
MT_MIN_VARIANTS = ("helper_mt_min_only", "helper_mt_min_cpu0",
                   "helper_mt_min_frozen", "helper_no_spec_mt_min")
MT_MIN_CPU0_VARIANTS = ("helper_mt_min_cpu0", "helper_mt_min_frozen", "helper_no_spec_mt_min")
MT_MIN_FROZEN_VARIANTS = ("helper_mt_min_frozen", "helper_no_spec_mt_min")
NO_BORROW_VARIANTS = ("freeze_borrow", "keep_helper_freeze_no_borrow")
HELPER_OFF_VARIANTS = ("helper_off", "freeze_adapt", "freeze_borrow")
FREEZE_VARIANTS = ("freeze_adapt", "freeze_borrow", "keep_helper_freeze",
                   "keep_helper_freeze_no_borrow", "no_spec_frozen")
CPU_SHARE_OFF_VARIANTS = ("freeze_adapt", "freeze_borrow", "keep_helper_freeze",
                          "keep_helper_freeze_no_borrow", "no_spec_frozen")
DFLASH_ARGS = ("--dflash", "--dflash-block", "--suffix-draft")
CACHE_DROP = ("--conversation-cache-dir", "--conversation-cache-disk-mib",
              "--conversation-cache-disk-ram-mib", "--conversation-cache-disk-idle-save",
              "--conversation-cache-ram-mib", "--conversation-cache-evict-page-cache",
              "--conversation-cache-min-tokens", "--conversation-cache-park-gain")
PROMPT_RE = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read")
TOKEN_RE = re.compile(r"^T(?: \d+)? (\d+)$", re.M)
STARTED_RE = re.compile(r"engine started: (.*)")
RETRY_MARKERS_CI = ("non-finite", "retry")
RETRY_MARKERS_CS = ("NaN", "-nan")

OUT = LADDER

_spec = importlib.util.spec_from_file_location("phw", FROZEN / "phase0_window.py")
phw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(phw)


class BootFailed(RuntimeError):
    pass


class LegInvalid(RuntimeError):
    pass


class StopRequested(Exception):
    pass


def stop_requested() -> bool:
    return (OUT / "STOP").exists()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url: str, timeout: float = 5.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except Exception as e:
        return None, str(e)


def build_chat_body(msgs: list, max_tokens: int) -> dict:
    # The ONE construction site of the chat request body.  Everything that needs
    # to know what was asked for reads this returned dict instead of restating
    # the values, so the record cannot drift from the request.
    return {
        "model": MODEL, "messages": msgs, "max_tokens": max_tokens,
        "temperature": 0.0, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def request_sampling_as_sent(body: dict) -> dict:
    # The request AS SENT: the sampling fields taken out of the body object that
    # goes on the wire.  Read from that object, never re-derived from constants
    # at record time, so editing the request without editing this record is
    # impossible by construction rather than by discipline.  Fields the body
    # does not carry are absent here too, so nothing is invented.
    return {k: body[k] for k in SAMPLING_FIELDS_AS_SENT if k in body}


def http_post_chat(msgs: list, max_tokens: int, timeout: float = 1800.0):
    # Kept for callers and tests that only have the messages; the body is still
    # built at build_chat_body, so there is only ever one construction site.
    return post_chat_body(build_chat_body(msgs, max_tokens), timeout)


def post_chat_body(body: dict, timeout: float = 1800.0):
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8009/v1/chat/completions", data=data,
        headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode()), "", round(time.time() - t0, 2)
    except urllib.error.HTTPError as e:
        return e.code, "", e.read().decode()[-2000:], round(time.time() - t0, 2)
    except Exception as e:
        return None, "", str(e)[-2000:], round(time.time() - t0, 2)


def engine_pid(expected: Path = ENGINE) -> int | None:
    for d in Path("/proc").glob("[0-9]*"):
        try:
            if Path(os.readlink(d / "exe")).resolve() == expected.resolve():
                return int(d.name)
        except OSError:
            continue
    return None


def proc_sha_and_ticks(pid: int) -> dict:
    exe = Path(os.readlink(f"/proc/{pid}/exe")).resolve()
    with open(f"/proc/{pid}/stat", "rb") as f:
        stat = f.read().decode(errors="replace")
    ticks = stat.rsplit(")", 1)[1].split()[19]
    return {"pid": pid, "exe": str(exe), "sha256": sha256_file(exe), "stat_start_ticks": int(ticks)}


def proc_mem(pid: int) -> dict:
    out = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(("VmHWM", "VmRSS")):
            k, v = line.split(":")
            out[k] = v.strip()
    return out


def host_mem() -> dict:
    mi = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":")
        mi[k] = int(v.strip().split()[0])
    return {"MemAvailable_mib": mi.get("MemAvailable", 0) // 1024,
            "SwapUsed_mib": max(0, mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) // 1024}


def vram_snapshot() -> dict:
    cards = {}
    try:
        for d in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
            dev = d.parent.name
            entry = {}
            for kind, fname in (("used", "mem_info_vram_used"), ("total", "mem_info_vram_total")):
                try:
                    entry[kind] = int((d / fname).read_text().strip())
                except OSError:
                    entry[kind] = None
            if entry["used"] is not None or entry["total"] is not None:
                cards[dev] = entry
        return {"tool": "sysfs-mem_info_vram", "cards": cards}
    except Exception as e:
        return {"tool": "sysfs-mem_info_vram", "error": str(e)[-200:]}


def engine_log_clean_text(log_path: Path, rng: tuple[int, int]) -> str:
    with open(log_path, "rb") as f:
        f.seek(rng[0])
        raw = f.read(rng[1] - rng[0])
    return raw.replace(b"\x00", b"").decode(errors="replace")


def wait_health(deadline_s: float) -> tuple[bool, str]:
    t_end = time.time() + deadline_s
    last = ""
    while time.time() < t_end:
        st, body = http_get(HEALTH)
        if st == 200 and isinstance(body, dict) and body.get("loaded"):
            return True, "ok"
        last = f"status={st} body={str(body)[:120]}"
        time.sleep(5)
    return False, f"timeout: {last}"


def server_pid() -> int | None:
    for d in Path("/proc").glob("[0-9]*"):
        try:
            cmd = (d / "cmdline").read_bytes().split(b"\x00")
        except OSError:
            continue
        if any(p.endswith(b"serve/server.py") for p in cmd):
            return int(d.name)
    return None


def newest_server_log() -> Path:
    cands = sorted(ROOT.glob("logs/prod-swift15-*.log"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


def server_log_slice(path: Path, rng: tuple[int, int]) -> str:
    if path is None:
        return ""
    with open(path, "rb") as f:
        f.seek(rng[0])
        raw = f.read(rng[1] - rng[0])
    return raw.replace(b"\x00", b"").decode(errors="replace")


def strip_flag_value(args: list, flag: str) -> list:
    out = []
    skip = False
    for a in args:
        if skip:
            skip = False
            continue
        if a == flag:
            skip = True
            continue
        out.append(a)
    return out


def base_config() -> dict:
    cfg = json.loads((FROZEN_RUN / "window-config.json").read_text())
    args, skip = [], False
    for a in cfg["args"]:
        if skip:
            skip = False
            continue
        if a in CACHE_DROP:
            skip = a not in ("--conversation-cache-disk-idle-save",
                             "--conversation-cache-evict-page-cache")
            continue
        if a == "--conversation-cache-mib":
            skip = True
            args += ["--conversation-cache-mib", "0"]
            continue
        args.append(a)
    args += ["--prompt-cache", "0"]
    cfg["args"] = args
    return cfg


def variant_config(variant: str, drafting: str, adir: Path) -> dict:
    cfg = base_config()
    env = cfg.setdefault("env", {})
    args = list(cfg["args"])
    if drafting == "off" or variant == "no_spec_frozen":
        for f in DFLASH_ARGS:
            args = strip_flag_value(args, f)
    if variant == "helper_no_spec_mt_min":
        for f in ("--dflash", "--dflash-block"):
            args = strip_flag_value(args, f)
        args = strip_flag_value(args, "--spec")
        args = strip_flag_value(args, "--suffix-draft")
        args += ["--spec", "5", "--suffix-draft", "0"]
    if variant == "no_spec_frozen":
        args = strip_flag_value(args, "--spec")
    if variant in MT_MIN_FROZEN_VARIANTS and "--pcie-frac" not in args:
        args += ["--pcie-frac", "0"]
    if variant in HELPER_OFF_VARIANTS:
        env["STRATA_PREFILL_HELPER"] = "0"
    if variant in CPU_SHARE_OFF_VARIANTS or variant in MT_MIN_CPU0_VARIANTS:
        env["STRATA_PREFILL_CPU_SHARE"] = "0"
    if variant in MT_MIN_VARIANTS:
        env["STRATA_IQ_MT_MIN"] = "1"
    if variant in FREEZE_VARIANTS or variant in MT_MIN_FROZEN_VARIANTS:
        args += ["--adapt-min-gain", "1000000000", "--adapt-swaps", "0"]
    if variant in NO_BORROW_VARIANTS:
        args += ["--no-prefill-borrow"]
    cfg["args"] = args
    cfg["log"] = str(adir / "logs/engine.log")
    (adir / "window-config.json").write_text(json.dumps(cfg, indent=1))
    return cfg


def attempt_dir(variant: str, i: int) -> Path:
    if i == 0:
        return OUT / variant
    suffix = "retry" if i == 1 else f"retry{i}"
    return OUT / f"{variant}_{suffix}"


def variant_gates(variant: str, envr: dict, started_lines: list) -> list:
    problems = []
    joined = " \n ".join(started_lines)
    if variant in HELPER_OFF_VARIANTS and envr.get("STRATA_PREFILL_HELPER") != "0":
        problems.append(f"STRATA_PREFILL_HELPER={envr.get('STRATA_PREFILL_HELPER')!r} expected 0")
    if variant not in HELPER_OFF_VARIANTS and envr.get("STRATA_PREFILL_HELPER") != "1":
        problems.append(f"STRATA_PREFILL_HELPER={envr.get('STRATA_PREFILL_HELPER')!r} expected 1")
    if variant in CPU_SHARE_OFF_VARIANTS and envr.get("STRATA_PREFILL_CPU_SHARE") != "0":
        problems.append(f"STRATA_PREFILL_CPU_SHARE={envr.get('STRATA_PREFILL_CPU_SHARE')!r} expected 0")
    if variant in FREEZE_VARIANTS or variant in MT_MIN_FROZEN_VARIANTS:
        if "--adapt-min-gain 1000000000" not in joined:
            problems.append("engine started line lacks --adapt-min-gain 1000000000")
        if "--adapt-swaps 0" not in joined:
            problems.append("engine started line lacks --adapt-swaps 0")
    if variant in NO_BORROW_VARIANTS and "--no-prefill-borrow" not in joined:
        problems.append("engine started line lacks --no-prefill-borrow")
    if variant == "no_spec_frozen":
        if "--dflash" in joined or "--spec " in f" {joined} ":
            problems.append(f"{variant} still has --dflash or --spec in the started line")
    if variant == "helper_no_spec_mt_min":
        tokens = started_lines[-1].split() if started_lines else []
        def flag_values(flag):
            return [tokens[i + 1] for i, t in enumerate(tokens[:-1]) if t == flag]
        if flag_values("--spec") != ["5"]:
            problems.append(f"helper_no_spec_mt_min --spec={flag_values('--spec')!r} expected ['5']")
        if flag_values("--suffix-draft") != ["0"]:
            problems.append(f"helper_no_spec_mt_min --suffix-draft={flag_values('--suffix-draft')!r} expected ['0']")
        for t in tokens:
            if t.startswith(("--dflash", "--draft", "--mtp", "--lookup")) and t != "--suffix-draft":
                problems.append(f"helper_no_spec_mt_min still has drafting token {t} in the started line")
    if variant in MT_MIN_VARIANTS:
        if envr.get("STRATA_IQ_MT_MIN") != "1":
            problems.append(f"STRATA_IQ_MT_MIN={envr.get('STRATA_IQ_MT_MIN')!r} expected 1 "
                            "(no boot-log proof line exists for this variable; "
                            "the process environment is the proof, recorded here)")
    if variant in MT_MIN_CPU0_VARIANTS and envr.get("STRATA_PREFILL_CPU_SHARE") != "0":
        problems.append(f"STRATA_PREFILL_CPU_SHARE={envr.get('STRATA_PREFILL_CPU_SHARE')!r} expected 0")
    if variant in MT_MIN_VARIANTS:
        wp = envr.get("STRATA_WINDOW_POPULATE")
        if wp is not None and wp != "0":
            problems.append(f"STRATA_WINDOW_POPULATE={wp!r} expected absent or 0")
    if variant in MT_MIN_FROZEN_VARIANTS and "--pcie-frac" not in joined:
        problems.append(f"engine started line lacks --pcie-frac 0 ({variant})")
    return problems


def boot(adir: Path, variant: str) -> dict:
    ok, why = wait_health(5)
    if ok:
        raise BootFailed("something already serves :8009 before the window boot")
    env = {**os.environ,
           "STRATA_PROD_BIN": str(ENGINE.parents[1]),
           "STRATA_PROD_CONFIG": str(adir / "window-config.json"),
           "STRATA_PROD_WORK": str(OUT),
           "STRATA_LOG_TOKENS": str(adir / "tokens.txt"),
           "STRATA_DISK_BEST_TRACE": "1"}
    cmd = (f"setsid nohup {LAUNCHER} > {adir / 'logs/boot-window.log'} 2>&1 & echo $!")
    subprocess.run(["bash", "-c", cmd], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                   env=env, cwd=str(ROOT), start_new_session=True)
    log(f"boot {adir.name}: launcher started")
    ok, why = wait_health(900)
    if not ok:
        tail = subprocess.run(["bash", "-c", f"tail -c 4000 {adir / 'logs/engine.log'} 2>/dev/null | tr -d '\\0' | tail -12"],
                              capture_output=True, text=True).stdout
        (adir / "logs/boot-fail-tail.txt").write_text(tail)
        raise BootFailed(f"health timeout: {why}; tail: {tail[-300:]}")
    pid = engine_pid()
    if pid is None:
        raise BootFailed("engine pid not found")
    info = proc_sha_and_ticks(pid)
    envr = {}
    with open(f"/proc/{pid}/environ", "rb") as f:
        for kv in f.read().split(b"\x00"):
            if b"=" in kv:
                k, v = kv.split(b"=", 1)
                envr[k.decode()] = v.decode()
    with open(f"/proc/{pid}/maps") as f:
        maps = f.read()
    identity = {
        "engine": info,
        "env": {k: envr.get(k) for k in
                ("STRATA_POOL_SCAN_RESIST", "STRATA_PREFILL_ATOMICS", "STRATA_VERIFY_PROFILE",
                 "HSA_OVERRIDE_GFX_VERSION", "LD_LIBRARY_PATH", "STRATA_LOG_TOKENS",
                 "STRATA_DISK_BEST_TRACE", "STRATA_LOOP_PLAN_AUDIT",
                 "STRATA_PREFILL_HELPER", "STRATA_PREFILL_CPU_SHARE",
                 "STRATA_IQ_MT_MIN", "STRATA_WINDOW_POPULATE")},
        "rocblas_mapped": str(ROCBLAS.parent) in maps,
        "rocblas_sha256": sha256_file(ROCBLAS),
        "server_cmdline": Path(f"/proc/{server_pid()}/cmdline").read_text().replace("\x00", " ") if server_pid() else None,
    }
    problems = []
    if info["sha256"] != ENGINE_SHA:
        problems.append(f"engine sha {info['sha256']}")
    if envr.get("STRATA_POOL_SCAN_RESIST") != "0":
        problems.append("STRATA_POOL_SCAN_RESIST != 0")
    if envr.get("STRATA_PREFILL_ATOMICS") != "not_allowed":
        problems.append("STRATA_PREFILL_ATOMICS != not_allowed")
    if envr.get("HSA_OVERRIDE_GFX_VERSION") != "9.0.6":
        problems.append("HSA_OVERRIDE_GFX_VERSION != 9.0.6")
    if envr.get("STRATA_VERIFY_PROFILE"):
        problems.append("STRATA_VERIFY_PROFILE set")
    if envr.get("LD_LIBRARY_PATH") != "/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib":
        problems.append(f"LD_LIBRARY_PATH {envr.get('LD_LIBRARY_PATH')}")
    if not envr.get("STRATA_LOG_TOKENS"):
        problems.append("STRATA_LOG_TOKENS missing")
    if not identity["rocblas_mapped"]:
        problems.append("custom rocblas not mapped")
    markers = subprocess.run(
        ["bash", "-c",
         f"tail -c 200000 {adir / 'logs/engine.log'} | tr -d '\\0' | "
         f"grep -iE 'engine started|loop plan audit|rocblas|adaptive swaps|swaps/window' | tail -30"],
        capture_output=True, text=True).stdout
    (adir / "records/boot_log_markers.txt").write_text(markers)
    started_lines = STARTED_RE.findall(markers.replace("[strata] ", ""))
    vgates = variant_gates(variant, envr, started_lines)
    problems += vgates
    identity["started_lines"] = started_lines[-1:]
    identity["variant_gates"] = vgates
    st, body = http_get(HEALTH)
    identity["health"] = {"status": st, "body": body}
    identity["problems"] = problems
    (adir / "records/boot_identity.json").write_text(json.dumps(identity, indent=1))
    log("boot identity: " + ("; ".join(problems) if problems else "ALL GATES PASS"))
    if problems:
        raise BootFailed("; ".join(problems))
    return identity


def build_msgs() -> list:
    docs = phw.build_documents(seed=20261208, doc_tokens=160000, small_doc_tokens=80000)
    return [{"role": "user", "content": docs["doc_a"] + phw.Q_A1}]


def leg_sampling_gates(request_sampling: dict, cfg_sampling: dict,
                       cfg_sampling_read: bool) -> dict:
    # The per-request regime properties, beside usage_prompt_154734 in the
    # boundary runner.  Equality, not membership, in both directions: a request
    # that drops a required field or adds top_p also fails.  A wrong sampling
    # setting makes the leg invalid evidence, which the callers read off the
    # leg record's sampling_gates and its valid flag.
    return {
        "request_sampling_is_regime": request_sampling == FROZEN_EXPECTED_REQUEST_SAMPLING,
        "config_sampling_defaults_read": bool(cfg_sampling_read),
        "config_sampling_defaults_are_frozen": cfg_sampling == FROZEN_EXPECTED_CONFIG_SAMPLING_DEFAULTS,
    }


def run_legs(adir: Path) -> list:
    token_log = adir / "tokens.txt"
    log_path = adir / "logs/engine.log"
    msgs = build_msgs()
    payload_sha = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()
    if payload_sha != FROZEN_PAYLOAD_SHA:
        raise LegInvalid(f"payload sha {payload_sha} != frozen {FROZEN_PAYLOAD_SHA}")
    # The body that goes on the wire, built once, and the two values read off
    # that same object.  request_sampling_as_sent is the request AS SENT.
    # TWO ORIGINS FOR THE HASH, ON PURPOSE: payload_sha above hashes the
    # messages alone and is compared with FROZEN_PAYLOAD_SHA exactly as before,
    # because every past arm's recorded payload_sha256 was computed that way
    # and repointing the reference would make every historical record
    # unverifiable.  The whole-body hash below is a SEPARATE value under its own
    # name; it covers temperature, max_tokens, stream and chat_template_kwargs
    # and is recorded, NOT YET GATED (no pinned reference exists; pinning one is
    # the operator's decision, not this runner's).
    req_body = build_chat_body(msgs, REQUEST_MAX_TOKENS)
    request_sampling = request_sampling_as_sent(req_body)
    body_sha = hashlib.sha256(json.dumps(req_body, sort_keys=True).encode()).hexdigest()
    # The per-attempt window-config.json THIS runner wrote, read back here.  No
    # RUNNER reads it after writing it; the launcher does pass it to the server,
    # which loads it as per-request defaults, so the file is read by the server,
    # just never checked by the side that wrote it.
    # Its "sampling" block is a DEFAULTS layer and is expected to DIFFER from the
    # request: the server spreads model-card defaults, then this block, then the
    # shared Chat settings, and then the request's own non-null fields win (merge
    # site serve/server.py:6409-6412 in /mnt/srcds/Strata).  temperature 1.0 in
    # the config beside a 0.0 request is therefore correct, and this runner
    # compares the config against the frozen expected DEFAULTS, never against the
    # request.  Forcing the two equal would change the regime, not enforce it.
    try:
        cfg_sampling = dict((json.loads((adir / "window-config.json").read_text())
                             .get("sampling") or {}))
        cfg_sampling_read = True
    except (OSError, ValueError):
        cfg_sampling = {}
        cfg_sampling_read = False
    # THREE SOURCES ARE RECORDED, NOT ONE.  The request body carries only
    # temperature (plus max_tokens and stream), while top_p, top_k and min_p come
    # from the operator-editable config's defaults block, and those reach the
    # sampler because the server merges them under the request.  So the record
    # carries the request's own keys, the config's defaults, and a placeholder for
    # the effective values.  The effective values are NOT computed here: the
    # server's merge also folds in model-card sampling for the family and thinking
    # state plus the shared settings set through POST /settings, neither of which
    # this runner knows, so re-deriving the merge would be a guess dressed as a
    # measurement.  The column is recorded and labelled not-yet-verified instead.
    # WHAT THIS STILL CANNOT PROVE: whether the engine's greedy path (temperature
    # at or below zero) applies top_k and top_p at all, and so whether truncation
    # is bypassed for these arms.  That is not established in the arm's files and
    # is not decided here.  If greedy bypasses truncation, a config edit to top_p
    # or top_k is inert for these arms; if it does not, such an edit silently
    # changes the regime.  Either way the gate below is what makes such an edit
    # visible, and the engine-side echo of the effective values is the remaining
    # half: it needs an engine change and a rebuild and is out of this pass's scope.
    effective_sampling = {
        "status": "not_yet_verified",
        "why": "assembled by the server from model-card defaults, the config "
               "sampling block and shared settings, then the request; the runner "
               "does not know the first and third layers and does not re-implement "
               "the merge",
        "merge_site": "serve/server.py:6409-6412 in /mnt/srcds/Strata",
        "key_builder": "serve/server.py:1757 StrataEngine.sampling_keys "
                       "(used at :2356 and :2874)",
        "remaining_half": "engine-side echo of the effective values (needs an "
                          "engine change and a rebuild; out of scope this pass)",
    }
    records = []
    try:
        for name in LEG_NAMES:
            if stop_requested():
                log("STOP file found; ending the ladder")
                raise StopRequested(name)
            pid = engine_pid()
            if pid is None:
                raise RuntimeError(f"engine pid gone before {name}")
            before_proc = proc_sha_and_ticks(pid)
            before_mem, before_host, before_vram = proc_mem(pid), host_mem(), vram_snapshot()
            tok_before = token_log.stat().st_size
            log_before = log_path.stat().st_size
            srv_log = newest_server_log()
            srv_before = srv_log.stat().st_size if srv_log else 0
            log(f"LEG {name} start: pid={pid} tok_offset={tok_before} log_offset={log_before}")
            # The SAME body object that was captured above is the one sent, and
            # its bytes are the ones hashed into request_body_sha256, so the
            # record and the wire cannot disagree.
            status, out, err, seconds = post_chat_body(req_body)
            tok_after = token_log.stat().st_size
            log_after = log_path.stat().st_size
            srv_after = srv_log.stat().st_size if srv_log else 0
            srv_text = server_log_slice(srv_log, (srv_before, srv_after))
            srv_done = [ln for ln in srv_text.splitlines() if "DONE" in ln]
            pid2 = engine_pid()
            after_proc = proc_sha_and_ticks(pid2) if pid2 else None
            after_mem = proc_mem(pid) if pid2 else {}
            try:
                with open(f"/proc/{pid}/clear_refs", "w") as f:
                    f.write("5")
            except OSError:
                pass
            after_host, after_vram = host_mem(), vram_snapshot()
            with open(token_log, "rb") as f:
                f.seek(tok_before)
                sidecar = f.read(tok_after - tok_before).replace(b"\x00", b"").decode(errors="replace")
            ids = [int(m) for m in TOKEN_RE.findall(sidecar)]
            answer = ""
            usage = {}
            finish = None
            if out:
                answer = (out.get("choices") or [{}])[0].get("message", {}).get("content") or ""
                finish = (out.get("choices") or [{}])[0].get("finish_reason")
                usage = out.get("usage") or {}
            cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)) or 0
            leg_text = engine_log_clean_text(log_path, (log_before, log_after))
            prompts = PROMPT_RE.findall(leg_text)
            done_lines = [ln for ln in leg_text.splitlines() if "DONE" in ln]
            markers = [ln for ln in leg_text.splitlines()
                       if any(m.lower() in ln.lower() for m in RETRY_MARKERS_CI)
                       or any(m in ln for m in RETRY_MARKERS_CS)]
            same_proc = before_proc["pid"] == (after_proc or {}).get("pid") and \
                before_proc["stat_start_ticks"] == (after_proc or {}).get("stat_start_ticks", -1)
            sampling_gates = leg_sampling_gates(request_sampling, cfg_sampling,
                                               cfg_sampling_read)
            valid = (status == 200 and bool(answer) and same_proc
                     and all(sampling_gates.values()))
            rec = {
                "leg": name, "engine_pid": pid, "proc_before": before_proc,
                "proc_after": after_proc, "same_process": same_proc, "valid": valid,
                # The three sources of effective sampling, plus the one hash that
                # covers the whole body.  "effective" is recorded, not computed.
                "sampling": {"request_as_sent": request_sampling,
                             "config_defaults_as_read": cfg_sampling,
                             "config_defaults_read_ok": cfg_sampling_read,
                             "effective": dict(effective_sampling)},
                "sampling_gates": sampling_gates,
                "request_body_sha256": body_sha,
                "payload_sha256": payload_sha, "http_status": status, "finish_reason": finish,
                "usage": usage, "prompt_tokens": usage.get("prompt_tokens"),
                "cached_tokens": cached, "completion_tokens": usage.get("completion_tokens"),
                "seconds": seconds, "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
                "token_count": len(ids), "token_ids_sha256": hashlib.sha256(
                    ",".join(map(str, ids)).encode()).hexdigest(),
                "token_log_offsets": [tok_before, tok_after],
                "log_offsets": [log_before, log_after],
                "prompt_lines": prompts, "done_line_count": len(done_lines),
                "done_lines": done_lines[:5], "retry_markers": markers[:10],
                "server_log_path": str(srv_log) if srv_log else None,
                "server_log_offsets": [srv_before, srv_after],
                "server_done_lines": srv_done[:5],
                "mem": {"before": before_mem, "after": after_mem,
                        "host_before": before_host, "host_after": after_host,
                        "vram_before": before_vram, "vram_after": after_vram},
                "http_error": err[-500:],
            }
            records.append(rec)
            (adir / f"records/leg_{name}.json").write_text(json.dumps(rec, indent=1))
            (adir / f"records/leg_{name}.engine-log.txt").write_text(leg_text)
            (adir / f"records/leg_{name}.token-ids.txt").write_text(",".join(map(str, ids)))
            log(f"LEG {name} done: status={status} finish={finish} valid={valid} "
                f"prompt={usage.get('prompt_tokens')} cached={cached} "
                f"completion={usage.get('completion_tokens')} ids={len(ids)} "
                f"sha={rec['token_ids_sha256'][:16]} reused_lines={prompts} "
                f"retry_markers={len(markers)} same_proc={same_proc}")
            if not valid:
                # A sampling failure surfaces through this same LegInvalid, so
                # it is invalid evidence exactly like a dead process, and the
                # message names the failed sampling gates as well.
                bad_sampling = [k for k, ok in sampling_gates.items() if not ok]
                raise LegInvalid(
                    f"{name}: status={status} answer_empty={not answer} "
                    f"same_process={same_proc} sampling_bad={bad_sampling}")
            if name != LEG_NAMES[-1]:
                ok, why = wait_health(180)
                if not ok:
                    raise RuntimeError(f"health lost between legs: {why}")
                time.sleep(10)
    finally:
        cleanup_sess(adir)
    return records


def judge(records: list, adir: Path) -> dict:
    by = {r["leg"]: r for r in records}

    def diff(a: list, b: list):
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return {"first_diff_index": i, "a_token": x, "b_token": y}
        return None

    def cmp(leg_a: str, leg_b: str) -> dict:
        ra, rb = by.get(leg_a), by.get(leg_b)
        if not ra or not rb:
            return {"pass": False, "reason": "missing leg record"}
        ids_a = (adir / f"records/leg_{leg_a}.token-ids.txt").read_text()
        ids_b = (adir / f"records/leg_{leg_b}.token-ids.txt").read_text()
        la = [int(x) for x in ids_a.split(",") if x]
        lb = [int(x) for x in ids_b.split(",") if x]
        reused_ok = all(sum(int(p[1]) for p in r["prompt_lines"]) == 0 for r in (ra, rb))
        single = all(len(r["prompt_lines"]) == 1 and r["done_line_count"] <= 1 for r in (ra, rb))
        clean = all(not r["retry_markers"] for r in (ra, rb))
        same = la == lb
        d = None if same else diff(la, lb)
        return {"pass": bool(same and reused_ok and single and clean
                             and ra["same_process"] and rb["same_process"]),
                "counts": [len(la), len(lb)], "byte_identical": same,
                "reused_zero": reused_ok, "single_generation_each": single,
                "no_retry_markers": clean, "same_process": [ra["same_process"], rb["same_process"]],
                "first_difference": d}

    vs_frozen = {}
    for name in LEG_NAMES:
        r = by.get(name)
        if not r:
            vs_frozen[name] = {"match": False, "reason": "missing leg record"}
            continue
        ids_txt = (adir / f"records/leg_{name}.token-ids.txt").read_text()
        n = len([x for x in ids_txt.split(",") if x])
        vs_frozen[name] = {
            "count_match": n == FROZEN_TOKEN_COUNT,
            "sha_match": r["token_ids_sha256"] == FROZEN_TOKEN_SHA,
            "payload_match": r["payload_sha256"] == FROZEN_PAYLOAD_SHA,
            "count": n, "sha256": r["token_ids_sha256"],
        }
    def one_engine() -> dict:
        vals = []
        for name in LEG_NAMES:
            r = by.get(name)
            if not r or not isinstance(r.get("proc_before"), dict):
                vals.append(None)
                continue
            pid = r["proc_before"].get("pid")
            ticks = r["proc_before"].get("stat_start_ticks")
            if pid is None or ticks is None:
                vals.append(None)
                continue
            vals.append({"pid": pid, "stat_start_ticks": ticks})
        same = all(v is not None for v in vals) and \
            len({(v["pid"], v["stat_start_ticks"]) for v in vals}) == 1
        return {"pass": bool(same), "legs": dict(zip(LEG_NAMES, vals))}

    warm_gate = cmp("warm_repeat_1", "warm_repeat_2")
    one = one_engine()
    warm_gate["pass"] = bool(warm_gate["pass"] and one["pass"])
    return {
        "warm_gate_repeat1_vs_repeat2": warm_gate,
        "one_engine_process_all_legs": one,
        "warmup_vs_repeat1": cmp("warmup", "warm_repeat_1"),
        "vs_frozen_699": vs_frozen,
        "frozen_reference": {"token_ids_sha256": FROZEN_TOKEN_SHA, "token_ids_count": FROZEN_TOKEN_COUNT},
    }


def stop_stack() -> None:
    log("stop-all: stopping the window stack")
    subprocess.run(["bash", "-c", str(STOP_ALL)], capture_output=True, text=True)


def cleanup_sess(adir: Path) -> None:
    gone = []
    for p in adir.rglob("*.sess"):
        p.unlink()
        gone.append(str(p))
    if gone:
        log(f".sess cleanup in {adir.name}: {len(gone)} removed")


def restore() -> None:
    log("restore: booting production via sanctioned launcher --recover")
    cmd = (f"env -u STRATA_PROD_WORK -u STRATA_LOG_TOKENS -u STRATA_PROD_BIN"
           f" -u STRATA_PROD_CONFIG -u STRATA_DISK_BEST_TRACE"
           f" setsid nohup {LAUNCHER} --recover > {OUT / 'logs/boot-normal.log'} 2>&1 & echo $!")
    subprocess.run(["bash", "-c", cmd], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                   cwd=str(ROOT), start_new_session=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    probes = []
    for i in range(5):
        ok, why = wait_health(300)
        probes.append({"i": i, "ok": ok, "why": why, "at": time.strftime("%H:%M:%S")})
        log(f"restore health probe {i + 1}/5: {'OK' if ok else why}")
        if not ok:
            break
        if i < 4:
            time.sleep(30)
    pid = engine_pid(PROD_ENGINE)
    info = proc_sha_and_ticks(pid) if pid else None
    socks = {}
    for s in ("prod-iq3xxs-ud-mixed.sock", "prod-iq3xxs-ud-mixed2.sock"):
        path = ROOT / "run" / s
        connected = False
        if path.exists():
            try:
                c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                c.settimeout(3)
                c.connect(str(path))
                c.close()
                connected = True
            except OSError:
                connected = False
        socks[s] = {"exists": path.exists(), "accepts": connected}
    res = {"health_probes": probes, "engine": info,
           "engine_sha_ok": bool(info and info["sha256"] == PROD_ENGINE_SHA),
           "helper_sockets": socks}
    (OUT / "records").mkdir(parents=True, exist_ok=True)
    (OUT / "records/restore.json").write_text(json.dumps(res, indent=1))
    log(f"restore: engine_sha_ok={res['engine_sha_ok']} socks={socks} "
        f"probes_all_ok={all(p['ok'] for p in probes)}")


def prepare(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    serve_dst = OUT / "serve"
    if not serve_dst.exists():
        shutil.copytree(FROZEN / "serve", serve_dst, symlinks=True)
        log(f"copied hooked server tree -> {serve_dst}")
    (OUT / "configs").mkdir(exist_ok=True)
    for variant in KNOWN_VARIANTS:
        adir = attempt_dir(variant, 0)
        (adir / "logs").mkdir(parents=True, exist_ok=True)
        (adir / "records").mkdir(parents=True, exist_ok=True)
        cfg = variant_config(variant, args.drafting, adir)
        (OUT / "configs" / f"{variant}.json").write_text(json.dumps(cfg, indent=1))
        log(f"config written: configs/{variant}.json ({len(cfg['args'])} args)")
    assert sha256_file(ENGINE) == ENGINE_SHA, "window engine sha mismatch"
    assert sha256_file(ROCBLAS) == ROCBLAS_SHA, "custom rocblas sha mismatch"
    log("prepared: engine + rocblas pins verified")


def run_variant(variant: str, lost_reruns: int, drafting: str) -> dict:
    outcome = {"variant": variant, "attempts": []}
    for i in range(lost_reruns + 1):
        if stop_requested():
            log("STOP file found; ending the ladder")
            raise StopRequested(variant)
        adir = attempt_dir(variant, i)
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "logs").mkdir(exist_ok=True)
        (adir / "records").mkdir(exist_ok=True)
        att = {"attempt": i, "dir": str(adir)}
        outcome["attempts"].append(att)
        log(f"VARIANT {variant} attempt {i} -> {adir.name}")
        try:
            variant_config(variant, drafting, adir)
            (adir / "tokens.txt").touch()
            boot(adir, variant)
            records = run_legs(adir)
            verdict = judge(records, adir)
            att["verdict"] = verdict
            invalid = [r["leg"] for r in records if not r.get("valid")]
            # Naming only: a wrong sampling setting already makes the leg
            # invalid through its valid flag above, and this records WHICH
            # sampling gate fired so a reader of the verdict does not have to
            # infer it from a bare leg name.
            att["invalid_sampling"] = [f"{r['leg']}:{k}" for r in records
                                       for k, ok in (r.get("sampling_gates") or {}).items()
                                       if not ok]
            if invalid:
                att["status"] = "invalid_legs"
                att["invalid_legs"] = invalid
                log(f"VARIANT {variant} attempt {i}: invalid legs {invalid} "
                    f"sampling={att['invalid_sampling']}; rerunning")
                continue
            if not verdict["one_engine_process_all_legs"]["pass"]:
                att["status"] = "invalid_legs"
                att["invalid_legs"] = ["one_engine_process_all_legs"]
                log(f"VARIANT {variant} attempt {i}: engine process changed between legs; setting lost; rerunning")
                continue
            if variant == "helper_no_spec_mt_min":
                bad_drafts = []
                for r in records:
                    leg_name = r.get("leg")
                    try:
                        leg_text = (adir / f"records/leg_{leg_name}.engine-log.txt").read_text()
                    except OSError:
                        bad_drafts.append(leg_name)
                        continue
                    completed = [ln for ln in leg_text.splitlines()
                                 if re.search(r"strata serve: prompt \d+ tokens =", ln) and PROMPT_RE.search(ln)]
                    if len(completed) != 1 or not re.search(r"drafts accepted 0 of 0(?!\d)", completed[0]):
                        bad_drafts.append(leg_name)
                if bad_drafts:
                    att["status"] = "invalid_drafts"
                    att["invalid_legs"] = bad_drafts
                    log(f"VARIANT {variant} attempt {i}: drafts not proven 0 of 0 in legs {bad_drafts}; fail closed, rerunning")
                    continue
            if verdict["warm_gate_repeat1_vs_repeat2"]["pass"]:
                att["status"] = "pass"
                outcome["status"] = "pass"
                outcome["dir"] = str(adir)
                return outcome
            att["status"] = "mismatch"
            outcome["status"] = "completed_mismatch"
            outcome["dir"] = str(adir)
            return outcome
        except BootFailed as e:
            att["status"] = "boot_failed"
            att["error"] = str(e)[-400:]
            log(f"VARIANT {variant} attempt {i}: boot failed: {att['error']}")
            if variant in NO_BORROW_VARIANTS:
                outcome["status"] = "skipped_boot_fail"
                return outcome
            continue
        except LegInvalid as e:
            att["status"] = "leg_invalid"
            att["error"] = str(e)[-400:]
            log(f"VARIANT {variant} attempt {i}: invalid leg: {att['error']}")
            continue
        except RuntimeError as e:
            att["status"] = "attempt_error"
            att["error"] = str(e)[-400:]
            log(f"VARIANT {variant} attempt {i}: error: {att['error']}")
            continue
        finally:
            stop_stack()
    outcome.setdefault("status", "lost")
    return outcome


def run_ladder(args) -> None:
    summary = {"drafting": args.drafting, "lost_reruns": args.lost_reruns,
               "variants_order": [v.strip() for v in args.variants.split(",") if v.strip()],
               "variants": []}
    stopped = False
    try:
        for variant in summary["variants_order"]:
            if variant not in KNOWN_VARIANTS:
                log(f"REFUSING unknown variant {variant}")
                sys.exit(2)
            try:
                out = run_variant(variant, args.lost_reruns, args.drafting)
            except StopRequested:
                summary["variants"].append({"variant": variant, "status": "stopped"})
                (OUT / "ladder_status.json").write_text(json.dumps(summary, indent=1))
                stopped = True
                break
            summary["variants"].append(out)
            (OUT / "ladder_status.json").write_text(json.dumps(summary, indent=1))
            log(f"VARIANT {variant}: {out.get('status')}")
            if out.get("status") == "pass":
                break
    finally:
        restore()
    if stopped:
        summary["status"] = "stopped"
        (OUT / "ladder_verdict.json").write_text(json.dumps(summary, indent=1))
        log("LADDER STOPPED")
        return
    (OUT / "ladder_verdict.json").write_text(json.dumps(summary, indent=1))
    log("LADDER DONE: " + json.dumps({v["variant"]: v.get("status") for v in summary["variants"]}))


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(LADDER))
    ap.add_argument("--drafting", choices=["on", "off"], default="on")
    ap.add_argument("--variants", default=DEFAULT_VARIANTS)
    ap.add_argument("--lost-reruns", type=int, default=1)
    args, extra = ap.parse_known_args()
    OUT = Path(args.out)
    cmd = extra[0] if extra else (sys.argv[-1] if sys.argv[-1] in ("prepare", "run", "restore") else "")
    if cmd == "prepare":
        prepare(args)
    elif cmd == "run":
        prepare(args)
        run_ladder(args)
    elif cmd == "restore":
        restore()
    else:
        print("usage: run_warm_temp0_ladder.py [--out DIR] [--drafting on|off] "
              "[--variants LIST] [--lost-reruns N] prepare|run|restore")
        print("touch <out>/STOP to end the ladder safely")
        sys.exit(2)


if __name__ == "__main__":
    main()
