from __future__ import annotations

# run_warm_temp0_ladder.draft_off.py - minimal draft-off sibling of run_warm_temp0_ladder.draft_on.py; nothing else in the runner is relaxed.
# The functional differences are three: the drafter argument is stripped, the drafts-offered gate is inverted to require exactly zero of zero, and the default output directory is the draft-off arm so this file cannot write into its matched partner's tree.
# --suffix-draft 0 is deliberately preserved: stripping it reverts the default to 3 and widens the width from 5 to 7.
# The arm identity gate is the positive engine line spec=5 mtp_max=0 lookup=0; spec=7 mtp_max=5 means the arm is mis-stripped and must be refused.
# Untested: this file has been run by nobody.
# 2026-12-16
# Mechanical opt-in sibling of the reviewed run_warm_temp0_ladder.py (sha256
# c002bb5041dfef265efb5d05fcc4be8a83ee7121010ffc165c9598729c2dbb35).
#
# Scope (bounded, no other changes):
# - One variant only: helper_mt_min_cpu0, drafting OFF.  It is the same arm as
#   the reviewed draft_on sibling with the drafter stripped (--dflash and its
#   path), so adaptation stays live and the pair is matched.  variant_config
#   reproduces that config unchanged and adds --warm-repeat-determinism exactly
#   once (the freeze is the flag's own; argv freeze flags are refused).
# - The window engine is pinned at the CLI: an explicit absolute staged
#   production-layout directory (rpcw-hip/strata engine plus companion
#   rpcw-cuda/strata-expert-helper, the layout launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
#   resolves via STRATA_PROD_BIN) and the engine sha256, both explicit
#   arguments.  Only safe reviewed characters are accepted (paths are
#   interpolated into launcher shell strings via env assignment).
# - The pinned companion helper sha256
#   bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b, the
#   original custom rocBLAS, the frozen payload/workload, loop passes 2,
#   cache-off, the launch mechanism and the dedicated restore are unchanged.
#   Restore stays usable on an existing output path.
# - Refusals: any other arm/variant, diagnostic or confounding environment
#   variables present at start, a stale output directory for run, unknown
#   arguments, more than one lost replay.
# - Boot proof (exact texts from generate.cpp @0e8782e2): the flag in the
#   started argv line; the ON read-back line (line 4806) with prefill CPU share
#   read-back 0.0 and STRATA_IQ_MT_MIN read-back 1; the claim batch read-back 1
#   line (line 10416) - a missing line is a BOOT FAILURE, not a lost setting
#   (any other claim-batch value makes the engine exit 2 before serving); any
#   warm-repeat-determinism refusal line (tuning tables, helper pipeline
#   windows, read-back mismatch) or atomics "pin FAILED" line fails closed.
# - Per leg, before any clean pass or completed mismatch: all 3 legs valid,
#   one common nonnull engine PID + start ticks + engine sha, usage prompt
#   tokens 154734 with zero cached reuse, exactly one completed serving summary
#   line with zero reuse, the wanted payload sha, no retry/nonfinite markers,
#   nonempty raw token ids matching the usage completion count whose saved file
#   hash matches the record, helper requests > 0 with zero timeouts and zero
#   fallbacks, warm_repeat_determinism=1 AND helper_busy=0 AND drafts offered
#   exactly 0 AND drafts accepted exactly 0 with accepted <= offered, all on
#   the same completed serve line (the drafting-off inversion of the base's
#   > 0 requirement).  Bad capture or evidence is invalid_evidence (rerun
#   once at most); it is never a pass and never a completed mismatch.
# - Pass gate: warm_repeat_1 vs warm_repeat_2 byte-for-byte (warmup and the
#   frozen 699-token drafting-off reference are informational only).
# - Stated limits (recorded, not gates): the flag does not pin the helper's
#   arithmetic (the helper is a separate process running device kernels,
#   generate.cpp note); helper process identity is a best-effort /proc scan,
#   the helper= stats on the completed serve line are authoritative; the
#   prefill-GEMM and loop-BLAS "pin took" lines are created lazily and are
#   re-checked after the legs; /proc environ cannot show engine setenv values.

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
PROD_ENGINE = ROOT / "run/candidate-pin-20261210-elide-devbuf/rpcw-hip/strata"
PROD_ENGINE_SHA = "54af717a24a0353758252c25ff43c5555fff05c26062f84daae73875f8cd8126"
ROCBLAS = Path("/home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1")
ROCBLAS_SHA = "2689620a99fa1ceafe7e5acbeb9e628ba6e366f64b71210a45e56143b84c9aab"
HELPER_REL = "rpcw-cuda/strata-expert-helper"
HELPER_SHA = "bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b"
HEALTH = "http://127.0.0.1:8009/health"
MODEL = "swift-1.5-ud-iq3xxs-managed"
FROZEN_PAYLOAD_SHA = "1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581"
FROZEN_TOKEN_SHA = "2e24229a3f20a8d54b9e3183958675b7fbf20a38180929e3ec96323e4fd9154b"
FROZEN_TOKEN_COUNT = 699
LEG_NAMES = ("warmup", "warm_repeat_1", "warm_repeat_2")
VARIANT = "helper_mt_min_cpu0"
KNOWN_VARIANTS = (VARIANT,)
USAGE_PROMPT_TOKENS = 154734
WARM_FLAG = "--warm-repeat-determinism"
AMBIENT_REFUSE_ENV = (
    "STRATA_CLAIM_BATCH", "STRATA_VERIFY_PROFILE", "STRATA_WINDOW_POPULATE",
    "STRATA_ROCBLAS_TUNING", "STRATA_HIPBLASLT_TUNING", "STRATA_HIPBLASLT_TABLE",
    "STRATA_HELPER_PIPELINE_WINDOWS", "STRATA_PREFILL_ATOMICS", "STRATA_IQ_MT_MIN",
    "STRATA_PREFILL_CPU_SHARE", "STRATA_PREFILL_HELPER", "STRATA_POOL_SCAN_RESIST",
)
SAFE_PATH_RE = re.compile(r"/[A-Za-z0-9][A-Za-z0-9_./+-]*")
SAFE_OUT_RE = re.compile(r"/?[A-Za-z0-9][A-Za-z0-9_./+-]*")
ENGINE_SHA_RE = re.compile(r"[0-9a-f]{64}")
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
              "--conversation-cache-evict-page-cache", "--conversation-cache-ram-mib",
              "--conversation-cache-min-tokens", "--conversation-cache-park-gain")
PROMPT_RE = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read")
TOKEN_RE = re.compile(r"^T(?: \d+)? (\d+)$", re.M)
STARTED_RE = re.compile(r"engine started: (.*)")
SERVE_COMPLETED_RE = re.compile(r"strata serve: prompt \d+ tokens =")
HELPER_RE = re.compile(r"helper=reqs=(\d+) rows=(\d+) bytes=(\d+) timeouts=(\d+) fallbacks=(\d+)")
WARM_RE = re.compile(r" warm_repeat_determinism=(\d+) helper_busy=(\d+)")
DRAFTS_RE = re.compile(r"drafts accepted (\d+) of (\d+)")
IDENT_RE = re.compile(r"spec=(\d+) mtp_max=(\d+) lookup=(\d+)")
SHARE_RB_RE = re.compile(r"prefill CPU share off \(read-back ([0-9.]+)\)")
MTMIN_RB_RE = re.compile(r"STRATA_IQ_MT_MIN=1 \(read-back (\d+)\)")
CLAIM_BATCH_OK = "helper busy answers fail the request; claim batch read-back 1"
ON_READBACK_MARK = "--warm-repeat-determinism ON:"
REFUSAL_SNIPPETS = (
    "--warm-repeat-determinism: STRATA_ROCBLAS_TUNING is set",
    "--warm-repeat-determinism: STRATA_HIPBLASLT_TUNING is set",
    "--warm-repeat-determinism: STRATA_HIPBLASLT_TABLE=",
    "--warm-repeat-determinism: STRATA_HELPER_PIPELINE_WINDOWS=",
    "--warm-repeat-determinism: read-back mismatch:",
)
RETRY_MARKERS_CI = ("non-finite", "retry")
RETRY_MARKERS_CS = ("NaN", "-nan")
EVIDENCE_LIMITATIONS = (
    "the flag does not pin the expert helper's arithmetic: the helper is a "
    "separate process running device kernels (generate.cpp note at the ON block)",
    "helper process identity is a best-effort /proc scan; the helper= stats on "
    "the completed serving line are the authoritative helper evidence",
    "the prefill-GEMM and loop-BLAS 'pin took' lines are created lazily; they "
    "are accepted from boot or post-leg full-log scans and a 'pin FAILED' line "
    "fails closed at any scan time",
    "/proc environ cannot show values the engine sets at runtime with setenv",
)

OUT = LADDER
ENGINE = None          # set at runtime from --engine-dir (staged production layout)
ENGINE_SHA = None      # set at runtime from --engine-sha
HELPER = None          # set at runtime: <engine-dir>/rpcw-cuda/strata-expert-helper

_spec = importlib.util.spec_from_file_location("phw", FROZEN / "phase0_window.py")
phw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(phw)


class BootFailed(RuntimeError):
    pass


class LegInvalid(RuntimeError):
    pass


class StopRequested(Exception):
    pass

class PortOccupied(BootFailed):
    pass

GPU_MARKERS = ("HW Exception by GPU", "reason :", "VRAM free", "pin FAILED")
BUCKETS = {
    "port_occupied_burn": None,
    "transient_engine_crash": "transient",
    "transient_engine_hang": "transient",
    "transient_boot_launch": "transient",
    "engine_pid_gone": "transient",
    "health_lost_between_legs": "transient",
    "engine_process_changed": "transient",
    "leg_timeout": "transient",
    "infra_unknown": "transient",
    "invalid_evidence": "evidence",
    "invalid_drafts": "evidence",
    "deterministic_path_or_config": "lost_replay",
    "deterministic_config_or_gate": "lost_replay",
    "deterministic_data": "lost_replay",
}

def last_log_lines(p: Path, n: int) -> list:
    try:
        raw = p.read_bytes().replace(b"\x00", b"").decode(errors="replace")
        return raw.splitlines()[-n:]
    except OSError:
        return []

def gpu_error_lines(adir: Path) -> list:
    out = []
    for name in ("logs/engine.log", "logs/boot-window.log"):
        for ln in last_log_lines(adir / name, 400):
            if any(m in ln for m in GPU_MARKERS):
                out.append(ln.strip()[:400])
    return out[:40]

def leg_failure_text(adir: Path, err: str) -> str:
    parts = [err]
    for p in sorted((adir / "records").glob("leg_*.json")):
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        parts.append(str(r.get("http_error") or ""))
        parts.append("same_process=" + str(r.get("same_process")))
    return "\n".join(parts)

def classify_boot_failure(text: str) -> str:
    if "health timeout" in text or "engine pid not found" in text:
        if any(m in text for m in GPU_MARKERS):
            return "transient_boot_launch"
        for m in ("it needs --native", "No such file or directory",
                  "REFUSING: existing socket", "usage:"):
            if m in text:
                return "deterministic_path_or_config"
        return "infra_unknown"
    return "deterministic_config_or_gate"

def classify_leg_failure(text: str) -> str:
    if "stopped unexpectedly" in text or "same_process=False" in text:
        return "transient_engine_crash"
    if "said nothing for" in text:
        return "transient_engine_hang"
    if "timed out" in text:
        return "leg_timeout"
    return "infra_unknown"

def classify_runtime_error(text: str) -> str:
    if "engine pid gone" in text:
        return "engine_pid_gone"
    if "health lost between legs" in text:
        return "health_lost_between_legs"
    return "infra_unknown"

def classify_leg_records(records: list | None) -> str:
    for r in records or []:
        if r.get("valid"):
            continue
        txt = (r.get("http_error") or "") + " same_process=" + str(r.get("same_process"))
        return classify_leg_failure(txt)
    return "infra_unknown"

def drain_ok() -> bool:
    for d in Path("/proc").glob("[0-9]*"):
        try:
            exe = os.readlink(str(d / "exe"))
        except OSError:
            continue
        if exe.endswith(("rpcw-hip/strata", "rpcw-cuda/strata-expert-helper")):
            return False
        try:
            cmd = (d / "cmdline").read_bytes()
        except OSError:
            continue
        if b"serve/server.py" in cmd or b"pair_supervisor.py" in cmd:
            return False
    try:
        pid = json.loads((ROOT / "run/prod-swift15-f16kv-mixed-supervisor.json")
                         .read_text()).get("supervisor_pid")
        if pid and b"pair_supervisor.py" in Path(f"/proc/{pid}/cmdline").read_bytes():
            return False
    except (OSError, ValueError):
        pass
    for sock in ("run/prod-iq3xxs-ud-mixed.sock", "run/prod-iq3xxs-ud-mixed2.sock"):
        if (ROOT / sock).exists():
            return False
    return True

def ensure_drained() -> bool:
    if stop_stack() == 0 and drain_ok():
        return True
    time.sleep(30)
    if stop_stack() != 0:
        return False
    return drain_ok()

def write_failure_json(adir: Path, att: dict, records: list | None) -> None:
    d = {"attempt": att.get("attempt"), "fail_class": att.get("fail_class"),
         "signature": att.get("signature"), "retry_of": att.get("retry_of"),
         "gpu_error_lines": gpu_error_lines(adir),
         "engine_log_tail": last_log_lines(adir / "logs/engine.log", 40),
         "boot_window_log_tail": last_log_lines(adir / "logs/boot-window.log", 40),
         "drain": att.get("drain")}
    if records is not None:
        d["legs"] = [{"leg": r.get("leg"), "http_status": r.get("http_status"),
                      "http_error": (r.get("http_error") or "")[:500],
                      "same_process": r.get("same_process"), "mem": r.get("mem")}
                     for r in records]
    else:
        legs = []
        for p in sorted((adir / "records").glob("leg_*.json")):
            try:
                r = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            legs.append({"leg": r.get("leg"), "http_status": r.get("http_status"),
                         "http_error": (r.get("http_error") or "")[:500],
                         "same_process": r.get("same_process"), "mem": r.get("mem")})
        if legs:
            d["legs"] = legs
    try:
        (adir / "records/failure.json").write_text(json.dumps(d, indent=1))
    except OSError:
        pass

def new_outcome(variant: str, lost_reruns: int) -> dict:
    return {"variant": variant, "attempts": [], "retries_used": 0, "burns": 0,
            "budgets": {"transient": 1, "evidence": lost_reruns, "lost_replay": lost_reruns},
            "bucket_used": {"transient": 0, "evidence": 0, "lost_replay": 0},
            "cap": lost_reruns + 2}

def retry_of_field(outcome: dict) -> dict | None:
    lf = outcome.get("last_fail")
    if not lf:
        return None
    return {"attempt": lf["attempt"], "fail_class": lf["fail_class"]}

def declare_lost(outcome: dict, att: dict, fail_class: str) -> None:
    outcome["status"] = "lost"
    outcome["lost_cause"] = {"fail_class": fail_class, "attempt": att.get("attempt"),
                             "signature": att.get("signature")}

def may_retry(outcome: dict, att: dict, fail_class: str) -> bool:
    bucket = BUCKETS.get(fail_class, "transient")
    if bucket is None:
        prev = outcome["attempts"][-2] if len(outcome["attempts"]) >= 2 else None
        if prev is not None and prev.get("real_attempt") is False:
            declare_lost(outcome, att, fail_class)
            return False
        if outcome["burns"] > 0:
            declare_lost(outcome, att, fail_class)
            return False
        outcome["burns"] += 1
        att["real_attempt"] = False
        log(f"VARIANT {outcome['variant']} attempt {att['attempt']}: burn ({fail_class}); free, once")
        return True
    budget = outcome["budgets"].get(bucket, 0)
    used = outcome["bucket_used"].get(bucket, 0)
    real_started = sum(1 for a in outcome["attempts"] if a.get("real_attempt", True))
    if real_started >= outcome["cap"]:
        declare_lost(outcome, att, fail_class)
        return False
    if used >= budget:
        declare_lost(outcome, att, fail_class)
        return False
    outcome["bucket_used"][bucket] = used + 1
    outcome["retries_used"] += 1
    log(f"VARIANT {outcome['variant']} attempt {att['attempt']}: {fail_class} -> retry {used + 1}/{budget} of {bucket}")
    return True

def retry_gate(outcome: dict, att: dict, adir: Path, fail_class: str,
               records: list | None = None) -> bool:
    att["fail_class"] = fail_class
    att["signature"] = (att.get("error") or fail_class)[:120]
    att["gpu_error_lines"] = gpu_error_lines(adir)
    outcome["last_fail"] = {"attempt": att["attempt"], "fail_class": fail_class}
    if not may_retry(outcome, att, fail_class):
        write_failure_json(adir, att, records)
        return False
    drained = ensure_drained()
    att["drain"] = drained
    if not drained:
        att["fail_class"] = "infra_drain_failed"
        declare_lost(outcome, att, "infra_drain_failed")
        write_failure_json(adir, att, records)
        return False
    write_failure_json(adir, att, records)
    return True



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


def http_post_chat(msgs: list, max_tokens: int, timeout: float = 1800.0):
    body = json.dumps({
        "model": MODEL, "messages": msgs, "max_tokens": max_tokens,
        "temperature": 0.0, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8009/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode()), "", round(time.time() - t0, 2)
    except urllib.error.HTTPError as e:
        return e.code, "", e.read().decode()[-2000:], round(time.time() - t0, 2)
    except Exception as e:
        return None, "", str(e)[-2000:], round(time.time() - t0, 2)


def engine_pid(expected: Path | None = None) -> int | None:
    if expected is None:
        expected = ENGINE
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


def helper_proc_identity() -> dict | None:
    # Best effort only: the helper is a separate process the launcher spawns; if
    # it is mid-restart at scan time this returns None and the per-request
    # helper= stats on the completed serving line stay the authoritative
    # helper evidence.
    if HELPER is None:
        return None
    for d in Path("/proc").glob("[0-9]*"):
        try:
            if Path(os.readlink(d / "exe")).resolve() == HELPER.resolve():
                with open(f"/proc/{d.name}/stat", "rb") as f:
                    stat = f.read().decode(errors="replace")
                ticks = int(stat.rsplit(")", 1)[1].split()[19])
                return {"pid": int(d.name), "exe": str(HELPER), "stat_start_ticks": ticks}
        except OSError:
            continue
    return None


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
    # The "drafting" parameter keeps the config assembly mechanically identical
    # to the reviewed original.  This sibling applies drafting off
    # unconditionally in its own block below, not through that parameter.
    cfg = base_config()
    # The base config carries the OLD engine (live_3's stack-s123-r2 build):
    # the server starts the config's "exe" field, so the staged engine must
    # replace it in every field that names an engine path or sha, or the
    # window boots the old engine which exits on --warm-repeat-determinism.
    cfg["exe"] = str(ENGINE)
    if isinstance(cfg.get("engine"), dict):
        cfg["engine"]["path"] = str(ENGINE)
        cfg["engine"]["sha256"] = ENGINE_SHA
        if "source" in cfg["engine"]:
            cfg["engine"]["source"] = str(ENGINE)
    env = cfg.setdefault("env", {})
    args = list(cfg["args"])
    if drafting == "off" or variant == "no_spec_frozen":
        for f in DFLASH_ARGS:
            args = strip_flag_value(args, f)
    # DRAFTING OFF, applied unconditionally (this file has exactly one arm).
    # Drafting is one knob but two argv words: --dflash plus its artifact path,
    # so both go together.  --dflash-block is inert once the drafter is off
    # (its validation sits inside the dflash artifact's load block, which never
    # runs), and it is stripped here rather than left as a stale drafting token
    # in the started line.
    # --suffix-draft 0 is NOT stripped on purpose: stripping it reverts the
    # engine default to 3, which widens the verified width from 5 to 7 and
    # would be a second, unintended change.  The positive identity gate in
    # boot() refuses that mis-strip instead of trusting an absence test.
    args = strip_flag_value(args, "--dflash")
    args = strip_flag_value(args, "--dflash-block")
    if variant == "helper_no_spec_mt_min":
        for f in ("--dflash", "--dflash-block"):
            args = strip_flag_value(args, f)
        args = strip_flag_value(args, "--spec")
        args = strip_flag_value(args, "--suffix-draft")
        args += ["--spec", "5", "--suffix-draft", "0"]
        # HAZARD, recorded not fixed: the dormant branch at lines 616 and 617 strips
        # --suffix-draft when drafting is off; both call sites pass "on" so it stays inert
        # and the fixed 0 survives, and boot()'s identity gate would catch a later activation.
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
    if WARM_FLAG in args:
        log(f"REFUSING: {WARM_FLAG} already present in the base config args")
        sys.exit(2)
    args += [WARM_FLAG]   # added exactly once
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


def draft_off_arg_gates(started_lines: list) -> list:
    # Drafting OFF plus the opt-in flag, proven on the actual started argv line.
    problems = []
    if not started_lines:
        return ["no engine started line found in the boot log"]
    tokens = started_lines[-1].split()

    def flag_values(flag):
        return [tokens[i + 1] for i, t in enumerate(tokens[:-1]) if t == flag]

    n_flag = sum(1 for t in tokens if t == WARM_FLAG)
    if n_flag != 1:
        problems.append(f"{WARM_FLAG} appears {n_flag} times in the started line, expected exactly 1")
    if "--dflash" in tokens:
        problems.append("drafting off: started line still has --dflash")
    if flag_values("--spec") != ["5"]:
        problems.append(f"drafting off: --spec={flag_values('--spec')!r} expected ['5']")
    if flag_values("--suffix-draft") != ["0"]:
        problems.append(f"drafting off: --suffix-draft={flag_values('--suffix-draft')!r} expected ['0']")
    if flag_values("--loop-passes") != ["2"]:
        problems.append(f"loop passes: --loop-passes={flag_values('--loop-passes')!r} expected ['2']")
    if flag_values("--conversation-cache-mib") != ["0"]:
        problems.append(f"cache off: --conversation-cache-mib={flag_values('--conversation-cache-mib')!r} expected ['0']")
    if flag_values("--prompt-cache") != ["0"]:
        problems.append(f"cache off: --prompt-cache={flag_values('--prompt-cache')!r} expected ['0']")
    if flag_values("--pcie-frac") != ["0"]:
        problems.append(f"--pcie-frac={flag_values('--pcie-frac')!r} expected ['0']")
    # The verified base config has the adaptive freeze flags ABSENT for this
    # variant; the freeze is internal to the flag (belt: refuse argv freeze).
    if "--adapt-min-gain" in tokens or "--adapt-swaps" in tokens:
        problems.append("base config must NOT carry --adapt-min-gain/--adapt-swaps "
                        "for helper_mt_min_cpu0 (the freeze is the flag's own)")
    return problems


def pin_scan(log_path: Path) -> dict:
    # Full-log scan (null bytes stripped).  The ON read-back and claim batch
    # lines print at boot; the prompt-GEMM and loop-BLAS "pin took" lines are
    # created lazily, so their presence is accepted from boot or post-leg scans.
    # A "pin FAILED" line or a warm-repeat-determinism refusal line fails
    # closed at any scan time.
    with open(log_path, "rb") as f:
        raw = f.read()
    text = raw.replace(b"\x00", b"").decode(errors="replace")
    lines = text.splitlines()
    on_lines = [ln for ln in lines if ON_READBACK_MARK in ln]
    share_zero = any(
        (m := SHARE_RB_RE.search(ln)) and float(m.group(1)) == 0.0
        for ln in on_lines)
    mtmin_one = any(
        (m := MTMIN_RB_RE.search(ln)) and int(m.group(1)) == 1
        for ln in on_lines)
    return {
        "pin_failed": [ln for ln in lines if "pin FAILED" in ln],
        "prefill_pin_took": [ln for ln in lines
                             if "strata prefill gemm" in ln and "(the pin took)" in ln],
        "loop_pin_took": [ln for ln in lines
                          if "strata loop_adapter" in ln and "(the pin took)" in ln],
        "on_readback": on_lines,
        "on_readback_share_zero": bool(share_zero),
        "on_readback_mtmin_one": bool(mtmin_one),
        "claim_batch_1": [ln for ln in lines if CLAIM_BATCH_OK in ln],
        "identity_lines": [m.groups() for ln in lines for m in [IDENT_RE.search(ln)] if m],
        "refusal_lines": [ln for ln in lines if any(s in ln for s in REFUSAL_SNIPPETS)],
    }


def boot(adir: Path, variant: str) -> dict:
    ok, why = wait_health(5)
    if ok:
        raise PortOccupied("something already serves :8009 before the window boot")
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
        "engine_sha_expected": ENGINE_SHA,
        "helper_disk_sha256": sha256_file(HELPER),
        "helper_sha_expected": HELPER_SHA,
        "helper_proc": helper_proc_identity(),
        "helper_proc_limitation": "best-effort scan of /proc for the companion helper exe; "
                                  "None here is not a failure, the helper= stats on the "
                                  "completed serving line are the authoritative helper evidence",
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
        problems.append(f"engine sha {info['sha256']} != pinned {ENGINE_SHA}")
    if info["exe"] != os.path.realpath(ENGINE):
        problems.append(f"engine exe {info['exe']} != pinned {os.path.realpath(ENGINE)}")
    if identity["helper_disk_sha256"] != HELPER_SHA:
        problems.append(f"companion helper sha {identity['helper_disk_sha256']} != pinned {HELPER_SHA}")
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
         f"grep -iE 'engine started|loop plan audit|rocblas|adaptive swaps|swaps/window|"
         f"warm-repeat-determinism|claim batch|atomics disallowed|read-back mismatch' | tail -200"],
        capture_output=True, text=True).stdout
    (adir / "records/boot_log_markers.txt").write_text(markers)
    started_lines = STARTED_RE.findall(markers.replace("[strata] ", ""))
    vgates = variant_gates(variant, envr, started_lines)
    problems += vgates
    problems += draft_off_arg_gates(started_lines)
    identity["started_lines"] = started_lines[-1:]
    identity["variant_gates"] = vgates
    pin = pin_scan(adir / "logs/engine.log")
    identity["pin_scan"] = pin
    identity["pin_scan_limitation"] = (
        "the prefill-GEMM and loop-BLAS 'pin took' lines are created lazily; their "
        "boot presence is recorded here and their absence is re-checked after the "
        "legs and fails closed there; a 'pin FAILED' line or a warm-repeat-"
        "determinism refusal line fails closed now")
    if pin["refusal_lines"]:
        problems.append("warm-repeat-determinism refusal line in the engine log; "
                        "the engine should have exited before serving (fail closed): "
                        + pin["refusal_lines"][-1][:200])
    if pin["pin_failed"]:
        problems.append("atomics 'pin FAILED' line in the engine log; refusing to run (fail closed)")
    if not pin["on_readback"]:
        problems.append("engine log lacks the --warm-repeat-determinism ON read-back line at boot")
    else:
        if not pin["on_readback_share_zero"]:
            problems.append("ON read-back line lacks prefill CPU share read-back 0.0")
        if not pin["on_readback_mtmin_one"]:
            problems.append("ON read-back line lacks STRATA_IQ_MT_MIN read-back 1")
    if not pin["claim_batch_1"]:
        problems.append("engine log lacks the claim batch read-back 1 line (line 10416); "
                        "any other claim-batch value exits 2 before serving: boot failure")
    # ARM IDENTITY, POSITIVE: the engine's own INFO line, not the absence of an
    # argument.  A mis-stripped arm that also loses --suffix-draft 0 reverts the
    # default to 3 and prints spec=7 mtp_max=5, which passes an absence test and
    # fails the real requirement, so it is refused here before any leg runs.
    ident = pin["identity_lines"]
    if not ident:
        problems.append("engine log lacks the INFO identity line (spec=/mtp_max=/lookup=); "
                        "the arm's identity cannot be proven: boot failure")
    elif not any(tuple(g) == ("5", "0", "0") for g in ident):
        problems.append(f"arm identity {ident[0]!r} is not spec=5 mtp_max=0 lookup=0; "
                        "spec=7 mtp_max=5 means the arm is mis-stripped (--suffix-draft 0 "
                        "lost, the default of 3 widened the width): refusing the arm")
    # NO draft-gate busy latch is added, same treatment as the draft_on sibling.
    # A drafting arm's busy latch is unreachable here: the launcher does not
    # export the variable that puts drafting on the helper, so it could never
    # fire and adding one would be dead code.  The conclusive on-log test that
    # drafting is local is therefore the ABSENCE of the engine's
    # "draft-helper: ... advertised no drafter lane (start it with --dflash)"
    # line, which needs no gate of its own; the positive identity gate above is
    # this arm's actual proof.
    st, body = http_get(HEALTH)
    identity["health"] = {"status": st, "body": body}
    identity["problems"] = problems
    (adir / "records/boot_identity.json").write_text(json.dumps(identity, indent=1))
    (adir / "records/pin_scan_boot.json").write_text(json.dumps(pin, indent=1))
    log("boot identity: " + ("; ".join(problems) if problems else "ALL GATES PASS"))
    if problems:
        raise BootFailed("; ".join(problems))
    return identity


def build_msgs() -> list:
    docs = phw.build_documents(seed=20261208, doc_tokens=160000, small_doc_tokens=80000)
    return [{"role": "user", "content": docs["doc_a"] + phw.Q_A1}]


def run_legs(adir: Path) -> list:
    token_log = adir / "tokens.txt"
    log_path = adir / "logs/engine.log"
    msgs = build_msgs()
    payload_sha = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()
    if payload_sha != FROZEN_PAYLOAD_SHA:
        raise LegInvalid(f"payload sha {payload_sha} != frozen {FROZEN_PAYLOAD_SHA}")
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
            status, out, err, seconds = http_post_chat(msgs, 3600)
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
            completed_serve = [ln for ln in leg_text.splitlines()
                               if SERVE_COMPLETED_RE.search(ln) and PROMPT_RE.search(ln)]
            done_lines = [ln for ln in leg_text.splitlines() if "DONE" in ln]
            markers = [ln for ln in leg_text.splitlines()
                       if any(m.lower() in ln.lower() for m in RETRY_MARKERS_CI)
                       or any(m in ln for m in RETRY_MARKERS_CS)]
            same_proc = before_proc["pid"] == (after_proc or {}).get("pid") and \
                before_proc["stat_start_ticks"] == (after_proc or {}).get("stat_start_ticks", -1)
            valid = status == 200 and bool(answer) and same_proc
            rec = {
                "leg": name, "engine_pid": pid, "proc_before": before_proc,
                "proc_after": after_proc, "same_process": same_proc, "valid": valid,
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
                "completed_serve_line_count": len(completed_serve),
                "completed_serve_lines": completed_serve[:5],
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
                raise LegInvalid(
                    f"{name}: status={status} answer_empty={not answer} same_process={same_proc}")
            if name != LEG_NAMES[-1]:
                ok, why = wait_health(180)
                if not ok:
                    raise RuntimeError(f"health lost between legs: {why}")
                time.sleep(10)
    finally:
        cleanup_sess(adir)
    return records


def leg_evidence(r: dict, adir: Path) -> dict:
    name = r["leg"]
    g = {}
    g["same_process"] = bool(r.get("same_process"))
    g["no_retry_markers"] = not (r.get("retry_markers") or [])
    g["usage_prompt_154734"] = r.get("prompt_tokens") == USAGE_PROMPT_TOKENS
    g["usage_cached_zero"] = (r.get("cached_tokens") or 0) == 0
    g["ids_nonempty"] = (r.get("token_count") or 0) > 0
    g["ids_match_completion"] = (r.get("token_count") is not None
                                 and r.get("completion_tokens") is not None
                                 and r.get("token_count") == r.get("completion_tokens"))
    saved = adir / f"records/leg_{name}.token-ids.txt"
    try:
        g["token_hash_saved_matches"] = sha256_file(saved) == r.get("token_ids_sha256")
    except OSError:
        g["token_hash_saved_matches"] = False
    lines = r.get("completed_serve_lines") or []
    g["one_completed_serve_line"] = len(lines) == 1
    serve_keys = ("serve_prompt_154734", "serve_zero_reuse", "helper_reqs_gt0",
                  "helper_timeouts_zero", "helper_fallbacks_zero", "warm_flag_proof",
                  "helper_busy_zero", "drafts_offered_gt0", "drafts_accepted_gt0",
                  "drafts_counts_valid")
    if len(lines) == 1:
        ln = lines[0]
        m = PROMPT_RE.search(ln)
        g["serve_prompt_154734"] = bool(m) and int(m.group(1)) == USAGE_PROMPT_TOKENS
        g["serve_zero_reuse"] = bool(m) and int(m.group(2)) == 0
        hm = HELPER_RE.search(ln)
        g["helper_reqs_gt0"] = bool(hm) and int(hm.group(1)) > 0
        g["helper_timeouts_zero"] = bool(hm) and int(hm.group(4)) == 0
        g["helper_fallbacks_zero"] = bool(hm) and int(hm.group(5)) == 0
        wm = WARM_RE.search(ln)
        g["warm_flag_proof"] = bool(wm) and wm.group(1) == "1"
        g["helper_busy_zero"] = bool(wm) and wm.group(2) == "0"
        dm = DRAFTS_RE.search(ln)
        accepted = int(dm.group(1)) if dm else -1
        offered = int(dm.group(2)) if dm else -1
        # INVERTED for the drafting-off arm: with no drafter the engine reports
        # "drafts accepted 0 of 0".  The base's > 0 requirement would hard-fail
        # every leg of this arm as invalid evidence for a reason unrelated to
        # the measurement, so the requirement becomes exactly 0 of 0.  It is
        # inverted, never dropped: the keys stay, so the record still shows the
        # gate and its result.  A missing line (-1) fails closed.
        g["drafts_offered_gt0"] = offered == 0
        g["drafts_accepted_gt0"] = accepted == 0
        g["drafts_counts_valid"] = 0 <= accepted <= offered
    else:
        for k in serve_keys:
            g[k] = False
    return g


def pin_evidence_gates(boot_pin: dict, after_pin: dict) -> dict:
    return {
        "pin_failed_absent": not (boot_pin.get("pin_failed") or after_pin.get("pin_failed")),
        "refusal_lines_absent": not (boot_pin.get("refusal_lines") or after_pin.get("refusal_lines")),
        "on_readback_present": bool(boot_pin.get("on_readback")),
        "on_readback_share_zero": bool(boot_pin.get("on_readback_share_zero")),
        "on_readback_mtmin_one": bool(boot_pin.get("on_readback_mtmin_one")),
        "claim_batch_1_present": bool(boot_pin.get("claim_batch_1")),
        "prefill_pin_took_present": bool(boot_pin.get("prefill_pin_took") or after_pin.get("prefill_pin_took")),
        "loop_pin_took_present": bool(boot_pin.get("loop_pin_took") or after_pin.get("loop_pin_took")),
    }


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
            sha = r["proc_before"].get("sha256")
            if pid is None or ticks is None or not sha:
                vals.append(None)
                continue
            vals.append({"pid": pid, "stat_start_ticks": ticks, "engine_sha256": sha})
        same = all(v is not None for v in vals) and \
            len({(v["pid"], v["stat_start_ticks"], v["engine_sha256"]) for v in vals}) == 1
        return {"pass": bool(same), "legs": dict(zip(LEG_NAMES, vals))}

    warm_gate = cmp("warm_repeat_1", "warm_repeat_2")
    one = one_engine()
    warm_gate["pass"] = bool(warm_gate["pass"] and one["pass"])
    evidence = {name: leg_evidence(r, adir) for name, r in by.items()}
    missing_evidence = [name for name in LEG_NAMES if name not in evidence]
    return {
        "warm_gate_repeat1_vs_repeat2": warm_gate,
        "one_engine_process_all_legs": one,
        "evidence": evidence,
        "evidence_missing_legs": missing_evidence,
        "warmup_vs_repeat1": {**cmp("warmup", "warm_repeat_1"), "informational": True},
        "vs_frozen_699": {"informational": True,
                          "note": "this arm is drafting off like the frozen reference, "
                                  "but the match is recorded, never gated",
                          "legs": vs_frozen},
        "frozen_reference": {"token_ids_sha256": FROZEN_TOKEN_SHA, "token_ids_count": FROZEN_TOKEN_COUNT},
    }


def stop_stack() -> int:
    log("stop-all: stopping the window stack")
    r = subprocess.run(["bash", "-c", str(STOP_ALL)], capture_output=True, text=True)
    return 0 if r.returncode == 0 else (r.returncode or 1)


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


def stale_run_refusal() -> str | None:
    # Run only into a fresh directory.  Prepare scaffolding (configs, empty
    # logs/records, window-config.json) does not count as stale; prior RESULTS
    # do.  Restore stays usable on any existing path.
    if not OUT.exists():
        return None
    for marker in ("ladder_status.json", "ladder_verdict.json"):
        if (OUT / marker).exists():
            return f"{marker} present in {OUT}"
    vdir = OUT / VARIANT
    if vdir.exists():
        for residue in ("tokens.txt", "logs/engine.log", "logs/boot-window.log",
                        "records/boot_identity.json"):
            if (vdir / residue).exists():
                return f"prior attempt residue {vdir / residue} present"
    return None


def validate_pins() -> None:
    bin_dir = str(ENGINE.parents[1])
    if not SAFE_PATH_RE.fullmatch(bin_dir) or ".." in bin_dir.split("/"):
        log(f"REFUSING engine dir: unsafe characters for shell interpolation: {bin_dir}")
        sys.exit(2)
    if not ENGINE.exists() or not ENGINE.is_file():
        log(f"REFUSING: pinned engine missing on disk: {ENGINE}")
        sys.exit(2)
    if not HELPER.exists() or not HELPER.is_file():
        log(f"REFUSING: pinned companion helper missing on disk: {HELPER}")
        sys.exit(2)
    eng_sha = sha256_file(ENGINE)
    if eng_sha != ENGINE_SHA:
        log(f"REFUSING: engine sha {eng_sha} != CLI-pinned {ENGINE_SHA}")
        sys.exit(2)
    helper_sha = sha256_file(HELPER)
    if helper_sha != HELPER_SHA:
        log(f"REFUSING: companion helper sha {helper_sha} != pinned {HELPER_SHA}")
        sys.exit(2)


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
        cfg = variant_config(variant, "on", adir)
        (OUT / "configs" / f"{variant}.json").write_text(json.dumps(cfg, indent=1))
        log(f"config written: configs/{variant}.json ({len(cfg['args'])} args, "
            f"{WARM_FLAG} added once, drafting off)")
    validate_pins()
    assert sha256_file(ROCBLAS) == ROCBLAS_SHA, "custom rocblas sha mismatch"
    log("prepared: engine + companion helper + rocblas pins verified")


def run_variant(variant: str, lost_reruns: int) -> dict:
    outcome = new_outcome(variant, lost_reruns)
    i = 0
    while True:
        if stop_requested():
            log("STOP file found; ending the ladder")
            raise StopRequested(variant)
        if i > 0 and sum(1 for a in outcome["attempts"]
                         if a.get("real_attempt", True)) >= outcome["cap"]:
            lf = outcome.get("last_fail") or {}
            outcome["status"] = "lost"
            outcome["lost_cause"] = {"fail_class": lf.get("fail_class", "unknown"),
                                     "attempt": lf.get("attempt")}
            return outcome
        adir = attempt_dir(variant, i)
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "logs").mkdir(exist_ok=True)
        (adir / "records").mkdir(exist_ok=True)
        att = {"attempt": i, "dir": str(adir), "real_attempt": True,
               "fail_class": None, "signature": None, "retry_of": retry_of_field(outcome),
               "gpu_error_lines": [], "drain": None}
        outcome["attempts"].append(att)
        log(f"VARIANT {variant} attempt {i} -> {adir.name}")
        try:
            identity = None
            variant_config(variant, "on", adir)
            (adir / "tokens.txt").touch()
            identity = boot(adir, variant)
            records = run_legs(adir)
            verdict = judge(records, adir)
            att["verdict"] = verdict
            after_pin = pin_scan(adir / "logs/engine.log")
            att["pin_scan_after"] = after_pin
            (adir / "records/pin_scan_after.json").write_text(json.dumps(after_pin, indent=1))
            invalid = [r["leg"] for r in records if not r.get("valid")]
            if invalid:
                att["status"] = "invalid_legs"
                att["invalid_legs"] = invalid
                log(f"VARIANT {variant} attempt {i}: invalid legs {invalid}; rerunning")
                if not retry_gate(outcome, att, adir, classify_leg_records(records), records):
                    if outcome.get("status") == "lost":
                        return outcome
                    continue
                i += 1
                continue
            if not verdict["one_engine_process_all_legs"]["pass"]:
                att["status"] = "invalid_legs"
                att["invalid_legs"] = ["one_engine_process_all_legs"]
                log(f"VARIANT {variant} attempt {i}: engine process or sha changed between legs; setting lost; rerunning")
                if not retry_gate(outcome, att, adir, "engine_process_changed"):
                    if outcome.get("status") == "lost":
                        return outcome
                    continue
                i += 1
                continue
            bad_evidence = [f"{leg}:{k}" for leg, gates in verdict["evidence"].items()
                            for k, ok in gates.items() if not ok]
            if verdict["evidence_missing_legs"]:
                bad_evidence += [f"missing:{leg}" for leg in verdict["evidence_missing_legs"]]
            pin_gates = pin_evidence_gates(identity["pin_scan"], after_pin)
            att["pin_evidence_gates"] = pin_gates
            bad_evidence += [f"pin:{k}" for k, ok in pin_gates.items() if not ok]
            att["evidence_limitations"] = list(EVIDENCE_LIMITATIONS)
            if bad_evidence:
                att["status"] = "invalid_evidence"
                att["invalid_evidence"] = bad_evidence
                (adir / "records/evidence.json").write_text(json.dumps(
                    {"leg_gates": verdict["evidence"], "pin_gates": pin_gates,
                     "bad": bad_evidence, "limitations": EVIDENCE_LIMITATIONS}, indent=1))
                log(f"VARIANT {variant} attempt {i}: bad capture/evidence ({len(bad_evidence)} gates); "
                    f"not a pass and not a completed mismatch; rerunning")
                if not retry_gate(outcome, att, adir, "invalid_evidence"):
                    if outcome.get("status") == "lost":
                        return outcome
                    continue
                i += 1
                continue
            (adir / "records/evidence.json").write_text(json.dumps(
                {"leg_gates": verdict["evidence"], "pin_gates": pin_gates, "bad": [],
                 "limitations": EVIDENCE_LIMITATIONS}, indent=1))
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
            if isinstance(e, PortOccupied):
                fail_class = "port_occupied_burn"
            else:
                fail_class = classify_boot_failure(att["error"] + "\n" +
                                                   "\n".join(last_log_lines(adir / "logs/engine.log", 40)) + "\n" +
                                                   "\n".join(last_log_lines(adir / "logs/boot-window.log", 40)))
            if not retry_gate(outcome, att, adir, fail_class):
                if outcome.get("status") == "lost":
                    return outcome
                continue
            i += 1
            continue
        except LegInvalid as e:
            att["status"] = "leg_invalid"
            att["error"] = str(e)[-400:]
            log(f"VARIANT {variant} attempt {i}: invalid leg: {att['error']}")
            fail_class = "deterministic_data" if "payload sha" in att["error"] else \
                classify_leg_failure(att["error"] + "\n" + leg_failure_text(adir, ""))
            if not retry_gate(outcome, att, adir, fail_class):
                if outcome.get("status") == "lost":
                    return outcome
                continue
            i += 1
            continue
        except RuntimeError as e:
            att["status"] = "attempt_error"
            att["error"] = str(e)[-400:]
            log(f"VARIANT {variant} attempt {i}: error: {att['error']}")
            if not retry_gate(outcome, att, adir, classify_runtime_error(att["error"])):
                if outcome.get("status") == "lost":
                    return outcome
                continue
            i += 1
            continue
        except StopRequested:
            raise
        except Exception as e:
            att["status"] = "attempt_error"
            att["error"] = str(e)[-400:]
            log(f"VARIANT {variant} attempt {i}: error: {att['error']}")
            if not retry_gate(outcome, att, adir, "infra_unknown"):
                if outcome.get("status") == "lost":
                    return outcome
                continue
            i += 1
            continue
        finally:
            stop_stack()
    outcome["status"] = "lost"
    outcome["lost_cause"] = {"fail_class": outcome.get("last_fail", {}).get("fail_class", "unknown"),
                             "attempt": outcome.get("last_fail", {}).get("attempt")}
    return outcome


def run_ladder(args) -> None:
    summary = {"drafting": "off", "engine_dir": str(ENGINE.parents[1]),
               "engine_sha": ENGINE_SHA, "helper_sha": HELPER_SHA,
               "lost_reruns": args.lost_reruns,
               "variants_order": [VARIANT], "variants": []}
    stopped = False
    try:
        for variant in summary["variants_order"]:
            if variant not in KNOWN_VARIANTS:
                log(f"REFUSING unknown variant {variant}")
                sys.exit(2)
            try:
                out = run_variant(variant, args.lost_reruns)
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
    global OUT, ENGINE, ENGINE_SHA, HELPER
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(LADDER / "draft_off"))
    ap.add_argument("--engine-dir", default=None,
                    help="absolute staged production-layout dir (rpcw-hip/strata + rpcw-cuda/strata-expert-helper)")
    ap.add_argument("--engine-sha", default=None, help="sha256 of the pinned engine")
    ap.add_argument("--lost-reruns", type=int, default=1)
    args, extra = ap.parse_known_args()
    cmd = None
    if extra:
        if len(extra) == 1 and extra[0] in ("prepare", "run", "restore"):
            cmd = extra[0]
        else:
            print(f"REFUSING unknown arguments: {extra}")
            sys.exit(2)
    if cmd is None:
        print("usage: run_warm_temp0_ladder.draft_off.py [--out DIR] --engine-dir DIR --engine-sha SHA "
              "[--lost-reruns 0|1] prepare|run|restore")
        print("the only variant is helper_mt_min_cpu0 with drafting off (--dflash and "
              "--dflash-block stripped, --suffix-draft 0 kept) and "
              "--warm-repeat-determinism added once; other arms are refused")
        print("touch <out>/STOP to end the ladder safely")
        sys.exit(2)
    out_str = str(Path(args.out))
    if not SAFE_OUT_RE.fullmatch(out_str) or ".." in out_str.split("/"):
        print(f"REFUSING --out: unsafe characters for shell interpolation: {args.out}")
        sys.exit(2)
    OUT = Path(args.out).resolve()
    if args.lost_reruns not in (0, 1):
        print("REFUSING --lost-reruns: at most one lost replay")
        sys.exit(2)
    if cmd in ("prepare", "run"):
        for k in AMBIENT_REFUSE_ENV:
            if k in os.environ:
                print(f"REFUSING diagnostic/confounding environment variable {k}={os.environ[k]!r} "
                      "is set; run this sibling from a clean environment")
                sys.exit(2)
        if not args.engine_dir or not args.engine_sha:
            print("REFUSING: --engine-dir and --engine-sha are required for prepare/run "
                  "(explicit absolute staged production-layout path and explicit sha)")
            sys.exit(2)
        if not ENGINE_SHA_RE.fullmatch(args.engine_sha):
            print(f"REFUSING --engine-sha: expected 64 lowercase hex chars: {args.engine_sha}")
            sys.exit(2)
        if not SAFE_PATH_RE.fullmatch(args.engine_dir) or ".." in args.engine_dir.split("/"):
            print(f"REFUSING --engine-dir: unsafe characters for shell interpolation: {args.engine_dir}")
            sys.exit(2)
        ENGINE = Path(args.engine_dir) / "rpcw-hip" / "strata"
        ENGINE_SHA = args.engine_sha
        HELPER = Path(args.engine_dir) / HELPER_REL
    if cmd == "prepare":
        prepare(args)
    elif cmd == "run":
        stale = stale_run_refusal()
        if stale:
            print(f"REFUSING stale directory for run: {stale}")
            sys.exit(2)
        prepare(args)
        run_ladder(args)
    elif cmd == "restore":
        restore()


if __name__ == "__main__":
    main()