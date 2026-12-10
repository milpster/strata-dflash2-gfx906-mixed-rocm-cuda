#!/usr/bin/env python3
"""Quality arm driver for the 2026-12-10 paired coding-quality window.

Sends the two frozen item sets to one arm's :8009, one request at a time, with the
operator's sampling block, and writes {"task_id","completion"} sample rows for the
official graders.  It never boots anything unless --boot is given.

Clock rows are read from the plan (section 8.4) at run time; no second copy of the
schedule is kept here.  The arm start, hard end, last-start and the 12 h budget are
enforced before every item and as the per-request timeout cap.

Reuse (file:line):
  strata_cli/bench_standard.py  Target/payload_of/stream_chat (150-182): the served
      streaming chat path, sampling 1.0/0.95/20, reasoning_effort xhigh, budget 0.
  /mnt/srcds/Strata-wt-convwindow/bench/conv-cache-window/phase0_window.py
      http_json (685-703): HTTP helper and health shape.
  /mnt/srcds/Strata-wt-convwindow/bench/conv-cache-window/run_phase0_window.py
      Runbook.stop_pair/prepare_window/boot/verify_engine/boot-restore (921-1060):
      the verified stop, boot and restore path.  boot(traced=False, window=True)
      already boots a window arm untraced, so no runner change was needed.
  /mnt/srcds/Strata/bench/results/2026-10-09-community-rtx-3060-0141/scripts/
      strata_bench_run.py (600-612): append-one-row, flush, then next item.

Usage:
  python run_quality_arm.py --arm incumbent --window-start 2026-12-10T12:00:00Z \
      --seed 20261210 [--attach | --boot]
  python run_quality_arm.py --arm incumbent --dry-run
  python run_quality_arm.py --selftest
  python run_quality_arm.py --fill-freeze
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

WINDOW = Path(__file__).resolve().parents[1]
SCRIPTS = WINDOW / "scripts"
STRATA = Path("/mnt/srcds/Strata")
PLAN = Path("/home/srcds/.opencode/plan/20261209_strata_looped_flash_next_backport.md")
RUNNER = Path("/mnt/srcds/Strata-wt-convwindow/bench/conv-cache-window/run_phase0_window.py")
DATASETS = WINDOW / "datasets"
PART_A_FILE = DATASETS / "HumanEvalPlus-v0.1.10.jsonl"
PART_B_FILE = DATASETS / "lcb_test6.jsonl"
PART_B_ORDERED = WINDOW / "items-part-b-ordered.json"
LCB_VENDOR = WINDOW / "grader" / "livecodebench_vendor"
VENV = WINDOW / "venv"
FREEZE_TEMPLATE = WINDOW / "FREEZE-TEMPLATE.json"
FREEZE = WINDOW / "FREEZE.json"
FREEZE_PROMPTS = WINDOW / "freeze"

PART_A_SHA = "42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f"
PART_B_SHA = "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"
PART_B_ORDERED_SHA = "4f33339abe789e5f050cb834f126336d7473ea7a206c6c51defd1a66b775d79f"
PART_B_SOURCE_SHA = "d0fdef6dd176f26900218bce6bfe005cad585e58177139a3c6ea7e0036d0176c"
SECTION_8_3_LINES = (131, 144)  # sed -n '131,144p'
SECTION_8_3_SHA = "6f0e14baaaf2b64ee3fa45889b15bb1a233a663dddf9524647a3bbcc8d15d2a8"

BASE_URL = "http://127.0.0.1:8009"
REASONING_EFFORT = "xhigh"
REASONING_BUDGET_TOKENS = 0
MAX_OUTPUT_TOKENS = 80000
REQUEST_TIMEOUT_S = 4500.0
MIN_REQUEST_S = 60.0
WINDOW_BUDGET_S = 12 * 3600
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}

ARM_SPECS = {
    "incumbent": {
        "pin": STRATA / "run/candidate-pin-20261210-elide-devbuf",
        "engine_sha": "54af717a24a0353758252c25ff43c5555fff05c26062f84daae73875f8cd8126",
        "helper_sha": "bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b",
        "window_args": [],
    },
    "candidate": {
        "pin": STRATA / "run/candidate-pin-20261210-looped-tapfix2",
        "engine_sha": "5ba0e76b10d816e711e59c260b350f6f82340746bba59a4a03c793d9e1e40df3",
        "helper_sha": "bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b",
        "window_args": [
            "--loop-adapter",
            str(STRATA / "run/loop-window-20261210/adapter/ckpt_final.safetensors"),
            "--loop-passes", "2",
        ],
    },
}

FORBIDDEN_OUT_ROOTS = (
    STRATA / "run/prod-staged-fix-cache",
    STRATA / "run/loop-window-20261210/window-gate-4",
    STRATA / "run/loop-window-20261210/alias-1",
    STRATA / "run/loop-window-20261210/alias-2",
    STRATA / "run/loop-window-20261210/speed-champ",
)

CLOCK_ROW = re.compile(r"^\|\s*(\d{1,2}):(\d{2})\s*\|\s*(.*?)\s*\|")
FENCE = re.compile(chr(96) * 3 + r"[^\n" + chr(96) + r"]*\n(.*?)" + chr(96) * 3, re.S)


# --------------------------------------------------------------------------- basics
def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utc_iso(epoch: float | None = None) -> str:
    return datetime.fromtimestamp(epoch if epoch is not None else time.time(), timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, obj: dict) -> None:
    """Atomic JSON write with fsync, so a crash never leaves half a manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def section_8_3_text(plan: Path = PLAN) -> str:
    lines = plan.read_text(encoding="utf-8").splitlines()
    return "\n".join(lines[SECTION_8_3_LINES[0] - 1:SECTION_8_3_LINES[1]]) + "\n"


# --------------------------------------------------------------------------- plan clock
def parse_plan_clock(plan: Path = PLAN) -> dict:
    """Read the section 8.4 clock table and its 30-minute last-start sentence."""
    text = plan.read_text(encoding="utf-8")
    rows: list[tuple[int, str]] = []
    for line in text.splitlines():
        m = CLOCK_ROW.match(line)
        if m:
            rows.append((int(m.group(1)) * 60 + int(m.group(2)), m.group(3).strip()))

    def find(pred, label: str) -> int:
        for minutes, step in rows:
            if pred(step.lower()):
                return minutes
        raise SystemExit(f"plan clock row not found: {label} (rows: {rows})")

    clock = {
        "window_zero": find(lambda s: s.startswith("confirm the live tuple"), "0:00"),
        "incumbent_start": find(lambda s: s.startswith("incumbent"), "incumbent start"),
        "incumbent_end": find(lambda s: s.startswith("stop the supervisor"), "4:39"),
        "candidate_start": find(lambda s: s.startswith("candidate"), "candidate start"),
        "candidate_end": find(lambda s: s.startswith("roll back"), "9:48"),
        "grading_start": find(lambda s: s.startswith("grade both arms"), "10:33"),
        "contingency_start": find(lambda s: s.startswith("contingency"), "11:18"),
    }
    m = re.search(r"fewer than\s+(\d+)\s+minutes remain,\s+at\s+(\d{1,2}):(\d{2})\s+and\s+"
                  r"(\d{1,2}):(\d{2})", text, re.S)
    if not m:
        raise SystemExit("plan last-start sentence not found (fewer than N minutes remain, at A and B)")
    clock["last_start_minutes_before_end"] = int(m.group(1))
    clock["incumbent_last_start"] = int(m.group(2)) * 60 + int(m.group(3))
    clock["candidate_last_start"] = int(m.group(4)) * 60 + int(m.group(5))
    clock["window_budget_minutes"] = WINDOW_BUDGET_S // 60

    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise SystemExit("plan clock is inconsistent: " + msg)

    need(clock["window_zero"] == 0, f"0:00 row is {clock['window_zero']} min")
    need(clock["incumbent_start"] < clock["incumbent_last_start"] < clock["incumbent_end"],
         "incumbent start/last-start/end order")
    need(clock["candidate_start"] < clock["candidate_last_start"] < clock["candidate_end"],
         "candidate start/last-start/end order")
    need(clock["candidate_end"] < clock["grading_start"] <= clock["contingency_start"],
         "grading/contingency order")
    need(clock["contingency_start"] <= clock["window_budget_minutes"],
         f"contingency {clock['contingency_start']} min is outside the 12 h budget")
    return clock


def build_schedule(t0_epoch: float, plan: Path = PLAN) -> dict:
    clock = parse_plan_clock(plan)
    at = lambda minutes: t0_epoch + minutes * 60
    schedule = {
        "plan_path": str(plan),
        "plan_sha256": sha256_file(plan),
        "section_8_3_sha256_recomputed": sha256_text(section_8_3_text(plan)),
        "clock": clock,
        "window_zero_utc": utc_iso(at(clock["window_zero"])),
        "window_zero_epoch": at(clock["window_zero"]),
        "window_end_epoch": at(clock["window_zero"]) + WINDOW_BUDGET_S,
        "window_end_utc": utc_iso(at(clock["window_zero"]) + WINDOW_BUDGET_S),
        "grading_start_epoch": at(clock["grading_start"]),
        "arms": {
            "incumbent": {
                "start_epoch": at(clock["incumbent_start"]),
                "start_utc": utc_iso(at(clock["incumbent_start"])),
                "last_start_epoch": at(clock["incumbent_last_start"]),
                "last_start_utc": utc_iso(at(clock["incumbent_last_start"])),
                "hard_end_epoch": at(clock["incumbent_end"]),
                "hard_end_utc": utc_iso(at(clock["incumbent_end"])),
            },
            "candidate": {
                "start_epoch": at(clock["candidate_start"]),
                "start_utc": utc_iso(at(clock["candidate_start"])),
                "last_start_epoch": at(clock["candidate_last_start"]),
                "last_start_utc": utc_iso(at(clock["candidate_last_start"])),
                "hard_end_epoch": at(clock["candidate_end"]),
                "hard_end_utc": utc_iso(at(clock["candidate_end"])),
            },
        },
    }
    if schedule["section_8_3_sha256_recomputed"] != SECTION_8_3_SHA:
        raise SystemExit("section 8.3 changed: freeze is void (recomputed "
                         f"{schedule['section_8_3_sha256_recomputed']} != {SECTION_8_3_SHA})")
    return schedule


def parse_window_start(value: str) -> float:
    if value in ("now", "NOW"):
        return time.time()
    text = value.strip()
    if text.isdigit():
        return float(text)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text).timestamp()


# --------------------------------------------------------------------------- items and prompts
def load_part_a() -> list[dict]:
    actual = sha256_file(PART_A_FILE)
    if actual != PART_A_SHA:
        raise SystemExit(f"Part A dataset sha mismatch: {actual} != {PART_A_SHA}")
    rows = [json.loads(line) for line in PART_A_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 164:
        raise SystemExit(f"Part A has {len(rows)} rows, expected 164")
    return [{"part": "a", "index": i, "task_id": r["task_id"], "system": None, "prompt": r["prompt"]}
            for i, r in enumerate(rows)]


def lcb_prompt_functions():
    """The pinned LiveCodeBench generic prompt builder (its module opens a relative path)."""
    if str(LCB_VENDOR) not in sys.path:
        sys.path.insert(0, str(LCB_VENDOR))
    cwd = os.getcwd()
    os.chdir(LCB_VENDOR)
    try:
        # Load the file directly: lcb_runner/prompts/__init__.py imports Anthropic
        # constants that the pinned vendor environment no longer exposes.
        path = LCB_VENDOR / "lcb_runner/prompts/code_generation.py"
        spec = importlib.util.spec_from_file_location("lcb_code_generation_prompts", path)
        if spec is None or spec.loader is None:
            raise SystemExit(f"cannot load pinned LCB prompt builder {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        os.chdir(cwd)
    return module.PromptConstants.SYSTEM_MESSAGE_GENERIC, module.get_generic_question_template_answer


def load_part_b() -> list[dict]:
    actual = sha256_file(PART_B_FILE)
    if actual != PART_B_SHA:
        raise SystemExit(f"Part B test file sha mismatch: {actual} != {PART_B_SHA}")
    ordered = json.loads(PART_B_ORDERED.read_text(encoding="utf-8"))
    if ordered.get("item_count") != 175 or ordered.get("matched") != 175:
        raise SystemExit(f"Part B ordered list is not the frozen 175/175: "
                         f"item_count={ordered.get('item_count')} matched={ordered.get('matched')}")
    if ordered.get("unmatched") not in (0, []) or ordered.get("ambiguous") not in (0, []):
        raise SystemExit("Part B ordered list has unmatched or ambiguous items")
    actual_order = sha256_file(PART_B_ORDERED)
    if actual_order != PART_B_ORDERED_SHA:
        raise SystemExit(f"Part B ordered list sha mismatch: {actual_order} != {PART_B_ORDERED_SHA}")
    rows = {}
    with PART_B_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows[row["question_id"]] = row
    if len(rows) != 175:
        raise SystemExit(f"Part B test file has {len(rows)} unique question ids, expected 175")
    system, build = lcb_prompt_functions()
    items = []
    for index, item in enumerate(ordered["items"]):
        qid = item["question_id"]
        if qid not in rows:
            raise SystemExit(f"frozen Part B item {qid} not in the pinned test file")
        row = rows[qid]
        question = SimpleNamespace(question_content=row["question_content"],
                                   starter_code=row.get("starter_code") or "")
        items.append({"part": "b", "index": index, "task_id": qid, "system": system,
                      "prompt": build(question), "official_row": item.get("official_row"),
                      "frozen_position": item.get("frozen_position")})
    return items


def load_items(parts: str) -> dict[str, list[dict]]:
    items = {}
    if "a" in parts:
        items["a"] = load_part_a()
    if "b" in parts:
        items["b"] = load_part_b()
    return items


def messages_of(item: dict) -> list[dict]:
    messages = []
    if item.get("system"):
        messages.append({"role": "system", "content": item["system"]})
    messages.append({"role": "user", "content": item["prompt"]})
    return messages


def extract_completion(answer: str) -> str:
    """Section 8.3 extraction: first fenced block, else the whole answer."""
    m = FENCE.search(answer)
    return m.group(1) if m else answer


# --------------------------------------------------------------------------- pins / server
def verify_pin(spec: dict) -> dict:
    engine = spec["pin"] / "rpcw-hip/strata"
    helper = spec["pin"] / "rpcw-cuda/strata-expert-helper"
    for path in (engine, helper):
        if not path.is_file():
            raise SystemExit(f"pin file missing: {path}")
    engine_sha = sha256_file(engine)
    helper_sha = sha256_file(helper)
    if engine_sha != spec["engine_sha"]:
        raise SystemExit(f"engine pin sha mismatch: {engine_sha} != {spec['engine_sha']}")
    if helper_sha != spec["helper_sha"]:
        raise SystemExit(f"helper pin sha mismatch: {helper_sha} != {spec['helper_sha']}")
    return {"engine_path": str(engine), "engine_sha256": engine_sha,
            "helper_path": str(helper), "helper_sha256": helper_sha}


def _proc_cmdline(pid: int) -> list[str]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")[:-1]
    except OSError:
        return []
    return [x.decode("utf-8", "replace") for x in raw]


def serving_engine(engine_path: Path) -> tuple[int | None, str | None]:
    want = engine_path.resolve()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        cmd = _proc_cmdline(pid)
        if not cmd or "--serve" not in cmd:
            continue
        try:
            exe = Path(os.readlink(f"/proc/{pid}/exe")).resolve()
        except OSError:
            continue
        if exe == want:
            return pid, str(exe)
    return None, None


def http_health(base_url: str, timeout: float = 5.0) -> tuple[int, str]:
    """Same shape as phase0_window.http_json (685-703), narrowed to /health."""
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/health", timeout=timeout) as r:
            return r.status, r.read(4096).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read(4096).decode("utf-8", "replace")
    except (urllib.error.URLError, OSError) as e:
        return 0, str(e)


def bench_client():
    """The repo's served streaming client and its frozen sampling block."""
    if str(STRATA) not in sys.path:
        sys.path.insert(0, str(STRATA))
    from strata_cli.bench_standard import SAMPLING as MODULE_SAMPLING  # noqa: PLC0415
    from strata_cli.bench_standard import TEMPLATE_KWARGS, Target, stream_chat  # noqa: PLC0415
    got = {k: MODULE_SAMPLING.get(k) for k in SAMPLING}
    if got != SAMPLING or MODULE_SAMPLING.get("reasoning_effort") != REASONING_EFFORT:
        raise SystemExit(f"bench_standard sampling block changed: {MODULE_SAMPLING}")
    return stream_chat, Target, dict(MODULE_SAMPLING), dict(TEMPLATE_KWARGS)


# --------------------------------------------------------------------------- arm run
def read_done(samples: Path) -> set[str]:
    if not samples.exists():
        return set()
    done = set()
    for line in samples.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if set(row) != {"task_id", "completion"}:
                raise SystemExit(f"existing sample row is not the frozen shape: {samples}")
            done.add(row["task_id"])
    return done


def append_sample(samples: Path, task_id: str, completion: str) -> None:
    row = {"task_id": task_id, "completion": completion}
    if set(row) != {"task_id", "completion"}:
        raise AssertionError("sample row shape drifted")
    samples.parent.mkdir(parents=True, exist_ok=True)
    with samples.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def safe_name(task_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id)


def record_path(out: Path, part: str, item: dict) -> Path:
    return out / "records" / f"part-{part}" / f"{item['index']:03d}_{safe_name(item['task_id'])}.json"


def run_arm(arm: str, items: dict[str, list[dict]], schedule: dict, *, base_url: str,
            seed: int | None, out: Path, verify_pin_hashes: bool = True, no_wait: bool = False,
            spec: dict | None = None, live: dict | None = None) -> dict:
    """Send every not-yet-done item until the arm's last-start, hard end or budget."""
    out = out.resolve()
    if any(str(out).startswith(str(root)) for root in FORBIDDEN_OUT_ROOTS):
        raise SystemExit(f"refusing to write under a protected production/loop directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    arm_clock = schedule["arms"][arm]
    started = time.time()
    pin = verify_pin(spec) if verify_pin_hashes and spec else {}
    engine = {"expected_sha256": (spec or {}).get("engine_sha", ""),
              "verified_sha256": pin.get("engine_sha256", ""), "pid": None, "exe": None,
              "helper_expected_sha256": (spec or {}).get("helper_sha256", ""),
              "helper_verified_sha256": pin.get("helper_sha256", "")}
    if live:
        engine.update(live)

    manifest = {
        "schema": "strata-quality-arm/1",
        "arm": arm,
        "engine": engine,
        "loop_args": (spec or {}).get("window_args", []),
        "request": {"base_url": base_url, "sampling": SAMPLING, "reasoning_effort": REASONING_EFFORT,
                    "reasoning_budget_tokens": REASONING_BUDGET_TOKENS,
                    "max_output_tokens": MAX_OUTPUT_TOKENS, "timeout_s": REQUEST_TIMEOUT_S,
                    "concurrency": 1, "stream": True, "seed": seed},
        "clock": {"plan_path": schedule["plan_path"], "plan_sha256": schedule["plan_sha256"],
                  "window_zero_utc": schedule["window_zero_utc"],
                  "window_end_utc": schedule["window_end_utc"],
                  **{k: arm_clock[k] for k in ("start_utc", "last_start_utc", "hard_end_utc")}},
        "started_utc": utc_iso(started), "started_epoch": started,
        "ended_utc": None, "elapsed_seconds": None,
        "truncated": False, "truncated_reason": None,
        "counts": {}, "tokens": {}, "samples": {}, "items": [], "not_run": [],
    }

    if not no_wait and time.time() < arm_clock["start_epoch"]:
        print(f"[wait] arm {arm} starts {arm_clock['start_utc']}; waiting", flush=True)
        while time.time() < arm_clock["start_epoch"]:
            left = arm_clock["start_epoch"] - time.time()
            print(f"[wait] {left/60:.1f} min to start", flush=True)
            time.sleep(min(30.0, max(1.0, left)))

    if time.time() >= arm_clock["last_start_epoch"]:
        manifest["truncated"] = True
        manifest["truncated_reason"] = "started after the plan's last-start"
        manifest["ended_utc"] = utc_iso()
        manifest["elapsed_seconds"] = round(time.time() - started, 3)
        write_json(out / "manifest.json", manifest)
        print(f"[arm] {arm} TRUNCATED: {manifest['truncated_reason']}", flush=True)
        return manifest

    stream_chat = target_cls = None
    if items:
        stream_chat, target_cls, _module_sampling, _template = bench_client()
    target = target_cls(base_url, None) if target_cls else None

    stop_reason = None
    for part, part_items in items.items():
        samples = out / f"samples-part-{part}.jsonl"
        done = read_done(samples)
        part_manifest = manifest["counts"].setdefault(
            f"part_{part}", {"total": len(part_items), "completed": 0, "skipped_existing": 0, "not_run": 0})
        part_manifest["skipped_existing"] = sum(1 for it in part_items if it["task_id"] in done)
        for it in part_items:
            if it["task_id"] in done and record_path(out, part, it).exists():
                rec = json.loads(record_path(out, part, it).read_text(encoding="utf-8"))
                manifest["tokens"][f"part_{part}_total"] = manifest["tokens"].get(
                    f"part_{part}_total", 0) + (rec.get("completion_tokens") or 0)
        print(f"[arm] {arm} part {part}: {len(part_items)} items, {part_manifest['skipped_existing']} already done",
              flush=True)
        for item in part_items:
            if item["task_id"] in done:
                continue
            now = time.time()
            if now >= arm_clock["last_start_epoch"]:
                stop_reason = "plan last-start reached (fewer than 30 minutes remain)"
                break
            if now >= arm_clock["hard_end_epoch"]:
                stop_reason = "arm hard end reached"
                break
            remaining = arm_clock["hard_end_epoch"] - now
            timeout = min(REQUEST_TIMEOUT_S, remaining)
            if timeout < MIN_REQUEST_S:
                stop_reason = f"hard end leaves only {timeout:.0f}s"
                break
            item_started = time.time()
            spec_req = {"id": item["task_id"], "messages": messages_of(item),
                        "max_output_tokens": MAX_OUTPUT_TOKENS, "seed": seed, "concurrency": 1}
            print(f"[item] {arm} {part} {item['index']:3d} {item['task_id']} timeout {timeout:.0f}s", flush=True)
            raw = stream_chat(target, spec_req, None, timeout_s=timeout)
            seconds = round(time.time() - item_started, 3)
            answer = "".join(raw.get("content") or [])
            reasoning = "".join(raw.get("reasoning") or [])
            usage = raw.get("usage") or {}
            completion = extract_completion(answer)
            record = {
                "arm": arm, "part": part, "task_id": item["task_id"], "index": item["index"],
                "started_utc": utc_iso(item_started), "seconds": seconds,
                "http_status": raw.get("http_status"), "finish_reason": raw.get("finish_reason"),
                "error": raw.get("error"), "timed_out": bool(raw.get("timed_out")),
                "usage": usage,
                "completion_tokens": usage.get("completion_tokens"),
                "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "answer_chars": len(answer), "reasoning_chars": len(reasoning),
                "answer_sha256": sha256_text(answer), "completion_sha256": sha256_text(completion),
                "completion": completion, "answer": answer,
            }
            out_path = record_path(out, part, item)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            write_json(out_path, record)
            manifest["items"].append({k: record[k] for k in
                                      ("part", "task_id", "index", "seconds", "completion_tokens",
                                       "reasoning_tokens", "finish_reason", "error", "timed_out")})
            if raw.get("error") or not raw.get("done"):
                manifest["not_run"].append({"part": part, "task_id": item["task_id"],
                                            "error": raw.get("error")})
                stop_reason = f"request failed: {raw.get('error')}"
                write_json(out / "manifest.json", manifest)
                print(f"[item] {arm} {part} {item['task_id']} FAILED: {raw.get('error')}", flush=True)
                break
            append_sample(samples, item["task_id"], completion)
            done.add(item["task_id"])
            part_manifest["completed"] += 1
            manifest["tokens"][f"part_{part}_total"] = manifest["tokens"].get(f"part_{part}_total", 0) + (
                usage.get("completion_tokens") or 0)
            manifest["samples"][f"part_{part}"] = {"path": str(samples), "rows": len(done)}
            write_json(out / "manifest.json", manifest)
            print(f"[item] {arm} {part} {item['task_id']} {seconds:.1f}s "
                  f"{usage.get('completion_tokens')} tok", flush=True)
        if stop_reason:
            break

    for part, part_items in items.items():
        samples = out / f"samples-part-{part}.jsonl"
        done = read_done(samples)
        entry = manifest["counts"].setdefault(
            f"part_{part}", {"total": len(part_items), "completed": 0, "skipped_existing": 0, "not_run": 0})
        entry["completed"] = len(done)
        entry["not_run"] = len(part_items) - len(done)
        manifest["samples"][f"part_{part}"] = {"path": str(samples), "rows": len(done),
                                               "sha256": sha256_file(samples) if samples.exists() else None}
    if stop_reason:
        manifest["truncated"] = True
        manifest["truncated_reason"] = stop_reason
    manifest["ended_utc"] = utc_iso()
    manifest["ended_epoch"] = time.time()
    manifest["elapsed_seconds"] = round(manifest["ended_epoch"] - started, 3)
    manifest["tokens"]["all_total"] = sum(v for k, v in manifest["tokens"].items() if k.endswith("_total"))
    write_json(out / "manifest.json", manifest)
    print(f"[arm] {arm} done: truncated={manifest['truncated']} "
          f"reason={manifest['truncated_reason']} elapsed={manifest['elapsed_seconds']:.0f}s", flush=True)
    return manifest


# --------------------------------------------------------------------------- boot / restore reuse
def load_runner(path: Path):
    spec = importlib.util.spec_from_file_location("phase0_window_runbook", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load runner {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def restore_production(run) -> None:
    exes = run.restore_engines()
    run.stop_pair(engines=exes)
    run.assert_restore_preconditions(exes)
    log_start = run.boot(traced=False, window=False)
    run.verify_normal_boot(log_start)


# --------------------------------------------------------------------------- dry run
def projected_cost() -> dict:
    # Plan 8.4 measured: median 31.5 tok/s, min 14.9; HE+ one-pass 106,246 tokens.
    # Adapter author's mean 26,265 tokens per LiveCodeBench problem.
    part_a_tokens = 106246 / 164
    part_b_tokens = 26265
    floor = 20.0
    return {"part_a_tokens_per_item": round(part_a_tokens, 1),
            "part_b_tokens_per_item": part_b_tokens,
            "assumed_tok_s": floor,
            "part_a_seconds_per_item": round(part_a_tokens / floor, 1),
            "part_b_seconds_per_item": round(part_b_tokens / floor, 1),
            "part_a_total_seconds": round(106246 / floor, 1),
            "source": "plan 8.4 measured 31.5 tok/s median / 14.9 minimum; 20 tok/s floor assumed"}


def dry_run(args) -> int:
    t0 = parse_window_start(args.window_start)
    schedule = build_schedule(t0, Path(args.plan))
    items = load_items(args.parts)
    spec = resolve_arm_spec(args)
    pin = verify_pin(spec)
    print("QUALITY ARM DRY RUN", flush=True)
    print(f"plan {args.plan} sha256 {schedule['plan_sha256']}", flush=True)
    print(f"section 8.3 sha256 {schedule['section_8_3_sha256_recomputed']} (matches freeze)", flush=True)
    print(f"window zero {schedule['window_zero_utc']}  end {schedule['window_end_utc']}", flush=True)
    for name, clock in schedule["arms"].items():
        print(f"arm {name}: start {clock['start_utc']} last-start {clock['last_start_utc']} "
              f"hard-end {clock['hard_end_utc']}", flush=True)
    print(f"arm {args.arm} pin {pin['engine_path']} sha {pin['engine_sha256']}", flush=True)
    print(f"arm {args.arm} helper {pin['helper_path']} sha {pin['helper_sha256']}", flush=True)
    print(f"arm {args.arm} loop args {spec['window_args']}", flush=True)
    for part, part_items in items.items():
        print(f"part {part}: {len(part_items)} items; first {part_items[0]['task_id']} "
              f"prompt_sha {sha256_text(part_items[0]['prompt'])[:16]}", flush=True)
    cost = projected_cost()
    print(f"cost assumption: {cost}", flush=True)
    d = schedule["arms"][args.arm]
    span = d["hard_end_epoch"] - d["start_epoch"]
    print(f"arm span {span/3600:.2f} h; part A at floor {cost['part_a_total_seconds']/60:.1f} min; "
          f"remaining {max(0, span - cost['part_a_total_seconds'])/3600:.2f} h", flush=True)
    status, body = http_health(args.base_url)
    print(f"/health {status} {body[:80]!r}" if status else f"/health down: {body}", flush=True)
    out = Path(args.out) if args.out else WINDOW / "arms" / args.arm
    print(f"out {out} (nothing written)", flush=True)
    return 0


# --------------------------------------------------------------------------- selftest
class FakeServer(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    delay = 0.0

    def log_message(self, fmt, *args):
        pass

    def _send(self, body: bytes, status: int = 200, content_type: str = "application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(b'{"status":"ok"}')
            return
        self._send(b'{"error":"not found"}', 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(n)
        if self.delay:
            time.sleep(self.delay)
        answer = chr(96) * 3 + "python\nprint(1)\n" + chr(96) * 3
        events = [
            {"choices": [{"delta": {"reasoning_content": "think "}}]},
            {"choices": [{"delta": {"content": answer}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 17}},
        ]
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for event in events:
                self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True


def selftest() -> int:
    bench_client()
    root = WINDOW / "selftest-quality-arm"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    results: list[tuple[bool, str]] = []

    def check(ok: bool, label: str, detail: str = "") -> None:
        results.append((ok, label))
        print(f"[selftest] {'PASS' if ok else 'FAIL'} {label}" + (f": {detail}" if detail and not ok else ""),
              flush=True)

    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        now = time.time()
        schedule = {"plan_path": "selftest", "plan_sha256": "selftest",
                    "window_zero_utc": "selftest", "window_end_utc": "selftest",
                    "arms": {"incumbent": {"start_epoch": now - 60, "start_utc": utc_iso(now - 60),
                                           "last_start_epoch": now + 3600, "last_start_utc": utc_iso(now + 3600),
                                           "hard_end_epoch": now + 7200, "hard_end_utc": utc_iso(now + 7200)}}}
        items = {"a": [
            {"part": "a", "index": 0, "task_id": "Fake/0", "system": None, "prompt": "p0"},
            {"part": "a", "index": 1, "task_id": "Fake/1", "system": None, "prompt": "p1"},
        ]}
        out = root / "arm"
        manifest = run_arm("incumbent", items, schedule, base_url=base, seed=7, out=out,
                           verify_pin_hashes=False, spec=None)
        samples = out / "samples-part-a.jsonl"
        rows = [json.loads(l) for l in samples.read_text(encoding="utf-8").splitlines() if l.strip()]
        check(len(rows) == 2, "two sample rows written", str(rows))
        check(all(set(r) == {"task_id", "completion"} for r in rows), "sample rows are exactly task_id+completion")
        check(rows[0]["completion"] == "print(1)\n", "first fenced block extracted", repr(rows[0]["completion"]))
        check(manifest["counts"]["part_a"]["completed"] == 2, "manifest counts two completed")
        check(manifest["tokens"]["all_total"] == 14, "completion tokens recorded", str(manifest["tokens"]))

        manifest2 = run_arm("incumbent", items, schedule, base_url=base, seed=7, out=out,
                            verify_pin_hashes=False, spec=None)
        rows2 = [json.loads(l) for l in samples.read_text(encoding="utf-8").splitlines() if l.strip()]
        check(len(rows2) == 2, "restart appended nothing", f"rows={len(rows2)}")
        check(manifest2["counts"]["part_a"]["skipped_existing"] == 2, "restart skipped both items")

        late = {"plan_path": "selftest", "plan_sha256": "selftest",
                "window_zero_utc": "selftest", "window_end_utc": "selftest",
                "arms": {"incumbent": {"start_epoch": now - 60, "start_utc": utc_iso(now - 60),
                                       "last_start_epoch": now - 1, "last_start_utc": utc_iso(now - 1),
                                       "hard_end_epoch": now + 600, "hard_end_utc": utc_iso(now + 600)}}}
        out3 = root / "late"
        manifest3 = run_arm("incumbent", items, late, base_url=base, seed=7, out=out3,
                            verify_pin_hashes=False, spec=None)
        check(manifest3["truncated"] is True, "deadline cutoff marks the arm truncated")
        check(not (out3 / "samples-part-a.jsonl").exists(), "deadline cutoff writes no sample row")

        FakeServer.delay = 2.0
        out4 = root / "timeout"
        timeout_items = {"a": [{"part": "a", "index": 0, "task_id": "Fake/slow", "system": None, "prompt": "slow"}]}
        orig_timeout = globals()["REQUEST_TIMEOUT_S"]
        orig_min = globals()["MIN_REQUEST_S"]
        globals()["REQUEST_TIMEOUT_S"] = 0.5
        globals()["MIN_REQUEST_S"] = 0.0
        try:
            manifest4 = run_arm("incumbent", timeout_items, schedule, base_url=base, seed=7, out=out4,
                                verify_pin_hashes=False, spec=None)
        finally:
            globals()["REQUEST_TIMEOUT_S"] = orig_timeout
            globals()["MIN_REQUEST_S"] = orig_min
            FakeServer.delay = 0.0
        check(manifest4["truncated"] is True and manifest4["items"][0]["timed_out"] is True,
              "open stream cut at the deadline", str(manifest4.get("truncated_reason")))
        check(not (out4 / "samples-part-a.jsonl").exists(), "timed-out item leaves no sample row")
    finally:
        server.shutdown()
        server.server_close()
        shutil.rmtree(root)
    failed = [label for ok, label in results if not ok]
    print(f"[selftest] {'PASS' if not failed else 'FAIL'} {len(results) - len(failed)}/{len(results)} checks",
          flush=True)
    return 0 if not failed else 1


# --------------------------------------------------------------------------- freeze
def fill_freeze() -> int:
    template = json.loads(FREEZE_TEMPLATE.read_text(encoding="utf-8"))
    entries = {e["name"]: dict(e) for e in template["entries"]}
    part_a = load_part_a()
    part_b = load_part_b()
    pin_i = verify_pin(ARM_SPECS["incumbent"])
    pin_c = verify_pin(ARM_SPECS["candidate"])

    FREEZE_PROMPTS.mkdir(parents=True, exist_ok=True)
    a_path = FREEZE_PROMPTS / "part_a_prompts.jsonl"
    with a_path.open("w", encoding="utf-8") as f:
        for item in part_a:
            f.write(json.dumps({"task_id": item["task_id"], "prompt": item["prompt"],
                                "prompt_sha256": sha256_text(item["prompt"])}, ensure_ascii=False) + "\n")
    b_path = FREEZE_PROMPTS / "part_b_prompts.jsonl"
    with b_path.open("w", encoding="utf-8") as f:
        for item in part_b:
            f.write(json.dumps({"position": item["index"], "question_id": item["task_id"],
                                "system": item["system"], "prompt": item["prompt"],
                                "system_sha256": sha256_text(item["system"]),
                                "prompt_sha256": sha256_text(item["prompt"]),
                                "messages_sha256": sha256_text(json.dumps(messages_of(item), ensure_ascii=False))},
                               ensure_ascii=False) + "\n")

    ev = VENV / "lib/python3.11/site-packages/evalplus"

    def h(p): return sha256_file(p) if p.is_file() else None

    lcb_hashes = {
        "lcb_runner/evaluation/compute_code_generation_metrics.py":
            h(LCB_VENDOR / "lcb_runner/evaluation/compute_code_generation_metrics.py"),
        "lcb_runner/evaluation/testing_util.py": h(LCB_VENDOR / "lcb_runner/evaluation/testing_util.py"),
        "lcb_runner/evaluation/utils_execute.py": h(LCB_VENDOR / "lcb_runner/evaluation/utils_execute.py"),
        "lcb_runner/evaluation/pass_k_utils.py": h(LCB_VENDOR / "lcb_runner/evaluation/pass_k_utils.py"),
        "livecodebench/__init__.py": h(LCB_VENDOR / "livecodebench/__init__.py"),
    }
    bwrap_version = subprocess.run(["/usr/bin/bwrap", "--version"], capture_output=True, text=True).stdout.strip()
    userns = subprocess.run(["sysctl", "-n", "kernel.unprivileged_userns_clone"], capture_output=True,
                            text=True).stdout.strip()
    window = str(WINDOW)
    grader_a = (
        f"export XDG_CACHE_HOME={window}/cache\n"
        f"export HUMANEVAL_OVERRIDE_PATH={window}/datasets/HumanEvalPlus-v0.1.10.jsonl\n"
        f"export EVALPLUS_MAX_MEMORY_BYTES=2147483648\n"
        f"prlimit --as=2147483648 bwrap --unshare-net --unshare-pid --die-with-parent \\\n"
        f"  --ro-bind / / --bind {window} {window} --tmpfs /tmp --dev /dev --proc /proc "
        f"--chdir {window} \\\n"
        f"  venv/bin/python -m evalplus.evaluate humaneval "
        f"--samples <ARM>/samples-part-a.jsonl --parallel 1")
    grader_b = ("from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics\n"
                "codegen_metrics(samples_list, generations_list, k_list=[1], num_process_evaluate=1, timeout=6)")
    values = {
        "part_a_item_list": {"path": str(PART_A_FILE), "count": len(part_a),
                             "ids": [i["task_id"] for i in part_a]},
        "part_a_dataset_sha256": PART_A_SHA,
        "part_a_prompt_texts": {"path": str(a_path.relative_to(WINDOW)), "sha256": sha256_file(a_path),
                                "count": len(part_a), "format": "task_id,prompt,prompt_sha256"},
        "part_b_source_file_sha256": PART_B_SOURCE_SHA,
        "part_b_item_list": {"path": str(PART_B_ORDERED), "sha256": sha256_file(PART_B_ORDERED),
                             "count": 175, "matched": 175, "unmatched": 0, "ambiguous": 0},
        "part_b_item_list_sha256": PART_B_ORDERED_SHA,
        "part_b_prompt_texts": {"path": str(b_path.relative_to(WINDOW)), "sha256": sha256_file(b_path),
                                "count": len(part_b), "format": "position,question_id,system,prompt"},
        "livecodebench_revision": {
            "source_commit": "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24",
            "source": "grading/README.txt (vendored from source commit)",
            "vendor_dir": str(LCB_VENDOR), "git_rev_parse_head": None,
            "enclosing_repo_head": subprocess.run(["git", "-C", str(WINDOW), "rev-parse", "HEAD"],
                                                  capture_output=True, text=True).stdout.strip(),
            "note": "the vendor copy is not an LCB git checkout; git HEAD is the enclosing Strata repo",
            "file_sha256": lcb_hashes},
        "livecodebench_test_file_sha256": {"path": str(PART_B_FILE), "sha256": PART_B_SHA},
        "evalplus_revision": {
            "version": "0.3.1", "source": "PyPI wheel", "git_rev_parse_head": None,
            "data_humaneval_py_sha256": h(ev / "data/humaneval.py"),
            "evaluate_py_sha256": h(ev / "evaluate.py")},
        "grader_part_a_command": grader_a,
        "grader_part_b_command": grader_b,
        "sandbox_bwrap_path": {"path": "/usr/bin/bwrap", "version": bwrap_version,
                               "kernel_unprivileged_userns_clone": userns},
        "sandbox_policy": ("no network, read-only root, only the window dir writable, one worker; "
                           f"argv: bwrap --unshare-net --unshare-pid --die-with-parent --ro-bind / / "
                           f"--bind {window} {window} --tmpfs /tmp --dev /dev --proc /proc --chdir {window}"),
        "grader_address_space_limit": 2147483648,
        "grading_memory_floor_gib": 8,
        "grader_worker_count": 1,
        "incumbent_engine_sha256": pin_i["engine_sha256"],
        "candidate_engine_sha256": pin_c["engine_sha256"],
        "helper_sha256": pin_i["helper_sha256"],
        "window_times": None,
        "grading_time_estimate_s": None,
        "production_reservation": None,
        "cache_counters": None,
        "preclock_evidence": None,
        "request_seed": None,
    }
    for name, value in values.items():
        if name not in entries:
            entries[name] = {"name": name, "state": "run-time", "source": "freeze fill", "value": value,
                             "instruction": None}
        entries[name]["value"] = value
        entries[name]["state"] = "fixed" if value is not None else entries[name].get("state", "run-time")
    entries["arm_definitions"] = {
        "name": "arm_definitions", "state": "fixed", "source": "operator regime 2026-12-10",
        "value": {"incumbent": {"pin": str(ARM_SPECS["incumbent"]["pin"]),
                                "engine_sha256": pin_i["engine_sha256"],
                                "helper_sha256": pin_i["helper_sha256"], "window_args": []},
                  "candidate": {"pin": str(ARM_SPECS["candidate"]["pin"]),
                                "engine_sha256": pin_c["engine_sha256"],
                                "helper_sha256": pin_c["helper_sha256"],
                                "window_args": ARM_SPECS["candidate"]["window_args"]}},
        "instruction": None}
    section = sha256_text(section_8_3_text(Path(template["plan_file"])))
    if section != SECTION_8_3_SHA:
        raise SystemExit(f"section 8.3 changed: {section} != {SECTION_8_3_SHA}")
    entries["section_8_3_sha256"]["value"] = section
    out = {
        "template_version": template["template_version"],
        "run_window_dir": template["run_window_dir"],
        "plan_file": template["plan_file"],
        "freeze_complete": False,
        "freeze_signed_by": None,
        "freeze_signed_at_utc": None,
        "filled_utc": utc_iso(),
        "section_8_3_line_range": template["section_8_3_line_range"],
        "section_8_3_sha256": section,
        "section_8_3_sha256_command": template["section_8_3_sha256_command"],
        "freeze_signing_order": template["freeze_signing_order"],
        "integrity_method": ("entries_sha256 = sha256 of canonical JSON (sort_keys, no spaces) of entries; "
                             "the file hash excludes freeze_file_sha256 itself"),
        "entries": list(entries.values()),
    }
    canonical = json.dumps(out["entries"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    out["entries_sha256"] = sha256_text(canonical)
    out["freeze_file_sha256"] = sha256_text(json.dumps(out, sort_keys=True, separators=(",", ":"),
                                                        ensure_ascii=False))
    write_json(FREEZE, out)
    nulls = [e["name"] for e in out["entries"] if e["value"] is None]
    print(f"[freeze] wrote {FREEZE}", flush=True)
    print(f"[freeze] prompt artifacts {a_path} ({len(part_a)}) and {b_path} ({len(part_b)})", flush=True)
    print(f"[freeze] section 8.3 {section} verified", flush=True)
    print(f"[freeze] entries_sha256 {out['entries_sha256']}", flush=True)
    print(f"[freeze] still null ({len(nulls)}): {', '.join(nulls)}", flush=True)
    return 0


# --------------------------------------------------------------------------- CLI
def resolve_arm_spec(args) -> dict:
    spec = dict(ARM_SPECS[args.arm])
    if args.pin:
        spec["pin"] = Path(args.pin)
    if args.engine_sha:
        spec["engine_sha"] = args.engine_sha
    if args.helper_sha:
        spec["helper_sha"] = args.helper_sha
    if args.window_arg:
        spec["window_args"] = list(args.window_arg)
    return spec


def main() -> int:
    ap = argparse.ArgumentParser(description="Quality arm driver for the 2026-12-10 window")
    ap.add_argument("--arm", choices=sorted(ARM_SPECS), default="incumbent")
    ap.add_argument("--parts", choices=("a", "b", "ab"), default="ab")
    ap.add_argument("--base-url", default=BASE_URL)
    ap.add_argument("--out", default="")
    ap.add_argument("--window-start", default="now",
                    help="window 0:00 as ISO UTC, epoch seconds, or 'now'")
    ap.add_argument("--plan", default=str(PLAN))
    ap.add_argument("--runner", default=str(RUNNER))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--pin", default="")
    ap.add_argument("--engine-sha", default="")
    ap.add_argument("--helper-sha", default="")
    ap.add_argument("--window-arg", action="append", default=[])
    ap.add_argument("--attach", action="store_true", help="use the already-serving :8009 (default)")
    ap.add_argument("--boot", action="store_true",
                    help="stop production, boot the arm untraced through run_phase0_window.py, "
                         "and restore production in finally")
    ap.add_argument("--no-wait", action="store_true", help="do not wait for the plan start time")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fill-freeze", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if args.fill_freeze:
        return fill_freeze()
    if args.dry_run:
        return dry_run(args)

    if args.seed is None:
        raise SystemExit("--seed is required for a real run (the freeze does not fix one yet)")
    spec = resolve_arm_spec(args)
    out = Path(args.out) if args.out else WINDOW / "arms" / args.arm
    if any(str(out.resolve()).startswith(str(root)) for root in FORBIDDEN_OUT_ROOTS):
        raise SystemExit(f"refusing to write under a protected production/loop directory: {out}")
    schedule = build_schedule(parse_window_start(args.window_start), Path(args.plan))
    items = load_items(args.parts)
    run = None
    restore_needed = False
    try:
        live = None
        if args.boot:
            print("[boot] stopping production and booting the arm untraced through the verified runner",
                  flush=True)
            module = load_runner(Path(args.runner))
            run = module.Runbook(execute=True, out=out / "boot", window_bin=Path(spec["pin"]),
                                 window_sha=spec["engine_sha"], window_args=list(spec["window_args"]))
            info = run.preflight()
            if info.get("free_gib", 0) < 20:
                raise SystemExit(f"only {info.get('free_gib'):.1f} GiB free; the runner floor is 20 GiB")
            restore_needed = True
            run.stop_pair()
            run.prepare_window()
            run.boot(traced=False, window=True)
            verified = run.verify_engine(traced=False, window=True)
            live = {"pid": verified.get("pid"), "exe": verified.get("exe"),
                    "verified_sha256": verified.get("sha256")}
            print(f"[boot] engine pid {live['pid']} sha {live['verified_sha256']}", flush=True)
        else:
            pid, exe = serving_engine(Path(spec["pin"]) / "rpcw-hip/strata")
            if pid is None:
                raise SystemExit(f"arm {args.arm} is not serving on {spec['pin']}")
            live_sha = sha256_file(Path(exe)) if exe else ""
            if live_sha != spec["engine_sha"]:
                raise SystemExit(f"serving engine sha {live_sha} != pin {spec['engine_sha']}")
            live = {"pid": pid, "exe": exe, "verified_sha256": live_sha}
            print(f"[attach] serving engine pid {pid} exe {exe} sha {live_sha}", flush=True)
        manifest = run_arm(args.arm, items, schedule, base_url=args.base_url, seed=args.seed, out=out,
                           spec=spec, verify_pin_hashes=True, no_wait=args.no_wait, live=live)
    finally:
        if restore_needed and run is not None:
            print("[restore] restoring production to the incumbent boot", flush=True)
            try:
                restore_production(run)
                print("[restore] production restored to the incumbent", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[restore] FAILED: {exc}", flush=True)
                raise
    return 0 if not manifest.get("truncated") else 3


if __name__ == "__main__":
    sys.exit(main())
