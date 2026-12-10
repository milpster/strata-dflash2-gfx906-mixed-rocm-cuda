#!/usr/bin/env python3
"""Quality arm driver for the 2026-12-10 paired coding-quality window.

Sends the two frozen item sets to one arm's :8009, one request at a time, with the
operator's sampling block, and writes {"task_id","completion"} sample rows for the
official graders.  It never boots anything unless --boot is given.

Clock rows are read from the plan (section 8.4) at run time; no second copy of the
schedule is kept here.  The arm start, hard end, last-start and the 12 h budget are
enforced before every item and as the per-request timeout cap.

Guards added after Oracle review of 7862f05b42:
  GAP 1: frozen Part A prompt file and per-item prompts, and the Part B vendor
         hashes and per-item messages, are verified against FREEZE.json.
  GAP 2: a real run refuses freeze_complete false unless --allow-incomplete-freeze.
  GAP 3: every record carries provenance; the ledger is append-only; resume must
         match engine, freeze, plan and window args; the out dir is flocked; a
         trailing partial sample line is repaired only when its record exists.
  GAP 4: --paired-set writes the intersection of both arms with drop reasons and
         filtered Part B samples for grading.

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
  python run_quality_arm.py --paired-set
"""
from __future__ import annotations

import argparse
import fcntl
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
DEFAULT_SEED = 20261210
FREEZE_SEED_SOURCE = "Oracle recommended 20261210; no operator or plan value published"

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


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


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


def append_jsonl(path: Path, row: dict) -> None:
    """Append one ledger row and fsync before the writer moves on."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def section_8_3_text(plan: Path = PLAN) -> str:
    lines = plan.read_text(encoding="utf-8").splitlines()
    return "\n".join(lines[SECTION_8_3_LINES[0] - 1:SECTION_8_3_LINES[1]]) + "\n"


def freeze_integrity_body(freeze: dict) -> dict:
    """The exact object fill_freeze hashed: everything except freeze_file_sha256."""
    return {k: v for k, v in freeze.items() if k != "freeze_file_sha256"}


def verify_freeze_integrity(freeze: dict) -> None:
    """Recompute both stored hashes exactly as fill_freeze writes them."""
    canonical = json.dumps(freeze.get("entries") or [], sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False)
    entries_actual = sha256_text(canonical)
    if freeze.get("entries_sha256") != entries_actual:
        raise SystemExit(f"FREEZE.json entries_sha256 mismatch: stored "
                         f"{freeze.get('entries_sha256')!r} != recomputed {entries_actual}; "
                         "an entry was changed after the freeze was filled")
    file_actual = sha256_text(json.dumps(freeze_integrity_body(freeze), sort_keys=True,
                                         separators=(",", ":"), ensure_ascii=False))
    if freeze.get("freeze_file_sha256") != file_actual:
        raise SystemExit(f"FREEZE.json freeze_file_sha256 mismatch: stored "
                         f"{freeze.get('freeze_file_sha256')!r} != recomputed {file_actual}; "
                         "the freeze file was changed after it was filled")


def load_freeze(required: bool = False) -> dict | None:
    if not FREEZE.exists():
        if required:
            raise SystemExit(f"FREEZE.json missing at {FREEZE}; run --fill-freeze")
        return None
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    verify_freeze_integrity(freeze)
    return freeze


def freeze_values(freeze: dict | None) -> dict:
    if not freeze:
        return {}
    return {e["name"]: e.get("value") for e in freeze.get("entries") or []}


def resolve_artifact(value) -> Path:
    path = Path(value)
    return path if path.is_absolute() else WINDOW / path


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
                      "frozen_position": item.get("frozen_position"),
                      "her_tokens": item.get("her_tokens")})
    return items


def load_items(parts: str) -> dict[str, list[dict]]:
    items = {}
    if "a" in parts:
        items["a"] = load_part_a()
    if "b" in parts:
        items["b"] = load_part_b()
    return items


def load_order() -> dict[str, list[str]]:
    """The frozen order only; no prompt building (used by --paired-set)."""
    a = [json.loads(line)["task_id"] for line in PART_A_FILE.read_text(encoding="utf-8").splitlines()
         if line.strip()]
    b = [item["question_id"] for item in json.loads(PART_B_ORDERED.read_text(encoding="utf-8"))["items"]]
    return {"a": a, "b": b}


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


# --------------------------------------------------------------------------- freeze guards (GAP 1)
def verify_frozen_prompts(items: dict[str, list[dict]], freeze: dict | None, allow: bool) -> None:
    """Refuse when a built prompt or a vendor file does not match the freeze."""
    if freeze is None:
        if not allow:
            raise SystemExit("cannot verify prompts: FREEZE.json is missing")
        print("[freeze] WARNING: no FREEZE.json; prompt and vendor verification skipped", flush=True)
        return
    values = freeze_values(freeze)
    for part, entry_name in (("a", "part_a_prompt_texts"), ("b", "part_b_prompt_texts")):
        if part not in items:
            continue
        entry = values.get(entry_name)
        if not entry:
            if allow:
                print(f"[freeze] WARNING: {entry_name} is null; verification skipped", flush=True)
                continue
            raise SystemExit(f"freeze field {entry_name} is null; cannot verify Part {part.upper()} prompts")
        path = resolve_artifact(entry["path"])
        if not path.is_file():
            raise SystemExit(f"frozen prompt artifact missing: {path}")
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise SystemExit(f"frozen prompt file sha mismatch: {path} {actual} != {entry['sha256']}")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) != entry.get("count", len(rows)):
            raise SystemExit(f"frozen prompt file {path} has {len(rows)} rows, freeze says {entry.get('count')}")
        by_id = {(r.get("task_id") or r.get("question_id")): r for r in rows}
        for item in items[part]:
            tid = item["task_id"]
            row = by_id.get(tid)
            if row is None:
                raise SystemExit(f"frozen prompt file {path} has no row for {tid}")
            prompt_sha = sha256_text(item["prompt"])
            if prompt_sha != row.get("prompt_sha256"):
                raise SystemExit(f"Part {part.upper()} prompt mismatch for {tid}: built {prompt_sha} "
                                 f"!= frozen {row.get('prompt_sha256')}")
            if part == "b":
                msg_sha = sha256_text(canonical_json(messages_of(item)))
                if msg_sha != row.get("messages_sha256"):
                    raise SystemExit(f"Part B messages mismatch for {tid}: built {msg_sha} "
                                     f"!= frozen {row.get('messages_sha256')}")
    lcb = values.get("livecodebench_revision") or {}
    frozen_files = lcb.get("file_sha256") or {}
    for rel, expected in frozen_files.items():
        path = LCB_VENDOR / rel
        if not path.is_file():
            raise SystemExit(f"frozen LiveCodeBench file missing: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise SystemExit(f"LiveCodeBench file mismatch {rel}: {actual} != frozen {expected}")


def require_complete_freeze(freeze: dict | None, allow: bool, seed: int) -> None:
    """GAP 2: a real run needs freeze_complete true, or an explicit override."""
    if freeze is None:
        if not allow:
            raise SystemExit("FREEZE.json is missing; run --fill-freeze or pass --allow-incomplete-freeze")
        print("[freeze] WARNING: no FREEZE.json; accepted under --allow-incomplete-freeze", flush=True)
        return
    values = freeze_values(freeze)
    frozen_seed = values.get("request_seed")
    if frozen_seed is not None and seed != frozen_seed:
        raise SystemExit(f"seed {seed} != frozen request_seed {frozen_seed}; one constant seed is required")
    if freeze.get("freeze_complete") is True:
        return
    if not allow:
        raise SystemExit("FREEZE.json has freeze_complete false; sign the freeze or pass "
                         "--allow-incomplete-freeze")
    empty = [e["name"] for e in freeze.get("entries") or []
             if e.get("value") in (None, "", [], {})]
    print(f"[freeze] WARNING: freeze_complete is false; running with --allow-incomplete-freeze. "
          f"Accepted null/empty fields: {', '.join(empty) if empty else '(none)'}", flush=True)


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
    from strata_cli.bench_standard import (TEMPLATE_KWARGS, Target, payload_of,  # noqa: PLC0415
                                           stream_chat)
    got = {k: MODULE_SAMPLING.get(k) for k in SAMPLING}
    if got != SAMPLING or MODULE_SAMPLING.get("reasoning_effort") != REASONING_EFFORT:
        raise SystemExit(f"bench_standard sampling block changed: {MODULE_SAMPLING}")
    return stream_chat, Target, payload_of, dict(MODULE_SAMPLING), dict(TEMPLATE_KWARGS)


# --------------------------------------------------------------------------- samples, ledger, records
def safe_name(task_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id)


def record_path(out: Path, part: str, item: dict) -> Path:
    return out / "records" / f"part-{part}" / f"{item['index']:03d}_{safe_name(item['task_id'])}.json"


def record_for(out: Path, part: str, task_id: str, index: int | None = None) -> Path | None:
    if index is not None:
        path = record_path(out, part, {"index": index, "task_id": task_id})
        return path if path.exists() else None
    folder = out / "records" / f"part-{part}"
    matches = sorted(folder.glob(f"*_{safe_name(task_id)}.json")) if folder.is_dir() else []
    if len(matches) > 1:
        raise SystemExit(f"more than one record matches {part}/{task_id}: {matches}")
    return matches[0] if matches else None


def load_samples(samples: Path, out: Path, part: str) -> list[dict]:
    """Read sample rows; repair only an unterminated tail that has a record."""
    if not samples.exists():
        return []
    data = samples.read_bytes()
    if not data:
        return []
    chunks = data.split(b"\n")
    tail = chunks.pop()
    if tail:
        text = tail.decode("utf-8", "replace")
        try:
            parsed = json.loads(tail)
            valid = isinstance(parsed, dict) and set(parsed) == {"task_id", "completion"}
        except ValueError:
            parsed = None
            valid = False
        task_id = parsed.get("task_id") if valid else None
        if task_id is None:
            m = re.search(r'"task_id"\s*:\s*"([^"]+)"', text)
            task_id = m.group(1) if m else None
        record = record_for(out, part, task_id) if task_id else None
        if record is None:
            raise SystemExit(f"partial or corrupt tail in {samples} with no record for "
                             f"task_id {task_id!r}; tail_sha256 {sha256_text(text)}; refusing to truncate")
        if valid:
            chunks.append(tail)
            with samples.open("ab") as f:
                f.write(b"\n")
                f.flush()
                os.fsync(f.fileno())
            print(f"[repair] {samples}: terminated complete tail row {task_id}", flush=True)
        else:
            with samples.open("wb") as f:
                f.write(b"\n".join(chunks) + (b"\n" if chunks else b""))
                f.flush()
                os.fsync(f.fileno())
            print(f"[repair] {samples}: removed partial tail for {task_id}", flush=True)
    rows = []
    seen = set()
    for chunk in chunks:
        if not chunk.strip():
            continue
        try:
            row = json.loads(chunk)
        except ValueError as e:
            raise SystemExit(f"corrupt sample line in {samples}: {e}")
        if not isinstance(row, dict) or set(row) != {"task_id", "completion"}:
            raise SystemExit(f"sample row in {samples} is not the frozen shape")
        if row["task_id"] in seen:
            raise SystemExit(f"duplicate sample task_id {row['task_id']} in {samples}")
        seen.add(row["task_id"])
        rows.append(row)
    if len(rows) != len(seen):
        raise SystemExit(f"sample rows != unique task_ids in {samples}")
    return rows


def append_sample(samples: Path, task_id: str, completion: str) -> None:
    row = {"task_id": task_id, "completion": completion}
    if set(row) != {"task_id", "completion"}:
        raise AssertionError("sample row shape drifted")
    samples.parent.mkdir(parents=True, exist_ok=True)
    with samples.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def ledger_read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError as e:
            raise SystemExit(f"ledger {path} line {number} is not JSON: {e}")
    return rows


def lock_out(out: Path):
    """One writer per arm out dir (GAP 3)."""
    out.mkdir(parents=True, exist_ok=True)
    handle = (out / ".lock").open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise SystemExit(f"out dir {out} is locked by another run")
    return handle


# --------------------------------------------------------------------------- provenance (GAP 3)
def request_spec(item: dict, seed: int) -> dict:
    return {"id": item["task_id"], "messages": messages_of(item),
            "max_output_tokens": MAX_OUTPUT_TOKENS, "seed": seed, "concurrency": 1}


def expected_provenance(item: dict, seed: int, live: dict, schedule: dict, spec: dict,
                        payload_of, freeze_sha: str) -> dict:
    body = payload_of(request_spec(item, seed), None)
    window_args = list((spec or {}).get("window_args") or [])
    return {
        "messages_sha256": sha256_text(canonical_json(messages_of(item))),
        "request_sha256": sha256_text(canonical_json(body)),
        "engine_sha256": (live or {}).get("verified_sha256", ""),
        # The helper digest is the pinned file hash verified on disk, not a
        # runtime peer attestation; it is compared so a changed pin cannot resume.
        "helper_sha256": (live or {}).get("helper_verified_sha256", ""),
        "freeze_file_sha256": freeze_sha,
        "plan_sha256": schedule["plan_sha256"],
        "window_args": window_args,
        "window_args_sha256": sha256_text(canonical_json(window_args)),
    }


def verify_resume(out: Path, part: str, done: set[str], expected: dict[str, dict]) -> None:
    for task_id in sorted(done):
        record = record_for(out, part, task_id)
        if record is None:
            raise SystemExit(f"resume: sample {part}/{task_id} has no record; cannot prove provenance")
        row = json.loads(record.read_text(encoding="utf-8"))
        exp = expected[task_id]
        for field in ("messages_sha256", "request_sha256", "engine_sha256", "helper_sha256",
                      "freeze_file_sha256", "plan_sha256"):
            if row.get(field) != exp[field]:
                raise SystemExit(f"resume provenance mismatch {part}/{task_id} {field}: "
                                 f"record {row.get(field)!r} != current {exp[field]!r}")
        if list(row.get("window_args") or []) != exp["window_args"]:
            raise SystemExit(f"resume provenance mismatch {part}/{task_id} window_args: "
                             f"record {row.get('window_args')!r} != current {exp['window_args']!r}")


def validate_part_records(out: Path, part: str, order: list[str]) -> dict[str, dict]:
    """The one completion check shared by resume and pairing.

    A completed item needs three agreeing facts: a ledger item row, a
    task_id/completion sample row, and the frozen-index item record whose
    completion and digest match the sample.  Any disagreement is a hard failure,
    so neither resume nor pairing may adopt or score it.
    """
    index_of = {tid: index for index, tid in enumerate(order)}
    ledger_items: dict[str, dict] = {}
    for row in ledger_read(out / "ledger.jsonl"):
        if row.get("type") == "item" and row.get("part") == part:
            ledger_items[row["task_id"]] = row
    samples = {row["task_id"]: row for row in
               load_samples(out / f"samples-part-{part}.jsonl", out, part)}
    for tid in [*samples, *ledger_items]:
        if tid not in index_of:
            raise SystemExit(f"{part} item {tid} is not in the frozen order")
    extra = sorted(set(samples) - set(ledger_items))
    missing = sorted(set(ledger_items) - set(samples))
    if extra or missing:
        raise SystemExit(f"inconsistent {part} samples and ledger: "
                         f"samples without ledger rows {extra[:5]}, "
                         f"ledger rows without samples {missing[:5]}")
    validated: dict[str, dict] = {}
    for tid, sample in samples.items():
        index = index_of[tid]
        path = record_path(out, part, {"index": index, "task_id": tid})
        if not path.is_file():
            raise SystemExit(f"{part}/{tid} has a sample and ledger row but no frozen-index record {path}")
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("part") != part or rec.get("task_id") != tid or rec.get("index") != index:
            raise SystemExit(f"{part}/{tid} record identity does not match the frozen item: "
                             f"part={rec.get('part')!r} task_id={rec.get('task_id')!r} "
                             f"index={rec.get('index')!r}, expected index {index}")
        if rec.get("error") or rec.get("timed_out"):
            raise SystemExit(f"{part}/{tid} has an error/timed-out record but a sample row; "
                             "refusing to score it")
        if rec.get("completion") != sample["completion"]:
            raise SystemExit(f"{part}/{tid} sample completion differs from its record")
        if rec.get("completion_sha256") != sha256_text(sample["completion"]):
            raise SystemExit(f"{part}/{tid} sample completion digest differs from its record: "
                             f"record {rec.get('completion_sha256')!r} != "
                             f"sample {sha256_text(sample['completion'])!r}")
        validated[tid] = rec
    return validated


def verify_schedule(ledger: list[dict], arm: str, schedule: dict) -> None:
    """A resume may not append under a different effective T0."""
    starts = [row for row in ledger if row.get("type") == "run_start"]
    if not starts:
        return
    first = min(starts, key=lambda row: row["started_epoch"])
    if first.get("arm") != arm:
        raise SystemExit(f"resume arm mismatch: first ledger run {first.get('arm')!r} != {arm!r}")
    old = first.get("clock") or {}
    arm_clock = schedule["arms"][arm]
    current = {"plan_sha256": schedule["plan_sha256"],
               "window_zero_utc": schedule["window_zero_utc"],
               "window_end_utc": schedule["window_end_utc"],
               **{k: arm_clock[k] for k in ("start_utc", "last_start_utc", "hard_end_utc")}}
    for key, value in current.items():
        if old.get(key) != value:
            raise SystemExit(f"resume schedule mismatch {key}: ledger {old.get(key)!r} != "
                             f"current {value!r}; re-run with the original window start")


def completed_ids(out: Path, items: dict[str, list[dict]]) -> tuple[list[dict], dict[str, set[str]]]:
    """Ledger, samples and records must agree exactly; nothing unproven is adopted."""
    ledger = ledger_read(out / "ledger.jsonl")
    done = {part: set(validate_part_records(out, part, [it["task_id"] for it in part_items]))
            for part, part_items in items.items()}
    return ledger, done


# --------------------------------------------------------------------------- prefix expectation
def prefix_expectation(schedule: dict, arm: str, items: dict[str, list[dict]]) -> dict:
    span = schedule["arms"][arm]["hard_end_epoch"] - schedule["arms"][arm]["start_epoch"]
    part_a_tokens = 106246.0
    part_b = items.get("b") or []
    part_b_tokens = sum((it.get("her_tokens") or 26265) for it in part_b)

    def fits(rate: float) -> dict:
        remaining = max(0.0, span - part_a_tokens / rate)
        cumulative = 0
        count = 0
        for item in part_b:
            cumulative += item.get("her_tokens") or 26265
            if cumulative / rate <= remaining:
                count += 1
            else:
                break
        return {"rate_tok_s": rate, "part_a_seconds": round(part_a_tokens / rate, 1),
                "part_b_prefix_items": count,
                "part_b_prefix_tokens": cumulative if count else 0}

    return {"part_a": {"items": 164, "tokens": int(part_a_tokens),
                       "seconds_at_20_tok_s": round(part_a_tokens / 20.0, 1)},
            "part_b": {"items": len(part_b), "tokens": part_b_tokens},
            "arm_span_seconds": span,
            "at_20_tok_s": fits(20.0),
            "at_31_5_tok_s": fits(31.5),
            "note": "Part B is a prefix of the frozen list in her order"}


# --------------------------------------------------------------------------- arm run
def run_arm(arm: str, items: dict[str, list[dict]], schedule: dict, *, base_url: str,
            seed: int, out: Path, spec: dict | None = None, live: dict | None = None,
            no_wait: bool = False, verify_pin_hashes: bool = True,
            freeze_sha: str | None = None) -> dict:
    """Send every not-yet-done item until the arm's last-start, hard end or budget."""
    out = out.resolve()
    if any(str(out).startswith(str(root)) for root in FORBIDDEN_OUT_ROOTS):
        raise SystemExit(f"refusing to write under a protected production/loop directory: {out}")
    lock = lock_out(out)
    try:
        arm_clock = schedule["arms"][arm]
        started = time.time()
        pin = verify_pin(spec) if verify_pin_hashes and spec else {}
        engine = {"expected_sha256": (spec or {}).get("engine_sha", ""),
                  "verified_sha256": pin.get("engine_sha256", ""), "pid": None, "exe": None,
                  "helper_expected_sha256": (spec or {}).get("helper_sha256", ""),
                  "helper_verified_sha256": pin.get("helper_sha256", "")}
        if live:
            engine.update(live)
        freeze_hash = freeze_sha if freeze_sha is not None else (
            sha256_file(FREEZE) if FREEZE.exists() else "")

        stream_chat = target_cls = payload_of = None
        if items:
            stream_chat, target_cls, payload_of, _sampling, _template = bench_client()
        target = target_cls(base_url, None) if target_cls else None

        ledger_path = out / "ledger.jsonl"
        ledger, done = completed_ids(out, items)
        expected = {
            part: {item["task_id"]: expected_provenance(item, seed, engine, schedule, spec,
                                                               payload_of, freeze_hash)
                   for item in part_items}
            for part, part_items in items.items()
        }
        for part in done:
            verify_resume(out, part, done[part], expected[part])
        verify_schedule(ledger, arm, schedule)

        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}"
        run_start = {
            "type": "run_start", "run_id": run_id, "arm": arm,
            "started_utc": utc_iso(started), "started_epoch": started,
            "engine": engine, "loop_args": (spec or {}).get("window_args") or [],
            "request": {"base_url": base_url, "sampling": SAMPLING,
                        "reasoning_effort": REASONING_EFFORT,
                        "reasoning_budget_tokens": REASONING_BUDGET_TOKENS,
                        "max_output_tokens": MAX_OUTPUT_TOKENS, "timeout_s": REQUEST_TIMEOUT_S,
                        "concurrency": 1, "stream": True, "seed": seed},
            "clock": {"plan_path": schedule["plan_path"], "plan_sha256": schedule["plan_sha256"],
                      "window_zero_utc": schedule["window_zero_utc"],
                      "window_end_utc": schedule["window_end_utc"],
                      **{k: arm_clock[k] for k in ("start_utc", "last_start_utc", "hard_end_utc")}},
            "prefix_expectation": prefix_expectation(schedule, arm, items),
            "skipped_existing": {part: len(ids) for part, ids in done.items()},
        }
        append_jsonl(ledger_path, run_start)

        stop_reason = None
        if not no_wait and time.time() < arm_clock["start_epoch"]:
            print(f"[wait] arm {arm} starts {arm_clock['start_utc']}; waiting", flush=True)
            while time.time() < arm_clock["start_epoch"]:
                left = arm_clock["start_epoch"] - time.time()
                print(f"[wait] {left/60:.1f} min to start", flush=True)
                time.sleep(min(30.0, max(1.0, left)))

        if time.time() >= arm_clock["last_start_epoch"]:
            stop_reason = "started after the plan's last-start"
        else:
            for part, part_items in items.items():
                print(f"[arm] {arm} part {part}: {len(part_items)} items, "
                      f"{len(done.get(part, set()))} already done", flush=True)
                for item in part_items:
                    if item["task_id"] in done.get(part, set()):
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
                    spec_req = request_spec(item, seed)
                    print(f"[item] {arm} {part} {item['index']:3d} {item['task_id']} "
                          f"timeout {timeout:.0f}s", flush=True)
                    raw = stream_chat(target, spec_req, None, timeout_s=timeout)
                    seconds = round(time.time() - item_started, 3)
                    answer = "".join(raw.get("content") or [])
                    reasoning = "".join(raw.get("reasoning") or [])
                    usage = raw.get("usage") or {}
                    completion = extract_completion(answer)
                    prov = expected[part][item["task_id"]]
                    record = {
                        "arm": arm, "part": part, "task_id": item["task_id"], "index": item["index"],
                        "started_utc": utc_iso(item_started), "seconds": seconds,
                        "http_status": raw.get("http_status"), "finish_reason": raw.get("finish_reason"),
                        "error": raw.get("error"), "timed_out": bool(raw.get("timed_out")),
                        "usage": usage,
                        "completion_tokens": usage.get("completion_tokens"),
                        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                            "reasoning_tokens"),
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "answer_chars": len(answer), "reasoning_chars": len(reasoning),
                        "answer_sha256": sha256_text(answer),
                        "completion_sha256": sha256_text(completion),
                        "completion": completion, "answer": answer,
                        **prov,
                    }
                    path = record_path(out, part, item)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    write_json(path, record)
                    if raw.get("error") or not raw.get("done"):
                        append_jsonl(ledger_path, {
                            "type": "item_failed", "run_id": run_id, "part": part,
                            "task_id": item["task_id"], "index": item["index"],
                            "seconds": seconds, "timed_out": bool(raw.get("timed_out")),
                            "error": raw.get("error"),
                            "request_sha256": prov["request_sha256"],
                            "messages_sha256": prov["messages_sha256"]})
                        stop_reason = f"request failed: {raw.get('error')}"
                        write_json(out / "runs" / f"{run_id}.json",
                                   snapshot_run(out, run_id, arm, items, schedule, run_start))
                        print(f"[item] {arm} {part} {item['task_id']} FAILED: {raw.get('error')}",
                              flush=True)
                        break
                    append_sample(out / f"samples-part-{part}.jsonl", item["task_id"], completion)
                    done.setdefault(part, set()).add(item["task_id"])
                    append_jsonl(ledger_path, {
                        "type": "item", "run_id": run_id, "part": part,
                        "task_id": item["task_id"], "index": item["index"],
                        "seconds": seconds,
                        "completion_tokens": usage.get("completion_tokens"),
                        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                            "reasoning_tokens"),
                        "request_sha256": prov["request_sha256"],
                        "messages_sha256": prov["messages_sha256"]})
                    write_json(out / "runs" / f"{run_id}.json",
                               snapshot_run(out, run_id, arm, items, schedule, run_start))
                    derive_manifest(out, arm, items, schedule)
                    print(f"[item] {arm} {part} {item['task_id']} {seconds:.1f}s "
                          f"{usage.get('completion_tokens')} tok", flush=True)
                if stop_reason:
                    break

        ended = time.time()
        append_jsonl(ledger_path, {
            "type": "run_end", "run_id": run_id, "ended_utc": utc_iso(ended),
            "ended_epoch": ended, "elapsed_seconds": round(ended - started, 3),
            "truncated": bool(stop_reason), "reason": stop_reason})
        manifest = derive_manifest(out, arm, items, schedule)
        write_json(out / "runs" / f"{run_id}.json",
                   snapshot_run(out, run_id, arm, items, schedule, run_start))
        print(f"[arm] {arm} done: truncated={manifest['truncated']} "
              f"reason={manifest.get('truncated_reason')} "
              f"elapsed={manifest.get('elapsed_seconds')}s", flush=True)
        return manifest
    finally:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        finally:
            lock.close()


def snapshot_run(out: Path, run_id: str, arm: str, items: dict[str, list[dict]],
                 schedule: dict, run_start: dict) -> dict:
    ledger = [row for row in ledger_read(out / "ledger.jsonl")
              if row.get("run_id") == run_id]
    item_rows = [row for row in ledger if row.get("type") in ("item", "item_failed")]
    end = next((row for row in ledger if row.get("type") == "run_end"), None)
    return {"schema": "strata-quality-arm-run/1", "run_id": run_id, "arm": arm,
            "plan_sha256": schedule["plan_sha256"], "run_start": run_start,
            "run_end": end, "items": item_rows}


def derive_manifest(out: Path, arm: str, items: dict[str, list[dict]], schedule: dict) -> dict:
    """Derived view; the first start and every run stay in the append-only ledger."""
    ledger = ledger_read(out / "ledger.jsonl")
    starts = [row for row in ledger if row.get("type") == "run_start"]
    ends = [row for row in ledger if row.get("type") == "run_end"]
    if not starts:
        raise SystemExit("ledger has no run_start")
    first = min(starts, key=lambda row: row["started_epoch"])
    last_start = max(starts, key=lambda row: row["started_epoch"])
    end_by_run = {row["run_id"]: row for row in ends}
    done: dict[str, set[str]] = {}
    tokens: dict[str, int] = {}
    item_rows = []
    for row in ledger:
        if row.get("type") in ("item", "item_failed"):
            item_rows.append(row)
        if row.get("type") == "item":
            done.setdefault(row["part"], set()).add(row["task_id"])
            tokens[f"part_{row['part']}_total"] = tokens.get(f"part_{row['part']}_total", 0) + (
                row.get("completion_tokens") or 0)
    counts = {}
    samples = {}
    for part, part_items in items.items():
        path = out / f"samples-part-{part}.jsonl"
        completed = done.get(part, set())
        counts[f"part_{part}"] = {
            "total": len(part_items), "completed": len(completed),
            "skipped_existing": (last_start.get("skipped_existing") or {}).get(part, 0),
            "not_run": len(part_items) - len(completed)}
        samples[f"part_{part}"] = {"path": str(path), "rows": len(completed),
                                   "sha256": sha256_file(path) if path.exists() else None}
    tokens["all_total"] = sum(v for k, v in tokens.items() if k.endswith("_total"))
    runs = []
    for start in sorted(starts, key=lambda row: row["started_epoch"]):
        end = end_by_run.get(start["run_id"]) or {}
        run_items = [row for row in item_rows if row.get("run_id") == start["run_id"]]
        runs.append({"run_id": start["run_id"], "started_utc": start["started_utc"],
                     "ended_utc": end.get("ended_utc"),
                     "elapsed_seconds": end.get("elapsed_seconds"),
                     "truncated": end.get("truncated"), "reason": end.get("reason"),
                     "items": len(run_items),
                     "tokens": sum((row.get("completion_tokens") or 0) for row in run_items
                                   if row.get("type") == "item")})
    last_end = ends[-1] if ends else {}
    manifest = {
        "schema": "strata-quality-arm/1", "arm": arm,
        "engine": last_start.get("engine"), "loop_args": last_start.get("loop_args"),
        "request": last_start.get("request"), "clock": last_start.get("clock"),
        "prefix_expectation": last_start.get("prefix_expectation"),
        "first_started_utc": first["started_utc"], "first_started_epoch": first["started_epoch"],
        "last_started_utc": last_start["started_utc"],
        "ended_utc": last_end.get("ended_utc"),
        "elapsed_seconds": round(sum((run["elapsed_seconds"] or 0) for run in runs), 3),
        "truncated": bool(last_end.get("truncated")),
        "truncated_reason": last_end.get("reason"),
        "counts": counts, "tokens": tokens, "samples": samples,
        "items": item_rows,
        "not_run": [row for row in item_rows if row.get("type") == "item_failed"],
        "runs": runs,
        "ledger": str(out / "ledger.jsonl"),
    }
    write_json(out / "manifest.json", manifest)
    return manifest


# --------------------------------------------------------------------------- paired set (GAP 4)
def drop_reason(out: Path, part: str, task_id: str) -> str:
    record = record_for(out, part, task_id)
    if record is None:
        return "not run (clock, budget, or freeze refusal)"
    row = json.loads(record.read_text(encoding="utf-8"))
    if row.get("error"):
        err = row["error"]
        return f"failed: {err.get('kind')}: {str(err.get('message'))[:120]}"
    if row.get("timed_out"):
        return "timed out"
    return "record without sample row (interrupted before append)"


def write_paired_set(incumbent_out: Path, candidate_out: Path, dest: Path,
                     order_by_part: dict[str, list[str]]) -> dict:
    arms = {"incumbent": incumbent_out, "candidate": candidate_out}
    # Same completion check as resume: ledger item row + sample row + the
    # frozen-index record whose completion and digest agree.  Inconsistent data
    # fails closed here, before any grading input is written.
    validated = {arm: {part: validate_part_records(out, part, order)
                       for part, order in order_by_part.items()}
                 for arm, out in arms.items()}
    artifact = {"schema": "strata-quality-paired-set/1",
                "generated_utc": utc_iso(),
                "incumbent": str(incumbent_out), "candidate": str(candidate_out),
                "grading": {"note": "grade only these paired sample files, never the full arm samples",
                            "files": {}}}
    filtered_dir = dest.parent / "paired"
    filtered_dir.mkdir(parents=True, exist_ok=True)
    for part, order in order_by_part.items():
        paired = [tid for tid in order
                  if tid in validated["incumbent"][part] and tid in validated["candidate"][part]]
        drops = {}
        for arm, out in arms.items():
            drops[arm] = [{"task_id": tid, "reason": drop_reason(out, part, tid)}
                          for tid in order if tid not in validated[arm][part]]
        artifact[f"part_{part}"] = {
            "paired": paired, "count": len(paired),
            "incumbent_completed": len(validated["incumbent"][part]),
            "candidate_completed": len(validated["candidate"][part]),
            "drops": drops}
        for arm, out in arms.items():
            got = validated[arm][part]
            path = filtered_dir / f"{arm}-samples-part-{part}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for tid in paired:
                    f.write(json.dumps({"task_id": tid, "completion": got[tid]["completion"]}, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            artifact["grading"]["files"][f"part_{part}_{arm}"] = str(path)
        if part == "a" and len(paired) != len(order):
            artifact["part_a"]["warning"] = ("Part A grader needs all 164 task_ids; the paired set is "
                                             "incomplete, so Part A is not gradable as paired")
    write_json(dest, artifact)
    summary = ", ".join(f"part_{part} {artifact[f'part_{part}']['count']}/{len(order)}"
                        for part, order in order_by_part.items())
    print(f"[paired] {dest}: {summary}", flush=True)
    return artifact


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
    floor = 20.0
    return {"part_a_tokens_per_item": round(part_a_tokens, 1),
            "part_b_tokens_per_item": 26265,
            "assumed_tok_s": floor,
            "part_a_seconds_per_item": round(part_a_tokens / floor, 1),
            "part_b_seconds_per_item": round(26265 / floor, 1),
            "part_a_total_seconds": round(106246 / floor, 1),
            "source": "plan 8.4 measured 31.5 tok/s median / 14.9 minimum; 20 tok/s floor assumed"}


def dry_run(args) -> int:
    t0 = parse_window_start(args.window_start)
    schedule = build_schedule(t0, Path(args.plan))
    items = load_items(args.parts)
    freeze = load_freeze(required=False)
    verify_frozen_prompts(items, freeze, allow=True)
    spec = resolve_arm_spec(args)
    pin = verify_pin(spec)
    prefix = prefix_expectation(schedule, args.arm, items)
    print("QUALITY ARM DRY RUN", flush=True)
    print(f"seed {args.seed} (one constant for every item and both arms)", flush=True)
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
    print(f"cost assumption: {projected_cost()}", flush=True)
    print(f"[prefix] part A: {prefix['part_a']['items']}/164 items, {prefix['part_a']['tokens']} tokens, "
          f"{prefix['part_a']['seconds_at_20_tok_s']/60:.1f} min at 20 tok/s", flush=True)
    print(f"[prefix] part B: {prefix['part_b']['items']} items, {prefix['part_b']['tokens']} tokens in "
          f"frozen order; prefix inside the arm span: "
          f"{prefix['at_20_tok_s']['part_b_prefix_items']} at 20 tok/s, "
          f"{prefix['at_31_5_tok_s']['part_b_prefix_items']} at 31.5 tok/s", flush=True)
    d = schedule["arms"][args.arm]
    span = d["hard_end_epoch"] - d["start_epoch"]
    print(f"arm span {span/3600:.2f} h", flush=True)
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

    def clock(offset_start: float = -60, last_start: float = 3600, hard_end: float = 7200) -> dict:
        now = time.time()
        arm = {"start_epoch": now + offset_start, "start_utc": utc_iso(now + offset_start),
               "last_start_epoch": now + last_start, "last_start_utc": utc_iso(now + last_start),
               "hard_end_epoch": now + hard_end, "hard_end_utc": utc_iso(now + hard_end)}
        return {"plan_path": "selftest", "plan_sha256": "selftest",
                "window_zero_utc": "selftest", "window_end_utc": "selftest",
                "arms": {"incumbent": dict(arm), "candidate": dict(arm)}}

    def fake_spec(window_args=None, pin="fake") -> dict:
        return {"pin": Path(pin), "engine_sha": "", "helper_sha": "",
                "window_args": list(window_args or [])}

    live = {"verified_sha256": "fake-engine", "pid": 1, "exe": "fake"}
    items = {"a": [
        {"part": "a", "index": 0, "task_id": "Fake/0", "system": None, "prompt": "p0"},
        {"part": "a", "index": 1, "task_id": "Fake/1", "system": None, "prompt": "p1"},
    ]}
    try:
        arm_clock = clock()
        out = root / "arm"
        manifest = run_arm("incumbent", items, arm_clock, base_url=base, seed=7, out=out,
                           spec=fake_spec(), live=live, verify_pin_hashes=False,
                           freeze_sha="selftest")
        samples = out / "samples-part-a.jsonl"
        rows = [json.loads(l) for l in samples.read_text(encoding="utf-8").splitlines() if l.strip()]
        check(len(rows) == 2, "two sample rows written", str(rows))
        check(all(set(r) == {"task_id", "completion"} for r in rows), "sample rows are exactly task_id+completion")
        check(rows[0]["completion"] == "print(1)\n", "first fenced block extracted", repr(rows[0]["completion"]))
        check(manifest["counts"]["part_a"]["completed"] == 2, "manifest counts two completed")
        check(manifest["tokens"]["all_total"] == 14, "completion tokens recorded", str(manifest["tokens"]))

        record = json.loads(record_for(out, "a", "Fake/0").read_text(encoding="utf-8"))
        check(all(record.get(k) for k in ("request_sha256", "messages_sha256", "engine_sha256",
                                          "freeze_file_sha256", "plan_sha256")) and
              record.get("window_args") == [], "record carries provenance")

        manifest2 = run_arm("incumbent", items, arm_clock, base_url=base, seed=7, out=out,
                            spec=fake_spec(), live=live, verify_pin_hashes=False,
                            freeze_sha="selftest")
        rows2 = [json.loads(l) for l in samples.read_text(encoding="utf-8").splitlines() if l.strip()]
        check(len(rows2) == 2, "restart appended nothing", f"rows={len(rows2)}")
        check(manifest2["counts"]["part_a"]["skipped_existing"] == 2, "restart skipped both items")
        check(manifest2["first_started_utc"] == manifest["first_started_utc"] and
              len(manifest2["runs"]) == 2, "ledger preserves first start and both runs")

        try:
            run_arm("incumbent", items, arm_clock, base_url=base, seed=7, out=out,
                    spec=fake_spec(["--loop-passes", "3"]), live=live, verify_pin_hashes=False,
                    freeze_sha="selftest")
            mismatch_refused = False
        except SystemExit as e:
            mismatch_refused = "window_args" in str(e)
        check(mismatch_refused, "resume refuses changed window args")

        late = clock(last_start=-1, hard_end=600)
        out3 = root / "late"
        manifest3 = run_arm("incumbent", items, late, base_url=base, seed=7, out=out3,
                            spec=fake_spec(), live=live, verify_pin_hashes=False, freeze_sha="selftest")
        check(manifest3["truncated"] is True, "deadline cutoff marks the arm truncated")
        check(not (out3 / "samples-part-a.jsonl").exists(), "deadline cutoff writes no sample row")

        dup = root / "dup"
        run_arm("incumbent", items, clock(), base_url=base, seed=7, out=dup,
                spec=fake_spec(), live=live, verify_pin_hashes=False, freeze_sha="selftest")
        with (dup / "samples-part-a.jsonl").open("a", encoding="utf-8") as f:
            f.write((dup / "samples-part-a.jsonl").read_text(encoding="utf-8").splitlines()[0] + "\n")
        try:
            load_samples(dup / "samples-part-a.jsonl", dup, "a")
            duplicate_refused = False
        except SystemExit as e:
            duplicate_refused = "duplicate" in str(e)
        check(duplicate_refused, "duplicate sample rows refused")

        repair = root / "repair"
        run_arm("incumbent", items, clock(), base_url=base, seed=7, out=repair,
                spec=fake_spec(), live=live, verify_pin_hashes=False, freeze_sha="selftest")
        with (repair / "samples-part-a.jsonl").open("ab") as f:
            f.write(b'{"task_id": "Fake/0", "completion": "x"')
        repaired = load_samples(repair / "samples-part-a.jsonl", repair, "a")
        check(len(repaired) == 2 and (repair / "samples-part-a.jsonl").read_bytes().endswith(b"\n"),
              "partial tail repaired only with record")

        ghost = root / "ghost"
        ghost.mkdir()
        (ghost / "samples-part-a.jsonl").write_bytes(b'{"task_id": "Ghost/9", "completion": "x"')
        try:
            load_samples(ghost / "samples-part-a.jsonl", ghost, "a")
            ghost_refused = False
        except SystemExit as e:
            ghost_refused = "no record" in str(e)
        check(ghost_refused, "partial tail without record refused")

        FakeServer.delay = 2.0
        out4 = root / "timeout"
        timeout_items = {"a": [{"part": "a", "index": 0, "task_id": "Fake/slow",
                                "system": None, "prompt": "slow"}]}
        orig_timeout = globals()["REQUEST_TIMEOUT_S"]
        orig_min = globals()["MIN_REQUEST_S"]
        globals()["REQUEST_TIMEOUT_S"] = 0.5
        globals()["MIN_REQUEST_S"] = 0.0
        try:
            manifest4 = run_arm("incumbent", timeout_items, clock(), base_url=base, seed=7, out=out4,
                                spec=fake_spec(), live=live, verify_pin_hashes=False,
                                freeze_sha="selftest")
        finally:
            globals()["REQUEST_TIMEOUT_S"] = orig_timeout
            globals()["MIN_REQUEST_S"] = orig_min
            FakeServer.delay = 0.0
        check(manifest4["truncated"] is True and manifest4["items"][0]["timed_out"] is True,
              "open stream cut at the deadline", str(manifest4.get("truncated_reason")))
        check(not (out4 / "samples-part-a.jsonl").exists(), "timed-out item leaves no sample row")

        # GAP 1: frozen prompt and vendor hash refusals
        gap1 = root / "gap1"
        gap1.mkdir()
        prompt_path = gap1 / "prompts.jsonl"
        prompt_path.write_text(json.dumps({"task_id": "X/0", "prompt": "hello",
                                           "prompt_sha256": sha256_text("hello")}) + "\n",
                               encoding="utf-8")
        gap1_items = {"a": [{"part": "a", "index": 0, "task_id": "X/0",
                             "system": None, "prompt": "hello"}]}
        gap1_freeze = {"freeze_complete": True, "entries": [
            {"name": "part_a_prompt_texts", "value": {"path": str(prompt_path),
             "sha256": sha256_file(prompt_path), "count": 1}},
            {"name": "livecodebench_revision", "value": {"file_sha256": {}}}]}
        verify_frozen_prompts(gap1_items, gap1_freeze, allow=False)
        gap1_items["a"][0]["prompt"] = "HELLO"
        try:
            verify_frozen_prompts(gap1_items, gap1_freeze, allow=False)
            prompt_refused = False
        except SystemExit as e:
            prompt_refused = "prompt mismatch" in str(e)
        check(prompt_refused, "frozen prompt mismatch refused")

        bad_freeze = json.loads(json.dumps(gap1_freeze))
        bad_freeze["entries"][0]["value"]["sha256"] = "0" * 64
        try:
            verify_frozen_prompts({"a": [{"part": "a", "index": 0, "task_id": "X/0",
                                          "system": None, "prompt": "hello"}]}, bad_freeze, allow=False)
            file_refused = False
        except SystemExit as e:
            file_refused = "frozen prompt file sha mismatch" in str(e)
        check(file_refused, "frozen prompt file sha mismatch refused")

        vendor_freeze = json.loads(json.dumps(gap1_freeze))
        vendor_freeze["entries"][1]["value"]["file_sha256"] = {"missing.py": "0" * 64}
        try:
            verify_frozen_prompts({"a": [{"part": "a", "index": 0, "task_id": "X/0",
                                          "system": None, "prompt": "hello"}]}, vendor_freeze, allow=False)
            vendor_refused = False
        except SystemExit as e:
            vendor_refused = "LiveCodeBench file missing" in str(e)
        check(vendor_refused, "vendor file mismatch refused")

        # GAP 2: freeze gate
        incomplete = {"freeze_complete": False, "entries": [{"name": "window_times", "value": None}]}
        try:
            require_complete_freeze(incomplete, False, DEFAULT_SEED)
            freeze_refused = False
        except SystemExit as e:
            freeze_refused = "freeze_complete false" in str(e)
        check(freeze_refused, "incomplete freeze refused")
        require_complete_freeze(incomplete, True, DEFAULT_SEED)
        check(True, "incomplete freeze accepted only with the override")
        seeded = {"freeze_complete": True, "entries": [{"name": "request_seed", "value": 1}]}
        try:
            require_complete_freeze(seeded, True, 2)
            seed_refused = False
        except SystemExit as e:
            seed_refused = "request_seed" in str(e)
        check(seed_refused, "seed mismatch refused")

        # Freeze integrity: a changed signed field must not bypass the stored hashes.
        freeze_entries = [{"name": "request_seed", "state": "fixed", "value": DEFAULT_SEED}]
        freeze_doc = {"freeze_complete": True, "entries": freeze_entries, "filled_utc": "x"}
        freeze_doc["entries_sha256"] = sha256_text(json.dumps(
            freeze_entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
        freeze_doc["freeze_file_sha256"] = sha256_text(json.dumps(
            freeze_integrity_body(freeze_doc), sort_keys=True, separators=(",", ":"),
            ensure_ascii=False))
        verify_freeze_integrity(freeze_doc)
        freeze_doc["entries"][0]["value"] = DEFAULT_SEED + 1
        try:
            verify_freeze_integrity(freeze_doc)
            integrity_refused = False
        except SystemExit as e:
            integrity_refused = "entries_sha256" in str(e)
        check(integrity_refused, "freeze entry tamper refused on load")

        # Resume provenance: helper pin digest and effective window start.
        helper_out = root / "helper"
        run_arm("incumbent", items, arm_clock, base_url=base, seed=7, out=helper_out,
                spec=fake_spec(), live={**live, "helper_verified_sha256": "h1"},
                verify_pin_hashes=False, freeze_sha="selftest")
        try:
            run_arm("incumbent", items, arm_clock, base_url=base, seed=7, out=helper_out,
                    spec=fake_spec(), live={**live, "helper_verified_sha256": "h2"},
                    verify_pin_hashes=False, freeze_sha="selftest")
            helper_refused = False
        except SystemExit as e:
            helper_refused = "helper_sha256" in str(e)
        check(helper_refused, "resume refuses a changed helper pin digest")

        try:
            run_arm("incumbent", items, clock(offset_start=-90), base_url=base, seed=7, out=out,
                    spec=fake_spec(), live=live, verify_pin_hashes=False, freeze_sha="selftest")
            t0_refused = False
        except SystemExit as e:
            t0_refused = "schedule mismatch" in str(e)
        check(t0_refused, "resume refuses a different effective window start")

        # Pairing uses the same completion check as resume.
        def fabricate(out: Path, tid: str, index: int, completion: str, *,
                      ledger: bool = True, sample: str | None = None) -> None:
            rec = {"arm": "incumbent", "part": "a", "task_id": tid, "index": index,
                   "error": None, "timed_out": False,
                   "completion": completion, "completion_sha256": sha256_text(completion),
                   "request_sha256": "r", "messages_sha256": "m", "engine_sha256": "e",
                   "helper_sha256": "h", "freeze_file_sha256": "f", "plan_sha256": "p",
                   "window_args": []}
            path = record_path(out, "a", {"index": index, "task_id": tid})
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, rec)
            append_sample(out / "samples-part-a.jsonl", tid,
                          completion if sample is None else sample)
            if ledger:
                append_jsonl(out / "ledger.jsonl", {"type": "item", "run_id": "fabricated",
                                                    "part": "a", "task_id": tid, "index": index})

        good = root / "pair-good"
        fabricate(good, "Fake/0", 0, "c0")
        fabricate(good, "Fake/1", 1, "c1")
        orphan = root / "pair-orphan"
        fabricate(orphan, "Fake/0", 0, "c0")
        fabricate(orphan, "Fake/1", 1, "c1", ledger=False)
        try:
            write_paired_set(good, orphan, root / "orphan-set.json",
                             {"a": ["Fake/0", "Fake/1"]})
            orphan_refused = False
        except SystemExit as e:
            orphan_refused = "samples without ledger" in str(e)
        check(orphan_refused, "pairing refuses an orphan sample with no ledger row")

        changed = root / "pair-changed"
        fabricate(changed, "Fake/0", 0, "c0")
        fabricate(changed, "Fake/1", 1, "c1", sample="tampered")
        try:
            write_paired_set(good, changed, root / "changed-set.json",
                             {"a": ["Fake/0", "Fake/1"]})
            changed_refused = False
        except SystemExit as e:
            changed_refused = "completion" in str(e) and "differs" in str(e)
        check(changed_refused, "pairing refuses a sample whose completion changed")

        pair_a = root / "pair-a"
        pair_b = root / "pair-b"
        run_arm("incumbent", items, clock(), base_url=base, seed=7, out=pair_a,
                spec=fake_spec(), live=live, verify_pin_hashes=False, freeze_sha="selftest")
        run_arm("candidate", {"a": items["a"][:1]}, clock(), base_url=base, seed=7, out=pair_b,
                spec=fake_spec(), live=live, verify_pin_hashes=False, freeze_sha="selftest")
        paired = write_paired_set(pair_a, pair_b, root / "paired-set.json",
                                  {"a": ["Fake/0", "Fake/1"]})
        check(paired["part_a"]["paired"] == ["Fake/0"] and paired["part_a"]["count"] == 1,
              "paired set is the intersection")
        drop = paired["part_a"]["drops"]["candidate"]
        check(len(drop) == 1 and drop[0]["task_id"] == "Fake/1" and bool(drop[0]["reason"]),
              "paired set records drop reasons", str(drop))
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
                                "messages_sha256": sha256_text(canonical_json(messages_of(item)))},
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
        "request_seed": DEFAULT_SEED,
    }
    for name, value in values.items():
        if name not in entries:
            entries[name] = {"name": name, "state": "run-time", "source": "freeze fill", "value": value,
                             "instruction": None}
        entries[name]["value"] = value
        entries[name]["state"] = "fixed" if value is not None else entries[name].get("state", "run-time")
    entries["request_seed"]["source"] = FREEZE_SEED_SOURCE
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
    nulls = [e["name"] for e in out["entries"] if e["value"] in (None, "", [], {})]
    print(f"[freeze] wrote {FREEZE}", flush=True)
    print(f"[freeze] prompt artifacts {a_path} ({len(part_a)}) and {b_path} ({len(part_b)})", flush=True)
    print(f"[freeze] section 8.3 {section} verified", flush=True)
    print(f"[freeze] request_seed {DEFAULT_SEED} ({FREEZE_SEED_SOURCE})", flush=True)
    print(f"[freeze] entries_sha256 {out['entries_sha256']}", flush=True)
    print(f"[freeze] still null/empty ({len(nulls)}): {', '.join(nulls)}", flush=True)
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


def paired_set_cli(args) -> int:
    order = load_order()
    write_paired_set(Path(args.incumbent_out), Path(args.candidate_out), Path(args.paired_out), order)
    return 0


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
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--allow-incomplete-freeze", action="store_true",
                    help="permit a real run while FREEZE.json says freeze_complete false")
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
    ap.add_argument("--paired-set", action="store_true",
                    help="write the intersection of both arms and the filtered grading samples")
    ap.add_argument("--incumbent-out", default=str(WINDOW / "arms" / "incumbent"))
    ap.add_argument("--candidate-out", default=str(WINDOW / "arms" / "candidate"))
    ap.add_argument("--paired-out", default=str(WINDOW / "paired-set.json"))
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if args.fill_freeze:
        return fill_freeze()
    if args.paired_set:
        return paired_set_cli(args)
    if args.dry_run:
        return dry_run(args)

    freeze = load_freeze(required=False)
    require_complete_freeze(freeze, args.allow_incomplete_freeze, args.seed)
    spec = resolve_arm_spec(args)
    out = Path(args.out) if args.out else WINDOW / "arms" / args.arm
    if any(str(out.resolve()).startswith(str(root)) for root in FORBIDDEN_OUT_ROOTS):
        raise SystemExit(f"refusing to write under a protected production/loop directory: {out}")
    schedule = build_schedule(parse_window_start(args.window_start), Path(args.plan))
    items = load_items(args.parts)
    verify_frozen_prompts(items, freeze, allow=args.allow_incomplete_freeze)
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
                           spec=spec, live=live, verify_pin_hashes=True, no_wait=args.no_wait)
    finally:
        if restore_needed and run is not None:
            print("[restore] restoring production to the incumbent boot", flush=True)
            try:
                restore_production(run)
                print("[restore] production restored to the incumbent", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[restore] FAILED: {exc}", flush=True)
                raise
    inc = WINDOW / "arms" / "incumbent"
    cand = WINDOW / "arms" / "candidate"
    if (inc / "samples-part-b.jsonl").exists() and (cand / "samples-part-b.jsonl").exists():
        write_paired_set(inc, cand, WINDOW / "paired-set.json",
                         {part: [item["task_id"] for item in part_items]
                          for part, part_items in items.items()})
    else:
        print("[paired] both arms do not have Part B samples yet; run --paired-set when they do",
              flush=True)
    return 0 if not manifest.get("truncated") else 3


if __name__ == "__main__":
    sys.exit(main())
