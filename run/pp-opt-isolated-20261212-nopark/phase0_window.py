#!/usr/bin/env python3
"""Phase 0 measurement harness: prompt-cache window, two conversations plus a cold prefix.

Plan: /home/srcds/.opencode/plan/20261208_strata_prompt_reread_two_conversations.md
  section 0e exclusion ledger, 0b2 evidence capture, 0g harness, gate (k).

Legs (printed as one row each, one JSON file each):
  A1       fresh conversation A (long doc + question)
  B1       fresh conversation B, different system prompt marker
  A2       follow-up on A
  B2       follow-up on B
  A3-edit  follow-up on A after an EARLIER user message is changed
           (smaller/divergent document, so the prompt is shorter than the parked state)
  A4a..    drop-answer repeats: replay A1's exact prompt, the parked generation
           minus its generated answer.  Prompt tokens n are shorter than the parked
           depth T, so shared == n is the branch-N condition (the 173,109 -> 169,724
           shape); the measured gap is printed per leg.
  B3       follow-up on B
  S        different system prompt prefix (exactly one cold read expected, not a failure)

Evidence (plan 0b2, operator corrections):
  - per leg: engine-log byte offset before/after and every "strata serve:
    (conversation cache|prompt)" line in that range, written to <out>/<leg>/engine.log.txt
  - park capture AT PARK TIME: byte-copy the parked .sess into <out>/<leg>/evidence/.
    Never a hard link: the engine refuses and deletes any cache file with nlink != 1,
    so a link of a parked generation corrupts the tier at the next scan.
  - per capture: conversation, log byte offset of the park line, checkpoint depths
    from the log, a sha256 of the linked/copied file, and a provenance gate that the
    CPST checkpoint prefixes in the .sess manifest match the log's listed depths.
  - boot log: the byte range from the last "engine started:" line to run start and the
    previous boot's tail are copied to <out>/boot/ before the first leg.

Ledger: A2, A3-edit, B2, B3 and the A4 drop legs are classified BEFORE aggregation,
from engine log text only, as included / rotation / capacity / peer / unknown.
The exact regexes are in this file and printed in the report.  A leg that cannot be
classified is reported unknown; the harness never invents a classification.
  included  prompt line reports cached_tokens > 0 (state included in the prompt)
  peer      a disk restore in the range mounted more tokens than this prompt, so the
            mounted state cannot be a prefix of this prompt (one-mount limit)
  capacity  an explicit "snapshot ... over the N MiB RAM ceiling" line in the range
  rotation  a disk park in the range reports evicted>=1 or superseded>=1 and this
            conversation had a previous park (a generation rotated out)
  unknown   anything else, including a prefix/pair selector skip whose log text does
            not name rotation, capacity or peer

Exit codes: 0 ok; 2 usage/config; 3 drop-leg gate failed; 4 HTTP/leg failure;
5 same-build control missing (bounded comparison is STEP 5); 6 dry-run sample/regex
validation failed;
7 STRATA_DISK_BEST_TRACE produced no [disk-best] line (trace gate);
8 a [disk-best] line could not be bound unambiguously to its request;
9 free space fell below the floor at a park, or an allocation-failure line appeared.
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from needle_bench import haystack, CHARS_PER_TOKEN  # noqa: E402

AB9_DRIVER = Path("/mnt/srcds/Strata/bench/ab-v0210/rpcprof/ab9_driver.py")
_ab9_spec = importlib.util.spec_from_file_location("ab9_driver", AB9_DRIVER)
ab9 = importlib.util.module_from_spec(_ab9_spec)
_ab9_spec.loader.exec_module(ab9)


class _SubprocessShim:
    # Stands in for subprocess inside the loaded ab9_driver module only: the
    # sampler's nvidia-smi poll must be a no-op on this AMD-only box.
    SubprocessError = subprocess.SubprocessError

    @staticmethod
    def run(cmd, *a, **kw):
        if isinstance(cmd, (list, tuple)) and cmd and str(cmd[0]).startswith("nvidia-smi"):
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.run(cmd, *a, **kw)


ab9.subprocess = _SubprocessShim()


class LegMemSampler(ab9.MemSampler):
    pass

# Engine switches the leg record must prove.  The runner captures them from the
# live engine pid and passes them as JSON; the block below always carries all
# four names so an absent switch is an explicit null, never a missing key.
# STRATA_CPU_BATCH_WORKER is recorded as null because the switch was removed from
# the engine when the worker commit was dropped; the symbol no longer exists in
# the decode tree, so its null means "not a supported switch", not "off".
ENGINE_FLAGS_VARS = ("STRATA_PROMPT_STAGE_MEMO", "STRATA_PROMPT_STAGE_MEMO_MIB",
                     "STRATA_CPU_BATCH_WORKER", "STRATA_DRAFT_COMMIT_OVERLAP")


def engine_flags_block(raw: str) -> dict[str, str | None]:
    # live_run() calls this only when --engine-flags-json is non-empty; an empty
    # capture is refused by the runner before the harness starts, so there is no
    # all-null fallback here.
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("--engine-flags-json is not an object")
    return {k: data.get(k) for k in ENGINE_FLAGS_VARS}


def engine_rocblas_block(raw: str) -> dict:
    # The runner captures this while the window engine is alive; only the runner
    # supplies it, so a direct harness run has no BLAS block.
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("--engine-rocblas-json is not an object")
    return {"path": data.get("path"), "sha256": data.get("sha256")}

# ---------------------------------------------------------------- ledger regexes
# Every pattern below is matched against the engine log text of one leg.  They are
# printed verbatim in the report so a reader can reproduce the classification.
RE_SERVE_LINE = re.compile(r"^strata serve: (?:conversation cache|prompt) .*$", re.M)
RE_PROMPT = re.compile(
    r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms")
RE_DISK_PARK = re.compile(
    r"strata serve: conversation cache: disk park streamed (\d+) tokens idle to (\S+) "
    r"in ([\d.]+) ms;([^\n]*)")
RE_PARK_ANCHOR = re.compile(r"anchor=(\d+)")
RE_PARK_PAIR = re.compile(r"pair=(\d+)")
RE_PARK_EVICTED = re.compile(r"evicted=([1-9]\d*)")
RE_PARK_SERIAL = re.compile(r"serial=(\d+)")
RE_PARK_SUPERSEDED = re.compile(r"superseded=([1-9]\d*)")
RE_RESTORE = re.compile(
    r"strata serve: conversation cache: restored (\d+) tokens from disk "
    r"\((checkpoint|full generation)\) in ([\d.]+) ms: ([^\n]*)")
RE_OVER_CEILING = re.compile(
    r"strata serve: conversation cache: parked to disk only \((\d+) tokens, snapshot "
    r"(\d+) MiB over the (\d+) MiB RAM ceiling")
RE_RAM_CEILING = re.compile(
    r"strata serve: conversation cache: RAM ceiling (\d+) MiB")
RE_GEN_ANCHOR = re.compile(
    r"strata serve: STRATA_GEN_ANCHOR: anchor at (\d+) tokens "
    r"\(deepest was (\d+):")
RE_NO_LIVE_PREFIX = re.compile(
    r"strata serve: conversation cache: skip parking \([^\n]*"
    r"checkpoint is not a live token prefix[^\n]*\)")
RE_TARGET_ONLY = re.compile(
    r"strata serve: conversation cache: checkpoint at (\d+) is target-only "
    r"\(no legal pair boundary at (\d+)")
# A park reports evicted=1 in every normal generation rotation; that is bookkeeping,
# not a miss reason.  Only an explicit supersession (or a literal "rotation" reason)
# is treated as the ledger's rotation class.
RE_ROTATION_REASON = re.compile(
    r"strata serve: conversation cache: [^\n]*\b(?:rotat|superseded=[1-9])")
# Trace line (STRATA_DISK_BEST_TRACE=1), one per candidate generation at restore
# (bench/fault-va/out/m3-disk-restore-trace-protocol-20261207.md):
#   [disk-best] serial=T n shared K a b ckpts deepest_ckpt full=<verdict> ckpt=<verdict> selected
# Fields are read tolerantly; deepest_ckpt and selected are required for gate (k).
TRACE_FIELDS = {
    "serial": re.compile(r"serial[= ](\S+)"),
    "T": re.compile(r"\bT=(-?\d+)"),
    "n": re.compile(r"\bn[= ](\d+)"),
    "shared": re.compile(r"shared[= ](-?\d+)"),
    "deepest_ckpt": re.compile(r"deepest_ckpt[= ](-?\d+)"),
    "selected": re.compile(r"selected[= ](-?\d+)"),
    "full": re.compile(r"full=(\S+)"),
    "ckpt": re.compile(r"ckpt=(\S+)"),
}
RE_ALLOC_FAILURE = re.compile(
    r"(?i)(allocation fail|out of memory|bad_alloc|cannot allocate|cudaErrorMemoryAllocation)")
RE_DISK_BEST = re.compile(r"^.*\[disk-best\] .*$", re.M)

LEDGER_REGEXES = {
    "RE_PROMPT": RE_PROMPT,
    "RE_DISK_PARK": RE_DISK_PARK,
    "RE_RESTORE": RE_RESTORE,
    "RE_OVER_CEILING": RE_OVER_CEILING,
    "RE_RAM_CEILING": RE_RAM_CEILING,
    "RE_PARK_EVICTED": RE_PARK_EVICTED,
    "RE_PARK_SUPERSEDED": RE_PARK_SUPERSEDED,
    "RE_NO_LIVE_PREFIX": RE_NO_LIVE_PREFIX,
    "RE_TARGET_ONLY": RE_TARGET_ONLY,
}

# Plan 0e denominators and gate (k).  The plan names 12 continuation legs; this
# harness ships 7 of them.  Unshipped legs are listed and NEVER counted.
PLAN_CONTINUATION_MIN = 10
PLAN_CONTINUATION_TOTAL = 12
PLAN_CONTINUATION_NAMES = ("A2", "A3-edit", "A4a", "A4b", "A4c", "A5",
                           "B2", "B3", "B4", "B5", "B6", "B7")
SHIPPED_PLAN_CONTINUATION = ("A2", "A3-edit", "A4a", "A4b", "A4c", "B2", "B3")
UNSHIPPED_PLAN_CONTINUATION = ("A5", "B4", "B5", "B6", "B7")
EXTRA_CONTINUATION = ("R1a", "R1b", "R1c", "R1d", "R1e", "R1f",
                      "AB1a", "AB1b", "AB1c", "AB1d")
PLAN_DROP_MIN = 3
PLAN_DROP_TOTAL = 3
# The adapter writes this proof at preflight from the three recomputed solo
# comparisons.  An A1 leg is timed, so it is refused without the marker.
SOLO_PARITY_MARKER = "solo-parity-ok.json"
# Deliberately mirrors run_arm.PACKET: the adapter reads this run-directory
# PINS.json, and the harness must read the same authoritative file, not a repo
# copy that carries no read_solo_trace key.  It must move with run_arm.PACKET;
# there is no environment override.
SOLO_PARITY_PINS = Path("/mnt/srcds/Strata/run/loop-split-ab-20261210") / "PINS.json"
TRACE_BINDING_METHOD = ("no request id in the trace: request order + prompt token count, "
                        "matching trace lines in each leg's engine-log byte range")

# Plan 0g / gate (k): the selector step each forced-condition leg exercises.
FORCED_CONDITION_MAP = {
    "A3-edit": "pair/prefix rule: earlier user message changed; the parked state is not a prefix",
    "A4a": "pair/prefix rule: replay a prompt whose parked state was a different branch",
    "A4b": "pair/prefix rule: parked state is ahead of the prompt (last answer dropped)",
    "A4c": "pair/prefix rule: planted state ahead of the prompt, second repeat",
    "B2": "peer/one-mount: second prefix interleaved with A",
    "B3": "peer/one-mount: second prefix interleaved with A",
    "R1": "rotation: 6 turns on one conversation, >4 parks, serial continuity across [disk-best]",
    "AB1": "eviction/peer churn: A,B,A,B interleaved so the one-snapshot RAM budget is exceeded",
    "S": "cold prefix: new system prompt, no shared prefix, one cold read expected",
}
NOT_EXERCISED = {
    "eviction/churn": "exercised by AB1a-d (A,B,A,B); a peer/eviction generation is rotated, "
                      "but a capacity-driven failure is NOT forced",
    "rotation": "exercised by R1a-f (six turns, >5 disk parks, serial continuity across "
                "[disk-best])",
    "capacity": "NOT forced: free space is asserted >= 15 GiB at every park and "
                "allocation-failure lines must be absent",
}


# ---------------------------------------------------------------- small helpers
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


# ----------------------------------------------------- solo-parity A1 marker
def pinned_reader_sha() -> tuple[str, str]:
    """The pinned read_solo_trace sha256 and a named refusal when it is absent.

    A missing file or key is a refusal, never an empty string that the marker
    check would later report as a reader mismatch.
    """
    try:
        pins = json.loads(SOLO_PARITY_PINS.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return "", (f"cannot read {SOLO_PARITY_PINS}: {e}; the harness needs the "
                    "adapter's authoritative pins file")
    entry = pins.get("read_solo_trace")
    if not isinstance(entry, dict) or not entry.get("sha256"):
        return "", (f"{SOLO_PARITY_PINS} has no read_solo_trace.sha256 entry; the "
                    "harness needs the adapter's authoritative pins file")
    return entry["sha256"], ""


def boot_engine_sha(log_path: Path, offset: int) -> tuple[str, str]:
    """sha256 of the engine the boot log says started at `offset`, or a refusal.

    The marker must be bound to the engine this boot actually started.  Read the
    log's own "engine started: <path>" line instead of trusting a CLI value.
    """
    try:
        text = read_range(log_path, offset, offset + (64 << 10))
    except OSError as e:
        return "", f"cannot read {log_path} at offset {offset}: {e}"
    m = re.search(r"engine started:\s+(\S+)", text.decode("utf-8", "replace"))
    if not m:
        return "", (f"no 'engine started: <path>' line at offset {offset} in "
                    f"{log_path}; cannot bind the A1 marker to a booted engine")
    exe = Path(m.group(1))
    try:
        return sha256_file(exe), ""
    except OSError as e:
        return "", f"cannot hash the booted engine {exe}: {e}"


def a1_marker_gate(out_dir: Path, diagnostic: bool, engine_sha: str) -> str:
    """Empty when a timed A1 may run; otherwise the named refusal.

    A1 is timed parity evidence and requires the adapter's recomputed solo-parity
    proof bound to the booted engine.  A --diagnostic-replay A1 is not parity
    evidence and is exempt: that flag is CLI-only (argparse store_true) and is
    never read from a config or the environment, so a timed run cannot set it.
    """
    if diagnostic:
        return ""
    marker = solo_parity_marker_path(out_dir)
    reader_pin, pin_problem = pinned_reader_sha()
    if pin_problem:
        return pin_problem
    return solo_parity_marker_problem(marker, reader_pin, engine_sha)


def comparison_ids_sha256(first: list[int], second: list[int], completion: int) -> str:
    """Digest the compared ids with their shape, matching the pinned reader."""
    payload = {"first": list(first), "second": list(second),
               "shape": [len(first), len(second), completion]}
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":"),
                   sort_keys=True).encode("utf-8")).hexdigest()


def invocation_sha256(invocation: dict) -> str:
    """Digest a reader invocation, matching the pinned reader's writer."""
    return hashlib.sha256(
        json.dumps(invocation, separators=(",", ":"),
                   sort_keys=True).encode("utf-8")).hexdigest()


def solo_parity_marker_path(out_dir: Path) -> Path:
    """Find the marker in --out, or in the adapter's run parent.

    run_arm.py writes <run out>/solo-parity-ok.json and the runner passes
    <run out>/records as the harness --out, so the parent fallback is limited to
    that adapter layout (out_dir.name == "records").  A direct harness run writes
    the marker in --out; a sibling /x/../solo-parity-ok.json must not authorize it.
    """
    direct = out_dir / SOLO_PARITY_MARKER
    if direct.is_file() or out_dir.name != "records":
        return direct
    return out_dir.parent / SOLO_PARITY_MARKER


def solo_parity_marker_problem(marker: Path, reader_pin: str,
                                engine_sha: str) -> str:
    """Empty string when the marker is a valid pinned solo-parity proof.

    The marker embeds the raw id arrays, not just booleans, so identity and the
    terminal id are recomputed here.  It must also name the engine it was proven
    on (marker contract: top-level pins.engine_sha256 == sha256 of the booted
    engine), so a marker left behind by an earlier engine cannot authorize a
    re-run on a different binary.  A marker written before that field existed is
    refused as "pins.engine_sha256 is missing".
    """
    if not marker.is_file():
        return f"{marker.name} is missing at {marker} (A1 requires a solo-parity proof)"
    if not reader_pin:
        return (f"cannot read the pinned read_solo_trace sha256 from "
                f"{SOLO_PARITY_PINS}")
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return f"{marker.name}: cannot read marker: {e}"
    if not isinstance(data, dict):
        return f"{marker.name}: marker is not a JSON object"
    pins = data.get("pins")
    if not isinstance(pins, dict) or not pins.get("engine_sha256"):
        return (f"{marker.name}: pins.engine_sha256 is missing; a marker must "
                "name the engine sha256 it was proven on")
    if pins["engine_sha256"] != engine_sha:
        return (f"{marker.name}: pins.engine_sha256 {pins['engine_sha256']!r} != "
                f"booted engine {engine_sha!r}")
    if data.get("reader_sha256") != reader_pin:
        return (f"{marker.name}: reader_sha256 {data.get('reader_sha256')!r} != "
                f"pinned read_solo_trace {reader_pin!r}")
    comparisons = data.get("comparisons")
    if not isinstance(comparisons, list) or not comparisons:
        return f"{marker.name}: comparisons is missing or empty"
    for i, comp in enumerate(comparisons):
        where = f"{marker.name}: comparisons[{i}]"
        if not isinstance(comp, dict):
            return f"{where} is not a JSON object"
        if comp.get("reader_sha256") != reader_pin:
            return (f"{where}: reader_sha256 {comp.get('reader_sha256')!r} != "
                    f"pinned read_solo_trace {reader_pin!r}")
        first, second = comp.get("first"), comp.get("second")
        if not isinstance(first, list) or not isinstance(second, list):
            return f"{where}: first/second arrays are absent"
        if not all(type(x) is int for x in first + second):
            return f"{where}: first/second arrays are not integer lists"
        completion = comp.get("completion_tokens")
        if type(completion) is not int or completion < 1:
            return f"{where}: completion_tokens is missing or not a positive integer"
        if len(first) != len(second) or len(first) != completion:
            return (f"{where}: array lengths {len(first)} and {len(second)} do not "
                    f"match completion_tokens {completion}")
        digest = comparison_ids_sha256(first, second, completion)
        if comp.get("ids_sha256") != digest:
            return (f"{where}: ids_sha256 {comp.get('ids_sha256')!r} != "
                    f"recomputed {digest}")
        invocation = comp.get("reader_invocation")
        if not isinstance(invocation, dict):
            return f"{where}: reader_invocation is missing or not an object"
        invocation_digest = invocation_sha256(invocation)
        if comp.get("reader_invocation_sha256") != invocation_digest:
            return (f"{where}: reader_invocation_sha256 "
                    f"{comp.get('reader_invocation_sha256')!r} != recomputed "
                    f"{invocation_digest}")
        same = first == second
        terminal = first[-1] == second[-1]
        if comp.get("identical") is not same:
            return (f"{where}: identical={comp.get('identical')!r} disagrees with "
                    f"the arrays (equal={same})")
        if not same:
            return f"{where}: full token ids are not identical"
        if comp.get("terminal_identical") is not terminal:
            return (f"{where}: terminal_identical={comp.get('terminal_identical')!r} "
                    f"disagrees with the arrays (equal={terminal})")
        if comp.get("first_terminal") != first[-1]:
            return (f"{where}: first_terminal {comp.get('first_terminal')!r} != "
                    f"first array's last id {first[-1]!r}")
        if comp.get("second_terminal") != second[-1]:
            return (f"{where}: second_terminal {comp.get('second_terminal')!r} != "
                    f"second array's last id {second[-1]!r}")
    return ""


def divergence_chars(a: str, b: str) -> tuple[int, bool]:
    """First differing character index in two full answer texts.

    Returns (index, identical).  Identical texts report their full length and
    identical=True.  Divergence is in characters because the split engine refuses
    logprobs and token ids are unavailable; the index is the shorter length when
    one text is a prefix of the other.
    """
    if a == b:
        return len(a), True
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i, False
    return min(len(a), len(b)), False


def read_range(path: Path, start: int, end: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(start)
        return f.read(max(0, end - start))


# The engine prints one "T <id>" line per generated token on stdout.  server.py
# consumes those lines and yields them as text; they never reach the engine log
# (stderr) and the OpenAI HTTP JSON carries only text + usage, so the raw ids are
# unavailable from either channel.  A tiny opt-in server hook (STRATA_LOG_TOKENS=
# <path>, see TOKEN_ID_HOOK.md) appends the same lines to a sidecar file, and a
# leg's byte range over that file then yields its exact temp-0 token-id stream.
RE_TOKEN_ID = re.compile(r"^T[ \t]+(?:(\d+)[ \t]+)?(\d+)[ \t]*$", re.MULTILINE)


def parse_token_ids(text: str) -> list[int]:
    """Generated token ids from "T <id>" (solo) or "T <rid> <id>" (parallel) lines."""
    return [int(m.group(2)) for m in RE_TOKEN_ID.finditer(text)]


def parse_serve_lines(text: str) -> list[str]:
    return RE_SERVE_LINE.findall(text)


def parse_parks(text: str) -> list[dict]:
    parks = []
    for m in RE_DISK_PARK.finditer(text):
        rest = m.group(4)
        a = RE_PARK_ANCHOR.search(rest)
        p = RE_PARK_PAIR.search(rest)
        e = RE_PARK_EVICTED.search(rest)
        s = RE_PARK_SUPERSEDED.search(rest)
        sr = RE_PARK_SERIAL.search(rest)
        parks.append({
            "tokens": int(m.group(1)),
            "path": m.group(2),
            "seconds": float(m.group(3)),
            "anchor": int(a.group(1)) if a else None,
            "pair": int(p.group(1)) if p else None,
            "evicted": int(e.group(1)) if e else 0,
            "superseded": int(s.group(1)) if s else 0,
            "serial": int(sr.group(1)) if sr else None,
            "offset": m.start(),
        })
    return parks


def parse_restores(text: str) -> list[dict]:
    return [{"tokens": int(m.group(1)), "kind": m.group(2),
             "seconds": float(m.group(3)), "detail": m.group(4),
             "offset": m.start()}
            for m in RE_RESTORE.finditer(text)]


def parse_trace_line(line: str) -> dict:
    out = {"raw": line}
    for name, rx in TRACE_FIELDS.items():
        m = rx.search(line)
        out[name] = m.group(1) if m else None
    for key in ("T", "n", "shared", "deepest_ckpt", "selected"):
        try:
            out[key] = int(out[key]) if out[key] is not None else None
        except (TypeError, ValueError):
            out[key] = None
    return out


def trace_evidence(parsed: dict, prompt_tokens: int | None, reused: int,
                   restored: bool, attribution: str,
                   attribution_reason: str) -> dict:
    """One bound [disk-best] line judged by prefix relation, not gate (k).

    prefix_valid (alias `valid`, alias `counted`): the two token sequences are
      prefix-related, shared == min(T, n).  A leg with shared != min(T, n) is
      invalid by construction, never a refusal.
    shape:
      regenerate:   shared == n < T (prompt is a prefix of the generation)
      continuation: shared == T < n (generation is a prefix of the prompt)
      none:         anything else, including an invalid prefix relation
    reproduction: prefix_valid and selected > 0 and no restore/mount line in the
      leg and reuse == 0.  No n-5 threshold: the operator replaced it because a
      park whose deepest checkpoint is n-7 is still a legitimate reproduction.
    cold_discard: prefix_valid and n < T and no restore and reuse == 0
      (informational; reproduction is the graded condition).
    displaced: the engine serves the operator's own sessions on :8009, so a leg
      can be interleaved with or displaced by a real request.  When the leg's own
      prompt cannot be matched to its own n, attribution is
      `displaced-by-external-traffic` and the leg is invalid, never counted.
    """
    out = dict(parsed)
    n, T = parsed.get("n"), parsed.get("T")
    shared = parsed.get("shared")
    deepest, selected = parsed.get("deepest_ckpt"), parsed.get("selected")
    if attribution == "displaced-by-external-traffic":
        out.update({"valid": False, "prefix_valid": False, "counted": False,
                    "shape": "none", "prefix_relation": "unbound",
                    "restored": restored, "reused": reused,
                    "cold_discard": False, "reproduction": False,
                    "invalid": "displaced by external traffic",
                    "reason": attribution_reason})
        return out
    if attribution != "unique-prompt-in-range" or None in (n, T, shared, deepest, selected):
        out.update({"valid": False, "prefix_valid": False, "counted": False,
                    "shape": "none", "prefix_relation": "unbound",
                    "restored": restored, "reused": reused,
                    "cold_discard": False, "reproduction": False,
                    "invalid": None,
                    "reason": f"attribution {attribution}: {attribution_reason}"})
        return out
    shorter = n < T
    prefix = shared == min(T, n)
    relation = ("prompt-in-generation" if (prefix and shorter) else
                "generation-in-prompt" if prefix else "divergent")
    shape = ("regenerate" if (shared == n and n < T) else
             "continuation" if (shared == T and T < n) else "none")
    reproduction = bool(prefix and selected is not None and selected > 0
                        and not restored and reused == 0)
    out.update({
        "valid": prefix, "prefix_valid": prefix, "counted": prefix,
        "shape": shape, "prefix_relation": relation,
        "restored": restored, "reused": reused,
        "cold_discard": bool(prefix and shorter and not restored and reused == 0),
        "reproduction": reproduction,
        "invalid": None,
        "reason": (f"shape={shape}, selected={selected} > 0, restored={restored}, "
                   f"reused={reused}") if prefix
                  else f"invalid-by-construction: shared {shared} != min(T,n) {min(T, n)}",
    })
    return out





# ---------------------------------------------------------------- reuse attribution
# The Phase 1 lane changed the always-on attribution line.  Parse every line as
# name=value pairs and require a NAMED subset per tag; never read by position and
# never default a missing key.  Old form: resume=<pre-contest>.  New form:
# held=<pre-contest> after=<post-mount>.  Unknown keys are ignored on purpose.
KV_PAIR = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(-?[0-9]+|[A-Za-z_][A-Za-z0-9_]*)")
SHAPE_NAMES = {"no_candidate", "regenerate", "continuation", "edited", "equal"}
LABEL_NAMES = {"dropped_candidate", "disk_wins_without_mount", "parked_beats_disk",
               "refusal", "wrong_mount"}
REQUIRED_KV = {
    "disk-best": ("serial", "T", "n", "shared", "selected"),
    "reuse": ("serial", "n", "shared", "disk_full", "winner", "mounted", "rc"),
    "reuse-dropped": ("serial", "disk", "n"),
}
RE_OUT_RESTORED_RAM = re.compile(
    r"strata serve: conversation cache: restored [0-9]+ tokens "
    r"[(](?:live|checkpoint|whole|full generation)[)] in ")
RE_OUT_BORROWED = re.compile(
    r"strata serve: conversation cache: borrowed [0-9]+ tokens from a parked conversation")
RE_OUT_RESTORED_DISK = re.compile(
    r"strata serve: conversation cache: restored [0-9]+ tokens from disk "
    r"[(](?:full generation|checkpoint)[)] in ")
RE_OUT_DISK_SKIPPED = re.compile(
    r"strata serve: conversation cache: disk restore skipped [(]")


def parse_kv_line(line: str) -> dict | None:
    """Parse a tagged engine line into name=value fields; never by position."""
    s = line.strip()
    if s.startswith("[disk-best]"):
        tag, rest = "disk-best", s[len("[disk-best]"):]
    elif "strata serve: reuse: disk candidate dropped at the contest" in s:
        tag, rest = "reuse-dropped", s.split("strata serve: reuse:", 1)[1]
    elif "strata serve: reuse:" in s:
        tag, rest = "reuse", s.split("strata serve: reuse:", 1)[1]
    else:
        return None
    kv = {}
    for m in KV_PAIR.finditer(rest):
        key, raw = m.group(1), m.group(2)
        try:
            kv[key] = int(raw)
        except ValueError:
            kv[key] = raw
    return {"tag": tag, "kv": kv, "raw": line}


def require_kv(parsed: dict) -> list[str]:
    """The tag's named subset; a missing required key fails the leg closed.

    reuse has two forms: the old one (resume= pre-contest, held/after absent)
    and the new one (held= pre-contest, after= post-mount, both required).
    """
    kv = parsed["kv"]
    missing = [k for k in REQUIRED_KV.get(parsed["tag"], ()) if k not in kv]
    if parsed["tag"] == "reuse" and "resume" not in kv:
        for key in ("held", "after"):
            if key not in kv:
                missing.append(key)
    return missing


def cross_check_outcomes(text: str, kv: dict) -> str | None:
    """The pre-existing outcome lines are the independent oracle for winner/mounted."""
    winner, mounted, rc = kv.get("winner"), kv.get("mounted"), kv.get("rc")
    restored_disk = bool(RE_OUT_RESTORED_DISK.search(text))
    restored_ram = bool(RE_OUT_RESTORED_RAM.search(text))
    borrowed = bool(RE_OUT_BORROWED.search(text))
    skipped = bool(RE_OUT_DISK_SKIPPED.search(text))
    if winner == "disk" and mounted == 1 and not restored_disk:
        return "winner=disk mounted=1 but no 'restored ... tokens from disk' line"
    if winner == "disk" and mounted == 0 and rc == 1 and not skipped:
        return "winner=disk rc=1 but no 'disk restore skipped' line"
    if winner in ("parked", "slot") and mounted == 1 and not (restored_ram or borrowed):
        return "winner=%s mounted=1 but no whole-restore/borrow line" % winner
    if restored_disk and winner != "disk":
        return "'restored ... tokens from disk' present but winner=%s" % winner
    return None


def classify_leg(lines: list[str] | str, designed: str | None = None,
                 prompt_tokens: int | None = None,
                 parked_depth: int | None = None,
                 expected_serial: int | None = None,
                 require_reuse: bool = True,
                 completed: bool = True, http_status: int | None = None,
                 error: str = "") -> dict:
    """Classify one leg against the engine relation; the design is compared, not assumed.

    Inputs, not the logged line, own n and T: prompt_tokens is this leg's own prompt
    length and parked_depth is A0's captured park depth.  The reuse: line must agree
    with them.  Exactly one reuse: line must fall in the leg's byte range.  The
    [disk-best] trace is matched to the winner by serial and compared only on n.
    Shapes follow DiskBestMatch.shared, which is always <= disk_full:
      shared == -1                -> no_candidate
      shared == n and n == full   -> equal (not counted)
      shared == n and n < full    -> regenerate
      shared == full and full < n -> continuation
      0 <= shared < min(full, n)  -> edited
    A mount whose shared is not min(full, n) is a wrong mount, never a pass.
    """
    text = lines if isinstance(lines, str) else chr(10).join(lines)
    parsed = [p for p in (parse_kv_line(ln) for ln in text.splitlines()) if p]
    reuse_lines = [p for p in parsed if p["tag"] == "reuse"]
    diskbest_lines = [p for p in parsed if p["tag"] == "disk-best"]
    dropped = [p for p in parsed if p["tag"] == "reuse-dropped"]
    out = {"shape": "unknown", "label": None, "disposition": "invalid",
           "invalid": None, "fields": {}, "serial": None, "restore_required": False,
           "refusal": False, "wrong_mount": False, "counted": False,
           "n": None, "full": None, "shared": None}
    for d in dropped:
        dm = require_kv(d)
        if dm:
            out["invalid"] = "dropped line missing required key(s): " + ", ".join(dm)
            out["fields"] = dict(d["kv"])
            out["serial"] = d["kv"].get("serial")
            return out
    # A leg that never completed, or completed with no reuse: line, was not
    # measured; it is not evidence of another writer.  Only two or more reuse:
    # lines prove genuine overlap with an external writer.
    if not completed:
        out["disposition"] = "not_measured"
        out["invalid"] = None
        out["not_measured"] = (
            "not_measured: request did not complete (HTTP %s, %s); read %d bytes "
            "with %d reuse: line(s); not attributable"
            % (http_status, error, len(text.encode("utf-8")), len(reuse_lines)))
        return out
    if require_reuse and len(reuse_lines) == 0:
        out["disposition"] = "not_measured"
        out["invalid"] = None
        out["not_measured"] = (
            "not_measured: request completed (HTTP 200) but read %d bytes with 0 "
            "reuse: lines" % len(text.encode("utf-8")))
        return out
    if require_reuse and len(reuse_lines) > 1:
        out["invalid"] = ("displaced by external traffic: %d reuse: lines in the leg's "
                          "byte range" % len(reuse_lines))
        out["disposition"] = "invalid"
        return out
    reuse = reuse_lines[0] if reuse_lines else None
    primary = reuse if reuse is not None else (
        diskbest_lines[0] if len(diskbest_lines) == 1 else None)
    if primary is None:
        out["invalid"] = ("no reuse: line and %d [disk-best] lines"
                          % len(diskbest_lines))
        return out
    missing = require_kv(primary)
    if missing:
        out["invalid"] = "missing required key(s): " + ", ".join(missing)
        out["fields"] = dict(primary["kv"])
        out["serial"] = primary["kv"].get("serial")
        return out
    if reuse is not None and diskbest_lines:
        matches = [d for d in diskbest_lines
                   if d["kv"].get("serial") == reuse["kv"].get("serial")]
        if len(matches) > 1:
            out["invalid"] = ("%d [disk-best] lines share the winner serial"
                              % len(matches))
            return out
        if len(matches) == 1:
            dn, rn = matches[0]["kv"].get("n"), reuse["kv"].get("n")
            if dn != rn:
                out["invalid"] = "[disk-best] n=%s != reuse n=%s" % (dn, rn)
                return out
        # zero matches: the winner is not among the scanned lines; ignore the trace
    fields = dict(reuse["kv"]) if reuse is not None else dict(primary["kv"])
    out["fields"] = fields
    out["serial"] = fields.get("serial")
    line_n = fields.get("n")
    line_full = fields.get("disk_full", fields.get("T"))
    shared = fields.get("shared")
    if reuse is not None:
        if prompt_tokens is not None and line_n != prompt_tokens:
            out["invalid"] = ("reuse n=%s != leg prompt_tokens=%s"
                              % (line_n, prompt_tokens))
            return out
        if parked_depth is not None and line_full != parked_depth:
            out["invalid"] = ("reuse disk_full=%s != A0 park depth=%s"
                              % (line_full, parked_depth))
            return out
        if (expected_serial is not None
                and fields.get("serial") not in (0, None)
                and fields.get("serial") != expected_serial):
            out["invalid"] = ("reuse serial=%s != A0 park serial=%s: a foreign "
                              "generation won" % (fields.get("serial"), expected_serial))
            return out
    n = prompt_tokens if prompt_tokens is not None else line_n
    full = parked_depth if parked_depth is not None else line_full
    out["n"], out["full"], out["shared"] = n, full, shared
    if shared is None or n is None or full is None:
        out["invalid"] = "shape needs shared, n and disk_full/T"
        return out
    if shared == -1:
        shape = "no_candidate"
    elif shared == n and shared == full:
        shape = "equal"
    elif shared == n and n < full:
        shape = "regenerate"
    elif shared == full and full < n:
        shape = "continuation"
    elif 0 <= shared < min(full, n):
        shape = "edited"
    else:
        shape = "unknown"
    out["shape"] = shape
    out["restore_required"] = shape == "regenerate"
    winner = fields.get("winner")
    mounted = fields.get("mounted")
    rc = fields.get("rc")
    prefix = shared is not None and shared >= 0 and shared == min(full, n)
    # A mount is legitimate only when its own [disk-best] line shows the selected
    # checkpoint as a prefix of the prompt.  A newer generation has a deeper full
    # generation and a new serial, but the selected checkpoint is still <= n;
    # that is what "the engine's newer generation is legitimate" means.
    winner_line = next((d for d in diskbest_lines
                        if d["kv"].get("serial") == fields.get("serial")), None)
    raw_selected = None if winner_line is None else winner_line["kv"].get("selected")
    selected = raw_selected if isinstance(raw_selected, int) and not isinstance(raw_selected, bool) else None
    if winner_line is not None and raw_selected is not None and selected is None:
        out["invalid"] = ("mounted checkpoint selected=%r is not an integer length"
                          % (raw_selected,))
        return out
    if (mounted == 1 and selected is not None
            and not (0 < selected <= min(n, full))):
        out["invalid"] = ("mounted checkpoint selected=%s is not a prefix of the "
                          "prompt n=%s (full=%s)" % (selected, n, full))
        return out
    # A refusal is a considered candidate the selector rejected, not merely
    # "nothing mounted".  A0's clean no_candidate also has mounted == 0.
    # (i) the reuse line carries the refusal when a candidate is still present
    #     there: shared >= 0, a candidate depth > 0, and shared below min(full, n).
    # (ii) the captured engine collapses a rejected candidate to shared=-1/disk=0,
    #     so the [disk-best] trace is the reliable evidence: selected == 0 while
    #     a candidate has 0 <= shared < min(T, n).
    candidate_depth = max(int(fields.get(k) or 0)
                          for k in ("held", "slot", "parked", "disk", "disk_full"))
    line_refusal = bool(
        mounted == 0 and rc in (0, None)
        and shared is not None and shared >= 0
        and candidate_depth > 0
        and shared < min(full, n))
    trace_refusal = bool(
        mounted == 0 and rc in (0, None) and any(
            d["kv"].get("selected") == 0
            and d["kv"].get("n") == n
            and d["kv"].get("shared") is not None
            and d["kv"].get("T") is not None
            and 0 <= d["kv"]["shared"] < min(d["kv"]["T"], n)
            for d in diskbest_lines))
    out["refusal"] = bool(line_refusal or trace_refusal)
    out["wrong_mount"] = bool(mounted == 1 and not prefix)
    if out["wrong_mount"]:
        out["invalid"] = ("wrong mount: the mounted state is not a prefix "
                          "(shared=%s, min(full,n)=%s)" % (shared, min(full, n)))
    if mounted == 1 and rc not in (0, None) and not out["invalid"]:
        # The engine derives mounted from rc for a disk winner, so a line that
        # claims a mount with a failed restore is internally inconsistent.
        out["invalid"] = ("winner=%s mounted=1 but rc=%s: a mounted restore cannot "
                          "fail" % (winner, rc))
    if out["wrong_mount"]:
        label = "wrong_mount"
    elif dropped and any(d["kv"].get("serial") == out["serial"] for d in dropped):
        label = "dropped_candidate"
    elif winner == "disk" and rc == 1 and mounted == 0:
        label = "disk_wins_without_mount"
    elif out["refusal"]:
        label = "refusal"
    elif shape == "no_candidate":
        label = "no_candidate"
    elif shape == "equal":
        label = "equal"
    elif winner in ("parked", "slot") and mounted == 1:
        label = "parked_beats_disk"
    else:
        label = None
    out["label"] = label
    # A mount is only provable from its own trace line.  For a designed regenerate,
    # a line that claims mounted == 1 without a [disk-best] line for the winner
    # serial (or without the selected field on it) fails closed instead of being
    # counted on the reuse line alone.
    if designed == "regenerate" and mounted == 1 and selected is None:
        out["invalid"] = ("mounted but no [disk-best] line binds winner serial=%s: "
                          "a disk mount is not provable without its own trace"
                          % fields.get("serial"))
        return out
    if reuse is not None and not out["wrong_mount"]:
        cross = cross_check_outcomes(text, fields)
        if cross:
            out["invalid"] = cross
            return out
    if shape == "unknown":
        out["invalid"] = ("unrecognised shape (shared=%s n=%s full=%s)"
                          % (shared, n, full))
        return out
    if designed is not None:
        if designed == "refusal":
            measured = ("wrong_mount" if out["wrong_mount"] else
                        "refusal" if out["refusal"] else "no_refusal")
        elif designed in LABEL_NAMES:
            measured = label
        else:
            measured = shape
        if designed != measured:
            out["invalid"] = "measured %s != designed %s" % (measured, designed)
            return out
    out["counted"] = bool(shape in ("regenerate", "continuation")
                          and not out["wrong_mount"] and mounted == 1)
    out["disposition"] = ("invalid" if out["invalid"] else
                          "counted" if out["counted"] else "shape-only")
    return out
def read_sess_checkpoints(path: Path) -> tuple[list[dict] | None, str]:
    """Read a v2 .sess manifest's CPST checkpoint prefixes (read-only, bounded).

    Layout (src/core/conversation_file.cpp): header 64 B, magic STRSESS\\x02,
    manifest_bytes at offset 40 (u64 LE); manifest sections tag:u32 len:u64;
    CPST body count:u64 then count x 19 x 8-byte fields, prefix first and
    ring_id at field 11.
    """
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            h = f.read(64)
            if len(h) < 64 or h[:8] != b"STRSESS\x02":
                return None, "not a v2 .sess file (magic)"
            manifest_bytes = int.from_bytes(h[40:48], "little")
            if manifest_bytes > (64 << 20) or manifest_bytes + 64 > size:
                return None, f"manifest_bytes {manifest_bytes} out of bounds"
            md = f.read(manifest_bytes)
    except OSError as e:
        return None, f"read failed: {e}"
    off, checks = 0, None
    while off + 12 <= len(md):
        tag = int.from_bytes(md[off:off + 4], "little")
        n = int.from_bytes(md[off + 4:off + 12], "little")
        off += 12
        if tag == 0:
            break
        body = md[off:off + n]
        if len(body) != n:
            return None, "truncated manifest section"
        if tag == 0x54535043:  # CPST
            count = int.from_bytes(body[:8], "little")
            if 8 + count * 19 * 8 != n:
                return None, f"CPST length {n} != 8 + {count}*19*8"
            checks = []
            for i in range(count):
                b = body[8 + i * 19 * 8:]
                checks.append({
                    "prefix": int.from_bytes(b[0:8], "little"),
                    "ring_id": int.from_bytes(b[88:96], "little"),
                })
        off += n
    if checks is None:
        return None, "no CPST section"
    return checks, ""


def http_json(base_url: str, method: str, path: str, body: dict | None,
              timeout: float, api_key: str = "") -> tuple[int, dict | None, str]:
    req = urllib.request.Request(base_url.rstrip("/") + path, method=method)
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("Authorization", "Bearer " + api_key)
    try:
        with urllib.request.urlopen(req, data=data, timeout=timeout) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else {}), ""
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = {"body": raw[:400].decode("utf-8", "replace")}
        return e.code, parsed, f"HTTP {e.code}"
    except (urllib.error.URLError, OSError) as e:
        return 0, None, str(e)


def wait_for_health(base_url: str, api_key: str, timeout: float) -> tuple[bool, str]:
    """Poll /health every 2 s until it answers 200 or the bounded deadline passes.

    A rebooted server must never be measured as a new engine generation, so a leg
    after the first waits for a live, answering /health before it is fired.
    """
    deadline = time.time() + timeout
    last = None
    while True:
        status, _body, err = http_json(base_url, "GET", "/health", None, 10, api_key)
        if status == 200:
            return True, "HTTP 200"
        last = status
        if time.time() >= deadline:
            return False, ("/health did not return 200 within %.0fs (last status %s%s)"
                           % (timeout, last, (", " + err) if err else ""))
        time.sleep(2)


# ---------------------------------------------------------------- documents
def build_documents(seed: int, doc_tokens: int, small_doc_tokens: int) -> dict:
    n = int(doc_tokens * CHARS_PER_TOKEN)
    base = seed % 20_000_000
    doc_a = haystack(n + base)[base:]
    doc_b = haystack(n + base + 5_000_003)[base + 5_000_003:]
    n_s = int(small_doc_tokens * CHARS_PER_TOKEN)
    base_s = (seed + 7919) % 20_000_000
    doc_s = haystack(n_s + base_s)[base_s:]
    doc_a_edit = haystack(n_s + base_s + 104_729)[base_s + 104_729:]
    doc_ab_b = haystack(n_s + base_s + 209_759)[base_s + 209_759:]
    return {
        "seed": seed,
        "base": base,
        "base_s": base_s,
        "doc_a": doc_a,
        "doc_b": doc_b,
        "doc_s": doc_s,
        "doc_a_edit": doc_a_edit,
        "sha_a": sha256_text(doc_a),
        "sha_b": sha256_text(doc_b),
        "sha_s": sha256_text(doc_s),
        "sha_a_edit": sha256_text(doc_a_edit),
        "doc_ab_b": doc_ab_b,
        "sha_ab_b": sha256_text(doc_ab_b),
    }


Q_A1 = ("\n\nWrite a detailed report of roughly 3,000 tokens (about 12,000 characters) "
        "describing the kinds of files that make up the text above, one paragraph per file type.")
Q_A2 = ("\n\nNow write a detailed report of roughly 3,000 tokens (about 12,000 characters) "
        "explaining which of those file types you would edit to change compiler flags, and why.")
Q_A3E = "\n\nWrite a detailed report of roughly 1,500 tokens about how compiler flags are stored in build files."
Q_A3E2 = "\n\nNow name the one file you would open first, and why."
Q_B1 = ("\n\nWrite a detailed report of roughly 3,000 tokens (about 12,000 characters) "
        "describing the kinds of files that make up the text above.")
Q_B2 = "\n\nNow write a detailed report of roughly 3,000 tokens about which of those files hold build settings."
Q_B3 = "\n\nNow write a detailed report of roughly 3,000 tokens about how those settings reach the compiler."
Q_S = "\n\nReply with the single word OK."


def build_leg_specs(docs: dict, repeat: int, dry: bool, max_tokens: int = 3600) -> list[dict]:
    """Ordered leg specs.  Each spec's build(state) returns the message payload."""
    state: dict = {"A": [], "B": [], "a1": "", "b1": "", "b2": "",
                   "R": [], "ABA": [], "ABB": []}
    ph = "[dry-run assistant placeholder]" if dry else ""

    def sys_b():
        return {"role": "system",
                "content": "B marker: this is conversation B; do not share state with conversation A."}

    def sys_s():
        return {"role": "system",
                "content": "S marker: synthetic cold prefix; a distinct system prompt."}

    def a1():
        return state["a1"] or ph

    def b1():
        return state["b1"] or ph

    def b2():
        return state["b2"] or ph

    def a_after(answer: str) -> None:
        state["a1"] = answer

    def b1_after(answer: str) -> None:
        state["b1"] = answer

    def b2_after(answer: str) -> None:
        state["b2"] = answer

    # R1: six turns on one conversation.  The first five park a generation each;
    # R1f's lookup exposes serial continuity across the [disk-best] lines.
    Q_R = "\n\nName one file type from the text above."
    Q_R_FOLLOW = "\n\nName one more file type from the text above."
    state["R"] = [{"role": "user", "content": docs["doc_s"] + Q_R}]

    def r_after(answer: str) -> None:
        state["R"].append({"role": "assistant", "content": answer})
        state["R"].append({"role": "user", "content": Q_R_FOLLOW})

    # AB1: A, B, A, B; one-snapshot RAM budget exceeded, park/restore churn runs.
    Q_AB = "\n\nName one file type from the text above."
    Q_AB_FOLLOW = "\n\nName one more file type from the text above."
    state["ABA"] = [{"role": "user", "content": docs["doc_a_edit"] + Q_AB}]
    state["ABB"] = [{"role": "user", "content": docs["doc_ab_b"] + Q_AB}]

    def ab_after(key: str):
        def after(answer: str) -> None:
            state[key].append({"role": "assistant", "content": answer})
            state[key].append({"role": "user", "content": Q_AB_FOLLOW})
        return after

    legs = []

    def add(name, conv, kind, build, leg_max_tokens, note, forced="", after=None,
            designed=None):
        legs.append({"name": name, "conversation": conv, "kind": kind, "build": build,
                     "max_tokens": leg_max_tokens, "note": note, "forced": forced,
                     "after": after, "designed": designed})

    add("A1", "A", "fresh",
        lambda: [{"role": "user", "content": docs["doc_a"] + Q_A1}],
        max_tokens, "long doc A + question", after=a_after)

    add("B1", "B", "fresh",
        lambda: [sys_b(), {"role": "user", "content": docs["doc_b"] + Q_B1}],
        max_tokens, "long doc B, different system prompt marker", after=b1_after)

    add("A2", "A", "continuation",
        lambda: [{"role": "user", "content": docs["doc_a"] + Q_A1},
                 {"role": "assistant", "content": a1()},
                 {"role": "user", "content": Q_A2}],
        max_tokens, "follow-up on A")

    add("B2", "B", "continuation",
        lambda: [sys_b(), {"role": "user", "content": docs["doc_b"] + Q_B1},
                 {"role": "assistant", "content": b1()},
                 {"role": "user", "content": Q_B2}],
        max_tokens, "follow-up on B", FORCED_CONDITION_MAP["B2"], after=b2_after)

    add("A3-edit", "A", "continuation",
        lambda: [{"role": "user", "content": docs["doc_a_edit"] + Q_A3E},
                 {"role": "assistant", "content": a1()},
                 {"role": "user", "content": Q_A3E2}],
        max(1, max_tokens // 2), "earlier user message changed; smaller divergent doc",
        FORCED_CONDITION_MAP["A3-edit"])

    def a4():
        # A1's exact prompt: the parked generation is prompt + answer, so this
        # prompt is a strict prefix of it (branch N: n < T, shared == n).
        return [{"role": "user", "content": docs["doc_a"] + Q_A1}]

    letters = [chr(ord("a") + i) if i < 26 else str(i + 1) for i in range(repeat)]
    for letter in letters:
        add("A4" + letter, "A", "drop", a4,
            max_tokens, "replay A1's exact prompt: parked generation minus its answer",
            FORCED_CONDITION_MAP.get("A4" + letter, FORCED_CONDITION_MAP["A4b"]))

    add("B3", "B", "continuation",
        lambda: [sys_b(), {"role": "user", "content": docs["doc_b"] + Q_B1},
                 {"role": "assistant", "content": b1()},
                 {"role": "user", "content": Q_B2},
                 {"role": "assistant", "content": b2()},
                 {"role": "user", "content": Q_B3}],
        max_tokens, "third follow-up on B", FORCED_CONDITION_MAP["B3"])

    for i in range(6):
        name = "R1" + "abcdef"[i]
        add(name, "R", "continuation", lambda: list(state["R"]),
            8, "rotation leg: 5 parks then serial continuity", FORCED_CONDITION_MAP["R1"],
            after=r_after)

    for i, key, conv in ((0, "ABA", "AB-A"), (1, "ABB", "AB-B"),
                         (2, "ABA", "AB-A"), (3, "ABB", "AB-B")):
        name = "AB1" + "abcd"[i]
        add(name, conv, "continuation", (lambda k: lambda: list(state[k]))(key),
            8, "interleaved A/B/A/B: one-snapshot RAM budget exceeded",
            FORCED_CONDITION_MAP["AB1"], after=ab_after(key))

    add("S", "S", "cold",
        lambda: [sys_s(), {"role": "user", "content": docs["doc_s"] + Q_S}],
        8, "different system prompt prefix; exactly one cold read expected")

    # W2: park one generation (A0), then reuse it three ways.  W2 must run in a
    # dedicated, empty conversation-cache dir: A0 is the very first message in
    # conversation W2 and is only a clean no_candidate (shared == -1) when no
    # generation is already on disk for that prompt.  A0 parks prompt+answer of
    # depth T with its own serial; R2, C1 and R2b are bound to that captured
    # depth and serial, so a foreign generation winning changes the serial and
    # fails the leg instead of passing silently.  R2 replays A0's exact prompt
    # (n < T, shared == n -> regenerate).  C1 appends a user turn after A0's
    # reply (shared == T < n -> continuation).  R2b changes the earlier user
    # message, which shares nothing with A0, so shared == -1; the refusal is
    # proven by the winner/mounted predicate, not by the shared count, and the
    # leg is not counted.
    Q_W2 = "\n\nName one file type from the text above."
    Q_W2_FOLLOW = "\n\nName one more file type from the text above."
    state["w2_a0"] = ""

    def w2_a0() -> str:
        return state["w2_a0"] or ph

    def w2_a0_prompt():
        return [{"role": "user", "content": docs["doc_s"] + Q_W2}]

    def w2_after(answer: str) -> None:
        state["w2_a0"] = answer

    add("A0", "W2", "fresh", w2_a0_prompt,
        max_tokens, "W2 park: first message in a fresh conversation (shared == -1)",
        after=w2_after, designed="no_candidate")

    for i in range(1, repeat + 1):
        add("R2-%d" % i, "W2", "regenerate", w2_a0_prompt,
            max_tokens, "W2 regenerate %d: replay A0's exact prompt (shared == n < T)" % i,
            designed="regenerate")

    add("C1", "W2", "continuation",
        lambda: [{"role": "user", "content": docs["doc_s"] + Q_W2},
                 {"role": "assistant", "content": w2_a0()},
                 {"role": "user", "content": Q_W2_FOLLOW}],
        max_tokens, "W2 continuation: A0 prompt + A0 reply + new user turn",
        designed="continuation")

    add("R2b", "W2", "edited",
        lambda: [{"role": "user", "content": docs["doc_a_edit"] + Q_W2}],
        max_tokens, "W2 edited prefix: earlier user message changed; must refuse",
        designed="refusal")

    return legs


# ---------------------------------------------------------------- ledger
def classify_record(rec: dict, had_previous_park: bool) -> tuple[str, str]:
    if rec.get("skipped"):
        return "skipped", rec.get("skip_reason") or "leg skipped before the request"
    text = "\n".join(rec.get("engine_lines") or [])
    if rec.get("http_status") != 200:
        return "unknown", "leg did not complete with HTTP 200"
    cached = rec.get("cached_tokens")
    if cached and cached > 0:
        return "included", f"prompt line reports cached_tokens={cached}"
    prompt_tokens = rec.get("prompt_tokens") or 0
    for r in parse_restores(text):
        if r["tokens"] > prompt_tokens:
            return "peer", (f"restored {r['tokens']} tokens > prompt {prompt_tokens}: "
                            f"the mounted state cannot be a prefix (one-mount limit)")
    if RE_OVER_CEILING.search(text):
        return "capacity", "log reports a snapshot over the RAM ceiling in this leg"
    if RE_ROTATION_REASON.search(text) and had_previous_park:
        return "rotation", "log names supersession/rotation of a published generation"
    if RE_NO_LIVE_PREFIX.search(text):
        return "unknown", "selector skipped parking: checkpoint is not a live token prefix (not named rotation/capacity/peer)"
    if RE_TARGET_ONLY.search(text):
        return "unknown", "target-only checkpoint (no legal pair) logged; cause not named by the ledger text"
    return "unknown", "no ledger text names included, rotation, capacity or peer"


# Gate (k) is retired: `selected` is a length initialised to 0 and never
# negative, so "selected < deepest" can only mean "nothing selected".  Evidence is
# the per-line prefix relation in trace_evidence().


def rotation_evidence(records: list[dict]) -> dict:
    """R1: serial continuity across [disk-best] lines proves a rotation."""
    serials = []
    for rec in records:
        if not rec["leg"].startswith("R1"):
            continue
        for opp in rec.get("trace_opportunities") or []:
            parsed = opp.get("parsed") or {}
            s = parsed.get("serial")
            if s is not None:
                serials.append(str(s))
    numeric, gaps = [], []
    for s in serials:
        try:
            numeric.append(int(s))
        except ValueError:
            pass
    for a, b in zip(numeric, numeric[1:]):
        if b - a > 1:
            gaps.append({"from": a, "to": b})
    return {"serials": serials, "numeric": numeric, "gaps": gaps,
            "rotation_proven": bool(gaps),
            "reason": ("serial gap proves a generation rotated out" if gaps
                       else "no serial gap observed (rotation not proven)")}


def ledger_report(records: list[dict]) -> tuple[list[str], dict]:
    cont = [r for r in records if r["kind"] == "continuation"]
    drop = [r for r in records if r["kind"] == "drop"]
    shipped_plan = [r for r in cont if r["leg"] in SHIPPED_PLAN_CONTINUATION]
    extras = [r for r in cont if r["leg"] in EXTRA_CONTINUATION]
    lines = ["LEDGER (classified before aggregation, engine log text only)"]
    lines.append(f"{'leg':8} {'class':8} {'reused':>7} {'prompt':>8}  reason")
    for r in cont + drop:
        lines.append(f"{r['leg']:8} {r['classification']:8} "
                     f"{r.get('cached_tokens') or 0:>7,} {r.get('prompt_tokens') or 0:>8,}  "
                     f"{r['classification_reason']}")
    inc_plan = sum(1 for r in shipped_plan if r["classification"] == "included")
    inc_extra = sum(1 for r in extras if r["classification"] == "included")
    inc_drop = sum(1 for r in drop if r["classification"] == "included")
    lines.append("")
    lines.append(f"shipped legs: {', '.join(r['leg'] for r in records)}")
    lines.append(f"shipped continuation legs in the plan's 12: {len(shipped_plan)} "
                 f"({', '.join(r['leg'] for r in shipped_plan)})")
    lines.append(f"unshipped plan continuation legs (never counted): "
                 f"{', '.join(UNSHIPPED_PLAN_CONTINUATION)} "
                 f"({len(UNSHIPPED_PLAN_CONTINUATION)} of {PLAN_CONTINUATION_TOTAL})")
    lines.append(f"extra shipped continuation legs (not in the plan's 12): "
                 f"{', '.join(r['leg'] for r in extras) or 'none'}")
    lines.append(f"plan continuation INCLUDED: {inc_plan} of {len(shipped_plan)} shipped "
                 f"plan legs; plan minimum {PLAN_CONTINUATION_MIN} of "
                 f"{PLAN_CONTINUATION_TOTAL} is unreachable because "
                 f"{len(UNSHIPPED_PLAN_CONTINUATION)} named legs are not shipped")
    lines.append(f"extra continuation INCLUDED: {inc_extra} of {len(extras)} (reported "
                 f"separately, not part of the plan denominator)")
    lines.append(f"drop legs INCLUDED: {inc_drop} of {len(drop)} measured; "
                 f"plan minimum {PLAN_DROP_MIN} of {PLAN_DROP_TOTAL}")
    summary = {"continuation_plan": {"included": inc_plan, "shipped": len(shipped_plan),
                                     "unshipped": list(UNSHIPPED_PLAN_CONTINUATION),
                                     "plan_min": PLAN_CONTINUATION_MIN,
                                     "plan_total": PLAN_CONTINUATION_TOTAL},
               "continuation_extra": {"included": inc_extra, "shipped": len(extras)},
               "drop": {"included": inc_drop, "measured": len(drop),
                        "plan_min": PLAN_DROP_MIN, "plan_total": PLAN_DROP_TOTAL},
               "drop_gate_pass": inc_drop >= PLAN_DROP_MIN and len(drop) >= PLAN_DROP_MIN}
    return lines, summary


def forced_condition_report() -> list[str]:
    lines = ["FORCED-CONDITION MAPPING (plan 0e / gate (k))"]
    for leg in ("A3-edit", "A4a", "A4b", "A4c", "B2", "B3", "S"):
        if leg in FORCED_CONDITION_MAP:
            lines.append(f"  {leg:8} {FORCED_CONDITION_MAP[leg]}")
    lines.append("  coverage notes (not forced conditions):")
    for k, v in NOT_EXERCISED.items():
        lines.append(f"    {k}: {v}")
    return lines


def leg_table_dry(rows: list[dict]) -> list[str]:
    head = ("leg", "conv", "kind", "msgs", "chars", "est_tok", "max_tok", "note")
    lines = [f"{head[0]:8} {head[1]:4} {head[2]:12} {head[3]:4} {head[4]:>10} "
             f"{head[5]:>9} {head[6]:>7}  {head[7]}"]
    for r in rows:
        lines.append(f"{r['leg']:8} {r['conversation']:4} {r['kind']:12} {r['msgs']:4} "
                     f"{r['chars']:>10,} {r['est_tokens']:>9,} {r['max_tokens']:>7}  {r['note']}")
    return lines


def leg_table_live(rows: list[dict]) -> list[str]:
    head = ("leg", "conv", "kind", "prompt", "reused", "fresh", "secs", "http",
            "sha8", "log_before", "log_after", "vs_park")
    lines = [f"{head[0]:8} {head[1]:4} {head[2]:13} {head[3]:>8} {head[4]:>8} "
             f"{head[5]:>8} {head[6]:>7} {head[7]:>4} {head[8]:8} {head[9]:>11} "
             f"{head[10]:>11} {head[11]:>9}"]
    for r in rows:
        gap = r.get("shorter_than_parked_by")
        lines.append(
            f"{r['leg']:8} {r['conversation']:4} {r['kind']:13} "
            f"{r.get('prompt_tokens') or 0:>8,} {r.get('cached_tokens') or 0:>8,} "
            f"{r.get('fresh_tokens') or 0:>8,} {r.get('seconds') or 0:>7.1f} "
            f"{r.get('http_status') or 0:>4} {(r.get('answer_sha256') or '-')[:8]:8} "
            f"{r.get('log_offset_before') or 0:>11} {r.get('log_offset_after') or 0:>11} "
            f"{gap if gap is not None else '-':>9}")
    return lines


def regex_table() -> list[str]:
    return [f"{name} = {rx.pattern}" for name, rx in LEDGER_REGEXES.items()]


# ---------------------------------------------------------------- dry run
def dry_run(args) -> int:
    problems: list[str] = []
    docs = build_documents(args.seed, args.doc_tokens, args.small_doc_tokens)
    docs2 = build_documents(args.seed, args.doc_tokens, args.small_doc_tokens)
    if docs["sha_a"] != docs2["sha_a"] or docs["sha_b"] != docs2["sha_b"] \
            or docs["sha_s"] != docs2["sha_s"]:
        problems.append("document text is not deterministic for the same seed")

    legs = build_leg_specs(docs, args.repeat, dry=True, max_tokens=args.max_tokens)
    names = [l["name"] for l in legs]
    required = ["A1", "B1", "A2", "B2", "A3-edit", "B3", "S"]
    required += ["R1" + c for c in "abcdef"] + ["AB1" + c for c in "abcd"]
    required += ["A4" + (chr(ord("a") + i) if i < 26 else str(i + 1)) for i in range(args.repeat)]
    required += ["A0", "C1", "R2b"] + ["R2-%d" % i for i in range(1, args.repeat + 1)]
    for name in required:
        if name not in names:
            problems.append(f"leg {name} missing from the plan")
    drop = [n for n in names if n.startswith("A4")]
    shipped_plan = [n for n in names if n in SHIPPED_PLAN_CONTINUATION]
    extras = [n for n in names if n in EXTRA_CONTINUATION]
    cont = shipped_plan + extras
    if len(drop) != args.repeat:
        problems.append(f"expected {args.repeat} drop legs, plan has {len(drop)}")
    if args.repeat < PLAN_DROP_MIN and not getattr(args, "isolated_bracket_a1", False):
        # One timed A1 leg of a stage bracket has no drop legs, so the plan drop
        # minimum does not apply to it (the same waiver as the live drop gate).
        problems.append(f"--repeat {args.repeat} < plan drop minimum {PLAN_DROP_MIN}")

    rows = []
    for leg in legs:
        msgs = leg["build"]()
        chars = sum(len(m["content"]) for m in msgs)
        expected = leg["max_tokens"] if any(m["content"] == "[dry-run assistant placeholder]"
                                            for m in msgs) else 0
        rows.append({"leg": leg["name"], "conversation": leg["conversation"],
                     "kind": leg["kind"], "msgs": len(msgs), "chars": chars,
                     "est_tokens": int(chars / CHARS_PER_TOKEN) + expected,
                     "max_tokens": leg["max_tokens"], "note": leg["note"]})

    sample_path = Path(__file__).with_name("samples") / "engine_lines.txt"
    sample_lines = []
    if not sample_path.is_file():
        problems.append(f"sample file missing: {sample_path}")
    else:
        sample_lines = [l for l in sample_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(sample_lines) < 3:
            problems.append(f"need 3-5 sample engine lines, found {len(sample_lines)}")
    sample_rows = []
    counts = {name: 0 for name in LEDGER_REGEXES}
    reused_zero = reused_positive = 0
    for line in sample_lines:
        matched = []
        for name, rx in LEDGER_REGEXES.items():
            m = rx.search(line)
            if m:
                counts[name] += 1
                matched.append(name)
        p = RE_PROMPT.search(line)
        if p:
            if int(p.group(2)) == 0 and int(p.group(1)) >= 100_000:
                reused_zero += 1
            if int(p.group(2)) > 0:
                reused_positive += 1
        sample_rows.append({"line": line[:160], "matches": matched})
    for name in ("RE_PROMPT", "RE_DISK_PARK", "RE_RESTORE", "RE_PARK_EVICTED",
                 "RE_OVER_CEILING"):
        if counts[name] == 0:
            problems.append(f"sample validation: {name} matched no sample line")
    if reused_zero == 0:
        problems.append("sample validation: no full-read prompt line (reused=0, prompt>=100K)")
    if reused_positive == 0:
        problems.append("sample validation: no reused prompt line (reused>0)")

    print("PHASE 0 WINDOW DRY RUN - no HTTP request is sent")
    print(f"harness           {Path(__file__).resolve()}")
    print(f"seed              {args.seed} (deterministic)")
    print(f"doc windows       A base={docs['base']} sha={docs['sha_a'][:16]} "
          f"B base={docs['base']} +5000003 sha={docs['sha_b'][:16]}")
    print(f"                  S base={docs['base_s']} sha={docs['sha_s'][:16]} "
          f"A-edit sha={docs['sha_a_edit'][:16]}")
    print(f"doc tokens        A/B {args.doc_tokens:,}  S/A-edit {args.small_doc_tokens:,} "
          f"(CHARS_PER_TOKEN={CHARS_PER_TOKEN})")
    print(f"base-url          {args.base_url}  model {args.model}  temperature {args.temperature}")
    print(f"log               {args.log or '(none: dry run)'}")
    print(f"cache-dir         {args.cache_dir or '(derive from --config, required for live)'}")
    print(f"legs              {len(legs)} shipped: {' '.join(names)}")
    print(f"rotation leg      R1a..R1f (>=5 parks, serial continuity)")
    print(f"interleave leg    AB1a..AB1d (A,B,A,B)")
    print(f"capture           byte copy at park (never a hard link); sha256 source=dest; "
          f"keep newest {args.max_captures}, stop below {args.min_free_gib:.0f} GiB free, "
          f"{args.max_copy_gib:.1f} GiB copied")
    print(f"trace             STRATA_DISK_BEST_TRACE=1 required after "
          f"{args.trace_gate_after} continuation legs (exit 7 if absent)")
    print()
    print("LEG PLAN")
    print("\n".join(leg_table_dry(rows)))
    print()
    print("DRY-RUN ASSERTIONS")
    print(f"  required legs present          {'PASS' if not problems else 'see problems'}")
    print(f"  drop legs (--repeat {args.repeat})          {len(drop)}; plan minimum "
          f"{PLAN_DROP_TOTAL}")
    print(f"  shipped continuation (plan)    {len(shipped_plan)}: {' '.join(shipped_plan)}")
    print(f"  unshipped plan legs            {len(UNSHIPPED_PLAN_CONTINUATION)}: "
          f"{' '.join(UNSHIPPED_PLAN_CONTINUATION)} (never counted)")
    print(f"  extra shipped continuation    {len(extras)}: {' '.join(extras)}")
    print(f"  samples                        {len(sample_lines)} real engine lines from "
          f"{sample_path.parent.name}/engine_lines.txt")
    print(f"  sample regex matches           {', '.join(f'{k}={v}' for k, v in counts.items() if v)}")
    print(f"  full-read sample (reused=0)    {reused_zero}; reused>0 sample {reused_positive}")
    print(f"  documents deterministic        {'PASS' if docs['sha_a'] == docs2['sha_a'] else 'FAIL'}")
    print()
    print("SAMPLE LINES AND LEDGER REGEXES THAT MATCH THEM")
    for row in sample_rows:
        print(f"  {row['line']}")
        print(f"    matches: {', '.join(row['matches']) or '(none)'}")
    print()
    print("LEDGER REGEXES (exact patterns)")
    for line in regex_table():
        print(f"  {line}")
    print()
    print("\n".join(forced_condition_report()))
    print()
    print("LEDGER PLAN")
    print(f"  shipped continuation legs in plan: {len(shipped_plan)} of "
          f"{PLAN_CONTINUATION_TOTAL} ({' '.join(shipped_plan)})")
    print(f"  unshipped plan continuation legs: "
          f"{', '.join(UNSHIPPED_PLAN_CONTINUATION)} (never counted)")
    print(f"  plan minimum {PLAN_CONTINUATION_MIN} of {PLAN_CONTINUATION_TOTAL} is "
          f"unreachable with the shipped set")
    print(f"  extra continuation legs reported separately: {' '.join(extras)}")
    print(f"  drop: {len(drop)} measured of {PLAN_DROP_TOTAL}; plan minimum "
          f"{PLAN_DROP_MIN} of {PLAN_DROP_TOTAL}")
    print()
    print("TRACE EVIDENCE - prefix relation (gate (k) retired)")
    print("  prefix_valid iff shared == min(T, n); shared != min(T, n) is invalid by construction")
    print("  shape: regenerate iff shared == n < T; continuation iff shared == T < n; else none")
    print("  reproduction iff prefix_valid, selected > 0, no restore/mount line, reused == 0")
    print("  silent trace before a generation exists is expected, not a failure")
    print(f"  request binding: {TRACE_BINDING_METHOD}")
    print("  displaced: :8009 also serves operator sessions; a leg whose own prompt cannot")
    print("  be matched to its own n is invalid: displaced by external traffic, never counted")
    print()
    if problems:
        print("DRY-RUN RESULT: FAIL")
        for p in problems:
            print(f"  - {p}")
        return 6
    print("DRY-RUN RESULT: PASS (payloads built, ledger regexes validated on real samples, "
          "no HTTP sent)")
    return 0


# ---------------------------------------------------------------- live run
def boot_snapshot(log_path: Path, out_dir: Path, max_gib: float) -> dict:
    boot_dir = out_dir / "boot"
    boot_dir.mkdir(parents=True, exist_ok=True)
    size = log_path.stat().st_size
    text = read_range(log_path, 0, size)
    starts = [m.start() for m in re.finditer(rb"engine started:", text)]
    info = {"log_size_at_start": size, "engine_start_offsets": starts[-4:]}
    if not starts:
        info["note"] = "no 'engine started:' line found; boot range not copied"
        return info
    boot = starts[-1]
    if size - boot > max_gib * (1 << 30):
        info["note"] = f"boot range {size - boot} bytes over {max_gib:.1f} GiB; skipped"
        return info
    (boot_dir / "current-boot.log").write_bytes(text[boot:size])
    info["current_boot"] = {"offset": boot, "bytes": size - boot,
                            "sha256": sha256_file(boot_dir / "current-boot.log")}
    if len(starts) >= 2:
        prev = starts[-2]
        tail_start = max(prev, starts[-1] - (2 << 20))
        (boot_dir / "previous-boot-tail.log").write_bytes(
            read_range(log_path, tail_start, starts[-1]))
        info["previous_boot_tail"] = {"offset": tail_start, "bytes": starts[-1] - tail_start}
    return info


def wait_for_parks(log_path: Path, since: int, deadline_s: float) -> tuple[list[dict], int]:
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        end = log_path.stat().st_size
        text = read_range(log_path, since, end).decode("utf-8", "replace")
        parks = parse_parks(text)
        if parks:
            return parks, end
        time.sleep(0.5)
    return [], log_path.stat().st_size


class Capture:
    """Park-time .sess capture: an independent byte copy, never a hard link.

    The engine refuses and deletes any cache file with st_nlink != 1, so a hard
    link of a parked generation both corrupts the tier at the next scan and
    destroys the generation.  Every capture is a full copy (shutil.copyfile
    leaves nlink=1 on both sides) and source and destination sha256 are compared.
    """

    def __init__(self, args, out_dir: Path):
        self.args = args
        self.dir = out_dir / "evidence"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.captures = 0
        self.copies = 0
        self.copied_bytes = 0
        self.retained_bytes = 0
        self.stopped: str | None = None
        self._links: list[tuple[Path, int]] = []
        self._inodes: dict[str, list[int]] = {}

    def free_bytes(self) -> int:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            return shutil.disk_usage(str(self.dir)).free
        except OSError:
            return 0

    def _prune(self) -> None:
        while len(self._links) > self.args.max_captures:
            old, extra = self._links.pop(0)
            try:
                old.unlink()
            except OSError:
                pass
            self.retained_bytes = max(0, self.retained_bytes - extra)
            self.captures = max(0, self.captures - 1)

    def _copy(self, src: Path, dest: Path) -> bool:
        size = src.stat().st_size
        if self.copied_bytes + size > self.args.max_copy_gib * (1 << 30):
            self.stopped = (f"copy budget {self.args.max_copy_gib:.1f} GiB reached "
                            f"({self.copied_bytes} bytes already copied)")
            print(f"[capture] STOP: {self.stopped}", flush=True)
            return False
        if self.free_bytes() < max(size, self.args.min_free_gib * (1 << 30) // 16):
            self.stopped = (f"free space {self.free_bytes() / (1 << 30):.1f} GiB below "
                            f"the copy reserve for a {size} byte file")
            print(f"[capture] STOP: {self.stopped}", flush=True)
            return False
        r = subprocess.run(["cp", "--reflink=auto", str(src), str(dest)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            self.stopped = (f"cp --reflink=auto failed for {src}: "
                            f"{r.stderr.strip()[:200]}")
            print(f"[capture] STOP: {self.stopped}", flush=True)
            return False
        self.copies += 1
        self.copied_bytes += size
        return True

    def capture_park(self, leg: str, park: dict, offset: int, raw: str) -> dict | None:
        if self.stopped:
            return None
        src = Path(park["path"])
        if not src.is_file():
            print(f"[capture] {leg}: park file gone {src}", flush=True)
            return None
        conv = src.stem
        log_depths = sorted({d for d in (park.get("anchor"), park.get("pair")) if d})
        for r in parse_restores(raw):
            log_depths = sorted(set(log_depths) | {r["tokens"]})
        checks, err = read_sess_checkpoints(src)
        manifest = checks[:64] if checks else []
        prefixes = {c["prefix"] for c in manifest}
        if err:
            provenance, provenance_note = "unreadable", err
        elif not log_depths:
            provenance, provenance_note = "unproven", "no log depth in the leg range"
        elif prefixes & set(log_depths):
            provenance = "match"
            provenance_note = f"CPST prefixes intersect log depths {log_depths}"
        else:
            provenance = "mismatch"
            provenance_note = (f"CPST prefixes {sorted(prefixes)[:8]} do not intersect "
                               f"log depths {log_depths}")
        inode = src.stat().st_ino
        seen = self._inodes.setdefault(conv, [])
        seen.append(inode)
        dest = self.dir / f"{leg}-{conv}-{park['tokens']}t-{offset}.sess"
        if dest.exists():
            dest.unlink()
        if not self._copy(src, dest):
            return None
        mode = "copy"
        extra = dest.stat().st_size
        src_sha = sha256_file(src)
        dest_sha = sha256_file(dest)
        if src_sha != dest_sha:
            print(f"[capture] {leg}: COPY SHA MISMATCH source {src_sha[:16]} "
                  f"dest {dest_sha[:16]}: the source changed while copying", flush=True)
            return None
        src_nlink = src.stat().st_nlink
        dest_nlink = dest.stat().st_nlink
        if src_nlink != 1 or dest_nlink != 1:
            print(f"[capture] {leg}: REFUSED: nlink source={src_nlink} dest={dest_nlink}; "
                  f"the engine refuses and deletes any cache file with nlink != 1",
                  flush=True)
            try:
                dest.unlink()
            except OSError:
                pass
            return None
        inode_proof = (f"copy of inode {inode} -> {dest.stat().st_ino}; "
                       f"nlink {src_nlink}/{dest_nlink}; sha256 match")
        rec = {
            "leg": leg, "conversation": conv, "park_log_offset": offset,
            "tokens": park["tokens"], "source": str(src), "capture": str(dest),
            "mode": mode, "inode": inode, "bytes": src.stat().st_size,
            "source_nlink": src_nlink, "dest_nlink": dest_nlink,
            "sha256": src_sha, "dest_sha256": dest_sha,
            "anchor": park.get("anchor"), "pair": park.get("pair"),
            "evicted": park.get("evicted"), "superseded": park.get("superseded"),
            "log_depths": log_depths,
            "manifest_prefixes": sorted(prefixes)[:64],
            "manifest_count": len(checks) if checks else 0,
            "provenance": provenance, "provenance_note": provenance_note,
            "inode_proof": inode_proof,
        }
        self.captures += 1
        self.retained_bytes += extra
        self._links.append((dest, extra))
        self._prune()
        print(f"[capture] {leg} {conv} {park['tokens']}t -> {dest.name} "
              f"mode={mode} provenance={provenance} inode={inode_proof}", flush=True)
        return rec


def wait_for_published(args, last_park_tokens: dict, upcoming_prompt: int | None,
                       conv: str, require_deeper: bool,
                       seconds: float) -> tuple[bool, str]:
    """Before a counted leg: the cache must hold at least one conv-*.sess.

    An R2 (drop) leg additionally needs its conversation's published generation
    deeper than the prompt it is about to replay.  Wait up to `seconds`, then
    report; the caller marks the leg invalid: no published park and skips it.
    """
    deadline = time.time() + seconds
    while True:
        sess = sorted(Path(args.cache_dir).glob("conv-*.sess"))
        parked = last_park_tokens.get(conv)
        deeper = (not require_deeper) or bool(
            parked and upcoming_prompt and parked > upcoming_prompt)
        if sess and deeper:
            return True, (f"published: {len(sess)} conv-*.sess in the cache; "
                          f"parked depth {parked}, upcoming prompt {upcoming_prompt}")
        if time.time() >= deadline:
            return False, (f"NOT published after {seconds:.0f}s: {len(sess)} conv-*.sess; "
                           f"parked depth {parked}, upcoming prompt {upcoming_prompt}")
        time.sleep(2)


# ---------------------------------------------------------------- W2 gate
def w2_expected_roles(repeat: int) -> list[str]:
    return ["A0"] + ["R2-%d" % i for i in range(1, repeat + 1)] + ["C1", "R2b"]


def w2_gate(records: list[dict], w2_legs: list[dict], repeat: int,
            not_attempted: list[str] | tuple[str, ...] = (),
            capacity_stop: bool = False) -> dict:
    """Judge the W2 legs this run selected; pure, so it is testable offline.

    A strict subset that passes what it selected is 'partial', not 'pass'.  'pass'
    requires every expected role (A0, R2-1..repeat, C1, R2b) to have run and passed.
    A W2 selection without A0 is 'unbound' and fails closed.  A selection in which
    every role is not attempted is 'stopped' when the run stopped on capacity and
    'aborted' otherwise, never 'pass': nothing ran.
    """
    not_attempted = set(not_attempted)
    if not w2_legs:
        return {"status": "absent", "failed": False, "lines": [],
                "selected": [], "not_selected": []}
    names = [leg["name"] for leg in w2_legs]
    expected = w2_expected_roles(repeat)
    selected = [n for n in expected if n in names]
    not_selected = [n for n in expected if n not in names]
    if "A0" not in names:
        return {"status": "unbound", "failed": True,
                "lines": ["  UNBOUND A0 not selected: no park to bind R2/C1/R2b to"],
                "selected": selected, "not_selected": not_selected}
    by_name = {r["leg"]: r for r in records}
    lines = []
    failed = False
    for name in selected:
        r = by_name.get(name)
        reuse = (r or {}).get("reuse") or {}
        if name in not_attempted:
            ok, detail = False, ("not attempted (capacity stop)" if capacity_stop
                                 else "not attempted (run aborted)")
        elif r is None or r.get("skipped"):
            ok, detail = False, "missing or skipped"
        elif name == "A0":
            if reuse.get("disposition") == "not_measured":
                ok, detail = False, "disposition=not_measured"
            else:
                ok = reuse.get("shape") == "no_candidate" and not (r or {}).get("invalid")
                detail = "shape=%s" % reuse.get("shape")
        elif name == "R2b":
            ok = (reuse.get("refusal") is True and not reuse.get("wrong_mount")
                  and not (r or {}).get("invalid"))
            detail = ("refusal=%s wrong_mount=%s"
                      % (reuse.get("refusal"), reuse.get("wrong_mount")))
        else:
            ok = reuse.get("disposition") == "counted" and not (r or {}).get("invalid")
            detail = "disposition=%s" % reuse.get("disposition")
        if not ok and name not in not_attempted:
            failed = True
        tag = "N/A" if name in not_attempted else ("PASS" if ok else "FAIL")
        reason = reuse.get("invalid")
        lines.append("  %s %-9s %s%s"
                     % (tag, name, detail,
                        (" invalid=%s" % reason) if reason else ""))
    if failed:
        status = "failed"
    elif not_attempted:
        status = "stopped" if capacity_stop else "aborted"
    elif not_selected:
        status = "partial"
    else:
        status = "pass"
    return {"status": status, "failed": failed, "lines": lines,
            "selected": selected, "not_selected": not_selected}


def w2_gate_message(gate: dict) -> str:
    status = gate["status"]
    if status == "unbound":
        return "!! W2 GATE UNBOUND: W2 legs selected without A0; refusing to pass"
    if status == "failed":
        fails = [ln.strip() for ln in gate["lines"] if ln.strip().startswith("FAIL")]
        return "!! W2 GATE FAILED: " + "; ".join(fails)
    if status == "partial":
        return ("W2 GATE PARTIAL (selected: %s; not selected: %s)"
                % (",".join(gate["selected"]), ",".join(gate["not_selected"])))
    if status == "pass":
        return "W2 GATE PASS: A0 no_candidate, R2-*/C1 counted, R2b refusal"
    return ""


# ---------------------------------------------------------------- hardware health
# The health precondition is recorded before any token comparison.  A plain
# kernel log read (journalctl -k, else dmesg) is legal during any leg;
# rocm-smi/amd-smi and GPU sysfs reads are legal only on determinism/gate
# legs, which is exactly when
# --health-precondition is on.  The flag defaults off, so a timed speed leg
# never reads a device.
HEALTH_DMESG_WINDOW_S = 1800
HEALTH_SAMPLE_S = 30
HEALTH_TEMP_MAX_C = 95.0
HEALTH_CLOCK_STABILITY = 0.05
# Exit rungs for a health verdict that is not PASS.  0-9 are taken (2 pin
# refusal, 3 boot or drop gate, 4 abort/HTTP, 5 parity, 6 dry run, 7 trace,
# 8 rocBLAS boot gate or W2, 9 capacity), so the precondition takes 11 and 12.
EXIT_HEALTH_FAIL = 11
EXIT_HEALTH_SUSPECT = 12
# Explicit GPU faults, each with a name the evidence quotes.  A bare
# "Failed to send" is not a fault: reading the power sysfs on a healthy card
# makes the SMU answer message 0x11, so only a reset or fatal context counts.
HEALTH_DMESG_FAULTS = (
    ("ring_timeout", re.compile(r"ring.*timeout|amdgpu_job_timedout", re.I)),
    ("gpu_reset", re.compile(r"GPU reset", re.I)),
    ("vm_l2_protection_fault", re.compile(r"VM_L2_PROTECTION_FAULT", re.I)),
    ("vram_lost", re.compile(r"VRAM is lost", re.I)),
    ("dpm_not_enabled", re.compile(r"dpm not enabled", re.I)),
    ("smu_reset_or_fatal",
     re.compile(r"Failed to send.*reset|SMU.*reset.*fail|smu.*fatal", re.I)),
    ("baco", re.compile(r"BACO", re.I)),
)
# Routine powerplay noise a sysfs power read provokes on a healthy card.  It is
# recorded for the record only; it never trips a fault or a suspicion.
HEALTH_DMESG_INFORMATIONAL = (
    ("powerplay_message_0x11", re.compile(r"Failed to send message 0x11", re.I)),
    ("powerplay_activity_monitor", re.compile(r"GetActivityMonitor", re.I)),
    ("powerplay_power_profile", re.compile(r"GetPowerProfile", re.I)),
    ("powerplay_dram_addr", re.compile(r"Set Dram Addr", re.I)),
)
RE_PCI_BDF = re.compile(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]")
RE_DPM_MHZ = re.compile(r"(\d+(?:\.\d+)?)\s*Mhz", re.I)
RE_DRM_CARD = re.compile(r"card(\d+)")
# Gate cards are the Radeon VII dGPUs (AMD 1002:66AF); the CPU node and the
# Cezanne iGPU share the KFD topology but are not gate cards.
HEALTH_GATE_VENDOR_ID = 4098
HEALTH_GATE_DEVICE_ID = 26287


def _read_small(path: Path, limit: int = 1 << 20) -> str | None:
    try:
        with open(path, "rb") as f:
            return f.read(limit).decode("utf-8", "replace")
    except OSError:
        return None


def _pci_bdf(path: Path) -> str | None:
    try:
        resolved = Path(os.path.realpath(path))
    except OSError:
        return None
    if RE_PCI_BDF.fullmatch(resolved.name):
        return resolved.name
    return next((p.name for p in resolved.parents
                 if RE_PCI_BDF.fullmatch(p.name)), None)


def health_devices() -> list[dict]:
    """Gate card KFD nodes: rocm index -> PCI BDF -> DRM card, by node number.

    /sys/class/drm also holds connector dirs (card2-DP-2) and non-PCI cards
    (evdi, no PCI_SLOT_NAME); only exact cardN names with a slot are kept."""
    by_bdf = {}
    cards = [card for card in Path("/sys/class/drm").glob("card[0-9]*")
             if RE_DRM_CARD.fullmatch(card.name)]
    for card in sorted(cards, key=lambda card: int(card.name[4:])):
        uevent = _read_small(card / "device" / "uevent", 64 << 10)
        slot = next((line.partition("=")[2].strip()
                     for line in (uevent or "").splitlines()
                     if line.startswith("PCI_SLOT_NAME=")), None)
        if slot:
            by_bdf.setdefault(slot, card.name)
    devices = []
    for node in sorted(Path("/sys/class/kfd/kfd/topology/nodes").glob("[0-9]*"),
                       key=lambda p: int(p.name)):
        text = _read_small(node / "properties")
        if not text:
            continue
        props = {}
        for line in text.splitlines():
            key, _, value = line.partition(" ")
            props[key] = value.strip()
        if not (int(props.get("simd_count", "0")) > 0
                and props.get("vendor_id") == str(HEALTH_GATE_VENDOR_ID)
                and props.get("device_id") == str(HEALTH_GATE_DEVICE_ID)):
            continue
        minor = props.get("drm_render_minor")
        bdf = _pci_bdf(Path(f"/sys/class/drm/renderD{minor}")) if minor not in (None, "0") else None
        # location_id packs bus 15:8, device 7:3, function 2:0 (domain 0 here).
        location = int(props.get("location_id", "0"))
        gpu_id = _read_small(node / "gpu_id", 64)
        devices.append({"rocm_index": len(devices), "pci_bdf": bdf,
                        "drm_node": by_bdf.get(bdf),
                        "location_id": props.get("location_id"),
                        "location_id_matches_bdf": bdf == "0000:%02x:%02x.%x" % (
                            location >> 8, (location >> 3) & 31, location & 7),
                        "gpu_id": gpu_id.strip() if gpu_id is not None else None})
    return devices


def _dpm_summary(text: str | None) -> dict:
    """Active and maximum P-state clock from one pp_dpm_* file."""
    if text is None:
        return {"readable": False, "not_enabled": False,
                "active_mhz": None, "max_mhz": None}
    if re.search(r"dpm not enabled", text, re.I):
        return {"readable": True, "not_enabled": True,
                "active_mhz": None, "max_mhz": None}
    active = None
    values = []
    for line in text.splitlines():
        match = RE_DPM_MHZ.search(line)
        if not match:
            continue
        mhz = float(match.group(1))
        values.append(mhz)
        if line.strip().endswith("*"):
            active = mhz
    return {"readable": True, "not_enabled": False,
            "active_mhz": active, "max_mhz": max(values) if values else None}


def health_clock_state(devices: list[dict]) -> list[dict]:
    """Raw pp_dpm_sclk/mclk, temperature and power for each mapped card."""
    state = []
    for device in devices:
        entry = {"rocm_index": device.get("rocm_index"),
                 "pci_bdf": device.get("pci_bdf"),
                 "drm_node": device.get("drm_node"),
                 "pp_dpm_sclk": None, "pp_dpm_mclk": None,
                 "temp_c": None, "power_uw": None, "error": None}
        card = device.get("drm_node")
        if not card:
            entry["error"] = "no DRM node for this rocm index"
            state.append(entry)
            continue
        dev = Path("/sys/class/drm") / card / "device"
        entry["pp_dpm_sclk"] = _dpm_summary(
            _read_small(dev / "pp_dpm_sclk", 64 << 10))
        entry["pp_dpm_mclk"] = _dpm_summary(
            _read_small(dev / "pp_dpm_mclk", 64 << 10))
        hwmons = sorted((dev / "hwmon").glob("hwmon*"))
        if hwmons:
            raw_temp = _read_small(hwmons[0] / "temp1_input", 64)
            try:
                entry["temp_c"] = round(int(raw_temp.strip()) / 1000.0, 2)
            except (AttributeError, ValueError):
                entry["temp_c"] = None
            raw_power = _read_small(hwmons[0] / "power1_average", 64)
            if raw_power is None:
                raw_power = _read_small(hwmons[0] / "power1_input", 64)
            try:
                entry["power_uw"] = int(raw_power.strip())
            except (AttributeError, ValueError):
                entry["power_uw"] = None
        else:
            entry["error"] = "no hwmon"
        state.append(entry)
    return state


# Kernel log readers; the first one that answers is used.  journalctl -k is
# readable without privilege where dmesg is restricted, but its dump also
# carries boot lines that reached the journal from PID 1, so only its
# " kernel: " lines are kept.
HEALTH_KLOG_READERS = (
    (["journalctl", "-k", "-b", "--no-pager", "-o", "short-iso"], "journalctl -k", True),
    (["dmesg", "--time-format", "iso"], "dmesg --time-format iso", False),
    (["dmesg", "-T"], "dmesg -T", False),
)


def _read_kernel_log() -> tuple[list[str], str | None, dict | None]:
    """Kernel lines and their source, or the failure block when none answers.

    not_evaluated: every reader was refused for lack of privilege.  Any other
    failure is an error, which the verdict holds as a suspicion."""
    errors, privilege_only = [], True
    for argv, source, kernel_only in HEALTH_KLOG_READERS:
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        except subprocess.SubprocessError as e:
            errors.append(f"{source} could not be read: {e}")
            privilege_only = False
            continue
        except OSError as e:
            errors.append(f"{source} could not be read: {e}")
            continue
        if proc.returncode == 0:
            lines = [line for line in proc.stdout.splitlines() if " kernel: " in line] \
                if kernel_only else proc.stdout.splitlines()
            if lines or not kernel_only:
                return lines, source, None
            # rc 0 without a kernel line: this user cannot see the system
            # journal (journalctl prints a hint and exits 0), not an empty log.
            errors.append(f"{source} printed no kernel line")
            continue
        error = f"{source} exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[-200:]}"
        errors.append(error)
        privilege_only = privilege_only and bool(
            re.search(r"not permitted|permission denied", error, re.I))
    return [], None, {"ok": False,
                      "status": "not_evaluated" if privilege_only else "error",
                      "error": "; ".join(errors)[-600:]}


def health_dmesg(seconds: int = HEALTH_DMESG_WINDOW_S) -> dict:
    """Bounded kernel log scan.  Legal during any leg: it touches no device.

    ok False with status not_evaluated means no reader is permitted here; the
    verdict records that instead of holding PASS for a suspicion."""
    lines, source, failure = _read_kernel_log()
    if failure:
        return {**failure, "byte_range": [0, 0], "window_seconds": seconds,
                "matches": []}
    raw = "\n".join(lines)
    cutoff = time.time() - seconds
    considered = []
    for line in raw.splitlines():
        stamp = re.match(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})", line)
        if stamp:
            try:
                when = time.mktime(time.strptime(stamp.group(1),
                                                 "%Y-%m-%dT%H:%M:%S"))
            except ValueError:
                considered.append(line)
                continue
            if when < cutoff:
                continue
        considered.append(line)
    matches = [{"fault": name, "line": line}
               for line in considered
               for name, pattern in HEALTH_DMESG_FAULTS if pattern.search(line)]
    return {"ok": True, "status": "evaluated", "source": source,
            "byte_range": [0, len(raw)], "bytes_scanned": len(raw),
            "window_seconds": seconds, "lines_total": len(lines),
            "lines_considered": len(considered),
            "informational": [
                {"note": name, "line": line} for line in considered
                for name, pattern in HEALTH_DMESG_INFORMATIONAL if pattern.search(line)],
            "matches": matches}


class HealthSampler:
    """Sample dmesg every 30 s during a determinism/gate run (no device read)."""

    def __init__(self, interval: int = HEALTH_SAMPLE_S):
        self.interval = interval
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            snap = health_dmesg()
            self.samples.append({
                "sampled_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "ok": snap["ok"], "status": snap.get("status"),
                "source": snap.get("source"), "error": snap.get("error"),
                "matches": snap.get("matches") or [],
                "byte_range": snap.get("byte_range"),
            })

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


def health_helper(env: dict) -> dict:
    """NVIDIA Xid/ECC/VRAM/temp when the expert helper is enabled."""
    enabled = str((env or {}).get("STRATA_PREFILL_HELPER", "")) not in ("", "0")
    block = {"enabled": enabled, "nvidia_smi": None, "ecc": None, "xid_lines": [],
             "error": None,
             "note": "this adds the helper GPU's Xid/ECC/VRAM/temp; helper row/"
                     "timeout/fallback lines are scanned from the per-leg engine "
                     "logs in the finalize block"}
    if not enabled:
        return block
    query = ("index,pci.bus_id,memory.total,memory.used,temperature.gpu,"
             "ecc.errors.uncorrected.volatile.total")
    try:
        proc = subprocess.run(["nvidia-smi", f"--query-gpu={query}",
                               "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        block["error"] = f"nvidia-smi could not be read: {e}"
        return block
    if proc.returncode != 0:
        block["error"] = f"nvidia-smi exited {proc.returncode}: {proc.stderr[-200:]}"
        return block
    block["nvidia_smi"] = proc.stdout.strip()
    block["ecc"] = [row.split(",")[-1].strip()
                    for row in proc.stdout.splitlines() if row]
    try:
        proc = subprocess.run(["dmesg", "--time-format", "iso"],
                              capture_output=True, text=True, timeout=30)
        block["xid_lines"] = [line for line in (proc.stdout or "").splitlines()
                              if re.search(r"\bXid\b|NVRM.*(?:error|Error)", line)][-40:]
    except (OSError, subprocess.SubprocessError) as e:
        block["xid_error"] = str(e)
    return block


def health_verdict(devices, clock_pre, clock_post, dmesg_pre, dmesg_during,
                   helper, times=None) -> dict:
    """Three-valued verdict, written before any token comparison.

    PASS: every assertion holds.  SUSPECT: evidence is incomplete or a clock is
    not usable, without an explicit fault.  FAIL: explicit fault evidence.
    The assertion that catches the r2a case is dpm_enabled: the card with
    gfxclk/memclk DPM disabled reports "dpm not enabled" in pp_dpm_sclk /
    pp_dpm_mclk; clock_stable (5 percent max-P-state drift) is the second net.
    """
    times = times or {}
    pre_at, post_at = times.get("pre"), times.get("post")
    assertions = []

    def assert_(name, ok, evidence, sampled_at, severity="suspect"):
        assertions.append({"assertion": name, "ok": bool(ok), "severity": severity,
                           "evidence": evidence, "sampled_at": sampled_at})

    mapped = [d for d in devices if d.get("pci_bdf") and d.get("drm_node")]
    assert_("device_map_complete", bool(devices) and len(mapped) == len(devices),
            {"devices": len(devices), "mapped": len(mapped)}, pre_at)
    assert_("two_gate_cards_mapped", len(mapped) >= 2,
            {"mapped": len(mapped), "required": 2}, pre_at)

    post_by_key = {e.get("pci_bdf") or e.get("rocm_index"): e
                   for e in clock_post or []}
    for entry in clock_pre or []:
        key = entry.get("pci_bdf") or entry.get("rocm_index")
        for clock in ("pp_dpm_sclk", "pp_dpm_mclk"):
            summary = entry.get(clock) or {}
            assert_(f"dpm_enabled:{key}:{clock}",
                    not summary.get("not_enabled"),
                    {"not_enabled": bool(summary.get("not_enabled")),
                     "readable": bool(summary.get("readable"))},
                    pre_at, severity="fail")
            assert_(f"dpm_readable:{key}:{clock}",
                    bool(summary.get("readable")), {"readable": False}, pre_at)
        temp = entry.get("temp_c")
        assert_(f"temp_under_95:{key}",
                temp is not None and temp < HEALTH_TEMP_MAX_C,
                {"temp_c": temp, "max_c": HEALTH_TEMP_MAX_C},
                pre_at,
                severity="fail" if (temp is not None
                                    and temp >= HEALTH_TEMP_MAX_C) else "suspect")
        after = post_by_key.get(key) or {}
        for clock in ("pp_dpm_sclk", "pp_dpm_mclk"):
            before_v = (entry.get(clock) or {}).get("max_mhz")
            after_v = (after.get(clock) or {}).get("max_mhz")
            stable = (before_v is not None and after_v is not None
                      and before_v > 0
                      and abs(after_v - before_v) / before_v
                      <= HEALTH_CLOCK_STABILITY)
            assert_(f"clock_stable:{key}:{clock}", stable,
                    {"max_mhz_pre": before_v, "max_mhz_post": after_v,
                     "drift": (round(abs(after_v - before_v) / before_v, 4)
                               if before_v and after_v is not None else None),
                     "max_drift": HEALTH_CLOCK_STABILITY},
                    post_at)

    # Every dmesg source keeps the time it was read, so a fault names its sample.
    sources = [(pre_at, dmesg_pre or {})] + [(s.get("sampled_at"), s)
                                              for s in (dmesg_during or [])]
    faults = [(at, m) for at, snap in sources for m in (snap.get("matches") or [])]
    # A host that permits no reader is not_evaluated: recorded, not a suspicion.
    unreadable = [(at, snap.get("error")) for at, snap in sources
                  if not snap.get("ok") and snap.get("status") != "not_evaluated"]
    not_evaluated = [at for at, snap in sources
                     if snap.get("status") == "not_evaluated"]
    assert_("dmesg_readable", not unreadable,
            {"unreadable": [{"sampled_at": at, "error": err}
                             for at, err in unreadable[:8]],
             "not_evaluated": not_evaluated[:8]},
            unreadable[0][0] if unreadable else pre_at)
    assert_("no_amdgpu_fault", not faults,
            {"count": len(faults),
             "matches": [{"sampled_at": at, "line": str(m.get("line", ""))[:300]}
                         for at, m in faults[:20]]},
            faults[0][0] if faults else pre_at, severity="fail")

    if helper.get("enabled"):
        assert_("nvidia_smi_readable",
                bool(helper.get("nvidia_smi")) and not helper.get("error"),
                {"error": helper.get("error") or ""}, pre_at)
        assert_("nvidia_no_xid", not (helper.get("xid_lines") or []),
                {"xid_lines": [{"line": str(x)[:300]}
                                for x in (helper.get("xid_lines") or [])[-3:]]},
                pre_at, severity="fail")
        bad_ecc = [e for e in (helper.get("ecc") or [])
                   if e not in ("0", "N/A", "[N/A]", "Not Supported")]
        assert_("nvidia_no_ecc", not bad_ecc, {"ecc": bad_ecc}, pre_at,
                severity="fail")

    hard = [a for a in assertions if not a["ok"] and a["severity"] == "fail"]
    soft = [a for a in assertions if not a["ok"] and a["severity"] != "fail"]
    verdict = "FAIL" if hard else "SUSPECT" if soft else "PASS"
    tripped = hard + soft
    # tripped_assertions is computed from the samples on every run and is empty
    # on a PASS leg; each entry carries the values it was judged on.
    return {"verdict": verdict, "tripped": [a["assertion"] for a in tripped],
            "tripped_assertions": tripped, "assertions": assertions}


def leg_evidence(record: dict, hardware: dict) -> dict:
    """Whether one recorded leg may be counted as evidence, and why not.

    Usable only when the health precondition is PASS and the leg itself was
    neither skipped nor invalid.  A non-PASS verdict makes every leg of the run
    not evidence, whatever the leg recorded.
    """
    own = record.get("skip_reason") or record.get("invalid")
    if hardware["verdict"]["verdict"] == "PASS":
        return {"usable": True, "reason": None} if own is None else {
            "usable": False, "reason": own}
    return {"usable": False,
            "reason": (f"hardware health precondition {hardware['verdict']['verdict']}: "
                       "this leg is not evidence"
                       + (f"; leg: {own}" if own else ""))}


def same_build_parity(records: list[dict]) -> dict:
    """The same-build control (R2-1 vs R2-2), judged on the streams alone.

    result is 'identical', 'diverged' (first_differing_index, in `unit`) or
    'not_comparable' with the reason.  Token ids are compared when both legs
    recorded them, else the answer text; `unit` names which.  The hardware
    health verdict never enters, so a divergence stays visible on a sick card.
    """
    block = {"legs": ["R2-1", "R2-2"], "result": "not_comparable", "unit": None,
             "first_differing_index": None, "reason": None, "streams": {}}
    by_leg = {r["leg"]: r for r in records}
    first, second = by_leg.get("R2-1"), by_leg.get("R2-2")
    if first is None and second is None:
        block["streams"] = {"R2-1": None, "R2-2": None}
        block["reason"] = ("no same-build control: neither R2-1 nor R2-2 was "
                           "selected or attempted")
        return block
    absent = []
    for name, rec in (("R2-1", first), ("R2-2", second)):
        if rec is None:
            block["streams"][name] = None
            absent.append(f"{name} not selected or not attempted")
        elif rec.get("skipped"):
            block["streams"][name] = None
            absent.append(f"{name} skipped: {rec.get('skip_reason')}")
        elif not rec.get("answer_text"):
            block["streams"][name] = None
            absent.append(f"{name} has no answer stream (HTTP {rec.get('http_status')})")
        else:
            block["streams"][name] = {"answer_sha256": rec.get("answer_sha256"),
                                       "token_ids_sha256": rec.get("token_ids_sha256"),
                                       "token_ids_count": rec.get("token_ids_count")}
    if absent:
        block["reason"] = (("only one stream: " if len(absent) == 1 else "no stream: ")
                           + "; ".join(absent))
        return block
    a_text, b_text = first["answer_text"], second["answer_text"]
    a_ids, b_ids = first.get("token_ids") or [], second.get("token_ids") or []
    if a_ids and b_ids and a_ids != b_ids:
        unit, a, b = "token_ids", a_ids, b_ids
    elif a_text == b_text:
        return block | {"result": "identical",
                        "unit": "token_ids" if a_ids and b_ids else "chars"}
    else:
        unit, a, b = "chars", a_text, b_text
    index = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return block | {"result": "diverged", "unit": unit,
                    "first_differing_index": index, "lengths": [len(a), len(b)]}


def isolated_bracket_a1_problem(args) -> str:
    """The named refusal for an --isolated-bracket-a1 run, or "" when it may run.

    The switch is CLI-only (argparse store_true, never read from a config or the
    environment) and states one timed A1 leg of an A -> B -> A stage bracket.  Only
    that exact shape may waive the solo-parity marker gate and the one-leg plan
    drop minimum in live_run(); a screening replay, the health gate, any other leg
    selection and a missing raw "T <id>" log are refused before a request is sent.
    """
    if not getattr(args, "isolated_bracket_a1", False):
        return ""
    if getattr(args, "diagnostic_replay", False):
        return ("it cannot combine with --diagnostic-replay (the --screening-a1 "
                "path): a timed bracket leg is not a screening replay")
    if getattr(args, "health_precondition", False):
        return ("it cannot combine with --health-precondition: the health gate is a "
                "separate leg, never a timed bracket leg")
    wanted = [s.strip() for s in (getattr(args, "legs", "") or "").split(",") if s.strip()]
    if wanted != ["A1"]:
        return (f"it requires --legs A1 exactly (one timed A1 leg); got "
                f"{wanted or 'no --legs'}")
    if not (getattr(args, "token_log", "") or "").strip():
        return ("it requires --token-log PATH: every isolated bracket leg must record "
                "its raw 'T <id>' parity log")
    return ""


def live_run(args, out_dir: Path) -> int:
    problem = isolated_bracket_a1_problem(args)
    if problem:
        print(f"error: refusing --isolated-bracket-a1: {problem}", file=sys.stderr)
        return 2
    docs = build_documents(args.seed, args.doc_tokens, args.small_doc_tokens)
    out_dir.mkdir(parents=True, exist_ok=True)
    capture = Capture(args, out_dir)
    run = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "args": vars(args),
           "seed": docs["seed"], "doc_sha": {k: docs[k] for k in
                                             ("sha_a", "sha_b", "sha_s", "sha_a_edit")},
           "plan_minimums": {"continuation": f"{PLAN_CONTINUATION_MIN} of {PLAN_CONTINUATION_TOTAL}",
                             "drop": f"{PLAN_DROP_MIN} of {PLAN_DROP_TOTAL}"}}
    if args.engine_flags_json:
        # Only a leg engine carries a capture.  A direct or champion harness run
        # omits the block rather than claiming four absent switches.
        run["engine_flags"] = engine_flags_block(args.engine_flags_json)
    if args.engine_rocblas_json:
        run["engine_rocblas"] = engine_rocblas_block(args.engine_rocblas_json)
    if getattr(args, "diagnostic_replay", False):
        # Absent by default, so a live run's run.json is unchanged.
        run["diagnostic_replay"] = {"plan_minimums": "not applied (one-leg diagnostic)"}
    if getattr(args, "isolated_bracket_a1", False):
        # Absent by default, so a live run's run.json is unchanged.  A timed bracket
        # leg is its own evidence class: it is never a screening number.
        run["isolated_bracket_a1"] = True
        run["screening_a1"] = False
        run["evidence_class"] = "isolated_bracket_a1"
        print("[run] --isolated-bracket-a1: one timed A1 bracket leg "
              "(evidence_class isolated_bracket_a1)", flush=True)
    if args.config:
        cfg_path = Path(args.config)
        run["config"] = {"path": str(cfg_path), "sha256": sha256_file(cfg_path)}
    health_status, health, health_err = http_json(args.base_url, "GET", "/health", None, 30, args.api_key)
    run["health"] = {"status": health_status, "body": health, "error": health_err}
    print(f"[run] health {health_status} {health or health_err}", flush=True)

    # Health precondition: determinism/gate legs only.  The pre block is read
    # before the first leg; the sampler reads dmesg only, which is legal on any
    # leg, and the GPU sysfs clock/temp/power reads happen pre and post only.
    health_pre = None
    health_sampler = None
    health_devices_list = None
    if getattr(args, "health_precondition", False):
        health_env = {}
        if args.config:
            try:
                health_env = (json.loads(
                    Path(args.config).read_text(encoding="utf-8")).get("env") or {})
            except (OSError, ValueError):
                health_env = {}
        # One read time for the whole pre block; every pre-side assertion carries it.
        pre_read_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        health_devices_list = health_devices()
        health_pre = {
            "sampled_at": pre_read_at,
            "devices": health_devices_list,
            "env": {"HIP_VISIBLE_DEVICES":
                    health_env.get("HIP_VISIBLE_DEVICES")
                    or os.environ.get("HIP_VISIBLE_DEVICES"),
                    "CUDA_VISIBLE_DEVICES":
                    health_env.get("CUDA_VISIBLE_DEVICES")
                    or os.environ.get("CUDA_VISIBLE_DEVICES")},
            "clock_state": health_clock_state(health_devices_list),
            "dmesg_pre": health_dmesg(),
            "helper": health_helper(health_env),
        }
        health_sampler = HealthSampler()
        health_sampler.start()
        print(f"[health] --health-precondition on: "
              f"{len(health_devices_list)} rocm device(s); dmesg sampled every "
              f"{HEALTH_SAMPLE_S}s; GPU sysfs read pre/post only", flush=True)

    log_path = Path(args.log)
    # Opt-in: the server hook's raw "T <id>" sidecar.  Absent by default, so a run
    # without --token-log is byte-for-byte unchanged.
    token_log_path = Path(args.token_log) if getattr(args, "token_log", "") else None
    if token_log_path is not None:
        token_log_path.parent.mkdir(parents=True, exist_ok=True)
        token_log_path.touch(exist_ok=True)
        run["token_log"] = {"path": str(token_log_path)}
    boot = boot_snapshot(log_path, out_dir, args.max_boot_log_gib)
    run["boot_log"] = boot
    print(f"[run] boot log: {json.dumps({k: v for k, v in boot.items() if k != 'engine_start_offsets'})}",
          flush=True)

    legs = build_leg_specs(docs, args.repeat, dry=False, max_tokens=args.max_tokens)
    if args.legs:
        wanted = {s.strip() for s in args.legs.split(",") if s.strip()}
        legs = [leg for leg in legs if leg["name"] in wanted]
        print(f"[run] --legs filter: {[leg['name'] for leg in legs]}", flush=True)
    # A1 is timed parity evidence.  The harness cannot tell an adapter-launched
    # run from a direct invocation, so a timed A1 requires the adapter's recomputed
    # solo-parity proof bound to the engine this boot actually started.
    if any(leg["name"] == "A1" for leg in legs):
        if getattr(args, "diagnostic_replay", False):
            # Not parity evidence.  --diagnostic-replay is CLI-only (argparse
            # store_true), never read from a config or the environment, so a timed
            # run cannot reach this exemption.
            print("[run] A1 under --diagnostic-replay: not parity evidence; the "
                  "solo-parity marker gate is not applied", flush=True)
        elif getattr(args, "isolated_bracket_a1", False):
            # A timed bracket leg, not a screening replay.  --isolated-bracket-a1 is
            # CLI-only (argparse store_true), never read from a config or the
            # environment, and its shape was refused unless it is exactly one A1 leg
            # with a raw "T <id>" log.  The bracket compares those token ids itself.
            print("[run] A1 under --isolated-bracket-a1: timed bracket leg; the "
                  "solo-parity marker gate is not applied", flush=True)
        else:
            offsets = boot.get("engine_start_offsets") or []
            if not offsets:
                print("error: refusing A1: no 'engine started: <path>' line in the "
                      f"boot log {log_path}; cannot bind the marker to a booted engine",
                      file=sys.stderr)
                return 2
            engine_sha, engine_problem = boot_engine_sha(log_path, offsets[-1])
            if engine_problem:
                print(f"error: refusing A1: {engine_problem}", file=sys.stderr)
                return 2
            problem = a1_marker_gate(out_dir, False, engine_sha)
            if problem:
                print(f"error: refusing A1: {problem}", file=sys.stderr)
                return 2
            print(f"[run] A1 solo-parity marker accepted: "
                  f"{solo_parity_marker_path(out_dir)}", flush=True)
    state = {"A": [], "B": [], "a1": "", "b1": "", "b2": ""}
    w2_park: dict = {"depth": None, "serial": None}
    last_park_tokens: dict[str, int] = {}
    last_prompt_tokens: dict[str, int] = {}
    prompt_tokens_by_payload: dict[str, int] = {}
    prior_park_seen: dict[str, bool] = {}
    records: list[dict] = []
    not_attempted: list[dict] = []
    aborted = False
    http_failed = False
    parity_failed = False
    trace_total = 0
    continuation_seen = 0
    trace_failed = False
    attribution_failed = False
    skipped_legs: list[str] = []
    capacity_failed = False
    request_index = 0

    def leg_dir(name: str) -> Path:
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    for leg_index, leg in enumerate(legs):
        name = leg["name"]
        # A leg after the first waits for a live /health.  The stop-on-non-200 rule
        # below is the load-bearing guard; this one keeps a rebooted server from
        # being silently measured as a new engine generation.
        if leg_index > 0:
            healthy, health_detail = wait_for_health(
                args.base_url, args.api_key, args.leg_health_timeout)
            if not healthy:
                aborted = True
                not_attempted.extend(
                    {"leg": rem["name"], "conversation": rem["conversation"],
                     "kind": rem["kind"], "status": "not_attempted"}
                    for rem in legs[leg_index:])
                print(f"!! /health guard failed before {name}: {health_detail}; "
                      f"stopping the window; {len(legs) - leg_index} leg(s) not attempted",
                      flush=True)
                break
        request_index += 1
        msgs = leg["build"]()
        payload = json.dumps(msgs, sort_keys=True)
        payload_sha = sha256_text(payload)
        follows_turn = leg["conversation"] in last_prompt_tokens
        if leg["kind"] in ("continuation", "drop", "regenerate", "edited") and follows_turn:
            ok, why = wait_for_published(args, last_park_tokens,
                                         prompt_tokens_by_payload.get(payload_sha),
                                         leg["conversation"],
                                         leg["kind"] in ("drop", "regenerate"),
                                         args.preleg_wait)
            print(f"[preleg] {name}: {why}", flush=True)
            if not ok:
                dv = leg_dir(name)
                skipped = {
                    "leg": name, "conversation": leg["conversation"],
                    "kind": leg["kind"], "forced_condition": leg["forced"],
                    "note": leg["note"], "payload_sha256": "", "message_count": 0,
                    "prompt_chars": 0, "prompt_tokens": None, "cached_tokens": 0,
                    "fresh_tokens": None, "completion_tokens": None, "seconds": 0,
                    "http_status": None, "error": "", "answer_sha256": None,
                    "answer_chars": 0, "answer_preview": "",
                    "log_path": str(log_path),
                    "log_offset_before": log_path.stat().st_size,
                    "log_offset_after": log_path.stat().st_size,
                    "engine_lines": [], "captures": [],
                    "request_index": request_index, "trace_lines": [],
                    "trace_count": 0, "trace_status": "skipped",
                    "trace_attribution": {"method": TRACE_BINDING_METHOD,
                                          "result": "skipped", "reason": why,
                                          "bound_prompt_tokens": None,
                                          "prompt_lines_in_range": 0,
                                          "trace_lines_in_range": 0},
                    "trace_opportunities": [], "free_bytes_at_park": 0,
                    "alloc_failure_lines": [],
                    "previous_parked_tokens": last_park_tokens.get(leg["conversation"]),
                    "shorter_than_parked_by": None, "slots": None,
                    "metrics_conversation_cache": None,
                    "classification": "skipped", "classification_reason": why,
                    "skipped": True, "skip_reason": why,
                    "invalid": "no published park", "trace_fields": None,
                }
                skipped_legs.append(name)
                records.append(skipped)
                (dv / "leg.json").write_text(json.dumps(skipped, indent=1), encoding="utf-8")
                print(f"{name:8} SKIPPED: {why}", flush=True)
                continue
        before = log_path.stat().st_size
        # One request per leg: the token-id sidecar's byte range for this leg
        # likewise contains exactly this request's "T <id>" lines.
        tok_before = token_log_path.stat().st_size if token_log_path is not None else 0
        # Exactly one request per leg: the leg's engine-log byte range must contain
        # this request's prompt and trace lines only.
        t0 = time.time()
        engine_pid = args.engine_pid if args.engine_pid is not None else ab9.find_engine_pid()
        mem_sampler = LegMemSampler(engine_pid)
        mem_sampler.start()
        status, out, err = http_json(
            args.base_url, "POST", "/v1/chat/completions",
            {"model": args.model, "messages": msgs, "max_tokens": leg["max_tokens"],
             "temperature": args.temperature, "stream": False,
             "chat_template_kwargs": {"enable_thinking": False}},
            args.timeout, args.api_key)
        seconds = round(time.time() - t0, 2)
        mem_sampler.stop_evt.set()
        mem_sampler.join()
        answer = ""
        usage = {}
        if out:
            try:
                answer = out["choices"][0]["message"].get("content") or ""
            except (KeyError, IndexError, TypeError):
                answer = ""
            usage = out.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        completion = usage.get("completion_tokens")
        if leg.get("after"):
            leg["after"](answer)
        # park happens on idle; wait for it and capture immediately, before the next leg.
        # A request that did not answer 200 has no park to wait for: do not spend
        # the park window on a dead engine.
        if status == 200:
            parks, after = wait_for_parks(log_path, before, args.park_wait)
        else:
            # A non-200 request still writes engine lines (prefill, selector,
            # error/refusal) into the log.  after=before reads an empty range and
            # then reports "0 reuse: lines" for a range that was never read.
            parks, after = [], log_path.stat().st_size
        raw = read_range(log_path, before, after).decode("utf-8", "replace")
        # Exact temp-0 token-id stream for this leg, from the opt-in sidecar.  The
        # read is a single seek+read over the leg's byte range, so it adds no work
        # to the measured request itself (the sidecar is written by the server).
        tok_after = token_log_path.stat().st_size if token_log_path is not None else 0
        token_ids: list[int] = []
        if token_log_path is not None and tok_after > tok_before:
            tok_text = read_range(token_log_path, tok_before, tok_after).decode("utf-8", "replace")
            token_ids = parse_token_ids(tok_text)
        alloc_hits = RE_ALLOC_FAILURE.findall(raw)
        park_free = capture.free_bytes()
        if parks and park_free < args.min_free_gib * (1 << 30):
            capacity_failed = True
            print(f"!! CAPACITY ASSERTION FAILED: {park_free / (1 << 30):.1f} GiB free "
                  f"at a park in {name}, below the {args.min_free_gib:.0f} GiB floor",
                  flush=True)
        if alloc_hits:
            capacity_failed = True
            print(f"!! ALLOCATION FAILURE in {name}: {alloc_hits[:2]}", flush=True)
        serve_lines = parse_serve_lines(raw)
        trace_lines = RE_DISK_BEST.findall(raw)
        trace_total += len(trace_lines)
        prompt_matches = [m for line in serve_lines
                          for m in [RE_PROMPT.search(line)] if m]
        for m in prompt_matches:
            if prompt_tokens is None:
                prompt_tokens = int(m.group(1))
            if not cached:
                cached = int(m.group(2))
        # Bind every [disk-best] line to this one request.  The trace carries no
        # request id, so the method is request order + the prompt token count
        # matched on line order inside the leg's engine-log byte range.  This
        # engine also serves the operator's own sessions on :8009, so a real
        # request can interleave with a leg.  If the leg's own prompt cannot be
        # matched to its own n (zero or several prompt lines, or a prompt token
        # count that differs from the trace n), the leg is invalid: displaced by
        # external traffic.  That is recorded and skipped, never counted, and the
        # run continues.
        parsed_trace = [parse_trace_line(line) for line in trace_lines]
        if trace_lines:
            if len(prompt_matches) == 1:
                line_tokens = int(prompt_matches[0].group(1))
                mismatched = [p["n"] for p in parsed_trace if p["n"] != line_tokens]
                if not mismatched:
                    attribution = "unique-prompt-in-range"
                    attribution_reason = ("one prompt line in the byte range; trace n "
                                          "equals it and lines are matched in order")
                    bound_tokens = line_tokens
                else:
                    attribution = "displaced-by-external-traffic"
                    attribution_reason = (
                        f"the leg's own prompt is {line_tokens} tokens but the trace "
                        f"reports n={mismatched}; :8009 also serves operator sessions, "
                        "so the leg was interleaved with or displaced by a real request")
                    bound_tokens = None
            else:
                attribution = "displaced-by-external-traffic"
                attribution_reason = (
                    f"{len(prompt_matches)} prompt lines in the byte range for this "
                    "leg; :8009 also serves operator sessions, so the leg was "
                    "interleaved with or displaced by a real request")
                bound_tokens = None
        elif len(prompt_matches) == 1:
            attribution = "unique-prompt-in-range"
            attribution_reason = ("one prompt line in the byte range; no trace line "
                                  "was printed")
            bound_tokens = int(prompt_matches[0].group(1))
        else:
            attribution = "not-adjudicated"
            # Only a completed request can be said to have completed; the empty
            # case is reachable with HTTP 200 too (health-only run, zero bytes).
            attribution_reason = (
                "the request completed (HTTP %s) but no prompt line is in the "
                "%d-byte range, so the trace lines cannot be bound"
                % (status, after - before) if status == 200 else
                "the request did not complete (HTTP %s); no prompt line in the "
                "%d-byte range, so the trace lines cannot be bound"
                % (status, after - before))
            bound_tokens = None
        if attribution != "unique-prompt-in-range" and status == 200:
            attribution_failed = True
        trace_opportunities = []
        restores_in_leg = parse_restores(raw)
        for parsed in parsed_trace:
            trace_opportunities.append(
                dict(trace_evidence(parsed, bound_tokens, int(cached or 0),
                                    bool(restores_in_leg), attribution,
                                    attribution_reason), raw=parsed["raw"]))
        primary = trace_opportunities[0] if trace_opportunities else None
        trace_fields = None if primary is None else {
            "shape": primary.get("shape"),
            "T": primary.get("T"), "n": primary.get("n"),
            "shared": primary.get("shared"),
            "deepest_ckpt": primary.get("deepest_ckpt"),
            "selected": primary.get("selected"),
            "prefix_valid": primary.get("prefix_valid"),
            "reproduction": primary.get("reproduction"),
            "prefix_relation": primary.get("prefix_relation"),
        }
        trace_status = "present" if trace_lines else "absent_or_filtered"
        dv = leg_dir(name)
        (dv / "engine.log.txt").write_text(raw, encoding="utf-8")
        captures = []
        for p in parks:
            rec = capture.capture_park(name, p, before + p["offset"], raw)
            if rec:
                captures.append(rec)
        prev_parked = last_park_tokens.get(leg["conversation"])
        gap = (prev_parked - prompt_tokens) if (prev_parked and prompt_tokens) else None
        # A displaced leg's sidecar range can hold another request's tokens, so
        # only a uniquely bound leg may record its token-id stream.
        leg_token_ids = token_ids if attribution == "unique-prompt-in-range" else []
        rec = {
            "leg": name, "conversation": leg["conversation"], "kind": leg["kind"],
            "forced_condition": leg["forced"], "note": leg["note"],
            "payload_sha256": payload_sha,
            "message_count": len(msgs), "prompt_chars": sum(len(m["content"]) for m in msgs),
            "prompt_tokens": prompt_tokens, "cached_tokens": int(cached or 0),
            "fresh_tokens": (int(prompt_tokens) - int(cached or 0)) if prompt_tokens else None,
            "completion_tokens": completion, "seconds": seconds,
            "http_status": status, "error": err,
            "answer_sha256": sha256_text(answer) if answer else None,
            "answer_text": answer,
            "answer_chars": len(answer), "answer_preview": answer[:200],
            "log_path": str(log_path),
            "log_offset_before": before, "log_offset_after": after,
            "token_log_path": str(token_log_path) if token_log_path is not None else None,
            "token_log_offset_before": tok_before if token_log_path is not None else None,
            "token_log_offset_after": tok_after if token_log_path is not None else None,
            "token_ids": leg_token_ids,
            "token_ids_sha256": (sha256_text(",".join(str(t) for t in leg_token_ids))
                                 if leg_token_ids else None),
            "token_ids_count": len(leg_token_ids),
            "engine_rocblas": run.get("engine_rocblas"),
            "engine_lines": serve_lines, "captures": captures,
            "request_index": request_index,
            "trace_lines": trace_lines, "trace_count": len(trace_lines),
            "trace_status": trace_status,
            "trace_attribution": {"method": TRACE_BINDING_METHOD,
                                  "result": attribution, "reason": attribution_reason,
                                  "bound_prompt_tokens": bound_tokens,
                                  "prompt_lines_in_range": len(prompt_matches),
                                  "trace_lines_in_range": len(trace_lines)},
            "trace_opportunities": trace_opportunities, "trace_fields": trace_fields,
            "mem": {
                "engine_pid": engine_pid,
                "max_rss_mib": mem_sampler.max_rss_mib,
                "min_avail_mib": None if mem_sampler.min_avail_mib == 1 << 30
                                 else mem_sampler.min_avail_mib,
                "max_swap_used_mib": mem_sampler.max_swap_used_mib,
                "max_vram_mib": mem_sampler.max_vram_mib,
            },
            "free_bytes_at_park": park_free,
            "alloc_failure_lines": alloc_hits,
            "previous_parked_tokens": prev_parked,
            "shorter_than_parked_by": gap,
            "slots": None, "metrics_conversation_cache": None,
            "classification": None, "classification_reason": None,
            "invalid": ("displaced by external traffic"
                        if attribution == "displaced-by-external-traffic" and status == 200
                        else None),
            "external_traffic": {
                "serves_operator_sessions": True,
                "endpoint": "http://127.0.0.1:8009/v1",
                "risk": ("a leg can be interleaved with or displaced by a real "
                         "request; if its own prompt cannot be matched to its own n "
                         "it is invalid: displaced by external traffic"),
            },
        }
        if status == 200:
            s, slots, serr = http_json(args.base_url, "GET", "/slots", None, 30, args.api_key)
            rec["slots"] = {"status": s, "body": slots, "error": serr}
            m, metrics, merr = http_json(args.base_url, "GET", "/metrics", None, 30, args.api_key)
            rec["metrics_conversation_cache"] = (
                (metrics or {}).get("conversation_cache") if isinstance(metrics, dict) else None)
            rec["metrics_error"] = merr
        else:
            rec["slots"] = {"status": None, "body": None,
                            "error": "not read: the request did not complete"}
            rec["metrics_conversation_cache"] = None
            rec["metrics_error"] = "not read: the request did not complete"
        if prompt_tokens:
            last_prompt_tokens[leg["conversation"]] = int(prompt_tokens)
            prompt_tokens_by_payload[payload_sha] = int(prompt_tokens)
        if parks:
            last_park_tokens[leg["conversation"]] = max(p["tokens"] for p in parks)
            if name == "A0":
                best = max(parks, key=lambda p: p["tokens"])
                w2_park["depth"] = best["tokens"]
                w2_park["serial"] = best.get("serial")
        rec["classification"], rec["classification_reason"] = classify_record(
            rec, had_previous_park=prior_park_seen.get(leg["conversation"], False))
        # Independent, name-keyed reading of the attribution line.  The leg's own
        # prompt length and A0's captured park depth/serial are the binding inputs;
        # the line is compared to them, never trusted by itself.  Only a leg whose
        # shape was fixed by its inputs (W2) is held to the designed value; other
        # legs keep the informational reading without changing their verdict.
        # Only R2-1 is bound to A0's pre-window park.  The engine re-parks
        # prompt+new answer on every regenerate, so R2-2/R2-3 legally mount the
        # newer generation the previous replay parked; classify_leg binds those
        # by the prefix relation and the selected checkpoint.  R2b has no mount.
        binds_a0 = name == "R2-1"
        rec["designed"] = leg.get("designed")
        rec["reuse"] = classify_leg(
            raw, leg.get("designed"),
            prompt_tokens=prompt_tokens,
            parked_depth=w2_park["depth"] if binds_a0 else None,
            expected_serial=w2_park["serial"] if binds_a0 else None,
            completed=(status == 200),
            http_status=status, error=err)
        if leg.get("designed") is not None and rec["reuse"]["invalid"]:
            rec["invalid"] = rec["invalid"] or rec["reuse"]["invalid"]
        if parks:
            prior_park_seen[leg["conversation"]] = True
        if status != 200:
            http_failed = True
        records.append(rec)
        (dv / "leg.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(f"{name:8} status={status} prompt={prompt_tokens} reused={cached} "
              f"fresh={rec['fresh_tokens']} secs={(seconds or 0):.1f} "
              f"sha={(rec['answer_sha256'] or '-')[:8]} parks={len(parks)} "
              f"captures={len(captures)} trace={len(trace_lines)} "
              f"class={rec['classification']} "
              f"blas={((rec['engine_rocblas'] or {}).get('sha256') or '-')[:8]}",
              flush=True)
        # Stop on the first non-200: the engine stopped answering, so the next
        # request would be fired into a dead port.  Record the rest, do not fire.
        if status != 200:
            aborted = True
            not_attempted.extend(
                {"leg": rem["name"], "conversation": rem["conversation"],
                 "kind": rem["kind"], "status": "not_attempted"}
                for rem in legs[leg_index + 1:])
            print(f"!! LEG {name} did not complete (HTTP {status}: {err}); stopping the "
                  f"window; {len(legs) - leg_index - 1} leg(s) not attempted", flush=True)
            break
        if leg["kind"] in ("continuation", "drop"):
            continuation_seen += 1
        if capacity_failed:
            not_attempted.extend(
                {"leg": rem["name"], "conversation": rem["conversation"],
                 "kind": rem["kind"], "status": "not_attempted"}
                for rem in legs[leg_index + 1:])
            print("!! capacity/allocation assertion failed; legs stop here. "
                  "The runbook restores the normal boot.", flush=True)
            break
        if (args.require_trace and trace_total == 0
                and continuation_seen >= args.trace_gate_after):
            trace_failed = True
            print("!! TRACE GATE FAILED: STRATA_DISK_BEST_TRACE produced no "
                  "[disk-best] line after "
                  f"{continuation_seen} continuation/drop legs; the switch is not "
                  "read at startup as expected. Legs stop here.", flush=True)
            break

    # Health finalize.  The verdict is written here, before the W2 gate and the
    # token comparison below, so a hardware fault cannot be read as nondeterminism.
    hardware = None
    if health_pre is not None:
        if health_sampler is not None:
            health_sampler.stop()
        hardware = {
            "flag": "--health-precondition",
            "sampling_policy": {
                "dmesg": "read pre and every 30 s during the run; legal on any leg",
                "gpu_sysfs": "pp_dpm/hwmon read pre and post only; legal only on "
                             "determinism/gate legs",
                "rocm_smi_amd_smi": "not run by this block",
            },
            "devices": health_pre["devices"],
            "env": health_pre["env"],
            "clock_state_pre": health_pre["clock_state"],
            "sampled_at_post": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "clock_state_post": health_clock_state(health_devices_list),
            "dmesg_pre": health_pre["dmesg_pre"],
            "dmesg_during": (health_sampler.samples if health_sampler else []),
            "helper": health_pre["helper"],
        }
        # Helper rows/timeouts/fallbacks: raw lines from the per-leg engine-log
        # ranges already read this run.  No device is touched; the lines are the
        # evidence, not a summary.
        if hardware["helper"].get("enabled"):
            helper_lines = []
            for recorded in records:
                text = _read_small(out_dir / recorded["leg"] / "engine.log.txt",
                                   8 << 20)
                for line in (text or "").splitlines():
                    if re.search(r"helper", line, re.I) and re.search(
                            r"row|timeout|timed out|fallback|fell back",
                            line, re.I):
                        helper_lines.append({"leg": recorded["leg"],
                                             "line": line[:400]})
            hardware["helper"]["rows_timeouts_fallbacks"] = {
                "rows": sum(1 for h in helper_lines
                            if re.search(r"row", h["line"], re.I)),
                "timeouts": sum(1 for h in helper_lines
                                if re.search(r"timeout|timed out", h["line"], re.I)),
                "fallbacks": sum(1 for h in helper_lines
                                 if re.search(r"fallback|fell back", h["line"], re.I)),
                "lines_total": len(helper_lines),
                "lines": helper_lines[:60],
            }
        hardware["verdict"] = health_verdict(
            hardware["devices"], hardware["clock_state_pre"],
            hardware["clock_state_post"], hardware["dmesg_pre"],
            hardware["dmesg_during"], hardware["helper"],
            times={"pre": health_pre["sampled_at"],
                   "post": hardware["sampled_at_post"]})
        run["hardware"] = hardware
        # Attach the completed block to every per-leg record written this run.
        for recorded in records:
            leg_path = out_dir / recorded["leg"] / "leg.json"
            if not leg_path.is_file():
                continue
            try:
                body = json.loads(leg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                body = {}
            body["hardware"] = hardware
            body["evidence"] = leg_evidence(recorded, hardware)
            try:
                leg_path.write_text(json.dumps(body, indent=1), encoding="utf-8")
            except OSError as e:
                print(f"[health] cannot attach to {leg_path}: {e}", flush=True)
        if hardware["verdict"]["verdict"] != "PASS":
            print(f"!! HEALTH PRECONDITION {hardware['verdict']['verdict']}: this run's "
                  "legs are recorded, not counted as evidence", flush=True)
        print(f"[health] verdict {hardware['verdict']['verdict']}"
              + (": tripped " + ", ".join(hardware["verdict"]["tripped"])
                 if hardware["verdict"]["verdict"] != "PASS"
                 else ": every assertion holds"), flush=True)

    # F1: W2 gate.  PASS requires every W2 role (A0, R2-1..repeat, C1, R2b) to
    # have run and passed.  A strict subset that passes what it selected is
    # partial and exits 0; a failure or a W2 leg without A0 exits 8.
    w2_legs = [leg for leg in legs if leg["conversation"] == "W2"]
    w2_not_attempted = [e["leg"] for e in not_attempted]
    gate = w2_gate(records, w2_legs, args.repeat,
                   not_attempted=w2_not_attempted,
                   capacity_stop=capacity_failed)
    w2_failed = gate["failed"]
    w2_status = "aborted" if aborted else gate["status"]
    # An abort is an additional fact, not a replacement for the per-leg reasons
    # already computed.  Keep every line and append the abort record.
    w2_lines = list(gate["lines"])
    if aborted:
        attempted = ", ".join(w2_not_attempted) or "none"
        w2_lines.append("  RUN ABORTED: the engine stopped answering; not attempted: "
                        + attempted)
        print(f"!! RUN ABORTED: the engine stopped answering; "
              f"{len(not_attempted)} selected leg(s) not attempted: {attempted}",
              flush=True)
    elif w2_gate_message(gate):
        print(w2_gate_message(gate), flush=True)

    # temperature-0 parity on identical payloads (A4 repeats)
    by_payload: dict[str, list[dict]] = {}
    for r in records:
        if r.get("skipped"):
            continue
        by_payload.setdefault(r["payload_sha256"], []).append(r)
    parity = []
    for sha, group in by_payload.items():
        if len(group) > 1:
            shas = {g["answer_sha256"] for g in group}
            ok = len(shas) == 1 and None not in shas
            parity.append({"payload_sha256": sha, "legs": [g["leg"] for g in group],
                           "answer_shas": sorted(s or "-" for s in shas), "parity": ok})
            # Parity is recorded, never a hard failure by itself: the same-build
            # control below is the gate.
    run["temperature0_parity"] = parity
    # Same-build control: two runs of ONE build (R2-1 vs R2-2).  It is required
    # only when a compare leg was selected.  Without the health precondition a
    # sha difference is data, not a failure, and an absent control is the only
    # parity failure; with the precondition on, the determinism block below
    # judges the same streams and a divergence is a parity failure too.
    r2 = {r["leg"]: r for r in records
          if r.get("leg") in ("R2-1", "R2-2") and not r.get("skipped")}
    r21, r22 = r2.get("R2-1"), r2.get("R2-2")
    control_present = bool(r21 and r22 and r21.get("answer_text")
                           and r22.get("answer_text"))
    if control_present:
        control_div, _ = divergence_chars(r21["answer_text"], r22["answer_text"])
        control_len_delta = abs((r21.get("completion_tokens") or 0)
                                - (r22.get("completion_tokens") or 0))
    else:
        control_div = None
        control_len_delta = None
    same_build_control = {
        "legs": ["R2-1", "R2-2"], "runs": 2,
        "control_divergence_chars": control_div,
        "control_length_delta_tokens": control_len_delta,
        "present": control_present,
        "divergence_unit": "chars",
    }
    run["same_build_control"] = same_build_control
    compare_selected = any(leg["name"] in ("R2-1", "R2-2") for leg in legs)
    # Parity is judged on the streams alone.  With the health precondition on, a
    # divergence or a missing control leg is a parity failure on a healthy card
    # and on a sick one alike; the health verdict never suppresses it.  Without
    # the precondition the rule is unchanged: only an absent control fails.
    same_build = same_build_parity(records) if hardware is not None else None
    parity_ok = (same_build["result"] == "identical"
                 if same_build is not None else control_present)
    if compare_selected and not parity_ok:
        parity_failed = True
    determinism = None
    evidence = {}
    if hardware is not None:
        health_name = hardware["verdict"]["verdict"]
        # INCONCLUSIVE means this run's legs are not evidence, so a non-PASS
        # health verdict can give no other value; the parity block still states
        # what the streams show.  None: no control leg was selected, so nothing
        # was compared.
        determinism = {
            "health_verdict": health_name,
            "health_assertions_tripped": hardware["verdict"]["tripped"],
            "health_tripped_assertions": hardware["verdict"]["tripped_assertions"],
            "token_comparison": ("INCONCLUSIVE" if health_name != "PASS"
                                 else None if not compare_selected
                                 else "PASS" if parity_ok else "FAIL"),
            "parity": same_build,
            "parity_failed": parity_failed,
            "temperature0_parity": parity,
            "same_build_control": same_build_control,
        }
        run["determinism"] = determinism
        evidence = {r["leg"]: leg_evidence(r, hardware) for r in records}
        print(f"[health] token comparison {determinism['token_comparison']}; "
              f"same-build parity {same_build['result']}"
              + (f": {same_build['reason']}" if same_build["reason"] else "")
              + (f" at {same_build['unit']} index {same_build['first_differing_index']}"
                 if same_build["result"] == "diverged" else "")
              + ("; parity_failed" if parity_failed else ""), flush=True)
    rotation = rotation_evidence(records)
    run["capacity"] = {"failed": capacity_failed,
                       "floor_gib": args.min_free_gib,
                       "note": "free space asserted at every park; allocation-failure "
                               "lines asserted absent"}
    run["aborted"] = aborted
    run["not_attempted"] = not_attempted
    run["w2_gate"] = {"status": w2_status,
                      # an aborted run was never adjudicated; keep the local w2_failed
                      # for the exit ladder, never publish it as a gate verdict
                      "failed": gate["failed"] and not aborted,
                      "aborted": aborted,
                      "selected": gate["selected"], "not_selected": gate["not_selected"],
                      "legs": w2_lines}
    run["trace"] = {"lines_total": trace_total,
                    "gate": ("failed" if trace_failed else
                             "not_adjudicated" if aborted or (
                                 args.require_trace and trace_total == 0
                                 and continuation_seen < args.trace_gate_after) else
                             "pass" if args.require_trace else "not-required"),
                    "binding_method": TRACE_BINDING_METHOD,
                    "attribution_failed": attribution_failed,
                    "skipped_legs": skipped_legs,
                    "evidence": [{"leg": r["leg"], "kind": r["kind"],
                                  "opportunities": r["trace_opportunities"]}
                                 for r in records],
                    "rotation": rotation}
    run["external_traffic"] = {
        "serves_operator_sessions": True,
        "endpoint": "http://127.0.0.1:8009/v1",
        "risk": ("a leg can be interleaved with or displaced by a real request; if its "
                 "own prompt cannot be matched to its own n it is invalid: displaced "
                 "by external traffic"),
    }
    run["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    run["log_offset_end"] = log_path.stat().st_size
    run["capture_budget"] = {"captures": capture.captures, "copies": capture.copies,
                             "copied_bytes": capture.copied_bytes,
                             "retained_bytes": capture.retained_bytes,
                             "stopped": capture.stopped}
    run["records"] = [{k: r[k] for k in ("leg", "conversation", "kind", "prompt_tokens",
                                         "cached_tokens", "fresh_tokens", "seconds",
                                         "http_status", "answer_sha256",
                                         "classification", "classification_reason")}
                      | {"completion_tokens": r.get("completion_tokens"),
                         "answer_chars": r.get("answer_chars"),
                         "answer_text_sha256": r.get("answer_sha256"),
                         "token_ids_sha256": r.get("token_ids_sha256"),
                         "token_ids_count": r.get("token_ids_count")}
                      | ({"evidence": evidence[r["leg"]]} if evidence else {})
                      for r in records]
    (out_dir / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    (out_dir / "ledger.json").write_text(
        json.dumps({r["leg"]: {"classification": r["classification"],
                               "reason": r["classification_reason"],
                               "prompt_tokens": r["prompt_tokens"],
                               "cached_tokens": r["cached_tokens"]} for r in records},
                   indent=1), encoding="utf-8")

    report = ["PHASE 0 WINDOW RUN", f"out {out_dir}", ""]
    if getattr(args, "isolated_bracket_a1", False):
        report += ["MODE --isolated-bracket-a1: one timed A1 leg of an A -> B -> A stage bracket",
                   "  evidence_class isolated_bracket_a1; screening_a1 false",
                   "  not applied for this one leg: the solo-parity marker gate and the plan "
                   "drop minimum",
                   "  still applied: HTTP, attribution, trace, capacity, parity and token-log "
                   "checks"]
        report.append("")
    report += leg_table_live(records)
    report.append("")
    report += forced_condition_report()
    report.append("")
    ledger_lines, summary = ledger_report(records)
    report += ledger_lines
    report.append("")
    report.append("TRACE EVIDENCE - prefix relation (gate (k) retired)")
    report.append("  prefix_valid iff shared == min(T, n); a leg with shared != min(T, n)")
    report.append("  is invalid by construction, never a refusal")
    report.append("  shape: regenerate iff shared == n < T; continuation iff shared == T < n;")
    report.append("  otherwise none")
    report.append("  reproduction iff prefix_valid, selected > 0, no restore/mount line")
    report.append("  in the leg, and reused == 0")
    report.append("  displaced: :8009 also serves the operator's own sessions, so a leg")
    report.append("  whose own prompt cannot be matched to its own n is invalid:")
    report.append("  displaced by external traffic, never counted")
    report.append(f"  {'leg':8} {'kind':12} {'shape':12} {'pfxval':6} "
                  f"{'T':>8} {'n':>8} {'shared':>8} {'deepest':>8} "
                  f"{'sel':>8} {'rest':5} {'reused':>8} {'repro':5} {'cold':5}")
    for r in records:
        for opp in r.get("trace_opportunities") or []:
            report.append(
                f"  {r['leg']:8} {r['kind']:12} {str(opp.get('shape')):12} "
                f"{str(opp.get('prefix_valid')):6} "
                f"{str(opp.get('T')):>8} {str(opp.get('n')):>8} "
                f"{str(opp.get('shared')):>8} {str(opp.get('deepest_ckpt')):>8} "
                f"{str(opp.get('selected')):>8} {str(opp.get('restored')):5} "
                f"{str(opp.get('reused')):>8} {str(opp.get('reproduction')):5} "
                f"{str(opp.get('cold_discard')):5}")
    reproductions = [r["leg"] for r in records
                     if any(o.get("reproduction") for o in (r.get("trace_opportunities") or []))]
    report.append(f"  legs meeting the reproduction conditions: {reproductions or 'none'}")
    report.append("  leg dispositions and their own reasons:")
    flagged = [r for r in records
               if (r.get("reuse") or {}).get("disposition") == "not_measured"
               or (r.get("reuse") or {}).get("invalid") or r.get("invalid")]
    for r in flagged:
        reuse = r.get("reuse") or {}
        if r.get("skipped"):
            report.append(f"  {r['leg']:8} {'skipped':12} "
                          f"{r.get('skip_reason') or ''}")
            continue
        reason = (reuse.get("not_measured") or reuse.get("invalid")
                  or r.get("invalid") or "")
        report.append(f"  {r['leg']:8} {str(reuse.get('disposition') or 'invalid'):12} "
                      f"{reason}")
    if not flagged:
        report.append("  none (every leg completed with exactly one reuse: line)")
    report.append("W2 REUSE ATTRIBUTION (name-keyed; measured vs designed)")
    report.append(f"  {'leg':8} {'designed':22} {'shape':12} {'label':22} {'disposition':11}")
    for r in records:
        reuse = r.get("reuse") or {}
        report.append(
            f"  {r['leg']:8} {str(r.get('designed') or '-'):22} "
            f"{str(reuse.get('shape') or '-'):12} {str(reuse.get('label') or '-'):22} "
            f"{str(reuse.get('disposition') or '-'):11}"
            + (f"  {reuse['invalid']}" if reuse.get("invalid") else ""))
    w2_counted = [r["leg"] for r in records
                  if (r.get("reuse") or {}).get("disposition") == "counted"]
    w2_invalid = [r["leg"] for r in records if r.get("invalid")]
    report.append(f"  W2 counted: {w2_counted or 'none'}")
    report.append(f"  W2 invalid (measured != designed or cross-check): "
                  f"{w2_invalid or 'none'}")
    report.append("W2 GATE requires A0 no_candidate, R2-*/C1 counted, R2b refusal")
    report += w2_lines
    report.append("  W2 GATE " + w2_status.upper())
    if determinism is not None and determinism["health_verdict"] != "PASS":
        report.append("  NOT EVIDENCE: hardware health precondition "
                      f"{determinism['health_verdict']}; the W2 lines above are "
                      "recorded, not counted")
    if aborted:
        report.append("  RUN ABORTED: the engine stopped answering; remaining selected "
                      "legs are recorded not_attempted in run.json")
    report.append("")
    report.append("ROTATION EVIDENCE (R1 serial continuity)")
    report.append(f"  serials: {rotation['serials']}")
    report.append(f"  numeric: {rotation['numeric']}  gaps: {rotation['gaps']}")
    report.append(f"  rotation_proven={rotation['rotation_proven']} ({rotation['reason']})")
    report.append("")
    report.append("LEDGER REGEXES (exact patterns)")
    report += ["  " + x for x in regex_table()]
    report.append("")
    report.append(f"capture: {capture.captures} files, {capture.copied_bytes} bytes copied, "
                  f"{capture.retained_bytes} bytes retained, stopped={capture.stopped}")
    report.append(f"temperature-0 parity groups: {json.dumps(parity)}")
    report.append(f"same-build control: {json.dumps(same_build_control)}")
    if determinism is not None:
        usable = [r["leg"] for r in records if evidence[r["leg"]]["usable"]]
        report.append(f"hardware health precondition: {determinism['health_verdict']}"
                      + ("; tripped: "
                         + ", ".join(determinism["health_assertions_tripped"])
                         if determinism["health_assertions_tripped"] else ""))
        for tripped in determinism["health_tripped_assertions"]:
            report.append(f"  tripped {tripped['assertion']} ({tripped['severity']}) "
                          f"at {tripped['sampled_at']}: "
                          + json.dumps(tripped["evidence"], default=str))
        report.append(f"token comparison: {determinism['token_comparison']}")
        report.append(f"same-build parity: {same_build['result']}"
                      + (f" at {same_build['unit']} index "
                         f"{same_build['first_differing_index']}"
                         if same_build["result"] == "diverged" else "")
                      + (f": {same_build['reason']}" if same_build["reason"] else ""))
        report.append(f"legs usable as evidence: {len(usable)} of {len(records)} recorded "
                      f"({', '.join(usable) or 'none'})")
        for r in records:
            if not evidence[r["leg"]]["usable"]:
                report.append(f"  NOT EVIDENCE {r['leg']}: {evidence[r['leg']]['reason']}")
    report.append("")
    report.append(f"run.json / ledger.json / per-leg leg.json + engine.log.txt in {out_dir}")
    text = "\n".join(report) + "\n"
    (out_dir / "report.txt").write_text(text, encoding="utf-8")
    print("\n" + text, flush=True)

    if trace_failed:
        return 7
    # An aborted run is not a failed gate: the engine stopped answering and the
    # remaining legs were never fired.  Exit 4 before the gate-failure rung.
    if aborted:
        return 4
    if capacity_failed:
        return 9
    # Health rungs.  A non-PASS precondition is never a completed, usable leg,
    # whatever the legs recorded, so it is decided before the W2 and parity
    # rungs.  Trace, abort and capacity stay above it: there the run itself did
    # not complete.  A parity failure on a sick card is still in run.json
    # (determinism.parity and determinism.parity_failed) and in report.txt.
    if hardware is not None and hardware["verdict"]["verdict"] == "FAIL":
        return EXIT_HEALTH_FAIL
    if hardware is not None and hardware["verdict"]["verdict"] == "SUSPECT":
        return EXIT_HEALTH_SUSPECT
    if attribution_failed or skipped_legs or w2_failed:
        return 8
    if http_failed:
        return 4
    if parity_failed:
        return 5
    # A one-leg diagnostic (A1 only) has no drop legs, so the plan drop minimum is
    # meaningless.  The flag is opt-in and absent by default, so the live gate is
    # unchanged; it never weakens the trace, parity, capacity or attribution rungs.
    # The same holds for one timed A1 leg of a stage bracket (--isolated-bracket-a1).
    relaxed = ("--diagnostic-replay" if getattr(args, "diagnostic_replay", False)
               else "--isolated-bracket-a1"
               if getattr(args, "isolated_bracket_a1", False) else "")
    if not summary["drop_gate_pass"] and not relaxed:
        return 3
    if not summary["drop_gate_pass"]:
        print(f"[run] {relaxed}: the one-leg plan drop minimum does not "
              "decide the exit", flush=True)
    return 0


# ---------------------------------------------------------------- main
def read_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def cache_dir_from_config(cfg: dict) -> str:
    args = cfg.get("args") or []
    for i, a in enumerate(args):
        if a == "--conversation-cache-dir" and i + 1 < len(args):
            return args[i + 1]
        if a.startswith("--conversation-cache-dir="):
            return a.split("=", 1)[1]
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Live run requires --log (or --config) and a cache dir (--cache-dir or "
               "--conversation-cache-dir in the config) for park evidence capture.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8009")
    ap.add_argument("--model", default="swift-1.5-ud-iq3xxs-managed")
    ap.add_argument("--log", default="", help="engine log path (default: config 'log')")
    ap.add_argument("--config", default="", help="serve config JSON: supplies log, cache dir")
    ap.add_argument("--cache-dir", default="", help="conversation cache dir for .sess capture")
    ap.add_argument("--doc-tokens", type=int, default=160_000)
    ap.add_argument("--small-doc-tokens", type=int, default=80_000)
    ap.add_argument("--out", default="", help="record dir (default: bench/conv-cache-window/out/<time>)")
    ap.add_argument("--repeat", type=int, default=3, help="drop-answer repeats")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=20_261_208, help="deterministic doc window seed")
    ap.add_argument("--max-tokens", type=int, default=3600, help="answer cap for long legs")
    ap.add_argument("--park-wait", type=float, default=30.0, help="seconds to wait for idle park")
    ap.add_argument("--max-captures", type=int, default=4,
                    help="keep newest N park captures (older links are dropped)")
    ap.add_argument("--min-free-gib", type=float, default=15.0,
                    help="stop capture below this free space on the record filesystem")
    ap.add_argument("--require-trace", action=argparse.BooleanOptionalAction, default=True,
                    help="fail (exit 7) if no [disk-best] line appears")
    ap.add_argument("--trace-gate-after", type=int, default=2,
                    help="continuation/drop legs after which the trace gate applies")
    ap.add_argument("--legs", default="",
                    help="comma-separated leg names to run (default: every built leg)")
    ap.add_argument("--preleg-wait", type=float, default=60.0,
                    help="seconds to wait for a drop leg's park to publish before skipping")
    ap.add_argument("--leg-health-timeout", type=float, default=180.0,
                    help="seconds to wait for /health before each leg after the first; "
                         "a server that does not answer is never measured again")
    ap.add_argument("--max-copy-gib", type=float, default=24.0)
    ap.add_argument("--max-boot-log-gib", type=float, default=1.0)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--engine-flags-json", default="",
                    help="the four engine switches captured from the live window "
                         "boot; only the runner supplies it")
    ap.add_argument("--engine-rocblas-json", default="",
                    help="the mapped custom rocBLAS path and sha256 captured from "
                         "the live window engine; only the runner supplies it, and "
                         "every leg record carries it")
    ap.add_argument("--engine-pid", type=int, default=None,
                    help="engine pid taken from the runner's boot state; the leg "
                         "memory sampler tracks this process (falls back to the "
                         "driver's /proc scan when absent)")
    ap.add_argument("--token-log", default="",
                    help="opt-in sidecar file the server hook (STRATA_LOG_TOKENS) "
                         "appends raw 'T <id>' lines to; each leg records its byte "
                         "range, the exact token ids and their sha256.  Absent by "
                         "default, so a run without it is unchanged")
    ap.add_argument("--health-precondition", action="store_true",
                    default=argparse.SUPPRESS,
                    help="determinism/gate only: collect the hardware health block "
                         "(devices, dmesg pre and every 30 s during, GPU sysfs "
                         "clock/temp/power pre and post, helper nvidia-smi) and write "
                         "a three-valued verdict before any token comparison.  "
                         "Default off; a timed speed leg must not carry it")
    ap.add_argument("--dry-run", action="store_true")
    # Opt-in and absent by default, so a live run's args (and run.json) are
    # unchanged.  It relaxes the one-leg plan minimums and, because a diagnostic
    # replay is not parity evidence, the A1 marker gate; every trace, parity,
    # capacity and attribution rung still applies.
    ap.add_argument("--diagnostic-replay", action="store_true", default=argparse.SUPPRESS,
                    help="one-leg diagnostic replay: the plan minimums and the A1 "
                         "parity-marker gate do not decide the exit")
    ap.add_argument("--isolated-bracket-a1", action="store_true",
                    default=argparse.SUPPRESS,
                    help="one timed A1 leg of an A -> B -> A stage bracket: --legs A1 "
                         "and --token-log are required, --diagnostic-replay and "
                         "--health-precondition are refused, and the solo-parity "
                         "marker gate and the plan drop minimum do not decide the "
                         "exit.  Absent by default, so a run without it is unchanged")
    args = ap.parse_args()
    problem = isolated_bracket_a1_problem(args)
    if problem:
        print(f"error: refusing --isolated-bracket-a1: {problem}", file=sys.stderr)
        return 2

    cfg = None
    if args.config:
        try:
            cfg = read_config(Path(args.config))
        except (OSError, ValueError) as e:
            print(f"error: cannot read --config {args.config}: {e}", file=sys.stderr)
            return 2
        if not args.log and cfg.get("log"):
            args.log = cfg["log"]
        if not args.cache_dir:
            args.cache_dir = cache_dir_from_config(cfg)
    if args.repeat < 1:
        print("error: --repeat must be >= 1", file=sys.stderr)
        return 2
    if args.max_tokens < 1:
        print("error: --max-tokens must be >= 1", file=sys.stderr)
        return 2

    # Build every payload up front so a malformed leg fails before any request.
    if args.doc_tokens < 1000 or args.small_doc_tokens < 1000:
        print("error: document sizes must be >= 1000 tokens", file=sys.stderr)
        return 2
    docs = build_documents(args.seed, args.doc_tokens, args.small_doc_tokens)
    if args.legs:
        known = {leg["name"] for leg in build_leg_specs(docs, args.repeat, dry=True,
                                                        max_tokens=args.max_tokens)}
        unknown = [s.strip() for s in args.legs.split(",")
                   if s.strip() and s.strip() not in known]
        if unknown:
            print(f"error: unknown --legs entries: {unknown}", file=sys.stderr)
            return 2
        wanted = [s.strip() for s in args.legs.split(",") if s.strip()]
        w2_selected = [n for n in wanted
                       if n in ("A0", "C1", "R2b") or re.match(r"^R2-\d+$", n)]
        if w2_selected and "A0" not in wanted:
            print("error: W2 legs selected without A0: A0 parks the generation that "
                  "R2/C1/R2b are bound to; add A0 to --legs", file=sys.stderr)
            return 2

    if args.dry_run:
        return dry_run(args)

    if not args.log:
        print("error: live run requires --log or a --config with a 'log' field", file=sys.stderr)
        return 2
    if not Path(args.log).is_file():
        print(f"error: engine log not found: {args.log}", file=sys.stderr)
        return 2
    if not args.cache_dir:
        print("error: live run requires --cache-dir or a config with --conversation-cache-dir "
              "(park evidence capture)", file=sys.stderr)
        return 2
    if not Path(args.cache_dir).is_dir():
        print(f"error: cache dir not found: {args.cache_dir}", file=sys.stderr)
        return 2
    out_dir = Path(args.out) if args.out else (
        Path(__file__).resolve().parent / "out" / time.strftime("%Y%m%d-%H%M%S"))
    return live_run(args, out_dir)


if __name__ == "__main__":
    sys.exit(main())
