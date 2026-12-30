"""tools/nemochonk_rounding_quality_gate.py - the functional quality gate that replaces the temp-0 sha gate for
the two NemoChonk rounding arms (rule 72), as tracked runners.

Design: journal/nemochonk_quality_gate_design_20261229.md.  The instrument is a host float32 output head over the
engine's own final_norm dump, so a full-vocabulary PPL, a full-vocabulary KL in both directions, bits per byte and
top-1 agreement come out of ONE prefill per window per arm, with no engine change and no HTTP logprobs.

Modes, in the order a window runs them:

  --corpus      pin the WikiText windows.  Reads data/quant_quality/wikitext2/wiki.test.raw (--corpus-file,
                sha256 pinned), tokenises it with the engine's own Tekken rule, cuts non-overlapping windows,
                writes <work>/manifest.json plus one ids file per window.  Offline: no engine, no GPU, no model.
  --dump        one cold engine process per window per arm: --ids <csv> --gen 1 --dump-taps DIR.  Records the
                argv, the environment, the boot state, the binary and model digests, the wall time, the sha256 of
                final_norm.bin, and the arm-live evidence lines from stderr.  Needs the GPU.  --dry-run prints
                the command and runs nothing; a binary that does not carry the arm's own switch is refused
                before any GPU time is spent, and --allow-arm-absent takes the dump anyway (recorded as
                evidence not live, so that arm can only come out NOT MEASURED).
  --kld         the PRIMARY tier (P1) for one window and one pair of arms: dequantises output.weight to float32,
                applies it to both arms' final_norm.bin, and writes per-token NLL, PPL, bits per byte, exact
                full-vocabulary KL(arm_a||arm_b) and KL(arm_b||arm_a), top-1 agreement (tie aware), max |dlogit|,
                NaN counts and both final_norm digests.  Offline: the taps are already on disk.
  --score       the same numbers for ONE arm and one window, with no KL (a single arm cannot have one).
  --precheck    the P0 tier: the engine's own top-32 logits and last-row logits of two arms, compared id by id,
                plus a finiteness scan of both final_norm dumps.  Catches a broken arm before the head runs.
  --compare     the verdicts.  Reads every pair, precheck and functional record under <work>, takes the floor N0
                from the base-versus-base pair, applies the floor-first rule bar' = max(bar, 3 N0) for the max-sense metrics and bar' = min(bar,
                100 - 3 N0) for top-1, and reports
                PASS / FAIL / INCONCLUSIVE / NOT MEASURED per arm and per metric.
  --functional  the P3 tier against a running server on 8010: the needle set (tools/needle_bench.py, reused),
                40 short QA items, 8 reasoning items, and greedy token agreement over 16 prompts, with a throwaway
                request between items so cached_tokens is 0 on every scored item.
  --selftest    a synthetic run of the scoring path over a random head and random taps, with the identities a
                correct implementation must satisfy (identical arms: dPPL 0, KL 0, top-1 100 %).  Offline.

Why the head is applied here and not in the engine: --dump-taps writes final_norm.bin (the last chunk, chunk x H
float32) and only the LAST row's logits.  The head above that hidden state is one linear map, output.weight^T, so a
host matmul gives full-vocabulary logits for every row of the window from one prefill.  The head arithmetic is
COMMON to both arms, so a delta between arms is unaffected by it; an absolute PPL from this tool is
"engine trunk and final norm, our float32 head" and is never quoted as a published figure.

--dump-taps is refused under a super-chunk and beside --tensorfold-weights, so a dumped window must be at most one
--chunk.  Windows are 4096 tokens and the dump is taken with --chunk 8192, so the dump holds all 4096 rows while
only rows 0..4094 are scored: row r predicts token r + 1, and the last row would predict a token outside the
window.  That dropped row is named in every record rather than silently averaged in.

The head's BLAS thread count is pinned (HEAD_THREADS, override with STRATA_QGATE_HEAD_THREADS). An unconstrained
BLAS on this box measured 266 s per window where a pinned 8 threads measured 47 s, and the pinned logits are byte
identical across processes and across 8 and 16 threads, which is what makes the C0 floor a measurement.

    python3 tools/nemochonk_rounding_quality_gate.py --corpus --work out/qgate_w3 --corpus-file <pinned wiki.test.raw>
    python3 tools/nemochonk_rounding_quality_gate.py --dump --work out/qgate_w3 --arm base --window 0 --dry-run
    python3 tools/nemochonk_rounding_quality_gate.py --dump --work out/qgate_w3 --arm base --window 0
    python3 tools/nemochonk_rounding_quality_gate.py --kld --work out/qgate_w3 --arm-a base --arm-b a1 --window 0
    python3 tools/nemochonk_rounding_quality_gate.py --precheck --work out/qgate_w3 --arm-a base --arm-b a1 --window 0
    python3 tools/nemochonk_rounding_quality_gate.py --compare --work out/qgate_w3 --arms base_b a1 a1_rate a2
    python3 tools/nemochonk_rounding_quality_gate.py --functional --work out/qgate_w3 --arm base \\
        --url http://127.0.0.1:8010 --repeats 5
    python3 tools/test_nemochonk_rounding_quality_gate.py     # the offline checks, 20 of them

Exit code: 0 when every counted verdict is PASS, or when a reporting-only mode succeeded; 1 when any counted
verdict is FAIL; 2 for a bad invocation.  INCONCLUSIVE and NOT MEASURED are printed as such and never counted as
PASS; --strict makes them exit 1 as well.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# The head is a BLAS matmul, and an unconstrained BLAS on this box (16 cores, other lanes resident) thrash-allocated
# its thread pool and measured 266 s per window against 56 s at a fixed 8 threads.  A fixed count also keeps the
# logits byte identical between windows and between processes, which the C0 floor relies on: measured identical
# sha256 at 8 and at 16 threads, three processes.  Forced, not defaulted, so two windows are comparable.
HEAD_THREADS = int(os.environ.get("STRATA_QGATE_HEAD_THREADS") or 8)
for _threads_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_threads_var] = str(HEAD_THREADS)

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "tools" / "nemochonk_quality_gate_metrics.py"
GATE_PATH = ROOT / "tools" / "nemochonk_quality_gate.py"
NEEDLE_PATH = ROOT / "tools" / "needle_bench.py"

SCHEMA = "nemochonk_rounding_quality_gate/1"

DEFAULT_CORPUS = ROOT / "data" / "quant_quality" / "wikitext2" / "wiki.test.raw"
CORPUS_SHA256 = "bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a"
DEFAULT_PACK = Path("/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL")
DEFAULT_SHARDS = ("NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
                  "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf")
DEFAULT_BIN = ROOT / "out" / "window_binaries_20261228" / "standalone_gfx906_build" / "strata-nemochonk"
DEFAULT_PROBE = ROOT / "out" / "window_binaries_20261227" / "hip_gfx906_build" / "nc_tf_probe"
ROCM_ENV = {"LD_LIBRARY_PATH": "/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib",
            "HSA_OVERRIDE_GFX_VERSION": "9.0.6"}

WINDOW_TOKENS = 4096
NUM_WINDOWS = 6

def _ARM_LINE(word, dtype) -> str:
    """A pattern that requires ONE stderr line to carry both the arm's own word and its dtype.

    Two separate patterns would pass on two unrelated lines: the per-card boot text already names a precision
    ("FP16-TC"), so a dtype pattern on its own is satisfied by every leg, armed or not. One line carrying both
    the arm's subject and its dtype is the smallest thing a dead arm cannot print.
    """
    return rf"(?i)(?=.*{word})(?=.*{dtype}).+"


ARMS = {    "base": {"label": "base", "bars": "floor", "env": {},
             "note": "the control binary, no arm env"},
    "base_b": {"label": "base_b", "bars": "floor", "env": {},
               "note": "the second control process: the C0 floor run"},
    # Both FP16 variants are graded, because the switch value is not settled.  journal/nemochonk_fp16_prompt_
    # gemm_implementation_plan_20261229.md:256 defines 1 = D-a and 2 = D-b2, and item B6 in that plan names D-a
    # as the rate arm while D-b2 exists only as its numeric control.  Grading one of them alone would either
    # certify the control or leave the arm the window is asking about unmeasured, so each variant is its own
    # entry on the same bars and neither number is quoted as "the B6 number".  The operator picks.
    "a1": {"label": "a1", "bars": "a1", "env": {"STRATA_NC_F16_PROMPT_GEMM": "2"},
           "note": "FP16 prompt GEMM, the D-b2 variant (f16 in, f32 out); 2 = D-b2 per "
                   "journal/nemochonk_fp16_prompt_gemm_implementation_plan_20261229.md:256. This is the NUMERIC "
                   "CONTROL, not B6's rate arm: see a1_rate",
           "evidence": [_ARM_LINE(r"prompt[ _-]?gemm", r"arm D-b2")]},
    "a1_rate": {"label": "a1_rate", "bars": "a1", "env": {"STRATA_NC_F16_PROMPT_GEMM": "1"},
                "note": "the same switch at 1 = D-a (f16 in, f16 C, f32 accumulate), the arm B6 in "
                        "journal/nemochonk_fp16_prompt_gemm_implementation_plan_20261229.md:96 rates as the 2x "
                        "lever. Its extra C narrowing (2^-11 into f16 before bf16) is a rounding on top of the "
                        "operand rounding and is the one the sign-off must name (:334-336)",
                "evidence": [_ARM_LINE(r"prompt[ _-]?gemm", r"arm D-a(?![\w])")]},
    "a2": {"label": "a2", "bars": "a2", "env": {"STRATA_NC_STAGE_HOST_MISS": "1"},
           "note": "GPU staging of host-miss experts; flag and env mirror per "
                   "journal/nemochonk_gpu_staging_host_miss_experts_implementation_plan_20261229.md:372",
           # stage_host_experts is the plan's section 11 addition and the only counter that distinguishes the
           # staged path from the streaming it shares a code path with; stage_rows and cold_experts are the
           # corroboration.  cold_experts alone is printed by the control binary too, so it cannot stand in.
           "evidence": [r"stage_host_experts=(\d+)", r"stage_rows=(\d+)"]},
}

BARS = {
    "a1": {"dppl_pct": 0.50, "kl_mean": 5.0e-3, "kl_p99": 5.0e-2, "top1_pct": 99.00},
    "a2": {"dppl_pct": 0.02, "kl_mean": 1.0e-5, "kl_p99": 1.0e-3, "top1_pct": 99.90},
    "floor": {"dppl_pct": 0.02, "kl_mean": 1.0e-5, "kl_p99": 1.0e-3, "top1_pct": 99.90},
}
FLOOR_MULTIPLE = 3.0
TOP1_BAR_PROVISIONAL = "provisional until C0 has run on this box (design section 4)"

_METRICS = None


def metrics():
    """tools/nemochonk_quality_gate_metrics.py: the head, the per-row maths and the statistics."""
    global _METRICS
    if _METRICS is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("nemochonk_quality_gate_metrics", METRICS_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("nemochonk_quality_gate_metrics", module)
        spec.loader.exec_module(module)
        _METRICS = module
    return _METRICS


def gate_module():
    """tools/nemochonk_quality_gate.py: its tokenizer loader and token_ids are reused, not rewritten."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("nemochonk_quality_gate_runner", GATE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("nemochonk_quality_gate_runner", module)
    spec.loader.exec_module(module)
    return module


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def write_json(path, payload) -> None:
    """Write through a scratch file, so a killed leg never leaves half a JSON document."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(path.suffix + ".tmp")
    scratch.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    scratch.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def git_head() -> dict:
    """The commit the record was written on, read from .git without running git."""
    dotgit = ROOT / ".git"
    try:
        if dotgit.is_file():
            line = dotgit.read_text(encoding="utf-8").strip()
            if not line.startswith("gitdir:"):
                return {"head": None, "error": "not a gitdir pointer"}
            git_dir = Path(line.split(":", 1)[1].strip())
            if not git_dir.is_absolute():
                git_dir = (dotgit.parent / git_dir).resolve()
        else:
            git_dir = dotgit
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            ref = head[5:]
            common = git_dir
            if (git_dir / "commondir").is_file():
                common = (git_dir / (git_dir / "commondir").read_text(encoding="utf-8").strip()).resolve()
            target = next((p for p in (common / ref, git_dir / ref) if p.is_file()), None)
            if target is None:
                return {"head": None, "ref": ref, "error": "the ref has no commit yet"}
            return {"head": target.read_text(encoding="utf-8").strip(), "ref": ref}
        return {"head": head, "detached": True}
    except OSError as exc:
        return {"head": None, "error": str(exc)}


# ------------------------------------------------------------------ work directory layout
def manifest_path(work) -> Path:
    return Path(work) / "manifest.json"


def taps_dir(work, arm: str, window: int) -> Path:
    return Path(work) / "taps" / f"{arm}_w{int(window):02d}"


def run_record_path(work, arm: str, window: int) -> Path:
    return Path(work) / "runs" / f"{arm}_w{int(window):02d}.json"


def pair_key(arm_a: str, arm_b: str) -> str:
    return f"{arm_a}__vs__{arm_b}"


def pair_dir(work, arm_a: str, arm_b: str) -> Path:
    return Path(work) / "pairs" / pair_key(arm_a, arm_b)


def pair_record_path(work, arm_a: str, arm_b: str, window: int) -> Path:
    return pair_dir(work, arm_a, arm_b) / f"w{int(window):02d}.json"


def precheck_path(work, arm_a: str, arm_b: str, window: int) -> Path:
    return Path(work) / "precheck" / pair_key(arm_a, arm_b) / f"w{int(window):02d}.json"


def functional_path(work, arm: str) -> Path:
    return Path(work) / "functional" / f"{arm}.json"


def load_manifest(work) -> dict:
    path = manifest_path(work)
    if not path.is_file():
        raise SystemExit(f"{path}: no manifest. Run --corpus first")
    return read_json(path)


def load_arms(arms_file=None) -> dict:
    """The arm table: env, bars label, arm-live evidence patterns. A JSON file overrides the default."""
    arms = {name: dict(spec) for name, spec in ARMS.items()}
    if arms_file:
        extra = read_json(arms_file)
        table = extra.get("arms") if isinstance(extra, dict) else None
        if not isinstance(table, dict):
            raise SystemExit(f"{arms_file}: expected an object with an 'arms' map")
        for name, spec in table.items():
            base = dict(arms.get(name) or {"label": name, "bars": "floor"})
            base.update(spec)
            arms[name] = base
    return arms


def arm_env(arms: dict, arm: str) -> dict:
    if arm not in arms:
        raise SystemExit(f"unknown arm {arm!r}: known arms are {', '.join(sorted(arms))} "
                         f"(pass --arms-file to add one)")
    env = dict(ROCM_ENV)
    env.update({str(k): str(v) for k, v in (arms[arm].get("env") or {}).items()})
    return env

# ------------------------------------------------------------------ boot state and digests
def _journal_count(needle: str):
    """How many kernel lines of this boot carry `needle`; None when journalctl is unavailable."""
    try:
        out = subprocess.run(["journalctl", "-b", "0", "--no-pager", "-q", "-k"], capture_output=True,
                             timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.count(needle.encode())


def boot_state() -> dict:
    """MemAvailable, swap, both cards' VRAM and the kernel counters the W2 boots recorded.

    A quality run whose boot state differs from the C0 runs is not comparable to them for the top-1 bar,
    so this is recorded rather than assumed.
    """
    state = {}
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                head, _, rest = line.partition(":")
                if head in ("MemAvailable", "SwapTotal", "SwapFree"):
                    state[f"{head}_mib"] = int(rest.split()[0]) // 1024
    except OSError as exc:
        state["meminfo_error"] = str(exc)
    total, free = state.get("SwapTotal_mib"), state.get("SwapFree_mib")
    state["swap_used_mib"] = (total - free) if isinstance(total, int) and isinstance(free, int) else None
    for card in ("card2", "card3"):
        path = Path("/sys/class/drm") / card / "device" / "mem_info_vram_used"
        try:
            state[f"{card}_vram_used_mib"] = int(path.read_text(encoding="ascii").strip()) // 1048576
        except (OSError, ValueError):
            state[f"{card}_vram_used_mib"] = None
    state["kernel_lines_card2"] = _journal_count("0000:04:00.0")
    state["gpu_reset_begin"] = _journal_count("GPU reset begin")
    state["queues_reset"] = _journal_count("Queues reset on process")
    state["at"] = now_iso()
    return state


def shard_digests(work, shards, refresh: bool = False) -> list:
    """Full sha256 of every model shard, cached in the work directory by size and mtime.

    Hashing 51 GB once per work directory is the cost; a leg re-reads the cache.
    """
    cache_path = Path(work) / "shard_digests.json"
    cache = read_json(cache_path) if cache_path.is_file() else {}
    out, changed = [], False
    for shard in shards:
        path = Path(shard)
        try:
            stat = path.stat()
        except OSError as exc:
            out.append({"path": str(path), "exists": False, "error": str(exc)})
            continue
        entry = cache.get(str(path))
        if entry and entry.get("bytes") == stat.st_size and entry.get("mtime_ns") == stat.st_mtime_ns \
                and not refresh:
            out.append(entry)
            continue
        entry = dict(metrics().sha256_file(path), mtime_ns=stat.st_mtime_ns)
        cache[str(path)] = entry
        out.append(entry)
        changed = True
    if changed or not cache_path.is_file():
        write_json(cache_path, cache)
    return out


def binary_mentions(binary, needles) -> dict:
    """Which of `needles` appear in the binary's bytes: an arm whose env name is absent cannot be live."""
    path = Path(binary)
    if not path.is_file() or not needles:
        return {}
    raw = path.read_bytes()
    return {str(n): (n.encode() in raw) for n in needles}


def scan_evidence(text: str, patterns) -> dict:
    """Match one arm's evidence patterns against a leg's stderr, ALL of them and with a positive count.

    Two rules, both learned the hard way:
      every pattern must match.  One match out of several proves nothing: a1's arm-announcing line shares
        "f16" with always-present boot text ("FP16-TC" per card), and a2's staging counters sit beside
        cold_experts=, which the shared streaming code path prints whether the staging arm ran or not.  An
        any-match rule passes a dead arm on text the control binary prints too.
      a pattern that captures a number must see a number above zero.  A counter at 0 means the path the arm
        changes was never entered, which is NOT MEASURED, never PASS (design section 6).

    A pattern may be the tuple (regex, min) to require a minimum other than 1, and the dict {"all": [...]} is
    accepted for readability.
    """
    specs = list(patterns or ())
    if len(specs) == 1 and isinstance(specs[0], dict) and "all" in specs[0]:
        specs = list(specs[0]["all"])
    per_pattern, unmet = [], []
    for spec in specs:
        pattern, minimum = (spec if isinstance(spec, (tuple, list)) else (spec, 1))
        rx = re.compile(str(pattern))
        hits = list(rx.finditer(text))
        values = [int(g) for hit in hits for g in hit.groups() if g and g.isdigit()]
        best = max(values) if values else None
        need = int(minimum)
        # A pattern that captures groups is a COUNT pattern: it must capture a number and that number must reach
        # the minimum.  Letting a group-less capture pass would accept "stage_host_experts=" with nothing after it.
        ok = bool(hits) and ((best is not None and best >= need) if rx.groups else True)
        per_pattern.append({"pattern": str(pattern), "min": need, "hits": len(hits), "values": values[:8],
                            "ok": ok,
                            "lines": [text[max(0, h.start() - 60):h.end() + 60].replace("\n", " ")
                                      for h in hits[:3]]})
        if not ok:
            unmet.append({"pattern": str(pattern), "hits": len(hits), "max_value": best, "min": need})
    return {"patterns": per_pattern, "all_matched": bool(per_pattern) and not unmet,
            "unmatched": unmet, "live": bool(per_pattern) and not unmet}


# ------------------------------------------------------------------ the corpus
def window_ids_path(work, index: int) -> Path:
    return Path(work) / "windows" / f"w{int(index):02d}.ids.txt"


def window_targets_path(work, index: int) -> Path:
    return Path(work) / "windows" / f"w{int(index):02d}.targets.json"


def read_ids(path) -> list:
    text = Path(path).read_text(encoding="ascii").strip()
    if not text:
        raise SystemExit(f"{path} is empty")
    ids, seen = [], text.split(",")
    for part in seen:
        if not part.isdigit():
            raise SystemExit(f"{path}: {part!r} is not a token id")
        ids.append(int(part))
    return ids


def mode_corpus(args) -> int:
    """Cut the pinned Windows of WikiText and write the manifest every later mode reads."""
    m = metrics()
    gate = gate_module()
    work = Path(args.work)
    corpus_path = Path(args.corpus_file)
    digest = m.sha256_file(corpus_path)
    if not digest["exists"]:
        raise SystemExit(f"{corpus_path} does not exist")
    expected = args.corpus_sha256 or CORPUS_SHA256
    if digest["sha256"] != expected:
        raise SystemExit(f"{corpus_path}: sha256 {digest['sha256']} is not the pinned {expected}; the windows "
                         f"would not be the reference set the design pinned")
    text = corpus_path.read_text(encoding="utf-8")
    tok, tok_meta = gate.load_tokenizer(gguf=args.gguf or None, tokenizer_dir=args.tokenizer_dir or None)
    ids = gate.token_ids(tok, text)
    row_tokens = args.window_tokens - 1 if args.row_tokens is None else args.row_tokens
    if len(ids) < args.window_tokens * (args.windows - 1) + row_tokens + 1:
        raise SystemExit(f"{corpus_path} holds {len(ids)} ids, not enough for {args.windows} windows of "
                         f"{args.window_tokens}")
    meta = m.read_shard_meta(args.gguf) if args.gguf else {}
    if meta.get("vocab") and args.vocab and meta["vocab"] != args.vocab:
        raise SystemExit(f"{args.gguf} declares vocab {meta['vocab']}, --vocab says {args.vocab}")
    work.mkdir(parents=True, exist_ok=True)
    windows = []
    for index in range(args.windows):
        start = index * args.window_tokens
        span = ids[start:start + args.window_tokens]
        if len(span) != args.window_tokens:
            raise SystemExit(f"window {index}: {len(span)} ids for a {args.window_tokens}-token window")
        rows = row_tokens
        if rows > args.window_tokens - 1:
            raise SystemExit(f"--row-tokens {rows} needs more than a {args.window_tokens}-token window")
        targets = span[1:1 + rows]
        ids_path = window_ids_path(work, index)
        targets_path = window_targets_path(work, index)
        ids_path.parent.mkdir(parents=True, exist_ok=True)
        payload = (",".join(str(i) for i in span)).encode("ascii")
        ids_path.write_bytes(payload)
        write_json(targets_path, {"window": index, "rows": rows, "targets": targets,
                                 "decode": "row r of final_norm predicts targets[r] = ids[start + r + 1]"})
        windows.append({"index": index, "start": start, "tokens": args.window_tokens,
                        "ids_sha256": m.sha256_bytes(payload), "ids_file": str(ids_path.relative_to(work)),
                        "targets": str(targets_path.relative_to(work)), "rows": rows,
                        "targets_sha256": m.sha256_bytes(targets_path.read_bytes()),
                        "first_ids": span[:8], "last_ids": span[-4:]})
    manifest = {"schema": SCHEMA, "created": now_iso(), "git": git_head(),
                "corpus": {"path": str(corpus_path), "chars": len(text), "bytes": digest["bytes"],
                           "sha256": digest["sha256"], "tokens": len(ids),
                           "pinned": digest["sha256"] == expected},
                "tokenizer": tok_meta, "pack": {"dir": str(args.model), "gguf": str(args.gguf),
                                                "shards": [str(s) for s in args.shards], "meta": meta},
                "regime": {"windows": len(windows), "window_tokens": args.window_tokens,
                           "rows_per_window": windows[0]["rows"],
                           "scored_total": sum(w["rows"] for w in windows),
                           "protocol": "stride 0, no overlap, no prefix carry; row r predicts token r+1"},
                "windows": windows}
    write_json(manifest_path(work), manifest)
    print(f"corpus {corpus_path} ({digest['bytes']} B, sha256 {digest['sha256'][:16]}, {len(ids)} ids)")
    print(f"tokenizer {tok_meta['source']} (pre {tok_meta['pre']}, vocab {tok_meta['vocab']})")
    print(f"{'w':>3}{'start':>9}{'tokens':>8}{'rows':>6}  ids sha256        targets sha256")
    for window in windows:
        print(f"{window['index']:>3}{window['start']:>9}{window['tokens']:>8}{window['rows']:>6}  "
              f"{window['ids_sha256'][:16]}  {window['targets_sha256'][:16]}")
    print(f"scored positions: {manifest['regime']['scored_total']}")
    print(f"manifest: {manifest_path(work)}")
    return 0


# ------------------------------------------------------------------ the dumps
def dump_argv(binary, args, ids, out_dir) -> list:
    """The one-shot prefill: 4096 ids, --gen 1 for the tokenizer, --dump-taps for the final norm."""
    argv = [str(binary), "--model", str(args.model), "--gpus", str(args.gpus),
            "--gpu-ids", args.gpu_ids, "--cpu-threads", str(args.cpu_threads),
            "--ctx", str(args.ctx), "--chunk", str(args.chunk), "--superchunk", "0",
            "--host-experts-gb", str(args.host_experts_gb), "--host-total-gb", str(args.host_total_gb),
            "--vram-reserve-gb", str(args.vram_reserve_gb),
            "--ids", ",".join(str(i) for i in ids), "--gen", "1", "--dump-taps", str(out_dir)]
    if args.extra_args:
        argv += shlex.split(args.extra_args)
    return argv


def mode_dump(args) -> int:
    """One cold engine process per window per arm; the record carries everything a reader cannot re-derive."""
    work = Path(args.work)
    manifest = load_manifest(work)
    arms = load_arms(args.arms_file)
    arm = args.arm
    spec = arms[arm]
    binary = Path(args.bin)
    if not binary.is_file():
        raise SystemExit(f"{binary} is not a file")
    bin_digest = metrics().sha256_file(binary, limit=None)
    env_keys = sorted(spec.get("env") or {})
    mentions = binary_mentions(binary, env_keys)
    dead = [k for k, present in mentions.items() if not present]
    if dead and not args.allow_arm_absent:
        raise SystemExit(
            f"{binary} does not carry {', '.join(dead)}, so arm {arm!r} cannot be live in it and a dump would "
            f"cost a load and a window of GPU time to produce taps that prove nothing. Build the arm's binary "
            f"first, or pass --allow-arm-absent to take the control-comparable dump anyway (its record will say "
            f"the evidence was not live).")
    shards = shard_digests(work, args.shards)
    windows = manifest["windows"]
    if args.window is not None:
        windows = [w for w in windows if w["index"] == int(args.window)]
        if not windows:
            raise SystemExit(f"--window {args.window} is not in the manifest")
    base_env = {k: v for k, v in os.environ.items()}
    base_env.update(arm_env(arms, arm))
    base_env["HIP_VISIBLE_DEVICES"] = args.visible_devices
    rc_all = 0
    for window in windows:
        index = window["index"]
        ids = read_ids(Path(work) / window["ids_file"])
        out_dir = taps_dir(work, arm, index)
        final_norm = out_dir / "final_norm.bin"
        if final_norm.is_file() and not args.force:
            print(f"w{index:02d} {arm}: {final_norm} exists, keeping it (--force re-runs)")
            continue
        argv = dump_argv(binary, args, ids, out_dir)
        if args.dry_run:
            # Nothing is created and nothing is deleted: a dry run must not be able to touch an existing dump.
            shown = [x if (i == 0 or argv[i - 1] != "--ids") else f"<{len(ids)} ids from {window['ids_file']}>"
                     if argv[i - 1] == "--ids" else x for i, x in enumerate(argv)]
            print(f"w{index:02d} {arm}: {' '.join(shlex.quote(x) for x in shown)}")
            print(f"        env {' '.join(f'{k}={v}' for k, v in sorted(arm_env(arms, arm).items()))}")
            print(f"        HIP_VISIBLE_DEVICES={args.visible_devices} out {out_dir}")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        for stale in ("final_norm.bin", "logits_top32.txt", "last_logits.bin", "embed.bin"):
            if (out_dir / stale).exists():
                (out_dir / stale).unlink()
        before = boot_state()
        log_path = Path(work) / "logs" / f"{arm}_w{index:02d}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        started, t0 = now_iso(), time.time()
        timed_out = False
        with log_path.open("wb") as log:
            try:
                proc = subprocess.run(argv, cwd=str(ROOT), env=base_env, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=args.timeout)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                rc, timed_out = -1, True
        wall = time.time() - t0
        after = boot_state()
        text = log_path.read_text(encoding="utf-8", errors="replace")
        evidence = scan_evidence(text, spec.get("evidence"))
        fn = metrics().sha256_file(final_norm)
        record = {"schema": SCHEMA, "arm": arm, "arm_label": spec.get("label", arm), "window": index,
                  "started": started, "wall_s": round(wall, 3), "timed_out": timed_out, "exit_code": rc,
                  "argv": argv, "argv_sha256": hashlib.sha256(" ".join(argv).encode()).hexdigest(),
                  "env": {k: base_env[k] for k in sorted(base_env) if k.startswith((
                      "STRATA_", "HIP_", "HSA_", "LD_", "NC_", "NEMOCHONK_"))},
                  "arm_env": spec.get("env") or {}, "arm_note": spec.get("note"),
                  "binary": bin_digest, "binary_mentions_env": mentions,
                  "pack": {"dir": str(args.model), "shards": shards},
                  "manifest": {"path": str(manifest_path(work)), "created": manifest.get("created"),
                               "window_ids_sha256": window["ids_sha256"],
                               "corpus_sha256": manifest["corpus"]["sha256"]},
                  "geometry": {"chunk": args.chunk, "ctx": args.ctx, "tokens": len(ids),
                               "gpus": args.gpus, "gpu_ids": args.gpu_ids,
                               "cpu_threads": args.cpu_threads},
                  "boot_state_before": before, "boot_state_after": after,
                  "log": str(log_path), "log_bytes": log_path.stat().st_size,
                  "taps_dir": str(out_dir), "final_norm": fn,
                  "final_norm_rows": (fn["bytes"] // 4 // args.hidden) if fn.get("bytes") else None,
                  "dumped_rows_expected": len(ids),
                  "dumped_rows_match": bool(fn.get("bytes")) and fn["bytes"] // 4 // args.hidden == len(ids),
                  "tap_files": sorted(p.name for p in out_dir.iterdir()) if out_dir.is_dir() else [],
                  "evidence": evidence,
                  # A control arm has no switch to prove, so nothing is required of its log; an armed one does.
                  "evidence_required": bool(spec.get("evidence") or spec.get("env")),
                  "evidence_live": bool(evidence["live"]) if (spec.get("evidence") or spec.get("env")) else True}
        write_json(run_record_path(work, arm, index), record)
        expected_bytes = len(ids) * args.hidden * 4
        ok = rc == 0 and (fn.get("bytes") or 0) == expected_bytes
        rc_all = 0 if (rc_all == 0 and ok) else 1
        shown = ("no arm switch declared" if not (spec.get("evidence") or spec.get("env"))
                 else ("live" if evidence["live"] else "NOT LIVE"))
        print(f"w{index:02d} {arm}: exit {rc} in {wall:.1f} s, final_norm {fn.get('bytes') or 0} B of "
              f"{expected_bytes} expected ({len(ids)} rows x {args.hidden} x 4), sha {str(fn.get('sha256'))[:16]}, "
              f"evidence {shown}, log {log_path}")
        if fn.get("bytes") and fn["bytes"] != expected_bytes:
            print(f"        final_norm holds {fn['bytes'] // 4 // args.hidden} rows, {len(ids)} tokens went in: "
                  f"the dump is not one whole window and --score would refuse it")
        if mentions and not all(mentions.values()):
            print(f"        binary does not reference {', '.join(k for k, v in mentions.items() if not v)}: "
                  f"this arm cannot be live in this binary")
    return rc_all

# ------------------------------------------------------------------ the head, applied
def head_for(args):
    """The dequantised output head, from the pack's shards, with the digest the record pins."""
    m = metrics()
    head = m.HeadF32.load([Path(s) for s in args.shards], vocab=args.vocab, hidden=args.hidden,
                          rows_block=args.rows_block, k_block=args.k_block,
                          progress=lambda done, total: print(f"\r  head {done}/{total} rows", end="",
                                                            flush=True) if done % 32768 == 0 else None)
    print()
    return head


def _row_blocks(rows: int, block: int):
    for start in range(0, rows, block):
        yield start, min(start + block, rows)


def mode_score(args) -> int:
    """One arm, one window: full-vocabulary NLL, PPL, bits per byte and top-1 ids. No KL."""
    m = metrics()
    work = Path(args.work)
    manifest = load_manifest(work)
    window = _window(manifest, args.window)
    targets = json.loads((Path(work) / window["targets"]).read_text(encoding="utf-8"))["targets"]
    rows = int(window["rows"])
    taps = Path(args.taps) if args.taps else taps_dir(work, args.arm, window["index"])
    hidden = m.load_taps(taps, rows, args.hidden)
    dumped_rows = _dumped_rows(taps, args.hidden)
    head = head_for(args)
    byte_lengths = _byte_lengths(args, manifest, window, targets)
    nll_parts, argmax_parts = [], []
    nonfinite = 0
    for start, stop in _row_blocks(rows, args.score_block):
        logits = head.logits(hidden[start:stop])
        single = m.single_row_metrics(logits, targets[start:stop])
        nll_parts.append(single["nll"])
        argmax_parts.append(single["argmax"])
        nonfinite += int(single["nonfinite_rows"])
        del logits
    nll = np.concatenate(nll_parts)
    out = {"schema": SCHEMA, "mode": "score", "created": now_iso(), "arm": args.arm,
           "window": window["index"], "rows": rows, "targets_sha256": window["targets_sha256"],
           "taps": str(taps), "final_norm": metrics().sha256_file(Path(taps) / "final_norm.bin"),
           "dumped_rows": dumped_rows, "scored_rows": rows,
           "dropped_rows": (dumped_rows - rows) if dumped_rows else None,
           "head": head.digest, "head_threads": HEAD_THREADS, "nonfinite_rows": nonfinite,
           "nll_sum": float(nll.sum()), "nll_mean": float(nll.mean()),
           "ppl": m.ppl_from_nll(nll), "bits_per_byte": m.bits_per_byte(nll, byte_lengths),
           "bytes": int(np.asarray(byte_lengths).sum()),
           "top1": _top1_summary(argmax_parts, targets),
           "head_cost_note": "absolute PPL is engine trunk+norm with OUR float32 head, never a published figure"}
    path = Path(args.out) if args.out else Path(work) / "scores" / f"{args.arm}_w{window['index']:02d}.json"
    write_json(path, out)
    print(f"{args.arm} w{window['index']:02d}: {rows} rows, PPL {out['ppl']:.6f}, "
          f"bpb {out['bits_per_byte']:.6f}, non-finite rows {nonfinite}")
    print(f"record: {path}")
    return 0 if nonfinite == 0 and math.isfinite(out["ppl"]) else 1


def _dumped_rows(taps, hidden: int):
    """How many whole hidden rows a dump directory's final_norm.bin holds, or None when it is absent."""
    path = Path(taps) / "final_norm.bin"
    if not path.is_file():
        return None
    size = path.stat().st_size
    return size // 4 // hidden if size % (4 * hidden) == 0 else None


def _top1_summary(argmax_parts, targets) -> dict:
    """How often the arm's own argmax is the target: the agreement a single arm can report."""
    argmax = np.concatenate(argmax_parts)
    tgt = np.asarray(targets, dtype=np.int64)
    hits = int((argmax == tgt).sum())
    return {"count": hits, "rows": int(tgt.size), "pct": 100.0 * hits / max(1, tgt.size)}


def _byte_lengths(args, manifest, window, targets):
    """len(bytes) of every target id, from the tokenizer's own byte span (bits per byte needs it)."""
    gate = gate_module()
    tok, _ = gate.load_tokenizer(gguf=args.gguf or None, tokenizer_dir=args.tokenizer_dir or None)
    return metrics().token_byte_lengths(tok.token_bytes, targets)


def _window(manifest, index) -> dict:
    for window in manifest["windows"]:
        if int(window["index"]) == int(index):
            return window
    raise SystemExit(f"window {index} is not in {manifest.get('created')} manifest")


def _pair_targets(work, manifest, window_a, window_b) -> list:
    if window_a["targets_sha256"] != window_b["targets_sha256"]:
        raise SystemExit(f"window {window_a['index']}: the two arms' records carry different target digests")
    return json.loads((Path(work) / window_a["targets"]).read_text(encoding="utf-8"))["targets"]


def mode_kld(args) -> int:
    """One window, two arms: full-vocabulary PPL, both-way KLD, top-1, max |dlogit|. The P1 tier."""
    m = metrics()
    work = Path(args.work)
    manifest = load_manifest(work)
    windows = [w for w in manifest["windows"] if args.window is None or int(w["index"]) == int(args.window)]
    if not windows:
        raise SystemExit(f"--window {args.window} is not in the manifest")
    head = head_for(args)
    bad = 0
    for window in windows:
        index = window["index"]
        rows = int(window["rows"])
        targets = json.loads((Path(work) / window["targets"]).read_text(encoding="utf-8"))["targets"]
        dir_a = taps_dir(work, args.arm_a, index)
        dir_b = taps_dir(work, args.arm_b, index)
        hidden_a = m.load_taps(dir_a, rows, args.hidden)
        hidden_b = m.load_taps(dir_b, rows, args.hidden)
        record_a = _read_or_none(run_record_path(work, args.arm_a, index))
        record_b = _read_or_none(run_record_path(work, args.arm_b, index))
        nll_a, nll_b, kl_ab, kl_ba, agree, strict, dlogit = [], [], [], [], [], [], []
        nonfinite = 0
        mass_min, mass_dev = 1.0, 0.0
        for start, stop in _row_blocks(rows, args.score_block):
            logits_a = head.logits(hidden_a[start:stop])
            logits_b = head.logits(hidden_b[start:stop])
            one = m.pair_row_metrics(logits_a, logits_b, targets[start:stop], tie_eps=args.tie_eps)
            nll_a.append(one["nll_a"])
            nll_b.append(one["nll_b"])
            kl_ab.append(one["kl_ab"])
            kl_ba.append(one["kl_ba"])
            agree.append(one["top1_agree"])
            strict.append(one["top1_strict_agree"])
            dlogit.append(one["max_dlogit"])
            nonfinite += int(one["nonfinite_rows_a"]) + int(one["nonfinite_rows_b"])
            mass_min = min(mass_min, one["support_mass_min"])
            mass_dev = max(mass_dev, one["support_mass_max_dev"])
            del logits_a, logits_b
        cat = lambda parts: np.concatenate(parts)
        a, b, ab, ba = cat(nll_a), cat(nll_b), cat(kl_ab), cat(kl_ba)
        agree_arr, dlogit_arr = cat(agree), cat(dlogit)
        byte_lengths = _byte_lengths(args, manifest, window, targets)
        n_top1, n_strict = int(agree_arr.sum()), int(cat(strict).sum())
        lo, hi = m.wilson(n_top1, rows)
        record = {"schema": SCHEMA, "mode": "kld", "created": now_iso(), "window": index, "rows": rows,
                  "arm_a": args.arm_a, "arm_b": args.arm_b, "tie_eps": float(args.tie_eps),
                  "targets_sha256": window["targets_sha256"],
                  "final_norm": {"a": metrics().sha256_file(Path(dir_a) / "final_norm.bin"),
                                 "b": metrics().sha256_file(Path(dir_b) / "final_norm.bin")},
                  "final_norm_identical": _same_bytes(Path(dir_a) / "final_norm.bin",
                                                      Path(dir_b) / "final_norm.bin"),
                  "arm_record_sha256": {"a": (record_a or {}).get("final_norm", {}).get("sha256"),
                                        "b": (record_b or {}).get("final_norm", {}).get("sha256")},
                  "head": head.digest, "head_threads": HEAD_THREADS, "nonfinite_rows": nonfinite,
                  "head_note": "the head is COMMON to both arms, so the deltas are unaffected by it. Its BLAS "
                               f"thread count is pinned to {HEAD_THREADS}: measured identical logit sha256 at 8 "
                               f"and 16 threads across three processes",
                  "ppl_a": m.ppl_from_nll(a), "ppl_b": m.ppl_from_nll(b),
                  "nll_sum_a": float(a.sum()), "nll_sum_b": float(b.sum()),
                  "nll_mean_a": float(a.mean()), "nll_mean_b": float(b.mean()),
                  "dppl_pct": _dppl(a, b),
                  "bits_per_byte_a": m.bits_per_byte(a, byte_lengths),
                  "bits_per_byte_b": m.bits_per_byte(b, byte_lengths),
                  "bits_per_byte_delta": m.bits_per_byte(b, byte_lengths) - m.bits_per_byte(a, byte_lengths),
                  "kl_ab": {"mean": float(ab.mean()), "p99": m.percentile(ab, 99), "max": float(ab.max()),
                            "negative_positions": int((ab < 0).sum())},
                  "kl_ba": {"mean": float(ba.mean()), "p99": m.percentile(ba, 99), "max": float(ba.max()),
                            "negative_positions": int((ba < 0).sum())},
                  "top1": {"count": n_top1, "strict_count": n_strict, "rows": rows,
                           "pct": 100.0 * n_top1 / rows, "strict_pct": 100.0 * n_strict / rows,
                           "wilson_lower": 100.0 * lo, "wilson_upper": 100.0 * hi},
                  "max_dlogit": {"max": float(dlogit_arr.max()), "mean": float(dlogit_arr.mean()),
                                 "p99": m.percentile(dlogit_arr, 99)},
                  "support_mass_min": mass_min, "support_mass_max_dev": mass_dev}
        _save_row_series(work, args.arm_a, args.arm_b, index,
                         {"nll_a": a, "nll_b": b, "kl_ab": ab, "kl_ba": ba,
                          "top1": agree_arr, "max_dlogit": dlogit_arr})
        path = pair_record_path(work, args.arm_a, args.arm_b, index)
        write_json(path, record)
        if nonfinite:
            bad = 1
        print(f"w{index:02d} {args.arm_a} vs {args.arm_b}: PPL {record['ppl_a']:.6f} / {record['ppl_b']:.6f}, "
              f"dPPL {record['dppl_pct']:+.4f} %, KL {record['kl_ab']['mean']:.3e}/{record['kl_ba']['mean']:.3e}, "
              f"p99 {record['kl_ab']['p99']:.3e}, top-1 {record['top1']['pct']:.3f} % "
              f"(lower {record['top1']['wilson_lower']:.3f}), non-finite {nonfinite}, "
              f"final_norm {'identical' if record['final_norm_identical'] else 'differs'}")
    return bad


def _read_or_none(path):
    path = Path(path)
    return read_json(path) if path.is_file() else None


def _same_bytes(path_a, path_b) -> bool:
    """Byte identity of two dump files, compared in blocks so a 67 MB file is never held twice."""
    path_a, path_b = Path(path_a), Path(path_b)
    if not (path_a.is_file() and path_b.is_file()):
        return False
    if path_a.stat().st_size != path_b.stat().st_size:
        return False
    with path_a.open("rb") as fa, path_b.open("rb") as fb:
        while True:
            x, y = fa.read(1 << 20), fb.read(1 << 20)
            if x != y:
                return False
            if not x:
                return True


def _dppl(nll_a, nll_b) -> float:
    """(PPL_b - PPL_a)/PPL_a in percent, from the pooled mean NLLs and never from a mean of PPLs."""
    delta = float(np.asarray(nll_b, dtype=np.float64).mean() - np.asarray(nll_a, dtype=np.float64).mean())
    try:
        return 100.0 * (math.exp(delta) - 1.0)
    except OverflowError:
        return float("inf")


# ------------------------------------------------------------------ P0 precheck
def _read_top32(path) -> list:
    """logits_top32.txt: rank, id, logit, decoded piece per line (nc_main.cpp:1401-1406)."""
    path = Path(path)
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        try:
            rows.append({"rank": int(parts[0]), "id": int(parts[1]), "logit": float(parts[2]),
                         "piece": parts[3] if len(parts) > 3 else ""})
        except ValueError:
            continue
    return rows


def mode_precheck(args) -> int:
    """The P0 tier: the engine's own top-32 and last-row logits, both arms, before the head runs."""
    m = metrics()
    work = Path(args.work)
    manifest = load_manifest(work)
    windows = [w for w in manifest["windows"] if args.window is None or int(w["index"]) == int(args.window)]
    if not windows:
        raise SystemExit(f"--window {args.window} is not in the manifest")
    bad = 0
    for window in windows:
        index = window["index"]
        dir_a, dir_b = taps_dir(work, args.arm_a, index), taps_dir(work, args.arm_b, index)
        parsed_a = _read_top32(dir_a / "logits_top32.txt")
        parsed_b = _read_top32(dir_b / "logits_top32.txt")
        fin_a = _finiteness(dir_a / "final_norm.bin")
        fin_b = _finiteness(dir_b / "final_norm.bin")
        last_a = _last_logits(dir_a / "last_logits.bin")
        last_b = _last_logits(dir_b / "last_logits.bin")
        same_ids = [x["id"] for x in parsed_a] == [x["id"] for x in parsed_b]
        drift = max((abs(x["logit"] - y["logit"]) for x, y in zip(parsed_a, parsed_b)), default=0.0)
        last_drift = (float(np.abs(last_a - last_b).max())
                      if last_a is not None and last_b is not None and last_a.shape == last_b.shape else None)
        last_argmax = (int(np.argmax(last_a)) == int(np.argmax(last_b))
                       if last_a is not None and last_b is not None and last_a.shape == last_b.shape else None)
        ok = bool(parsed_a and parsed_b and same_ids and fin_a["finite"] and fin_b["finite"]
                  and drift <= args.top32_drift and (last_drift is None or last_drift <= args.last_logit_drift))
        record = {"schema": SCHEMA, "mode": "precheck", "created": now_iso(), "window": index,
                  "arm_a": args.arm_a, "arm_b": args.arm_b,
                  "top32": {"a_rows": len(parsed_a), "b_rows": len(parsed_b), "same_ids": same_ids,
                            "max_abs_dlogit": drift, "bar": args.top32_drift,
                            "a_top5": parsed_a[:5], "b_top5": parsed_b[:5]},
                  "last_logits": {"a_sha256": metrics().sha256_file(dir_a / "last_logits.bin")["sha256"],
                                  "b_sha256": metrics().sha256_file(dir_b / "last_logits.bin")["sha256"],
                                  "identical": _same_bytes(dir_a / "last_logits.bin",
                                                           dir_b / "last_logits.bin"),
                                  "max_abs_dlogit": last_drift, "bar": args.last_logit_drift,
                                  "same_argmax": last_argmax},
                  "final_norm": {"a": fin_a, "b": fin_b},
                  "ok": ok}
        write_json(precheck_path(work, args.arm_a, args.arm_b, index), record)
        if not ok:
            bad = 1
        print(f"w{index:02d} {args.arm_a} vs {args.arm_b}: top-32 ids {'same' if same_ids else 'DIFFERENT'}, "
              f"max dlogit {drift:.6g} (bar {args.top32_drift:g}), last logits "
              f"{'identical' if record['last_logits']['identical'] else f'dev {last_drift}'}, "
              f"final_norm non-finite a {fin_a['nonfinite']} b {fin_b['nonfinite']}, "
              f"{'PASS' if ok else 'FAIL'}")
    return bad


def _finiteness(path) -> dict:
    """A streaming finiteness scan of a float32 dump: no whole-file heap copy of 67 MB per read pass."""
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "exists": False, "finite": False, "values": 0, "nonfinite": None}
    values, bad, most = 0, 0, 0.0
    with path.open("rb") as fh:
        while True:
            block = fh.read(1 << 24)
            if not block:
                break
            arr = np.frombuffer(block[:len(block) // 4 * 4], dtype="<f4")
            values += int(arr.size)
            finite = np.isfinite(arr)
            if not finite.all():
                bad += int((~finite).sum())
            most = max(most, float(np.abs(arr[finite]).max(initial=0.0)) if arr.size else 0.0)
    return {"path": str(path), "exists": True, "values": values, "nonfinite": bad, "finite": bad == 0,
            "abs_max": most}


def _last_logits(path):
    path = Path(path)
    if not path.is_file():
        return None
    arr = np.fromfile(path, dtype="<f4")
    return arr if arr.size else None

# ------------------------------------------------------------------ the verdicts
def _windows_for(work, arm_a, arm_b, wanted=None) -> list:
    manifest = load_manifest(work)
    out = []
    for window in manifest["windows"]:
        if wanted is not None and int(window["index"]) not in wanted:
            continue
        path = pair_record_path(work, arm_a, arm_b, window["index"])
        if path.is_file():
            out.append((window["index"], read_json(path)))
    return out


def _bootstrap_series(work, arm_a, arm_b, extract, quantile=None) -> dict:
    """One statistic over the windows that exist, with the paired block bootstrap the design requires.

    The values come from the per-position series --kld writes beside each pair record, as
    pairs/<a>__vs__<b>/wNN.rows.npz (keys nll_a, nll_b, kl_ab, kl_ba, top1, max_dlogit); the pair JSON holds
    only the summaries.  So this is a read of the stored arrays, not a second head pass.
    """
    m = metrics()
    series = []
    for index, record in _windows_for(work, arm_a, arm_b):
        values = extract(record)
        if values is not None and np.asarray(values).size:
            series.append(np.asarray(values, dtype=np.float64))
    if not series:
        return {"missing": True}
    if quantile is None:
        return m.bootstrap_pooled_mean(series)
    return m.bootstrap_pooled_quantile(series, quantile)


def _row_series_path(work, arm_a, arm_b, index) -> Path:
    return pair_dir(work, arm_a, arm_b) / f"w{int(index):02d}.rows.npz"


def _save_row_series(work, arm_a, arm_b, index, arrays) -> None:
    """The per-position series beside the JSON, so --compare never needs a second head pass."""
    path = _row_series_path(work, arm_a, arm_b, index)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def _load_row_series(work, arm_a, arm_b, index):
    path = _row_series_path(work, arm_a, arm_b, index)
    if not path.is_file():
        return None
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def _floor_from_base(work, arms, base_pair=("base", "base_b")) -> dict:
    """The C0 floor: the same binary twice, and every N0 the substitution rule needs."""
    m = metrics()
    windows = _windows_for(work, *base_pair)
    if not windows:
        return {"available": False, "why": f"no {base_pair[0]} vs {base_pair[1]} pair records"}
    rows, nll_a, nll_b, per_window_dppls, kls, kls_rev, top1, same_bytes = 0, [], [], [], [], [], [], 0
    for _, record in windows:
        rows += int(record["rows"])
        # A pooled dPPL is a ratio of NLL sums, not a mean of per-window ratios: the design pools by summing NLLs
        # over a sum of tokens (section 3), and averaging ratios would weight a short window like a long one and
        # let one window's sign drag the floor.  The per-window ratios are kept beside it, for inspection only.
        nll_a.append(float(record["nll_sum_a"]))
        nll_b.append(float(record["nll_sum_b"]))
        per_window_dppls.append(100.0 * (record["ppl_b"] / record["ppl_a"] - 1.0))
        series = _load_row_series(work, *base_pair, record["window"])
        if series is not None:
            kls.append(series["kl_ab"])
            kls_rev.append(series["kl_ba"])
        top1.append(record["top1"]["pct"])
        same_bytes += int(bool(record.get("final_norm_identical")))
    pooled = np.concatenate(kls) if kls else np.zeros(0)
    pooled_rev = np.concatenate(kls_rev) if kls_rev else np.zeros(0)
    floor = {"available": True, "pair": list(base_pair), "windows": len(windows), "rows": rows,
             "dppl_pct": (100.0 * (float(np.sum(nll_b)) - float(np.sum(nll_a))) / float(np.sum(nll_a))
                          if nll_a else float("nan")),
             "dppl_pct_pooled_by": "ratio of NLL sums over all windows (design section 3 pooling)",
             "dppl_pct_per_window": per_window_dppls,
             "dppl_pct_mean_of_windows": float(np.mean(per_window_dppls)) if per_window_dppls else float("nan"),
             "kl_mean": float(pooled.mean()) if pooled.size else float("nan"),
             "kl_rev_mean": float(pooled_rev.mean()) if pooled_rev.size else float("nan"),
             "kl_p99": float(m.percentile(pooled, 99)) if pooled.size else float("nan"),
             "top1_pct": float(np.mean(top1)) if top1 else float("nan"),
             "identical_windows": same_bytes,
             "byte_identical": same_bytes == len(windows)}
    # A floor is the MAGNITUDE of the noise a repeat of one binary shows: a negative dPPL floor means the repeat
    # landed below the first run by that much, which is as much noise as a positive one, so 3 x N0 uses |N0|.
    floor["substitutions"] = {
        "dppl_pct": abs(floor["dppl_pct"]),
        "kl_mean": abs(floor["kl_mean"]),
        "kl_rev_mean": abs(floor["kl_rev_mean"]),
        "kl_p99": abs(floor["kl_p99"]),
        "top1_disagreement_pct": max(0.0, 100.0 - floor["top1_pct"]),
        "top1_sigma_pp": _sigma_pp(floor["top1_pct"], int(floor.get("rows") or 0)),
    }
    if floor["byte_identical"]:
        floor["note"] = "C0 shows byte identity: N0 = 0 exactly, the design's bars are used as written"
    else:
        floor["note"] = ("C0 shows a non-zero floor: every bar becomes max(bar, 3 x N0) and the substitution "
                         "is recorded with the number it replaced")
    return floor


def _sigma_pp(pct: float, n: int) -> float:
    """One binomial standard deviation of a percentage, in percentage points: the 3-sigma top-1 rule needs it."""
    p = max(0.0, min(1.0, float(pct) / 100.0))
    if n <= 0:
        return 0.0
    return 100.0 * math.sqrt(p * (1.0 - p) / n)


def _bars(arm_spec: dict, floor: dict, overrides: dict) -> dict:
    """The bar a verdict is judged against, after the floor-first substitution of design section 4."""
    name = arm_spec.get("bars") or "floor"
    base = dict(BARS.get(name) or BARS["floor"])
    base.update(overrides or {})
    bars = {"source": name, "provisional": TOP1_BAR_PROVISIONAL,
            "dppl_pct": base["dppl_pct"], "kl_mean": base["kl_mean"], "kl_p99": base["kl_p99"],
            "top1_pct": base["top1_pct"], "substituted": {}}
    if not floor.get("available"):
        return bars
    # The floor is applied to EVERY arm, control arms included: a control leg is the same binary as the other
    # control leg and shows the same floor, so a floor bar it cannot meet is INCONCLUSIVE, not a clean pass.
    subs = floor.get("substitutions") or {}
    for key in ("dppl_pct", "kl_mean", "kl_p99"):
        candidate = FLOOR_MULTIPLE * float(subs.get(key) or 0.0)
        if candidate > bars[key]:
            bars["substituted"][key] = {"from": bars[key], "to": candidate, "kind": "floor_widened",
                                       "why": f"max(bar, {FLOOR_MULTIPLE:g} x |N0|), |N0| = {subs.get(key)}"}
            bars[key] = candidate
    # Top-1 is a MIN-sense metric, so the floor widens DOWNWARD: T' = min(T, 100 - 3 x N0 disagreement).
    disagreement = FLOOR_MULTIPLE * float(subs.get("top1_disagreement_pct") or 0.0)
    widened = 100.0 - disagreement
    if widened < bars["top1_pct"]:
        bars["substituted"]["top1_pct"] = {
            "from": bars["top1_pct"], "to": widened, "kind": "floor_widened",
            "why": (f"min(bar, 100 - {FLOOR_MULTIPLE:g} x N0 top-1 disagreement); N0 disagreement = "
                    f"{subs.get('top1_disagreement_pct')} %")}
        bars["top1_pct"] = widened
    # The A2 top-1 bar is also held three sigma below what C0's self-agreement measured (design section 6).
    if name == "a2":
        sigma = float(subs.get("top1_sigma_pp") or 0.0)
        candidate = min(bars["top1_pct"], float(floor["top1_pct"]) - 3.0 * sigma)
        if candidate < bars["top1_pct"]:
            bars["substituted"]["top1_pct"] = {
                "from": bars["top1_pct"], "to": candidate, "kind": "a2_sigma",
                "why": f"min(bar, C0 top-1 {floor['top1_pct']:.4f} % - 3 sigma of {sigma:.4f} points)"}
            bars["top1_pct"] = candidate
    return bars


def _verdict(value, bar, one_sided="max") -> str:
    """PASS / FAIL / INCONCLUSIVE for one metric against its bar and interval."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "NOT MEASURED"
    lo, hi = bar.get("lo"), bar.get("hi")
    point = value["point"] if isinstance(value, dict) else float(value)
    ok = point <= bar["bar"] if one_sided == "max" else point >= bar["bar"]
    if lo is None or hi is None:
        return "PASS" if ok else "FAIL"
    straddles = (hi > bar["bar"]) if one_sided == "max" else (lo < bar["bar"])
    if ok and straddles:
        return "INCONCLUSIVE"
    return "PASS" if ok else "FAIL"


def mode_compare(args) -> int:
    """Steps C0 and the bar table: the floor, the substitution, and one verdict per arm and metric."""
    m = metrics()
    work = Path(args.work)
    manifest = load_manifest(work)
    arms = load_arms(args.arms_file)
    floor = _floor_from_base(work, arms, base_pair=(args.floor_a, args.floor_b))
    report = {"schema": SCHEMA, "mode": "compare", "created": now_iso(), "git": git_head(),
              "work": str(work), "manifest_created": manifest.get("created"),
              "corpus_sha256": manifest["corpus"]["sha256"],
              "regime": manifest["regime"], "floor": floor, "arms": {}, "bar_source": "design section 4",
              "head_note": "the host float32 head is COMMON to both arms of a pair; every absolute PPL is "
                           "engine trunk+norm with our head and is never a published figure"}
    counts = {"PASS": 0, "FAIL": 0, "INCONCLUSIVE": 0, "NOT MEASURED": 0}
    for arm in args.arms or []:
        if arm not in arms:
            raise SystemExit(f"unknown arm {arm!r} for --arms; known: {', '.join(sorted(arms))}")
        spec = arms[arm]
        pair = (args.base_arm, arm)
        bars = _bars(spec, floor, args.bar_overrides or {})
        windows = _windows_for(work, *pair)
        per_metric = {}
        if not windows:
            report["arms"][arm] = {"windows": 0, "verdict": "NOT MEASURED",
                                   "why": f"no {args.base_arm} vs {arm} pair records under {work}"}
            counts["NOT MEASURED"] += 1
            continue
        kl_mean = _bootstrap_series(work, *pair, lambda r: _series(work, pair, r, "kl_ab"))
        kl_rev = _bootstrap_series(work, *pair, lambda r: _series(work, pair, r, "kl_ba"))
        kl_p99 = _bootstrap_series(work, *pair, lambda r: _series(work, pair, r, "kl_ab"), quantile=99.0)
        dppl = _dppl_bootstrap(work, *pair)
        rows_total = sum(int(r["rows"]) for _, r in windows)
        top1_count = sum(int(r["top1"]["count"]) for _, r in windows)
        lo, hi = m.wilson(top1_count, rows_total)
        nonfinite = sum(int(r.get("nonfinite_rows") or 0) for _, r in windows)
        pre = [x for x in (_read_or_none(precheck_path(work, args.base_arm, arm, i))
                           for i, _ in windows) if x]
        pre_ok = bool(pre) and all(bool(x.get("ok")) for x in pre)
        subs = bars.get("substituted") or {}
        per_metric["dppl_pct"] = _judge(dppl, bars["dppl_pct"], "max", substitution=subs.get("dppl_pct"))
        per_metric["kl_mean"] = _judge(kl_mean, bars["kl_mean"], "max", substitution=subs.get("kl_mean"))
        per_metric["kl_rev_mean"] = _judge(kl_rev, bars["kl_mean"], "max", substitution=subs.get("kl_mean"))
        per_metric["kl_p99"] = _judge(kl_p99, bars["kl_p99"], "max", substitution=subs.get("kl_p99"))
        per_metric["top1_pct"] = _judge({"point": 100.0 * top1_count / rows_total, "lo": 100.0 * lo,
                                         "hi": 100.0 * hi}, bars["top1_pct"], "min", lower_bound=True,
                                        substitution=subs.get("top1_pct"))
        per_metric["nan"] = {"verdict": "PASS" if nonfinite == 0 else "FAIL", "value": nonfinite,
                             "bar": 0, "detail": "NaN/Inf rows across both arms of every window"}
        evidence = _arm_evidence(work, arm, windows, arms[arm])
        per_metric["arm_live"] = evidence
        pre_metric = {"verdict": "PASS" if pre_ok else ("FAIL" if pre else "NOT MEASURED"),
                      "windows": len(pre), "detail": "P0 top-32 ids, drift and finiteness"}
        per_metric["precheck"] = pre_metric
        arm_verdicts = [v["verdict"] for v in per_metric.values()]
        if "FAIL" in arm_verdicts:
            overall = "FAIL"
        elif "NOT MEASURED" in arm_verdicts:
            overall = "NOT MEASURED"
        elif "INCONCLUSIVE" in arm_verdicts:
            overall = "INCONCLUSIVE"
        else:
            overall = "PASS"
        counts[overall] += 1
        report["arms"][arm] = {"windows": len(windows), "rows": rows_total, "bars": bars,
                               "metrics": per_metric, "verdict": overall,
                               "p1_vs_p2": _p1_vs_p2(args, work, arm, bars)}
    report["counts"] = counts
    path = Path(args.out) if args.out else work / "compare.json"
    write_json(path, report)
    _print_compare(report)
    print(f"report: {path}")
    if counts["FAIL"]:
        return 1
    if args.strict and (counts["INCONCLUSIVE"] or counts["NOT MEASURED"]):
        return 1
    return 0


def _series(work, pair, record, key):
    """The stored per-position series of one window, or None when --kld did not write it."""
    data = _load_row_series(work, pair[0], pair[1], record["window"])
    return data.get(key) if data else None


def _dppl_bootstrap(work, arm_a, arm_b) -> dict:
    m = metrics()
    series = []
    for index, record in _windows_for(work, arm_a, arm_b):
        data = _load_row_series(work, arm_a, arm_b, index)
        if data is None:
            return {"missing": True}
        series.append((data["nll_a"], data["nll_b"]))
    if not series:
        return {"missing": True}
    boot = m.bootstrap_pooled_dppl([x[0] for x in series], [x[1] for x in series], iters=2000, seed=7)
    return {"point": boot["point_pct"], "lo": boot["lo_pct"], "hi": boot["hi_pct"],
            "windows": boot["windows"], "iters": boot["iters"], "seed": boot["seed"]}


def _judge(stats, bar, sense, lower_bound=False, substitution=None) -> dict:
    """One metric against its bar. The top-1 gate uses the Wilson LOWER bound, the rest the point.

    A bar the noise floor widened (kind "floor_widened") cannot certify an arm: a value that clears it is
    INCONCLUSIVE, because the floor itself meets it every time (design section 4). A value that misses the
    widened bar is still FAIL, and the A2 three-sigma tightening (kind "a2_sigma") is a real bar, so a clear
    on it stays PASS.
    """
    if stats is None or stats.get("missing"):
        return {"verdict": "NOT MEASURED", "bar": bar, "detail": "no per-position series on disk"}
    point = stats["point"]
    lo, hi = stats.get("lo"), stats.get("hi")
    judged = lo if lower_bound else point
    if judged is None:
        return {"verdict": "NOT MEASURED", "bar": bar, "detail": "no interval for this metric"}
    ok = judged <= bar if sense == "max" else judged >= bar
    if ok:
        verdict = "PASS"
        if hi is not None and ((sense == "max" and hi > bar) or (sense == "min" and lo < bar)):
            verdict = "INCONCLUSIVE"
    elif lower_bound and point is not None and (point <= bar if sense == "max" else point >= bar):
        # The point clears the bar and the lower bound does not: the sample cannot decide, it has not failed.
        # The design's own trim floor exists for exactly this case (section 4, "too wide to decide").
        verdict = "INCONCLUSIVE"
    else:
        verdict = "FAIL"
    detail = (f"bar {'<=' if sense == 'max' else '>='} {bar:g}, judged on the "
              f"{'Wilson lower bound' if lower_bound else 'point estimate'}")
    if verdict == "PASS" and (substitution or {}).get("kind") == "floor_widened":
        verdict = "INCONCLUSIVE"
        detail += (f"; bar widened by the C0 floor ({substitution['from']:g} -> {substitution['to']:g}), so a "
                   f"clear does not certify the arm")
    return {"verdict": verdict, "point": point, "lo": lo, "hi": hi, "bar": bar, "sense": sense,
            "judged": judged, "substitution": substitution, "detail": detail}


def _evidence_patterns(spec) -> list:
    """One arm's evidence patterns in the (regex, minimum) shape scan_evidence reports them in."""
    patterns = list((spec or {}).get("evidence") or ())
    if len(patterns) == 1 and isinstance(patterns[0], dict) and "all" in patterns[0]:
        patterns = list(patterns[0]["all"])
    return [(str(spec[0] if isinstance(spec, (tuple, list)) else spec),
             int(spec[1] if isinstance(spec, (tuple, list)) else 1)) for spec in patterns]


def _evidence_changed(record, spec) -> bool:
    """True when the arm's current pattern is not the one the leg's stored evidence was judged with."""
    if not _evidence_patterns(spec):
        return False
    stored = [((item or {}).get("pattern"), int((item or {}).get("min") or 1))
              for item in (((record.get("evidence") or {}).get("patterns")) or [])]
    return stored != _evidence_patterns(spec)


def _read_log(path):
    """A leg's stderr log, resolved against the repository root; None when it is not on disk."""
    if not path:
        return None
    log = Path(path)
    if not log.is_absolute():
        log = ROOT / log
    try:
        return log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _arm_evidence(work, arm, windows, spec=None) -> dict:
    """Is the arm actually live in the legs that were run? A vacuous gate is NOT MEASURED, not PASS."""
    records = [_read_or_none(run_record_path(work, arm, index)) for index, _ in windows]
    records = [r for r in records if r]
    if not records:
        return {"verdict": "NOT MEASURED", "detail": "no run records: nothing proves the arm was live"}
    if not (spec or {}).get("evidence") and not (spec or {}).get("env"):
        # A control arm has no switch to prove, but its records still have to BE records of a completed leg: a
        # leg that exited non-zero or wrote a short final_norm.bin produced nothing this gate can score, and
        # calling that PASS would certify an empty run.
        broken = []
        for r in records:
            fn = r.get("final_norm") or {}
            want = ((r.get("geometry") or {}).get("tokens") or 0)
            if int(r.get("exit_code") if r.get("exit_code") is not None else -1) != 0:
                broken.append(f"w{int(r.get('window')):02d} exited {r.get('exit_code')}"
                              + (" (timeout)" if r.get("timed_out") else ""))
            elif not fn.get("bytes"):
                broken.append(f"w{int(r.get('window')):02d} wrote no final_norm.bin")
            elif r.get("dumped_rows_match") is not True:
                # dumped_rows_match is the leg's own statement that the dump held exactly the window's rows; a
                # short dump (a truncated write, a wrong --hidden) is not a leg this gate can score.
                broken.append(f"w{int(r.get('window')):02d} dumped "
                              f"{r.get('final_norm_rows')} rows for {want} tokens")
        if broken:
            return {"verdict": "NOT MEASURED",
                    "detail": "control arm record(s) are not a completed leg: " + "; ".join(broken)}
        return {"verdict": "PASS",
                "detail": f"the control arm carries no switch to prove, and all {len(records)} leg records "
                          f"are complete legs (exit 0, full final_norm, rows match the window)"}
    live, rescanned = [], []
    for r in records:
        stored = bool(r.get("evidence_live"))
        # A stored verdict is only a verdict about the pattern that was current when the leg ran. When the arm's
        # pattern has been corrected since, the leg's own log is the evidence, not the stale boolean.
        if _evidence_changed(r, spec):
            text = _read_log(r.get("log"))
            if text is not None:
                stored = bool(scan_evidence(text, spec["evidence"])["live"])
                rescanned.append(f"w{int(r.get('window')):02d}")
        live.append(stored)
    mentions = {}
    for r in records:
        mentions.update(r.get("binary_mentions_env") or {})
    note = (f"; re-scanned {', '.join(rescanned)} with the arm's current pattern, because the record was "
            f"written with an older one" if rescanned else "")
    if all(live):
        shown = [f"{k}: {'in binary' if v else 'ABSENT from binary'}" for k, v in mentions.items()]
        return {"verdict": "PASS", "detail": "every leg's log carries the arm's evidence pattern"
                + (f" ({'; '.join(shown)})" if shown else "") + note}
    if not any(live):
        shown = [f"{k} {'in binary' if v else 'ABSENT from binary'}" for k, v in mentions.items()]
        return {"verdict": "NOT MEASURED",
                "detail": "no leg's log carries the arm's evidence pattern, so the arm may not have run"
                          + (f" ({'; '.join(shown)})" if shown else "") + note}
    return {"verdict": "INCONCLUSIVE",
            "detail": f"{sum(live)} of {len(live)} legs carry the evidence pattern" + note}


def _p1_vs_p2(args, work, arm, bars) -> dict:
    """P1 against P2 on the same arm: two instruments, one number (design section 3)."""
    p2 = Path(args.p2_dir) / arm / "compare.json" if args.p2_dir else None
    if p2 is None or not p2.is_file():
        return {"verdict": "NOT MEASURED", "detail": "no P2 compare record: the confirmation tier did not run"}
    record = read_json(p2)
    base = record.get("ref_metrics", {}).get("ppl")
    run = record.get("run_metrics", {}).get("ppl")
    if not (base and run):
        return {"verdict": "NOT MEASURED", "detail": f"{p2} carries no PPL pair"}
    delta = 100.0 * (run - base) / base
    ok = abs(delta) <= args.p2_dppl
    return {"verdict": "PASS" if ok else "FAIL", "p1_ppl": run, "p2_ppl": base, "delta_pct": delta,
            "bar_pct": args.p2_dppl, "path": str(p2),
            "detail": f"P1 and P2 PPL of {arm} differ by {delta:+.3f} % (bar |delta| <= {args.p2_dppl:g} %)"}


def _print_compare(report) -> None:
    floor = report["floor"]
    print("=== C0 floor (same binary twice) ===")
    if floor.get("available"):
        print(f"{floor['pair'][0]} vs {floor['pair'][1]}: {floor['windows']} windows, {floor['rows']} rows, "
              f"dPPL {floor['dppl_pct']:+.4f} %, KL {floor['kl_mean']:.3e} / rev {floor['kl_rev_mean']:.3e}, "
              f"p99 {floor['kl_p99']:.3e}, top-1 {floor['top1_pct']:.3f} %, "
              f"byte identical {floor['identical_windows']}/{floor['windows']}")
        print(f"N0 note: {floor['note']}")
    else:
        print(f"C0 NOT MEASURED: {floor.get('why')}")
    print("=== arms ===")
    print(f"{'arm':<8}{'metric':<14}{'value':>14}{'bar':>12}  verdict")
    for arm, block in report["arms"].items():
        if not block.get("metrics"):
            print(f"{arm:<8}{'-':<14}{'-':>14}{'-':>12}  {block.get('verdict')}: {block.get('why')}")
            continue
        for name, metric in block["metrics"].items():
            if name in ("arm_live", "precheck"):
                print(f"{arm:<8}{name:<14}{metric.get('verdict'):>14}{'':>12}  {metric.get('detail', '')}")
                continue
            point = metric.get("point", metric.get("value"))
            bar = metric.get("bar")
            shown = f"{point:.6g}" if isinstance(point, (int, float)) else str(point)
            bar_shown = f"{bar:g}" if isinstance(bar, (int, float)) else str(bar)
            print(f"{arm:<8}{name:<14}{shown:>14}{bar_shown:>12}  {metric['verdict']}")
        print(f"{arm:<8}{'P1-vs-P2':<14}{'':>14}{'':>12}  {block['p1_vs_p2']['verdict']}: "
              f"{block['p1_vs_p2']['detail']}")
        print(f"{arm:<8}{'OVERALL':<14}{'':>14}{'':>12}  {block['verdict']}")
    print(f"counts: {report['counts']}")

# ------------------------------------------------------------------ P3, the functional tier
# The item sets are fixed here and sha-pinned in the record: an item that is edited changes the set's digest,
# so a later report cannot silently compare against a different question list.
QA_ITEMS = (
    ("What is the capital of France?", "paris"),
    ("What is the capital of Japan?", "tokyo"),
    ("What is the capital of Australia?", "canberra"),
    ("What is the capital of Canada?", "ottawa"),
    ("Which planet is known as the Red Planet?", "mars"),
    ("Which gas do plants absorb from the air?", "carbon dioxide"),
    ("How many days are in a leap year?", "366"),
    ("What is the chemical symbol for gold?", "au"),
    ("What is the largest ocean on Earth?", "pacific"),
    ("Which language has the most native speakers?", "mandarin"),
    ("Who wrote the play Hamlet?", "shakespeare"),
    ("In which year did the Second World War end?", "1945"),
    ("What is the tallest mountain above sea level?", "everest"),
    ("What is the smallest prime number?", "2"),
    ("What does a thermometer measure?", "temperature"),
    ("How many sides does a hexagon have?", "6"),
    ("What is the boiling point of water at sea level in Celsius?", "100"),
    ("Which continent is the Sahara in?", "africa"),
    ("What is the currency of Japan?", "yen"),
    ("What is the hardest natural substance?", "diamond"),
    ("What is 17 plus 26?", "43"),
    ("What is 144 divided by 12?", "12"),
    ("What is 9 times 7?", "63"),
    ("What is 250 minus 87?", "163"),
    ("What is 15 percent of 200?", "30"),
    ("What is the square root of 169?", "13"),
    ("What is 8 cubed?", "512"),
    ("What is 3 quarters plus 1 half, as a fraction?", "5/4"),
    ("What is 1000 divided by 8?", "125"),
    ("If a train travels 60 kilometres per hour for 3 hours, how far does it go in kilometres?", "180"),
    ("What is 7 factorial?", "5040"),
    ("What is the sum of the first ten positive integers?", "55"),
    ("What is 2 to the power of 10?", "1024"),
    ("What is 45 percent as a fraction in lowest terms?", "9/20"),
    ("How many minutes are in two and a half hours?", "150"),
    ("What is 13 squared?", "169"),
    ("What is 60 percent of 45?", "27"),
    ("What is 100 minus 37?", "63"),
    ("What is 6 plus 7 times 8?", "62"),
    ("What is 999 divided by 3?", "333"),
)

REASONING_ITEMS = (
    ("A shop sells pens at 3 for 10 euros. Ana buys 7 pens and pays with a 50 euro note. "
     "How much change does she get, in euros?", "16.67"),
    ("Tom is twice as old as his sister. In four years the sum of their ages will be 29. "
     "How old is Tom now?", "14"),
    ("A tank fills in 6 hours with pipe A and in 3 hours with pipe B. With both open, "
     "how many hours does it take? Give the number to two decimals.", "2.00"),
    ("Three boxes hold 12, 17 and 25 marbles. I move 4 marbles from the fullest box to the emptiest. "
     "What is the difference between the fullest and the emptiest box now?", "5"),
    ("A sequence starts 2, 6, 12, 20, 30. What is its eighth term?", "72"),
    ("A rectangle has a perimeter of 34 and a length 5 more than its width. What is its area?", "66"),
    ("I have 5 red, 3 blue and 2 green balls. I draw two without replacement. "
     "What is the probability both are red, as a fraction in lowest terms?", "2/9"),
    ("A worker earns 18 per hour for the first 8 hours and 27 per hour after that. "
     "She works 11 hours. What does she earn in total?", "225"),
)

AGREEMENT_PROMPTS = (
    "List the first five prime numbers, separated by commas.",
    "Write one sentence about the sea.",
    "Name three colours.",
    "Finish this sentence in as few words as possible: The mountain was",
    "What is 23 times 4?",
    "Give the plural of 'mouse'.",
    "Write the word 'hello' in French.",
    "Name two metals.",
    "Continue the sentence with at most ten words: The old bridge",
    "What is the day after Wednesday?",
    "Write a single word that means 'very large'.",
    "List the vowels in alphabetical order.",
    "What is 100 minus 45?",
    "Name one country that borders France.",
    "Write a short four-word sentence about rain.",
    "What comes next: red, orange, yellow, ?",
)

# The W2 throwaway: a fresh, non-repeated prompt of its own, so the next scored item starts at cached_tokens 0.
THROWAWAY_PROMPT = "Reply with the single word 'ready' and nothing else."
QA_PROMPT = ("Answer with the answer only, no explanation and no sentence: {q}")
REASONING_PROMPT = ("Work out the answer. End your reply with the line 'ANSWER: <value>' and nothing after it.\n\n{q}")
AGREEMENT_PROMPT = "{q}"


def _items_digest() -> str:
    """One digest over all three fixed item sets, recorded so a later set is never silently substituted."""
    payload = json.dumps({"qa": QA_ITEMS, "reasoning": REASONING_ITEMS, "agreement": AGREEMENT_PROMPTS},
                         sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _normalise(text: str) -> str:
    """Lowercase, unify whitespace, drop punctuation and thousands separators: the documented normalisation."""
    text = (text or "").lower().replace(",", "").replace("\u2019", "'")
    text = re.sub(r"[^\w\s./%+-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _contains(answer: str, expected: str) -> bool:
    """Whether the expected short answer is present as a whole token sequence after normalisation."""
    hay, needle = _normalise(answer), _normalise(expected)
    if not needle:
        return False
    return needle in hay


def _similarity(answer: str, expected: str) -> float:
    """difflib ratio on the normalised strings: the free-form half's score, 0..1."""
    import difflib
    return float(difflib.SequenceMatcher(None, _normalise(answer), _normalise(expected)).ratio())


def _post(url: str, key: str, prompt: str, *, max_tokens: int, timeout: float, seed: int = 1,
          reasoning: bool = False) -> dict:
    """One chat completion, greedy, thinking off; returns the text and the usage the gate records."""
    body = {"model": "strata", "max_tokens": max_tokens, "temperature": 0, "seed": seed, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "none"},
            "messages": [{"role": "user", "content": prompt}]}
    if reasoning:
        body["reasoning_effort"] = "none"
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode("utf-8"), headers=headers)
    started = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as response:
        payload = json.loads(response.read())
    usage = payload.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    text = (payload.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    return {"text": text, "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": details.get("cached_tokens"), "wall_s": round(time.time() - started, 3),
            "request_sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest(),
            "answer_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def _warm(url: str, key: str, timeout: float) -> dict:
    """The throwaway request between scored items: it takes the cache hit so the next item starts clean."""
    return _post(url, key, THROWAWAY_PROMPT, max_tokens=8, timeout=timeout)


def mode_functional(args) -> int:
    """P3 against a running server on the trial port: recall, short QA, reasoning, greedy agreement."""
    work = Path(args.work)
    manifest = load_manifest(work)
    arms = load_arms(args.arms_file)
    arm = args.arm
    if arm not in arms:
        raise SystemExit(f"unknown arm {arm!r}; known: {', '.join(sorted(arms))}")
    url, key, timeout = args.url, args.api_key or "", args.timeout
    record = {"schema": SCHEMA, "mode": "functional", "created": now_iso(), "arm": arm,
              "arm_env": arms[arm].get("env") or {}, "url": url,
              "items_digest": _items_digest(),
              "manifest_created": manifest.get("created"), "corpus_sha256": manifest["corpus"]["sha256"],
              "throwaway_prompt_sha256": hashlib.sha256(THROWAWAY_PROMPT.encode()).hexdigest(),
              "caveat": "the engine exposes no tokenizer endpoint and no logprobs, so F4 agreement is measured "
                        "on the reply TEXT (sha256 and common-prefix fraction), not on token ids"}
    # cache_seen keeps every item; a missing cached_tokens is its own state, never "clean": the engine emits
    # usage.prompt_tokens_details.cached_tokens unconditionally (nc_http_server.hpp:1321, cache_n), and the
    # Python server emits it too (serve/server.py:7481), so an absent field means the reply did not come from
    # the server this gate thinks it is measuring.
    cache_seen, cache_states = [], {"zero": 0, "nonzero": 0, "missing": 0}

    def scored(label, prompt, **kw):
        throw = _warm(url, key, timeout)
        out = _post(url, key, prompt, timeout=timeout, **kw)
        cached = out.get("cached_tokens")
        state = "missing" if cached is None else ("zero" if cached == 0 else "nonzero")
        cache_states[state] += 1
        cache_seen.append({"item": label, "throwaway_cached": throw.get("cached_tokens"), "cached": cached,
                           "state": state})
        out["item"] = label
        out["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
        return out

    if not args.skip_needle:
        needle_out = Path(work) / "functional" / f"needle_{arm}.json"
        needle_out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(NEEDLE_PATH), "--url", url, "--lengths", args.needle_lengths,
               "--depths", args.needle_depths, "--out", str(needle_out), "--timeout", str(int(timeout))]
        if key:
            cmd += ["--api-key", key]
        print(f"needle: {' '.join(cmd)}")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.needle_timeout)
        rows = read_json(needle_out) if needle_out.is_file() else []
        done = [r for r in rows if "found" in r]
        record["needle"] = {"cmd": cmd, "exit_code": proc.returncode, "file": str(needle_out),
                            "items": len(done), "found": sum(1 for r in done if r["found"]),
                            "rows": rows, "stdout_tail": proc.stdout[-2000:],
                            "stderr_tail": proc.stderr[-1000:]}
        print(f"needle: {record['needle']['found']}/{record['needle']['items']} found (exit {proc.returncode})")

    repeats = max(1, int(args.repeats))
    qa = []
    for index, (question, expected) in enumerate(QA_ITEMS):
        out = scored(f"qa{index:02d}", QA_PROMPT.format(q=question), max_tokens=args.qa_tokens)
        qa.append({"item": index, "question": question, "expected": expected, "reply": out["text"][:400],
                   "exact": _contains(out["text"], expected), "similarity": _similarity(out["text"], expected),
                   "answer_sha256": out["answer_sha256"], "cached_tokens": out.get("cached_tokens"),
                   "wall_s": out["wall_s"]})
        print(f"qa{index:02d}: {'ok ' if qa[-1]['exact'] else 'MISS'} {qa[-1]['reply'].strip()[:60]!r}")
    record["qa"] = {"items": len(qa), "exact": sum(1 for x in qa if x["exact"]),
                    "mean_similarity": float(np.mean([x["similarity"] for x in qa])) if qa else 0.0,
                    "rows": qa}

    reasoning = []
    for index, (question, expected) in enumerate(REASONING_ITEMS):
        out = scored(f"reason{index:02d}", REASONING_PROMPT.format(q=question), max_tokens=args.reasoning_tokens,
                     reasoning=True)
        answer_line = ""
        for line in reversed(out["text"].splitlines()):
            if _normalise(line).startswith("answer:"):
                answer_line = line.split(":", 1)[1].strip()
                break
        correct = _contains(answer_line or out["text"], expected)
        reasoning.append({"item": index, "question": question, "expected": expected,
                          "reply": out["text"][:1200], "answer_line": answer_line, "correct": correct,
                          "answer_sha256": out["answer_sha256"], "cached_tokens": out.get("cached_tokens"),
                          "wall_s": out["wall_s"]})
        print(f"reason{index:02d}: {'ok ' if correct else 'MISS'} answer {answer_line!r}")
    record["reasoning"] = {"items": len(reasoning), "correct": sum(1 for x in reasoning if x["correct"]),
                           "rows": reasoning}

    agreement = []
    for index, prompt in enumerate(AGREEMENT_PROMPTS):
        runs = [scored(f"agree{index:02d}_r{rep}", AGREEMENT_PROMPT.format(q=prompt),
                       max_tokens=args.agreement_tokens) for rep in range(repeats)]
        agreement.append({"item": index, "prompt": prompt,
                          "answers": [r["text"][:600] for r in runs],
                          "answer_sha256": [r["answer_sha256"] for r in runs],
                          "cached_tokens": [r.get("cached_tokens") for r in runs],
                          "wall_s": [r["wall_s"] for r in runs],
                          "prefix_fraction": [_prefix_fraction(runs[0]["text"], r["text"]) for r in runs[1:]]})
        print(f"agree{index:02d}: {len(set(agreement[-1]['answer_sha256']))} distinct of {len(runs)} runs")
    record["agreement"] = {"prompts": len(agreement), "repeats": repeats, "rows": agreement,
                           "r0": _self_agreement(agreement, repeats)}
    record["cache_check"] = {"states": dict(cache_states), "items": cache_seen,
                             "items_checked": len(cache_seen),
                             "throwaway_cached_states": _throwaway_states(cache_seen)}
    record["pass"] = _functional_pass(record, Path(work), arm)
    path = Path(args.out) if args.out else functional_path(work, arm)
    write_json(path, record)
    print(f"needle {record.get('needle', {}).get('found')}/{record.get('needle', {}).get('items')}, "
          f"qa {record['qa']['exact']}/{record['qa']['items']}, "
          f"reasoning {record['reasoning']['correct']}/{record['reasoning']['items']}, "
          f"R0 {record['agreement']['r0'].get('min_pair_pct')} %, cached_tokens {cache_states}")
    for name, item in record["pass"].items():
        print(f"P3 {name}: {item['verdict']} {item['detail']}")
    print(f"record: {path}")
    return 0 if all(v["verdict"] in ("PASS", "NOT MEASURED") for v in record["pass"].values()) else 1


def _prefix_fraction(a: str, b: str) -> float:
    """Common character prefix over the shorter reply: the token-agreement proxy when no ids are exposed."""
    if not a or not b:
        return 0.0
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i / limit


def _self_agreement(agreement, repeats) -> dict:
    """R0: how often the base arm agrees with itself, pair by pair, and the Wilson bound of the worst pair."""
    m = metrics()
    if repeats < 2:
        return {"available": False, "why": "one repeat: self-agreement needs at least two"}
    per_pair = {}
    for left in range(repeats - 1):
        for right in range(left + 1, repeats):
            same = sum(1 for row in agreement
                       if row["answer_sha256"][left] == row["answer_sha256"][right])
            per_pair[f"{left}_{right}"] = {"same": same, "prompts": len(agreement),
                                           "pct": 100.0 * same / max(1, len(agreement))}
    worst = min(per_pair.items(), key=lambda kv: (kv[1]["pct"], kv[0]))
    lo, hi = m.wilson(worst[1]["same"], worst[1]["prompts"])
    return {"available": True, "pairs": per_pair, "min_pair": worst[0],
            "min_pair_pct": worst[1]["pct"], "min_pair_wilson_lower": 100.0 * lo,
            "min_pair_wilson_upper": 100.0 * hi}


def _functional_pass(record, work, arm) -> dict:
    """The four P3 sets, judged against the base arm's record when one exists."""
    base_path = functional_path(work, "base")
    base = read_json(base_path) if (arm != "base" and base_path.is_file()) else None
    out = {}
    needle = record.get("needle")
    if needle and needle.get("items"):
        missed = []
        if base and base.get("needle"):
            base_found = {(r["length"], r["depth"]) for r in base["needle"].get("rows") or []
                          if r.get("found")}
            mine = {(r["length"], r["depth"]) for r in needle.get("rows") or [] if r.get("found")}
            missed = sorted(base_found - mine)
        ok = needle["found"] == needle["items"] and not missed
        out["F1"] = {"verdict": "PASS" if ok else "FAIL",
                     "detail": f"{needle['found']}/{needle['items']} found"
                               + (f", missed {len(missed)} base finds" if missed else "")}
    else:
        out["F1"] = {"verdict": "NOT MEASURED", "detail": "the needle set did not run"}
    qa = record["qa"]
    if base:
        exact_gap = qa["exact"] - base["qa"]["exact"]
        ratio = qa["mean_similarity"] / base["qa"]["mean_similarity"] if base["qa"]["mean_similarity"] else 0.0
        ok = exact_gap >= -2 and ratio >= 0.97
        out["F2"] = {"verdict": "PASS" if ok else "FAIL",
                     "detail": f"exact {qa['exact']}/{qa['items']} against base {base['qa']['exact']}"
                               f"/{base['qa']['items']} (gap {exact_gap:+d}, bar >= -2), similarity ratio "
                               f"{ratio:.3f} (bar >= 0.97)"}
    else:
        out["F2"] = {"verdict": "NOT MEASURED",
                     "detail": f"exact {qa['exact']}/{qa['items']}, similarity "
                               f"{qa['mean_similarity']:.3f}; no base record at {base_path} to judge against"}
    reasoning = record["reasoning"]
    if base:
        if base["reasoning"]["correct"] == base["reasoning"]["items"]:
            ok = reasoning["correct"] == reasoning["items"]
            detail = (f"base was all correct, arm {reasoning['correct']}/{reasoning['items']} "
                      f"(bar: all correct)")
        else:
            ok = reasoning["correct"] >= base["reasoning"]["correct"]
            detail = (f"base {base['reasoning']['correct']}/{base['reasoning']['items']}, arm "
                      f"{reasoning['correct']}/{reasoning['items']} (bar: no new wrong answers)")
        out["F3"] = {"verdict": "PASS" if ok else "FAIL", "detail": detail}
    else:
        out["F3"] = {"verdict": "NOT MEASURED",
                     "detail": f"{reasoning['correct']}/{reasoning['items']} correct; no base record to judge"}
    r0 = record["agreement"].get("r0") or {}
    if not r0.get("available"):
        out["F4"] = {"verdict": "NOT MEASURED",
                     "detail": f"self-agreement needs --repeats >= 2, this run used {record['agreement']['repeats']}"}
    elif arm == "base":
        out["F4"] = {"verdict": "REPORT", "r0": r0,
                     "detail": f"base self-agreement R0 = {r0['min_pair_pct']:.2f} % "
                               f"(worst pair {r0['min_pair']}, Wilson lower {r0['min_pair_wilson_lower']:.2f} %)"}
    elif base and (base.get("agreement", {}).get("r0") or {}).get("available"):
        base_r0 = base["agreement"]["r0"]
        same = 0
        total = 0
        for mine_row, base_row in zip(record["agreement"]["rows"], base["agreement"]["rows"]):
            for sha in mine_row["answer_sha256"]:
                total += 1
                same += int(sha in base_row["answer_sha256"])
        pct = 100.0 * same / max(1, total)
        lower_ok = pct >= base_r0["min_pair_wilson_lower"] - 2.0
        floor_ok = pct >= base_r0["min_pair_pct"]
        ok = floor_ok and lower_ok
        out["F4"] = {"verdict": "PASS" if ok else "FAIL", "agreement_pct": pct, "r0_pct": base_r0["min_pair_pct"],
                     "detail": f"agreement with base {pct:.2f} % (bar >= R0 {base_r0['min_pair_pct']:.2f} % "
                               f"and >= R0 lower bound - 2 points "
                               f"{base_r0['min_pair_wilson_lower'] - 2.0:.2f} %)"}
    else:
        out["F4"] = {"verdict": "NOT MEASURED", "detail": f"no base functional record at {base_path}"}
    # F5: cached_tokens must be PRESENT and 0 on every scored item.  A missing field is not clean: both servers
    # emit it unconditionally, so its absence means the reply did not come from the engine this gate measures,
    # and a missing field cannot prove the throwaway defeated prefix reuse.
    states = (record.get("cache_check") or {}).get("states") or {}
    missing, nonzero = int(states.get("missing") or 0), int(states.get("nonzero") or 0)
    checked = int((record.get("cache_check") or {}).get("items_checked") or 0)
    if checked == 0:
        out["F5"] = {"verdict": "NOT MEASURED", "detail": "no scored item carried a usage block"}
    elif missing:
        out["F5"] = {"verdict": "NOT MEASURED",
                     "detail": f"{missing} of {checked} items came back without usage.prompt_tokens_details."
                               f"cached_tokens at all; both servers emit it unconditionally, so those replies "
                               f"were not the engine's usage block and prefix reuse is unproven"}
    elif nonzero:
        out["F5"] = {"verdict": "FAIL",
                     "detail": f"{nonzero} of {checked} items came back with a non-zero cached_tokens: the "
                               f"throwaway did not defeat prefix reuse"}
    else:
        out["F5"] = {"verdict": "PASS",
                     "detail": f"cached_tokens was present and 0 on all {checked} scored items"}
    return out


def _throwaway_states(cache_seen) -> dict:
    """What the throwaway requests themselves reported; report only, the scored items are what F5 gates."""
    states = {"zero": 0, "nonzero": 0, "missing": 0}
    for item in cache_seen:
        cached = item.get("throwaway_cached")
        states["missing" if cached is None else ("zero" if cached == 0 else "nonzero")] += 1
    return states

# ------------------------------------------------------------------ selftest
def mode_selftest(args) -> int:
    """The synthetic run of the whole scoring path, with the identities a correct implementation must hold.

    Checks, all of them exact or bounded by the float64 arithmetic itself:
      1. two identical hidden states give dPPL 0.0 %, KL 0 in both directions and top-1 agreement 100 %
      2. the head is deterministic: the same hidden rows twice give byte-identical logits
      3. a known perturbed row produces a NEGATIVE KL(A||A) of zero and a POSITIVE KL for a real change
      4. NLL of the argmax target equals the logsumexp minus the max, to float64 precision
      5. bits per byte equals sum NLL / ln2 / sum(len bytes)
      6. the block bootstrap of an identical pair returns a zero delta with a zero interval
      7. the tie-aware top-1 rule counts a tie on the maximum as agreement
    """
    m = metrics()
    rng = np.random.default_rng(7)
    hidden_width, vocab, rows = 64, 512, 24
    weight = (rng.standard_normal((vocab, hidden_width)) * 0.02).astype(np.float32)
    head = m.HeadF32(weight, rows_block=8, k_block=32)
    hidden = rng.standard_normal((rows, hidden_width)).astype(np.float32)
    targets = rng.integers(0, vocab, size=rows)
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    logits = head.logits(hidden)
    again = head.logits(hidden)
    check("head deterministic", np.array_equal(logits, again),
          f"two passes over {rows} x {hidden_width} hidden rows are byte identical")

    same = m.pair_row_metrics(logits, logits, targets)
    dppl = _dppl(same["nll_a"], same["nll_b"])
    check("identical arms dPPL 0", dppl == 0.0, f"dPPL {dppl:+.12g} %")
    check("identical arms KL 0", float(same["kl_ab"].max()) == 0.0 and float(same["kl_ba"].max()) == 0.0,
          f"max KL ab {same['kl_ab'].max():.3e}, ba {same['kl_ba'].max():.3e}")
    check("identical arms top-1 100 %", int(same["top1_agree"].sum()) == rows,
          f"{int(same['top1_agree'].sum())}/{rows} agree")
    check("identical arms dlogit 0", float(same["max_dlogit"].max()) == 0.0,
          f"max |dlogit| {same['max_dlogit'].max():.3e}")

    perturbed = hidden.copy()
    perturbed[3] += 0.05
    other = head.logits(perturbed)
    changed = m.pair_row_metrics(logits, other, targets)
    check("a real change shows a positive KL", float(changed["kl_ab"][3]) > 0.0,
          f"row 3 KL {changed['kl_ab'][3]:.6e}, untouched rows max {float(changed['kl_ab'][0:3].max()):.3e}")
    check("untouched rows keep top-1", int(changed["top1_agree"][0:3].sum()) == 3,
          "rows 0..2 keep their argmax")

    single = m.single_row_metrics(logits, targets)
    a64 = logits.astype(np.float64)
    lse = a64.max(axis=1) + np.log(np.exp(a64 - a64.max(axis=1)[:, None]).sum(axis=1))
    expect = lse - a64[np.arange(rows), targets]
    check("NLL equals lse minus the target logit", np.allclose(single["nll"], expect, atol=1e-6),
          f"max abs difference {float(np.abs(single['nll'] - expect).max()):.3e}")

    bytes_per_row = np.full(rows, 3, dtype=np.int64)
    bpb = m.bits_per_byte(single["nll"], bytes_per_row)
    want = float(single["nll"].sum() / math.log(2.0) / bytes_per_row.sum())
    check("bits per byte", abs(bpb - want) < 1e-12, f"{bpb:.12f} against {want:.12f}")

    boot = m.bootstrap_pooled_dppl([single["nll"]] * 3, [single["nll"]] * 3, iters=50, seed=7)
    check("bootstrap of an identical pair is zero",
          boot["point_pct"] == 0.0 and boot["lo_pct"] == 0.0 and boot["hi_pct"] == 0.0,
          f"point {boot['point_pct']}, interval [{boot['lo_pct']}, {boot['hi_pct']}]")

    tie_logits = np.array([[1.0, 5.0, 5.0, 0.0], [1.0, 5.0, 0.0, 0.0]], dtype=np.float32)
    tie_other = np.array([[1.0, 5.0, 5.0, 0.0], [0.0, 0.0, 5.0, 1.0]], dtype=np.float32)
    strict = m.pair_row_metrics(tie_logits, tie_other, [1, 1])
    aware = m.pair_row_metrics(tie_logits, tie_other, [1, 1], tie_eps=0.0)
    check("a tie on the maximum counts as agreement",
          int(aware["top1_agree"][0]) == 1 and int(strict["top1_strict_agree"][0]) in (0, 1),
          f"tie row agrees {int(aware['top1_agree'][0])}, strict agrees {int(strict['top1_strict_agree'][0])}")

    wilson_lo, wilson_hi = m.wilson(24570, 24570)
    check("Wilson interval of a perfect count is below 100 %", wilson_hi == 1.0 and wilson_lo < 100.0,
          f"count {24570}/{24570}: [{100.0 * wilson_lo:.3f}, {100.0 * wilson_hi:.3f}] %")

    # How many PERFECT rows A2's 99.90 % top-1 bar needs, measured rather than guessed: 3837 perfect rows leave
    # a lower bound of 99.89998 %, one row more clears it. That is why 2 x 1024 rows is not enough for A2.
    first_clear = next(n for n in range(1, 10000) if 100.0 * m.wilson(n, n)[0] >= 99.90)
    check("A2's 99.90 % top-1 bar needs 3838 perfect rows",
          first_clear == 3838 and 100.0 * m.wilson(2048, 2048)[0] < 99.90,
          f"{first_clear} perfect rows clear it, 2048 reach {100.0 * m.wilson(2048, 2048)[0]:.3f} %")

    verdict = _judge({"point": 0.1, "lo": 0.05, "hi": 0.6}, 0.5, "max")
    check("a straddling interval is INCONCLUSIVE, not PASS", verdict["verdict"] == "INCONCLUSIVE",
          f"point 0.1, interval [0.05, 0.6], bar 0.5 -> {verdict['verdict']}")

    bars = _bars({"bars": "a1"}, {"available": True, "substitutions": {"dppl_pct": 0.4, "kl_mean": 1e-9,
                                                                       "kl_p99": 1e-7,
                                                                       "top1_disagreement_pct": 0.7}}, {})
    check("the floor widens a bar only when 3 x N0 exceeds it",
          abs(bars["dppl_pct"] - 1.2) < 1e-9 and abs(bars["kl_mean"] - 5.0e-3) < 1e-12
          and bars["substituted"]["dppl_pct"]["kind"] == "floor_widened",
          f"dPPL bar {bars['dppl_pct']:g} (3 x 0.4), KL bar {bars['kl_mean']:g} (unchanged)")

    control = _bars({"bars": "floor"}, {"available": True, "substitutions": {"dppl_pct": 0.02}}, {})
    check("a control arm is widened by the floor too, and its record is kept",
          abs(control["dppl_pct"] - 0.06) < 1e-12 and control["substituted"]["dppl_pct"]["kind"] == "floor_widened",
          f"floor arm dPPL bar {control['dppl_pct']:g} (3 x 0.02), so a control clear is INCONCLUSIVE")

    widened = _judge({"point": 0.05, "lo": 0.01, "hi": 0.09}, control["dppl_pct"], "max",
                     substitution=control["substituted"]["dppl_pct"])
    failed_widened = _judge({"point": 0.50, "lo": 0.40, "hi": 0.60}, control["dppl_pct"], "max",
                            substitution=control["substituted"]["dppl_pct"])
    check("clearing a floor-widened bar is INCONCLUSIVE and missing it is FAIL",
          widened["verdict"] == "INCONCLUSIVE" and failed_widened["verdict"] == "FAIL",
          f"0.05 % against 0.06 %: {widened['verdict']}; 0.50 %: {failed_widened['verdict']}")

    sigma_bars = _bars({"bars": "a2"}, {"available": True, "top1_pct": 99.5,
                                       "substitutions": {"top1_sigma_pp": 0.4}}, {})
    sigma_clear = _judge({"point": 99.7, "lo": 99.6, "hi": 99.9}, sigma_bars["top1_pct"], "min",
                         lower_bound=True, substitution=sigma_bars["substituted"]["top1_pct"])
    check("the A2 three-sigma tightening is a real bar: a clear on it stays PASS",
          sigma_bars["substituted"]["top1_pct"]["kind"] == "a2_sigma" and sigma_clear["verdict"] == "PASS",
          f"top-1 bar {sigma_bars['top1_pct']:.4f} % (kind a2_sigma), 99.6 % lower bound -> "
          f"{sigma_clear['verdict']}")

    failed = [c for c in checks if not c["ok"]]
    payload = {"schema": SCHEMA, "mode": "selftest", "created": now_iso(),
               "geometry": {"hidden": hidden_width, "vocab": vocab, "rows": rows}, "checks": checks,
               "failed": len(failed), "passed": len(checks) - len(failed)}
    for c in checks:
        print(f"{'PASS' if c['ok'] else 'FAIL'} {c['check']}: {c['detail']}")
    if args.out:
        write_json(args.out, payload)
    print(f"selftest: {payload['passed']}/{len(checks)} checks pass")
    return 0 if not failed else 1


# ------------------------------------------------------------------ command line
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="nemochonk_rounding_quality_gate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    # --corpus takes no value: it collided with --corpus (the path) in the design's own command line, so the
    # path lives in --corpus-file and the mode flag stays bare.
    mode.add_argument("--corpus", action="store_true", help="pin the WikiText windows into the manifest (offline)")
    mode.add_argument("--dump", action="store_true", help="one cold engine process per window per arm (GPU)")
    mode.add_argument("--score", action="store_true", help="one arm, one window: PPL, bpb, top-1 (offline)")
    mode.add_argument("--kld", action="store_true", help="two arms, full-vocabulary KLD: the P1 tier (offline)")
    mode.add_argument("--precheck", action="store_true", help="P0: the engine's own top-32, both arms")
    mode.add_argument("--compare", action="store_true", help="the C0 floor and the bar table")
    mode.add_argument("--functional", action="store_true", help="P3 against a running server")
    mode.add_argument("--selftest", action="store_true", help="synthetic run of the scoring path (offline)")
    ap.add_argument("--work", default="out/qgate_w3", help="the work directory (default out/qgate_w3)")
    ap.add_argument("--out", help="explicit output file for modes that write one record")
    ap.add_argument("--force", action="store_true", help="--dump: re-run a window whose dump already exists")
    ap.add_argument("--dry-run", action="store_true",
                    help="--dump: print the command, the environment and the output directory, run nothing")
    ap.add_argument("--allow-arm-absent", action="store_true",
                    help="--dump: run even when the binary does not carry the arm's switch (recorded as "
                         "evidence not live, so the arm can only come out NOT MEASURED)")
    ap.add_argument("--strict", action="store_true", help="--compare: INCONCLUSIVE and NOT MEASURED exit 1 too")
    ap.add_argument("--arms-file", help="JSON {'arms': {...}} overriding the built-in arm table")
    ap.add_argument("--arm", help="the arm a mode acts on")
    ap.add_argument("--arm-a", help="the reference arm of a pair")
    ap.add_argument("--arm-b", help="the arm under test of a pair")
    ap.add_argument("--window", type=int, help="the window index (default: every window in the manifest)")
    ap.add_argument("--taps", help="--score: an explicit --dump-taps directory")
    ap.add_argument("--model", default=str(DEFAULT_PACK), help=f"model directory (default {DEFAULT_PACK})")
    ap.add_argument("--gguf", default=str(DEFAULT_PACK / DEFAULT_SHARDS[0]),
                    help="the shard whose tokenizer and output.weight are used")
    ap.add_argument("--shards", nargs="+", default=[str(DEFAULT_PACK / s) for s in DEFAULT_SHARDS],
                    help="the model shards, in order")
    ap.add_argument("--tokenizer-dir", help="a converted tokenizer directory, when --gguf is not wanted")
    ap.add_argument("--vocab", type=int, default=262144, help="the vocabulary width (default 262144)")
    ap.add_argument("--hidden", type=int, default=3072, help="the hidden width H (default 3072)")
    ap.add_argument("--rows-block", type=int, default=32, help="head matmul row block (default 32)")
    ap.add_argument("--k-block", type=int, default=1024, help="head matmul K split (default 1024)")
    ap.add_argument("--score-block", type=int, default=64, help="rows per logit block in --kld (default 64)")
    ap.add_argument("--tie-eps", type=float, default=0.0, help="logit slack that still counts as a tie")
    ap.add_argument("--bin", default=str(DEFAULT_BIN), help=f"the engine binary (default {DEFAULT_BIN})")
    ap.add_argument("--corpus-file", default=str(DEFAULT_CORPUS),
                    help=f"the corpus text (default {DEFAULT_CORPUS})")
    ap.add_argument("--corpus-sha256", default=CORPUS_SHA256, help="the pinned corpus digest")
    ap.add_argument("--windows", type=int, default=NUM_WINDOWS, help=f"windows to cut (default {NUM_WINDOWS})")
    ap.add_argument("--window-tokens", type=int, default=WINDOW_TOKENS,
                    help=f"ids per window (default {WINDOW_TOKENS})")
    ap.add_argument("--row-tokens", type=int, default=None,
                    help="scored rows per window (default window-tokens - 1: row r predicts token r+1, so the "
                         "last row would predict a token outside the window)")
    ap.add_argument("--gpus", type=int, default=2, help="cards the dump may use (default 2)")
    ap.add_argument("--gpu-ids", default="0,1", help="explicit card ids (default 0,1)")
    ap.add_argument("--visible-devices", default="0,1", help="HIP_VISIBLE_DEVICES for the dump (default 0,1)")
    ap.add_argument("--cpu-threads", type=int, default=7, help="CPU expert threads (default 7)")
    ap.add_argument("--ctx", type=int, default=4096, help="engine context (default 4096)")
    ap.add_argument("--chunk", type=int, default=8192, help="engine chunk (default 8192)")
    ap.add_argument("--host-experts-gb", type=int, default=22, help="--host-experts-gb (default 22)")
    ap.add_argument("--host-total-gb", type=int, default=20, help="--host-total-gb (default 20)")
    ap.add_argument("--vram-reserve-gb", type=float, default=1.0, help="--vram-reserve-gb (default 1.0)")
    ap.add_argument("--extra-args", default="", help="further engine flags, appended verbatim")
    ap.add_argument("--timeout", type=float, default=3600.0, help="per-process timeout in seconds")
    ap.add_argument("--top32-drift", type=float, default=0.05,
                    help="P0 bar: max |dlogit| over the top-32 rows (default 0.05, provisional)")
    ap.add_argument("--last-logit-drift", type=float, default=0.05,
                    help="P0 bar: max |dlogit| over last_logits.bin (default 0.05, provisional)")
    ap.add_argument("--arms", nargs="*", help="--compare: the arms to judge against --base-arm")
    ap.add_argument("--base-arm", default="base", help="--compare: the reference arm (default base)")
    ap.add_argument("--floor-a", default="base", help="--compare: the C0 floor's first arm (default base)")
    ap.add_argument("--floor-b", default="base_b", help="--compare: the C0 floor's second arm (default base_b)")
    ap.add_argument("--bar-overrides", type=json.loads, default=None,
                    help="--compare: JSON object overriding bar values, e.g. '{\"dppl_pct\": 0.5}'")
    ap.add_argument("--p2-dir", help="--compare: the P2 run directory holding <arm>/compare.json")
    ap.add_argument("--p2-dppl", type=float, default=0.2,
                    help="--compare: the P1-versus-P2 agreement bar in percent (default 0.2)")
    ap.add_argument("--url", default="http://127.0.0.1:8010", help="--functional: the server base URL")
    ap.add_argument("--api-key", default="", help="--functional: bearer token, if the server has one")
    ap.add_argument("--repeats", type=int, default=5,
                    help="--functional: runs per agreement prompt, the R0 distribution (default 5)")
    ap.add_argument("--qa-tokens", type=int, default=32, help="--functional: max tokens per QA item (default 32)")
    ap.add_argument("--reasoning-tokens", type=int, default=256,
                    help="--functional: max tokens per reasoning item (default 256)")
    ap.add_argument("--agreement-tokens", type=int, default=256,
                    help="--functional: max tokens per agreement prompt (default 256)")
    ap.add_argument("--skip-needle", action="store_true", help="--functional: skip the F1 needle set")
    ap.add_argument("--needle-lengths", default="20k,32k", help="--functional: needle lengths")
    ap.add_argument("--needle-depths", default="10,50,90", help="--functional: needle depths")
    ap.add_argument("--needle-timeout", type=float, default=14400.0,
                    help="--functional: wall limit for the needle set")
    args = ap.parse_args(argv)
    if args.windows < 1:
        ap.error("--windows must be positive")
    if args.window_tokens < 2:
        ap.error("--window-tokens must be at least 2")
    if args.row_tokens is not None and not 1 <= args.row_tokens <= args.window_tokens - 1:
        ap.error("--row-tokens must be in 1..window-tokens-1 (row r predicts token r+1)")
    if (args.kld or args.precheck) and not (args.arm_a and args.arm_b):
        ap.error("--kld and --precheck need --arm-a and --arm-b")
    if args.dump and not args.arm:
        ap.error("--dump needs --arm")
    if args.score and not args.arm:
        ap.error("--score needs --arm")
    if args.functional and not args.arm:
        ap.error("--functional needs --arm")
    if args.compare and not args.arms:
        ap.error("--compare needs --arms: the arms to judge against --base-arm")
    if args.k_block < 1 or args.rows_block < 1 or args.score_block < 1:
        ap.error("--rows-block, --k-block and --score-block must be positive")
    if args.functional and args.repeats < 1:
        ap.error("--repeats must be positive")
    return args


MODES = (("corpus", mode_corpus), ("dump", mode_dump), ("score", mode_score), ("kld", mode_kld),
         ("precheck", mode_precheck), ("compare", mode_compare), ("functional", mode_functional),
         ("selftest", mode_selftest))


def main(argv=None) -> int:
    args = parse_args(argv)
    for name, run in MODES:
        if getattr(args, name):
            return int(run(args))
    raise SystemExit("no mode selected")


if __name__ == "__main__":
    sys.exit(main())