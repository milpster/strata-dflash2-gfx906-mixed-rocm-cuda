"""tools/nemochonk_quality_gate.py - PPL and KLD quality gate for one NemoChonk quant, as a tracked runner.

Three recorded steps and one plan mode:

  --prepare   cut a deterministic reference set out of a text corpus, tokenise it with the engine's own
              Tekken rule, and write per-chunk text, per-chunk ids files and chunks.json with sha256 pins.
              Offline: no engine, no GPU, no server, no network.
  --run       call the teacher-forced probe (nc_tf_probe) over those chunks and record the exact command,
              its exit code and its output tails in <out>/run_manifest.json.  Needs the GPU.
  --compare   read two arms' tf.bin files through engine/tests/qwen4/q4_exact.py and print the quality
              table: absolute PPL per arm, delta PPL %, top-1 %, mean and p99 KL, support mass, clamped rows.
  --dry-run   with --run: print the command that would be executed and execute nothing.

Job arithmetic (nc_tf_probe --job ID:OFF:ROWS:IDS.txt)
The probe prefills ids[0, OFF) with the head off, then for r = 0 .. ROWS-1 feeds ids[OFF + r] with the head
on and writes row r.  Row r therefore holds the logits of absolute position OFF + r, which predict token
OFF + r + 1 (the Ling convention q4_exact.py reads).  A chunk of chunk_tokens ids whose first prompt_tokens
are the prompt is therefore scored with OFF = prompt_tokens - 1 and ROWS = chunk_tokens - prompt_tokens, so
row r predicts ids[prompt_tokens + r]: every scored token is teacher-forced exactly once and no prompt token
is scored.  The job needs OFF + ROWS = chunk_tokens - 1 ids, which the chunk holds.  The scored target of
row r is ids[OFF + 1 + r].

The default set is 8 chunks of 1024 ids, 512 prompt + 512 scored each: 4096 scored positions, the size the
Unsloth "Wikipedia 4K" figure is quoted at.  The corpus and the estimator are ours, so that figure stays a
labelled external reference and is never a pass or a fail here.

Gates, each a line of the report:

  G0-COVERAGE  both arms carry every chunk of the job manifest
  G0-SHAPE     every tf.bin holds its job's row count, and every PPL is finite
  G1-IDENTITY  tf.bin files byte identical between the two arms (rule 55); a gate with --same-config only,
               because two different configurations are meant to differ
  G2-NAN       no NaN or Inf in the logits, the lse or a <id>.gen.json
  G4-PPL       signed delta PPL <= +0.5 %   the operator's engine-parity bars of 2026-11-22
  G4-KL-MEAN   mean KL <= 0.02              (run/qgate-0218port.sh:6).  The PPL bar is ONE SIDED:
  G4-KL-P99    p99 of the per-position KL <= 1.0   (run - ref) / ref * 100 <= 0.5, so a run that is
  G4-TOP1      teacher-forced top-1 >= 99 %        better than the reference never fails it.
                                            Delta and KL and top-1 are RUN against REF, so the
                                            table prints one absolute PPL per arm and one
                                            comparison row for what the bars cover

KL is measured over the reference arm's top-K support; an id missing from the other arm's top-K takes that
arm's K-th logit (q4_exact.py's rule), so the estimate can only be too small by the tail. A slightly
negative mean KL is that truncation showing (support mass below 1), not a real gain, and the report says so.  A target id
outside an arm's top-K takes its K-th logit for the PPL as well, and the count of such rows is printed: a
non-zero clamped column means that arm's PPL is optimistic.  Support mass, the probability the reference
top-K covers, is printed next to it.

The bars are the operator's engine-parity bars, not Unsloth's numbers.  A quant-against-higher-precision
reference arm is optional and labelled: --quant-reference LABEL=DIR prints those numbers report only,
because which reference arm to use, and which bars it deserves, is an operator decision.

Typical use on this box (gfx906):

    python3 tools/nemochonk_quality_gate.py --prepare --gguf <pack shard 1>.gguf
    python3 tools/nemochonk_quality_gate.py --run --manifest out/quality_gate_reference/chunks.json --dry-run
    python3 tools/nemochonk_quality_gate.py --run --manifest out/quality_gate_reference/chunks.json
    python3 tools/nemochonk_quality_gate.py --compare --ref-dir out/quality_gate_q8 --run-dir out/quality_gate_q4

The probe binary is sha-pinned (PROBE_SHA256, and --allow-other-probe is needed to run another).  The
call itself adds no taskset prefix: wrap the printed command in "taskset -c 0-7" when a run needs core
pinning.  Exit code 0 = every counted gate passes, 1 = a counted gate failed, 2 = a bad invocation.
An informational line (G1-IDENTITY without --same-config) is printed and never counted.  --compare
refuses the same directory twice, and refuses arms built with different --topk unless
--allow-width-mismatch says so on purpose.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = ROOT / "tools" / "nemochonk_benchmark_regime.py"
Q4_EXACT_PATH = ROOT / "engine" / "tests" / "qwen4" / "q4_exact.py"

DEFAULT_CORPUS = "/archive/Downloads/wiki.test.raw"
DEFAULT_MODEL = "/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL"
DEFAULT_PROBE = "out/window_binaries_20261227/hip_gfx906_build/nc_tf_probe"
PROBE_SHA256 = "42e44e729f0b151b84ea250bcd4f0bc039ce6c03df82ac6b414dd2b0b1d1e44c"
SCHEMA = "nemochonk_quality_gate/1"
NUM_CHUNKS = 8
CHUNK_TOKENS = 1024
PROMPT_TOKENS = 512
TOPK = 256
BARS = {"dppl_pct": 0.5, "kl_mean": 0.02, "kl_p99": 1.0, "top1_pct": 99.0}
UNSLOTH_REFERENCE = (
    "NOT COMPARABLE (report only): Unsloth UD-Q4_K_XL against UD-Q8_K_XL, average top-1 98.28 %, average KLD "
    "0.0016 over 10 unpublished task areas; no Q4 perplexity is published. Another corpus, another estimator, "
    "another model file: a label, never a pass or a fail."
)

_BENCH = None
_Q4 = None


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


def bench():
    """tools/nemochonk_benchmark_regime.py: its corpus cutting, digests and tokenizer checks are reused here."""
    global _BENCH
    if _BENCH is None:
        _BENCH = _load_module("nemochonk_benchmark_regime", BENCH_PATH)
    return _BENCH


def q4():
    """engine/tests/qwen4/q4_exact.py: the tf.bin reader, the normaliser and the KL kernel are reused here."""
    global _Q4
    if _Q4 is None:
        try:
            _Q4 = _load_module("q4_exact", Q4_EXACT_PATH)
        except ImportError as exc:
            raise SystemExit(f"{Q4_EXACT_PATH} needs numpy for --compare: {exc}") from None
    return _Q4


# ------------------------------------------------------------------ tokenizer
def check_pre(st, pre, source) -> str:
    """The pre-tokenizer name, after asserting it is the engine's one split rule.

    The engine hardcodes Tekken v15 pieces (nc_tekken.hpp match_tekken_v15_piece) and never reads
    tokenizer.ggml.pre, so a file naming another rule would still be encoded with this one.  A known
    foreign name is therefore a refusal, not a note: ids under it would not be the engine's ids.
    """
    kind = st.pre_tokenizer_kind(pre)
    if kind != "nemochonk":
        raise SystemExit(f"{source} names its pre-tokenizer {pre!r}, which terminal/tools/strata_tokenizer.py "
                         f"classifies as {kind!r}, not the 'nemochonk' rule the engine uses; the ids would not "
                         f"be the engine's ids")
    return pre


def load_tokenizer(gguf=None, tokenizer_dir=None):
    """(Tokenizer, meta) under the engine's own Tekken rule.

    Built exactly as the benchmark runner builds its counter (terminal/tools/strata_tokenizer.py, the
    'nemochonk' rule, both pre names asserted to resolve to it), but the tokenizer itself is kept because
    the ids have to be written and a counter cannot give them.
    """
    b = bench()
    # _strata_tokenizer() loads terminal/tools/strata_tokenizer.py by path and refuses unless both
    # pre_tokenizer_kind("nemochonk") and pre_tokenizer_kind("tekken-num3") are this one rule.
    st = b._strata_tokenizer()
    gguf = gguf or os.environ.get("NEMOCHONK_GGUF")
    tokenizer_dir = tokenizer_dir or os.environ.get("NEMOCHONK_TOKENIZER_DIR")
    notes = []
    if gguf:
        meta = b._gguf_reader().GGUFFile(Path(gguf)).metadata
        tokens, merges = meta.get("tokenizer.ggml.tokens"), meta.get("tokenizer.ggml.merges")
        if not tokens or not merges:
            raise SystemExit(f"{gguf} carries no tokenizer.ggml.tokens/merges")
        declared = meta.get("tokenizer.ggml.pre")
        pre = check_pre(st, declared or "nemochonk", gguf)
        tok = st.Tokenizer(list(tokens), list(merges), list(meta.get("tokenizer.ggml.token_type") or []) or None,
                           pre, {"bos": meta.get("tokenizer.ggml.bos_token_id", 1),
                                 "eos": meta.get("tokenizer.ggml.eos_token_id", 2),
                                 "pad": meta.get("tokenizer.ggml.padding_token_id", 11)})
        if declared and declared != "nemochonk":
            notes.append(f"GGUF names its pre-tokenizer {declared!r}; same rule as 'nemochonk', both claimed")
        meta_out = {"source": f"gguf:{gguf}", "pre": pre, "vocab": len(tok.tokens), "notes": notes}
        return tok, meta_out
    if tokenizer_dir:
        nt = b._load_module("nemochonk_tokenizer_by_path", ROOT / "terminal" / "tools" / "nemochonk_tokenizer.py")
        base = Path(tokenizer_dir)
        tok = nt.load_dir(base) if (base / "vocab.json").is_file() else nt.load_hf(base / "tokenizer.json")
        pre = check_pre(st, getattr(tok, "pre", None) or "nemochonk", tokenizer_dir)
        return tok, {"source": f"dir:{tokenizer_dir}", "pre": pre, "vocab": len(tok.tokens), "notes": notes}
    raise SystemExit("no tokenizer: pass --gguf or --tokenizer-dir (or set NEMOCHONK_GGUF / "
                     "NEMOCHONK_TOKENIZER_DIR); --chunk-file pins the text, not the ids")


def token_ids(tok, text: str) -> list:
    """The engine's encode_plain: no special literal is matched inside corpus text."""
    return list(tok.encode(text, parse_special=False, plain=((0, len(text)),)))


def ids_line(ids) -> bytes:
    """One line of comma separated decimal ids, the format nc_tf_probe --job reads and --tokenize writes."""
    return (",".join(str(int(i)) for i in ids) + "\n").encode("ascii")


def parse_ids_line(line: str) -> list:
    """The ids of one ids file line; an empty field or padding is refused rather than guessed."""
    text = line.rstrip("\n")
    if not text or text != text.strip() or " " in text or "\t" in text:
        raise SystemExit(f"ids line is empty or padded: {line[:40]!r}")
    out = []
    for part in text.split(","):
        if not part.isdigit():
            raise SystemExit(f"ids line holds {part!r}, which is not a non-negative integer id")
        out.append(int(part))
    return out


# ------------------------------------------------------------------ job arithmetic
def job_span(chunk_tokens: int, prompt_tokens: int) -> tuple:
    """(OFF, ROWS) for one chunk: row r predicts ids[prompt_tokens + r], see the module docstring."""
    if prompt_tokens < 1 or chunk_tokens - prompt_tokens < 1:
        raise SystemExit(f"a chunk of {chunk_tokens} ids cannot hold a {prompt_tokens}-id prompt and a scored tail")
    return prompt_tokens - 1, chunk_tokens - prompt_tokens


def scored_targets(ids, prompt_tokens: int, rows: int) -> list:
    """The target id of every scored row: ids[prompt_tokens + r]."""
    if len(ids) < prompt_tokens + rows:
        raise SystemExit(f"{len(ids)} ids cannot hold {prompt_tokens} prompt and {rows} scored ids")
    return [int(i) for i in ids[prompt_tokens:prompt_tokens + rows]]


def auto_ctx(span: int) -> int:
    """The smallest power of two, at least 2048, that holds a job span of `span` ids.

    The floor is headroom: a span of 1023 ids fits in 1024, and a context that is exactly the span
    leaves nothing for the probe's own position accounting, so a failed GPU leg would be spent on it.
    """
    size = 2048
    while size < span:
        size *= 2
    return size


def probe_command(probe, model, out_dir, jobs, *, topk=TOPK, ctx=0, gpu_ids=(0, 1), cpu_threads=7,
                  kv="bf16", probe_chunk=0) -> list:
    """The exact argv of one probe invocation over `jobs` (each with id, off, rows and ids_path)."""
    if not jobs:
        raise SystemExit("no jobs: nothing to score")
    ctx = int(ctx) or auto_ctx(max(int(j["off"]) + int(j["rows"]) for j in jobs))
    cmd = [str(probe), "--model", str(model), "--out", str(out_dir)]
    for job in jobs:
        cmd += ["--job", f"{job['id']}:{int(job['off'])}:{int(job['rows'])}:{job['ids_path']}"]
    cmd += ["--topk", str(int(topk)), "--ctx", str(ctx)]
    cmd += ["--gpus", str(len(gpu_ids)), "--gpu-ids", ",".join(str(int(g)) for g in gpu_ids)]
    cmd += ["--cpu-threads", str(int(cpu_threads)), "--kv", str(kv)]
    if probe_chunk:
        cmd += ["--chunk", str(int(probe_chunk))]
    return cmd


# ------------------------------------------------------------------ prepare
def prepare(out_dir, tokenize, *, corpus=None, corpus_sha256=None, chunk_file=None,
            num_chunks=NUM_CHUNKS, chunk_tokens=CHUNK_TOKENS, prompt_tokens=PROMPT_TOKENS,
            tokenizer=None, created=None) -> dict:
    """Cut, tokenise and pin the reference set: chunks/ plus <out>/chunks.json, returned as the manifest.

    `tokenize` is any callable text -> list of int ids (the engine's rule in production, a stub in a test),
    so this whole step needs no model, no engine and no GPU.
    """
    b = bench()
    count = lambda text: len(tokenize(text))
    off, rows = job_span(chunk_tokens, prompt_tokens)
    if chunk_file:
        blocks = b.read_chunk_file(chunk_file, count)
        if len(blocks) < num_chunks:
            raise SystemExit(f"{chunk_file} holds {len(blocks)} chunks; --num-chunks asks for {num_chunks}")
        blocks = blocks[:num_chunks]
        sources = [f"chunk-file:{chunk_file}"]
        corpus_meta = {"sources": sources, "chars": sum(len(x["text"]) for x in blocks),
                       "sha256": b.sha256_text("".join(x["text"] for x in blocks))}
    else:
        path = corpus or DEFAULT_CORPUS
        name, text = b.corpus_sources([path], corpus_sha256)[0]
        blocks = b.cut_corpus(name, text, num_chunks, chunk_tokens, count)
        if len(blocks) < num_chunks:
            raise SystemExit(f"{path} holds only {len(blocks)} whole {chunk_tokens}-id chunks, {num_chunks} "
                             f"are needed: a longer corpus, or a smaller --chunk-tokens")
        corpus_meta = {"sources": [{"path": name, "chars": len(text), "sha256": b.sha256_text(text)}],
                       "chars": len(text), "sha256": b.sha256_text(text)}
    out_dir = Path(out_dir)
    chunk_dir = out_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    for index, block in enumerate(blocks):
        text = block["text"]
        ids = list(tokenize(text))
        if len(ids) != chunk_tokens:
            raise SystemExit(f"chunk {index}: {len(ids)} ids for a chunk cut at {chunk_tokens} ids; the "
                             f"corpus and the tokenizer disagree, so no job would line up")
        cid = f"chunk-{index:02d}"
        (chunk_dir / f"{cid}.txt").write_text(text, encoding="utf-8", newline="")
        payload = ids_line(ids)
        (chunk_dir / f"{cid}.ids.txt").write_bytes(payload)
        chunks.append({"id": cid, "index": index, "corpus": block.get("corpus"),
                       "start": block.get("start"), "end": block.get("end"), "chars": len(text),
                       "tokens": chunk_tokens, "chunk_sha256": b.sha256_text(text),
                       "ids_file": f"chunks/{cid}.ids.txt", "ids_sha256": hashlib.sha256(payload).hexdigest(),
                       "off": off, "rows": rows, "span": off + rows,
                       "targets": scored_targets(ids, prompt_tokens, rows)})
    manifest = {"schema": SCHEMA,
                "created": created or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "git": git_head(), "corpus": corpus_meta,
                "tokenizer": tokenizer or {"source": "caller", "pre": None, "vocab": None, "notes": []},
                "regime": {"num_chunks": len(chunks), "chunk_tokens": chunk_tokens,
                           "prompt_tokens": prompt_tokens, "scored_per_chunk": rows,
                           "scored_total": rows * len(chunks), "topk": TOPK,
                           "label": "wikipedia_4k_sized_reference_set (our corpus and estimator)"},
                "chunks": chunks}
    (out_dir / "chunks.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def print_manifest(manifest: dict, path: Path) -> None:
    regime, tok = manifest["regime"], manifest["tokenizer"]
    for source in manifest["corpus"]["sources"]:
        if isinstance(source, dict):
            print(f"corpus: {source['path']} ({source['chars']} chars, sha256 {source['sha256']})")
        else:
            print(f"corpus: {source}")
    print(f"tokenizer: {tok['source']} (pre {tok['pre']}, {tok['vocab']} ids)")
    for note in tok.get("notes") or []:
        print(f"        note: {note}")
    print(f"regime: {regime['num_chunks']} chunks x {regime['chunk_tokens']} ids "
          f"({regime['prompt_tokens']} prompt + {regime['scored_per_chunk']} scored) = "
          f"{regime['scored_total']} scored positions, top-{regime['topk']}")
    print(f"{'id':<10}{'span':>16}{'ids':>6}{'off':>6}{'rows':>6}  chunk sha256      ids sha256")
    for chunk in manifest["chunks"]:
        span = f"{chunk['start']}-{chunk['end']}" if chunk.get("start") is not None else f"{chunk['chars']}c"
        print(f"{chunk['id']:<10}{span:>16}{chunk['tokens']:>6}{chunk['off']:>6}{chunk['rows']:>6}  "
              f"{chunk['chunk_sha256'][:16]}  {chunk['ids_sha256'][:16]}")
    print(f"manifest: {path}")


# ------------------------------------------------------------------ run
def probe_digest(path) -> dict:
    """Size and sha256 of the probe binary; a missing binary is recorded, not raised."""
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "exists": False, "bytes": None, "sha256": None}
    raw = path.read_bytes()
    return {"path": str(path), "exists": True, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def git_head(root=ROOT) -> dict:
    """The commit the record was written on, read from .git without running git.

    A worktree's .git is a file holding "gitdir: <path>", so both shapes are handled.
    """
    dotgit = Path(root) / ".git"
    try:
        if dotgit.is_file():
            line = dotgit.read_text(encoding="utf-8").strip()
            git_dir = Path(line.split(":", 1)[1].strip()) if line.startswith("gitdir:") else None
            if git_dir is None:
                return {"head": None, "error": f"{dotgit} is not a gitdir pointer"}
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


PIN_NOTE = ("the binary is sha-pinned; the CALL is not: no taskset prefix is added here, so wrap the "
            "printed command in taskset -c <cpus> if the run needs core pinning")


def _tail(value) -> str:
    """The last 4000 characters of a captured stream, bytes or text, or an empty string."""
    if not value:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")[-4000:]
    return value[-4000:]


def _write_record(out_dir: Path, record: dict) -> None:
    """Replace <out>/run_manifest.json atomically, so a killed leg never leaves half a JSON file."""
    scratch = out_dir / "run_manifest.json.tmp"
    scratch.write_text(json.dumps(record, indent=1), encoding="utf-8")
    scratch.replace(out_dir / "run_manifest.json")


def run_probes(out_dir, manifest, manifest_dir, *, probe, model, topk=TOPK, ctx=0, gpu_ids=(0, 1),
               cpu_threads=7, kv="bf16", probe_chunk=0, dry_run=False, timeout=None,
               require_pin=True) -> dict:
    """One probe call over every chunk of `manifest`; the record lands in <out>/run_manifest.json."""
    out_dir, manifest_dir = Path(out_dir), Path(manifest_dir)
    info = probe_digest(probe)
    pinned = info["sha256"] == PROBE_SHA256
    jobs = []
    for chunk in manifest["chunks"]:
        if not chunk.get("ids_file"):
            raise SystemExit(f"{chunk.get('id')}: the manifest names no ids file, so the probe would have "
                             f"nothing to read. Re-run --prepare to write a complete chunks.json")
        job = {"id": chunk["id"], "off": int(chunk["off"]), "rows": int(chunk["rows"]),
               "ids_file": chunk["ids_file"], "ids_sha256": chunk.get("ids_sha256"),
               "ids_path": str((manifest_dir / chunk["ids_file"]).resolve())}
        # the manifest carries the targets, so a --run needs no second read of the ids files
        job["targets"] = ([int(t) for t in chunk["targets"]] if chunk.get("targets")
                          else job_targets(job, manifest_dir))
        jobs.append(job)
    tf_dir = out_dir / "tf"
    ctx = int(ctx) or auto_ctx(max(j["off"] + j["rows"] for j in jobs))
    argv = probe_command(probe, model, tf_dir, jobs, topk=topk, ctx=ctx, gpu_ids=gpu_ids,
                         cpu_threads=cpu_threads, kv=kv, probe_chunk=probe_chunk)
    record = {"schema": SCHEMA, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "dry_run": bool(dry_run),
              "probe": info, "probe_pinned": pinned, "probe_pin": PROBE_SHA256, "model": str(model),
              "tf_dir": str(tf_dir), "topk": int(topk), "ctx": ctx,
              "gpu_ids": [int(g) for g in gpu_ids], "cpu_threads": int(cpu_threads), "kv": str(kv),
              "manifest": str(manifest_dir / "chunks.json"), "git": git_head(),
              "chunks_sha256": {c["id"]: c.get("chunk_sha256") for c in manifest["chunks"]},
              "chunks_ids_sha256": {c["id"]: c.get("ids_sha256") for c in manifest["chunks"]},
              "argv": argv, "jobs": jobs, "pin_note": PIN_NOTE}
    stale = ids_pin_mismatches({j["id"]: j for j in jobs})
    record["ids_pins_ok"] = not stale
    if stale:
        detail = "; ".join(f"{sid} {why}" for sid, why in stale[:4])
        if dry_run:
            record["ids_pins_detail"] = detail
            return record
        raise SystemExit(f"refusing to score: {len(stale)} ids file(s) no longer match the manifest pin "
                         f"({detail}). Re-run --prepare, or score the set the pins describe.")
    if dry_run:
        return record
    if require_pin and not pinned:
        raise SystemExit(f"{probe}: sha256 {info['sha256']} is not the pinned {PROBE_SHA256}; "
                         f"pass --allow-other-probe to run a different binary")
    tf_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        # the record is the point of a GPU leg: a timeout is written, not raised as a traceback
        record.update(exit=None, timeout=True, wall_s=round(time.time() - started, 3),
                      stdout_tail=_tail(exc.stdout), stderr_tail=_tail(exc.stderr))
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_record(out_dir, record)
        return record
    record.update(exit=done.returncode, wall_s=round(time.time() - started, 3),
                  stdout_tail=(done.stdout or "")[-4000:], stderr_tail=(done.stderr or "")[-4000:])
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_record(out_dir, record)
    return record


def print_run_plan(record: dict) -> None:
    pin = "" if record["probe_pinned"] else f", NOT the pinned {record['probe_pin'][:16]}"
    print(f"probe: {record['probe']['path']} (sha256 {record['probe']['sha256']}{pin})")
    print(f"model: {record['model']}")
    print(f"out: {record['tf_dir']}   jobs: {len(record['jobs'])}, ctx {record['ctx']}, top-{record['topk']}, "
          f"gpus {','.join(str(g) for g in record['gpu_ids'])}, cpu threads {record['cpu_threads']}, kv {record['kv']}")
    print("command:")
    print("  " + shlex.join(record["argv"]))
    print(f"note: {record['pin_note']}")
    if record.get("ids_pins_ok") is False:
        print(f"WARNING ids pins: {record.get('ids_pins_detail')}")
    if not record.get("dry_run"):
        print(f"exit: {record.get('exit')} in {record.get('wall_s')} s"
              + (" (TIMED OUT)" if record.get("timeout") else ""))
        for stream in ("stdout_tail", "stderr_tail"):
            if record.get(stream):
                print(f"{stream}:")
                print(record[stream].rstrip())


# ------------------------------------------------------------------ compare
def tf_dir(arm) -> Path:
    """The directory holding an arm's <id>.tf.bin: <arm>/tf when it exists, else the arm directory."""
    arm = Path(arm)
    inner = arm / "tf"
    return inner if inner.is_dir() else arm


def tf_bins(directory) -> dict:
    """{chunk id: path} of every <id>.tf.bin in one arm."""
    return {p.name[: -len(".tf.bin")]: p for p in sorted(Path(directory).glob("*.tf.bin"))}


def resolve_jobs(manifest=None, arms=()) -> tuple:
    """(jobs by chunk id, where they came from) from a prepare manifest, else from the arms' records.

    The RUN arm is tried first, since it is the leg under test and its record describes the rows that
    were actually scored.  Any other arm's record must agree on every span and target the two share, or
    the comparison would align two different job sets and call the difference a KL.
    """
    if manifest:
        path = Path(manifest)
        if not path.is_file():
            raise SystemExit(f"{path}: no such manifest")
        payload = json.loads(path.read_text(encoding="utf-8"))
        chunks = payload.get("chunks")
        if not chunks:
            raise SystemExit(f"{path}: no 'chunks' list")
        return {c["id"]: c for c in chunks}, str(path)
    found = []
    for arm in list(arms)[::-1]:
        path = Path(arm) / "run_manifest.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        jobs = payload.get("jobs") or []
        if jobs:
            found.append(({j["id"]: j for j in jobs}, str(path)))
    if not found:
        raise SystemExit("no job spans found: pass --manifest <prepare chunks.json>, or hand arms written by "
                         "--run, each of which carries run_manifest.json")
    primary, source = found[0]
    for other, other_source in found[1:]:
        disagree = []
        for sid in sorted(set(primary) & set(other)):
            left, right = primary[sid], other[sid]
            if int(left["off"]) != int(right["off"]) or int(left["rows"]) != int(right["rows"]):
                disagree.append(sid)
            elif left.get("targets") and right.get("targets") \
                    and [int(t) for t in left["targets"]] != [int(t) for t in right["targets"]]:
                disagree.append(sid)
        if disagree:
            raise SystemExit(f"{source} and {other_source} disagree on the job spans or targets of "
                             f"{', '.join(disagree[:4])}; the arms scored different row sets. Pass the "
                             f"prepare --manifest they were both built from")
    return primary, source


def job_targets(job: dict, manifest_dir=None) -> list:
    """The scored target id per row: inline in the job, else read from its ids file and take the tail."""
    if job.get("targets"):
        return [int(t) for t in job["targets"]]
    path = job.get("ids_path") or (Path(manifest_dir) / job["ids_file"] if manifest_dir else None)
    if path is None or not Path(path).is_file():
        raise SystemExit(f"job {job.get('id')}: no inline targets and no usable ids file ({path})")
    return scored_targets(parse_ids_line(Path(path).read_text(encoding="utf-8")),
                          int(job["off"]) + 1, int(job["rows"]))


def ids_pin_mismatches(jobs: dict) -> list:
    """[(chunk id, detail)] for every ids file whose bytes no longer match the digest in the job."""
    out = []
    for sid, job in sorted(jobs.items()):
        path, pinned = job.get("ids_path"), job.get("ids_sha256")
        if not path or not pinned:
            continue
        file = Path(path)
        if not file.is_file():
            out.append((sid, f"{path} is gone"))
            continue
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if digest != pinned:
            out.append((sid, f"{digest[:16]} is not the pinned {pinned[:16]}"))
    return out


def arm_seq(directory: Path, sid: str):
    """One arm's Seq for one chunk, through q4_exact's own tf.bin reader and normaliser."""
    q = q4()
    return q._normalise(sid, q.read_tf_bin(Path(directory) / f"{sid}.tf.bin"), 0, {}, "eng")


def arm_nan_flag(directory: Path, sid: str) -> bool | None:
    """The probe's own <id>.gen.json NaN flag, or None when the file is absent.

    A file that exists but cannot be read or parsed as an object is a defect in its own right, and
    returns True: a leg whose gen.json is not readable must not pass G2 by failing open.  An absent
    file stays None (allowed), because hand-built and quant-reference arms carry no gen.json.
    """
    path = Path(directory) / f"{sid}.gen.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    if not isinstance(payload, dict):
        return True
    return bool(payload.get("nan"))


def arm_logprob(seq, targets, k: int) -> dict:
    """PPL and mean logprob of one arm on these targets; a target outside top-K takes the K-th logit."""
    np = q4().np
    rows = len(targets)
    ids, lg, lse = seq.topk_block(0, rows, k)
    lp = np.zeros(rows, dtype=np.float64)
    clamped = 0
    for r in range(rows):
        hit = np.where(ids[r] == targets[r])[0]
        if hit.size:
            lp[r] = float(lg[r, hit[0]] - lse[r])
        else:
            lp[r] = float(lg[r, -1] - lse[r])
            clamped += 1
    mean_lp = float(lp.mean())
    # a mean logprob far below 0 overflows exp; the PPL is then infinite and the gates fail closed
    with np.errstate(over="ignore"):
        ppl = float(np.exp(-mean_lp))
    return {"rows": rows, "mean_logprob": mean_lp, "ppl": ppl,
            "clamped": clamped, "topk_width": int(ids.shape[1])}


def pair_metrics(ref, eng, rows: int, k: int, tie_eps: float = 0.0, block: int = 64) -> dict:
    """KL per position over the reference support, support mass and top-1, with q4_exact's kernel and tie rule."""
    q = q4()
    np = q.np
    kl = np.zeros(rows, dtype=np.float64)
    mass = np.zeros(rows, dtype=np.float64)
    top1 = top1_strict = 0
    for start in range(0, rows, block):
        stop = min(start + block, rows)
        r_ids, r_lg, r_lse = ref.topk_block(start, stop, k)
        e_ids, e_lg, e_lse = eng.topk_block(start, stop, k)
        kl[start:stop], mass[start:stop] = q._kl_support(r_ids, r_lg, r_lse, e_ids, e_lg, e_lse)
        strict = e_ids[:, 0] == r_ids[:, 0]
        top1_strict += int(strict.sum())
        ok = strict.copy()
        for i in np.where(~strict)[0]:
            hit = np.where(r_ids[i] == e_ids[i, 0])[0]
            if hit.size and r_lg[i, hit[0]] >= r_lg[i, 0] - tie_eps:
                ok[i] = True
        top1 += int(ok.sum())
    return {"kl": kl, "mass": mass, "top1": top1, "top1_strict": top1_strict, "rows": rows}


def _percentile(values, q: float) -> float:
    """numpy's linear interpolation, the same call q4_exact.py makes; the report names the method."""
    return float(q4().np.percentile(values, q)) if len(values) else 0.0


PERCENTILE_METHOD = "p99 = numpy.percentile linear interpolation (same call q4_exact.py makes)"


def compare_arms(ref_dir, run_dir, *, jobs=None, k=TOPK, tie_eps=0.0, bars=None, same_config=False,
                 ref_label=None, run_label=None, quant_reference=(), manifest_dir=None,
                 allow_width_mismatch=False) -> dict:
    """The quality table of RUN against REF, its gates and its per-chunk rows, all JSON ready."""
    bars = dict(BARS if bars is None else bars)
    if not jobs:
        raise SystemExit("compare needs the jobs: pass a manifest, or two arms written by --run")
    ref_tf, run_tf = tf_dir(ref_dir).resolve(), tf_dir(run_dir).resolve()
    if ref_tf == run_tf:
        raise SystemExit(f"--ref-dir and --run-dir are the same directory ({ref_tf}): an arm compared with "
                         f"itself passes every parity bar and measures nothing. Pass two arms.")
    ref_files, run_files = tf_bins(ref_tf), tf_bins(run_tf)
    ids = sorted(set(ref_files) & set(run_files))
    missing = sorted(set(ref_files) ^ set(run_files))
    if missing:
        raise SystemExit(f"coverage: {len(missing)} chunk(s) on one side only: {', '.join(missing[:8])}")
    unresolved = [sid for sid in ids if sid not in jobs]
    if unresolved:
        raise SystemExit(f"{len(unresolved)} chunk(s) carry no job span: {', '.join(unresolved[:8])}; "
                         f"pass the manifest they were prepared with")
    if not ids:
        raise SystemExit(f"no tf.bin in {ref_tf} and {run_tf}: nothing to compare")
    results = {"schema": SCHEMA, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git": git_head(),
               "ref": {"label": ref_label or Path(ref_dir).name, "dir": str(ref_dir)},
               "run": {"label": run_label or Path(run_dir).name, "dir": str(run_dir)},
               "ref_tf": str(ref_tf), "run_tf": str(run_tf), "bars": bars, "same_config": bool(same_config),
               "k": int(k), "tie_eps": float(tie_eps), "chunks": [], "gates": [],
               "unsloth_reference": UNSLOTH_REFERENCE, "quant_reference": []}
    ref_lp_parts, run_lp_parts, kls, masses = [], [], [], []
    nonfinite = top1 = top1_strict = total = 0
    for sid in ids:
        job = jobs[sid]
        rows = int(job["rows"])
        targets = job_targets(job, manifest_dir)
        if len(targets) != rows:
            raise SystemExit(f"{sid}: {len(targets)} targets for {rows} rows")
        ref_seq, run_seq = arm_seq(ref_tf, sid), arm_seq(run_tf, sid)
        if ref_seq.P != rows or run_seq.P != rows:
            raise SystemExit(f"{sid}: the job has {rows} rows, tf.bin holds ref {ref_seq.P} / run {run_seq.P}")
        width_r, width_e = int(ref_seq.K), int(run_seq.K)
        if width_r != width_e and not allow_width_mismatch:
            raise SystemExit(f"{sid}: the arms carry different top-K widths (ref {width_r}, run {width_e}); "
                             f"a KL over unequal support is not comparable. Re-run one arm with the other's "
                             f"--topk, or pass --allow-width-mismatch to compare the narrower support anyway")
        if min(width_r, width_e) < k:
            raise SystemExit(f"{sid}: --k {k} is wider than the arms' top-K ({width_r} / {width_e}); "
                             f"the KL support would be truncated to the narrower width")
        ref_lp, run_lp = arm_logprob(ref_seq, targets, k), arm_logprob(run_seq, targets, k)
        each = pair_metrics(ref_seq, run_seq, rows, k, tie_eps)
        # each side's flag: a bad gen.json on either arm is counted, never silently dropped
        flags = [arm_nan_flag(ref_tf, sid), arm_nan_flag(run_tf, sid)]
        bad = ref_seq.nonfinite() + run_seq.nonfinite() + sum(1 for f in flags if f)
        nonfinite += bad
        same_bytes = ref_files[sid].read_bytes() == run_files[sid].read_bytes()
        results["chunks"].append({"id": sid, "rows": rows, "same_bytes": same_bytes,
                                  "ref_ppl": ref_lp["ppl"], "run_ppl": run_lp["ppl"],
                                  "ref_clamped": ref_lp["clamped"], "run_clamped": run_lp["clamped"],
                                  "top1_pct": 100.0 * each["top1"] / rows,
                                  "kl_mean": float(each["kl"].mean()), "kl_p99": _percentile(each["kl"], 99),
                                  "support_mass_min": float(each["mass"].min()), "nonfinite": bad})
        total += rows
        top1 += each["top1"]
        top1_strict += each["top1_strict"]
        kls.append(each["kl"])
        masses.append(each["mass"])
        ref_lp_parts.append(ref_lp)
        run_lp_parts.append(run_lp)
    ref_lp_all, run_lp_all = _pool_logprob(ref_lp_parts), _pool_logprob(run_lp_parts)
    kl_all, mass_all = q4().np.concatenate(kls), q4().np.concatenate(masses)
    top1_pct = 100.0 * top1 / max(1, total)
    top1_strict_pct = 100.0 * top1_strict / max(1, total)
    results["chunks"].sort(key=lambda c: c["id"])
    results.update({"rows": total, "kl_all_mean": float(kl_all.mean()), "kl_all_p99": _percentile(kl_all, 99),
                    "kl_max": float(kl_all.max()), "top1_pct": top1_pct, "top1_strict_pct": top1_strict_pct,
                    "support_mass_min": float(mass_all.min()), "nonfinite": nonfinite,
                    "identical_files": sum(1 for c in results["chunks"] if c["same_bytes"]),
                    "ref_metrics": {"arm": results["ref"]["label"], "dir": results["ref_tf"], "rows": total,
                                    "ppl": ref_lp_all["ppl"], "mean_logprob": ref_lp_all["mean_logprob"],
                                    "clamped": ref_lp_all["clamped"], "topk_width": ref_lp_all["topk_width"]},
                    "run_metrics": {"arm": results["run"]["label"], "dir": results["run_tf"], "rows": total,
                                    "ppl": run_lp_all["ppl"], "mean_logprob": run_lp_all["mean_logprob"],
                                    "clamped": run_lp_all["clamped"], "topk_width": run_lp_all["topk_width"]}})
    ref_ppl, run_ppl = ref_lp_all["ppl"], run_lp_all["ppl"]
    results["delta_ppl_pct"] = 100.0 * (run_ppl - ref_ppl) / ref_ppl if ref_ppl else float("inf")

    def gate(name, ok, detail, kind="gate"):
        results["gates"].append({"gate": name, "ok": bool(ok), "detail": detail, "kind": kind})

    stale = ids_pin_mismatches({sid: jobs[sid] for sid in ids})
    gate("G0-COVERAGE", len(ids) == len(jobs) and not stale,
         f"{len(ids)} chunks scored of {len(jobs)} in the job manifest, {len(missing)} only on one side"
         + (f"; {len(stale)} ids file(s) no longer match their pin: "
            + "; ".join(f"{sid} {why}" for sid, why in stale[:4]) if stale
            else "; every pinned ids file still matches its sha256"))
    odd = [c["id"] for c in results["chunks"]
           if not (math.isfinite(c["ref_ppl"]) and math.isfinite(c["run_ppl"]))]
    gate("G0-SHAPE", not odd,
         f"{len(ids)} chunks hold their job's row counts; {len(odd)} with a non-finite PPL"
         + (f": {', '.join(odd[:8])}" if odd else ""))
    gate("G1-IDENTITY", results["identical_files"] == len(ids),
         f"{results['identical_files']} of {len(ids)} tf.bin files byte identical between the arms (rule 55)"
         + ("" if same_config else " (informational: two configurations are meant to differ; --same-config "
                                   "makes a warm rerun's identity a gate)"),
         kind="gate" if same_config else "info")
    gate("G2-NAN", nonfinite == 0, f"non-finite values and gen.json NaN flags across both arms: {nonfinite}")
    gate("G4-PPL", results["delta_ppl_pct"] <= bars["dppl_pct"],
         f"signed delta PPL (run - ref) / ref {results['delta_ppl_pct']:+.3f} % "
         f"(ref {ref_ppl:.6f}, run {run_ppl:.6f}), bar <= +{bars['dppl_pct']:g} % "
         f"(operator engine-parity bar, one sided: a better run is never a failure)")
    gate("G4-KL-MEAN", results["kl_all_mean"] <= bars["kl_mean"],
         f"mean KL {results['kl_all_mean']:.3e}, bar <= {bars['kl_mean']:g} (operator engine-parity bar)")
    gate("G4-KL-P99", results["kl_all_p99"] <= bars["kl_p99"],
         f"p99 KL {results['kl_all_p99']:.3e}, bar <= {bars['kl_p99']:g} (operator engine-parity bar)")
    gate("G4-TOP1", top1_pct >= bars["top1_pct"],
         f"teacher-forced top-1 {top1_pct:.3f} % (strict {top1_strict_pct:.3f} %), "
         f"bar >= {bars['top1_pct']:g} % (operator engine-parity bar)")
    for spec in quant_reference or ():
        label, _, path = spec.partition("=")
        if not label or not path:
            raise SystemExit(f"--quant-reference {spec!r} is not LABEL=DIR")
        other = tf_bins(tf_dir(path))
        shared = [sid for sid in ids if sid in other]
        if not shared:
            results["quant_reference"].append({"label": label, "dir": path, "rows": 0,
                                              "note": "no shared chunk id"})
            continue
        parts = []
        for sid in shared:
            other_seq, run_seq = arm_seq(tf_dir(path), sid), arm_seq(run_tf, sid)
            parts.append(pair_metrics(other_seq, run_seq, min(other_seq.P, run_seq.P), k, tie_eps)["kl"])
        flat = q4().np.concatenate(parts)
        results["quant_reference"].append({"label": label, "dir": path, "rows": int(flat.size),
                                           "kl_mean": float(flat.mean()), "kl_p99": _percentile(flat, 99),
                                           "note": "report only: bars for a quant-versus-reference pair "
                                                   "are the operator's"})
    results["passed"] = all(g["ok"] for g in results["gates"] if g["kind"] == "gate")
    results["bars_source"] = ("the operator's engine-parity bars of 2026-11-22 (one sided on PPL): "
                              "signed delta PPL <= +0.5 %, mean KL <= 0.02, p99 KL <= 1.0, top-1 >= 99 %")
    results["percentile_method"] = PERCENTILE_METHOD
    return results


def _pool_logprob(parts: list) -> dict:
    """One PPL for a set of chunk results: the row-weighted mean of the per-chunk mean logprobs."""
    rows = sum(p["rows"] for p in parts)
    mean_lp = sum(p["mean_logprob"] * p["rows"] for p in parts) / max(1, rows)
    try:
        ppl = math.exp(-mean_lp)
    except OverflowError:
        ppl = float("inf")
    return {"rows": rows, "mean_logprob": mean_lp, "ppl": ppl,
            "clamped": sum(p["clamped"] for p in parts),
            "topk_width": min((p["topk_width"] for p in parts), default=0)}


def print_report(results: dict) -> None:
    """The table: per arm PPL (absolute), then the comparison numbers the bars are about."""
    ref, run = results["ref_metrics"], results["run_metrics"]
    print(f"quality gate: REF {ref['arm']}  {results['ref_tf']}")
    print(f"              RUN {run['arm']}  {results['run_tf']}")
    print(f"jobs: {len(results['chunks'])} chunks, {results['rows']} scored positions, top-{results['k']} "
          f"support, tie-eps {results['tie_eps']:g}")
    print(f"{'metric':<34}{'REF':>16}{'RUN':>16}")
    print(f"{'scored positions':<34}{ref['rows']:>16}{run['rows']:>16}")
    print(f"{'PPL (absolute, exp of mean logprob)':<34}{ref['ppl']:>16.6f}{run['ppl']:>16.6f}")
    print(f"{'mean logprob of the target':<34}{ref['mean_logprob']:>16.6f}{run['mean_logprob']:>16.6f}")
    print(f"{'top-K support width':<34}{ref['topk_width']:>16}{run['topk_width']:>16}")
    print(f"{'targets outside top-K (clamped)':<34}{ref['clamped']:>16}{run['clamped']:>16}")
    print(f"delta PPL: RUN against REF {results['delta_ppl_pct']:+.3f} % "
          f"(bar <= +{results['bars']['dppl_pct']:g} %, one sided: a better run never fails it)")
    print(f"RUN against REF: top-1 {results['top1_pct']:.3f} % (strict {results['top1_strict_pct']:.3f} %), "
          f"KL mean {results['kl_all_mean']:.3e}, p99 {results['kl_all_p99']:.3e}, max {results['kl_max']:.3e}, "
          f"support mass min {results['support_mass_min']:.4f}")
    if results["kl_all_mean"] < 0:
        print("note: a negative mean KL is the top-K support truncation (mass below 1), not a gain on REF")
    for chunk in results["chunks"]:
        if chunk["nonfinite"] or chunk["ref_clamped"] or chunk["run_clamped"]:
            print(f"  {chunk['id']}: non-finite {chunk['nonfinite']}, clamped rows ref {chunk['ref_clamped']} / "
                  f"run {chunk['run_clamped']}, ref PPL {chunk['ref_ppl']:.6f} / run PPL {chunk['run_ppl']:.6f}")
    for gate in results["gates"]:
        tag = "INFO" if gate["kind"] == "info" else ("PASS" if gate["ok"] else "FAIL")
        print(f"GATE {gate['gate']} {tag} {gate['detail']}")
    for item in results["quant_reference"]:
        extra = f" mean KL {item['kl_mean']:.3e}, p99 {item['kl_p99']:.3e}" if "kl_mean" in item else ""
        print(f"INFO quant reference {item['label']} ({item['rows']} rows):{extra} {item['note']}")
    print(f"bars: {results['bars_source']}")
    print(f"percentile: {results['percentile_method']}")
    print(f"LABEL {results['unsloth_reference']}")
    counted = [g for g in results["gates"] if g["kind"] == "gate"]
    print(f"overall: {'PASS' if results['passed'] else 'FAIL'} "
          f"({sum(1 for g in counted if g['ok'])}/{len(counted)} gates passed)")


# ------------------------------------------------------------------ command line
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="nemochonk_quality_gate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true",
                      help="cut and tokenise the reference chunks and write chunks.json (offline, no GPU)")
    mode.add_argument("--run", action="store_true",
                      help="run the teacher-forced probe over the prepared chunks (needs the GPU)")
    mode.add_argument("--compare", action="store_true",
                      help="compare two arm output directories and print the quality table")
    ap.add_argument("--dry-run", action="store_true", help="with --run: print the probe command, run nothing")
    ap.add_argument("--out", help="prepare: reference directory (default out/quality_gate_reference); "
                                  "run: arm directory (default out/quality_gate_run_<timestamp>)")
    ap.add_argument("--manifest", help="prepare chunks.json (--run needs it; --compare may use it)")
    ap.add_argument("--corpus", help=f"UTF-8 text the chunks are cut from (default {DEFAULT_CORPUS})")
    ap.add_argument("--corpus-sha256", help="refuse a corpus whose digest differs")
    ap.add_argument("--created", default=None,
                    help="prepare: the ISO timestamp written into chunks.json (default now). Pin it to "
                         "reproduce a manifest byte for byte; the git head in the file still moves with "
                         "every commit")
    ap.add_argument("--chunk-file", help="JSON with pinned chunks (text or path per entry, optional tokens)")
    ap.add_argument("--gguf", help="GGUF whose tokenizer supplies the ids (else $NEMOCHONK_GGUF)")
    ap.add_argument("--tokenizer-dir", help="pack or converted tokenizer directory (else $NEMOCHONK_TOKENIZER_DIR)")
    ap.add_argument("--num-chunks", type=int, default=NUM_CHUNKS, help=f"chunks to cut (default {NUM_CHUNKS})")
    ap.add_argument("--chunk-tokens", type=int, default=CHUNK_TOKENS,
                    help=f"ids per chunk, prompt plus scored tail (default {CHUNK_TOKENS})")
    ap.add_argument("--prompt-tokens", type=int, default=PROMPT_TOKENS,
                    help=f"leading prompt ids that are not scored (default {PROMPT_TOKENS})")
    ap.add_argument("--probe-bin", default=DEFAULT_PROBE, help=f"probe binary (default {DEFAULT_PROBE})")
    ap.add_argument("--allow-other-probe", action="store_true",
                    help="run a probe whose sha256 is not the pinned one")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"model directory (default {DEFAULT_MODEL})")
    ap.add_argument("--topk", type=int, default=TOPK, help=f"top-K logits per row (default {TOPK})")
    ap.add_argument("--ctx", type=int, default=0,
                    help="probe context limit (default 0: the smallest power of two, at least 2048, that "
                         "holds the longest job)")
    ap.add_argument("--probe-chunk", type=int, default=0, help="probe --chunk prefill size (default 0: the engine's)")
    ap.add_argument("--gpu-ids", default="0,1", help="cards the probe may use (default 0,1)")
    ap.add_argument("--cpu-threads", type=int, default=7, help="probe CPU threads (default 7)")
    ap.add_argument("--kv", default="bf16", choices=("bf16", "q8_0"), help="probe KV type (default bf16)")
    ap.add_argument("--timeout", type=float, default=7200.0, help="probe timeout in seconds")
    ap.add_argument("--ref-dir", help="compare: reference arm directory")
    ap.add_argument("--run-dir", help="compare: the arm under test (RUN)")
    ap.add_argument("--ref-label", help="compare: name of the reference arm in the table")
    ap.add_argument("--run-label", help="compare: name of the RUN arm in the table")
    ap.add_argument("--same-config", action="store_true",
                    help="compare: both arms are one configuration, so G1 identity is a gate (rule 55)")
    ap.add_argument("--allow-width-mismatch", action="store_true",
                    help="compare: score the narrower top-K support when the arms were run with different --topk "
                         "(the KL is then over unequal support, so this is a deliberate downgrade)")
    ap.add_argument("--k", type=int, default=TOPK, help=f"top-K of the KL support (default {TOPK})")
    ap.add_argument("--tie-eps", type=float, default=0.0,
                    help="reference logit slack that still counts a different argmax as agreement")
    ap.add_argument("--dppl", type=float, default=BARS["dppl_pct"], help="delta PPL bar in percent")
    ap.add_argument("--kl-mean", type=float, default=BARS["kl_mean"], help="mean KL bar")
    ap.add_argument("--kl-p99", type=float, default=BARS["kl_p99"], help="p99 KL bar")
    ap.add_argument("--top1", type=float, default=BARS["top1_pct"], help="top-1 bar in percent")
    ap.add_argument("--quant-reference", action="append", default=[],
                    help="LABEL=DIR of a higher-precision arm, printed report only")
    ap.add_argument("--json-out", help="where the compare result goes (default <run-dir>/compare.json)")
    args = ap.parse_args(argv)
    if args.dry_run and not args.run:
        ap.error("--dry-run belongs to --run")
    for name in ("num_chunks", "chunk_tokens", "prompt_tokens", "topk", "k", "cpu_threads"):
        if getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be positive")
    if args.chunk_tokens <= args.prompt_tokens:
        ap.error("--chunk-tokens must be larger than --prompt-tokens")
    for name in ("dppl", "kl_mean", "kl_p99", "top1"):
        if getattr(args, name) < 0:
            ap.error(f"--{name.replace('_', '-')} cannot be negative")
    if args.prepare and not (args.gguf or args.tokenizer_dir or os.environ.get("NEMOCHONK_GGUF")
                             or os.environ.get("NEMOCHONK_TOKENIZER_DIR")):
        ap.error("--prepare needs --gguf or --tokenizer-dir to turn the chunk text into ids "
                 "(--chunk-file pins the text, and its ids are still tokenised here)")
    if args.run:
        if not args.manifest:
            ap.error("--run needs --manifest: the chunks.json --prepare wrote")
        if not Path(args.manifest).is_file():
            ap.error(f"--manifest {args.manifest}: no such file")
        cards = [g.strip() for g in args.gpu_ids.split(",") if g.strip()]
        if not cards or not all(g.isdigit() for g in cards):
            ap.error("--gpu-ids takes a comma separated list of card numbers, for example 0,1")
    if args.compare and (not args.ref_dir or not args.run_dir):
        ap.error("--compare needs --ref-dir and --run-dir")
    for path in (args.ref_dir, args.run_dir):
        if path and not Path(path).exists():
            ap.error(f"{path}: no such directory")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.prepare:
        tok, meta = load_tokenizer(args.gguf, args.tokenizer_dir)
        out = Path(args.out) if args.out else ROOT / "out" / "quality_gate_reference"
        manifest = prepare(out, lambda text: token_ids(tok, text), corpus=args.corpus,
                           corpus_sha256=args.corpus_sha256, chunk_file=args.chunk_file,
                           num_chunks=args.num_chunks, chunk_tokens=args.chunk_tokens,
                           prompt_tokens=args.prompt_tokens, tokenizer=meta, created=args.created)
        print_manifest(manifest, out / "chunks.json")
        return 0
    if args.run:
        manifest_path = Path(args.manifest)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        out = Path(args.out) if args.out else ROOT / "out" / f"quality_gate_run_{time.strftime('%Y%m%dT%H%M%S')}"
        record = run_probes(out, manifest, manifest_path.parent, probe=args.probe_bin, model=args.model,
                            topk=args.topk, ctx=args.ctx,
                            gpu_ids=tuple(int(g) for g in args.gpu_ids.split(",") if g.strip()),
                            cpu_threads=args.cpu_threads, kv=args.kv, probe_chunk=args.probe_chunk,
                            dry_run=args.dry_run, timeout=args.timeout,
                            require_pin=not args.allow_other_probe)
        print_run_plan(record)
        if args.dry_run:
            print("dry run: the probe was not executed and nothing was written")
            return 0
        print(f"record: {out / 'run_manifest.json'}")
        return 0 if record.get("exit") == 0 else 1
    bars = {"dppl_pct": args.dppl, "kl_mean": args.kl_mean, "kl_p99": args.kl_p99, "top1_pct": args.top1}
    jobs, source = resolve_jobs(args.manifest, (args.ref_dir, args.run_dir))
    for sid, job in jobs.items():
        if job.get("ids_file") and not job.get("ids_path"):
            base = Path(args.manifest).parent if args.manifest else None
            if base is not None:
                job["ids_path"] = str((base / job["ids_file"]).resolve())
    results = compare_arms(args.ref_dir, args.run_dir, jobs=jobs, k=args.k, tie_eps=args.tie_eps, bars=bars,
                           same_config=args.same_config, ref_label=args.ref_label, run_label=args.run_label,
                           quant_reference=args.quant_reference,
                           manifest_dir=Path(args.manifest).parent if args.manifest else None,
                           allow_width_mismatch=args.allow_width_mismatch)
    results["jobs_source"] = source
    print_report(results)
    out = Path(args.json_out) if args.json_out else Path(args.run_dir) / "compare.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"json: {out}")
    return 0 if results["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())