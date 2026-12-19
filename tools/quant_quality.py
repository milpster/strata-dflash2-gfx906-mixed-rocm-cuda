#!/usr/bin/env python3
"""The quant quality yardstick (MODEL-UPDATE.md, Phase 0): teacher-forced top-1 agreement and KL of a quant against
Q8_0, on one fixed text set (data/quant_quality/v1: code, docs, English, other languages, an agent transcript).

    python tools/quant_quality.py ids --tokenizer DIR [--set data/quant_quality/v1] [--out set.ids.json]
        tokenizes the set (each segment cut to --seg-tokens, default 1000) - the ids file is committed with the set
        (data/quant_quality/v1/set.ids.json), so a box without the tokenizer scores the same positions
    python tools/quant_quality.py run --config CFG.json --out RUN.tsv [--ids set.ids.json] [--env K=V ...] [--gpu-experts]
        one `strata --serve` engine (the config's exe and args), every segment one request whose tokens are all read
        through the decode windows (--short-read), where STRATA_LOGPOS / STRATA_LOGPOS_TOPK=64 write, per position,
        the log-probability of the text's next token and the 64 most likely tokens.  Fixed: the experts on the CPU
        (one VRAM slot, --expert-cache 1: the verify windows need a profile-filled tier, so the config must have
        --expert-profile; --gpu-experts: 1500 slots), no expert adaptation, no PCIe share, no suffix drafts, no prompt
        cache, FP16 K/V, STRATA_ROUTE_TAIL_SKIP=0, STRATA_PREFILL_CPU_SHARE=0.  RUN.tsv + RUN.tsv.seg.json (line ranges).
    python tools/quant_quality.py compare REF.tsv RUN.tsv [...]   (REF = the Q8_0 run)
        per segment and overall: top-1 agreement (same argmax), mean / p99 KL(REF || RUN) over REF's 64 most likely
        tokens (both renormalized to that set; a token RUN does not list gets RUN's 64th log-probability), and the
        perplexity of the text under each.
    python tools/quant_quality.py compare REF.tsv RUN.tsv --strict-coverage --ids set.ids.json [--json OUT.json]
        the opt-in strict coverage check on top of the same comparison: every arm must carry exactly the expected
        (q, ids[q+1]) keys, q = 0..n-2, for the frozen ids file's segments in their frozen order, with each arm's
        .seg.json slices claimed, ordered and non-overlapping and every row typed and valid.  The comparison is the
        same code; the strict document keeps the unrounded numbers for the gate check.  This is an offline check of
        files already on disk: it binds the ids file and the TSV bytes it was given, and it says plainly that the
        capture behind the files (engine pins, helper usage, effective pass) is not bound, so it clears nothing.

The RUN.tsv rows are the engine's STRATA_LOGPOS format: pos, target id, logp(target), argmax id, logp(argmax),
argmax==target, logp(<|im_end|>), logp(target without <|im_end|>), then 64 `id:logp` fields (natural log).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
SET_DIR = HERE.parent / "data" / "quant_quality" / "v1"
SEGMENTS = ["code", "docs", "english", "multilingual", "agent"]
TOPK = 64
FIXED = ["--expert-cache", "1", "--adapt-every", "100000", "--pcie-frac", "0", "--suffix-draft", "0",
         "--prompt-cache", "0", "--kv", "fp16"]
FIXED_ENV = {"STRATA_ROUTE_TAIL_SKIP": "0", "STRATA_PREFILL_CPU_SHARE": "0", "STRATA_PCIE_FRAC_DEFAULT": "old"}
# config args the yardstick replaces (value-taking) or drops (flags)
DROP_VALUE = {"--expert-cache", "--adapt-every", "--pcie-frac", "--suffix-draft", "--prompt-cache", "--max-context",
              "--prefill", "--prompt-cache-every", "--short-read", "--conversation-cache-mib", "--eos-ids",
              "--kv", "--kv-resident"}   # (--resident-budget-gib stays: a PC whose RAM does not hold the experts)
DROP_FLAG = {"--serve", "--vision", "--resident-experts", "--resident-cpu-experts"}


# ------------------------------------------------------------------------------------------------ ids
def cmd_ids(a) -> int:
    sys.path.insert(0, str(HERE))
    import strata_tokenizer as ST  # noqa: E402
    tp = pathlib.Path(a.tokenizer)
    vocab = json.loads((tp / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    tok = ST.Tokenizer(toks, (tp / "merges.txt").read_text(encoding="utf-8").split("\n"),
                       json.loads((tp / "token_type.json").read_text()))
    segs = []
    for name in SEGMENTS:
        text = (pathlib.Path(a.set) / f"{name}.txt").read_text(encoding="utf-8")
        ids = tok.encode(text, parse_special=(name == "agent"))
        if len(ids) < a.seg_tokens:
            raise SystemExit(f"{name}: only {len(ids)} tokens (< {a.seg_tokens})")
        segs.append({"name": name, "ids": ids[:a.seg_tokens]})
        print(f"{name}: {len(ids)} tokens, kept {a.seg_tokens}")
    out = pathlib.Path(a.out or (pathlib.Path(a.set) / "set.ids.json"))
    out.write_text(json.dumps({"version": pathlib.Path(a.set).name, "seg_tokens": a.seg_tokens, "vocab_size": len(toks), "segments": segs}))
    print(f"wrote {out}")
    return 0


# ------------------------------------------------------------------------------------------------ run
def mem_available_gb() -> float:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    except OSError:
        pass
    return float("inf")


def engine_args(cfg: dict, gpu_experts, seg_tokens: int) -> list[str]:
    base, out, i = list(cfg["args"]), [], 0
    while i < len(base):
        x = base[i]
        if x in DROP_FLAG:
            i += 1
            continue
        if x in DROP_VALUE:
            i += 2
            continue
        out.append(x)
        i += 1
    fixed = list(FIXED)
    if gpu_experts:
        fixed[1] = gpu_experts if isinstance(gpu_experts, str) else "1500"
    return [cfg["exe"], "--serve", *out, *fixed, "--max-context", str(seg_tokens + 512),
            "--short-read", str(seg_tokens + 64), "--prefill", "512"]


def check_ids_vocab(st: dict, cfg: dict, ids_path: str) -> None:
    """A wrong ids file fails here, loudly: every id must be inside the model's vocabulary (the vocabulary of the config's tokenizer
    folder when it names one, else the size the ids file recorded when `ids` made it), or the run reads nonsense - the committed
    data/quant_quality/v1/set.ids.json is tokenized for Qwen (ids up to 248,069), not for DeepSeek's 129,280."""
    vocab = None
    tdir = cfg.get("tokenizer")
    if tdir and (pathlib.Path(tdir) / "vocab.json").is_file():
        vocab = len(json.loads((pathlib.Path(tdir) / "vocab.json").read_text(encoding="utf-8")))
    elif st.get("vocab_size"):
        vocab = int(st["vocab_size"])
    if not vocab:
        return
    for s in st["segments"]:
        mx = max(s["ids"]) if s["ids"] else -1
        if mx >= vocab:
            raise SystemExit(f"{ids_path}: segment '{s['name']}' has token id {mx} >= the model's vocabulary ({vocab}): this ids file was "
                             f"made with another tokenizer; make one with `quant_quality.py ids --tokenizer <the model's tokenizer folder>`")


def cmd_run(a) -> int:
    cfg = json.load(open(a.config, encoding="utf-8-sig"))
    st = json.load(open(a.ids))
    check_ids_vocab(st, cfg, a.ids)
    out = pathlib.Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    env = dict(os.environ)
    env.update(cfg.get("env", {}))
    if cfg.get("lib_dirs"):
        env["LD_LIBRARY_PATH"] = ":".join(cfg["lib_dirs"] + [env.get("LD_LIBRARY_PATH", "")])
    env.update(FIXED_ENV)
    for kv in a.env or []:
        k, _, v = kv.partition("=")
        env[k] = v
    env["STRATA_LOGPOS"] = str(out)
    env["STRATA_LOGPOS_TOPK"] = str(TOPK)
    if mem_available_gb() < a.min_free_gb:
        raise SystemExit(f"only {mem_available_gb():.0f} GB available (< {a.min_free_gb}): not starting an engine")
    args = engine_args(cfg, a.gpu_experts, st["seg_tokens"])
    if a.wrap:
        args = a.wrap.split() + args
    errf = open(str(out) + ".stderr.txt", "w")
    print("engine:", " ".join(args), flush=True)
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, text=True,
                         cwd=cfg.get("cwd"), env=env, bufsize=1)
    for line in p.stdout:
        if line.startswith("READY"):
            break
    else:
        raise SystemExit(f"the engine ended before READY (exit {p.wait()}); see {out}.stderr.txt")
    segs, info = [], []

    def lines() -> int:
        return sum(1 for _ in open(out)) if out.exists() else 0

    for s in st["segments"]:
        n0, t0 = lines(), time.time()
        p.stdin.write("GEN 1 " + ",".join(map(str, s["ids"])) + "\n")
        p.stdin.flush()
        done = None
        for line in p.stdout:
            if line.startswith(("DONE", "ERR")):
                done = line.strip()
                break
        if done is None or not done.startswith("DONE") or "nonfinite" in done:
            p.kill()
            raise SystemExit(f"{s['name']}: the engine answered {done!r}; see {out}.stderr.txt")
        n1 = lines()
        segs.append({"name": s["name"], "first_line": n0, "end_line": n1})
        info.append(f"{s['name']}: {n1 - n0} positions, {time.time() - t0:.1f} s")
        print(info[-1], flush=True)
        if n1 - n0 < len(s["ids"]) // 2:
            p.kill()
            raise SystemExit(f"{s['name']}: only {n1 - n0} positions were scored (the prompt took the batched path?)")
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    try:
        p.wait(timeout=600)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    errf.close()
    # same drain as the prompt path: the end-of-run summary rides stdout after QUIT
    pathlib.Path(str(out) + ".summary.txt").write_text(p.stdout.read())
    err = pathlib.Path(str(out) + ".stderr.txt").read_text(errors="replace")
    cache = [l for l in err.splitlines() if "expert cache" in l][:3]
    pathlib.Path(str(out) + ".seg.json").write_text(json.dumps({"segments": segs, "config": a.config,
                                                                 "args": args, "env": a.env or [],
                                                                 "expert_cache_lines": cache}, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ prompt path
PROMPT_LENS = (256, 512, 768, 1000)


def cmd_prompt(a) -> int:
    """The batched prompt path's answer: every segment's first 256 / 512 / 768 / 1000 tokens as a prompt (one request
    each, no prompt cache), and the logits after it (STRATA_DUMP_FIRST_LOGITS: float32, the whole vocabulary)."""
    cfg = json.load(open(a.config, encoding="utf-8-sig"))
    st = json.load(open(a.ids))
    out = pathlib.Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("first.*"):
        f.unlink()
    env = dict(os.environ)
    env.update(cfg.get("env", {}))
    if cfg.get("lib_dirs"):
        env["LD_LIBRARY_PATH"] = ":".join(cfg["lib_dirs"] + [env.get("LD_LIBRARY_PATH", "")])
    env.update(FIXED_ENV)
    for kv in a.env or []:
        k, _, v = kv.partition("=")
        env[k] = v
    env["STRATA_DUMP_FIRST_LOGITS"] = str(out / "first")
    if mem_available_gb() < a.min_free_gb:
        raise SystemExit(f"only {mem_available_gb():.0f} GB available (< {a.min_free_gb}): not starting an engine")
    args = engine_args(cfg, a.gpu_experts, max(PROMPT_LENS))
    k = args.index("--short-read")
    del args[k:k + 2]                      # the default (64): these prompts take the batched prompt path
    k = args.index("--prefill")
    args[k + 1] = "auto"
    if a.kv:
        k = args.index("--kv")
        args[k + 1] = a.kv
    if a.wrap:
        args = a.wrap.split() + args
    errf = open(out / "stderr.txt", "w")
    print("engine:", " ".join(args), flush=True)
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, text=True,
                         cwd=cfg.get("cwd"), env=env, bufsize=1)
    for line in p.stdout:
        if line.startswith("READY"):
            break
    else:
        raise SystemExit(f"the engine ended before READY (exit {p.wait()}); see {out}/stderr.txt")
    lens = [int(x) for x in a.lens.split(",")] if a.lens else PROMPT_LENS
    index = []
    for s in st["segments"]:
        for n in lens:
            p.stdin.write("GEN 1 " + ",".join(map(str, s["ids"][:n])) + "\n")
            p.stdin.flush()
            done = None
            for line in p.stdout:
                if line.startswith(("DONE", "ERR")):
                    done = line.strip()
                    break
            if done is None or not done.startswith("DONE") or "nonfinite" in done:
                p.kill()
                raise SystemExit(f"{s['name']} {n}: the engine answered {done!r}")
            index.append({"segment": s["name"], "tokens": n})
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    try:
        p.wait(timeout=600)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    errf.close()
    # the engine's end-of-run summary (window sizes, the per-T cost table) goes to stdout after
    # QUIT (generate.cpp:26160-, on the serve path too) - drain the pipe or the lines are lost
    pathlib.Path(out / "summary.txt").write_text(p.stdout.read())
    (out / "index.json").write_text(json.dumps({"requests": index, "args": args, "env": a.env or []}, indent=1))
    print(f"{len(index)} prompts")
    return 0


def cmd_pcompare(a) -> int:
    import numpy as np
    ref = pathlib.Path(a.ref)
    idx = json.loads((ref / "index.json").read_text())["requests"]

    def logp(d, i):
        x = np.fromfile(d / f"first.{i}", dtype=np.float32).astype(np.float64)
        x -= x.max()
        return x - np.log(np.exp(x).sum())

    print(f"reference: {ref}")
    for run in a.runs:
        r = pathlib.Path(run)
        kls, agree = [], 0
        for i in range(len(idx)):
            if not (r / f"first.{i}").exists():
                continue
            lr, la = logp(ref, i), logp(r, i)
            pr = np.exp(lr)
            kls.append(float((pr * (lr - la)).sum()))
            agree += int(lr.argmax() == la.argmax())
        kls.sort()
        n = len(kls)
        print(f"{r.name:40s} prompts {n:3d}  top-1 {100 * agree / max(n, 1):6.2f}%  KL mean {sum(kls) / max(n, 1):.5f}  "
              f"median {kls[n // 2] if n else float('nan'):.5f}  max {kls[-1] if n else float('nan'):.5f}")
    return 0


# ------------------------------------------------------------------------------------------------ compare
def read_run(path: str) -> dict:
    rows = open(path).read().splitlines()
    segs = json.load(open(path + ".seg.json"))["segments"]
    out = {}
    for s in segs:
        d = {}
        for line in rows[s["first_line"]:s["end_line"]]:
            f = line.split("\t")
            if len(f) < 8 + TOPK:
                continue
            d[int(f[0])] = (int(f[1]), float(f[2]), int(f[3]), [(int(x), float(y)) for x, y in
                                                                (z.split(":") for z in f[8:8 + TOPK])])
        out[s["name"]] = d
    return out


def compare(ref: dict, run: dict) -> dict:
    res, allk, tot = {}, [], {"n": 0, "agree": 0, "nll_r": 0.0, "nll_a": 0.0, "kl": 0.0}
    for name, rr in ref.items():
        ra = run.get(name, {})
        pos = sorted(set(rr) & set(ra))
        n = agree = 0
        kls, nll_r, nll_a = [], 0.0, 0.0
        for q in pos:
            tr, lr, topr, kr = rr[q]
            ta, la, topa, ka = ra[q]
            if tr != ta:
                raise SystemExit(f"{name} pos {q}: target {tr} != {ta} (not the same text)")
            n += 1
            agree += topr == topa
            nll_r -= lr
            nll_a -= la
            da = dict(ka)
            floor = min(b for _, b in ka)
            pr = [math.exp(b) for _, b in kr]
            pa = [math.exp(da.get(i, floor)) for i, _ in kr]
            sr, sa = sum(pr), sum(pa)
            kls.append(sum((x / sr) * math.log((x / sr) / (y / sa)) for x, y in zip(pr, pa) if x > 0))
        allk += kls
        if n:
            res[name] = {"positions": n, "top1": agree / n, "kl": sum(kls) / n,
                         "ppl_ref": math.exp(nll_r / n), "ppl": math.exp(nll_a / n)}
        tot["n"] += n
        tot["agree"] += agree
        tot["nll_r"] += nll_r
        tot["nll_a"] += nll_a
        tot["kl"] += sum(kls)
    n = max(tot["n"], 1)
    allk.sort()
    res["all"] = {"positions": tot["n"], "top1": tot["agree"] / n, "kl": tot["kl"] / n,
                  "kl_p99": allk[int(0.99 * (len(allk) - 1))] if allk else float("nan"),
                  "ppl_ref": math.exp(tot["nll_r"] / n), "ppl": math.exp(tot["nll_a"] / n)}
    return res


def cmd_compare(a) -> int:
    ref = read_run(a.ref)
    print(f"reference: {a.ref}")
    print(f"{'run':40s} {'segment':13s} {'pos':>5s} {'top1':>7s} {'KL':>8s} {'KL p99':>8s} {'PPL':>7s} {'PPL ref':>7s}")
    allres = {}
    for path in a.runs:
        r = compare(ref, read_run(path))
        allres[path] = r
        for seg, v in r.items():
            if seg != "all" and not a.segments:
                continue
            print(f"{pathlib.Path(path).name[:40]:40s} {seg:13s} {v['positions']:5d} {100 * v['top1']:6.2f}% "
                  f"{v['kl']:8.5f} {v.get('kl_p99', float('nan')):8.4f} {v['ppl']:7.3f} {v['ppl_ref']:7.3f}")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(allres, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ strict coverage
class StrictError(Exception):
    """A strict coverage violation: the files do not carry exactly the expected keys."""


ROW_FIELDS = 8 + TOPK
INT_RE = re.compile(r"^[0-9]+$")
NUM_RE = re.compile(r"^-?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _int_field(text: str, path: str, where: str) -> int:
    if not INT_RE.match(text):
        raise StrictError(f"{path}: {where}: {text!r} is not a plain non-negative integer")
    return int(text)


def _num_field(text: str, path: str, where: str) -> float:
    if not NUM_RE.match(text):
        raise StrictError(f"{path}: {where}: {text!r} is not a plain finite number")
    value = float(text)
    if not math.isfinite(value):
        raise StrictError(f"{path}: {where}: {text!r} is not a finite number")
    return value


def read_ids_strict(path: str) -> dict:
    """The frozen ids file, typed: a string version, an integer seg_tokens >= 2, segments whose names are unique and
    whose ids are non-negative integers (each at least two, or no (q, ids[q+1]) key would exist)."""
    try:
        raw = pathlib.Path(path).read_bytes()
    except OSError as e:
        raise StrictError(f"{path}: the ids file cannot be read ({e})")
    try:
        st = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise StrictError(f"{path}: the ids file is not readable JSON ({e})")
    if not isinstance(st, dict):
        raise StrictError(f"{path}: the ids file is not a JSON object")
    version = st.get("version")
    if not isinstance(version, str) or not version:
        raise StrictError(f"{path}: 'version' is missing or not a string")
    seg_tokens = st.get("seg_tokens")
    if not isinstance(seg_tokens, int) or isinstance(seg_tokens, bool) or seg_tokens < 2:
        raise StrictError(f"{path}: 'seg_tokens' is missing or not an integer >= 2")
    vocab = st.get("vocab_size")
    if vocab is not None and (not isinstance(vocab, int) or isinstance(vocab, bool) or vocab <= 0):
        raise StrictError(f"{path}: 'vocab_size' is present but not a positive integer")
    segs = st.get("segments")
    if not isinstance(segs, list) or not segs:
        raise StrictError(f"{path}: 'segments' is missing or empty")
    out, seen = [], set()
    for i, s in enumerate(segs):
        if not isinstance(s, dict):
            raise StrictError(f"{path}: segment {i} is not an object")
        name = s.get("name")
        if not isinstance(name, str) or not name:
            raise StrictError(f"{path}: segment {i} has no name")
        if name in seen:
            raise StrictError(f"{path}: segment name '{name}' appears twice")
        seen.add(name)
        ids = s.get("ids")
        if not isinstance(ids, list) or len(ids) < 2:
            raise StrictError(f"{path}: segment '{name}' needs at least 2 ids (one (q, ids[q+1]) key)")
        for j, t in enumerate(ids):
            if not isinstance(t, int) or isinstance(t, bool) or t < 0:
                raise StrictError(f"{path}: segment '{name}' id {j} is not a non-negative integer ({t!r})")
        if vocab and max(ids) >= vocab:
            raise StrictError(f"{path}: segment '{name}' has id {max(ids)} >= vocab_size {vocab}")
        out.append({"name": name, "ids": list(ids)})
    return {"path": str(path), "sha256": sha256_bytes(raw), "version": version, "seg_tokens": seg_tokens,
            "vocab_size": vocab, "segments": out}


def expected_keys(seg: dict) -> list[tuple[int, int]]:
    """The keys a segment must carry, in order: q = 0..n-2 with the text's own next token as the target."""
    return [(q, seg["ids"][q + 1]) for q in range(len(seg["ids"]) - 1)]


def parse_row(path: str, lineno: int, line: str) -> dict:
    """One STRATA_LOGPOS row, typed: position, target, logp(target), argmax, logp(argmax), the argmax==target flag,
    two more natural-log fields, then exactly TOPK unique id:logp pairs."""
    fields = line.split("\t")
    if len(fields) != ROW_FIELDS:
        raise StrictError(f"{path}: row {lineno}: {len(fields)} tab-separated fields, expected {ROW_FIELDS}")
    where = f"row {lineno}"
    q = _int_field(fields[0], path, where + " position")
    target = _int_field(fields[1], path, where + " target")
    logp_target = _num_field(fields[2], path, where + " logp(target)")
    argmax = _int_field(fields[3], path, where + " argmax")
    logp_argmax = _num_field(fields[4], path, where + " logp(argmax)")
    flag = _int_field(fields[5], path, where + " argmax==target flag")
    if flag not in (0, 1):
        raise StrictError(f"{path}: {where}: the argmax==target flag is {flag}, expected 0 or 1")
    says = 1 if argmax == target else 0
    if flag != says:
        raise StrictError(f"{path}: {where}: the argmax==target flag is {flag} but target {target} and argmax {argmax} "
                          f"say {says}")
    _num_field(fields[6], path, where + " logp(<|im_end|>)")
    # The engine prints "nan" here when the target token has no <|im_end|>-stripped form; the field feeds no number in
    # the comparison, so it is the one place a literal nan is accepted, and only a literal nan (never inf, never
    # elsewhere): measured 10 such rows per arm in qq0218-F/N0/N1, all on the agent segment.
    if fields[7] != "nan":
        _num_field(fields[7], path, where + " logp(target without <|im_end|>)")
    pairs, seen = [], set()
    for j, field in enumerate(fields[8:], start=8):
        parts = field.split(":")
        if len(parts) != 2:
            raise StrictError(f"{path}: {where}: field {j + 1} {field!r} is not id:logp")
        tid = _int_field(parts[0], path, f"{where} field {j + 1} id")
        lp = _num_field(parts[1], path, f"{where} field {j + 1} logp")
        if tid in seen:
            raise StrictError(f"{path}: {where}: token {tid} appears twice in the top-{TOPK} list")
        seen.add(tid)
        pairs.append((tid, lp))
    if argmax not in seen:
        raise StrictError(f"{path}: {where}: argmax {argmax} is not in the top-{TOPK} list")
    return {"q": q, "target": target, "logp": logp_target, "argmax": argmax, "flag": flag,
            "logp_argmax": logp_argmax, "pairs": pairs, "line": lineno}


def read_segments(path: str, nrows: int, names: list[str]) -> tuple[list[dict], str]:
    """The sidecar's slices: exactly the ids file's segment names in its order, ordered and non-overlapping, and
    together covering every row of the TSV - a gap is an unclaimed row and refuses."""
    meta_path = pathlib.Path(str(path) + ".seg.json")
    if not meta_path.is_file():
        raise StrictError(f"{path}: {meta_path.name} is missing, so no segment slice is claimed")
    try:
        raw = meta_path.read_bytes()
    except OSError as e:
        raise StrictError(f"{meta_path}: cannot be read ({e})")
    try:
        meta = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise StrictError(f"{meta_path}: not readable JSON ({e})")
    segs = meta.get("segments") if isinstance(meta, dict) else None
    if not isinstance(segs, list) or not segs:
        raise StrictError(f"{meta_path}: 'segments' is missing or empty")
    got = []
    for i, s in enumerate(segs):
        if not isinstance(s, dict):
            raise StrictError(f"{meta_path}: segment {i} is not an object")
        name, first, end = s.get("name"), s.get("first_line"), s.get("end_line")
        if not isinstance(name, str) or not name:
            raise StrictError(f"{meta_path}: segment {i} has no name")
        for key, value in (("first_line", first), ("end_line", end)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise StrictError(f"{meta_path}: segment '{name}' {key} is not a non-negative integer")
        if end < first:
            raise StrictError(f"{meta_path}: segment '{name}' ends ({end}) before it begins ({first})")
        if end > nrows:
            raise StrictError(f"{meta_path}: segment '{name}' ends at {end} but the TSV has {nrows} rows")
        got.append({"name": name, "first_line": first, "end_line": end})
    order = [s["name"] for s in got]
    if order != names:
        raise StrictError(f"{meta_path}: segment order is {order}, the ids file's is {names}")
    if got[0]["first_line"] != 0:
        raise StrictError(f"{meta_path}: rows 0..{got[0]['first_line'] - 1} are unclaimed (the first slice starts at "
                          f"{got[0]['first_line']})")
    for prev, cur in zip(got, got[1:]):
        if cur["first_line"] < prev["end_line"]:
            raise StrictError(f"{meta_path}: the slices of '{prev['name']}' and '{cur['name']}' overlap "
                              f"({prev['first_line']}..{prev['end_line']} and {cur['first_line']}..{cur['end_line']})")
        if cur["first_line"] > prev["end_line"]:
            raise StrictError(f"{meta_path}: rows {prev['end_line']}..{cur['first_line'] - 1} are unclaimed")
    if got[-1]["end_line"] != nrows:
        raise StrictError(f"{meta_path}: rows {got[-1]['end_line']}..{nrows - 1} are unclaimed (the TSV has {nrows} rows)")
    return got, sha256_bytes(raw)


def check_segment_keys(path: str, seg: dict, rows: list[dict]) -> list[tuple[int, int]]:
    """One segment's rows must carry exactly (and in order) the keys the frozen ids file gives, one row per key."""
    name, want, ids = seg["name"], expected_keys(seg), seg["ids"]
    keys, seen = [], set()
    for r in rows:
        if r["q"] in seen:
            raise StrictError(f"{path}: segment '{name}': position {r['q']} appears more than once")
        seen.add(r["q"])
        keys.append((r["q"], r["target"]))
    if len(keys) != len(want):
        have, needed = set(keys), set(want)
        missing = [k for k in want if k not in have]
        extra = [k for k in keys if k not in needed]
        raise StrictError(f"{path}: segment '{name}': {len(keys)} rows, expected {len(want)} (q = 0..{len(want) - 1}); "
                          f"missing {len(missing)} (first: {missing[:3]}), extra {len(extra)} (first: {extra[:3]})")
    if keys != want:
        at = next(i for i, (a, b) in enumerate(zip(keys, want)) if a != b)
        shifted = [t for _, t in keys] == [ids[q] for q in range(len(ids) - 1)]
        why = ("every target is the text's own token at q, not the next one: the keys are shifted by one position"
               if shifted else "the targets are not the ids file's next-token ids")
        raise StrictError(f"{path}: segment '{name}': equal-count wrong keys ({len(keys)} rows, all expected count); "
                          f"first difference at q {want[at][0]}: expected target {want[at][1]}, got {keys[at][1]}; {why}")
    return keys


def read_run_strict(path: str, ids_st: dict) -> dict:
    """A RUN.tsv read the strict way: typed rows, claimed slices, and exactly the frozen keys in every segment."""
    p = pathlib.Path(path)
    if not p.is_file():
        raise StrictError(f"{path}: no such file")
    try:
        raw = p.read_bytes()
    except OSError as e:
        raise StrictError(f"{path}: cannot be read ({e})")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise StrictError(f"{path}: not UTF-8 text ({e})")
    if not text.strip():
        raise StrictError(f"{path}: the TSV has no rows")
    rows = text.splitlines()
    slices, meta_sha = read_segments(path, len(rows), [s["name"] for s in ids_st["segments"]])
    segments = {}
    for sl, seg in zip(slices, ids_st["segments"]):
        typed = [parse_row(path, i + 1, rows[i]) for i in range(sl["first_line"], sl["end_line"])]
        keys = check_segment_keys(path, seg, typed)
        segments[seg["name"]] = {"first_line": sl["first_line"], "end_line": sl["end_line"],
                                 "rows": typed, "keys": keys}
    return {"path": str(p.resolve()), "sha256": sha256_bytes(raw), "seg_json_sha256": meta_sha,
            "rows": len(rows), "segments": segments}


def run_rows_for_compare(run: dict) -> dict:
    """The strict read in the shape compare() already takes (the same 4-tuple, the same code)."""
    return {name: {r["q"]: (r["target"], r["logp"], r["argmax"], list(r["pairs"])) for r in s["rows"]}
            for name, s in run["segments"].items()}


def loose_keys(path: str) -> list[tuple[int, int]]:
    """Whatever (q, target) pairs a file carries, tolerating bad rows: only used to name a shared reduction."""
    out = []
    try:
        text = pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        f = line.split("\t")
        if len(f) < 2:
            continue
        try:
            out.append((int(f[0]), int(f[1])))
        except ValueError:
            continue
    return out


def same_file(a: str, b: str) -> bool:
    if os.path.realpath(a) == os.path.realpath(b):
        return True
    try:
        sa, sb = os.stat(a), os.stat(b)
    except OSError:
        return False
    return (sa.st_dev, sa.st_ino) == (sb.st_dev, sb.st_ino)


def cmd_compare_strict(a) -> int:
    """The opt-in strict coverage check: exact ordered segment identities and exact unique (q, ids[q+1]) keys in
    every arm, then the same comparison.  The written document keeps unrounded numbers for the gate check, binds the
    dataset and the file bytes it was given, and states that the capture behind those bytes is not bound."""
    if not a.ids:
        raise SystemExit("compare --strict-coverage: --ids is required (the frozen ids file the keys are checked against)")
    if not a.json:
        raise SystemExit("compare --strict-coverage: --json OUT.json is required (the gate check reads that document)")
    if len(a.runs) != 1:
        raise SystemExit("compare --strict-coverage: exactly one run arm is needed (one reference/run pair per gate)")
    arms_in = [a.ref, a.runs[0]]
    roles = ["reference", "run"]
    for i, x in enumerate(arms_in):
        for y in arms_in[:i]:
            if same_file(x, y):
                raise SystemExit(f"compare --strict-coverage: {x} and {y} are the same file: a file compared with "
                                 f"itself proves no coverage")
    ids_st = read_ids_strict(a.ids)
    if a.expect_ids_sha256:
        want = a.expect_ids_sha256.strip().lower()
        if not HEX64_RE.match(want):
            raise SystemExit("compare --strict-coverage: --expect-ids-sha256 is not 64 hex characters")
        if want != ids_st["sha256"]:
            raise SystemExit(f"compare --strict-coverage: {a.ids} sha256 is {ids_st['sha256']}, the expected one is {want}")
    want_keys = sum(len(expected_keys(s)) for s in ids_st["segments"])
    loose = [loose_keys(x) for x in arms_in]
    if all(k == loose[0] for k in loose[1:]) and len(loose[0]) != want_keys:
        raise SystemExit(f"compare --strict-coverage: every arm carries the identical reduced key set "
                         f"({len(loose[0])} rows, the ids file needs {want_keys}): the comparison would have "
                         f"intersected to that same smaller set, which is refused, not scored")
    arms, errors = [], []
    for role, x in zip(roles, arms_in):
        try:
            arms.append(read_run_strict(x, ids_st))
        except StrictError as e:
            arms.append(None)
            errors.append(f"{role} {x}: {e}")
    if errors:
        raise SystemExit("compare --strict-coverage: coverage is not exact:\n  " + "\n  ".join(errors))
    if a.expect_sha256:
        if len(a.expect_sha256) != len(arms):
            raise SystemExit(f"compare --strict-coverage: {len(a.expect_sha256)} --expect-sha256 value(s) for "
                             f"{len(arms)} arm(s): give one per arm, reference first")
        for role, arm, want in zip(roles, arms, a.expect_sha256):
            w = want.strip().lower()
            if not HEX64_RE.match(w):
                raise SystemExit(f"compare --strict-coverage: --expect-sha256 {want!r} is not 64 hex characters")
            if w != arm["sha256"]:
                raise SystemExit(f"compare --strict-coverage: {role} {arm['path']} sha256 is {arm['sha256']}, the "
                                 f"expected one is {w}")
    declared = None
    if a.declared_capture:
        try:
            crawl = pathlib.Path(a.declared_capture).read_bytes()
        except OSError as e:
            raise SystemExit(f"compare --strict-coverage: {a.declared_capture} cannot be read ({e})")
        try:
            json.loads(crawl.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise SystemExit(f"compare --strict-coverage: {a.declared_capture} is not readable JSON ({e})")
        declared = {"path": a.declared_capture, "sha256": sha256_bytes(crawl), "declared": True,
                    "proven": False}
    res = compare(run_rows_for_compare(arms[0]), run_rows_for_compare(arms[1]))
    doc = {
        "strict_coverage": {
            "enabled": True,
            "ids": {"path": ids_st["path"], "sha256": ids_st["sha256"], "version": ids_st["version"],
                    "seg_tokens": ids_st["seg_tokens"], "vocab_size": ids_st["vocab_size"]},
            "segments": [{"name": s["name"], "ids": len(s["ids"]), "expected_keys": len(s["ids"]) - 1}
                         for s in ids_st["segments"]],
            "arms": [{"role": role, "path": arm["path"], "sha256": arm["sha256"],
                      "seg_json_sha256": arm["seg_json_sha256"], "rows": arm["rows"], "keys": "exact",
                      "segments": list(arm["segments"])} for role, arm in zip(roles, arms)],
            "expect_sha256_checked": bool(a.expect_sha256),
            "provenance": {
                "bound": ["frozen ids file (sha256, typed ids)", "each arm's TSV and .seg.json bytes (sha256)",
                          "each arm's exact ordered segment identities and (q, ids[q+1]) keys"],
                "declared": [declared] if declared else [],
                "not_bound": ["the capture behind the files: engine and helper pins", "helper usage in the legs",
                              "the effective pass evidence"],
                "capture_bound": False,
                "clearance": "none",
            },
        },
        "values": res,
        "integrated": {"state": "unavailable",
                       "missing": ["matched engine and helper pins", "helper-on usage evidence for every leg",
                                   "effective pass evidence"]},
    }
    pathlib.Path(a.json).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"strict coverage: ids {ids_st['path']} sha256 {ids_st['sha256']} ({ids_st['version']})")
    for seg in ids_st["segments"]:
        print(f"  segment {seg['name']:13s} {len(seg['ids']) - 1:5d} keys expected (q = 0..{len(seg['ids']) - 2})")
    for role, arm in zip(roles, arms):
        print(f"  {role:9s} {arm['path']} rows {arm['rows']} sha256 {arm['sha256']} keys exact")
    print(f"reference: {a.ref}")
    print(f"{'run':40s} {'segment':13s} {'pos':>5s} {'top1':>7s} {'KL':>8s} {'KL p99':>8s} {'PPL':>7s} {'PPL ref':>7s}")
    for seg, v in res.items():
        print(f"{pathlib.Path(a.runs[0]).name[:40]:40s} {seg:13s} {v['positions']:5d} {100 * v['top1']:6.2f}% "
              f"{v['kl']:8.5f} {v.get('kl_p99', float('nan')):8.4f} {v['ppl']:7.3f} {v['ppl_ref']:7.3f}")
    if declared:
        print(f"declared capture metadata: {declared['path']} sha256 {declared['sha256']} (declared, not proven)")
    print("strict: every arm carries exactly the ids file's (q, ids[q+1]) keys; the dataset and the file bytes are "
          "bound; the capture (engine and helper pins, helper usage, effective pass) is not: this is not a clearance")
    print(f"strict document: {a.json}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ids")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--set", default=str(SET_DIR))
    p.add_argument("--seg-tokens", type=int, default=1000)
    p.add_argument("--out")
    p = sub.add_parser("run")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ids", default=str(SET_DIR / "set.ids.json"))
    p.add_argument("--env", action="append")
    p.add_argument("--gpu-experts", nargs="?", const=True, default=False,
                   help="--expert-cache 1500 (or the N given, e.g. auto) instead of one slot (the experts on the GPU kernels)")
    p.add_argument("--min-free-gb", type=float, default=16)
    p.add_argument("--wrap", help="a command prefix for the engine, e.g. 'systemd-run --user --scope -p MemoryMax=200G'")
    p = sub.add_parser("prompt", help="the batched prompt path's next-token logits after 20 prompts (a directory)")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ids", default=str(SET_DIR / "set.ids.json"))
    p.add_argument("--env", action="append")
    p.add_argument("--gpu-experts", action="store_true")
    p.add_argument("--min-free-gb", type=float, default=16)
    p.add_argument("--wrap")
    p.add_argument("--kv", help="override the pinned fp16 kv (int8 = prod's mode)")
    p.add_argument("--lens", help="comma list overriding PROMPT_LENS (e.g. 256,512 for a shallow gate)")
    p = sub.add_parser("compare")
    p.add_argument("ref")
    p.add_argument("runs", nargs="+")
    p.add_argument("--segments", action="store_true")
    p.add_argument("--json")
    p.add_argument("--strict-coverage", action="store_true",
                   help="opt in to the strict coverage check: exact ordered segment identities and exact unique "
                        "(q, ids[q+1]) keys in each arm, one reference/run pair, a --json strict document")
    p.add_argument("--ids", help="--strict-coverage: the frozen ids file the keys are checked against")
    p.add_argument("--expect-ids-sha256", help="--strict-coverage: refuse unless the ids file's sha256 is this")
    p.add_argument("--expect-sha256", action="append",
                   help="--strict-coverage: refuse unless an arm's TSV sha256 is this; repeat once per arm, "
                        "reference first")
    p.add_argument("--declared-capture",
                   help="--strict-coverage: capture metadata to record as declared (its sha256 is bound, its claims "
                        "are not proven)")
    p = sub.add_parser("pcompare", help="full-vocabulary KL and top-1 of `prompt` directories against a reference one")
    p.add_argument("ref")
    p.add_argument("runs", nargs="+")
    a = ap.parse_args()
    if a.cmd == "compare" and a.strict_coverage:
        return cmd_compare_strict(a)
    return {"ids": cmd_ids, "run": cmd_run, "prompt": cmd_prompt, "compare": cmd_compare,
            "pcompare": cmd_pcompare}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
