"""tools/nemochonk_benchmark_regime.py - the operator's NemoChonk conversation-cache regime.

ONE engine boot, no context reset.  "--cycles" turns, each of them an infill user turn of
"--infill-tokens" tokens followed by one generation of "--max-tokens"; every turn's prompt is the
previous turn's messages plus the new infill block, so the engine has to reuse the whole earlier
prefix instead of reading it again.  Three cycles on one boot is the regime; a cycle whose prefix
does not come back from the cache is a reset failure and the leg is INVALID, not merely slow.

Where the numbers come from: the engine's own "timings" and "usage" objects in the response body
(engine/src/nemochonk/nc_http_server.hpp, the "tail" stream).  "prompt_ms" is the prefill of
"prompt_n" tokens; "predicted_n" is the generation count the rate is computed over, which the
engine reports as gen_cnt - 1 (one token is the prefill's own sample).  With "--stream" the client
also records time-to-first-byte, which is not the same number as "prompt_ms".

Memory is part of the record, never a footnote: VmHWM of the engine process, min MemAvailable,
max swap in use and per-card VRAM, polled every second while each request runs.

The prompt blocks are cut from text corpora at EXACT token counts, and each block's span, token
count and sha256 go into the record.  "--corpus" may be repeated: each file supplies as many whole
blocks as it holds, and the rest come from the next.  A shortage repeats blocks and can be
recorded only with "--allow-repeated-blocks"; without it the blocks_distinct gate fails.

Which corpora actually hold three blocks, measured on this box with the nemochonk rule:

  /archive/Downloads/wiki.test.raw            2,581,180 bytes / 2,577,112 chars, 585,826 tokens
                                              -> FOUR distinct blocks, spans
                                                 0-520072, 520072-1056625, 1056625-1578061,
                                                 1578061-2104170 (the last is spare)
  data/quant_quality/wikitext2/wiki.test.raw  1,287,656 bytes, 292,773 tokens
                                              -> only TWO distinct blocks
  the champion corpora under bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/
                                              one common generated filler text at different lengths,
                                              so they are one text, not three; dec144k.ctx796618.bin
                                              (146,378 tokens) holds one 120,000-token block and is
                                              gone once used

The default is the archive file, the only one of them that supplies three distinct blocks.  For
any run whose exact cuts must be reproduced, pin them instead: "--chunk-file" takes each block's
text or path with its token count, so the blocks and their sha256s are fixed in a tracked file
rather than re-derived from a corpus on the day.

The engine's own tokenizer is the authority.  This tool counts with the tokenizer Strata checked
against mistral_common (terminal/tools/strata_tokenizer.py, the 'nemochonk' split rule) and then
compares the engine's reported prompt_tokens with its own estimate: a difference beyond
"--expect-tolerance" fails the tokenizer_agreement gate, a small one is recorded.  Exact engine
counts can be pinned with "--chunk-file".

Host-only: "--dry-run" builds and prints the plan, reads no engine and sends nothing.

Launch sketch for the engine this regime expects (this box, gfx906):

    out/final_offline_verify_20261224/standalone_gfx906_link_build/strata-nemochonk \
        --port 8010 --model <pack> --ctx 393216 --gpus 2 --cpu-threads 6

Exit code: 0 only when every gate passes, 1 when any gate fails, 2 for a bad invocation.
"--require-gates" also stops the run at the first failing cycle instead of collecting the rest.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The champs corpora are one common generated filler text at different lengths (dec144k and tg120k
# start identically), so a champs file supplies one 120,000-token block and is used up.  The archive
# wiki.test.raw holds 585,826 tokens and supplies four distinct blocks, which is why it is the
# default; data/quant_quality/wikitext2/wiki.test.raw (292,773 tokens) supplies only two.  The pins
# below are the digests measured on this box.
DEFAULT_CORPUS = "/archive/Downloads/wiki.test.raw"
CORPUS_SHA256 = {"bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin":
                 "65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0",
                 "/archive/Downloads/wiki.test.raw":
                 "a011c050399a982473e17ffd40d4892775a7834ee5cc37c2fc26ab4d0dd6c0aa"}
DEFAULT_URL = "http://127.0.0.1:8010"
CHAT_PATH = "/v1/chat/completions"
DRM_VRAM = "/sys/class/drm/card*/device/mem_info_vram_used"
CONTENT_PREFIX_CHARS = 2000
# the control-token spelling of the engine's chat template (nc_tekken.hpp encode_chat_v15_messages)
SPECIALS = {"bos": "<s>", "settings": '[MODEL_SETTINGS]{"reasoning_effort": "%s"}[/MODEL_SETTINGS]',
            "inst": "[INST]", "inst_end": "[/INST]", "think": "[THINK]", "think_end": "[/THINK]",
            "eos": "</s>"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def endpoint(url: str) -> str:
    """The chat-completions URL of a base URL or a full endpoint."""
    base = url.rstrip("/")
    return base if base.endswith(CHAT_PATH) else base + CHAT_PATH


def health_url(url: str) -> str:
    base = url.rstrip("/")
    if base.endswith(CHAT_PATH):
        base = base[:-len(CHAT_PATH)]
    return base + "/health"


# ------------------------------------------------------------------ tokenizer
def _load_module(name: str, path: Path):
    """Load one file by path: tools/ and terminal/tools/ hold copies and a plain import picks either."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


def _strata_tokenizer():
    """terminal/tools/strata_tokenizer.py - the copy that knows the 'nemochonk' split rule.

    tools/strata_tokenizer.py is an older copy of the same file with no nemochonk rule at all; a
    plain `import strata_tokenizer` takes whichever came first on sys.path and would count every
    block with another model's rule, so the newer file is loaded by path and the rule is checked.
    """
    path = ROOT / "terminal" / "tools" / "strata_tokenizer.py"
    module = _load_module("strata_tokenizer_nemochonk", path)
    # Both names the model's file may carry must resolve to the nemochonk rule; a file without it
    # raises UnknownPreTokenizer or returns None, and either way no block is counted by accident.
    for name in ("nemochonk", "tekken-num3"):
        try:
            kind = module.pre_tokenizer_kind(name)
        except ValueError as exc:
            raise SystemExit(f"{path} cannot classify a NemoChonk pre-tokenizer name: {exc}") from None
        if kind != "nemochonk":
            raise SystemExit(f"{path} maps {name!r} to {kind!r}, not the nemochonk pre-tokenizer rule")
    return module


def _gguf_reader():
    for path in (ROOT / "terminal" / "tools" / "gguf_reader.py", ROOT / "tools" / "gguf_reader.py"):
        if path.is_file():
            return _load_module("gguf_reader_header", path)
    raise SystemExit("gguf_reader.py was not found in tools/ or terminal/tools/")


class TokenCounter:
    """Token counts under the model's tokenizer: plain text, control tokens, and prompt estimates."""

    def __init__(self, text_count, special_count, source: str, pre, vocab, notes=None):
        self.text = text_count
        self.special = special_count
        self.source = source
        self.pre = pre
        self.vocab = vocab
        self.notes = notes or []

    def __call__(self, text: str) -> int:
        return self.text(text)

    def prompt_tokens(self, messages: list, reasoning_effort) -> int:
        """The token count the engine should report for these messages.

        Mirrors nc_tekken.hpp encode_chat_v15_messages: <s>, the [MODEL_SETTINGS] block when an
        effort is asked for, then [INST]content[/INST] per user turn and
        [THINK]reasoning[/THINK]content</s> per assistant turn.  Each stretch is encoded on its
        own, exactly as the engine does, so the parts add up without re-encoding the whole prompt.
        """
        total = self.special(SPECIALS["bos"])
        if reasoning_effort and reasoning_effort != "none":
            effort = "max" if reasoning_effort == "xhigh" else reasoning_effort
            total += self.special(SPECIALS["settings"] % effort)
        for message in messages:
            if message["role"] == "assistant":
                if message.get("reasoning_content"):
                    total += self.special(SPECIALS["think"]) + self.text(message["reasoning_content"]) \
                        + self.special(SPECIALS["think_end"])
                if message.get("content"):
                    total += self.text(message["content"])
                total += self.special(SPECIALS["eos"])
            else:
                total += self.special(SPECIALS["inst"]) + self.text(message["content"]) \
                    + self.special(SPECIALS["inst_end"])
        if reasoning_effort == "none" and messages and messages[-1]["role"] != "assistant":
            total += self.special(SPECIALS["think"]) + self.special(SPECIALS["think_end"])
        return total


def load_tokenizer_counter(gguf=None, tokenizer_dir=None) -> TokenCounter:
    """NemoChonk token counts from the model's GGUF metadata, else from a pack or converted directory.

    The GGUF names its pre-tokenizer "tekken-num3"; strata_tokenizer now claims that name for the
    same rule (checked against the engine's own matcher and against tiktoken), so the tokenizer is
    built from the GGUF's own name and nothing is substituted.
    """
    ST = _strata_tokenizer()
    gguf = gguf or os.environ.get("NEMOCHONK_GGUF")
    tokenizer_dir = tokenizer_dir or os.environ.get("NEMOCHONK_TOKENIZER_DIR")
    notes = []
    if gguf:
        meta = _gguf_reader().GGUFFile(Path(gguf)).metadata
        tokens = meta.get("tokenizer.ggml.tokens")
        merges = meta.get("tokenizer.ggml.merges")
        types = meta.get("tokenizer.ggml.token_type")
        if not tokens or not merges:
            raise SystemExit(f"{gguf} carries no tokenizer.ggml.tokens/merges")
        declared = meta.get("tokenizer.ggml.pre")
        pre = declared or "nemochonk"
        tok = ST.Tokenizer(list(tokens), list(merges), list(types) if types else None, pre,
                           {"bos": meta.get("tokenizer.ggml.bos_token_id", 1),
                            "eos": meta.get("tokenizer.ggml.eos_token_id", 2),
                            "pad": meta.get("tokenizer.ggml.padding_token_id", 11)})
        if declared and declared != "nemochonk":
            # A GGUF that names its own pre-tokenizer is counted with that name; strata_tokenizer
            # claims it under the same rule, and the note says which name the file used.
            notes.append(f"GGUF names its pre-tokenizer {declared!r}; it is the same rule as "
                         f"'nemochonk' and both are claimed")
        source = f"gguf:{gguf}"
    elif tokenizer_dir:
        NT = _load_module("nemochonk_tokenizer_by_path", ROOT / "terminal" / "tools" / "nemochonk_tokenizer.py")
        base = Path(tokenizer_dir)
        tok = NT.load_dir(base) if (base / "vocab.json").is_file() else NT.load_hf(base / "tokenizer.json")
        source, pre = f"dir:{tokenizer_dir}", getattr(tok, "pre", "nemochonk")
    else:
        raise SystemExit("no tokenizer: pass --gguf or --tokenizer-dir (or set NEMOCHONK_GGUF / "
                         "NEMOCHONK_TOKENIZER_DIR), or hand in --chunk-file with precomputed blocks")
    # The engine encodes message text with encode_plain, which matches NO special literal; the
    # "plain" span of the whole text is how strata_tokenizer is told the same thing.
    return TokenCounter(lambda text: len(tok.encode(text, parse_special=False, plain=((0, len(text)),))),
                        lambda text: len(tok.encode(text, parse_special=True)),
                        source, pre, len(tok.tokens), notes)


# ------------------------------------------------------------------ chunking
SENTENCE_TAIL = "\n \t.)]}'\""


def exact_span_end(text: str, start: int, target: int, count):
    """The end offset with exactly `target` tokens in text[start:end], or None.

    Token counts are non-decreasing in the end offset, so the first end that reaches `target` is
    bisected and a second bisection finds the LAST end that still has exactly `target` tokens;
    the first such end after a newline in that range is taken so a block ends at a line end where
    one exists, and the earliest exact end otherwise.
    """
    n = len(text)
    if start >= n or target <= 0:
        return None
    probe_end = min(n, start + 20000)
    probe = count(text[start:probe_end])
    if probe <= 0:
        return None
    guess = start + max(1, int((probe_end - start) * target / probe))
    lo, hi = start + 1, min(n, max(guess * 2, guess + 4096))
    while lo < hi:
        mid = (lo + hi) // 2
        if count(text[start:mid]) < target:
            lo = mid + 1
        else:
            hi = mid
    if lo > n or count(text[start:lo]) != target:
        return None
    last, hi = lo, n
    while last < hi:
        mid = (last + hi + 1) // 2
        if count(text[start:mid]) == target:
            last = mid
        else:
            hi = mid - 1
    for cut in range(lo, min(last, n - 1, lo + 4096) + 1):
        if text[cut - 1] in SENTENCE_TAIL:
            return cut
    return lo


def cut_corpus(name: str, text: str, wanted: int, infill_tokens: int, count) -> list:
    """As many whole `infill_tokens`-token blocks as this corpus holds, from its start."""
    blocks = []
    cursor = 0
    while len(blocks) < wanted and cursor < len(text):
        end = exact_span_end(text, cursor, infill_tokens, count)
        if end is None:
            break
        block = text[cursor:end]
        blocks.append({"corpus": name, "start": cursor, "end": end, "chars": len(block),
                       "tokens": count(block), "sha256": sha256_text(block), "text": block})
        cursor = end
    return blocks


def build_chunks(sources: list, cycles: int, infill_tokens: int, count) -> list:
    """`cycles` blocks of exactly `infill_tokens` tokens, taking whole blocks from each corpus."""
    blocks = []
    for name, text in sources:
        blocks += cut_corpus(name, text, cycles - len(blocks), infill_tokens, count)
        if len(blocks) >= cycles:
            break
    if not blocks:
        raise SystemExit(f"no corpus holds {infill_tokens} tokens: no block can be cut")
    distinct = len(blocks)
    while len(blocks) < cycles:
        blocks.append(dict(blocks[len(blocks) % distinct], repeated=True))
    for index, block in enumerate(blocks):
        block["index"] = index
        block.setdefault("repeated", False)
    return blocks


def read_chunk_file(path: str, count=None) -> list:
    """Precomputed blocks: JSON {"chunks": [str | {"path": ..} | {"text": ..}]} with optional tokens."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    items = payload.get("chunks") if isinstance(payload, dict) else payload
    if not isinstance(items, list) or not items:
        raise SystemExit(f"{path}: expected a non-empty 'chunks' list")
    out = []
    for index, item in enumerate(items):
        if isinstance(item, str):
            block, tokens = item, None
        elif isinstance(item, dict) and "path" in item:
            block, tokens = Path(item["path"]).read_text(encoding="utf-8"), item.get("tokens")
        elif isinstance(item, dict) and "text" in item:
            block, tokens = item["text"], item.get("tokens")
        else:
            raise SystemExit(f"{path}: chunk {index} is neither text, path nor text field")
        if tokens is None:
            if count is None:
                raise SystemExit(f"{path}: chunk {index} carries no token count and no tokenizer was given")
            tokens = count(block)
        span = item.get("span") if isinstance(item, dict) else None
        start, end = (span[0], span[1]) if isinstance(span, (list, tuple)) and len(span) == 2 else (None, None)
        digest = sha256_text(block)
        pinned = item.get("sha256") if isinstance(item, dict) else None
        if pinned and pinned != digest:
            raise SystemExit(f"{path}: chunk {index} has sha256 {digest}, not the pinned {pinned}")
        out.append({"index": index, "corpus": f"chunk-file:{path}", "start": start, "end": end,
                    "chars": len(block), "tokens": int(tokens), "sha256": digest,
                    "repeated": False, "text": block})
    return out


# ------------------------------------------------------------------ memory sampler
def parse_status(text: str) -> dict:
    """VmHWM/VmRSS of /proc/<pid>/status, in MiB."""
    out = {}
    for line in text.splitlines():
        if line.startswith("VmHWM:"):
            out["vmhwm_mib"] = int(line.split()[1]) // 1024
        elif line.startswith("VmRSS:"):
            out["vmrss_mib"] = int(line.split()[1]) // 1024
    return out


def parse_meminfo(text: str) -> dict:
    """/proc/meminfo fields the report needs, in MiB."""
    fields = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if rest:
            try:
                fields[key.strip()] = int(rest.split()[0])
            except (IndexError, ValueError):
                continue
    out = {}
    if "MemAvailable" in fields:
        out["min_avail_mib"] = fields["MemAvailable"] // 1024
    if "SwapTotal" in fields and "SwapFree" in fields:
        out["swap_used_mib"] = (fields["SwapTotal"] - fields["SwapFree"]) // 1024
        out["swap_total_mib"] = fields["SwapTotal"] // 1024
    return out


def parse_vram_used(text: str) -> int:
    """One mem_info_vram_used file (bytes) in MiB."""
    return int(text.strip()) // (1024 * 1024)


class MemSampler(threading.Thread):
    """Per-request memory cost of the engine: peak RSS, min MemAvailable, max swap, per-card VRAM.

    The same measurement ab9_driver.MemSampler takes (VmHWM, MemAvailable, swap, amdgpu sysfs),
    with the paths injectable so the parsing is testable without /proc.  `reset` clears the
    kernel's peak-RSS high-water mark when the process allows it, so a cycle's peak is its own.
    """

    def __init__(self, pid, proc_root: str = "/proc", drm_pattern: str = DRM_VRAM,
                 interval: float = 1.0, reset: bool = True, nvidia: bool = True):
        super().__init__(daemon=True)
        self.pid = pid
        self.proc_root = proc_root
        self.drm_pattern = drm_pattern
        self.interval = interval
        self.reset = reset
        self.nvidia = nvidia
        self.stop_evt = threading.Event()
        self.max_rss_mib = 0
        self.rss_reset_ok = None
        self.min_avail_mib = None
        self.max_swap_used_mib = 0
        self.swap_total_mib = None
        self.max_vram_mib = {}
        self.samples = 0
        self.errors = []

    def _read(self, path: str) -> str:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()

    def sample_once(self) -> None:
        if self.pid:
            try:
                status = parse_status(self._read(os.path.join(self.proc_root, str(self.pid), "status")))
                self.max_rss_mib = max(self.max_rss_mib, status.get("vmhwm_mib", 0))
            except OSError as exc:
                self.errors.append(f"status: {exc}")
        try:
            info = parse_meminfo(self._read(os.path.join(self.proc_root, "meminfo")))
            if "min_avail_mib" in info:
                self.min_avail_mib = info["min_avail_mib"] if self.min_avail_mib is None \
                    else min(self.min_avail_mib, info["min_avail_mib"])
            if "swap_used_mib" in info:
                self.max_swap_used_mib = max(self.max_swap_used_mib, info["swap_used_mib"])
                self.swap_total_mib = info.get("swap_total_mib", self.swap_total_mib)
        except OSError as exc:
            self.errors.append(f"meminfo: {exc}")
        for path in glob.glob(self.drm_pattern):
            parts = Path(path).parts
            card = parts[parts.index("drm") + 1] if "drm" in parts else str(len(self.max_vram_mib))
            try:
                self.max_vram_mib[card] = max(self.max_vram_mib.get(card, 0), parse_vram_used(self._read(path)))
            except (OSError, ValueError) as exc:
                self.errors.append(f"{card}: {exc}")
        if self.nvidia:
            try:
                import subprocess
                done = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True, timeout=5)
                for index, line in enumerate(l for l in done.stdout.splitlines() if l.strip()):
                    key = f"nvidia{index}"
                    self.max_vram_mib[key] = max(self.max_vram_mib.get(key, 0), int(line.strip()))
            except Exception:
                pass
        self.samples += 1

    def run(self) -> None:
        if self.pid and self.reset:
            try:
                with open(os.path.join(self.proc_root, str(self.pid), "clear_refs"), "w") as handle:
                    handle.write("5")
                self.rss_reset_ok = True
            except OSError:
                self.rss_reset_ok = False
        while not self.stop_evt.is_set():
            self.sample_once()
            self.stop_evt.wait(self.interval)
        self.sample_once()

    def stop(self) -> "MemSampler":
        self.stop_evt.set()
        if self.is_alive():
            self.join(timeout=30)
        return self

    def record(self) -> dict:
        return {"max_rss_mib": self.max_rss_mib, "min_avail_mib": self.min_avail_mib,
                "max_swap_used_mib": self.max_swap_used_mib, "swap_total_mib": self.swap_total_mib,
                "max_vram_mib": dict(sorted(self.max_vram_mib.items())), "rss_reset_ok": self.rss_reset_ok,
                "samples": self.samples, "errors": self.errors}


def peak_of(pid, proc_root: str = "/proc"):
    """VmHWM of one process in MiB, or None when it is gone."""
    try:
        with open(os.path.join(proc_root, str(pid), "status"), encoding="utf-8", errors="replace") as handle:
            return parse_status(handle.read()).get("vmhwm_mib")
    except OSError:
        return None


# ------------------------------------------------------------------ request and response
def build_body(messages: list, *, max_tokens: int, temperature: float, seed: int,
               reasoning_effort, stream: bool, model=None) -> dict:
    """The request body: cumulative messages and one pinned sampling setting.

    `reasoning_effort` is pinned for every turn: a different effort inserts or drops the
    [MODEL_SETTINGS] block and the prefix stops matching.  `chat_template_kwargs` carries the same
    intent for a reader that only understands `enable_thinking`.
    """
    body = {"messages": messages, "max_tokens": int(max_tokens),
            "temperature": temperature, "seed": int(seed), "stream": bool(stream)}
    if model:
        body["model"] = model
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
        if reasoning_effort == "none":
            body["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "none"}
    return body


def messages_for_cycle(chunks: list, answers: list, index: int) -> list:
    """The cumulative conversation up to and including block `index`.

    An earlier answer goes back verbatim, content AND reasoning_content: the engine encodes
    [THINK]reasoning[/THINK]content</s> for that turn, so dropping either part changes the tokens
    and the prefix the cache holds no longer matches.
    """
    messages = []
    for earlier in range(index):
        messages.append({"role": "user", "content": chunks[earlier]["text"]})
        answer = answers[earlier]
        message = {"role": "assistant", "content": answer.get("content") or ""}
        if answer.get("reasoning_content"):
            message["reasoning_content"] = answer["reasoning_content"]
        messages.append(message)
    messages.append({"role": "user", "content": chunks[index]["text"]})
    return messages


def post_json(url: str, body: dict, timeout: float):
    """(status, parsed body, error text, wall seconds) of one non-streaming request."""
    payload = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=payload,
                                     headers={"Content-Type": "application/json",
                                              "Accept": "application/json"})
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            status = getattr(response, "status", 200)
    except urllib.error.HTTPError as exc:
        return exc.code, None, exc.read().decode("utf-8", errors="replace")[:4000], time.time() - started
    except Exception as exc:  # noqa: BLE001 - the failure is the record
        return 0, None, f"{type(exc).__name__}: {exc}", time.time() - started
    wall = time.time() - started
    try:
        return status, json.loads(raw), "", wall
    except json.JSONDecodeError as exc:
        return status, None, f"invalid JSON ({exc}): {raw[:2000]}", wall


def post_stream(url: str, body: dict, timeout: float):
    """(status, final object, error text, wall, ttfb) of one streaming request.

    The engine sends the role delta before it reads the prompt and usage/timings in the last data
    event, so a streamed run also has a client-side first-byte time.  TTFT is time to the first
    byte, which is not prompt_ms (the prefill of prompt_n tokens).
    """
    payload = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=payload,
                                     headers={"Content-Type": "application/json",
                                              "Accept": "text/event-stream"})
    started = time.time()
    content, reasoning, final, ttft, finish = [], [], {}, None, None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            if ttft is None:
                ttft = time.time() - started
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                piece = line[5:].strip()
                if piece == "[DONE]":
                    break
                try:
                    event = json.loads(piece)
                except json.JSONDecodeError:
                    continue
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        content.append(delta["content"])
                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                if event.get("usage") or event.get("timings"):
                    final = event
    except urllib.error.HTTPError as exc:
        return exc.code, {}, exc.read().decode("utf-8", errors="replace")[:4000], time.time() - started, ttft
    except Exception as exc:  # noqa: BLE001
        return 0, {}, f"{type(exc).__name__}: {exc}", time.time() - started, ttft
    wall = time.time() - started
    message = {"role": "assistant", "content": "".join(content) or None}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    merged = dict(final)
    merged["choices"] = [{"index": 0, "message": message, "finish_reason": finish}]
    return status, merged, "", wall, ttft


def response_fields(body) -> dict:
    """The fields the regime records out of one chat-completions body."""
    body = body or {}
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    usage = body.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    content = message.get("content")
    reasoning = message.get("reasoning_content")
    # The record keeps a prefix of the text: the digest is the identity, and 2,000 tokens of a block
    # answer would otherwise be re-written for every cycle.
    return {"content": content[:CONTENT_PREFIX_CHARS] if content else content,
            "reasoning_content": reasoning[:CONTENT_PREFIX_CHARS] if reasoning else reasoning,
            "content_chars": len(content) if content else 0,
            "reasoning_chars": len(reasoning) if reasoning else 0,
            "content_sha256": sha256_text(message["content"]) if message.get("content") else None,
            "reasoning_sha256":
                sha256_text(message["reasoning_content"]) if message.get("reasoning_content") else None,
            "finish_reason": choice.get("finish_reason"),
            "model": body.get("model"),
            "usage": {"prompt_tokens": usage.get("prompt_tokens"),
                      "completion_tokens": usage.get("completion_tokens"),
                      "total_tokens": usage.get("total_tokens"),
                      "cached_tokens": details.get("cached_tokens")},
            "timings": body.get("timings") or {}}


# ------------------------------------------------------------------ gates
def prompt_fits(prompt_tokens, max_tokens: int, max_ctx) -> bool:
    if not max_ctx or prompt_tokens is None:
        return True
    return prompt_tokens + max_tokens <= max_ctx


def within(actual, expected, tolerance: float) -> bool:
    if expected in (None, 0) or actual is None:
        return False
    return abs(actual - expected) <= tolerance * abs(expected)


def evaluate_gates(cycles: list, *, infill_tokens: int, max_tokens: int, max_ctx=None,
                   tolerance: float = 0.01, allow_repeated_blocks: bool = False,
                   estimate_required: bool = True) -> list:
    """PASS/FAIL per gate, fail closed on missing numbers.

    cycle 1: cold - nothing cached, and the prompt is read whole.
    cycle k: the whole previous prompt is still held and only the new tail is read.
             cache_n == 0 on a later cycle is a reset failure: the leg is INVALID, not slow.
    A generation that reports fewer than max_tokens-1 predictions without saying 'stop' has been
    clamped by something other than the request and fails.
    tokenizer_agreement compares the engine's own prompt_tokens with the offline estimate: the
    engine is the authority, so a difference beyond the tolerance is a bad block, not a bad engine.
    """
    gates = []

    def gate(name, cycle, ok, detail):
        gates.append({"gate": name, "cycle": cycle, "ok": bool(ok), "detail": detail})

    for position, record in enumerate(cycles):
        cycle = record.get("cycle", position + 1)
        response = record.get("response") or {}
        usage = response.get("usage") or {}
        timings = response.get("timings") or {}
        status = record.get("http_status")
        error = (record.get("error") or "")[:200]
        gate("http_ok", cycle, status == 200, f"HTTP {status}" + (f": {error}" if status != 200 else ""))
        if status != 200:
            continue
        prompt_tokens = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        cache_n = timings.get("cache_n")
        prompt_n = timings.get("prompt_n")
        predicted_n = timings.get("predicted_n")
        finish = response.get("finish_reason")
        expected = record.get("expected_prompt_tokens")
        if expected is None and not estimate_required:
            gate("tokenizer_agreement", cycle, True,
                 f"engine prompt_tokens {prompt_tokens}; no tokenizer was given, so it is not checked")
        else:
            gate("tokenizer_agreement", cycle, within(prompt_tokens, expected, tolerance),
                 f"engine prompt_tokens {prompt_tokens} against offline estimate {expected} "
                 f"(tolerance {tolerance:.1%})")
        gate("usage_matches_timings", cycle,
             None not in (prompt_tokens, cache_n, prompt_n) and prompt_tokens - cache_n == prompt_n,
             f"prompt_tokens {prompt_tokens} - cache_n {cache_n} == prompt_n {prompt_n}")
        if cycle == 1:
            gate("cold_first_prompt", cycle, cache_n == 0 and prompt_n == prompt_tokens,
                 f"cache_n {cache_n}, prompt_n {prompt_n} of prompt_tokens {prompt_tokens}")
        else:
            previous = (cycles[position - 1].get("response") or {}).get("usage") or {}
            previous_prompt = previous.get("prompt_tokens")
            gate("no_cold_reset", cycle, bool(cache_n),
                 f"cache_n {cache_n}" + (" (the prefix was dropped: INVALID leg)" if not cache_n else ""))
            gate("prefix_continuity", cycle,
                 previous_prompt is not None and cache_n is not None and cache_n >= previous_prompt,
                 f"cache_n {cache_n} >= previous prompt_tokens {previous_prompt}")
            gate("prompt_growth", cycle,
                 previous_prompt is not None and prompt_tokens is not None and prompt_tokens > previous_prompt,
                 f"prompt_tokens {prompt_tokens} > previous {previous_prompt}")
            gate("new_tail_read", cycle,
                 within(prompt_n, infill_tokens, tolerance),
                 f"prompt_n {prompt_n} against the {infill_tokens}-token block "
                 f"(tolerance {tolerance:.1%})")
        if finish == "length":
            gate("generation_cap", cycle, predicted_n == max_tokens - 1,
                 f"predicted_n {predicted_n} == max_tokens-1 {max_tokens - 1}")
        else:
            gate("generation_cap", cycle,
                 finish in ("stop", "tool_calls") and (predicted_n or 0) <= max_tokens - 1,
                 f"finish_reason {finish!r}, predicted_n {predicted_n} <= {max_tokens - 1}")
        gate("answer_present", cycle,
             bool(response.get("content_sha256") or response.get("reasoning_sha256")) and bool(completion),
             f"completion_tokens {completion}, content "
             f"{'present' if response.get('content_sha256') else 'absent'}")
        gate("prompt_fits", cycle, prompt_fits(prompt_tokens, max_tokens, max_ctx),
             f"prompt_tokens {prompt_tokens} + max_tokens {max_tokens} against max_ctx {max_ctx}")
        memory = record.get("memory") or {}
        gate("memory_sampled", cycle,
             bool(memory.get("max_rss_mib")) and memory.get("min_avail_mib") is not None,
             f"max_rss_mib {memory.get('max_rss_mib')}, min_avail_mib {memory.get('min_avail_mib')}")
        block = (record.get("chunk") or {})
        gate("block_size", cycle, block.get("tokens") == infill_tokens,
             f"block tokens {block.get('tokens')} (requested {infill_tokens})"
             + (f" from {block.get('corpus')}" if block.get("corpus") else ""))
    digests = [(r.get("chunk") or {}).get("sha256") for r in cycles]
    distinct = len(set(digests)) == len(digests)
    gate("blocks_distinct", 0, distinct or allow_repeated_blocks,
         f"{len(set(digests))} distinct blocks in {len(digests)} cycles"
         + ("" if distinct else " (repeated text: pass --allow-repeated-blocks or more --corpus)"))
    return gates


def gate_summary(gates: list) -> dict:
    failed = [g for g in gates if not g["ok"]]
    return {"passed": not failed, "gates": len(gates), "failed": len(failed),
            "failures": [f"{g['gate']}@cycle{g['cycle']}: {g['detail']}" for g in failed]}


# ------------------------------------------------------------------ engine log
def read_log_slice(path: str, start: int, end=None):
    """The [nc-http] lines of an engine stderr log between two byte offsets, and the new offset."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return [], start
    end = size if end is None else min(end, size)
    if end <= start:
        return [], end
    with open(path, "rb") as handle:
        handle.seek(start)
        raw = handle.read(end - start)
    text = raw.replace(b"\x00", b"").decode("utf-8", errors="replace")
    return [line.strip() for line in text.splitlines() if "[nc-http]" in line], end


# ------------------------------------------------------------------ the run
def load_corpus(path: str, expect_sha256=None) -> str:
    raw = Path(path).read_bytes()
    digest = sha256_bytes(raw)
    if expect_sha256 and digest != expect_sha256:
        raise SystemExit(f"{path}: sha256 {digest} is not the expected {expect_sha256}")
    return raw.decode("utf-8")


def corpus_sources(paths: list, expect_sha256=None) -> list:
    """(name, text) per corpus, checked against the pinned digest where one is given."""
    sources = []
    for path in paths:
        expected = expect_sha256
        if not expected:
            expected = CORPUS_SHA256.get(str(path)) or CORPUS_SHA256.get(str(Path(path).resolve()))
        sources.append((str(path), load_corpus(str(path), expected)))
    return sources


def build_plan(args, counter):
    """The `--cycles` blocks with their spans, token counts and digests, and the plan header."""
    if args.chunk_file:
        blocks = read_chunk_file(args.chunk_file, counter)
        if len(blocks) > args.cycles:
            blocks = blocks[:args.cycles]        # --cycles says how many turns this run takes
        corpus = {"sources": [f"chunk-file:{args.chunk_file}"]}
    else:
        paths = args.corpus or [DEFAULT_CORPUS]
        sources = corpus_sources(paths, args.corpus_sha256)
        corpus = {"sources": [{"path": name, "chars": len(text), "sha256": sha256_text(text)}
                              for name, text in sources]}
        total = sum(len(text) for _, text in sources)
        single = len(sources) == 1
        if single:
            corpus["chars"], corpus["sha256"] = len(sources[0][1]), sha256_text(sources[0][1])
        corpus["chars_total"] = total
        blocks = build_chunks(sources, args.cycles, args.infill_tokens, counter)
    plan = {"corpus": corpus, "cycles": args.cycles, "infill_tokens": args.infill_tokens,
            "max_tokens": args.max_tokens, "temperature": args.temperature, "seed": args.seed,
            "reasoning_effort": args.reasoning_effort, "stream": bool(args.stream),
            "tolerance": args.expect_tolerance,
            "tokenizer": ({"source": counter.source, "pre": counter.pre, "vocab": counter.vocab,
                           "notes": counter.notes} if counter
                          else {"source": args.chunk_file, "pre": None, "vocab": None, "notes": []}),
            "blocks": [{k: v for k, v in b.items() if k != "text"} for b in blocks],
            "distinct_blocks": len({b["sha256"] for b in blocks}),
            "repeated_blocks": sum(1 for b in blocks if b.get("repeated"))}
    return blocks, plan


def print_plan(plan: dict, blocks: list) -> None:
    corpus = plan["corpus"]
    for source in corpus["sources"]:
        if isinstance(source, dict):
            print(f"corpus: {source['path']} ({source['chars']} chars, sha256 {source['sha256']})")
        else:
            print(f"corpus: {source}")
    tokenizer = plan["tokenizer"]
    print(f"tokenizer: {tokenizer['source']} (pre {tokenizer['pre']}, {tokenizer['vocab']} ids)")
    for note in tokenizer["notes"]:
        print(f"        note: {note}")
    print(f"regime: {plan['cycles']} cycles, {plan['infill_tokens']}-token infill, "
          f"max_tokens {plan['max_tokens']}, temperature {plan['temperature']}, seed {plan['seed']}, "
          f"reasoning_effort {plan['reasoning_effort']}, stream {plan['stream']}")
    print(f"{'cycle':>5} {'span':>16} {'tokens':>7} {'repeat':>6}  sha256            corpus")
    for block in blocks:
        span = f"{block['start']}-{block['end']}" if block.get("start") is not None else f"{block['chars']}c"
        print(f"{block['index'] + 1:>5} {span:>16} {block['tokens']:>7} "
              f"{str(block.get('repeated', False)):>6}  {block['sha256'][:16]}  {block.get('corpus', '')}")
    if plan["distinct_blocks"] < plan["cycles"]:
        print(f"warning: {plan['repeated_blocks']} of {plan['cycles']} blocks repeat earlier text; "
              f"pass another --corpus file with more text "
              f"or --allow-repeated-blocks to record them on purpose")


def run_regime(args, blocks: list, plan: dict, out_dir: Path, counter=None) -> dict:
    url = endpoint(args.url)
    records = {"plan": plan,
               "run": {"url": url, "engine_pid": args.engine_pid, "coexist_pid": args.coexist_pid,
                       "confounds": args.confound, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
               "health": None, "cycles": [], "gates": [], "summary": {}}
    out_dir.mkdir(parents=True, exist_ok=True)
    max_ctx = args.max_ctx or None

    status, health, error, _ = get_health(args.url, min(30.0, args.timeout))
    records["health"] = {"http_status": status, "body": health, "error": error}
    if status == 200 and isinstance(health, dict) and health.get("max_ctx"):
        max_ctx = max_ctx or int(health["max_ctx"])
    print(f"health: HTTP {status}, max_ctx {max_ctx}" + (f", {error[:200]}" if status != 200 else ""),
          file=sys.stderr)

    answers = []
    log_offset = os.path.getsize(args.elog) if args.elog and os.path.exists(args.elog) else 0
    for index, block in enumerate(blocks):
        cycle = index + 1
        messages = messages_for_cycle(blocks, answers, index)
        body = build_body(messages, max_tokens=args.max_tokens, temperature=args.temperature,
                          seed=args.seed, reasoning_effort=args.reasoning_effort,
                          stream=bool(args.stream), model=args.model)
        payload = json.dumps(body).encode("utf-8")
        expected = counter.prompt_tokens(messages, args.reasoning_effort) if counter else None
        record = {"cycle": cycle, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "chunk": {k: v for k, v in block.items() if k != "text"},
                  "expected_prompt_tokens": expected,
                  "request": {"sha256": sha256_bytes(payload), "bytes": len(payload),
                              "messages": [{"role": m["role"], "chars": len(m.get("content") or ""),
                                            "reasoning_chars": len(m.get("reasoning_content") or "")}
                                           for m in messages],
                              "body": {k: v for k, v in body.items() if k != "messages"}}}
        sampler = MemSampler(args.engine_pid, reset=True, nvidia=args.nvidia_smi,
                             interval=args.sample_interval)
        sampler.start()
        print(f"cycle {cycle}/{len(blocks)}: block {block['tokens']} tokens, {len(messages)} messages, "
              f"{len(payload)} byte body, expected prompt_tokens {expected}", file=sys.stderr)
        try:
            if args.stream:
                status_code, body_out, error, wall, ttfb = post_stream(url, body, args.timeout)
                record["ttfb_s"] = round(ttfb, 3) if ttfb is not None else None
            else:
                status_code, body_out, error, wall = post_json(url, body, args.timeout)
        finally:
            # A cycle that ends badly, a dead engine included, still stops the sampler and writes what it saw.
            sampler.stop()
        record["http_status"] = status_code
        record["wall_s"] = round(wall, 3)
        record["error"] = error
        record["memory"] = sampler.record()
        if args.coexist_pid:
            record["coexist_peak_mib"] = peak_of(args.coexist_pid)
        fields = response_fields(body_out if status_code == 200 else None)
        if status_code == 200:
            # The next turn echoes the answer VERBATIM: the record keeps a prefix, the conversation
            # keeps every byte, or the tokens the engine cached stop matching.
            message = ((body_out.get("choices") or [{}])[0]).get("message") or {}
            answers.append({"content": message.get("content"),
                            "reasoning_content": message.get("reasoning_content")})
        record["response"] = fields
        if args.elog:
            lines, log_offset = read_log_slice(args.elog, log_offset)
            record["engine_log"] = {"lines": lines}
        timings, memory = fields["timings"], record["memory"]
        print(f"  HTTP {status_code} wall {record['wall_s']}s cache_n {timings.get('cache_n')} "
              f"prompt_n {timings.get('prompt_n')} prompt_ms {timings.get('prompt_ms')} "
              f"predicted_n {timings.get('predicted_n')} "
              f"per_second {timings.get('predicted_per_second')} "
              f"rss {memory['max_rss_mib']} MiB avail {memory['min_avail_mib']} MiB"
              + (f" error {error[:200]}" if status_code != 200 else ""), file=sys.stderr)
        if args.save_bodies:
            (out_dir / f"cycle-{cycle}.request.json").write_text(json.dumps(body, indent=1), encoding="utf-8")
            (out_dir / f"cycle-{cycle}.response.json").write_text(json.dumps(body_out, indent=1),
                                                                  encoding="utf-8")
        if args.save_chunks:
            (out_dir / f"cycle-{cycle}.chunk.txt").write_text(block["text"], encoding="utf-8", newline="")
        records["cycles"].append(record)
        records["gates"] = evaluate_gates(records["cycles"], infill_tokens=args.infill_tokens,
                                          max_tokens=args.max_tokens, max_ctx=max_ctx,
                                          tolerance=args.expect_tolerance,
                                          allow_repeated_blocks=args.allow_repeated_blocks,
                                          estimate_required=counter is not None)
        records["summary"] = gate_summary(records["gates"])
        write_records(out_dir, records)
        if args.require_gates and not records["summary"]["passed"]:
            print("stopped at the first failing cycle (--require-gates)", file=sys.stderr)
            break
    records["run"]["max_ctx"] = max_ctx
    records["run"]["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    records["gates"] = evaluate_gates(records["cycles"], infill_tokens=args.infill_tokens,
                                      max_tokens=args.max_tokens, max_ctx=max_ctx,
                                      tolerance=args.expect_tolerance,
                                      allow_repeated_blocks=args.allow_repeated_blocks,
                                      estimate_required=counter is not None)
    records["summary"] = gate_summary(records["gates"])
    write_records(out_dir, records)
    return records


def get_health(url: str, timeout: float):
    target = health_url(url)
    started = time.time()
    try:
        with urllib.request.urlopen(target, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            return getattr(response, "status", 200), json.loads(raw), "", time.time() - started
    except urllib.error.HTTPError as exc:
        return exc.code, None, exc.read().decode("utf-8", errors="replace")[:2000], time.time() - started
    except Exception as exc:  # noqa: BLE001
        return 0, None, f"{type(exc).__name__}: {exc}", time.time() - started


def write_records(out_dir: Path, records: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / "records.json.tmp"
    scratch.write_text(json.dumps(records, indent=1), encoding="utf-8")
    os.replace(scratch, out_dir / "records.json")


def _cell(value) -> str:
    return "-" if value is None else (f"{value:g}" if isinstance(value, float) else str(value))


def print_summary(records: dict) -> None:
    header = ("cycle  http  cache_n  prompt_n  prompt_ms  predicted_n  per_second  wall_s"
              "  max_rss_mib  min_avail_mib  vram_mib")
    lines = [header]
    for record in records["cycles"]:
        timings = (record.get("response") or {}).get("timings") or {}
        memory = record.get("memory") or {}
        vram = ",".join(f"{k}={v}" for k, v in (memory.get("max_vram_mib") or {}).items()) or "-"
        lines.append(f"{record['cycle']:>5}  {_cell(record.get('http_status')):>4}  "
                     f"{_cell(timings.get('cache_n')):>7}  {_cell(timings.get('prompt_n')):>8}  "
                     f"{_cell(timings.get('prompt_ms')):>9}  {_cell(timings.get('predicted_n')):>11}  "
                     f"{_cell(timings.get('predicted_per_second')):>10}  {_cell(record.get('wall_s')):>7}  "
                     f"{_cell(memory.get('max_rss_mib')):>11}  {_cell(memory.get('min_avail_mib')):>13}  {vram}")
    print("\n".join(lines))
    for gate in records["gates"]:
        print(f"{'PASS' if gate['ok'] else 'FAIL'}  cycle {gate['cycle']}  {gate['gate']}: {gate['detail']}")
    summary = records["summary"]
    print(f"overall: {'PASS' if summary['passed'] else 'FAIL'} "
          f"({summary['gates'] - summary['failed']}/{summary['gates']} gates passed)")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="NemoChonk conversation-cache regime: one boot, N infill turns, no reset.",
        epilog="Engine sketch: strata-nemochonk --port 8010 --model <pack> --ctx 393216 --gpus 2 "
               "--cpu-threads 6")
    ap.add_argument("--url", default=DEFAULT_URL,
                    help=f"engine base URL or chat endpoint (default {DEFAULT_URL})")
    ap.add_argument("--engine-pid", type=int, required=True,
                    help="engine process whose memory is sampled")
    ap.add_argument("--corpus", action="append",
                    help=f"UTF-8 text corpus the infill blocks are cut from; repeat for more blocks "
                         f"(default {DEFAULT_CORPUS}, 3 blocks; a shorter file repeats its last block)")
    ap.add_argument("--corpus-sha256", help="refuse a corpus whose digest differs")
    ap.add_argument("--chunk-file",
                    help="JSON with precomputed blocks (text or path per chunk, optional tokens)")
    ap.add_argument("--gguf", help="GGUF whose tokenizer counts the blocks (else $NEMOCHONK_GGUF)")
    ap.add_argument("--tokenizer-dir",
                    help="pack or converted tokenizer directory (else $NEMOCHONK_TOKENIZER_DIR)")
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--infill-tokens", type=int, default=120000)
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--reasoning-effort", default="none",
                    help="pinned for every turn: none, low, high or max")
    ap.add_argument("--model", help="model id to send (the engine ignores it, clients show it)")
    ap.add_argument("--stream", action="store_true",
                    help="request SSE; records ttfb_s next to the timings")
    ap.add_argument("--max-ctx", type=int, default=0,
                    help="context limit for the prompt_fits gate (else read from /health)")
    ap.add_argument("--expect-tolerance", type=float, default=0.01,
                    help="allowed relative difference between engine prompt_tokens and the estimate")
    ap.add_argument("--allow-repeated-blocks", action="store_true",
                    help="record repeated blocks without failing the blocks_distinct gate")
    ap.add_argument("--timeout", type=float, default=7200.0)
    ap.add_argument("--elog", help="engine stderr log: its [nc-http] lines are recorded per cycle")
    ap.add_argument("--coexist-pid", type=int,
                    help="another process (a game) whose VmHWM is recorded")
    ap.add_argument("--confound", action="append", default=[],
                    help="boot-state confound to record (repeatable)")
    ap.add_argument("--sample-interval", type=float, default=1.0,
                    help="memory sample period in seconds")
    ap.add_argument("--no-nvidia-smi", dest="nvidia_smi", action="store_false",
                    help="skip nvidia-smi in the sampler")
    ap.add_argument("--out-dir",
                    help="record directory (default out/nemochonk_benchmark_<timestamp>)")
    ap.add_argument("--save-chunks", action="store_true",
                    help="write each block's text next to the record")
    ap.add_argument("--save-bodies", action="store_true",
                    help="write each request and response body")
    ap.add_argument("--require-gates", action="store_true",
                    help="stop at the first failing cycle")
    ap.add_argument("--json", action="store_true", help="print the record object to stdout")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and send nothing")
    args = ap.parse_args(argv)
    if args.cycles < 1 or args.infill_tokens < 1 or args.max_tokens < 1:
        ap.error("cycles, infill-tokens and max-tokens must be positive")
    if not args.dry_run and not Path(f"/proc/{args.engine_pid}").exists():
        ap.error(f"engine pid {args.engine_pid} is not running (no /proc/{args.engine_pid})")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    counter = None
    try:
        counter = load_tokenizer_counter(args.gguf, args.tokenizer_dir)
    except SystemExit:
        if not args.chunk_file:
            raise
    blocks, plan = build_plan(args, counter)
    if not args.chunk_file:
        # build_chunks already stops at --cycles; a chunk file may carry more blocks than this run takes
        blocks = blocks[:args.cycles]
    print_plan(plan, blocks)
    if args.dry_run:
        print("dry run: no engine was called, no record was written")
        return 0
    out_dir = Path(args.out_dir) if args.out_dir \
        else ROOT / "out" / f"nemochonk_benchmark_{time.strftime('%Y%m%dT%H%M%S')}"
    records = run_regime(args, blocks, plan, out_dir, counter)
    print(f"\nrecords: {out_dir / 'records.json'}")
    print_summary(records)
    if args.json:
        print(json.dumps(records, indent=1))
    return 0 if records["summary"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())