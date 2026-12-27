"""Exact NemoChonk token counts, 120,000-token prefix offsets and 120k-block availability.

Offline and deterministic: the GGUF's own tokenizer metadata, the GGUF's own pre name
("tekken-num3" -> the nemochonk split rule), no network, no engine, no files written.
Offsets are reported in BOTH characters and bytes: the corpus files are read as text, the
engine counts tokens over UTF-8.

Block cutting mirrors tools/nemochonk_benchmark_regime.py exact_span_end/cut_corpus, so a
"blocks" number here is what that regime would actually take.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
import strata_tokenizer as ST

GGUF = Path("/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/"
            "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf")
CORPUS = ROOT / "bench" / "ab-v0210" / "rpcprof" / "out" / "port-ab-20261123" / "corpus"
WIKI_ARCHIVE = Path("/archive/Downloads/wiki.test.raw")
WIKI_REPO = ROOT / "data" / "quant_quality" / "wikitext2" / "wiki.test.raw"
TARGET = 120_000
SENTENCE_TAIL = "\n \t.)]}'\""


def load(gguf=GGUF):
    return ST.Tokenizer.from_gguf(gguf)


def ids_of(tok, text):
    return tok.encode(text, parse_special=False)


def n_tokens(tok, text):
    return len(ids_of(tok, text))


def exact_span_end(tok, text, start, target):
    """The end offset with exactly `target` tokens in text[start:end] (regime's bisection), else None."""
    n = len(text)
    if start >= n or target <= 0:
        return None
    probe_end = min(n, start + 20000)
    probe = n_tokens(tok, text[start:probe_end])
    if probe <= 0:
        return None
    guess = start + max(1, int((probe_end - start) * target / probe))
    lo, hi = start + 1, min(n, max(guess * 2, guess + 4096))
    while lo < hi:
        mid = (lo + hi) // 2
        if n_tokens(tok, text[start:mid]) < target:
            lo = mid + 1
        else:
            hi = mid
    if lo > n or n_tokens(tok, text[start:lo]) != target:
        return None
    last, hi = lo, n
    while last < hi:
        mid = (last + hi + 1) // 2
        if n_tokens(tok, text[start:mid]) == target:
            last = mid
        else:
            hi = mid - 1
    for cut in range(lo, min(last, n - 1, lo + 4096) + 1):
        if text[cut - 1] in SENTENCE_TAIL:
            return cut
    return lo


def cut_blocks(tok, text, target, want):
    blocks, cursor = [], 0
    while len(blocks) < want and cursor < len(text):
        end = exact_span_end(tok, text, cursor, target)
        if end is None:
            break
        block = text[cursor:end]
        blocks.append({"start_char": cursor, "end_char": end,
                       "start_byte": len(text[:cursor].encode("utf-8")),
                       "end_byte": len(text[:end].encode("utf-8")),
                       "ids": n_tokens(tok, block),
                       "sha256": hashlib.sha256(block.encode("utf-8")).hexdigest()})
        cursor = end
    return blocks


def main():
    t0 = time.time()
    tok = load()
    print(f"tokenizer gguf={GGUF.name}")
    print(f"pre={tok.pre!r} kind={ST.pre_tokenizer_kind(tok.pre)} vocab={len(tok.tokens)} "
          f"bos={tok.special_ids.get('tokenizer.ggml.bos_token_id')} "
          f"eos={tok.special_ids.get('tokenizer.ggml.eos_token_id')} "
          f"pad={tok.special_ids.get('tokenizer.ggml.padding_token_id')} "
          f"ignore_merges={tok.ignore_merges}")
    print()

    sources = [(p.name, p) for p in sorted(CORPUS.glob("*.bin"))]
    sources += [("archive/wiki.test.raw", WIKI_ARCHIVE), ("repo/wiki.test.raw", WIKI_REPO)]

    rows = []
    print(f"{'file':30s} {'chars':>9s} {'bytes':>9s} {'ids':>8s} {'t/char':>7s} "
          f"{'120k:char':>9s} {'120k:byte':>9s} {'linecut':>8s} {'blocks':>6s}")
    for name, path in sources:
        if not path.is_file():
            continue
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        total = n_tokens(tok, text)
        char_cut = byte_cut = line_cut = None
        blocks = []
        if total >= TARGET:
            char_cut = exact_span_end(tok, text, 0, TARGET)
            if char_cut is not None:
                byte_cut = len(text[:char_cut].encode("utf-8"))
                line_cut = next((c for c in range(char_cut, min(len(text), char_cut + 16384))
                                 if text[c - 1] == "\n"), char_cut)
            blocks = cut_blocks(tok, text, TARGET, 6)
        rows.append({"name": name, "file": str(path), "chars": len(text), "bytes": len(raw),
                     "ids": total, "tokens_per_char": round(total / len(text), 4),
                     "prefix120k_char": char_cut, "prefix120k_byte": byte_cut,
                     "prefix120k_linecut_char": line_cut,
                     "yields_120k": total >= TARGET, "blocks_120k": blocks,
                     "sha256": hashlib.sha256(raw).hexdigest()})
        print(f"{name:30s} {len(text):9d} {len(raw):9d} {total:8d} {total / len(text):7.4f} "
              f"{(str(char_cut) if char_cut is not None else '-'):>9s} "
              f"{(str(byte_cut) if byte_cut is not None else '-'):>9s} "
              f"{(len(blocks) if blocks else 0):6d}")

    print()
    print("--- 120,000-token prefixes, re-counted from the slice")
    for r in rows:
        if not r["yields_120k"]:
            print(f"{r['name']}: {r['ids']} ids - CANNOT yield {TARGET}")
            continue
        text = Path(r["file"]).read_text(encoding="utf-8")
        c = r["prefix120k_char"]
        lc = r["prefix120k_linecut_char"]
        print(f"{r['name']}: char {c} / byte {r['prefix120k_byte']} -> {n_tokens(tok, text[:c])} ids"
              f" | line cut char {lc} -> {n_tokens(tok, text[:lc])} ids"
              f" | sha256 {hashlib.sha256(text[:c].encode('utf-8')).hexdigest()[:16]}")

    print()
    print("--- distinct 120,000-token blocks each corpus holds (regime cut order)")
    for r in rows:
        if not r["blocks_120k"]:
            continue
        print(f"{r['name']}: {len(r['blocks_120k'])} block(s)")
        for i, b in enumerate(r["blocks_120k"]):
            print(f"   block {i}: chars {b['start_char']}-{b['end_char']} bytes "
                  f"{b['start_byte']}-{b['end_byte']} ids {b['ids']} sha {b['sha256'][:16]}")
    bench = {r["name"]: r for r in rows if r["name"].endswith(".bin") and r["blocks_120k"]}
    if bench:
        shas = {b["sha256"] for r in bench.values() for b in r["blocks_120k"]}
        print(f"bench corpora holding a 120k block: {len(bench)}; distinct block shas among them: {len(shas)}")

    print()
    print("--- nesting (why a second bench corpus is not a second distinct block)")
    named = {r["name"]: r for r in rows}
    bench_names = [n for n in named if n.endswith(".bin")]
    for a in bench_names:
        ta = Path(named[a]["file"]).read_text(encoding="utf-8")
        for b in bench_names:
            if a < b and ta.startswith(Path(named[b]["file"]).read_text(encoding="utf-8")):
                print(f"   {a} begins with the whole of {b}")
    print()
    print(json.dumps(rows, indent=1))
    print(f"elapsed {time.time() - t0:.1f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())