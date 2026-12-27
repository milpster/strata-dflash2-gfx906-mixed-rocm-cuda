import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "journal"))
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
from gguf_reader import GGUFFile
import strata_tokenizer as ST
from compare_engine_matcher_vs_python_pattern_20261227 import cpp_pieces

GGUF = Path("/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/"
            "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf")
CORPUS = ROOT / "bench" / "ab-v0210" / "rpcprof" / "out" / "port-ab-20261123" / "corpus"

md = GGUFFile(GGUF).metadata
tokens = list(md["tokenizer.ggml.tokens"])
merges = list(md["tokenizer.ggml.merges"])
types = list(md["tokenizer.ggml.token_type"])
PRE = md["tokenizer.ggml.pre"]

INV = {v: k for k, v in ST.bytes_to_unicode().items()}


def gpt2_decode(raw):
    out = bytearray()
    for ch in raw:
        out.append(INV.get(ch, 0))
    return bytes(out)


n_spec = 0
while n_spec < len(tokens) and types[n_spec] == 3:
    n_spec += 1
print("pre =", repr(PRE), "vocab =", len(tokens), "merges =", len(merges), "special =", n_spec)

rank_of = {}
for i in range(n_spec, len(tokens)):
    rank_of[gpt2_decode(tokens[i])] = i - n_spec


def ref_bpe(raw):
    parts = [raw[i:i + 1] for i in range(len(raw))]
    while len(parts) > 1:
        best, best_i = None, None
        for i in range(len(parts) - 1):
            r = rank_of.get(parts[i] + parts[i + 1])
            if r is not None and (best is None or r < best):
                best, best_i = r, i
        if best is None:
            break
        parts[best_i:best_i + 2] = [parts[best_i] + parts[best_i + 1]]
    return parts


def ref_encode(text):
    out = []
    for piece in cpp_pieces(text):
        raw = piece.encode("utf-8")
        direct = rank_of.get(raw)
        if direct is not None:
            out.append(n_spec + direct)
            continue
        for sub in ref_bpe(raw):
            r = rank_of.get(sub)
            if r is not None:
                out.append(n_spec + r)
            else:
                for b in sub:
                    rb = rank_of.get(bytes([b]))
                    out.append(n_spec + rb if rb is not None else 0)
    return out


print("building python tokenizer (pre=nemochonk) ...", flush=True)
py = ST.Tokenizer(tokens, merges, types, "nemochonk", {})
print("ignore_merges =", py.ignore_merges)


def compare(name, text):
    a = ref_encode(text)
    b = py.encode(text, parse_special=False)
    if a == b:
        print(f"MATCH  {name}: {len(a)} ids")
        return True
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    print(f"DIFFER {name}: ref {len(a)} vs py {len(b)} ids; first diff at {first}: "
          f"ref={a[first:first+5]} py={b[first:first+5]}")
    return False


def main():
    ok = True
    samples = [
        "The quick brown fox jumps over 13 lazy dogs in 2026.",
        "a 12345 1234567890123 007",
        "def f(x):\n\treturn x  # c\n",
        "<?xml version=\"1.0\"?> <a href='/b/c'>x</a>",
        "Numbers: 1,234.567 and \u0663\u0664\u0665\u0666 and \u00b2\u00b3",
        "caf\u00e9 \u4f60\u597d \U0001f600 \u0e01\u0e02",
    ]
    for s in samples:
        ok &= compare(repr(s)[:44], s)
    for p in sorted(CORPUS.glob("*.bin")):
        ok &= compare(p.name, p.read_text(encoding="utf-8"))
    print("ALL MATCH" if ok else "MISMATCHES FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
