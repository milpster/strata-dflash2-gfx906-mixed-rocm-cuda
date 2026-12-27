import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
import tiktoken
from gguf_reader import GGUFFile
import strata_tokenizer as ST

GGUF = Path("/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/"
            "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf")
CORPUS = ROOT / "bench" / "ab-v0210" / "rpcprof" / "out" / "port-ab-20261123" / "corpus"

md = GGUFFile(GGUF).metadata
tokens = list(md["tokenizer.ggml.tokens"])
merges = list(md["tokenizer.ggml.merges"])
types = list(md["tokenizer.ggml.token_type"])
n_spec = 0
while n_spec < len(tokens) and types[n_spec] == 3:
    n_spec += 1

INV = {v: k for k, v in ST.bytes_to_unicode().items()}


def raw_of(tok):
    return bytes(INV.get(ch, 0) for ch in tok)


ranks = {raw_of(tokens[i]): i - n_spec for i in range(n_spec, len(tokens))}
enc = tiktoken.Encoding("nemochonk-gguf", pat_str=ST.NEMOCHONK_PATTERN, mergeable_ranks=ranks,
                        special_tokens={})
py = ST.Tokenizer(tokens, merges, types, "nemochonk", {})

def main():
    ok = True
    texts = [(p.name, p.read_text(encoding="utf-8")) for p in sorted(CORPUS.glob("*.bin"))]
    wiki = Path("/archive/Downloads/wiki.test.raw")
    if wiki.is_file():
        texts.append((wiki.name, wiki.read_text(encoding="utf-8")))
    for name, text in texts:
        a = [n_spec + r for r in enc.encode_ordinary(text)]
        b = py.encode(text, parse_special=False)
        if a == b:
            print(f"MATCH  {name}: {len(a)} ids ({len(text)} chars)")
        else:
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            print(f"DIFFER {name}: tiktoken {len(a)} vs python {len(b)}; first diff {first}: "
                  f"{a[first:first+4]} vs {b[first:first+4]}")
            ok = False
    print("ALL MATCH" if ok else "MISMATCHES FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
