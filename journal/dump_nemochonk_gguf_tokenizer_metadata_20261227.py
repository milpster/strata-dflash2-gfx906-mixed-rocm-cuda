import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
from gguf_reader import GGUFFile

GGUF = Path("/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/"
            "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf")

md = GGUFFile(GGUF).metadata
keys = ["tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens",
        "tokenizer.ggml.merges", "tokenizer.ggml.token_type",
        "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.padding_token_id", "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.add_eos_token", "tokenizer.chat_template",
        "general.architecture", "general.name"]
for k in keys:
    v = md.get(k)
    if isinstance(v, list):
        print(f"{k} = <list len={len(v)}> first={v[:4]!r}")
    elif isinstance(v, str):
        print(f"{k} = {v!r}"[:300])
    else:
        print(f"{k} = {v!r}")
print("all tokenizer keys:", sorted(k for k in md if k.startswith("tokenizer")))
