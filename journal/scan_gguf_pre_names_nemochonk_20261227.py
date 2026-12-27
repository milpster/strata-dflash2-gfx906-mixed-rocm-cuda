import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
from gguf_reader import GGUFFile

CANDIDATES = [
    Path("/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"),
    Path("/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf"),
    Path("/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/mmproj-F16.gguf"),
]
for p in sorted(Path("/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-DFlash2").glob("*.gguf")):
    CANDIDATES.append(p)

for p in CANDIDATES:
    if not p.is_file():
        print(p, "MISSING")
        continue
    try:
        md = GGUFFile(p).metadata
    except Exception as e:
        print(p.name, "unreadable:", e)
        continue
    print(f"{p.name}: architecture={md.get('general.architecture')!r} "
          f"model={md.get('tokenizer.ggml.model')!r} pre={md.get('tokenizer.ggml.pre')!r} "
          f"tokens={len(md.get('tokenizer.ggml.tokens') or [])} "
          f"merges={len(md.get('tokenizer.ggml.merges') or [])}")
