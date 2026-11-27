#!/usr/bin/env python3
"""build_alt58k_corpus.py - build and verify the alt58k cold-read corpora.

The seven corpora every cold 58k read has used so far
(alt58k-seed<seed>.ctx323200.bin, seeds 1730-1733 and 1740-1742) were built
the way bench/fault-va/prime_test.sh builds its alternate: one call to
champions_prepare.build_paired_prompt("alt58k", 0, 323200, seed=SEED).
The generator draws its word stream from random.Random(seed) with the same
draw order for every corpus, so the seed - not the work tag - is what makes
the bytes different and the read genuinely cold.

  --verify            regenerate every existing corpus in memory and compare
                      sha256 with the file on disk. Writes nothing. Exit 1 on
                      a mismatch, so "can I rebuild it?" is answered by bytes.
  --build SEED ...    write alt58k-seed<SEED>.ctx323200.bin for each seed that
                      does not exist yet (CPU only, ~316 KiB each).
  --list              print the sha256 table of the corpora on disk.

No engine, no GPU, no port. The files live under
bench/fault-va/out/corpus/ and are gitignored build products.
"""
import argparse
import hashlib
import pathlib
import sys

ROOT = pathlib.Path("/mnt/srcds/Strata")
sys.path.insert(0, str(ROOT / "bench/ab-v0210/rpcprof"))
import champions_prepare as cp  # noqa: E402

OUT = ROOT / "bench/fault-va/out/corpus"
CTX = 323200
EXISTING = (1730, 1731, 1732, 1733, 1740, 1741, 1742)
# Opt-in long-response variant. Same 323,200-byte shape and the same seeded word stream as the
# frozen corpus, but the head tag is replaced by an instruction that asks for a long numbered
# enumeration. Used only when a caller passes --longgen (or tg_ab.sh --longtg); the frozen
# alt58k files above and every default read are untouched. One deterministic file per seed, so
# each read position gets its own bytes and no two reads can share a prompt cache.
LONG_NAME = "alt58k-longgen"
# Practical 240k mode: ~4.1x the frozen corpus, sized to land near 239k-240k prompt tokens on this
# tokenizer (323,200 bytes -> 58,435 tokens measured; 1,325,120 bytes is 4.1x, a starting point, not
# a token claim: the engine's judge line reports the actual count). Deterministic per seed and
# byte-identical across arms, which is what fairness needs; sha ceremony is not required here.
PRACTICAL_NAME = "alt58k-240k"
PRACTICAL_CTX = 1325120
LONG_INSTRUCTION = (
    "[champs work={name} pair=0 ctx={ctx}]\n"
    "Task: reproduce the reference text below as a numbered list. Write one numbered item per "
    "line, item 1 first, and continue without summarising or stopping early until the list "
    "reaches item 400. Do not add commentary before or after the list.\n"
)


def build(seed: int) -> bytes:
    blob = cp.build_paired_prompt("alt58k", 0, CTX, seed=seed)
    assert len(blob) == CTX, (seed, len(blob))
    return blob


def path_for(seed: int) -> pathlib.Path:
    return OUT / ("alt58k-seed%d.ctx%d.bin" % (seed, CTX))


def long_path_for(seed: int, name: str = LONG_NAME, ctx: int = CTX) -> pathlib.Path:
    return OUT / ("%s-seed%d.ctx%d.bin" % (name, seed, ctx))


def build_longgen(seed: int, ctx: int = CTX, name: str = LONG_NAME) -> bytes:
    """The long-response corpus: identical generator, instruction head, exactly ctx bytes.

    Same words for a given seed at any size (the generator's draw order does not depend on ctx),
    so 240k is the 58k body with more filler, not a different prompt family.
    """
    blob = cp.build_paired_prompt(name, 0, ctx, seed=seed)
    _tag, _, body = blob.partition(b"\n")
    out = LONG_INSTRUCTION.format(name=name, ctx=ctx).encode() + body
    if len(out) < ctx:
        out += b"." * (ctx - len(out))
    out = out[:ctx]
    assert len(out) == ctx, (seed, len(out))
    return out


def sha(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def cmd_verify(args) -> int:
    bad = 0
    print("%-6s %-66s %s" % ("seed", "sha256", "file"))
    seeds = list(args.seeds) if args.seeds else list(EXISTING)
    for seed in seeds:
        path = path_for(seed)
        if not path.exists():
            print("%-6d %-66s MISSING" % (seed, "-"))
            bad += 1
            continue
        on_disk = path.read_bytes()
        rebuilt = build(seed)
        state = "MATCH" if rebuilt == on_disk else "DIFF"
        if state == "DIFF":
            bad += 1
        print("%-6d %-66s %s %s" % (seed, sha(on_disk), state, path.name))
    print("verify: %s" % ("all corpora reproduce byte for byte" if bad == 0
                          else "%d corpus/corpora did NOT reproduce" % bad))
    return 0 if bad == 0 else 1


def cmd_build(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        path = path_for(seed)
        if path.exists() and not args.force:
            print("%-6d %-66s exists (sha %s); not rewritten" % (seed, path.name, sha(path.read_bytes())))
            continue
        blob = build(seed)
        path.write_bytes(blob)
        print("%-6d %-66s wrote %d bytes, sha %s" % (seed, path.name, len(blob), sha(blob)))
    return 0


def cmd_longgen(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        path = long_path_for(seed, args.name if hasattr(args, "name") else LONG_NAME, args.ctx)
        blob = build_longgen(seed, args.ctx, args.name if hasattr(args, "name") else LONG_NAME)
        if path.exists() and not args.force:
            on_disk = path.read_bytes()
            if on_disk == blob:
                print("%-6d %-52s exists, sha %s (matches)" % (seed, path.name, sha(blob)))
                continue
            print("%-6d %-52s exists with a DIFFERENT sha; use --force" % (seed, path.name))
            return 1
        path.write_bytes(blob)
        print("%-6d %-52s wrote %d bytes, sha %s" % (seed, path.name, len(blob), sha(blob)))
    return 0


def cmd_list(args) -> int:
    print("%-6s %-66s %s" % ("seed", "sha256", "file"))
    for path in sorted(OUT.glob("alt58k-seed*.ctx%d.bin" % CTX)):
        data = path.read_bytes()
        seed = path.name.split("seed", 1)[1].split(".", 1)[0]
        print("%-6s %-66s %s" % (seed, sha(data), path.name))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--seeds", type=int, nargs="*", default=[])
    v.set_defaults(func=cmd_verify)
    b = sub.add_parser("build")
    b.add_argument("--seeds", type=int, nargs="+", required=True)
    b.add_argument("--force", action="store_true")
    b.set_defaults(func=cmd_build)
    lg = sub.add_parser("longgen")
    lg.add_argument("--seeds", type=int, nargs="+", default=list(EXISTING))
    lg.add_argument("--ctx", type=int, default=CTX)
    lg.add_argument("--name", default=LONG_NAME)
    lg.add_argument("--force", action="store_true")
    lg.set_defaults(func=cmd_longgen)
    pr = sub.add_parser("practical")
    pr.add_argument("--seeds", type=int, nargs="+", default=list(EXISTING))
    pr.add_argument("--ctx", type=int, default=PRACTICAL_CTX)
    pr.add_argument("--name", default=PRACTICAL_NAME)
    pr.add_argument("--force", action="store_true")
    pr.set_defaults(func=cmd_longgen)
    ls = sub.add_parser("list")
    ls.set_defaults(func=cmd_list)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
