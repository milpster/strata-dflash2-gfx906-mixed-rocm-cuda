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


def build(seed: int) -> bytes:
    blob = cp.build_paired_prompt("alt58k", 0, CTX, seed=seed)
    assert len(blob) == CTX, (seed, len(blob))
    return blob


def path_for(seed: int) -> pathlib.Path:
    return OUT / ("alt58k-seed%d.ctx%d.bin" % (seed, CTX))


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
    ls = sub.add_parser("list")
    ls.set_defaults(func=cmd_list)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
