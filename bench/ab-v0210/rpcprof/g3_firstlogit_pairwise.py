#!/usr/bin/env python3
# g3_firstlogit_pairwise.py
# G3 probe P1 analysis (2026-12-06, oracle round-2 acceptance criterion): pairwise
# max|delta| over first-window vocab-logit dumps produced by STRATA_DUMP_FIRST_LOGITS
# (generate.cpp:23496, one float32 row per request's first window, written <path>.<n>).
#
# Method adapted from bench/fault-va/out/divergence-withinboot-20261203/firstlogit_noise_stats.py
# (stats()/top5() verbatim in spirit); this window's dumps are plain files with no
# companion analysis artifact, so the mapping layer is replaced by file arguments.
#
# usage: python3 g3_firstlogit_pairwise.py DUMP [DUMP ...] [--ref DUMP]
#   DUMP   a float32 logit row file (size must be vocab*4, consistent across args)
#   --ref  reference dump for the per-dump summary (default: the first DUMP)
#
# Output (markdown, paste-ready):
#   A) pairwise table (lower triangle): max|delta|, argmax idx+val both sides, same, top5
#   B) per-dump summary vs the reference
#   C) delta distribution + stats for the worst pair
import sys

import numpy as np


def top5(a):
    idx = np.argpartition(a, -5)[-5:]
    return sorted(idx.tolist(), key=lambda i: -float(a[i]))


def stats(a, b):
    d = np.abs(a - b)
    ia, ib = int(np.argmax(a)), int(np.argmax(b))
    return dict(maxd=float(d.max()), ia=ia, ib=ib, va=float(a[ia]), vb=float(b[ib]),
                same=(ia == ib), top5=len(set(top5(a)) & set(top5(b))), delta=d)


def main():
    args = sys.argv[1:]
    ref_arg = None
    if "--ref" in args:
        i = args.index("--ref")
        ref_arg = args[i + 1]
        del args[i:i + 2]
    if len(args) < 2:
        raise SystemExit("need at least two DUMP files")

    arrs, n = {}, 0
    for p in args:
        a = np.fromfile(p, dtype=np.float32)
        if n == 0:
            n = a.shape[0]
        elif a.shape[0] != n:
            raise SystemExit(f"vocab mismatch: {p} has {a.shape[0]} floats, expected {n}")
        arrs[p] = a
    print(f"dumps: {len(arrs)}, vocab floats: {n} (float32, {4 * n / 1e6:.1f} MB per row)")

    paths = list(arrs)
    ref = ref_arg if ref_arg in arrs else paths[0]

    print()
    print("=== A. pairwise (all dumps, lower triangle) ===")
    print()
    print("| pair | max|delta| | argmax a (val) | argmax b (val) | argmax same | top5 |")
    print("|---|---|---|---|---|---|")
    worst = None
    for i, p in enumerate(paths):
        for q in paths[i + 1:]:
            s = stats(arrs[p], arrs[q])
            print(f"| {p.rsplit('/', 1)[-1]} vs {q.rsplit('/', 1)[-1]} | {s['maxd']:.6f} "
                  f"| {s['ia']} ({s['va']:.4f}) | {s['ib']} ({s['vb']:.4f}) "
                  f"| {'yes' if s['same'] else 'NO'} | {s['top5']}/5 |")
            if worst is None or s["maxd"] > worst[2]:
                worst = (p, q, s["maxd"], s)

    print()
    print(f"=== B. per-dump summary (reference = {ref.rsplit('/', 1)[-1]}) ===")
    print()
    print("| dump | argmax id | argmax val | top5 ids (desc) | max|delta| vs ref |")
    print("|---|---|---|---|---|")
    for p in paths:
        a = arrs[p]
        dref = 0.0 if p == ref else float(np.abs(a - arrs[ref]).max())
        print(f"| {p.rsplit('/', 1)[-1]} | {int(np.argmax(a))} | {float(a.max()):.4f} "
              f"| {top5(a)} | {dref:.6f} |")

    print()
    p, q, mx, s = worst
    d = s["delta"]
    print(f"=== C. delta distribution, worst pair ({p.rsplit('/', 1)[-1]} vs {q.rsplit('/', 1)[-1]}, max|delta|={mx:.6f}) ===")
    print()
    print("| threshold | logits differing | % of vocab |")
    print("|---|---|---|")
    for t in (0.01, 0.1, 1.0):
        c = int((d > t).sum())
        print(f"| >{t} | {c} | {100.0 * c / n:.4f}% |")
    c = int((d > 0).sum())
    print(f"| any nonzero | {c} | {100.0 * c / n:.4f}% |")
    print()
    print(f"stats: max={float(d.max()):.6f} mean={float(d.mean()):.6g} "
          f"median={float(np.median(d)):.6g} p99={float(np.percentile(d, 99)):.6g}")


if __name__ == "__main__":
    main()
