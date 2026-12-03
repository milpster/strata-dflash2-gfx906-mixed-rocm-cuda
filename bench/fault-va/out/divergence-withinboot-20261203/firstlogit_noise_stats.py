#!/usr/bin/env python3
# firstlogit_noise_stats.py
# First-token logit noise over the within-boot window DIV-A1 (2026-12-03).
# READ-ONLY over logs/DIV-A1-firstlogits.txt.<n> (10 raw float32 dumps,
# 248320 values each) and logs/DIV-A1-analysis-passfix.txt (C8-corrected
# analysis: dump->send mapping, send kinds derived from the prompt lines,
# pairwise max|delta| cross-check). Falls back to logs/DIV-A1-analysis.txt
# only if the passfix artifact is absent (mapping and pairwise columns are
# identical for these checks in both files; parsing is token-based so both
# layouts work).
#
# Send kind rule (no cold/warm label needed on the prompt-line rows): the one
# send whose prompt line has reused=0 (full read 119919) is COLD — s1; every
# other send is a conversation-cache warm send.
#
# Output (markdown, paste-ready):
#  A) pairwise table over the 8 'first' dumps (lower triangle): max|delta|,
#     argmax idx+value both sides, argmax same?, top5 overlap; validated
#     against the analysis artifact's own pairwise numbers.
#  B) wrap-vs-wrap pair (s5-wrap .5 vs s7-wrap .8) — wraps excluded from A.
#  C) per-dump summary: max|delta| vs s1 reference, argmax token id, top5 ids.
#  D) delta distribution of the worst warm-vs-warm pair (>0.01, >0.1, >1.0).

import hashlib
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
DUMPS = os.path.join(LOGS, "DIV-A1-firstlogits.txt")
NVOCAB = 248320

RE_MAP = re.compile(r"^\s*\.(\d+)\s+(first|wrap)\s+(s\d+)\s+\S+\s+(\d+)\s+bytes\s+(\d+)\s+floats\s+sha\s+([0-9a-f]{16})")
RE_PROMPT = re.compile(r"^(\d+)\s+\S+\s+prompt\s+total=\d+\s+reused=(\d+)\s+read=(\d+)")


def pick_analysis():
    for name in ("DIV-A1-analysis-passfix.txt", "DIV-A1-analysis.txt"):
        p = os.path.join(LOGS, name)
        if os.path.exists(p):
            return p
    raise SystemExit("no analysis artifact found")


def parse_analysis(path):
    mapping = {}  # dump n -> dict(kind, send, sha16)
    kinds = {}    # send number -> cold/warm (from prompt lines: reused==0 -> cold)
    apair = {}    # (n,m) -> dict(maxd, same, top5) — for the cross-check
    section = None
    for ln in open(path, encoding="utf-8", errors="replace"):
        s = ln.rstrip("\n")
        if s.startswith("-- requests"):
            section = "req"
        elif s.startswith("-- prompt lines"):
            section = "prompt"
        elif s.startswith("-- first-logits dumps"):
            section = "dump"
        elif s.startswith("-- spec trace") or s.startswith("-- response shas") \
             or s.startswith("-- prefill counter") or s.startswith("-- cold send vs"):
            section = None
        if section == "prompt":
            mp = RE_PROMPT.match(s)
            if mp:
                kinds[int(mp.group(1))] = "cold" if int(mp.group(2)) == 0 else "warm"
        if section != "dump":
            continue
        mt = RE_MAP.match(s)
        if mt:
            n = int(mt.group(1))
            assert int(mt.group(4)) == 993280 and int(mt.group(5)) == NVOCAB, s
            mapping[n] = dict(kind=mt.group(2), send=mt.group(3), sha16=mt.group(6))
            continue
        t = s.split()
        if len(t) >= 5 and t[0].startswith(".") and t[1] == "vs" and t[2].startswith("."):
            n, m = int(t[0][1:]), int(t[2][1:])
            rest = t[3:]
            i = 0
            while i < len(rest) and rest[i] not in ("yes", "no"):  # passfix kind column
                i += 1
            rest = rest[i + 1:]  # 'no' = the eq/bytes-equal flag; max|delta| follows in both layouts
            maxd = float(rest[0])
            top5 = int(next(x.split("/")[0] for x in rest if re.fullmatch(r"\d/5", x)))
            if "same" in rest:
                same = True
                argmax_ids = {int(rest[rest.index("same") + 1].strip("()"))}
            elif "vs" in rest:
                same = False
                j = rest.index("vs")
                argmax_ids = {int(rest[j - 1]), int(rest[j + 1])}
            else:
                raise AssertionError(s)
            apair[(min(n, m), max(n, m))] = dict(maxd=maxd, same=same,
                                                 argmax=argmax_ids, top5=top5)
    assert len(mapping) == 10, len(mapping)
    assert len(kinds) == 8 and sorted(kinds.values()).count("cold") == 1, kinds
    return mapping, kinds, apair


def load(n):
    a = np.fromfile(f"{DUMPS}.{n}", dtype=np.float32)
    assert a.shape == (NVOCAB,), (n, a.shape)
    sha16 = hashlib.sha256(open(f"{DUMPS}.{n}", "rb").read()).hexdigest()[:16]
    return a, sha16


def top5(a):
    idx = np.argpartition(a, -5)[-5:]
    return sorted(idx.tolist(), key=lambda i: -float(a[i]))


def stats(a, b):
    d = np.abs(a - b)
    ia, ib = int(np.argmax(a)), int(np.argmax(b))
    return dict(maxd=float(d.max()), ia=ia, ib=ib, va=float(a[ia]), vb=float(b[ib]),
                same=(ia == ib), top5=len(set(top5(a)) & set(top5(b))), delta=d)


def main():
    apath = pick_analysis()
    mapping, kinds, apair = parse_analysis(apath)
    print(f"analysis source: {os.path.relpath(apath, HERE)}")
    arrs, shas = {}, {}
    for n in sorted(mapping):
        arrs[n], shas[n] = load(n)
        assert shas[n] == mapping[n]["sha16"], f"sha mismatch dump .{n}: {shas[n]} vs analysis {mapping[n]['sha16']}"
    print(f"sha assertions: 10/10 dumps match the analysis mapping sha16")
    firsts = sorted((n for n, v in mapping.items() if v["kind"] == "first"), key=lambda n: int(mapping[n]["send"][1:]))
    wraps = sorted((n for n, v in mapping.items() if v["kind"] == "wrap"))
    assert len(firsts) == 8 and len(wraps) == 2, (firsts, wraps)
    send = lambda n: mapping[n]["send"]
    kind = lambda n: kinds[int(send(n)[1:])]

    print()
    print(f"=== A. pairwise, 8 'first' dumps (lower triangle; s1..s8 by send order; s1 is the cold send) ===")
    print()
    print("| pair | sends | kind | max\\|delta\\| | argmax a (val) | argmax b (val) | argmax same | top5 |")
    print("|---|---|---|---|---|---|---|---|")
    worst_ww = None
    mismatch = []
    for i, n in enumerate(firsts):
        for m in firsts[i + 1:]:
            s = stats(arrs[n], arrs[m])
            kk = "cold-warm" if "cold" in (kind(n), kind(m)) else "warm-warm"
            print(f"| .{n} vs .{m} | {send(n)}-{send(m)} | {kk} | {s['maxd']:.6f} "
                  f"| {s['ia']} ({s['va']:.4f}) | {s['ib']} ({s['vb']:.4f}) "
                  f"| {'yes' if s['same'] else 'NO'} | {s['top5']}/5 |")
            if kk == "warm-warm" and (worst_ww is None or s["maxd"] > worst_ww[2]):
                worst_ww = (n, m, s["maxd"])
            ref = apair.get((min(n, m), max(n, m)))
            if (ref is None or abs(ref["maxd"] - s["maxd"]) > 1e-3
                    or ref["same"] != s["same"] or ref["top5"] != s["top5"]):
                mismatch.append((n, m, ref, {k: s[k] for k in ("maxd", "same", "top5")}))
    print()
    print(f"cross-check vs {os.path.basename(apath)} pairwise columns: "
          f"{28 - len(mismatch)}/28 agree (max|delta| 1e-3, argmax, top5); mismatches={mismatch if mismatch else 'none'}")
    print()

    print("=== B. wrap-vs-wrap (wraps excluded from A) ===")
    print()
    n, m = wraps
    s = stats(arrs[n], arrs[m])
    print("| pair | sends | max\\|delta\\| | argmax a (val) | argmax b (val) | argmax same | top5 |")
    print("|---|---|---|---|---|---|---|")
    print(f"| .{n} vs .{m} | {send(n)}wrap-{send(m)}wrap | {s['maxd']:.6f} "
          f"| {s['ia']} ({s['va']:.4f}) | {s['ib']} ({s['vb']:.4f}) "
          f"| {'yes' if s['same'] else 'NO'} | {s['top5']}/5 |")
    print()

    print(f"=== C. per-dump summary (reference = .{firsts[0]} {send(firsts[0])}) ===")
    print()
    print("| dump | send | role | file sha256/16 | argmax id | argmax val | top5 ids (desc) | max\\|delta\\| vs ref |")
    print("|---|---|---|---|---|---|---|---|")
    ref = firsts[0]
    for n in sorted(mapping):
        a = arrs[n]
        dref = 0.0 if n == ref else float(np.abs(a - arrs[ref]).max())
        print(f"| .{n} | {send(n)} | {mapping[n]['kind']}/{kind(n)} | {shas[n]} | {int(np.argmax(a))} "
              f"| {float(a.max()):.4f} | {top5(a)} | {dref:.6f} |")
    print()

    print("=== D. delta distribution, worst warm-vs-warm first pair ===")
    print()
    n, m, mx = worst_ww
    d = np.abs(arrs[n] - arrs[m])
    print(f"pair .{n} vs .{m} ({send(n)} vs {send(m)}, max|delta|={mx:.6f}), N={NVOCAB}")
    print()
    print("| threshold | logits differing | % of vocab |")
    print("|---|---|---|")
    for t in (0.01, 0.1, 1.0):
        c = int((d > t).sum())
        print(f"| >{t} | {c} | {100.0 * c / NVOCAB:.4f}% |")
    c = int((d > 0).sum())
    print(f"| any nonzero | {c} | {100.0 * c / NVOCAB:.4f}% |")
    print()
    print(f"stats: max={float(d.max()):.6f} mean={float(d.mean()):.6g} "
          f"median={float(np.median(d)):.6g} p99={float(np.percentile(d, 99)):.6g}")


if __name__ == "__main__":
    main()
