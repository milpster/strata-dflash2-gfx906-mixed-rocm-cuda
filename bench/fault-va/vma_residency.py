#!/usr/bin/env python3
"""vma_residency.py - per-VMA residency of the engine's big anonymous pool, sampled while it serves.

Why this exists: the fault lands inside the engine's 32 GiB anonymous pool, and VmRSS alone cannot say
whether THAT vma is backed. /proc/<pid>/smaps reports Rss per vma, so this distinguishes the two
remaining mechanisms:

  * pool Rss ~= its size  -> the pages exist and are mlocked; a GPU fault there means the DEVICE view
    (host registration / userptr / alias) is wrong or was invalidated.
  * pool Rss << its size  -> the pages the GPU was handed were never written by the CPU, i.e. a
    pointer was used before its memory was filled (or a stale pointer) and it merely happens to land
    inside the pool's reserved range.

Usage: vma_residency.py --pid PID [--min-gib 4] [--interval 2] [--out FILE]
Writes TSV: epoch  size_gib  rss_gib  shared_gib  anonymous  locked  huge_kb  flags
"""
import argparse, os, re, sys, time

HDR = re.compile(r"^([0-9a-f]+)-([0-9a-f]+) ")


def sample(pid, min_bytes):
    out = []
    try:
        with open("/proc/%d/smaps" % pid, "r", errors="replace") as fh:
            cur = None
            for line in fh:
                m = HDR.match(line)
                if m:
                    if cur:
                        out.append(cur)
                    lo, hi = int(m.group(1), 16), int(m.group(2), 16)
                    cur = {"lo": lo, "hi": hi, "size": hi - lo, "Rss": 0, "Shared_Clean": 0,
                           "Shared_Dirty": 0, "Anonymous": 0, "Locked": 0, "AnonHugePages": 0,
                           "flags": line.rstrip()}
                elif cur is not None and ":" in line:
                    k, v = line.split(":", 1)
                    k = k.strip()
                    if k in cur:
                        try:
                            cur[k] = int(v.split()[0])
                        except (ValueError, IndexError):
                            pass
            if cur:
                out.append(cur)
    except OSError as e:
        print("  cannot read smaps: %s" % e, file=sys.stderr)
        return []
    return [r for r in out if r["size"] >= min_bytes]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--min-gib", type=float, default=4.0)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--stop-file", default=None)
    a = ap.parse_args()
    min_bytes = int(a.min_gib * 2**30)
    fh = open(a.out, "w") if a.out else sys.stdout
    if a.out:
        fh.write("epoch\tsize_gib\trss_gib\tshared_gib\tanonymous\tlocked\thuge_kb\tflags\n")
        fh.flush()
    while True:
        if a.stop_file and os.path.exists(a.stop_file):
            break
        rows = sample(a.pid, min_bytes)
        if not rows:
            break
        for r in rows:
            fh.write("%.3f\t%.2f\t%.3f\t%.3f\t%d\t%d\t%d\t%s\n" % (
                time.time(), r["size"] / 2**30, r["Rss"] / 2**20,
                (r["Shared_Clean"] + r["Shared_Dirty"]) / 2**20,
                r["Anonymous"], r["Locked"], r["AnonHugePages"], r["flags"][:60]))
        fh.flush()
        time.sleep(a.interval)
    if a.out:
        fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
