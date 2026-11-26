#!/usr/bin/env python3
"""boot_fault_features.py - which boot configuration has EVER produced the XDMA fault?

The question this answers is not "how often" but "is there a configuration that has never yielded it".
That is a different computation: split every engine log into BOOTS (the logs append across boots of the
same key), then for each boot record whether a fault occurred in it and what it printed about itself.

Boot delimiter: "file tier (experts.bin)" is printed exactly once per engine start (verified: 2 in a
two-boot log, 1 in a one-boot log). Faults are attributed to the boot whose segment contains them,
which is what makes this immune to the shared-log defect that has bitten the harness five times.

Usage: boot_fault_features.py [--shape 58k|all] [--json OUT]
"""
import argparse, glob, json, os, re, sys

ROOT = "/mnt/srcds/Strata"
LOGS = os.path.join(ROOT, "bench/ab-v0210/rpcprof/out/port-ab-20261123/logs")
DELIM = "file tier (experts.bin)"

FEATURES = {
    "page_cache_pct": re.compile(r"page cache has room for (\d+)%"),
    "swapin_depth": re.compile(r"STRATA_SWAPIN_DEPTH=(\d+)"),
    "rings_mib": re.compile(r"ring (\d+), ~(\d+) MiB of staging"),
    "mmq": re.compile(r"prefill mmq: (\w+) \((env=\d)\)"),
    "i8_layers": re.compile(r"(\d+) of (\d+) layers on the (int8 kernels|FP16 path)"),
    "dense": re.compile(r"dense[^\n]*?(\d+) matrices[^\n]*?([\d.]+) MiB"),
    "prompt_f16": re.compile(r"STRATA_HIP_PROMPT_F16=(\d)"),
    "pc_release": re.compile(r"file page-cache release (ON|OFF)"),
    "vram_free_at_start": re.compile(r"(\d+) MiB of VRAM free"),
    "pool_hugepage": re.compile(r"pool[^\n]*hugepage[^\n]*?(on|off)", re.I),
    "gtt_lock": re.compile(r"(?:GTT|lock)[^\n]*?(\d+) MiB", re.I),
}
FAULT = re.compile(r"Memory access fault")


def segments(path):
    raw = open(path, "rb").read().replace(b"\0", b"").decode("utf-8", "replace")
    idx = [m.start() for m in re.finditer(re.escape(DELIM), raw)]
    if not idx:
        return []                      # not an engine log with boots in it
    idx[0] = 0
    out = []
    for i, s in enumerate(idx):
        e = idx[i + 1] if i + 1 < len(idx) else len(raw)
        out.append(raw[s:e])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="all")
    ap.add_argument("--json")
    a = ap.parse_args()

    boots = []
    for path in sorted(glob.glob(os.path.join(LOGS, "*.engine.log"))):
        key = os.path.basename(path)[:-len(".engine.log")]
        for n, seg in enumerate(segments(path)):
            row = {"key": key, "boot_index": n,
                   "arm": "A" if "-A-" in key else ("B" if "-B-" in key else "?"),
                   "faults": len(FAULT.findall(seg)),
                   "judge_lines": len(re.findall(r"prompt \d+ tokens = ", seg)),
                   "bytes": len(seg)}
            for name, rx in FEATURES.items():
                m = rx.search(seg)
                row[name] = (m.group(1) if m.groups() else m.group(0)) if m else None
                if name == "i8_layers" and m:
                    row["i8_layers"] = m.group(3)
                if name == "rings_mib" and m:
                    row["rings_mib"] = m.group(2)
            # cold 58k read in this boot?
            row["cold_58k"] = bool(re.search(r"prompt 58\d\d\d tokens = 0 reused", seg))
            row["has_58k"] = bool(re.search(r"prompt 58\d\d\d tokens", seg))
            boots.append(row)

    interesting = [b for b in boots if b["has_58k"] or b["faults"]]
    print("  %d engine logs, %d boots segmented, %d with a 58k leg or a fault" % (
        len(glob.glob(os.path.join(LOGS, "*.engine.log"))), len(boots), len(interesting)))
    print()
    hdr = "  %-22s %-3s %-5s %-5s %-6s %-6s %-5s %-9s %s" % (
        "key", "arm", "fault", "58k", "cold", "cache%", "swapin", "i8/pf16", "mmq")
    print(hdr)
    for b in interesting:
        print("  %-22s %-3s %-5s %-5s %-6s %-6s %-5s %-9s %s" % (
            b["key"], b["arm"], b["faults"], b["has_58k"], b["cold_58k"],
            b["page_cache_pct"], b["swapin_depth"], (b["i8_layers"] or "-")[:9],
            (b["mmq"] or "-")))

    print()
    print("  === by feature value: faults / boots (58k boots only) ===")
    c58 = [b for b in boots if b["has_58k"]]
    for feat in ("page_cache_pct", "swapin_depth", "i8_layers", "mmq", "prompt_f16",
                 "pc_release", "arm"):
        groups = {}
        for b in c58:
            groups.setdefault(str(b[feat]), [0, 0])
            groups[str(b[feat])][1] += 1
            if b["faults"]:
                groups[str(b[feat])][0] += 1
        parts = ["%s: %d/%d" % (k, v[0], v[1]) for k, v in sorted(groups.items())]
        print("  %-16s %s" % (feat, "   ".join(parts)))
    if a.json:
        json.dump(boots, open(a.json, "w"), indent=2)
        print("\n  wrote %s" % a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
