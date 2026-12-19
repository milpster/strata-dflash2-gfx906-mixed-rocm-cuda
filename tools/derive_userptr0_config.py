#!/usr/bin/env python3
"""Derive the HSA_USERPTR_FOR_PAGED_MEM=0 trial config from the promoted port-0218 tuple.

Adds ONLY the env key HSA_USERPTR_FOR_PAGED_MEM=0 plus the derived_from / derived_note
provenance strings, keeping every args token, every other env key and every other
top-level value byte-identical to prod-config-port0218-nohuge.json. Key order preserved,
the new env key inserted in the existing alphabetical position.

Why this key: on AMD a cudaMemcpy from a pageable host buffer converts the source into a
GPU userptr (pinning its pages in place). ROCclr keeps that mapping, so a later unmap or
reuse of the same host pages can leave a live GPU translation pointing at pages the
driver considers gone - the [mmhub0] XDMA no-retry permission fault. The 32 GiB RAM pool
VMA has 0 huge pages and is mlocked and still faults under park/restore churn, so THP and
swapping are already eliminated; disabling the pageable-to-userptr conversion removes the
path itself rather than routing around a size threshold (which is dead: any
GPU_PINNED_MIN_XFER_SIZE >= 65536 makes hipGetDeviceCount report 0 devices).

NOT PROMOTED. Usage: python3 tools/derive_userptr0_config.py [--check]
"""
import json
import pathlib
import sys

SRC = "prod-config-port0218-nohuge.json"
DST = "prod-config-port0218-userptr0.json"
KEY = "HSA_USERPTR_FOR_PAGED_MEM"
VALUE = "0"

NOTE = (
    "Trial 2026-11-24. NOT PROMOTED. The promoted tuple plus HSA_USERPTR_FOR_PAGED_MEM=0, "
    "which disables ROCclr's pageable-to-userptr conversion: the pin-in-place path that turns "
    "our 2.54 MiB pool blobs into GPU userptrs it then keeps. Reason: the 32 GiB pool VMA has "
    "0 huge pages (THP eliminated) and is mlocked (swap eliminated), yet the amdgpu no-retry "
    "permission fault still recurs under park/restore churn. The size-threshold route is dead - "
    "any GPU_PINNED_MIN_XFER_SIZE >= 65536 makes hipGetDeviceCount report 0 devices, while the "
    "blob needs >= 2662400, so no value can both clear the blob and boot "
    "(journal/xfer-threshold-enum-blocker-2026-11-24.md). ONLY this one env key was added."
)


def derive(src):
    out = json.loads(json.dumps(src))            # deep copy, order preserved
    env = out["env"]
    merged = {}
    for k, v in env.items():                      # re-insert in alphabetical position
        if k > KEY and KEY not in merged:
            merged[KEY] = VALUE
        merged[k] = v
    if KEY not in merged:
        merged[KEY] = VALUE
    out["env"] = merged
    out["derived_from"] = SRC
    out["derived_note"] = NOTE
    return out


def diff_paths(a, b, path=""):
    """Every leaf that differs, by dotted path. Proves the delta is only what we intend."""
    found = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            p = f"{path}.{k}" if path else k
            if k not in a:
                found.append((p, "<absent>", b[k]))
            elif k not in b:
                found.append((p, a[k], "<absent>"))
            else:
                found.extend(diff_paths(a[k], b[k], p))
    elif isinstance(a, list) and isinstance(b, list):
        if a != b:
            found.append((path, f"list[{len(a)}]", f"list[{len(b)}]"))
    elif a != b:
        found.append((path, a, b))
    return found


def main():
    check = "--check" in sys.argv[1:]
    src = json.loads(pathlib.Path(SRC).read_text())
    want = derive(src)
    d = pathlib.Path(DST)

    allowed = {KEY.join(["env.", ""]), "derived_from", "derived_note"}
    delta = diff_paths(src, want)
    bad = [x for x in delta if x[0] not in allowed]

    if check:
        problems = []
        if not d.exists():
            problems.append(f"{DST} does not exist")
        else:
            on_disk = json.loads(d.read_text())
            on_disk_delta = diff_paths(src, on_disk)
            extra = [x for x in on_disk_delta if x[0] not in allowed]
            missing = [x for x in delta if x not in on_disk_delta]
            if extra:
                problems.append(f"unexpected delta in {DST}: {extra}")
            if missing:
                problems.append(f"missing expected delta in {DST}: {missing}")
            if on_disk.get("env", {}).get(KEY) != VALUE:
                problems.append(f"{DST} env.{KEY} != {VALUE!r}")
            if on_disk.get("args") != src.get("args"):
                problems.append(f"{DST} args differ from {SRC}")
            if len(on_disk.get("args", [])) != len(src.get("args", [])):
                problems.append("arg count differs")
            # derived_from/derived_note exist in both files, so the key SET must be equal;
            # no top-level key may be added or dropped.
            if set(on_disk) != set(src):
                problems.append(f"top-level key set differs: {set(on_disk) ^ set(src)}")
        if problems:
            print("FAIL")
            for p in problems:
                print("  " + p)
            return 1
        print(f"OK: {DST} matches {SRC} + env.{KEY}={VALUE}")
        print(f"  args identical: {len(src['args'])} tokens (count unchanged)")
        print(f"  delta paths ({len(delta)}): {[x[0] for x in delta]}")
        return 0

    if bad:
        print(f"REFUSING: derivation touches paths outside the contract: {bad}")
        return 1
    d.write_text(json.dumps(want, indent=1) + chr(10))
    print(f"wrote {DST}")
    print(f"  added env.{KEY}={VALUE}; args unchanged ({len(want['args'])} tokens)")
    print(f"  delta paths ({len(delta)}): {[x[0] for x in delta]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
