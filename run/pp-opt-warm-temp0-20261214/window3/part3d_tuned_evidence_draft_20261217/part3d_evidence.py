"""Part 3D evidence only. No serving or hardware interaction."""
import hashlib
import os
import re

TABLE_SHA = "1d3a9254ed6a14b818650331a9ee7b643e030340fda2fd5d11cccd2292a52346"
ENGINE_SHA = "ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891"
ARCH, VERSION = "gfx906", "4.1.0.cefa4a9b-dirty"
DOWN = (2560, 640, 2560)
MAX_LOG = 64 * 1024 * 1024
PIN = ("prefill gemm: STRATA_PREFILL_ATOMICS=not_allowed: this tuned rocBLAS "
       "handle's GEMMs run with atomics disallowed (the pin took)")
START = re.compile(rb"(?m)^\[strata\] [0-9-]+ [0-9:]+ engine started: (\S+) --serve(?: |$)")
PICK = re.compile(rb"prefill gemm: rocBLAS solution (-?\d+) for T=(\d+) N=(\d+) K=(\d+) ldy=(\d+)")
SUMMARY = re.compile(rb"prefill gemm: rocBLAS tuning summary tuned_launches=(\d+) fallbacks=(\d+)")


class EvidenceError(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise EvidenceError(reason)


def read_table(path):
    with path.open("rb") as f:
        raw = f.read(65537)
    require(hashlib.sha256(raw).hexdigest() == TABLE_SHA, "pinned table digest mismatch")
    physical = raw.decode("ascii").splitlines()
    rows = [line.partition("#")[0].split() for line in physical]
    require(len(physical) == 116 and len(rows) == 116 and
            rows[0] == ["STRATA_ROCBLAS_TUNING_V1", ARCH, VERSION], "table header/length mismatch")
    buckets, all_keys, n_tuned = {}, set(), 0
    for typ, n, k, ldy, t, solution in rows[1:]:
        n, k, ldy, t = map(int, (n, k, ldy, t))
        key = (n, k, ldy, t)
        require(typ == "f16o" and min(n, k, t) > 0 and ldy >= n and key not in all_keys,
                "invalid or duplicate table key")
        all_keys.add(key)
        sol = None if solution == "default" else int(solution)
        if (n, k, ldy) == DOWN:
            buckets[t] = sol
        n_tuned += sol is not None
    require(bool(buckets), "no down rows")
    return buckets, len(all_keys), n_tuned


def nearest(buckets, t):
    bucket = min(buckets, key=lambda b: (abs(b - t), b))
    return bucket, buckets[bucket]


def snapshot(path):
    with path.open("rb") as f:
        before = os.fstat(f.fileno())
        raw = f.read(MAX_LOG + 1)
        after = os.fstat(f.fileno())
    require(len(raw) <= MAX_LOG and len(raw) == before.st_size == after.st_size and
            before.st_mtime_ns == after.st_mtime_ns, "log over limit or changed while reading")
    return (before.st_dev, before.st_ino), raw


def begin(table_path, log_path, inode, identity, records, last_proc, leg_names, engine):
    table = read_table(table_path)
    boot = identity.get("engine")
    require(bool(boot) and boot == last_proc and boot.get("sha256") == ENGINE_SHA and
            type(boot.get("pid")) is int and boot["pid"] > 0 and
            type(boot.get("stat_start_ticks")) is int and boot["stat_start_ticks"] > 0 and
            boot.get("exe") == str(engine.resolve()), "engine identity changed by pre-stop capture")
    env = identity.get("env") or {}
    required = {"STRATA_ROCBLAS_TUNING": str(table_path), "STRATA_ROCBLAS_VERBOSE": "1",
                "STRATA_PREFILL_ATOMICS": "not_allowed"}
    require(all(env.get(k) == v for k, v in required.items()), "missing tuning/verbose/atomics env proof")
    ident, raw = snapshot(log_path)
    require(ident == inode, "not the reserved fresh engine log")
    require([r.get("leg") for r in records] == list(leg_names), "missing or reordered legs")
    ranges = []
    last = 0
    for record in records:
        require(record.get("proc_before") == boot == record.get("proc_after"), "leg process differs from boot")
        start, end = record["log_offsets"]
        require(last <= start < end <= len(raw), "invalid or overlapping leg log offsets")
        require(raw[start-1:start] == b"\n" and raw[end-1:end] == b"\n", "incomplete leg log boundary")
        ranges.append((record["leg"], start, end))
        last = end
    return table, raw, ranges, boot


def finish(log_path, inode, captured, stop_rc, exe):
    require(stop_rc == 0, "stop did not report success")
    (buckets, n_rows, n_tuned), before, ranges, proc = captured
    ident, raw = snapshot(log_path)
    require(ident == inode and raw.startswith(before) and len(raw) > len(before) and
            before.endswith(b"\n") and raw.endswith(b"\n"), "missing fresh complete same-log shutdown suffix")
    clean = raw.replace(b"\x00", b"")
    starts = list(START.finditer(clean))
    require(clean.count(b"engine started:") == len(starts) == 1 and
            starts[0][1] == str(exe).encode(), "expected exactly one start for the configured engine")
    require(not clean[:starts[0].start()].strip(), "unexpected content before the engine start")
    pre = before.replace(b"\x00", b"")
    post = raw[len(before):].replace(b"\x00", b"")
    require(b"rocBLAS tuning summary" not in pre, "pre-stop summary makes handle lifetime ambiguous")
    expected_load = (f"prefill gemm: rocBLAS tuning enabled ({n_rows} rows, {n_tuned} with a solution, "
                     f"{ARCH}, rocBLAS {VERSION})").encode()
    loads = [l for l in pre.splitlines() if b"rocBLAS tuning enabled" in l]
    setup = [l for l in pre.splitlines() if l == PIN.encode() or b"rocBLAS tuning enabled" in l]
    require(loads and setup == [PIN.encode(), expected_load] * len(loads),
            "table load identity or per-handle pin proof missing")
    require(not any(b"rocBLAS tuning enabled" in l or PIN.encode() in l for l in post.splitlines()),
            "unexpected tuned handle setup during shutdown")
    require(not any(PICK.fullmatch(l) for l in post.splitlines()), "unexpected new tuned pick during shutdown")
    require(not any(b"pin FAILED" in l or b"pin is OFF" in l or
                    (b"rocBLAS solution" in l and b"refused" in l) for l in clean.splitlines()),
            "pin failure or rocBLAS solution refusal")
    summary_lines = [l for l in post.splitlines() if b"rocBLAS tuning summary" in l]
    summaries = [SUMMARY.fullmatch(l) for l in summary_lines]
    require(len(summaries) == len(loads) and all(summaries), "missing, malformed or ambiguous fresh shutdown summary")
    launches = sum(int(m[1]) for m in summaries)
    fallbacks = sum(int(m[2]) for m in summaries)
    require(launches > 0 and fallbacks == 0, "shutdown counters require tuned_launches>0 and fallbacks=0")
    picks = []
    all_picks = [l for l in pre.splitlines() if b"prefill gemm: rocBLAS solution " in l]
    require(all(PICK.fullmatch(l) for l in all_picks) and launches >= len(all_picks),
            "incomplete verbose picks or shutdown count below observed first picks")
    for leg, start, end in ranges:
        require(START.search(before[:start].replace(b"\x00", b"")) is not None,
                "leg evidence precedes engine start")
        pos = start
        for physical in before[start:end].splitlines(keepends=True):
            line_start = pos
            pos += len(physical)
            line = physical.replace(b"\x00", b"").rstrip(b"\r\n")
            if b"prefill gemm: rocBLAS solution " not in line:
                continue
            m = PICK.fullmatch(line)
            require(m is not None, "incomplete verbose solution record in leg")
            sid, t, n, k, ldy = map(int, m.groups())
            if (n, k, ldy) != DOWN:
                continue
            require(t > 0, "invalid actual T in down pick")
            bucket, expected = nearest(buckets, t)
            require(expected is not None and sid == expected, "down pick differs from nearest tuned table row")
            require(expected_load in before[:line_start].replace(b"\x00", b"").splitlines(),
                    "load proof does not precede down pick")
            picks.append({"leg": leg, "T": t, "bucket": bucket, "solution": sid})
    require(picks, "no exact down-shape verbose pick within a measured leg")
    return {"engine": proc, "arch": ARCH, "rocblas_version": VERSION, "atomics": "not_allowed",
            "shape_N_K_ldy": list(DOWN), "table_sha256": TABLE_SHA, "down_picks": picks,
            "shutdown_summaries": [l.decode("ascii") for l in summary_lines],
            "tuned_launches": launches, "fallbacks": fallbacks,
            "pre_stop_bytes": len(before), "log_sha256": hashlib.sha256(raw).hexdigest(),
            "scope": "at least one rocBLAS-accepted down-shape launch; not a per-call or parity claim"}
