#!/usr/bin/env python3
"""fault_maps_probe.py - catch a GPU memory-access fault in the act and name the region it hit.

Why: the fault prints only "Memory access fault ... on address 0x7f...  Reason: Page not present".
That address is a host address; the question that decides the cause is WHICH MAPPING it belongs to -
the mmap'd experts.bin file tier, the stager's anonymous ring (~162 MiB per the boot line
"STRATA_SWAPIN_DEPTH=64 ... ring 128, ~162 MiB of staging in flight per run"), the heap, or a device
arena. Nothing in the engine log answers that, so this probe samples /proc/<engine>/maps while a
window leg runs and classifies the faulting address against the SNAPSHOT TAKEN JUST BEFORE THE FAULT.

Design notes, each from a defect this harness has already hit:
  * samples are kept in memory AND flushed to disk every 5 s, because the fault can kill the engine
    within milliseconds and the post-mortem /proc read then fails;
  * the engine pid is found by cmdline match on the engine binary + --serve, never by pgrep -f with a
    pattern that also matches this script;
  * it runs the window's own runner (w_knobs.sh --only KEY) so the prereq gate and the boot-identity
    check still apply;
  * it reports "no fault" honestly: a clean boot is a data point, not a failure of the probe.

Usage: fault_maps_probe.py --window W8 --only W8-A-pp-r2 [--timeout-s 2700]
Exit: 3 = fault caught and classified, 0 = boot finished with no fault, 4 = could not observe,
      2 = usage / runner start failed.
"""
import argparse, json, os, re, signal, subprocess, sys, time

ROOT = "/mnt/srcds/Strata"
OUT = os.path.join(ROOT, "bench/ab-v0210/rpcprof/out/port-ab-20261123")
FAULT_RE = re.compile(r"Memory access fault by GPU node-(\d+).*?on address (0x[0-9a-fA-F]+)")
MAP_RE = re.compile(r"^([0-9a-f]+)-([0-9a-f]+)\s+(\S{4})\s+([0-9a-f]+)\s+(\S+)\s+(\d+)\s*(.*)$")


def say(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def find_engine_pids():
    """Engine = the strata binary under rpcw-hip/strata invoked with --serve."""
    pids = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open("/proc/%s/cmdline" % name, "rb") as fh:
                parts = fh.read().split(b"\0")
        except OSError:
            continue
        if not parts:
            continue
        exe = parts[0].decode("utf-8", "replace")
        if exe.endswith("/rpcw-hip/strata") and b"--serve" in parts:
            pids.append(int(name))
    return pids


def read_smaps_pool(pid, addr):
    """Per-VMA residency for the mapping that holds 'addr'.

    VmRSS is process-wide and cannot answer "is THIS page backed". /proc/<pid>/smaps reports Rss per
    VMA, so sampling it distinguishes the two remaining mechanisms:
      * the pool is resident (Rss ~= mapping size) and the GPU still faults -> the device mapping /
        registration is wrong (a userptr or host-register view that was never established or was
        invalidated);
      * the pool VMA has little or no Rss -> the pages the GPU was handed were never written by the
        CPU, so no host page exists to be present.
    Returns the smaps entry for the VMA containing addr, or None.
    """
    try:
        with open("/proc/%d/smaps" % pid, "r", errors="replace") as fh:
            block, current = [], None
            for line in fh:
                if "-" in line and line[0] in "0123456789abcdef" and "/" not in line.split()[0:1]:
                    head = line.split()
                    if head and "-" in head[0]:
                        if current and block:
                            lo, hi = current
                            if lo <= addr < hi:
                                return {"range": "0x%x-0x%x" % (lo, hi), "fields":
                                        {b.split(":")[0]: b.split(":", 1)[1].strip()
                                         for b in block if ":" in b}}
                        try:
                            lo, hi = (int(x, 16) for x in head[0].split("-"))
                            current, block = (lo, hi), [line]
                        except ValueError:
                            current, block = None, []
                        continue
                if current:
                    block.append(line)
            if current and block:
                lo, hi = current
                if lo <= addr < hi:
                    return {"range": "0x%x-0x%x" % (lo, hi), "fields":
                            {b.split(":")[0]: b.split(":", 1)[1].strip()
                             for b in block if ":" in b}}
    except OSError:
        return None
    return None


def read_maps(pid):
    try:
        with open("/proc/%d/maps" % pid, "r", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def read_status(pid):
    out = {}
    try:
        with open("/proc/%d/status" % pid, "r", errors="replace") as fh:
            for line in fh:
                if line.startswith(("VmRSS:", "VmSwap:", "VmHWM:")):
                    out[line.split(":")[0]] = line.split(":", 1)[1].strip()
    except OSError:
        pass
    return out


def parse_maps(blob):
    rows = []
    for line in blob.splitlines():
        m = MAP_RE.match(line)
        if not m:
            continue
        start, end, perms, off, dev, inode, path = m.groups()
        rows.append({
            "start": int(start, 16), "end": int(end, 16), "perms": perms,
            "offset": int(off, 16), "dev": dev, "inode": inode, "path": path.strip(),
        })
    return rows


def classify(rows, addr):
    for r in rows:
        if r["start"] <= addr < r["end"]:
            size = r["end"] - r["start"]
            path = r["path"] or "[anonymous]"
            if path.endswith("experts.bin") or "experts" in path:
                kind = "FILE TIER (mmap of the expert pack)"
            elif path.startswith("[") or path == "[anonymous]":
                kind = "ANONYMOUS (heap / staging ring / pool candidate)"
            elif path.startswith("/dev/"):
                kind = "DEVICE / DRIVER MAPPING"
            else:
                kind = "FILE-BACKED (not the expert pack)"
            return {
                "verdict": kind, "range": "0x%x-0x%x" % (r["start"], r["end"]),
                "size_mib": round(size / 1048576.0, 2), "perms": r["perms"],
                "file_offset": hex(r["offset"]), "path": path,
                "addr_in_region": hex(addr - r["start"]),
            }
    nearest = sorted(rows, key=lambda r: min(abs(addr - r["start"]), abs(addr - r["end"])))[:3]
    return {"verdict": "NO MAPPING CONTAINS THE ADDRESS", "nearest": [
        {"range": "0x%x-0x%x" % (r["start"], r["end"]), "path": r["path"] or "[anonymous]",
         "size_mib": round((r["end"] - r["start"]) / 1048576.0, 2)} for r in nearest]}


def anon_summary(rows):
    """Largest anonymous regions - the staging ring should show up as tens of MiB."""
    anon = [r for r in rows if not r["path"] or r["path"].startswith("[")]
    anon.sort(key=lambda r: r["end"] - r["start"], reverse=True)
    return [{"range": "0x%x-0x%x" % (r["start"], r["end"]),
             "size_mib": round((r["end"] - r["start"]) / 1048576.0, 1),
             "perms": r["perms"], "path": r["path"] or "[anonymous]"} for r in anon[:8]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", required=True)
    ap.add_argument("--only", required=True)
    ap.add_argument("--timeout-s", type=int, default=2700)
    ap.add_argument("--waive-nonengine", action="store_true",
                    help="pass through to the runner's prereq gate. Correct for THIS probe: it asks "
                         "which mapping an address belongs to, so unrelated RSS is not a confounder "
                         "(it would be for a speed leg).")
    ap.add_argument("--note", default="", help="why any waiver was made; recorded in the verdict")
    ap.add_argument("--runner-cmd", default=None,
                    help="shell command to run instead of the window runner (e.g. fault_catch.sh 6). "
                         "It must boot the engine itself; --only still names the key whose log and "
                         "pid are watched.")
    a = ap.parse_args()

    key = a.only
    engine_log = os.path.join(OUT, "logs", key + ".engine.log")
    runner_log = os.path.join(ROOT, "bench/fault-va/out/logs", key + "-probe-runner.log")
    maps_dir = os.path.join(ROOT, "bench/fault-va/out/maps", key)
    os.makedirs(maps_dir, exist_ok=True)
    verdict_path = os.path.join(maps_dir, "verdict.json")

    start_off = os.path.getsize(engine_log) if os.path.exists(engine_log) else 0
    say("engine log %s (starting at byte %d)" % (engine_log, start_off))

    if a.runner_cmd:
        import shlex
        cmd = shlex.split(a.runner_cmd)
    else:
        cmd = [os.path.join(ROOT, "bench/fault-va/w_knobs.sh"), a.window, "--only", key]
        if a.waive_nonengine:
            cmd.append("--waive-nonengine")
    runner = subprocess.Popen(
        cmd, cwd=ROOT, stdout=open(runner_log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    say("runner started (pid %d), log %s" % (runner.pid, runner_log))

    deadline = time.time() + a.timeout_s
    pid = None
    history = []           # (ts, maps_blob, status)
    last_flush = 0.0
    fault = None
    try:
        while time.time() < deadline:
            if pid is None:
                pids = find_engine_pids()
                if pids:
                    pid = pids[-1]
                    say("engine pid %d" % pid)
            if pid is not None:
                blob = read_maps(pid)
                if blob:
                    history.append((time.time(), blob, read_status(pid)))
                    if len(history) > 400:
                        history = history[-400:]
                    if time.time() - last_flush > 5:
                        with open(os.path.join(maps_dir, "last.maps"), "w") as fh:
                            fh.write(blob)
                        last_flush = time.time()
            # fault hunt, scoped to bytes this run produced
            if os.path.exists(engine_log):
                with open(engine_log, "rb") as fh:
                    fh.seek(start_off)
                    tail = fh.read().replace(b"\0", b"").decode("utf-8", "replace")
                m = FAULT_RE.search(tail)
                if m:
                    fault = (int(m.group(1)), int(m.group(2), 16))
                    if pid is not None:
                        post = read_maps(pid)   # may be gone: that is why history exists
                        if post:
                            history.append((time.time(), post, read_status(pid)))
                    break
            if runner.poll() is not None:
                say("runner exited %s before any fault" % runner.returncode)
                break
            time.sleep(0.5)
    finally:
        if runner.poll() is None:
            say("probe stopping; leaving the runner to finish its own boot/stop sequence")
            try:
                os.killpg(os.getpgid(runner.pid), signal.SIGTERM)
            except OSError:
                pass

    verdict = {"key": key, "window": a.window, "samples": len(history), "fault": None,
               "waived_nonengine": bool(a.waive_nonengine), "note": a.note}
    if fault:
        node, addr = fault
        say("FAULT caught: GPU node %d, address 0x%x" % (node, addr))
        rows = parse_maps(history[-1][1]) if history else []
        verdict["fault"] = {"gpu_node": node, "address": hex(addr), "samples_before": len(history),
                            "status_at_sample": history[-1][2] if history else None,
                            "classification": classify(rows, addr) if rows else "no map snapshot",
                            "largest_anonymous": anon_summary(rows) if rows else [],
                            "smaps_vma": read_smaps_pool(pid, addr) if pid else None}
    else:
        say("no fault observed in this boot (that is itself a data point)")
    with open(verdict_path, "w") as fh:
        json.dump(verdict, fh, indent=2)
    say("verdict written to %s" % verdict_path)
    print(json.dumps(verdict.get("fault") or {"fault": None}, indent=2)[:3000])
    return 3 if fault else 0


if __name__ == "__main__":
    sys.exit(main())
