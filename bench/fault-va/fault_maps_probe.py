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

The --only key is a BOOT KEY, and boot keys belong to measurement windows. This probe therefore
computes the scheduled-key set itself from the same source of truth fault_catch.sh uses (the
contract's WINDOWS and each window's legs.schedule through pc.boot_key) and refuses a scheduled key
by default - the 2026-11-26 16:11 live-tree boot was driven through this probe's independent --only.
--allow-window-key mirrors the runner's flag and is passed through to an explicit --runner-cmd.

Usage: fault_maps_probe.py --window W8 --only W8-A-pp-r2 [--timeout-s 2700] [--allow-window-key]
Exit: 3 = fault caught and classified, 0 = boot finished with no fault, 4 = could not observe,
      2 = usage / runner start failed / window-key guard refused.
"""
import argparse, json, os, re, signal, subprocess, sys, time

ROOT = "/mnt/srcds/Strata"
CONTRACT_DIR = os.path.join(ROOT, "bench/ab-v0210/rpcprof")
# The SHAPE half of fault_catch.sh's window_key_guard, copied verbatim from window_key_role there.
# Only names the contract has not declared yet need it; the scheduled set itself is never derived
# from this pattern - it comes from the contract and the schedule (see window_key_role below), which
# is the same source fault_catch.sh reads, so the two cannot drift.
WINDOW_SHAPE_RE = re.compile(r"^W\d+[a-z]?-[AB]-[A-Za-z0-9]+-r\d+$")
OUT = os.path.join(ROOT, "bench/ab-v0210/rpcprof/out/port-ab-20261123")
FAULT_RE = re.compile(r"Memory access fault by GPU node-(\d+).*?on address (0x[0-9a-fA-F]+)")
MAP_RE = re.compile(r"^([0-9a-f]+)-([0-9a-f]+)\s+(\S{4})\s+([0-9a-f]+)\s+(\S+)\s+(\d+)\s*(.*)$")


def say(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def window_key_role(key):
    """(role, window) for 'key' - the SAME derivation fault_catch.sh's window_key_role makes.

    role is pilot/warmup/claim for a boot the contract's schedule declares (pc.boot_key over
    legs.schedule for every window in port_ab_contract.WINDOWS), 'shape' for a window-shaped name
    no declared schedule holds, 'none' for anything else and 'error' when the contract cannot be
    read. Imported, not parsed: a window called W10, a new boot group or a new rep in the schedule
    is covered without touching this probe. Fails closed, like the runner.
    """
    if CONTRACT_DIR not in sys.path:
        sys.path.insert(0, CONTRACT_DIR)
    try:
        import port_ab_contract as C
        import port_ab_legs as L
        import port_ab_configs as pc
        for window in C.WINDOWS:
            for row in L.schedule(window):
                if pc.boot_key(window, row["arm"], row["rep"], row["boot"]) == key:
                    role = "pilot" if row.get("pilot") else "warmup" if row.get("warmup") else "claim"
                    return role, window
    except Exception:
        return "error", None
    if WINDOW_SHAPE_RE.match(key):
        return "shape", None
    return "none", None


def window_key_guard(key, allow_window_key, runner_cmd):
    """Refuse a measurement window's boot key before anything is started. True = refused.

    A diagnostic must not write over a measurement window's records, evidence, boot record or run
    state, and an absent artefact is not permission to create one. --allow-window-key is the one
    deliberate override, mirroring fault_catch.sh. With --runner-cmd the probe cannot assume the
    command enforces the guard, so it refuses here itself rather than trusting it to.
    """
    if allow_window_key:
        return False
    role, declared = window_key_role(key)
    if role in ("pilot", "warmup", "claim"):
        say("REFUSED: %s is measurement window %s's %s boot." % (key, declared, role))
        say("  A diagnostic must not write over a measurement window's records, evidence, boot")
        say("  record or run state, and an absent artefact is not permission to create one.")
        say("  A diagnostic needs its own key (e.g. DIAG-A-pp-r0); pass --allow-window-key to")
        say("  drive this window boot deliberately.")
        if runner_cmd:
            say("  Refused at the probe, before anything started: with --runner-cmd the probe")
            say("  cannot assume the command enforces the window-key guard, so it does not hand")
            say("  it a scheduled key by default.")
        return True
    if role == "shape":
        say("REFUSED: %s is shaped like a window boot key but is in no declared window's" % key)
        say("  schedule. A diagnostic needs its own key; if this is a new window, declare it in")
        say("  port_ab_contract.WINDOWS first, or pass --allow-window-key deliberately.")
        return True
    if role == "error":
        say("REFUSED: cannot read the window contract/schedule, so cannot prove %s is not a" % key)
        say("  measurement window key. Pass --allow-window-key to run it anyway.")
        return True
    return False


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
    ap.add_argument("--allow-window-key", action="store_true",
                    help="permit a key that is a scheduled boot of a declared measurement window "
                         "(or looks like one). For such a key the probe also passes the flag to an "
                         "explicit --runner-cmd so both layers agree. Refused by default: a "
                         "diagnostic needs its own key.")
    ap.add_argument("--runner-cmd", default=None,
                    help="shell command to run instead of the window runner (e.g. fault_catch.sh 6). "
                         "It must boot the engine itself; --only still names the key whose log and "
                         "pid are watched.")
    a = ap.parse_args()

    key = a.only
    # Refuse before any directory, log-size read or runner start: a scheduled key is a measurement
    # window's boot, and this probe's --only is independent of the runner's positionals.
    if window_key_guard(key, a.allow_window_key, a.runner_cmd):
        return 2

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
        # Mirror, do not re-implement: the runner that has this flag (fault_catch.sh) sees it too,
        # but only where the two layers must agree - a key the guard would otherwise have refused.
        # A non-window key is forwarded exactly as before, so an arbitrary runner command that
        # does not know the flag is never handed one. If the runner still refuses, the probe does
        # not retry or fall back: it watches the runner exit and takes its return code.
        if (a.allow_window_key and window_key_role(key)[0] != "none"
                and "--allow-window-key" not in cmd):
            cmd.append("--allow-window-key")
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
