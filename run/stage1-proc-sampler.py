#!/usr/bin/env python3
"""stage1-proc-sampler.py - 1 Hz read-only /proc+sysfs sampler for one engine generation.

Adapted, per the stage-1 MEASURE brief, from two patterns that already live on disk (no new
logic beyond composing them):
  * the fields: ab9_driver.py:MemSampler (VmRSS/VmHWM via /proc/<pid>/status, MemAvailable and
    swap via /proc/meminfo, per-card vram_used via sysfs mem_info_vram_used) - AGENTS.md
    memory rule: "every leg tracks memory";
  * the arm/stop interface: sep_clk_sampler.py (--interval, --out JSONL append, --stop-file
    checked every loop, SIGTERM/SIGINT safe) armed the way diag_boot.sh:112-116 does.

Read-only by construction: opens /proc/<pid>/status, /proc/meminfo, /proc/loadavg and two
sysfs vram files for READING only; writes only --out; no ioctl, no GPU query, no process
touch (the pids come from the pair-supervisor state file the caller passes, re-read each
loop, so a generation change is recorded, not crashed on).
One line per sample:
  {"t":unix_s,"gen":N,"server":{"pid","rss_mib","hwm_mib","swap_mib","state"},"helper":{...},
   "mem":{"avail_mib","swap_used_mib","dirty_mib"},"load1":x.x,
   "vram_used_mib":{"card2":..,"card3":..}}
"""
import argparse
import json
import pathlib
import signal
import sys
import time

VRAM = {"card2": "/sys/bus/pci/devices/0000:04:00.0/mem_info_vram_used",
        "card3": "/sys/bus/pci/devices/0000:09:00.0/mem_info_vram_used"}


def read_file(path):
    try:
        return pathlib.Path(path).read_text()
    except OSError:
        return ""


def proc_mib(pid, key):
    for line in read_file(f"/proc/{pid}/status").splitlines():
        if line.startswith(key + ":"):
            return round(int(line.split()[1]) / 1024, 1)
    return None


def proc_state(pid):
    for line in read_file(f"/proc/{pid}/status").splitlines():
        if line.startswith("State:"):
            return line.split()[1]
    return None


def meminfo_kib():
    out = {}
    for line in read_file("/proc/meminfo").splitlines():
        k, _, v = line.partition(":")
        out[k] = int(v.split()[0])
    return out


def sample(gen, engine, server, helper):
    mi = meminfo_kib()
    row = {"t": round(time.time(), 2), "gen": gen}
    for name, pid in (("engine", engine), ("server", server), ("helper", helper)):
        if not pid:
            continue
        row[name] = {"pid": pid, "rss_mib": proc_mib(pid, "VmRSS"),
                     "hwm_mib": proc_mib(pid, "VmHWM"), "swap_mib": proc_mib(pid, "VmSwap"),
                     "state": proc_state(pid)}
    row["mem"] = {"avail_mib": round(mi.get("MemAvailable", 0) / 1024, 1),
                  "swap_used_mib": round((mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) / 1024, 1),
                  "dirty_mib": round(mi.get("Dirty", 0) / 1024, 1)}
    la = read_file("/proc/loadavg").split()
    row["load1"] = float(la[0]) if la else None
    row["vram_used_mib"] = {c: (int(v) >> 20) if (v := read_file(p).strip()) else None
                            for c, p in VRAM.items()}
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-file", required=True,
                    help="pair-supervisor JSON (server_pid/helper_pid/generation), re-read each loop")
    ap.add_argument("--out", required=True, help="JSONL file, one sample per line (append)")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--stop-file", help="stop when this path exists (checked every loop)")
    ap.add_argument("--max-seconds", type=float, default=0, help="0 = run until stopped")
    a = ap.parse_args()
    stop = {"want": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(want=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(want=True))
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n = 0
    with open(out, "a") as f:
        while not stop["want"]:
            st = {}
            try:
                st = json.loads(read_file(a.state_file))
            except (json.JSONDecodeError, ValueError):
                pass  # state file mid-rewrite: sample with what we have; gen=None
            row = sample(st.get("generation"), st.get("engine_pid"), st.get("server_pid"), st.get("helper_pid"))
            f.write(json.dumps(row) + "\n")
            f.flush()
            n += 1
            if a.max_seconds and time.time() - t0 > a.max_seconds:
                break
            if a.stop_file and pathlib.Path(a.stop_file).exists():
                break
            time.sleep(a.interval)
    print(json.dumps({"samples": n, "out": str(out), "note": "read-only /proc+sysfs, no process touch"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
