#!/usr/bin/env python3
# The apply-window battery memory sampler (2026-12-09): every 5 s sample
# MemAvailable, SwapUsed, the engine's VmRSS/VmHWM, the gfx906 cards' VRAM
# (rocm-smi) and the helper's VRAM (nvidia-smi) into memory.csv. Stops when
# memory-sampler.stop appears or after 2 h.
import os, subprocess, time

OUT = "/mnt/srcds/Strata/bench/fault-va/out/apply-window-20261209-battery"
STOP = OUT + "/memory-sampler.stop"
CSV = OUT + "/memory.csv"

def engine_pid():
    try:
        out = subprocess.run(["pgrep", "-x", "strata"], capture_output=True, text=True, timeout=5).stdout.split()
        return out[0] if out else ""
    except Exception:
        return ""

def engine_mem(pid):
    rss = hwm = ""
    try:
        for line in open("/proc/%s/status" % pid):
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) // 1024
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1]) // 1024
    except Exception:
        pass
    return rss, hwm

def rocm_vram():
    try:
        out = subprocess.run(["/opt/rocm/bin/rocm-smi", "--showmeminfo", "vram", "--csv"],
                             capture_output=True, text=True, timeout=10).stdout
        vals = [l.split(",")[-1].strip() for l in out.splitlines()
                if "vram" in l.lower() and "," in l]
        return "|".join(vals[:4])
    except Exception:
        return ""

def nv_vram():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip().replace("\n", "|")
    except Exception:
        return ""

with open(CSV, "w") as f:
    f.write("ts,mem_avail_mib,swap_used_mib,engine_rss_mib,engine_hwm_mib,gfx_vram_mib,nv_vram_mib\n")
    t0 = time.time()
    while time.time() - t0 < 7200 and not os.path.exists(STOP):
        try:
            mi = {}
            for line in open("/proc/meminfo"):
                k, v = line.split(":", 1)
                mi[k] = v.strip().split()[0]
            swap = (int(mi.get("SwapTotal", 0)) - int(mi.get("SwapFree", 0))) // 1024
            pid = engine_pid()
            rss, hwm = engine_mem(pid)
            f.write("%d,%d,%d,%s,%s,%s,%s\n" % (
                time.time(), int(mi.get("MemAvailable", 0)) // 1024, swap,
                rss, hwm, rocm_vram(), nv_vram()))
            f.flush()
        except Exception as e:
            f.write("# sample error: %s\n" % e)
            f.flush()
        time.sleep(5)
