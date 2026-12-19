#!/usr/bin/env python3
"""fault_maps_probe_passive.py - observe the LIVE prod engine and name the region a GPU fault hit.

Passive sibling of fault_maps_probe.py. That probe BOOTS a window leg and drives it; this one
attaches to the engine that is already serving and never starts, stops or restarts anything.

Why: the fault prints only "Memory access fault by GPU node-N ... on address 0x7f...
Reason: Page not present". That is a HOST address, and the question that decides the cause is
WHICH MAPPING it belongs to: the mmap'd pool / file tier, the stager's anonymous ring, the heap, a
device arena, or no mapping at all (an overrun). Nothing in the engine log answers that, so this
probe samples /proc/<engine>/maps continuously and classifies the faulting address against the last
sample taken BEFORE the fault.

Design notes carried over from the window probe, each from a defect already hit there:
  * samples live in memory AND are flushed every 5 s, because the fault kills the engine in
    milliseconds and a post-mortem /proc read of a dead pid simply fails;
  * the engine pid is found by a cmdline match on the engine BINARY plus --serve, never by
    pgrep -f with a pattern that also matches this script (a pattern in the command's own cmdline
    kills itself - four such incidents on this box);
  * a clean observation is a data point, not a failure of the probe.

What is new here, and why:
  * it attaches to the already-running engine: the supervisor state file names engine_pid, and that
    is adopted when its cmdline validates; a cmdline scan is the fallback. Neither ever matches
    this script.
  * it runs until stopped (pidfile + kill), not for one window.
  * a fault is detected from the engine's stderr elog (null bytes stripped) and, secondarily, from a
    jump in the supervisor's generation counter. The kernel journal is NOT readable without root,
    so it is not consulted. The supervisor respawns the engine, so after a capture the probe
    re-attaches to the new pid by itself; one run may catch faults across several generations.
  * the on-disk footprint is capped (rotated sample logs, one gzipped snapshot, a capped ring
    dump), so a multi-day run cannot fill /mnt (98 percent full at the time of writing).

Three classification outcomes:
  inside a STABLE VMA          the mapping is in every ring snapshot -> the pool / file tier / arena
                               case: the page exists the whole time and the GPU still faulted, so
                               the device view or the registration is wrong.
  inside an APPEARING VMA      the mapping is in some snapshots but not the pre-fault one (or its
                               range/backing changed) -> a buffer freed or remapped under a queued
                               copy: the read-after-unmap class.
  inside NO SAMPLED VMA        no snapshot holds the address -> an overrun past the end of a buffer,
                               or a range this process never mapped.

Usage:
  bench/fault-va/fault_maps_probe_passive.py --start
      arm it in the background; writes <out>/sampler.pid and <out>/sampler.out
  kill $(cat bench/fault-va/out/fault-maps-passive-20261130/sampler.pid)
      clean stop (SIGTERM: flush, drop the pidfile, exit 0)
  bench/fault-va/fault_maps_probe_passive.py --discover-only
      print the pid it would attach to, then exit
  bench/fault-va/fault_maps_probe_passive.py --duration-s 150
      bounded observation in the foreground (used for the live test)

Exit: 0 clean stop or bounded run finished, 1 could not observe, 2 usage.
"""
import argparse
import gzip
import json
import os
import re
import signal
import sys
import time

ROOT = "/mnt/srcds/Strata"
DEFAULT_OUT = os.path.join(ROOT, "bench/fault-va/out/fault-maps-passive-20261130")
SUPERVISOR = os.path.join(ROOT, "run/prod-swift15-f16kv-mixed-supervisor.json")
FAULT_RE = re.compile(r"Memory access fault by GPU node-(\d+).*?on address (0x[0-9a-fA-F]+)")
MAP_RE = re.compile(r"^([0-9a-f]+)-([0-9a-f]+)\s+(\S{4})\s+([0-9a-f]+)\s+(\S+)\s+(\d+)\s*(.*)$")
FENCE = "~" * 3


def say(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)


# ---------------------------------------------------------------- discovery

def _cmdline(pid):
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as fh:
            return fh.read().split(b"\0")
    except OSError:
        return None


def _is_engine(parts):
    """Engine = the rpcw-hip strata binary invoked with --serve.

    Matches the BINARY PATH and the flag, not a free-text pattern, so this script can never
    match itself no matter what arguments it was given.
    """
    if not parts:
        return False
    exe = parts[0].decode("utf-8", "replace")
    if not exe.endswith("/rpcw-hip/strata"):
        return False
    if b"--serve" not in parts:
        return False
    return True


def find_engine_pids():
    pids = []
    me = os.getpid()
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == me:
            continue
        parts = _cmdline(pid)
        if parts and _is_engine(parts):
            pids.append(pid)
    return sorted(pids)


def read_supervisor():
    """The supervisor's own record: engine_pid, generation, and where the stderr elog lives."""
    try:
        with open(SUPERVISOR, "r") as fh:
            d = json.load(fh)
    except (OSError, ValueError):
        return None
    return {
        "generation": d.get("generation"),
        "engine_pid": d.get("engine_pid"),
        "engine_stderr_log": d.get("engine_stderr_log"),
        "engine_log": d.get("engine_log"),
        "state": d.get("state"),
    }


def discover(sup):
    """Adopt the supervisor's engine_pid when its cmdline validates, else scan.

    The supervisor is preferred because it names THIS generation's engine: after a respawn the
    scan can briefly see the old pid too.
    """
    if sup and sup.get("engine_pid"):
        pid = int(sup["engine_pid"])
        parts = _cmdline(pid)
        if parts and _is_engine(parts):
            return pid, "supervisor engine_pid"
    pids = find_engine_pids()
    if pids:
        return pids[-1], "cmdline scan"
    return None, "no engine found"


# ---------------------------------------------------------------- /proc sampling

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


def vma_of(rows, addr):
    for r in rows:
        if r["start"] <= addr < r["end"]:
            return r
    return None


def vma_label(r):
    """A human name for the region, for the capture doc."""
    size_mib = (r["end"] - r["start"]) / 1048576.0
    path = r["path"] or "[anonymous]"
    if "experts.bin" in path or "/ai/" in path:
        kind = "FILE TIER (mmap of the model or expert pack)"
    elif path.startswith("/dev/"):
        kind = "DEVICE or DRIVER MAPPING"
    elif path.startswith("[") or path == "[anonymous]":
        kind = "ANONYMOUS (heap / staging ring / pool candidate)"
    else:
        kind = "FILE-BACKED (not the expert pack)"
    if size_mib >= 4096.0:
        kind += " - LARGE (>= 4 GiB): the managed pool lives here"
    return kind, size_mib, path


def classify_stability(ring, addr):
    """The three outcomes. Ring is a frozen list of (ts, pid, rows) from BEFORE the fault.

    stable   - the address is inside a VMA in EVERY snapshot, with the same range and path
    appears  - inside a VMA in some snapshots only, or the containing VMA's range/path changed
    none     - no snapshot contains it
    """
    hits, seen_ranges, first_ts, last_ts = 0, set(), None, None
    for ts, _pid, rows in ring:
        r = vma_of(rows, addr)
        if r is None:
            continue
        hits += 1
        seen_ranges.add((r["start"], r["end"], r["path"]))
        if first_ts is None:
            first_ts = ts
        last_ts = ts
    if hits == 0:
        return {"outcome": "NONE", "hits": 0, "snapshots": len(ring)}
    if hits == len(ring) and len(seen_ranges) == 1:
        return {"outcome": "STABLE", "hits": hits, "snapshots": len(ring)}
    return {"outcome": "APPEARS", "hits": hits, "snapshots": len(ring),
            "distinct_ranges": len(seen_ranges), "first_seen": first_ts, "last_seen": last_ts}


def anon_summary(rows, n=8):
    anon = [r for r in rows if not r["path"] or r["path"].startswith("[")]
    anon.sort(key=lambda r: r["end"] - r["start"], reverse=True)
    return [{"range": "0x%x-0x%x" % (r["start"], r["end"]),
             "size_mib": round((r["end"] - r["start"]) / 1048576.0, 1),
             "perms": r["perms"], "path": r["path"] or "[anonymous]"} for r in anon[:n]]


def read_smaps_vma(pid, addr):
    """Rss of the VMA holding addr, when the engine is still alive."""
    if pid is None:
        return None
    try:
        with open("/proc/%d/smaps" % pid, "r", errors="replace") as fh:
            current, block = None, []
            for line in fh:
                head = line.split()
                if head and "-" in head[0] and head[0][0] in "0123456789abcdef":
                    if current is not None:
                        lo, hi = current
                        if lo <= addr < hi:
                            return {"range": "0x%x-0x%x" % (lo, hi),
                                    "fields": {b.split(":")[0]: b.split(":", 1)[1].strip()
                                               for b in block if ":" in b}}
                    try:
                        lo, hi = (int(x, 16) for x in head[0].split("-"))
                        current, block = (lo, hi), [line]
                    except ValueError:
                        current, block = None, []
                    continue
                if current is not None:
                    block.append(line)
            if current is not None:
                lo, hi = current
                if lo <= addr < hi:
                    return {"range": "0x%x-0x%x" % (lo, hi),
                            "fields": {b.split(":")[0]: b.split(":", 1)[1].strip()
                                       for b in block if ":" in b}}
    except OSError:
        return None
    return None


# ---------------------------------------------------------------- bounded on-disk footprint

def disk_guard(out_dir, min_free_mb):
    try:
        st = os.statvfs(out_dir)
    except OSError:
        return True
    free_mb = st.f_bavail * st.f_frsize / 1048576.0
    if free_mb < min_free_mb:
        say("WARNING: %.0f MiB free under %s (floor %d MiB); disk writes are capped" %
            (free_mb, out_dir, min_free_mb))
        return False
    return True


class RotatingLog(object):
    """A size-capped append log: one live file plus one previous, so the footprint is bounded."""

    def __init__(self, path, cap_bytes):
        self.path = path
        self.cap = int(cap_bytes)
        self.fh = None
        self._open()

    def _open(self):
        self.fh = open(self.path, "a", buffering=1)

    def write(self, text):
        try:
            self.fh.write(text)
            if self.fh.tell() > self.cap:
                self.fh.close()
                try:
                    os.replace(self.path, self.path + ".1")
                except OSError:
                    pass
                self._open()
        except OSError as e:
            say("log write failed: %s" % e)

    def close(self):
        try:
            if self.fh:
                self.fh.close()
                self.fh = None
        except OSError:
            pass


# ---------------------------------------------------------------- the sampler

class Sampler(object):
    def __init__(self, a):
        self.a = a
        self.out = a.out_dir
        self.stop = False
        self.ring = []                 # [(ts, pid, rows)]
        self.pid = None
        self.how = None
        self.sup = None
        self.gen = None
        self.samples = 0
        self.flushes = 0
        self.log_path = None
        self.log_off = 0
        self.log_carry = ""
        self.reattaches = 0
        self.captures = 0
        self.last_attach_t0 = time.time()
        self.forced_reattach_done = False

    # ---- setup

    def prepare(self):
        os.makedirs(self.out, exist_ok=True)
        disk_guard(self.out, self.a.min_free_mb)
        self.samples_log = RotatingLog(os.path.join(self.out, "samples.log"),
                                       self.a.samples_log_mb * 1048576)
        self.index_log = RotatingLog(os.path.join(self.out, "sampler.log"),
                                     self.a.sampler_log_mb * 1048576)
        self.pidfile = os.path.join(self.out, "sampler.pid")

    def attach(self):
        """Adopt an engine pid. Keeps the elog byte offset across re-attaches to the same file, so
        a respawn does not replay faults this run already captured."""
        self.sup = read_supervisor() or self.sup
        pid, how = discover(self.sup)
        if pid is None:
            return False
        if pid != self.pid:
            self.pid = pid
            self.how = how
            self.reattaches += 1
            elog = (self.sup or {}).get("engine_stderr_log")
            if elog and elog != self.log_path:
                # new (or first) stderr log: start reading at its end, so old faults are skipped
                self.log_path = elog
                self.log_off = os.path.getsize(elog) if os.path.exists(elog) else 0
                self.log_carry = ""
            elif self.log_path is None and elog:
                self.log_path = elog
                self.log_off = os.path.getsize(elog) if os.path.exists(elog) else 0
            self.index_log.write("ATTACH pid=%d via=%s gen=%s elog=%s off=%d\n" %
                                 (pid, how, self.gen, self.log_path, self.log_off))
            say("attached: engine pid %d (%s), generation %s, elog %s at byte %d" %
                (pid, how, self.gen, self.log_path, self.log_off))
        return True

    # ---- sampling

    def sample_once(self):
        blob = read_maps(self.pid)
        if not blob:
            return False
        rows = parse_maps(blob)
        ts = time.time()
        self.ring.append((ts, self.pid, rows))
        if len(self.ring) > self.a.ring:
            self.ring = self.ring[-self.a.ring:]
        self.samples += 1
        return True

    def flush(self):
        if not self.ring:
            return
        ts, pid, rows = self.ring[-1]
        status = read_status(pid)
        anon = anon_summary(rows, 3)
        self.samples_log.write(
            "%s pid=%d gen=%s vmas=%d %s largest_anon=%s\n" %
            (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)), pid, self.gen, len(rows),
             " ".join("%s=%s" % (k, v) for k, v in sorted(status.items())),
             " | ".join("%s %.1fMiB" % (x["range"], x["size_mib"]) for x in anon)))
        blob = read_maps(pid)
        if blob:
            tmp = os.path.join(self.out, ".last.maps.gz.tmp")
            try:
                with gzip.open(tmp, "wt", compresslevel=6) as fh:
                    fh.write("# pid=%d gen=%s ts=%s samples=%d\n" %
                             (pid, self.gen,
                              time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)),
                              self.samples))
                    fh.write(blob)
                os.replace(tmp, os.path.join(self.out, "last.maps.gz"))
            except OSError as e:
                say("snapshot write failed: %s" % e)
        self.flushes += 1
        self.index_log.write("FLUSH n=%d samples=%d ring=%d vmas=%d\n" %
                             (self.flushes, self.samples, len(self.ring), len(rows)))

    # ---- fault watching

    def _read_new_faults(self):
        """The engine's stderr elog, null bytes stripped. Returns [(node, addr, line)]."""
        out = []
        if not self.log_path or not os.path.exists(self.log_path):
            return out
        try:
            size = os.path.getsize(self.log_path)
            if size < self.log_off:          # truncated or rotated: restart from the top
                self.log_off = 0
                self.log_carry = ""
            if size == self.log_off:
                return out
            with open(self.log_path, "rb") as fh:
                fh.seek(self.log_off)
                chunk = fh.read(min(size - self.log_off, 4 << 20))
            self.log_off += len(chunk)
            text = chunk.replace(b"\0", b"").decode("utf-8", "replace")
            text = self.log_carry + text
            lines = text.splitlines(True)
            if lines and not lines[-1].endswith(("\n", "\r")):
                self.log_carry = lines.pop()   # keep the partial line for the next read
            else:
                self.log_carry = ""
            for line in lines:
                m = FAULT_RE.search(line)
                if m:
                    out.append((int(m.group(1)), int(m.group(2), 16), line.strip()))
        except OSError:
            pass
        return out

    def watch(self):
        """One pass of the fault watcher: the elog signature first, then the generation counter."""
        faults = self._read_new_faults()
        if faults:
            for node, addr, line in faults:
                self.capture(node, addr, line)
            return
        sup = read_supervisor()
        if sup is None:
            return
        if self.sup is None:
            self.sup = sup
            self.gen = sup.get("generation")
            return
        new_gen = sup.get("generation")
        if self.gen is not None and new_gen is not None and new_gen != self.gen:
            say("generation jumped %s -> %s with no fault line seen; re-attaching" %
                (self.gen, new_gen))
            self.index_log.write("GENJUMP %s -> %s\n" % (self.gen, new_gen))
            self.capture(None, None,
                         "supervisor generation jump %s -> %s, no fault line in this watcher's "
                         "read window" % (self.gen, new_gen))
        self.sup = sup
        if new_gen is not None:
            self.gen = new_gen

    def capture(self, node, addr, line):
        """Freeze the ring, classify the address against it, write the capture doc.

        addr is None when the trigger was a generation jump with no usable address.
        """
        frozen = list(self.ring)
        self.captures += 1
        stamp = time.strftime("%Y%m%d-%H%M%S")
        # a second fault in the same second must not overwrite the first capture
        path = os.path.join(self.out, "capture-%s.md" % stamp)
        dup = 1
        while os.path.exists(path):
            path = os.path.join(self.out, "capture-%s-%d.md" % (stamp, dup))
            dup += 1
        ring_path = os.path.join(self.out, "ring-%s.json.gz" % os.path.basename(path)[8:-3])
        ts_of = lambda t: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))
        L = []
        L.append("# fault capture %s (passive sampler)\n" % stamp)
        L.append("Taken by bench/fault-va/fault_maps_probe_passive.py on the live prod engine. "
                 "Observation only: this program starts and stops nothing.\n")
        L.append("| field | value |")
        L.append("|---|---|")
        L.append("| engine pid | %s |" % self.pid)
        L.append("| attached via | %s |" % self.how)
        L.append("| supervisor generation | %s |" % self.gen)
        L.append("| snapshots in the frozen ring | %d |" % len(frozen))
        L.append("| flushes before capture | %d |" % self.flushes)
        if node is not None:
            L.append("| GPU node | %d |" % node)
        if addr is not None:
            L.append("| faulting address | 0x%x |" % addr)
        L.append("")
        if line:
            L.append("Fault line as read from the engine elog (null bytes stripped):\n")
            L.append(FENCE)
            L.append(line)
            L.append(FENCE)
            L.append("")
        if addr is None:
            L.append("## no address to classify\n")
            L.append("The supervisor's generation changed without a fault line in this watcher's "
                     "read window. Either the fault was written before this run attached, or the "
                     "engine died for another reason. The frozen ring is kept in "
                     "ring-<stamp>.json.gz.\n")
        else:
            stab = classify_stability(frozen, addr)
            pre = frozen[-1] if frozen else None
            r = vma_of(pre[2], addr) if pre else None
            L.append("## classification\n")
            if stab["outcome"] == "STABLE":
                L.append("**Outcome 1 - inside a STABLE VMA.** The address sits in one VMA in all "
                         "%d ring snapshots, with the same range and backing. The page exists the "
                         "whole time, so the device view or the registration is wrong (a userptr "
                         "or host-register mapping that was never established, or was "
                         "invalidated).\n" % stab["snapshots"])
            elif stab["outcome"] == "APPEARS":
                L.append("**Outcome 2 - inside an APPEARING or DISAPPEARING VMA.** The address "
                         "is in %d of %d ring snapshots (%d distinct range/backing set(s)). A "
                         "buffer was freed or remapped under a queued copy: the read-after-unmap "
                         "class.\n" % (stab["hits"], stab["snapshots"],
                                       stab.get("distinct_ranges", 0)))
            else:
                L.append("**Outcome 3 - inside NO SAMPLED VMA.** None of the %d ring snapshots "
                         "contains the address: an overrun past the end of a buffer, or a range "
                         "this process never mapped.\n" % stab["snapshots"])
            L.append("| field | value |")
            L.append("|---|---|")
            L.append("| outcome | %s |" % stab["outcome"])
            L.append("| snapshots containing the address | %d of %d |" %
                     (stab["hits"], stab["snapshots"]))
            if r is not None:
                kind, size_mib, p = vma_label(r)
                L.append("| VMA range | 0x%x-0x%x |" % (r["start"], r["end"]))
                L.append("| VMA size | %.2f MiB |" % size_mib)
                L.append("| VMA perms | %s |" % r["perms"])
                L.append("| VMA path | %s |" % (p or "[anonymous]"))
                L.append("| VMA file offset | %s |" % hex(r["offset"]))
                L.append("| kind | %s |" % kind)
                L.append("| address offset inside the VMA | 0x%x |" % (addr - r["start"]))
            L.append("")
            if pre is not None:
                L.append("### last pre-fault snapshot\n")
                st = read_status(pre[1])
                L.append("taken %s, pid %d, %d VMAs, %s\n" %
                         (ts_of(pre[0]), pre[1], len(pre[2]),
                          " ".join("%s=%s" % (k, v) for k, v in sorted(st.items()))
                          or "no status"))
                L.append("largest anonymous VMAs (the staging ring should appear here):\n")
                L.append("| range | size MiB | perms | path |")
                L.append("|---|---|---|---|")
                for x in anon_summary(pre[2]):
                    L.append("| %s | %.1f | %s | %s |" %
                             (x["range"], x["size_mib"], x["perms"], x["path"]))
                L.append("")
                smaps = read_smaps_vma(self.pid, addr)
                if smaps:
                    L.append("### smaps of the containing VMA (engine still alive)\n")
                    L.append("range %s\n" % smaps["range"])
                    L.append(FENCE)
                    for k, v in smaps["fields"].items():
                        L.append("%s: %s" % (k, v))
                    L.append(FENCE)
                    L.append("")
                else:
                    L.append("smaps unavailable: the engine pid is gone (expected after a fault)\n")
        text = "\n".join(L) + "\n"
        try:
            with open(path, "w") as fh:
                fh.write(text)
        except OSError as e:
            say("capture write failed: %s" % e)
        # the frozen ring, capped, so a later reader can re-classify a different address
        dump = frozen[-self.a.ring_dump:]
        try:
            with gzip.open(ring_path, "wt", compresslevel=6) as fh:
                json.dump({"captures": [
                    {"ts": t, "pid": p,
                     "vmas": [{"start": x["start"], "end": x["end"], "perms": x["perms"],
                               "path": x["path"]} for x in rows]} for t, p, rows in dump]}, fh)
        except (OSError, ValueError) as e:
            say("ring dump failed: %s" % e)
        say("CAPTURE %s -> %s" % (stamp, path))
        self.index_log.write("CAPTURE %s node=%s addr=%s outcome=%s -> %s\n" %
                             (stamp, node, hex(addr) if addr is not None else "none",
                              "NA" if addr is None else classify_stability(frozen, addr)["outcome"],
                              os.path.basename(path)))
        # follow the respawn: drop the stale pid, keep the elog offset (same file, appended)
        self.ring = []
        self.pid = None

    # ---- main loop

    def run(self):
        self.prepare()
        self.sup = read_supervisor()
        self.gen = (self.sup or {}).get("generation")
        if not self.attach():
            say("ERROR: no engine to observe (supervisor engine_pid and cmdline scan both failed)")
            return 1
        with open(self.pidfile, "w") as fh:
            fh.write("%d\n" % os.getpid())
        say("sampler armed, pidfile %s, out %s, interval %.2fs, ring %d, flush %.1fs" %
            (self.pidfile, self.out, self.a.interval, self.a.ring, self.a.flush_s))
        deadline = time.time() + self.a.duration_s if self.a.duration_s else None
        last_flush = 0.0
        last_watch = 0.0
        try:
            while not self.stop:
                now = time.time()
                if deadline and now >= deadline:
                    say("bounded run finished after %d samples" % self.samples)
                    break
                if self.pid is None or not os.path.exists("/proc/%d" % self.pid):
                    if self.pid is not None:
                        say("engine pid %d gone; waiting for the supervisor's next generation"
                            % self.pid)
                    self.pid = None
                    if not self.attach():
                        self.index_log.write("DETACHED no engine visible at %s\n" %
                                             time.strftime("%H:%M:%S"))
                        time.sleep(min(2.0, max(self.a.interval * 4, 0.5)))
                        continue
                if (self.a.selftest_reattach and not self.forced_reattach_done
                        and now - self.last_attach_t0 > 20):
                    # Exercise the re-attach path WITHOUT touching the engine: forget the pid and
                    # let the normal loop re-discover it. The engine keeps serving throughout.
                    say("selftest: forgetting the pid to exercise re-attach discovery")
                    self.forced_reattach_done = True
                    self.pid = None
                    continue
                self.sample_once()
                if now - last_flush >= self.a.flush_s:
                    self.flush()
                    last_flush = now
                if now - last_watch >= self.a.watch_s:
                    self.watch()
                    last_watch = now
                time.sleep(self.a.interval)
        finally:
            try:
                self.flush()
            except Exception:
                pass
            self.samples_log.close()
            self.index_log.close()
            try:
                os.unlink(self.pidfile)
            except OSError:
                pass
        say("stopped cleanly: samples=%d flushes=%d captures=%d reattaches=%d" %
            (self.samples, self.flushes, self.captures, self.reattaches))
        return 0


def daemonize(a):
    """--start: fork into the background, keep output in <out>/sampler.out, print the pid."""
    out = a.out_dir
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, "sampler.out")
    pid = os.fork()
    if pid:
        pf = os.path.join(out, "sampler.pid")
        for _ in range(50):
            if os.path.exists(pf):
                try:
                    with open(pf) as fh:
                        print(fh.read().strip())
                except OSError:
                    pass
                return 0
            time.sleep(0.1)
        print("sampler did not write a pidfile; see %s" % log)
        return 1
    os.setsid()
    fh = open(log, "a", buffering=1)
    os.dup2(fh.fileno(), 1)
    os.dup2(fh.fileno(), 2)
    return None


def main():
    global SUPERVISOR
    ap = argparse.ArgumentParser(description="Passive GPU-fault region sampler for the live engine.")
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--supervisor", default=SUPERVISOR,
                    help="supervisor state json to watch (default: the prod file; a trial/diag "
                         "boot must pass its own supervisor json or the fault watcher reads the "
                         "wrong elog)")
    ap.add_argument("--interval", type=float, default=0.5, help="sampling period, seconds")
    ap.add_argument("--flush-s", type=float, default=5.0,
                    help="flush to disk this often (5 s: the fault kills in milliseconds)")
    ap.add_argument("--watch-s", type=float, default=0.5, help="fault-watcher period, seconds")
    ap.add_argument("--ring", type=int, default=240, help="in-memory snapshots kept")
    ap.add_argument("--ring-dump", type=int, default=60,
                    help="snapshots written to a capture's ring-*.json.gz (disk cap)")
    ap.add_argument("--duration-s", type=float, default=0.0, help="0 = run until stopped")
    ap.add_argument("--samples-log-mb", type=float, default=16.0)
    ap.add_argument("--sampler-log-mb", type=float, default=4.0)
    ap.add_argument("--min-free-mb", type=float, default=512.0)
    ap.add_argument("--start", action="store_true", help="arm it in the background")
    ap.add_argument("--discover-only", action="store_true",
                    help="print the pid this would attach to, then exit")
    ap.add_argument("--selftest-reattach", action="store_true",
                    help="after 20 s, forget the pid and re-discover (exercises re-attach; the "
                         "engine is never touched)")
    a = ap.parse_args()

    SUPERVISOR = a.supervisor

    if a.discover_only:
        sup = read_supervisor()
        pid, how = discover(sup)
        print(json.dumps({"pid": pid, "how": how,
                          "generation": (sup or {}).get("generation"),
                          "elog": (sup or {}).get("engine_stderr_log"),
                          "cmdline_scan": find_engine_pids()}, indent=2))
        return 0 if pid else 1

    if a.start:
        rc = daemonize(a)
        if rc is not None:
            return rc

    s = Sampler(a)

    def _stop(*_):
        s.stop = True
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _stop)
        except ValueError:
            pass
    return s.run()


if __name__ == "__main__":
    sys.exit(main())
