#!/usr/bin/env python3
"""archive_gate_window_run.py - archive the n=4 gate-leg window, verify it, and (separately)
put back the n=2 files the n=4 run overwrote.

Three modes, and the DEFAULT is the read-only one:

  --verify             (default) read-only preflight. Creates nothing, changes nothing.
  --archive            copy the window's artifacts into a sibling archive under
                       bench/fault-va/out, with a sha256 manifest, derived record copies whose
                       .elog/.hlog point into the archive, and a README. Refuses unless every
                       --verify check passes, and refuses while a runner is alive.
  --restore-originals  restore ONLY the 57 files that commit 7fcf722a4a introduced (the frozen
                       n=2 window). Refuses unless the archive is verified. Dry run unless --apply.
  --print-allow-list   print the 57 paths and their digest, read-only, no archive needed.

Why an archive at all
  The n=4 runner reuses the L1/L2 artifact paths of the frozen n=2 run, so those files are
  overwritten as it goes. The archive is the only copy of what the n=4 run produced. The
  records it writes hold ABSOLUTE .elog/.hlog paths that point at live files which a later
  --restore-originals returns to n=2 content; so the archive keeps the pristine records
  byte-identical AND writes derived copies whose two paths point into the archive itself. That
  is what keeps the archived numbers readable after the restore.

What "verified" means
  The ledger must be 19 lines: the header, the six committed n=2 rows byte-identical, then
  twelve n=4 rows whose keys are exactly the twelve and whose rc is 0. The n=2 rows are taken
  from git, not guessed from timestamps, so the split is provable rather than assumed.

Nothing here boots anything, touches the GPU, port 8009, or a prod process.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path("/mnt/srcds/Strata")
WINDOW = REPO / "bench/fault-va/out/divergence-withinboot-20261203"

ARMS = ("B0", "F1", "F2")
LEGS = ("L1", "L2", "L3", "L4")
KEYS = tuple(f"{a}-{l}" for a in ARMS for l in LEGS)
# the six keys the frozen n=2 window used; the same keys the n=4 run reuses for L1/L2
N2_KEYS = ("B0-L1", "B0-L2", "F1-L1", "F1-L2", "F2-L1", "F2-L2")

N2_COMMIT = "7fcf722a4a8cfdcc2ae09fcd903e235c2ec870c3"
N2_COMMIT_SHORT = "7fcf722a4a"
# sha256 of the 57 paths joined with newlines and sorted by Python's own codepoint order.
# (Locale-aware "sort" puts punctuation differently; the script must not depend on the caller's
# locale, so this digest is computed the way the script itself computes it.)
ALLOW_LIST_SHA256 = "8f05e2eab2ebcb17539e089a45a47e7111eae2aa9c0a6f84fafefae49bd3bd7d"
ALLOW_LIST_COUNT = 57

LEDGER = "gate-progress.tsv"
LEDGER_HEADER = "ts\tleg\tarm\trc\tgen_tps\tttft_s\tsha256\trss_MiB\tavail_MiB\tswap_MiB\tnotes"
N2_ROWS = 6
N4_ROWS = 12
LEDGER_LINES = 1 + N2_ROWS + N4_ROWS          # 19, not 13

LEG_FILE = "tg120k"
WINDOW_FILES = ("gate-progress.tsv", "logs/gate-summary.txt", "logs/gate-legs-n4-run.log")

OK, REFUSE, MISMATCH, NOTE = "OK", "REFUSE", "MISMATCH", "NOTE"


# --------------------------------------------------------------------------- small helpers
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git_show(repo: Path, rev: str, rel: str) -> bytes:
    r = subprocess.run(["git", "-C", str(repo), "show", f"{rev}:{rel}"], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(
            f"git show {rev}:{rel} failed: {r.stderr.decode('utf-8', 'replace').strip()}")
    return r.stdout


def leg_paths(key: str) -> list[str]:
    """The thirteen files one leg owns. Named by key, so no leg can stand in for another."""
    rec = f"records/gate/{key}"
    return [
        f"{rec}/{key}-{LEG_FILE}.json",
        f"{rec}/{key}-{LEG_FILE}-req0.content.txt",
        f"{rec}/{key}-{LEG_FILE}-req0.meta.json",
        f"{rec}/{key}-{LEG_FILE}-req1.content.txt",
        f"{rec}/{key}-{LEG_FILE}-req1.meta.json",
        f"logs/{key}-engine.log",
        f"logs/{key}-driver.log",
        f"logs/{key}-identity.txt",
        f"logs/boot-{key}.env",
        f"logs/boot-{key}.console",
        f"logs/sampler-{key}.console",
        f"samples/{key}.jsonl",
        f"configs/boot-{key}.json",
    ]


def archive_inventory() -> list[str]:
    """Every live path the archive must hold: 12 legs x 13 files, then the three window files."""
    out: list[str] = []
    for key in KEYS:
        out.extend(leg_paths(key))
    out.extend(WINDOW_FILES)
    return out


class Report:
    def __init__(self) -> None:
        self.items: list[tuple[str, str]] = []

    def add(self, level: str, msg: str) -> None:
        self.items.append((level, msg))

    def count(self, level: str) -> int:
        return sum(1 for lv, _ in self.items if lv == level)

    @property
    def ok(self) -> bool:
        return self.count(REFUSE) == 0 and self.count(MISMATCH) == 0

    def render(self) -> str:
        return "\n".join(f"{level:8} {msg}" for level, msg in self.items)


# --------------------------------------------------------------------------- runner liveness
def _touches_window(pid: int, argv: list[str], win: Path) -> bool | None:
    """Does this process's command line reach into this window?

    Tokens are resolved as paths: absolute ones as given, relative ones against the process's
    own /proc/<pid>/cwd. That is what makes the answer precise. The runner is launched as
    "bash bench/fault-va/out/<window>/gate_legs.sh", a RELATIVE path, so a plain substring test
    on the absolute window would miss it, while a test on the bare window NAME would match any
    same-named directory anywhere (a copy, or a test fixture) and refuse for the wrong reason.

    Returns True/False, or None when the process's cwd cannot be read and every token that
    looked like a runner script is relative - the caller then falls back to the name check, which
    can only ever refuse more, never less.
    """
    try:
        target = win.resolve()
    except OSError:
        target = win
    try:
        cwd = Path(os.readlink(f"/proc/{pid}/cwd"))
    except OSError:
        cwd = None
    undecidable = False
    for tok in argv:
        if not tok or tok.startswith("-"):
            continue
        p = Path(tok)
        if not p.is_absolute():
            if cwd is None:
                undecidable = True
                continue
            p = cwd / p
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp == target or target in rp.parents:
            return True
    return None if undecidable else False


def _write_fd_into_window(pid: int, win: Path) -> str | None:
    """First open WRITE-mode descriptor of this process pointing inside the window, or None.

    This is the name-independent half of the liveness check. The engine inherits an already-open
    stdout and names no path in its argv, and the sampler/launcher are started with
    `setsid nohup` and outlive their orchestrator by design, so an argv-only scan reports "no
    runner" for a window that is still being written.

    Read intent never matches: --archive opens the window's files read-only, so it must not
    refuse itself. Anything unreadable or unparsable is skipped rather than guessed at, so the
    scan can only ever miss a writer, never invent one.
    """
    fd_dir = f"/proc/{pid}/fd"
    try:
        fds = os.listdir(fd_dir)
    except OSError:
        return None                     # cannot read this process: skip it, do not guess
    for fd in fds:
        if not fd.isdigit():
            continue
        try:
            target = os.readlink(f"{fd_dir}/{fd}")
        except OSError:
            continue
        if not target.startswith("/"):
            continue                    # socket:[..], pipe:[..], anon_inode:.. - not a file
        # Resolve the target ONCE and test membership BEFORE opening fdinfo: on this box most
        # processes hold many regular files, and only a handful of them can be inside one window.
        # The expensive read is therefore paid only for handles that already name the window.
        try:
            rp = Path(target).resolve()
        except OSError:
            continue
        if not _is_within(rp, win):
            continue
        try:
            flags_line = next(ln for ln in Path(f"/proc/{pid}/fdinfo/{fd}")
                              .read_text().splitlines() if ln.startswith("flags:"))
            flags = int(flags_line.split()[1], 8)
        except (OSError, StopIteration, ValueError, IndexError):
            continue
        if (flags & 3) not in (os.O_WRONLY, os.O_RDWR):
            continue                    # O_RDONLY: reading the window is not writing it
        return f"fd {fd} -> {rp} (flags {flags:o})"
    return None

def live_runners(win: Path, extra_pids: tuple[int, ...] = ()) -> list[tuple[int, str]]:
    """Processes that would still be writing THIS window's artifacts.

    Read-only: it lists /proc and compares argv tokens, then open file descriptors. It never
    signals a process, so it cannot match its own command line the way a pkill pattern would.

    A process counts when EITHER
      * its argv names this window and it looks like one of the run's programs, or
      * it holds an open write-mode descriptor on a file inside this window (the fd scan).

    The second test is the one that catches the detached writers. It runs only when the argv pass
    found nothing (one live writer is already a refusal) and it stops at the first match, so the
    common case costs one pass over the process list and no fdinfo reads at all.
    """
    # the orchestrators, then the three processes that actually write most of the 57 paths. The
    # engine is absent on purpose: it is caught by the fd scan, not by its name.
    needles = {"gate_legs.sh", "diag_boot.sh", "diag_stop.sh",
               "sep_clk_sampler.py", "sep-trial-launcher.sh", "ab9_driver.py"}
    window_name = win.name
    found: list[tuple[int, str]] = []
    seen: set[int] = set()
    me = os.getpid()
    try:
        entries = os.listdir("/proc")
    except OSError:
        entries = []
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == me:
            continue
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            continue
        argv = [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]
        if not argv:
            continue
        if not any(os.path.basename(a) in needles for a in argv):
            continue
        joined = " ".join(argv)
        hit = _touches_window(pid, argv, win)
        if hit is None:
            # cwd unreadable and the script is relative: fall back to the name, which can only
            # refuse more often, never less.
            hit = window_name in joined
        if not hit:
            continue                      # a runner for some other window: not our writer
        found.append((pid, joined[:180]))
        seen.add(pid)
    # The name-independent scan. It runs only when the argv pass found nothing (one live writer
    # is already a refusal) and stops at the first match, so the common case is a single pass over
    # /proc and no fdinfo reads. A writer that names no path and is set free with setsid - the
    # sampler, the launcher, the engine - is invisible to the argv pass and only visible here.
    if not found:
        for entry in entries:
            if not entry.isdigit():
                continue
            pid = int(entry)
            if pid == me or pid in seen:
                continue
            why = _write_fd_into_window(pid, win)
            if why is None:
                continue
            try:
                argv = [a.decode("utf-8", "replace")
                        for a in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if a]
            except OSError:
                argv = []
            found.append((pid, f"{' '.join(argv)[:150] or '(alive, cmdline unreadable)'} [{why}]"))
            break
    for pid in extra_pids:
        if pid in seen or pid == me:
            continue
        if Path(f"/proc/{pid}").exists():
            try:
                argv = [a.decode("utf-8", "replace")
                        for a in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if a]
            except OSError:
                argv = []
            found.append((pid, " ".join(argv)[:180] or "(alive, cmdline unreadable)"))
    return found


# --------------------------------------------------------------------------- the checks
def check_runner(rep: Report, win: Path, runner_pids: tuple[int, ...]) -> None:
    live = live_runners(win, runner_pids)
    if live:
        rep.add(REFUSE, f"a runner is still active ({len(live)} process(es)); archive/restore "
                        f"would read files that are still being written")
        for pid, cmd in live:
            rep.add(REFUSE, f"  pid {pid}: {cmd}")
    else:
        rep.add(OK, "no runner, boot or stop process is alive for this window")


def check_files(rep: Report, win: Path) -> None:
    inv = archive_inventory()
    missing = [rel for rel in inv if not (win / rel).is_file()]
    if missing:
        rep.add(REFUSE, f"{len(missing)} of {len(inv)} window files are missing "
                        f"(the run has not finished, or a leg failed before writing)")
        for rel in missing[:20]:
            rep.add(REFUSE, f"  missing {rel}")
        if len(missing) > 20:
            rep.add(REFUSE, f"  ... and {len(missing) - 20} more")
    else:
        rep.add(OK, f"all {len(inv)} window files are present "
                    f"(12 legs x 13, plus ledger, summary, run log)")


def parse_ledger(rep: Report, win: Path) -> list[list[str]] | None:
    p = win / LEDGER
    if not p.is_file():
        rep.add(REFUSE, f"missing {LEDGER}")
        return None
    lines = p.read_text(encoding="utf-8", errors="replace").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if len(lines) != LEDGER_LINES:
        rep.add(REFUSE, f"{LEDGER} has {len(lines)} lines, expected {LEDGER_LINES} "
                        f"(header + {N2_ROWS} n=2 rows + {N4_ROWS} n=4 rows)")
        return None
    if lines[0] != LEDGER_HEADER:
        rep.add(MISMATCH, f"{LEDGER} header is not the expected eleven columns")
        return None
    rows = [ln.split("\t") for ln in lines[1:]]
    bad = [i for i, r in enumerate(rows) if len(r) != 11]
    if bad:
        rep.add(MISMATCH, f"{LEDGER} row(s) {bad} do not have eleven fields")
        return None
    rep.add(OK, f"{LEDGER} has {len(lines)} lines: header + {N2_ROWS} n=2 + {N4_ROWS} n=4")
    return rows


def check_ledger_n2_prefix(rep: Report, rows: list[list[str]], n2_ledger: Path | None) -> None:
    """The six n=2 rows must be the committed ones, byte for byte.

    This is what makes the old/new split provable. Guessing it from timestamps would be a
    judgement call, and a wrong one would silently mix the two eras.
    """
    if n2_ledger is None or not n2_ledger.is_file():
        rep.add(REFUSE, "cannot read the committed n=2 ledger, so the old/new split cannot be proven")
        return
    committed = n2_ledger.read_text(encoding="utf-8", errors="replace").split("\n")
    if committed and committed[-1] == "":
        committed.pop()
    body = committed[1:] if committed else []
    if len(body) != N2_ROWS:
        rep.add(MISMATCH, f"the committed n=2 ledger has {len(body)} body rows, expected {N2_ROWS}")
        return
    live_prefix = ["\t".join(r) for r in rows[:N2_ROWS]]
    if live_prefix != body:
        rep.add(MISMATCH, f"the first {N2_ROWS} live ledger rows are NOT the committed n=2 rows; "
                          f"the split between the two eras is not provable")
        for i, (a, b) in enumerate(zip(live_prefix, body)):
            if a != b:
                rep.add(MISMATCH, f"  row {i}: live {a[:90]!r} != committed {b[:90]!r}")
        return
    rep.add(OK, f"the first {N2_ROWS} ledger rows are byte-identical to commit "
                f"{N2_COMMIT_SHORT} (the old/new split is proven, not guessed)")


def check_ledger_n4(rep: Report, rows: list[list[str]]) -> None:
    new = rows[N2_ROWS:]
    if len(new) != N4_ROWS:
        rep.add(REFUSE, f"{len(new)} n=4 ledger rows, expected {N4_ROWS}")
        return
    keys = [r[1] for r in new]
    if sorted(keys) != sorted(KEYS):
        rep.add(MISMATCH, f"n=4 ledger keys are {keys}, expected exactly {list(KEYS)}")
    elif len(set(keys)) != N4_ROWS:
        rep.add(MISMATCH, f"n=4 ledger has duplicate keys: {keys}")
    else:
        rep.add(OK, f"the {N4_ROWS} n=4 rows name exactly the twelve keys, each once")

    failed = [(r[1], r[3], r[10]) for r in new if r[3] != "0"]
    if failed:
        rep.add(REFUSE, f"{len(failed)} n=4 leg(s) have a non-zero rc")
        for key, rc, note in failed:
            rep.add(REFUSE, f"  {key}: rc={rc} notes={note!r}")
    else:
        rep.add(OK, "every n=4 leg recorded rc=0")

    nometrics = [r[1] for r in new if r[10] != "metrics-rc=0"]
    if nometrics:
        rep.add(REFUSE, f"{len(nometrics)} n=4 leg(s) did not read their metrics cleanly: {nometrics}")
    else:
        rep.add(OK, "every n=4 leg recorded metrics-rc=0")

    empty = [r[1] for r in new if not r[4]]
    if empty:
        rep.add(REFUSE, f"{len(empty)} n=4 leg(s) have no gen_tps in the ledger: {empty}")
    else:
        rep.add(OK, "every n=4 leg has a gen_tps in the ledger")

    ts = [r[0] for r in new]
    if ts != sorted(ts) or len(set(ts)) != len(ts):
        rep.add(MISMATCH, "the n=4 ledger timestamps are not strictly increasing")
    else:
        rep.add(OK, f"the n=4 rows run in order, {ts[0]} .. {ts[-1]}")


def check_leg_records(rep: Report, win: Path) -> None:
    """Per-leg record integrity: indices, digests, the metrics window, and the two log paths."""
    bad = 0
    for key in KEYS:
        rec_p = win / f"records/gate/{key}/{key}-{LEG_FILE}.json"
        if not rec_p.is_file():
            bad += 1
            continue
        try:
            rec = json.loads(rec_p.read_text(encoding="utf-8"))
        except Exception as e:                                  # noqa: BLE001 - report, do not crash
            rep.add(MISMATCH, f"{key}: record is not readable JSON ({e})")
            bad += 1
            continue
        if rec.get("arm") != key:
            rep.add(MISMATCH, f"{key}: record arm is {rec.get('arm')!r}")
            bad += 1
        reqs = rec.get("requests") or []
        if [r.get("index") for r in reqs] != [0, 1]:
            rep.add(MISMATCH,
                    f"{key}: request indices are {[r.get('index') for r in reqs]}, expected [0, 1]")
            bad += 1
            continue
        if rec.get("sha256") != reqs[-1].get("response_sha256"):
            rep.add(MISMATCH, f"{key}: record sha256 is not the last request's digest")
            bad += 1
        for r in reqs:
            cf = win / f"records/gate/{key}/{key}-{LEG_FILE}-req{r['index']}.content.txt"
            if not cf.is_file():
                rep.add(REFUSE, f"{key}: missing {cf.name}")
                bad += 1
            elif sha256_file(cf) != r.get("response_sha256"):
                rep.add(MISMATCH, f"{key}: req{r['index']} content digest does not match the record")
                bad += 1
        elog, hlog = Path(rec.get("elog") or ""), Path(rec.get("hlog") or "")
        if not elog.is_file():
            rep.add(REFUSE, f"{key}: record .elog does not exist: {elog}")
            bad += 1
        elif not _is_within(elog, win):
            rep.add(MISMATCH, f"{key}: record .elog is outside the window: {elog}")
            bad += 1
        else:
            size = elog.stat().st_size
            s, e = rec.get("elog_start"), rec.get("elog_end")
            if not isinstance(s, int) or not isinstance(e, int) or not (0 <= s <= e <= size):
                rep.add(MISMATCH, f"{key}: elog window {s}..{e} is not inside a {size}-byte log")
                bad += 1
        if not hlog.is_file():
            rep.add(REFUSE, f"{key}: record .hlog does not exist: {hlog}")
            bad += 1
    if bad == 0:
        rep.add(OK, "all 12 leg records: indices [0, 1], digests match their content files, "
                    "elog windows inside their logs, elog and hlog both present")


def check_summary(rep: Report, win: Path) -> None:
    """The summary on disk must be the n=4 table, not the stale n=2 one."""
    p = win / "logs/gate-summary.txt"
    if not p.is_file():
        rep.add(REFUSE, "missing logs/gate-summary.txt")
        return
    text = p.read_text(encoding="utf-8", errors="replace")
    stale = [arm for arm in ARMS if f"{arm}   legs 2:" in text or f"{arm}   legs 3:" in text]
    if stale:
        rep.add(REFUSE, f"logs/gate-summary.txt still holds an n=2/n=3 table for {stale}; "
                        f"the n=4 summary has not been written")
        return
    missing = [arm for arm in ARMS if f"{arm}   legs 4:" not in text]
    if missing:
        rep.add(REFUSE, f"logs/gate-summary.txt has no 'legs 4:' line for {missing}")
        return
    rows = [ln for ln in text.splitlines() if ln.split() and ln.split()[0] in KEYS]
    if len(rows) != N4_ROWS:
        rep.add(MISMATCH, f"logs/gate-summary.txt has {len(rows)} leg rows, expected {N4_ROWS}")
        return
    if "VERDICT:" not in text:
        rep.add(MISMATCH, "logs/gate-summary.txt carries no VERDICT line")
        return
    rep.add(OK, "logs/gate-summary.txt is the n=4 table: 12 leg rows, 'legs 4:' for all three arms")


def check_run_log(rep: Report, win: Path) -> None:
    p = win / "logs/gate-legs-n4-run.log"
    if not p.is_file():
        rep.add(REFUSE, "missing logs/gate-legs-n4-run.log")
        return
    text = p.read_text(encoding="utf-8", errors="replace")
    if "finished with failures" in text:
        rep.add(REFUSE, "the n=4 run log says 'finished with failures'")
    elif "gate window complete" in text:
        rep.add(OK, "the n=4 run log ends with 'gate window complete'")
    else:
        rep.add(REFUSE, "the n=4 run log has no completion line; the run may still be going")


def collect_helper_logs(win: Path) -> tuple[list[Path], list[str]]:
    """The helper logs the twelve n=4 records name, and any that are missing."""
    found: list[Path] = []
    missing: list[str] = []
    for key in KEYS:
        rec_p = win / f"records/gate/{key}/{key}-{LEG_FILE}.json"
        if not rec_p.is_file():
            continue
        try:
            rec = json.loads(rec_p.read_text(encoding="utf-8"))
        except Exception:                                       # noqa: BLE001
            continue
        h = Path(rec.get("hlog") or "")
        if h.is_file():
            found.append(h)
        else:
            missing.append(f"{key}: {h}")
    return found, missing


def check_helper_logs(rep: Report, win: Path) -> list[Path]:
    found, missing = collect_helper_logs(win)
    distinct = {p.name for p in found}
    if missing:
        rep.add(REFUSE, f"{len(missing)} n=4 helper log(s) named by the records are missing")
        for m in missing[:12]:
            rep.add(REFUSE, f"  {m}")
    elif len(found) != N4_ROWS or len(distinct) != N4_ROWS:
        rep.add(REFUSE, f"the 12 n=4 records name {len(found)} helper logs "
                        f"({len(distinct)} distinct), expected 12 distinct")
    else:
        rep.add(OK, "the 12 n=4 records name 12 distinct, present helper logs")
    return found


def check_space(rep: Report, win: Path, dest: Path) -> None:
    total = sum((win / rel).stat().st_size for rel in archive_inventory() if (win / rel).is_file())
    base = dest.parent if dest.parent.exists() else win.parent
    free = shutil.disk_usage(base).free
    need = int(total * 1.6) + (16 << 20)
    if free < need:
        rep.add(REFUSE, f"not enough space for the archive: need ~{need >> 20} MiB, "
                        f"{free >> 20} MiB free")
    else:
        rep.add(OK, f"space: archive needs ~{total >> 20} MiB, {free >> 20} MiB free")


def _is_within(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def verify(win: Path, dest: Path, n2_ledger: Path | None,
           runner_pids: tuple[int, ...]) -> Report:
    rep = Report()
    if not win.is_dir():
        rep.add(REFUSE, f"window directory does not exist: {win}")
        return rep
    check_runner(rep, win, runner_pids)
    check_files(rep, win)
    rows = parse_ledger(rep, win)
    if rows is not None:
        check_ledger_n2_prefix(rep, rows, n2_ledger)
        check_ledger_n4(rep, rows)
    check_leg_records(rep, win)
    check_summary(rep, win)
    check_run_log(rep, win)
    check_helper_logs(rep, win)
    if _is_within(dest, win):
        rep.add(REFUSE, f"the archive destination is inside the window: {dest}")
    else:
        rep.add(OK, f"the archive destination is disjoint from the window: {dest}")
    check_space(rep, win, dest)
    return rep


# --------------------------------------------------------------------------- archive
def n2_helper_logs(repo: Path, win: Path, n2_commit: str) -> list[Path]:
    """The six n=2 helper logs, named by the committed records. Present ones are copied."""
    try:
        rel_win = win.resolve().relative_to(repo.resolve()).as_posix()
    except (ValueError, OSError):
        return []
    out: list[Path] = []
    for key in N2_KEYS:
        try:
            raw = git_show(repo, n2_commit, f"{rel_win}/records/gate/{key}/{key}-{LEG_FILE}.json")
            h = Path(json.loads(raw.decode("utf-8")).get("hlog") or "")
        except Exception:                                       # noqa: BLE001 - optional
            continue
        if h.is_file():
            out.append(h)
    return out


def copy_verified(src: Path, dst: Path, report: dict[Path, str]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    a, b = sha256_file(src), sha256_file(dst)
    if a != b:
        raise RuntimeError(f"copy is not byte-identical: {src} -> {dst}")
    # keyed by destination: a file that is copied and then rewritten keeps ONE manifest line,
    # carrying its final digest.
    report[dst] = a


def build_archive(win: Path, dest: Path, repo: Path, n2_commit: str) -> int:
    if dest.exists() and any(dest.iterdir()):
        print(f"REFUSING: archive destination exists and is not empty: {dest}", file=sys.stderr)
        return 2
    copied: dict[Path, str] = {}

    # 1. every window file, pristine and byte-identical
    for rel in archive_inventory():
        copy_verified(win / rel, dest / "window" / rel, copied)

    # 2. helper logs: the 12 the n=4 records name, then the 6 old ones if they still exist
    helpers, _ = collect_helper_logs(win)
    for h in helpers:
        copy_verified(h, dest / "helper-logs" / h.name, copied)
    old = n2_helper_logs(repo, win, n2_commit)
    kept_old = 0
    for h in old:
        target = dest / "helper-logs" / h.name
        if target.exists():
            continue
        copy_verified(h, target, copied)
        kept_old += 1

    # 3. derived record copies, repointed into the archive. The pristine record keeps the live
    #    absolute paths; these are the copies that stay readable after --restore-originals.
    repointed = 0
    for key in KEYS:
        src_dir = win / f"records/gate/{key}"
        dst_dir = dest / "records-repointed" / key
        for f in sorted(src_dir.iterdir()):
            copy_verified(f, dst_dir / f.name, copied)
        rec_p = dst_dir / f"{key}-{LEG_FILE}.json"
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        before = (rec.get("sha256"), [r.get("response_sha256") for r in rec["requests"]])
        rec["elog"] = str(dest / "window" / f"logs/{key}-engine.log")
        rec["hlog"] = str(dest / "helper-logs" / Path(rec["hlog"]).name)
        rec_p.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
        after = json.loads(rec_p.read_text(encoding="utf-8"))
        if (after.get("sha256"), [r.get("response_sha256") for r in after["requests"]]) != before:
            raise RuntimeError(f"{key}: repointing changed a digest")
        if [r["index"] for r in after["requests"]] != [0, 1]:
            raise RuntimeError(f"{key}: repointing changed the request indices")
        if not Path(after["elog"]).is_file() or not Path(after["hlog"]).is_file():
            raise RuntimeError(f"{key}: repointed paths do not resolve inside the archive")
        copied[rec_p] = sha256_file(rec_p)
        repointed += 1

    # 4. manifest over everything we wrote
    manifest = dest / "MANIFEST.sha256"
    lines = []
    for p, digest in sorted(copied.items(), key=lambda x: x[0].relative_to(dest).as_posix()):
        lines.append(f"{digest}  {p.relative_to(dest).as_posix()}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest_sha = sha256_file(manifest)

    # 5. the README: provenance, the old commit, and what can no longer be restored
    (dest / "README.md").write_text(
        build_readme(win, dest, n2_commit, manifest_sha, len(copied), repointed,
                     len(helpers), kept_old, old),
        encoding="utf-8")

    verified = {
        "archive": dest.name,
        "window": str(win),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": len(copied),
        "manifest_sha256": manifest_sha,
        "n2_commit": n2_commit,
        "allow_list_sha256": ALLOW_LIST_SHA256,
        "repointed_records": repointed,
        "helper_logs_new": len(helpers),
        "helper_logs_n2_kept": kept_old,
    }
    (dest / "VERIFIED.json").write_text(json.dumps(verified, indent=1) + "\n", encoding="utf-8")
    print(f"archive written: {dest}")
    print(f"  files {len(copied)}, manifest sha256 {manifest_sha}")
    print(f"  repointed records {repointed}, helper logs {len(helpers)} new + {kept_old} old")
    return 0


def build_readme(win: Path, dest: Path, n2_commit: str, manifest_sha: str, n_files: int,
                 repointed: int, n_new: int, kept_old: int, old: list[Path]) -> str:
    when = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return f"""# n=4 gate-leg window archive

Archived from `{win}` into `{dest}` on {when}.

## Provenance

| item | value |
|---|---|
| window | `{win}` |
| frozen n=2 commit | `{n2_commit}` |
| allow-list digest | `{ALLOW_LIST_SHA256}` ({ALLOW_LIST_COUNT} paths) |
| archived files | {n_files} |
| manifest sha256 | `{manifest_sha}` |
| repointed record copies | {repointed} |
| helper logs | {n_new} from the n=4 records, {kept_old} old n=2 ones kept |

The twelve legs are `B0/F1/F2` x `L1..L4`. Every leg has thirteen files: its record directory
(five files), its engine, driver and identity logs, its boot `.env` and `.console`, its sampler
console, its samples `.jsonl`, and its boot config.

## What is here

- `window/` - byte-identical copies of the live artifacts, exactly as the run left them.
- `records-repointed/` - the same leg records with `.elog` and `.hlog` pointing into this
  archive instead of at the live tree. The digests, the request indices and the log windows are
  unchanged; only those two paths differ. Use these once the live tree is restored to n=2.
- `helper-logs/` - the helper logs the records name. The twelve n=4 ones are required; the old
  n=2 ones are kept when they still existed at archive time.
- `MANIFEST.sha256` - sha256 of every file above.
- `VERIFIED.json` - the manifest digest and the counts, written last. `--restore-originals`
  refuses unless this file and the manifest both check out.

## What cannot be restored

The n=4 run reused the L1/L2 artifact paths of the frozen n=2 run, so those files were
overwritten in place as it ran. Their n=2 content survives only in commit `{N2_COMMIT_SHORT}`,
which is what `--restore-originals` puts back.

The n=2 run's boot sidecars - `configs/boot-<KEY>.json`, `logs/boot-<KEY>.env`,
`logs/boot-<KEY>.console`, `logs/sampler-<KEY>.console` - were never committed. They were
overwritten by the n=4 run and are permanently lost; they cannot be restored. The n=4 versions of
those same paths are in `window/` here.

The logits dump under `/home` (about 5 GB, if the run wrote one) is NOT part of this archive: it
was never copied here and it is not one of the {ALLOW_LIST_COUNT} paths a restore touches. This
archive is therefore not a complete record of the run - it is the record of the window tree and of
the {ALLOW_LIST_COUNT} paths that a restore overwrites.

## Restoring the originals

    python3 bench/fault-va/archive_gate_window_run.py --restore-originals \\
        --archive-dir {dest}

That is a dry run: it prints the `git restore` command. Add `--apply` to run it. It restores
only the {ALLOW_LIST_COUNT} paths of commit `{N2_COMMIT_SHORT}` and never touches any other
modification, and it refuses unless this archive's manifest and `VERIFIED.json` verify.
"""


def verify_archive(dest: Path) -> list[str]:
    """Return the problems that stop a restore. Empty means the archive is intact."""
    problems: list[str] = []
    verified_p, manifest_p = dest / "VERIFIED.json", dest / "MANIFEST.sha256"
    if not verified_p.is_file() or not manifest_p.is_file():
        return [f"{dest} is not a verified archive (no VERIFIED.json or MANIFEST.sha256)"]
    try:
        meta = json.loads(verified_p.read_text(encoding="utf-8"))
    except Exception as e:                                      # noqa: BLE001
        return [f"VERIFIED.json is not readable: {e}"]
    if sha256_file(manifest_p) != meta.get("manifest_sha256"):
        problems.append("MANIFEST.sha256 does not match the digest in VERIFIED.json")
    for line in manifest_p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, rel = line.partition("  ")
        p = dest / rel
        if not p.is_file():
            problems.append(f"missing from the archive: {rel}")
        elif sha256_file(p) != digest:
            problems.append(f"digest changed in the archive: {rel}")
    return problems


def verified_window(dest: Path, repo: Path,
                    cli_window: Path | None = None) -> tuple[Path | None, list[str]]:
    """The window a verified archive was taken from, validated before it may gate liveness.

    The path comes from the archive's own VERIFIED.json (written at archive time by
    build_archive), never from a caller-supplied path alone: a liveness guard keyed on an
    arbitrary path is no guard, because a caller could point it at an idle directory and let
    --apply overwrite a window that is still being written.

    It must be absolute, free of '..', exist as a directory, and resolve inside this
    repository's bench/fault-va/out tree. If --window was also given it must name the same
    window; disagreeing sources are refused rather than silently preferring one.
    """
    p = dest / "VERIFIED.json"
    if not p.is_file():
        return None, [f"no VERIFIED.json in {dest}, so the window it came from is unknown"]
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:                                      # noqa: BLE001
        return None, [f"VERIFIED.json is not readable: {e}"]
    raw = meta.get("window")
    if not isinstance(raw, str) or not raw.strip():
        return None, ["VERIFIED.json records no window path"]
    win = Path(raw)
    if not win.is_absolute():
        return None, [f"the archived window path is not absolute: {raw}"]
    if ".." in win.parts:
        return None, [f"the archived window path contains '..': {raw}"]
    if not win.is_dir():
        return None, [f"the archived window is no longer a directory: {win}"]
    out_root = repo / "bench/fault-va/out"
    if not _is_within(win, out_root):
        return None, [f"the archived window is not inside {out_root}: {win}"]
    if cli_window is not None:
        try:
            same = cli_window.resolve() == win.resolve()
        except OSError:
            same = False
        if not same:
            return None, [f"--window names {cli_window} but the archive names {win}; "
                          f"refusing to guess which window to check"]
    return win.resolve(), []


# --------------------------------------------------------------------------- restore
def allow_list(repo: Path, allow_file: Path | None, n2_commit: str) -> list[str]:
    if allow_file is not None:
        return sorted(ln.strip() for ln in
                      allow_file.read_text(encoding="utf-8").splitlines() if ln.strip())
    # --root matters: without it diff-tree prints nothing for a root commit, which would turn
    # the allow-list into an empty set and the digest check into a mismatch.
    r = subprocess.run(["git", "-C", str(repo), "diff-tree", "--no-commit-id", "--name-only",
                        "--root", "-r", n2_commit], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git diff-tree failed: {r.stderr.strip()}")
    return sorted(ln for ln in r.stdout.splitlines() if ln.strip())


def cmd_print_allow_list(repo: Path, allow_file: Path | None, n2_commit: str) -> int:
    try:
        paths = allow_list(repo, allow_file, n2_commit)
    except RuntimeError as e:
        print(f"REFUSING: {e}", file=sys.stderr)
        return 2
    digest = sha256_bytes(("\n".join(paths) + "\n").encode())
    print(f"{len(paths)} paths, digest {digest}")
    for p in paths:
        print(f"  {p}")
    if len(paths) != ALLOW_LIST_COUNT or digest != ALLOW_LIST_SHA256:
        print(f"MISMATCH: expected {ALLOW_LIST_COUNT} paths and digest {ALLOW_LIST_SHA256}",
              file=sys.stderr)
        return 3
    print("allow-list matches the pinned constant")
    return 0


def cmd_restore(dest: Path, repo: Path, apply: bool, allow_file: Path | None,
                n2_commit: str, cli_window: Path | None = None,
                runner_pids: tuple[int, ...] = ()) -> int:
    problems = verify_archive(dest)
    if problems:
        print("REFUSING: the archive is not verified, so a restore could not be undone",
              file=sys.stderr)
        for p in problems[:20]:
            print(f"  {p}", file=sys.stderr)
        return 2

    # The liveness guard, and it comes first among the restore's gates. --verify and --archive
    # already refuse while a runner is alive; without the same check here,
    # --restore-originals --apply could rewrite the window's files underneath a run that is still
    # writing them, destroying the very evidence being archived.
    #
    # It is enforced for the DRY RUN too, not only for --apply: a dry run that reports "ready"
    # while a runner is live would invite exactly that --apply.
    #
    # The window path comes from the archive's own VERIFIED.json, validated by verified_window(),
    # never from a caller-supplied path alone - a guard keyed on an arbitrary path is no guard,
    # since a caller could point it at an idle directory and unlock the overwrite.
    win, win_problems = verified_window(dest, repo, cli_window)
    if win_problems:
        print("REFUSING: cannot establish which window this archive covers, so liveness cannot be "
              "checked", file=sys.stderr)
        for p in win_problems[:10]:
            print(f"  {p}", file=sys.stderr)
        return 2
    live = live_runners(win, runner_pids)
    if live:
        print(f"REFUSING: a runner is still active ({len(live)} process(es)); restoring now would "
              f"overwrite artifacts that are still being written", file=sys.stderr)
        for pid, cmd in live:
            print(f"  pid {pid}: {cmd}", file=sys.stderr)
        print("  nothing was restored", file=sys.stderr)
        return 2
    print(f"liveness: no runner is active for {win}")

    # Cross-check the source commit. Restoring from a commit the archive was not built for would
    # overwrite the window with content the archive was never designed to undo. When the archive
    # recorded no commit, there is nothing to compare, and the summary says so explicitly rather
    # than implying a check that did not happen.
    try:
        archived_n2 = json.loads((dest / "VERIFIED.json").read_text(encoding="utf-8")).get(
            "n2_commit")
    except (OSError, ValueError):
        archived_n2 = None
    if archived_n2:
        if archived_n2 != n2_commit:
            print(f"REFUSING: the archive was built for commit {archived_n2}, but --n2-commit is "
                  f"{n2_commit}; restoring the wrong commit would not undo this archive",
                  file=sys.stderr)
            return 2
        print(f"n2 commit: archive and --n2-commit agree ({n2_commit})")
    else:
        print("n2 commit: the archive records none, so the --n2-commit check was not possible")

    try:
        paths = allow_list(repo, allow_file, n2_commit)
    except RuntimeError as e:
        print(f"REFUSING: {e}", file=sys.stderr)
        return 2
    digest = sha256_bytes(("\n".join(paths) + "\n").encode())
    if len(paths) != ALLOW_LIST_COUNT or digest != ALLOW_LIST_SHA256:
        print(f"REFUSING: the allow-list is {len(paths)} paths with digest {digest}, "
              f"expected {ALLOW_LIST_COUNT} and {ALLOW_LIST_SHA256}", file=sys.stderr)
        return 3

    # Bind the allow-list to THIS window. verified_window() proved where the archive's window is;
    # without this, a second genuine archive of a different, idle directory under out/ would pass
    # every gate while --apply still rewrote this window's 57 paths. The paths are repo-relative,
    # so every one of them must sit under the archive's own window.
    try:
        prefix = win.resolve().relative_to(repo.resolve()).as_posix() + "/"
    except (ValueError, OSError):
        print(f"REFUSING: the archive's window {win} is not inside the repository {repo}, so the "
              f"allow-list cannot be bound to it", file=sys.stderr)
        return 2
    escaped = [p for p in paths if not p.startswith(prefix)]
    if escaped:
        print(f"REFUSING: {len(escaped)} allow-list path(s) are outside the archive's window "
              f"{win}, so this archive cannot gate their restore", file=sys.stderr)
        for p in escaped[:10]:
            print(f"  {p}", file=sys.stderr)
        return 2
    print(f"allow-list: all {len(paths)} paths are inside the archived window")

    tracked = subprocess.run(["git", "-C", str(repo), "ls-files", "--error-unmatch", "--", *paths],
                             capture_output=True, text=True)
    if tracked.returncode != 0:
        print("REFUSING: not every allow-list path is tracked in this repository", file=sys.stderr)
        print(tracked.stderr.strip()[:2000], file=sys.stderr)
        return 2

    print(f"restoring {len(paths)} paths from commit {n2_commit}")
    print(f"command: git -C {repo} restore --source {n2_commit} --worktree -- <{len(paths)} paths>")
    if not apply:
        print("DRY RUN: nothing was changed. Add --apply to run it.")
        for p in paths:
            print(f"  {p}")
        return 0

    r = subprocess.run(["git", "-C", str(repo), "restore", "--source", n2_commit,
                        "--worktree", "--", *paths], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"git restore failed ({r.returncode}): {r.stderr.strip()}", file=sys.stderr)
        return 2
    print(f"restored {len(paths)} paths from commit {n2_commit}")
    st = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", *paths],
                        capture_output=True, text=True)
    left = [ln for ln in st.stdout.splitlines() if ln.strip()]
    if left:
        print(f"WARNING: {len(left)} allow-list path(s) still differ after the restore",
              file=sys.stderr)
        for ln in left[:10]:
            print(f"  {ln}", file=sys.stderr)
    else:
        print("all allow-list paths now match the commit")
    return 0


# --------------------------------------------------------------------------- main
def default_archive_name(win: Path, rows: list[list[str]] | None) -> str:
    day = datetime.now().strftime("%Y%m%d")
    if rows:
        ts = rows[-1][0][:10].replace("-", "")
        if len(ts) == 8:
            day = ts
    return f"{win.name}-n4-{day}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Archive, verify and restore the n=4 gate-leg window. Read-only by default.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="read-only preflight (the default)")
    mode.add_argument("--archive", action="store_true", help="copy the window into a sibling archive")
    mode.add_argument("--restore-originals", action="store_true",
                      help="restore the 57 paths of the n=2 commit; dry run unless --apply")
    mode.add_argument("--print-allow-list", action="store_true",
                      help="print the 57 restore paths and their digest, then exit")
    ap.add_argument("--window", type=Path, default=WINDOW)
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--out-root", type=Path, default=None,
                    help="where a default-named archive is created; default: the window's parent")
    ap.add_argument("--archive-dir", type=Path, default=None)
    ap.add_argument("--runner-pid", type=int, action="append", default=[],
                    help="an additional pid that must be gone before archiving")
    ap.add_argument("--n2-ledger", type=Path, default=None,
                    help="the committed n=2 ledger; default: read it from git")
    ap.add_argument("--n2-commit", default=N2_COMMIT, help="the frozen n=2 commit (test seam)")
    ap.add_argument("--allow-list-file", type=Path, default=None,
                    help="override the allow-list source (tests only)")
    ap.add_argument("--apply", action="store_true", help="with --restore-originals: really do it")
    ap.add_argument("--json", action="store_true", help="print the verify report as JSON")
    a = ap.parse_args()

    win: Path = a.window
    out_root: Path = a.out_root or win.parent

    if a.print_allow_list:
        return cmd_print_allow_list(a.repo, a.allow_list_file, a.n2_commit)

    if a.restore_originals:
        if a.archive_dir is None:
            print("REFUSING: --restore-originals needs --archive-dir pointing at the verified archive",
                  file=sys.stderr)
            return 2
        # --window is only compared against the archive's own record, never trusted on its own.
        cli_window = a.window if a.window != WINDOW else None
        return cmd_restore(a.archive_dir, a.repo, a.apply, a.allow_list_file, a.n2_commit,
                           cli_window=cli_window, runner_pids=tuple(a.runner_pid))

    # the committed n=2 ledger: read from git unless the caller supplied it
    n2_ledger = a.n2_ledger
    if n2_ledger is None:
        rel = None
        try:
            rel = win.resolve().relative_to(a.repo.resolve()).as_posix()
        except (ValueError, OSError):
            pass
        if rel:
            try:
                data = git_show(a.repo, a.n2_commit, f"{rel}/{LEDGER}")
            except RuntimeError as e:
                print(f"REFUSING: {e}", file=sys.stderr)
                return 2
            n2_ledger = Path(f"/tmp/opencode/n2-ledger-{os.getpid()}.tsv")
            n2_ledger.parent.mkdir(parents=True, exist_ok=True)
            n2_ledger.write_bytes(data)

    dest = a.archive_dir or (out_root / default_archive_name(win, None))
    rep = verify(win, dest, n2_ledger, tuple(a.runner_pid))

    if a.json:
        print(json.dumps({"ok": rep.ok,
                          "refuse": rep.count(REFUSE),
                          "mismatch": rep.count(MISMATCH),
                          "items": [{"level": lv, "message": m} for lv, m in rep.items]}, indent=1))
    else:
        print(rep.render())
        print()
        print(f"{rep.count(OK)} ok, {rep.count(REFUSE)} refuse, {rep.count(MISMATCH)} mismatch")

    if not rep.ok:
        print("\nNOT READY: fix the items above. Nothing was copied or changed.", file=sys.stderr)
        return 2 if rep.count(REFUSE) else 3

    if a.archive:
        rows = parse_ledger(Report(), win)
        if a.archive_dir is None:
            dest = out_root / default_archive_name(win, rows)
        print(f"\narchiving {win} -> {dest}")
        before = {rel: sha256_file(win / rel) for rel in archive_inventory()}
        rc = build_archive(win, dest, a.repo, a.n2_commit)
        if rc != 0:
            return rc
        after = {rel: sha256_file(win / rel) for rel in archive_inventory()}
        if before != after:
            changed = [k for k in before if before[k] != after.get(k)]
            print(f"FAILED: the live window changed during the copy: {changed[:5]}", file=sys.stderr)
            return 3
        print("the live window is unchanged (all archived files re-hash to their pre-copy values)")
        problems = verify_archive(dest)
        if problems:
            print("FAILED: the archive does not verify after writing:", file=sys.stderr)
            for p in problems[:10]:
                print(f"  {p}", file=sys.stderr)
            return 3
        print(f"archive verifies: {dest}")
        hint = os.path.relpath(os.path.abspath(__file__), str(a.repo))
        print(f"next: python3 {hint} --restore-originals --archive-dir {dest}")
        return 0

    print("\nREADY: every check passed. Run again with --archive to copy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())