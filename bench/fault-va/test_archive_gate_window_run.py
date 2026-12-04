#!/usr/bin/env python3
"""test_archive_gate_window_run.py - CPU-only tests for archive_gate_window_run.py.

No boot, no GPU, no :8009, no prod process. Everything runs in a disposable fixture under
/tmp/opencode, except two checks that read the real window READ-ONLY to prove --verify is
read-only and that the allow-list is the pinned one.

Covered:
  1. the allow-list is the 57 paths of commit 7fcf722a4a, and the digest is the pinned constant;
     a different list is rejected;
  2. --verify on the REAL window creates nothing and changes no file (read-only proof);
  3. --archive on a complete synthetic window: 159 pristine copies, 12 repointed records whose
     paths resolve inside the archive and whose digests are unchanged, 12 helper logs, a manifest
     that verifies, and the live window unchanged;
  4. --archive refuses (and copies nothing) when: a runner is alive, a leg is missing, a leg's rc
     is non-zero, the ledger is not 19 lines, the summary is the stale n=2 table, the run log has
     no completion line;
  5. --restore-originals refuses an unverified archive and a mismatched allow-list, and on a
     fixture repository with --apply restores exactly the 57 paths while leaving an unrelated
     uncommitted modification alone.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPT = Path("/mnt/srcds/Strata/bench/fault-va/archive_gate_window_run.py")
REPO = Path("/mnt/srcds/Strata")
REAL_WINDOW = REPO / "bench/fault-va/out/divergence-withinboot-20261203"
PY = sys.executable

spec = importlib.util.spec_from_file_location("agwr", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

FAILS: list[str] = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}"
          + (f"  -> {str(detail)[:400]}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def run(args, cwd=REPO):
    r = subprocess.run([PY, str(SCRIPT)] + args, capture_output=True, text=True, cwd=str(cwd))
    return r.returncode, r.stdout + r.stderr


# --------------------------------------------------------------------- fixture builder
SUMMARY_LINE = ("strata serve: prompt 663838 tokens = 0 reused + 663838 read in 231285 ms "
                "(2870.2 tok/s), 526 generated in 15940 ms (33.0 tok/s), drafts accepted 346 of 518")


def build_window(root: Path, *, missing_leg=None, bad_rc=None, ledger_lines=19,
                 stale_summary=False, runlog_complete=True, metrics_bad=None) -> Path:
    """A synthetic but faithfully shaped n=4 window: 12 legs x 13 files + the three window files."""
    win = root / "fixture-window"
    helpers = root / "helperlogs"
    helpers.mkdir(parents=True, exist_ok=True)
    rows = []

    for key in mod.KEYS:
        arm = key.rsplit("-", 1)[0]
        rec_dir = win / "records/gate" / key
        rec_dir.mkdir(parents=True, exist_ok=True)
        for d in ("logs", "samples", "configs"):
            (win / d).mkdir(parents=True, exist_ok=True)

        hlog = helpers / f"{key}-helper.log"
        hlog.write_text(f"helper for {key}\n" * 3)

        elog = win / "logs" / f"{key}-engine.log"
        body = ("\x00boot preamble\n" + SUMMARY_LINE + "\n").encode()
        elog.write_bytes(body)
        start = body.index(b"strata serve")
        end = len(body)

        digests = []
        for idx in (0, 1):
            content = f"{key} reply {idx}\n"
            (rec_dir / f"{key}-tg120k-req{idx}.content.txt").write_text(content)
            import hashlib
            dg = hashlib.sha256(content.encode()).hexdigest()
            digests.append(dg)
            (rec_dir / f"{key}-tg120k-req{idx}.meta.json").write_text(json.dumps(
                {"index": idx, "arm": key, "leg": "tg120k", "chars": len(content),
                 "response_sha256": dg}))

        rec = {
            "arm": key, "leg": "tg120k", "kind": "tg", "ctx": 663838, "max_tokens": 1024,
            "ts": 1796346000.0, "sha256": digests[-1],
            "requests": [{"index": i, "wall_s": 250.0, "response_sha256": digests[i],
                          "elog_start": start, "elog_end": end, "hlog_start": 0, "hlog_end": 0}
                         for i in (0, 1)],
            "elog": str(elog), "elog_start": start, "elog_end": end,
            "hlog": str(hlog), "hlog_start": 0, "hlog_end": 0,
            "mem": {"max_rss_mib": 36600, "min_avail_mib": 11000,
                    "max_swap_used_mib": 4100, "max_vram_mib": {"card2": 16088}},
        }
        (rec_dir / f"{key}-tg120k.json").write_text(json.dumps(rec, indent=1))

        (win / "logs" / f"{key}-driver.log").write_text(f"driver {key}\n")
        (win / "logs" / f"{key}-identity.txt").write_text(f"engine_pid 1\n")
        (win / "logs" / f"boot-{key}.env").write_text("STRATA_PROD_WORK=x\n")
        (win / "logs" / f"boot-{key}.console").write_text("boot ok\n")
        (win / "logs" / f"sampler-{key}.console").write_text("sample\n")
        (win / "samples" / f"{key}.jsonl").write_text('{"rss":1}\n')
        (win / "configs" / f"boot-{key}.json").write_text('{"args": []}\n')

        rows.append("\t".join([
            f"2026-12-04T{len(rows):02d}:{len(rows):02d}:00+01:00", key, arm,
            "1" if key == bad_rc else "0", "33.0", "231.2", digests[-1],
            "36600", "11000", "4100",
            "metrics-rc=1" if key == metrics_bad else "metrics-rc=0"]))

    if missing_leg:
        shutil.rmtree(win / "records/gate" / missing_leg)
        (win / "logs" / f"{missing_leg}-engine.log").unlink(missing_ok=True)

    n2_body = "\n".join(
        "\t".join([f"2026-12-03T22:4{i}:00+01:00", k, k.rsplit("-", 1)[0], "0", "32.5",
                   "251.1", "a" * 64, "36496", "11466", "7169", "metrics-rc=0"])
        for i, k in enumerate(mod.N2_KEYS))
    committed_n2 = mod.LEDGER_HEADER + "\n" + n2_body + "\n"
    (root / "committed-n2-ledger.tsv").write_text(committed_n2)

    live_rows = rows[: ledger_lines - 1 - len(mod.N2_KEYS)]
    (win / mod.LEDGER).write_text(
        mod.LEDGER_HEADER + "\n" + n2_body + "\n" + "\n".join(live_rows) + "\n")

    if stale_summary:
        (win / "logs/gate-summary.txt").write_text(
            "leg\n" + "\n".join(f"{k} 32.5 251.1 {'a'*16} 1 1 1 card2=1" for k in mod.N2_KEYS)
            + "\nB0   legs 2: request-0 sha DIFFERS\nF1   legs 2: request-0 sha DIFFERS\n"
              "F2   legs 2: request-0 sha DIFFERS\nVERDICT: F1 DOES NOT PASS the gate\n")
    else:
        (win / "logs/gate-summary.txt").write_text(
            "## per-leg numbers\n"
            + "\n".join(f"{k} 33.0 231.2 {'b'*16} 36600 11000 4100 card2=16088" for k in mod.KEYS)
            + "\n## within-arm repeat equality\n"
              "B0   legs 4: request-0 sha EQUAL\n"
              "F1   legs 4: request-0 sha EQUAL\n"
              "F2   legs 4: request-0 sha EQUAL\n"
              "VERDICT: F1 PASSES the gate\n")

    (win / "logs/gate-legs-n4-run.log").write_text(
        "gate window start\ngate window complete: twelve boots\n" if runlog_complete
        else "gate window start\n")
    return win


def archive_args(win: Path, dest: Path, root: Path, extra=()):
    return ["--archive", "--window", str(win), "--archive-dir", str(dest),
            "--n2-ledger", str(root / "committed-n2-ledger.tsv")] + list(extra)


def hashes(paths):
    return {str(p): mod.sha256_file(p) for p in paths if p.is_file()}


# --------------------------------------------------------------------- 1. allow-list
def test_allow_list():
    rc, out = run(["--print-allow-list"])
    check("allow-list: exit 0 on the real repository", rc == 0, out[-300:])
    check("allow-list: 57 paths", out.splitlines()[0].startswith("57 paths"), out.splitlines()[:1])
    check("allow-list: pinned digest", mod.ALLOW_LIST_SHA256 in out, out.splitlines()[:1])
    paths = mod.allow_list(REPO, None, mod.N2_COMMIT)
    check("allow-list: exactly 57 entries", len(paths) == 57, len(paths))
    check("allow-list: every path is under the frozen window",
          all(p.startswith("bench/fault-va/out/divergence-withinboot-20261203/") for p in paths))
    check("allow-list: includes the ledger, summary and run log",
          {"bench/fault-va/out/divergence-withinboot-20261203/gate-progress.tsv",
           "bench/fault-va/out/divergence-withinboot-20261203/logs/gate-summary.txt",
           "bench/fault-va/out/divergence-withinboot-20261203/logs/gate-legs-run.log"} <= set(paths))

    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
        bad = Path(td) / "bad-list.txt"
        bad.write_text("only/one/path\n")
        rc2, out2 = run(["--print-allow-list", "--allow-list-file", str(bad)])
        check("allow-list: a different list is rejected with exit 3", rc2 == 3, (rc2, out2[-200:]))


# --------------------------------------------------------------------- 2. verify is read-only
def snapshot(root: Path):
    """Every file under root: digest, size, mtime, plus the full set of paths (dirs included)."""
    files, entries = {}, set()
    for p in sorted(root.rglob("*")):
        entries.add(p.relative_to(root).as_posix())
        if p.is_file():
            st = p.stat()
            files[p.relative_to(root).as_posix()] = (mod.sha256_file(p), st.st_size, st.st_mtime_ns)
    return files, entries


def test_verify_is_read_only():
    # (a) the live window: the n=4 runner is writing it right now, so its digests are moving for
    # reasons that have nothing to do with us. What can still be asserted is that we created no
    # archive, touched no directory beside the window, and refused.
    out_dirs_before = set(os.listdir(REAL_WINDOW.parent))
    rc, out = run([])
    check("verify: the default mode is --verify and it reports a verdict", "ok," in out, out[-300:])
    check("verify: on a live or incomplete window it does not exit 0", rc in (2, 3), rc)
    check("verify: it says nothing was copied", "Nothing was copied or changed" in out, out[-200:])
    check("verify: no directory was created next to the live window",
          set(os.listdir(REAL_WINDOW.parent)) == out_dirs_before,
          set(os.listdir(REAL_WINDOW.parent)) ^ out_dirs_before)

    # (b) a quiescent fixture: here a byte-level proof is possible, and it is the real one.
    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
        root = Path(td)
        win = build_window(root)
        files_before, entries_before = snapshot(win)
        rc, out = run(["--window", str(win), "--n2-ledger", str(root / "committed-n2-ledger.tsv"),
                       "--archive-dir", str(root / "never-created")])
        files_after, entries_after = snapshot(win)
        check("verify: a quiescent window's file digests are unchanged", files_before == files_after,
              [k for k in files_before if files_before[k] != files_after.get(k)][:5])
        check("verify: a quiescent window's path set is unchanged (no file created or removed)",
              entries_before == entries_after, entries_before ^ entries_after)
        check("verify: it creates no archive directory", not (root / "never-created").exists())
        check("verify: a complete fixture passes (exit 0)", rc == 0, (rc, out[-300:]))


# --------------------------------------------------------------------- 3. archive happy path
def test_archive_fixture():
    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
        root = Path(td)
        win = build_window(root)
        dest = root / "archive-out"
        live_before = hashes([win / rel for rel in mod.archive_inventory()])

        rc, out = run(archive_args(win, dest, root))
        check("archive: exit 0 on a complete window", rc == 0, out[-800:])
        check("archive: the live window is unchanged after the copy",
              hashes([win / rel for rel in mod.archive_inventory()]) == live_before)

        # every window file is copied byte-identically
        inv = mod.archive_inventory()
        same = [rel for rel in inv
                if (dest / "window" / rel).is_file()
                and mod.sha256_file(dest / "window" / rel) == mod.sha256_file(win / rel)]
        check("archive: all 159 window files are byte-identical copies", len(same) == len(inv),
              f"{len(same)}/{len(inv)}")

        # the manifest verifies, and covers every copied file
        check("archive: verify_archive reports no problems", mod.verify_archive(dest) == [],
              mod.verify_archive(dest)[:3])
        manifest = [ln.split("  ", 1)[1] for ln in
                    (dest / "MANIFEST.sha256").read_text().splitlines() if ln.strip()]
        check("archive: one manifest line per archived file, no duplicates",
              len(manifest) == len(set(manifest)), (len(manifest), len(set(manifest))))
        check("archive: the manifest lists the 159 window copies",
              sum(1 for m in manifest if m.startswith("window/")) == len(inv),
              sum(1 for m in manifest if m.startswith("window/")))

        # repointed records: paths resolve inside the archive, digests and indices unchanged
        bad = []
        for key in mod.KEYS:
            p = dest / "records-repointed" / key / f"{key}-tg120k.json"
            live = json.loads((win / f"records/gate/{key}/{key}-tg120k.json").read_text())
            rep = json.loads(p.read_text())
            if rep["elog"] == live["elog"] or rep["hlog"] == live["hlog"]:
                bad.append(f"{key}: paths not repointed")
            elif not Path(rep["elog"]).is_file() or not Path(rep["hlog"]).is_file():
                bad.append(f"{key}: repointed path does not resolve")
            elif not str(rep["elog"]).startswith(str(dest)):
                bad.append(f"{key}: elog not inside the archive")
            elif rep["sha256"] != live["sha256"]:
                bad.append(f"{key}: sha changed")
            elif [r["index"] for r in rep["requests"]] != [0, 1]:
                bad.append(f"{key}: indices changed")
            elif [r["response_sha256"] for r in rep["requests"]] != \
                    [r["response_sha256"] for r in live["requests"]]:
                bad.append(f"{key}: request digests changed")
        check("archive: 12 repointed records, paths inside the archive, digests unchanged",
              not bad, bad[:4])

        # pristine records stay byte-identical to the live ones
        pristine_ok = all(
            mod.sha256_file(dest / "window" / f"records/gate/{k}/{k}-tg120k.json")
            == mod.sha256_file(win / f"records/gate/{k}/{k}-tg120k.json") for k in mod.KEYS)
        check("archive: pristine record copies keep the live absolute paths", pristine_ok)

        helpers = sorted((dest / "helper-logs").glob("*.log"))
        check("archive: 12 helper logs copied", len(helpers) == 12, len(helpers))
        check("archive: README and VERIFIED.json written",
              (dest / "README.md").is_file() and (dest / "VERIFIED.json").is_file())
        readme = (dest / "README.md").read_text()
        check("archive: README names the frozen n=2 commit", mod.N2_COMMIT_SHORT in readme)
        check("archive: README says the boot sidecars cannot be restored",
              "cannot be restored" in readme and "never committed" in readme)
        check("archive: README says the sidecars are permanently lost",
              "permanently lost" in readme)
        check("archive: README states the /home dump is not part of the archive",
              "/home" in readme and "NOT part of this archive" in readme)
        meta = json.loads((dest / "VERIFIED.json").read_text())
        check("archive: VERIFIED.json records the manifest digest",
              meta["manifest_sha256"] == mod.sha256_file(dest / "MANIFEST.sha256"))

        # a second archive into the same non-empty directory is refused
        rc2, out2 = run(archive_args(win, dest, root))
        check("archive: refuses a non-empty destination", rc2 == 2, (rc2, out2[-200:]))


# --------------------------------------------------------------------- 4. archive refusals
def test_archive_refusals():
    cases = {
        "a leg is missing": dict(missing_leg="F2-L4"),
        "a leg's rc is non-zero": dict(bad_rc="F1-L3"),
        "a leg's metrics read failed": dict(metrics_bad="B0-L2"),
        "the ledger is not 19 lines": dict(ledger_lines=15),
        "the summary is the stale n=2 table": dict(stale_summary=True),
        "the run log has no completion line": dict(runlog_complete=False),
    }
    for name, kwargs in cases.items():
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
            root = Path(td)
            win = build_window(root, **kwargs)
            dest = root / "archive-out"
            rc, out = run(archive_args(win, dest, root))
            check(f"archive refuses when {name}", rc in (2, 3), (rc, out[-300:]))
            check(f"archive refuses when {name}: nothing copied", not dest.exists())

    # a runner that names this window must block the archive
    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
        root = Path(td)
        win = build_window(root)
        fake = root / "gate_legs.sh"
        fake.write_text("while :; do sleep 1; done\n")
        proc = subprocess.Popen(["bash", str(fake), str(win)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                start_new_session=True)
        try:
            dest = root / "archive-out"
            rc, out = run(archive_args(win, dest, root))
            check("archive refuses while a runner names this window", rc == 2, (rc, out[-300:]))
            check("archive refuses while a runner is alive: nothing copied", not dest.exists())
            check("archive refusal names the live pid", str(proc.pid) in out, out[:400])
        finally:
            # targeted teardown of our own child process group, never a pattern kill
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            proc.wait(timeout=10)

        # an explicit pid that no longer exists must not block
        rc, out = run(archive_args(win, root / "archive-ok", root,
                                   ["--runner-pid", "999999"]))
        check("archive proceeds when the named runner pid is gone", rc == 0, out[-300:])


# --------------------------------------------------------------------- 5. restore
def git(repo, *args, check_rc=True):
    r = subprocess.run(["git", "-C", str(repo)] + list(args), capture_output=True, text=True)
    if check_rc and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr}")
    return r


def make_verified_archive(dest: Path, payload: Path, window: Path | None = None,
                          n2_commit: str | None = None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(payload, dest / payload.name)
    digest = mod.sha256_file(dest / payload.name)
    manifest = f"{digest}  {payload.name}\n"
    (dest / "MANIFEST.sha256").write_text(manifest)
    meta = {"manifest_sha256": mod.sha256_bytes(manifest.encode())}
    if window is not None:
        meta["window"] = str(window)
    if n2_commit is not None:
        meta["n2_commit"] = n2_commit
    (dest / "VERIFIED.json").write_text(json.dumps(meta))


def test_restore():
    paths = mod.allow_list(REPO, None, mod.N2_COMMIT)
    check("restore fixture: the allow-list has 57 paths", len(paths) == 57, len(paths))

    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
        root = Path(td)
        repo = root / "fixture-repo"
        repo.mkdir()
        git(repo, "init", "-q")
        # A base commit FIRST, so the n=2 commit is an ordinary commit that introduces exactly
        # the 57 paths - the same shape as the real repository, where 7fcf722a4a is not a root
        # commit. (On a root commit, "introduced by" would include every file in the tree.)
        (repo / "unrelated.txt").write_text("unrelated original\n")
        (repo / "base.txt").write_text("base\n")
        git(repo, "add", "-A")
        git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "base")
        for rel in paths:
            p = repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("n2 original\n")
        git(repo, "add", "-A")
        git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "n2")
        commit = git(repo, "rev-parse", "HEAD").stdout.strip()
        fixture_paths = mod.allow_list(repo, None, commit)
        check("restore fixture: the fixture commit introduces exactly the 57 paths",
              fixture_paths == paths, (len(fixture_paths), len(paths)))

        # the n=4 run overwrote the 57, and something else was modified but not committed
        for rel in paths:
            (repo / rel).write_text("n4 overwrite\n")
        (repo / "unrelated.txt").write_text("unrelated modified by someone else\n")

        payload = root / "payload.txt"
        payload.write_text("archived\n")
        archive = root / "archive"
        # the window this fixture's paths belong to: a real directory inside the repo's out tree,
        # which is what a restore now demands before it will check liveness against it.
        win_dir = repo / "bench/fault-va/out/divergence-withinboot-20261203"
        check("restore fixture: the fixture window directory exists", win_dir.is_dir(), win_dir)

        # (a) no archive at all -> refuse
        rc, out = run(["--restore-originals", "--archive-dir", str(archive), "--repo", str(repo),
                       "--n2-commit", commit])
        check("restore refuses when no verified archive exists", rc == 2, (rc, out[-300:]))

        # (b) archive present but its manifest was tampered with -> refuse
        make_verified_archive(archive, payload, win_dir)
        (archive / "MANIFEST.sha256").write_text("0" * 64 + "  payload.txt\n")
        rc, out = run(["--restore-originals", "--archive-dir", str(archive), "--repo", str(repo),
                       "--n2-commit", commit])
        check("restore refuses a tampered manifest", rc == 2, (rc, out[-300:]))
        check("restore refusal names the digest problem", "MANIFEST" in out or "digest" in out,
              out[-300:])

        # (c) a good archive but a mismatched allow-list -> exit 3, nothing restored
        make_verified_archive(archive, payload, win_dir)
        bad = root / "bad-list.txt"
        bad.write_text("only/one/path\n")
        rc, out = run(["--restore-originals", "--archive-dir", str(archive), "--repo", str(repo),
                       "--n2-commit", commit, "--allow-list-file", str(bad)])
        check("restore refuses a mismatched allow-list with exit 3", rc == 3, (rc, out[-300:]))
        check("restore with a bad allow-list restored nothing",
              (repo / paths[0]).read_text() == "n4 overwrite\n")

        # (d) dry run: prints the plan, changes nothing. It must first prove no runner is live.
        rc, out = run(["--restore-originals", "--archive-dir", str(archive), "--repo", str(repo),
                       "--n2-commit", commit])
        check("restore dry run exits 0", rc == 0, (rc, out[-300:]))
        check("restore dry run says nothing was changed", "DRY RUN" in out, out[-200:])
        check("restore dry run restored nothing",
              (repo / paths[0]).read_text() == "n4 overwrite\n")
        check("restore dry run reports the liveness check", "liveness: no runner is active" in out,
              out[-300:])

        # (e) --apply: exactly the 57 paths go back, the unrelated modification is untouched
        rc, out = run(["--restore-originals", "--archive-dir", str(archive), "--repo", str(repo),
                       "--n2-commit", commit, "--apply"])
        check("restore --apply exits 0", rc == 0, (rc, out[-400:]))
        restored = [rel for rel in paths if (repo / rel).read_text() == "n2 original\n"]
        check("restore --apply restored all 57 allow-list paths", len(restored) == 57,
              f"{len(restored)}/57")
        check("restore --apply left the unrelated modification alone",
              (repo / "unrelated.txt").read_text() == "unrelated modified by someone else\n",
              (repo / "unrelated.txt").read_text())
        status = git(repo, "status", "--porcelain", "--", *paths).stdout.strip()
        check("restore --apply leaves the 57 paths clean against the commit", status == "", status[:300])
        all_status = [ln for ln in git(repo, "status", "--porcelain").stdout.splitlines() if ln.strip()]
        check("restore --apply touches nothing outside the allow-list",
              all_status == [" M unrelated.txt"], all_status[:5])


# --------------------------------------------------------------------- 7. restore liveness
def make_liveness_repo(root: Path, paths):
    """A fixture repository shaped like the real one: base commit, then the 57 n=2 paths."""
    repo = root / "liveness-repo"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "base.txt").write_text("base\n")
    git(repo, "add", "-A")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "base")
    for rel in paths:
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("n2 original\n")
    git(repo, "add", "-A")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "n2")
    commit = git(repo, "rev-parse", "HEAD").stdout.strip()
    for rel in paths:                       # the n=4 run overwrote them, uncommitted
        (repo / rel).write_text("n4 overwrite\n")
    return repo, commit


def fake_runner(repo: Path, win_dir: Path, relative: bool = True, name: str = "gate_legs.sh"):
    """A live process that looks exactly like the real runner to a liveness check.

    Launched the way gate_legs.sh really is: a RELATIVE path, with the repository root as cwd.
    That is the case a substring test on the absolute window path would miss.
    """
    script = win_dir / name
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("while :; do sleep 1; done\n")
    argv = ["bash", str(script.relative_to(repo)) if relative else str(script)]
    proc = subprocess.Popen(argv, cwd=str(repo), stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True)
    # wait until /proc/<pid>/cwd is readable, so the path resolution is deterministic
    for _ in range(200):
        if Path(f"/proc/{proc.pid}/cwd").exists():
            try:
                os.readlink(f"/proc/{proc.pid}/cwd")
                break
            except OSError:
                pass
        time.sleep(0.01)
    return proc


def stop(proc):
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def snap(paths, repo):
    return {rel: mod.sha256_file(repo / rel) for rel in paths}


def test_restore_liveness():
    paths = mod.allow_list(REPO, None, mod.N2_COMMIT)

    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
        root = Path(td)
        repo, commit = make_liveness_repo(root, paths)
        win_dir = repo / "bench/fault-va/out/divergence-withinboot-20261203"
        win_dir.mkdir(parents=True, exist_ok=True)
        payload = root / "payload.txt"
        payload.write_text("archived\n")
        archive = root / "archive"
        make_verified_archive(archive, payload, win_dir)

        base_args = ["--restore-originals", "--archive-dir", str(archive), "--repo", str(repo),
                     "--n2-commit", commit]
        before = snap(paths, repo)

        # ---- an ACTIVE runner naming this window must refuse BOTH paths, and write nothing.
        proc = fake_runner(repo, win_dir)
        try:
            rc, out = run(base_args)
            check("restore liveness: DRY RUN refuses while a runner is active (exit 2)", rc == 2,
                  (rc, out[-400:]))
            check("restore liveness: the dry-run refusal names the live pid", str(proc.pid) in out,
                  out[-400:])
            check("restore liveness: the dry-run refusal says nothing was restored",
                  "nothing was restored" in out, out[-300:])

            rc, out = run(base_args + ["--apply"])
            check("restore liveness: --apply refuses while a runner is active (exit 2)", rc == 2,
                  (rc, out[-400:]))
            check("restore liveness: --apply wrote nothing at all", snap(paths, repo) == before,
                  [k for k in before if before[k] != snap(paths, repo).get(k)][:4])
            check("restore liveness: --apply left every path reading the n=4 overwrite",
                  all((repo / p).read_text() == "n4 overwrite\n" for p in paths))
            check("restore liveness: --apply did not run git restore",
                  "restored 57 paths" not in out, out[-200:])

            # an explicit --runner-pid must also be honoured
            other = fake_runner(repo, root / "elsewhere", relative=False)
            try:
                rc, out = run(base_args + ["--runner-pid", str(other.pid)])
                check("restore liveness: an explicit --runner-pid is honoured", rc == 2,
                      (rc, out[-300:]))
                check("restore liveness: the explicit pid appears in the refusal",
                      str(other.pid) in out, out[-300:])
            finally:
                stop(other)
        finally:
            stop(proc)

        # ---- a same-named runner for a DIFFERENT window must NOT block: the check is path-exact.
        other_win = repo / "bench/fault-va/out/divergence-withinboot-20261203-copy"
        other_win.mkdir(parents=True, exist_ok=True)
        impostor = fake_runner(repo, other_win)
        try:
            rc, out = run(base_args)
            check("restore liveness: a same-named runner in another window does not block",
                  rc == 0, (rc, out[-400:]))
            check("restore liveness: ... and it still reports a liveness check",
                  "liveness: no runner is active" in out, out[-300:])
        finally:
            stop(impostor)

        # ---- metadata that cannot name a window must refuse: a guard needs a real target.
        for label, meta_window in (
            ("no window in VERIFIED.json", None),
            ("a window outside the repo's out tree", str(root / "somewhere-else")),
            ("a relative window path", "bench/fault-va/out/divergence-withinboot-20261203"),
            ("a window path containing '..'", str(win_dir) + "/../../.."),
        ):
            broken = root / f"archive-{abs(hash(label))}"
            if meta_window is None:
                make_verified_archive(broken, payload)
            else:
                make_verified_archive(broken, payload, Path(meta_window))
            rc, out = run(["--restore-originals", "--archive-dir", str(broken), "--repo", str(repo),
                           "--n2-commit", commit, "--apply"])
            check(f"restore liveness: refuses {label} (exit 2)", rc == 2, (rc, out[-300:]))
            check(f"restore liveness: refuses {label} and writes nothing",
                  snap(paths, repo) == before, label)

        # ---- a --window that disagrees with the archive is refused, not silently preferred.
        rc, out = run(base_args + ["--window", str(other_win)])
        check("restore liveness: refuses a --window that disagrees with the archive", rc == 2,
              (rc, out[-300:]))
        check("restore liveness: the disagreement refusal says which two paths differ",
              "refusing to guess" in out, out[-300:])

        # ---- idle: both paths now succeed, and exactly the 57 come back.
        rc, out = run(base_args)
        check("restore liveness: idle fixture dry run succeeds (exit 0)", rc == 0, (rc, out[-300:]))
        check("restore liveness: idle dry run restored nothing", snap(paths, repo) == before)

        rc, out = run(base_args + ["--apply"])
        check("restore liveness: idle fixture --apply succeeds (exit 0)", rc == 0, (rc, out[-400:]))
        restored = [p for p in paths if (repo / p).read_text() == "n2 original\n"]
        check("restore liveness: idle --apply restored all 57 paths", len(restored) == 57,
              f"{len(restored)}/57")

# ------------------------------------------------------- 7b. detached writers (fd scan)
def fake_detached_writer(root: Path, target: Path, mode: str) -> subprocess.Popen:
    """A writer shaped like the sampler or the launcher: no runner name in argv, opened file.

    It deliberately names neither the window nor any of the orchestrators, so the argv pass
    cannot see it - which is exactly the case the fd scan exists for.
    """
    script = root / f"detached_writer_{mode}.py"
    script.write_text(
        "import sys, time\n"
        "f = open(sys.argv[1], sys.argv[2])\n"
        "if sys.argv[2] != 'r':\n"
        "    f.write('x')\n"
        "    f.flush()\n"
        "time.sleep(300)\n")
    proc = subprocess.Popen([PY, str(script), str(target), mode],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
    # wait until the descriptor is really open, so the scan is deterministic
    for _ in range(400):
        try:
            if any(True for fd in os.listdir(f"/proc/{proc.pid}/fd")
                   if _fd_target(proc.pid, fd) == str(target.resolve())):
                break
        except OSError:
            pass
        time.sleep(0.01)
    return proc

def _fd_target(pid, fd):
    try:
        return os.readlink(f"/proc/{pid}/fd/{fd}")
    except OSError:
        return None

def test_detached_writers():
    """The writers that name no window path: only an fd scan can see them."""
    paths = mod.allow_list(REPO, None, mod.N2_COMMIT)

    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
        root = Path(td)
        repo, commit = make_liveness_repo(root, paths)
        win_dir = repo / "bench/fault-va/out/divergence-withinboot-20261203"
        win_dir.mkdir(parents=True, exist_ok=True)
        # inside the window but NOT one of the 57 restore paths: the scan must find the fd while
        # the restore's snapshot of the 57 stays untouched.
        live_file = win_dir / "scratch" / "writer.jsonl"
        live_file.parent.mkdir(parents=True, exist_ok=True)
        live_file.write_text('{"rss":1}\n')

        payload = root / "payload.txt"
        payload.write_text("archived\n")
        archive = root / "archive"
        make_verified_archive(archive, payload, win_dir, n2_commit=commit)
        base_args = ["--restore-originals", "--archive-dir", str(archive), "--repo", str(repo),
                     "--n2-commit", commit]
        before = snap(paths, repo)

        # (a) an APPEND writer into the window, naming no window path: must refuse both paths
        w = fake_detached_writer(root, live_file, "a")
        try:
            rc, out = run(base_args)
            check("detached writer: dry run refuses an append fd inside the window (exit 2)",
                  rc == 2, (rc, out[-400:]))
            check("detached writer: the refusal names the pid", str(w.pid) in out, out[-400:])
            check("detached writer: the refusal shows the fd it found", "fd " in out, out[-400:])
            rc, out = run(base_args + ["--apply"])
            check("detached writer: --apply refuses too (exit 2)", rc == 2, (rc, out[-400:]))
            check("detached writer: --apply wrote nothing", snap(paths, repo) == before)
            check("detached writer: --apply did not run git restore",
                  "restored 57 paths" not in out, out[-200:])
        finally:
            stop(w)

        # (b) a WRITE writer whose fd points outside the window must NOT block
        elsewhere = root / "not-the-window.jsonl"
        elsewhere.write_text("")
        w = fake_detached_writer(root, elsewhere, "a")
        try:
            rc, out = run(base_args)
            check("detached writer: a write fd outside the window does not block (exit 0)",
                  rc == 0, (rc, out[-400:]))
            check("detached writer: ... and the liveness line still reports a check",
                  "liveness: no runner is active" in out, out[-300:])
        finally:
            stop(w)

        # (c) a READ-only fd into the window must NOT block: --archive reads it for a living
        w = fake_detached_writer(root, live_file, "r")
        try:
            rc, out = run(base_args)
            check("detached writer: a read-only fd inside the window does not block (exit 0)",
                  rc == 0, (rc, out[-400:]))
        finally:
            stop(w)

        # (d) the archive path is guarded the same way
        w = fake_detached_writer(root, live_file, "a")
        try:
            dest = root / "archive-blocked"
            rc, out = run(archive_args(win_dir, dest, root))
            check("detached writer: --archive also refuses (exit 2)", rc == 2, (rc, out[-400:]))
            check("detached writer: --archive copied nothing", not dest.exists())
        finally:
            stop(w)

# ------------------------------------------------- 7c. the allow-list is bound to the window
def test_allow_list_bound_to_window():
    """A genuine archive of a DIFFERENT window must not gate this window's restore."""
    paths = mod.allow_list(REPO, None, mod.N2_COMMIT)

    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
        root = Path(td)
        repo, commit = make_liveness_repo(root, paths)
        this_win = repo / "bench/fault-va/out/divergence-withinboot-20261203"
        other_win = repo / "bench/fault-va/out/divergence-withinboot-20261203-other"
        this_win.mkdir(parents=True, exist_ok=True)
        other_win.mkdir(parents=True, exist_ok=True)

        payload = root / "payload.txt"
        payload.write_text("archived\n")
        before = snap(paths, repo)

        # the archive is intact and its window is real and idle - only the paths are the other
        # window's. Every other gate passes; this one must not.
        archive = root / "archive-of-other-window"
        make_verified_archive(archive, payload, other_win, n2_commit=commit)
        rc, out = run(["--restore-originals", "--archive-dir", str(archive), "--repo", str(repo),
                       "--n2-commit", commit, "--apply"])
        check("window binding: an archive of another window refuses (exit 2)", rc == 2,
              (rc, out[-400:]))
        check("window binding: the refusal says the paths are outside the window",
              "outside the archive's window" in out, out[-400:])
        check("window binding: nothing was restored", snap(paths, repo) == before)
        check("window binding: git restore never ran", "restored 57 paths" not in out, out[-200:])

        # the same archive pointed at its OWN window's paths would pass - proven by the fact that
        # the correct archive does.
        good = root / "archive-of-this-window"
        make_verified_archive(good, payload, this_win, n2_commit=commit)
        rc, out = run(["--restore-originals", "--archive-dir", str(good), "--repo", str(repo),
                       "--n2-commit", commit])
        check("window binding: the matching archive passes (exit 0)", rc == 0, (rc, out[-400:]))
        check("window binding: it reports the binding check",
              "all 57 paths are inside the archived window" in out, out[-300:])

# ------------------------------------------------------ 7d. the n2 commit cross-check
def test_n2_commit_crosscheck():
    paths = mod.allow_list(REPO, None, mod.N2_COMMIT)

    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
        root = Path(td)
        repo, commit = make_liveness_repo(root, paths)
        win_dir = repo / "bench/fault-va/out/divergence-withinboot-20261203"
        win_dir.mkdir(parents=True, exist_ok=True)
        payload = root / "payload.txt"
        payload.write_text("archived\n")
        before = snap(paths, repo)

        # (a) disagreement -> refuse, write nothing
        archive = root / "archive-wrong-commit"
        make_verified_archive(archive, payload, win_dir, n2_commit="0" * 40)
        rc, out = run(["--restore-originals", "--archive-dir", str(archive), "--repo", str(repo),
                       "--n2-commit", commit, "--apply"])
        check("n2 commit: a disagreeing archive refuses (exit 2)", rc == 2, (rc, out[-400:]))
        check("n2 commit: the refusal names both commits",
              "0" * 40 in out and commit[:12] in out, out[-400:])
        check("n2 commit: nothing was restored", snap(paths, repo) == before)

        # (b) archive records none -> proceed, and say the check was not possible
        archive = root / "archive-no-commit"
        make_verified_archive(archive, payload, win_dir)
        rc, out = run(["--restore-originals", "--archive-dir", str(archive), "--repo", str(repo),
                       "--n2-commit", commit])
        check("n2 commit: an archive without one still proceeds (exit 0)", rc == 0,
              (rc, out[-400:]))
        check("n2 commit: the summary states the check was not possible",
              "the --n2-commit check was not possible" in out, out[-400:])

        # (c) agreement -> proceed and say so
        archive = root / "archive-right-commit"
        make_verified_archive(archive, payload, win_dir, n2_commit=commit)
        rc, out = run(["--restore-originals", "--archive-dir", str(archive), "--repo", str(repo),
                       "--n2-commit", commit])
        check("n2 commit: an agreeing archive proceeds (exit 0)", rc == 0, (rc, out[-300:]))
        check("n2 commit: the summary says they agree",
              "archive and --n2-commit agree" in out, out[-300:])

# --------------------------------------------------------------------- 6. old helper logs
def test_old_helper_logs():
    """The six n=2 helper logs are preserved when they still exist."""
    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
        root = Path(td)
        repo = root / "repo"
        win = repo / "bench/fault-va/out/win"
        win.mkdir(parents=True)
        kept = root / "old-helper-logs"
        kept.mkdir()
        for key in mod.N2_KEYS:
            h = kept / f"{key}-old-helper.log"
            h.write_text("old helper\n")
            rec_dir = win / "records/gate" / key
            rec_dir.mkdir(parents=True)
            (rec_dir / f"{key}-tg120k.json").write_text(json.dumps({"arm": key, "hlog": str(h)}))
        git(repo, "init", "-q")
        git(repo, "add", "-A")
        git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "n2")
        commit = git(repo, "rev-parse", "HEAD").stdout.strip()

        found = mod.n2_helper_logs(repo, win, commit)
        check("old helper logs: the committed records name all six", len(found) == 6, len(found))
        check("old helper logs: only existing files are returned", all(p.is_file() for p in found))

        # a record whose helper log is gone contributes nothing, and does not raise
        (kept / f"{mod.N2_KEYS[0]}-old-helper.log").unlink()
        found2 = mod.n2_helper_logs(repo, win, commit)
        check("old helper logs: a missing one is skipped, not fatal", len(found2) == 5, len(found2))


def main() -> int:
    test_allow_list()
    test_verify_is_read_only()
    test_archive_fixture()
    test_archive_refusals()
    test_restore()
    test_restore_liveness()
    test_detached_writers()
    test_allow_list_bound_to_window()
    test_n2_commit_crosscheck()
    test_old_helper_logs()
    print()
    if FAILS:
        print(f"FAILED {len(FAILS)}: {FAILS}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())