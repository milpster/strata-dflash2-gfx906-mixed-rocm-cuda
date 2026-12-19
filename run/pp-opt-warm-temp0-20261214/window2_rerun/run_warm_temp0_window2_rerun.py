from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path("/mnt/srcds/Strata")
OUT = ROOT / "run/pp-opt-warm-temp0-20261214/window2_rerun"
FROZEN = ROOT / "run/pp-opt-isolated-20261212"
LAUNCHER = ROOT / "launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh"
STOP_ALL = ROOT / "stop-all.sh"
ENGINE = Path("/mnt/srcds/Strata-wt-stack-s123-r2/build-stage-bin/rpcw-hip/strata")
ENGINE_SHA = "d995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2"
PROD_ENGINE = ROOT / "run/candidate-pin-20261210-elide-devbuf/rpcw-hip/strata"
PROD_ENGINE_SHA = "54af717a24a0353758252c25ff43c5555fff05c26062f84daae73875f8cd8126"
ROCBLAS = Path("/home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1")
ROCBLAS_SHA = "2689620a99fa1ceafe7e5acbeb9e628ba6e366f64b71210a45e56143b84c9aab"
HEALTH = "http://127.0.0.1:8009/health"
MODEL = "swift-1.5-ud-iq3xxs-managed"
FROZEN_PAYLOAD_SHA = "1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581"
FROZEN_TOKEN_SHA = "2e24229a3f20a8d54b9e3183958675b7fbf20a38180929e3ec96323e4fd9154b"
FROZEN_TOKEN_COUNT = 699
LEG_NAMES = ("warmup", "warm_repeat_1", "warm_repeat_2")
PROMPT_RE = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read")
TOKEN_RE = re.compile(r"^T(?: \d+)? (\d+)$", re.M)
RETRY_MARKERS_CI = ("non-finite", "retry")
RETRY_MARKERS_CS = ("NaN", "-nan")

_spec = importlib.util.spec_from_file_location("phw", FROZEN / "phase0_window.py")
phw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(phw)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url: str, timeout: float = 5.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except Exception as e:
        return None, str(e)


def http_post_chat(msgs: list, max_tokens: int, timeout: float = 1800.0):
    body = json.dumps({
        "model": MODEL, "messages": msgs, "max_tokens": max_tokens,
        "temperature": 0.0, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8009/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode()), "", round(time.time() - t0, 2)
    except urllib.error.HTTPError as e:
        return e.code, "", e.read().decode()[-2000:], round(time.time() - t0, 2)
    except Exception as e:
        return None, "", str(e)[-2000:], round(time.time() - t0, 2)


def engine_pid(expected: Path = ENGINE) -> int | None:
    for d in Path("/proc").glob("[0-9]*"):
        try:
            if Path(os.readlink(d / "exe")).resolve() == expected.resolve():
                return int(d.name)
        except OSError:
            continue
    return None


def proc_sha_and_ticks(pid: int) -> dict:
    exe = Path(os.readlink(f"/proc/{pid}/exe")).resolve()
    with open(f"/proc/{pid}/stat", "rb") as f:
        stat = f.read().decode(errors="replace")
    ticks = stat.rsplit(")", 1)[1].split()[19]
    return {"pid": pid, "exe": str(exe), "sha256": sha256_file(exe), "stat_start_ticks": int(ticks)}


def proc_mem(pid: int) -> dict:
    out = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(("VmHWM", "VmRSS")):
            k, v = line.split(":")
            out[k] = v.strip()
    return out


def host_mem() -> dict:
    mi = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":")
        mi[k] = int(v.strip().split()[0])
    return {"MemAvailable_mib": mi.get("MemAvailable", 0) // 1024,
            "SwapUsed_mib": max(0, mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) // 1024}


def vram_snapshot() -> dict:
    cards = {}
    try:
        for d in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
            dev = d.parent.name
            entry = {}
            for kind, fname in (("used", "mem_info_vram_used"), ("total", "mem_info_vram_total")):
                try:
                    entry[kind] = int((d / fname).read_text().strip())
                except OSError:
                    entry[kind] = None
            if entry["used"] is not None or entry["total"] is not None:
                cards[dev] = entry
        return {"tool": "sysfs-mem_info_vram", "cards": cards}
    except Exception as e:
        return {"tool": "sysfs-mem_info_vram", "error": str(e)[-200:]}


def engine_log_clean_text(rng: tuple[int, int]) -> str:
    log_path = OUT / "logs/engine.log"
    with open(log_path, "rb") as f:
        f.seek(rng[0])
        raw = f.read(rng[1] - rng[0])
    return raw.replace(b"\x00", b"").decode(errors="replace")


def wait_health(deadline_s: float) -> tuple[bool, str]:
    t_end = time.time() + deadline_s
    last = ""
    while time.time() < t_end:
        st, body = http_get(HEALTH)
        if st == 200 and isinstance(body, dict) and body.get("loaded"):
            return True, "ok"
        last = f"status={st} body={str(body)[:120]}"
        time.sleep(5)
    return False, f"timeout: {last}"


def prepare() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    (OUT / "records").mkdir(exist_ok=True)
    serve_dst = OUT / "serve"
    if not serve_dst.exists():
        shutil.copytree(FROZEN / "serve", serve_dst, symlinks=True)
        log(f"copied hooked server tree -> {serve_dst}")
    cfg = json.loads((FROZEN / "runs/part3b_b_scan_policy_off_2_retry/window-config.json").read_text())
    drop_next = {"--conversation-cache-dir", "--conversation-cache-disk-mib",
                 "--conversation-cache-disk-ram-mib", "--conversation-cache-disk-idle-save",
                 "--conversation-cache-ram-mib", "--conversation-cache-evict-page-cache",
                 "--conversation-cache-min-tokens", "--conversation-cache-park-gain"}
    args, skip = [], False
    for a in cfg["args"]:
        if skip:
            skip = False
            continue
        if a in drop_next:
            skip = a not in ("--conversation-cache-disk-idle-save",
                             "--conversation-cache-evict-page-cache")
            continue
        if a == "--conversation-cache-mib":
            skip = True
            args += ["--conversation-cache-mib", "0"]
            continue
        if a in ("--dflash", "--dflash-block", "--suffix-draft"):
            skip = True
            continue
        args.append(a)
    args += ["--prompt-cache", "0"]
    cfg["args"] = args
    cfg["log"] = str(OUT / "logs/engine.log")
    (OUT / "window-config.json").write_text(json.dumps(cfg, indent=1))
    (OUT / "tokens.txt").touch()
    assert sha256_file(ENGINE) == ENGINE_SHA, "window engine sha mismatch"
    assert sha256_file(ROCBLAS) == ROCBLAS_SHA, "custom rocblas sha mismatch"
    log(f"prepared: args now {len(args)} tokens; --prompt-cache 0 set; caches stripped")


def boot() -> None:
    ok, why = wait_health(5)
    if ok:
        log("REFUSING: something already serves :8009 before the window boot")
        sys.exit(2)
    env = {**os.environ,
           "STRATA_PROD_BIN": str(ENGINE.parents[1]),
           "STRATA_PROD_CONFIG": str(OUT / "window-config.json"),
           "STRATA_PROD_WORK": str(OUT),
           "STRATA_LOG_TOKENS": str(OUT / "tokens.txt"),
           "STRATA_DISK_BEST_TRACE": "1"}
    cmd = (f"setsid nohup {LAUNCHER} > {OUT / 'logs/boot-window.log'} 2>&1 & echo $!")
    subprocess.run(["bash", "-c", cmd], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                   env=env, cwd=str(ROOT), start_new_session=True)
    log("launcher started (no pid capture: pipe-hang fix)")
    ok, why = wait_health(900)
    if not ok:
        log(f"BOOT FAILED: {why}")
        subprocess.run(["bash", "-c", f"{STOP_ALL}"], capture_output=True, text=True)
        sys.exit(3)
    pid = engine_pid()
    if pid is None:
        log("BOOT FAILED: engine pid not found")
        sys.exit(3)
    info = proc_sha_and_ticks(pid)
    envr = {}
    with open(f"/proc/{pid}/environ", "rb") as f:
        for kv in f.read().split(b"\x00"):
            if b"=" in kv:
                k, v = kv.split(b"=", 1)
                envr[k.decode()] = v.decode()
    with open(f"/proc/{pid}/maps") as f:
        maps = f.read()
    identity = {
        "engine": info, "env": {k: envr.get(k) for k in
                                ("STRATA_POOL_SCAN_RESIST", "STRATA_PREFILL_ATOMICS",
                                 "STRATA_VERIFY_PROFILE", "HSA_OVERRIDE_GFX_VERSION",
                                 "LD_LIBRARY_PATH", "STRATA_LOG_TOKENS",
                                 "STRATA_DISK_BEST_TRACE", "STRATA_LOOP_PLAN_AUDIT")},
        "rocblas_mapped": str(ROCBLAS.parent) in maps,
        "rocblas_sha256": sha256_file(ROCBLAS),
        "server_cmdline": Path(f"/proc/{server_pid()}/cmdline").read_text().replace("\x00", " ") if server_pid() else None,
    }
    problems = []
    if info["sha256"] != ENGINE_SHA:
        problems.append(f"engine sha {info['sha256']}")
    if envr.get("STRATA_POOL_SCAN_RESIST") != "0":
        problems.append("STRATA_POOL_SCAN_RESIST != 0")
    if envr.get("STRATA_PREFILL_ATOMICS") != "not_allowed":
        problems.append("STRATA_PREFILL_ATOMICS != not_allowed")
    if envr.get("HSA_OVERRIDE_GFX_VERSION") != "9.0.6":
        problems.append("HSA_OVERRIDE_GFX_VERSION != 9.0.6")
    if envr.get("STRATA_VERIFY_PROFILE"):
        problems.append("STRATA_VERIFY_PROFILE set")
    if envr.get("LD_LIBRARY_PATH") != "/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib":
        problems.append(f"LD_LIBRARY_PATH {envr.get('LD_LIBRARY_PATH')}")
    if not envr.get("STRATA_LOG_TOKENS"):
        problems.append("STRATA_LOG_TOKENS missing")
    if not identity["rocblas_mapped"]:
        problems.append("custom rocblas not mapped")
    st, body = http_get(HEALTH)
    identity["health"] = {"status": st, "body": body}
    identity["problems"] = problems
    (OUT / "records/boot_identity.json").write_text(json.dumps(identity, indent=1))
    tail = subprocess.run(["bash", "-c", f"tail -c 200000 {OUT / 'logs/engine.log'} | tr -d '\\0' | grep -iE 'loop plan audit|engine started|rocblas' | tail -20"],
                          capture_output=True, text=True).stdout
    (OUT / "records/boot_log_markers.txt").write_text(tail)
    log("boot identity: " + ("; ".join(problems) if problems else "ALL GATES PASS")
        + f" | audit markers captured: {bool(tail.strip())}")
    if problems:
        sys.exit(4)


def server_pid() -> int | None:
    for d in Path("/proc").glob("[0-9]*"):
        try:
            cmd = (d / "cmdline").read_bytes().split(b"\x00")
        except OSError:
            continue
        if any(p.endswith(b"serve/server.py") for p in cmd):
            return int(d.name)
    return None


def newest_server_log() -> Path:
    cands = sorted(ROOT.glob("logs/prod-swift15-*.log"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


def server_log_slice(path: Path, rng: tuple[int, int]) -> str:
    if path is None:
        return ""
    with open(path, "rb") as f:
        f.seek(rng[0])
        raw = f.read(rng[1] - rng[0])
    return raw.replace(b"\x00", b"").decode(errors="replace")


def build_msgs() -> list:
    docs = phw.build_documents(seed=20261208, doc_tokens=160000, small_doc_tokens=80000)
    return [{"role": "user", "content": docs["doc_a"] + phw.Q_A1}]


def run_legs() -> None:
    token_log = OUT / "tokens.txt"
    log_path = OUT / "logs/engine.log"
    msgs = build_msgs()
    payload_sha = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()
    if payload_sha != FROZEN_PAYLOAD_SHA:
        log(f"REFUSING: payload sha {payload_sha} != frozen {FROZEN_PAYLOAD_SHA}")
        sys.exit(2)
    records = []
    try:
        for name in LEG_NAMES:
            pid = engine_pid()
            if pid is None:
                raise RuntimeError(f"engine pid gone before {name}")
            before_proc = proc_sha_and_ticks(pid)
            before_mem, before_host, before_vram = proc_mem(pid), host_mem(), vram_snapshot()
            tok_before = token_log.stat().st_size
            log_before = log_path.stat().st_size
            srv_log = newest_server_log()
            srv_before = srv_log.stat().st_size if srv_log else 0
            log(f"LEG {name} start: pid={pid} tok_offset={tok_before} log_offset={log_before}")
            status, out, err, seconds = http_post_chat(msgs, 3600)
            tok_after = token_log.stat().st_size
            log_after = log_path.stat().st_size
            srv_after = srv_log.stat().st_size if srv_log else 0
            srv_text = server_log_slice(srv_log, (srv_before, srv_after))
            srv_done = [ln for ln in srv_text.splitlines() if "DONE" in ln]
            pid2 = engine_pid()
            after_proc = proc_sha_and_ticks(pid2) if pid2 else None
            after_mem = proc_mem(pid) if pid2 else {}
            try:
                with open(f"/proc/{pid}/clear_refs", "w") as f:
                    f.write("5")
            except OSError:
                pass
            after_host, after_vram = host_mem(), vram_snapshot()
            with open(token_log, "rb") as f:
                f.seek(tok_before)
                sidecar = f.read(tok_after - tok_before).replace(b"\x00", b"").decode(errors="replace")
            ids = [int(m) for m in TOKEN_RE.findall(sidecar)]
            answer = ""
            usage = {}
            finish = None
            if out:
                answer = (out.get("choices") or [{}])[0].get("message", {}).get("content") or ""
                finish = (out.get("choices") or [{}])[0].get("finish_reason")
                usage = out.get("usage") or {}
            cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)) or 0
            leg_text = engine_log_clean_text((log_before, log_after))
            prompts = PROMPT_RE.findall(leg_text)
            done_lines = [ln for ln in leg_text.splitlines() if "DONE" in ln]
            markers = [ln for ln in leg_text.splitlines()
                       if any(m.lower() in ln.lower() for m in RETRY_MARKERS_CI)
                       or any(m in ln for m in RETRY_MARKERS_CS)]
            rec = {
                "leg": name, "engine_pid": pid, "proc_before": before_proc,
                "proc_after": after_proc, "same_process": before_proc["pid"] == (after_proc or {}).get("pid")
                and before_proc["stat_start_ticks"] == (after_proc or {}).get("stat_start_ticks", -1),
                "payload_sha256": payload_sha, "http_status": status, "finish_reason": finish,
                "usage": usage, "prompt_tokens": usage.get("prompt_tokens"),
                "cached_tokens": cached, "completion_tokens": usage.get("completion_tokens"),
                "seconds": seconds, "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
                "token_count": len(ids), "token_ids_sha256": hashlib.sha256(
                    ",".join(map(str, ids)).encode()).hexdigest(),
                "token_log_offsets": [tok_before, tok_after],
                "log_offsets": [log_before, log_after],
                "prompt_lines": prompts, "done_line_count": len(done_lines),
                "done_lines": done_lines[:5], "retry_markers": markers[:10],
                "server_log_path": str(srv_log) if srv_log else None,
                "server_log_offsets": [srv_before, srv_after],
                "server_done_lines": srv_done[:5],
                "mem": {"before": before_mem, "after": after_mem,
                        "host_before": before_host, "host_after": after_host,
                        "vram_before": before_vram, "vram_after": after_vram},
                "http_error": err[-500:],
            }
            records.append(rec)
            (OUT / f"records/leg_{name}.json").write_text(json.dumps(rec, indent=1))
            (OUT / f"records/leg_{name}.engine-log.txt").write_text(leg_text)
            (OUT / f"records/leg_{name}.token-ids.txt").write_text(",".join(map(str, ids)))
            log(f"LEG {name} done: status={status} finish={finish} "
                f"prompt={usage.get('prompt_tokens')} cached={cached} completion={usage.get('completion_tokens')} "
                f"tok/s_prompt={round((usage.get('prompt_tokens') or 0) / seconds, 1)} "
                f"tok/s_decode={round(((usage.get('completion_tokens') or 0) / max(seconds, 0.001)), 1)} "
                f"ids={len(ids)} sha={rec['token_ids_sha256'][:16]} reused_lines={prompts} "
                f"retry_markers={len(markers)} same_proc={rec['same_process']}")
            if name != LEG_NAMES[-1]:
                ok, why = wait_health(180)
                if not ok:
                    raise RuntimeError(f"health lost between legs: {why}")
                time.sleep(10)
    finally:
        log("finally: stopping window stack")
        subprocess.run(["bash", "-c", str(STOP_ALL)])
        restore()

    verdict = judge(records)
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=1))
    log(f"VERDICT warm gate (repeat_1 vs repeat_2): "
        f"{'PASS' if verdict['warm_gate_repeat1_vs_repeat2']['pass'] else 'FAIL'}")
    log(f"VERDICT warmup_vs_repeat1 pass={verdict['warmup_vs_repeat1']['pass']}; "
        f"frozen comparisons: {json.dumps(verdict['vs_frozen_699'])}")


def judge(records: list) -> dict:
    by = {r["leg"]: r for r in records}

    def diff(a: list, b: list):
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return {"first_diff_index": i, "a_token": x, "b_token": y}
        return None

    def cmp(leg_a: str, leg_b: str) -> dict:
        ra, rb = by.get(leg_a), by.get(leg_b)
        if not ra or not rb:
            return {"pass": False, "reason": "missing leg record"}
        ids_a = (OUT / f"records/leg_{leg_a}.token-ids.txt").read_text()
        ids_b = (OUT / f"records/leg_{leg_b}.token-ids.txt").read_text()
        la = [int(x) for x in ids_a.split(",") if x]
        lb = [int(x) for x in ids_b.split(",") if x]
        reused_ok = all(sum(int(p[1]) for p in r["prompt_lines"]) == 0 for r in (ra, rb))
        single = all(len(r["prompt_lines"]) == 1 and r["done_line_count"] <= 1 for r in (ra, rb))
        clean = all(not r["retry_markers"] for r in (ra, rb))
        same = la == lb
        d = None if same else diff(la, lb)
        return {"pass": bool(same and reused_ok and single and clean
                             and ra["same_process"] and rb["same_process"]),
                "counts": [len(la), len(lb)], "byte_identical": same,
                "reused_zero": reused_ok, "single_generation_each": single,
                "no_retry_markers": clean, "same_process": [ra["same_process"], rb["same_process"]],
                "first_difference": d}

    vs_frozen = {}
    for name in LEG_NAMES:
        r = by.get(name)
        if not r:
            vs_frozen[name] = {"match": False, "reason": "missing leg record"}
            continue
        ids_txt = (OUT / f"records/leg_{name}.token-ids.txt").read_text()
        n = len([x for x in ids_txt.split(",") if x])
        vs_frozen[name] = {
            "count_match": n == FROZEN_TOKEN_COUNT,
            "sha_match": r["token_ids_sha256"] == FROZEN_TOKEN_SHA,
            "payload_match": r["payload_sha256"] == FROZEN_PAYLOAD_SHA,
            "count": n, "sha256": r["token_ids_sha256"],
        }
    return {
        "warm_gate_repeat1_vs_repeat2": cmp("warm_repeat_1", "warm_repeat_2"),
        "warmup_vs_repeat1": cmp("warmup", "warm_repeat_1"),
        "vs_frozen_699": vs_frozen,
        "frozen_reference": {"token_ids_sha256": FROZEN_TOKEN_SHA, "token_ids_count": FROZEN_TOKEN_COUNT},
    }


def restore() -> None:
    log("restore: booting production via sanctioned launcher --recover")
    cmd = (f"env -u STRATA_PROD_WORK -u STRATA_LOG_TOKENS -u STRATA_PROD_BIN"
           f" -u STRATA_PROD_CONFIG -u STRATA_DISK_BEST_TRACE"
           f" setsid nohup {LAUNCHER} --recover > {OUT / 'logs/boot-normal.log'} 2>&1 & echo $!")
    subprocess.run(["bash", "-c", cmd], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                   cwd=str(ROOT), start_new_session=True)
    log("restore launcher started (no pid capture: pipe-hang fix)")
    probes = []
    for i in range(5):
        ok, why = wait_health(300)
        probes.append({"i": i, "ok": ok, "why": why, "at": time.strftime("%H:%M:%S")})
        log(f"restore health probe {i + 1}/5: {'OK' if ok else why}")
        if not ok:
            break
        if i < 4:
            time.sleep(30)
    pid = engine_pid(PROD_ENGINE)
    info = proc_sha_and_ticks(pid) if pid else None
    socks = {}
    for s in ("prod-iq3xxs-ud-mixed.sock", "prod-iq3xxs-ud-mixed2.sock"):
        path = ROOT / "run" / s
        connected = False
        if path.exists():
            try:
                c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                c.settimeout(3)
                c.connect(str(path))
                c.close()
                connected = True
            except OSError:
                connected = False
        socks[s] = {"exists": path.exists(), "accepts": connected}
    res = {"health_probes": probes, "engine": info,
           "engine_sha_ok": bool(info and info["sha256"] == PROD_ENGINE_SHA),
           "helper_sockets": socks}
    (OUT / "records/restore.json").write_text(json.dumps(res, indent=1))
    log(f"restore: engine_sha_ok={res['engine_sha_ok']} socks={socks} "
        f"probes_all_ok={all(p['ok'] for p in probes)}")


def cleanup_sess() -> None:
    gone = []
    for p in OUT.rglob("*.sess"):
        p.unlink()
        gone.append(str(p))
    log(f".sess cleanup: {len(gone)} removed")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prepare":
        prepare()
        cleanup_sess()
    elif cmd == "boot":
        boot()
    elif cmd == "legs":
        run_legs()
        cleanup_sess()
    elif cmd == "restore":
        restore()
    else:
        print("usage: run_warm_temp0.py prepare|boot|legs|restore")
        sys.exit(2)
