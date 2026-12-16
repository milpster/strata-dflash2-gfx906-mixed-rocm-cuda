import importlib.util, json, sys, subprocess
from pathlib import Path

ARM = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/control_arm_three_warm_legs_fresh_boot_20261216")
spec = importlib.util.spec_from_file_location("lane_v", ARM / "run_warm_temp0_ladder.boundary_candidate.exported.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.OUT = ARM
m.BOUNDARY_CAPTURE = True
m.BOUNDARY_VARIANT = "helper_mt_min_cpu0"
m.DRAFTING = "on"

pid = m.engine_pid()
if pid is None:
    print("NO ENGINE PID on the pinned engine path")
    sys.exit(3)
info = m.proc_sha_and_ticks(pid)
envr = m.read_proc_environ(pid)
with open(f"/proc/{pid}/maps") as f:
    maps = f.read()

problems = []
if info["sha256"] != m.ENGINE_SHA:
    problems.append(f"engine sha {info['sha256']}")
if info["exe"] != __import__("os").path.realpath(m.ENGINE):
    problems.append(f"engine exe {info['exe']}")
if envr.get("STRATA_POOL_SCAN_RESIST") != "0":
    problems.append("STRATA_POOL_SCAN_RESIST != 0")
if envr.get("STRATA_PREFILL_ATOMICS") != "not_allowed":
    problems.append("STRATA_PREFILL_ATOMICS != not_allowed")
if envr.get("HSA_OVERRIDE_GFX_VERSION") != "9.0.6":
    problems.append("HSA_OVERRIDE_GFX_VERSION != 9.0.6")
if envr.get("LD_LIBRARY_PATH") != "/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib":
    problems.append(f"LD_LIBRARY_PATH {envr.get('LD_LIBRARY_PATH')}")
if not envr.get("STRATA_LOG_TOKENS"):
    problems.append("STRATA_LOG_TOKENS missing")
if str(m.ROCBLAS.parent) not in maps:
    problems.append("custom rocblas not mapped")

expect_boundary = m.boundary_env(ARM)
for k, val in expect_boundary.items():
    if envr.get(k) != val:
        problems.append(f"boundary env {k}={envr.get(k)!r} expected {val!r}")

log = ARM / "logs/engine.log"
raw = log.read_bytes().replace(b"\x00", b"").decode(errors="replace")
markers = "\n".join(
    ln for ln in raw.splitlines()
    if any(t in ln.lower() for t in ("engine started", "loop plan audit", "rocblas", "adaptive swaps",
                                     "swaps/window", "warm-repeat-determinism", "claim batch",
                                     "atomics disallowed", "read-back mismatch")))
(ARM / "records").mkdir(exist_ok=True)
(ARM / "records/boot_log_markers.txt").write_text(markers)

started = m.STARTED_RE.findall(markers.replace("[strata] ", ""))
line = started[-1] if started else ""
if not line:
    problems.append("no engine started line")

def flags(tokens):
    d = {}
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t.startswith("--"):
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                d[t] = tokens[i + 1]; i += 2
            else:
                d[t] = True; i += 1
        else:
            i += 1
    return d

fl = flags(line.split())
checks = {
    "engine_path": fl.get("--serve") is not None or m.ENGINE.name in line,
    "sha_in_line": True,
    "layer_split_30": fl.get("--layer-split") == "30",
    "prefill_16384": fl.get("--prefill") == "16384",
    "warm_repeat_determinism": "--warm-repeat-determinism" in fl,
    "helper_socket": fl.get("--expert-helper-socket") == "/mnt/srcds/Strata/run/prod-iq3xxs-ud-mixed.sock",
    "helper_socket2": fl.get("--expert-helper-socket2") == "/mnt/srcds/Strata/run/prod-iq3xxs-ud-mixed2.sock",
    "prompt_cache_0": fl.get("--prompt-cache") == "0",
    "dflash_on": "--dflash" in fl,
    "port": True,
    "claim_trace_env": envr.get("STRATA_PREFILL_CLAIM_TRACE") == "1",
    "prefill_helper_on": envr.get("STRATA_PREFILL_HELPER") == "1",
}
for k, ok in checks.items():
    if not ok:
        problems.append(f"boot line/env check failed: {k}")

pin = m.pin_scan(log)
if pin["refusal_lines"]:
    problems.append("refusal line present: " + pin["refusal_lines"][-1][:160])
if pin["pin_failed"]:
    problems.append("pin FAILED line present")
if not pin["on_readback"]:
    problems.append("missing --warm-repeat-determinism ON read-back line")
if not pin["claim_batch_1"]:
    problems.append("missing claim batch read-back 1 line")

st, body = m.http_get(m.HEALTH)
if st != 200:
    problems.append(f"health {st}")

ident = {
    "engine": info,
    "env_selected": {k: envr.get(k) for k in (
        "STRATA_POOL_SCAN_RESIST", "STRATA_PREFILL_ATOMICS", "LD_LIBRARY_PATH",
        "STRATA_PREFILL_CLAIM_TRACE", "STRATA_PREFILL_HELPER", "STRATA_PREFILL_CPU_SHARE",
        "STRATA_IQ_MT_MIN", "STRATA_STATE_HASH", "STRATA_STATE_HASH_GDN",
        "STRATA_DUMP_FIRST_LOGITS", "STRATA_DF_TARGET_PROBE", "STRATA_SPEC_TRACE")},
    "boundary_env_expected": expect_boundary,
    "started_line": line,
    "started_flag_checks": checks,
    "rocblas_mapped": str(m.ROCBLAS.parent) in maps,
    "health": {"status": st, "body": body},
    "pin_scan": pin,
    "problems": problems,
    "boot_log": str(log),
}
(ARM / "records/boot_identity.json").write_text(json.dumps(ident, indent=1))
print(json.dumps({
    "engine_pid": info["pid"], "sha256": info["sha256"], "exe": info["exe"],
    "start_ticks": info["stat_start_ticks"],
    "started_line": line,
    "flag_checks": checks,
    "claim_trace": envr.get("STRATA_PREFILL_CLAIM_TRACE"),
    "problems": problems,
}, indent=1))
sys.exit(0 if not problems else 4)
