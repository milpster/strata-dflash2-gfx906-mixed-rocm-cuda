import json, re, subprocess, time
from pathlib import Path

ARM = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/reference_arm_config_on_fresh_boot_20261216")
LOG = ARM / "logs" / "engine.log"

def clean(p):
    return p.read_bytes().replace(b"\x00", b"").decode(errors="replace")

def environ(pid):
    out = {}
    for kv in Path(f"/proc/{pid}/environ").read_bytes().split(b"\x00"):
        if b"=" in kv:
            k, v = kv.split(b"=", 1)
            out[k.decode()] = v.decode()
    return out

def engine_pid():
    target = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/candidate-pin-warm-repeat-0e8782e2/rpcw-hip/strata").resolve()
    for d in Path("/proc").glob("[0-9]*"):
        try:
            if Path("/proc/" + d.name + "/exe").resolve() == target:
                return int(d.name)
        except OSError:
            continue
    return None

pid = engine_pid()
text = clean(LOG)
lines = text.splitlines()

env = environ(pid) if pid else {}
q8k = env.get("STRATA_EXPERT_HELPER_Q8K")
q8k_state = "unset" if q8k is None else f"set:{q8k}"

fields = {
    "engine_pid": pid,
    "engine_start_epoch": None,
    "STRATA_EXPERT_HELPER_Q8K": q8k_state,
    "STRATA_PREFILL_HELPER": env.get("STRATA_PREFILL_HELPER"),
    "STRATA_PREFILL_CPU_SHARE": env.get("STRATA_PREFILL_CPU_SHARE"),
    "STRATA_IQ_MT_MIN": env.get("STRATA_IQ_MT_MIN"),
    "STRATA_PREFILL_CLAIM_TRACE": env.get("STRATA_PREFILL_CLAIM_TRACE"),
    "STRATA_PREFILL_ATOMICS": env.get("STRATA_PREFILL_ATOMICS"),
    "STRATA_POOL_SCAN_RESIST": env.get("STRATA_POOL_SCAN_RESIST"),
    "HSA_OVERRIDE_GFX_VERSION": env.get("HSA_OVERRIDE_GFX_VERSION"),
    "LD_LIBRARY_PATH": env.get("LD_LIBRARY_PATH"),
    "info_expert_cache": [ln for ln in lines if "expert cache auto" in ln],
    "info_helper_proxy": [ln for ln in lines if "expert-helper proxy:" in ln],
    "info_helper_asking": [ln for ln in lines if "expert-helper: asking" in ln],
    "info_prefilled_slots": [ln for ln in lines if "pre-filled" in ln and "slots from the profile" in ln],
    "info_memory_guard": [ln for ln in lines if "memory guard: limit" in ln],
    "draft_lane_lines": [ln for ln in lines if "drafter lane" in ln or "dflash: prompt-lookup" in ln],
    "draft_lane_reading": "NOT DETERMINED",
}

for ln in fields["draft_lane_lines"]:
    if "the window tier (and the drafter lane) on the first" in ln:
        fields["draft_lane_reading"] = "drafter lane = first helper channel (remote expert-helper), per boot line"

try:
    fields["engine_start_epoch"] = Path(f"/proc/{pid}").stat().st_ctime
except Exception:
    pass

tok = ARM / "tokens.txt"
fields["tokens_txt_bytes_at_boot"] = tok.stat().st_size if tok.exists() else None
fields["engine_freshness"] = ("fresh boot; tokens.txt absent or empty, so no request had been served "
                              "before the legs") if not tok.exists() or tok.stat().st_size == 0 else "had served before"

helper_logs = sorted(Path("/mnt/srcds/Strata/logs").glob("prod-swift15-*-helper.log"), key=lambda p: p.stat().st_mtime)
hlog = helper_logs[-1] if helper_logs else None
fields["helper_log"] = str(hlog) if hlog else None
if hlog:
    ht = hlog.read_bytes().replace(b"\x00", b"").decode(errors="replace")
    fields["helper_fill_lines"] = [ln for ln in ht.splitlines()
                                   if re.search(r"fill|slots|budget|reserve", ln, re.I)][:12]

(ARM / "records" / "boot_state_enriched.json").write_text(json.dumps(fields, indent=1))
print(json.dumps(fields, indent=1))
