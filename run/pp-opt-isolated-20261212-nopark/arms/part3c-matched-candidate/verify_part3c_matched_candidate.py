#!/usr/bin/env python3
"""Static verification of the six Part 3C matched-candidate arm JSONs (read-only).

Corrected semantics: args = base args + --warm-repeat-determinism appended once
(8192 variants additionally substitute the --prefill value); env = base env exactly
+ STRATA_SELECT_SIMT per arm; no cache args added or removed.
"""
import json, os, sys, time

OUT = "/mnt/srcds/Strata/run/pp-opt-isolated-20261212-nopark/arms/part3c-matched-candidate"
BASE = "/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/live_3/helper_mt_min_cpu0/window-config.json"
EXE = "/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/candidate-pin-warm-repeat-0e8782e2/rpcw-hip/strata"
EXE_SHA = "638131f96072725aee12a5442fd214d22cce4b90211f4e5703e3e48d8522016d"

base = json.load(open(BASE))
fails = []
def check(cond, msg):
    if not cond:
        fails.append(msg)
        print("FAIL:", msg)

def pure_insertions(new, old):
    """Verify new == old plus contiguous insertions only (no deletions, no reorder).
    Returns the inserted groups."""
    i = j = 0
    ins = []
    while i < len(new) and j < len(old):
        if new[i] == old[j]:
            i += 1; j += 1
        else:
            start = i
            while i < len(new) and (j >= len(old) or new[i] != old[j]):
                i += 1
            ins.append((start, new[start:i]))
    check(j == len(old), f"not pure insertion: old tail unmatched {old[j:]!r}")
    return ins

def args_diff(a, b):
    return [(k, a[k], b[k]) for k in range(len(a)) if a[k] != b[k]]

arms = {m: json.load(open(f"{OUT}/part3c_matched_mode{m}.json")) for m in (0, 1, 2)}
arms8 = {m: json.load(open(f"{OUT}/part3c_matched_mode{m}_8192.json")) for m in (0, 1, 2)}

# --- 1. args vs base: exact list comparisons ---
rebuilt16 = list(base["args"]) + ["--warm-repeat-determinism"]
rebuilt8 = list(rebuilt16)
rebuilt8[rebuilt8.index("--prefill") + 1] = "8192"
for tag, group, rebuilt in (("16384", arms, rebuilt16), ("8192", arms8, rebuilt8)):
    for m, arm in group.items():
        check(arm["args"] == rebuilt, f"{tag} mode{m}: args == base + flag{' with prefill substituted' if tag == '8192' else ' appended once'}")
        check(arm["args"].count("--warm-repeat-determinism") == 1, f"{tag} mode{m}: flag exactly once")
        check(len(arm["args"]) == len(base["args"]) + 1, f"{tag} mode{m}: arg count = base + 1")
        pi = arm["args"].index("--prefill")
        check(arm["args"][pi + 1] == tag, f"{tag} mode{m}: prefill value")
        # deletion/reorder guard: strip flag + prefill value, remainder must equal base remainder
        stripped = [x for i, x in enumerate(arm["args"]) if i != len(arm["args"]) - 1 and i != pi + 1]
        base_stripped = [x for i, x in enumerate(base["args"]) if i != base["args"].index("--prefill") + 1]
        check(stripped == base_stripped, f"{tag} mode{m}: no deletions/reorders vs base")

# --- 2. env vs base: only STRATA_SELECT_SIMT added ---
for m, arm in {**arms, **arms8}.items():
    expected_env = dict(base["env"])
    expected_env["STRATA_SELECT_SIMT"] = str(m)
    check(arm["env"] == expected_env, f"mode{m}: env delta != exactly STRATA_SELECT_SIMT={m}")
    check(arm["env"]["STRATA_IQ_MT_MIN"] == "1", f"mode{m}: IQ_MT_MIN=1 kept")
    check(arm["env"]["STRATA_PREFILL_CPU_SHARE"] == "0", f"mode{m}: CPU share 0 kept")
    check(arm["env"]["STRATA_PREFILL_HELPER"] == "1", f"mode{m}: helper kept")
    check(arm["env"]["STRATA_PREFILL_ATOMICS"] == "not_allowed", f"mode{m}: ladder atomics key kept (exact base env)")
    check("LD_LIBRARY_PATH" in arm["env"], f"mode{m}: LD_LIBRARY_PATH kept inline per base")

# --- 3. exe / engine provenance ---
for m, arm in {**arms, **arms8}.items():
    check(arm["exe"] == EXE, f"mode{m}: exe is staged candidate pin")
    check(arm["engine"]["sha256"] == EXE_SHA, f"mode{m}: engine sha")
    check(arm["engine"]["source_commit"] == "0e8782e2b574a65fd05c2f5512bcb03149dfa5ae", f"mode{m}: source commit")
    check(arm["engine"]["parent_commit"] == "c0a5b11fda", f"mode{m}: parent commit")
    check(arm["engine"]["helper_sha256"].startswith("bd0e9971"), f"mode{m}: helper sha")
    check("placement_freeze_window3" not in arm, f"mode{m}: no placement_freeze_window3 key (inert; not populated)")
    check(arm["log"] == f"{OUT}/part3c_matched_mode{m}" + ("_8192" if arm in arms8.values() else "") + "/logs/engine.log",
          f"mode{m}: log path")

# --- 4. cross-arm: same bracket differs ONLY in env SIMT + metadata ---
for tag, group in (("16384", arms), ("8192", arms8)):
    a0, a1, a2 = group[0], group[1], group[2]
    check(args_diff(a0["args"], a1["args"]) == [], f"{tag}: mode0 vs mode1 args identical")
    check(args_diff(a0["args"], a2["args"]) == [], f"{tag}: mode0 vs mode2 args identical")
    for other in (a1, a2):
        d = {k for k in set(a0) | set(other) if a0.get(k) != other.get(k)}
        allowed = {"env", "trial_note", "derived_note", "log", "bracket", "reproducibility"}
        check(d <= allowed, f"{tag}: unexpected key diffs {d - allowed}")
        check(d >= {"env"}, f"{tag}: env differs (SIMT) between A and B")
    check(a1["env"]["STRATA_SELECT_SIMT"] == "1" and a2["env"]["STRATA_SELECT_SIMT"] == "2", f"{tag}: SIMT values")
    check(a0["bracket"]["role"] == "A" and a1["bracket"]["role"] == "B" and a2["bracket"]["role"] == "B", f"{tag}: roles")
    ref = "part3c_matched_mode0" + ("_8192" if tag == "8192" else "") + ".json"
    check(a1["bracket"]["reference_arm"] == ref and a2["bracket"]["reference_arm"] == ref, f"{tag}: B reference = same-bracket A")

# --- 5. 16384 vs 8192 same mode: prefill value + chunk_tokens + log/naming metadata ---
for m in (0, 1, 2):
    a, b = arms[m], arms8[m]
    check(len(a["args"]) == len(b["args"]), f"mode{m}: same arg count across prefill")
    pi = a["args"].index("--prefill")
    d = args_diff(a["args"], b["args"])
    check(d == [(pi + 1, "16384", "8192")] or d == [(pi + 1, "16384", "8192"), (a["args"].index("--conversation-cache-dir") + 1, f"{OUT}/part3c_matched_mode{m}/window-cache", f"{OUT}/part3c_matched_mode{m}_8192/window-cache")],
          f"mode{m}: 8192 delta beyond prefill value: {d}")
    check(d[0] == (pi + 1, "16384", "8192"), f"mode{m}: prefill value delta")
    check(b["chunk_tokens"] == 8192 and a["chunk_tokens"] == 16384, f"mode{m}: chunk_tokens")
    check(b["env"] == a["env"], f"mode{m}: env identical across prefill (LOOP_CHUNK_TOK stays 16384)")
    keydiff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    allowed = {"args", "chunk_tokens", "trial_note", "derived_note", "log", "bracket", "reproducibility"}
    check(keydiff <= allowed, f"mode{m}: unexpected 8192 key diffs {keydiff - allowed}")

# --- 6. untouched originals: mtimes predate this session (21:00) ---
for p in (BASE, "/mnt/srcds/Strata/run/pp-opt-isolated-20261212-nopark/arms/part3c_simt1.json",
          "/mnt/srcds/Strata/run/pp-opt-isolated-20261212-nopark/arms/part3c_simt2.json",
          "/mnt/srcds/Strata/run/pp-opt-isolated-20261212-nopark/arms/stage1_bracket.json",
          "/mnt/srcds/Strata/run/pp-opt-isolated-20261212-nopark/arms/stage1_bracket_8192.json"):
    check(os.path.getmtime(p) < time.mktime(time.strptime("2026-12-14 21:00:00", "%Y-%m-%d %H:%M:%S")),
          f"original mtime newer than session start: {p}")

print(f"checks_failed={len(fails)}")
sys.exit(1 if fails else 0)
