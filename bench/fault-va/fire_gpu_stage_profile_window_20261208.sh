#!/usr/bin/env bash
# fire_gpu_stage_profile_window_20261208.sh - OPERATOR-SIGNED GPU stage-profile
# diagnostic window. This arming step only WRITES + VERIFIES the file: it is
# committed ARMED and UNFIRED. The fire-runner agent fires it under the
# operator's GO; the parent session must be SILENT for the leg (parent model
# calls ride :8009 and poison a per-pass read - the 2026-12-08 contamination
# lesson).
#
# QUESTION: attribute the ~35 ms/window UNATTRIBUTED verify remainder, and
# decompose the ~6.5 ms/win Dec-5 -> tonight shift, to stage 0 vs stage 1 of the
# 30/18 layer split. Dec-5 cold pp80k (75.22 ms/win; verify 57.68 minus
# GPU-reach 20.11 + host 8.21 + stage 0.04 = 29.32 unaccounted) vs tonight's
# same-shape legs (~34.9-35.5 unaccounted). GPU-reach itself is FLAT ~20 ms/win
# across both eras.
#
# METHOD: boot the PROD-AS-IS champion tuple ONCE with STRATA_VERIFY_PROFILE=1
# and run ONE pp80k corpus leg as the boot's FIRST request (pristine Dec-5
# protocol; the leg doubles as the Dec-5-class replay). The engine then prints,
# right after the decode-timing line, one GPU stage profile per stage
# (src/program/generate.cpp:23109-23110), whose text comes from
# Verifier::profile_report() (src/core/verify.cpp:2735-2757).
#
# WHERE STRATA_VERIFY_PROFILE COMES FROM (confirmed by reading the code):
#   - verify.cpp:1147: prof_on_ = std::getenv("STRATA_VERIFY_PROFILE") != nullptr
#   - serve/server.py:4751 child_env(): env = dict(os.environ), then cfg["env"]
#     overrides (server.py:4760). The prod config's env block does NOT name
#     STRATA_VERIFY_PROFILE, so an EXPORTED variable reaches the engine.
#   - launcher launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh (_ENV_LOOP_): the
#     for-loop is an exported-env pass-through for the HELPER (it appends
#     "NAME=value" to helper_env); the engine inherits the exported value
#     through the launcher and server.py. This script therefore EXPORTS it
#     before the launcher invocation (see PHASE 1).
#
# OBSERVER CAVEAT, stated up front: STRATA_VERIFY_PROFILE=1 is an altered
# execution mode. verify.cpp:1409 (df_branch), 1734 (conv/ab fusion), 2215
# (shared stream), 2422 (wait fusion), 2455 (row copy), 2475 (hit combine) all
# gate OFF when prof_on_. This leg's ms/win is NOT a production number; only
# the per-stage decomposition is the measurement. bench/ab-v0210/rpcprof/
# gpu-rounds/serving-plan-current.md:116 says the same.
#
# CLONED FROM bench/fault-va/fire_boxspeed_costshift_window_20261208.sh:
# prep via bench/fault-va/speed_compare_20261209.sh, ab9_driver.py leg with
# per-leg memory recording, bootstate.tsv sampling, class guard (#sha + 174 of
# 212 + foreign count), records.py leg table, RESTORE-BEFORE-ANALYZER ordering,
# and the EXIT/INT/TERM trap that restores prod on any exit.
#
# SINGLE ARM ("champ" = prod-as-is): engine
# run/candidate-pin-20261209-anchorfix-k1/rpcw-hip/strata (sha256 76fdc2f4...),
# launcher launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh, helper fill 7500
# (STRATA_PROD_HELPER_FILL_MIB, the launcher's own default),
# prod-config-20261208-park-gain-60000-ram-2048-armed.json, :8009.
# The ONLY config change is the engine "log" path, redirected into this
# window's out dir via the launcher's STRATA_PROD_CONFIG knob
# (launcher line 47). That keeps the engine stderr - where the profile lines
# are printed - inside the out dir instead of the prod log.
#
# IDENTITY GATE BEFORE ANY PROD TOUCH (pattern of micro-window a525b58394):
# a gate miss exits 3 with prod never touched and NO trap installed yet.
#
# STOP/BOOT DISCIPLINE: stop and boot are separate invocations; teardown is the
# on-disk ./stop-prod.sh (supervisor state file first, then its own orphan
# sweep). This file contains NO inline pattern-kill of any kind; it only reads
# /proc to identify pids. Engine elogs carry NUL bytes: every read is
# tr -d '\0' first.
#
# Expected wall: ~16-20 min (boot ~6-8 min at full residency per the launcher's
# own startup-watchdog note, pp80k leg ~170 s, settle 30 s, teardown ~20 s,
# restore boot ~6-8 min, analysis ~1 min).
#
# NEVER RUN THIS FILE FROM THE ARMING STEP. Commit armed, unfired.
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
ROOT=/mnt/srcds/Strata
W=$ROOT/bench/fault-va/speed_compare_20261209.sh
RPC=$ROOT/bench/ab-v0210/rpcprof
PY=$ROOT/.venv/bin/python
OUT=$ROOT/bench/fault-va/out/gpu-stage-profile-20261208
LOGS=$OUT/logs
RECORDS=$OUT/records
TSV=$OUT/bootstate.tsv
ARM=champ
ENG=$ROOT/run/candidate-pin-20261209-anchorfix-k1/rpcw-hip/strata
ENG_SHA=76fdc2f4f5bac498f70569183e27189fc788033dc8fa0d07e4fdd3d67f8346ba
LAUNCHER=$ROOT/launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
LAUNCHER_MD5=47fd88c5e854a06e71952d408479c6b1
PROD_CFG=$ROOT/prod-config-20261208-park-gain-60000-ram-2048-armed.json
WIN_CFG=$OUT/bootcfg/prod-window-config.json
ELOG=$LOGS/cmp-$ARM.engine.log
HLOG=$LOGS/cmp-$ARM-helper.log
LAUNCHER_LOG=$LOGS/window-launcher.log
RESTORE_LOG=$ROOT/logs/prod-post-gpu-stage-profile-20261208.log
CORPUS=$RPC/out/port-ab-20261123/corpus/pp80k.ctx442851.bin
CORPUS_SHA=e0f53e971c3d10e2c9d0935736ad8157cf0cc10e759f03ff5b87062a9afdddbb
AD834E_SHA=ad834eb0548476cf472bd9c217105344f6415f976271dd5064f4b232d42b60db
DEC5_TOTAL=75.22
DEC5_VERIFY=57.68
DEC5_REACH=20.11
DEC5_HOST=8.21
DEC5_STAGE=0.04
DEC5_REM=29.32
HUNT_A=81.64
HUNT_B=83.04
TONIGHT_REM_LO=34.9
TONIGHT_REM_HI=35.5
say() { echo "[$(date +%H:%M:%S)] $*"; }

# Identify the engine by /proc exe identity (cloned from
# speed_compare_20261209.sh). Read-only; no pattern matching.
enginepid() {
  for d in /proc/[0-9]*; do
    [ -r "$d/exe" ] || continue
    exe=$(readlink -f "$d/exe" 2>/dev/null) || continue
    [ "$exe" = "$(readlink -f "$1")" ] && { basename "$d"; return 0; }
  done
  return 1
}
helppid() {
  for d in /proc/[0-9]*; do
    [ -r "$d/exe" ] || continue
    exe=$(readlink -f "$d/exe" 2>/dev/null) || continue
    [ "$exe" = "$(readlink -f "$1")" ] && { basename "$d"; return 0; }
  done
  return 1
}

# ------------------------------------------------------------------ PHASE 0
# IDENTITY GATE. Read-only. Runs BEFORE the trap exists, so a miss exits 3
# with prod never touched (not even a boot attempt from the trap).
gate_identity() {
  local bad=0 a
  say "IDENTITY GATE (read-only; prod is not touched until it passes)"
  [ -f "$LAUNCHER" ] || { say "GATE-MISS launcher missing: $LAUNCHER"; bad=1; }
  [ -f "$PROD_CFG" ] || { say "GATE-MISS prod config missing: $PROD_CFG"; bad=1; }
  [ -f "$W" ] || { say "GATE-MISS compare driver missing: $W"; bad=1; }
  [ -f "$CORPUS" ] || { say "GATE-MISS corpus missing: $CORPUS"; bad=1; }
  [ -x "$PY" ] || { say "GATE-MISS python missing: $PY"; bad=1; }
  [ -x "$ENG" ] || { say "GATE-MISS engine missing: $ENG"; bad=1; }
  if [ -f "$ENG" ]; then
    a=$(sha256sum "$ENG" | awk '{print $1}')
    [ "$a" = "$ENG_SHA" ] || { say "GATE-MISS engine sha256 $a != $ENG_SHA"; bad=1; }
  fi
  if [ -f "$LAUNCHER" ]; then
    a=$(md5sum "$LAUNCHER" | awk '{print $1}')
    [ "$a" = "$LAUNCHER_MD5" ] || { say "GATE-MISS launcher md5 $a != $LAUNCHER_MD5"; bad=1; }
  fi
  if [ -f "$CORPUS" ]; then
    a=$(sha256sum "$CORPUS" | awk '{print $1}')
    [ "$a" = "$CORPUS_SHA" ] || { say "GATE-MISS corpus sha256 $a != $CORPUS_SHA"; bad=1; }
  fi
  if [ "$bad" != 0 ]; then
    say "GATE-MISS - exit 3, prod never touched"
    exit 3
  fi
  say "GATE OK: engine $ENG_SHA (pin) | launcher md5 $LAUNCHER_MD5 | corpus ${CORPUS_SHA:0:12}"
}
gate_identity

mkdir -p "$OUT" "$LOGS" "$RECORDS" "$OUT/bootcfg" "$OUT/run"
[ -f "$TSV" ] || printf 'tag\tts\tmemfree_mib\tmemavail_mib\tcached_mib\tbuffers_mib\tshmem_mib\tshmem_plus_buffers_mib\tswap_used_mib\tmemtotal_mib\n' > "$TSV"

# --------------------------------------------------------------- RESTORE PATH
# Idempotent prod restore: the explicit phase-5 restore sets RESTORED=1, after
# which the EXIT trap is a no-op. Restore is stop (on-disk ./stop-prod.sh, its
# own separate invocation) then boot (the promoted launcher) then health plus a
# 20 s quiet check. STRATA_PROD_CONFIG / STRATA_VERIFY_PROFILE are unset first
# so prod returns on the TRUE prod config with profiling OFF.
RESTORED=0
restore_prod() {
  if [ "$RESTORED" = 1 ]; then say "prod already restored (RESTORED=1) - trap no-op"; return 0; fi
  unset STRATA_VERIFY_PROFILE STRATA_PROD_CONFIG
  say "restoring prod: stop-prod.sh (separate invocation), then the promoted launcher"
  ./stop-prod.sh 2>&1 | tail -3
  sleep 5
  if ss -ltn "sport = :8009" | grep -q 8009; then
    say "PROD NOT RESTORED: port 8009 still occupied - manual attention required"
    return 1
  fi
  setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > "$RESTORE_LOG" 2>&1 < /dev/null &
  local i ok=0
  for i in $(seq 1 120); do
    curl -fsS -m 3 http://127.0.0.1:8009/health 2>/dev/null | grep -q '"status": "ok"' && { ok=1; break; }
    sleep 5
  done
  if [ "$ok" != 1 ]; then say "PROD NEVER CAME UP - manual attention required"; return 1; fi
  local epid0 epid
  epid0=$(enginepid "$ENG" || true)
  for i in 1 2 3 4; do
    curl -fsS -m 3 http://127.0.0.1:8009/health 2>/dev/null | grep -q '"status": "ok"' \
      || { say "PROD UNHEALTHY during the 20 s quiet check"; return 1; }
    sleep 5
  done
  epid=$(enginepid "$ENG" || true)
  if [ -n "$epid0" ] && [ "$epid" != "$epid0" ]; then
    say "WARNING prod engine pid changed during the quiet check ($epid0 -> $epid)"
  fi
  RESTORED=1
  say "prod verified healthy on :8009 across the 20 s quiet check (engine pid ${epid:-unknown}; RESTORED=1)"
  return 0
}
trap restore_prod EXIT INT TERM

# Boot-state snapshot and idle settle, cloned from the hunt script.
snapshot() {
  local tag=$1
  awk -v tag="$tag" -v ts="$(date -Is)" '
    /^MemTotal:/{t=$2} /^MemFree:/{f=$2} /^MemAvailable:/{a=$2} /^Buffers:/{b=$2}
    /^Cached:/{c=$2} /^Shmem:/{s=$2} /^SwapTotal:/{st=$2} /^SwapFree:/{sf=$2}
    END{printf "%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n", tag, ts,
         f/1024, a/1024, c/1024, b/1024, s/1024, (s+b)/1024, (st-sf)/1024, t/1024}' /proc/meminfo >> "$TSV"
  say "state[$tag]: $(tail -1 "$TSV" | cut -f2-)"
  say "  free -h:"; free -h | sed 's/^/    /'
  say "  swap devices:"; swapon --show | sed 's/^/    /'
  say "  swappiness (unchanged): $(cat /proc/sys/vm/swappiness)"
}
settle() {
  local secs=$1 tag=$2
  say "settle[$tag]: ${secs}s idle, vmstat 1 ${secs}"
  vmstat 1 "$secs" | tail -n +3 | awk -v tag="$tag" '{si+=$7; so+=$8; n++}
    END{printf "SETTLE[%s]: %d samples, avg si %.2f pages/s, avg so %.2f pages/s\n", tag, n, si/n, so/n}'
  say "SETTLE[$tag]: swap used now $(awk '/^SwapTotal:/{t=$2} /^SwapFree:/{f=$2} END{printf "%d MiB", (t-f)/1024}' /proc/meminfo)"
}

# ---------------------------------------------------------------- PHASE 0b STOP
say "===== GPU stage-profile diagnostic window (operator-signed) ====="
say "uname: $(uname -r) | started: $(date -Is)"
say "PHASE 0b: stop prod via the on-disk stop-prod.sh (separate invocation); this script runs no pattern kills"
./stop-prod.sh 2>&1 | tail -3
sleep 5
if ss -ltn "sport = :8009" | grep -q 8009; then
  say "port 8009 still occupied - ABORT (prod left half-down, MANUAL CHECK)"
  # RESTORED=1 before exit so the EXIT trap cannot boot a second prod over a
  # possibly-live engine (the proven hunt-script rule).
  RESTORED=1
  exit 2
fi
say "port 8009 free - window open"
snapshot pre-boot
settle 30 pre-boot
snapshot pre-boot-settled

# ------------------------------------------------------------------ PHASE 1
# Window config: the prod config byte-for-byte except "log" (into the out dir)
# and "trial_note". A diff guard aborts on any other difference.
say "PHASE 1: window config prep (prod tuple as-is; engine log redirected into the out dir)"
if [ -f "$ELOG" ]; then mv "$ELOG" "$ELOG.prev-$(date +%Y%m%d-%H%M%S)"; fi
"$PY" - "$PROD_CFG" "$WIN_CFG" "$ELOG" <<'PYEOF'
import json, sys
src, dst, elog = sys.argv[1:4]
base = json.load(open(src))
win = json.loads(json.dumps(base))
win["log"] = elog
e = win.setdefault("env", {})
e.pop("STRATA_VERIFY_PROFILE", None)
win["trial_note"] = (win.get("trial_note", "") +
    " | GPU STAGE-PROFILE DIAGNOSTIC 2026-12-08: prod tuple as-is except this engine log path; "
    "STRATA_VERIFY_PROFILE=1 injected through the exported environment (observer mode: profiling "
    "disables df_branch, conv/AB, shared-stream, wait/copy, row-copy and hit-combine fusions, so "
    "this leg's total ms/win is not a production number; the stage decomposition is the measurement).")
allowed = {"log", "trial_note"}
diff = sorted(k for k in set(base) | set(win) if base.get(k) != win.get(k))
extra = [k for k in diff if k not in allowed]
if extra:
    print("CONFIG PREP ABORT: unexpected keys differ:", extra)
    sys.exit(2)
json.dump(win, open(dst, "w"), indent=1)
print("window config:", dst)
print("changed keys vs prod config:", diff)
print("prod cfg env names STRATA_VERIFY_PROFILE:", "STRATA_VERIFY_PROFILE" in (base.get("env") or {}))
print("engine exe:", win.get("exe"))
print("layer_split:", win.get("layer_split"), "| port:", win.get("port"), "| log:", win["log"])
PYEOF
[ "$?" = 0 ] || { say "WINDOW CONFIG PREP FAILED - abort"; exit 2; }
say "window config sha256: $(sha256sum "$WIN_CFG" | awk '{print $1}')"

# Boot the prod-as-is tuple ONCE. Exported env is the pass-through: the
# launcher's for-loop forwards it to the helper, and the engine inherits it via
# server.py child_env (server.py:4751). fill comes from the launcher default
# (STRATA_PROD_HELPER_FILL_MIB:-7500) and is made explicit here.
export STRATA_VERIFY_PROFILE=1
export STRATA_PROD_CONFIG="$WIN_CFG"
export STRATA_PROD_HELPER_FILL_MIB=7500
say "booting the champ tuple through the promoted launcher (STRATA_VERIFY_PROFILE=1 exported, fill 7500)"
say "  boot text: setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > $LAUNCHER_LOG"
setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > "$LAUNCHER_LOG" 2>&1 < /dev/null &

h=""
for i in $(seq 1 180); do
  h=$(curl -fsS -m 3 http://127.0.0.1:8009/health 2>/dev/null | head -c 12 || true)
  [ -n "$h" ] && { say "healthy after ~$((i*5))s"; break; }
  sleep 5
done
if [ -z "$h" ]; then say "NOT HEALTHY - launcher log tail:"; tail -10 "$LAUNCHER_LOG"; exit 2; fi

EPID=$(enginepid "$ENG") || { say "engine pid not found after health - abort"; exit 2; }
say "engine pid $EPID | /proc/$EPID/exe -> $(readlink -f /proc/$EPID/exe)"
ES=$(sha256sum "$(readlink -f /proc/$EPID/exe)" | awk '{print $1}')
if [ "$ES" = "$ENG_SHA" ]; then say "live engine sha OK ($ENG_SHA)"; else say "LIVE ENGINE SHA MISMATCH: $ES - abort"; exit 2; fi
if tr -d '\0' < /proc/$EPID/environ | tr '\0' '\n' | grep -qx 'STRATA_VERIFY_PROFILE=1'; then
  say "profile flag proof: STRATA_VERIFY_PROFILE=1 present in the live engine environment"
else
  say "PROFILE FLAG MISSING from /proc/$EPID/environ - the leg would measure nothing; abort"
  exit 2
fi

# Helper identity + fill read from the LIVE helper argv (the hunt script's
# quoted-parse of the prep plan cannot apply here: this boot path is the prod
# launcher, which has no plan file). The quoted-parse fallback is kept for a
# plan file if one ever exists.
HELPER=$ROOT/run/candidate-pin-20261209-anchorfix-k1/rpcw-cuda/strata-expert-helper
HPID=$(helppid "$HELPER" || true)
FILL=READ-UNAVAILABLE
if [ -n "$HPID" ]; then
  FILL=$(tr '\0' '\n' < /proc/$HPID/cmdline | awk '/^--fill-mib$/{getline; print; exit}')
fi
if [ -z "$FILL" ] && [ -f "$OUT/run/cmp-$ARM.env" ]; then
  FILL=$(sed -n 's/.*--fill-mib "\([0-9]\{1,\}\)".*/\1/p;s/.*--fill-mib \([0-9]\{1,\}\).*/\1/p' "$OUT/run/cmp-$ARM.env" 2>/dev/null | head -1)
fi
if [ "$FILL" = 7500 ]; then
  say "helper pid ${HPID:-?} fill-mib=$FILL (Dec-5 class OK; read from the helper argv)"
elif [ "$FILL" = READ-UNAVAILABLE ]; then
  say "WARNING helper fill-mib=READ-UNAVAILABLE (helper pid ${HPID:-none}); Dec-5 class needs 7500"
else
  say "WARNING helper fill-mib=$FILL (Dec-5 class needs 7500)"
fi

# ab9_driver wants a helper log path; link the launcher's own helper log so the
# leg's helper-side timing lands in the same byte window.
REAL_HLOG=$(ls -t $ROOT/logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-*-helper.log 2>/dev/null | head -1)
if [ -n "$REAL_HLOG" ]; then ln -sfn "$REAL_HLOG" "$HLOG"; say "helper log linked: $HLOG -> $REAL_HLOG"; else say "WARNING no launcher helper log found (hlog slice will be empty; the leg still runs)"; fi
say "boot identity complete: engine + profile flag + fill verified; window live on :8009"

# ------------------------------------------------------------------ PHASE 2
say "PHASE 2: the pp80k leg as this boot's FIRST request (LEG_MODE=first; Dec-5 protocol)"
SC_LEG_MODE=first SCBASE="$OUT" SCCACHE_ROOT="$OUT/cache-root" bash "$W" leg "$ARM" 1
LEG_RC=$?
say "leg rc $LEG_RC"

# ------------------------------------------------------------------ PHASE 3
judge_lines() {
  local elog=$1
  say "----- judge: drafts accepted (elog NUL-stripped) -----"
  tr -d '\0' < "$elog" | grep -a 'drafts accepted' | tail -5 | cut -c1-240
  say "----- judge: decode timing lines -----"
  tr -d '\0' < "$elog" | grep -a 'strata decode timing' | tail -3 | cut -c1-260
  say "----- judge: GPU stage profile lines (stage 0, then each stage N) -----"
  tr -d '\0' < "$elog" | grep -a 'strata decode GPU stages' | tail -6 | cut -c1-400
}
judge_lines "$ELOG"

# Class gate: the Dec-5 completion class is sha ad834eb0... / 174 of 212. A
# foreign count guards the leg's byte window against stray traffic (parent's
# rule): any prompt line that is not the 80066-token pp80k pass is foreign.
class_guard() {
  local rec=$1 elog=$2 sha line total foreign
  sha=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1])).get('sha256',''))" "$rec" 2>/dev/null)
  line=$(tr -d '\0' < "$elog" | grep -a 'prompt 80066 tokens' | tail -1 | cut -c1-300)
  total=$(tr -d '\0' < "$elog" | grep -aoE 'prompt [0-9]+ tokens = ' | wc -l)
  foreign=$(tr -d '\0' < "$elog" | grep -aoE 'prompt [0-9]+ tokens = ' | awk '$2 != 80066 {n++} END{print n+0}')
  say "class: sha=${sha:0:12} | requests in window: ${total} (${foreign} foreign) | $line"
  if [ "$sha" = "$AD834E_SHA" ] && printf '%s' "$line" | grep -q 'drafts accepted 174 of 212'; then
    say "CLASS OK (ad834eb0 / 174 of 212, foreign=$foreign)"
    return 0
  fi
  say "!!!!!!!! COMPARISON-VOID: class is NOT ad834eb0 / 174 of 212 (sha ${sha:0:12}, foreign=$foreign)"
  say "!!!!!!!!   ms/win is acceptance-dependent; this leg is NOT comparable to Dec-5. Continuing anyway."
  return 1
}
if class_guard "$RECORDS/cmp-$ARM-p1-pp80k.json" "$ELOG"; then CLASS_OK=1; else CLASS_OK=0; fi

# ------------------------------------------------------------------ PHASE 4
# Teardown is the on-disk prod stopper, NOT the compare driver's stop: this
# boot ran under the prod supervisor, which respawns its pair forever and must
# be TERMed through its state file (stop-prod.sh does exactly that).
say "PHASE 4: teardown via ./stop-prod.sh (supervisor state file first, then its orphan sweep)"
./stop-prod.sh 2>&1 | tail -3
QUIET=0
for i in $(seq 1 18); do
  if ! enginepid "$ENG" >/dev/null 2>&1 && ! ss -ltn "sport = :8009" | grep -q 8009; then
    QUIET=1; say "quiet after ~$((i*5))s"; break
  fi
  sleep 5
done
[ "$QUIET" = 1 ] || say "WARNING engine/port still up ~90 s after stop-prod.sh - MANUAL CHECK before the restore boot would matter"

# ------------------------------------------------------------------ PHASE 5
say "PHASE 5: explicit prod restore + health + 20 s quiet, BEFORE the analyzer"
restore_prod || say "RESTORE FAILED - manual attention required"
[ "$RESTORED" = 1 ] && say "prod verified healthy on :8009 (RESTORED=1; EXIT trap will no-op)"

# ------------------------------------------------------------------ PHASE 6
say "PHASE 6a: records.py leg table"
"$PY" "$RPC/records.py" "$RECORDS" 2>&1 | tail -15 || true

say "PHASE 6b: stage0 / stage1 / remainder analyzer (restore already done above)"
"$PY" - "$RECORDS/cmp-$ARM-p1-pp80k.json" "$ELOG" "$TSV" "$CLASS_OK" "$FILL" "$LEG_RC" "$RESTORED" <<'PYEOF'
import json, re, sys

rec_path, elog_path, tsv, class_ok, fill, leg_rc, restored = sys.argv[1:8]

DEC5 = dict(total=75.22, verify=57.68, reach=20.11, host=8.21, stage=0.04, rem=29.32)
HUNT_A, HUNT_B = 81.64, 83.04
TON = (34.9, 35.5)
TONIGHT_REACH = 20.0

NAMES = ["hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
         "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
         "attention", "gate", "out-proj", "router+plan+bell", "shared+quant",
         "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
         "(gap)", "head", "hc0 norm", "hc0 down", "hc0 up", "hc1 norm", "hc1 down", "hc1 up"]
WAITS = ("waitA", "waitB", "waitCPU")
XFER = ("VRAM hits", "PCIe grp", "copy+combine")

JUDGE = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+).*?"
                   r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), "
                   r"drafts accepted (\d+) of (\d+)")
TIMING = re.compile(r"^strata decode timing: (\d+) windows, avg T ([\d.]+), "
                    r"([\d.]+) tokens/window, ([\d.]+) ms/window", re.M)
PROF = re.compile(r"^strata decode GPU stages(?:, stage (\d+))? \(ms/window\):(.*)$", re.M)

def parse_profile(rest):
    gdn, qsa = rest, ""
    if " | QSA layers:" in rest:
        gdn, qsa = rest.split(" | QSA layers:", 1)
    if gdn.startswith(" GDN layers:"):
        gdn = gdn[len(" GDN layers:"):]
    def grab(seg, name):
        m = re.search(r"(?<= )" + re.escape(name) + r" (-?\d+\.\d+)", seg)
        return float(m.group(1)) if m else 0.0
    vals = {n: grab(gdn, n) + grab(qsa, n) for n in NAMES}
    mt = re.search(r"\| total (-?\d+\.\d+) ms/window over (\d+) windows", rest)
    return vals, (float(mt.group(1)) if mt else None), (int(mt.group(2)) if mt else None), gdn, qsa

def timing_fields(line):
    out = dict(verify=None, reach=None, host=None, stage=None, windows=None,
               tokens_window=None, t=None, ms=None)
    m = TIMING.search(line)
    if m:
        out["windows"] = int(m.group(1)); out["t"] = float(m.group(2))
        out["tokens_window"] = float(m.group(3)); out["ms"] = float(m.group(4))
    for key, pat in (("verify", r"verify ([\d.]+)"),
                     ("reach", r"GPU-reach wait ([\d.]+)"),
                     ("host", r"per-layer host ([\d.]+)"),
                     ("stage", r"\+ stage ([\d.]+)")):
        mm = re.search(pat, line)
        out[key] = float(mm.group(1)) if mm else None
    return out

rec = None
if __import__("os").path.exists(rec_path):
    rec = json.load(open(rec_path))
raw = open(elog_path, "rb").read()
if rec and rec.get("elog") == elog_path:
    text = raw[rec.get("elog_start", 0):rec.get("elog_end", len(raw))].decode("utf-8", "replace")
    where = "leg slice %s..%s of %s" % (rec.get("elog_start"), rec.get("elog_end"), elog_path)
else:
    text = raw.decode("utf-8", "replace")
    where = "WHOLE engine log (leg record missing: %s)" % rec_path

tid = [m for m in TIMING.finditer(text) if int(m.group(1)) > 0]
prof = list(PROF.finditer(text))

print()
print("  LEG RECORD: %s" % ("present" if rec else "MISSING"))
print("  parse scope: %s" % where)
if not tid:
    print("  NO DECODE TIMING LINE in scope - the leg produced no decode (profile lines require "
          "STRATA_DECODE_TIMING=1 and a decoded request). Nothing to attribute.")
    sys.exit(1)

judges = [m for m in JUDGE.finditer(text)]
cold = [m for m in judges if int(m.group(1)) == 80066 and int(m.group(2)) == 0]
foreign = [m for m in judges if int(m.group(1)) != 80066]

for idx, t in enumerate(tid):
    line = text[t.start():text.find("\n", t.start())]
    f = timing_fields(line)
    lo = t.end()
    hi = tid[idx + 1].start() if idx + 1 < len(tid) else len(text)
    block = [m for m in prof if lo <= m.start() < hi]
    stages = {}
    for m in block:
        st = 0 if m.group(1) in (None, "", "0") else int(m.group(1))
        stages[st] = parse_profile(m.group(2))
    print()
    print("  TIMING PASS %d/%d: %d windows, %.2f tokens/window, total %.2f ms/win" % (
        idx + 1, len(tid), f["windows"] or 0, f["tokens_window"] or 0.0, f["ms"] or 0.0))
    print("    verify %.2f = GPU-reach %.2f + per-layer host %.2f + stage %.2f + UNPRINTED %.2f" % (
        f["verify"] or 0.0, f["reach"] or 0.0, f["host"] or 0.0, f["stage"] or 0.0,
        (f["verify"] or 0.0) - ((f["reach"] or 0.0) + (f["host"] or 0.0) + (f["stage"] or 0.0))))
    if not stages:
        print("    no GPU stage profile in this pass (STRATA_VERIFY_PROFILE did not reach the engine?)")
    for st in sorted(stages):
        vals, total, pwin, gdn, qsa = stages[st]
        wait = sum(vals[k] for k in WAITS)
        xfer = sum(vals[k] for k in XFER)
        print("    stage %d profile: printed total %s ms/win over %s windows | waitA %.2f waitB %.2f waitCPU %.2f -> wait %.2f | "
              "VRAM hits %.2f PCIe grp %.2f copy+combine %.2f -> xfer %.2f" % (
                  st, "%.2f" % total if total is not None else "?",
                  pwin if pwin is not None else "?", vals["waitA"], vals["waitB"], vals["waitCPU"], wait,
                  vals["VRAM hits"], vals["PCIe grp"], vals["copy+combine"], xfer))
        print("      attention %.2f | gate %.2f | router+plan+bell %.2f | shared+quant %.2f | q8+qkv/q-idx gemv %.2f | "
              "k/v+norm-rope %.2f | scores+topk %.2f | kv-resolve %.2f | head %.2f | (gap) %.2f | GDN+QSA fields summed" % (
                  vals["attention"], vals["gate"], vals["router+plan+bell"], vals["shared+quant"],
                  vals["q8+qkv/q-idx gemv"], vals["k/v+norm-rope"], vals["scores+topk"],
                  vals["kv-resolve"], vals["head"], vals["(gap)"]))
    if 0 in stages and 1 in stages:
        v0, t0, _, _, _ = stages[0]
        v1, t1, _, _, _ = stages[1]
        w0, w1 = sum(v0[k] for k in WAITS), sum(v1[k] for k in WAITS)
        x0, x1 = sum(v0[k] for k in XFER), sum(v1[k] for k in XFER)
        rem = (f["verify"] or 0.0) - (w0 + x0 + w1 + x1 + (f["stage"] or 0.0))
        print()
        print("    ACCOUNTING (this leg):")
        print("      stage0 wait %.2f + xfer %.2f | stage1 wait %.2f + xfer %.2f | printed stage %.2f | verify %.2f" % (
            w0, x0, w1, x1, f["stage"] or 0.0, f["verify"] or 0.0))
        print("      remainder = verify - (s0 wait+xfer + s1 wait+xfer + printed stage) = %.2f ms/win" % rem)
        print("      cross-check: verify - (stage0 printed total + stage1 printed total) - stage = %.2f ms/win" % (
            (f["verify"] or 0.0) - ((t0 or 0.0) + (t1 or 0.0)) - (f["stage"] or 0.0)))
        if rem <= 0:
            verdict = "REMAINDER-NONPOSITIVE"
            why = "the stage waits+xfer already cover the unprinted verify window (observer mode or double counting)"
        elif w1 >= 0.6 * rem:
            verdict = "STAGE1-DOMINANT"
            why = "stage1 wait %.2f >= 60%% of the %.2f ms/win remainder" % (w1, rem)
        elif w1 >= 0.25 * rem:
            verdict = "ATTRIBUTION-PARTIAL"
            why = "stage1 wait %.2f is 25-60%% of the %.2f ms/win remainder" % (w1, rem)
        else:
            verdict = "UNATTRIBUTED-REMAINS"
            why = "stage1 wait %.2f < 25%% of the %.2f ms/win remainder" % (w1, rem)
        print("      stage1 wait share of remainder: %.0f%%" % (100.0 * w1 / rem if rem > 0 else float("nan")))
        print("      VERDICT: %s - %s" % (verdict, why))
    elif stages:
        print("      verdict needs BOTH stage 0 and stage 1 profile lines; got stages %s - no verdict" % sorted(stages))

print()
print("  CLASS GATE: sha %s (%s) | 174-212 %s | requests %d (%d cold pp80k, %d foreign)" % (
    (rec or {}).get("sha256", "")[:12] or "MISSING",
    "ad834eb0" if (rec or {}).get("sha256", "") == "ad834eb0548476cf472bd9c217105344f6415f976271dd5064f4b232d42b60db" else "NOT-ad834eb0",
    "OK" if class_ok == "1" else "VOID",
    len(judges), len(cold), len(foreign)))
if cold:
    c = cold[-1]
    print("  pp80k judge line: %s generated in %s ms (%s tok/s), drafts accepted %s of %s" % (
        c.group(4), c.group(5), c.group(6), c.group(7), c.group(8)))

if rec:
    m = rec.get("mem", {})
    print("  MEMORY: wall_s %s | max_rss %s MiB | min_avail %s MiB | max_swap %s MiB | cached_start %s MiB" % (
        rec.get("wall_s"), m.get("max_rss_mib"), m.get("min_avail_mib"),
        m.get("max_swap_used_mib"), m.get("cached_start_mib")))
    print("  MAX VRAM per card: %s" % (m.get("max_vram_mib") or "?"))

last = timing_fields(text[tid[-1].start():text.find("\n", tid[-1].start())])
lo = tid[-1].end()
block = [m for m in prof if m.start() >= lo]
v1 = v0 = None
for m in block:
    st = 0 if m.group(1) in (None, "", "0") else int(m.group(1))
    vals, total, pwin, _, _ = parse_profile(m.group(2))
    if st == 0:
        v0 = vals
    elif st == 1:
        v1 = vals
if v0 and v1:
    w0, w1 = sum(v0[k] for k in WAITS), sum(v1[k] for k in WAITS)
    x0, x1 = sum(v0[k] for k in XFER), sum(v1[k] for k in XFER)
    rem = (last["verify"] or 0.0) - (w0 + x0 + w1 + x1 + (last["stage"] or 0.0))
else:
    w0 = w1 = x0 = x1 = rem = float("nan")

print()
print("  REFERENCE TABLE (parent-verified; not re-read in this window):")
print("    Dec-5 cold pp80k (ws0-baseline-20261205/logs/pp80k-A-engine.log): total %.2f | verify %.2f | reach %.2f | host %.2f | stage %.2f | unaccounted %.2f" % (
    DEC5["total"], DEC5["verify"], DEC5["reach"], DEC5["host"], DEC5["stage"], DEC5["rem"]))
print("    2026-12-08 box-state hunt: A %.2f | B %.2f ms/win (same class)" % (HUNT_A, HUNT_B))
print("    tonight same-shape legs (parent-verified): unaccounted %.1f-%.1f ms/win, GPU-reach flat ~%.0f" % (
    TON[0], TON[1], TONIGHT_REACH))
print("    THIS leg (observer mode): total %.2f | verify %.2f | reach %.2f | host %.2f | stage %.2f | unaccounted %.2f" % (
    last["ms"] or 0.0, last["verify"] or 0.0, last["reach"] or 0.0, last["host"] or 0.0,
    last["stage"] or 0.0, rem))
print()
print("  SHIFT vs Dec-5 (sign only; totals are observer-inflated):")
print("    total %+.2f (%.2f -> %.2f) | verify %+.2f | GPU-reach %+.2f | unaccounted %+.2f" % (
    (last["ms"] or 0.0) - DEC5["total"], DEC5["total"], last["ms"] or 0.0,
    (last["verify"] or 0.0) - DEC5["verify"],
    (last["reach"] or 0.0) - DEC5["reach"],
    rem - DEC5["rem"]))
print("    tonight-band cross-check: unaccounted %.2f vs tonight %.1f-%.1f (%+.2f to %+.2f)" % (
    rem, TON[0], TON[1], rem - TON[0], rem - TON[1]))
print()
print("  CAVEAT: STRATA_VERIFY_PROFILE=1 disables fusions (verify.cpp:1409,1734,2215,2422,2455,2475).")
print("  Read the stage split, not this leg's total ms/win, as the measurement.")
print("  fill-mib read: %s | leg rc: %s | prod restored: %s" % (fill, leg_rc, "1" if restored == "1" else "0"))
PYEOF

say "GPU stage-profile diagnostic window done"
if [ "$RESTORED" = 1 ]; then exit 0; else exit 1; fi
