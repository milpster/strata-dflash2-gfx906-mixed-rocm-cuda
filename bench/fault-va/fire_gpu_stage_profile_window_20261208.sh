#!/usr/bin/env bash
# fire_gpu_stage_profile_window_20261208.sh - OPERATOR-SIGNED ONE-PROD-DOWN
# three-phase window: (A1) clean Dec-5-class replay boot with NO profiler,
# (A2) profile decomposition boot with STRATA_VERIFY_PROFILE=1, (A3) the CUDA
# conversation-snapshot ctest micro-run while the 3080 is free. ARMED, UNFIRED:
# this arming step only writes and verifies the file. A dedicated fire-runner
# fires it under the operator's GO; the parent session must be SILENT for the
# legs (parent model calls ride :8009 and poison a per-pass read - the
# 2026-12-08 contamination lesson).
#
# QUESTION (operator-signed): without any observer overhead, does a clean boot
# reproduce the Dec-5 ms/win class? And WHERE does the ~35 ms/window
# unattributed verify remainder sit - stage 0 or stage 1 of the 30/18 layer
# split - now that the profiler's fusion-disabling cost is measured in a
# separate leg instead of being mixed into the headline number? Dec-5 cold
# pp80k: 75.22 ms/win, verify 57.68 - (GPU-reach 20.11 + host 8.21 + stage
# 0.04) = 29.32 unaccounted. Tonight's same-shape legs: ~34.9-35.5
# unaccounted; GPU-reach itself is FLAT ~20 ms/win across both eras.
# NOTE (oracle phase-C, run/a1-audit-20261208/AUDIT-phaseC.md 8): phase-C
# SUPERSEDED both framings - verify is fully covered by the stage profile (the
# "remainder" is per-layer GPU compute, not unattributed) and the "third class"
# is the GEN_ANCHOR=1 variant of ad834eb0. Kept as the record of the question.
#
# WHY TWO BOOTS (the round-1 observer caveat made load-bearing):
#   STRATA_VERIFY_PROFILE=1 makes Verifier::profile_report() measure, but it
#   also gates OFF df_branch (verify.cpp:1409), conv/ab fusion (:1734), shared
#   stream (:2215), wait fusion (:2422), row copy (:2455) and hit combine
#   (:2475). A profiled leg's total ms/win is therefore inflated and CANNOT be
#   the Dec-5-replay number. So:
#     A1 "clean"     - no STRATA_VERIFY_PROFILE anywhere in the boot env; the
#                      pp80k first-request leg's ms/win is the replay number
#                      (compared with Dec-5 75.2-76.6 and hunt 81.64/83.04).
#     A2 "profile"   - the same tuple + STRATA_VERIFY_PROFILE=1; only the
#                      stage0/stage1 decomposition and the remainder verdict
#                      are read from it (phase-C: the verdict is
#                      PROFILE-COVERS-VERIFY). Its class line is recorded but is
#                      NEVER a verdict input (fusions are off, so acceptance
#                      can differ by construction).
#   Everything else (tuple, corpus, fill, first-request protocol, class gate
#   shape) is identical between the legs.
#
# PHASES (sequential inside ONE prod-down event):
#   P0  identity gate (read-only, BEFORE the trap and BEFORE any prod touch):
#       engine sha256 76fdc2f4..., launcher md5, prod config, compare driver,
#       corpus sha; a miss exits 3 with prod untouched.
#   P0b stop prod via ./stop-prod.sh (SEPARATE invocation); settle 30 s;
#       bootstate row. Occupied port after stop => RESTORED=1, exit 2 (the
#       half-stopped-prod rule: never boot a second prod over a live engine).
#   A1  clean boot through the promoted launcher with the window config
#       (only the engine log path differs from prod); identity proof
#       exe-sha + ASSERT STRATA_VERIFY_PROFILE ABSENT from /proc/<pid>/environ;
#       pp80k first-request leg (SC_LEG_MODE=first); STRICT class gate
#       (sha ad834eb0 + 174 of 212 + foreign=0). A miss is a REAL box-state
#       finding: print loudly, keep going.
#   stop (./stop-prod.sh, separate invocation), settle 30 s, bootstate row.
#   A2  profile boot (export STRATA_VERIFY_PROFILE=1; identity proof exe-sha +
#       PRESENCE in /proc/<pid>/environ); pp80k first-request leg; class line
#       labelled CLASS-OBSERVER-FLAGGED (recorded, not a verdict input).
#   stop (./stop-prod.sh, separate invocation).
#   A3  CUDA snapshot ctest md5 gate + the three anchored ctests on the free
#       RTX 3080 (cloned from fire_cuda_ctest_micro_window_20261208.sh). A gate
#       miss SKIPS this phase with a loud note - the legs are already banked,
#       so it never aborts the window and never touches prod.
#   A4  EXPLICIT prod restore (on-disk stop-prod.sh then the promoted launcher,
#       health + 20 s quiet, RESTORED=1) BEFORE the analyzer, then: A1 replay
#       table, A2 decomposition + attribution verdict, observer class line,
#       ctest rc table + first failing line per test, and the overall verdict
#       block (box state / attribution / ctest progress).
#   The EXIT/INT/TERM trap restores prod on every un-flagged exit path.
#
#   RUN_A1=0 (PHASE-B re-fire): the A1 clean leg is ALREADY BANKED in
#   bench/fault-va/out/gpu-stage-profile-20261208/a1-clean from the 15:03
#   window. Then the A1 boot/leg/class gate are skipped, P0b stop+settle still
#   runs, A2 is the first boot, and the analyzer reads the banked A1 record +
#   engine log and labels that table "A1 TABLE FROM BANKED 15:03 WINDOW".
#   Everything else (ctest phase, restore, verdict) is unchanged.
#
# WHERE STRATA_VERIFY_PROFILE COMES FROM (read from the code, round 1):
#   - verify.cpp:1147  prof_on_ = std::getenv("STRATA_VERIFY_PROFILE") != nullptr
#   - serve/server.py:4751  child_env(): env = dict(os.environ), then cfg["env"]
#     overrides (:4760). The prod config env does NOT name the variable, so an
#     EXPORTED value reaches the engine; an unset value is provably absent.
#   - the launcher's for-loop (line 112) forwards the variable to the HELPER;
#     the engine inherits it through server.py. Hence the per-leg /proc environ
#     proof below is the authority, not the shell export.
#   - AUTHORITATIVE carrier for these window legs = the config JSON env block:
#     the server overlays cfg["env"] as str(v) onto dict(os.environ)
#     (run/port0218-server/serve/server.py:4760-4761), so prep_config writes
#     env["STRATA_VERIFY_PROFILE"]="1" for A2 and pops it for A1. The launcher's
#     scrub loop (:94) never touches the key; the shell export is kept only as
#     documentation of intent.
#   - engine stderr (where profile lines print) is the config "log"
#     (serve/server.py:1441 `stderr=self.log`; StrataEngine log=cfg["log"]),
#     which is why each leg gets its own window config with the log redirected
#     into the leg dir (launcher STRATA_PROD_CONFIG knob, launcher line 47).
#
# PROFILE LINE FORMAT (src/program/generate.cpp:23109-23110 calling
# Verifier::profile_report(), src/core/verify.cpp:2735-2757):
#   "strata decode GPU stages (ms/window): GDN layers: <name> %.2f ... |
#    QSA layers: <name> %.2f ... | total %.2f ms/window over %lld windows"
#   stage N (N>0) uses "strata decode GPU stages, stage N (ms/window):".
#   Only positive fields print; names may contain spaces; GDN and QSA repeat
#   the same name list, so the analyzer sums the two families per field and
#   keeps "| total" as the cross-check.
#
# MECHANICS REUSED FROM: bench/fault-va/fire_boxspeed_costshift_window_20261208.sh
# (prep/leg via bench/fault-va/speed_compare_20261209.sh, bootstate.tsv,
# class guard, records.py table, restore-before-analyzer, the restoring trap)
# and bench/fault-va/fire_cuda_ctest_micro_window_20261208.sh (ctest md5 gate,
# the three -R ^name$ runs with CUDA_VISIBLE_DEVICES=0 and timeout 360, .out
# capture, rc table).
#
# SINGLE ARM ("champ" = prod-as-is): engine run/candidate-pin-20261209-anchorfix-k1/
# rpcw-hip/strata (sha256 76fdc2f4...), launcher
# launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh, helper fill 7500
# (STRATA_PROD_HELPER_FILL_MIB, the launcher's default),
# prod-config-20261208-park-gain-60000-ram-2048-armed.json, :8009.
#
# STOP/BOOT DISCIPLINE: stop and boot are separate invocations; teardown is the
# on-disk ./stop-prod.sh (supervisor state file first, then its own orphan
# sweep). This file carries NO inline pattern-kill of any kind; it only reads
# /proc to identify pids. Engine elogs carry NUL bytes: every read strips them.
#
# Expected wall: ~25-30 min, anchored on measurements: the 2026-12-08 hunt
# (2 boots + 2 legs + settle) measured 18 min, the ctest micro window measured
# 88 s; this window is that hunt shape plus ~30 s extra settle plus the ctest
# block (~2-4 min by the ctest script's convention), so ~25-30 min.
#
# NEVER RUN THIS FILE FROM THE ARMING STEP. Commit armed, unfired.
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
ROOT=/mnt/srcds/Strata
W=$ROOT/bench/fault-va/speed_compare_20261209.sh
RPC=$ROOT/bench/ab-v0210/rpcprof
PY=$ROOT/.venv/bin/python
# resolve leg records across per-run + flat layouts, refusing .INVALID records
. "$ROOT/bench/fault-va/leg_record_resolve.sh"
rec_of() { leg_record_resolve "$1/records" "cmp-$ARM-p1-pp80k.json"; }   # R2: no flat fallback (empty = INVALID/MISSING)
OUT=$ROOT/bench/fault-va/out/gpu-stage-profile-20261208
# PHASE-B re-fire switch: RUN_A1=0 skips the A1 clean boot (its evidence is
# banked in $OUT/a1-clean from the 15:03 window) and makes A2 the first boot;
# every other phase, including the analyzer, is unchanged. RUN_A1=1 behaves
# exactly as before this switch existed (default).
RUN_A1=${RUN_A1:-1}
# PHASE-C switches (2026-12-08, oracle AUDIT-phaseC.md): RUN_A0=1 adds the
# anchor-off control boot; RUN_A2=0 / RUN_CTEST=0 skip the profile and ctest
# phases; TEXTS_DIR=<any non-empty value> switches ab9_driver's --texts-dir on
# (bench/ab-v0210/rpcprof/ab9_driver.py:343) and texts land in <legdir>/texts.
# Defaults reproduce the pre-phase-C behaviour byte-for-byte.
RUN_A0=${RUN_A0:-0}
RUN_A2=${RUN_A2:-1}
RUN_CTEST=${RUN_CTEST:-1}
TEXTS_DIR=${TEXTS_DIR:-}
A0=$OUT/a0-anchoroff
A1=$OUT/a1-clean
A2=$OUT/a2-profile
CTEST_OUT=$OUT/ctest
TSV=$OUT/bootstate.tsv
WINRUN=$OUT/run
ARM=champ
ENG=$ROOT/run/candidate-pin-20261209-anchorfix-k1/rpcw-hip/strata
ENG_SHA=76fdc2f4f5bac498f70569183e27189fc788033dc8fa0d07e4fdd3d67f8346ba
LAUNCHER=$ROOT/launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
LAUNCHER_MD5=2671f06abe4f7d7dbf997f50055838d9
PROD_CFG=$ROOT/prod-config-20261208-park-gain-60000-ram-2048-armed.json
HELPER=$ROOT/run/candidate-pin-20261209-anchorfix-k1/rpcw-cuda/strata-expert-helper
RESTORE_LOG=$ROOT/logs/prod-post-gpu-stage-profile-20261208.log
CORPUS=$RPC/out/port-ab-20261123/corpus/pp80k.ctx442851.bin
CORPUS_SHA=e0f53e971c3d10e2c9d0935736ad8157cf0cc10e759f03ff5b87062a9afdddbb
# Era-A reference sha, full 64 hex, read from an on-disk era-A record:
# bench/ab-v0210/rpcprof/out/ws0-baseline-20261205/CHAMP-A-pp80k.json ("sha256").
# GEN_ANCHOR=0 class. Never truncated in this script.
AD834E_SHA=ad834eb0548476cf472bd9c217105344f6415f976271dd5064f4b232d42b60db
# The GEN_ANCHOR=1 variant of the same class. The prod CONFIG env carries
# STRATA_GEN_ANCHOR=1 (prod-config-20261208-park-gain-60000-ram-2048-armed.json),
# overlaid by serve/server.py:4751 + 4760-4761 (run/port0218-server copy), so
# prod's cold completion is this sha.
ANCHOR_SHA=1f2fa2674c760b00544380e9f0ab70ff8e0835041e3ec32de97e3e9ab1a375aa
CUDA_BUILD=/mnt/srcds/Strata-wt-helper-ipc/build-cuda-check
CUDA_BIN=$CUDA_BUILD/conversation_snapshot_test
CUDA_BIN_MD5=08baaff0618ba5fd605efe75ba689c65
CTESTS=(conversation_snapshot_test conversation_snapshot_test_ckpt_async conversation_snapshot_test_ckpt_vram_slots)
say() { echo "[$(date +%H:%M:%S)] $*"; }

# Identify a process by /proc exe identity (cloned from speed_compare_20261209.sh).
# Read-only; no pattern matching of command lines.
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
# IDENTITY GATE. Read-only and BEFORE the trap exists, so a miss exits 3 with
# prod never touched (the trap could otherwise boot a second prod).
gate_identity() {
  local bad=0 a
  say "PHASE 0: IDENTITY GATE (read-only; prod is not touched until it passes)"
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
mkdir -p "$OUT" "$A1" "$A2" "$A0" "$CTEST_OUT" "$WINRUN"
[ -f "$TSV" ] || printf 'tag\tts\tmemfree_mib\tmemavail_mib\tcached_mib\tbuffers_mib\tshmem_mib\tshmem_plus_buffers_mib\tswap_used_mib\tmemtotal_mib\n' > "$TSV"

# --------------------------------------------------------------- RESTORE PATH
# Idempotent prod restore: the explicit phase-A4 restore sets RESTORED=1, after
# which the EXIT trap is a no-op. Restore = stop (on-disk ./stop-prod.sh, its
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
# Trap discipline (oracle 2026-12-08 C3, two flaws fixed):
#   - a TERM used to run restore_prod and then RETURN into the remaining phases
#     with prod up; now INT/TERM restore and stop the window with exit 130.
#   - the fire-runner cannot see the script's $? through setsid nohup; the EXIT
#     trap now writes it to $OUT/exit.code and prints "WINDOW EXIT <rc>" last.
# restore_prod is idempotent (RESTORED=1), so the EXIT trap never double-restores.
on_signal() {
  say "SIGNAL $1 - restoring prod, then stopping the window (exit 130)"
  restore_prod
  exit 130
}
on_exit() {
  local rc=$?
  if [ "$RESTORED" != 1 ]; then
    say "EXIT trap: prod not restored yet - safety restore"
    restore_prod
  fi
  printf '%s\n' "$rc" > "$OUT/exit.code"
  say "WINDOW EXIT $rc"
  return "$rc"
}
trap on_exit EXIT
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM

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

# Window config: the prod config byte-for-byte except "log" (into the leg dir),
# "trial_note" and, in mode a2 only, env["STRATA_VERIFY_PROFILE"]="1".
# mode=a1: the config env MUST NOT name STRATA_VERIFY_PROFILE (popped).
# mode=a2: the config env is the AUTHORITATIVE carrier of the profiler flag
# (serve/server.py:4760-4761 overlays cfg["env"] onto dict(os.environ)).
# A diff guard rejects any other key or env delta. Sets WCFG and WCFG_VERIFY.
prep_config() {
  local base=$1 mode=$2 cfg=$1/bootcfg/prod-window-config.json elog=$1/logs/cmp-$ARM.engine.log
  mkdir -p "$1/bootcfg" "$1/logs" "$1/records" "$1/run"
  if [ -f "$elog" ]; then mv "$elog" "$elog.prev-$(date +%Y%m%d-%H%M%S)"; fi
  "$PY" - "$PROD_CFG" "$cfg" "$elog" "$base" "$mode" <<'PYEOF'
import json, sys
src, dst, elog, base, mode = sys.argv[1:6]
base_cfg = json.load(open(src))
win = json.loads(json.dumps(base_cfg))
win["log"] = elog
if mode == "a2":
    e = win.setdefault("env", {})
    e["STRATA_VERIFY_PROFILE"] = "1"
elif mode == "a0":
    # Anchor-off control. STRATA_GEN_ANCHOR is carried by the CONFIG env block;
    # the launcher export (anchorfix:69-71) is only the value the config
    # overrides. serve/server.py:4751 starts from dict(os.environ) and
    # :4760-4761 assigns cfg["env"] over it, so this "0" wins.
    e = win.setdefault("env", {})
    e.pop("STRATA_VERIFY_PROFILE", None)
    e["STRATA_GEN_ANCHOR"] = "0"
elif isinstance(win.get("env"), dict):
    win["env"].pop("STRATA_VERIFY_PROFILE", None)
win["trial_note"] = (win.get("trial_note", "") +
    " | GPU STAGE-PROFILE ONE-PROD-DOWN WINDOW 2026-12-08: prod tuple as-is except this "
    "engine log path; leg dir " + base + ". A1 runs without the profiler, A2 with "
    "STRATA_VERIFY_PROFILE=1 (observer mode: fusions off), A3 is the CUDA ctest micro-run.")
allowed = {"log", "trial_note", "env"} if mode in ("a2", "a0") else {"log", "trial_note"}
diff = sorted(k for k in set(base_cfg) | set(win) if base_cfg.get(k) != win.get(k))
extra = [k for k in diff if k not in allowed]
if extra:
    print("CONFIG PREP ABORT: unexpected keys differ:", extra)
    sys.exit(2)
# env guard: the ONLY permitted env deltas are the A2 STRATA_VERIFY_PROFILE=1
# and the A0 STRATA_GEN_ANCHOR=0 carriers.
b_env = dict(base_cfg.get("env") or {})
w_env = dict(win.get("env") or {})
b_env.pop("STRATA_VERIFY_PROFILE", None)
b_env.pop("STRATA_GEN_ANCHOR", None)
if mode == "a2":
    if w_env.get("STRATA_VERIFY_PROFILE") != "1":
        print("CONFIG PREP ABORT: A2 env did not get STRATA_VERIFY_PROFILE=1")
        sys.exit(2)
elif mode == "a0":
    if w_env.get("STRATA_GEN_ANCHOR") != "0":
        print("CONFIG PREP ABORT: A0 env did not get STRATA_GEN_ANCHOR=0")
        sys.exit(2)
elif "STRATA_VERIFY_PROFILE" in w_env:
    print("CONFIG PREP ABORT: A1 env still names STRATA_VERIFY_PROFILE")
    sys.exit(2)
w_env.pop("STRATA_VERIFY_PROFILE", None)
w_env.pop("STRATA_GEN_ANCHOR", None)
if b_env != w_env:
    print("CONFIG PREP ABORT: unexpected env delta beyond STRATA_VERIFY_PROFILE/STRATA_GEN_ANCHOR")
    sys.exit(2)
json.dump(win, open(dst, "w"), indent=1)
print("window config:", dst, "| mode:", mode)
print("changed keys vs prod config:", diff)
print("prod cfg env names STRATA_VERIFY_PROFILE:", "STRATA_VERIFY_PROFILE" in (base_cfg.get("env") or {}))
print("VERIFY in config env:", "STRATA_VERIFY_PROFILE" in (win.get("env") or {}))
print("config env STRATA_VERIFY_PROFILE value:", (win.get("env") or {}).get("STRATA_VERIFY_PROFILE", "<absent>"))
print("config env STRATA_GEN_ANCHOR value:", (win.get("env") or {}).get("STRATA_GEN_ANCHOR", "<absent>"))
print("engine exe:", win.get("exe"))
print("layer_split:", win.get("layer_split"), "| port:", win.get("port"), "| log:", win["log"])
PYEOF
  [ "$?" = 0 ] || { say "WINDOW CONFIG PREP FAILED for $base"; return 1; }
  WCFG=$cfg
  WCFG_VERIFY=$("$PY" -c 'import json,sys;print("True" if "STRATA_VERIFY_PROFILE" in (json.load(open(sys.argv[1])).get("env") or {}) else "False")' "$cfg") || return 1
  WCFG_ANCHOR=$("$PY" -c 'import json,sys;print((json.load(open(sys.argv[1])).get("env") or {}).get("STRATA_GEN_ANCHOR","<absent>"))' "$cfg") || return 1
  say "leg config $base ($mode): $cfg (sha256 $(sha256sum "$cfg" | awk '{print $1}')) | VERIFY in config env: $WCFG_VERIFY | GEN_ANCHOR in config env: $WCFG_ANCHOR"
  return 0
}

# Boot the prod-as-is tuple through the promoted launcher. The launcher's own
# exported-env pass-through (line 112) forwards STRATA_VERIFY_PROFILE to the
# helper; the engine inherits the same exported value via server.py:4751, and
# the per-leg /proc environ proof below decides whether the boot is what it says.
boot_window() {
  local log=$1
  say "  boot text: setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > $log"
  setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > "$log" 2>&1 < /dev/null &
  local i h=""
  for i in $(seq 1 180); do
    h=$(curl -fsS -m 3 http://127.0.0.1:8009/health 2>/dev/null | head -c 12 || true)
    [ -n "$h" ] && { say "healthy after ~$((i*5))s"; return 0; }
    sleep 5
  done
  say "NOT HEALTHY - launcher log tail:"; tail -10 "$log"
  return 1
}

# Count "NAME=" entries in a pid's environ. /proc/<pid>/environ is a single
# NUL-SEPARATED block: split on NUL first, then grep the anchored name.
# 2026-12-08 15:09 false abort: a leading `tr -d '\0'` deleted the separators,
# collapsed the whole block into one line, and the anchored grep then matched
# ONLY the first environ entry - a false zero on a correct A2 boot.
proc_environ_count() {
  local pid=$1 name=$2
  tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -c "^$name=" || true
}

# The VALUE of one environ entry, same NUL-split rule (never tr -d: that
# collapses the block and matches only the first entry - the 15:09 lesson).
proc_environ_value() {
  local pid=$1 name=$2
  tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null \
    | sed -n "s/^$name=//p" | tail -1
}

# Anchor detection. STRATA_GEN_ANCHOR is carried by the CONFIG env block
# (prod-config-20261208-park-gain-60000-ram-2048-armed.json sets it to 1) and
# overlaid by serve/server.py:4751 + 4760-4761 (run/port0218-server copy);
# the launcher export (anchorfix:69-71) is only the value the config overrides.
# /proc/<pid>/environ is therefore the ground truth for what the ENGINE runs.
# An EMPTY read is a probe FAILURE (unreadable or absent environ), never a
# silent anchor-off: a false 0 would turn an A1 probe failure into a false
# CLASS-MISS. A present value of "0" is a valid anchor-off probe.
LEG_ANCHOR=""
anchor_read() {
  local v
  v=$(proc_environ_value "$EPID" STRATA_GEN_ANCHOR)
  if [ -z "$v" ]; then
    LEG_ANCHOR=""
    say "ANCHOR-PROBE-FAIL: STRATA_GEN_ANCHOR unreadable/absent in /proc/${EPID:-?}/environ - anchor UNKNOWN (not anchor-off)"
    return 1
  fi
  if [ "$v" = 1 ]; then LEG_ANCHOR=1; else LEG_ANCHOR=0; fi
  say "anchor proof: STRATA_GEN_ANCHOR='$v' in /proc/$EPID/environ -> LEG_ANCHOR=$LEG_ANCHOR"
  return 0
}

# Boot identity proof: live exe sha + the per-phase STRATA_VERIFY_PROFILE
# environ assertion. mode=absent for A1, mode=present for A2. Abort on failure.
EPID=""
engine_identity() {
  local mode=$1 n es
  EPID=$(enginepid "$ENG") || { say "engine pid not found after health"; return 1; }
  say "engine pid $EPID | /proc/$EPID/exe -> $(readlink -f /proc/$EPID/exe)"
  es=$(sha256sum "$(readlink -f /proc/$EPID/exe)" | awk '{print $1}')
  if [ "$es" != "$ENG_SHA" ]; then say "LIVE ENGINE SHA MISMATCH: $es"; return 1; fi
  # D4 fail-closed (round 4): a failed anchor probe is an IDENTITY failure -
  # the leg cannot be labelled, so the boot path aborts like any other identity
  # miss. Banked mode never probes and is unaffected.
  anchor_read || { say "ANCHOR PROBE FAILED - identity failure for this boot, aborting the leg"; return 1; }
  n=$(proc_environ_count "$EPID" STRATA_VERIFY_PROFILE)
  if [ "$mode" = absent ]; then
    if [ "$n" != 0 ]; then
      say "STRATA_VERIFY_PROFILE PRESENT in the CLEAN boot's engine env ($n occurrence(s)) - abort"
      return 1
    fi
    say "identity OK: engine sha $ENG_SHA | STRATA_VERIFY_PROFILE ABSENT from /proc/$EPID/environ (count 0)"
  else
    if [ "$n" != 1 ]; then
      say "STRATA_VERIFY_PROFILE missing from /proc/$EPID/environ ($n) - the profile leg would measure nothing; abort"
      return 1
    fi
    say "identity OK: engine sha $ENG_SHA | STRATA_VERIFY_PROFILE PRESENT in /proc/$EPID/environ (count 1)"
  fi
  return 0
}

# Fill read: the live helper argv is authoritative for this boot path (the hunt
# script's quoted plan-file parse cannot apply - the prod launcher has no plan
# file). The quoted parse stays as a fallback if a plan file ever exists.
FILL=""
fill_read() {
  local hpid f
  hpid=$(helppid "$HELPER" || true)
  f=""
  if [ -n "$hpid" ]; then
    f=$(tr '\0' '\n' < /proc/$hpid/cmdline | awk '/^--fill-mib$/{getline; print; exit}')
  fi
  if [ -z "$f" ] && [ -f "$WINRUN/cmp-$ARM.env" ]; then
    f=$(sed -n 's/.*--fill-mib "\([0-9]\{1,\}\)".*/\1/p;s/.*--fill-mib \([0-9]\{1,\}\).*/\1/p' "$WINRUN/cmp-$ARM.env" 2>/dev/null | head -1)
  fi
  [ -n "$f" ] || f=READ-UNAVAILABLE
  FILL=$f
  if [ "$FILL" = 7500 ]; then
    say "helper pid ${hpid:-?} fill-mib=$FILL (Dec-5 class OK; from the helper argv)"
  elif [ "$FILL" = READ-UNAVAILABLE ]; then
    say "WARNING helper fill-mib=READ-UNAVAILABLE (helper pid ${hpid:-none}); Dec-5 class needs 7500"
  else
    say "WARNING helper fill-mib=$FILL (Dec-5 class needs 7500)"
  fi
}

# Helper residency for the class line (phase-C gate rule: every class line
# carries fill-mib AND residency beside the sha). The engine's cold-fill line
# prints the field verbatim, e.g.
#   strata generate: STRATA_COLD_FILL=3: streamed set 9493 pairs (11149 VRAM-,
#   3934 helper-resident excluded), cap ...
# (verbatim from a1-clean/logs/cmp-champ.engine.log; era split 7500 -> 3934,
# 7000 -> 3683). It lives in the ENGINE log, not the helper log.
RES=""
residency_read() {
  local elog=$1 v
  v=$(tr -d '\0' < "$elog" 2>/dev/null | grep -a 'helper-resident' | tail -1 \
      | sed -n 's/.*(\([0-9]\{1,\}\) helper-resident.*/\1/p')
  [ -n "$v" ] || v="n/a"
  RES=$v
  say "helper residency: resident=$RES (engine log $elog; field '<N> helper-resident excluded')"
}

# ab9_driver requires an hlog path; link the launcher's own helper log so the
# leg's helper-side timing lands in the same byte window.
link_helper_log() {
  local legdir=$1 real
  real=$(ls -t $ROOT/logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-*-helper.log 2>/dev/null | head -1)
  if [ -n "$real" ]; then
    ln -sfn "$real" "$legdir/logs/cmp-$ARM-helper.log"
    say "helper log linked: $legdir/logs/cmp-$ARM-helper.log -> $real"
  else
    say "WARNING no launcher helper log found (hlog slice empty; the leg still runs)"
  fi
}

# One pp80k leg as the boot's FIRST request, through the established driver.
# Default (TEXTS_DIR empty): the compare driver exactly as before - the same call
# the pre-phase-C windows made. With TEXTS_DIR set, ab9_driver is called
# directly with the identical argument set the compare driver uses for
# LEG_MODE=first (speed_compare_20261209.sh leg branch: --arm cmp-$ARM --leg
# p1-pp80k --kind prefill --ctx 442851 --max-tokens 512) PLUS --texts-dir
# (bench/ab-v0210/rpcprof/ab9_driver.py:343), writing into <legdir>/texts.
# The flag lives in ab9_driver only; the compare driver does not forward one.
LEG_RC=0
run_leg() {
  local legdir=$1
  if [ -n "$TEXTS_DIR" ]; then
    mkdir -p "$legdir/texts"
    say "texts ON: --texts-dir $legdir/texts (ab9_driver.py:343; TEXTS_DIR='$TEXTS_DIR' is the switch)"
    timeout 3600 "$PY" "$RPC/ab9_driver.py" --arm "cmp-$ARM" --leg "p1-pp80k" --kind prefill \
        --ctx 442851 --prompt-file "$CORPUS" --max-tokens 512 \
        --out "$legdir/records" --elog "$legdir/logs/cmp-$ARM.engine.log" \
        --hlog "$legdir/logs/cmp-$ARM-helper.log" \
        --url http://127.0.0.1:8009/v1/chat/completions --engine-pid "$EPID" \
        --texts-dir "$legdir/texts"
    LEG_RC=$?
    # D5: the direct call is not the compare driver, so repeat its record
    # landed check (speed_compare_20261209.sh prints the record summary; a
    # missing record there means the leg produced nothing usable).
    if _rec=$(rec_of "$legdir"); then
      "$PY" -c "
import json
d = json.load(open('$_rec'))
print('  wall_s:', d.get('wall_s'), '| sha256:', str(d.get('sha256'))[:16], '| max_swap:', d.get('mem', {}).get('max_swap_used_mib'))
" || true
    else
      say "  FAIL: leg record INVALID or MISSING: $legdir/records/cmp-$ARM-p1-pp80k.json"
      LEG_RC=1
    fi
  else
    SC_LEG_MODE=first SCBASE="$legdir" SCCACHE_ROOT="$legdir/cache-root" bash "$W" leg "$ARM" 1
    LEG_RC=$?
  fi
  say "leg rc $LEG_RC"
  return $LEG_RC
}

judge_lines() {
  local elog=$1
  say "----- judge: drafts accepted (elog NUL-stripped) -----"
  tr -d '\0' < "$elog" | grep -a 'drafts accepted' | tail -5 | cut -c1-240
  say "----- judge: decode timing lines -----"
  tr -d '\0' < "$elog" | grep -a 'strata decode timing' | tail -3 | cut -c1-260
  say "----- judge: GPU stage profile lines (stage 0, then each stage N) -----"
  tr -d '\0' < "$elog" | grep -a 'strata decode GPU stages' | tail -6 | cut -c1-400
}

# Class gate. mode=strict (A1 and the A0 anchor-off control): the expected sha
# is ANCHOR-AWARE (phase-C, AUDIT-phaseC.md section 7.3): GEN_ANCHOR=1 ->
# 1f2fa267 (prod's launcher exports it), GEN_ANCHOR=0 -> ad834eb0 (era A). The
# expected sha, 174 of 212 and foreign=0 are required; a miss is a real
# box-state finding, printed loudly and NOT fatal.
# mode=observer (A2): record sha/acceptance only; the class CANNOT be a verdict
# input because profiling disables fusions.
# anchor: 1|0 from /proc (LEG_ANCHOR); tag names the leg for the print.
class_gate() {
  # D4 fix (round 4): UNSET-only default with an EMPTY final fallback. The ':-'
  # form collapsed an empty 4th argument to 1 and made the -z guard dead code;
  # an unknown anchor must never default to ON (oracle expansion proof).
  local rec=$1 elog=$2 mode=$3 anchor=${4-${LEG_ANCHOR-}} tag=${5:-A1} req_anchor=${6:-}
  local sha line total foreign stats exp match alab
  sha=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1])).get('sha256',''))" "$rec" 2>/dev/null)
  line=$(tr -d '\0' < "$elog" | grep -a 'prompt 80066 tokens' | tail -1 | cut -c1-300)
  # REQUESTS + FOREIGN come from the RECORD JSON and the harness's own rule,
  # bench/ab-v0210/rpcprof/records.py:196-234 foreign_passes (oracle 2026-12-08
  # C2e) - NOT from counting raw prompt lines. One request here produces TWO
  # serve passes (the 80066 cold read plus the server's 80341 continuation), so
  # prompt lines are not requests. The rule: the first pass anchors the leg; a
  # pass is OWN if it repeats a prompt or satisfies prev_prompt < p <=
  # prev_prompt + prev_gen + REPLAY_SLACK_TOKENS (64). The band analyzer adds
  # that a reused==0 pass is never absorbed, so a cold stray stays foreign.
  stats=$("$PY" - "$RPC" "$rec" <<'PYEOF'
import json, sys
rpc, rec_path = sys.argv[1:3]
sys.path.insert(0, rpc)
import records
rec = json.load(open(rec_path))
passes = records.leg_passes(rec)
foreign = {p["index"] for p in records.foreign_passes(passes)}
foreign |= {p["index"] for p in passes[1:] if p["reused"] == 0}
print("%d\t%d" % (len(rec.get("requests") or []), len(foreign)))
PYEOF
)
  [ "$?" = 0 ] || { say "CLASS STATS FAILED for $rec (record or elog unreadable)"; return 1; }
  IFS=$'\t' read -r total foreign <<< "$stats"
  if [ "$mode" = strict ]; then
    # D4: no probed anchor is NOT anchor-off. Refuse to certify rather than
    # let a probe failure read as the anchor-off class.
    if [ -z "$anchor" ]; then
      say "!!!!!!!! $tag ANCHOR-PROBE-FAIL: no probed anchor (unreadable environ) - class NOT certified"
      return 1
    fi
    # D2: a control leg must be PROVEN anchor-off; if the carrier failed the
    # leg is a duplicate A1 and certifying it would launder a broken knob.
    if [ -n "$req_anchor" ] && [ "$anchor" != "$req_anchor" ]; then
      say "!!!!!!!! A0 GATE FAIL: anchor still ON (carrier failed) - leg is a duplicate A1, not a control"
      return 1
    fi
    if [ "$anchor" = 0 ]; then exp=$AD834E_SHA; alab=OFF; else exp=$ANCHOR_SHA; alab=ON; fi
    if [ "$sha" = "$exp" ]; then match=MATCH; else match=UNEXPECTED; fi
    say "CLASS STRICT ($tag): anchor $alab | expected ${exp:0:8} | observed ${sha:0:8} | $match | fill-mib $FILL resident $RES"
    say "  requests ${total} (${foreign} foreign) | $line"
    # D1: 174 of 212 and the sha are both fill-epoch predicates - valid at
    # fill-mib 7500 / resident 3934; the fill-3683 repeat window gives 161 of
    # 243 on the same 80066 request. A drifted or unreadable residency is its
    # own verdict, never a plain CLASS-MISS ("box state").
    if [ "$RES" != 3934 ]; then
      say "!!!!!!!! $tag CLASS-MISS-FILL (fill epoch drifted: resident $RES, acceptance/sha not evaluated as class)"
      say "!!!!!!!!   expected fill-mib 7500 -> resident 3934; observed fill-mib $FILL resident $RES. Recorded and continuing."
      return 1
    fi
    if [ "$match" = MATCH ] && printf '%s' "$line" | grep -q 'drafts accepted 174 of 212' && [ "$foreign" = 0 ]; then
      say "CLASS OK (STRICT, anchor $alab: ${exp:0:8} / 174 of 212 / foreign=0 | fill-mib $FILL resident $RES)"
      return 0
    fi
    say "!!!!!!!! $tag CLASS-MISS (STRICT): the clean boot did NOT reproduce ${exp:0:8} (anchor $alab) / 174 of 212 / foreign=0 at fill-mib $FILL resident 3934"
    say "!!!!!!!!   sha ${sha:0:12}, foreign=$foreign. Recorded and continuing."
    return 1
  fi
  if [ "$anchor" = 0 ]; then exp=$AD834E_SHA; alab=OFF; else exp=$ANCHOR_SHA; alab=ON; fi
  if [ "$sha" = "$exp" ]; then match=MATCH; else match=UNEXPECTED; fi
  say "CLASS-OBSERVER-FLAGGED ($tag profile leg): anchor $alab | expected ${exp:0:8} | observed ${sha:0:8} | $match | fill-mib $FILL resident $RES"
  say "  requests ${total} (${foreign} foreign) | $line"
  say "  (observer leg: sha/acceptance recorded for the record ONLY - NEVER a verdict input)"
  return 0
}

# Stop the just-used boot through the on-disk prod stopper, then wait for quiet.
# Never the compare driver's stop: this boot ran under the prod supervisor,
# which respawns its pair forever and must be TERMed via its state file.
stop_window() {
  local tag=$1 i q=0
  say "stopping the $tag boot via ./stop-prod.sh (separate invocation; no pattern kills here)"
  ./stop-prod.sh 2>&1 | tail -3
  for i in $(seq 1 18); do
    if ! enginepid "$ENG" >/dev/null 2>&1 && ! ss -ltn "sport = :8009" | grep -q 8009; then
      q=1; say "$tag quiet after ~$((i*5))s"; break
    fi
    sleep 5
  done
  [ "$q" = 1 ] || say "WARNING $tag engine/port still up ~90 s after stop-prod.sh - MANUAL CHECK"
}

# CUDA snapshot ctest micro-run, cloned from fire_cuda_ctest_micro_window_20261208.sh.
# Gate miss = SKIP this phase with a loud note; it never aborts the window (the
# legs are already banked) and it never touches prod (prod is already down).
CTEST_STATUS=SKIPPED
ctest_phase() {
  local got t out rc
  mkdir -p "$CTEST_OUT"
  if [ ! -f "$CUDA_BIN" ]; then
    say "SKIP ctest phase: $CUDA_BIN MISSING (md5 gate miss = SKIP, legs already banked, NOT an abort)"
    CTEST_STATUS=MISSING
    return 0
  fi
  got=$(md5sum "$CUDA_BIN" | awk '{print $1}')
  if [ "$got" != "$CUDA_BIN_MD5" ]; then
    say "SKIP ctest phase: md5 $got != $CUDA_BIN_MD5 (gate miss = SKIP, legs already banked, NOT an abort)"
    CTEST_STATUS=MD5-MISMATCH
    return 0
  fi
  say "ctest md5 gate OK ($CUDA_BIN_MD5) - the 3080 is free (prod stopped after A2)"
  : > "$CTEST_OUT/rc.tsv"
  for t in "${CTESTS[@]}"; do
    out="$CTEST_OUT/$t.out"
    say "ctest -R ^$t$  (timeout 360) -> $out"
    CUDA_VISIBLE_DEVICES=0 timeout 360 ctest --test-dir "$CUDA_BUILD" -R "^$t$" --output-on-failure 2>&1 | tee "$out"
    rc=${PIPESTATUS[0]}
    printf '%s\t%s\n' "$t" "$rc" >> "$CTEST_OUT/rc.tsv"
    say "ctest $t rc=$rc"
  done
  CTEST_STATUS=RAN
  say "----- ctest rc summary -----"
  while IFS=$'\t' read -r t rc; do say "  $t rc=$rc"; done < "$CTEST_OUT/rc.tsv"
  say "----- first failing line per variant (grep FAIL/assert) -----"
  for t in "${CTESTS[@]}"; do
    out="$CTEST_OUT/$t.out"
    echo "  $t: $(grep -a -m1 -E 'FAIL|Assertion|assert' "$out" 2>/dev/null || echo 'no FAIL/assert line')"
  done
  return 0
}

# ============================================================== WINDOW START
say "===== ONE-PROD-DOWN WINDOW: A1 clean replay | A2 profile decomposition | A3 ctest micro ====="
say "uname: $(uname -r) | started: $(date -Is)"

# --------------------------------------------------------------- PHASE 0b STOP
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
snapshot a1-pre-boot
settle 30 a1-pre-boot
snapshot a1-pre-boot-settled

# ------------------------------------------------------------------ PHASE A1
A1_BANKED=0
if [ "$RUN_A1" = 1 ]; then
  say "===== PHASE A1: CLEAN boot (NO profiler) - the Dec-5-class replay leg ====="
  prep_config "$A1" a1 || { say "A1 config prep failed - abort"; exit 2; }
  A1CFG=$WCFG; A1CFG_VERIFY=$WCFG_VERIFY
  # The clean boot must have no profiler flag in its environment. Unset it here
  # AND prove absence in the live engine env after boot (engine_identity absent).
  unset STRATA_VERIFY_PROFILE
  if [ "${STRATA_VERIFY_PROFILE+x}" = x ]; then
    say "ABORT: STRATA_VERIFY_PROFILE still set in the A1 phase environment"
    exit 2
  fi
  export STRATA_PROD_CONFIG="$A1CFG"
  export STRATA_PROD_HELPER_FILL_MIB=7500
  say "A1 boot env: STRATA_VERIFY_PROFILE unset/absent | VERIFY in config env: $A1CFG_VERIFY | fill 7500 | config $A1CFG"
  boot_window "$A1/logs/window-launcher.log" || exit 2
  engine_identity absent || exit 2
  A1_ANCHOR=$LEG_ANCHOR
  fill_read; A1_FILL=$FILL
  residency_read "$A1/logs/cmp-$ARM.engine.log"; A1_RES=$RES
  link_helper_log "$A1"
  run_leg "$A1"; A1_LEG_RC=$LEG_RC
  judge_lines "$A1/logs/cmp-$ARM.engine.log"
  if class_gate "$(rec_of "$A1")" "$A1/logs/cmp-$ARM.engine.log" strict "$A1_ANCHOR" A1; then A1_CLASS=1; else A1_CLASS=0; fi
  stop_window A1
else
  # PHASE-B re-fire: the clean leg is already banked from the 15:03 window; do
  # not boot, do not run the leg, do not run the class gate. The analyzer reads
  # the banked record + engine log and prints the banked table.
  A1_BANKED=1
  A1_FILL=BANKED
  A1_RES=BANKED
  A1_LEG_RC=BANKED
  A1_CLASS=BANKED
  # No /proc for a banked leg. The banked engine was booted under the prod
  # CONFIG env, which carries STRATA_GEN_ANCHOR=1 (overlaid at
  # serve/server.py:4751 + 4760-4761; the launcher export at anchorfix:69-71
  # is only the value the config overrides), and its sha is 1f2fa267 = the
  # anchor-on class: treat the anchor as ON (recorded, not probed). Live boots
  # always probe /proc and store the probe result.
  A1_ANCHOR=1
  say "A1 SKIPPED (RUN_A1=0) - banked evidence in $A1 from the 15:03 window"
  say "  banked record:     $A1/records/cmp-$ARM-p1-pp80k.json"
  say "  banked engine log: $A1/logs/cmp-$ARM.engine.log"
  [ -f "$(rec_of "$A1")" ] || { say "A1 BANKED RECORD MISSING - abort (no A1 table possible)"; exit 2; }
  [ -f "$A1/logs/cmp-$ARM.engine.log" ] || { say "A1 BANKED ENGINE LOG MISSING - abort (no A1 table possible)"; exit 2; }
fi

# ------------------------------------------------------------------ PHASE A0
# ANCHOR-OFF control (phase-C): the same tuple, the same first-request pp80k
# leg, with STRATA_GEN_ANCHOR=0 in the config env. Purpose: prove the knob by
# measurement - anchor ON -> 1f2fa267, anchor OFF -> ad834eb0 on one box.
# Precedence: the launcher exports STRATA_GEN_ANCHOR=1 (launcher:69-71), but
# serve/server.py child_env builds env = dict(os.environ) (:4751) and then
# assigns every cfg["env"] item over it (:4760-4761), so the config wins. The
# /proc anchor proof below is the authority, not the export.
A0_CLASS=SKIPPED; A0_ANCHOR=SKIPPED; A0_FILL=SKIPPED; A0_RES=SKIPPED; A0_LEG_RC=SKIPPED
if [ "$RUN_A0" = 1 ]; then
  say "===== PHASE A0: ANCHOR-OFF control boot (STRATA_GEN_ANCHOR=0 in the config env) ====="
  settle 30 a0-pre-boot
  snapshot a0-pre-boot
  prep_config "$A0" a0 || { say "A0 config prep failed - abort"; exit 2; }
  A0CFG=$WCFG; A0CFG_VERIFY=$WCFG_VERIFY; A0CFG_ANCHOR=$WCFG_ANCHOR
  unset STRATA_VERIFY_PROFILE
  export STRATA_PROD_CONFIG="$A0CFG"
  export STRATA_PROD_HELPER_FILL_MIB=7500
  say "A0 boot env: launcher export STRATA_GEN_ANCHOR=1 OVERRIDDEN by config env STRATA_GEN_ANCHOR=$A0CFG_ANCHOR (serve/server.py:4751 + 4760-4761) | VERIFY in config env: $A0CFG_VERIFY | fill 7500"
  boot_window "$A0/logs/window-launcher.log" || exit 2
  engine_identity absent || exit 2
  A0_ANCHOR=$LEG_ANCHOR
  if [ "$A0_ANCHOR" != 0 ]; then
    say "!!!!!!!! A0 ANCHOR NOT APPLIED: /proc shows STRATA_GEN_ANCHOR still ON - this leg would measure the anchor-ON tuple; recorded, the analyzer will say KNOB-INCOMPLETE"
  fi
  fill_read; A0_FILL=$FILL
  residency_read "$A0/logs/cmp-$ARM.engine.log"; A0_RES=$RES
  link_helper_log "$A0"
  run_leg "$A0"; A0_LEG_RC=$LEG_RC
  judge_lines "$A0/logs/cmp-$ARM.engine.log"
  # req_anchor=0 (D2): the A0 label is only valid if the probe PROVES anchor off.
  if class_gate "$(rec_of "$A0")" "$A0/logs/cmp-$ARM.engine.log" strict "$A0_ANCHOR" A0 0; then A0_CLASS=1; else A0_CLASS=0; fi
  stop_window A0
  snapshot a0-post-stop
else
  say "A0 SKIPPED (RUN_A0=0) - no anchor-off control this window"
fi

# ------------------------------------------------------------------ PHASE A2
if [ "$RUN_A2" = 1 ]; then
  settle 30 a2-pre-boot
  snapshot a2-pre-boot
  say "===== PHASE A2: PROFILE boot (STRATA_VERIFY_PROFILE=1) - the stage decomposition leg ====="
  prep_config "$A2" a2 || { say "A2 config prep failed - abort"; exit 2; }
  A2CFG=$WCFG; A2CFG_VERIFY=$WCFG_VERIFY
  # The shell export is kept as documentation of intent; the config env block is
  # the authoritative carrier (server.py:4760-4761 overlays it on os.environ).
  export STRATA_VERIFY_PROFILE=1
  export STRATA_PROD_CONFIG="$A2CFG"
  export STRATA_PROD_HELPER_FILL_MIB=7500
  say "A2 boot env: STRATA_VERIFY_PROFILE=1 exported (expect PRESENT in the engine env proof) | VERIFY in config env: $A2CFG_VERIFY | fill 7500 | config $A2CFG"
  boot_window "$A2/logs/window-launcher.log" || exit 2
  engine_identity present || exit 2
  A2_ANCHOR=$LEG_ANCHOR
  fill_read; A2_FILL=$FILL
  residency_read "$A2/logs/cmp-$ARM.engine.log"; A2_RES=$RES
  link_helper_log "$A2"
  run_leg "$A2"; A2_LEG_RC=$LEG_RC
  judge_lines "$A2/logs/cmp-$ARM.engine.log"
  class_gate "$(rec_of "$A2")" "$A2/logs/cmp-$ARM.engine.log" observer "$A2_ANCHOR" A2
  stop_window A2
else
  say "A2 SKIPPED (RUN_A2=0) - no profile decomposition this window"
  A2_FILL=SKIPPED; A2_RES=SKIPPED; A2_LEG_RC=SKIPPED; A2_ANCHOR=SKIPPED
fi

# ------------------------------------------------------------------ PHASE A3
if [ "$RUN_CTEST" = 1 ]; then
  say "===== PHASE A3: CUDA conversation-snapshot ctest micro-run (3080 free; prod stopped) ====="
  ctest_phase
else
  CTEST_STATUS="SKIPPED (RUN_CTEST=0)"
  say "A3 SKIPPED (RUN_CTEST=0)"
fi
say "ctest phase status: $CTEST_STATUS"

# ------------------------------------------------------------------ PHASE A4
say "PHASE A4: explicit prod restore + health + 20 s quiet, BEFORE the analyzer"
restore_prod || say "RESTORE FAILED - manual attention required"
[ "$RESTORED" = 1 ] && say "prod verified healthy on :8009 (RESTORED=1; EXIT trap will no-op)"

say "ANALYZER 1: records.py leg table (legs that ran this window)"
LEGDIRS=("$A1/records")
[ "$RUN_A0" = 1 ] && LEGDIRS+=("$A0/records")
[ "$RUN_A2" = 1 ] && LEGDIRS+=("$A2/records")
"$PY" "$RPC/records.py" "${LEGDIRS[@]}" 2>&1 | tail -20 || true

say "ANALYZER 2: A1 replay table + A0 anchor control + A2 decomposition + class lines + ctest table + overall verdict"
"$PY" - "$(rec_of "$A1")" "$A1/logs/cmp-$ARM.engine.log" \
        "$(rec_of "$A2")" "$A2/logs/cmp-$ARM.engine.log" \
        "$TSV" "$A1_CLASS" "$A1_FILL" "$A2_FILL" "$A1_LEG_RC" "$A2_LEG_RC" \
        "$CTEST_STATUS" "$CTEST_OUT/rc.tsv" "$CTEST_OUT" "$RESTORED" "${A1_BANKED:-0}" "$RPC" \
        "$(rec_of "$A0")" "$A0/logs/cmp-$ARM.engine.log" \
        "$A1_ANCHOR" "$A0_ANCHOR" "$A0_FILL" "$A0_RES" "$A0_LEG_RC" \
        "$RUN_A2" "$RUN_CTEST" "$TEXTS_DIR" "$A1_RES" "$A2_RES" "$A2_ANCHOR" <<'PYEOF'
import json, os, re, sys

(a1_rec_path, a1_elog_path, a2_rec_path, a2_elog_path, tsv, a1_class,
 a1_fill, a2_fill, a1_leg_rc, a2_leg_rc, ctest_status, ctest_rc_tsv,
 ctest_out, restored) = sys.argv[1:15]
a1_banked = (len(sys.argv) > 15 and sys.argv[15] == "1")
sys.path.insert(0, sys.argv[16])
# phase-C additions (all optional so an old call shape still parses):
(a0_rec_path, a0_elog_path, a1_anchor_s, a0_anchor_s, a0_fill, a0_res,
 a0_leg_rc, run_a2_s, run_ctest_s, texts_dir, a1_res, a2_res, a2_anchor_s) = (
    (sys.argv[17:30] + ["", "", "1", "0", "SKIPPED", "SKIPPED", "SKIPPED",
                        "1", "1", "", "n/a", "n/a", "1"])[:13])
run_a2 = str(run_a2_s) == "1"
run_ctest = str(run_ctest_s) == "1"
import records  # bench/ab-v0210/rpcprof/records.py: authoritative pass rule

DEC5 = dict(total=75.22, verify=57.68, reach=20.11, host=8.21, stage=0.04, rem=29.32)
DEC5_BAND = (75.2, 76.6)
DEC5_CEIL = 78.13            # 76.6 x 1.02
CTRL_CHAMP = 80.88           # tonight's champ control (pristine-20261208)
CTRL_FLOOR = 79.26           # 80.88 x 0.98
HUNT = (81.64, 83.04)
TON = (34.9, 35.5)
PRIOR_CTEST_RC = "prior window 2026-12-08: 3/3 FAILED"
PRIOR_FAIL = "an incremental stage capture reuses pages and equals a full one"
TONIGHT_REACH = 20.0
# Phase-C class model (AUDIT-phaseC.md 6/7): one class, two GEN_ANCHOR variants.
AD834_SHA = "ad834eb0548476cf472bd9c217105344f6415f976271dd5064f4b232d42b60db"
ANCHOR_SHA = "1f2fa2674c760b00544380e9f0ab70ff8e0835041e3ec32de97e3e9ab1a375aa"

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
    return vals, (float(mt.group(1)) if mt else None), (int(mt.group(2)) if mt else None)


def timing_fields(line):
    # Oracle 2026-12-08 C1: the printed "[plan actq jobs CPU]" bracket is NOT a
    # partition of per-layer host (it sums 13.03 vs 8.09 on the same leg, and the
    # same mismatch holds on all four legs). Never sum or reconcile it here.
    out = dict(verify=None, reach=None, host=None, stage=None, windows=None,
               tokens_window=None, ms=None)
    m = TIMING.search(line)
    if m:
        out["windows"] = int(m.group(1))
        out["tokens_window"] = float(m.group(3))
        out["ms"] = float(m.group(4))
    for key, pat in (("verify", r"verify ([\d.]+)"),
                     ("reach", r"GPU-reach wait ([\d.]+)"),
                     ("host", r"per-layer host ([\d.]+)"),
                     ("stage", r"\+ stage ([\d.]+)")):
        mm = re.search(pat, line)
        out[key] = float(mm.group(1)) if mm else None
    return out


def load_leg(rec_path, elog_path):
    rec = json.load(open(rec_path)) if os.path.exists(rec_path) else None
    raw = open(elog_path, "rb").read()
    if rec and rec.get("elog") == elog_path:
        text = raw[rec.get("elog_start", 0):rec.get("elog_end", len(raw))].decode("utf-8", "replace")
        scope = "leg slice %s..%s" % (rec.get("elog_start"), rec.get("elog_end"))
    else:
        text = raw.decode("utf-8", "replace")
        scope = "WHOLE log (no record)"
    return rec, text, scope


def pass_rows(text):
    # KNOWN window-counter off-by-N (oracle V2/V3): the stage lines print "over
    # 84 (cold) / 74 (warm) windows" while the decode-timing line prints 83 / 70
    # - the profile's counter runs slightly ahead. Both values are already
    # per-window (ms/win), so the reconciliation uses them as printed; this is
    # the source of the +-0.9 ms/window band and is NOT an engine defect to fix.
    tid = [m for m in TIMING.finditer(text) if int(m.group(1)) > 0]
    out = []
    for i, t in enumerate(tid):
        line = text[t.start():text.find("\n", t.start())]
        f = timing_fields(line)
        hi = tid[i + 1].start() if i + 1 < len(tid) else len(text)
        stages = {}
        for m in PROF.finditer(text, t.end(), hi):
            st = 0 if m.group(1) in (None, "", "0") else int(m.group(1))
            stages[st] = parse_profile(m.group(2))
        out.append((f, stages))
    return out


def residency_of(text):
    """Helper residency from the engine's cold-fill line, e.g.
    'strata generate: STRATA_COLD_FILL=3: streamed set 9493 pairs (11149 VRAM-,
     3934 helper-resident excluded), cap ...' (a1-clean engine log, verbatim).
    Phase-C gate rule: every class line carries fill-mib AND residency."""
    # N2 (round 4): the real line is "... (11149 VRAM-, 3934 helper-resident
    # excluded)", so the '(' precedes the VRAM count - anchoring on it never
    # matched. The field itself is "<N> helper-resident".
    ms = re.findall(r"(\d+) helper-resident", text)
    return ms[-1] if ms else "n/a"


def residency_of_file(path, text):
    """Residency from the leg text, else from the WHOLE log file. The cold-fill
    line is emitted at boot, BEFORE the leg record's elog_start slice, so the
    slice alone returns n/a for a banked leg (N1/N2 round 4: the fallback must
    reach the file, not just the slice)."""
    r = residency_of(text)
    if r == "n/a" and path and os.path.exists(path):
        r = residency_of(open(path, "rb").read().decode("utf-8", "replace"))
    return r


def cold_judge(text):
    js = [m for m in JUDGE.finditer(text) if int(m.group(1)) == 80066 and int(m.group(2)) == 0]
    return js[-1] if js else None


def foreign_pass_count(rec):
    """Foreign serves by the harness rule (records.py:196-234 foreign_passes):
    the first pass anchors; a pass is OWN if it repeats a prompt or extends one
    by <= prev_gen + REPLAY_SLACK_TOKENS(64). Oracle 2026-12-08 C2e adds the
    band-analyzer clause: a reused==0 pass is never absorbed (cold stray stays
    foreign). Request count comes from the RECORD JSON, not from prompt lines.
    """
    if not rec:
        return 0
    passes = records.leg_passes(rec)
    idx = {p["index"] for p in records.foreign_passes(passes)}
    idx |= {p["index"] for p in passes[1:] if p["reused"] == 0}
    return len(idx)


def mem_line(rec):
    if not rec:
        return "  MEMORY: leg record MISSING"
    m = rec.get("mem", {})
    return ("  MEMORY: wall_s %s | max_rss %s MiB | min_avail %s MiB | max_swap %s MiB | "
            "cached_start %s MiB | max_vram %s" % (
                rec.get("wall_s"), m.get("max_rss_mib"), m.get("min_avail_mib"),
                m.get("max_swap_used_mib"), m.get("cached_start_mib"), m.get("max_vram_mib") or "?"))


# ------------------------------------------------------------------ LEG A1
A1_rec, A1_text, A1_scope = load_leg(a1_rec_path, a1_elog_path)
A1R = pass_rows(A1_text)
# COLD pass, not tail -1: the leg's FIRST decode-timing line belongs to the
# cold request; later passes are the serve continuation (warm). Evidence in the
# banked a1-clean log: line 141 = 83 windows / 74.60 ms/win (cold), line 147 =
# its "prompt 80066 tokens = 0 reused" judge line, line 150 = the 70-window /
# 69.78 ms warm continuation. The timing line therefore PRECEDES its own judge
# line, so "first timing after the judge" would pick the warm pass. Same
# selector for live and banked mode.
A1f = A1R[0][0] if A1R else None
A1j = cold_judge(A1_text)
A1_sha = (A1_rec or {}).get("sha256", "")
A1_foreign = foreign_pass_count(A1_rec)
# Anchor for A1. Live: the shell probed /proc (A1_ANCHOR). Banked: no /proc -
# the banked engine ran under the prod CONFIG env, which carries
# STRATA_GEN_ANCHOR=1 (overlaid at serve/server.py:4751 + 4760-4761 of the
# live run/port0218-server copy; the launcher export at anchorfix:69-71 is only
# the value the config overrides), so the anchor is ON by that carrier
# (recorded, not probed). Never crash on the missing probe.
A1_ANCHOR = str(a1_anchor_s) if str(a1_anchor_s) in ("0", "1") else "1"
A1_EXP = ANCHOR_SHA if A1_ANCHOR == "1" else AD834_SHA
# N1 (round 4): the shell passes "BANKED" for a banked leg (it has no live
# probe value), which must fall back to the engine log like ""/"SKIPPED" -
# otherwise an unparsed epoch silently classes the leg 0.
A1_RES = (a1_res if str(a1_res) not in ("", "SKIPPED", "BANKED")
          else residency_of_file(a1_elog_path, A1_text))
if a1_banked:
    # RUN_A1=0: the shell skipped the class gate, so recompute the strict class
    # from the BANKED record + engine log with the same foreign rule and the
    # anchor-aware expectation.
    # D1 applies here too: sha + 174 of 212 are fill-epoch predicates
    # (7500 -> 3934; the 3683 epoch gives 161 of 243 on the same request).
    a1_class = ("1" if (A1_sha == A1_EXP
                        and "drafts accepted 174 of 212" in A1_text
                        and A1_foreign == 0
                        and str(A1_RES) == "3934") else "0")
    A1_scope = "BANKED 15:03 window (" + A1_scope + ")"

print()
print("======================================================================")
print("  LEG A1 - CLEAN boot, no profiler (the Dec-5-class replay)")
if a1_banked:
    print("  A1 TABLE FROM BANKED 15:03 WINDOW")
print("  scope: %s | record: %s" % (A1_scope, "present" if A1_rec else "MISSING"))
print("======================================================================")
if A1f:
    print("  TIMING: %d windows, %.2f tokens/window, total %.2f ms/win" % (
        A1f["windows"] or 0, A1f["tokens_window"] or 0.0, A1f["ms"] or 0.0))
    print("    verify %.2f = GPU-reach %.2f + per-layer host %.2f + stage %.2f + UNPRINTED %.2f" % (
        A1f["verify"] or 0.0, A1f["reach"] or 0.0, A1f["host"] or 0.0, A1f["stage"] or 0.0,
        (A1f["verify"] or 0.0) - ((A1f["reach"] or 0.0) + (A1f["host"] or 0.0) + (A1f["stage"] or 0.0))))
else:
    print("  TIMING: MISSING (no decode-timing line in the A1 leg window)")
if A1j:
    print("  judge: %s generated in %s ms (%s tok/s), drafts accepted %s of %s" % (
        A1j.group(4), A1j.group(5), A1j.group(6), A1j.group(7), A1j.group(8)))
print("  class (STRICT%s): %s | anchor %s | expected %s | observed %s | %s | fill-mib %s resident %s | foreign %d | leg rc %s" % (
    ", BANKED" if a1_banked else "",
    "OK" if a1_class == "1" else "MISS",
    "ON" if A1_ANCHOR == "1" else "OFF", A1_EXP[:8],
    A1_sha[:8] if A1_sha else "MISSING",
    "MATCH" if A1_sha == A1_EXP else "UNEXPECTED", a1_fill, A1_RES, A1_foreign, a1_leg_rc))
print(mem_line(A1_rec))

A1_ms = A1f["ms"] if (A1f and A1f["ms"] is not None) else None
print()
print("  COMPARISON:")
print("    Dec-5 cold pp80k band: %.1f-%.1f ms/win | Dec-5 verify %.2f | Dec-5 unaccounted %.2f" % (
    DEC5_BAND[0], DEC5_BAND[1], DEC5["verify"], DEC5["rem"]))
print("    2026-12-08 hunt: A %.2f | B %.2f ms/win | tonight champ control %.2f" % (
    HUNT[0], HUNT[1], CTRL_CHAMP))
# ORACLE 2026-12-08: speed and class are two INDEPENDENT facts, reported side
# by side with no added interpretation. The banked leg (74.60 ms/win, sha
# 1f2fa267) proved the speed axis recovered while the class changed; never
# collapse a class change into "not a box-state answer".
if A1_ms is None:
    speed_fact = "SPEED-UNKNOWN"
elif abs(A1_ms - DEC5["total"]) <= 0.02 * DEC5["total"]:
    speed_fact = "SPEED-AT-DEC5"
elif A1_ms < DEC5["total"] * 0.98:
    speed_fact = "SPEED-BELOW-BAND"
else:
    speed_fact = "SPEED-ABOVE-BAND"
# PHASE-C CLASS MODEL (AUDIT-phaseC.md 6/7): one class, two GEN_ANCHOR
# variants. 1f2fa267 is the deterministic GEN_ANCHOR=1 variant of ad834eb0 -
# NOT a third class, NOT a box-state finding. Only a sha outside the pair is
# unexpected. No interpretation beyond this model.
if not A1_sha:
    class_fact = "CLASS UNKNOWN (no sha)"
    class_tag = "CLASS-UNKNOWN"
elif A1_ANCHOR == "1" and A1_sha == ANCHOR_SHA:
    class_fact = ("ANCHOR-VARIANT AS PREDICTED (1f2fa267 = GEN_ANCHOR=1 "
                  "deterministic variant - oracle phase-C)")
    class_tag = "ANCHOR-VARIANT-AS-PREDICTED"
elif A1_ANCHOR == "0" and A1_sha == AD834_SHA:
    class_fact = "ANCHOR-CLASS AS PREDICTED (ad834eb0, anchor off)"
    class_tag = "ANCHOR-CLASS-AS-PREDICTED"
else:
    class_fact = ("CLASS-UNEXPECTED (outside anchor model: anchor %s, sha %s)"
                  % ("ON" if A1_ANCHOR == "1" else "OFF",
                     A1_sha[:8] if A1_sha else "MISSING"))
    class_tag = "CLASS-UNEXPECTED"
box_verdict = speed_fact + " + " + class_tag
if A1_ms is None:
    why = "no decode-timing line in the A1 leg"
else:
    why = ("%.2f ms/win | Dec-5 %.2f +/-2%% = %.2f-%.2f | hunt A %.2f / B %.2f | "
           "champ control %.2f" % (
               A1_ms, DEC5["total"], DEC5["total"] * 0.98, DEC5["total"] * 1.02,
               HUNT[0], HUNT[1], CTRL_CHAMP))
if A1_ms is not None:
    print("    A1 - Dec-5 midpoint %.2f: %+.2f ms (%+.1f%%) | - hunt A %.2f: %+.2f" % (
        (DEC5_BAND[0] + DEC5_BAND[1]) / 2,
        A1_ms - (DEC5_BAND[0] + DEC5_BAND[1]) / 2,
        100.0 * (A1_ms - (DEC5_BAND[0] + DEC5_BAND[1]) / 2) / ((DEC5_BAND[0] + DEC5_BAND[1]) / 2),
        HUNT[0], A1_ms - HUNT[0]))

# ------------------------------------------------------------------ LEG A0
# Anchor-off control (phase-C). Present only when the shell ran it (RUN_A0=1);
# the stale dir from an earlier window is otherwise ignored (fill comes through
# as SKIPPED from the shell).
A0_present = (str(a0_fill) != "SKIPPED" and bool(a0_rec_path)
              and os.path.exists(a0_rec_path))
# N3 (round 4): keep an EMPTY probe empty - normalizing it to "0" would
# present a probe failure as a valid anchor-off control.
A0_ANCHOR = str(a0_anchor_s) if str(a0_anchor_s) in ("0", "1", "") else "0"
A0_rec = None
A0_sha = ""
A0_ms = None
if A0_present:
    A0_rec, A0_text, A0_scope = load_leg(a0_rec_path, a0_elog_path)
    A0_sha = (A0_rec or {}).get("sha256", "")
    A0R = pass_rows(A0_text)
    A0f = A0R[0][0] if A0R else None
    A0j = cold_judge(A0_text)
    A0_ms = A0f["ms"] if (A0f and A0f["ms"] is not None) else None
    A0_RES = (a0_res if str(a0_res) not in ("", "SKIPPED")
              else residency_of_file(a0_elog_path, A0_text))
    A0_EXP = AD834_SHA if A0_ANCHOR == "0" else ANCHOR_SHA
    print()
    print("======================================================================")
    print("  LEG A0 - ANCHOR-OFF control boot (STRATA_GEN_ANCHOR=0 in the config env)")
    print("  scope: %s | record: present" % A0_scope)
    print("======================================================================")
    if A0f:
        print("  TIMING: %d windows, %.2f tokens/window, total %.2f ms/win" % (
            A0f["windows"] or 0, A0f["tokens_window"] or 0.0, A0_ms or 0.0))
    if A0j:
        print("  judge: %s generated in %s ms (%s tok/s), drafts accepted %s of %s" % (
            A0j.group(4), A0j.group(5), A0j.group(6), A0j.group(7), A0j.group(8)))
    if A0_ANCHOR == "":
        # N3 (round 4): an EMPTY probe result is a PROBE failure, not a carrier
        # failure - CARRIER-FAILED is reserved for a probe that read anchor ON.
        print("  class (STRICT, A0): ANCHOR-PROBE-FAIL (anchor unreadable - control not certified) | observed %s | fill-mib %s resident %s | leg rc %s" % (
            A0_sha[:8] if A0_sha else "MISSING", a0_fill, A0_RES, a0_leg_rc))
    elif A0_ANCHOR != "0":
        # D2 in the analyzer: an A0 leg whose probe still says anchor ON is a
        # duplicate A1, never a control, whatever its sha says.
        print("  class (STRICT, A0): anchor %s | CARRIER-FAILED (duplicate A1, not a control) | observed %s | fill-mib %s resident %s | leg rc %s" % (
            "ON" if A0_ANCHOR == "1" else A0_ANCHOR,
            A0_sha[:8] if A0_sha else "MISSING", a0_fill, A0_RES, a0_leg_rc))
    else:
        print("  class (STRICT, A0): anchor OFF | expected %s | observed %s | %s | fill-mib %s resident %s | leg rc %s" % (
            A0_EXP[:8], A0_sha[:8] if A0_sha else "MISSING",
            "MATCH" if A0_sha == A0_EXP else "UNEXPECTED", a0_fill, A0_RES, a0_leg_rc))
    print(mem_line(A0_rec))

# ------------------------------------------------------------------ LEG A2
A2_rec, A2_text, A2_scope = (load_leg(a2_rec_path, a2_elog_path) if run_a2
                             else (None, "", "SKIPPED (RUN_A2=0)"))
A2R = pass_rows(A2_text) if run_a2 else []
A2j = cold_judge(A2_text) if run_a2 else None
A2_sha = (A2_rec or {}).get("sha256", "")

print()
print("======================================================================")
print("  LEG A2 - PROFILE boot (STRATA_VERIFY_PROFILE=1, observer mode)")
if run_a2:
    print("  scope: %s | record: %s" % (A2_scope, "present" if A2_rec else "MISSING"))
else:
    print("  A2 SKIPPED (RUN_A2=0) - no profile decomposition this window")
print("======================================================================")
A2_rem = None
A2_verdict = None
A2_rem_era = None
if run_a2 and not A2R:
    print("  TIMING: MISSING (no decode-timing line in the A2 leg window)")
for idx, (f, stages) in enumerate(A2R):
    print()
    print("  TIMING PASS %d/%d: %d windows, %.2f tokens/window, total %.2f ms/win (observer-inflated)" % (
        idx + 1, len(A2R), f["windows"] or 0, f["tokens_window"] or 0.0, f["ms"] or 0.0))
    print("    verify %.2f = GPU-reach %.2f + per-layer host %.2f + stage %.2f + UNPRINTED %.2f" % (
        f["verify"] or 0.0, f["reach"] or 0.0, f["host"] or 0.0, f["stage"] or 0.0,
        (f["verify"] or 0.0) - ((f["reach"] or 0.0) + (f["host"] or 0.0) + (f["stage"] or 0.0))))
    if not stages:
        print("    no GPU stage profile in this pass (STRATA_VERIFY_PROFILE did not reach the engine?)")
    for st in sorted(stages):
        vals, total, pwin = stages[st]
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
        v0, t0, _ = stages[0]
        v1, t1, _ = stages[1]
        w0, w1 = sum(v0[k] for k in WAITS), sum(v1[k] for k in WAITS)
        x0, x1 = sum(v0[k] for k in XFER), sum(v1[k] for k in XFER)
        # ORACLE 2026-12-08 V3 (authority: run/a1-audit-20261208/AUDIT-phaseB.md):
        # the old "UNATTRIBUTED-REMAINS" label was WRONG. profile_report()
        # accumulates its printed total over EVERY printed component
        # (verify.cpp:2747-2749), so verify is covered by the two stage totals
        # plus the printed stage line, and what the wait/xfer subtraction leaves
        # is the per-layer GPU COMPUTE block - fully attributed, not missing.
        # The only anomaly test is the reconciliation delta D between the
        # profile's window domain and the decode-timing window domain.
        rem = (f["verify"] or 0.0) - (w0 + x0 + w1 + x1 + (f["stage"] or 0.0))
        ver = f["verify"] or 0.0
        D = (ver - ((t0 or 0.0) + (t1 or 0.0)) - (f["stage"] or 0.0)
             if (t0 is not None and t1 is not None) else None)
        Dpct = (100.0 * abs(D) / ver) if (D is not None and ver > 0) else None
        # era-comparable remainder (the Dec-5/hunt formula: verify minus the
        # printed reach + host + stage). Kept ONLY for the era comparison; it is
        # not the profile's remainder.
        rem_era = ver - ((f["reach"] or 0.0) + (f["host"] or 0.0) + (f["stage"] or 0.0))
        print()
        print("    ACCOUNTING (A2):")
        print("      stage0 wait %.2f + xfer %.2f | stage1 wait %.2f + xfer %.2f | printed stage %.2f | verify %.2f" % (
            w0, x0, w1, x1, f["stage"] or 0.0, ver))
        print("      per-layer GPU compute = verify - (s0 wait+xfer + s1 wait+xfer + printed stage) = %.2f ms/win" % rem)
        if D is None:
            verdict = "NO-VERDICT (stage total missing)"
            print("      REMAINDER VERDICT: %s | remainder = per-layer GPU compute %.2f ms/win | reconciliation ? ms/win (?)" % (
                verdict, rem))
        else:
            verdict = "PROFILE-COVERS-VERIFY"
            if Dpct is not None and Dpct > 3.0:
                verdict = "VERDICT-RECONCILIATION-HIGH"
            print("      REMAINDER VERDICT: %s | remainder = per-layer GPU compute %.2f ms/win | reconciliation %+.2f ms/win (%.1f%% of verify)" % (
                verdict, rem, D, Dpct if Dpct is not None else float("nan")))
        # INFO ONLY (oracle V3: the stage-1-wait theory is dead - 8.8% of verify
        # and inside the compute bracket). Never a verdict input.
        print("      INFO stage1 wait %.2f = %.1f%% of verify, %.1f%% of the compute block (never a verdict input)" % (
            w1, 100.0 * w1 / ver if ver > 0 else float("nan"),
            100.0 * w1 / rem if rem > 0 else float("nan")))
        A2_rem, A2_verdict, A2_rem_era = rem, verdict, rem_era
    elif stages:
        print("      verdict needs BOTH stage 0 and stage 1 profile lines; got stages %s - no verdict" % sorted(stages))

if A2j:
    print()
    print("  judge: %s generated in %s ms (%s tok/s), drafts accepted %s of %s" % (
        A2j.group(4), A2j.group(5), A2j.group(6), A2j.group(7), A2j.group(8)))
if run_a2:
    A2_ANCHOR = str(a2_anchor_s) if str(a2_anchor_s) in ("0", "1") else "1"
    A2_EXP = ANCHOR_SHA if A2_ANCHOR == "1" else AD834_SHA
    A2_RES = (a2_res if str(a2_res) not in ("", "SKIPPED")
              else residency_of_file(a2_elog_path, A2_text))
    print("  OBSERVER CLASS LINE: anchor %s | expected %s | observed %s | %s | fill-mib %s resident %s | leg rc %s" % (
        "ON" if A2_ANCHOR == "1" else "OFF", A2_EXP[:8],
        A2_sha[:8] if A2_sha else "MISSING",
        "MATCH" if A2_sha == A2_EXP else "UNEXPECTED", a2_fill, A2_RES, a2_leg_rc))
    print("  (observer class is RECORDED ONLY and is never a verdict input - fusions are off in this leg)")
    print(mem_line(A2_rec))
print("  reference: Dec-5 unaccounted %.2f | tonight same-shape %.1f-%.1f | tonight GPU-reach ~%.0f" % (
    DEC5["rem"], TON[0], TON[1], TONIGHT_REACH))

# ------------------------------------------------------------------ A3 CTEST
print()
print("======================================================================")
print("  PHASE A3 - CUDA conversation-snapshot ctest micro-run")
print("  %s | %s" % (PRIOR_CTEST_RC, PRIOR_FAIL))
print("======================================================================")
rows = []
if os.path.exists(ctest_rc_tsv):
    for ln in open(ctest_rc_tsv):
        f = ln.rstrip("\n").split("\t")
        if len(f) == 2 and f[0]:
            try:
                rows.append((f[0], int(f[1])))
            except ValueError:
                pass
if ctest_status != "RAN":
    print("  ctest status: %s (phase skipped; no progress data this window)" % ctest_status)
    ctest_verdict = ctest_status   # already carries the reason, e.g. SKIPPED (RUN_CTEST=0)
else:
    greens = 0
    gone = 0
    print("  %-42s %4s  %s" % ("test", "rc", "first FAIL/assert line"))
    for t, rc in rows:
        p = os.path.join(ctest_out, t + ".out")
        txt = open(p, "rb").read().decode("utf-8", "replace") if os.path.exists(p) else ""
        fail_line = ""
        for ln in txt.splitlines():
            if "FAIL" in ln or "Assertion" in ln or "assert" in ln:
                fail_line = ln.strip()
                break
        if rc == 0:
            greens += 1
        if PRIOR_FAIL not in txt:
            gone += 1
        print("  %-42s %4d  %s" % (t, rc, fail_line or "(none)"))
    print("  assert-gone: %d/%d variants no longer carry the prior FAIL string" % (gone, len(rows)))
    if rows and greens == len(rows):
        ctest_verdict = "ALL-GREEN (%d/%d rc=0; prior window 3/3 failed)" % (greens, len(rows))
    elif greens:
        ctest_verdict = "PARTIAL-PROGRESS (%d/%d rc=0; prior window 3/3 failed)" % (greens, len(rows))
    else:
        ctest_verdict = "NO-PROGRESS (0/%d rc=0; prior window 3/3 failed)" % len(rows)

# ------------------------------------------------------------------ OVERALL
print()
print("======================================================================")
print("  OVERALL VERDICT (one prod-down event)")
print("======================================================================")
print("  (i)   box state / clean Dec-5 replay (A1): %s" % box_verdict)
print("        SPEED: %s | %s" % (speed_fact, why))
print("        CLASS: %s | sha %s" % (class_fact, A1_sha[:12] if A1_sha else "MISSING"))
if not run_a2:
    print("  (ii)  profile attribution (A2, observer mode): A2 SKIPPED (RUN_A2=0)")
else:
    print("  (ii)  profile attribution (A2, observer mode): %s" % (A2_verdict or "NO VERDICT (missing stage profiles)"))
if A2_rem is not None:
    print("        per-layer GPU compute %.2f ms/win (profile remainder; fully attributed)" % A2_rem)
if A2_rem_era is not None:
    # era comparison keeps the Dec-5/hunt formula (verify - reach - host - stage);
    # the profile's own remainder is the compute block above, a different quantity.
    print("        era remainder (verify - reach - host - stage) %.2f vs Dec-5 %.2f (%+.2f) | vs tonight band %.1f-%.1f" % (
        A2_rem_era, DEC5["rem"], A2_rem_era - DEC5["rem"], TON[0], TON[1]))
print("  (iii) ctest progress: %s" % ctest_verdict)
# (iv) ANCHOR KNOB (phase-C): the A0 control is the only measurement that
# separates "output class" from "box state" - same box, same binary, same
# prompt, one env key. Report exactly what was observed, no more.
if not A0_present:
    knob = "KNOB-TEST-SKIPPED (RUN_A0=0)"
elif (A1_ANCHOR == "1" and A1_sha == ANCHOR_SHA
      and A0_ANCHOR == "0" and A0_sha == AD834_SHA):
    knob = "KNOB-PROVEN (same box/binary/prompt, output class flips with GEN_ANCHOR)"
else:
    # N3 polish: an EMPTY A0 probe is UNKNOWN, not "OFF" (round 4).
    knob = ("KNOB-INCOMPLETE A1 anchor %s sha %s / A0 anchor %s sha %s"
            % ("ON" if A1_ANCHOR == "1" else "OFF", A1_sha[:8] or "MISSING",
               "ON" if A0_ANCHOR == "1" else ("OFF" if A0_ANCHOR == "0" else "UNKNOWN"),
               (A0_sha or "MISSING")[:8]))
print("  (iv)  ANCHOR KNOB: %s" % knob)
print()
print("  OBSERVER-EFFECT NOTE: A2's total ms/win is inflated by the disabled fusions")
print("  (verify.cpp:1409,1734,2215,2422,2455,2475); only A2's stage split and")
print("  remainder are read, and A2's class sha is NOT a verdict input. A1 carries")
print("  the replay number. leg rc A1/A0/A2: %s/%s/%s | fill A1/A0/A2: %s/%s/%s | texts: %s | prod restored: %s" % (
    a1_leg_rc, a0_leg_rc if A0_present else "SKIPPED", a2_leg_rc,
    a1_fill, a0_fill, a2_fill, "ON" if str(texts_dir) else "off",
    "1" if restored == "1" else "0"))
PYEOF

say "one-prod-down window done"
if [ "$RESTORED" = 1 ]; then exit 0; else exit 1; fi
