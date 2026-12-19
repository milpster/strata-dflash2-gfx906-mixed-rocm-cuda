#!/usr/bin/env bash
# make_arm_configs.sh - generate the seven native-MoE REMEASURE arm configs (A0..A6).
#
# Basis: bench/ab-v0210/rpcprof/arm-atomics-pin-on.json (the RACEIDS2 boot minus the feat dump).
# That base is the correct starting point because it ALREADY carries the validity condition,
# STRATA_PREFILL_ATOMICS=not_allowed, which every arm of this re-measure must keep.
#
# TWO corrections to the base, both mandatory:
#  1. the base carries a LEFTOVER arm key, STRATA_NATIVE_MOE_LPR=1 (it was generated as the A1 arm).
#     Left in, A0 would silently BE A1 and the control would be gone. It is stripped here and the
#     arm keys are applied from the arm table only.
#  2. the feat-dump env is dropped SYMMETRICALLY (no arm may carry a dump path the others lack).
#     The base currently has none; the strip is asserted, not assumed.
#
# Each config also gets: a per-arm .log, a per-arm conversation cache dir, the trial helper socket
# pair, and the NEW pinned engine .exe. Everything else is BASE, untouched.
#
# usage: bash make_arm_configs.sh
set -uo pipefail
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1

W=bench/fault-va/out/castagna-native-moe-remeasure-20261205
ABS_W=/mnt/srcds/Strata/$W
BASE=${BASE:-/mnt/srcds/Strata/bench/ab-v0210/rpcprof/arm-atomics-pin-on.json}
PIN=${PIN:-/mnt/srcds/Strata/run/castagna-ab-pin-20261205-nativemoe1}

[[ -f $BASE ]] || { echo "missing BASE config $BASE" >&2; exit 2; }
[[ -f $PIN/rpcw-hip/strata ]] || { echo "missing pinned engine $PIN/rpcw-hip/strata" >&2; exit 2; }
command -v jq >/dev/null || { echo "jq is required" >&2; exit 2; }

mkdir -p "$W/configs" "$W/cache"

# THE VALIDITY CONDITION: the base must carry the atomics pin, or this is not the re-measure.
[[ $(jq -r '.env.STRATA_PREFILL_ATOMICS // "<unset>"' "$BASE") == "not_allowed" ]] \
  || { echo "REFUSING: $BASE does not set STRATA_PREFILL_ATOMICS=not_allowed" >&2; exit 1; }

mk(){   # mk ARM NOTE - BASE minus the leftover arm key minus any feat dump, plus window paths
  local arm=$1 note=$2 cfg="$W/configs/$1.json"
  jq --arg log "$ABS_W/logs/$arm-engine.log" \
     --arg cache "$ABS_W/cache/$arm" \
     --arg exe "$PIN/rpcw-hip/strata" \
     --arg note "$note" \
     'del(.env.STRATA_NATIVE_MOE_LPR, .env.STRATA_NATIVE_MOE_RG,
          .env.STRATA_NATIVE_MOE_GRID_STRIDE, .env.STRATA_NATIVE_MOE_GY,
          .env.STRATA_HIP_SWIGLU_FUSED)
      | .env |= with_entries(select(.key | test("STRATA_DBG_FEAT|FEAT_DUMP") | not))
      | .log=$log
      | .args as $a | ($a|index("--conversation-cache-dir")) as $i
      | .args[$i+1]=$cache
      | .exe=$exe
      | .expert_helper_socket="/mnt/srcds/Strata/run/trial-spill40.sock"
      | .expert_helper_socket2="/mnt/srcds/Strata/run/trial-spill40-2.sock"
      | .port=8009 | .host="127.0.0.1"
      | .trial_note=$note' "$BASE" > "$cfg.tmp" || { echo "jq failed for $arm" >&2; rm -f "$cfg.tmp"; return 1; }
  mv "$cfg.tmp" "$cfg"
  mkdir -p "$W/cache/$arm"
}

addenv(){  # addenv ARM KEY VALUE - the arm's own gate, in the config's env dict
  local arm=$1 k=$2 v=$3 cfg="$W/configs/$1.json"
  jq --arg k "$k" --arg v "$v" '.env[$k]=$v' "$cfg" > "$cfg.tmp" \
    || { echo "jq failed adding $k to $arm" >&2; rm -f "$cfg.tmp"; return 1; }
  mv "$cfg.tmp" "$cfg"
}

# ---- the arm table, verbatim from castagna-native-p1-rescope-lane-report-2026-12-02.md:184-190.
mk A0 "NATIVEMOE1 REMEASURE A0: baseline, every gate unset (the release LDS kernels); atomics pin ON"
mk A1 "NATIVEMOE1 REMEASURE A1: STRATA_NATIVE_MOE_LPR=1"
addenv A1 STRATA_NATIVE_MOE_LPR 1

mk A2 "NATIVEMOE1 REMEASURE A2: STRATA_NATIVE_MOE_RG=4"
addenv A2 STRATA_NATIVE_MOE_RG 4

mk A3 "NATIVEMOE1 REMEASURE A3: STRATA_NATIVE_MOE_GRID_STRIDE=1"
addenv A3 STRATA_NATIVE_MOE_GRID_STRIDE 1

mk A4 "NATIVEMOE1 REMEASURE A4: STRATA_NATIVE_MOE_GRID_STRIDE=1 + STRATA_NATIVE_MOE_GY=8"
addenv A4 STRATA_NATIVE_MOE_GRID_STRIDE 1
addenv A4 STRATA_NATIVE_MOE_GY 8

mk A5 "NATIVEMOE1 REMEASURE A5: LPR=1 + RG=4 + GRID_STRIDE=1 + GY=8 (all-on)"
addenv A5 STRATA_NATIVE_MOE_LPR 1
addenv A5 STRATA_NATIVE_MOE_RG 4
addenv A5 STRATA_NATIVE_MOE_GRID_STRIDE 1
addenv A5 STRATA_NATIVE_MOE_GY 8

mk A6 "NATIVEMOE1 REMEASURE A6 (context): STRATA_HIP_SWIGLU_FUSED=1"
addenv A6 STRATA_HIP_SWIGLU_FUSED 1

# ---- the checks. Any failure means these configs must not be booted.
fail=0
for arm in A0 A1 A2 A3 A4 A5 A6; do
  cfg="$W/configs/$arm.json"
  # (a) the validity condition, on EVERY arm.
  [[ $(jq -r '.env.STRATA_PREFILL_ATOMICS' "$cfg") == "not_allowed" ]] \
    || { echo "FAIL $arm: STRATA_PREFILL_ATOMICS is not not_allowed" >&2; fail=1; }
  # (b) no feat dump, symmetrically.
  [[ $(jq -r '.env | keys | map(select(test("STRATA_DBG_FEAT|FEAT_DUMP"))) | length' "$cfg") == 0 ]] \
    || { echo "FAIL $arm: carries a feat-dump env key" >&2; fail=1; }
  # (c) the .args are BASE's args with ONLY the cache slot changed.
  cache=$(jq -r '.args as $a | $a[($a|index("--conversation-cache-dir"))+1]' "$cfg")
  want=$(jq -c --arg c "$cache" '.args as $a | ($a|index("--conversation-cache-dir")) as $i | $a | .[$i+1] = $c' "$BASE")
  got=$(jq -c '.args' "$cfg")
  [[ $cache == "$ABS_W/cache/$arm" ]] || { echo "FAIL $arm: cache slot '$cache'" >&2; fail=1; }
  [[ $got == "$want" ]] || { echo "FAIL $arm: .args is not BASE's args with only the cache slot changed" >&2; fail=1; }
  # (d) the engine is the new pin.
  [[ $(jq -r '.exe' "$cfg") == "$PIN/rpcw-hip/strata" ]] || { echo "FAIL $arm: .exe is not the new pin" >&2; fail=1; }
done

# (e) A0 must carry NO arm key at all (the leftover-LPR trap).
[[ $(jq -r '.env | keys | map(select(test("^STRATA_NATIVE_MOE_|^STRATA_HIP_SWIGLU_FUSED$"))) | length' "$W/configs/A0.json") == 0 ]] \
  || { echo "FAIL A0: carries an arm key; the control would not be the control" >&2; fail=1; }

((fail == 0)) || { echo "REFUSING: config generation is wrong; do not boot these." >&2; exit 1; }

echo "arm  arm_keys"
for arm in A0 A1 A2 A3 A4 A5 A6; do
  cfg="$W/configs/$arm.json"
  keys=$(jq -r '[.env | to_entries[] | select(.key|test("^STRATA_NATIVE_MOE_|^STRATA_HIP_SWIGLU_FUSED$")) | "\(.key)=\(.value)"] | if length == 0 then "<none>" else join(" ") end' "$cfg")
  printf '%-4s %s\n' "$arm" "$keys"
done
echo
echo "pin:   $PIN/rpcw-hip/strata  sha256 $(sha256sum "$PIN/rpcw-hip/strata" | cut -d' ' -f1)"
echo "base:  $BASE"
echo "pin env on every arm: STRATA_PREFILL_ATOMICS=not_allowed"