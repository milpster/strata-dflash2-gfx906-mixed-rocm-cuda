#!/usr/bin/env bash
# Part 3E component window: three serial QSA decode-attention arms on the isolated swizzle probe.
# Inert on disk. Nothing runs until invoked with one of the fixed subcommands below.
# Subcommands: check (read-only fixtures), window (stop, quiet gate, three arms, restore), validate (read-only).
set -uo pipefail

ROOT=/mnt/srcds/Strata
WINDOW_DIR="${ROOT}/run/pp-opt-warm-temp0-20261214/window3"
PROBE=/mnt/srcds/Strata-wt-stack-s123-r2/build-probe-qsa-swizzle/gfx906_qsa_query_swizzle_probe
PROBE_SHA=9faeb4fda6b80ab0456a3be66c5cd527551617c34f1f4d78f4f781b14ee3da48
STOP_ALL="${ROOT}/stop-all.sh"
LAUNCHER="${ROOT}/launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh"
SUPERVISOR_STATE="${ROOT}/run/prod-swift15-f16kv-mixed-supervisor.json"
OUT="${WINDOW_DIR}/part3e_qsa_component_three_arms_20261217"
REC="${OUT}.records"
PROBE_BYTES=786432
PORT=8009

export LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
export HSA_OVERRIDE_GFX_VERSION=9.0.6

CLEAR_KEYS=(
  STRATA_GFX906_ATTN_QUERY_SWIZZLE
  STRATA_GFX906_ATTN_REDUCE12
  STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE
  STRATA_GFX906_ATTN_REDUCE12_TRACE
  STRATA_ATTN_LANECELL
  STRATA_ATTN_PRE75
  STRATA_ATTN_DAILY
  STRATA_ATTN_MERGE_V2
  STRATA_ATTN_V3
)
ARMS=(a_all_off b_swizzle c_swizzle_reduce12)

log() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
die() { printf 'REFUSED: %s\n' "$*" >&2; exit 2; }

usage() {
  printf 'usage: %s {check|window|validate}\n' "$(basename "$0")" >&2
  printf '  check     read-only fixture and pin check; no service, port, process or device access\n' >&2
  printf '  window    standalone stop, independent quiet gate, three serial arms, checked restore\n' >&2
  printf '  validate  read-only grading of %s\n' "$OUT" >&2
}

fixture_checks() {
  [ -f "$PROBE" ] || die "probe absent: $PROBE"
  [ -x "$PROBE" ] || die "probe not executable: $PROBE"
  local got
  got=$(sha256sum "$PROBE" | cut -d' ' -f1)
  [ "$got" = "$PROBE_SHA" ] || die "probe sha mismatch: got $got want $PROBE_SHA"
  [ -f "$STOP_ALL" ] || die "stop script absent: $STOP_ALL"
  [ -f "$LAUNCHER" ] || die "launcher absent: $LAUNCHER"
  printf 'fixtures ok\n  probe      %s\n  probe_sha  %s\n  stop_all   %s\n  launcher   %s\n  out        %s\n' \
    "$PROBE" "$PROBE_SHA" "$STOP_ALL" "$LAUNCHER" "$OUT"
  if [ -e "$OUT" ]; then printf '  out_state  present\n'; else printf '  out_state  absent\n'; fi
  if [ -f "$SUPERVISOR_STATE" ]; then printf '  sup_state  present\n'; else printf '  sup_state  absent\n'; fi
  printf '  lib_path   %s\n  hsa        %s\n' "$LD_LIBRARY_PATH" "$HSA_OVERRIDE_GFX_VERSION"
  return 0
}

quiet_gate() {
  local sample
  for sample in 0 1 2 3 4 5; do
    if ss -H -ltn "sport = :${PORT}" 2>/dev/null | grep -q .; then
      printf 'quiet: port %s still held at sample %s\n' "$PORT" "$sample" >&2
      return 1
    fi
    if [ -n "$(pgrep -f 'pair_supervisor[.]py|strata --serve' 2>/dev/null)" ]; then
      printf 'quiet: strata process alive at sample %s\n' "$sample" >&2
      return 1
    fi
    [ "$sample" -lt 5 ] && sleep 1
  done
  printf 'quiet: port %s empty and no strata process for 6 samples\n' "$PORT"
  return 0
}

run_arm() {
  local arm=$1 dir="${OUT}/${1}" key
  local -a unsets=()
  for key in "${CLEAR_KEYS[@]}"; do unsets+=(-u "$key"); done
  local -a extra=(STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE=1 STRATA_GFX906_ATTN_REDUCE12_TRACE=1)
  case "$arm" in
    a_all_off) ;;
    b_swizzle) extra+=(STRATA_GFX906_ATTN_QUERY_SWIZZLE=1) ;;
    c_swizzle_reduce12) extra+=(STRATA_GFX906_ATTN_QUERY_SWIZZLE=1 STRATA_GFX906_ATTN_REDUCE12=1) ;;
    *) die "unknown arm: $arm" ;;
  esac
  mkdir -p "$dir" || die "cannot create $dir"
  printf '%s\n' "${extra[@]}" > "$dir/arm.env"
  log "arm ${arm}: start"
  env "${unsets[@]}" "${extra[@]}" "$PROBE" 32 65536 20 "$dir/output.bin" \
    > "$dir/probe.stdout.txt" 2> "$dir/probe.stderr.txt"
  local rc=$?
  printf '%s\n' "$rc" > "$dir/exit_code.txt"
  log "arm ${arm}: exit ${rc}"
  return "$rc"
}

validate() {
  local arm dir rc bad=0 hashes=()
  for arm in "${ARMS[@]}"; do
    dir="${OUT}/${arm}"
    if [ ! -d "$dir" ]; then printf '%-20s MISSING DIR\n' "$arm"; bad=1; continue; fi
    rc=$(cat "$dir/exit_code.txt" 2>/dev/null)
    local size sha pass act red inhash
    size=$(stat -c %s "$dir/output.bin" 2>/dev/null)
    sha=$(sha256sum "$dir/output.bin" 2>/dev/null | cut -d' ' -f1)
    if grep -q '^PASS ' "$dir/probe.stdout.txt" 2>/dev/null; then pass=yes; else pass=no; fi
    if grep -qi 'nonfinite\|cannot write complete\|output check failed' \
         "$dir/probe.stdout.txt" "$dir/probe.stderr.txt" 2>/dev/null; then bad=1; fi
    act=$(grep -o 'active=[0-9]*' "$dir/probe.stdout.txt" 2>/dev/null | head -1 | sed 's/active=//')
    red=$(grep -o 'selected=[0-9]*' "$dir/probe.stdout.txt" 2>/dev/null | head -1 | sed 's/selected=//')
    inhash=$(grep -o 'INPUT_FNV1A64=[0-9a-f]*' "$dir/probe.stdout.txt" 2>/dev/null | head -1 | cut -d= -f2)
    printf '%-20s exit=%s bytes=%s pass=%s active=%s selected=%s in=%s sha=%s\n' \
      "$arm" "${rc:-?}" "${size:-0}" "$pass" "${act:-?}" "${red:-0}" "${inhash:-?}" "${sha:0:16}"
    [ "$rc" = "0" ] || bad=1
    [ "$size" = "$PROBE_BYTES" ] || bad=1
    [ "$pass" = "yes" ] || bad=1
    hashes+=("${sha}|${inhash}")
  done
  local n=${#hashes[@]}
  if [ "$n" -eq 3 ]; then
    local s0=${hashes[0]%%|*} s1=${hashes[1]%%|*} s2=${hashes[2]%%|*}
    local h0=${hashes[0]##*|} h1=${hashes[1]##*|} h2=${hashes[2]##*|}
    if [ "$s0" = "$s1" ] && [ "$s1" = "$s2" ]; then printf 'outputs identical: yes\n'; else printf 'outputs identical: NO\n'; bad=1; fi
    if [ "$h0" = "$h1" ] && [ "$h1" = "$h2" ]; then printf 'input hashes identical: yes\n'; else printf 'input hashes identical: NO\n'; bad=1; fi
  else
    printf 'outputs identical: NO (arms missing)\n'; bad=1
  fi
  printf 'timing claim: none (traced probes are not a timing measurement)\n'
  return "$bad"
}

restore_checked() {
  mkdir -p "$REC" || return 1
  local attempt_log="${REC}/restore.log"
  log "restore: drain check before any launch"
  if ! quiet_gate >> "$attempt_log" 2>&1; then
    printf 'restore refused: stack did not drain; no launcher started\n' >> "$attempt_log"
    log "restore: refused, undrained (one attempt only)"
    return 3
  fi
  log "restore: one launch of the sanctioned unlooped launcher"
  setsid nohup bash "$LAUNCHER" >> "$attempt_log" 2>&1 &
  return 0
}

window() {
  fixture_checks > /dev/null || exit 2
  [ -e "$OUT" ] && die "output dir already present: $OUT"
  mkdir -p "$REC" || die "cannot create $REC"
  {
    printf 'supervisor_state=%s\n' "$([ -f "$SUPERVISOR_STATE" ] && echo present || echo absent)"
    printf 'stop_all_sha=%s\n' "$(sha256sum "$STOP_ALL" | cut -d' ' -f1)"
    printf 'launcher_sha=%s\n' "$(sha256sum "$LAUNCHER" | cut -d' ' -f1)"
    printf 'probe_sha=%s\n' "$PROBE_SHA"
    printf 'port=%s\n' "$PORT"
  } > "${REC}/pre_stop.txt"

  local rc=0 vrc=0 rrc=0 arm
  log "stop: single standalone invocation of stop-all.sh"
  bash "$STOP_ALL" > "${REC}/stop.log" 2>&1 || die "stop-all failed; nothing started"
  quiet_gate > "${REC}/quiet_gate.txt" 2>&1 || { cat "${REC}/quiet_gate.txt"; die "quiet gate failed; nothing started"; }

  for arm in "${ARMS[@]}"; do
    run_arm "$arm" || { rc=$?; break; }
  done

  validate > "${REC}/validate.txt" 2>&1
  vrc=$?
  cat "${REC}/validate.txt"

  restore_checked
  rrc=$?

  {
    printf 'arms_exit=%s\n' "$rc"
    printf 'validate_exit=%s\n' "$vrc"
    printf 'restore_exit=%s\n' "$rrc"
  } > "${REC}/window_status.txt"
  cat "${REC}/window_status.txt"
  [ "$vrc" -eq 0 ] || return 1
  return 0
}

case "${1:-}" in
  check) fixture_checks ;;
  window) window ;;
  validate) validate ;;
  *) usage; exit 2 ;;
esac