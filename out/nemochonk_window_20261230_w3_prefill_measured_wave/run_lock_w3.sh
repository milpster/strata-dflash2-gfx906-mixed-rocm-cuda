#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261230_w3_prefill_measured_wave}
LOCK=/mnt/srcds/Strata/run/gfx906-window-owner.lock
WINDOW_ID=${NC_WINDOW_ID:-20261230-nemochonk_w3_prefill_measured_wave}
BIN=${NC_BIN:-out/window_binaries_20261230_wave3/standalone_gfx906_build/strata-nemochonk}
MODE=${1:?mode: preflight | open | postflight | close}
RC=0
say() { printf '%s\n' "$*"; }

prod_probe() {
  local out="$1"
  curl -sS --max-time 5 http://127.0.0.1:8009/health -o "$out.health" 2>"$out.health_err"
  local hrc=$?
  curl -sS --max-time 180 -H 'Content-Type: application/json' \
    -d '{"model":"qwen4-35b-a3b-gsq-rco-q4_k_s","messages":[{"role":"user","content":"Reply with the single word ready."}],"max_tokens":16,"temperature":0}' \
    -o "$out.completion.json" -w 'http=%{http_code} wall_s=%{time_total}\n' \
    http://127.0.0.1:8009/v1/chat/completions > "$out.completion.meta" 2>"$out.completion_err"
  local crc=$?
  {
    echo "prod_health_curl_exit=$hrc"
    echo "prod_health_body=$(head -c 400 "$out.health" 2>/dev/null)"
    echo "prod_completion_curl_exit=$crc"
    cat "$out.completion.meta" 2>/dev/null
    echo "prod_completion_model=$(python3 -c 'import json,sys
try:
    print(json.load(open(sys.argv[1])).get("model",""))
except Exception:
    print("")' "$out.completion.json" 2>/dev/null)"
    echo "prod_completion_content=$(python3 -c 'import json,sys
try:
    print(json.load(open(sys.argv[1]))["choices"][0]["message"]["content"].strip()[:60])
except Exception:
    print("")' "$out.completion.json" 2>/dev/null)"
  } > "$out.txt"
  cat "$out.txt"
  if [ "$hrc" -ne 0 ] || [ "$crc" -ne 0 ]; then
    say "prod_probe=FAIL health_exit=$hrc completion_exit=$crc"
    RC=1
  else
    say "prod_probe=PASS"
  fi
}

case "$MODE" in
  preflight)
    prod_probe "$EV/preflight"
    if [ -r "$LOCK" ]; then
      say "lock_now=$(tr '\n' ' ' < "$LOCK")"
      grep -q '^owner=none' "$LOCK" || { say "lock_state=HELD by another window: STOP"; RC=1; }
    else
      say "lock_now=MISSING $LOCK is not present; the W2 protocol expects the file with owner=none"
      RC=1
    fi
    [ -r "$BIN" ] && say "bin_sha256=$(sha256sum "$BIN" | cut -d' ' -f1)" || { say "bin=MISSING $BIN"; RC=1; }
    say "preflight_result=$([ $RC -eq 0 ] && echo PASS || echo FAIL)"
    exit $RC
    ;;
  open)
    HOURS=${2:-5}
    [ -r "$LOCK" ] || { say "refusing: $LOCK does not exist"; exit 1; }
    grep -q '^owner=none' "$LOCK" || { say "refusing: lock owner is not none: $(tr '\n' ' ' < "$LOCK")"; exit 1; }
    cp "$LOCK" "$EV/lock_before.txt"
    CREATED=$(date -Iseconds)
    END=$(date -Iseconds -d "+${HOURS} hours")
    {
      echo "owner=gfx906-w3"
      echo "owner_session=${OPENCODE_SESSION_ID:-unset}"
      echo "owner_agent=fixer-w3-gpu-window-owner"
      echo "window_id=$WINDOW_ID"
      echo "created=$CREATED"
      echo "window_end=$END"
      echo "purpose=prefill measured wave: read ring A/B, timer attribution, f16 prompt GEMM wall and quality, determinism controls, decode step A, C0 floor, operator regime"
      echo "binary_sha256=$(sha256sum "$BIN" | cut -d' ' -f1)"
      echo "binary_path=/mnt/srcds/land-nemochonk/merge/$BIN"
      echo "binary_commit=84d8e9b0f7531bdf529bbf56ff4fd1b922c52be9"
      echo "engine_tree_digest=4534d9fe689689f9177317d5d8f627f498ffae1ff2a9ac423a41ff5519bfed03"
      echo "port=8010"
      echo "not_doing=no tracked code edit of this lane, no commit, no stop or restart of 8009, no 8101, no gfx906 outside 8010"
    } > "$EV/lock_at_open.txt"
    cp "$EV/lock_at_open.txt" "$LOCK"
    say "lock_opened=$CREATED window_end=$END"
    cat "$LOCK"
    exit 0
    ;;
  postflight)
    prod_probe "$EV/post_stop"
    say "prod_probe_after_last_stop=$([ $RC -eq 0 ] && echo PASS || echo FAIL)"
    exit $RC
    ;;
  close)
    NOTE=${2:-}
    [ -n "$NOTE" ] || { say "refusing: close needs the closing numbers as one quoted argument"; exit 2; }
    {
      echo "owner=none"
      echo "window_id=none"
      echo "released=$(date -Iseconds)"
      echo "previous_owner=gfx906-w3"
      echo "previous_window_id=$WINDOW_ID"
      echo "reason=$NOTE"
    } > "$EV/lock_at_close.txt"
    cp "$EV/lock_at_close.txt" "$LOCK"
    say "lock_closed=$(date -Iseconds)"
    cat "$LOCK"
    exit 0
    ;;
  *)
    say "unknown mode $MODE"
    exit 2
    ;;
esac