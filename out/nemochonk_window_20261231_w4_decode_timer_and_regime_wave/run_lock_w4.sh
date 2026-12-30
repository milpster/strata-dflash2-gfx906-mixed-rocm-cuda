#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave}
LOCK=/mnt/srcds/Strata/run/gfx906-window-owner.lock
WINDOW_ID=${NC_WINDOW_ID:-20261231-nemochonk_w4_decode_timer_and_regime_wave}
BIN=${NC_BIN:-out/window_binaries_20261231_wave4_build6/standalone_gfx906_build/strata-nemochonk}
BIN_COMMIT=${NC_BIN_COMMIT:-}
TREE_DIGEST=${NC_TREE_DIGEST:-}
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
    [ -n "$BIN_COMMIT" ] && say "bin_commit=$BIN_COMMIT (NC_BIN_COMMIT)" || { say "bin_commit=MISSING NC_BIN_COMMIT must name the locked commit"; RC=1; }
    [ -n "$TREE_DIGEST" ] && say "engine_tree_digest=$TREE_DIGEST (NC_TREE_DIGEST)" || { say "engine_tree_digest=MISSING NC_TREE_DIGEST must name the engine tree digest"; RC=1; }
    HEAD_NOW=$(git rev-parse HEAD)
    TREE_LINES=$(git status --porcelain -- engine/ | wc -l)
    say "head_now=$HEAD_NOW (informational: docs and harness commits move HEAD past the build commit)"
    say "bin_commit_tree=$BIN_COMMIT"
    say "engine_status_porcelain_lines=$TREE_LINES (0 expected: B3)"
    if [ -n "$BIN_COMMIT" ]; then
      ENGINE_DRIFT=$(git diff --name-only "$BIN_COMMIT" -- engine/ | wc -l)
      say "engine_paths_diff_vs_bin_commit=$ENGINE_DRIFT (0 expected: the booted binary must match the engine tree)"
      [ "$ENGINE_DRIFT" = "0" ] || { say "gate=REJECT engine/ differs from $BIN_COMMIT in $ENGINE_DRIFT path(s); the digest must be re-derived before open"; RC=1; }
    fi
    [ "$TREE_LINES" = "0" ] || { say "gate=REJECT engine/ has $TREE_LINES uncommitted path(s); the digest must be re-derived before open"; RC=1; }
    say "preflight_result=$([ $RC -eq 0 ] && echo PASS || echo FAIL)"
    exit $RC
    ;;
  open)
    HOURS=${2:-5}
    [ -n "$BIN_COMMIT" ] || { say "refusing: NC_BIN_COMMIT must be set; the lock records the commit it boots"; exit 1; }
    [ -n "$TREE_DIGEST" ] || { say "refusing: NC_TREE_DIGEST must be set; the lock records the tree it boots"; exit 1; }
    [ -r "$LOCK" ] || { say "refusing: $LOCK does not exist"; exit 1; }
    grep -q '^owner=none' "$LOCK" || { say "refusing: lock owner is not none: $(tr '\n' ' ' < "$LOCK")"; exit 1; }
    cp "$LOCK" "$EV/lock_before.txt"
    CREATED=$(date -Iseconds)
    END=$(date -Iseconds -d "+${HOURS} hours")
    {
      echo "owner=gfx906-w4"
      echo "owner_session=${OPENCODE_SESSION_ID:-unset}"
      echo "owner_agent=fixer-w4-gpu-window-owner"
      echo "window_id=$WINDOW_ID"
      echo "created=$CREATED"
      echo "window_end=$END"
      echo "purpose=decode timer and regime wave: level-2/3 timer proof, build 6 reference, 120k depth confirmation, decode instrument at V=6/4/2, wider-MXFP4 step 1, operator regime"
      echo "binary_sha256=$(sha256sum "$BIN" | cut -d' ' -f1)"
      echo "binary_path=/mnt/srcds/land-nemochonk/merge/$BIN"
      echo "binary_commit=$BIN_COMMIT"
      echo "engine_tree_digest=$TREE_DIGEST"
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
      echo "previous_owner=gfx906-w4"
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