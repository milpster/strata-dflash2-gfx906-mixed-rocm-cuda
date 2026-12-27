#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

usage() {
  printf '%s\n' \
    "usage: stop_dflash2_probe_window_20261227.sh [--port P] [--bin PATH] [--qwen4-model ID] [--cards 'card2 card3']" \
    "  env: NC_PORT NC_BIN NC_CMD_MATCH NC_QWEN4_PORT NC_QWEN4_MODEL NC_RADEON_CARDS NC_VRAM_FREE_MAX_MIB" \
    "  stops only the pid in run/nemochonk-probe-<port>.pid, then checks port free, Qwen4 8009 healthy with one" \
    "  real completion, and both Radeons released"
}

say() { printf '%s\n' "$*" >&2; }
die() { printf 'stop: %s\n' "$*" >&2; exit 1; }
bad() { printf 'stop: %s\n' "$*" >&2; exit 2; }

BIN=${NC_BIN:-$ROOT/out/final_offline_verify_20261224/standalone_gfx906_link_build/strata-nemochonk}
PORT=${NC_PORT:-8010}
EXPECT=${NC_CMD_MATCH:-$(basename "$BIN")}
QWEN4_PORT=${NC_QWEN4_PORT:-8009}
QWEN4_MODEL=${NC_QWEN4_MODEL:-qwen4-35b-a3b-gsq-rco-q4_k_s}
CARDS=${NC_RADEON_CARDS:-card2 card3}
VRAM_FREE_MAX_MIB=${NC_VRAM_FREE_MAX_MIB:-1024}

while [ $# -gt 0 ]; do
  case "$1" in
    --port|-p) PORT=${2:?--port needs a value}; shift 2 ;;
    --bin) BIN=${2:?--bin needs a value}; EXPECT=$(basename "$BIN"); shift 2 ;;
    --qwen4-model) QWEN4_MODEL=${2:?--qwen4-model needs a value}; shift 2 ;;
    --cards) CARDS=${2:?--cards needs a value}; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) bad "unknown argument $1" ;;
  esac
done

case "$PORT" in ''|*[!0-9]*) bad "--port must be a number" ;; esac
[ "$PORT" != "$QWEN4_PORT" ] || bad "port $PORT is Qwen4 prod; this script never stops it"

PIDF="$ROOT/run/nemochonk-probe-$PORT.pid"
[ -f "$PIDF" ] || die "refusing, no pid file at $PIDF"
PID=$(tr -dc '0-9' < "$PIDF" | head -c 12 || true)
[ -n "$PID" ] || die "pid file $PIDF holds no pid"

if ! kill -0 "$PID" 2>/dev/null; then
  say "pid $PID is not running, removing the stale pid file"
  rm -f "$PIDF"
else
  CMD=$(tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null || true)
  [ -n "$CMD" ] || die "refusing, /proc/$PID/cmdline unreadable"
  case "$CMD" in
    *"$EXPECT"*) ;;
    *) die "refusing, pid $PID cmdline does not match $EXPECT: $CMD" ;;
  esac
  case "$CMD" in
    *"--port $PORT"*) ;;
    *) die "refusing, pid $PID cmdline does not carry --port $PORT: $CMD" ;;
  esac
  say "TERM $PID"
  kill -TERM "$PID" 2>/dev/null || true
  for _ in $(seq 1 20); do
    if ! kill -0 "$PID" 2>/dev/null; then break; fi
    sleep 1
  done
  if kill -0 "$PID" 2>/dev/null; then
    say "still alive after 20s, KILL $PID"
    kill -KILL "$PID" 2>/dev/null || true
    for _ in $(seq 1 5); do
      if ! kill -0 "$PID" 2>/dev/null; then break; fi
      sleep 1
    done
  fi
  kill -0 "$PID" 2>/dev/null && die "pid $PID survived KILL, pid file kept"
  rm -f "$PIDF"
  say "pid $PID gone, pid file removed"
fi

for _ in $(seq 1 30); do
  if ! ss -H -ltn "sport = :$PORT" 2>/dev/null | grep -q .; then break; fi
  sleep 1
done
if ss -H -ltn "sport = :$PORT" 2>/dev/null | grep -q .; then
  ss -H -ltn "sport = :$PORT" >&2 || true
  die "port $PORT is still listening"
fi
printf 'stop: port %s free\n' "$PORT"

vram_used_mib() {
  local f="/sys/class/drm/$1/device/mem_info_vram_used"
  [ -r "$f" ] || { printf '%s' "-1"; return; }
  awk '{print int($1/1048576)}' "$f"
}

for _ in $(seq 1 30); do
  all_free=1
  for c in $CARDS; do
    used=$(vram_used_mib "$c")
    [ "$used" -ge 0 ] || die "cannot read VRAM for $c"
    [ "$used" -le "$VRAM_FREE_MAX_MIB" ] || { all_free=0; break; }
  done
  [ "$all_free" = 1 ] && break
  sleep 1
done
for c in $CARDS; do
  used=$(vram_used_mib "$c")
  [ "$used" -le "$VRAM_FREE_MAX_MIB" ] || die "$c still holds ${used} MiB used"
  printf 'stop: %s released (%s MiB used)\n' "$c" "$used"
done

HEALTH=$(curl -sS --max-time 5 "http://127.0.0.1:$QWEN4_PORT/health" 2>/dev/null) || die "Qwen4 prod on $QWEN4_PORT is unreachable"
printf '%s' "$HEALTH" | grep -q '"status": *"ok"' || die "Qwen4 prod on $QWEN4_PORT is not healthy: $HEALTH"
printf 'stop: qwen4 %s health ok\n' "$QWEN4_PORT"

BODY="$ROOT/run/nemochonk-stop-qwen4-check.json"
CODE=$(curl -sS --max-time 300 -o "$BODY" -w '%{http_code}' \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$QWEN4_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word ready.\"}],\"max_tokens\":16,\"stream\":false}" \
  "http://127.0.0.1:$QWEN4_PORT/v1/chat/completions") || die "the Qwen4 completion request failed to send"
[ "$CODE" = "200" ] || die "the Qwen4 completion answered HTTP $CODE, body in $BODY"

TEXT=$(python3 -c 'import json,sys
try:
    d=json.load(open(sys.argv[1]))
    m=d["choices"][0]["message"]
    print(((m.get("content") or "")+""+(m.get("reasoning_content") or "")).strip())
except Exception:
    print("")' "$BODY")
[ -n "$TEXT" ] || die "the Qwen4 completion body carries no text, see $BODY"
printf 'stop: qwen4 %s answered 200 with %s chars: %s\n' "$QWEN4_PORT" "${#TEXT}" "$(printf '%s' "$TEXT" | head -c 80)"
printf 'stop: probe window closed, everything restored\n'
