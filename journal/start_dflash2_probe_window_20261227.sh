#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

usage() {
  printf '%s\n' \
    "usage: start_dflash2_probe_window_20261227.sh [--nprobe N] [--chunk C] [--ctx N] [--bin PATH] [--no-probe] [--port P] [--cards 'card2 card3']" \
    "  env: NC_BIN NC_MODEL NC_TENSORFOLD NC_HOST NC_PORT NC_CTX NC_GPUS NC_GPU_IDS NC_CPU_THREADS NC_CPUSET" \
    "       NC_BIN_FLAG_CHECK (default 1: refuse a probe binary without --dflash2-multi-gpu; needs strings)" \
    "       NC_PROBE NC_NPROBE NC_CHUNK NC_VRAM_EXPERTS_GB NC_PROMOTE NC_EXTRA_ARGS NC_TIMEOUT" \
    "       NC_QWEN4_PORT NC_RADEON_CARDS NC_VRAM_FREE_MAX_MIB NC_MEMAVAIL_MIN_MIB" \
    "       NC_VRAM_RESERVE_GB (default 1.0: --vram-reserve-gb 1.0; empty string disables the flag)" \
    "       NC_VRAM_HEADROOM_MIN_MIB (default 512: post-load gate, fails if total-used < this on any card)" \
    "       NC_MEMORY_MAX_GB (default 12) NC_MEMORY_MIN_GB (default 12) NC_MEMORY_SWAP_MAX_GB (default 0)" \
    "       NC_HOST_TOTAL_GB (optional: passes --host-total-gb; unset means the flag is not passed)" \
    "  starts strata-nemochonk on 8010 under systemd-run --user --scope with a fixed total memory cap" \
    "  (MemoryMax/MemoryMin/MemorySwapMax), taskset -c 0-2,4-7 (leaves CPU3, the card2 irq82 core, free)," \
    "  with HIP_VISIBLE_DEVICES=0,1, writes run/nemochonk-probe-<port>.pid and" \
    "  run/nemochonk-probe-<port>.preflight.txt"
}

say() { printf '%s\n' "$*" >&2; }
die() { printf 'start: %s\n' "$*" >&2; exit 1; }
bad() { printf 'start: %s\n' "$*" >&2; exit 2; }

BIN=${NC_BIN:-$ROOT/out/window_binaries_20261227/standalone_gfx906_build/strata-nemochonk}
MODEL=${NC_MODEL:-/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL}
TENSORFOLD=${NC_TENSORFOLD:-/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-DFlash2}
HOST=${NC_HOST:-127.0.0.1}
PORT=${NC_PORT:-8010}
CTX=${NC_CTX:-4096}
GPUS=${NC_GPUS:-2}
GPU_IDS=${NC_GPU_IDS:-0,1}
CPU_THREADS=${NC_CPU_THREADS:-7}
CPUSET=${NC_CPUSET:-0-2,4-7}
PROBE=${NC_PROBE:-1}
NPROBE=${NC_NPROBE:-5}
CHUNK=${NC_CHUNK:-512}
VRAM_EXPERTS=${NC_VRAM_EXPERTS_GB:-}
VRAM_RESERVE=${NC_VRAM_RESERVE_GB:-1.0}
PROMOTE=${NC_PROMOTE:-3}
EXTRA=${NC_EXTRA_ARGS:-}
TIMEOUT=${NC_TIMEOUT:-1800}
QWEN4_PORT=${NC_QWEN4_PORT:-8009}
CARDS=${NC_RADEON_CARDS:-card2 card3}
VRAM_FREE_MAX_MIB=${NC_VRAM_FREE_MAX_MIB:-1024}
MEMAVAIL_MIN_MIB=${NC_MEMAVAIL_MIN_MIB:-8192}
VRAM_HEADROOM_MIN_MIB=${NC_VRAM_HEADROOM_MIN_MIB:-512}
MEMORY_MAX_GB=${NC_MEMORY_MAX_GB:-12}
MEMORY_MIN_GB=${NC_MEMORY_MIN_GB:-12}
MEMORY_SWAP_MAX_GB=${NC_MEMORY_SWAP_MAX_GB:-0}
HOST_TOTAL_GB=${NC_HOST_TOTAL_GB:-}

while [ $# -gt 0 ]; do
  case "$1" in
    --nprobe|-n) NPROBE=${2:?--nprobe needs a value}; shift 2 ;;
    --chunk|-c) CHUNK=${2:?--chunk needs a value}; shift 2 ;;
    --ctx) CTX=${2:?--ctx needs a value}; shift 2 ;;
    --bin) BIN=${2:?--bin needs a value}; shift 2 ;;
    --port|-p) PORT=${2:?--port needs a value}; shift 2 ;;
    --cards) CARDS=${2:?--cards needs a value}; shift 2 ;;
    --no-probe) PROBE=0; shift ;;
    --probe) PROBE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) bad "unknown argument $1" ;;
  esac
done

for v in "$NPROBE" "$CHUNK" "$CTX" "$PORT" "$GPUS" "$CPU_THREADS" "$PROMOTE" "$TIMEOUT"; do
  case "$v" in ''|*[!0-9]*) bad "every count and port must be a number (got '$v')" ;; esac
done
for v in "$MEMORY_MAX_GB" "$MEMORY_MIN_GB" "$MEMORY_SWAP_MAX_GB"; do
  case "$v" in ''|*[!0-9.]*) bad "memory limits must be numbers in GiB (got '$v')" ;; esac
done
case "$PROBE" in 0|1) ;; *) bad "--no-probe/--probe only, NC_PROBE must be 0 or 1" ;; esac
if [ "$PROBE" = 1 ]; then
  if [ "$NPROBE" -lt 1 ] || [ "$NPROBE" -gt 15 ]; then bad "--nprobe must be 1..15"; fi
  if [ "$CHUNK" -lt $((NPROBE + 1)) ]; then bad "--chunk must be at least nprobe+1 ($((NPROBE + 1)))"; fi
fi
if [ "$QWEN4_PORT" = "$PORT" ]; then bad "port $PORT is Qwen4 prod; the probe must not share it"; fi
[ -x "$BIN" ] || bad "binary not executable: $BIN"
[ -d "$MODEL" ] || bad "model dir missing: $MODEL"
if [ "$PROBE" = 1 ]; then [ -d "$TENSORFOLD" ] || bad "tensorfold dir missing: $TENSORFOLD"; fi
if [ "$PROBE" = 1 ] && [ "${NC_BIN_FLAG_CHECK:-1}" = 1 ]; then
  command -v strings >/dev/null 2>&1 ||
    bad "flag check on but 'strings' is missing; install binutils or set NC_BIN_FLAG_CHECK=0 deliberately"
  BIN_STRINGS=$(strings -a "$BIN" 2>/dev/null || true)
  case "$BIN_STRINGS" in
    *--dflash2-multi-gpu*) ;;
    *) bad "binary carries no --dflash2-multi-gpu: $BIN (set NC_BIN_FLAG_CHECK=0 only for a known-good source)" ;;
  esac
fi

mkdir -p "$ROOT/run"
PIDF="$ROOT/run/nemochonk-probe-$PORT.pid"
LEGACY_PIDF="$ROOT/run/probe_window.pid"
LOG="$ROOT/run/nemochonk-probe-$PORT.log"
GATE="$ROOT/run/nemochonk-probe-$PORT.preflight.txt"

for f in "$PIDF" "$LEGACY_PIDF"; do
  if [ -f "$f" ]; then
    old=$(tr -dc '0-9' < "$f" | head -c 12 || true)
    if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
      die "refusing, pid $old from $f is alive"
    fi
    say "removing stale pid file $f"
    rm -f "$f"
  fi
done

if ss -H -ltn "sport = :$PORT" 2>/dev/null | grep -q .; then
  ss -H -ltn "sport = :$PORT" >&2 || true
  die "refusing, port $PORT is already listening"
fi

mem_avail_mib() { awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo; }
vram_used_mib() {
  local f="/sys/class/drm/$1/device/mem_info_vram_used"
  [ -r "$f" ] || { printf '%s' "-1"; return; }
  awk '{print int($1/1048576)}' "$f"
}
vram_total_mib() {
  local f="/sys/class/drm/$1/device/mem_info_vram_total"
  [ -r "$f" ] || { printf '%s' "-1"; return; }
  awk '{print int($1/1048576)}' "$f"
}

kfd_foreign() {
  local p fd t
  for p in /proc/[0-9]*; do
    [ -d "$p/fd" ] || continue
    for fd in "$p"/fd/*; do
      t=$(readlink "$fd" 2>/dev/null || true)
      case "$t" in
        /dev/kfd*)
          printf 'pid %s: ' "${p##*/}"
          tr '\0' ' ' < "$p/cmdline" 2>/dev/null | cut -c1-160
          printf '\n'
          break
          ;;
      esac
    done
  done | grep -Ei 'strata|nemochonk|glimmer' || true
}

runtime_env_gate() {
  local body
  body=$(curl -sS --max-time 5 "http://127.0.0.1:$QWEN4_PORT/health" 2>/dev/null) || return 1
  printf '%s' "$body" | grep -q '"status": *"ok"' || return 1
  return 0
}

MEMAVAIL=$(mem_avail_mib)
[ "$MEMAVAIL" -ge "$MEMAVAIL_MIN_MIB" ] || die "refusing, MemAvailable ${MEMAVAIL} MiB is below ${MEMAVAIL_MIN_MIB} MiB"

FOREIGN=$(kfd_foreign)
[ -z "$FOREIGN" ] || die "refusing, a strata/glimmer process holds /dev/kfd: $FOREIGN"

CARD_REPORT=""
for c in $CARDS; do
  used=$(vram_used_mib "$c")
  [ "$used" -ge 0 ] || die "refusing, cannot read VRAM for $c"
  [ "$used" -le "$VRAM_FREE_MAX_MIB" ] || die "refusing, $c holds ${used} MiB used (limit ${VRAM_FREE_MAX_MIB} MiB)"
  CARD_REPORT="$CARD_REPORT $c=${used}MiB"
done

runtime_env_gate || die "refusing, Qwen4 prod on 127.0.0.1:$QWEN4_PORT is not healthy"

{
  printf 'created=%s\n' "$(date -Iseconds)"
  printf 'memavailable_mib=%s\n' "$MEMAVAIL"
  printf 'memavailable_min_mib=%s\n' "$MEMAVAIL_MIN_MIB"
  printf 'radeon_used_mib=%s\n' "$CARD_REPORT"
  printf 'qwen4_port=%s\n' "$QWEN4_PORT"
  printf 'qwen4_health=ok\n'
  printf 'port=%s\n' "$PORT"
  printf 'bin=%s\n' "$BIN"
  printf 'bin_sha256=%s\n' "$(sha256sum "$BIN" | cut -d' ' -f1)"
  printf 'cpuset=%s\n' "$CPUSET"
  printf 'cpu_threads=%s\n' "$CPU_THREADS"
  printf 'vram_reserve_gb=%s\n' "$VRAM_RESERVE"
  printf 'vram_headroom_min_mib=%s\n' "$VRAM_HEADROOM_MIN_MIB"
  printf 'memory_max_gb=%s\n' "$MEMORY_MAX_GB"
  printf 'memory_min_gb=%s\n' "$MEMORY_MIN_GB"
  printf 'memory_swap_max_gb=%s\n' "$MEMORY_SWAP_MAX_GB"
  printf 'host_total_gb=%s\n' "$HOST_TOTAL_GB"
  printf 'probe=%s nprobe=%s chunk=%s ctx=%s gpus=%s gpu_ids=%s\n' "$PROBE" "$NPROBE" "$CHUNK" "$CTX" "$GPUS" "$GPU_IDS"
} > "$GATE"

FLAGS=(--model "$MODEL")
if [ "$PROBE" = 1 ]; then
  FLAGS+=(--tensorfold-weights "$TENSORFOLD" --dflash2-multi-gpu --dflash2-draft-probe "$NPROBE" --chunk "$CHUNK")
fi
FLAGS+=(--gpus "$GPUS" --gpu-ids "$GPU_IDS" --port "$PORT" --host "$HOST" --ctx "$CTX" --cpu-threads "$CPU_THREADS" --promote "$PROMOTE")
if [ -n "$VRAM_EXPERTS" ]; then FLAGS+=(--vram-experts-gb "$VRAM_EXPERTS"); fi
if [ -n "$VRAM_RESERVE" ]; then FLAGS+=(--vram-reserve-gb "$VRAM_RESERVE"); fi
if [ -n "$HOST_TOTAL_GB" ]; then FLAGS+=(--host-total-gb "$HOST_TOTAL_GB"); fi
if [ -n "$EXTRA" ]; then
  read -r -a EXTRA_ARR <<< "$EXTRA"
  FLAGS+=("${EXTRA_ARR[@]}")
fi

: > "$LOG"
export LD_LIBRARY_PATH="/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib"
export HSA_OVERRIDE_GFX_VERSION="9.0.6"
export HIP_VISIBLE_DEVICES="0,1"
unset CUDA_VISIBLE_DEVICES

# fixed total memory cap via a systemd user scope; --host-total-gb is an optional engine-side flag, passed only when NC_HOST_TOTAL_GB is set
setsid nohup bash -c 'printf %s "$$" > "$0"; exec "$@"' "$PIDF" \
  systemd-run --user --scope \
    -p "MemoryMax=${MEMORY_MAX_GB}G" -p "MemoryMin=${MEMORY_MIN_GB}G" -p "MemorySwapMax=${MEMORY_SWAP_MAX_GB}G" \
    taskset -c "$CPUSET" "$BIN" "${FLAGS[@]}" \
  > "$LOG" 2>&1 &
LAUNCH_PID=$!

NAME=$(basename "$BIN")
deadline=$((SECONDS + TIMEOUT))
t0=$SECONDS
ready=0
while [ "$SECONDS" -lt "$deadline" ]; do
  if grep -qE 'OpenAI-compatible HTTP\+SSE server listening on|^READY ' "$LOG" 2>/dev/null; then ready=1; break; fi
  if [ -f "$PIDF" ]; then
    live=$(tr -dc '0-9' < "$PIDF" | head -c 12 || true)
    if [ -n "$live" ] && ! kill -0 "$live" 2>/dev/null; then
      say "the engine exited before readiness, see $LOG"
      tail -n 60 "$LOG" >&2 || true
      exit 1
    fi
  elif ! kill -0 "$LAUNCH_PID" 2>/dev/null && [ $((SECONDS - t0)) -ge 10 ]; then
    say "the launcher exited before readiness, see $LOG"
    tail -n 60 "$LOG" >&2 || true
    exit 1
  fi
  sleep 2
done

if [ "$ready" -ne 1 ]; then
  say "no readiness line after ${TIMEOUT}s, see $LOG"
  tail -n 60 "$LOG" >&2 || true
  exit 1
fi

PID=$(tr -dc '0-9' < "$PIDF" | head -c 12 || true)
if [ -z "$PID" ] || ! kill -0 "$PID" 2>/dev/null; then
  say "readiness line seen but no live pid in $PIDF"
  exit 1
fi
CMD=$(tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null || true)
case "$CMD" in
  *"$NAME"*) ;;
  *) say "pid $PID cmdline is not $NAME: $CMD"; exit 1 ;;
esac
case "$CMD" in
  *"--port $PORT"*) ;;
  *) say "pid $PID cmdline does not carry --port $PORT: $CMD"; exit 1 ;;
esac

HEADROOM_REPORT=""
headroom_fail=0
for c in $CARDS; do
  total=$(vram_total_mib "$c")
  used=$(vram_used_mib "$c")
  if [ "$total" -lt 0 ] || [ "$used" -lt 0 ]; then
    say "cannot read VRAM total/used for $c"
    headroom_fail=1
    continue
  fi
  headroom=$((total - used))
  HEADROOM_REPORT="$HEADROOM_REPORT $c=total:${total}MiB,used:${used}MiB,headroom:${headroom}MiB"
  if [ "$headroom" -lt "$VRAM_HEADROOM_MIN_MIB" ]; then
    say "VRAM headroom gate FAILED on $c: total ${total} MiB, used ${used} MiB, headroom ${headroom} MiB < ${VRAM_HEADROOM_MIN_MIB} MiB"
    headroom_fail=1
  fi
done
printf 'vram_headroom_postload=%s\n' "$HEADROOM_REPORT" >> "$GATE"
if [ "$headroom_fail" -ne 0 ]; then
  say "stopping pid $PID after VRAM headroom gate failure"
  kill "$PID" 2>/dev/null || true
  exit 1
fi

printf 'start: pid %s, pidfile %s, log %s, gate %s\n' "$PID" "$PIDF" "$LOG" "$GATE"
printf 'start: VRAM headroom post-load%s (min %s MiB per card)\n' "$HEADROOM_REPORT" "$VRAM_HEADROOM_MIN_MIB"
printf 'start: memory scope MemoryMax=%sG MemoryMin=%sG MemorySwapMax=%sG\n' "$MEMORY_MAX_GB" "$MEMORY_MIN_GB" "$MEMORY_SWAP_MAX_GB"
printf 'start: MemAvailable before boot %s MiB, radeons%s, qwen4 %s healthy\n' "$MEMAVAIL" "$CARD_REPORT" "$QWEN4_PORT"
grep -m1 -E 'OpenAI-compatible HTTP\+SSE server listening on|^READY ' "$LOG" || true
grep -m1 -E 'Loaded in|Host RAM experts' "$LOG" || true
curl -sS --max-time 5 "http://$HOST:$PORT/health" || say "health check failed"
printf '\n'
