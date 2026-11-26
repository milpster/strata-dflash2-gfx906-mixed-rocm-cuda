#!/usr/bin/env bash
# w_tg2048.sh - run the W3t window: a TG rate at a 2,048-token cap, and refuse to report it
# below the contract's TG floor.
#
# Why this exists: the contract caps a TG claim at TG_CLAIM_MIN_GENERATED = 1000 tokens
# ACTUALLY generated, and six of the twelve W2 legs produced no TG number at all. The cause is
# the server's answer-room rule: with thinking ON and no budget of the request's own, thinking
# is closed at max_tokens - min(max(ANSWER_RESERVE_MIN 512, max_tokens // 4), max_tokens // 2)
# (run/port0218-server/serve/server.py:5507, v0215/serve/server.py:6405; ANSWER_RESERVE_MIN =
# 512 at :225). At the contract's 1,024 cap that is 512, the reply answers and ends at EOS, so
# the leg generates 512-513 tokens. At 2,048 the same rule leaves 1,536, and the recorded leg
# under that cap generated exactly 1,536 (records/W3p-B-pp-r2/B-pp239k-2048.json).
#
# W3t is the DECLARED window for that (port_ab_contract WINDOWS["W3t"]): W3p's prod serving
# shape - the same 239,663-token frozen corpus, the prod-shape request template and config
# variant (thinking ON), arm B (the prod pair's shape) - with the ONE declared difference that
# makes the measurement possible: the leg pp239k-tg2048 has its own 2,048 cap. Its own shape
# means a future window cannot inherit pp239k's 1,024 cap by accident, and this script refuses
# to start if the declared cap is under the floor.
#
# THE TG GATE: after each leg the script reads the judge line's GENERATED count out of the
# leg's own record (the same parser the gate uses) and, for a claim boot, asserts it is
# >= TG_CLAIM_MIN_GENERATED before printing anything as a TG rate. Below the floor it prints
# "not a TG measurement" and exits non-zero - never a rate from a short generation.
#
# GUARDS (paid-for failures; the same pattern w_noise144k.sh runs):
#   * ONE RUN AT A TIME: an flock on out/port-ab-runner.lock (shared with the other window
#     runners) plus w4_finish.sh's own lock, taken before the first boot. A held lock prints
#     the holder and exits 2, so a second copy cannot boot into the first one's sockets/port.
#   * PER-BOOT IDENTITY before a leg is fired: the boot log's own
#     "port_ab_boot: <KEY> engine <sha> helper <sha>" line, the engine log's
#     "engine started:" path, and the boot record's engine_sha256 / engine / port /
#     server_arm / server_tree. /health alone cannot catch a boot that came up under the wrong
#     server arm; a leg fired against the wrong tuple produces a number that looks fine. On a
#     mismatch the boot is stopped through port_ab_stop.sh, the cell counts as failed, and no
#     leg fires.
#   * THE LEG RUNS IN THE FOREGROUND under timeout 3600 and its exit status is read. Never poll
#     for ab9_driver: it appears seconds after launch, so a first-poll "not found" reads as
#     "finished" and stops the pair mid-prefill.
#
# Usage: w_tg2048.sh [--dry-run] [--waive-nonengine]
#   --dry-run          print prerequisite 0, every boot, leg, stop and the floor gate; run none
#   --waive-nonengine  waive prerequisite 0's non-engine RSS SUM gate for THIS invocation
set -uo pipefail
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
PY=.venv/bin/python
LEGS=bench/ab-v0210/rpcprof/port_ab_legs.py
PREREQ0=bench/ab-v0210/rpcprof/port_ab_prereq0.py
BOOT=bench/ab-v0210/rpcprof/port_ab_boot.sh
STOP=bench/ab-v0210/rpcprof/port_ab_stop.sh
WINDOW=W3t
SHAPE=pp239k-tg2048
OUT=${PORT_AB_OUT:-bench/ab-v0210/rpcprof/out/port-ab-20261123}
LOGD=bench/fault-va/out/logs
LOCK=bench/fault-va/out/port-ab-runner.lock
LOCK_SIBLING=bench/fault-va/out/w4-finish.lock
DRY_RUN=0
WAIVE=0

usage() {
  sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ; shift ;;
    --waive-nonengine) WAIVE=1 ; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "w_tg2048.sh: unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
done

say() { echo "[$(date +%H:%M:%S)] $*"; }

arm_identity() {   # ARM -> "engine_sha256 engine_path helper_sha256 server_tree port"
  "$PY" - "$ROOT" "$1" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/bench/ab-v0210/rpcprof")
import port_ab_configs as pc
spec = pc.ARMS[sys.argv[2]]
print(spec["engine_sha256"], spec["engine"], spec["helper_sha256"],
      spec["server_tree"], pc.TUPLE["port"])
PY
}

server_tree_of() {  # SERVER_ARM -> the tree its server must run from
  "$PY" - "$ROOT" "$1" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/bench/ab-v0210/rpcprof")
import port_ab_configs as pc
print(pc.ARMS[sys.argv[2]]["server_tree"])
PY
}

# --- one run at a time ---------------------------------------------------------------------
# A second copy of this runner would boot into the first one's sockets and port. The lock is
# taken before prerequisite 0 and therefore before the first boot; a held lock is a refusal,
# never a queue. The sibling lock is w4_finish.sh's, so neither runner can boot into the other.
take_lock() {
  exec 9>>"$LOCK" || { say "cannot open lock $LOCK"; exit 2; }
  if ! flock -n 9; then
    say "LOCK HELD: $LOCK - another window runner is live, refusing to start a second"
    if [ -s "$LOCK" ]; then sed 's/^/    holder: /' "$LOCK"; else say "    holder: (lock file empty)"; fi
    exit 2
  fi
  printf 'pid %s start %s script %s\n' "$$" "$(date -Is)" "$0" > "$LOCK"
  if [ -e "$LOCK_SIBLING" ]; then
    exec 8>>"$LOCK_SIBLING" || { say "cannot open $LOCK_SIBLING"; exit 2; }
    if ! flock -n 8; then
      say "LOCK HELD: $LOCK_SIBLING - w4_finish.sh (or another runner) is live; refusing to collide"
      exit 2
    fi
  fi
  trap 'exec 9>&-; exec 8>&- 2>/dev/null || true' EXIT
}

# The floor and the cap both come from the contract - never re-typed here, so neither the floor
# can be weakened nor the cap can drift back to 1,024 without this script failing first.
FLOOR=$("$PY" -c 'import sys; sys.path.insert(0, "bench/ab-v0210/rpcprof"); import port_ab_contract as C; print(C.TG_CLAIM_MIN_GENERATED)' 2>/dev/null) || FLOOR=1000
CAP=$("$PY" -c 'import sys; sys.path.insert(0, "bench/ab-v0210/rpcprof"); import port_ab_contract as C; print(C.gen_tokens("pp239k-tg2048", "W3t"))' 2>/dev/null) || CAP=0
if [[ ${CAP:-0} -lt ${FLOOR:-1000} ]]; then
  echo "REFUSING: W3t's declared cap is ${CAP:-0} and the TG floor is ${FLOOR:-1000}: gen_tokens() would keep an older cap and a leg under it cannot generate enough to be a TG measurement" >&2
  exit 2
fi
PORT=$("$PY" -c 'import sys; sys.path.insert(0, "bench/ab-v0210/rpcprof"); import port_ab_configs as pc; print(pc.TUPLE["port"])' 2>/dev/null) || PORT=8009
URL="http://127.0.0.1:${PORT:-8009}"

PREREQ0_ARGS=(--out "$OUT" --cache-dir "$OUT")
BOOT_EXTRA=()
if [[ $WAIVE -eq 1 ]]; then
  PREREQ0_ARGS+=(--waive-nonengine)
  BOOT_EXTRA+=(--waive-nonengine)
fi

plan_rows() {
  # The window's boots in contract order, from port_ab_legs.schedule() (keys, arms and server
  # arms included). Columns: arm server_arm boot rep role shapes.
  "$PY" - "$WINDOW" <<'PY'
import sys
sys.path.insert(0, "bench/ab-v0210/rpcprof")
import port_ab_legs as L
for row in L.schedule(sys.argv[1]):
    role = "pilot" if row.get("pilot") else ("warmup" if row.get("warmup") else "claim")
    print(row["arm"], row.get("server_arm") or row["arm"], row["boot"], row["rep"], role,
          ",".join(row["shapes"]))
PY
}

judge_row() {
  # $1 = the leg record. Prints: generated gen_tps read_tps judge_lines for REQUEST 2 (the
  # cached re-run, whose gen rate is the contract's decode metric). Uses records.JUDGE, the
  # same regex the gate checker uses.
  #
  # Which line is request 2: the record's own per-request byte range for request 2
  # (rec["requests"][-1]), and inside it the line with the LARGEST generated count. Neither
  # "the last line of the leg's slice" nor "the last line of request 2's slice" is safe: every
  # real request is followed, inside the SAME byte range, by a server-internal probe request
  # that generated 2 tokens. The measured W3p r2 record is exactly that shape (judge lines at
  # 14636: 1536, 15622: 2, 16563: 1536, 17111: 2; request 1 = [11825,15985), request 2 =
  # [15985,17474)). Reporting the 2-token probe as the decode rate would turn a 1,536-token
  # generation into a "2 tokens at 8.4 tok/s" TG measurement. A probe can never out-generate
  # the leg, so max-generated is safe: if the leg itself came up short, the max IS the short
  # number and the floor check below rejects it. Records without per-request ranges fall back
  # to the whole leg slice, same rule.
  "$PY" - "$1" <<'PY'
import json
import pathlib
import sys
sys.path.insert(0, "bench/ab-v0210/rpcprof")
import records
rec = json.loads(pathlib.Path(sys.argv[1]).read_text())
reqs = rec.get("requests") or []
if len(reqs) >= 2:
    span = reqs[-1]
    start = span.get("elog_start", rec["elog_start"])
    end = span.get("elog_end", rec["elog_end"])
else:
    start, end = rec["elog_start"], rec["elog_end"]
blob = pathlib.Path(rec["elog"]).read_bytes()[start:end].replace(b"\0", b"").decode("utf-8", "replace")
rows = [{"generated": int(m.group(7)), "gen_tps": float(m.group(9)), "read_tps": float(m.group(6))}
        for m in records.JUDGE.finditer(blob)]
if not rows:
    print("0 0 0 0")
    raise SystemExit(3)
# the leg's own generation is the largest in its range; a server-internal probe (2 tokens) is
# written into the same bytes and must never be read as the decode rate
best = max(rows, key=lambda row: row["generated"])
print(best["generated"], best["gen_tps"], best["read_tps"], len(rows))
PY
}

unpinned_boots() {
  # The boot plan refuses any key the frozen manifest does not pin, so say so BEFORE a boot is
  # attempted. Prints one unpinned boot key per line (nothing when every key is pinned). The
  # manifest is written by port_ab_prepare.py --prepare, which is its owner's call to run.
  "$PY" - "$WINDOW" <<'PY'
import json
import pathlib
import sys
sys.path.insert(0, "bench/ab-v0210/rpcprof")
import port_ab_configs as pc
import port_ab_legs as L
if not pathlib.Path(L.MANIFEST).is_file():
    print("MANIFEST-MISSING " + str(L.MANIFEST))
    raise SystemExit(0)
manifest = json.loads(pathlib.Path(L.MANIFEST).read_text())
pinned = manifest.get("configs") or {}
for row in L.schedule(sys.argv[1]):
    key = pc.boot_key(sys.argv[1], row["arm"], row["rep"], row["boot"])
    if key not in pinned:
        print(key)
PY
}

# The expected tuple, proven from five places: the boot wrapper's identity line (the plan it
# sourced after prerequisite 0 passed), the engine log's "engine started:" path, the boot
# record (engine sha, path, SERVER arm, server tree, helper sha, port, start time), the record's
# own mtime, and the live process's /proc/<pid>/exe. The record alone proves a plan ran; only
# the live process proves what is answering the port.
identity_check() {   # KEY ARM BOOT_EPOCH SERVER_ARM [BOOT_LOG] -> 0 when the boot is the tuple
  local key=$1 arm=$2 since=$3 srv_arm=$4
  local want_sha="" want_exe="" want_helper="" want_srv="" want_port="" want_srv_arm="$srv_arm"
  local blew_sha="" blew_helper="" elog_exe="" rec_line="" bad=0 pid="" live_exe=""
  local blo="${5:-$LOGD/$key-boot.log}" elog="$OUT/logs/$key.engine.log" rec="$OUT/boots/$key.json"
  read -r want_sha want_exe want_helper want_srv want_port < <(arm_identity "$arm")
  # BOTH paths must be absolute: the boot record stores an absolute server_tree
  # (e.g. /mnt/srcds/Strata/run/port0218-server), and comparing it to the relative
  # "run/port0218-server" from the arm configs would fail every legitimate boot.
  want_srv="$ROOT/$(server_tree_of "$srv_arm")"
  want_exe="$ROOT/$want_exe"
  IDENTITY_EXPECTED="engine $arm ${want_sha:0:12} $want_exe + helper ${want_helper:0:8} | server $srv_arm $want_srv | port $want_port"

  if [ -f "$blo" ]; then
    blew_sha=$(grep -a -m1 "^port_ab_boot: $key engine " "$blo" | awk '{print $4}')
    blew_helper=$(grep -a -m1 "^port_ab_boot: $key engine " "$blo" | awk '{print $6}')
    if grep -qa 'REFUSING' "$blo"; then
      say "    boot log carries a REFUSING line: $(grep -a -m1 'REFUSING' "$blo" | cut -c1-120)"
      bad=$((bad + 1))
    fi
  else
    say "    no boot log at $blo"
    bad=$((bad + 1))
  fi
  [ "${blew_sha:0:12}" = "${want_sha:0:12}" ] || {
    say "    boot log engine sha '${blew_sha:-none}' != expected arm $arm '${want_sha:0:12}'"
    bad=$((bad + 1)); }
  [ "${blew_helper:0:8}" = "${want_helper:0:8}" ] || {
    say "    boot log helper sha '${blew_helper:-none}' != expected '${want_helper:0:8}'"
    bad=$((bad + 1)); }

  if [ -f "$elog" ]; then
    elog_exe=$(tr -d '\000' < "$elog" | grep -a 'engine started: ' | tail -1 \
      | sed 's/.*engine started: //' | awk '{print $1}')
  fi
  [ "$elog_exe" = "$want_exe" ] || {
    say "    engine log's last 'engine started:' path '${elog_exe:-none}' != expected '$want_exe'"
    bad=$((bad + 1)); }

  if [ -f "$rec" ]; then
    rec_line=$($PY -c 'import json,sys
try: d=json.load(open(sys.argv[1]))
except Exception: d={}
print("|".join(str(d.get(k) or "-") for k in ("engine_sha256","engine","port","server_arm","server_tree","helper_sha256","started_epoch")))' "$rec")
  fi
  local rec_sha rec_exe rec_port rec_srv_arm rec_srv_tree rec_helper rec_started
  IFS='|' read -r rec_sha rec_exe rec_port rec_srv_arm rec_srv_tree rec_helper rec_started <<< "${rec_line:------}"
  [ "$rec_sha" = "$want_sha" ] || { say "    boot record engine_sha256 '${rec_sha:-missing}' != expected '$want_sha'"; bad=$((bad + 1)); }
  [ "$rec_exe" = "$want_exe" ] || { say "    boot record engine '${rec_exe:-missing}' != expected '$want_exe'"; bad=$((bad + 1)); }
  [ "$rec_port" = "$want_port" ] || { say "    boot record port '${rec_port:-missing}' != expected '$want_port'"; bad=$((bad + 1)); }
  # The server half: the arm with the same config cwd would pass every engine check and still
  # measure a native control, which is exactly the 2026-11-25 defect.
  [ "$rec_srv_arm" = "$want_srv_arm" ] || { say "    boot record server_arm '${rec_srv_arm:-missing}' != expected '$want_srv_arm'"; bad=$((bad + 1)); }
  [ "$rec_srv_tree" = "$want_srv" ] || { say "    boot record server_tree '${rec_srv_tree:-missing}' != expected '$want_srv'"; bad=$((bad + 1)); }
  [ "$rec_helper" = "$want_helper" ] || { say "    boot record helper_sha256 '${rec_helper:-missing}' != expected '$want_helper'"; bad=$((bad + 1)); }
  awk -v started="$rec_started" -v since="$since" 'BEGIN{exit !(started + 0 >= since - 1)}' || {
    say "    boot record started_epoch ${rec_started} predates this boot ($since)"
    bad=$((bad + 1)); }
  if [ -f "$rec" ]; then
    [ "$(stat -c %Y "$rec")" -ge "$((since - 1))" ] || {
      say "    boot record mtime is older than this boot; it is a previous run's file"
      bad=$((bad + 1)); }
  fi

  # What is actually answering the port, independent of any record. Resolve the pid by EXACT
  # exe path rather than through bench/fault-va/engine_pid.sh: that helper accepts any basename
  # matching strata-*, which is meant to cover the expert helper too, and it returns the first
  # match. A helper matched first would make this check fail closed on a legitimate boot, so the
  # expected path itself is the search key here.
  pid=""
  live_exe=""
  for cand in $(ps -eo pid=,args= | awk '$3=="--serve" {print $1}'); do
    cand_exe=$(readlink "/proc/$cand/exe" 2>/dev/null || true)
    if [ "$cand_exe" = "$want_exe" ]; then pid=$cand; live_exe=$cand_exe; break; fi
  done
  if [ -z "$pid" ]; then
    say "    no process runs '$want_exe --serve', so the port is answered by something unknown"
    bad=$((bad + 1))
  fi

  # The server half, live. Until now it was proven only by the boot record, which the boot
  # itself writes: a record can say "server A" while a different tree answers the port. The
  # boot launches "$PY $TREE/serve/server.py --engine strata --config .. --port <port>", so
  # the tree's own path in a live argv is the evidence, not the record.
  local srv_pid=""
  # ps -eo pid= already suppresses the header, so there is nothing to skip here
  for cand in $(ps -eo pid=); do
    cand_cmd=$(tr '\000' ' ' < "/proc/$cand/cmdline" 2>/dev/null || true)
    case "$cand_cmd" in
      *"$want_srv/serve/server.py"*)
        case "$cand_cmd" in
          *"--port $want_port"*) srv_pid=$cand; break ;;
        esac ;;
    esac
  done
  if [ -z "$srv_pid" ]; then
    say "    no live server runs '$want_srv/serve/server.py --port $want_port'"
    bad=$((bad + 1))
  fi

  IDENTITY_FOUND="boot-log engine ${blew_sha:0:12} helper ${blew_helper:0:8} | engine-log ${elog_exe:-none} | record engine ${rec_sha:0:12} server '${rec_srv_arm:-?}' '${rec_srv_tree:-?}' helper ${rec_helper:0:8} port ${rec_port:-?} | live engine ${pid:-none} ${live_exe:-none} | live server ${srv_pid:-none} $want_srv"
  return "$bad"
}

ROWS=$(plan_rows) || { echo "could not read the schedule for $WINDOW" >&2; exit 1; }
[[ -n $ROWS ]] || { echo "the schedule for $WINDOW is empty" >&2; exit 1; }

# Every boot this window will run must already be pinned in the frozen manifest, or
# port_ab_boot_plan.py refuses it mid-boot. Say it here, with the command that fixes it.
UNPINNED=$(unpinned_boots)

if [[ $DRY_RUN -eq 1 ]]; then
  echo "dry-run: $WINDOW from port_ab_legs.schedule() ($(printf '%s\n' "$ROWS" | wc -l) boots)"
  echo "dry-run: declared cap $CAP, TG floor $FLOOR (cap >= floor, else this script refuses)"
  if [[ -n $UNPINNED ]]; then
    echo "dry-run: NOTE: these boot(s) are not yet pinned in the frozen manifest:"
    printf '%s\n' "$UNPINNED" | sed 's/^/  /'
    echo "dry-run: the real run REFUSES until port_ab_prepare.py --prepare (its owner) pins them"
  else
    echo "dry-run: every planned boot is pinned in the frozen manifest"
  fi
  echo "dry-run: prerequisite 0 once, before any boot:"
  echo "  $PY $PREREQ0 ${PREREQ0_ARGS[*]}"
  echo "dry-run: exclusive flock on $LOCK (+ $LOCK_SIBLING) before the first boot; held -> print holder, exit 2"
  while read -r arm server_arm boot rep role shapes; do
    key="$WINDOW-$arm-$boot-r$rep"
    echo ""
    echo "dry-run: $key ($role, engine arm $arm, server arm $server_arm)"
    echo "  bash $BOOT $WINDOW $arm $boot $rep --server-arm $server_arm ${BOOT_EXTRA[*]:-}"
    IFS=, read -r -a SHAPES <<< "$shapes"
    for shape in "${SHAPES[@]}"; do
      echo "  $PY $LEGS --window $WINDOW --arm $arm --boot $boot --rep $rep --shape $shape --run"
    done
    echo "  bash $STOP $WINDOW $arm $boot $rep"
    echo "  verify identity before any leg: boot-log '$key' engine/helper shas, engine-log 'engine started:' path, boot record engine_sha256/engine/port/server_arm/server_tree"
    echo "        else: BOOT-IDENTITY-MISMATCH, stop through port_ab_stop.sh, count the cell failed, fire no leg"
    echo "  gate: $OUT/records/$key/$arm-$SHAPE.json judge line must show generated >= $FLOOR"
    if [[ $role == claim ]]; then
      echo "        (a claim boot under the floor prints 'not a TG measurement' and exits non-zero)"
    else
      echo "        (this boot is $role: reported, never a TG rate)"
    fi
  done <<< "$ROWS"
  echo ""
  echo "dry-run: gate-check the window: $PY $LEGS --check $WINDOW"
  echo "dry-run: nothing was run; no boot, no leg, no GPU work"
  exit 0
fi

if [[ -n $UNPINNED ]]; then
  echo "REFUSING: $WINDOW is not in the frozen manifest yet; no boot was attempted. Unpinned:" >&2
  printf '%s\n' "$UNPINNED" | sed 's/^/  /' >&2
  echo "  fix: python3 bench/ab-v0210/rpcprof/port_ab_prepare.py --prepare  (its owner's call)" >&2
  exit 1
fi

mkdir -p "$LOGD"
take_lock
say "prerequisite 0 (once, before any boot)"
"$PY" "$PREREQ0" "${PREREQ0_ARGS[@]}" || {
  echo "REFUSING: prerequisite 0 failed; no boot was attempted (see above)" >&2
  exit 1
}

DECLARED=0
MEASURED=0
FAILED=0
SUMMARY=""
while read -r arm server_arm boot rep role shapes; do
  key="$WINDOW-$arm-$boot-r$rep"
  blog="$LOGD/w3t-boot-$arm-$boot-r$rep.log"
  say "boot $key ($role, engine arm $arm, server arm $server_arm)"
  since=$(date +%s)
  bash "$BOOT" "$WINDOW" "$arm" "$boot" "$rep" --server-arm "$server_arm" "${BOOT_EXTRA[@]}" \
    > "$blog" 2>&1 &
  bp=$!
  ok=0
  i=0
  for i in $(seq 1 60); do
    h=$(curl -fsS -m 2 "$URL/health" 2>/dev/null | head -c 12 || true)
    [[ -n $h ]] && { ok=1; break; }
    kill -0 "$bp" 2>/dev/null || break
    sleep 10
  done
  if [[ $ok -ne 1 ]]; then
    say "  $key did NOT become healthy; see $blog"
    grep -aE 'REFUSING|FAIL|PROBLEM|Traceback' "$blog" 2>/dev/null | head -3 | cut -c1-160 | sed 's/^/    /'
    bash "$STOP" "$WINDOW" "$arm" "$boot" "$rep" >/dev/null 2>&1
    FAILED=$((FAILED + 1))
    SUMMARY+="$key $role HEALTH-FAILED"$'\n'
    continue
  fi
  if ! identity_check "$key" "$arm" "$since" "$server_arm" "$blog"; then
    say "BOOT-IDENTITY-MISMATCH $key expected=[$IDENTITY_EXPECTED] found=[$IDENTITY_FOUND]"
    bash "$STOP" "$WINDOW" "$arm" "$boot" "$rep" 2>&1 | tail -2 | sed 's/^/    /'
    FAILED=$((FAILED + 1))
    SUMMARY+="$key $role BOOT-IDENTITY-MISMATCH"$'\n'
    continue
  fi
  say "  identity ok: $IDENTITY_FOUND"
  say "  healthy after ~$((i * 10))s"
  IFS=, read -r -a SHAPES <<< "$shapes"
  ANNOUNCE=()
  for shape in "${SHAPES[@]}"; do ANNOUNCE+=(--shape "$shape"); done
  say "  firing ${SHAPES[*]} at the $CAP cap in the foreground under timeout 3600"
  timeout 3600 "$PY" "$LEGS" --window "$WINDOW" --arm "$arm" --boot "$boot" --rep "$rep" \
    "${ANNOUNCE[@]}" --run > "$LOGD/$key-leg.log" 2>&1
  rc=$?
  tail -2 "$LOGD/$key-leg.log" | sed 's/^/    /'
  leg_ok=1
  if [[ $rc -eq 124 ]]; then
    say "  LEG-TIMEOUT $key after 3600s - the leg command was killed; the run is truncated"
    leg_ok=0
  elif [[ $rc -ne 0 ]]; then
    say "  leg command reported failure for $key (exit $rc); see $LOGD/$key-leg.log"
    leg_ok=0
  fi
  bash "$STOP" "$WINDOW" "$arm" "$boot" "$rep" 2>&1 | tail -2 | sed 's/^/    /'

  # THE TG GATE: the judge line's GENERATED count, from the leg's own record.
  rec="$OUT/records/$key/$arm-$SHAPE.json"
  generated=0
  gen_tps=0
  read_tps=0
  lines=0
  if [[ -f $rec ]]; then
    read -r generated gen_tps read_tps lines <<< "$(judge_row "$rec" || true)"
  fi
  [[ -z $generated ]] && generated=0
  [[ -z $gen_tps ]] && gen_tps=0
  [[ -z $read_tps ]] && read_tps=0
  [[ -z $lines ]] && lines=0
  DECLARED=$((DECLARED + 1))
  if [[ $leg_ok -ne 1 || $lines -eq 0 ]]; then
    say "  $key produced no judge line (record: $rec); no TG rate"
    FAILED=$((FAILED + 1))
    SUMMARY+="$key $role NO-JUDGE-LINE"$'\n'
  elif [[ $role != claim ]]; then
    say "  $role (discarded, in no sample): $key generated $generated tokens at $gen_tps tok/s"
    if [[ $generated -lt $FLOOR ]]; then
      say "  WARN: the $role generation was under the $FLOOR floor; the claim boots decide the result"
    fi
    SUMMARY+="$key $role generated=$generated gen_tps=$gen_tps (not a TG rate: $role)"
  elif [[ $generated -lt $FLOOR ]]; then
    echo "  not a TG measurement: $key generated $generated token(s) < $FLOOR-token floor (request 2, $lines judge line(s)) - the answer-room cap bound generation, so this boot reports no TG rate"
    FAILED=$((FAILED + 1))
    SUMMARY+="$key claim generated=$generated NOT-A-TG-MEASUREMENT"
  else
    MEASURED=$((MEASURED + 1))
    say "  TG measurement: $key generated $generated tokens at $gen_tps tok/s (request 2, cached re-run; request 1 read $read_tps tok/s)"
    SUMMARY+="$key claim generated=$generated gen_tps=$gen_tps read_tps=$read_tps"
  fi
  SUMMARY+=$'\n'
done <<< "$ROWS"

echo ""
echo "$WINDOW summary (TG floor $FLOOR, declared cap $CAP; only 'claim' rows are TG rates):"
printf '%s' "$SUMMARY" | sed 's/^/  /'
if [[ $FAILED -gt 0 ]]; then
  echo "w_tg2048.sh: $FAILED failure(s) - not a TG measurement; no TG rate is reported from a leg that did not clear the floor" >&2
  exit 1
fi
say "$MEASURED claim boot(s) cleared the $FLOOR-token floor; gate-checking the window"
"$PY" "$LEGS" --check "$WINDOW"
rc=$?
say "check exit $rc"
exit "$rc"
