#!/usr/bin/env bash
# w_noise144k.sh - the 144k prefill NOISE FLOOR, arms interleaved A/B.
#
# THE QUESTION this answers: is there ANY engine delta at 144k, or is the -4.7 % the earlier
# 144k boots reported inside the noise? That number came from 2 boots per arm whose own
# within-arm spreads were 1.1 % (A) and 4.5 % (B), and whose legs ran at swap levels from
# 2.9 GiB to 13.8 GiB - a spread that correlated with rate at r = -0.90. A delta smaller than
# each arm's own spread, read across different swap regimes, cannot be an arm effect. So this
# runner does the three things the earlier 144k boots did not:
#   1. INTERLEAVES the arms in the WINDOW's own order (A B B A A B ...), never one arm then the
#      other, so a session drift - thermal, page cache, swap growth - cannot masquerade as an
#      arm effect;
#   2. reports every leg's max_swap_used_mib and min_avail_mib BESIDE its rate, and marks a leg
#      OUT-OF-BAND (its swap more than 2 GiB from the run's first leg) instead of pooling it:
#      a rate measured in another swap regime is not this run's rate;
#   3. prints each arm's spread next to the between-arm delta and says, per arm, whether that
#      spread exceeds the delta. A delta inside an arm's own spread is not a delta.
#
# WHAT IT CANNOT CONCLUDE: 4-5 boots per arm make a DESCRIPTIVE separation between two builds,
# never a significance statement. There is no pre-registered test for this window, the boots are
# not independent draws (one box, one thermal history, one page cache), and an OUT-OF-BAND leg is
# dropped rather than adjusted. The honest output is "the delta is (is not) larger than both
# arms' spreads", never "arm A is 4.7 % faster".
#
# GUARDS (each is a failure this harness has already paid for):
#   0. THE PLAN IS THE WINDOW'S, NOT THIS FILE'S. The cells come from port_ab_legs.schedule()
#      and the SERVER arm from that same row - never from port_ab_boot.sh's $ARM default, which
#      is how a cross cell was once measured as a native control under a cross key. A window
#      this runner cannot read, or one that does not plan 4-5 claim boots per arm, is REFUSED
#      here: it boots nothing.
#      THE SCHEDULE'S WARMUP BOOTS ARE FIRED AND DISCARDED, before the claims. They exist to
#      leave the page cache and the expert cache in the state the first claim boot will see, so
#      a noise floor that skips them measures a first-touch box - the confound the earlier
#      2-boots-per-arm 144k numbers carried. Each warmup is booted, identity-checked and its
#      shapes fired exactly as a claim is; its records are judged ONLY to confirm the boot was
#      healthy and enter no rate, count or delta. A warmup that cannot be shown healthy STOPS
#      the run before any claim boot: the claims that followed would be measured on an unwarmed
#      box. A window that schedules a pilot boot is REFUSED - a pilot is a different concept
#      (its deltas are frozen into the manifest before the claims), not this runner's job.
#   1. prerequisite 0 runs ONCE, before any boot, and its exit status is checked as well as its
#      verdict (a precheck that prints OPEN and then dies has opened nothing). Its refusal is
#      this script's exit code (3 refused, 4 unreadable precheck).
#   2. ONE RUN AT A TIME: an flock on out/port-ab-runner.lock (shared with w_short_b.sh), plus a
#      second flock on w4_finish.sh's own lock so a window runner cannot boot into it, nor it
#      into this one. A held lock prints the holder and exits 2.
#   3. PER-BOOT IDENTITY before a leg is fired: engine sha256 and path, the SERVER arm and its
#      tree, the helper sha256, the port, a boot record newer than this boot, and the live
#      processes' own /proc/<pid>/exe and cmdline. A record can say "server A" while another
#      tree answers the port; only the live process proves what is being measured.
#   4. PER-SHAPE JUDGING: each shape's own record is judged against its own engine-log byte
#      window - cold (0 reused), the shape's own token band, the frozen corpus digest, this
#      leg's start time and this arm's pinned engine. An INVALID leg is logged and counted,
#      never pooled.
#
# --dry-run prints the planned cells, the derived server arms and the shapes, and runs ONLY the
# prerequisite gate: it boots nothing, fires nothing and starts no process. It is safe with no
# GPU and no window, and on a box where the gate refuses it exits with the gate's code.
# --waive-nonengine passes the operator's non-engine RSS waiver to the gate; it is OFF by
# default so every waiver is an explicit act.
# --summarize FILE re-prints the final tables from a finished run's legs file (no GPU, no boot).
# --judge-leg RECORD ARM WINDOW SHAPE SINCE audits ONE leg record with this runner's own judge.
#
# Exit codes: 0 all cells measured and no leg invalid; 1 a cell failed or a leg was invalid;
#             2 lock held / usage; 3 the window or the gate refused; 4 the precheck was unreadable.
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
ROOT=/mnt/srcds/Strata
PY=python3
LEGS=bench/ab-v0210/rpcprof/port_ab_legs.py
BOOT=bench/ab-v0210/rpcprof/port_ab_boot.sh
STOP=bench/ab-v0210/rpcprof/port_ab_stop.sh
OUT=bench/ab-v0210/rpcprof/out/port-ab-20261123
LOGD=bench/fault-va/out/logs
LOCK=bench/fault-va/out/port-ab-runner.lock
LOCK_SIBLING=bench/fault-va/out/w4-finish.lock
WIN=${PORT_AB_NOISE_WINDOW:-W5}
SHAPE=dec144k
MIN_BOOTS=4
MAX_BOOTS=5
SWAP_BAND_MIB=2048
DRY=0
WAIVE=0
ALLOW_RERUN=0
SUMMARY_ONLY=""
CHECK_LEG=""
CHECK_ARGS=()
CELLS_FAILED=0
LEGS_MEASURED=0
LEGS_INVALID=0
# Warmup boots are counted here and NOWHERE else: they are the window's first-touch boots, not a
# sample, so they never reach LEGS_MEASURED, LEGS_INVALID, the legs file or any table.
WARMUPS_OK=0
WARMUPS_BAD=0
STOP_CLAIMS=0
IDENTITY_EXPECTED=""
IDENTITY_FOUND=""
STAMP=$(date +%Y%m%d-%H%M%S)
RUN_LEGS=""

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --waive-nonengine) WAIVE=1; shift ;;
    --allow-rerun) ALLOW_RERUN=1; shift ;;
    --window) WIN=${2:?--window needs a window id}; shift 2 ;;
    --summarize) SUMMARY_ONLY=${2:?--summarize needs a legs file}; shift 2 ;;
    --judge-leg)
      CHECK_LEG=${2:?--judge-leg needs a leg record}; shift 2
      [ "$#" -ge 4 ] || { echo "--judge-leg needs RECORD ARM WINDOW SHAPE SINCE_EPOCH" >&2; exit 2; }
      CHECK_ARGS=("$1" "$2" "$3" "$4"); shift 4 ;;
    -h|--help)
      echo "usage: w_noise144k.sh [--dry-run] [--waive-nonengine] [--allow-rerun] [--window ID]"
      echo "       w_noise144k.sh --summarize LEGS_JSONL"
      echo "       w_noise144k.sh --judge-leg RECORD ARM WINDOW SHAPE SINCE_EPOCH"
      exit 0 ;;
    *) echo "w_noise144k: unknown argument: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$LOGD"
RUN_LEGS="$LOGD/w-noise144k-$STAMP.legs.jsonl"
say() { echo "[$(date +%H:%M:%S)] $*"; }

# --- the window's plan ---------------------------------------------------------------------
# Every row is validated here, before anything boots: one shape per boot, that shape is the 144k
# corpus, the arms get an equal 4-5 CLAIM boots each, and every warmup boot precedes every claim
# boot (a claim measured before the warmup is a first-touch claim). The plan carries the window's
# rows in schedule order with their ROLE:
#   warmup  fired first, judged only for health, then DISCARDED - in no rate, count or delta;
#   claim   the sample: 4-5 boots per arm, interleaved as the window's own block orders them.
# The server arm each row prints is the one port_ab_boot.sh is given - never the boot script's
# own default.
plan_cells() {
  $PY - "$ROOT" "$WIN" "$SHAPE" "$MIN_BOOTS" "$MAX_BOOTS" <<'PY'
import sys

root, win, shape, lo, hi = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, root + "/bench/ab-v0210/rpcprof")
try:
    import port_ab_contract as C
    import port_ab_legs as L
except Exception as error:                                    # noqa: BLE001 - reported, not raised
    print("REFUSING: cannot import the harness contract: %s" % error, file=sys.stderr)
    raise SystemExit(3)
if win not in C.WINDOWS:
    print("REFUSING: the contract has no window %r (it plans: %s). The window definition is "
          "owned by the contract lane; this runner only reads it."
          % (win, ", ".join(sorted(C.WINDOWS))), file=sys.stderr)
    raise SystemExit(3)
try:
    rows = L.schedule(win)
except Exception as error:                                    # noqa: BLE001
    print("REFUSING: the schedule of window %r could not be built: %s" % (win, error),
          file=sys.stderr)
    raise SystemExit(3)
if any(r.get("pilot") for r in rows):
    print("REFUSING: window %r schedules a PILOT boot. A pilot's deltas are frozen into the "
          "manifest before the claims - pilot semantics this runner does not have. Nothing was "
          "booted." % win, file=sys.stderr)
    raise SystemExit(3)
# The warmups must be the window's FIRST boots: a claim measured before them sees a first-touch
# box, which is the one thing they exist to prevent.
seen_claim = False
for row in rows:
    if row.get("warmup"):
        if seen_claim:
            print("REFUSING: window %r schedules a warmup (%s r%s) after a claim boot; the claim "
                  "before it was not preceded by every warmup" % (win, row["arm"], row["rep"]),
                  file=sys.stderr)
            raise SystemExit(3)
    else:
        seen_claim = True
claim = [r for r in rows if not r.get("warmup")]
if not claim:
    print("REFUSING: window %r schedules no claim boot" % win, file=sys.stderr)
    raise SystemExit(3)
counts, out = {}, []
for row in rows:                       # every row, warmups included, in schedule order
    shapes = [str(s) for s in row.get("shapes") or []]
    if shapes != [shape]:
        print("REFUSING: %s r%s carries %s; this runner measures exactly [%s]"
              % (row["arm"], row["rep"], shapes, shape), file=sys.stderr)
        raise SystemExit(3)
    role = "warmup" if row.get("warmup") else "claim"
    if role == "claim":
        counts[row["arm"]] = counts.get(row["arm"], 0) + 1
    out.append("%s %s %s %s %s" % (role, row["arm"], row["boot"], row["rep"],
                                   row.get("server_arm") or row["arm"]))
warm = sum(1 for row in rows if row.get("warmup"))
if warm and warm % 2 != 0:
    print("REFUSING: window %r schedules %d warmup boot(s); a first-touch warmup is per arm, so "
          "the count must be even" % (win, warm), file=sys.stderr)
    raise SystemExit(3)
nominal = C.SHAPES[C.corpus_shape(shape)].get("tokens_expected") or 0
if nominal < 100000:
    print("REFUSING: shape %r serves ~%d tokens; this runner is the 144k floor (>= 100,000)"
          % (shape, nominal), file=sys.stderr)
    raise SystemExit(3)
short = [a for a in ("A", "B") if not lo <= counts.get(a, 0) <= hi]
if short:
    print("REFUSING: window %r plans A=%d, B=%d claim boot(s); the noise floor needs %d-%d per "
          "arm, interleaved" % (win, counts.get("A", 0), counts.get("B", 0), lo, hi),
          file=sys.stderr)
    raise SystemExit(3)
if counts.get("A", 0) != counts.get("B", 0):
    print("REFUSING: window %r is unbalanced (A=%d, B=%d): an unequal plan cannot become an "
          "equal sample" % (win, counts.get("A", 0), counts.get("B", 0)), file=sys.stderr)
    raise SystemExit(3)
print("\n".join(out))
PY
}

# server_arm of one scheduled cell, from the window's own schedule. A cell the schedule does not
# know is a bug in this runner, never a guess.
cell_spec() {   # ARM BOOT REP -> server_arm
  $PY - "$ROOT" "$WIN" "$1" "$2" "$3" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/bench/ab-v0210/rpcprof")
import port_ab_legs as L
win, arm, boot, rep = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
for row in L.schedule(win):
    if row["arm"] == arm and row["boot"] == boot and int(row["rep"]) == rep:
        print(row.get("server_arm") or arm)
        raise SystemExit(0)
raise SystemExit("no schedule row for %s arm %s boot %s rep %s" % (win, arm, boot, rep))
PY
}

arm_identity() {   # ARM -> "engine_sha256 engine_path helper_sha256 server_tree port"
  $PY - "$ROOT" "$1" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/bench/ab-v0210/rpcprof")
import port_ab_configs as pc
spec = pc.ARMS[sys.argv[2]]
print(spec["engine_sha256"], spec["engine"], spec["helper_sha256"],
      spec["server_tree"], pc.TUPLE["port"])
PY
}

server_tree_of() {  # SERVER_ARM -> the tree its server must run from
  $PY - "$ROOT" "$1" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/bench/ab-v0210/rpcprof")
import port_ab_configs as pc
print(pc.ARMS[sys.argv[2]]["server_tree"])
PY
}

shape_info() {     # SHAPE -> "corpus_bytes tokens_expected gen_cap kind"
  $PY - "$ROOT" "$WIN" "$1" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/bench/ab-v0210/rpcprof")
import port_ab_contract as C
win, shape = sys.argv[2], sys.argv[3]
params = C.SHAPES[C.corpus_shape(shape)]
cap = C.gen_tokens(shape, win) if shape in C.LEGS else "-"
print(params["bytes"], params.get("tokens_expected"), cap, C.LEGS.get(shape, {}).get("kind", "-"))
PY
}

# --- one run at a time ---------------------------------------------------------------------
take_lock() {
  exec 9>>"$LOCK" || { say "cannot open lock $LOCK"; exit 2; }
  if ! flock -n 9; then
    say "LOCK HELD: $LOCK - another window runner is live, refusing to start a second"
    if [ -s "$LOCK" ]; then sed 's/^/    holder: /' "$LOCK"; else say "    holder: (lock file empty)"; fi
    exit 2
  fi
  printf 'pid %s start %s script %s\n' "$$" "$(date -Is)" "$0" > "$LOCK"
  # The sibling lock is w4_finish.sh's. Taking it too is what keeps the two runners from booting
  # into each other's sockets and port; it is a lock, never a file this runner edits.
  if [ -e "$LOCK_SIBLING" ]; then
    exec 8>>"$LOCK_SIBLING" || { say "cannot open $LOCK_SIBLING"; exit 2; }
    if ! flock -n 8; then
      say "LOCK HELD: $LOCK_SIBLING - w4_finish.sh (or another runner) is live; refusing to collide"
      exit 2
    fi
  fi
  trap 'exec 9>&-; exec 8>&- 2>/dev/null || true' EXIT
}

# prerequisite 0 (read-only: /proc, ps, statvfs; no signals, no GPU). Its verdict is OPEN,
# "OPEN (WAIVED: ...)" or REFUSED - it never prints PASS, and an absent verdict is a broken
# precheck, not a refusal (exit 4).
prereq_gate() {
  local log rc verdict
  log="$LOGD/prereq-noise144k-$(date +%Y%m%d-%H%M%S).log"
  say "prerequisite 0 (pre-boot gate) -> $log"
  local args=(--out bench/fault-va/out/prereq-noise144k --cache-dir "$OUT")
  [ "$WAIVE" -eq 1 ] && args+=(--waive-nonengine)
  $PY bench/ab-v0210/rpcprof/port_ab_prereq0.py "${args[@]}" > "$log" 2>&1
  rc=$?
  verdict=$(grep -aE '^[[:space:]]*VERDICT:[[:space:]]*' "$log" | tail -1 | sed 's/^[[:space:]]*//')
  case "$verdict|$rc" in
    "VERDICT: OPEN"*"|0")
      say "  gate $verdict"
      return 0 ;;
  esac
  if [ -n "$verdict" ]; then say "  gate $verdict (exit $rc)"; else say "  gate: NO VERDICT LINE (exit $rc) - the precheck did not finish"; fi
  say "  REFUSING to boot any cell - the gate's FAIL/WAIVED lines:"
  grep -aE 'FAIL:|WAIVED' "$log" | sed 's/^ */    /' || say "    (none printed; read $log)"
  say "  full snapshot and output: $log"
  [ -n "$verdict" ] || { say "  an absent verdict is a broken precheck, not a refusal"; return 4; }
  if [ "$WAIVE" -eq 0 ]; then
    say "  (this gate ran without --waive-nonengine while the boots would pass it; re-run with"
    say "   --waive-nonengine if the operator's desktop RSS sum is the waived baseline)"
  fi
  return 3
}

wait_vram() {
  local i v
  for i in $(seq 1 40); do
    v=$(rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, '/^card[0-9]+/{s+=$3} END{print s+0}')
    [ "${v:-0}" -lt 2000000000 ] && { say "  VRAM clear (${i}0s)"; return 0; }
    sleep 10
  done
  say '  WARNING: VRAM still held after 400s'; return 1
}

# --- the per-leg judge ---------------------------------------------------------------------
# One shape's own record, judged on its own evidence. Prints one JSON line and always exits 0,
# so the caller reads the verdict instead of a shell code.
#   args: RECORD ARM WINDOW SHAPE SINCE_EPOCH ROOT ALLOW_OLD(0|1) OUT
leg_judge() {
  $PY - "$@" <<'PY'
import hashlib, json, os, sys

rec_path, arm, win, shape, since, root, allow_old, out = sys.argv[1:9]
sys.path.insert(0, os.path.join(root, "bench/ab-v0210/rpcprof"))
import port_ab_configs as pc
import port_ab_contract as C
import records as ledger
key = os.path.basename(os.path.dirname(rec_path))


def verdict(status, reason="", **extra):
    row = {"status": status, "reason": reason, "shape": shape, "arm": arm, "key": key,
           "window": win, "record": rec_path}
    row.update(extra)
    print(json.dumps(row))
    raise SystemExit(0)


try:
    with open(rec_path) as f:
        rec = json.load(f)
except (OSError, ValueError) as error:
    verdict("INVALID", "no readable leg record at %s: %s" % (rec_path, error))

pin = pc.ARMS[arm]
if rec.get("arm") != arm:
    verdict("INVALID", "record arm %r is not %r" % (rec.get("arm"), arm))
got_sha = rec.get("engine_sha256")
if got_sha != pin["engine_sha256"]:
    verdict("INVALID", "record engine sha %s is not arm %s's pinned %s"
            % (str(got_sha)[:12] or "none", arm, pin["engine_sha256"][:12]))
try:
    ts = float(rec.get("ts") or 0)
except (TypeError, ValueError):
    verdict("INVALID", "record ts is not a number")
if allow_old != "1" and ts < float(since) - 1:
    verdict("INVALID", "record ts %.0f predates this leg (%.0f): a previous run's file"
            % (ts, float(since)))

mem = rec.get("mem") or {}
swap, avail = mem.get("max_swap_used_mib"), mem.get("min_avail_mib")
if swap is None or avail is None:
    verdict("INVALID", "record carries no memory reading (max_swap_used_mib / min_avail_mib)")

expected_bytes = C.SHAPES[C.corpus_shape(shape)]["bytes"]
if rec.get("prompt_bytes") not in (None, expected_bytes):
    verdict("INVALID", "record prompt_bytes %s is not shape %s's %d"
            % (rec.get("prompt_bytes"), shape, expected_bytes))
corpus = os.path.join(out, "corpus", "%s.ctx%d.bin" % (C.corpus_shape(shape), expected_bytes))
if os.path.isfile(corpus) and rec.get("prompt_sha256"):
    with open(corpus, "rb") as f:
        want = hashlib.sha256(f.read()).hexdigest()
    if rec["prompt_sha256"] != want:
        verdict("INVALID", "record prompt_sha256 %s is not the frozen corpus %s"
                % (rec["prompt_sha256"][:12], want[:12]))

kind = C.kind_for(shape, win) if shape in C.LEGS else None
if rec.get("kind") == "ttft" or kind == "ttft":
    verdict("INVALID", "a ttft leg is not a prefill rate; judge it with w_short_b.sh")

requests = rec.get("requests") or []
if not requests:
    verdict("INVALID", "record has no requests")


def window_text(index):
    if index >= len(requests):
        return None, "the record has %d request(s)" % len(requests)
    start, end = requests[index].get("elog_start"), requests[index].get("elog_end")
    if not (isinstance(start, int) and isinstance(end, int) and end > start):
        return None, ("request %d has no engine-log window; refusing to judge it on the whole "
                      "file" % index)
    try:
        with open(rec["elog"], "rb") as f:
            f.seek(start)
            blob = f.read(end - start)
    except (OSError, KeyError, TypeError) as error:
        return None, "cannot read request %d's engine-log window: %s" % (index, error)
    return blob.replace(b"\0", b"").decode("utf-8", "replace"), ""


text, why = window_text(0)
if text is None:
    verdict("INVALID", why)
hits = ledger.JUDGE.findall(text)
if not hits:
    verdict("INVALID", "no judge line in request 0's window")
tok, reused = int(hits[0][0]), int(hits[0][1])
read_tps, gen_tok, gen_tps = float(hits[0][5]), int(hits[0][6]), float(hits[0][8])
nominal = C.SHAPES[C.corpus_shape(shape)].get("tokens_expected") or 0
if nominal and abs(tok - nominal) > 0.10 * nominal:
    verdict("INVALID", "judge line serves %d tokens, which is not shape %s (~%d)"
            % (tok, shape, nominal))
if reused != 0:
    verdict("INVALID", "reused %d on the first request != 0 (warm; a resumed checkpoint)" % reused)

if kind == "tg":
    # A tg leg is defined by its SECOND request: the same prompt again, cached, then generation.
    # Request 0 alone proves only that a cold prefill happened, so a record whose decode request
    # never ran would pass as measured and could then supply a rate.
    if len(requests) < 2:
        verdict("INVALID", "a tg leg needs 2 requests; this record has %d, so its decode request "
                "is missing" % len(requests))
    text2, why2 = window_text(1)
    if text2 is None:
        verdict("INVALID", why2)
    hits2 = ledger.JUDGE.findall(text2)
    if not hits2:
        verdict("INVALID", "no judge line with a generation count in request 1's window")
    tok2, gen2 = int(hits2[0][0]), int(hits2[0][6])
    if gen2 <= 0:
        verdict("INVALID", "request 1 generated %d tokens; a decode request that produced "
                "nothing is not a leg" % gen2)
    if nominal and abs(tok2 - nominal) > 0.10 * nominal:
        verdict("INVALID", "request 1 serves %d tokens, not the same prompt as request 0 (~%d)"
                % (tok2, nominal))
    cap = C.gen_tokens(shape, win) if (shape in C.LEGS and win in C.WINDOWS) else None
    if isinstance(cap, int) and gen2 > cap:
        verdict("INVALID", "request 1 generated %d tokens, above the shape's cap of %d"
                % (gen2, cap))
else:
    rest = [int(row[1]) for row in hits[1:]]
    if any(rest):
        verdict("INVALID", "reused %s after a cold first request on a %s leg (every request "
                "must be cold)" % (rest, kind))

verdict("VALID", "", read_tps=read_tps, gen_tps=gen_tps, prompt_tok=tok, reused=reused,
        gen_tok=gen_tok, kind=kind, ts=ts, swap=int(swap), avail=int(avail),
        rss=mem.get("max_rss_mib"), vram=mem.get("max_vram_mib"))
PY
}

# --- per-boot identity ---------------------------------------------------------------------
# The expected tuple, proven from five places: the boot wrapper's identity line (the plan it
# sourced after prerequisite 0 passed), the engine log's "engine started:" path, the boot record
# (engine sha, path, SERVER arm, server tree, helper sha, port, start time), the record's own
# mtime, and the live processes' /proc/<pid>/exe and cmdline. A record alone proves a plan ran;
# only the live process proves what is answering the port.
identity_check() {   # KEY ARM BOOT_EPOCH SERVER_ARM -> 0 when the boot is the expected tuple
  local key=$1 arm=$2 since=$3 srv_arm=$4
  local want_sha="" want_exe="" want_helper="" want_srv="" want_port=""
  local blew_sha="" blew_helper="" elog_exe="" rec_line="" bad=0 pid="" live_exe=""
  local blo="$LOGD/$key-boot.log" elog="$OUT/logs/$key.engine.log" rec="$OUT/boots/$key.json"
  local rec_sha rec_exe rec_port rec_srv_arm rec_srv_tree rec_helper rec_started
  read -r want_sha want_exe want_helper want_srv want_port < <(arm_identity "$arm")
  # BOTH paths must be absolute: the boot record stores an absolute server_tree, and comparing
  # it to the configs' relative "run/port0218-server" would fail every legitimate boot.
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
  IFS='|' read -r rec_sha rec_exe rec_port rec_srv_arm rec_srv_tree rec_helper rec_started <<< "${rec_line:------}"
  [ "$rec_sha" = "$want_sha" ] || { say "    boot record engine_sha256 '${rec_sha:-missing}' != expected '$want_sha'"; bad=$((bad + 1)); }
  [ "$rec_exe" = "$want_exe" ] || { say "    boot record engine '${rec_exe:-missing}' != expected '$want_exe'"; bad=$((bad + 1)); }
  [ "$rec_port" = "$want_port" ] || { say "    boot record port '${rec_port:-missing}' != expected '$want_port'"; bad=$((bad + 1)); }
  # The server half: the same engine behind the other arm's server tree would pass every engine
  # check and still measure a native control - the 2026-11-25 defect.
  [ "$rec_srv_arm" = "$srv_arm" ] || { say "    boot record server_arm '${rec_srv_arm:-missing}' != expected '$srv_arm'"; bad=$((bad + 1)); }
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

  # What is actually answering the port, independent of any record. The exact exe path is the
  # search key: a helper-matched basename would fail closed on a legitimate boot.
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

  # The server half, live: the tree's own path in a live argv is the evidence, not the record.
  local srv_pid=""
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

# --- no key is re-used silently ------------------------------------------------------------
# A boot key owns one boot's logs, cache, boot record and evidence. Booting a key that already has
# a boot record appends to its logs, and the harness KEEPS an existing evidence file as recorded,
# so a re-run neither rehabilitates a discarded boot nor preserves a good one's evidence. This
# refuses such a cell; --allow-rerun is the deliberate override.
preflight_cell() {   # KEY -> 0 fresh, 1 refuse
  local key=$1 answer started evid why
  [ "$ALLOW_RERUN" -eq 1 ] && return 0
  answer=$($PY - "$OUT" "$key" <<'PY'
import json, os, sys
out, key = sys.argv[1], sys.argv[2]
rec = os.path.join(out, "boots", key + ".json")
ev = os.path.join(out, "boots", key + ".evidence.json")
if not os.path.exists(rec) and not os.path.exists(ev):
    print("FRESH")
    raise SystemExit(0)
started = "-"
if os.path.exists(rec):
    try:
        started = json.load(open(rec)).get("started_at") or "-"
    except Exception:                                         # noqa: BLE001
        started = "-"
why = ""
if os.path.exists(ev):
    try:
        problems = (json.load(open(ev)) or {}).get("problems") or []
    except Exception:                                         # noqa: BLE001
        problems = []
    marked = [p for p in problems if "restart" in p or "fault" in p or "fingerprint" in p]
    if marked:
        why = "its recorded evidence already discards it: " + marked[0]
print("HISTORY|%s|%s|%s" % (started, "evidence" if os.path.exists(ev) else "no-evidence",
                            why))
PY
)
  case "$answer" in
    FRESH) return 0 ;;
  esac
  IFS='|' read -r _ started evid why <<< "$answer"
  say "  REFUSING cell $key: a boot record already exists (started $started, $evid)."
  [ -n "$why" ] && say "    $why"
  say "    A re-run under the same key cannot be counted (evidence is kept as recorded) and would"
  say "    overwrite what is there. Use a fresh window id, another slot, or --allow-rerun."
  return 1
}

# --- fire the leg --------------------------------------------------------------------------
# Every shape of this boot in ONE foreground call (port_ab_legs --run is a sequential subprocess
# per shape and returns a real exit code, so no process-name polling is needed - polling is how
# an earlier runner stopped its own pair mid-prefill). Then each shape's own record is judged.
fire_leg() {   # KEY WIN ARM BOOT REP SINCE ROLE SHAPE [SHAPE ...] -> 0 all judged as role needs
  local key=$1 win=$2 arm=$3 group=$4 rep=$5 since=$6 role=$7; shift 7
  local shapes=("$@") shape announce=() verdict rc bad=0
  for shape in "${shapes[@]}"; do announce+=(--shape "$shape"); done
  say "  firing ${shapes[*]}"
  timeout 3600 $PY "$LEGS" --window "$win" --arm "$arm" --boot "$group" --rep "$rep" \
    "${announce[@]}" --run > "$LOGD/$key-leg.log" 2>&1
  rc=$?
  # A non-zero exit means AT LEAST ONE shape's subprocess failed, not that all did: the records
  # are still judged below, so a shape that ran to completion is not thrown away with it.
  if [ "$rc" -eq 124 ]; then
    say "  LEG-TIMEOUT $key after 3600s - records are still judged below, but the run is truncated"
    CELLS_FAILED=$((CELLS_FAILED + 1))
  elif [ "$rc" -ne 0 ]; then
    say "  leg command reported failure for $key (exit $rc) - judging per-shape records anyway"
    say "    see $LOGD/$key-leg.log"
    CELLS_FAILED=$((CELLS_FAILED + 1))
  fi
  say '  leg finished; judge lines from this boot:'
  tr -d '\000' < "$OUT/logs/$key.engine.log" 2>/dev/null \
    | grep -aE 'prompt [0-9]+ tokens = ' | tail -2 | sed 's/^/    /' | cut -c1-150
  for shape in "${shapes[@]}"; do
    verdict=$(leg_judge "$OUT/records/$key/$arm-$shape.json" "$arm" "$win" "$shape" \
                         "$since" "$ROOT" 0 "$OUT")
    if [ "$role" = warmup ]; then
      # A warmup is judged ONLY to prove the boot was healthy: its record must exist, belong to
      # this leg, name this arm's engine and carry a cold request. It is never appended to the
      # legs file, so it cannot reach any rate, count or delta.
      case "$verdict" in
        *'"status": "VALID"'*)
          say "  WARMUP OK $key/$shape: the leg ran cold ($(printf '%s' "$verdict" | sed 's/.*"read_tps": \([0-9.]*\).*/read_tps \1/')) - DISCARDED, in no rate, count or delta"
          WARMUPS_OK=$((WARMUPS_OK + 1)) ;;
        *)
          say "  WARMUP NOT HEALTHY $key/$shape: $(printf '%s' "$verdict" | sed 's/.*"reason": "\([^"]*\)".*/\1/')"
          WARMUPS_BAD=$((WARMUPS_BAD + 1)); bad=1 ;;
      esac
      continue
    fi
    printf '%s\n' "$verdict" >> "$RUN_LEGS"
    case "$verdict" in
      *'"status": "VALID"'*)
        say "  LEG VALID $key/$shape: $(printf '%s' "$verdict" | sed 's/.*"read_tps": \([0-9.]*\).*/read_tps \1/')"
        LEGS_MEASURED=$((LEGS_MEASURED + 1)) ;;
      *)
        say "  LEG INVALID $key/$shape: $(printf '%s' "$verdict" | sed 's/.*"reason": "\([^"]*\)".*/\1/') - not counted"
        LEGS_INVALID=$((LEGS_INVALID + 1)); bad=1 ;;
    esac
  done
  return "$bad"
}

one_boot() {   # ROLE ARM BOOT REP SHAPE [SHAPE2 ...] - server arm from the window's schedule
  local role=$1 arm=$2 group=$3 rep=$4; shift 4
  local shapes=("$@")
  local key="$WIN-$arm-$group-r$rep"
  local srv_arm i h since shape warm=0
  [ "$role" = warmup ] && warm=1
  if ! srv_arm=$(cell_spec "$arm" "$group" "$rep"); then
    say "REFUSING cell $key: the window's schedule has no such boot (arm $arm, boot $group, rep $rep)"
    CELLS_FAILED=$((CELLS_FAILED + 1)); [ "$warm" -eq 1 ] && STOP_CLAIMS=1; return 1
  fi
  if [ "$DRY" = 1 ]; then
    local d_sha d_exe d_helper d_tree d_port s_bytes s_tok s_cap s_kind
    read -r d_sha d_exe d_helper d_tree d_port < <(arm_identity "$arm")
    : "$d_tree"   # field order is arm_identity's; the server tree printed below is the one used
    say "  DRY $key ($role): engine $arm ${d_sha:0:12} $d_exe + helper ${d_helper:0:8}"
    say "      server $srv_arm $(server_tree_of "$srv_arm") (passes --server-arm $srv_arm), port $d_port"
    for shape in "${shapes[@]}"; do
      read -r s_bytes s_tok s_cap s_kind < <(shape_info "$shape")
      say "      shape $shape ($s_kind: $s_bytes B corpus ~$s_tok tokens, max_tokens $s_cap)"
    done
    if [ "$warm" -eq 1 ]; then
      say "      DISCARDED WARMUP: booted and fired before the claims, judged only to confirm the boot was healthy; in no rate, count or delta"
    fi
    if ! preflight_cell "$key" > /dev/null 2>&1; then
      say "      NOTE: $key already holds a boot record; a real run would REFUSE this cell"
    fi
    return 0
  fi
  preflight_cell "$key" || { CELLS_FAILED=$((CELLS_FAILED + 1)); [ "$warm" -eq 1 ] && STOP_CLAIMS=1; return 1; }
  say "boot $key ($role, engine $arm, server $srv_arm)"
  wait_vram || { say "  VRAM held; not booting $key"; CELLS_FAILED=$((CELLS_FAILED + 1)); [ "$warm" -eq 1 ] && STOP_CLAIMS=1; return 1; }
  since=$(date +%s)
  local boot_args=("$WIN" "$arm" "$group" "$rep" --server-arm "$srv_arm")
  [ "$WAIVE" -eq 1 ] && boot_args+=(--waive-nonengine)
  setsid nohup bash "$BOOT" "${boot_args[@]}" > "$LOGD/$key-boot.log" 2>&1 < /dev/null &
  h=""
  for i in $(seq 1 45); do
    h=$(curl -fsS -m 2 http://127.0.0.1:8009/health 2>/dev/null | head -c 12 || true)
    [ -n "$h" ] && { say "  healthy after ~$((i*10))s"; break; }
    sleep 10
  done
  if [ -z "${h:-}" ]; then
    say "  NOT HEALTHY - skipping"; tail -3 "$LOGD/$key-boot.log"
    CELLS_FAILED=$((CELLS_FAILED + 1)); [ "$warm" -eq 1 ] && STOP_CLAIMS=1; return 1
  fi
  if ! identity_check "$key" "$arm" "$since" "$srv_arm"; then
    say "BOOT-IDENTITY-MISMATCH $key expected=[$IDENTITY_EXPECTED] found=[$IDENTITY_FOUND]"
    bash "$STOP" "$WIN" "$arm" "$group" "$rep" 2>&1 | tail -2 | sed 's/^/    /'
    CELLS_FAILED=$((CELLS_FAILED + 1)); [ "$warm" -eq 1 ] && STOP_CLAIMS=1; return 1
  fi
  say "  identity ok: $IDENTITY_FOUND"
  fire_leg "$key" "$WIN" "$arm" "$group" "$rep" "$since" "$role" "${shapes[@]}"
  local leg_rc=$?
  bash "$STOP" "$WIN" "$arm" "$group" "$rep" 2>&1 | tail -2 | sed 's/^/    /'
  if [ "$warm" -eq 1 ] && [ "$leg_rc" -ne 0 ]; then
    say "WARMUP FAILED $key: it cannot be shown to have left the caches in the state the first"
    say "  claim boot must see. STOPPING before any claim boot - a claim measured now would be"
    say "  measured on an unwarmed box, which is the confound these warmups exist to remove."
    STOP_CLAIMS=1
  fi
}

# --- the tables ----------------------------------------------------------------------------
# Per-leg rate WITH its memory reading, the swap band, the per-arm medians and spreads, the
# between-arm delta, and whether each arm's spread exceeds that delta. OUT-OF-BAND legs are
# printed for audit and excluded from every pooled number.
summarize() {   # LEGS_JSONL -> 0 reported a pool, 3 nothing poolable
  $PY - "$1" "$SWAP_BAND_MIB" "$WIN" "$SHAPE" <<'PY'
import json, statistics, sys

path, band, win, shape = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
try:
    lines = [json.loads(line) for line in open(path) if line.strip()]
except OSError as error:
    print("SUMMARY: cannot read %s: %s" % (path, error))
    raise SystemExit(3)
valid = [r for r in lines if r.get("status") == "VALID"]
invalid = [r for r in lines if r.get("status") != "VALID"]
if not valid:
    print("SUMMARY: no VALID leg in %s - nothing to compare" % path)
    raise SystemExit(3)
ref = valid[0]["swap"]

wins = sorted({r.get("window") for r in valid if r.get("window")})
print()
print("144k PREFILL (%s, window %s) - every CLAIM leg's rate beside its memory reading"
      % (shape, ",".join(wins) or win))
print("claim boots only: the window's warmup boots are discarded and are in no rate, count or "
      "delta, so none of them appears here")
print("reference swap = the run's first VALID leg: %d MiB; band = +/-%d MiB" % (ref, band))
print("%-26s %-4s %9s %9s %12s %10s  %s"
      % ("leg", "arm", "read_tps", "swap_MiB", "minAvail_MiB", "maxRSS_MiB", "swap band"))
for r in valid:
    in_band = abs(r["swap"] - ref) <= band
    print("%-26s %-4s %9.1f %9d %12d %10s  %s"
          % ("%s/%s" % (r.get("key") or "-", r.get("shape") or shape), r["arm"],
             r["read_tps"], r["swap"], r["avail"],
             r.get("rss") if r.get("rss") is not None else "-",
             "in-band" if in_band else "OUT-OF-BAND"))

stats = {}
for arm in ("A", "B"):
    arm_rows = [r for r in valid if r["arm"] == arm]
    pool = [r for r in arm_rows if abs(r["swap"] - ref) <= band]
    out_of_band = len(arm_rows) - len(pool)
    if len(pool) >= 2:
        rates = [r["read_tps"] for r in pool]
        median = statistics.median(rates)
        spread = max(rates) - min(rates)
        spread_pct = spread / median * 100.0
    else:
        rates, median, spread, spread_pct = [], None, None, None
    stats[arm] = {"n": len(arm_rows), "pooled": len(pool), "oob": out_of_band,
                  "median": median, "spread": spread, "spread_pct": spread_pct, "rates": rates}

print()
for arm in ("A", "B"):
    s = stats[arm]
    if s["median"] is None:
        print("ARM %s: %d leg(s), %d out-of-band - fewer than 2 poolable legs, so no spread and "
              "no rate" % (arm, s["n"], s["oob"]))
        continue
    print("ARM %s: %d leg(s), %d pooled, %d out-of-band | rates %s | median %.2f tok/s | "
          "spread %.2f tok/s (%.2f %%)"
          % (arm, s["n"], s["pooled"], s["oob"],
             ", ".join("%.1f" % x for x in s["rates"]), s["median"], s["spread"],
             s["spread_pct"]))
if invalid:
    print("excluded: %d INVALID leg(s) (see the run log; they are in no arm's n)" % len(invalid))

a, b = stats["A"]["median"], stats["B"]["median"]
if a is None or b is None:
    print()
    print("VERDICT: no delta can be printed - an arm has fewer than 2 in-band legs. The swap band "
          "dropped more of the run than the run can carry.")
    raise SystemExit(3)
delta = (b - a) / a * 100.0
print()
print("DELTA (B vs A, in-band medians): %+.2f %%  (A %.2f -> B %.2f tok/s)" % (delta, a, b))
exceeds = []
for arm in ("A", "B"):
    s = stats[arm]
    if abs(delta) >= s["spread_pct"]:
        print("  %s spread %.2f %% < |delta| %.2f %%: the delta is larger than %s's own spread"
              % (arm, s["spread_pct"], abs(delta), arm))
    else:
        print("  %s spread %.2f %% >= |delta| %.2f %%: the delta is INSIDE %s's own noise"
              % (arm, s["spread_pct"], abs(delta), arm))
        exceeds.append(arm)
print()
if exceeds:
    print("VERDICT: NO arm effect is resolvable at 144k in this window. The between-arm delta is "
          "not larger than the within-arm spread of arm(s) %s, so it cannot be read as an engine "
          "difference." % ", ".join(exceeds))
else:
    print("VERDICT: the between-arm delta exceeds both arms' within-arm spreads. That is a "
          "descriptive separation between two builds on one box, NOT a significance test: no test "
          "was pre-registered for this window and the boots are not independent draws. It says "
          "only that this window can see a difference at 144k; it does not size it.")
if stats["A"]["oob"] or stats["B"]["oob"]:
    print("CAVEAT: %d leg(s) ran in a different swap regime and were dropped, not adjusted; the "
          "pooled medians describe the in-band regime only."
          % (stats["A"]["oob"] + stats["B"]["oob"]))
PY
}

# --summarize: re-print the tables from a finished run. No GPU, no boot, no process.
if [ -n "$SUMMARY_ONLY" ]; then
  [ -r "$SUMMARY_ONLY" ] || { echo "cannot read $SUMMARY_ONLY" >&2; exit 2; }
  summarize "$SUMMARY_ONLY"
  exit $?
fi

# --judge-leg: judge ONE existing record with the same guard the runner uses, so the guard can be
# audited against known-cold and known-warm records without a GPU.
if [ -n "$CHECK_LEG" ]; then
  [ "${#CHECK_ARGS[@]}" -eq 4 ] || { echo "--judge-leg needs RECORD ARM WINDOW SHAPE SINCE" >&2; exit 2; }
  [ -r "$CHECK_LEG" ] || { echo "cannot read $CHECK_LEG" >&2; exit 2; }
  verdict=$(leg_judge "$CHECK_LEG" "${CHECK_ARGS[0]}" "${CHECK_ARGS[1]}" "${CHECK_ARGS[2]}" \
                      "${CHECK_ARGS[3]}" "$ROOT" 1 "$OUT")
  printf '%s\n' "$verdict"
  case "$verdict" in *'"status": "VALID"'*) exit 0 ;; *) exit 1 ;; esac
fi

if [ "$DRY" != 1 ]; then take_lock; fi
prereq_gate
gate=$?

# The plan is built either way, so a dry run shows exactly what a real run would boot - and
# refuses, with exit 3, when the window cannot supply 4-5 claims per arm, interleaved.
PLAN_OUT=$(plan_cells)
plan_rc=$?
if [ "$plan_rc" -ne 0 ]; then
  say "PLAN REFUSED (exit $plan_rc): nothing would be booted."
  [ "$DRY" = 1 ] && say "DRY RUN: no boot, no leg, no process started."
  [ "$gate" -eq 0 ] || exit "$gate"
  exit "$plan_rc"
fi

if [ "$DRY" = 1 ]; then
  say "DRY RUN: window $WIN, shape $SHAPE, the window's own boot order (warmups first):"
  say "DRY RUN: $(printf '%s\n' "$PLAN_OUT" | grep -c '^warmup ') warmup boot(s) DISCARDED + $(printf '%s\n' "$PLAN_OUT" | grep -c '^claim ') claim boot(s) = $(printf '%s\n' "$PLAN_OUT" | wc -l) planned"
  while read -r d_role d_arm d_boot d_rep d_srv; do
    [ -n "${d_role:-}" ] || continue
    [ -n "${d_srv:-}" ] || say "  (the schedule returned no server arm for $d_arm/$d_boot/r$d_rep)"
    one_boot "$d_role" "$d_arm" "$d_boot" "$d_rep" "$SHAPE"
  done <<< "$PLAN_OUT"
  say "DRY RUN: prerequisite check and plan only; no boot, no leg, no process started."
  if [ "$gate" -eq 0 ]; then say "DRY RUN: the gate would open this window"; exit 0; fi
  say "DRY RUN: the gate does not open this window - a real run would boot nothing and exit with that code"
  exit "$gate"
fi
[ "$gate" -eq 0 ] || exit "$gate"

say "144k noise floor: window $WIN, interleaved A/B, plan follows"
say "warmup boots run first and are DISCARDED (first-touch: they leave the page and expert"
say "caches as the first claim boot will see them); the claim boots are the sample"
printf '%s\n' "$PLAN_OUT" | sed 's/^/  cell role|arm|boot|rep|server: /'
while read -r role arm boot rep srv; do
  [ -n "${role:-}" ] || continue
  if [ "$STOP_CLAIMS" -eq 1 ]; then
    say "NOT BOOTED $WIN-$arm-$boot-r$rep ($role): the run stopped after a warmup that could not"
    say "  be shown healthy, so no claim boot was measured on an unwarmed box"
    continue
  fi
  [ -n "$srv" ] || say "  (the schedule returned no server arm for $arm/$boot/r$rep)"
  one_boot "$role" "$arm" "$boot" "$rep" "$SHAPE"
done <<< "$PLAN_OUT"

say "warmup boots (DISCARDED - in no rate, count or delta): $WARMUPS_OK healthy, $WARMUPS_BAD not healthy"
if [ ! -s "$RUN_LEGS" ]; then
  say "no CLAIM leg was written at all; nothing to summarise"
  say "exiting non-zero: $CELLS_FAILED cell failure(s), $WARMUPS_BAD unhealthy warmup(s)"
  exit 1
fi
summarize "$RUN_LEGS"
summary_rc=$?
say "done: $LEGS_MEASURED claim leg(s) measured cold, $LEGS_INVALID claim leg(s) INVALID, $CELLS_FAILED cell failure(s)"
say "      $WARMUPS_OK warmup boot(s) discarded, $WARMUPS_BAD warmup boot(s) not healthy"
say "legs file (claim legs only; feed it to --summarize to re-print the tables): $RUN_LEGS"
$PY "$LEGS" --check "$WIN" 2>&1 | tail -12
if [ "$STOP_CLAIMS" -eq 1 ]; then
  say "exiting non-zero: the run stopped after an unhealthy warmup, so the claim sample is"
  say "  incomplete by design. Clear the warmup's cause and re-run into a fresh window id."
  exit 1
fi
if [ "$CELLS_FAILED" -ne 0 ] || [ "$LEGS_INVALID" -ne 0 ] || [ "$WARMUPS_BAD" -ne 0 ] || [ "$summary_rc" -ne 0 ]; then
  say "exiting non-zero: $CELLS_FAILED cell failure(s), $LEGS_INVALID invalid claim leg(s), $WARMUPS_BAD unhealthy warmup(s), summary exit $summary_rc"
  exit 1
fi
exit 0
