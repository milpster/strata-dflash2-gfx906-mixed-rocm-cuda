#!/usr/bin/env bash
# w_short_b.sh - finish the SHORT-shape sample: arm B to 3+ claim boots on pp2k, pp8k and ttft3.
#
# THE PROBLEM: the +13.6 ... 15.7 % short-shape lead A-over-B rests on a single B boot. B lost
# its second short boot to a GPU reset, so pp2k, pp8k and ttft3 are A=2 / B=1, and every short
# shape's "lead" is one boot long. A one-boot sample has no error bar at all: the lead could be
# the box, the hour, or that boot's swap level.
#
# THE PLAN, and why this order: the window's frozen claim block is the ABBA-continued one
# (port_ab_contract._abba_pairs at n=4):  A1 B1 B2 A2 | A3 B3 B4 A4.  Five slots of it are
# unfilled - B1 (the boot the GPU reset killed: recorded evidence shows "engine exited" at
# 19:33:48, and its pp8k and ttft3 records were never written), A3, B3, B4 and A4 - which is
# exactly the "2 A boots and 3 B boots" this runner exists for. So the cells are the block's own
# unfilled slots, in the block's own order:
#     B1  A3  B3  B4  A4
# Nothing is re-invented here: the order is the pre-registered block's, not a judgement call.
# What the order buys: each arm's boots stay as far apart as the block allows, the replacement of
# the dead B slot sits exactly where that slot sat (immediately after A2, so the arm alternation
# the earlier boots established is preserved), the only same-arm adjacency among VALID legs is
# B3,B4 - the block's prescribed BB pair - and the block ends on A, so a linear drift (warm-up,
# swap growth, thermal creep) cannot land entirely inside one arm's half. B ends with 4 claim
# boots (W2's B2 + the three here, >= the 3 asked for) and A with 4, so every shape's counts are
# EQUAL and a delta can be printed at all.
#
# WHY THESE GO IN A CONTINUATION WINDOW (default W2b) AND NOT BACK INTO W2: the harness keeps a
# boot's evidence file as recorded (port_ab_legs.write_boot_evidence: an existing file is left
# alone unless --refresh-evidence), so re-booting the dead W2-B-sht-r1 key cannot rehabilitate
# it - sample_class still reads the old restart and discards it - and booting a VALID key again
# would overwrite that key's evidence and legs. preflight_cell() therefore REFUSES any planned
# key that already has a boot record; a fresh window id gives the same block slots fresh keys.
#
# WHAT IT CANNOT CONCLUDE: 4v4 interleaved is still DESCRIPTIVE. No test was pre-registered for
# this sample, the boots come from one box with one thermal and page-cache history, and the
# first B/A boots were measured in an earlier session than these. The delta this runner prints
# is "the direction survived 4 boots an arm with the arms interleaved", never a p-value, and
# never a size to quote to a user.
#
# GUARDS (the five the hardened runners carry, plus one this sample needs):
#   0. THE PLAN IS THE WINDOW'S. Each cell's boot group and SERVER arm come from
#      port_ab_legs.schedule(); a cell the schedule does not plan is REFUSED, never guessed. The
#      window itself is the contract lane's (default W2b; --window and --baseline-window name
#      them without editing this file).
#   1. prerequisite 0 runs ONCE, before any boot; its exit status and its verdict are both
#      checked (3 refused, 4 unreadable precheck).
#   2. ONE RUN AT A TIME: an flock shared with w_noise144k.sh plus a second flock on
#      w4_finish.sh's own lock, so no two window runners boot into each other.
#   3. PER-BOOT IDENTITY before a leg is fired: engine sha256 and path, SERVER arm and tree,
#      helper sha256, port, a boot record newer than this boot, and the live /proc/<pid>/exe and
#      cmdline.
#   4. PER-SHAPE COLDNESS: pp2k and pp8k from their own request-0 engine-log byte window
#      ("0 reused"); ttft3 has NO byte window in its record (port_ab_ttft.py does not record
#      one), so its turn-1 cold prefill is proven from the bytes appended to THIS boot's engine
#      log after this leg started - at least as many 0-reused ~2k-token judge lines as this boot
#      fired ~2k-token shapes (pp2k and ttft3). That is the strongest statement the record can
#      support, and the table says so in its own column.
#   5. ONE CLAIM RULE FOR EVERY LEG: before the table, every leg - fresh or baseline - goes
#      through port_ab_legs.sample_class on its own boot record, so a boot that restarted or
#      faulted (the W2 GPU reset is exactly one) is DISCARDED with its reason instead of being
#      counted because a record file happens to exist.
#
# --baseline-window WIN names where the already-measured claim legs live (default W2). They are
# judged with the same judge but without the freshness requirement (they are old by definition);
# every one is labelled by its window in the table, so nothing is silently pooled across
# sessions.
# --dry-run prints the cells and runs only the prerequisite gate: no boot, no leg, no process.
# --summarize FILE re-prints the tables from a finished run's legs file (no GPU, no boot).
# --judge-leg RECORD ARM WINDOW SHAPE SINCE audits ONE record with this runner's judge.
#
# Exit codes: 0 every cell measured, every leg cold, every shape's counts equal; 1 a cell failed
#             or a leg was invalid; 2 lock held / usage; 3 the window or the gate refused;
#             4 the precheck was unreadable. An UNEQUAL sample is a NOTE in the table, not an
#             exit code: it is a fact about the window, not a failure of the run.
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
WIN=${PORT_AB_SHORT_WINDOW:-W2b}
BASELINE_WIN=${PORT_AB_SHORT_BASELINE:-W2}
SHAPES="pp2k pp8k ttft3"
# The block's unfilled slots, in the block's order (see the header). ARM:REP, comma separated.
PLAN_CELLS=${PORT_AB_SHORT_CELLS:-B:1,A:3,B:3,B:4,A:4}
DRY=0
WAIVE=0
ALLOW_RERUN=0
SUMMARY_ONLY=""
CHECK_LEG=""
CHECK_ARGS=()
CELLS_FAILED=0
LEGS_MEASURED=0
LEGS_INVALID=0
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
    --baseline-window) BASELINE_WIN=$2; shift 2 ;;
    --summarize) SUMMARY_ONLY=${2:?--summarize needs a legs file}; shift 2 ;;
    --judge-leg)
      CHECK_LEG=${2:?--judge-leg needs a leg record}; shift 2
      [ "$#" -ge 4 ] || { echo "--judge-leg needs RECORD ARM WINDOW SHAPE SINCE_EPOCH" >&2; exit 2; }
      CHECK_ARGS=("$1" "$2" "$3" "$4"); shift 4 ;;
    -h|--help)
      echo "usage: w_short_b.sh [--dry-run] [--waive-nonengine] [--allow-rerun]"
      echo "                    [--window ID] [--baseline-window ID]"
      echo "       w_short_b.sh --summarize LEGS_JSONL"
      echo "       w_short_b.sh --judge-leg RECORD ARM WINDOW SHAPE SINCE_EPOCH"
      exit 0 ;;
    *) echo "w_short_b: unknown argument: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$LOGD"
RUN_LEGS="$LOGD/w-short-b-$STAMP.legs.jsonl"
say() { echo "[$(date +%H:%M:%S)] $*"; }

# --- the window's plan ---------------------------------------------------------------------
# Validates the window and every planned cell against the schedule BEFORE anything boots: the
# window must exist, its short-shape claim rows must carry exactly the three shapes this runner
# judges, and every planned (arm, rep) must be one of its claim cells.
plan_cells() {   # -> "arm boot rep server_arm shapes_csv" per planned cell
  $PY - "$ROOT" "$WIN" "$SHAPES" "$PLAN_CELLS" <<'PY'
import sys

root, win, shapes_arg, plan_arg = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
want_shapes = set(shapes_arg.split())
sys.path.insert(0, root + "/bench/ab-v0210/rpcprof")
try:
    import port_ab_contract as C
    import port_ab_legs as L
except Exception as error:                                    # noqa: BLE001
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
# A rep number is per BOOT GROUP (W2 plans dec r1 alongside sht r1), so a cell is matched by
# (arm, rep, shapes): exactly one claim row may carry this runner's shape set, or the plan is
# ambiguous and is refused rather than guessed.
claim = [row for row in rows if not row.get("pilot") and not row.get("warmup")]
plan = []
for item in plan_arg.split(","):
    item = item.strip()
    if not item:
        continue
    arm, _, rep = item.partition(":")
    if arm not in ("A", "B") or not rep.isdigit():
        print("REFUSING: bad plan cell %r (want ARM:REP, e.g. B:1)" % item, file=sys.stderr)
        raise SystemExit(3)
    hits = [row for row in claim
            if row["arm"] == arm and int(row["rep"]) == int(rep)
            and set(str(s) for s in row.get("shapes") or []) == want_shapes]
    if not hits:
        print("REFUSING: window %r schedules no claim boot for %s r%s carrying %s - the block "
              "this runner fills is not the one the contract carries"
              % (win, arm, rep, sorted(want_shapes)), file=sys.stderr)
        raise SystemExit(3)
    if len(hits) > 1:
        print("REFUSING: %s r%s is ambiguous in window %r (%d claim rows carry %s: boot groups "
              "%s)" % (arm, rep, win, len(hits), sorted(want_shapes),
                       [row["boot"] for row in hits]), file=sys.stderr)
        raise SystemExit(3)
    row = hits[0]
    plan.append("%s %s %s %s %s" % (arm, row["boot"], int(rep), row.get("server_arm") or arm,
                                    ",".join(str(s) for s in row["shapes"])))
print("\n".join(plan))
PY
}

# The window's own name and boot groups, printed so an operator can see WHICH window the plan
# came from - the name alone does not prove it is the intended one.
window_info() {   # WINDOW -> "name | groups | claims per arm"
  $PY - "$ROOT" "$1" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/bench/ab-v0210/rpcprof")
import port_ab_contract as C
import port_ab_legs as L
win = sys.argv[2]
spec = C.WINDOWS[win]
rows = [r for r in L.schedule(win) if not r.get("pilot") and not r.get("warmup")]
per = {}
for row in rows:
    per[row["arm"]] = per.get(row["arm"], 0) + 1
print("%s | groups %s | claim boots per arm %s"
      % (spec.get("name", "?"), list(spec.get("boot_groups") or {}), per or "none"))
PY
}

# boot group / server_arm / shapes of one scheduled cell, from the window's own schedule.
cell_spec() {   # ARM REP SHAPES -> "boot|server_arm|shapes_csv", unambiguous by shape set
  $PY - "$ROOT" "$WIN" "$1" "$2" "$SHAPES" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/bench/ab-v0210/rpcprof")
import port_ab_legs as L
win, arm, rep, want = sys.argv[2], sys.argv[3], int(sys.argv[4]), set(sys.argv[5].split())
hits = []
for row in L.schedule(win):
    if row.get("pilot") or row.get("warmup"):
        continue
    if row["arm"] != arm or int(row["rep"]) != rep:
        continue
    if set(str(s) for s in row.get("shapes") or []) != want:
        continue
    hits.append(row)
if len(hits) != 1:
    raise SystemExit("cell %s r%s is %s in window %s (want exactly one claim row carrying %s)"
                     % (arm, rep, "ambiguous" if hits else "missing", win, sorted(want)))
print("%s|%s|%s" % (hits[0]["boot"], hits[0].get("server_arm") or arm,
                    ",".join(str(s) for s in hits[0]["shapes"])))
PY
}

# Every claim slot of the baseline window that carries one of this runner's shapes. Prints
# "arm boot rep shapes_csv"; the legs are judged below with the same judge, without freshness.
baseline_slots() {   # BASELINE_WIN -> lines
  $PY - "$ROOT" "$1" "$SHAPES" <<'PY'
import sys
root, win, shapes_arg = sys.argv[1], sys.argv[2], sys.argv[3]
want = set(shapes_arg.split())
sys.path.insert(0, root + "/bench/ab-v0210/rpcprof")
import port_ab_contract as C
import port_ab_legs as L
if win not in C.WINDOWS:
    print("NOTE: baseline window %r is not in the contract; no baseline legs are pooled" % win,
          file=sys.stderr)
    raise SystemExit(0)
for row in L.schedule(win):
    if row.get("pilot") or row.get("warmup"):
        continue
    shapes = [str(s) for s in row.get("shapes") or [] if str(s) in want]
    if not shapes:
        continue
    print("%s %s %s %s" % (row["arm"], row["boot"], int(row["rep"]), ",".join(shapes)))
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

shape_info() {     # WINDOW SHAPE -> "corpus_bytes tokens_expected gen_cap kind"
  $PY - "$ROOT" "$1" "$2" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/bench/ab-v0210/rpcprof")
import port_ab_contract as C
win, shape = sys.argv[2], sys.argv[3]
params = C.SHAPES[C.corpus_shape(shape)]
cap = C.gen_tokens(shape, win) if shape in C.LEGS else "-"
print(params["bytes"], params.get("tokens_expected"), cap, C.LEGS.get(shape, {}).get("kind", "-"))
PY
}

# How many ~2k-token cold judge lines this boot must show: one per shape it fires whose corpus is
# ~2k tokens (pp2k and ttft3). Derived from the contract's own texts, never hardcoded.
expect_cold_2k() {   # SHAPES_CSV -> integer
  $PY - "$ROOT" "$WIN" "$1" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/bench/ab-v0210/rpcprof")
import port_ab_contract as C
win, shapes = sys.argv[2], sys.argv[3].split(",")
n = 0
for shape in shapes:
    if shape not in C.LEGS:
        continue
    tok = C.SHAPES[C.corpus_shape(shape)].get("tokens_expected") or 0
    cap = C.gen_tokens(shape, win)
    if tok <= 3000 and cap >= 32:
        n += 1
print(n)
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
  if [ -e "$LOCK_SIBLING" ]; then
    exec 8>>"$LOCK_SIBLING" || { say "cannot open $LOCK_SIBLING"; exit 2; }
    if ! flock -n 8; then
      say "LOCK HELD: $LOCK_SIBLING - w4_finish.sh (or another runner) is live; refusing to collide"
      exit 2
    fi
  fi
  trap 'exec 9>&-; exec 8>&- 2>/dev/null || true' EXIT
}

# prerequisite 0 (read-only: /proc, ps, statvfs; no signals, no GPU). Verdict and exit status are
# both checked; no verdict line at all is a broken precheck (exit 4), not a refusal.
prereq_gate() {
  local log rc verdict
  log="$LOGD/prereq-short-b-$(date +%Y%m%d-%H%M%S).log"
  say "prerequisite 0 (pre-boot gate) -> $log"
  local args=(--out bench/fault-va/out/prereq-short-b --cache-dir "$OUT")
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
# args: RECORD ARM WINDOW SHAPE SINCE_EPOCH ROOT ALLOW_OLD(0|1) OUT REGION_START EXPECT_COLD_2K
# Prints one JSON line and always exits 0, so the caller reads a verdict, not a shell code.
leg_judge() {
  $PY - "$@" <<'PY'
import hashlib, json, os, sys

rec_path, arm, win, shape, since, root, allow_old, out, region_start, expect_cold = sys.argv[1:11]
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
kind = C.kind_for(shape, win) if shape in C.LEGS else None

if kind == "ttft" or rec.get("kind") == "ttft":
    # The ttft driver records no engine-log byte window, so turn 1's coldness is proven from the
    # bytes this boot appended (REGION_START = the log size before the leg was fired; 0 for a
    # baseline leg, whose whole per-boot-key log is its own): enough 0-reused ~2k-token judge
    # lines to account for every ~2k shape the boot fired. A boot that restarted is DISCARDED
    # before it reaches any count, so the whole-file case cannot pick up another boot's lines.
    turns = rec.get("turn_rows") or []
    if int(rec.get("turns") or 0) != 3 or len(turns) != 3:
        verdict("INVALID", "a ttft3 leg needs 3 turns; this record has %s (%d rows)"
                % (rec.get("turns"), len(turns)))
    ttft = [t.get("ttft_client_s") for t in turns]
    if any(x is None or x <= 0 for x in ttft):
        verdict("INVALID", "a turn never produced a first token (ttft %s)" % (ttft,))
    corpus = os.path.join(out, "corpus", "%s.ctx%d.bin"
                          % (C.corpus_shape(shape), expected_bytes))
    if os.path.isfile(corpus) and rec.get("corpus_sha256"):
        with open(corpus, "rb") as f:
            want = hashlib.sha256(f.read()).hexdigest()
        if rec["corpus_sha256"] != want:
            verdict("INVALID", "record corpus_sha256 %s is not the frozen %s corpus %s"
                    % (rec["corpus_sha256"][:12], C.corpus_shape(shape), want[:12]))
    start = int(region_start or 0)
    try:
        with open(rec["elog"], "rb") as f:
            f.seek(start)
            blob = f.read()
    except (OSError, KeyError, TypeError) as error:
        verdict("INVALID", "cannot read this boot's engine log after the leg start: %s" % error)
    text = blob.replace(b"\0", b"").decode("utf-8", "replace")
    cold = sum(1 for hit in ledger.JUDGE.findall(text)
               if int(hit[1]) == 0 and abs(int(hit[0]) - 2000) <= 200)
    need = int(expect_cold or 0)
    if cold < need:
        verdict("INVALID", "only %d cold ~2k judge line(s) after this leg started; this boot "
                "fired %d ~2k shape(s), so turn 1's cold prefill is not shown" % (cold, need))
    verdict("VALID", "", metric=ttft[0], metric_name="ttft_turn1_s", ttft=ttft,
            inter_turn=[t.get("inter_turn_wall_s") for t in turns], cold_lines=cold,
            cold_need=need, cold_source="region" if start else "boot-log",
            kind="ttft", ts=ts, swap=int(swap), avail=int(avail),
            rss=mem.get("max_rss_mib"), vram=mem.get("max_vram_mib"))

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
    if len(requests) < 2:
        verdict("INVALID", "a tg leg needs 2 requests; this record has %d" % len(requests))
    text2, why2 = window_text(1)
    if text2 is None:
        verdict("INVALID", why2)
    hits2 = ledger.JUDGE.findall(text2)
    if not hits2 or int(hits2[0][6]) <= 0:
        verdict("INVALID", "request 1 shows no generation; the decode request did not run")
else:
    rest = [int(row[1]) for row in hits[1:]]
    if any(rest):
        verdict("INVALID", "reused %s after a cold first request on a %s leg" % (rest, kind))

verdict("VALID", "", metric=read_tps, metric_name="read_tps", read_tps=read_tps,
        gen_tps=gen_tps, prompt_tok=tok, reused=reused, gen_tok=gen_tok, kind=kind,
        cold_lines=None, cold_source="request-window", ts=ts, swap=int(swap),
        avail=int(avail), rss=mem.get("max_rss_mib"), vram=mem.get("max_vram_mib"))
PY
}

# --- per-boot identity (the same guard w4_finish.sh carries) --------------------------------
identity_check() {   # KEY ARM BOOT_EPOCH SERVER_ARM -> 0 when the boot is the expected tuple
  local key=$1 arm=$2 since=$3 srv_arm=$4
  local want_sha="" want_exe="" want_helper="" want_srv="" want_port=""
  local blew_sha="" blew_helper="" elog_exe="" rec_line="" bad=0 pid="" live_exe=""
  local blo="$LOGD/$key-boot.log" elog="$OUT/logs/$key.engine.log" rec="$OUT/boots/$key.json"
  local rec_sha rec_exe rec_port rec_srv_arm rec_srv_tree rec_helper rec_started
  read -r want_sha want_exe want_helper want_srv want_port < <(arm_identity "$arm")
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
# A boot key owns one boot's logs, cache, boot record and evidence. Booting a key that already
# has a boot record appends to its logs, and the harness KEEPS an existing evidence file as
# recorded - so a re-run of a discarded key stays discarded, and a re-run of a good key destroys
# its evidence. Both are silent losses, so this refuses the cell instead. --allow-rerun is the
# deliberate override (a cell that was booted but never fired its legs, say).
preflight_cell() {   # KEY -> 0 fresh, 1 refuse
  local key=$1 answer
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
  local started evid why
  IFS='|' read -r _ started evid why <<< "$answer"
  say "  REFUSING cell $key: a boot record already exists (started $started, $evid)."
  [ -n "$why" ] && say "    $why"
  say "    A re-run under the same key cannot be counted (evidence is kept as recorded) and would"
  say "    overwrite what is there. Use a continuation window id, another slot, or --allow-rerun."
  return 1
}

# --- fire the leg --------------------------------------------------------------------------
fire_leg() {   # KEY ARM BOOT REP SINCE REGION_START EXPECT_COLD SHAPES_CSV -> 0 all valid
  local key=$1 arm=$2 group=$3 rep=$4 since=$5 region=$6 expect=$7 shapes_csv=$8
  local shape announce=() verdict rc bad=0
  local shapes=()
  IFS=',' read -r -a shapes <<< "$shapes_csv"
  for shape in "${shapes[@]}"; do announce+=(--shape "$shape"); done
  say "  firing ${shapes[*]}"
  timeout 3600 $PY "$LEGS" --window "$WIN" --arm "$arm" --boot "$group" --rep "$rep" \
    "${announce[@]}" --run > "$LOGD/$key-leg.log" 2>&1
  rc=$?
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
    | grep -aE 'prompt [0-9]+ tokens = ' | tail -3 | sed 's/^/    /' | cut -c1-150
  for shape in "${shapes[@]}"; do
    verdict=$(leg_judge "$OUT/records/$key/$arm-$shape.json" "$arm" "$WIN" "$shape" \
                         "$since" "$ROOT" 0 "$OUT" "$region" "$expect")
    printf '%s\n' "$verdict" >> "$RUN_LEGS"
    case "$verdict" in
      *'"status": "VALID"'*)
        say "  LEG VALID $key/$shape: $(printf '%s' "$verdict" | sed 's/.*"metric_name": "\([^"]*\)".*/\1/') $(printf '%s' "$verdict" | sed 's/.*"metric": \([0-9.]*\).*/\1/')"
        LEGS_MEASURED=$((LEGS_MEASURED + 1)) ;;
      *)
        say "  LEG INVALID $key/$shape: $(printf '%s' "$verdict" | sed 's/.*"reason": "\([^"]*\)".*/\1/') - not counted"
        LEGS_INVALID=$((LEGS_INVALID + 1)); bad=1 ;;
    esac
  done
  return "$bad"
}

one_boot() {   # ARM REP
  local arm=$1 rep=$2
  local spec group srv_arm shapes_csv key i h since shape region expect
  if ! spec=$(cell_spec "$arm" "$rep" "$SHAPES"); then
    say "REFUSING cell $WIN-$arm-r$rep: the window's schedule has no such claim boot"
    CELLS_FAILED=$((CELLS_FAILED + 1)); return 1
  fi
  IFS='|' read -r group srv_arm shapes_csv <<< "$spec"
  key="$WIN-$arm-$group-r$rep"
  expect=$(expect_cold_2k "$shapes_csv")
  if [ "$DRY" = 1 ]; then
    local d_sha d_exe d_helper d_tree d_port s_bytes s_tok s_cap s_kind
    read -r d_sha d_exe d_helper d_tree d_port < <(arm_identity "$arm")
    : "$d_tree"
    say "  DRY $key: engine $arm ${d_sha:0:12} $d_exe + helper ${d_helper:0:8}"
    say "      server $srv_arm $(server_tree_of "$srv_arm") (passes --server-arm $srv_arm), port $d_port"
    say "      shapes $shapes_csv; cold ~2k judge lines required: $expect"
    for shape in $(printf '%s' "$shapes_csv" | tr ',' ' '); do
      read -r s_bytes s_tok s_cap s_kind < <(shape_info "$WIN" "$shape")
      say "      shape $shape ($s_kind: $s_bytes B corpus ~$s_tok tokens, max_tokens $s_cap)"
    done
    if ! preflight_cell "$key" > /dev/null 2>&1; then
      say "      NOTE: $key already holds a boot record; a real run would REFUSE this cell"
    fi
    return 0
  fi
  preflight_cell "$key" || { CELLS_FAILED=$((CELLS_FAILED + 1)); return 1; }
  say "boot $key (engine $arm, server $srv_arm, shapes $shapes_csv)"
  wait_vram || { say "  VRAM held; not booting $key"; CELLS_FAILED=$((CELLS_FAILED + 1)); return 1; }
  since=$(date +%s)
  region=$(stat -c %s "$OUT/logs/$key.engine.log" 2>/dev/null || echo 0)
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
    CELLS_FAILED=$((CELLS_FAILED + 1)); return 1
  fi
  if ! identity_check "$key" "$arm" "$since" "$srv_arm"; then
    say "BOOT-IDENTITY-MISMATCH $key expected=[$IDENTITY_EXPECTED] found=[$IDENTITY_FOUND]"
    bash "$STOP" "$WIN" "$arm" "$group" "$rep" 2>&1 | tail -2 | sed 's/^/    /'
    CELLS_FAILED=$((CELLS_FAILED + 1)); return 1
  fi
  say "  identity ok: $IDENTITY_FOUND"
  fire_leg "$key" "$arm" "$group" "$rep" "$since" "$region" "$expect" "$shapes_csv"
  bash "$STOP" "$WIN" "$arm" "$group" "$rep" 2>&1 | tail -2 | sed 's/^/    /'
}

# --- baseline legs -------------------------------------------------------------------------
# The already-measured claim legs of the baseline window. Judged with the same judge and WITHOUT
# the freshness rule (they are old by definition); every one carries its window in the table, so
# nothing is silently pooled across sessions.
collect_baseline() {   # BASELINE_WIN
  local slots arm group rep shapes_csv key verdict shape expect
  if [ -z "$BASELINE_WIN" ]; then
    say "no baseline window named; the sample is this run's legs only"
    return 0
  fi
  slots=$(baseline_slots "$BASELINE_WIN")
  if [ -z "$slots" ]; then
    say "baseline window $BASELINE_WIN holds no claim slot for these shapes; nothing pooled"
    return 0
  fi
  say "baseline: judging the existing claim legs of window $BASELINE_WIN"
  while read -r arm group rep shapes_csv; do
    [ -n "${arm:-}" ] || continue
    key="$BASELINE_WIN-$arm-$group-r$rep"
    expect=$(expect_cold_2k "$shapes_csv")
    for shape in $(printf '%s' "$shapes_csv" | tr ',' ' '); do
      verdict=$(leg_judge "$OUT/records/$key/$arm-$shape.json" "$arm" "$BASELINE_WIN" "$shape" \
                           0 "$ROOT" 1 "$OUT" 0 "$expect")
      printf '%s\n' "$verdict" >> "$RUN_LEGS"
      case "$verdict" in
        *'"status": "VALID"'*)
          say "  BASELINE VALID $key/$shape ($(printf '%s' "$verdict" | sed 's/.*"metric_name": "\([^"]*\)".*/\1/') $(printf '%s' "$verdict" | sed 's/.*"metric": \([0-9.]*\).*/\1/'))" ;;
        *)
          say "  BASELINE NOT USED $key/$shape: $(printf '%s' "$verdict" | sed 's/.*"reason": "\([^"]*\)".*/\1/')" ;;
      esac
    done
  done <<< "$slots"
  return 0
}

# --- the tables ----------------------------------------------------------------------------
# Every leg goes through the harness's own boot rule (sample_class on its boot record) before it
# can enter a count, so a boot that restarted or faulted is DISCARDED with its reason. Then the
# claim-n table per shape, and a delta ONLY where the two arms' counts are equal.
summarize() {   # LEGS_JSONL ROOT OUT -> 0 printed, 3 nothing poolable
  $PY - "$1" "$2" "$3" "$SHAPES" <<'PY'
import json, pathlib, statistics, sys

path, root, out, shapes_arg = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
order = shapes_arg.split()
sys.path.insert(0, root + "/bench/ab-v0210/rpcprof")
import port_ab_legs as L

try:
    legs = [json.loads(line) for line in open(path) if line.strip()]
except OSError as error:
    print("SUMMARY: cannot read %s: %s" % (path, error))
    raise SystemExit(3)
if not legs:
    print("SUMMARY: no leg was judged at all - nothing to report")
    raise SystemExit(3)

dropped = []
counted = []
for leg in legs:
    if leg.get("status") != "VALID":
        dropped.append((leg, "judge: " + str(leg.get("reason"))))
        continue
    try:
        with open(leg["record"]) as f:
            rec = json.load(f)
        boot = L.boot_checks(pathlib.Path(out), leg["key"], rec)
        klass, why = L.sample_class(leg["window"], leg["key"], boot)
    except Exception as error:                                # noqa: BLE001
        klass, why = "discarded", "boot classification failed: %s" % error
    if klass != "claim":
        dropped.append((leg, "boot %s: %s" % (klass, why or "not a claim boot")))
        continue
    counted.append(leg)

print()
print("SHORT SHAPES - claim-n per shape; every leg cold, every boot claim-grade "
      "(port_ab_legs.sample_class)")
counts = {}
for shape in order:
    counts[shape] = {"A": [l for l in counted if l["shape"] == shape and l["arm"] == "A"],
                     "B": [l for l in counted if l["shape"] == shape and l["arm"] == "B"]}
print("%-7s %3s %3s  %s" % ("shape", "nA", "nB", "legs (boot key, arm)"))
for shape in order:
    a, b = counts[shape]["A"], counts[shape]["B"]
    labels = ["%s(%s)" % (r["key"], r["arm"]) for r in a + b]
    print("%-7s %3d %3d  %s" % (shape, len(a), len(b), " ".join(labels) or "-"))

print()
print("%-7s %-13s %-22s %-22s %s"
      % ("shape", "metric", "A median (n)", "B median (n)", "delta B vs A"))
unbalanced = []
printed = 0
for shape in order:
    a, b = counts[shape]["A"], counts[shape]["B"]
    metric = "ttft_turn1_s" if shape == "ttft3" else "read_tps"
    if not a or not b:
        print("%-7s %-13s %-22s %-22s NOTE: one arm holds no leg - nothing to compare"
              % (shape, metric, "n=%d" % len(a), "n=%d" % len(b)))
        unbalanced.append(shape)
        continue
    if len(a) != len(b):
        print("%-7s %-13s %-22s %-22s NOTE: counts unequal (A=%d, B=%d) - an unequal sample is "
              "not a rate, so no delta is printed"
              % (shape, metric, "n=%d" % len(a), "n=%d" % len(b), len(a), len(b)))
        unbalanced.append(shape)
        continue
    if len(a) < 2:
        print("%-7s %-13s %-22s %-22s NOTE: a single boot per arm - no spread, no delta"
              % (shape, metric, "n=%d" % len(a), "n=%d" % len(b)))
        unbalanced.append(shape)
        continue
    va = [r["metric"] for r in a]
    vb = [r["metric"] for r in b]
    ma, mb = statistics.median(va), statistics.median(vb)
    delta = (mb - ma) / ma * 100.0
    print("%-7s %-13s %-22s %-22s %+.2f %%   (A %.4g, B %.4g; A range %.4g..%.4g, "
          "B range %.4g..%.4g)"
          % (shape, metric, "%.4g (n=%d)" % (ma, len(a)), "%.4g (n=%d)" % (mb, len(b)),
             delta, ma, mb, min(va), max(va), min(vb), max(vb)))
    printed += 1

print()
print("memory beside every counted leg (as the per-leg sampler recorded it):")
for shape in order:
    for r in counts[shape]["A"] + counts[shape]["B"]:
        print("  %-24s %-7s %-13s swap %5d MiB  minAvail %6d MiB  maxRSS %s  cold %s"
              % (r["key"], r["arm"], r["metric_name"], r["swap"], r["avail"],
                 r.get("rss") if r.get("rss") is not None else "-",
                 r.get("cold_source")))
if dropped:
    print()
    print("not counted (%d leg record(s)):" % len(dropped))
    for leg, why in dropped:
        print("  %-24s %-7s %s" % (leg.get("key") or "-", leg.get("arm") or "-", why))
print()
if unbalanced:
    print("NOTE: no delta for %s - the sample there is unequal or too small. An unequal sample is "
          "reported, never turned into a rate: the lead those shapes showed is not replaced by a "
          "number this window cannot support." % ", ".join(unbalanced))
if printed:
    print("THE DELTA ABOVE IS DESCRIPTIVE: %d shape(s) with equal counts, arms interleaved. No "
          "test was pre-registered for this sample, the boots span more than one session, and "
          "4v4 is not a significance test - it says the direction survived an interleaved re-run, "
          "not how large the effect is." % printed)
if not counted:
    raise SystemExit(3)
PY
}

# --summarize: re-print the tables from a finished run. No GPU, no boot, no process.
if [ -n "$SUMMARY_ONLY" ]; then
  [ -r "$SUMMARY_ONLY" ] || { echo "cannot read $SUMMARY_ONLY" >&2; exit 2; }
  summarize "$SUMMARY_ONLY" "$ROOT" "$OUT"
  exit $?
fi

# --judge-leg: judge ONE existing record with this runner's judge (baseline semantics: no
# freshness requirement, and a ttft leg's cold-line check reads its whole per-boot log).
if [ -n "$CHECK_LEG" ]; then
  [ "${#CHECK_ARGS[@]}" -eq 4 ] || { echo "--judge-leg needs RECORD ARM WINDOW SHAPE SINCE" >&2; exit 2; }
  [ -r "$CHECK_LEG" ] || { echo "cannot read $CHECK_LEG" >&2; exit 2; }
  expect=$(expect_cold_2k "$(printf '%s' "$SHAPES" | tr ' ' ',')")
  verdict=$(leg_judge "$CHECK_LEG" "${CHECK_ARGS[0]}" "${CHECK_ARGS[1]}" "${CHECK_ARGS[2]}" \
                      "${CHECK_ARGS[3]}" "$ROOT" 1 "$OUT" 0 "$expect")
  printf '%s\n' "$verdict"
  case "$verdict" in *'"status": "VALID"'*) exit 0 ;; *) exit 1 ;; esac
fi

if [ "$DRY" != 1 ]; then take_lock; fi
prereq_gate
gate=$?

PLAN_OUT=$(plan_cells)
plan_rc=$?
if [ "$plan_rc" -ne 0 ]; then
  say "PLAN REFUSED (exit $plan_rc): nothing would be booted."
  [ "$DRY" = 1 ] && say "DRY RUN: no boot, no leg, no process started."
  [ "$gate" -eq 0 ] || exit "$gate"
  exit "$plan_rc"
fi

if [ "$DRY" = 1 ]; then
  say "DRY RUN: window $WIN - $(window_info "$WIN")"
  say "DRY RUN: baseline window ${BASELINE_WIN:-none} supplies the already-measured claim legs"
  say "DRY RUN: cells in the block's own order (arm boot rep server shapes):"
  printf '%s\n' "$PLAN_OUT" | sed 's/^/  /'
  while read -r d_arm d_boot d_rep d_srv d_shapes; do
    [ -n "${d_arm:-}" ] || continue
    [ -n "${d_shapes:-}" ] || { say "  REFUSING cell $d_arm/$d_boot/r$d_rep: the schedule names no shapes"; CELLS_FAILED=$((CELLS_FAILED + 1)); continue; }
    [ -n "${d_srv:-}" ] || say "  (the schedule returned no server arm for $d_arm/$d_boot/r$d_rep)"
    one_boot "$d_arm" "$d_rep"
  done <<< "$PLAN_OUT"
  say "DRY RUN: prerequisite check and plan only; no boot, no leg, no process started."
  if [ "$gate" -eq 0 ]; then say "DRY RUN: the gate would open this window"; exit 0; fi
  say "DRY RUN: the gate does not open this window - a real run would boot nothing and exit with that code"
  exit "$gate"
fi
[ "$gate" -eq 0 ] || exit "$gate"

say "short-shape completion: window $WIN - $(window_info "$WIN")"
say "cells, in the frozen block's order:"
printf '%s\n' "$PLAN_OUT" | sed 's/^/  /'
while read -r arm boot rep srv shapes_csv; do
  [ -n "${arm:-}" ] || continue
  [ -n "$srv" ] || say "  (the schedule returned no server arm for $arm/$boot/r$rep)"
  one_boot "$arm" "$rep"
done <<< "$PLAN_OUT"

collect_baseline "$BASELINE_WIN"

if [ ! -s "$RUN_LEGS" ]; then
  say "no leg was judged at all; nothing to summarise"
  exit 1
fi
summarize "$RUN_LEGS" "$ROOT" "$OUT"
summary_rc=$?
say "done: $LEGS_MEASURED leg(s) measured cold this run, $LEGS_INVALID leg(s) INVALID, $CELLS_FAILED cell failure(s)"
say "legs file (feed it to --summarize to re-print the tables): $RUN_LEGS"
$PY "$LEGS" --check "$WIN" 2>&1 | tail -14
if [ "$CELLS_FAILED" -ne 0 ] || [ "$LEGS_INVALID" -ne 0 ] || [ "$summary_rc" -ne 0 ]; then
  say "exiting non-zero: $CELLS_FAILED cell failure(s), $LEGS_INVALID invalid leg(s), summary exit $summary_rc"
  exit 1
fi
exit 0
