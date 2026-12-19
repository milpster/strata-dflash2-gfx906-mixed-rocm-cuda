#!/usr/bin/env bash
# fire_boxspeed_costshift_window_20261208.sh - OPERATOR-SIGNED box-state speed-cost
# hunt. This arming step only WRITES + VERIFIES the file; it is committed ARMED and
# UNFIRED. Firing is the fire-runner agent's job (semantics below).
#
# QUESTION: binary 6e2b48f4 produced the ad834eb0 output class at 75.2-76.6 ms/win
# (41.1-41.2 tok/s, 3.10 tok/win) on Dec-5, but the IDENTICAL protocol on the same
# binary tonight (pristine-20261208, local 09:06-09:15) measured 84.18 ms/win
# (36.8 tok/s) - and the sibling arm 76fdc2f4 measured 80.88 ms/win (38.3 tok/s).
# Same acceptance class in all four cells (174 of 212, sha ad834eb0...60db), so the
# ~11% per-window cost is BOX STATE, not engine/config/corpus. Prime suspects named
# by the round-3 audit: page cache (cached_start 16061 vs 18014 MiB) and swap
# (~1.24 GiB Dec-5 vs 2.1 GiB tonight). HYPOTHESIS: a deliberately CLEANER box
# state (stale page cache evicted) recovers the Dec-5 ms/win.
#
# CAPABILITY PROBE (2026-12-08, read-only, before this file was written; the script
# uses ONLY what the probe proved available):
#   sudo -n -l                -> FAILS ("interactive authentication is required");
#                                no passwordless sudo => NO root, NO /proc/sys writes.
#   /proc/sys/vm/drop_caches  -> mode 0200 root-only, NOT writable by uid 1000.
#   /proc/sys/vm/compaction_proactiveness -> 0644 root-owned, NOT writable.
#   /proc/sys/vm/swappiness   -> 1 already (minimal); left untouched, never written.
#   swap                      -> 95 GiB total, ~2.0 GiB in use (swap2+swap4).
#                                NO swapoff, EVER (swap is in use; forbidden).
#   page cache now            -> Cached 10454676 kB (~10.2 GiB), Buffers 223 MiB,
#                                Shmem 276 MiB. /proc/meminfo has NO "MemShared" on
#                                kernel 7.3.8 (Shmem is its successor field); the
#                                record metric cached_start_mib is /proc/meminfo
#                                Cached (ab9_driver.py:157-166). All four are logged.
#   existing harness          -> serve/cache_drop.py already implements unprivileged
#                                posix_fadvise(DONTNEED) over files/dirs; REUSED here.
# CHOSEN CLEANING = sync + posix_fadvise(POSIX_FADV_DONTNEED) over the arm's own
# model files (pack dir + native/dense/ple/dflash ggufs + expert profile) via
# serve/cache_drop.py, after the arm is stopped (pages must be unmapped) and 60 s
# idle. It is the ONLY cleaning lever the probe proved available. ONE-SHOT: no
# sysctl written, no swap touched, swappiness stays 1, nothing persistent.
#
# PHASES:
#   0. stop prod (./stop-prod.sh, SEPARATE invocation) + :8009 free check; abort 2
#      with RESTORED=1 on an occupied port (proven pattern).
#   1. BOOT-A CONTROL leg: boot-state snapshot BEFORE boot (free -h, swap used,
#      Cached/Buffers/Shmem MiB, vmstat si/so settle 30 s), prep+boot champ, ONE
#      pristine first-request pp80k leg (LEG_MODE=first), ad834eb0 class guard,
#      judge lines, stop.
#   2. CLEAN step: the probe-approved one-shot above; settle 60 s; same snapshot.
#      If the state demonstrably did NOT change (<512 MiB freed) print
#      STATE-UNCHANGED-VOID loudly and STILL run leg B for completeness.
#   3. BOOT-B CLEAN leg: identical protocol, identical arm (champ), same corpus sha
#      guard, judge lines, stop.
#   4. EXPLICIT prod restore + health verify BEFORE the analyzer (proven ordering:
#      the analyzer must never delay prod's return), then both legs' ms/win, gen
#      tok/s, acceptance, sha, swap-at-boot and cached-at-boot side by side with
#      deltas vs Dec-5 (75.2-76.6) and vs tonight's control (champ 80.88 /
#      prev 84.18, pristine-20261208), plus the verdict line.
#
# ARM CHOICE: both legs use the SAME arm, "champ" (76fdc2f4, the promoted prod
# engine). The pristine window proved 6e2b48f4 and 76fdc2f4 deliver the
# byte-identical ad834eb0 completion, so the arm is interchangeable for the class;
# "identical arm champ" is the parent's fixed choice. Tonight's same-arm control is
# champ 80.88 ms/win; prev 84.18 is printed as the same-binary-as-Dec-5 reference.
# Dec-5 numbers are restated from the journal entry citing
# ws0-baseline-20261205/logs/pp80k-A-engine.log:441,444 - THAT DIRECTORY IS NO
# LONGER ON DISK (checked 2026-12-08), so Dec-5 is a quoted target, not re-read.
#
# OPERATOR REQUIREMENT - READ BEFORE FIRING: run with the PARENT SESSION SILENT.
# Parent model calls ride :8009 and poison a leg's per-pass read (the 2026-12-08
# contamination lesson). Silence is part of the measurement.
#
# FIRE-RUNNER-AGENT SEMANTICS: the runner agent alone touches prod; no other agent
# boots, stops or probes :8009 during the window. Stop and boot are separate
# invocations; kill logic lives only in on-disk scripts (stop-prod.sh, $W stop);
# NO inline pkill/pgrep anywhere in this file. The runner MUST verify prod healthy
# on :8009 before it reports.
#
# Expected wall: ~18-25 min (2 boots x ~2-3 min, 2 x ~170 s legs, clean + settles
# ~2.5 min, ~2 min restore + analysis).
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
OUT=$ROOT/bench/fault-va/out/boxspeed-20261208
LEGA=$OUT/ctrl-bootA
LEGB=$OUT/clean-bootB
TSV=$OUT/bootstate.tsv
ARM=champ
DEC5_LO=75.2
DEC5_HI=76.6
CTRL_CHAMP=80.88
CTRL_PREV=84.18
AD834E_SHA=ad834eb0548476cf472bd9c217105344f6415f976271dd5064f4b232d42b60db
export SCCACHE_ROOT=$ROOT/run/boxspeed-cache-20261208
export SC_LEG_MODE=first
export STRATA_PROD_HELPER_FILL_MIB=7500
mkdir -p "$OUT" "$LEGA" "$LEGB" "$SCCACHE_ROOT"
say() { echo "[$(date +%H:%M:%S)] $*"; }

# Idempotent prod restore: the explicit phase-4 restore sets RESTORED=1, after
# which the EXIT trap (mid-window abort) is a no-op. Restore path is the promoted
# launcher only.
RESTORED=0
restore_prod() {
  if [ "$RESTORED" = 1 ]; then say "prod already restored (RESTORED=1) - trap no-op"; return 0; fi
  say "restoring prod (bare boot -> the promoted champion)"
  setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/prod-post-boxspeed-20261208.log 2>&1 < /dev/null &
  for i in $(seq 1 60); do
    curl -fsS -m 3 http://127.0.0.1:8009/health 2>/dev/null | grep -q '"status": "ok"' && { say "prod healthy on :8009"; RESTORED=1; return 0; }
    sleep 5
  done
  say "PROD NEVER CAME UP - manual attention required"
  return 1
}
trap restore_prod EXIT INT TERM

# Boot-state snapshot: one TSV row per call + human-readable echo.
# columns: tag, ts, memfree, memavail, cached, buffers, shmem, shmem+buffers,
#          swap_used, memtotal (values in MiB)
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

# Idle settle with live vmstat si/so capture (pages/s mean over the window).
settle() {
  local secs=$1 tag=$2
  say "settle[$tag]: ${secs}s idle, vmstat 1 ${secs}"
  vmstat 1 "$secs" | tail -n +3 | awk -v tag="$tag" '{si+=$7; so+=$8; n++}
    END{printf "SETTLE[%s]: %d samples, avg si %.2f pages/s, avg so %.2f pages/s\n", tag, n, si/n, so/n}'
  say "SETTLE[$tag]: swap used now $(awk '/^SwapTotal:/{t=$2} /^SwapFree:/{f=$2} END{printf "%d MiB", (t-f)/1024}' /proc/meminfo)"
}

cached_mib() { awk '/^Cached:/{print int($2/1024)}' /proc/meminfo; }
tsv_field() { awk -F'\t' -v tag="$1" -v col="$2" '$1==tag{v=$col} END{print v}' "$TSV"; }

# Class gate: returns 0 when the leg reproduced the Dec-5 output class, 1 otherwise.
class_guard() {
  local tag=$1 rec=$2 elog=$3 sha line
  sha=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1])).get('sha256',''))" "$rec" 2>/dev/null)
  line=$(tr -d '\0' < "$elog" | grep -a 'prompt 80066 tokens' | tail -1 | cut -c1-300)
  say "$tag class: sha=${sha:0:12} | $line"
  if [ "$sha" = "$AD834E_SHA" ] && printf '%s' "$line" | grep -q 'drafts accepted 174 of 212'; then
    say "$tag CLASS OK (ad834eb0 / 174 of 212)"
    return 0
  fi
  say "!!!!!!!! $tag COMPARISON-VOID: class is NOT ad834eb0 / 174 of 212 (sha ${sha:0:12})"
  say "!!!!!!!!   ms/win is acceptance-dependent; this leg is NOT comparable to Dec-5. Continuing anyway."
  return 1
}

judge_arm() {
  local arm=$1 base=$2 elog=$2/logs/cmp-$1.engine.log
  # R2: no flat fallback - a flat fallback resurrects an invalidated record the
  # selector just refused; empty means MISSING/INVALID (reported, never consumed).
  local want="$2/records/cmp-$1-p1-pp80k.json" rec
  rec=$(leg_record_resolve "$2/records" "cmp-$1-p1-pp80k.json") || rec=""
  say "----- arm $arm judge: drafts accepted (elog NUL-stripped) -----"
  tr -d '\0' < "$elog" | grep -a 'drafts accepted' | tail -5 | cut -c1-240
  say "----- arm $arm judge: decode timing lines -----"
  tr -d '\0' < "$elog" | grep -a 'strata decode timing' | tail -3 | cut -c1-240
  say "----- arm $arm judge: drafter ring / mount lines (expect NONE on a pristine boot) -----"
  tr -d '\0' < "$elog" | grep -a -E 'draft ring|restored|cold drafter|mounting' | tail -20 | cut -c1-200
  say "----- arm $arm leg record -----"
  if [ -f "$rec" ]; then
    "$PY" -c "
import json
d = json.load(open('$rec'))
m = d.get('mem', {})
print('  wall_s:', d.get('wall_s'), '| sha256:', str(d.get('sha256'))[:16], '| cached_start:', m.get('cached_start_mib'), 'MiB | min_avail:', m.get('min_avail_mib'), 'MiB | max_swap:', m.get('max_swap_used_mib'), 'MiB')
"
  else
    say "  MISSING or INVALID leg record $want"
  fi
}

# $1 = tag (A|B), $2 = leg base dir. Returns 0 when the leg's class is OK.
run_leg() {
  local tag=$1 base=$2 fill
  SCBASE=$base bash $W prep "$ARM" || { say "prep $tag FAILED"; return 1; }
  # Fill-mib guard. READ the value the boot WILL use: the plan prep just wrote
  # ($base/run/cmp-$ARM.env, line P_HELPER_ARGV). port_ab_boot.sh sources exactly
  # this plan (PORT_AB_PLAN) and execs its P_HELPER_ARGV, so it is authoritative.
  # prep writes the value QUOTED (P_HELPER_ARGV line: --fill-mib "7500"), so
  # the old '--fill-mib [0-9]*' read matched ZERO digits and printed
  # an empty value (the 2026-12-08 blind warning: fill-mib=). Parse the quoted
  # form, then fall back to a bare form, then to the env default; if none is
  # present say READ-UNAVAILABLE explicitly instead of an empty equality.
  fill=$(sed -n 's/.*--fill-mib "\([0-9]\{1,\}\)".*/\1/p;s/.*--fill-mib \([0-9]\{1,\}\).*/\1/p' "$base/run/cmp-$ARM.env" 2>/dev/null | head -1)
  [ -n "$fill" ] || fill="${STRATA_PROD_HELPER_FILL_MIB:-}"
  if [ -z "$fill" ]; then
    say "WARNING $tag helper fill-mib=READ-UNAVAILABLE (no --fill-mib in $base/run/cmp-$ARM.env P_HELPER_ARGV; check that plan line and STRATA_PROD_HELPER_FILL_MIB)"
  elif [ "$fill" != 7500 ]; then
    say "WARNING $tag helper fill-mib=$fill (Dec-5 class needs 7500)"
  else
    say "$tag helper fill-mib=$fill (Dec-5 class OK; read from $base/run/cmp-$ARM.env)"
  fi
  SCBASE=$base bash $W boot "$ARM" || { say "boot $tag FAILED"; return 1; }
  SCBASE=$base bash $W wipe "$ARM"
  say "$tag leg p1 (LEG_MODE=$SC_LEG_MODE): the pp80k pass is this boot's FIRST request"
  SCBASE=$base bash $W leg "$ARM" 1 || say "leg $tag FAILED - continuing"
  judge_arm "$ARM" "$base"
  # R2: the class gate needs a VALID record; if none remains, fail the leg (do not
  # fall back to an invalidated flat record).
  local r
  if ! r=$(leg_record_resolve "$base/records" "cmp-$ARM-p1-pp80k.json"); then
    say "NO VALID record for $tag ($base/records/cmp-$ARM-p1-pp80k.json) - leg failed"
    return 1
  fi
  class_guard "$tag" "$r" "$base/logs/cmp-$ARM.engine.log"
}

say "===== box-state speed-cost hunt (operator-signed) ====="
say "uname: $(uname -r) | started: $(date -Is)"
[ -f "$TSV" ] || printf 'tag\tts\tmemfree_mib\tmemavail_mib\tcached_mib\tbuffers_mib\tshmem_mib\tshmem_plus_buffers_mib\tswap_used_mib\tmemtotal_mib\n' > "$TSV"

say "===== PHASE 0: stop prod (on-disk stop-prod.sh; stop and boot are separate paths) ====="
./stop-prod.sh 2>&1 | tail -3
sleep 5
if ss -ltn "sport = :8009" | grep -q 8009; then
  say "port 8009 still occupied - ABORT"
  # RESTORED=1 BEFORE exit so the EXIT trap cannot boot a second prod over a
  # possibly-live engine; a half-stopped prod is a MANUAL CHECK.
  RESTORED=1
  exit 2
fi
say "port 8009 free - window open"

say "===== PHASE 1: BOOT-A CONTROL leg (current box state) ====="
snapshot A-pre-boot
settle 30 A-pre-boot
snapshot A-pre-boot-settled
if run_leg A "$LEGA"; then CLASS_A=1; else CLASS_A=0; fi
SCBASE=$LEGA bash $W stop "$ARM"

say "===== PHASE 2: CLEAN (sync + posix_fadvise DONTNEED on the arm's model files) ====="
CACHED_BEFORE=$(cached_mib)
say "cached before clean: $CACHED_BEFORE MiB"
sync && say "sync done"
if [ -f "$LEGA/bootcfg/cmp-$ARM.json" ]; then
  "$PY" - "$LEGA/bootcfg/cmp-$ARM.json" "$ROOT/serve" <<'PYEOF'
import json, os, sys
cfg, serve = sys.argv[1], sys.argv[2]
sys.path.insert(0, serve)
import cache_drop
a = json.load(open(cfg))["args"]
keys = {"--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--dflash", "--expert-profile"}
paths = [v for k, v in zip(a, a[1:]) if k in keys]
total = 0
for p in paths:
    try:
        if os.path.isfile(p):
            total += os.stat(p).st_size
        elif os.path.isdir(p):
            for root, _d, files in os.walk(p):
                for f in files:
                    try:
                        total += os.stat(os.path.join(root, f)).st_size
                    except OSError:
                        pass
    except OSError:
        pass
n = cache_drop.drop(paths)
print("CLEAN: posix_fadvise(DONTNEED) advised %d files over %d path roots (%d MiB listed on disk)"
      % (n, len(paths), total // (1024 * 1024)))
print("CLEAN: path roots:", " ".join(paths))
PYEOF
else
  say "CLEAN SKIPPED: bootcfg $LEGA/bootcfg/cmp-$ARM.json missing - no fadvise possible"
fi
CACHED_AFTER=$(cached_mib)
FREED=$((CACHED_BEFORE - CACHED_AFTER))
say "cached after clean: $CACHED_AFTER MiB (freed ${FREED} MiB)"
settle 60 B-pre-clean
snapshot B-pre-boot

CACHED_A=$(tsv_field A-pre-boot-settled 5)
CACHED_B=$(tsv_field B-pre-boot 5)
if [ -n "$CACHED_A" ] && [ -n "$CACHED_B" ] && [ "$FREED" -ge 512 ]; then
  STATE_CHANGED=1
  say "STATE-CHANGED: cached ${CACHED_A} -> ${CACHED_B} MiB (freed ${FREED} MiB at clean time)"
else
  STATE_CHANGED=0
  say "!!!!!!!! STATE-UNCHANGED-VOID: the clean step freed only ${FREED} MiB (cached ${CACHED_A} -> ${CACHED_B});"
  say "!!!!!!!!   boot B is NOT a cleaner box state. Running it anyway for completeness; do not read it as the clean arm."
fi

say "===== PHASE 3: BOOT-B CLEAN leg (identical protocol, identical arm) ====="
if run_leg B "$LEGB"; then CLASS_B=1; else CLASS_B=0; fi
SCBASE=$LEGB bash $W stop "$ARM"

say "===== PHASE 4: explicit prod restore + health verify (BEFORE the analyzer) ====="
restore_prod || say "RESTORE FAILED - manual attention required"
[ "$RESTORED" = 1 ] && say "prod verified healthy on :8009 (RESTORED=1; EXIT trap will no-op)"

say "===== ANALYZER 1: per-pass band rows (own cold pass only) ====="
RBASE=$LEGA/records $PY "$ROOT/run/repeatability_band_20261208.py" 2>&1 | grep -a 'cmp-' || true
RBASE=$LEGB/records $PY "$ROOT/run/repeatability_band_20261208.py" 2>&1 | grep -a 'cmp-' || true

say "===== ANALYZER 2: records.py leg table ====="
$PY "$RPC/records.py" "$LEGA/records" 2>&1 | tail -15 || true
$PY "$RPC/records.py" "$LEGB/records" 2>&1 | tail -15 || true

say "===== ANALYZER 3: side by side + deltas + verdict ====="
RECA=$(leg_record_resolve "$LEGA/records" "cmp-$ARM-p1-pp80k.json") || RECA=""
RECB=$(leg_record_resolve "$LEGB/records" "cmp-$ARM-p1-pp80k.json") || RECB=""
if [ -z "$RECA" ] || [ -z "$RECB" ]; then
  say "ANALYZER 3 REFUSED: no VALID record for a leg (A='$RECA' B='$RECB') - not reporting invalidated evidence"
  exit 2
fi
"$PY" - "$RECA" "$RECB" \
        "$TSV" "$CLASS_A" "$CLASS_B" "$STATE_CHANGED" <<'PYEOF'
import json, re, sys

rec_a, rec_b, tsv, class_a, class_b, state_changed = sys.argv[1:7]
DEC5_LO, DEC5_HI = 75.2, 76.6
CTRL_CHAMP, CTRL_PREV = 80.88, 84.18
AD = "ad834eb0548476cf472bd9c217105344f6415f976271dd5064f4b232d42b60db"
JUDGE = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+).*?"
                   r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), "
                   r"drafts accepted (\d+) of (\d+)")
DECODE = re.compile(r"(\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window")


def leg(path):
    d = json.load(open(path))
    raw = open(d["elog"], "rb").read()
    s = raw[d["elog_start"]:d["elog_end"]].decode("utf-8", "replace")
    jm = None
    for m in JUDGE.finditer(s):
        if int(m.group(1)) == 80066 and int(m.group(2)) == 0:   # own cold pp80k pass, not a replay
            jm = m
    ms_win = gen = tw = 0.0
    acc = "MISSING"
    if jm:
        pre = [m for m in DECODE.finditer(s[:jm.start()])]
        if pre:
            ms_win = float(pre[-1].group(4))
            tw = float(pre[-1].group(3))
        gen = float(jm.group(6))
        acc = "%s of %s" % (jm.group(7), jm.group(8))
    m = d.get("mem", {})
    return dict(ms=ms_win, tw=tw, gen=gen, acc=acc, sha=str(d.get("sha256", "")),
                swap=m.get("max_swap_used_mib"), cached=m.get("cached_start_mib"),
                minavail=m.get("min_avail_mib"), wall=d.get("wall_s"))


boot = {}
for line in open(tsv):
    f = line.rstrip("\n").split("\t")
    if len(f) < 10 or f[0] == "tag":
        continue
    boot[f[0]] = dict(cached=int(f[4]), shmem_buf=int(f[7]), swap=int(f[8]))

A, B = leg(rec_a), leg(rec_b)
A_boot = boot.get("A-pre-boot-settled", {})
B_boot = boot.get("B-pre-boot", {})

print()
print("  %-22s %9s %8s %5s %8s %8s %11s %10s %9s %9s" % (
    "leg", "ms/win", "tok/win", "gen", "acc", "wall_s", "cached_boot", "swap_boot", "max_swap", "min_avail"))
for name, r, b in (("A control (box now)", A, A_boot), ("B clean (evicted)", B, B_boot)):
    print("  %-22s %9.2f %8.2f %5.1f %8s %8.1f %11s %10s %9s %9s" % (
        name, r["ms"], r["tw"], r["gen"], r["acc"], r["wall"] or 0,
        b.get("cached", "?"), b.get("swap", "?"), r["swap"], r["minavail"]))
print("  class: A sha %s (%s) | B sha %s (%s)" % (
    A["sha"][:12], "ad834eb0" if A["sha"] == AD else "NOT-ad834eb0",
    B["sha"][:12], "ad834eb0" if B["sha"] == AD else "NOT-ad834eb0"))


def pct(x, ref):
    return (x - ref) / ref * 100.0


print()
print("  Dec-5 target (6e2b48f4, same class): %.1f-%.1f ms/win, 41.1-41.2 tok/s" % (DEC5_LO, DEC5_HI))
print("  tonight control (pristine-20261208): champ 76fdc2f4 %.2f ms/win / 38.3 tok/s | prev 6e2b48f4 %.2f ms/win / 36.8 tok/s"
      % (CTRL_CHAMP, CTRL_PREV))
print()
print("  DELTAS:")
for name, r in (("A control", A), ("B clean", B)):
    if not r["ms"]:
        print("    %-12s ms/win MISSING (no own decode-timing line) - no delta" % name)
        continue
    print("    %-12s vs Dec-5 midpoint %.1f: %+.1f%%   vs tonight champ %.2f: %+.1f%%   vs tonight prev %.2f: %+.1f%%"
          % (name, (DEC5_LO + DEC5_HI) / 2, pct(r["ms"], (DEC5_LO + DEC5_HI) / 2),
             CTRL_CHAMP, pct(r["ms"], CTRL_CHAMP), CTRL_PREV, pct(r["ms"], CTRL_PREV)))
if A["ms"] and abs(pct(A["ms"], CTRL_CHAMP)) > 2.0:
    print("    WARNING CONTROL-DRIFT: A is %+.1f%% off tonight's champ 80.88 ms/win - the control cell is not reproducing the reference"
          % pct(A["ms"], CTRL_CHAMP))

print()
print("  VERDICT INPUTS: A class ok=%s | B class ok=%s | state changed=%s" % (
    class_a, class_b, state_changed))
if class_a != "1" or class_b != "1":
    verdict = "CLASS-VOID"
    why = "a leg left the ad834eb0 / 174-212 output class, so ms/win is not like-for-like"
elif not A["ms"] or not B["ms"]:
    verdict = "INCONCLUSIVE"
    why = "a leg has no own decode-timing line"
elif state_changed != "1":
    verdict = "INCONCLUSIVE (STATE-UNCHANGED-VOID)"
    why = "the clean step did not measurably change the box state"
elif B["ms"] <= 78.13:                      # 76.6 x 1.02
    verdict = "RECOVERED"
    why = "B ms/win is within ~2%% of the 75.2-76.6 Dec-5 band"
elif B["ms"] >= 79.26:                      # 80.88 x 0.98
    verdict = "NOT-RECOVERED"
    why = "B ms/win is inside tonight's control band (>= 80.88 -2%%)"
else:
    verdict = "PARTIAL / AMBIGUOUS"
    why = "B sits between the Dec-5 band and tonight's control band"
print("  VERDICT: %s - %s" % (verdict, why))
PYEOF

say "box-state speed-cost hunt done - prod restored and verified above"
if [ "$RESTORED" = 1 ]; then exit 0; else exit 1; fi