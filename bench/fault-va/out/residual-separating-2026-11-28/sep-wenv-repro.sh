#!/usr/bin/env bash
# sep-wenv-repro.sh - CANDIDATE 3 (head of the window): the HSA_USERPTR_FOR_PAGED_MEM / W-env
# inversion, tested without a reboot.
#
# Two arms, interleaved within one window, both on the trial lane and both through the same
# champion launcher twin (which keeps the W window's 'env -u HSA_USERPTR_FOR_PAGED_MEM' on the
# server process verbatim):
#   W  configs/wenv-unset.json   the W-era engine env: the config does NOT carry the key
#   P  configs/pin-r1.json       the promoted pin: config env HSA_USERPTR_FOR_PAGED_MEM=0
# The engine's env comes from the CONFIG (v0215/serve/server.py child_env() overlays cfg env
# on os.environ), so the config key is the lever; varies by exactly one key (proof:
# configs/diff.txt, asserted by make_residual_config.py).
#
# Acceptance bar: the box's own resolution at this shape is ~3 tok/s (separator report sec 6,
# control spread 5.1). |TG(W) - TG(P)| >= 3 with W the faster arm implicates candidate 3;
# a gap under 3 excludes it as the carrier and leaves candidate 2 / the feed path.
#   usage: bash sep-wenv-repro.sh [--pairs N]
set -uo pipefail
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
W=bench/fault-va/out/residual-separating-2026-11-28
PAIRS=1
while [ $# -gt 0 ]; do
  case "$1" in
    --pairs) PAIRS="${2:?}"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
say() { echo "[$(date +%H:%M:%S)] $*"; }

[ -f "$W/configs/wenv-unset.json" ] || { say "missing configs; run make_residual_config.py (CPU only)"; exit 2; }
say "preflight (read-only gate) -> $W/logs/preflight-wenv.log"
bash bench/fault-va/w4_preflight.sh > "$W/logs/preflight-wenv.log" 2>&1
if [ $? -ne 0 ]; then
  say "NOT READY: w4_preflight refused. Its blockers:"
  grep -aE 'BLOCKED|FAIL:|NOT READY' "$W/logs/preflight-wenv.log" | head -8
  say "nothing was booted"
  exit 1
fi
say "preflight READY (see $W/logs/preflight-wenv.log)"

for p in $(seq 1 "$PAIRS"); do
  for arm in W P; do
    case "$arm" in
      W) KEY="wenv-r$p"; CFG="$W/configs/wenv-unset.json" ;;
      P) KEY="pin-r$p";  CFG="$W/configs/pin-r1.json" ;;
    esac
    say "=== $KEY ($arm): boot $CFG on trial :8019 ==="
    bash "$W/sep_trial_boot.sh" "$KEY" "$CFG" || { say "$KEY boot failed; stopping"; exit 1; }
    say "=== $KEY: leg pp58k-tg ==="
    bash "$W/sep_trial_leg.sh" "$KEY" pp58k-tg
    say "=== $KEY: stop ==="
    bash "$W/sep_trial_stop.sh" "$KEY"
    say "=== $KEY: verdict ==="
    .venv/bin/python "$W/sep_verdict.py" --label "$KEY" \
      --samples "$W/samples/$KEY.jsonl" \
      --window "$W/records/$KEY/leg-window.json" \
      --record "$W/records/$KEY/$KEY-pp58k-tg.json" \
      --json-out "$W/records/$KEY/verdict.json" 2>&1 | tee "$W/logs/$KEY-verdict.txt"
  done
done

say "=== candidate-3 head-to-head (W = key absent, P = key 0) ==="
.venv/bin/python - "$W" <<'PY'
import json, pathlib, statistics, sys
w = pathlib.Path(sys.argv[1])
def rows(prefix):
    out = []
    for v in sorted(w.glob(f"records/{prefix}-r*/verdict.json")):
        d = json.loads(v.read_text())
        if d.get("tg_gen_tps") is not None:
            out.append((d["label"], d["tg_gen_tps"], d["verdict"], d["prefill_read_tps"]))
    return out
W, P = rows("wenv"), rows("pin")
for name, rs in (("W (userptr key ABSENT)", W), ("P (userptr=0, the pin)", P)):
    for r in rs:
        print(f"{name}\t{r[0]}\tTG {r[1]}\tread {r[3]}\t{r[2]}")
if W and P:
    mw = statistics.mean(r[1] for r in W)
    mp = statistics.mean(r[1] for r in P)
    d = mw - mp
    bar = 3.0
    verdict = ("CANDIDATE-3-IMPLICATED" if d >= bar and all(r[1] > mp for r in W)
               else "CANDIDATE-3-EXCLUDED" if abs(d) < bar
               else "AMBIGUOUS" if d < 0 else "W-FASTER-BUT-NOT-BEYOND-BAR")
    print(f"mean W {mw:.1f} tok/s, mean P {mp:.1f} tok/s, W-P {d:+.1f} (bar {bar}) -> {verdict}")
    print(json.dumps({"mean_w": mw, "mean_p": mp, "delta": d, "bar": bar, "verdict": verdict}))
PY
say "ledger update:"
.venv/bin/python bench/ab-v0210/rpcprof/records.py --update "$W/records" 2>&1 | tail -12
say "done"
