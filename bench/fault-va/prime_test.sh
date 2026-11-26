#!/usr/bin/env bash
# prime_test.sh - does priming at a leg's OWN size make the next reads safe?
#
# One boot, four legs, on W8's config (the production memory path). Then:
#   leg 1  prime : a head-tagged 58k corpus of DIFFERENT BYTES, same 323,200-byte size
#   legs 2-4     : the frozen pp239k corpus every 58k leg has used
#
# Outcomes and what each means:
#   prime clean, all three pp239k clean -> the first read of a size is the risk and a second read
#        of that size is safe: priming works, whichever bytes are used
#   prime faults                       -> priming does not remove the risk; that is option A's
#        cost, and it kills option B as a fix
#   prime clean, a pp239k leg faults   -> the BYTES matter, not the order or the size
#
# The legs write to a scratch records dir, never into a pinned window's record path.
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
PY=python3
BOOT=bench/ab-v0210/rpcprof/port_ab_boot.sh
STOP=bench/ab-v0210/rpcprof/port_ab_stop.sh
OUT=bench/ab-v0210/rpcprof/out/port-ab-20261123
LOGD=bench/fault-va/out/logs
SCRATCH=bench/fault-va/out/prime-test
# The alternate corpus must have a DIFFERENT WORD STREAM, not just a different head tag: the
# generator draws from random.Random(seed) with the same order for every corpus, so a same-size
# corpus built with the default seed is byte-identical in its body and is served from cache. seed=
# 1730 makes the words genuinely different (7.0% of body bytes in common, measured), which is what
# makes a prime at this size a real COLD read.
ALT_ROOT=bench/fault-va/out/corpus
ALT=$ALT_ROOT/alt58k-seed1730.ctx323200.bin
ALT_SEED=1730
KEY=W8-A-pp-r0
ARM=A

say() { echo "[$(date +%H:%M:%S)] $*"; }
mkdir -p "$LOGD" "$SCRATCH"
ELOG=$OUT/logs/$KEY.engine.log
HLOG=$OUT/logs/$KEY-helper.log

mkdir -p "$ALT_ROOT"
if [ ! -f "$ALT" ]; then
  say "building an alternate 58k corpus: same 323,200 B, seed $ALT_SEED (different word stream)"
  $PY - "$ALT" "$ALT_SEED" <<'PY'
import pathlib, sys, hashlib
sys.path.insert(0, "bench/ab-v0210/rpcprof")
import champions_prepare as cp
seed = int(sys.argv[2])
blob = cp.build_paired_prompt("alt58k", 0, 323200, seed=seed)
assert len(blob) == 323200, len(blob)
pathlib.Path(sys.argv[1]).write_bytes(blob)
print("  wrote", sys.argv[1], len(blob), "bytes, head:", blob[:30], "sha", hashlib.sha256(blob).hexdigest()[:16])
PY
fi
ALT_SHA=$(sha256sum "$ALT" | cut -d' ' -f1)
PP_SHA=$(sha256sum "$OUT/corpus/pp239k.ctx323200.bin" | cut -d' ' -f1)
say "alternate corpus sha256 ${ALT_SHA:0:16}...  pp239k sha256 ${PP_SHA:0:16}..."
[ "$ALT_SHA" = "$PP_SHA" ] && { say 'ERROR: the alternate file is identical to pp239k'; exit 2; }

say "boot $KEY (carries the production memory path)"
setsid nohup bash "$BOOT" W8 "$ARM" pp 0 --server-arm "$ARM" --waive-nonengine \
  > "$LOGD/prime-test-boot.log" 2>&1 < /dev/null &
h=''
for i in $(seq 1 60); do
  h=$(curl -fsS -m 2 http://127.0.0.1:8009/health 2>/dev/null | head -c 8 || true)
  [ -n "$h" ] && { say "  healthy after ~$((i*5))s"; break; }
  sleep 5
done
[ -n "$h" ] || { say '  NOT HEALTHY'; tail -3 "$LOGD/prime-test-boot.log"; exit 1; }

ep=$(ps -eo pid=,args= | awk '$2 ~ /rpcw-hip\/strata$/ && $3=="--serve" {print $1}' | head -1)
say "  engine pid ${ep:-none}"
if [ -n "$ep" ] && tr '\000' '\n' < "/proc/$ep/environ" 2>/dev/null | grep -q '^HSA_USERPTR_FOR_PAGED_MEM=0'; then
  say '  HSA_USERPTR_FOR_PAGED_MEM=0 present: yes'
else
  say '  HSA_USERPTR_FOR_PAGED_MEM=0 present: NO (the test would not be the production path)'
fi

leg() {
  local name=$1 corpus=$2 sha=$3 reused
  say "  leg $name"
  $PY bench/ab-v0210/rpcprof/ab9_driver.py --arm "$ARM" --leg "$name" --kind prefill \
    --ctx 323200 --prompt-file "$corpus" --prompt-sha256 "$sha" --max-tokens 1024 \
    --out "$SCRATCH" --elog "$ELOG" --hlog "$HLOG" \
    --url http://127.0.0.1:8009/v1/chat/completions --engine-pid "$ep" 2>&1 | tail -1
  # A leg's reused count decides whether it measured anything, and it MUST be read from that leg's
  # own record window. The engine log is one file per boot key, appended across boots and across
  # legs, so "the last judge line in the file" belongs to whatever ran last - in the run of
  # 2026-11-26 that made this script report BOTH legs WARM when both were cold (0 reused, 235.6 s
  # and 292.2 s of read). Same defect class as the shared-log reads the harness has hit before.
  local rec="$SCRATCH/$ARM-$name.json"
  read -r reused judge <<<"$($PY - "$rec" <<'PY'
import json, re, sys
try:
    d = json.load(open(sys.argv[1]))
    s, e = d.get("elog_start"), d.get("elog_end")
    blob = open(d["elog"], "rb").read().replace(b"\0", b"").decode("utf-8", "replace")
    seg = blob[s:e] if isinstance(s, int) and isinstance(e, int) else ""
except (OSError, ValueError):
    print("missing no-record"); raise SystemExit(0)
m = re.search(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms", seg)
if not m:
    print("missing no-judge-line"); raise SystemExit(0)
print(m.group(2), seg[max(0, m.start()):m.end()])
PY
)"
  say "    judge: ${judge:-none}"
  reused=${reused:-missing}
  if tr -d '\000' < "$ELOG" | grep -qa 'Memory access fault'; then
    say '    FAULT in this boot'; return 1
  fi
  kill -0 "$ep" 2>/dev/null || { say '    ENGINE GONE'; return 1; }
  if [ "${reused:-missing}" != 0 ]; then
    say "    WARM reused=${reused:-missing} - this leg measured the cache, not a cold read: INVALID"
    COLD_LEGS=$((COLD_LEGS - 1))
    return 0
  fi
  say '    COLD reused=0'
  return 0
}

# TWO cold reads, not four. The prime (seed-varied 58k) and pp239k are different prompts, so both
# are cold by construction. Repeating pp239k would be warm BY DESIGN and would prove nothing -
# the earlier four-leg version asked three repeats to be cold and then had to call them invalid.
RC=0
COLD_LEGS=2
leg prime "$ALT" "$ALT_SHA" || RC=1
if [ "$RC" -eq 0 ]; then
  leg pp-a "$OUT/corpus/pp239k.ctx323200.bin" "$PP_SHA" || RC=1
fi

say "stopping $KEY"
bash "$STOP" W8 "$ARM" pp 0 2>&1 | tail -2 | sed 's/^/  /'

echo
say 'result:'
if [ "$RC" -ne 0 ]; then
  say '  a fault occurred; that leg is void and the reading is in the log above.'
  exit 1
fi
if [ "$COLD_LEGS" -lt 2 ]; then
  say "  INCONCLUSIVE: only $((2 - COLD_LEGS)) of 2 required legs were cold. A warm leg measures"
  say '  the cache, not the first-touch path, and cannot support a conclusion about it.'
  exit 1
fi
say '  a genuinely cold seed-varied 58k read AND the following cold pp239k read both completed'
say '  fault-free in one boot -> a second cold read of the same SIZE is safe once one has been'
say '  paid for, which is what option B needs. n=1 boot: to be confirmed on more.'