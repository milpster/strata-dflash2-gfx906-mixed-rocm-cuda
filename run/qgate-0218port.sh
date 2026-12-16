#!/usr/bin/env bash
# qgate-20231122: quality gate for the 0.2.18 port window - fork engine (REF) vs port engine (RUN).
# Arms: F = run/fsclamp-bin/rpcw-hip/strata (4b8251e9, the serving engine),
#       P = Strata-wt-0218/build-906/strata (572284db, default pair).
# Legs: prompt-mode first logits (full vocab) + pcompare; teacher-forced run + compare (PPL/KL/top-1).
# Bars (operator 2026-11-22): dPPL <= 0.5%, KL mean <= 0.02, p99 <= 1.0, top-1 >= 99%.
# Prod stays DOWN inside this window (same discipline as qgate-20261107.sh).
set -u
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"; Q=$ROOT/bench/ab-v0210/quality
PY=$ROOT/.venv/bin/python
FORK=$ROOT/run/fsclamp-bin/rpcw-hip/strata
PORT=/mnt/srcds/Strata-wt-0218/build-lane/strata   # lane pair (ENABLE=ON/HAVE=OFF): the config's --dflash needs the fork drafter
log(){ echo "=== $* $(date +%T) ==="; }
mkdir -p "$Q/out"
log "binary provenance"
sha256sum "$FORK" "$PORT" | awk '{print substr($1,1,16), $2}'
cd "$ROOT"
# Arm F: the fork engine's own serving argv (prod config, known-good).
# Arm P: the port engine's own validated argv (configs-port trial base).
# No stitching: each engine gets args it natively parses; the yardstick pins
# the numerics flags on top via its DROP_VALUE/FIXED machinery.
for a in F P; do
  case $a in
    F) EXE=$FORK;  BASE=prod-config-ud-iq3xxs-dflash-w4-q4_0-mixed-fson.json;;
    P) EXE=$PORT;  BASE=/mnt/srcds/Strata-wt-0218/configs-port/trial-8019-spill-off.json;;
  esac
  "$PY" - "$EXE" "$BASE" "$Q/qq0218$a.json" <<'PYEOF'
import json, sys
exe, base, out = sys.argv[1], sys.argv[2], sys.argv[3]
c = json.load(open(base))
c['exe'] = exe
c['log'] = f'/mnt/srcds/Strata/logs/qgate-0218-arm{out[-5]}.log'
# the yardstick runs helper-less; strip every --expert-helper* flag+value pair
# (a lone --expert-helper-ram-relief makes the engine refuse to boot).
args, i = [], 0
a = c['args']
while i < len(a):
    if a[i].startswith('--expert-helper'):
        i += 1
        if i < len(a) and not a[i].startswith('--'):
            i += 1
    else:
        args.append(a[i]); i += 1
c['args'] = args
c['env'] = {k: v for k, v in c.get('env', {}).items() if 'HELPER' not in k}
json.dump(c, open(out, 'w'), indent=2)
print('wrote', out, 'from', base.split('/')[-1], 'exe', exe, 'helper args stripped:', len(a) - len(args))
PYEOF
done
for a in F P; do
  log "arm $a: teacher-forced yardstick (PPL/KL fuel)"
  if [ "$a" = F ] && [ -s "$Q/out/qq0218-$a.tsv" ]; then
    log "arm $a run already captured - skip"
  else
  env -u CUDA_VISIBLE_DEVICES "$PY" tools/quant_quality.py run --config "$Q/qq0218$a.json" --out "$Q/out/qq0218-$a.tsv" \
    || { echo "ARM $a RUN FAILED"; }
  fi
  log "arm $a: prompt-mode first logits (full vocab)"
  if [ "$a" = F ] && [ -s "$Q/out/prompt-0218-$a/index.json" ]; then
    log "arm $a prompt already captured - skip"
  else
  env -u CUDA_VISIBLE_DEVICES "$PY" tools/quant_quality.py prompt --config "$Q/qq0218$a.json" --out "$Q/out/prompt-0218-$a" \
    || { echo "ARM $a PROMPT FAILED"; }
  fi
done
log "gate 1: PPL / KL / top-1 - fork (F) vs port (P)"
"$PY" tools/quant_quality.py compare "$Q/out/qq0218-F.tsv" "$Q/out/qq0218-P.tsv" || true
log "gate 2: first-logit divergence (full vocab)"
"$PY" tools/quant_quality.py pcompare "$Q/out/prompt-0218-F" "$Q/out/prompt-0218-P" || true
log "QGATE-0218 end"
