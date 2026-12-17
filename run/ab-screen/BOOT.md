STATUS: NOT RUNNABLE AS-IS. These configs put STRATA_HELPER_PROMPT_BUFFER in the
config "env" block, but the helper process is spawned with `env -i` plus a fixed
allowlist at launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh:111-120
(STRATA_HELPER_REPLY_TIMEOUT_MS, PATH, HOME, TERM, optional STRATA_RPC_PROFILE /
STRATA_VERIFY_PROFILE). The switch is stripped before the helper starts, so all five
arms would run the mapped path. Enabling it needs that allowlist extended - a
tracked-file change requiring operator approval. Section 2 is parked; do not fire.

AB-screen runbook - Strata section 2 prompt-output buffer, helper switch 0 vs 1
Prepared 2026-12-10. No boot executed by this prep; prod and :8009 untouched.

PIN (verified on disk; this is the tuple the A/B needs)
  run/aa-screen-pin/rpcw-hip/strata                 sha256 5248d7cf8b61a05804ff03a16da829eae8e2af6853f4289affd6c2a70a00cb06 (engine)
  run/aa-screen-pin/rpcw-cuda/strata-expert-helper  sha256 d2dbb638c6f1e1365508c6fe01535971e6aada1ceec94a5d442d7f478a1ee180 (section-2 helper)
  The pin helper contains STRATA_HELPER_PROMPT_BUFFER; the promoted default
  helper 9d16742d does not. One helper binary serves both arms: the switch is
  read per serve_prompt_core call (helper_main.cpp:1270 at b33338acae).

ORDER (ABBA, warmup first; the warmup runs the off / mapped path)
  tag     env.STRATA_HELPER_PROMPT_BUFFER   cache dir
  w       0                                 run/ab-screen/cache-w
  off1    0                                 run/ab-screen/cache-off1
  on1     1                                 run/ab-screen/cache-on1
  on2     1                                 run/ab-screen/cache-on2
  off2    0                                 run/ab-screen/cache-off2
  Caches are pre-created and empty. Logs and records are per tag.

BLOCKER - resolve before firing
  The config "env" block is applied by server.py to the ENGINE only. The
  launcher spawns the helper with `env -i` and a fixed allowlist
  (launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh:111-120:
  STRATA_HELPER_REPLY_TIMEOUT_MS, PATH, HOME, TERM, plus optional
  STRATA_RPC_PROFILE / STRATA_VERIFY_PROFILE). STRATA_HELPER_PROMPT_BUFFER is
  not in that list, so as written all five boots run the mapped path and the
  A/B is empty. Fix needs one tracked-file line (operator approval): add
  STRATA_HELPER_PROMPT_BUFFER to the helper_env loop, or export it in the
  helper `env -i` invocation. Fire the window only after an on-arm shows
  helper-side device-path engagement. The five configs already carry the key
  per spec; the generator proof is below.

LAUNCH (run from /mnt/srcds/Strata; one boot at a time, ABBA order above)
  STRATA_PROD_BIN=/mnt/srcds/Strata/run/aa-screen-pin STRATA_PROD_CONFIG=/mnt/srcds/Strata/run/ab-screen/config-w.json setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/ab-screen-w.log 2>&1 < /dev/null &
  STRATA_PROD_BIN=/mnt/srcds/Strata/run/aa-screen-pin STRATA_PROD_CONFIG=/mnt/srcds/Strata/run/ab-screen/config-off1.json setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/ab-screen-off1.log 2>&1 < /dev/null &
  STRATA_PROD_BIN=/mnt/srcds/Strata/run/aa-screen-pin STRATA_PROD_CONFIG=/mnt/srcds/Strata/run/ab-screen/config-on1.json setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/ab-screen-on1.log 2>&1 < /dev/null &
  STRATA_PROD_BIN=/mnt/srcds/Strata/run/aa-screen-pin STRATA_PROD_CONFIG=/mnt/srcds/Strata/run/ab-screen/config-on2.json setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/ab-screen-on2.log 2>&1 < /dev/null &
  STRATA_PROD_BIN=/mnt/srcds/Strata/run/aa-screen-pin STRATA_PROD_CONFIG=/mnt/srcds/Strata/run/ab-screen/config-off2.json setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/ab-screen-off2.log 2>&1 < /dev/null &

  After each launch, wait healthy and capture that boot's paths:
    for i in $(seq 1 90); do curl -fsS -m 3 http://127.0.0.1:8009/health 2>/dev/null | grep -q '"status": "ok"' && break; sleep 5; done
    HLOG=$(grep -a -o 'helper: /[^ ]*' logs/ab-screen-<tag>.log | tail -1 | sed 's/^helper: //')
    EPID=$(jq -r .engine_pid run/prod-swift15-f16kv-mixed-supervisor.json)

BETWEEN BOOTS (stop the pair, wait for :8009 to free, then launch the next)
  kill -TERM $(jq -r .supervisor_pid run/prod-swift15-f16kv-mixed-supervisor.json)
  for i in $(seq 1 30); do ss -H -ltn 'sport = :8009' | grep -q 8009 || break; sleep 2; done

DRIVER (shape from the A/A records: arm A, leg dec144k, kind prefill, ctx 796618, max_tokens 1024)
  .venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py \
    --arm <tag> --leg dec144k --kind prefill --ctx 796618 --max-tokens 1024 \
    --prompt-file bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin \
    --prompt-sha256 65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0 \
    --timeout 1800 --engine-pid "$EPID" --refuse-existing \
    --out bench/fault-va/out/ab-screen/records/<tag> \
    --elog /mnt/srcds/Strata/run/ab-screen/i-<tag>-engine.log --hlog "$HLOG"
  Writes bench/fault-va/out/ab-screen/records/<tag>/<tag>-dec144k.json.
  The corpus sha matches the A/A prompt_sha256. Fire each tag once; the
  per-tag records dir is isolated.

RESTORE (after off2; bare launcher = the promoted champion, helper 9d16742d)
  setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/ab-screen-restore.log 2>&1 < /dev/null &
  for i in $(seq 1 60); do curl -fsS -m 3 http://127.0.0.1:8009/health 2>/dev/null | grep -q '"status": "ok"' && break; sleep 5; done

PROOF (reprint the five config diffs at any time)
  python3 run/ab-screen/make_ab_screen_configs.py
  Only log, args[57], env.STRATA_HELPER_PROMPT_BUFFER differ from
  prod-config-20261209-convfix-k1.json for each of the five.
