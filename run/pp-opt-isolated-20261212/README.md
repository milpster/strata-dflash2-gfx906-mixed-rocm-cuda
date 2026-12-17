PP-OPT ISOLATED ROUND ROOT (2026-12-12)
=======================================
Scope: harness + pin prep only. No GPU runs, no live prod (:8009) touch.
Cloned from the loop-speed-readahead packet; runs/ artifacts intentionally not copied.

LAYOUT
  adapter/                 ckpt_final.safetensors + .json  (pinned, verified)
  pins/stage0-gate/        our Stage #0 binary under test + helper
    rpcw-hip/strata                  sha 3231978daa65ddda874dba4758ad1fb9156fd5a280cfa103068c50051b70fd3b
    rpcw-cuda/strata-expert-helper   sha bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b
  pins/loop-two-pass/      baseline reference pin (engine 188c2852, same helper)
  arms/                    per-arm configs (empty; filled per experiment)
  evidence/ runs/          empty, ready for a run
  run_phase0_window.py     detached runner (local copy)
  phase0_window.py         detached harness (local copy)
  run_arm.py               detached adapter (local copy; PACKET/RUNNER -> this dir)
  read_solo_trace.py       detached helper for run_arm
  solo_trace_selector.py   detached helper for run_arm
  PINS.json                every staged sha + harness sha
  TOKEN_ID_HOOK.md         raw "T <id>" capture: why HTTP JSON cannot carry ids, the opt-in server hook, and the harness consumer

VERIFIED PINS (sha256)
  adapter safetensors   021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602
  adapter json          18abd13b055cfa771783d9141380b9f27cd800b1da2613f620a1fd86eacaf8b7
  stage0 engine         3231978daa65ddda874dba4758ad1fb9156fd5a280cfa103068c50051b70fd3b
  stage0 / loop helper  bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b
  loop-two-pass engine  188c2852b1651588d929e045e6d0bc6c35bec862fcf30c87f0022cdcf1d63e17

NEW SWITCHES (local harness only, absent by default -> a plain run is unchanged)
  runner --no-gpu-smi
    Zero rocm-smi / amd-smi / GPU sysfs reads.  /proc device-handle scan, PID,
    :8009, socket, /health and SHA256 gates stay 100% enforced.  assert_gpus_free
    and capture_boot_vram record the read absent instead of running it.

  runner+h/s --token-log PATH
    Each leg records token_log_offset_before/after over PATH and stores
    token_ids, token_ids_count, token_ids_sha256 from its own byte range.
    Needs the opt-in serve/server.py hook STRATA_LOG_TOKENS (see TOKEN_ID_HOOK.md);
    the runner sets STRATA_LOG_TOKENS in the derived window config env when given.

  run_arm --arm-env KEY=VAL / --arm-env-file JSON
    Per-arm engine env overrides merged into the derived WINDOW config env only
    (restore boot keeps the production env).  Repeatable KEY=VAL; a JSON object
    merges first, a repeated --arm-env wins.  PROFILE_VARS (STRATA_VERIFY_PROFILE,
    STRATA_ENGINE_SPANS) and STRATA_HELPER_WAIT_TRACE are refused at parse time
    and asserted absent in prepare_window() on every speed leg.

CUSTOM rocBLAS CONTRACT (always on for a timed leg)
  The engine must load /home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1
  through LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib.
  run_arm refuses a timed leg whose arm config or --arm-env names a different
  value; the runner forces the exact string into the derived window config env
  (lib_dirs cleared) and, after boot and before STEP 3, requires the live
  engine's /proc/<pid>/maps to hold that exact mapping.  A miss aborts with
  exit 8 and records the mapped paths and the engine LD_LIBRARY_PATH.  Every leg
  record (leg.json) and result line then carries the mapped path and sha256.
  --allow-blas-override is diagnostic-only and refused on a timed leg.
  The helper is the 3080 CUDA binary: readelf shows no rocBLAS/ROCm NEEDED and
  the launcher starts it with env -i, so it needs no LD_LIBRARY_PATH.

EXAMPLE
  python3 run_arm.py arms/<name>/config.json --execute --out runs/<name> \
    --window-bin pins/stage0-gate --window-sha 3231978daa65ddda874dba4758ad1fb9156fd5a280cfa103068c50051b70fd3b \
    --legs A1 --no-step5 --no-parity-gate --no-gpu-smi \
    --token-log runs/<name>/token-ids.log \
    --arm-env STRATA_LOOP_CHUNK_TOK=4096 STRATA_POOL_SCAN_RESIST=1

NOTE: server.py is outside this round's write scope; TOKEN_ID_HOOK.md documents
the exact opt-in hook rather than editing live prod.  Temp-0 sha mismatch that
should reproduce is a bug to investigate before measuring (operator rule 55).
