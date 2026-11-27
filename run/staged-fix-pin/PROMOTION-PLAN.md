# Staged-fill fix — promoted pin and armed prod-test config

ARMED 2026-11-27. Nothing here has been booted by the fixer lane. The parent executes the boot
after the A/B window on :8009 closes.

## Pin

- engine: `run/staged-fix-pin/strata-engine`, sha256
  `20b86c871d07aa7abdc3d68c0cccd8abfcba9b94e56d527fd77abb43dcb182db` (47.9 MiB), copied from
  /mnt/srcds/Strata-wt-helper-ipc/build-906/strata; the source still hashes the same.
- helper: `run/staged-fix-pin/strata-expert-helper-patient`, sha256
  `9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2`, copied from
  run/fsclamp-bin/rpcw-cuda/strata-expert-helper-patient.
- launcher layout: `rpcw-hip/strata -> ../strata-engine` and
  `rpcw-cuda/strata-expert-helper -> ../strata-expert-helper-patient` (the launcher looks for
  those two paths under `STRATA_PROD_BIN`, line 42 and the existence loop).
- `SHA256SUMS` covers both copies; `sha256sum -c` passes.

## Config

`prod-config-staged-fix-20261127.json` (new file, repo root; no existing prod/champion config
was edited). Base: prod-config-port0218-userptr0.json, so every serve-facing field (sampling,
vision, tokenizer, backend, layer_split, host/port) is the current prod one. Overlaid from the
validated diagnostic tuple `bench/fault-va/out/diag/configs/W8-A-pp-r0.json`:

- `exe` -> the pinned engine, `cwd` -> `/mnt/srcds/Strata/v0215` (the tree the tuple was
  validated in), `env` -> the tuple's 27-entry env, `args` -> the tuple's args with only
  `--conversation-cache-dir` repointed to `run/prod-staged-fix-cache`.
- sockets -> `run/prod-iq3xxs-ud-mixed.sock` / `...mixed2.sock`; `log` ->
  `logs/engine-prod-staged-fix.log`.
- `managed_budget_mib` 36864, `expert_helper_slots` 4600.
- Deliberately NOT carried from port0218: `--conversation-spill-mib 0` (absent from the
  validated tuple; the pre-fix binary cannot parse it) and `STRATA_POOL_NOHUGEPAGE=1` (absent
  from the validated tuple). Both are named here so the difference is not invisible.

## Boot command (parent)

```sh
cd /mnt/srcds/Strata
STRATA_PROD_BIN=/mnt/srcds/Strata/run/staged-fix-pin \
STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-staged-fix-20261127.json \
STRATA_PROD_WORK=/mnt/srcds/Strata/v0215 \
STRATA_RAM_BUDGET_MIB=36864 \
STRATA_PROD_HELPER_SLOTS=4600 STRATA_PROD_HELPER_RESERVE_MIB=0 STRATA_PROD_HELPER_FILL_MIB=7000 \
  ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
```

Why each override: `STRATA_PROD_BIN` is read at line 36; `STRATA_PROD_CONFIG` at line 39;
`STRATA_PROD_WORK` (line 21) must equal the config's `cwd` or the server tree and the engine
tree disagree; `STRATA_RAM_BUDGET_MIB` (line 37) otherwise exports 43008; the three helper knobs
(lines 101-102) reproduce the validated helper argv (slots 4600, reserve 0, fill 7000).

## Verification checklist

1. Health: `curl -fsS -m 5 http://127.0.0.1:8009/health`.
2. A real completion: one short chat request returns content.
3. Engine identity, in `logs/engine-prod-staged-fix.log`: `RAM pool store: pool_bytes=34359738368`
   (expected = (36864 - 4096) << 20; the boot's own line is authoritative), the
   `R4 expert-cache hits` line, and `--kv-resident-mib 4096`.
4. Helper identity, in the `-helper.log`: `expert-helper: listening on`,
   `fill preflight:`, `filled N slots`, `fill stopped: ...`.
5. Process identity: the engine's `/proc/<pid>/exe` resolves to
   `run/staged-fix-pin/strata-engine` and its sha256 is 20b86c87...; the helper's is 9d16742d...
6. Non-finite: grep the boot and engine logs for `non-finite|nonfinite|#879`. Any hit is a NEW
   defect: stop the sequence and hand it to the operator; do not retry or change budgets.

## Evidence for the record

- 48 clean cold 58k reads across 12 boots (windows 9/10/11/12, 0 faults).
- 240k practical A/B pair: staged 324.1 tok/s prefill / 25.6 tok/s TG vs direct 319.9 / 25.9 —
  the fix price is indistinguishable from zero.
- 0 non-finite anywhere.

Caveats: the ~30-read bar is not met; two pre-fix unguarded faults are unexplained; boot-stage
faults are uncovered; the engine is the helper-ipc-diet fork lineage, not the 0.2.18 port build.
