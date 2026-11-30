# Champion pin - 2026-11-30-seam (seam-only on the champion source, promoted)

Frozen copies of the engine and helper for the **2026-11-30 promotion** (operator order, 01:4x
"Promote champion+seam now"). This is the CORRECTED candidate: the champion's exact source plus
the answer_room seam's 3 hunks, NOT main's 1030-commit delta.

| file | sha256 | source |
|---|---|---|
| `rpcw-hip/strata` | `36c450bc24facdb09c814513ee27607f5c9e5060142b77f72129fd2737e1d22b` | /mnt/srcds/Strata-wt-helper-ipc/build-seam-only/strata |
| `rpcw-cuda/strata-expert-helper` | `9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2` | symlink to run/champion-pin-20261128/strata-expert-helper-patient (unchanged) |

`rpcw-hip/strata` is a real copy (47.9 MB, mode 775); `rpcw-cuda/strata-expert-helper` is an
absolute symlink so `STRATA_PROD_BIN=run/champion-pin-20261130-seam` satisfies the launcher's
layout. `sha256sum -c SHA256SUMS` is clean in this directory.

## Provenance of the engine

- Worktree `/mnt/srcds/Strata-wt-helper-ipc`, branch `fixer/seam-only-20261130` @ `afb8a50553`,
  base `0c6b2dde976d69175cdb5c1a986e9d833aa605c4` (the 2026-11-29 champion pin's source).
- `git diff 0c6b2dde97..HEAD --stat`: ONE file, `src/program/generate.cpp`, 25 insertions /
  2 deletions. Content: `STOP keep` (StdinShared flag, parse, per-request reset), the
  live_ok-gated continuation print, READY advertises `keep`.
- Built 2026-11-30 00:22 with ninja in `build-seam-only` (configure exit 0, build exit 0, 177/177),
  ROCm 6.1.0 userspace per the machine facts (gfx906, `--gcc-install-dir` + `-isystem
  /opt/rocm-6.1.0/include` workaround for the 7.1 shadow).
- ldd under `LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib`:
  `libhipblas.so.2`, `libamdhip64.so.6` -> /opt/rocm-6.1.0/lib; `librocblas.so.4` ->
  /home/srcds/rocm-gfx906-xnack/lib; no not-found.
- Isolation evidence: 8/8 cold dec144k rows clean on this exact sha, reads 565.7-575.2 tok/s,
  654-865 generated, 0 `#879` (bench/fault-va/out/seam-isolation-2026-11-30.md, commit 67c146cb6f).

## Rollback

See `ROLLBACK.txt`: one boot to `run/champion-pin-20261129` + `prod-config-champion-20261129.json`
(the verified predecessor, sha 6bb8a506), or to `run/champion-pin-20261128` +
`prod-config-champion-20261128.json`.

## Not committed

The engine binary is a runtime artifact under `run/`, not committed. Only this README, `SHA256`,
`SHA256SUMS` and `ROLLBACK.txt` are tracked.
