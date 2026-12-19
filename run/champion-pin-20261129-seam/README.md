# Champion pin - 2026-11-29-seam (answer_room seam D1 fix, validated on GPU)

Frozen copies of the engine and helper for the **seam re-pin** prepared 2026-11-29. Not booted by the
preparing lane; :8009 kept serving the champion (champion-pin-20261129, sha 6bb8a506) throughout.

| file | sha256 | source |
|---|---|---|
| `rpcw-hip/strata` | `4eac3718994e24bac8f272fedd6e1933a9078ac7863cd0078d31674b76a70c42` | /mnt/srcds/Strata-wt-merge/build-906/strata |
| `rpcw-cuda/strata-expert-helper` | `9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2` | symlink to run/champion-pin-20261128/strata-expert-helper-patient (unchanged; the helper every 2026-11-29 window ran) |

`rpcw-hip/strata` is a real copy (47.4 MB, mode 775); `rpcw-cuda/strata-expert-helper` is a relative
symlink so `STRATA_PROD_BIN=run/champion-pin-20261129-seam` satisfies the launcher's layout.
`sha256sum -c SHA256SUMS` is clean in this directory.

## Provenance of the engine

- Worktree `/mnt/srcds/Strata-wt-merge`, branch `fixer/answer-room-seam-20261129` @ `bc168f6c31`
  (fast-forwarded onto main; the seam branch head `ca478b17c7` plus the GPU leg report commit).
- Built 2026-11-29 ~22:39 with `ninja -C build-906 strata`, EXIT=0, one link step
  (`clang++: warning: argument unused ... --rocm-device-lib-path / --offload-arch` only).
- `ldd` under `LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib`:
  `libhipblas.so.2` and `libamdhip64.so.6` -> /opt/rocm-6.1.0/lib, `librocblas.so.4` ->
  /home/srcds/rocm-gfx906-xnack/lib; no extra sonames, 0 not found.
- This exact binary served the 2026-11-29 validation window on :8009 (boot 22:44:47, healthy 22:46:07,
  engine sha asserted from /proc/<pid>/exe) and passed the seam mechanism check:
  `bench/fault-va/out/answer-room-seam-leg-2026-11-29.md` (main, commit bc168f6c31).

## Not committed

The engine binary is a runtime artifact under `run/` and is not committed, as with the 2026-11-28 pin.
Only this README, `SHA256`, `SHA256SUMS` and `ROLLBACK.txt` are tracked.

## Rollback

See `ROLLBACK.txt` in this directory: one boot to `run/champion-pin-20261129` +
`prod-config-champion-20261129.json` (the verified predecessor), or to `run/champion-pin-20261128` +
`prod-config-champion-20261128.json`. Both are untouched.

## STATUS: NOT PROMOTED (2026-11-29 23:14 window)

This pin was booted for the operator-confirmed re-pin and **failed the sanity row**: #879
non-finite logits twice (prompt window at 143858, first decode window at 143864) on the
thinking-off dec144k row, at a read rate in band (563.4 tok/s vs the champion's 566.7). The
window rolled back to run/champion-pin-20261129 (sha 6bb8a506), which is what serves :8009.
Do not boot this pin as champion until the #879 fault is understood. Record:
bench/fault-va/out/seam-repin-2026-11-29.md
