# Seam isolation leg - does the seam's own 3-hunk engine diff carry the #879?

Window 2026-11-30 00:24 - 01:35. Diagnosis/validation only: the isolation binary was built
(necessarily a new sha), measured, and the champion restored. Record 7cc3e61f6d is the parent
diagnosis (intermittent #879, 1 fault in 3 cold reads on main+seam).

## Verdict: the seam is EXONERATED as the fault carrier - 0 faults in 8 cold rows [D]

| # | cold read | read tok/s | read wall | generated | #879 |
|---|---|---|---|---|---|
| row1 | 143865 full | 571.0 | 251.961 s | 817 | none |
| row2 | 143865 full | 569.0 | 252.839 s | 735 | none |
| row3 | 143865 full | 572.1 | 251.486 s | 674 | none |
| row4 | 143865 full | 567.6 | 253.459 s | 654 | none |
| row5 | 143865 full | 575.2 | 250.116 s | 864 | none |
| row6 | 143865 full | 570.4 | 252.227 s | 804 | none |
| row7 | 143865 full | 566.8 | 253.839 s | 708 | none |
| row8 | 143865 full | 565.7 | 254.315 s | 865 | none |

Read band 565.7-575.2 tok/s (x-bar 569.7) - inside the champion's 560-570 band and above the
champion control's 566.7 from the 15:26 row. Every row generated (654-865), every row exit 0.
`#879` occurrences in the whole leg's engine log: **0** (grep -ac over the 328 KB elog).
8 warm reads (143858 reused + 7) also clean, gen 616-819.

**Rate math [D]:** the fault rate observed on main+seam was 1 in 3 cold reads (p-hat 0.33).
Probability of 0 faults in 8 cold reads under that rate = (2/3)^8 = 0.039, i.e. about 96 %
confidence that the seam-only binary's rate is materially below 1-in-3. Twenty cold reads would
take it to 99.97 %; 8 was the operator's window budget and the leg's own time cost (~6 min/boot
+ ~5 min/row).

## Build provenance [M]

| item | value |
|---|---|
| branch | `fixer/seam-only-20261130`, commit `afb8a50553` |
| base | `0c6b2dde976d69175cdb5c1a986e9d833aa605c4` (the champion pin's source) |
| diff | **one file**, `src/program/generate.cpp`, **25 insertions / 2 deletions** |
| content | STOP keep (StdinShared flag + parse + reset), the live_ok-gated continue print, READY `keep` |
| worktree | `/mnt/srcds/Strata-wt-helper-ipc`, build dir `build-seam-only` |
| engine sha256 | `36c450bc24facdb09c814513ee27607f5c9e5060142b77f72129fd2737e1d22b` |
| helper sha256 | `9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2` (champion helper) |
| pin | `run/seam-only-20261130/` (SHA256SUMS, rpcw-hip/strata, rpcw-cuda/strata-expert-helper) |

The diff is not main's generate.cpp diff transplanted: main moved 216 lines, so the three hunks
were placed by hand into the champion's file at its own anchors (same 5 insertion sites, same
25/2 count as `cc5c1543f0..bc168f6c31`). Verified: `git diff 0c6b2dde97..HEAD --stat` = one file.

Configured per the box rules: `-DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906
-DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0
-DCMAKE_HIP_FLAGS='--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem
/opt/rocm-6.1.0/include'` (the ROCm 7.1 shadowing workaround), build type Release, ninja.
Configure exit 0, build exit 0 (177/177). ldd exact:
`libhipblas.so.2` and `libamdhip64.so.6` -> `/opt/rocm-6.1.0/lib`, `librocblas.so.4` ->
`/home/srcds/rocm-gfx906-xnack/lib`.

## Tuple [M]

The champion tuple, one documented delta set from `prod-config-champion-20261129.json`
(`bench/fault-va/out/seam-isolation-20261130/configs/seam-only.json`, sha 28ebe2c5fb04):
`exe` -> the isolation pin, `log` -> a leg-only elog, `--conversation-cache-dir` -> a leg cache
(cleared by diag_boot before every boot), `expert_helper_socket/2` -> the trial sockets the
sep-trial-launcher spawns its helper on. Env asserted equal to the champion's: `STRATA_COLD_FILL=3`,
`STRATA_POOL_READ_WINDOW=8`, `STRATA_RAM_BUDGET_MIB=36864`, the rest of the 35 env keys. Helper
fill 7500 MiB -> 3934 slots (7.32 GiB), same preflight line as the champion boot.
`make_seam_only_config.py` asserts every other key does not drift.

Boot path: `diag_boot.sh` (guarded trial harness, cache clear, 1 Hz sampler, port-8009 guard,
sha assert before the row). Stop and run were separate invocations; every kill went through
`stop-all.sh`/`stop-prod.sh` on disk.

## Memory (fault was not a memory signal; these rows sit in the same envelope) [D]

| row | max_rss MiB | min_avail MiB | max_swap MiB | VRAM card2/card3 MiB |
|---|---|---|---|---|
| row1 | 36590 | 13250 | 4458 | 16359 / 16241 |
| row4 | 36630 | 13756 | 4454 | 16356 / 16240 |
| row8 | 36665 | 13352 | 4453 | 16358 / 16240 |
| (fault, main+seam) | n/a | 13.1 GiB | 4.4 GiB | 213->69 free |

Same envelope as the faulting run. No memory difference distinguishes fault from clean here.

## Attribution read

- **[S] The seam's engine change is not the fault carrier.** The isolation binary differs from the
  champion's source by exactly the 3 hunks (25/2 in generate.cpp) and produced 0 faults in 8 cold
  rows over the exact prompt, template, tuple and fill that faulted main+seam.
- **[S] The candidate's fault therefore lives in the 1030-commit / 19-engine-file delta from
  `0c6b2dde97` to main `bc168f6c31`**, not in the seam. The lead named in 7cc3e61f6d stands as
  the most plausible: `1e8d8b0b60 engine: f32 -> bf16 conversions in PLE and prefill keep a NaN a
  NaN` (a NaN is now propagated where an older conversion produced garbage), alongside the MMQ
  row-id margin commits and the prefill read-window change.
- **[U] 8 rows do not prove a zero rate.** With p-hat 0.33 the 8-clean result is ~96 %
  significant, not proof. A 1-in-20 residual rate would be consistent with these 8 rows.
- **[U] The seam's own semantic effect (STOP keep / READY keep) was not exercised** by this row:
  the sanity row is a plain completion and the server here does not send `STOP keep`. What is
  proven is that the seam code as compiled does not perturb the prefill/decode numerics that the
  #879 fault path uses.

## Recommended next step [U]

1. **The seam is promotable on its own evidence** if the operator accepts 8 clean cold rows at the
   1-in-3 baseline. Build the seam-only binary as the promotion candidate (it needs no main delta)
   and re-validate with a fresh window; that is the cheapest correct promotion.
2. **Do not promote main+seam (`4eac3718`)** - the #879 is in that delta.
3. **Bisect the delta if main's other work is wanted**: `1e8d8b0b60` is the first suspect; a
   binary of the champion source + that commit alone, on the same 8-cold-row shape, answers it.
4. **Pin the residual rate** of the seam-only binary with a second 8-12 cold run before promotion
   if the operator wants 99 %+ rather than 96 %.

## Files

`bench/fault-va/out/seam-isolation-20261130/`: `make_seam_only_config.py` (the config generator
with its drift assertions), `configs/seam-only.json`, `make_seam_only_pin.sh`, `cold_row.sh`
(`stop` | `run` stages), `run_rows.sh` (the loop), `logs/pin.txt`, `logs/row1..row8-*.log`,
`logs/row*-identity.txt`, `records/row1..row8/` (the ab9 records with memory), `samples/row*.jsonl`.
Pin: `run/seam-only-20261130/`. Engine log: `logs/engine-seam-only-20261130.log`.

## Champion restore [M]

`champion-pin-20261129` + `prod-config-champion-20261129.json` + fill 7500 through
`launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh`: healthy 01:35:13, engine pid **3231321**, sha
**6bb8a506** (matches the pin), `STRATA_COLD_FILL=3`/`STRATA_POOL_READ_WINDOW=8` from
/proc/environ, helper fill 7500 -> 3934 slots, completion probe returned `ready`.
