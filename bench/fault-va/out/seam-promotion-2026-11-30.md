# Champion+seam promotion - 2026-11-30 01:47 (operator order)

Promoted: the seam-only engine **36c450bc**, the 2026-11-29 champion's exact source plus the
answer_room seam's 3 hunks. NOT main+seam (4eac3718/main@bc168f6c31, rejected 2026-11-29 on #879;
isolation leg record 67c146cb6f put the fault in main's delta, not the seam).

## The sanity row [D] - PASS

| request | prompt | read | generated | wall | verdict |
|---|---|---|---|---|---|
| 0 (cold, 0 reused) | 143,865 | 251,775 ms = **571.4 tok/s** | 718 | 275.1 s | pass |
| 1 (warm, 143,858 reused + 7) | 143,865 | 320 ms | 757 | 21.8 s | pass |

`#879` in the engine log: **0**. Client exit 0 both requests. Judged bands: 2026-11-29 champion
566.7 tok/s / 253.85 s / warm 24.64 s; isolation leg 565.7-575.2 tok/s, 654-865 gen. This row is
inside both (read +0.8 % vs the champion control, wall -3.3 %; warm 21.8 s below the champion's
24.64 s, both gen-bound at 757 vs 795 tokens).

Memory [D]: peak RSS 37,056 MiB, min_avail 12,752 MiB, max_swap 4,445 MiB, VRAM card2 16,355 /
card3 16,240 / card4 415 MiB, nvidia0 7,801 MiB. Same envelope as the champion's rows
(36,959 / 12,875 / 4,483 / 16,357 / 16,359 in the 2026-11-29 fault-free row).

**Window note (honest):** the first row after the boot (`promo1`, 01:42:53) came back **warm**
(143,858 reused + 7, 25.7 s, 8 gen) because `run/prod-staged-fix-cache` still held the dec144k
session from earlier windows. That row is not a cold row and is not judged. The cache dir was moved
to `run/prod-staged-fix-cache.prepromo-20261130-014623`, an empty dir put in place, prod stopped and
re-booted (01:46:38-01:47:34), and `promo2` read the whole 143,865 tokens from zero. `promo1`'s
identity and record are kept under `records/promo1/` for the audit trail.

## Identity [M]

| item | value |
|---|---|
| engine sha256 | `36c450bc24facdb09c814513ee27607f5c9e5060142b77f72129fd2737e1d22b` |
| engine pid | 3,579,319 (boot 1, promo1) / **3,745,129** (boot 2, promo2, serving) |
| pin | `run/champion-pin-20261130-seam/` (real copy 47.9 MB, `SHA256`, `SHA256SUMS`, `README.md`, `ROLLBACK.txt`) |
| helper | `9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2` (symlink, unchanged) |
| config | `prod-config-champion-20261130-seam.json` `82fcee75c32fb1abb866d1b1bdfae002c46302e3e76936826538f609377eccd9` |
| config delta | **one line**: `exe` -> `run/champion-pin-20261130-seam/rpcw-hip/strata`; every other key byte-identical to `7dcb08f7…` |
| env triple | `STRATA_COLD_FILL=3`, `STRATA_POOL_READ_WINDOW=8`, `STRATA_RAM_BUDGET_MIB=36864` (read from /proc/<pid>/environ at the row) |
| helper fill | 7500 MiB -> 3,934 slots / 7.32 GiB, 41 MiB free of 7,842 (preflight line identical to the champion's) |
| read window / pool | `read_window=8`, `pool_bytes=34359738368` from the boot's own lines |
| health / probe | ok, context 262,144; probe `ready` (57 prompt / 28 gen) before and after the judged row |

## Provenance [S]

Worktree `/mnt/srcds/Strata-wt-helper-ipc`, branch `fixer/seam-only-20261130` @ `afb8a50553`, base
`0c6b2dde976d69175cdb5c1a986e9d833aa605c4` (the champion pin's source). `git diff 0c6b2dde97..HEAD
--stat`: ONE file, `src/program/generate.cpp`, 25 insertions / 2 deletions. The three hunks:
`STOP keep` (StdinShared flag + parse + per-request reset), the live_ok-gated continuation print,
READY advertises `keep`. Nothing touches prefill, GEMM, KV, experts or the sampling path.

The binary was built for the isolation leg in `build-seam-only` (ROCm 6.1.0 userspace, gfx906,
`--gcc-install-dir` + `-isystem /opt/rocm-6.1.0/include` workaround; ldd exact: hipblas.so.2 and
amdhip64.so.6 -> /opt/rocm-6.1.0/lib, rocblas.so.4 -> /home/srcds/rocm-gfx906-xnack/lib, 0 not found).
The pin is a byte copy of that binary, sha verified twice (`make_champion_pin_20261130_seam.sh`
refuses on mismatch, `sha256sum -c SHA256SUMS` clean, `/proc/<pid>/exe` at both boots).

## What this promotion does and does not prove

- **[S] It promotes the seam's code without promoting main's 1030-commit delta.** The rejection of
  the 2026-11-29 candidate was the delta, not the seam; both are now separated by a binary.
- **[U] The seam's wrap path is not exercised by the sanity row.** `STOP keep` requires the server
  to send it, which this server version does not; the mechanism is validated only on the forced-budget
  answer_room arm (bench/fault-va/out/answer-room-seam-leg-2026-11-29.md). The natural 144k wrap
  event remains unreproduced. What the row proves is that the seam code is inert for a plain
  completion: 8 isolation cold rows plus this judged row, 0 faults, reads in band.
- **[U] The residual #879 rate of this binary is not zero by proof**: 0 in 9 cold reads total
  (8 isolation + this row) against a 1-in-3 baseline on main+seam -> P = (2/3)^9 = 0.026. A second
  promotion-style window would tighten it if the operator wants more.

## Rollback statement [M]

One boot, no re-pin of any file:

```sh
./stop-all.sh          # separate invocation from the boot
STRATA_PROD_TREE=/mnt/srcds/Strata STRATA_PROD_WORK=/mnt/srcds/Strata/run/port0218-server \
STRATA_PROD_BIN=/mnt/srcds/Strata/run/champion-pin-20261129 \
STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261129.json \
STRATA_PROD_HELPER_FILL_MIB=7500 bash launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
```

That is the 2026-11-29 champion (sha 6bb8a506), verified serving at this window's start (pid
3,231,321, probe `ready`). Deep rollback: `run/champion-pin-20261128` +
`prod-config-champion-20261128.json`. Both pairs untouched; both carry their own SHA256SUMS.

The conversation cache dir at `run/prod-staged-fix-cache` was emptied for the judged cold row; the
pre-promotion contents are preserved at `run/prod-staged-fix-cache.prepromo-20261130-014623`
(parked sessions only, no tuple state).

## Artifacts

`bench/fault-va/out/seam-promotion-2026-11-30/`: `sanity_row_promotion.sh`, `repoint_champion_json.py`,
`records/promo2/` (the judged row with memory), `records/promo1/` (the accidental warm row),
`logs/promo2-dec144k.json`, `samples/promo2.jsonl`, `logs/promo2-dec144k-text.json`.
Pin: `run/champion-pin-20261130-seam/`. Config: `prod-config-champion-20261130-seam.json`.
Pointers: `CHAMPION.md` (new top section) and `CHAMPION.json` (repointed).
