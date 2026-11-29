# Helper fill budget: the startup-buffer double count (2026-11-21)

Branch `helper-ipc-diet`, base `9358921670`. Code and build only — no boot, no GPU serving, nothing
on `:8009`/`:8019`, no push.

## What was wrong

`serve_fill`'s preflight (`tools/mixed_gpu/sidecar/helper_main.cpp`) computed

    budget = cudaMemGetInfo.free - reserve_mib - hp.scratch_bytes - hp.buffers_bytes - 16 MiB

but every one of those buffers is allocated in `main` BEFORE the socket is bound and therefore
before any `kFill` runs (`d_scratch`, `d_q8`, `d_out`, the prompt tier, the drafter, the tap
staging). `cudaMemGetInfo` was already net of them, so the budget subtracted them a second time.

Measured (prod preflight, 2026-11-21, engine `5a699be1`, helper `553f3bf4`):

    fill preflight: device free 7516 MiB of 7842 MiB, budget 7264.0 MiB (reserve 64 MiB,
      scratch 672000 B, buffers 180098776 B), slots cap 4600, fill-mib cap 7400
    filled 3785 slots (7.09 GiB) ...
    fill stopped: budget; device free now 250 MiB of 7842 MiB

`250 MiB leftover = reserve 64 + buffers 172.4 + scratch 0.64 + headroom 16`.

Second wrinkle: part of `buffers_bytes` is `cudaHostAlloc` pinned HOST memory (`d_out`, `d_meta`,
`h_meta_p`, `d_out_p`, `h_taps`) that never occupied device VRAM at all.

## What can still allocate device memory after the probe

Checked the whole fill path, not only the expression:

| candidate | finding |
| --- | --- |
| `ExpertCache::open_sized` | the only `cudaMalloc` in the path; allocates exactly the summed slot strides the budget spends. Intended. |
| `fill_slot_blocking` | copies into slots that already exist; the HIP staging ring is pinned host memory (`ensure_blocking_staging`), CUDA path does a plain `cudaMemcpy`. |
| prompt tier / window tier (lazily created) | none — `d_q8_p`, `d_out_p`, `d_scratch_p` are allocated in `main` before the bind. |
| drafter (`--dflash`) | weights, session arena, pools uploaded before the bind; only its kernel MODULE loads late, at the first kDraft. |
| CUDA graphs | none captured anywhere in the helper. |
| relief buffers | none exist in the helper or in `ExpertCache`. |
| kernel workspaces | `native_moe.cu` and the native expert kernels allocate nothing. |

Two late items remain, both module code: the fill's own first grouped launch (the warmup after the
arena is filled) and, with `--dflash`, the drafter's kernels at the first kDraft. They were paid out
of the 16 MiB context headroom before this change and still are; no measurement isolates them on
this box, so nothing invented was added for them — `fill_budget_bytes` takes a `late_bytes`
argument (0 today) so a measured figure can be passed in later.

## What governs the budget now

`strata::core::expert_helper::fill_budget_bytes(free_bytes, reserve_mib, late_bytes)` in
`include/strata/core/expert_helper_reserve.hpp`:

    budget = free - reserve*1 MiB - late_bytes - 16 MiB        (saturating; negative inputs read as 0)

Reserve stays (operator guarantee via `clamp_reserve_mib` — its floor became 0 the same day, see the
follow-up below), 16 MiB headroom stays.

## Numbers

Same card state (free 7516 MiB, reserve 64, scratch 672000 B, buffers 180098776 B):

| | value |
| --- | --- |
| old budget | 7,616,440,360 B = 7,263.6 MiB (printed 7264.2 with the measured free of 7516.6 MiB) |
| new budget | 7,797,211,136 B = **7,436.0 MiB** (7,436.6 at the exact measured free) |
| difference | 180,770,776 B = 172.40 MiB |
| fill slots (avg stride 7,264.2/3,785 = 1.9192 MiB) | ~3,874, i.e. +~89 slots |
| leftover after fill | 80 MiB (reserve 64 + headroom 16) + the partial slot |

The 4,100-slot expectation does not follow: 4,100 x 1.92 MiB = 7,872 MiB, more than the whole
7,516 MiB the card had free. Also note the measured run's `--fill-mib 7400` cap is BELOW the new
budget (7,436 MiB) — with that cap unchanged the fill stops at `fill-mib 7400`, i.e. ~3,855 slots
(`+~70`), and the cap has to be raised or unset to spend the new budget in full.

## Validation

* `tests/core/expert_helper_reserve_test.cpp` extended (the rule, the measured card state, the
  double-count difference, late-once, reserve floor, saturation): passes, CPU only.
* `strata-expert-helper` built with `STRATA_BUILD_EXPERT_HELPER=ON` in a copy of the worktree's CUDA
  tree (`build-mixed-gpu/helper-ipc-budget`, Release, `CMAKE_CUDA_ARCHITECTURES=86`), no warnings
  from the change. The binary is not bit-reproducible across rebuilds (nvcc), so its sha256
  identifies one build, not the source — the commit does.

## Follow-up the same day: the reserve floor is 0 (`--reserve-mib 0` means 0)

The launcher already asks the helper for `--reserve-mib 0` on the dedicated RTX 3080 Laptop, but
`clamp_reserve_mib` raised it to a silent 64 MiB.  `kReserveFloorMiB` is now 0, so the clamp range is
`[0, 4096]` (the 4096 ceiling is unchanged) and an explicit 0 is honoured literally.

What protects the card instead is the 16 MiB context headroom (`kFillContextHeadroomBytes`, unchanged,
as is `fill_budget_bytes`).  That headroom is now the ONLY slack between a full fill and a card with
nothing spare: a late CUDA module load (the fill's own first grouped launch) has no reserve of its own
and can fail.  That is the trade the operator accepted on a card dedicated to the helper; the header,
the `--help` text and the startup warning all say it out loud.

The startup warning was rewritten for the new rule: below the 256 MiB recommendation it prints one
`expert-helper:` line naming the reserve, the 16 MiB headroom it will keep, and that at 0 the headroom
is the only slack; a value the clamp actually moved still gets its own `expert-helper:` clamp line
(with `parse()` rejecting negatives, today only the 4096 ceiling can bind).

Numbers for the card state measured today (helper preflight: device free 7,516 MiB of 7,842 MiB,
`--fill-mib` cap removed, reserve honoured at 0):

| | value |
| --- | --- |
| budget | 7,516 − 0 − 16 = **7,500 MiB** (7,864,320,000 B) |
| slots at the measured 1.9166 MiB stride (7,400 MiB / 3,861 slots) | **3,913** (3,914 would need 7,501.58 MiB) |
| device free after the fill | **≈16.3 MiB** (the 16 MiB headroom + the 0.34 MiB the next slot did not fit) |

Validation: `expert_helper_reserve_test` all checks passed (clamp 0→0, −5→0, 1→1, 4096→4096,
99999→4096; `fill_budget_bytes(7516 MiB, 0, 0) == 7500 MiB`), `expert_helper_candidates_test` PASS
with 0 failures, helper rebuilt in `build-mixed-gpu/helper-ipc-budget` (sha256
`bfa33ee3aadd8b32ecb3d99b0051a49321f0a15ba6c964eb90820e00dac9bc7d`, one build, not reproducible).
No boot and no GPU work on this box, so none of the three numbers above is measured at serve time yet.
