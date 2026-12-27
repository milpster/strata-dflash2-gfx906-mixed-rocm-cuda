2026-12-22 DFlash2 linear-mode runtime buffer plan (host header + host test only)

Scope: host-only (CUDA-free) sizing/ownership plan in engine/include/strata/nemochonk/nc_dflash2_buffers.hpp; host coverage in engine/tests/nemochonk/test_dflash2_buffers.cpp; test registered in engine/CMakeLists.txt and engine/src/nemochonk/pack/CMakeLists.txt. No GPU allocation, runtime wiring, device/config/loader/draft source change, weight files, network, prod, staging or commit.

Pinned reference: /mnt/srcds/land-nemochonk/tensorfold_pin/engines/vulkan_tf/src/nemochonk_dflash2.zig:81-210 init allocations, absorbChunk, encodeBlock; nemochonk_dflash2_config.zig span/ring/key-block helpers; nemochonk_dflash2_decode.zig linear vs tree path; merged nc_dflash2_config.hpp span/ring plan (reused, not duplicated), nc_dflash2_taps.hpp, nc_dflash2_draft.hpp device alignment/call contract, nc_dflash2_weights.hpp head/scratch contract.

Added API: Dflash2BufferEntry/Dflash2BufferPlan/Dflash2BufferPlanOptions, Dflash2BufferCategory (KvRing, TapCapture, Absorb, DraftScratch, Head, Selector, HostState), Dflash2BufferOwnership (DraftDevice, DraftHostMapped, TargetTapRing), Dflash2BufferLifetime (DraftObject, TargetObject), dflash2_buffer_plan(), dflash2_absorb_batch_count().
Geometry: published single-GPU linear mode only; reuses dflash2_span_ring_plan() for per-layer rings. Rejects tree_mode, kv_snapshots, use_shortlist, zero/unspecified max_tap_rows, and unsupported config geometry fail-closed leaving output plan untouched. All products and running totals overflow-checked.

Pinned published numbers (config H=3072, ffn=12288, heads=24, kv_heads=8, hd=128, layers=5, vocab=262144, rank=256, top=32, block=16, slots=15, max_blocks=130, ABSORB_MAX=256; max_tap_rows must be supplied explicitly as the actual target max_chunk, no default; published test uses 1024):
- rings: sliding 4224x4 and full 16512; each K/V sliding 8,650,752 B, full 33,816,576 B; total rings 136,839,168 B.
- target-borrowed taps_buf 31,457,280 B; draft device 181,634,304 B; draft host-mapped (ids/seq/probs) 188 B; plan total 213,091,772 B.
- absorb workspaces: fcx 1,572,864 B, hctx 1,572,864 B, kv_abs 5,242,880 B; batch count ceil(rows/256).
- scratch/selector/head: resid 196,608; x/xc/attn/y 98,304 each; dyn 49,152; qkv 163,840; q 98,304; pm/pl 199,680 each; po 25,559,040 (16-byte min); gu 786,432; act 393,216; logits 7,864,320; hid 7,680; pval/pid 245,760 each; tval/tid 1,920 each.
- excluded tree-only buffers: tap_gather 491,520 B, gather_idx 64 B, tree_parents 64 B; snapshot storage excluded; target head projection K-quant scratch and other target model buffers remain outside this plan.
- alignment: device allocations 256 B, host-mapped 4 B; min access alignment recorded per consuming primitive (po 16, resid/pm/pl/selector F32/u32 4, BF16 block/conv/attend 8, prep/selector BF16 2, taps_buf conservative 8).

Verification:
- cmake --build /mnt/srcds/land-nemochonk/verify_st/build-cpu-check --target test_dflash2_buffers -j 2 -> built exit 0
- ctest --test-dir /mnt/srcds/land-nemochonk/verify_st/build-cpu-check -R '^test_dflash2_buffers$' --output-on-failure -> 1/1 passed
- Direct run: PASS 1/4..4/4, PASS: test_dflash2_buffers, exit 0.

Not verified: GPU/device runtime behavior, actual allocations/wiring, tree-mode or snapshot support, five-draft verify integration (all out of scope). No staging/commit.

2026-12-22 follow-up after explorer ses_d630761c3ffeMd0uEsjzJeTytc review (explicit target max_chunk)
- Removed nc_dflash2_linear_default_tap_rows; Dflash2BufferPlanOptions.max_tap_rows now defaults to 0 and dflash2_buffer_plan() rejects zero with 'max_tap_rows must be the target's explicit max_chunk() row capacity (got 0)'. Callers must pass the engine's actual target max_chunk (Tmax; observed 256/1024/2048/4096).
- Documented borrowed tap accounting: taps_buf is target-owned and borrowed, counted once in target_borrowed_bytes and total_bytes, never in draft_owned_device_bytes or draft_owned_host_bytes; total_bytes = draft_owned_device_bytes + draft_owned_host_bytes + target_borrowed_bytes; callers projecting target+draft VRAM must not add the target tap allocation twice.
- test_dflash2_buffers.cpp: published case passes explicit max_tap_rows=1024; zero default and explicit zero rejected without modifying output; new test covers actual engine max_chunk 256/1024/2048/4096 with borrowed bytes 7,864,320 / 31,457,280 / 62,914,560 / 125,829,120, batches 1/4/8/16, and totals 189,498,812 / 213,091,772 / 244,549,052 / 307,463,612; no draft-owned double counting.
- Checks: cmake --build /mnt/srcds/land-nemochonk/verify_st/build-cpu-check --target test_dflash2_buffers -j 2 exit 0; ctest --test-dir /mnt/srcds/land-nemochonk/verify_st/build-cpu-check -R '^test_dflash2_buffers$' --output-on-failure 1/1 passed; direct run PASS 1/4..4/4 exit 0.
- No engine wiring, allocation, GPU/runtime, network, prod, staging or commit.
