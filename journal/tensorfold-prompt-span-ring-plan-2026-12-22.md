2026-12-22 TensorFold prompt span/ring planning (config header + config test only)

Scope: host-only planner in engine/include/strata/nemochonk/nc_dflash2_config.hpp; host coverage in engine/tests/nemochonk/test_dflash2_config.cpp. No runtime wiring, device code, weight files, GPU, prod, network, staging or commit.

Pinned reference: /mnt/srcds/land-nemochonk/tensorfold_pin/engines/vulkan_tf/src/nemochonk_dflash2_config.zig (global_window 16384, key_block 128, span/ring/maxSpan/maxKeyBlocks) and nemochonk_forward.zig:219-239 (prompt absorption keep window, chunk crossing, df.from floor).

Added constants: nc_dflash2_global_window = 16384, nc_dflash2_key_block = 128.

Added host structs/functions:
- Dflash2SpanRingPlan, Dflash2LayerSpanRing, dflash2_span_ring_plan()
  Accepts only supported schedule: block_size 16, sliding_window 4096, 5 layers, layer_types[0..3]=sliding_attention, layer_types[4]=full_attention; rejects other geometry/schedules and leaves output untouched on failure.
  Per layer: span = global ? 16384 : 4096; ring = alignForward(span+block,128); global[0..3]=false, global[4]=true.
  Pinned result: spans 4096,4096,4096,4096,16384; rings 4224,4224,4224,4224,16512; max_span 16384; keep_window 16400; max_key_blocks 130.
- Dflash2PromptChunkPlan, dflash2_prompt_chunk_plan()
  Validates initialized plan, positive rows, chunk within prompt.
  keep_from = prompt_len -| keep_window; absorb = (chunk_start+chunk_rows > keep_from) so a straddling chunk is absorbed in full.
  If absorb and chunk_start > draft_end: update_floor true and floor = max(draft_from, chunk_start); else floor = draft_from and update_floor false.

Artifact preserved: existing parser unchanged; published config and artifact test pass unchanged.

Verification:
- cmake --build /mnt/srcds/land-nemochonk/verify_st/build-cpu-check --target test_dflash2_config -j 2 -> built
- ctest --test-dir /mnt/srcds/land-nemochonk/verify_st/build-cpu-check -R '^test_dflash2_config$' --output-on-failure -> 1/1 passed
- Direct run: PASS 1/5..5/5, PASS: test_dflash2_config, exit 0; section 5 verified /mnt/srcds/ai/NemoChonk-Nano-95B-A7B-DFlash2 header (81 tensors, 1843440128 bytes), weight bytes not read.

Not verified: GPU/device runtime behavior (out of scope), no staging/commit.

2026-12-22 follow-up after explorer review ses_d630761c3ffeMd0uEsjzJeTytc
- test_dflash2_config.cpp: replaced misleading 'Verbatim config.json' fixture comment with published-config fixture comment noting unread fields (e.g. attention_dropout) are ignored. Local artifact /mnt/srcds/ai/NemoChonk-Nano-95B-A7B-DFlash2/config.json matches fixture except trailing newline; it also contains attention_dropout.
- nc_dflash2_config.hpp: dflash2_prompt_chunk_plan() comment now documents that plan input must be produced by dflash2_span_ring_plan() and is trusted; removed redundant plan field revalidation; removed uninitialized-plan test.
- Checks: cmake --build .../verify_st/build-cpu-check --target test_dflash2_config -> built; ctest -R '^test_dflash2_config$' -> 1/1 passed; direct run PASS 1/5..5/5 exit 0.
- No GPU/prod/network/staging; no weight-file edits.

2026-12-22 follow-up 2 (default-plan absorption skip)
- Restored nonpositive layers/block_size/key_block/keep_window guard in dflash2_prompt_chunk_plan() with fail-closed error 'span/ring plan is not initialized'; comment retains builder precondition and documents the guard.
- Restored uninitialized-plan rejection test and added negative keep_window rejection test.
- Checks: cmake --build /mnt/srcds/land-nemochonk/verify_st/build-cpu-check --target test_dflash2_config -j 2 -> built; ctest --test-dir /mnt/srcds/land-nemochonk/verify_st/build-cpu-check -R '^test_dflash2_config$' --output-on-failure -> 1/1 passed; direct run PASS 1/5..5/5 exit 0.
- No GPU/prod/network/staging.
