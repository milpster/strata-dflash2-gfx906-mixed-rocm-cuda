2026-12-23 DFlash2 head projection chunk plan (host header + host test only)

Scope: plan only; no CUDA types, GPU/device/engine wiring, allocations, launches, loader/config/draft source changes, weight files, or linear head implementation.

Files:
- engine/include/strata/nemochonk/nc_dflash2_head_plan.hpp (new)
- engine/tests/nemochonk/test_dflash2_head_plan.cpp (new)
- engine/CMakeLists.txt (register test_dflash2_head_plan)
- engine/src/nemochonk/pack/CMakeLists.txt (register test_dflash2_head_plan)

Plan behavior:
- Reuses dflash2_head_projection_contract() and dflash2_head_projection_call_ok() from nc_dflash2_weights.hpp; no duplicated validation or head implementation.
- Plans 1..15 rows in contiguous <=6-row chunks from input row start 1 (pinned x_draft = x.view(h*2)); 15 rows => 6+6+3.
- Options require input and output buffers present and 16-byte aligned, input_row_capacity >= 1+rows, output_row_capacity >= rows; rejects rows outside 1..15.
- Computes overflow-checked element offsets, end element offsets, and BF16 byte offsets from full activation/logits base offsets; rejects before mutating output plan.
- Reports K-quant activation scratch requirement (K=3072 -> 23040 B for 6 rows); other head kinds report 0.
- Excludes tree mode, KV snapshots, shortlist handling and five-draft verification integration.

Focused validation:
- cmake -S /mnt/srcds/land-nemochonk/merge/engine -B /mnt/srcds/land-nemochonk/verify_st/build-cpu-check && cmake --build ... --target test_dflash2_head_plan -j 4: exit 0.
- /mnt/srcds/land-nemochonk/verify_st/build-cpu-check/test_dflash2_head_plan: exit 0, PASS 1/5..5/5.
- ctest --test-dir /mnt/srcds/land-nemochonk/verify_st/build-cpu-check -R '^test_dflash2_head_plan$' --output-on-failure: exit 0, 1/1 passed.

Skips: pack CMake target not built (STRATA_BUILD_NEMOCHONK_PACK=OFF in CPU build dir); no GPU runtime, prod, network, staging, or commit.

Follow-up 2026-12-23 (explorer ses_d62c1de0bffeMVlK9J1HDt6isQ review):
- Header now enforces 16-byte effective alignment for every input and output chunk (chunk byte offset % 16 == 0 from the declared 16-byte-aligned buffer bases), rejecting nonzero base element offsets that misalign any chunk; base-pointer alignment booleans remain required.
- Header wording now explicitly states hproj projection on the same 15-row x_draft is out of scope and makes the row GEMV/scratch runtime statement conditional on a runtime wrapper executing chunks (plan only, no runtime claim).
- Tests: added PASS 5/6 accepting nonzero 16-byte-aligned base offsets and rejecting input/output base misalignment plus later output chunk misalignment (odd vocab synthetic contract-valid case); renamed overflow labels to "input end byte overflow (high base)" and "output end byte overflow (high base)" matching actual check points; existing accepting base-offset case updated to aligned offsets.
- Focused checks: cmake --build ... --target test_dflash2_head_plan -j 4 exit 0; direct test exit 0 PASS 1/6..6/6; ctest -R '^test_dflash2_head_plan$' exit 0 1/1 passed.
- Skips unchanged: pack target not built (STRATA_BUILD_NEMOCHONK_PACK=OFF); no GPU/prod/network/staging/commit.
