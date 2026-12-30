NemoChonk DSA indexer and sparse attention, step 0 (stage timer), D1 (tiled scorer) and D3 (MQA double buffer)
2026-12-30. Branch nemochonk-merge, HEAD 84d8e9b0f7. Implementation lane for the approved plan
journal/nemochonk_dsa_indexer_attention_implementation_plan_20261229.md (rev 5).
No boot, no GPU, no 8009/8010 contact. No commit. Validation: HIP compile check only.
Two passes. The first landed step 0 and D1 (WHAT LANDED below). The second closed three Oracle defects:
the test name filter and the D1 parity gate, the [nc-dsa]/[nc-wy]/[nc-probe] slice pass, and D3 itself.
Each one is written out under DEFECT FIXES near the end; the first pass's text is left as it was written.

WHAT LANDED
step 0  timer, all default-off. Level 2 = STRATA_NC_STREAM_STATS >= 2, parser untouched (nc_stream_stats_level
        already clamps an integer to 3 and accepts ">=3"). Two pairs per DSA block, one per GDP block, sized from
        the card's own placement (2*dsa + 1*gdp), created only at level >= 2 with timing enabled, destroyed in
        GpuCtx::free_all. Read out at the existing per-card chunk-end drain, which already sits inside both chunk
        loops (nc_engine.cu chunk-major and super-chunk), so a multi-chunk request keeps every chunk. Pairs are
        cleared after each read.
        pair A idx_ms: opens on the line after the indexer branch's query prep, closes after the 32-row tile loop;
                recorded only when the branch runs, so a dense layer has no pair A and prints idx_ms=n/a.
        pair B mqa_ms: opens on a new line immediately before the MQA call, closes immediately after, with or
                without the indexer.
        WY pair: opens before the WY/fallback decision and closes only when the prefill returned true, so a true
                use_wy whose prefill fails is dropped unread (dsawy_cancel) and the recurrence is counted nowhere.
        Lines: [nc-dsa] kind=DSA card= layer= rows= mi= mk= sparse= idx_ms= mqa_ms=
               [nc-wy]  kind=WY  card= layer= rows= wy_ms=
               [nc-probe] kind=TILECALL card= block= calls= mean_ms= max_ms= read_ms=   (STRATA_NC_DSA_PROBE only)
        [nc-stream] line and every existing field/order/precision untouched. [nc-trunk] keeps drain_ms, so the
        plan's [nc-prof] drain line is NOT added (plan 2.4: drop it rather than report drain_ms twice).
        Also: T > 1 gate on every new record, so decode records nothing.

D1      tiled scorer, default off behind STRATA_NC_DSA_TILE=1. k_dsa_indexer_scores_tile<4,32> added after the vec
        kernel (which stays the reference and the default); 256 threads, sub-group g = (row g&3, key octet g>>2),
        16 lanes x 8 bf16 dims per key. LDS s_kv[32][17] + s_qv[4][4][17] uint4 + s_w[4][4] = 13120 B,
        __launch_bounds__(256, 4). Load predicate block-wide (kj < max_kv, zero-fill outside), per-row masking at
        compute via a zeroed weight, store tests t < T && kj <= q_pos. Arithmetic textually identical to the vec
        kernel: same 8 dims per lane, same product-sum, same XOR 8/4/2/1, same head-order fmaf(s_w, relu(dot),
        total). Dispatch: HIP only, requires idx_dim==128 && idx_heads==4 && T>=4, grid ((max_kv+31)/32,
        (T+3)/4). nc_dsa_indexer_topk gained a trailing defaulted force_tile=false that ORs into the env check, so
        a parity test can drive both kernels in one process; the engine never passes it.

SKIPPED (as instructed)
D2 multi-block top-K determinism: parked. Not touched.
D4 fused score+histogram, D6 packed dot / int8: parked / rejected. Not touched.
D5 WY batching: measure only; no WY arithmetic change, no NCX_WY_PROF change.

FILES CHANGED
engine/src/nemochonk/nc_kernels.cu   kernel + env flag + dispatch
engine/src/nemochonk/nc_kernels.cuh  one trailing defaulted parameter on nc_dsa_indexer_topk
engine/src/nemochonk/nc_engine.cu    GpuCtx pairs and probe ring, drain read-out, mixer hooks, call sites
engine/src/nemochonk/nc_unit_test.cpp  was NOT touched in the first pass; the name filter and the D1 parity gate landed in the second pass, see DEFECT FIXES below

DIFF STAT (whole file, includes the concurrent lanes' lines that were already in the tree)
nc_engine.cu 1264 +, -74        nc_kernels.cu 291 +, -20        nc_kernels.cuh 22 +, -3
Of the nc_engine.cu total, 73 added lines are this landing (dsawy / nc-dsa / nc-wy / nc-probe / probe ring);
nc_kernels.cu and nc_kernels.cuh hold 6 added lines of this landing.

COMPILE CHECK
run/compile_check_nc_engine_gfx906.sh engine/src/nemochonk/nc_kernels.cu engine/src/nemochonk/nc_engine.cu
exit 0, 0 errors, gfx906, ROCm 6.1.0 userspace, gcc-15 pin. No new warning from any line this landing adds; the
558 remaining warnings are pre-existing in nc_mmproj.hpp, nc_kernels.cu and nc_engine.cu (ignoring nodiscard
results on cudaMemsetAsync/cudaSetDevice and sign-compare), 486 of them in those two files. Raw logs:
run/compile_out_dsa.txt, run/compile_out_dsa2.txt, run/compile_out_dsa3.txt, run/compile_out_dsa4.txt.
Not run: the unit test, the parity test, any leg, any boot. Default-path byte identity was checked by reading the
diff, not measured.

OVERLAPS WITH OTHER LANES
nc_engine.cu and nc_kernels.cu carry uncommitted work from three other lanes (decode D2, wider MXFP4 step 1,
gpu_sync). None of it was reverted or reformatted. This landing touches: nc_stream_stats_level's neighbours only
by adding one new parser function (nc_dsa_probe_block); print_stage_stats' per-card body (the pairs read-out is
inserted inside the existing card loop, before the trunk span read, and the trunk/moe code is unchanged);
GpuCtx's stage-timer member block and free_all; run_dsa_mixer and run_gdp_mixer signatures (one trailing defaulted
int layer = -1) and four call sites; the load-time stage-timer allocation block; the comment above the chunk-major
drain call. No line of the decode D2, wider MXFP4 or gpu_sync work is modified. nc_kernels.cuh's diff also shows
that lane's nc_kquant_linear_f16_prompt_arm declaration and the partials parameters; this landing only appends to
nc_dsa_indexer_topk's own declaration.

DEVIATIONS FROM THE PLAN
1. [nc-prof] DRAIN line not added. The plan's own 2.4 says to drop it when [nc-trunk] already prints drain_ms,
   which it does. Consequence: the per-chunk pair count the plan wanted on that line is not printed; a missing
   [nc-dsa]/[nc-wy] line is the visible symptom instead.
2. The chunk= index is therefore not printed either.
3. Probe ring gives ONE number per call, not a score/selection split. Splitting needs a pair inside
   nc_dsa_indexer_topk, which is a parameter change to that function; the plan lists this as its honest option
   (ii). Ring sizing followed the plan's arithmetic, not option (ii)'s 256 pairs: T/IDX_TILE calls per layer per
   chunk x 2 pairs = 512 pairs at 8k and 1024 at 16k, from the load-time Tmax, capped at 4096 pairs.
4. Probe address is the GLOBAL block number (plan 6.1), not dsa_idx, because that is what the env variable is
   documented to name.
5. The tile scorer is HIP-only (plan 3.2's second option is the CUDA-visible one; this landing takes the first:
   #if defined(STRATA_USE_HIP) around the dispatch). No CUDA default can change.
6. MTP head gets no pairs (it runs run_dsa_mixer with layer = -1 and dsawy_find rejects negative layers).
7. The plan's expected [nc-dsa] count is "8 per chunk, 4 per card". This landing prints ONE line per DSA block, not
   two: pair A and pair B share the block's line, with idx_ms=n/a when the indexer did not run. Field content is
   the plan's; the line count is half of what section 10 block A expects.

OPEN ISSUES
a. Block A's gate "8 [nc-dsa] lines per chunk" will read 8 lines total (one per DSA block) but each is a combined
   idx+mqa line, so the gate's wording must be read as 8 lines, not 16.
b. CLOSED in the second pass. Name filter landed, and both gates exist: test_dsa_indexer_tile_parity and
   test_mqa_double_buffer_parity. They are READY TO RUN on gfx906, not run here. See DEFECT FIXES.
c. Blocker A (test_dsa_radix_topk_and_mqa printing bad=2048) is still untouched; no gate can rest on that test,
   and neither new gate does - both call the kernels directly and compare their outputs.
d. The tiled kernel's bank-conflict reasoning is static only. --save-temps was not run, so the 4-blocks-per-CU
   claim and the pad 136 are unverified on this box. Unchanged by the second pass.
e. CLOSED as a harness gap, still unmeasured: the comparison that would prove "intended exact" now exists, but
   has not been executed (no GPU in this lane). Until a run happens, the claim remains a reading of the source.
f. CLOSED. Those tails are exactly the parameter set of test_dsa_indexer_tile_parity: T = 4, 5, 31, 32 crossed
   with kv = 2049, 8191, 32769.

DEFECT FIXES, 2026-12-30 (second pass, three Oracle defects closed)

D1  Name filter and the D1 parity gate now exist, so gate C can run.
    nc_unit_test.cpp
      - main() takes argv and a name filter (plan 9.2 blocker B). A bare argument runs every test whose name
        CONTAINS it, so "dsa" runs the DSA family and "dsa_indexer_tile_parity" runs exactly one; no argument
        runs all of them, exactly as before. Zero matches exits 2 with NO TEST MATCHED FILTER, so a typo can
        never read as a pass. This is what gets a DSA test past the pre-existing rocBLAS abort at the old
        test_fp8_block32_linear call, which is why blocker B blocked the gate at all.
      - test_dsa_indexer_tile_parity: the plan's 9.2 gate. T = 4, 5, 31, 32 x kv = 2049, 8191, 32769 (the plan's
        11 risk-table tails), H=4, D=128, fixed seeds. Calls nc_dsa_indexer_topk twice into separate score
        buffers, force_tile false then true, and compares: full score-tile sha256 (a small self-contained
        FIPS 180-4 in the test file, so nothing links a new library), the top-K index SET per row, and that
        every column past a row's own limit stays exactly 0.0 in both buffers. HIP-only test (the tiled scorer
        is HIP-only, plan 3.2 option 1) and it prints a skip line instead of failing on CUDA.
      - test_mqa_double_buffer_parity: the plan's 9.3 gate for D3, d_dsa_o byte compare, cases kv = 8, 9, 15,
        16, 31, 256, 2049 dense and kv = 64 / topk 64, kv = 2048 / topk 2048 sparse. The dense cases are the
        ones that bite: kv_len = pos_start + t + 1 is not a multiple of 8, which is the partial-next-tile and
        out-of-bounds-read case of plan 4.1(a).
    Both gates assert that the two calls took DIFFERENT paths, not just that the outputs agree (plan 9.2's last
    paragraph): nc_dsa_indexer_topk grew a trailing defaulted int* scores_kernel_out (NcDsaScoresKernel {VEC, TILE,
    TC}) and nc_mqa_attention grew int* mqa_kernel_out (NcMqaKernel). The engine never passes either. Without them a
    bug that routes both calls to the same kernel - precisely blocker C's failure in a new costume - reads as a pass.
    This was not a hypothetical: the MQA gate's first version did exactly that, see D3 PARITY TEST DEFECT below.
    NOT RUN: both gates need gfx906 hardware. Nothing was booted and no GPU was touched, so gate C is READY,
    not PASSED. Static check stands: identical 8-element order, identical XOR 8/4/2/1, identical head-order fmaf.

D2  Slice pass for [nc-dsa], [nc-wy], [nc-probe] added (plan 2.4).
    out/nemochonk_window_20261230_w3_prefill_measured_wave/slice_stream_stats.py
    out/nemochonk_window_20261230_w3_prefill_measured_wave/slice_leg_stats_w3.py
      - both now select the three prefixes plus [nc-prof]/[nc-stage]/[nc-span], write one parsed row each
        (dsa / wy lines with card, layer, rows, mi, mk, sparse, idx_ms, mqa_ms and wy_ms), keep the verbatim
        line, and print the counts on stdout and on the "leg=" header.
      - the parsed kind is taken with an unanchored kind= regex: the existing anchored
        ([A-Za-z_][A-Za-z0-9_]*)= pattern cannot match a key that follows a space inside the brackets, so the
        first version printed kind=None. Caught on a fixture, fixed, re-verified.
      - verified on a fixture (run/dsa_slice_fixture.log) that carries one line of each prefix: both scripts
        report dsa=1 wy=1 probe=1 and write kind=DSA / kind=WY. Verified on a real W3 leg slice
        (leg_f3_on_16k_a) that a log with no such lines reports dsa=0 wy=0 without error.
      - no existing field, order or line of the [nc-stream] output changed.
    tools/slice_stream_stats.py does NOT exist in this tree (only out/..._w2/slice_stream_stats.py, the W2 copy
    the plan inherits, and the two W3 scripts). Nothing was created under tools/: a fourth copy would be the
    redundant tooling rule 62 forbids.

D3  Landed, default off, both halves, behind their own gates.
    nc_kernels.cu  k_mqa_attn_mqa16_db<KV, IDX_LDS>, the plan's order exactly:
        prologue loads tile 0 into buffer 0 with one __syncthreads();
        per iteration (1) the next tile's bytes go to REGISTERS under ld_tk < cnt_next, where
        cnt_next = min(8, i1 - (base + 8)) clamped at 0, (2) the current tile is computed from buffer n&1 with
        the single-buffered kernel's key loop copied statement for statement, (3) those registers are stored
        into buffer 1-(n&1), (4) exactly one __syncthreads().
      The single-buffered kernel is untouched and stays the default; both k_mqa_attn_mqa16 and its _db sibling
      exist, so the released path is byte-identical with the switch unset (rule 12).
      LDS, counted for BF16 at head_dim 256 (8 keys x 32 uint4 x 16 B = 4 KiB per K or V tile, so 8 KiB for
      K+V single-buffered, which is exactly plan 4.1(a)'s "8 KiB"): the double buffer is 2 x 8 = 16 KiB, and the
      IDX_LDS instantiation adds topk 2048 int32 = 8 KiB, i.e. 24 KiB. __launch_bounds__(512, 2) is unchanged
      and the plan's own arithmetic holds: 2 CTAs x 24 KiB = 48 KiB of the 64 KiB per CU, so the (b) arm keeps
      both resident CTAs. This is arithmetic, not measurement - the plan still asks for a --save-temps
      VGPR/LDS check, which this pass did not run.
    Env gates, both read once into a static const like every other STRATA_NC_* switch, both default off:
        STRATA_NC_DSA_MQA_DB=1        D3(a), the double buffer
        STRATA_NC_DSA_MQA_IDX_LDS=1   D3(b), the index row in LDS; ignored unless (a) is on
      Two switches and not one because plan 4.1(b) makes (b) conditional on the timer: with a single switch the
      second arm could not be measured apart from the first.
      Scope taken: head_dim == 256, n_heads % 16 == 0, kv_type BF16, T > 1. Every other shape keeps the existing
      kernel, so the switch cannot change a path it was not written for. Two notes on that scope:
        - out_act_q8 is deliberately NOT a condition. The fused Q8_1 epilogue runs in k_mqa_attn_merge, which both
          paths share unchanged, so it is byte-identical either way; excluding it would have left the decode-shaped
          sparse case untested for no gain.
        - T > 1 keeps single-token decode on today's kernel. D3 is a prefill latency change (plan 4.1), decode is
          out of scope and unmeasured here, and a decode arm can change its kernel only by an explicit decision.
      (b) additionally requires sparse_idx != null, topk > 0 and topk <= 2048, which is the staged size; above
      that the row is read per key as today and nothing truncates.
    Exactness: no fmaf, exp, comparison or index order changed; the online-softmax chain is the same source in
    the same order, so d_dsa_o is bit-identical by construction and the byte compare is the gate that proves it.
    The cnt_next predicate protects the GLOBAL READ (a loader past cnt_next would fetch outside the row's own
    key count), not the sum: the prefetched slot is never consumed because the compute loop runs tk < cnt.
    The guarded prologue (i1 > i0) exists because an empty chunk would otherwise read buffer 0 before it was
    written; the single-buffered kernel's loop body simply never ran in that case.

D3 PARITY TEST DEFECT AND ITS FIX (Oracle second-pass review, found after the pass above was written)
    What was wrong. test_mqa_double_buffer_parity called nc_mqa_attention with T = 1 and pos_start = kv_n - 1, but
    the D3 dispatch predicate requires T > 1 (nc_kernels.cu:4043-4044). So the force_db = true call fell through to
    the single-buffered k_mqa_attn_mqa16 as well: both calls ran the SAME kernel, byte_diff was trivially 0, and the
    test passed without ever executing k_mqa_attn_mqa16_db. The env guard that was in place covered only the case
    where STRATA_NC_DSA_MQA_DB was already set, not the T == 1 no-op. This is the same failure class as the plan's
    blocker C - a comparison that cannot fail - and it is exactly what the plan's 9.2 last paragraph warns about.
    Why it slipped: the T > 1 gate was added to the dispatch late, to keep single-token decode on today's kernel, and
    the test's T = 1 was written before that. A test whose inputs violate a dispatch guard is not covered by any
    amount of output comparison.

    The fix, three parts, so it cannot recur silently:
      1. T > 1 in every case, and T is now part of the case table instead of a constant 1: kv 8/9/15/16 at T = 2,
         kv 31 at T = 3, kv 256 at T = 5, kv 2049 at T = 8 (dense), kv 64 / topk 64 at T = 4 and kv 2048 / topk 2048
         at T = 8 (sparse), plus kv 1024 at T = 32 dense and kv 2048 / topk 2048 at T = 32 sparse. pos_start = kv - T,
         so each row still ends at kv - 1 and the tail shapes the plan asks for are kept.
      2. The two T = 32 rows are not padding: with T <= 8 the split rule gives n_splits = 32, and only T > 16 reaches
         n_splits = 1, which is the single-split shape a real prefill takes. Without them the test would compare the
         multi-split path only.
      3. nc_mqa_attention grew a trailing defaulted int* mqa_kernel_out (enum NcMqaKernel: TILED_TC, MQA16,
         MQA16_DB, MQA16_DB_IDX, SPLIT, and -1 for "nothing reported"), the same shape scores_kernel_out has on the
         scorer. The test passes it for both calls and FAILS unless the reference call ran a single-buffered kernel
         AND the force_db call ran MQA16_DB or MQA16_DB_IDX. Every case prints kernels=<ref>/<db>, so a log states
         which kernels ran. A T == 1 regression, or a dispatch that ignores force_db, now fails with an explicit
         "the double-buffered kernel did not run" line instead of a green byte compare.
      The engine never passes mqa_kernel_out; its one call site (nc_engine.cu:3288) is unchanged, and the defaulted
      parameter keeps it compiling, rechecked through ncx_main.cu as well.

    Rechecked after the fix
      sh run/compile_check_nc_engine_gfx906.sh engine/src/nemochonk/nc_kernels.cu engine/src/nemochonk/nc_unit_test.cpp
      exit 0, 0 errors (run/compile_out_dsa_d3_tfix2.txt); ncx_main.cu (the other caller) exit 0, 0 errors
      (run/compile_out_dsa_d3_ncx2.txt). No new warning class: the added lines are cudaMalloc/cudaFree/cudaMemcpy
      call sites carrying the file's existing -Wunused-result class.
      STILL NOT RUN. The fixed gate is ready on gfx906 and has not been executed here; gate C stays READY, not PASSED.

ENV GATES, COMPLETE LIST FOR THIS LANDING (all default off)
    STRATA_NC_STREAM_STATS  level, >= 2 for the timer lines   default 0
    STRATA_NC_DSA_TILE      1 = tiled scorer (D1)             default 0
    STRATA_NC_DSA_MQA_DB    1 = double-buffered MQA (D3a)     default 0
    STRATA_NC_DSA_MQA_IDX_LDS 1 = index row in LDS (D3b)      default 0, needs (D3a)

FILES CHANGED IN THIS PASS
    engine/src/nemochonk/nc_kernels.cu     k_mqa_attn_mqa16_db, two env gates, D3 dispatch, scores_kernel report
    engine/src/nemochonk/nc_kernels.cuh    force_db + mqa_kernel_out on nc_mqa_attention, NcMqaKernel,
                                             scores_kernel_out + NcDsaScoresKernel on nc_dsa_indexer_topk
    engine/src/nemochonk/nc_unit_test.cpp  name filter, tile parity gate, MQA double-buffer gate, <cstdlib>
    out/..._w3_prefill_measured_wave/slice_stream_stats.py     three prefixes + stage prefixes
    out/..._w3_prefill_measured_wave/slice_leg_stats_w3.py     same
    out/..._w3_prefill_measured_wave/validate_w3_scripts.sh    adds slice_stream_stats.py to the py_compile loop
    nc_engine.cu NOT touched in this pass.

COMPILE CHECK (this pass)
    sh run/compile_check_nc_engine_gfx906.sh engine/src/nemochonk/nc_kernels.cu engine/src/nemochonk/nc_unit_test.cpp
    exit 0, 0 errors, gfx906, ROCm 6.1.0 userspace, gcc-15 pin. Log: run/compile_out_dsa_d3_mine.txt.
    The three-file run (adding nc_engine.cu) was clean earlier in this pass
    (run/compile_out_dsa_d3_engine.txt, exit 0) and is now broken by the wider-MXFP4 lane, see LIVE BREAKAGE.
    Also compiled clean: engine/src/nemochonk/ncx/ncx_main.cu, the other nc_dsa_indexer_topk caller, so the new
    defaulted parameter could not break it. Log: run/compile_out_dsa_d3_ncx.txt. Python: py_compile on both
    edited scripts, ok.
    No new warning class from any line this pass adds: the added lines are cudaMalloc/cudaFree/cudaMemcpy call
    sites whose ignored noreturn-of-result warnings are the same class the file already carries 1722 times.
    The one new -Wunused-result on nc_unit_test.cpp:2061 is that class, in the allocation-failure cleanup path.

NOT RUN, AND WHY (said plainly, so no gate reads as green)
    Gate C (score sha / top-K set / d_dsa_o byte compare): needs gfx906. Ready, not passed.
    The unit test binary: not linked and not run. Linking it needs the full nemochonk_core static library plus
    hipblas/rocblas/Threads, i.e. a GPU session, and this lane was told host-only at most. Its two new gates
    would also need a device at run time regardless.
    No leg, no boot, no 8009/8010 contact, no [nc-dsa] line from a real engine.

D3 RESIDUAL RISK, stated rather than buried
    1. (b)'s LDS budget at BF16 is 24 KiB/block, 48 KiB for the two CTAs launch_bounds asks for, which fits.
       That is arithmetic; the --save-temps VGPR/LDS check the plan asks for was not run, so the register count
       is unverified and a spill could still cost an occupancy step.
    2. Plan 4.1(a) offers "two barriers per iteration is still correct and easier to verify if the compiler
       spills". This landing takes the single-barrier form, which is the form the plan's own step (4) mandates;
       a spill would show as registers and is caught by the same --save-temps check, not yet run.
    3. The sparse index row is int32 (topk <= 2048 = 8 KiB), matching plan 4.1(b)'s size. A pack with a larger
       topk keeps the per-key __ldg path and stages nothing.
    4. D3(c), the 8-head split, is NOT implemented. It is a separate optional arm in the plan, not one of the
       three defects, and its own precondition (occupancy measured with and without (b)) is unmet.

LIVE BREAKAGE IN ANOTHER LANE'S FILE, OBSERVED AND NOT TOUCHED (report, do not fix)
    engine/src/nemochonk/nc_engine.cu failed to compile at 01:03 on 2026-12-30 with 4 errors, all the same one:
        nc_engine.cu:4205, :4294, :4566, :4740  "use of non-static data member 'impl_' from nested type 'Impl'"
        ... nullptr, impl_->mxfp4_fixed_trip);  /  ... impl_->mxfp4_fixed_trip);
    mxfp4_fixed_trip is the wider-MXFP4 step 1 lane's member (impl block at nc_engine.cu:2711), and the
    nc_mxfp4_experts_gpu_grouped signature that takes it is in that lane's nc_kernels.cuh hunk (:341). The file
    changed under this pass (mtime 01:03:23, mid-run), so this is their work in progress, not a regression of
    anything this pass did. This pass touched no line of nc_engine.cu and cannot fix it from here: the member
    and the call sites belong together and to that lane.
    Consequence for this pass: the compile check was split. nc_kernels.cu and nc_unit_test.cpp compile clean
    (exit 0, 0 errors, run/compile_out_dsa_d3_mine.txt). nc_engine.cu was clean on this pass's first check
    (run/compile_out_dsa_d3_engine.txt, exit 0) and is broken now by the other lane. Whoever lands next has to
    recheck it.

OVERLAPS WITH OTHER LANES, CHECKED BEFORE EDITING
    F3 two-GPU relaxation lane: nc_engine.cu only. Not touched in this pass, so no overlap possible; the file
        still carries their work and mine from the first pass untouched.
    Wider MXFP4 step 1 lane: nc_kernels.cu, the k_mxfp4_* group between :4400 and :5200. This pass adds one
        kernel, two env functions and one dispatch block between :3512 and :4055, and touches no line of theirs.
        git diff shows their hunks unchanged.
    gpu/mtp and kquant lanes: nc_unit_test.cpp carries their FP16 prompt arm block at :690-760 (in the working
        tree before this pass). This pass only appended two test functions and rewrote main(); their block and
        their line content are unchanged.
    No line of another lane was reverted or reformatted.
