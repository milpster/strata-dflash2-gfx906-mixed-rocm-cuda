host_ram_budget --host-experts-gb implementation results, 2026-12-28

Spec: journal/host_ram_budget_design_20261228.md (Oracle approved, sha 4340f6b0...), design lines from commit ef5d2de63d.
Branch nemochonk-merge, HEAD 74d8132013. Nothing staged, nothing committed (git lane commits).

Files
  new engine/include/strata/nemochonk/nc_host_expert_budget.hpp 219 lines
  new engine/tests/nemochonk/test_host_expert_budget.cpp 368 lines, 13 cases (16 cases after the 2026-12-28
      zero-fit follow-up, which also took the file to 468 lines)
  new tests/terminal/test_nemochonk_host_expert_budget_flag.py 547 lines, 26 cases (28 cases after the
      2026-12-28 zero-fit follow-up, 594 lines)
  engine/src/nemochonk/nc_engine.cu +375 -85
  engine/src/nemochonk/nc_engine.hpp +16
  engine/src/nemochonk/nc_main.cpp +37
  engine/src/nemochonk/nc_unit_test.cpp +99
  engine/CMakeLists.txt +13, engine/src/nemochonk/pack/CMakeLists.txt +1

Build and test, all green
  host build out/host_ram_budget_host_20261228/build_engine: 696 targets, 0 errors; ctest 310/310 pass, 5 skipped
  (io_priority_test Windows only, expert_multi_test no AVX512, expert_parity and pool_test need pack/full/experts.bin,
  act_avx512_verify no AVX-512). Skipped ones are environment, not this change.
  gfx906 standalone out/host_ram_budget_gfx906_20261228: build 0 errors, sha fbb6f6b2..., ldd under
  LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib gives amdhip64.so.6 and hipblas.so.2 from
  rocm-6.1.0, rocblas.so.4 from the xnack tree. Configure needs -DNEMOCHONK_HIP=ON; without it the standalone CMake
  takes the CUDA branch and nvcc builds nc_engine.cu.
  pytest: new file 26 pass; tensorfold 34 pass 1 skip without STRATA_NEMOCHONK_BIN, 35 pass with the new binary.
  prefill_wiring 8 pass 1 fail: test_cli_routes_every_whole_request_forward_through_the_seam fails on stashed
  HEAD nc_main.cpp too (the "} else if (!nc_prefill_tokens_chunked" needle does not exist upstream). Pre-existing.

Live CLI checks on the gfx906 binary
  --help shows the flag with "-1 = no cap, default"
  exit 2: missing value, "abc", "0", "-2", "nan", all with the exact design sentences
  exit 1 for a good value and for no flag, same first line (ERROR loading tokenizer), and 0 "Host expert budget"
  lines, because the load fails before any MoE layer: the report line and the refusals that need geometry cannot
  be exercised without the model (section 7.4, next GPU window).

Behaviour notes worth keeping
  read_expert_blob takes cfg explicitly (Impl has no cfg_); request counters hang off Impl::req_stats, set in load().
  Staging guard moved ahead of the peer/CPU launches so a refusal leaves no CPU pool work running.
  host_budget_stage also requires impl_->max_eb_total > 0, so a model with no routed expert allocates no stage.
  VRAM upload stage is allocated on first use, so the default path allocates nothing extra.

Still open, needs a GPU window: streamed vs resident expert parity, the forced stage on HIP, promotion and
eviction of an overflow expert, an end-to-end reply with a small cap plus RSS/VRAM/swap, and default parity byte
for byte against the current build.

follow-up 2026-12-28 14:40 - the per-GPU zero-fit refusal was wrong; fixed
  symptom (hardware, out/nemochonk_window_20261228/legB_RESULT_refused_at_load.txt): --host-experts-gb 12 at
  ctx 393216 on 2 GPUs refused at load with "cap 12.00 GiB, 0.00 GiB left, smallest needed expert 0.00 GiB".
  cause: the check compared host_budget.remaining() (global, spent in GPU load order) with the smallest expert
  of the GPU being placed, so GPU 0 spent the cap and GPU 1 always refused. Every finite cap failed on 2 GPUs;
  the overflow path never ran.
  fix: new header helper nc_host_budget_below_one_expert(cap_b, min_eb_model) (hpp:212) and a two-argument
  nc_host_budget_zero_fit_error(cap_b, min_eb); nc_engine.cu computes host_min_eb_all once before the GPU loop
  (:5630-5645) over every MoE block and the MTP layer, and the per-GPU check (:5697-5711) refuses only when
  the cap is below that model-wide minimum. A GPU or layer with nothing left plans zero resident experts and
  streams them. remaining() still feeds the planner and now never a refusal. Unset path untouched.
  tradeoff: the cap is still spent in load order, so GPU 0 fills hot-first and later GPUs stream everything;
  a fairer per-GPU split was deliberately not added (placement policy, out of scope). The report line shows it.
  docs: journal/host_ram_budget_design_20261228.md section 13 (amendment, with the evidence path and the code).
  tests: C++ cases 14-16 (refusal rule, exhausted remainder all-sentinel, 28-layer global sequence) and the
  nc_unit_test block; pytest gained the refusal-rule pin, the all-sentinel layer case, and new source pins,
  and dropped the old "0.50 GiB left" pin.
  host build out/host_ram_budget_fix_host_20261228/build_engine: 720 targets, 0 errors; test_host_expert_budget
  16 cases OK; focused ctest 28/28 pass; full ctest 310/310 pass, 5 skipped (io_priority_test Windows,
  expert_multi_test no AVX512, expert_parity and pool_test need pack/full/experts.bin, act_avx512_verify no
  AVX-512). home_cpus_test only fails under "taskset -c 0-7" (it checks affinity widening against the whole
  process CPU set); it passes un-pinned and passed in the previous full run. Not this change.
  pytest: 62 passed, 0 failed, 1 skipped (tensorfold without STRATA_NEMOCHONK_BIN) for the two budget files.
  gfx906 standalone out/host_ram_budget_fix_gfx906_20261228 built from engine/src/nemochonk with the runbook
  flags: 61/61 targets, 0 errors; nc_engine.cu, nc_unit_test.cpp and nc_main.cpp all compile and link.
  strata-nemochonk sha256 a05adf4d66181e81be3c003bb6deebceb347ff11808420bdaddf5e157628a85d, nc_unit_test
  9689d5f0955fa2c0841025db6b884c73e1128158e18a8d8222220e60e43642f0; ldd under
  LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib gives libamdhip64.so.6 and
  libhipblas.so.2 from /opt/rocm-6.1.0/lib and librocblas.so.4 from the xnack tree, which is the expected set.
  nc_unit_test was NOT run to completion: it aborts after the FP8 block on a rocBLAS "Handle object destroyed
  while device memory still in use" after four pre-existing GDP parity FAIL lines, i.e. before its host budget
  block at nc_unit_test.cpp:3111. Those GPU parity paths are not touched by this change and no GPU boot was
  permitted here, so the budget checks live in test_host_expert_budget and pytest instead (both green).
  still open: the GPU-window items above are unchanged (parity, forced stage on HIP, promotion/eviction, an
  end-to-end reply with a small cap and its RSS/VRAM/swap, default byte parity).

audit follow-up notes 2026-12-28 - read-only review, nothing changed in this fix
  source: session ses_d433d86dcffe4TuANyBmBNmP8y, a read-only audit of the zero-resident GPU path. Verdict: no
  correctness defect on that path (no arena, no fill, all four offsets sentinel, VRAM copy still read from the
  file, staging still guaranteed by host_budget_stage). The items below are known and deliberately NOT touched
  here; they need an operator decision or a separate change.
  known interaction worth an operator decision
    streamed experts increment stats.cpu_expert_misses (decode path :2921, bucket path :2999), and :6729 sets
    impl_->mtp_eff_depth = (stats_.cpu_expert_misses > 0) ? 0 : 1. Under a host budget the streamed experts
    therefore look like CPU misses and MTP drafting silently drops to depth 0. This is the flag working as
    designed elsewhere, not a defect in the refusal fix, but a streamed run and a resident run are not
    MTP-comparable, and benchmarks must say which they measured.
  pre-existing risks, unchanged by this fix
    promotion failure releases the victim slot early: :3491-3493 clears expert_to_slot and slot_to_expert, then
    :3498 reads into the pinned ring and returns false on a pread error, so the slot stays unmapped.
    loader thread bodies have no bad_alloc catch (:2437-2445 resident fill, :2481-2487 VRAM upload): an
    allocation that throws inside a worker terminates the process instead of returning err.
  nits, unchanged
    the streamed figure covers phase-1 HostOnly experts only; phase-2 VRAM-copy overflow is not in that number.
    host_file_streams is counted per request (:2348) but never printed.
    cap_b comes from an unbounded double cast (:4507, host_experts_cap_gib * 1 GiB), so a huge value wraps.

amendment 2026-12-28 17:20 - cold-stage group bug (gfx906 streamed experts) and the regime sampler bug
  source: read-only audit, session ses_d42e731bbffeIIym1ynZuN2vPr, of the streamed-expert path under
  --host-experts-gb. Both defects were present in the fixed build a05adf4d that ran window leg B.
  hardware evidence: out/nemochonk_window_20261228_fix/ (leg B, 12 GiB cap, 2 GPUs, ctx 393216). The budget
  line printed "streamed 5586 experts (17.39 GiB)", so the cold stage was the hot path in that leg and not
  a theoretical branch.

  defect 1 - cold-stage group size ignored nc_tc_ok (silent token loss)
    symptom: none in the log. Numeric output only: tokens 8..63 of a streamed group were dropped, and an
    LDS write ran past __shared__ int32_t s_toks[8].
    cause: nc_engine.cu:3350 chose the group cap from the SHAPE alone,
      max_cg = m.is_kquant ? ((L > 1024) ? 4u : 8u) : (mxfp4_tc_shape ? 64u : 8u);
    and :3416 passed that same shape test as use_tc. On HIP nc_tc_ok() is false and
    nc_mxfp4_experts_gpu_grouped forces use_tc=false (nc_kernels.cu:4670-4672), so the non-TC kernels
    k_mxfp4_w1_act_grouped / k_mxfp4_w2_accum_grouped received cnt up to 64. w1 declared
    __shared__ int32_t s_toks[8] and stored s_toks[threadIdx.x] for threadIdx.x < cnt (56 ints past the
    array), and both kernels accumulate m < 8 only. The resident path (:3034) gates on nc_tc_ok correctly;
    only the cold path was wrong. Trigger: any streamed group wider than 8 tokens, i.e. prefill.
    fix: new CUDA-free header engine/include/strata/nemochonk/nc_grouped_tokens.hpp with
    nc_plan_mxfp4_grouped(tc_shape, tc_ok) returning {max_tokens, use_tc} as ONE decision (64/true only
    when both hold, else 8/false), plus the two capacity constants 8 and 64. nc_engine.cu:3353-3356 takes
    cold_grp from it with nc_tc_ok(g.sm_version), max_cg = cold_grp.max_tokens, and :3422 passes
    cold_grp.use_tc, so the cap and the flag can no longer disagree. The kquant branch keeps its 4/8 rule
    and use_tc false. Default/unset path: the helper returns 8/false on HIP and on any non-TC shape, which
    is exactly what the old expression produced there, so nothing moves; no new kernels.
    hardening: both non-TC grouped kernels now clamp cnt to 8 (nc_kernels.cu:4008, :4100) and return when
    cnt <= 0, so an out-of-range group can never write past the array even from a future caller. The
    w1 kernel keeps its __syncthreads before that return. Numerics for cnt <= 8 are unchanged (the loops
    and the accumulation are untouched).

  defect 2 - the regime tool crashed on a dead engine
    symptom: "File tools/nemochonk_benchmark_regime.py, line 872, in run_regime / sampler.stop() /
    AttributeError: 'NoneType' object has no attribute 'stop'" (leg B regime kill 15:37:11, recorded in
    out/nemochonk_window_20261228_fix/legB_RESULT.txt, was called a runner defect there).
    cause: :863-864 assigned sampler = MemSampler(...).start(). threading.Thread.start() returns None, so
    the variable was None on EVERY cycle, not only on death; sampler.record() would have failed too.
    fix: construct, assign, then start(); the request call is wrapped so the stop runs in a finally block.
    A dead engine now still writes the memory that was sampled.
    note: the old unit fake set start.return_value = the fake itself, which is why no test caught this.
    The fake now returns None like the real Thread, and two cases were added (start/stop per cycle, and
    stop after a client exception). Against the unfixed source they fail with the exact audit message.

  tests added
    engine/tests/nemochonk/test_host_expert_budget.cpp case 17 (grouped token plan, 4 shape x tc_ok pairs),
      runnable without a GPU: 17 cases OK now.
    engine/src/nemochonk/nc_unit_test.cpp test_mxfp4_grouped_token_plan (same rule, for the GPU suite).
    tests/terminal/test_nemochonk_host_expert_budget_flag.py: the compiled driver gained a "grp" mode that
      RUNS nc_plan_mxfp4_grouped, 2 cases on it, and 2 source pins (the cold path takes max_cg from
      nc_plan_mxfp4_grouped(..., nc_tc_ok(...)) and passes cold_grp.use_tc; s_toks[8] exists only in w1,
      w2 reads group_tok_ids, and neither loops past 8). Both pins fail on the unfixed source.
    tools/test_nemochonk_benchmark_regime.py: 2 sampler cases, plus the faithful fake.

  validation, this amendment
    host build out/coldstage_fix_host_20261228/build_engine: 696 targets, 0 errors; full ctest 310/310 pass,
    5 skipped (same set as before: io_priority_test Windows only, expert_multi_test no AVX512,
    expert_parity and pool_test need pack/full/experts.bin, act_avx512_verify no AVX-512);
    test_host_expert_budget 17 cases OK.
    pytest: the two touched files 96 passed; tensorfold 35 pass 1 skip without STRATA_NEMOCHONK_BIN;
    prefill_wiring 8 pass 1 fail on test_cli_routes_every_whole_request_forward_through_the_seam, the same
    pre-existing failure, with nc_main.cpp untouched here.
    gfx906 standalone out/coldstage_fix_gfx906_20261228, runbook flags, 61/61 targets, 0 errors;
    strata-nemochonk sha256 2a52a769b2d724f33fcf926f8e09588a9a0105709ec5e720e5f130b425aae6e2,
    nc_unit_test d2e37606fbd509de0c1866c3251ec8eda398d4c6a818577ce1128910c133e302.
    ldd under LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib: libamdhip64.so.6 and
    libhipblas.so.2 from /opt/rocm-6.1.0/lib, librocblas.so.4 from the xnack tree. Correct set.
    NOT RUN: no GPU boot in this lane, so nc_unit_test was not executed and nothing was measured. The
    numeric claim (streamed prefill now uses every token of a group) is unverified on hardware and needs
    the next window: a prefill prompt long enough to build groups > 8 on a streaming GPU, and its
    pread/memory lines.

  remaining doubt
    The 8-token cap makes streamed prefill write groups of 8 instead of 64 on gfx906: more groups, more
    launches, no change in total work. That is the correct trade but its cost is unmeasured.
    nc_unit_test aborts before its host-budget block on this box (pre-existing rocBLAS teardown abort
    after the GDP parity lines, recorded earlier in this file), so test_mxfp4_grouped_token_plan runs only
    in a full-GPU run; the same rule is covered GPU-free by case 17 and the pytest.

amendment 2026-12-28 - --host-total-gb: fixed cap on the engine's total planned host memory
  why: operator asked for a FIXED host RAM reservation independent of model shape, like q38fn (systemd scope).
  The arena-only cap failed leg B r2: arena 12.00 GiB, engine VmHWM 14.49 GiB (+2.49 GiB: token_embd 816 MiB,
  pinned staging, host transients). New opt-in flag, --host-experts-gb semantics untouched, unset path
  byte-identical.
  files
    engine/include/strata/nemochonk/nc_host_expert_budget.hpp +97 (slack constant :196, total value rule/parse
      :199/:213, derived arena cap :232, total zero-fit error :241, exceeded error :255, report line total
      suffix :270-295)
    engine/src/nemochonk/nc_engine.hpp +1 (:44 host_total_cap_gib)
    engine/src/nemochonk/nc_main.cpp +19 (help, parse arm :923-933, after-loop check :1069-1077)
    engine/src/nemochonk/nc_engine.cu +~110 (NcHostBudget total ledger :2277-2320, init+slack :4546-4551,
      safetensors refusal :4577, charges at :4841/:4848/:4975-4976/:5078/:5365/:5461/:5658, planning point
      :5732-5741, refusal branch :5821-5824, report args :5980, host_total_stage :5436-5437)
    engine/tests/nemochonk/test_host_expert_budget.cpp +~100 (cases 18-22, 22 cases OK)
    engine/src/nemochonk/nc_unit_test.cpp +~35 (total-cap checks in the host budget block)
    tests/terminal/test_nemochonk_host_expert_budget_flag.py +~150 (driver modes totalvalue/totalcap/
      totalzerofit/totalexceeded/reporttotal, 8 new cases)
  semantics: total cap F; arena cap = min(--host-experts-gb if set, max(0, F - planned non-arena)). Planned
  non-arena = fixed slack 256 MiB + tok_emb + h_emb_stage + h_streams_bridge + per-GPU pinned routing buffers +
  promo ring + cold stage + peer pinned + 16*max_eb_total load transient. Host KV and dense weights are
  device-only and excluded (documented). Each host allocation charges the ledger before allocating and refuses
  with a named error if it would exceed. Report line appends " | total X.XX / Y.XX GiB" only when set.
  validation
    host build out/host_total_cap_host_20261228/build_engine: 720 targets, 0 errors; test_host_expert_budget
      22 cases OK; ctest 310/310 pass, 5 skipped (same set as before).
    pytest: test_nemochonk_host_expert_budget_flag.py 42 passed; tools/test_nemochonk_benchmark_regime.py
      64 passed.
    gfx906 standalone out/host_total_cap_gfx906_20261228 built from engine/src/nemochonk with the runbook
      flags: 61/61 targets, 0 errors; strata-nemochonk sha256
      4804b4b489bd7cb011a7af126c5aa8dc52f0bddd890a6f543e8612aa7add8732, nc_unit_test
      e55a4ef1b111ca1094a68e780b0dd611a3e49377b1f1e231853baf9234e2b88e; ldd under
      LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib gives libamdhip64.so.6 and
      libhipblas.so.2 from /opt/rocm-6.1.0/lib and librocblas.so.4 from the xnack tree. nc_unit_test was not
      run (no GPU boot in this lane).
  still open: a live boot with --host-total-gb to confirm VmHWM stays under the cap; the slack term is a
  documented fixed 256 MiB, not a measurement.

amendment 2026-12-28 - Oracle D1: per-request host buffers charged, exclusions named
  source: Oracle review of the --host-total-gb diff; D1 required before full approval.
  D1 fix: the header no longer says per-call temporaries are covered by the slack. Three per-request host
  allocations made after the planning point are now charged at the planning point, before the arena is derived:
    CPU expert pool work buffers  nc_host_cpu_pool_bytes (hpp:209), charged nc_engine.cu:5737-5738. Exact growth
      maxima from nc_cpu_mxfp4.cpp:1035-1057: inter_buf_ (Tmax*K*I*4), tls_out_ (threads*Tmax*L*4), kq_x_q8_
      (Tmax*(L/32)*40), kq_inter_q8_ (Tmax*K*(I/32)*40), sk_x_q8_ (Tmax*(L/64)*128). Both activation formats are
      charged because the expert format is only known after the layers load (upper bound). Block sizes pinned by
      static_assert in nc_cpu_mxfp4.cpp:607-609.
    suffix lookup tables  SuffixDrafter::host_bytes (suffix_drafter.cpp:1805, hpp:93), charged nc_engine.cu:5739-5742
      only when --lookup > 0. Exact constructor formula: capacity = max(max_ctx, 16384), cap = next_pow2(2*cap),
      two Slot tables (48 B/slot) under the v2 default, plus the history reserve.
    prefix checkpoints  nc_host_prefix_checkpoint_bytes (hpp:221), charged nc_engine.cu:5749-5751. Up to
      kMaxCheckpoints (4) snapshots: per GDP layer q/k/v conv + ssm state, saved last hidden row, token vectors.
  exclusions named in the header and design section 14: mmproj encoder host tensors (--mmproj, sized from a
  second GGUF) and DFlash2 draft host-mapped buffers (--dflash2-dir, planned inside the draft module). With either
  opt-in the planned total is a lower bound; the systemd scope MemoryMax is the hard bound.
  D2: sd2h_cap computed once at nc_engine.cu:5066 and reused by the charge and the allocation.
  unset path: all new charges sit inside if (impl_->host_budget.total_set); --host-experts-gb alone and the
  default path are unchanged.
  tests: test_host_expert_budget case 23 (23 cases OK); nc_unit_test.cpp host budget block gained the same
  helper checks; pytest driver modes poolbytes/cpbytes and 2 new cases (44 passed);
  tools/test_nemochonk_benchmark_regime.py 64 passed.
  validation
    host build out/host_total_cap_host_20261228/build_engine: incremental ninja 14 targets, 0 errors;
      test_host_expert_budget 23 cases OK; focused ctest 5/5 pass.
    gfx906 standalone out/host_total_cap2_gfx906_20261228 (new dir, runbook flags): 61/61 targets, 0 errors;
      strata-nemochonk sha256 558f2c9bbc3fb3c109b558c2e5e1ec909674a3c3bf4f674ad1c9a0262ad2e9f8, nc_unit_test
      8c24bc55bb3c2d81b52c186b6c5007810b8345da40a467d42aff11917f7c852c; ldd under
      LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib gives libamdhip64.so.6 and
      libhipblas.so.2 from /opt/rocm-6.1.0/lib and librocblas.so.4 from the xnack tree. nc_unit_test not run.
