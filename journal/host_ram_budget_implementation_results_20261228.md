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
