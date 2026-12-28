host_ram_budget --host-experts-gb implementation results, 2026-12-28

Spec: journal/host_ram_budget_design_20261228.md (Oracle approved, sha 4340f6b0...), design lines from commit ef5d2de63d.
Branch nemochonk-merge, HEAD 74d8132013. Nothing staged, nothing committed (git lane commits).

Files
  new engine/include/strata/nemochonk/nc_host_expert_budget.hpp 219 lines
  new engine/tests/nemochonk/test_host_expert_budget.cpp 368 lines, 13 cases
  new tests/terminal/test_nemochonk_host_expert_budget_flag.py 547 lines, 26 cases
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
