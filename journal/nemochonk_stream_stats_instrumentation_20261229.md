# NemoChonk stream stats instrumentation (A1) - 2026-12-29

Branch nemochonk-merge, HEAD 7c720a12aa. Files changed: engine/src/nemochonk/nc_engine.cu,
engine/src/nemochonk/nc_engine.hpp. Nothing staged or committed (Oracle gate). No engine boot,
no GPU run, no measurement, prod 8009 untouched.

## What was added

Opt-in stats-only instrumentation, zero behaviour change when the env var is unset.

Env var: STRATA_NC_STREAM_STATS=1 (any non-empty value not starting with '0' enables it).
Checked once via a function-local static bool; when unset, every instrumented point is one
bool branch and no clock or /proc read runs.

Accumulators span one request: NcEngine::reset_stats() (nc_engine.cu:3737-3740) calls
NcStreamStats::begin() (nc_engine.cu:88-100), which snapshots rchar, host_file_streams/bytes
and CLOCK_MONOTONIC. A prefill forward (T > 1) begins the window itself if reset_stats() was
not called; a decode call (T == 1) closes the window and prints nothing. One line is printed
to stderr at the end of every prefill forward_input_impl call (nc_engine.cu:6793-6796), so
callers that chunk a request get one line per chunk with request-cumulative counters.

## Printed line

[nc-stream] chunk_tokens=<T> req_tokens=<total> chunk_wall_ms=<cw> batches=<B>
streamed_experts=<S> cold_experts=<C> read_bytes=<R> rchar_delta=<r> active_read_ms=<A>
wall_ms=<W> volume_MiB_per_token=<p> wall_equiv_MiBps=<pw> active_MiBps=<pa>
read_share_pct=<s> router_sync_ms=<..> cold_read_ms=<..> h2d_copy_ms=<..>
gpu_sync_ms=<..> cpu_join_ms=<..> promo_ms=<..> promo_read_ms=<..>

| field | definition |
|---|---|
| chunk_tokens | T of this forward call |
| req_tokens | tokens accumulated since begin() |
| chunk_wall_ms | this forward call only |
| batches | cold staging batches (base loop iterations) |
| streamed_experts | delta of NcStats::host_file_streams (non-resident file reads) |
| cold_experts | all experts staged in the cold loop (resident memcpy + file read) |
| read_bytes | delta of NcStats::host_file_stream_bytes (sum of eb.total() over non-resident reads) |
| rchar_delta | /proc/self/io rchar delta since begin() |
| active_read_ms | cold_read_ms + promo_read_ms (single engine thread, no pool yet) |
| wall_ms | begin() to print, includes compute |
| volume_MiB_per_token | read_bytes / 1 MiB / req_tokens |
| wall_equiv_MiBps | read_bytes / wall_ms (I/O share of wall, not a bandwidth) |
| active_MiBps | read_bytes / active_read_ms (achieved read rate) |
| read_share_pct | active_read_ms / wall_ms * 100 |
| router_sync_ms | cudaEventSynchronize(g.ev_router) in sync_and_dispatch_moe |
| cold_read_ms | read_expert_blob calls in the cold loop |
| h2d_copy_ms | host wall of the 4 cold cudaMemcpyAsync calls + ev_cold_copy record |
| gpu_sync_ms | ev_cold_compute, ev_h2d_groups (g + peer), peer main_read/in_h2d/done events, cpu_ring_ev |
| cpu_join_ms | cpu_pool->wait_groups_async() in finish_moe_routed |
| promo_ms | whole LRU promotion block in finish_moe_routed |
| promo_read_ms | read_expert_blob calls inside the promotion block |

All timers use clock_gettime(CLOCK_MONOTONIC) around existing sync points; no sync, launch,
ordering, memory layout or math was changed.

## Validation

| check | command | result |
|---|---|---|
| nc_engine.cu HIP gfx906 compile | clang++ 6.1.0 -x hip --offload-arch=gfx906 -std=c++20 -O1 -w -DSTRATA_USE_HIP=1 -DSTRATA_WMMA_GFX11=1 -I engine/include/strata/hip_compat -I engine/src/nemochonk -I engine/include -I engine -I . -I engine/src/quant -isystem /opt/rocm-6.1.0/include --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -include engine/include/strata/hip_compat/cuda_runtime.h -c engine/src/nemochonk/nc_engine.cu | exit 0, 1,990,960 B object |
| nc_unit_test.cpp syntax | same flags, -fsyntax-only | exit 0 |
| nc_main.cpp syntax | same flags, -fsyntax-only | exit 0 |

NOT RUN: engine boot, GPU execution, any measurement, pytest. No speed or correctness claim.
