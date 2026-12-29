nemochonk prefill bundled window plan, 2026-12-29
status: planning only at this header; W1 RAN and this plan's W2 was replaced (see the note below)
    SUPERSEDED IN PART 2026-12-29: W1 in section 5.1 RAN as the window 20261229-nemochonk_prefill_config_bundle_w1
    (01:05 to 03:08, 18 legs, best 106.6 tok/s at 120k) and the super-chunk W2 in section 5.2 was REPLACED by a
    different W2, window 20261229-nemochonk_superchunk_stream_stats_and_rocblas_table_w2, whose plan and result are
    journal/nemochonk_superchunk_window_w2_plan_20261229.md. The compute arms listed in 5.2 here were not run; the
    env toggle names they name do not exist. Results: brainfile sections 16.3 and 21.
revision note: this plan is being corrected as candidate lanes land. W1 boot 5 and the whole W2 layout may change
before the window opens. Treat section 5 as a starting layout, not a frozen runbook.


1. TARGET AND GAP

Operator target: 400+ tok/s infill (prefill) measured AT DEPTH 120k (a 120,000-token prompt, same size as a pinned
regime block), no quality loss, context goal kept at 256k with f16/bf16 kv. Decode (TG) comes after infill, target
30+ tok/s at the same depth. Regime is unchanged unless the operator signs off.

  metric                          value        source
  baseline prefill, 80k depth     74.8 tok/s   out/nemochonk_window_20261228_80k_infill_1024_decode/window_summary.txt
  baseline prefill, 120k depth    NOT MEASURED directly. 120005/74.8 = 1604 s = 26.7 min expected
  baseline decode, 80k depth      8.66 tok/s   same file (592 tokens, finish=stop). This is the ONLY decode point.
  gap to target at 120k           5.35x to 400 tok/s, 3.46x to decode 30 from 8.66

  at 400 tok/s a 120k infill turn costs 300 s. At 74.8 it costs 1604 s. Every 120k leg in this plan therefore has a
  known price, and it falls as the work succeeds, so confirmations get cheaper over time.

2. FIXED BASELINE CONFIG (do not vary without recording)

  item              value                                             note
  binary            558f2c9bbc3fb3c1...ad2e9f8 (558f2c9b)             out/window_binaries_20261228_fixedtotalram/standalone_gfx906_build/strata-nemochonk
  scope             22G / 22G / swap 0                                cgroup, memory.max = memory.min = 23622320128
  host plan         --host-total-gb 20 --host-experts-gb 22            budget line total 20.00 / 20.00 GiB, arena 18.30 GiB
  ctx               393216 -> goal 262144                            kv=bf16
  chunk             1024                                              boot-time flag --chunk
  cpu-threads       7                                                 load line "CPU=7 thr"
  promote           3                                                 load line "promote=3"
  vram-reserve-gb   1.0                                               leaves 950/948 MiB headroom
  chunks file       out/window_binaries_20261227/nemochonk_regime_chunks.json sha 9d4f8acc (3 blocks x 120,000 tok)
  regime tool       tools/nemochonk_benchmark_regime.py sha de77ea9c
  launcher          journal/start_dflash2_probe_window_20261227.sh sha ffd75534
  stop script       journal/stop_dflash2_probe_window_20261227.sh sha a3050d53
  measured shas     engine-line hit=90.3% mtp=0.0%, VRAM peak 15418/15420 MiB, VmHWM 20.68 GiB, min avail 10483 MiB,
                    card2 kernel lines 104, 0 resets, engine VmSwap 0 kB every sample

  Note on the baseline binary: 558f2c9b predates commit 478a4f1358 (gfx906 dp4a branch). Any W2/W3 boot is a new sha;
  the control reproduction in W1 boot 1 must run 558f2c9b so W1 stays one binary and one variable per boot.

3. WHAT THE TIME IS ACTUALLY SPENT ON (the key to 400 tok/s)

Measured in the 20261229 profile window, 8.2k leg B (8213 prompt tokens), both cards sampled at 0.25 s:

  signal                        value                                    meaning
  disk read, active span        35.3 GB over the leg, 353 MiB/s          the request is a read stream
  bytes per token, active span  35.3e9 / 8213 = 4.30 MB/token            the figure the read model uses
  bytes per token, whole leg    58.5 GB / 6.8 MB per token (corrected)   includes process load and traffic outside
                                                                         the prefill span; do not compare to 4.30
                                                                         directly, and do not use it in the model
  derived read per chunk        4.30 MB x 1024 = 4.40 GB per 1024-token chunk window (active span)
  both cards busy >50%          0.5% of samples (leg B), 0.8% (leg A)    the two cards are not sharing compute
  only card3 busy               44.5% leg B / 32.9% leg A                one card carries the batch path
  neither busy                  45.2% leg B / 61.3% leg A                waiting, not computing
  card2 mean busy / mean power  10.1% / 34.6 W (median 200 W when active) second card is starved
  user CPU mean                 6.9%                                     not CPU bound

Read-bound model, active-span figures only: 120k tokens x 4.30 MB = 516 GB per 120k turn, and at 353 MiB/s that is
1470 s = 81.6 tok/s. The 80k measurement (1070 s for 80,005 tokens = 348 GB implied at 353 MiB/s = 964 s predicted
against 1070 s measured) is within 11%. So prefill is approximately a sequential expert-weighted read stream, and
throughput is bytes-per-token divided by achievable read rate. This model is a hypothesis built from two measured
points; bundle W1 leg C1 below is designed to confirm or break it.

Consequence, stated plainly: a faster GEMM alone cannot give 5.35x. The target needs a cut in bytes read per token,
or a much faster read, or a mix, plus enough compute headroom to not land on a compute ceiling afterwards.

  requirement for 400 tok/s at 120k (300 s), pick a column
  bytes per token        0.88 MB   with today's 353 MiB/s read rate  => needs ~8192-token chunk behaviour
                         1.18 MB   with 500 MiB/s                    => chunk ~4096 plus a read gain
                         2.50 MB   with 1.00 GiB/s                   => chunk ~2048 plus NVMe-rate reads
                         4.30 MB   with 1.73 GiB/s (4.9x today)      => read path alone, unrealistic without page cache

  compute check, planning estimate, not a measurement
  Inputs: Radeon VII nominal 13.4 TFLOPS fp32 per card (public spec), so 26.8 TFLOPS for the pair. Active parameter
  count taken as ~30B, which is a PLANNING ESTIMATE from the model's A7B/95B naming and has not been counted from the
  GGUF. At 2 FLOP per parameter per token that is ~60 GFLOP/token, so 400 tok/s x 60 GFLOP = 24 TFLOPS sustained,
  which is 90% of the pair's nominal fp32 peak and therefore not reachable on an fp32 dense path.
  An int8 dp4a path carries roughly twice the per-op rate (~53 TOPS), so 400 tok/s needs ~45% of dp4a peak, which is
  plausible. Conclusion: bytes reduction takes us to the 300-330 region, and the dp4a path is what carries the last
  step to 400. Both are needed; neither alone is enough. If the active parameter count turns out higher, the compute
  ceiling moves down and dp4a becomes mandatory rather than helpful.

  milestone   at 120k   time      bytes/token needed at 353 MiB/s   or read rate at today's 4.30 MB/token
  M0          74.8      1604 s    measured anchor (unconfirmed at depth)
  M1          100       1200 s    3.53 MB
  M2          150       800 s     2.35 MB
  M3          200       600 s     1.77 MB
  M4          300       400 s     1.18 MB                             or 0.86 GiB/s at 3.5 MB/token
  M5          400       300 s     0.88 MB                             or 1.73 GiB/s at 4.3 MB/token

4. CANDIDATE TABLE

Columns: id, change, expected effect, quality/math risk, conflict, how to isolate, metrics the leg yields.
Groups: A = bytes per token (dominant axis), B = compute, C = VRAM/occupancy, D = CPU and host policy.

4.1 group A, bytes read per prompt token

  Sweep semantics, stated once so the table can be short: the chunk setting decides how many prompt tokens share one
  expert read, so the effect is expected to scale as roughly one over the chunk width in the active span. The
  theoretical floor with the current code shape is 0.87 MB per token at chunk 1024. Measured today is 4.30, so
  amortisation is far from the floor and there is a lot of headroom. Pass criterion for the sweep: 0.9 MB/token at
  chunk 2048 (against the 0.87 floor at 1024) counts as a pass, and anything that stays near 4.3 is the falsification.

  id  change                                              expected effect
  A1  chunk 2048 at boot (--chunk 2048)                  expert bytes per token roughly halved if the sweep is per
                                                         chunk: 4.30 -> ~2.2 MB/token, M2 range; pass at 0.9
  A2  chunk 4096 at boot                                 ~1.1 MB/token, M4 range if VRAM holds
  A3  chunk 8192 at boot (upstream, stated output-identical) ~0.55 MB/token, M5 range if VRAM holds
  A4  layer-major super-chunk prefill (Qwen3.8-derived)   restructures the batch so one expert read serves the
                                                         whole chunk; the only variant that survives if the sweep is
                                                         already per chunk and A1-A3 stall
  A5  pp_max / pp_defer chunk growth (upstream)           grows the chunk adaptively instead of a fixed boot value;
                                                         same mechanism as A1-A3, less VRAM spike
  A6  grouped expert width > 8 tokens per expert visit    fewer redundant expert touches, effect additive to chunk
                                                         size and visible in bytes/token
  A7  parallel expert pread / prefetch depth              read rate 353 MiB/s -> NVMe range; a multiplier on all of
                                                         the above, must be measured as MiB/s not tok/s
  A8  --host-total-gb 24 / --host-experts-gb 26           larger arena, fewer streamed experts (4781 streamed,
                                                         14.88 GiB today); expect ~10-12% at best, real limit is
                                                         MemAvailable (see conflicts)
  A9  promote vs duplicate host copies (K6)               residency policy, helps only the non-resident set
  A10 cold slot count 32                                  fewer cold misses inside a chunk

  risk and conflicts for group A:
  - quality/math risk: none for A1, A2, A3 provided the output-identical claim is re-proved by the existing gates;
    A3 is the only one upstream claims identical, A1/A2 are the same code path at other sizes and must be checked,
    not assumed. A4 and A5 change the order of summation inside a chunk, so they need a temp-0 warm comparison per
    rule 55 before any speed number is accepted. A6 changes grouping only, same arithmetic, check with the same gate.
  - A1-A3 and A5 conflict with VRAM: chunk scratch grows with chunk, headroom is 950/948 MiB and the 512 MiB gate
    is live. A3 is the one most likely to fail the gate; that is a data point, not a failure.
  - A1-A3 and A5 conflict with the end-goal packing to 300 MB per card. Order matters: ctx 262144 first (frees
    ~0.67 GiB per card), then chunk growth, then pack what is left. Never pack first.
  - A8 conflicts with the W4 floor. The coexist22 window already aborted on W4 at 2002 MiB available with a larger
    host plan, and the box currently shows MemAvailable 27-30 GiB with Qwen4 prod resident (33 GiB used, 62 GiB
    total). A8 must run last in its boot, with the abort monitor armed, and never combined with a long 120k leg.
  - A7 conflicts with nothing but needs a build; it also removes the read ceiling, so it changes what A1-A3 are worth
    and should be measured in the same window as A1-A3 where possible (see 5.2).

4.2 group B, compute side

  id  change                                                   status and expected effect
  B1  gfx906 dp4a hardware branch in hip_compat/intrinsics.hpp  COMMITTED 478a4f1358 (6 lines, adds a __gfx906__
                                                                branch calling __builtin_amdgcn_sdot4). Codegen proven:
                                                                the portable v_mad_u64_u32 chain became v_dot4_i32_i8,
                                                                4 instances in the gfx906 code object; gfx1100 and
                                                                gfx1030 unchanged. Hardware parity on Radeon VII proven:
                                                                0 of 16384 values differ from the byte-product
                                                                reference, quality-neutral. THROUGHPUT STILL UNMEASURED:
                                                                no prefill leg has run on a binary carrying it.
                                                                Caveat from unconfirmed static reading: in the prefill
                                                                engine the macro is reached at 3 sites only
                                                                (nc_kernels.cu:4813-4814 and the block at 4755,
                                                                k_sk_gemv_dp4a), which is the Strata S_K GEMV path with
                                                                q8 activations. The 393 K-quant linears per chunk
                                                                (KQ_lin=393) do not obviously take that path, so the win
                                                                may be small until the prefill GEMMs use it. Confirm
                                                                before spending a window on it.
  B2  rocBLAS tuning table for prompt GEMMs                     BUILD-TIME, not an env toggle. rocBLAS 6.1 has gfx906
                                                                tuned .co/.dat only for HH and SS, BB/BS fall back to a
                                                                software path (journal gfx906-nemochonk-bf16-prefill-policy-2026-12-22.md).
                                                                A tuned table is potentially large for bf16 dense work.
                                                                No numerical change in principle (same math, different
                                                                tile order) but a different accumulation order, so gate
                                                                it. Needs its own build and its own boot.
  B3  wave64 MMQ tile table                                     BUILD-TIME as well: tile tables are compile-time
                                                                selects, so this is a build note, not an env arm.
                                                                Additive with B1. Same accumulation-order risk as B2.
  B4  mm-small-k                                                small-k GEMMs only, expected small at 1024+ chunk;
                                                                build-time select.
  B5  BF16/F32 dense cache for gfx906 (skips the 393 dequant    removes 393 dequant linears per chunk; load line shows
      linears per chunk)                                        "KQ_lin=393" so the count is real. Size of the win
                                                                unquantified until stage timing exists.
  B6  FP16-in/FP16-out prompt GEMM                              changes rounding, so quality sign-off required by the
                                                                operator before it is measured. Park it, do not bundle it.
  B7  gfx906 ArchClass / default_tmax (upstream)                BUILD-TIME. gfx906 misclassifies as capability 9.0
                                                                today, so tmax and arch defaults come from the wrong
                                                                class. Free but needs its own build.

  isolation note for group B: of these, only B1 is already in the tree. B2, B3, B4 and B7 are compile-time selects and
  therefore cannot be env arms in one boot without new toggle plumbing. Recommendation: W2 is one build carrying
  478a4f1358 plus new env toggles for the separable arms, and B2/B3/B4/B7 become a build note with one boot each.
  Precedent to copy for the toggles: NCX_TOPK_WARP, NCX_WY_V2, NCX_WY_PROF, STRATA_PCIE_COLD_PREFILL,
  STRATA_NC_CUDA_GRAPH, STRATA_NC_GDP_WY_MIN_T. Proposed names for the W2 arms, none of which exist yet:
  NC_ARM_DP4A=0|1 (route the prefill GEMMs through the committed dp4a branch), NC_ARM_DENSE_CACHE=0|1,
  NC_ARM_GROUP_W=8|16, NC_ARM_LAYER_MAJOR=0|1. An arm whose toggle is not in the build is a separate build, not an
  env arm; do not pretend otherwise in the window.

4.3 group C, VRAM and occupancy

  id  change                          expected effect                                    risk
  C1  ctx 393216 -> 262144            frees ~0.67 GiB per card (operator figure), which is M5's whole
                                      chunk-8192 budget headroom, and it is the stated context goal
  C2  vram-reserve-gb 1.0 -> ~0.4     leaves ~300 MB per card at the end goal: ~1.3 GiB more resident
      (300 MB per card)               experts total, a low single digit percent gain
  C3  chunk scratch accounting        see A1-A3                                            conflict, not independent

  ordering: C1 before A1/A2/A3, C2 last, after the config is frozen, because packing competes with chunk scratch.
  The 512 MiB post-load headroom gate stays live for every boot; the 300 MB figure is the end goal, not a gate that
  can be met early. Do not lower NC_VRAM_HEADROOM_MIN_MIB to reach it. C2 is never run in the same boot as a new
  chunk size: if headroom shrinks, we must not be able to confuse the two causes.

4.4 group D, CPU and host policy

  id  change                            expected effect
  D1  --cpu-threads 4                   CPU mean is 6.9% at 7 threads, so this is expected neutral-to-negative;
                                        measure it because it frees cores for the samplers and the host app
  D2  host arena 24 / 26                same as A8, listed there
  D3  parallel expert pread             same as A7, listed there

5. WINDOW BUNDLES

Budget rules: 8k leg ~2.5 min, 16k leg ~4.5 min, 32k leg ~8.5 min, 120k leg 27 min at baseline and falling. Boot cost
is 51 s load plus 30-60 s gates plus a 60 s stop, so about 2 min per boot. A standard window is 4 h (the 20261228
fixedtotalram lock ran 22:23-02:30); hold back the last 30 min for teardown and the 8009 re-verify.

5.1 W1, config-only sweep, one binary, no rebuild

Every boot uses this fixed shell, and only the listed NC_* values change:

  common, identical in all W1 boots
    NC_BIN=out/window_binaries_20261228_fixedtotalram/standalone_gfx906_build/strata-nemochonk
    NC_MEMORY_MAX_GB=22 NC_MEMORY_MIN_GB=22 NC_MEMORY_SWAP_MAX_GB=0
    NC_HOST_TOTAL_GB=20 NC_EXTRA_ARGS='--host-experts-gb 22'
    NC_CTX=393216 NC_CHUNK=1024 NC_CPU_THREADS=7 NC_PROMOTE=3 NC_VRAM_RESERVE_GB=1.0
    NC_VRAM_HEADROOM_MIN_MIB=512 NC_MEMAVAIL_MIN_MIB=8192
    NC_PROBE=0 NC_CPUSET=0-2,4-7 NC_PORT=8010 NC_QWEN4_PORT=8009
    LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib, HSA_OVERRIDE_GFX_VERSION=9.0.6

  boot  exact deviation from common                              legs                                   cost
  1     none, control reproduction                              8k A, 8k B (run stamp), 16k, 32k        18 min
  2     NC_CHUNK=2048                                           8k, 16k                                  7 min
  3     NC_CHUNK=4096                                           8k, 16k                                  7 min
  4     NC_CHUNK=8192                                           8k only, abort if headroom under 512    2.5 min
  5a    NC_CTX=262144 plus the best chunk from boots 2-4        8k, 16k                                  7 min
  5b    NC_VRAM_RESERVE_GB=0.4, chip order unchanged              8k only, gate on headroom                2.5 min
        only after 5a shows headroom at reserve 1.0 with the new chunk
  6     120k confirmation, one probe leg                         one 120k prompt, max_tokens 16           27 min
  7     NC_HOST_TOTAL_GB=24 NC_EXTRA_ARGS='--host-experts-gb 26'  8k only, W4 abort monitor armed           2.5 min
  boots overhead, 8 boots at ~2 min                                                                     16 min
  planned total                                                                                        ~90 min
  slack inside a 4 h window for reruns, a second 120k, or a repeat control                             ~110 min

  Why this order: the control boot must be first and identical to the 20261228 boot so the 20% leg-to-leg variance
  seen in the profile window (52.7 then 66.5 tok/s on the same span) is measured in this window too, not inherited
  from an older boot. The 8k leg is the cheap discriminator, 16k confirms the trend is depth-stable, and only the
  winner pays for a 120k leg. Boot 5 was split into 5a and 5b on review: ctx and reserve must not move in the same
  boot, because both change VRAM headroom and would be indistinguishable if headroom moved.

  T-scaling check, run in boot 1 and nowhere else: 8k, 16k and 32k on the control config. At a flat read-bound rate
  all three should land at the same tok/s; if 32k is slower, attention and kv growth add a depth-dependent term that
  the 8k legs hide, and that term has to be measured before any 120k extrapolation is trusted. 32k at baseline is
  ~7-8.5 min, which is why it is one leg in one boot and not repeated per config.

  Prompt construction: out/nemochonk_window_20261229_nemochonk_prefill_profile/build_prompt_8192.py with TARGET set to
  8192, 16384 and 32768, cut from block 0 of the pinned chunk file with exact_span_end and counted with the real
  tokenizer. Block 0 holds 120,005 tokens, so all three spans fit without touching another block.

  How to keep boots comparable (each item is a step, not advice)
  - cold versus warm page cache: boot 1 leg A is the cold first request. Every later leg and every later boot carries
    a run stamp nonce of at least 50 characters (make_prompt_b.py does this) so neither the prompt cache nor a prefix
    cache can serve it. Record cached_tokens from the response usage block every leg; a nonzero value invalidates the
    leg as a prefill measurement.
  - page cache across boots: the model tree is 53 GB on nvme0n1p2, which has 31 GB free, so a full re-read cannot be
    cached anyway. State page-cache warmth in every leg record rather than trying to control it.
  - per leg, capture /proc/<pid>/io rchar and read_bytes before and after, plus the delta divided by leg seconds, and
    keep both numbers: rchar is bytes the process asked for, read_bytes is what came off storage. The gap is the
    page-cache share. Also keep the run's own start marker so an io delta is never attributed to the wrong leg.
  - GPU busy sampling: run_gpu_sampler.py at 0.25 s on card2 and card3 for the whole boot, one file per leg (the
    20261229 window overwrote leg A's CSV in place; write leg-tagged filenames this time).
  - clocks and power: run_clock_sampler.sh at 0.2 s, leg-tagged, so a compute-bound arm can be told apart from a
    read-bound one by sclk sitting at 1800 MHz.
  - one variable per boot, and never two variables that both move VRAM or both move the read path.

5.2 W2, compute arms, one rebuild carrying env toggles

  boot  binary                 arms inside the boot (env toggles, one leg each)
  1     new sha, all off       control 8k x2 to fix this build's own baseline
  2     same binary            NC_ARM_DP4A=1; then NC_ARM_DP4A=1 with NC_ARM_DENSE_CACHE=1; then NC_ARM_GROUP_W=16
  3     same binary            NC_ARM_LAYER_MAJOR=1 alone; then combined with the best arm from boot 2
  4     120k on the best single arm or the best pair                                      27 min at baseline

  These toggle names do not exist yet; they are part of the W2 build. Anything not made into a toggle (B2 rocBLAS
  table, B3 MMQ tiles, B4 mm-small-k, B7 arch class) is a build note with its own boot, and each such build owes an
  ldd check and a sha record before it is booted. Each env arm is one 8k leg (2.5 min). Attribution inside the boot
  comes from three independent signals per leg, see section 6, not from a profiler.

5.3 W3, read-path and confirmation (plan 1 h 30 min)

  A7 parallel pread/prefetch, measured as MiB/s with bytes/token held fixed; then A7 x best chunk; then one 120k
  confirmation of the full stack; then, if time remains, the first decode arm.

5.4 decode lane, after infill (separate window, do not mix)

  Starting point: 8.66 tok/s at 80k depth is the ONLY measured decode point on this model. Decode at 120k depth has
  never been measured. Target 30 tok/s, 3.46x, and it cannot be reached by a decode trick alone: at 120k depth the
  per-step expert traffic is set by the same bytes-per-token problem as prefill, so 30 tok/s at 120k needs both a
  bytes-per-token cut and MTP.
  MTP is off in the standing configuration: engine reports mtp=false, mtp_depth 3, load line mtp=0.0%. Enabling it is a
  standing configuration change and needs explicit operator sign-off, not an agent decision.
  Other levers: C2 packing and residency (fewer streamed experts per step), B1 dp4a for the decode GEMMs, B5 dense
  cache. Multi-request batching is a throughput question, not a latency one, and also needs sign-off.
  Milestones 12, 18, 24, 30 tok/s. The decode tail of every 120k confirmation leg (16 or more tokens) gives a free
  decode sample at depth, so the lane costs almost no extra window time until it needs its own arms.

6. WHAT EVERY LEG MUST RECORD (bundle proof standard, this is how progress toward 400 is proven)

  signal                 source                                              purpose
  engine line            [nc-http] SSE pp=.. (tok/s) tg=.. hit=.. mtp=..   primary number, plus cached_tokens from the
                                                                             response usage block
  bytes per token        /proc/<pid>/io rchar and read_bytes deltas, both     A1-A8 proof; rchar vs read_bytes separates
                                                                             page-cache served traffic from storage traffic
  read rate              read_bytes delta / leg seconds                      A7 proof, MiB/s not tok/s
  card busy shares       run_gpu_sampler.py at 0.25 s, both cards             read-bound vs compute-bound discriminator
  clocks and power       run_clock_sampler.sh at 0.2 s                        confirms sclk 1800 MHz when compute-bound
  VRAM post-load         headroom per card after load and at peak             gates, and the 300 MB packing goal
  host memory            min avail, VmHWM, VmSwap, scope peak                 W4 floor and arena headroom
  gates                  run_state_snapshot.sh: card2 kernel lines 104,      fault detection
                         resets, queue resets, ring page0 timeouts
  identity               binary sha, all NC_* env, chunk file sha            reproducibility

  read-bound verdict rule for a leg: read-bound if the both-busy share is under 10% and mean busy on card3 is under
  60% at a read rate near the ceiling. compute-bound if both-busy is over 50% and sclk sits at 1800 MHz. Report the
  verdict with the tok/s, never the tok/s alone.

  measurement gap, and the cheapest way to close the bytes half of it
  There is no per-stage profiler for a single-stream prefill today. STRATA_P4_TIMING / STRATA_P4_TRACE instrument only
  the pipelined batch pump in src/program/generate.cpp and do not cover this path (verified in the 20261229 profile
  window). NCX_WY_PROF covers the WY attention kernel only, from engine/src/nemochonk/nc_kernels.cu:2249. rocprofv3
  exists only at /opt/rocm/bin (ROCm 7.x) while the engine links 6.1.0, so a trace is not a dependable dependency.
  Recommendation before W2: the counters already exist and are already incremented. req_stats->host_file_streams and
  req_stats->host_file_stream_bytes are declared at engine/src/nemochonk/nc_engine.hpp:124 and incremented at
  engine/src/nemochonk/nc_engine.cu:2377-2378, on the per-expert read path. They are currently not printed anywhere in
  nc_main.cpp, so the cheapest useful change is to print both on the request line next to pp/tg. That gives
  bytes-per-token per request with no new instrumentation and no profiler, which is exactly what the A group needs.
  After that, only if an arm's effect is smaller than the measured 20% leg variance, add env-gated phase accumulators
  in the NCX_WY_PROF style (read, dequant, gemm, attention, kv). Without either, an arm whose effect is under that
  variance cannot be proven and must not be claimed.

7. GATES, ABORT AND ROLLBACK

  gate                                  value                          action on breach
  W4 MemAvailable floor                 2048 MiB                       abort the leg, stop, record avail at abort
  VRAM headroom per card                512 MiB, now                 abort the boot, do not lower the gate for 300 MB
  card2 baseline kernel lines           104 (boot baseline)           any change: stop, record, do not continue
  GPU resets / queue resets / page0     0 / 0 / 0                     stop window, keep the evidence
  engine VmSwap                         0 kB                          if it swaps, the host plan is over-committed
  prod 8009                             healthy and serving before    never stop or restart it from this lane. The Qwen4
                                        and after every boot          lane restarted it at 00:06 on 20261229, so verify
                                                                      with a real completion each time, not health only
  window lock                           gfx906-window-owner.lock      take it, record boot_id and clock digest, release
                                                                      at close
  stop procedure                        journal/stop_dflash2_probe_window_20261227.sh only (sha a3050d53)
                                        never pkill -f, never pgrep -f, per the box rules

  rollback: the control binary 558f2c9b stays on disk and is the fallback for every W2/W3 boot. Each new build is
  recorded with sha256 and checked with ldd on the production library path
  (LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib) before it is booted: libhipblas.so.2,
  libamdhip64.so.6 from /opt/rocm-6.1.0/lib, librocblas.so.4 from the xnack tree. A build that does not match is not
  booted at all.

8. HOW TO MEASURE 400 AT 120k WITHOUT BURNING THE WINDOW

  1. Iterate at 8k. 2.5 min per leg, about 12 legs per half hour. Bytes/token and read rate are depth-independent in
     the current read-bound model, so a config that halves bytes/token at 8k is expected to halve them at 120k.
  2. Confirm the trend at 16k, and once at 32k in the control boot. 4.5 and 8.5 min; catches any depth-dependent term
     (attention, kv growth) that the 8k legs hide. If 32k is slower than 8k on the control, scale every extrapolation.
  3. Cost of a 120k confirmation, for planning: seconds = 120000 / (best measured tok/s). At 74.8 that is 1604 s
     (26.7 min); at 100 it is 1200 s; at 150 it is 800 s; at 200 it is 600 s; at 300 it is 400 s; at 400 it is 300 s.
     Add a few seconds for the 16 decode tokens.
  4. Skip rule: if the best arm in the window is below 100 tok/s at 8k and 16k, do not spend a 120k leg on it. Use the
     remaining budget for the control 120k baseline instead, because the at-depth baseline is the number the whole plan
     is missing, and a 27 min control leg is worth more than confirming a 40% win that cannot reach the target.
  5. Spend a 120k leg only on a config that already shows the effect twice, and only once per window unless the next
     config is clearly better. Confirmations get cheaper as the milestones land.
  6. Use the 120k leg's decode tail as the decode-lane sample. It is free.
  7. If two 120k confirmations are ever both needed in one window, they must be on separate boots unless the regime
     tool is used with cycles=1 twice, and the second must carry a run stamp so no prefix or prompt cache is reused.

  falsification test to run first, boot 1 in W1: if bytes/token stays at ~4.3 MB when chunk goes 1024 -> 2048 -> 4096,
  then expert reading is not chunk-amortised in the current code and no config work reaches 400. In that case A4
  layer-major super-chunk and A7 parallel pread become the only paths, and the plan reorders to put builds first.

8.1 120k cross-check against the pinned regime runner

  The regime is tools/nemochonk_benchmark_regime.py: --cycles 3 --infill-tokens 120000 --max-tokens 2000 with the
  pinned chunk file, one boot, one context, each turn's prompt being the previous turn's messages plus the next block.

  exact arithmetic at the measured baseline rates
    one 120k prefill        120000 / 74.8        = 1604.3 s
    one 2000-token decode   2000 / 8.66          = 230.9 s
    one full cycle                                = 1835.2 s = 30.6 min
    three cycles                                  = 5505.5 s = 91.8 min

  So the full fixed regime is a 92 min commitment per boot at baseline, before per-turn overhead, and it produces only
  three prefill samples. That is why the fixed regime is the FINAL benchmark and not the iteration tool.

  Shortening it for speed work, and the rules question. Rule 45/46 says the operator defines the testing regime and
  agents do not change it. A separate speed probe is not a regime change, and is allowed, provided all four hold:
    - it is a different request, clearly labelled a probe: the same pinned block 0 cut to 120,000 tokens, max_tokens 16,
      temperature 0, seed 1, with a run stamp so nothing is cached;
    - it is never quoted as the regime number, and the regime keeps running unchanged for the record and for final
      benchmarks;
    - the regime's own gates (block size, distinct blocks, prefix reuse, prompt_fits) and the W1/W2 window gates all
      stay live on the probe legs too;
    - shortening the regime itself (fewer cycles, smaller --infill-tokens, smaller --max-tokens) is a regime change and
      needs the operator's explicit sign-off. Do not do it silently, and do not report a shortened run as the regime.
  A 120k probe at baseline costs 1604 s + a few seconds = about 26.8 min, against 92 min for the regime.

9. OPEN ITEMS NEEDING OPERATOR SIGN-OFF

  - chunk size is a regime parameter. Testing 2048/4096/8192 is authorised as candidate research; adopting one as the
    standing regime is the operator's call.
  - B6 FP16-in/out prompt GEMM changes rounding. Parked until signed off.
  - A4 and A5 change accumulation order. They will be gated with a temp-0 warm comparison before any number is quoted.
  - C2 packing to 300 MB per card is the end goal; it lowers margin on every later boot and will not be attempted
    before the chunk and ctx choice is frozen.
  - MTP for the decode lane is off in the standing configuration, and 30 tok/s at 120k needs it. Sign-off required.
  - Shortening the fixed regime for speed work, as opposed to adding a separate probe: sign-off required.

10. NOT TESTED / UNKNOWNS IN THIS PLAN

  - 120k at-depth prefill has never been measured on this box. The 1604 s figure is arithmetic from the 80k number.
  - The read-bound model is derived from two measured points (35.3 GB over the active span of 8213 tokens at 353 MiB/s)
    and one 80k consistency check. It is not proven; boot 1 in W1 is designed to break it.
  - The whole-leg figure (58.5 GB, 6.8 MB per token) includes traffic outside the prefill span and is deliberately
    excluded from the model. If the two figures are ever compared directly, they will disagree and the comparison is
    wrong, not the model.
  - The compute ceiling (~330 tok/s at fp32 rate) is a planning estimate from the pair's nominal 13.4 TFLOPS per card
    and a 30B active parameter count that has not been counted from the GGUF. No measurement supports it yet; it exists
    only to justify why dp4a is in the plan.
  - B1 dp4a is committed and parity-proven, but its prefill throughput is unmeasured, and static reading suggests the
    macro is reached only on the Strata S_K GEMV path, not on the 393 K-quant linears per chunk. That reading is
    unconfirmed and should be checked before a window is spent on the arm.
  - Box state at plan time: MemTotal 62 GiB, MemAvailable 27-30 GiB, swap 2-3 GiB in use, model tree 53 GB on
    /mnt (nvme0n1p2, 31 GB free), so page-cache benefit from a larger host arena is bounded in practice. The model
    cannot be fully page-cached at these sizes.
  - No leg in this plan has been run. Every number above is either quoted from the evidence files named in section 1
    and 2, taken from commit 478a4f1358, or labelled an estimate.
