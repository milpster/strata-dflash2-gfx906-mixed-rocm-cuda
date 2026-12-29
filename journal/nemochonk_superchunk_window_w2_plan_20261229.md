NemoChonk W2 window plan: layer-major super-chunk, stream stats and rocBLAS table, 2026-12-29
revision 5, APPROVED by Oracle (rev 4, 591 lines) with two wording notes and a citation refresh applied.
Only file changed.

status: PLAN PLUS RESULT. Sections 1 to 7 unchanged apart from the two RESOLVED notes (front matter, 2.2).
The window RAN on 2026-12-29 15:32 to 17:48 and section 8 is its result: super-chunk slows at every S,
correctness gates NOT ESTABLISHED because the baseline is not reproducible (rule 55), rocBLAS table 12 rows
7 tuned with request-level worth unmeasured. No default changed, nothing staged or committed.

revision history
  rev 1  424 lines, 12 defects.
  rev 2  519 lines, 8 defects: clean-tree gate unpassable, wrong definition count, S=16384 arithmetic
         double-subtracted, carrier sum 80 B short, C1b vacuous at 8k, b5 billed three legs while listing
         two and mislabelled its Tmax multiple, false needle-harness claim, wrong gate cadence.
  rev 3  547 lines, 3 defects: C3 asserted that no fall-through line may appear, which rejects every correct
         S boot because the 2-token template tail always falls through; C5 used a 16k label whose measured
         prompt is 14,020 tokens, below S; and C5's "12 runs" was 3 prompts sent twice, which does not
         re-prefill.
  rev 4  C3 gates the prefill segment only and records the tail fall-through as expected; C5 gates on the
         measured prompt_tokens >= S + 2 and uses 12 DISTINCT prompts or states 3 of 3; b4 and the core wall
         carry the C1b cost; citations refreshed again; the reason the throwaway request works is written down.
  rev 5  APPROVED. The expected tail reason is matched on the substring "the prompt has 2 tokens," and its
         tail is the S value in parentheses, "(8192)" or "(16384)", not a fixed text. C3's comparison leg is
         "the same binary, a separate S=0 boot", which is what 4.1 requires. Citations refreshed. The
         operator's autonomous mandate is recorded as covering the C4 substitute.

HOW TO READ THE LINE CITATIONS. Every nc_*.cu, nc_*.hpp and nc_main.cpp number below was read from the WORKING
TREE on 2026-12-29, which is dirty and still moving (three tracked modifications). Before the build, re-read
each cited line against the committed HEAD and correct the note if it moved. The gate is on that commit, never
on this tree.

Tree facts at review time
  HEAD ba6695123b. git status --porcelain --untracked-files=no prints 3 entries: engine/src/nemochonk/
  nc_engine.cu, nc_engine.hpp and nc_main.cpp are modified and uncommitted. Untracked items (this plan file,
  notes/oracle_prefill_lane/, run/*.o, run/obj-superchunk/, run/*.json) are not tracked edits and this lane
  may not commit them.
  Super-chunk code in the working tree, as read for this revision:
    nc_engine.cu:7366      bool NcEngine::forward_superchunk(...)   the only qualified occurrence
    nc_engine.cu:7053      return forward_superchunk(...)           the call, unqualified
    nc_engine.cu:7034-7058 the request gate, its reason strings and the once-per-reason print (:7054-7058)
    nc_engine.cu:5756      the load line
    nc_engine.cu:5747      the does-not-fit refusal
    nc_engine.cu:5519      the --dump-taps refusal
    nc_engine.cu:68-80     nc_superchunk_row_bytes, :82-85 nc_superchunk_bytes
    nc_engine.cu:6661      NcEngine::reset_state
    nc_engine.hpp:184-213  NcPrefixKvTracker::on_trunk_write, including the checkpoint erase
    nc_engine.hpp:474      the declaration, unqualified member name
    nc_main.cpp:918-929    --superchunk, :1103-1112 NC_SUPERCHUNK
  git show HEAD:engine/src/nemochonk/nc_engine.cu | grep -c forward_superchunk  ->  0 at plan time; the commit
  did not exist then, so G2.1 was the plan's first hard dependency. RESOLVED: it is 2 at 8c93e80d98 and later,
  and the tree was tracked-clean from 5d267d616c, so G2.1 passed before the build and before every boot.

Source documents
  design            journal/nemochonk_layer_major_superchunk_prefill_design_20261229.md (rev 4)
  A1 stats          journal/nemochonk_stream_stats_instrumentation_20261229.md
  table producer    journal/nemochonk_rocblas_table_producer_20261229.md
  table hook        journal/nemochonk_kq_dense_rocblas_tuning_hook_20261229.md
  W1 window         out/nemochonk_window_20261229_prefill_config_bundle_w1/window_summary.txt
  lock protocol     journal/gpu_window_host_ram_budget_and_device_local_probe_20261228.md section 1.6
  launcher          journal/start_dflash2_probe_window_20261227.sh sha ffd75534c1fd3d86
  stop              journal/stop_dflash2_probe_window_20261227.sh sha a3050d53bd237628
  needle harness    tools/needle_bench.py


1. WINDOW IDENTITY, LOCK, NOTIFY, STOP, PORT, ENVIRONMENT

window_id        20261229-nemochonk_superchunk_stream_stats_and_rocblas_table_w2
owner            nemochonk-window-owner
evidence dir     out/nemochonk_window_20261229_superchunk_stream_stats_and_rocblas_table_w2
lock file        /mnt/srcds/Strata/run/gfx906-window-owner.lock
port             8010. 8009 is Qwen4/swift prod and this lane never stops or restarts it. The launcher refuses
                 to share it at journal/start_dflash2_probe_window_20261227.sh:82. The box rule "the engine
                 always serves on 8009" belongs to the Strata prod lane; a NemoChonk probe cannot take it while
                 swift runs there, so 8010 plus a verified 8009 health and completion check is the standing
                 convention (W1 ran the same way).
window length    at most 3 h declared. Core work about 62 min including the authorised C1b run (4.3); the
                 needle set and b5 are conditional.
cards            card2, card3. CPU set 0-2,4-7, core 3 left to the card2 irq.

1.1 Lock, before any other action
  mkdir -p out/nemochonk_window_20261229_superchunk_stream_stats_and_rocblas_table_w2
  cp /mnt/srcds/Strata/run/gfx906-window-owner.lock <evidence>/lock_before.txt   (must say owner=none)
  write the lock with exactly these lines:
    owner=nemochonk-window-owner
    window_id=20261229-nemochonk_superchunk_stream_stats_and_rocblas_table_w2
    created=<ISO 8601>
    window_end=<ISO 8601>
    purpose=<one line: identity arm and S=16384 arm, A1 stream stats, rocBLAS table>
    binary_sha256_control=558f2c9bbc3fb3c109b558c2e5e1ec909674a3c3bf4f674ad1c9a0262ad2e9f8
    binary_sha256_w2=<filled at build time, see 2.4>
    binary_commit_w2=<git rev-parse HEAD of that build>
    port=8010
    not_doing=no tracked code edit of this lane, no stage, no commit, no stop or restart of 8009, glimmer
              is parked and is not contacted
  Copy it to <evidence>/lock_at_open.txt. No boot before the lock says this window owns the cards.

1.2 Notify before the first boot
  Qwen4 session ses_d52ddaec5ffeyPsu0SzOGtveuy. State window_id, window_end from the lock and port 8010, and
  ask for confirmation that no 8009 stop or restore, no 8101 benchmark and no other exclusive-card work falls
  inside window_end. The variant id ending ...Psz0... in older notes is wrong.
  Glimmer ses_d580506bbffeFBaoX96E1u7JEp is parked: not contacted, and the lock says so.
  Until Qwen4 answers, the window is not open. No answer in 10 min: report and wait.

1.3 Stop path, the only one permitted
  journal/stop_dflash2_probe_window_20261227.sh sha a3050d53bd237628, through the W1 wrapper run_stop.sh,
  which first copies run/nemochonk-probe-8010.log to <boot>_engine.log because the launcher truncates that log
  on the next boot. Never pkill -f, never pgrep -f.
  A stop whose 8009 completion times out while health stays ok has a W1 precedent (boot b7). Record it, retry
  the completion at most three times, never restart 8009.
  On close: cp the lock to <evidence>/lock_at_close.txt and write owner=none with a release line carrying the
  numbers, as W1 did.

1.4 Environment, every boot
  NC_PROBE=0                    probe off. A probe is a load-time super-chunk refusal (nc_engine.cu:5500
                                region), so every W2 boot runs probe off. With NC_PROBE=0 the launcher also
                                skips its strings gate, start_dflash2_probe_window_20261227.sh:86-94.
  NC_CTX=262144
  NC_CHUNK unused               ignored when NC_PROBE=0; the chunk goes through NC_EXTRA_ARGS
  NC_EXTRA_ARGS='--host-experts-gb 22 --chunk 8192'
  NC_PROMOTE=3
  NC_VRAM_RESERVE_GB=1.0
  NC_HOST_TOTAL_GB=20
  NC_MEMORY_MAX_GB=22 NC_MEMORY_MIN_GB=22 NC_MEMORY_SWAP_MAX_GB=0
  NC_MEMAVAIL_MIN_MIB=16384     refuse-before-boot gate; the launcher default 8192 is too low for a 22 GiB
                                scope on a box also running Qwen4 (idle MemAvailable was 32825 MiB in W1)
  STRATA_NC_STREAM_STATS=1      A1 stats, read once at nc_engine.cu:57 into a function-local static. See 1.5:
                                only a binary that CONTAINS the string can emit the lines at all.
  NC_SUPERCHUNK=<S>             the engine reads it at nc_main.cpp:1103-1112 when --superchunk is absent; an
                                explicit --superchunk wins; absent or 0 is off. Variables on the systemd-run
                                invocation do reach the engine (checked 2026-12-29: FOO=bar through
                                "systemd-run --user --scope ... sh -c 'echo $FOO'" printed bar).
  NC_CPUSET 0-2,4-7 and NC_RADEON_CARDS "card2 card3" stay at their defaults.
  LD_LIBRARY_PATH and HSA_OVERRIDE_GFX_VERSION=9.0.6 are set by the launcher at :206-208; never export a
  different pair in front of it.

1.5 Which boots can carry A1 stats
  The control binary predates the A1 commit. Checked 2026-12-29:
    strings -a out/window_binaries_20261228_fixedtotalram/standalone_gfx906_build/strata-nemochonk
      STRATA_NC_STREAM_STATS   0 matches
      [nc-stream]              0 matches
  and 558f2c9b was built before commit 978ef768ae, the A1 commit. So b1 emits NO A1 rows: setting the variable
  there is inert and must never be recorded as "enabled". A1 rows exist only on new-sha boots (b2, b2t, b3, b4,
  b4x, b5). W1's table columns keep their meaning; b1's A1 columns stay empty.

1.6 Gates live for the whole window
  MemAvailable abort floor      2048 MiB, NC_ABORT_FLOOR_MIB (W1 low 9233)
  VRAM headroom post-load       512 MiB per card (W1 min 924/930)
  card2 kernel lines            104 at boot baseline; any change, stop and record
  GPU resets / queue resets     0 / 0; ring page0 timeout or device lost, stop the window
  engine swap                   VmSwap 0 kB from /proc/<pid>/status and the scope cgroup's
                                memory.swap.current at 0. Box-wide swap is informational only (5.6)
  scope memory                  memory.peak from the cgroup after each boot. W1's b9_120k_scope.txt read
                                memory.peak=23622320128 against memory.max=23622320128, oom_kill 0
  cached_tokens                 0 in every measured leg and every needle run, asserted from usage


2. THE BINARY THIS WINDOW RUNS

2.1 Control, on disk, reference only
  out/window_binaries_20261228_fixedtotalram/standalone_gfx906_build/strata-nemochonk
  sha256 558f2c9bbc3fb3c109b558c2e5e1ec909674a3c3bf4f674ad1c9a0262ad2e9f8 (re-hashed 2026-12-29, matches)
  ldd on the production library path re-checked today: libamdhip64.so.6 and libhipblas.so.2 from
  /opt/rocm-6.1.0/lib, librocblas.so.4 from /home/srcds/rocm-gfx906-xnack/lib, nothing "not found".
  strings counts today: --host-experts-gb 10, --host-total-gb 9, --dflash2-multi-gpu 5, --chunk 9,
  --vram-reserve-gb 2, --superchunk 0, STRATA_NC_STREAM_STATS 0.
  It predates both 978ef768ae (A1) and 478a4f1358 (gfx906 dp4a), so it is a same-day reference for this box's
  state and not a byte-level control for the new sha, and it carries neither a super-chunk nor A1.

2.2 What the build must come from
  The super-chunk code must be COMMITTED. The gate is the committed blob, not the working tree:
    git -C /mnt/srcds/land-nemochonk/merge rev-parse HEAD                       -> <head>
    git -C /mnt/srcds/land-nemochonk/merge status --porcelain --untracked-files=no   -> must print NOTHING
    git -C /mnt/srcds/land-nemochonk/merge show HEAD:engine/src/nemochonk/nc_engine.cu \
      | grep -c 'forward_superchunk'                                            -> must be >= 1
  Untracked entries are expected and are not a failure: this lane's own plan file, notes/oracle_prefill_lane/,
  run/*.o, run/obj-superchunk/ and run/*.json all sit untracked and this lane may not commit any of them. Only
  TRACKED modifications block the build, because they are the only way the binary can differ from the commit
  it is recorded under.
  At plan time: 3 tracked modifications and the HEAD blob had 0 forward_superchunk, so BOTH halves failed.
  RESOLVED before the window: the implementation lane committed 8c93e80d98, HEAD blob count is 2, and the
  tracked tree was clean from 5d267d616c onwards, so both halves passed before the build and before each boot
  (build_gates.txt). The untracked list is copied into BUILD_NOTES for the record
  with a note that it was not gated.

2.3 Build command, exact
  New build directory out/window_binaries_20261229_superchunk/standalone_gfx906_build. A build into an
  existing tree is a no-op and proves nothing, hence a new directory.

  configure (out/window_binaries_20261229_superchunk/configure.sh, backgrounded):
    PATH=/opt/rocm-6.1.0/bin:$PATH taskset -c 0-7 nice -n 10 cmake \
      -S engine/src/nemochonk -B out/window_binaries_20261229_superchunk/standalone_gfx906_build -G Ninja \
      -DNEMOCHONK_HIP=ON -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
      -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 \
      -DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include" \
      -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF
  Same flag set that produced 558f2c9b, from out/host_total_cap2_gfx906_20261228/configure.sh and
  out/window_binaries_20261228/configure_standalone_gfx906.sh, which agree. Without -DNEMOCHONK_HIP=ON the
  standalone project takes the CUDA branch and nvcc compiles nc_engine.cu; without the gcc-15 pin and the
  -isystem the HIP compile fails on '__normal_iterator' or '__builtin_amdgcn_wavefrontsize'. Both are recorded
  failures on this box. Configure must log "strata-nemochonk: HIP 6.1.40091 targets = gfx906"; no such line,
  stop.

  build (out/window_binaries_20261229_superchunk/build.sh):
    PATH=/opt/rocm-6.1.0/bin:$PATH taskset -c 0-7 nice -n 10 cmake --build \
      out/window_binaries_20261229_superchunk/standalone_gfx906_build -j 6 --target strata-nemochonk -- -k 0
  Measured: BUILD_TARGET=strata-nemochonk BUILD_EXIT=0 WALL_S=32 at -j 6
  (out/window_binaries_20261228/standalone_pass.status). A cold tree adds configure; allow 5 min, backgrounded.

2.4 Accept or reject the build, all before any boot
  G2.1 source state. status --porcelain --untracked-files=no empty, HEAD recorded, and
       git show HEAD:engine/src/nemochonk/nc_engine.cu | grep -c forward_superchunk >= 1.
       Fails today. Own artefacts stay untracked and are listed, not gated.
  G2.2 definition count. The qualified name appears ONCE, in the definition:
         grep -c 'NcEngine::forward_superchunk' engine/src/nemochonk/nc_engine.cu   expect 1 (tree: :7366)
       The header declares the unqualified member at nc_engine.hpp:474 and the call at nc_engine.cu:7053 is
       unqualified, so a count of 2 would be a different tree, not a better one. Also record
         grep -c 'forward_superchunk' engine/src/nemochonk/nc_engine.hpp                expect 1
         grep -c 'forward_superchunk' engine/src/nemochonk/nc_engine.cu                 expect 2 (call +
                                                                                        definition)
       Zero on the first line: REJECT, no boot.
  G2.3 sha256sum the binary; copy it once to out/sha_proof_20261229_superchunk/.
  G2.4 strings -a <bin> | grep -c -- '--superchunk'      expect >=1  (0 = REJECT)
       strings -a <bin> | grep -c -- 'NC_SUPERCHUNK'     expect >=1
       strings -a <bin> | grep -c -F -- 'STRATA_NC_STREAM_STATS'  expect >=1 (0 = no A1 rows possible)
       and re-record --host-experts-gb (10 on the control), --host-total-gb (9), --dflash2-multi-gpu (5),
       --chunk (9), --vram-reserve-gb (2). Counts may differ from the control; none may be 0.
  G2.5 ldd under LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib: the three libraries
       above and nothing "not found". Anything else: the binary is not booted.
  G2.6 load line, matched on a stable prefix. The real text (nc_engine.cu:5756, working tree) is
         [nc] super-chunk: S=%d sub=%d (%d sub-chunks), carrier %.0f B/token = %.1f MiB on GPU %d, %.1f MiB
         free after it
       Gate: the boot log contains a line starting with the literal prefix "[nc] super-chunk: S=". Record the
       line verbatim into <boot>_superchunk_line.txt. Missing prefix after an S boot: REJECT, no tok/s from
       that boot. A refusal instead ("does not fit on GPU ...", nc_engine.cu:5747) is a recorded refusal, not
       a crash: stop that boot and keep the MiB.
       Expert counts come from "[nc-http] model=... vram_experts=%d/%d" (nc_http_server.hpp:767) and the hello
       payload (:832), never from the load line.
  All six go into BUILD_NOTES.txt with the configure and build logs.
  Also build nc_unit_test in the same directory (--target nc_unit_test) and record the result; it is defined in
  that project at engine/src/nemochonk/CMakeLists.txt:226-238.


3. ROCBLAS TUNING TABLE

3.1 The switch is per boot
  STRATA_NC_ROCBLAS_TUNING is read once per device state and cached (nc_rocblas_tuning.hpp:297, :305,
  shared.loaded), so unsetting it inside a running engine does nothing. The table gets its own boot, compared
  against the same sha's non-table boot at the same prompt: b2 (S=0, no table, 16k) against b2t (S=0, table,
  16k). STRATA_NC_ROCBLAS_VERBOSE=1 on the table boot prints the loaded-row line; record it.

3.2 Generate, with the unusable shapes dropped upfront
  Producer: out/tune_rocblas_check/tune_rocblas, built 2026-12-29 03:43 from tools/hip/tune_rocblas.cpp at
  ba6695123b, carries --nemochonk-out and --nc-tokens. Rebuild only if missing:
    clang++ -x hip --offload-arch=gfx906 --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 \
      -isystem /opt/rocm-6.1.0/include -I/opt/rocm-6.1.0/include -Wall -Wextra -c tools/hip/tune_rocblas.cpp
      -o out/tune_rocblas_check/tune_rocblas.o      then link -L/opt/rocm-6.1.0/lib -lrocblas -lamdhip64
    No CMake target exists for it in this tree.
  Run under LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib so the table is calibrated
  against the rocblas the engine loads and so --nc-check's library-path comparison (nc_rocblas_tuning.hpp:159)
  matches.

  M = 8192 only: every W2 leg uses --chunk 8192, so every full chunk is M=8192 in both loops. Only a partial
  tail (34 tokens at 8226 and 16416, 5317 at 120005) has no key and runs the default kernel.

  Drop {262144,3072} upfront: at M=8192 in the f32 output dtypes C alone is 4 B/elem x 8192 x 262144 = 8.0 GiB
  on device, W 3.0 GiB, host W+ref+got about 19.1 GiB, next to Qwen4 on a 16 GiB card, and prefill never uses
  that row: the output head runs at M=1 (nc_linear_f32(..., 1, ...) in the chunk-major loop and in
  forward_superchunk). The producer's built-in list is REPLACED by an explicit --nc-shape list
  (tools/hip/tune_rocblas.cpp:561), so write every built-in (n, k) pair except {262144,3072} for dtypes f32,
  f16, bf16, bf16_f32, f16_f32 at m=8192 into <evidence>/rocblas_table/shapes.txt, pass them all, and expect
  5 dtypes x 22 shapes = 110 keys.
  Record the avoided peaks: about 11.1 GiB device, about 19.1 GiB host. Check MemAvailable before running and
  keep the window engine-free while it runs.

3.3 Parity gate before the table is used
    out/tune_rocblas_check/tune_rocblas --nc-check <the generated file>
  run under the production LD_LIBRARY_PATH. Pass = closing line "nc check: N rows, 0 failures" and every
  per-row line "ok". Any FAIL: the table is not used, the failure is recorded, no table boot happens.

3.4 Honest limit next to any table number
  The header fires from nc_bf16_linear / nc_bf16_linear_f32, and from the KQ sites only if the KQ hook is in
  the same commit. gfx906 has bf16_tc=false and fp32_prefill=true, so the dense Q8_0 linears take
  nc_kquant_linear/_f32. Record at build time:
    grep -c 'nc_tuning::launch' engine/src/nemochonk/nc_kquant_kernels.cu     (12 in the working tree)
  If 0, the table loads and cannot fire on this box: the row reads "table inert on gfx906", never "no gain
  from the table". The producer source still says the rows are inert on gfx906
  (tools/hip/tune_rocblas.cpp:320-330 and the written header at :577-579); that comment is stale now that the
  KQ hook exists. This lane does not edit it; the record names it and relies on the grep above.


4. LEGS, ORDER AND WALL

4.1 Rules
  One variable per boot. S is a load option and the rocBLAS switch is load-cached, so every S value and every
  table state is its own boot.
  Order: the table first (engine-free), then the control, then the new sha at S=0, then the identity arm, then
  the larger S. Every correctness gate precedes every tok/s number.

4.2 Measured cost units, all W1, same box, 2026-12-29
  boot + load           50 s wall, "Loaded in 41.86s" (b5a boot log)
  stop + verify         20 s
  8k leg (8226 ptok)    101 s (l5a_8k)
  16k leg (16418 ptok)  165 s (l5b_16k)
  120k leg              1135 s (l9a_120k at 106.6 tok/s)
  512 greedy at 8k      345 s     512 greedy at 16k  410 s (165 s prefill + 244 s at about 2.1 tok/s)
  throwaway request     110 s (an 8k stamped leg, full prefill)
  needle run            17,243 tok  about 190 s (167 s prefill at about 103 tok/s + 40 tokens at about 1.9)
                        21,009 tok  about 225 s     28,755 tok  about 300 s     48,000 tok  about 490 s

4.3 The legs
  boot  binary        S       table  legs                                                    wall
  W0    none          -       -      generate + --nc-check, engine-free, 5-20 min (unmeasured)
  b1    558f2c9b      off     -      lw1a 8k, lw1b 16k. Reference only: no A1 rows in this
                                     binary (1.5), it predates dp4a, no super-chunk flag       50+101+165 = 316 s
  b2    w2 sha        0       no     lw2a 8k, lw2b 16k, then the C1/G5 reference pair: two
                                     512-greedy at the 16k prompt plus one throwaway          50+101+165+920 = 1236 s
  b2t   w2 sha        0       yes    lw2t 16k with the table and VERBOSE, vs lw2b             50+165 = 215 s
  b3    w2 sha        8192    no     lw3a 8k (8226 = 8192 + 34), lw3b 16k (16418 = 2S + 34),
        identity                     then the C1 pair at 16k plus throwaway                     50+101+165+920 = 1236 s
  b4    w2 sha        16384   no     lw4a 16k (16418 = S + 34), lw4b 8k fall-through (T < S
                                     must print its reason and reproduce chunk-major), and the
                                     C1b greedy vs b2 (AUTHORISED, see C4)                         50+165+101 = 316 s
                                                                                                +410 = 726 s with C1b
  b4x   w2 sha        16384   no     lw4c 120k, only if lw4a >= 110 tok/s                      +1135 s
  b5    w2 sha, chunk 4096 (optional, design-faithful small-S series at 1x and 2xTmax):
                                     lw5a chunk 4096 S=0 16k, lw5b chunk 4096 S=4096 (1xTmax,
                                     identity), lw5c chunk 4096 S=8192 (2xTmax)               50+3x189 = 617 s
  NW    w2 sha        best    no     needle_bench.py at 20k+, 3 of 3 per arm, or 12 distinct
                                     prompts on one arm if time allows (5.4 C5)                2x570 = 1140 s, or
                                                                                                3615 s for 12

  Core with the authorised C1b run: 316+1236+215+1236+726 = 3729 s = 62 min. Without C1b, b4 is 316 s and
  the core is 3319 s = 55 min. Plus W0 5-20 min, plus lock, notify and writes 25 min: about 1 h 30 min to
  1 h 50 min. With b4x: about 2 h 05 min. b5 (10 min) and the needle set (19 min for two 3-of-3 arms) only if
  every correctness gate passes and time remains; the 12-prompt needle set is 60 min per arm and does not fit
  unless b4x and b5 are both dropped. Declare window_end = created + 3 h and close early.

4.4 Why the identity arm comes first
  S == Tmax must reproduce the S=0 loop row for row. Every offset bug (design risk R2: base pointer in pass A
  or D, pos_start of the KV append, row_off of the router) shows up as rows 2.. differing while row 1 looks
  right. C1 in 5.4 decides that before any tok/s number is written, and b4/b5 run only if C1 passes.

4.5 The 120k gate, stated plainly
  b4x runs only if lw4a >= 110 tok/s. This is a cost/benefit cutoff, not a noise threshold: the leg costs
  19 min and W1 measured 105.0 at 16k against 106.6 at 120k, so a 16k result at or below the W1 16k number says
  the depth leg would confirm an absent gain. W1's within-boot spread was 1.27x (l1a 52.4 against l1b 66.3),
  far wider than 4.8%, so no noise argument is made for this number. If a threshold with a measured basis is
  wanted, derive it from this window's own same-boot repeats, which is why every S boot carries two sizes.

4.6 What W2 does not measure, and why
  The 4xTmax arm (S = 32768 at chunk 8192) is DEFERRED out of scope. Its carrier is 32,768 x 63,936 B =
  1,998.0 MiB per card, about 44.8 slot-sets, about 627 experts per card, leaving roughly 2,156 - 627 = 1,529
  experts per card: a residency loss of about 29 percent of the expert cache on a card that already streams. It
  is a separate boot with operator sign-off, in the same class as the 300 MB reserve target (design 9).
  S = 16384 already tests the 2xTmax case design 5.3 step 3 asks for. Consequence: 4xTmax has no distribution
  gate and no needle arm in W2.


5. GATES PER LEG, MEMORY, PROMPTS, CORRECTNESS LADDER

5.1 Prompts
  Source: block 0 of out/window_binaries_20261227/nemochonk_regime_chunks.json, sha256 9d4f8acc..., cut by
  exact_span_end (tools/nemochonk_benchmark_regime.py:244). W1 request files reused: prompt_8192.json (8226
  prompt tokens), prompt_16384.json (16418), prompt_120000.json (120005); max_tokens 16, temperature 0,
  seed 1, stream true, reasoning_effort none.
  Derived files, written into the window dir and recorded:
    req_g5_512.json       prompt_8192.json with max_tokens 512 (8k-size greedy runs only)
    req_g5_512_16k.json   prompt_16384.json with max_tokens 512, THE C1/G5 body at S >= 8192
    req_throwaway.json    a stamped request used to move the prefix between the two greedy runs
  The 16k file is mandatory for any arm with S >= 8192: the 8k prompt is 8226 tokens, and at S=16384 the request
  gate falls through to the chunk-major loop for T < S, so an 8k greedy run in b4 would compare chunk-major with
  chunk-major and prove nothing.
  Every measured leg gets a >=50-character nonce via make_prompt_stamp.py so cached_tokens is 0. The greedy
  pairs carry no nonce (their two bodies must be identical) and assert cached_tokens == 0 instead, which the
  5.3 procedure makes true.

5.2 The template tail
  With reasoning_effort=none the chat template appends ID_THINK and ID_THINK_END after the last user turn
  (engine/src/nemochonk/nc_tekken.hpp:655-657). Every request is therefore prefilled in two segments: the body
  up to the deepest [/INST] boundary, then the 2-token tail, which is also its own forward call.

5.3 The G5 re-prefill trap, the procedure that defeats it, and why the throwaway works
  Facts (working tree, nc_http_server.hpp):
    :975   cache_n = eng.reuse_prefix(prompt_ids, len)
    :991   split_pos = nc_prefix_split_pos(ids, len, cache_n, ID_EOS, ID_INST_END)
    :999   prefill runs from cache_n, not from 0
    :1020  save_prefix_checkpoint() after the prefill segment
    :1060  the second checkpoint save (>= 16 tokens)
    :1321  usage.prompt_tokens_details.cached_tokens = cache_n
    :1312  hit_pct is the VRAM expert hit share, a different number
    engine/src/nemochonk/nc_engine.hpp:559-570  the split scan starts at prompt_len-2 and walks down to the
    first ID_INST_END or ID_EOS returning i+1, so with the THINK pair appended the tail is exactly 2 tokens
  So a second identical request does NOT re-prefill: it reuses cache_n = 16416 of 16418 tokens, forwards the
  2-token tail, and no super-chunk runs. Comparing run 1 with run 2 that way compares a full prefill against a
  2-token tail, and hit= is not prefix reuse in any case.
  Why the throwaway defeats it: a nonce-stamped prompt shares no prefix with the pair's body, so the forward
  starts at write_pos 0, and NcPrefixKvTracker::on_trunk_write erases every checkpoint whose c.pos > write_pos
  (nc_engine.hpp:184-213). With no checkpoint left, reuse_prefix falls through to reset_state()
  (nc_engine.cu:6661), so the next identical request prefills from token 0.
  Procedure for C1 and G5, inside one boot:
    1. warm the boot with one nonce-stamped leg (every boot has one).
    2. run A: req_g5_512_16k.json. Record sha256 of the concatenated content; assert cached_tokens == 0.
    3. send req_throwaway.json. Assert its cached_tokens == 0 and that the log shows a full prefill for it.
    4. run B: req_g5_512_16k.json again. Assert cached_tokens == 0, not "small", and record it.
    5. Pass = the two content shas identical, both cached_tokens 0, and a full-prefill [nc-stream] line for
       run A and for run B. If run B still reuses, retry once with a second throwaway; if it still reuses, take
       the two-boot form (same binary, cold boot between the runs) and record the extra cost.
  Report cached_tokens in the leg table, never hit= as prefix reuse.

5.4 Correctness ladder, in order, before any tok/s number
  C1 identity, cross-arm. b2 (S=0) and b3 (S=8192) send the same req_g5_512_16k.json per 5.3, same prompt,
  same binary. Pass = identical greedy token strings compared token by token. A difference at S = Tmax is a bug
  in the super-chunk, not a tolerance question, and it stops the larger S.
  C2 G5 within-arm reproducibility, warm boot, per 5.3, same 16k body. Rule 55 stands: a failure on a warm boot
  is a bug, investigated before any speed number. Design 5.2's caveat is repeated in the record: the baseline
  itself has an atomic-re-association term, so if b2 fails its own pair the super-chunk is not implicated and
  the window stops claiming sha equality.
  C3 which forward calls used the super-chunk, and which are expected to fall through. The request gate is
  `if (impl_->sc_tokens > 0 && T > 1)` at nc_engine.cu:7034-7058 with the T < S branch at :7040, and the
  reason is printed once per distinct reason (:7054-7058). The 2-token template tail goes through its own
  forward call (nc_http_server.hpp:1008 -> nc_prefill_sample_chunked -> forward_and_sample -> forward_tokens),
  so with S armed it ALWAYS falls through and prints exactly once per boot:
    [nc] super-chunk: falling back to the chunk-major loop: the prompt has 2 tokens, fewer than one
    super-chunk (8192)
  Two properties of that text, and both matter for matching: the reason ends with the S value in parentheses,
  "(8192)" at S=8192 and "(16384)" at S=16384, so the tail of the line is NOT a fixed string; and the stable
  part is the substring "the prompt has 2 tokens,". Match on that substring, never on the parenthetical and
  never on the whole line.
  That line is EXPECTED and proves nothing is wrong. Rev 3 forbade it and would have rejected every correct S
  boot. The gate is therefore on the prefill segment only:
    - the [nc-stream] line whose chunk_tokens equals the prefill segment (8224 at 8k, 16416 at 16k) must exist
      and must have been produced by forward_superchunk: confirm with the super-chunk load line plus the tail
      line being the ONLY chunk_tokens=2 entry, and with the S-leg's bytes/token and tok/s compared against
      the S=0 leg of the SAME BINARY in a SEPARATE S=0 BOOT, which is what 4.1 requires because S is a load
      option and two S values cannot share a boot;
    - a fall-through line whose reason text contains "the prompt has 2 tokens," is recorded as the expected
      tail;
    - any OTHER fall-through reason on a leg (embedding segment, tap dump, a prompt token count quoted at or
      above S) is a real fall-through, and that leg's tok/s is discarded.
    lw4b in b4 is the deliberate exception: T < S there, so its fall-through is the thing being tested and it
    must reproduce chunk-major numbers.
  C4 distribution gate (design 5.3 step 3) for S = 2xTmax (b4, 16384): same greedy tokens, max |dlogit|, KL,
  first-token probabilities.
    Collection status: the HTTP surface exposes no logprobs or logits field, and --dump-taps is refused with a
    super-chunk by name at nc_engine.cu:5519: "--superchunk cannot run with --dump-taps: the parity dump
    covers one chunk only". So KL, max |dlogit| and first-token probabilities CANNOT be collected on a
    super-chunk boot in W2 without new code. The gate is not dropped silently: C4 is recorded as NOT
    COLLECTABLE AS DESIGNED.
    MANDATE, recorded so the window does not stall on a decision: the operator's autonomous mandate covers
    the C4 substitute below. It is therefore AUTHORISED for W2, not an open request:
      C1  token equality at S = Tmax (b3 vs b2, same 16k body)
      C1b token equality at S = 2xTmax (b4 vs b2, same 16k body, one extra 512-greedy run inside b4, 410 s)
      C5  the needle set, with every run asserting cached_tokens == 0
    The ground for it is exactly the two facts above: no HTTP logprobs exist, and --dump-taps is refused under
    a super-chunk (nc_engine.cu:5519). C4 itself stays recorded as not collectable, and no KL, max |dlogit| or
    first-token-probability number is ever written for a super-chunk arm in W2.
  C5 needle set, through the harness that already exists: tools/needle_bench.py, which talks to a RUNNING
  server (--url), builds its haystack from repository text, hides one code word per requested depth, asks at
  temperature 0 with thinking off, and writes JSON with --out. Two traps, both fixed here:
    trap 1, the length label is not the token count. The haystack is cut as tokens x 3.2 characters
    (CHARS_PER_TOKEN at tools/needle_bench.py:30, applied at :85-90) while this text measures about 3.66
    characters per token, so a "16k" label arrives as about 14,020 prompt tokens, BELOW S=16384, and would
    test the chunk-major loop. Measured: 16k -> 14,020, 20k -> 17,243, 24k -> 21,009, 32k -> 28,755.
    The threshold is prompt_tokens >= S + 2, because the 2-token tail eats two of them. For the S=16384 arm
    that is 16,386, so --lengths 20k (17,243) or 24k (21,009) is the entry point. Gate every run on the
    prompt_tokens value reported in the JSON, NEVER on the length label.
    trap 2, repeats do not re-prefill. The harness seeds random.Random(7) once (:82) and gives each
    (length, depth) pair one fixed word, so a second pass sends a byte-identical prompt and is served from the
    saved prefix checkpoint (nc_http_server.hpp:1060 -> reuse_prefix), with no prefill at all. Repeating a pass
    is not a second test.
    So the 12 runs must be 12 DISTINCT prompts: --lengths 20k,24k,32k,48k --depths 10,50,90, which is 4
    lengths x 3 depths and every length above S + 2 for the S=16384 arm. Assert cached_tokens == 0 on every
    needle run; a run served from cache is discarded, not counted.
    The alternative, adding a word seed or a stamp option to needle_bench.py, is a harness edit and W2 is a
    no-code-edit window: it needs operator sign-off and is not assumed here.
    Costs: one 3-of-3 arm at 20k is 3 x 190 s = 570 s = 9.5 min; two arms 19 min. The full 12-distinct set is
    3 x (190 + 225 + 300 + 490) = 3615 s = 60 min per arm, 120 min for two arms, which does not fit beside
    b4x and b5. Plan: run 3 of 3 at 20k on the baseline arm and on the best arm (19 min) and STATE it as
    "3 of 3 at 20k"; extend the best arm to the 12 distinct prompts only if b4x and b5 are both dropped. A
    12/12 claim is never written for a 3-run set, and every run's prompt_tokens is recorded next to it.
  C6 the 7.4 suite, and where each target can be built. test_prefill_chunk and test_host_expert_budget live in
  the FULL engine project (engine/CMakeLists.txt:1639 and :1652), not in the standalone project this window
  builds. Pack tests: engine/src/nemochonk/pack/CMakeLists.txt:319 test_mixers_gdp_and_dsa_mqa,
  :322 test_engine_c1_c8_parity, :325 test_tier3_ep_multigpu. nc_unit_test IS in the standalone project
  (engine/src/nemochonk/CMakeLists.txt:226-238) and is built with the window binary.
  W2 runs nc_unit_test from the window build dir and, for the others, configures a separate build of
  engine/CMakeLists.txt for the CPU-safe targets and records each as PASS, FAIL or NOT CONFIGURED with the
  reason. "7.4 green" may only be written for targets that actually ran.

5.5 What a leg records
  tok/s and wall   "[nc-http] #N SSE pp=<n> (<tok/s>) tg=<n> (<tok/s>) hit=<pct> mtp=<pct> finish=<r>"
                   (nc_http_server.hpp:1373), plus usage.cached_tokens and usage.timings.*
  bytes per token  /proc/<pid>/io rchar and read_bytes deltas from run_leg.sh, both, plus MB/token each
  read rate        read_bytes delta / leg seconds
  A1 rows          print_stream_stats runs once per forward_input_impl call, NOT once per chunk, and its
                   fields are per request (accumulators reset once per request at reset_stats()). With probe
                   off a request makes two forward calls, so two lines: one with chunk_tokens = the prefill
                   segment (8224 at the 8k prompt, 16416 at the 16k prompt) and one with chunk_tokens = 2 for
                   the template tail. Expect 2 lines per request, never "one per 8192". Slice by the log offset
                   recorded before the request and treat the chunk_tokens=2 line as the tail (C3).
                   Read off the prefill line: read_share_pct, active_MiBps, cold_read_ms, promo_read_ms,
                   h2d_copy_ms, gpu_sync_ms, cpu_join_ms, streamed_experts, volume_MiB_per_token,
                   wall_equiv_MiBps.
  residency        vram_experts from "[nc-http] model=... vram_experts=%d/%d" (nc_http_server.hpp:767) and the
                   hello payload (:832); the reported figure is the measured delta between an S boot and the
                   S=0 boot of the same binary
  gates            run_gate_monitor.sh, one sample per 10 s (its own loop sleeps 10 s, line 38)
  memory           run_gpu_sampler.py CSV, 0.5 s cadence, plus the leg's max_rss, min avail and the scope's
                   memory.peak after the boot. A speed number never appears without its memory cost.

5.6 Memory gates
  Swap: run_gate_monitor.sh reads box-wide SwapTotal/SwapFree, which is informational only. The gate is the
  engine's VmSwap from /proc/<pid>/status (0 kB) plus the scope cgroup's memory.swap.current (0), with
  memory.peak recorded beside it. Box-wide swap goes into the record with a note that it is not the gate.
  Host plan: unchanged by S, because the carrier is VRAM. --host-total-gb 20 and --host-experts-gb 22 on every
  boot; VmSwap 0.
  VRAM: the carrier is allocated BEFORE the pool (the comment "Free VRAM with the carrier already taken out"
  and the free-after-carrier check that follows it at nc_engine.cu:5728-5747), so S costs EXPERT SLOTS, not
  post-load headroom. The refusal there compares free-after-carrier against the reserve alone.
  Carrier arithmetic, from nc_superchunk_row_bytes (nc_engine.cu:68-80) with H=3072, R=3, L=768, K=10:
    R*H*4 36,864 + 3*H*2 18,432 + L*2 1,536 + 2*L*4 6,144 + K*4*4 160 + K*4*2 80 + K*8*4 320 +
    K*sizeof(GpuExpertGroup) 400  =  63,936 B/token
    S=8192   ->   499.5 MiB/card  -> 11.19 slot-sets -> about 157 experts/card
    S=16384  ->   999.0 MiB/card  -> 22.39 slot-sets -> about 313 experts/card
    S=32768  -> 1,998.0 MiB/card  -> 44.79 slot-sets -> about 627 experts/card   (deferred, 4.6)
  With W1's ctx 262144 boots reporting vram_experts=4312 total = 2,156 per card, S=16384 puts a card at about
  2,156 - 313 = 1,843 experts: ONE subtraction of the carrier cost, not two. The prediction is labelled
  extrapolated from rev 4 section 4.3, whose own table stops at S=8192; the reported figure is the MEASURED
  vram_experts delta.
  The 512 MiB post-load headroom gate is expected to PASS at S=16384 (W1 headroom 924/964 MiB), because the
  carrier comes out of the pool before that gate is evaluated: the cost is fewer experts, not less headroom.
  If it fails anyway the boot stops and the MiB is recorded; the gate is not lowered and the reserve is not
  shrunk to force the arm.

5.7 Prompt-size discipline
  Prompt token counts are re-read from each response's usage block. A leg whose prompt_tokens differs from the
  table in 5.1 by more than 40 is discarded, not analysed. Needle runs are gated the same way but on S + 2 (C5).


6. EVIDENCE FILES AND SCRIPTS TO REUSE

6.1 Harness, copied from W1, with one required edit
  Source out/nemochonk_window_20261229_prefill_config_bundle_w1/: run_boot.sh, run_leg.sh, run_stop.sh,
  run_gate_monitor.sh, run_state_snapshot.sh, run_gpu_sampler.py, collect_table.py, analyze_leg.py,
  analyze_gpu.py, build_prompt_span.py, make_prompt_stamp.py.
  Required edit: run_boot.sh hardcodes the control binary at line 6
  (BIN=out/window_binaries_20261228_fixedtotalram/standalone_gfx906_build/strata-nemochonk). Replace that
  assignment with a read from the environment, NC_BIN, refusing to run when it is empty, and add to the
  preboot file bin_sha256 (sha256sum of that path) and bin_commit (the recorded HEAD of that build). Every
  boot then carries its own binary identity, which a two-binary window needs.
  Cosmetic defect to fix in the copy: the preboot awk lines print "backslash not last character" and leave
  card2/card3 blank (every W1 *_preboot.txt). Keep run_stop.sh's copy of run/nemochonk-probe-8010.log, because
  the launcher truncates that log on the next boot. Set NC_EV=<window dir> in every call.
  Cadence as it already is: run_gate_monitor.sh every 10 s (sleep 10 at line 38), run_gpu_sampler.py every
  0.5 s (INT default, sleep at line 144). Do not "correct" either to 2 s; the record states both.
  Gate-monitor edits for 5.6: add memory.swap.current and memory.peak from the scope cgroup and VmSwap from
  /proc/<pid>/status, so the swap gate reads the engine and not the box.

6.2 Files per boot
  <boot>_preboot.txt (environment, bin sha, bin commit), <boot>_boot.log, <boot>_boot.status,
  <boot>_boot.hello, <boot>_monitor.txt, <boot>_bootstate.txt, <boot>_stop_output.txt, <boot>_engine.log,
  <boot>_superchunk_line.txt, <boot>_scope.txt (memory.max/min/swap.max/peak/swap.current, oom_kill)

6.3 Files per leg
  <leg>_request.json (the exact body sent), <leg>_result.txt, <leg>_stream.txt, <leg>_gpu.csv,
  <leg>_sampler_stdout.txt, <leg>_curl_err.txt, <leg>_stream_stats.txt (sliced [nc-stream] lines, tail line
  marked), <leg>_content_sha.txt for the greedy runs, and the needle JSON at <evidence>/needles_<arm>.json
  with each run's prompt_tokens and cached_tokens

6.4 Files for the window
  window_summary.txt, legs_table.csv (same header as W1's, so collect_table.py runs unchanged),
  lock_before.txt, lock_at_open.txt, lock_at_close.txt, preflight.txt, post_stop.txt, BUILD_NOTES.txt (2.4),
  rocblas_table/ (shapes.txt, the table, --nc-check output, row count, hook grep), W2_PLAN_RESULTS.md


7. RISKS AND FALLBACKS

  risk                                     effect                    handling
  the super-chunk commit does not exist    no S arm at all           2.2: both halves of the source gate fail
  (today: HEAD blob has 0                                                  today. b1, b2 and b2t still run:
  forward_superchunk and 3 tracked                                         reference, S=0 A1 stats and the table
  modifications)                                                           A/B
  tracked modifications appear mid-window  the binary no longer      re-run the gate before every boot; a
                                           matches its commit        binary built from a dirty tree is not
                                                                     measured
  build produces a sha but no super-chunk  the arm cannot be         G2.6 prefix gate: reject, no tok/s
  line (G2.6)                              attributed
  S=16384 loads but C1 differs from S=0    a real offset bug         stop the S arms, keep the evidence,
                                                                     report; no larger S is measured
  a fall-through line is read as failure   a correct boot rejected  C3: only the 2-token tail reason is
                                                                     expected; any other reason discards that
                                                                     leg's tok/s
  G5 run B still reuses the prefix         the pair is invalid       5.3 step 5: second throwaway, then the
                                                                     two-boot form, recorded
  a needle run's prompt is under S + 2     the test is chunk-major   C5 trap 1: gate on prompt_tokens, use
                                                                     20k or 24k, never the label
  repeated needle passes look like 12      only 3 real prompts       C5 trap 2: distinct lengths, or state
                                                                     "3 of 3 at 20k"
  C4 cannot be collected under a super-    weaker quality claim      substitute AUTHORISED: C1, C1b and C5
  chunk (no logprobs, --dump-taps refused)                           with cached_tokens == 0. Never claimed
                                                                     as KL, never silently dropped
  needle set does not fit the window       quality step missing      recorded NOT RUN with its cost
  table generated but the KQ hook is not   table inert               3.4: report "inert on gfx906" and keep the
  in the commit                                                     leg as the A/B for the hook
  producer OOM on a large f32 shape        no table                  the 262144 shape is dropped upfront; any
                                                                     further OOM drops that shape and is recorded
  any gate breach (resets, card2 lines,    stop the window           W1 stop path, evidence kept, lock released
  VmSwap, oom_kill)                                                 with the numbers
  the whole window                         fallback                  558f2c9b stays on disk. Nothing here changes
                                                                     a default, so rollback is "boot the control"

  Out of scope for W2: no code edit of this lane (including tools/needle_bench.py), no stage, no commit, no
  default change, no MTP, no decode lane, no 300 MB reserve target (design 9), the 4xTmax arm S=32768 (4.6), no
  parallel expert I/O (W3, priority 1 in design 8.4), no cross-card pipelining (deferred by Oracle). The
  operator's regime is unchanged.

===============================================================
8. WINDOW RESULT, 2026-12-29: SUPER-CHUNK IS SLOWER AT EVERY S (appended to the plan, not a plan change)
===============================================================

Status: WINDOW CLOSED. Supersedes the "PLAN ONLY" header for the execution half; sections 1 to 7 unchanged
apart from the two RESOLVED notes (front matter at :49-52, section 2.2 at :179-182). No default changed (S=0
stays the default), nothing staged or committed by this lane.

8.1 Identity, gates, hygiene
  opened 15:32:34, closed 17:48:43 (declared window_end 18:32:34, closed 44 min early), lock released 17:49:30
  owner=none with numbers. Port 8010 only. Prod 8009 never stopped or restarted: health 200 at close and one
  real completion 200 in 32.4 s, reply "ready". Binary sha 9156b120...; built from 8c93e80d98 (binary
  14:21); re-gate HEAD 5d267d616c (15:09, lock record); boot-gate HEAD 066c703b8f (16:50); engine blob
  identical across all three (BUILD_NOTES build_commit, build_gates.txt G2.1_head).
  Every gate PASS: MemAvailable minimum 8091 MiB against the 2048 floor; VRAM post-load headroom minimum 900
  MiB (b2t card2) against 512; card2 kernel lines 105 at open and at every sample; 0 GPU resets, 0 queue
  resets, 0 device lost; engine VmSwap 0 kB; scope memory.swap.current 0; oom_kill 0.
  One refusal, the gate working: first b3 attempt 17:36:05 refused ("card2 holds 7041 MiB used (limit 1024
  MiB)"), waited 20 s, rebooted clean. G2.6 load lines and the expected 2-token tail fall-through were present
  on both S boots; A1 stats printed 2 lines per request (PREFILL + TAIL) on every new-sha boot.

8.2 Speed, the headline
  leg       S        prompt   tok/s    vs S=0          carrier
  lw2a_8k   0        8229     87.87    baseline        none
  lw3a_8k   8192     8229     81.35    -7.4%           498.9 MiB/card
  lw1a_8k   ctl      8229     88.28    +0.41           none
  lw2b_16k  0        16421    103.94   baseline        none
  lw3b_16k  8192     16421    90.79    -12.6%          498.9 MiB/card
  lw4a_16k  16384    16421    93.72    -9.8%           997.8 MiB/card
  lw1b_16k  ctl      16421    101.50   -2.44           none
  lw4b_8k   16384    8229     96.64    T < S fall-through, reproduced chunk-major as designed (note: 96.64 is
                                      9.5-10 pct above this window's other 8k legs, +9.5 pct on 88.28 and
                                      +10.0 pct on 87.87, so the match is close, not exact)
  No S value beats S=0, and S=16384 vs S=8192 at 16k (93.72 vs 90.79) is inside one boot pair, so the honest
  reading is "no gain at either". The lw4b_8k fall-through reproduced chunk-major numbers (96.64), which is the
  one part of C3 the window could still test.

8.3 Residency, measured against the 5.6 prediction
  vram_experts 4312/14336 at S=0; 4312/14336 at S=8192; 4004/14336 at S=16384. The S=16384 carrier cost 308
  experts total, 154 per card, where 5.6 extrapolated about 313 per card: right direction, roughly 2x high.
  S=8192 measured NO residency loss at the 16k prompt, which contradicts the expected ~157 per card; recorded
  as measured, not explained.

8.4 Not run, and why
  b4x 120k      NOT RUN. 4.5 cutoff lw4a >= 110 tok/s; measured 93.72, so the cutoff fired as designed.
  b5 chunk 4096 NOT RUN, dropped by the orchestrator at 17:26 to protect the core arms.
  NW needle set NOT RUN, dropped for the same reason.
  G5 record runs in b3/b4 NOT RUN, dropped after the baseline non-reproducibility finding (8.5).

8.5 Correctness ladder: NOT ESTABLISHED, and the cause is in the BASELINE (rule 55 bug)
  C2 within-arm on b2 (new sha, S=0): the two 512-greedy runs of the byte-identical 16k body differ at char 21
  (different reasoning branch at token 5). Both cached_tokens 0, both genuinely fully prefilled (16387 + 2
  tail), request sha256 3a8b4a63... identical, and the throwaway between them prefilled from 0, so reuse was
  defeated exactly as 5.3 requires.
  Same procedure on the CONTROL binary 558f2c9b in a separate boot: the pair differs at char 0, cached 0 on all
  three runs. So byte-identical temperature-0 greedy requests do not reproduce with the super-chunk compiled
  out of the path. Under 5.4 C2's own caveat the super-chunk is not implicated, the window stops claiming sha
  equality, and C1, C1b and the C4 substitute all read NOT ESTABLISHED, reason baseline non-reproducible.
  No super-chunk defect is recorded and no sha-equality claim is made anywhere. C4 stays NOT COLLECTABLE AS
  DESIGNED (no HTTP logprobs, --dump-taps refused at nc_engine.cu:5519). C6 nc_unit_test built and ran, then
  aborted on the pre-existing rocBLAS "Handle object destroyed while device memory still in use" abort, so it
  certifies nothing here.
  This is a rule-55 case for a separate investigation lane (ses_d3d49e235ffeS2ji3pS6m0WN0X), not a W2 result.
  Rule 72 gives the operator a route here, verbatim: "the operator can waive a temp 0 sha reproducibility gate
  when an optimization or change is projected to have only a minor quality impact or none at all - then the gate
  can be replaced by a proper quality gate before/after measurement and operator signoff". The precondition is
  therefore a projected minor-or-none quality impact, and the substitute is a before/after quality gate plus
  operator sign-off. No waiver was requested or taken by this window.
  Unconfirmed static suspicion only: the sampling path (seed/rng use or an unstable tie-break at temperature 0),
  since it reproduces with no super-chunk in the path.

8.6 The rocBLAS table, and what it is worth
  Scope cut approved by the orchestrator: the plan's 110 keys became 12 keys, all dtype f32, M=8192, because
  gfx906 has bf16_tc=false and fp32_prefill=true, so only the f32 KQ sites fire on this GGUF; the full list is
  kept as rocblas_table/shapes_full_110.txt. Twelve rows written, 7 carry a tuned solution:
    4x3072 2.16x, 512x3072 1.86x, 768x3072 1.82x, 256x3072 1.47x, 128x3072 1.35x, 3072x4096 1.20x, 4096x3072 1.05x
  the big three kept default: 18528x3072 89.14 ms best 87.86 (1.01), 12288x3072 59.40, 3072x12288 58.62;
  3072x1536 and 3072x768 also default.
  Parity gate 3.3 PASS: "nc check: 12 rows, 0 failures". The table boot b2t fired it on 7 KQ sites, so the
  table is NOT inert on gfx906 through the KQ hook, contrary to the stale producer comment.
  Request-level worth is UNMEASURED: lw2t_16k 89.68 against lw2b 103.94 is confounded (first request of its
  boot at 65.3% hit against a second request at 78.6%, 43.3 against 38.7 GiB read). No table speed claim.

8.7 Errors this lane made, recorded rather than hidden
  a) 16:03 the window owner killed the running W0 tuner on its own estimate before the first orchestrator
     guidance arrived; the tuner writes its table once at exit, so 24 min of tuning was lost with no partial
     table. Restarted 16:04:54 and again 16:14 after the scope change.
  b) First b2t boot 17:27 started without STRATA_NC_ROCBLAS_TUNING, so it was a plain S=0 boot; caught from its
     preboot file, stopped, re-booted 17:29:51. No measurement taken from the wrong boot.
  c) First lw1a_8k attempt 16:51:22 failed instantly (curl 26) because run_leg.sh resolves the request path from
     the repo root, not the window directory; re-run with an absolute path 12 s later, no leg data from the
     failure.
  d) Plan cost unit broken, not the harness: W0 was written as 5 to 20 min, the real figure is about 35 min for
     12 keys at M=8192 (45 to 75 s per key, dominated by solution enumeration).
  e) The 120k gate, the needle set and b5 all fit the plan's wall but not the window; declaring window_end at
     +3 h and closing 44 min early was correct.

8.8 What this means for the campaign, W3 onwards
  Layer-major super-chunk is a measured negative at S=8192 and S=16384 on this box and costs expert residency on
  top. It stays in the tree as opt-in and default-off; no promotion, no further S arms (32768 was already out of
  scope at 4.6 and is now pointless). The next lever is the compute track, which needs the rule-55 baseline
  bug settled first if any token-equality gate is to certify it; rule 72 is one route (operator waiver of the
  temp-0 sha gate in favour of a before/after quality gate), and that choice is the operator's, not this
  window's. W1's best remains 106.6 tok/s at 120k depth (ctx 262144, chunk 8192, promote 3).
