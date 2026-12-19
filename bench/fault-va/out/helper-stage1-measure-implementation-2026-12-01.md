helper-stage1-measure-implementation-2026-12-01.md

Stage-1 MEASURE implementation record. Box: GUAM 2x Radeon VII gfx906 + RTX 3080 helper.
Engine work lives in the worktree /mnt/srcds/Strata-wt-helper-ipc (branch helper-ipc-diet);
collector + record live in the main tree /mnt/srcds/Strata (branch fixer/residual-separating-20261128).
No boots, no GPU work, no :8009 process touches in this lane.

Items 1a-1d

| id | what | where | env knob |
|---|---|---|---|
| 1a | real per-chunk host spans (hand-off drain/stage-save + final sync/callbacks), FP16 arms feed the MMQ launch counters, chunk line carries the GPU-phase split (wait-copy/gemm-gu/gemm-dn/dequant/grouping) | src/prefill/prefill.cpp (commit e61229cad9, +34/-8) | STRATA_PREFILL_TIMING=1 — rides the existing gate, already set in the champion env (tools/mixed_gpu/window_pair.py:297 appends it to every pair window) |
| 1b | per-window jobs dispatch trace: drive plan/actq/jobs/run buckets, verifier wait/pool/host, misses/entries/hits/pcie deltas, printed per window at BOTH window-accounting sites (pl verdict + serial close) | src/program/generate.cpp (commit 1ea522bce0, +24; gate static at :22342) | STRATA_DECODE_JOBS_TRACE=1 — default off, must be set explicitly in the leg's engine env |
| 1c | per-chunk helper-held miss split: held pairs served by the prompt tier that are NOT VRAM-resident, counted at the combine where the PIPE lane and the sync reply converge on ok_rows, times the layer blob bytes — the held half of the cold miss stream the pool hit/miss counters never see | src/prefill/prefill.cpp (commit 72094c94ca, +21/-2) | STRATA_PREFILL_TIMING=1 (same line as 1a) |
| 1d | collector parses the prompt-claim sub-spans from the helper serve lines: tolerant regex tail, per-arm sums, derived columns, the lock_us invariant | bench/ab-v0210/rpcprof/ab9_collect.py — regex :43-45, accumulators :115 + :137-146, out dict :166-168, TSV_COLS :208, invariant violations :313-317 | STRATA_RPC_PROFILE=1 on the helper |

1d commits: 4deec043ae (the collector change) + 1be9f4a24a (oracle review fixes: spans_present
wired into the out dict so the invariant actually fires; (?: ring=1)? so single-claim lines with
the reply-ring lane negotiate their spans too). Review notes both applied: lock_spanned (the
invariant compares Σspans against the lock of spanned lines only — no spurious violations when an
arm mixes spanned + ring=1-no-spans + profile-off lines) and serve_lines emitted as a sanity
column (engine-side claims vs helper-side serve_lines cross-check).
Regex self-verified against ALL FOUR emitter shapes: batch+parts+spans (helper_main.cpp:1586),
single+ring=1+spans (:1490, " ring=1" between rows_kb= and the spans), ring=1-no-spans (:1109),
profile-off prefix-only. Span groups stay 8..15 (upload=11, ksync=13, pack=15). Invariant:
Σ(8 spans) ≈ Σlock_spanned, tolerance max(64 us, 2%); violations print + land in the md footer.

Fresh build (misbuild incident arc)

The first parent check flagged bare ldd of build-906/strata → /opt/rocm-6.4.4 (CMake cache
polluted, ninja re-running CMake). A fresh build dir was configured from scratch with the
machine-facts line verbatim:
PATH=/opt/rocm-6.1.0/bin:$PATH cmake -S . -B build-906-stage1 -G Ninja -DSTRATA_HIP_GFX906=ON
-DCMAKE_HIP_ARCHITECTURES=gfx906 -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++
-DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF
plus the box's environment-only knob '-DCMAKE_HIP_FLAGS=--gcc-install-dir=/usr/lib/gcc/
x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include' (the default GCC-16 headers break the
ROCm-6.1.0 clang-17 compiler check; the same flag the prior cache carried — no source touched).
Built with ninja -C build-906-stage1 strata (box convention, engine target; two CUDA-semantics
test targets dflash_head_bf16_test/dflash_tap_collect_test fail to compile under the HIP host path
and were never built by build-906 either — pre-existing gap, not this change).
sha16 b2569a319219597e (parent-cited: b2569a319597e).
PARENT-RESOLVED VERDICT: the bare-ldd 6.4.4 was a FALSE ALARM — the reboot rebuilt the ldconfig
cache with 6.4.4 first, so bare ldd now shows /opt/rocm-6.4.4 for EVERY binary including the
serving prod pin. Identity criteria from now on: (1) runtime-env ldd — under
LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib the fresh binary resolves
EXACTLY per machine facts (libhipblas.so.2 + libamdhip64.so.6 → /opt/rocm-6.1.0/lib,
librocblas.so.4 → /home/srcds/rocm-gfx906-xnack/lib, 0 not-found; link line carries 0× 6.4.4)
and (2) /proc/<pid>/maps of a live boot. Do NOT rebuild; bare ldd no longer arbitrates on this box.

Guards

python -m pytest tests/terminal (main tree): 2954 passed, 75 failed, 86 skipped,
16 collection errors, 220 subtests passed, 840 s, exit 1. The 16 errors are all
ModuleNotFoundError: textual (the Terminal screens dep is not installed in any interpreter on
this box — pre-existing environment gap). The 75 failures cluster in the window-pair/mixed-GPU
infra families (test_window_pair 30, mixed_gpu_review_performance 10, dsv41_own_files 4, rest
singles); no tests/terminal file references bench/ab-v0210, ab9_collect or ab9_driver (grep
clean), and no stage-1 edit touched strata_cli/setup code — the verdict is independent of this
change. The guards guard the infra, not the counters: the counters' functional proof is the
first measurement leg reading their lines.

Sampler (armed, live)

run/stage1-proc-sampler.py — 1 Hz read-only /proc+sysfs sampler of the prod pair
(engine/server/helper VmRSS/VmHWM/VmSwap, MemAvailable/swap/dirty, load1, per-card
vram_used). Fields from ab9_driver.py:MemSampler, arm/stop interface from sep_clk_sampler.py
armed the diag_boot.sh:112-116 way; re-reads the pair-supervisor state file each loop (records
generation changes, never crashes on them). Writes run/samples/STAGE1.jsonl; stop with
touch run/diag-sampler-STAGE1.stop (on-disk convention, no pkill). Commits 6900b01 + 8042985.
LIVE: sampler_pid 2314079 (run/samples/STAGE1-sampler.pid), state-file
run/prod-swift15-f16kv-mixed-supervisor.json. Sample-line check: gen 1, engine(149144)
rss 36781 MiB state S, helper rss 207.6 MiB, avail 14811 MiB, load1 8.0 — plausible.
Arm incident: the first script write did not land (the arm died, python could not open the
missing file, pid 624460 gone); the script was re-issued, verified on disk (ls + py_compile),
then armed — second arm clean.

Leg command shape for the parent's measurement window

Shape is the diag_boot/diag_leg convention (bench/fault-va/out/diagnostic-2026-11-28/): the
sampler is armed at boot (already live for STAGE1), then per leg:

.venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py \
  --arm <KEY> --leg <NAME> --kind <KIND> --ctx <CTX> --max-tokens <MAXT> \
  --prompt-file <PROMPT> --prompt-sha256 <PSHA> \
  --url http://127.0.0.1:8009/v1/chat/completions --timeout 3600 \
  --engine-pid <EPID=$(jq -r .engine_pid run/prod-swift15-f16kv-mixed-supervisor.json)> \
  --out <W>/records/<KEY> --elog <ELOG> --hlog <HLOG>

Port guard: :8009 only (long-standing operator rule, benchmarks included).
Cold dec144k row: --leg dec144k --kind prefill --ctx 796618
  --prompt-file bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin
  --prompt-sha256 65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0
  (cold = cache cleared first, the diag_boot.sh cache-clear convention).
Thinking-on soak row: --kind tg with the request body leaving enable_thinking unset (the server
decides — the parity body forces it off at ab9_driver.py:90; the soak row must not).
Env for the legs: STRATA_PREFILL_TIMING=1 (1a+1c; already in the champion env),
STRATA_DECODE_JOBS_TRACE=1 (1b; add explicitly), STRATA_RPC_PROFILE=1 (1d; on the helper).

Flagged assumptions (carried into the first leg, verbatim)

(i) 1c's held bytes are the miss stream's other half ONLY if cold-fill excludes helper-held pairs
from pool_byte_counts — the first leg checks Σheld_pairs + pool_miss_pairs against cold-fill's
own held-exclusion.
(ii) 1b's win_T semantics differ across arms (pl passes A.T, serial passes merged?1:T) — legs key
on window index, not T.
