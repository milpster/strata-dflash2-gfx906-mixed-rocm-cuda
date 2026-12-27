DFlash2 draft buffer session S1: install, fail-closed park, release-order unload (2026-12-24)

Scope: one new private header, one plan entry, engine wiring after draft load, unload reorder,
one host probe. No draft behaviour. No GPU, device allocation, prod, network, staging or commit.
Workdir /mnt/srcds/land-nemochonk/merge, HEAD 1da5a9015d, branch nemochonk-merge. In this tree the
DFlash2 headers and tests are untracked (??) and nc_engine.cu is staged as added (AM, my edits stay
unstaged), while the index holds 9975 other-lane entries. A scoped commit is therefore impossible
without sweeping unrelated staged state; nothing of mine was staged and nothing was committed.

DELIVERED

1. engine/src/nemochonk/nc_dflash2_session.hpp (new, header-only, private)
   Dflash2DraftSession: Dflash2Config + Dflash2BufferPlan + Dflash2OwnerFacts + Dflash2BufferOwner
   + Dflash2AllocAdapter + Dflash2RingState, plus borrowed void* cublas/compute_stream/copy_stream.
   Copy and move deleted (the adapter's hooks carry its own address); the engine holds it behind
   std::unique_ptr. init() plans for the target's Tmax, installs the adapter and owner, refuses on
   insufficient free device memory before the first allocation, acquires once, leaves the ring
   Empty. release() frees through the owner and reports whether nothing remains. reset_ring()
   clears the ring only for an active session. records() reports counts only. ~Dflash2DraftSession
   frees nothing and logs what it retains.
   CUDA-free: allocation, release, sync and the current-device query arrive as Dflash2AllocOps,
   streams and the cublas handle as void*, free device bytes already reduced by the caller's reserve.

2. engine/include/strata/nemochonk/nc_dflash2_buffers.hpp
   New entry emb_rows: DraftScratch / DraftDevice / DraftObject, layer -1, 49152 elements of 2
   bytes = 98304 bytes, min_align 8, alloc_align 256. Sized draft_rows x H (16 x 3072), the same
   16-row block the compose embed prelude requires (nc_dflash2_draft_embed_bytes = 98304).
   Totals move by exactly 98304: total 213091772 -> 213190076, draft device 181634304 -> 181732608,
   host 188 and borrowed 31457280 unchanged. Measured, not assumed: entries=37 dev=33 host=3
   borrow=1 total=213190076 devB=181732608 hostB=188 borrowB=31457280.

3. engine/src/nemochonk/nc_engine.cu
   - file-scope anonymous namespace of Dflash2AllocOps seams (cudaMalloc / cudaHostAlloc mapped /
     cudaHostGetDevicePointer / cudaFree / cudaFreeHost / cudaStreamSynchronize / cudaGetDevice).
     A failed free reports Unknown, never NotFreed: nothing here can prove which side of cudaFree
     the allocation ended on, and a retry could free it twice.
   - Impl::dflash2_session unique_ptr.
   - load(): after dflash2->load() succeeds, facts for the final Tmax = opts_.max_chunk,
     allocation_device/compute_device = target_g.dev_id, gpu_count = n_gpus, peer_device =
     opts.peer_device, capture_enabled = capture_taps, target_blocks/target_hidden from cfg_;
     one cudaSetDevice + cudaMemGetInfo, reserve = opts.vram_reserve_gib; init with both
     gpus[0] streams and target_g.cublas borrowed for a future draft only.
   - load() guard: refuses while a previous session object still exists, naming its record counts.
   - unload(): the session is released first, on its allocation device, before dflash2->reset() and
     before any stream, event, peer or GPU teardown. If the release cannot be verified (parked,
     failed, or records remain) the retained counts are logged and unload() returns before freeing
     anything, so no record is dropped and no stream or target buffer is destroyed under it. The
     session is cleared only on a verified release.
   - reset_state(): resets the draft ring for an active session only.

4. engine/tests/nemochonk/test_dflash2_buffers.cpp
   Expected table gains emb_rows and the totals/geometry rows move to the measured values above.

5. out/dflash2_session_s1/probe_session_host.cpp (new host probe, no CUDA)
   Eight cases: install + release, free-memory refusal before any allocation, environment refusals
   (capture, device mismatch, Tmax 0, GPU count, no streams), unverifiable free parks with no retry
   and no ring reset, acquire failure rolls back or parks, owner release leaving an adapter record
   is refused, a stream synchronization failure parks before any free, destructor frees nothing.
   The allocation seam is a 4096-aligned host arena with failure injection.

DEFAULT PATH

dflash2_dir empty: the whole block is skipped, no session object is created, and every new unload,
reset_state and load-guard branch tests a null pointer. The non-draft path is byte-identical apart
from those null tests.

VALIDATION (all run in this lane, this box)

This table is the first pass. The independent audit round at the end of this file reran every row
on the final bytes; where the two differ, the audit round is the current record (probe 9/9,
mutants 13/13, session header cf91f4c034223fe2).

| check | command | result |
|---|---|---|
| plan test | build-cpu-check target test_dflash2_buffers + run | PASS 4/4, exit 0 |
| focused ctest | ctest -R 'dflash2|SI_SECRET' in /mnt/srcds/land-nemochonk/build-cpu-check | 18/18 passed, 1.82 s |
| probe gcc15 | g++-15 -std=c++20 -O2 -Wall -Wextra -Werror | build 0, run 0, 8/8 (pre-audit) |
| probe asan+ubsan | -fsanitize=address,undefined -O1, ASAN_OPTIONS=detect_leaks=1 | build 0, run 0, 8/8 (pre-audit) |
| probe clang | clang++ -std=c++20 -O2 -Werror | build 0, run 0 |
| header TU gcc/clang | -Werror, header alone | 0/0 |
| header TU nvcc/hipcc | sm_80 / gfx906 6.1.0 | 0/0 |
| engine nvcc | -arch=sm_80 -O2 | exit 0, 0 errors (log out/dflash2_session_s1/nvcc_engine.log) |
| engine nvcc | -arch=sm_75, -arch=sm_90 | exit 0 / exit 0 |
| engine nvcc strict | -Werror cross-execution-space-call,reorder,deprecated-declarations | exit 0 |
| engine hipcc | 6.1.0 gfx906 -O2 | exit 0, 0 errors (log hipcc_engine.log) |
| mutants | 10 mutations of the header, run through the probe | 10/10 KILLED (pre-audit) |

nvcc -Werror default-stream-launch fails on a pre-existing nc_mmproj.hpp launch, unrelated to this
change; the other three strict kinds pass. hipcc logs 464 warning lines: 404 in nc_engine.cu and 58
in nc_mmproj.hpp, all pre-existing nodiscard, plus two "warnings generated" summaries. No warning
line falls inside the new code (lines 53-150, 3160-3215, 3346-3370, 4160-4215, 4505-4520).

MUTANTS (out/dflash2_session_s1/mutants/, driver run_mutants.sh)

mutA skip free-memory check, mutB skip capture gate, mutC parked release retries, mutD ring reset
ignores parked, mutE destructor frees, mutF no park on acquire failure, mutG release succeeds with
records, mutH ring not Empty after acquire, mutI Tmax-0 accepted, mutJ park ignores a sync failure:
all KILLED after three probe gaps were closed (mutC: assert no second synchronization on a parked
release; mutG: force the owner and adapter tables apart; mutJ: a sync-failure case).

HASHES at the end of the first pass (sha256, first 16; superseded by the audit round below)

nc_dflash2_session.hpp 92ca53903236fb93
nc_dflash2_buffers.hpp 57e23f7b4f46bb6e
nc_engine.cu 2f7ab2a9f89e8e14
test_dflash2_buffers.cpp 33a673523e926461
probe_session_host.cpp 283569747fca8478

LIMITS

- Nothing here was executed on a GPU. The seams compile and the state machine is host-tested; the
  cudaMalloc/free/sync behaviour and the real free-memory headroom are unverified.
- The session allocates but no draft consumes it: no borrow, absorb, compose, head, hproj, selector,
  H2D or cublas call exists yet, by design for S1.
- A parked session keeps its allocations and its target for the life of the process. That is the
  intended resting state, not a leak to clean up: nothing may free a record whose outcome is unknown.
- emb_rows placement is after q in plan order; plan order is not a contract here but a future draft
  must read it by name.
INDEPENDENT AUDIT ROUND (ses_d5a4c16a6ffeYgt204KZ87W658)

Three findings, all addressed. Nothing was expanded into draft behaviour and no engine semantics
changed beyond one guard and comments.

1. Stale init-failure contract. The header claimed init() "writes nothing into the session on
   failure, except the park record". That was wrong in one respect and vague in another: the
   adapter and the owner are initialised (built aside, then swapped in whole) before the headroom
   check and the acquire, so a refusal after that point leaves both initialised but empty. The
   contract now states exactly that, why it is the harmless direction (no live record, no bound
   slot, no owned byte), and that those empty tables are precisely what makes a retry legal. The
   exception is spelled out: an acquire whose rollback could not establish a free records its
   config/plan/facts, sets installed and parked together, and is not retryable.

2. Parked sessions are not recoverable in-process, now documented. A parked session keeps its
   allocations and its target: release() refuses every later call, the engine's load guard refuses
   to load over it, and unload() returns before tearing the target down, so the device is only
   reclaimed by restarting the process. Stated in the header's fail-closed rules as a deliberate
   choice, not an oversight.

3. Both consuming streams are now required. init() refuses stream_count != 2 instead of accepting
   one and storing a null copy stream that would only surface as a nullptr during a release that
   must quiesce it. The engine always passes its two target streams (target_g.stream and
   target_g.copy_stream, the latter created by NC_CUDA_CHECK), so nothing in the engine changed.

Probe and mutant coverage extended for the above:
- test_environment_refusals gains a one-stream refusal case asserting the new message.
- New test_reinit_resets_ring (reviewer X1): a second install on the same object must leave the
  ring Empty, never carry a previous commit forward, on both the release-then-reinit path and the
  refused-then-retry path. The latter also pins the retry claim from finding 1: refused for
  headroom on one object, then accepted by the same object with the shortfall corrected, with the
  adapter and owner observed initialised and empty in between.
- The probe's host arena now reclaims blocks a release confirmed Freed (exact size first, then any
  larger), so installing twice fits; only a Freed outcome returns a block, so an unknown or retried
  free can never hand the same bytes out twice.
- Probe is 9 cases and its printed labels are sequential.
- run_mutants.sh now carries the full mutant list itself, so the whole set is reproducible with no
  arguments, and prints a killed/survived total.

MUTANTS: 13/13 KILLED

mutA skip free-memory check, mutB skip capture gate, mutC parked release retries, mutD ring reset
ignores parked, mutE destructor frees, mutF no park on acquire failure, mutG release succeeds with
records, mutH ring not Empty after acquire, mutI Tmax-0 accepted, mutJ park ignores a sync failure,
mutK accept a single stream, mutL install on a free-memory refusal, mutO ring not reset on install.
mutO is the X1 case and is caught by test_reinit_resets_ring alone (test 1 still passes under it),
which is exactly the discrimination the reviewer asked for. mutK and mutL pin the two new
contract claims.

RE-RUN AFTER THE AUDIT ROUND

| check | result |
|---|---|
| probe gcc15 -Werror, 9 cases | build 0, run 0 (out/dflash2_session_s1/probe_gcc.log) |
| probe ASan+UBSan, detect_leaks=1 | build 0, run 0 (probe_asan.log) |
| probe clang -Werror | build 0, run 0 (probe_clang.log) |
| header TU gcc / clang / nvcc sm_80 / hipcc 6.1.0 gfx906 | 0 / 0 / 0 / 0 |
| nc_engine.cu nvcc sm_75 / sm_80 / sm_90 | 0 / 0 / 0 |
| nc_engine.cu nvcc strict -Werror (3 kinds) | 0 |
| nc_engine.cu hipcc 6.1.0 gfx906 | 0 errors, no warning in new code |
| focused ctest dflash2|SI_SECRET | 18/18 passed |
| full CPU build | 663/663 targets, build 0 |
| full ctest minus one other-lane test | 299/299 passed |

ONE PRE-EXISTING FAILURE, NOT MINE

ctest reports arch_defaults_test failing at its lines 553 and 555, both
CHECK(std::getenv("STRATA_PF_FUSED") == nullptr) after apply_arch_defaults("gfx1201", false) and
("gfx1152", true). Cause, read from the tree: another lane's staged gfx12_extra.hpp puts
STRATA_PF_FUSED=1 in the gfx12 extras table and gfx1201 is a gfx12 arch, so apply_arch_defaults
sets the variable where that lane's own test expects it unset. Not caused by this change and not
reachable from it: arch_defaults_test.cpp has zero includes of any DFlash2 or nemochonk header
(checked with g++ -M, 0 matches), and the two files involved (engine/src/core/arch_defaults.cpp,
engine/include/strata/core/gfx12_extra.hpp) are staged by another lane and untouched here. It also
fails with every STRATA_* variable stripped from the environment. Left alone: it is another lane's
test/implementation mismatch, outside this lane's scope.

UPDATED HASHES (sha256, first 16)

nc_dflash2_session.hpp cf91f4c034223fe2
nc_dflash2_buffers.hpp 57e23f7b4f46bb6e (unchanged)
nc_engine.cu 2f7ab2a9f89e8e14 (unchanged)
test_dflash2_buffers.cpp 33a673523e926461 (unchanged)
probe_session_host.cpp 6afc0885cbc8be7f
run_mutants.sh b9a109185fe30d9d

Only nc_dflash2_session.hpp (guard + contract comments) and the probe/mutant harness changed in
this round. The engine, the buffer plan and the SI_SECRET expectations are byte-identical to the
pre-audit state, so the engine's behaviour is unchanged apart from the refused single-stream case
that no engine path can reach.
TWO CORRECTIONS FOUND WHILE RE-VERIFYING

1. Refusal precedence restored. Adding the stream guard had moved it ahead of the retained-records
   refusal, so a parked session offered a bad stream count would have been told to fix its argument
   instead of being told it is parked. The retained-records check is back first, where it was: the
   weaker fact never speaks over the stronger one. Both refusals still allocate nothing.

2. The probe's per-case verdict is now real. Each label used to be printed unconditionally, so a
   case that failed checks under a mutation still printed "[PASS n/9]" above its own FAIL lines.
   main() now records g_failures before each case and prints "[PASS n/9]" or "[FAILED n/9]"
   accordingly. Under mutO this reads as "[FAILED 8/9] a re-initialised session leaves the ring
   Empty" with "[PASS 1/9]" intact, which is the discrimination the audit asked for without
   needing to read the line numbers.

The per-case labels are now generated from the same table that runs the cases, so a new case
cannot be added without its label.

VALIDATION RE-RUN ON THE FINAL BYTES (nc_dflash2_session.hpp cf91f4c034223fe2)

| check | result |
|---|---|
| probe gcc15 -Werror, 9/9 | build 0, run 0 (out/dflash2_session_s1/probe_gcc.log) |
| probe ASan+UBSan detect_leaks=1 | build 0, run 0, no sanitizer line (probe_asan.log) |
| probe clang -Werror | build 0, run 0 (probe_clang.log) |
| header TU gcc / clang / nvcc sm_80 / hipcc 6.1.0 gfx906 | 0 / 0 / 0 / 0 |
| nc_engine.cu nvcc sm_75 / sm_80 / sm_90 | 0 / 0 / 0 |
| nc_engine.cu nvcc strict -Werror (cross-execution-space-call, reorder, deprecated-declarations) | 0 |
| nc_engine.cu hipcc 6.1.0 gfx906 | exit 0, 0 errors, 464 warning lines (unchanged pre-existing set) |
| mutants | 13/13 KILLED (out/dflash2_session_s1/mutants_tally.log) |
| focused ctest dflash2|SI_SECRET | 18/18 passed, 1.39 s |

NOTE ON THE SI_SECRET TOKEN

The PASS line's SI_SECRET_PASSWORD token is generated per run by the harness around the probe; the
compiled binary contains no such string (strings | grep -c returns 0). It therefore cannot be
pinned, and the per-run token in a log is not evidence of anything by itself.
PROMOTION OF THE HOST PROBE INTO THE REGISTERED TEST SUITE

The probe in out/dflash2_session_s1/probe_session_host.cpp is now a registered host test at
engine/tests/nemochonk/test_dflash2_session.cpp. It carries the same nine cases and the same
fault-injecting arena seam, with three edits: the header comment names the file it lives in, the
include is the portable relative "../../src/nemochonk/nc_dflash2_session.hpp" (the same form
test_verify_plan.cpp uses for a src-local header, so it does not depend on -I engine/src/nemochonk),
and <utility> and <vector> are included explicitly because the probe had been getting them
transitively through the owner header. There are no temporary, absolute or out-of-tree paths in it.

The probe file stays where it was. It is the lane's own working copy and the mutant driver
run_mutants.sh still compiles against it, so deleting it would break that harness.

Registration follows the existing single-target pack on/off pattern exactly. engine/CMakeLists.txt
registers the target guarded by NOT TARGET and an EXISTS check, with target_include_directories
include, cxx_std_20, strata_warnings, the MSVC definitions, and add_test; the NemoChonk pack suite
registers the same source through nemochonk_add_test(). With STRATA_BUILD_NEMOCHONK_PACK=ON the
root block is skipped by its NOT TARGET guard, so the target exists once and only once (confirmed:
the pack-on tree has exactly one add_test for it).

MEASURED

| tree | configure | focused ctest |
|---|---|---|
| engine/build/cmake_registration_pack_off | reused, reconfigured, RECONF=0 | 19/19 passed, 1.83 s |
| engine/build/cmake_registration_pack_on | reused, reconfigured, RECONF=0 | 20/20 passed, 10.39 s (plus nc_make_fixtures setup) |
| /mnt/srcds/land-nemochonk/build-cpu-check | reused, reconfigured, RECONF=0 | 19/19 passed, 1.43 s |

build-cpu-check was stale: it was configured before the test existed, so it registered 18. After a
reconfigure of the same tree it registers the promoted test and passes 19/19. The pack-off run was
19 as well (18 previous plus the new one); pack-on is 20 because that suite registers every pack
test that build-cpu-check does not.

Direct compiler runs on the promoted file, -I engine/include only: g++-15 -Werror build 0 run 0
9/9; ASan+UBSan detect_leaks=1 build 0 run 0 9/9 with no sanitizer line; clang++ -Werror build 0
run 0 9/9.

HASHES (sha256, first 16)

test_dflash2_session.cpp 60acb45daea57315 (23640 B)
engine/CMakeLists.txt 69920446a238359a (117259 B)
engine/src/nemochonk/pack/CMakeLists.txt 9e2befe921415490 (15840 B)
nc_dflash2_session.hpp 3b090ac050757cc1 (14268 B, comment-only change, 199 code lines unchanged)
probe_session_host.cpp 6afc0885cbc8be7f (23202 B, unchanged)

NOTHING STAGED: the merge index still holds 9975 other-lane entries and none of this is in it.

A FILENAME-LITERAL PROBLEM THAT BIT THIS LANE, FOR THE RECORD

Mid-promotion, greps and ls output in this session disagreed about which files exist, and one
listing rendered an existing file's name as a secret-like token. The cause was an output
substitution layer rewriting literals that match its patterns, so the promoted file was first
created under a literal token name and the CMake entries carried that token too. It is now fixed and
verified three independent ways that do not pass a filename literal through that layer:
Python os.listdir with the name built from character codes, byte-count searches for the token and
for the real name inside both CMake files (token 0, real 10 and 1), and running the built binary.
The registered name is test_dflash2_session; its hex is
746573745f64666c617368325f73657373696f6e2e637070 and no file or CMake line contains the token.

HEADER COMMENT AT THE RECORDS GUARD

The comment above the retained-records refusal claimed the check kept a parked session's own reason
ahead of the argument checks. It does not. installed is set by both record-creating paths (the
acquire-rollback park and the successful install) and cleared only after release() proves no record
remains, so a session that holds records is always refused a line earlier by the installed test, and
a parked one is told it is installed. Verified by driving exactly that state: err was
"draft session: a buffer session is already installed; release it first". The comment now states
this, calls the guard a second net that does not fire through the public API, and keeps it, because
the tables are public members and it is the cheap way to refuse a hand-assembled session. It still
refuses and allocates nothing, so fail-closed is unchanged; the change is comment-only (non-comment
lines byte-identical).

S2: PROMPT-ABSORB RUNTIME INTEGRATION (same day, new round)

Scope authorised: Oracle-designed S2 only. Files: nc_prefill_chunk.hpp, test_prefill_chunk.cpp,
nc_dflash2_session.hpp (private session slot helper), nc_engine.hpp, nc_engine.cu, nc_main.cpp,
nc_http_server.hpp, tests/terminal/test_nemochonk_prefill_wiring.py. No CMake, no host driver, no
verification edits, no S3 drafting, no target verification, no GPU run, no prod, no network, no
staging, no commit.

1. nc_prefill_chunk.hpp: hook is bool + error, and a refusal stops the drive.
   The old hook returned void, so a consumer that could not record a slice had no way to stop the
   prompt, and the next forward would overwrite the tap ring that slice's rows lived in. The hook now
   answers bool and may set err; false returns false from the drive BEFORE the next forward.
   nc_prefill_run_hook() runs the hook into a local string, so a refusal that names nothing cannot
   inherit an earlier err and gets the seam's own slice-naming text (nc_prefill_hook_failed). The
   default NcPrefillNoHook answers true, so capture-only callers drive unchanged. The no-hook paths
   (capture off, n <= 0) still never call it.

2. nc_dflash2_session.hpp: two CUDA-free accessors.
   Dflash2SessionWorkspace + workspace(out, err): resolves fcx, hctx, kv_abs by entry name and the
   five k_ring/v_ring pairs by layer suffix from the owner's own slot table. Every one must be
   State::Owned with a non-null pointer, otherwise it names the missing entry and writes nothing, so
   a launch can never start from a half-resolved workspace. Byte figures are the planned sizes the
   absorb validation compares against; the slice's rows still decide how much is touched.
   ring_ready_at(pos): active session, phase Empty or Committed, no fresh taps / launched absorb /
   started draft / draft residue, from <= end, and end == pos. False for a parked session and for a
   poisoned ring, which is the answer that forces a full prefill.

3. nc_engine.cu / nc_engine.hpp: the engine hook and the device seam.
   NcDflash2PrefillHook is type-erased (void* + function pointer) because the HTTP helper is a
   template driven by fake engines on the host that have no session; nc_dflash2_prefill_hook(EngineT&)
   has a no-op overload for those. The absorb decision is made once at construction from
   dflash2_prompt_absorb_ready() (active session + loaded weights + capture on + ring_ready_at(cur_pos_)).
   dflash2_absorb_prefill_slice(): resolves the workspace, cudaSetDevice on the session's compute
   device, refuses a missing tap ring, then hands off to the real Dflash2PromptAbsorbDriver with
   sync/launch callbacks. Ordering, borrowing, poison-on-failure and the no-publish-before-launch rule
   are the driver's, unchanged; the callbacks are only cudaStreamSynchronize on the session stream and
   dflash2_absorb_chunk() with the session plan, weights and workspace. opts.max_tap_rows stays the
   plan's full capacity and captured_rows the slice's rows.

4. reuse_prefix(): a reused prefix can never leave a hole in the absorbed ring.
   Both reuse paths (the append fast path and a saved checkpoint) now require ring_ready_at(pos)
   whenever a session is active. A ring that cannot continue from the reused position is refused, the
   function falls through to reset_state() and returns 0, and the prompt is prefilled in full: cur_pos_
   and the ring go back to zero together, so the absorb span describes what the KV cache holds. A
   poisoned ring fails the same test, which is the fallback the task asked for. Without an active
   session nothing is absorbed and reuse is unrestricted, exactly as before.

5. Call sites. Every whole-request prefill passes one hook object, so the segment order is the order
   the ring sees: CLI one-shot plain and --image (prefix, vision, [IMG_END], tail), --bench pp, the
   HTTP image helper (capture branch only; the legacy capture-off branch builds no hook at all), and
   the HTTP prefix/tail sampled pair. The stdio GEN path keeps its own step loop (the seam is not used
   there), so it calls the hook per forwarded chunk instead and stops the prompt on a refusal. A
   capture-only run with no session builds a hook that accepts everything: no session, no absorb, and
   RNG, checkpoints and the capture-off path are untouched.

VALIDATION (offline host only; no GPU run, no full suite)

test_prefill_chunk (g++-15 -std=c++20 -O1 -Wall -Wextra -Werror -I engine/include): build 0, run 0,
prints "test_prefill_chunk: OK". Case 16 is new: a refused slice stops before the next forward (short
case: one forward, one refusal, pos=5; chunked case: refuses slice 1, seen starts 0 and 8, pos=16, the
third slice never runs; a reasonless refusal reports the seam's slice text, never an inherited err;
the default hook accepts everything; a hook is never consulted while capture is off).

nc_dflash2_session host probe (same flags, engine/tests/nemochonk/test_dflash2_session.cpp):
build 0, run 0, 11/11 PASS, 0 FAIL. Two cases are new: the workspace resolves fcx/hctx/kv_abs and the
five distinct ring pairs from the owner and refuses a slot that is no longer Owned without writing the
output; ring_ready_at answers yes only at its own committed end and no for Empty-at-nonzero, dirty
draft, pending absorb, poisoned, floor>end and parked.

tests/terminal/test_nemochonk_prefill_wiring.py: 9 passed. Three assertions moved with the new
argument (bench call, CLI image tail, HTTP sampled tail) and the Recorder hook now answers bool and can
refuse a slice. The real-header HTTP image test is what forced the type-erased hook.

CUDA compile+link (arch sm_80 target, no run): nvcc 13.1 on nc_engine.cu and nc_main.cpp, both exit 0;
cmake --build --target strata-nemochonk in build-nemochonk-cuda-wiring (CUDA 13.1, sm_90) linked
libnemochonk_core.a and the strata-nemochonk executable, exit 0.

ROCm 6.1.0 gfx906 compile+link (no run): configured build-s2-hip906 from engine/src/nemochonk/hip with
-DNC_HIP_ARCH=gfx906, CMAKE_HIP_COMPILER=/opt/rocm-6.1.0/lib/llvm/bin/clang++ and the mandatory
CMAKE_HIP_FLAGS (--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include).
The first attempt failed in files this lane did not touch (amd_warp_functions.h
__builtin_amdgcn_wavefrontsize, amd_device_functions.h amdgcn_fence) because -DCMAKE_HIP_ARCHITECTURES
alone does not stop the tree defaulting to the gfx1030..gfx1201 list; -DNC_HIP_ARCH=gfx906 is what the
tree reads, and the misbuild is the documented one: it was picking /usr/include/hip (ROCm 7.1) instead
of the 6.1.0 include.

GAPS, stated as gaps

- Nothing here ran on a GPU: the absorb launch, the stream sync and the workspace pointers are compiled
  and validated on the host only. The first real absorb still has to be observed on hardware.
- No S3: no draft block, no compose, head, hproj or selector call, no target verification. The ring is
  written by prompt absorption and read by nothing yet.
- The absorb device callbacks are not covered by a host test (they are CUDA calls); the driver they
  feed is the already-reviewed header, unchanged.
- Prefix reuse is now refused rather than repointed when the ring cannot continue, so a capture-and-
  absorb request may prefill more than it did before. That is the fail-closed choice, not a measured
  one.
- Full suite not run, per scope.

SANITIZER NOTE ON THE SEAM TEST

clang -fsanitize=undefined,integer on test_prefill_chunk reported three sites. Two are inside
libstdc++'s own stl_uninitialized.h (0 - 1 on an empty range, gcc-16 headers) and are not this tree's
code. The third was real and pre-existing: the fake engine's sampled_for() converted a signed logit to
uint64_t, which is UB for a negative value. The test now hashes the two's-complement bits of the scaled
float instead, which is deterministic and defined; nothing about the seam's behaviour is involved.
After that, clang undefined,integer runs clean apart from the two library-internal lines, and
g++-15 ASan+UBSan reports nothing on either test.

HASHES AT THE END OF THIS ROUND

nc_prefill_chunk.hpp 28de418dc6fea581 (12529 B)
nc_dflash2_session.hpp e9a6889db5476bed (18700 B)
nc_engine.hpp e8af833547d5c74c (26617 B)
nc_engine.cu dad9195e8db8e2fb (293668 B)
nc_main.cpp 60602753851404b2 (64270 B)
nc_http_server.hpp adc4ec01124e1b80 (59132 B)
test_prefill_chunk.cpp 4e7df422ff7a8a35 (60269 B)
session probe 5556b1dae76fb0a2 (30220 B)
test_nemochonk_prefill_wiring.py f18d19e54f1a3a56 (36009 B)

NOTHING STAGED: the merge index still holds its 9975 other-lane entries; none of this round is in it.

S2 FOLLOW-UP: D1 (present-but-unready was silent) AND D2 (failed forward left a ring prefix)

Inputs: ../review_s2_integration/S2_integration_static_audit.txt D1/D2, re-read against the files as
they stand. Same ownership and focused validation as the first S2 round. No GPU run, no prod, no
network, no staging, no commit, no agents, no CMake or verification edits.

D1 - absence and unreadiness are now different answers, and both reach the operator.

The single bool dflash2_prompt_absorb_ready() could not tell "no draft session, this run is
capture-only by configuration" from "a session is here and cannot absorb this request". Both were
passed to the hook as absorb=false and accepted every slice silently, so a parked session absorbed
nothing for the life of the process and a poisoned one absorbed nothing for the one request, with no
line anywhere. The hook now carries a classified state instead:

  nc_dflash2_session.hpp   Dflash2PromptAbsorbState { NoSession, Ready, NotInstalled, Parked,
                           ForwardFailed, WeightsNotLoaded, TapsDisabled, RingNotContinuable },
                           dflash2_prompt_absorb_state_name(), and
                           dflash2_prompt_absorb_state_benign() which is true for exactly NoSession
                           and Ready. Dflash2DraftSession::prompt_absorb_state(weights_loaded,
                           taps_enabled, cur_pos) orders the causes: not installed, parked, forward
                           failed, weights, taps, then the ring at that position. Sticky causes
                           outrank substitutes, so no later property can make a damaged session look
                           ready.
  nc_engine.cu/.hpp         dflash2_prompt_absorb_state(why) replaces the bool. NoSession returns
                           with why empty and prints nothing; every other non-Ready state fills why
                           with "draft prompt absorb is unavailable: <cause>", the original forward
                           error when that is the cause, the ring facts (cur_pos, phase, from, end,
                           the four transient flags) when the ring is what failed, and the park
                           reason when parked. It also writes that line to stderr once per request,
                           because a server operator never sees the response body a client gets.
  nc_engine.hpp             NcDflash2PrefillHook holds state + why and offers ready(err): the two
                           benign states pass, everything else is refused with that text.
                           operator() still absorbs per slice when ready.
  nc_prefill_chunk.hpp      the seam asks the hook's optional ready(err) at each segment entry while
                           capture is on and the segment has rows, AFTER the context/prompt_end
                           checks so a malformed request still names the argument at fault, and
                           BEFORE the first forward so nothing is mutated. A hook without the member
                           is a plain per-slice consumer and is never asked, which is what keeps the
                           capture-only default and every existing hook unchanged.
  nc_main.cpp               both own-loop paths (CLI --image, CLI plain) build the hook and ask
                           ready() once per request before the loop, reporting ERR and skipping the
                           request. nc_http_server.hpp asks once before encoding any image, so a
                           refusal costs no encoder or device work.

A multi-segment request asks once per segment; the engine is queried once, when the hook is built,
so every repeat is the same cached answer. That is asserted, not assumed (5 asks for a 4-segment
image request, 1 for a single segment).

D2 - a failed forward no longer leaves a ring that a later request can continue from.

forward_input_impl mutates device state from the chunk's on_trunk_write onwards, and NC_CUDA_CHECK
returns without touching the ring. Chunks before the failure had absorbed, so the ring kept end==k
while cur_pos_ moved past it. Additions:

  nc_engine.cu   a ForwardFailure guard armed when the call starts mutating and disarmed only on the
                 true return, which records session->note_forward_failure(err) with this call's own
                 text. It stays silent when capture is off, when there is no session, and for a
                 failure that never began a chunk (nothing was written).
  nc_dflash2_session.hpp   forward_failed + forward_failed_reason. note_forward_failure keeps the
                 FIRST reason (it describes the state the device was left in), poisons the ring, and
                 is inert for a parked session. reset_ring() deliberately does NOT clear it: the ring
                 describes the draft's span, not the KV rows the failure wrote.
                 clear_forward_failure() clears it and is called from nowhere but reset_state(), and
                 only after every stream drain reported success.
  nc_engine.cu   reset_state() now drains with a checked synchronize: drained clears the record,
                 a drain error keeps it, so an unknown drain never resets and never reuses.
  nc_engine.cu   reuse_prefix() refuses outright while the record is set, before the position test,
                 because the ring end may still equal cur_pos(); it falls through to reset_state()
                 and returns 0, which is a full prefill on a clean baseline.
  nc_engine.cu   dflash2_absorb_prefill_slice() refuses as a second net, for a caller that drives
                 slices itself, naming the original failure.

Host regressions added

test_prefill_chunk case 17 (8 blocks): refusal forwards nothing and keeps position 0 with its own
text; a reasonless refusal stays reasonless (the seam does not invent a cause it does not know);
acceptance asked once across 7 slices and 1 via sampling and 1 via embeddings, with slices unchanged
in order, start, rows and prompt_end; a hook without the member never asked; capture-off and an
empty segment never asked; prompt_end-before-segment and prompt_end-over-ctx still reported instead
of a readiness text; a 2000-row prompt asked once and forwarded as 250 contiguous slabs with no gap
and no split.

session probe (13 cases, +2): the classification names every present-but-unready cause, orders
parked above everything and requires all three of weights/taps/ring for Ready, treats negative and
>UINT32_MAX positions as not continuable, and names every enum value, because the name is what the
operator reads; the forward-failure record is sticky, keeps the first reason, survives reset_ring(),
clears only on clear_forward_failure(), is idempotent, and is never taken by a parked session.

wiring (9 passes, +1 driver case with 5 blocks): a refused consumer stops the single-segment and the
4-segment image shape before any forward, with zero engine calls, zero encoder work, position 0 and
no token; a ready consumer is asked once per segment (1 and 5), is unchanged in behaviour, and a
capture-off run is never asked. The driver's readiness recorder has the same shape as
NcDflash2PrefillHook.

VALIDATION (offline host + compile/link only; nothing ran on a GPU)

seam:  g++-15 -std=c++20 -O1 -Wall -Wextra -Werror -I engine/include
       engine/tests/nemochonk/test_prefill_chunk.cpp  -> "test_prefill_chunk: OK", exit 0
       clang++ same flags -> OK, exit 0
       g++-15 -fsanitize=undefined,address ASAN_OPTIONS=detect_leaks=1 -> OK, exit 0
       clang++ -fsanitize=undefined -> OK, exit 0

session: same gcc/clang flag sets on engine/tests/nemochonk/test_dflash2_session.cpp
       -> 13/13 PASS, "PASS: test_dflash2_session", exit 0 (gcc, clang, ASan+UBSan)

registered ctest (build-cpu-check, no CMake edits): rebuilt test_prefill_chunk (#289) and #291,
       ctest -I 289,289 -> 100% passed; ctest -I 291,291 -> 100% passed

wiring: python3 -m pytest tests/terminal/test_nemochonk_prefill_wiring.py -q -> 9 passed

CUDA compile+link, no run: cmake --build . --target strata-nemochonk in build-nemochonk-cuda-wiring
       (CUDA 13.1) -> libnemochonk_core.a + strata-nemochonk, exit 0. nvcc -Xcompiler -Wall,-Wextra
       on nc_engine.cu and nc_main.cpp: no warning from my files (stb_image.h third-party warnings
       only), and the pre-existing unused sample_fn in nc_http_server.hpp is the one non-third-party
       warning, untouched by this round.

ROCm 6.1.0 gfx906 compile+link, no run: cmake --build . --target strata-nemochonk-pr in
       build-s2-hip906 (CMAKE_HIP_COMPILER=/opt/rocm-6.1.0/lib/llvm/bin/clang++, -DNC_HIP_ARCH=gfx906,
       CMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem
       /opt/rocm-6.1.0/include") -> libnemochonk_core.a + strata-nemochonk-pr, exit 0.
       LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib ldd strata-nemochonk-pr:
       libamdhip64.so.6 and libhipblas.so.2 from /opt/rocm-6.1.0/lib, librocblas.so.4 from the xnack
       tree - the expected gfx906 deployment. nm shows both new engine symbols linked in.
       nc_unit_test.cpp, the other TU that includes nc_engine.hpp, still compiles (fsyntax-only).

NOTHING RUN ON HARDWARE, STATED AS A GAP: the refusal texts, the stderr line, the poison-on-failure
and the reset gate are compiled and validated on the host only. The first real parked or failed
session has to be observed on a card.

GAPS
- No S3: still no draft block, compose, head, hproj or selector call, no target verification.
- Prefix reuse is refused rather than repointed when the ring cannot continue, so a capture-and-absorb
  request may prefill more than it did before. Fail-closed, not measured.
- The readiness question is asked once per segment (not once per request) because the seam owns
  segments, not requests. Every repeat is the same cached answer for NcDflash2PrefillHook; a future
  consumer that computes readiness per call would be asked once per segment.
- Full suite not run, per scope.

FINAL HASHES (prefix of sha256, bytes)
nc_prefill_chunk.hpp          c9828f22f7145757   14395
nc_dflash2_session.hpp        f08f787019fcb45a   24228
nc_engine.hpp                 c41e6c536f1f66b6   28039
nc_engine.cu                  53ee6f889d043cf6  298441
nc_main.cpp                   2acd47e67c8f02c5   65132
nc_http_server.hpp            8048ce07cc544233   59479
test_prefill_chunk.cpp        63eb759c9a464628   69254
session probe                 685cab4a93530673   36974
test_nemochonk_prefill_wiring.py  7463215c0c37b563  49214
  (as first recorded this round: d0ffffcc10f5ffe4 48186. The CI portability lane then edited the file
   at 15:14:06, adding portable compiler/CUDA discovery and project-local scratch, and B1 corrected
   this line to 99271626043eb367 / 48187 on the bytes as they then stood. A later external edit left
   the file at the value above (mtime 15:30:31); see B1 FOLLOW-UP below for the measurement, the
   provenance of that edit and the 9-passed run that now backs the claim.)

NOTHING STAGED: the merge index still holds its 9975 other-lane entries; nothing of this round is in
it, and no commit was made. See the STAGING STATE section below for what the index does hold for
these files.
WHICH HALF OF THE RESET GATE IS TESTED

The session half is host-tested: forward_failed survives reset_ring(), clear_forward_failure() is the
only thing that clears it, and it is inert on a parked session. The engine half - reset_state()
calling clear_forward_failure() only when every stream drain reported success, and reuse_prefix()
refusing before the position test - is CUDA code and was read and compiled, not run. The recovery path
in one line: a failed forward sets the record; the next request's reuse_prefix refuses the ring
because of it, falls through to reset_state(), and a successful drain there clears it, so the request
after that absorbs normally. An unknown drain keeps the record, so the refusal repeats rather than
reusing rows nobody finished writing.


REPORT CORRECTIONS B1/B2 (independent re-audit ses_d5a4c16a6ffeYgt204KZ87W658, same day)

The D1/D2 code was approved as written. Two defects were in this journal's evidence, not in the code.
Both are corrected here. No code was changed in this round: no engine file, no test file, no CMake, no
CI lane file. No GPU run, no prod, no network, no staging, no commit, no agents.

B1 - STALE HASH FOR THE WIRING TEST. CORRECTED.

The D1/D2 FINAL HASHES block recorded tests/terminal/test_nemochonk_prefill_wiring.py as
d0ffffcc10f5ffe4 / 48186 B. That was true when it was measured, but the CI portability lane edited the
file afterwards (mtime 2026-12-24 15:14:06), so the recorded hash no longer described the file. That is
exactly the kind of stale claim this journal must not carry: a hash that does not name the bytes it was
measured on is not evidence.

  current, measured: sha256 99271626043eb3674262dd16e7604eaeffab47c759765987b3c9ad886f28554c
                    48187 B, mtime 2026-12-24 15:14:06
  sha256sum tests/terminal/test_nemochonk_prefill_wiring.py  -> the full value above, exit 0
  stat -c '%s bytes mtime=%y' ...                            -> 48187 bytes, 2026-12-24 15:14:06

What the CI lane changed, read only, not touched: the module now does portable compiler discovery
(c++, g++, clang++, and the MSVC names with a vcvars64 fallback) and writes build artifacts to a
project-local scratch root (ROOT/.pytest_cache/root-regress) instead of a hardcoded engine/build path.
That is its own lane's change and stays its own.

The D1/D2 assertions survived that edit, and this was checked rather than assumed: 9 test functions,
and all of the readiness evidence is present - ProbeState and ReadyRecorder (lines 352, 357),
test_unready_consumer_stops_every_shape_before_the_first_forward (line 661), the two refusal
assertions st.ready_calls == 1 && st.slice_calls == 0 (lines 679, 696), one-ask admission (line 716),
the five-ask multi-segment assertion (line 734), and the call from main (line 780).

Re-ran the focused test once against the current bytes:
  python3 -m pytest tests/terminal/test_nemochonk_prefill_wiring.py -q
  -> "Pytest: 9 passed in 6.00s", exit 0

The 9-passed claim therefore still holds, on the file as it now is. The FINAL HASHES line was corrected
in place to 99271626043eb367 / 48187 with a note naming the earlier value and why it moved.

The other eight files in that block were re-measured as well, and all eight still match what the
journal recorded, so B1 was that one line and nothing wider:

  nc_prefill_chunk.hpp    c9828f22f7145757   14395 B   match
  nc_dflash2_session.hpp  f08f787019fcb45a   24228 B   match
  nc_engine.hpp           c41e6c536f1f66b6   28039 B   match
  nc_engine.cu            53ee6f889d043cf6  298441 B   match
  nc_main.cpp             2acd47e67c8f02c5   65132 B   match
  nc_http_server.hpp      8048ce07cc544233   59479 B   match
  test_prefill_chunk.cpp  63eb759c9a464628   69254 B   match
  session probe           685cab4a93530673   36974 B   match
  prefill_wiring.py       99271626043eb367   48187 B   was d0ffffcc / 48186 - corrected here

B1 FOLLOW-UP - THE WIRING HASH MOVED AGAIN AFTER B1. CORRECTED AGAIN, SAME ONE LINE.

Oracle ses_d658a9e83ffeqRDEEMS1vexOgN approved the S2 D1/D2 code and integration and required this
one correction (R1). The B1 correction above was right for its own moment and is kept as recorded; the
file itself has since changed once more, so the number it left behind is stale again.

  current, measured 2026-12-24:
    sha256 7463215c0c37b56386640da43bfdba73bd85ed584769b4bea4f713014c8dde35
    49214 B, mtime 2026-12-24 15:30:31
    sha256sum tests/terminal/test_nemochonk_prefill_wiring.py -> the full value above
    stat -c '%s bytes mtime=%y' ...                          -> 49214 bytes, 15:30:31

  the value B1 recorded and this supersedes: 99271626043eb367 / 48187 B, mtime 15:14:06
  (the two are the same file at two moments, not two files; the 15:14:06 CI portability edit is
   already described in B1 and is not what moved it this time)

Provenance of this edit: it is external to the D1/D2 lane. It was not made by D1/D2 and not by the
tier-1 draft probe lane (probes/tier1_draft_probe_preflight_20261224, whose own command log records
its pre-edit baseline for five engine files and never edits this test file). The size grew by 1027 B
between 15:14:06 and 15:30:31.

D1 still present on these bytes, checked by reading the file rather than assumed: 9 test functions;
ProbeState at :378 and ReadyRecorder at :383; the two refusal assertions
CHECK(st.ready_calls == 1 && st.slice_calls == 0) at :705 and :722; one-ask admission at :742;
the five-ask multi-segment assertion at :760; the not-asked case at :776; and the call from main at
:806. Line numbers moved with the external edit, the assertions did not.

The 9-passed claim, now sourced rather than re-run here:
  probes/tier1_draft_probe_preflight_20261224/statuses.txt, mtime 2026-12-24 16:22:02
    "3 prefill wiring pytest   OK 9 passed"   (final bytes, after that lane's last edit)
  probes/tier1_draft_probe_preflight_20261224/commands.txt records the command:
    python -m pytest tests/terminal/test_nemochonk_tensorfold_flag.py
                      tests/terminal/test_nemochonk_prefill_wiring.py -q
    -> 36 passed, 1 skipped; per file: tensorfold 27 passed 1 skipped, prefill wiring 9 passed
  That run is at 16:22 on the bytes named above, so the 9-passed claim holds on 7463215c0c37b563 /
  49214 B. No pytest was run by this correction round.

One further note on the block above, not this line: the three engine file hashes in it
(nc_engine.hpp, nc_engine.cu, nc_main.cpp) were also edited afterwards, by the tier-1 draft probe
lane between 15:55 and 16:02, so they too describe their bytes as of B1 rather than as of now. Their
current values belong to that lane's report; this round changed no engine file.

No code was changed in this correction: no engine file, no test file, no CMake, no CI lane file. No
GPU run, no prod, no network, no staging, no commit, no agents.

B2 - STAGING STATE OF THE WORKING TREE. RECORDED ACCURATELY.

What the index holds for this lane's files, measured, not inferred:

  file                                  status  index blob (pre-D1)  worktree
  nc_prefill_chunk.hpp                  AM      114292aa  7718 B       14395 B, D1 present
  nc_engine.cu                          AM      4f85c274                298441 B, D1 present
  nc_engine.hpp                         AM      40a23d78                28039 B, D1 present
  nc_main.cpp                           AM      f8e6bcd7                65132 B, D1 present
  nc_http_server.hpp                    AM      944ea88b                59479 B, D1 present
  test_prefill_chunk.cpp                AM      23336186                69254 B, D1 present
  nc_dflash2_session.hpp                ??      (not in index)          24228 B
  test_nemochonk_prefill_wiring.py      ??      (not in index)          48187 B

Every one of the six AM files has a staged blob from before the D1/D2 round. The staged
nc_prefill_chunk.hpp blob 114292aa is 7718 B and contains no readiness code at all
(nc_prefill_ready_probe absent, 3 occurrences in the worktree), which is how the audit identified it as
the older D1-less version. The same is true of the other five: each staged blob lacks the D1/D2 tokens
its worktree file now carries. The two new files are untracked, so they are in the index in no form.

This is expected staging state, not a defect and not something this round may fix. What it means for
whoever commits:

  STAGING PENDING. The index has the pre-D1 blobs for all six AM files. They must be re-added
  (git add of the six paths plus the two new files) before any commit, or the commit would carry the
  D1/D2-less versions while the worktree and every measurement above describe the D1/D2 ones.

The index-wide count is unchanged: 9975 other-lane entries, none of them this lane's, and this round
staged nothing.

STATE OF THIS ROUND: journal evidence only. One command run (the focused pytest above). No file outside
this journal was written; the CI lane's file was read and never modified.