helper-ipc-diet: startup double free, attribution state 2026-12-06

HEAD a75f1ab158. No fix authored: the two frees are not yet named, and a fix on a guess is refused.
Crash binary unchanged on purpose: build-906/strata = e4c71500e1a103223eb808db42ff397bde292a55b4ecec4a030cf30afcca7176,
sha256-identical to run/round3-pin-20261205/rpcw-hip/strata. src/ and include/ clean at HEAD.

CRASH
free(): double free detected in tcache 2, SIGABRT at engine startup, 13/13 bench generations and 1/1 prod.
Config: 2x Radeon VII engine + CUDA expert helper, two channels, prompt tier on (tier=1), STRATA_PREFILL_MMQ=0.
tcache 2 means glibc saw the same small chunk freed twice: both frees are on the glibc malloc heap, not cudaFreeHost.

BISECT BY RECORDS ALONE (no boot, no GPU). Table: build-906/vg-out/bisect.txt, tool tools/bisect_helper_boots.sh
last good  0b0d0cc0b191a7b8 from source c1b754e9c2, same build-906: tier=1, up=1, ABORT=0 across arms A0-A6 r1/r2
crashing   e4c71500 (pin of 158502f821): same config, ABORT=13/13
link: git diff --stat c1b754e9c2 6ca510b9f2 -- src include metal sycl is EMPTY
so the fault lies inside my 12 commits 6ca510b9f2..158502f821. Proven from records, not assumed.

ABORT WINDOW (fixed code position, so not stray corruption)
last line my binary prints: strata prefill fp16 down config = src/prefill/prefill.cpp:2389, inside Prefill::carve().
champion 6e2b48f45d26fa20 continues with strata hc: CUDA1 at that point.
window = carve tail, then init tail (warm_gemm_libraries), then generate.cpp:12873-12952
(init_prompt_paths -> uma_refuse_chunk_if_full -> arm_prompt_helpers).

ELIMINATED, each by measurement, not opinion
1 pin is faithful: its sha reproduces and every object is newer than its delta source; no misbuild of the delta files.
2 header skew / ODR: build-906 carries no depfiles (*.d=0, compiler_depend.*=0) yet tools/stale_headers.py finds 0
  stale objects for all 4 delta headers, and all 5 delta sources are fresher than their objects. The 3 delta headers
  are comment-only, so they cannot change any layout. No memcpy/memset over Impl or HpLane exists.
3 Prefill::release() (prefill.cpp:1510-1568): every free is cudaFreeHost, cudaFree or cudaEventDestroy. Not glibc.
  It cannot raise the observed message. Double invocation is guarded by if (!impl_) return.
4 valgrind 3.26 over all 6 expert_helper tests: 0 double-free / invalid-read / invalid-write hits
  (fallback test timed out under valgrind, 0 hits). The fault is not reachable from the CPU tests.
5 peer and stage-helper machinery inert: STRATA_PREFILL_MMQ=0 makes mmq_plan().any false, early-out
  prefill.cpp:2683 and :2865.
6 uma_refuse_chunk_if_full (generate.cpp:2234) returns at once because borrows is true (the run borrows KV).
7 PrefillWarmer: constructed only when src->warms() (prefill.cpp:2118, opt-in STRATA_PREFILL_WARM=1); the failing
  env does not set it. Its thread only calls src->warm(); all 6 submit() sites sit in run_impl, which never runs:
  no claim-trace line was printed and the helper served 0 rows before the abort.
8 HpLane cross-thread handoff is c = std::move(m.hp_lane) (prefill.cpp:5886): a valid move, and in run_impl.
9 vector and string members of Impl and HpLane are freed only at teardown or reset, both after startup.

WHAT DOES RUN AT THE ABORT POINT (complete list)
arm_prompt_helpers() (generate.cpp:12915) returned true: no refusal print appeared. It then runs
set_helper_ram_relief() and set_prompt_helper() (prefill.cpp:2801-2856), the only delta functions executing.
Those two do: prompt_buffer_ensure (mmap only, idempotent, expert_helper_socket.cpp:693), stderr prints, and
m.hp = helper. They perform no glibc allocation and no glibc free.

CONCLUSION
The delta is proven causal by 1 and the bisect, yet no delta line at the abort point frees anything. Static
attribution is exhausted, so the two chunks must be named by a tracer on one real boot. Nothing further will
be changed on a guess.

NEXT STEP FOR THE WINDOW OWNER
MODE=valgrind tools/trace_double_free.sh --token --token -- <exact launcher command>   (WAIT_SECONDS=180)
gives both frees at once: the invalid or double free, the line that freed it before, and the allocation site.
MODE=gdb instead gives the faulting stack and the pointer value. The harness refuses to run without two
--token flags, never types a process pattern on a command line, and does no teardown unless STOP_SCRIPT is
given. Stop the pair supervisor through its run/*-supervisor.json state file first, or it respawns the engine.

LANE
CPU only, no boots, no GPU, prod :8009 untouched.

ADDED 2026-12-06 (later same session), two further eliminations
10 new-call theory REFUTED: the causal contribution was hypothesized to be a NEW startup call into a
   pre-existing owner. It is not new. prompt_buffer_ensure is already called at round-1 parent
   6ca510b9f2:src/prefill/prefill.cpp:2804, and arm_prompt_helpers exists there at generate.cpp:12889,
   :12928 and :19778. My delta only turned its soft decline into a fatal branch (void -> bool), so the
   arm and the pinned-buffer ensure already ran at startup in the LAST-GOOD build.
11 prompt buffer cannot be the double-freed chunk: prompt_buffer_ensure is mmap(MAP_LOCKED) with an
   mmap+mlock fallback (expert_helper_socket.cpp:704-717) and release_prompt_buffer is munmap plus
   null-out (:721-728). glibc never owns that mapping, so freeing it twice cannot raise a tcache abort.
   The destructor path is idempotent: ~ExpertHelperClient = close() + release_prompt_buffer() (:295),
   both null out.

STATE: eleven eliminations, no candidate site left in the delta. A fix would be a guess and is not written.
The two chunks need one instrumented boot (MODE=valgrind tools/trace_double_free.sh). See NEXT STEP above.

ADDED 2026-12-06 (third round): the window is now read line by line; four more eliminations
Log facts from bench/ab-v0210/rpcprof/out/s1s3-ab-20261205/logs/pp8k-A-engine.log, identical in 13/13:
  line 60 'session is up', line 66 and 68 'strata prefill fp16 down config' (twice: CUDA0 and the CUDA1 stage),
  line 69 the abort. request markers 0, claim-trace lines 0. So the crash is after BOTH stages' carve() and
  before the next print the champion reaches (generate.cpp:12981); no request was ever served.
12 set_stage_helper (prefill.cpp:2678) is dead in this arm: it returns true at :2683 on !mmq_plan().any
   (STRATA_PREFILL_MMQ=0). It is safe by construction anyway: m.help_pp.reset() first, m.help_pp is a
   unique_ptr, helper_ is a raw back-pointer owning nothing, and my delta does not touch the wiring at
   generate.cpp:12940-12950 (diff empty). The cyclic paths[i] -> paths[i+1] wiring predates the fault.
13 Prefill::set_helper_ram_relief (prefill.cpp:2799) is one assignment: impl_->hp_ram_relief = on.
14 mem_mark (generate.cpp:2254) returns at once: STRATA_TRACE is not set in this arm.
15 warm_gemm_libraries (prefill.cpp:1932) is guarded by a mutex plus a per-device done_mask (:1954-1959) so
   it cannot run twice for one card; its only frees are cudaFree and cudaStreamDestroy, its heap members are
   RAII (Gemm gm, std::string err), and the delta never touched it or g_warm_thr.
16 STRATA_FS_HELPER_SHADOW cannot start a thread here: the flag appears ZERO times in this source tree.
   The foresight shadow stack lives in the champion line, not in helper-ipc-diet: the env line of the boot
   config is inert for this binary.

STATE after reading every line that executes between the last print and the abort: no double-free candidate
exists in that window. The binary at HEAD is still the pin e4c71500, no fix written.
Needed to close this: ONE instrumented boot naming both chunks -
  MODE=valgrind tools/trace_double_free.sh --token --token -- <launcher command>   (WAIT_SECONDS=180)


RESOLVED the same day. ROOT CAUSE, compiler-proven, not inferred:
arm_prompt_helpers (src/program/generate.cpp:12915) became [&]() -> bool in round 2/3 so an
un-armable prompt helper could be fatal (the no-fallback law), but only the FALSE path ever got a
return (:12936). Every arming-success path fell off the end of a value-returning lambda.
gcc says it outright at the closing brace:
  generate.cpp:12951:9: warning: control reaches end of non-void function [-Wreturn-type]
That UB let gcc rebuild the epilogue so the paths vector buffer (declared :12941,
std::vector<std::pair<Prefill*,int>>) is operator delete[]'d twice inside one function:
  0x247adad  FREE 1, unguarded, sized delete[](begin=0x8(%rsp), end=0x10(%rsp))
  (hipSetDevice restore of the OnDevice guard at :12944)
  0x247add4  FREE 2, same begin/end pair, guarded only by cmpq $0x0,0x8(%rsp) - a slot FREE 1
             freed and never nulled, so the guard always passes
gdb frame #9 return address 0x247add9 is the return from FREE 2. _Unwind_Resume (0x247adec) is
reachable only from landing pad 0x247ae17, so the double free is on the NORMAL return path, not
an exception path. Ownership: paths is the sole owner of that buffer; nothing else frees it.

WHY ONLY ROUND 3 CRASHED: the last-good 0b0d0cc0 built this same lambda (symbol #47) returning
void - one epilogue delete, no .isra.0 clone, no __throw_length_error. My delta's only body change
here was the return type plus the "if (!arm_prompt_helpers())" fatal branches, exactly what pushed
codegen into the duplicated teardown. Every other candidate the 16 eliminations ruled out stayed
ruled out; the defect was never in prefill.cpp.

FIX (src/program/generate.cpp, +9 lines, one line of code): "return true;" at the end of
arm_prompt_helpers, with a comment naming the trap. Untouched: no-fallback law, frozen claim
snapshot, both fatal branches, the paths wiring. The helper-off wording of this paragraph was
wrong when written, corrected after the oracle review of 2026-12-06. The lambda body IS entered
on helper-off runs: the call "if (!arm_prompt_helpers())" at generate.cpp:12961 is unconditional
in serve mode (inside "if (o.serve)" at :12062). Only the helper block INSIDE the lambda is
gated on STRATA_PREFILL_HELPER (:12930, its false return at :12936); the peer block and the
stage block depend on the run's own config, not on that env. A helper-off boot therefore runs
the peer wiring, the stage wiring and the paths teardown anyway, and did so before the fix. So
the pre-fix fall-off-the-end read a garbage return on the default helper-off path as well: the
fix changes that path from garbage to true - strictly an improvement, not byte-identity. Static
reading of the source; no helper-off boot was measured.

VALIDATION (CPU only; no boot, no GPU, nothing near :8009 - the parent owns that window)
- pre-fix FAILS / post-fix PASSES gate: tools/check_double_free_codegen.py
    archived pin e4c71500 (run/round3-pin-20261205/rpcw-hip/strata) -> exit 1, DOUBLED DELETE
    last-good 0b0d0cc0 (same config booted, ABORT=0)                 -> exit 0 clean
    fixed build                                                      -> exit 0 clean
- rebuild: ninja strata in build-906 with PATH=/opt/rocm-6.1.0/bin (no configure, no new dir)
  NEW sha 0bdfbdf1bfdf832e740fff87cadd47bb3e3d2c9747048052f504c857e81abc9c (was e4c71500e1a1...)
- the -Wreturn-type warning count went 1 -> 0
- ctest -R expert_helper: 6/6 passed (#51 socket, #52 fallback, #54 candidates, #58 arena_cap,
  #62 reserve, #63 ownership), 25.55 s
- NOT RUN: any engine boot. Startup confirmation still belongs to the parent.

GATE CORRECTION worth keeping: my predicted discriminator (delete count 3 -> 2, .cold gone) was
wrong. Measured: the count stays 3 legitimately (buffer dies at vector reallocation, at the
epilogue, and on the .cold path) and .cold exists in the good build too. The real signature is the
operand pair plus the guard - the pin frees the SAME stack slot (0x8/0x10(%rsp)) three times with
the last one guarded; good and fixed use %r12 and guard none.
