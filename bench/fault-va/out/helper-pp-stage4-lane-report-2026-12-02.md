# STAGE 4 lane report - the expert-helper x pipeline-windows coexistence (2026-12-02)

Branch helper-ipc-diet, worktree /mnt/srcds/Strata-wt-helper-ipc, lane start HEAD 821bc45245.
Nothing pushed. No boots, no GPU work, nothing touched :8009 or its processes.

## Commits (6, pathspec-limited, unpushed)

| sha | what |
|---|---|
| 28c98741f1 | (1/3) the refusal lift behind STRATA_HELPER_PIPELINE_WINDOWS=1; --batch stays excluded |
| d5e993f2c0 | (2/3) the window channel carries two kBegin/kRows pairs: slots keyed by (req_id, seq), parked replies, begin token, kErrBusy at the cap |
| b4602a0674 | (3/3) the proxy tier's claims + begin token PER THREAD; kErrBusy = CPU-served, tier stays healthy; repairs two header slips (2/3) carried |
| e4dc29d701 | (4/4) the armed-path advisory (one-channel warning), the cap read per client, host guard section (1b) |
| 58433c8c55 | comment accuracy: kMaxWindowSlots, no code change |
| 1ef4da78c8 | (oracle round 5) the env-unset refusal back to the last release's exact words |

Diff since lane start: 5 files, +312/-62 (expert_helper_socket.hpp/.cpp, remote_experts.hpp/.cpp,
generate.cpp) plus the new test section in tests/core/expert_helper_socket_test.cpp
(tests/core/expert_helper_socket_test.cpp is +106 on its own).

## Design as landed vs the four plan points

(i) DOUBLE-BUFFER THE TIER'S PINNED q8 STAGING + ROWS BUFFERS - **the plan's premise did not hold;
landed as per-thread client state instead.** The pinned buffers named in the plan
(h_x_/h_out_/d_q8_/d_scales_) belong to the IN-PROCESS CUDA tier (src/core/remote_experts.cpp:302-303),
not to the socket proxy: proxy_begin quantizes into a thread_local vector (remote_experts.cpp:600), so
the two stage threads never share a staging buffer on the helper path. What WAS shared - and was a
wrong-answer bug, not a race report - is RemoteExperts::proxy_claims_: one proxy instance exists
(open_socket is called at exactly one site, generate.cpp:10144), so with two overlapped windows thread
B's begin overwrote the claims thread A had just sent, and A's finish scattered the helper's dense rows
at B's indices. Moved to a thread-local list (tls_proxy_claims) + a thread-local begin token. No device
buffer was added or duplicated.

(ii) BEGIN FOR WINDOW K+1 WHILE STAGE 1 COMPUTES WINDOW K - **landed client-side.** The client tracks
up to kMaxWindowSlots=2 outstanding requests, each keyed by its own (req_id, seq); a reply that belongs
to the other window is PARKED and read exactly once, so the helper's ~44 ms GEMM class is no longer
serialised against the host's next dispatch. No protocol change: the frame pair is still kBegin/kRows,
replies still echo the request's seq (write_reply, H13). A cap hit answers kErrBusy BEFORE any byte is
written and the tier stays healthy - only that window is CPU-served.

(iii) DRAFT LANE'S B-CHANNEL INDEPENDENCE - **preserved.** begin_outstanding_ stays true until EVERY
window slot drains, so gate_draft_frame still refuses to write behind an in-flight reply. Added an
advisory (stderr, armed path only): with --expert-helper-socket2 unset the prompt tier and the draft
lane share channel A and queue behind two windows. **Judgment call: warned, not refused** - refusing
would block a single-socket arm the operator may want to measure; the helper2_/prompt_chan second
channel (remote_experts.cpp:471) is the fix the warning points at. Say the word and it becomes a
one-line refusal.

(iv) --batch STAYS EXCLUDED - **kept verbatim** in the exclusion chain (generate.cpp:5322).

## The invariant, and one deviation to name

The plan said "lift the refusal". I lifted it behind a named opt-in (STRATA_HELPER_PIPELINE_WINDOWS=1):
unset, generate.cpp's scope check prints the refusal in the same words and the client keeps a cap of 1,
so the default path - and every tuple that does not ask - is byte-identical, every intermediate commit
is deployable, and the F3 kill switch is one unset env key. The env arms BOTH the scope check and the
client cap, read the same way, so they cannot disagree.

## Build evidence (commands + exit codes)

HIP / gfx906, machine-facts configure (cache verified: STRATA_HIP_GFX906=ON,
CMAKE_HIP_ARCHITECTURES=gfx906, CMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++,
CMAKE_PREFIX_PATH=/opt/rocm-6.1.0, STRATA_ENABLE_DFLASH2=ON, STRATA_HAVE_DFLASH2=OFF, 0 rocm-6.4.4
references in CMakeCache.txt):

    ninja -C build-906 strata                                       -> exit 0
    ninja -C build-906 expert_helper_socket_test expert_helper_ownership_test
                                                                    -> exit 0
    ninja -C build-906 <the six helper suites>                      -> exit 0
    ninja -C build-906                       (ALL targets)          -> exit 1  (see below)

Runtime-env ldd of the built engine (the arbiter on this box; bare ldd is the known false alarm):

    libhipblas.so.2  => /opt/rocm-6.1.0/lib
    libamdhip64.so.6 => /opt/rocm-6.1.0/lib
    librocblas.so.4  => /home/srcds/rocm-gfx906-xnack/lib
    not-found: 0    rocm-6.4.4 references: 0
    sha256 b807edb04e03ed70419b43a588761e84cf19dd17bea50cdc0e6ce26dd87891af

CUDA (sm_86, /usr/local/cuda/bin/nvcc):

    ninja -C build-cuda-check strata                                -> exit 0
    sha256 0efddf66973585dcc85aac701e6c651cde57bf98020a6f124412f2a276feb387

The ALL-targets exit 1 is two PRE-EXISTING failures on this box, not mine:
dflash_tap_collect_test and dflash_head_bf16_test fail on cudaStream_t / cudaGetDevice in a HIP build.
Both include zero expert-helper or remote-experts headers, and neither has an object file in build-906
OR in build-906-stage3 - they have never compiled here.

NOT RUN - SYCL: sycl/CMakeLists.txt DOES compile two of the touched TUs (remote_experts.cpp, and
generate.cpp via strata_resolve(_main)), so the backend is in scope, but this box has no SYCL
toolchain: icpx, icx and dpc++ are absent and /opt/intel does not exist. **The SYCL build of these two
TUs is unverified** and needs a box with one before review, per CONTRIBUTING ("build every backend a
file touches").

NOT RUN - CPU: build-cpu-tests contains zero build statements for the three touched TUs, so the CPU
configuration does not compile them.

## Offline guards run (all CPU-only, no GPU, no boot)

    expert_helper_socket_test        exit 0   PASS (includes the new section (1b))
    expert_helper_ownership_test     exit 0   PASS: 0 failure(s)
    expert_helper_fallback_test      exit 0   PASS
    expert_helper_candidates_test    exit 0   PASS: 0 failure(s)
    expert_helper_arena_cap_test     exit 0   all checks passed
    expert_helper_reserve_test       exit 0   all checks passed

New section (1b) proves, with a socketpair and no helper process: both windows outstanding at once; a
third window refused kErrBusy with nothing on the wire and no token handed out; the YOUNGER window
finishing first, parking the older reply on the way; each window scattering only its own rows at their
original indices; the parked frame read exactly once; an unclaimed row untouched in both buffers; and
finishing an already-answered window refused (kErrSeq) rather than re-read.

Two harness facts the guard had to respect (and the suite now documents): the suite's write_rows
hands g_server_fd back CLOSED - fine for one reply, fatal for two - and a kRows must echo its request's
seq via write_reply, which is what the real helper does.

NOT RUN: the Terminal python suite (tests/terminal) - no CLI/Control file changed; the app's npm tests -
no apps/ file changed.

## What the parent's measurement windows must cover (F3 gate)

1. **The tuple itself.** pipeline-windows needs --serve + a multi-GPU layer split + MTP (--mtp,
   --spec>=2) and is refused with "not with --dflash on a layer split" (generate.cpp:6536). So the
   promoted PIPE-champion tuple (dflash + --layer-split 30) CANNOT carry stage 4: the arm needs an
   MTP-draft tuple. This is the first thing to settle before any leg.
2. **Offline parity leg**: same tuple, STRATA_HELPER_PIPELINE_WINDOWS unset, to show the armed refusal
   text and a cap of 1 - the byte-identical claim measured rather than asserted.
3. **Fault legs**: the cap path under load (kErrBusy should show up as CPU-served windows, never as a
   closed channel or a pairing fault); a mid-flight helper kill between the two windows' begin and
   finish; a timeout on the parked window. Zero XDMA / zero pairing-fault classes is the pass line.
4. **Decode soaks**: the F3 number, >= +10% tps vs the PIPE champion, with per-leg max_rss_mib,
   min_avail_mib, max_swap_used_mib and per-card max_vram_mib (memory cost never reported apart from
   speed), the 160 MiB expert-cache cost per card named, boot-state confounds named, and the
   game-coexistence profile as the venue.
5. **A two-socket arm and a one-socket arm**, since the B-channel advisory is a warning: if the
   single-socket tuple's prompt tier turns out to eat the gain, socket2 stops being optional.
6. Kill switch: unset STRATA_HELPER_PIPELINE_WINDOWS - the tuple reverts to the last release's refusal.

## Not done / out of scope

Stage 5 (window > 8) untouched; kMaxWindowSlots is 2 by name and the plan's stage 5 is called out in
the header comment. No helper-side change: it serves one frame at a time per channel under hp.gpu_mtx
(helper_main.cpp:1511-1527), so no double-buffering is needed there and none was made.

## Oracle round 5 fix (2026-12-02)

**The MAJOR - the default-path refusal is byte-identical again.** The env-unset refusal carried a
second clause naming the opt-in ("; STRATA_HELPER_PIPELINE_WINDOWS=1 asks for the coexistence"), so the
claim that it "stands exactly as the last release wrote it" was false: a caller that never arms the
coexistence still read a different stderr string than the last release printed. Reverted to the
release's exact words, commit **1ef4da78c8** on helper-ipc-diet (on top of 58433c8c55, pathspec-limited
to src/program/generate.cpp). The opt-in stays named where it belongs - the ARMED notice and the header
comment at the scope check; the condition is still `helper_pw_coexist`, so unset it refuses exactly
where the release refused.

    last release (821bc45245): "--pipeline-windows>=2 is excluded (two decode stages, one channel)"
    now         (1ef4da78c8): "--pipeline-windows>=2 is excluded (two decode stages, one channel)"

Checked by string comparison against `git show 821bc45245:src/program/generate.cpp`: identical, and the
only remaining occurrence of the phrase in the tree is that one line.

**Diff summary, recomputed at 1ef4da78c8** (the revert removes the one added line, so the earlier +313
no longer held): `git diff 821bc45245..HEAD --stat` excluding tests = **5 files, +312/-62**
(expert_helper_socket.hpp 62, remote_experts.hpp 16, expert_helper_socket.cpp 189, remote_experts.cpp 65,
generate.cpp 42); with the test file, 6 files +418/-62 (the new test section is +106).

**Relink (CPU-only, machine-facts configure already cached):**

    ninja -C build-906 strata                                       -> exit 0
    sha256 build-906/strata  3a29ea6eb0f8f00fde5444b7bb0a79055c7848406e96cc4b6709d219610f9529

The engine sha changed from b807edb04e03... (the parent re-pins). Runtime-env ldd is still the arbiter
and still clean: libhipblas.so.2 + libamdhip64.so.6 -> /opt/rocm-6.1.0/lib, librocblas.so.4 ->
/home/srcds/rocm-gfx906-xnack/lib, 0 not-found, 0 rocm-6.4.4 references.

**The six host suites re-run at 1ef4da78c8 (CPU-only, sequential):**

    expert_helper_socket_test        exit 0   PASS (section (1b) included: kErrBusy at the cap, B
                                              scatters B rows only, the older window's reply parked)
    expert_helper_ownership_test     exit 0   PASS: 0 failure(s)
    expert_helper_fallback_test      exit 0   PASS
    expert_helper_candidates_test    exit 0   PASS: 0 failure(s)
    expert_helper_arena_cap_test     exit 0   all checks passed
    expert_helper_reserve_test       exit 0   all checks passed

**One flake to name, not caused by this fix.** expert_helper_ownership_test is INTERMITTENT on this box:
an earlier batch of 10 runs gave 7 pass / 3 fail, always in the two-channel sections (D)/(E) - the
fallback prompt rows onto the primary channel, and the window tier serving right after the prompt
channel's death. Zero timeouts are recorded in any failing run (the "timeouts 0" counters are identical
to a passing run), so it is not a deadline miss under load, though the box was at load ~39 on 16 cores
(strata-host) throughout. It cannot be this commit: the suite links strata_engine, which does not
compile src/program/generate.cpp (that TU is the `strata` executable, CMakeLists.txt:1343), and the
binary predates the change. It touches code the lane did write (the per-thread claims/begin token and
the shared-channel prompt fallback), so it is flagged for the oracle rather than fixed here - the final
sequential run above passed 6/6.

**Cites corrected** (verified by content at 58433c8c55, not by offset): open_socket site :10130 ->
:10144; the --batch exclusion line :5308 -> :5322; the dflash layer-split refusal :6494 -> :6536.

## The ownership-suite flake - resolved (round 13)

**Verdict: pre-existing class. The stage-4 lane is exonerated, and this record MAY rely on the
two-channel fallback behaviour.** Oracle round 13 closed the round-7 named risk on the evidence
below.

**The matched-conditions A/B** (commit 3d0598d508): one detached worktree, two binaries built from
it - pre-lane 821bc45245 (sha256 289f2eba...) and post-lane 1ef4da78c8 (sha256 24c67ad0...) - with
identical configure flags, the ROCm 6.1.0 userspace only, and a byte-identical suite source and
helper_frame.cpp across the two commits. Both arms fail at the same combined rate:

| binary | failing | rate |
|---|---|---|
| pre-lane 821bc45245 | 5/27 | 18.5% |
| post-lane 1ef4da78c8 | 5/27 | 18.5% |

All 54 runs recorded zero timeouts, reproducing the oracle's observation. The sequential batches
drifted in load (41->58 vs 29->51), so they are not the comparison; the interleaved pass is - 15
rounds alternating order under one held stress-ng --cpu 40 - which removes the drift confound. The
two-arm bound on a rate difference at this sample size is +/-20.7 points. Oracle round 13 verified
every artifact and reproduced the statistics.

**The mechanism is the harness, not the lane.** The fake helper polls its channel with a 300 ms
deadline (tests/core/expert_helper_ownership_test.cpp:286), and the transport's read_all
(tools/mixed_gpu/sidecar/helper_frame.cpp:320-348) accumulates a frame into a LOCAL offset and
returns kErrTimeout at line 330, discarding the bytes already consumed for that frame. A timeout
that lands mid-frame (a 40 KB kBeginP frame under a ~50 run queue on 16 cores) therefore
desynchronises the next read: payload bytes are parsed as a header, decode_header fails, the fake
helper closes the channel, the engine sees the peer vanish and latches the prompt tier. A second,
smaller counter race sits alongside it: the fake increments its counters after write_reply returns
(lines 332 and 343), so a loaded schedule can let the client's success land first and read the
counters low. The lane's expert_helper_socket.cpp / remote_experts.cpp deltas are NOT implicated. (The file:line cites in this paragraph are current-HEAD state; the investigation doc records the same sites at the A/B-commit state 1ef4da78c8 - one line earlier, :285/:331/:342 - with provenance; both frames are correct for their readers.)

**Remaining caveat, from round 13's limits.** stress-ng replicated the load, not the operator's
GPU + strata-host mix (the loadavg ranges overlap and exceed the reported 35-43 window, but the
kinds differ). The mid-frame timeout is inferred from the code path plus the identical stderr on
both binaries, not from an instrumented trace. Both races are test-harness properties; they are
candidates for a future test-infra fix lane and block nothing in this record.

The full investigation, its scripts and its raw runs:
**bench/fault-va/out/expert-helper-ownership-flake-investigation-2026-12-02.md @ 3d0598d508**.

