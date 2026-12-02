# expert_helper_ownership_test flake investigation - 2026-12-02

Verdict: (a) PRE-EXISTING CLASS. Both the pre-lane and the post-lane suite binaries fail at the
same rate under the same load, on the same two-channel prompt sections. The stage-4 lane is
exonerated as the cause. Nothing was fixed; the fix lane is the parent's call.

## The question

tests/core/expert_helper_ownership_test failed intermittently under load (fixer batch 7/10 pass,
oracle 3/7 FAIL at load ~35-43), always on the two-channel prompt sections:

- the window tier serves the request the prompt tier died in
- the fallback prompt rows are served on the primary channel
- the prompt tier is STILL usable after the window channel closed

Failing runs recorded ZERO timeouts, and no pre-lane flake records existed. The cause was
undetermined between a pre-existing load-induced host-harness race and one the stage-4 lane
introduced. The round-5 fix commit 1ef4da78c8 touches generate.cpp (strata executable only), but
the suite links strata_engine, which does carry the lane's expert_helper_socket.cpp and
remote_experts.cpp changes (+189/-44).

## The design

Matched-conditions A/B. Two suite binaries, identical configure flags, built in two separate
build directories from one detached worktree at /mnt/srcds/Strata-flake-ab (no existing build dir,
no run/stage4-pin, no build-906, no build-906-stage3 was touched):

| item | value |
|---|---|
| pre-lane commit | 821bc45245 (ancestor of 1ef4da78c8) |
| post-lane commit | 1ef4da78c8 |
| pre-lane build dir | build-flake-pre-lane-821bc45245 |
| post-lane build dir | build-flake-post-lane-1ef4da78c8 |
| configure | -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DSTRATA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release, ROCm 6.1.0 userspace only |
| HIP/host headers | -DCMAKE_CXX_FLAGS='-isystem /opt/rocm-6.1.0/include' -DCMAKE_HIP_FLAGS='--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include' (the recipe the existing working host-test build Strata-wt-0218/build-906 uses; without it the HIP headers resolve to /usr/include/hip 7.1 and the build fails) |
| pre binary sha256 | 289f2eba65933446032a198fb2a515d1e3324cd47cb88c46ba6fc2002093b557 |
| post binary sha256 | 24c67ad0d227d7e8592f0ea398b18ea7c9331d8f2ac43b1a80a051ac9d814bf4 |

The suite source is byte-identical between the two commits (git diff 821bc45245 1ef4da78c8 --
tests/core/expert_helper_ownership_test.cpp is empty), so the A/B isolates library code only. The
transport (tools/mixed_gpu/sidecar/helper_frame.cpp) is also byte-identical between the two commits
and is compiled into strata_engine, which the suite links.

Load: stress-ng --cpu 40 --cpu-method matrixprod, held for a whole batch. Ambient load
(strata-host, the operator's GPU work) was not removed, it was recorded; it is part of the
condition the flake was observed in. Per-run loadavg was sampled once a second.

## The matrix

Scripts (both committed with this record):
- bench/fault-va/expert_helper_ownership_flake_matrix.sh - one binary, one batch
- bench/fault-va/expert_helper_ownership_flake_ab_interleaved.sh - A/B alternating under one held load

Output: bench/fault-va/out/expert-helper-ownership-flake-20261202/

Three passes, 54 runs total.

Unloaded sanity, both binaries, artifacts retained: unloaded-pre/ and unloaded-post/ in the same
outdir, one run each with no load generator, ambient loadavg 2.0-2.6 on 16 cores (the pre run drifted
2.61 -> 2.34, mean 2.44; the post run 2.34 -> 1.98, mean 2.09). Both exit 0 with
"PASS: 0 failure(s)"; walls 10.89 s (pre) and 10.86 s (post). (smoke-pre/ in the outdir is an
earlier 2-run plumbing check at generator load ~24, kept only as harness evidence.)

Batch pass (12 runs per binary, sequential - confounded by ambient drift, superseded by the
interleaved pass):

| binary | failing | load window seen |
|---|---|---|
| pre-lane 821bc45245 | 3/12 | 41.6 -> 58.6, all failures at >= 58.3 (max) / >= 57.9 (mean) |
| post-lane 1ef4da78c8 | 1/12 | 29.6 -> 50.9, failure at 47.9 (mean) / 48.1 (max) |

Load columns in that table are load_avg_mean unless a figure is marked (max); summary.tsv carries
both, and the two columns differ by under one point at these run queues. For the pre batch the
failing runs read mean 58.35 / 57.86 / 58.34 against max 58.64 / 58.30 / 58.52, so the 58.3
threshold holds for the max column and the mean column's low end is 57.9.

The batches climbed differently (41->58 vs 29->51), so a sequential comparison would have been
attributable to when a batch ran rather than which binary it ran. That is why the interleaved pass
exists.

Interleaved pass (15 rounds, order alternating each round, one load generator held throughout):

| round | slot | exit | load mean | failing check |
|---|---|---|---|---|
| 001 | a (pre) | 1 | 21.69 | prompt tier keeps serving / STILL usable |
| 004 | b (post) | 1 | 46.04 | the two tiers' frames travelled on DIFFERENT sockets |
| 006 | b (post) | 1 | 53.03 | prompt tier keeps serving / STILL usable |
| 007 | b (post) | 1 | 58.34 | prompt tier keeps serving / STILL usable |
| 011 | a (pre) | 1 | 55.34 | prompt tier keeps serving / STILL usable |
| 015 | b (post) | 1 | 52.35 | prompt tier keeps serving / STILL usable |

Combined over all three passes:

| binary | failing | rate |
|---|---|---|
| pre-lane 821bc45245 | 5/27 | 18.5% |
| post-lane 1ef4da78c8 | 5/27 | 18.5% |

Identical counts. With 5/27 in each arm the difference is zero; any difference in these rates is
inside the noise of 27 samples (a 95% interval on 5/27 spans roughly 7% to 38%).

All 54 runs recorded zero timeouts (grep of every .err: timeouts 0 in all 54), which reproduces
the oracle's observation exactly.

## Failing output

Both binaries produce the same stderr line at the failure:

    expert-helper: reading the prompt row reply failed: helper channel closed; closing the channel
    strata generate: expert-helper: the prompt tier's channel (...d2-<pid>.sock) closed after 1 prompt requests / 4 prompt rows

The section (E) failures are identical in pre-lane run-010 and post-lane run-008:

    (E) two channels: the WINDOW channel dies, the prompt tier keeps serving
      the prompt tier keeps serving on its own channel, request after request    FAIL
      the prompt tier is STILL usable after the window channel closed            FAIL

## The mechanism

A load-induced race in the TEST HARNESS, not in the lane and not in the transport's contract.

Cite provenance: every file:line cite in this record is the 1ef4da78c8 state, which is the
correct state for this investigation - it is the post-lane binary's own source, and both cited
files are byte-identical between 821bc45245 and 1ef4da78c8, so the same numbers hold for the
pre-lane arm. They do not match the current main tree, which moved after this investigation: later
lane commits added about 49 lines above read_all in helper_frame.cpp (it now sits at :368 rather
than :319), and expert_helper_ownership_test.cpp gained a line before the fake helper's poll
(deadline_after(300) now reads :286, ++windows/++prompts :332/:343, the socket-split check :443).
Read the cites here against 1ef4da78c8, not against HEAD.

The fake helper polls its channel with a short deadline so the test can kill a channel promptly
(tests/core/expert_helper_ownership_test.cpp:285):

    const int rrc = conn.read_frame(head, rx, body, deadline_after(300));

The transport's read path (tools/mixed_gpu/sidecar/helper_frame.cpp:320-348, read_all) accumulates
a frame into a LOCAL offset and returns kErrTimeout when the poll deadline expires:

    int Socket::read_all(uint8_t* data, size_t n, int64_t deadline_ms) const {
        size_t off = 0;
        while (off < n) {
            const int pr = poll_once(fd_, POLLIN, deadline_ms);
            if (pr == 0) return kErrTimeout;        // line 330
            ...
        }

A timeout therefore DISCARDS the bytes already consumed for that frame: the offset is local and
the partial frame is not carried across calls. On the next read_frame the stream is desynchronised
- the receiver starts reading payload bytes as a header, decode_header fails, and the call returns
non-ok.

The fake helper's caller then breaks out of its loop (the kErrTimeout branch continues only when
stop is unset; any other non-ok breaks), closes the channel, and drops its up flag. The engine
side sees the peer vanish, reports the helper channel closed line above, latches the prompt tier,
and the section's later checks fail.

Why it needs load: the kBeginP frame carries 4 rows x kH(2560) x 4 bytes = 40960 bytes. Under a
~50 run queue on 16 cores a poll-to-recv scheduling gap can exceed 300 ms between two reads of the
same frame, so the timeout lands MID-frame instead of on an idle boundary. When it lands on the
idle boundary (the common case) the loop just continues and nothing is lost - which is why the
same binary passes most of the time at the same load.

Two failure modes come out of this, both observed:

| mode | check | runs |
|---|---|---|
| mid-frame timeout desync -> channel closed | prompt tier keeps serving / STILL usable | 5 pre, 4 post |
| counter race at teardown | the two tiers' frames travelled on DIFFERENT sockets | 1 post (round 004) |

The second is a separate, smaller harness race: the fake helper increments its counters AFTER
write_reply returns (lines 331 and 342 at 1ef4da78c8, ++windows; / ++prompts; immediately before
if (stop) break;),
while the engine-side client returns as soon as its own reply is read. A loaded schedule can
deliver the client's success before the fake's counter increment lands, so wA/pB read low at the
check (line 442 at 1ef4da78c8). That check does not require a channel death, which is why round 004's stderr
shows a clean run to that point.

## What this means for the RECORD

The two-channel fallback behaviour the RECORD relies on is not implicated. The lane's
expert_helper_socket.cpp / remote_experts.cpp changes do not change the flake rate: the pre-lane
binary fails on exactly the sections the oracle reported, at exactly the same rate. The failure is
a property of the harness's 300 ms poll plus a mid-frame timeout that discards partial state, and
it is present before the lane and after it.

## Limits

- Load was replicated with a stress-ng generator, not the operator's actual mix (GPU work plus
  strata-host). The loadavg ranges reached overlap the reported 35-43 window and exceed it
  (21.7 to 60.0), so the condition is covered, but the two loads are not identical in kind.
- 27 runs per arm bounds a rate difference to roughly +/-20 points at 95%; a lane effect smaller
  than that would not be separable at this sample size. The mechanism found is in test-harness
  code that is byte-identical across the A/B, which is stronger evidence than the rate alone.
- The mid-frame timeout was not proven with an instrumented trace (no gdb/patch run): it is
  inferred from the code path plus the identical stderr signature on both binaries. The
  counter-race reading of round 004 is likewise static analysis of the harness, marked unconfirmed
  beyond the observed failing check and its clean stderr.
- CPU-only. No GPU, no boot, nothing touching :8009.

## Provenance

Oracle round 13: SOUND / APPROVED - the named risk closes as pre-existing (verdict (a), the stage-4
lane exonerated). Three non-blocking NICEs folded by the commit that adds this section: the
unloaded post-lane sanity artifacts are now retained (unloaded-pre/, unloaded-post/), the file:line
cites carry their 1ef4da78c8-state provenance and the current-main-tree drift, and the batch table's
load column basis is stated.
