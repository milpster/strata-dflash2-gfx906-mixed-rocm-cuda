2026-12-05 helper-ipc-diet round 2: the prompt claim is frozen at a defined point

Status: code + build only. No boot, no GPU work, nothing touched :8009 or its processes.
Branch helper-ipc-diet, commit 1d366c023c. Binary sha256
1d7f1821e88888efe9bab8b2013c241a39c2983b85f53f5c8c5987479e1cd77a (build-906/strata).

1. Design chosen, and what was rejected

Chosen: freeze-the-snapshot. The claim path reads two live tables (host_res, and
hold/stable). Both are copied ONCE per walk at run_impl's entry, after the hello is
known and before any chunk runs. select_prompt_rows (the plan) and begin_prompt (the
helper's kBeginP primary bitmap) then read only the frozen bytes, on the walk thread
and on the PIPE worker alike. Same prompt => same plan => same bitmap => same rows.

Rejected:
  mutex/single-writer | the reads are not a data race. in_prompt_read (generate.cpp:17838)
                        quiesces the adapt thread and rewrites land BETWEEN chunks. A lock
                        would still hand back "whatever the refill decided by then".
  longer settle       | turns a 250 ms coin flip into a 2 s coin flip and adds startup
                        latency. The hello is synchronous; nothing to wait for.
  freeze host_res only| oracle's second table (hp_stable) is read by the same
                        select_prompt_rows call and gates eligibility independently.
  per-layer snapshot  | each layer would see a consistent state, but different chunks of one
                        prompt would not. The unit that must agree is the prompt.

2. Exact changes (file:line) and who reads/writes the frozen state

file | lines | what
src/prefill/prefill.cpp | 1173-1181 | Impl members hp_res_frozen, hp_res_view, hp_hold_frozen, hp_stable_frozen
src/prefill/prefill.cpp | 3633-3658 | HpClaimDrain RAII + hp_claim_outstanding (oracle guard 5)
src/prefill/prefill.cpp | 3668-3679 | the 250 ms settle deleted, replaced by the synchronous-hello note
src/prefill/prefill.cpp | 3681-3682 | claim_trace gate (STRATA_PREFILL_CLAIM_TRACE)
src/prefill/prefill.cpp | 3690-3733 | the freeze block: host_res copied whole, hold/stable sized (LE-LB) x n_expert
src/prefill/prefill.cpp | 5575-5583 | per layer: memcpy the frozen hold/stable rows (else the live build, unchanged)
src/prefill/prefill.cpp | 5622 | select_prompt_rows(m.hp_res_view, ...) - the plan
src/prefill/prefill.cpp | 5634-5658 | the per-layer cand trace
src/prefill/prefill.cpp | 5864 | begin_prompt(c.layer, c.plan, m.hp_res_view, 3000) - PIPE worker bitmap
src/prefill/prefill.cpp | 5918 | hp_claim_outstanding = true (after notify_one)
src/prefill/prefill.cpp | 5930 | begin_prompt((int32_t) l, hp_plan, m.hp_res_view, 3000) - sync arm bitmap
src/prefill/prefill.cpp | 7064 | hp_claim_outstanding = false (before the lane_fail return)

Writer of frozen state: run_impl's walk entry only (one thread, one point, before any
chunk). Readers: select_prompt_rows on the walk thread; begin_prompt on the walk thread
(sync arm) and on the PIPE worker. After the freeze the vectors are never written again
for the walk, so no reader can observe a torn or moving table.

Freeze is gated to layers that can claim - the layer block's own hp_l predicate (native
pack, no APR fold, a CPU pool). A non-claiming layer's row stays zero and is never read,
so file_read_bytes_ and mapping probes are unchanged.

3. Why the SYNC path (STRATA_PREFILL_HELPER_PIPE=0) is unchanged

Structure is untouched: blocking, in-thread, no worker, no drain. Its selection now reads
the frozen view - it must, or the stated goal (byte-identical output at PIPE 0 or 1 and
across repeats) stays impossible. With no prompt-capable helper, hp_res_view == m.host_res
and no table is copied, so a no-helper or decode-only run reads exactly what it read before.
The round-1 6/6 WS0 output baseline is NOT re-asserted here: that needs a GPU window, which
this lane does not run.

4. How a future validation run proves determinism

  - arm A: STRATA_PREFILL_HELPER_PIPE=0, arm B: =1, same sha-pinned prompt, same binary.
  - set STRATA_PREFILL_CLAIM_TRACE=1 on both. It logs before the PIPE/sync split, so both
    arms emit the same per-layer line: tok, pairs, rows, sel, and per routed expert
    e/c<cnt>/r<primary-resident>/h<held>/s<stable>/x<claimed>.
  - diff the two traces line by line: identical => the plan and the bitmap agreed on every
    layer of every chunk.
  - compare generated content bytes: identical between arms and across repeat runs of one
    arm (temp-0 sha gate). A mismatch with identical traces points away from claim selection.
  - expected pass: A trace == B trace == repeat trace, and content sha identical.

5. Build result and sha

ninja strata in build-906: exit 0. sha256 1d7f1821e88888efe9bab8b2013c241a39c2983b85f53f5c8c5987479e1cd77a.
ldd under the machine-facts env (LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib):
libhipblas.so.2 -> /opt/rocm-6.1.0/lib, libamdhip64.so.6 -> /opt/rocm-6.1.0/lib,
librocblas.so.4 -> /home/srcds/rocm-gfx906-xnack/lib. Matches the expected trio.
Round-1 guard strings: 8 of 8 still present.
Test targets built and linked, NOT executed: expert_helper_fallback_test,
expert_helper_socket_test, expert_helper_candidates_test, expert_helper_ownership_test,
expert_helper_arena_cap_test, expert_helper_reserve_test.

6. Commits

1d366c023c | round 2: freeze the claim snapshot, drop the settle, add the trace and guard 5
f124fc78b1 | C1 set_prompt_helper fatal on prompt_buffer_ensure failure
f4741fed36 | C2 proxy begin with no claim list refuses by name
0cf879881d | C3 stale-doc sweep
416f9a6a78 | C4 note_failure() documented (one test caller)
950c062f57 | C5 dflash_head_bf16_test failure is pre-existing (note)
53dbd9977a | round 1 no-fallback law (pushed by parent)
2ad49623b1 | round 1
bc76fd3a86 | round 1

Round-1 corrections, exact sites

C1 (f124fc78b1): include/strata/prefill/prefill.hpp:229 signature keeps err;
src/prefill/prefill.cpp:2814-2823 turns a prompt_buffer_ensure failure into err + return false;
callers src/program/generate.cpp:12936 (return false) and :24690 (print + return 1).
C2 (f4741fed36): src/core/remote_experts.cpp:780-788 - proxy 7-arg begin sets
err = "expert-helper: the no-claim-list begin has no meaning for a proxy tier"; return false.
C3 (0cf879881d): doc-only; remote_experts.hpp, remote_experts.cpp, expert_helper_socket.cpp
now say the helper loss FAILS the walk instead of recomputing locally.
C4 (416f9a6a78): include/strata/core/remote_experts.hpp:90-94 - note_failure() documented;
its only caller is tests/core/expert_helper_ownership_test.cpp:146.
C5 (950c062f57): docs/work/helper-ipc-diet-correction5-dflash-head-test.md - reproduced on
clean 6ca510b9f2 (11 identical errors); cause is tests/core/cuda_runtime.h shadowing the
hip_compat header via -I tests/core; pre-existing, not a round-1 regression.

Open item for the operator: prod config sets --expert-helper-ram-relief, so a held pair is
stable by the hold-set. A pair the helper does not hold still probes blob_stable at entry
once per walk; total probes equal the old per-layer build. This is reasoned from the source,
not measured this round.
