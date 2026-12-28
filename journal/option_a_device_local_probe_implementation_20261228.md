option A device-local seq/probs probe plan: implementation record, 2026-12-28
source design: journal/option_a_device_local_probe_design_20261228.md (APPROVED, Oracle round 3)
repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD ef5d2de63d at start. Nothing staged or committed
by this lane. brainfile.txt was already modified by the recorder and is untouched here.

WHAT LANDED (design section 8 touch list, all of it)
1 nc_dflash2_buffers.hpp        Dflash2BufferPlanOptions::seq_probs_device_local (default false). seq and probs take
                                state_own/state_align from it; ids and emb_rows_host stay mapped.
2 nc_dflash2_selector_launch.hpp ExpectedEntry::device_local_ok (true only for seq/probs), relaxed ownership test,
                                and the pair-consistency rule R0 right after the expected-entry loop.
3 nc_dflash2_draft_probe_wiring.hpp four defaulted lookup fields (seq/probs_plan_ownership,
                                seq/probs_host_is_probe_staging) + both_state_entries_device_local(), and gate stage 1
                                (R4/R7/R8 + TargetTapRing) ahead of every existing check. The alias refusal and all
                                existing text/order are unchanged.
4 nc_engine.cu                  Dflash2DraftStepCtx staging vectors (paren-sized: 16 u32 / 15 f32), plan-derived
                                ownership from dflash2_selector_detail::find_entry(session.plan, ...), host view
                                from staging when both entries are DraftDevice and from the owner slot otherwise,
                                load-side parity refusal beside the existing probe argument gate, and
                                session_facts.device_local_state.
5 nc_dflash2_buffer_owner.hpp   Dflash2OwnerFacts::device_local_state (default false).
6 nc_dflash2_session.hpp        plan_opts.seq_probs_device_local = facts_in.device_local_state.
7 nc_engine.hpp / nc_main.cpp   NcEngineOpts::dflash2_probe_device_state, --dflash2-draft-probe-device-state arm
                                (no value, inserted after the probe arm and before --pp), two CLI refusals
                                (without a probe, with --bench, both exit 2), usage text.
8 comment corrections where the design asked: wiring header :31, selector_launch mapped-visibility paragraph,
                                draft_step :175, nc_engine.hpp :431, nc_engine.cu selector comment.

FLAG NAME: --dflash2-draft-probe-device-state is final as written in the design (section 7, Q3 answered "explicit
flag"). It takes no value, needs --dflash2-draft-probe N, refuses --bench, and is documented in --help immediately
after --dflash2-draft-probe.

DEFAULT PATH: plan fully unchanged (same entries, bytes, alignments, buckets 181732608 / 98492), mapped gate answer
unchanged, "host_mapped_alias" refusal text verbatim, CLI exit codes unchanged. Opt-in only: 64 + 60 bytes move to
device, buckets become 181732732 / 98368.

HOST TESTS ADDED
test_dflash2_buffers.cpp        new case: default-option plan untouched, option-on equals it entry for entry
                                       except seq/probs, 64/60 bytes, min align 4, alloc align 256, buckets, 38 entries
test_dflash2_selector_launch.cpp       the stale :332-339 case flipped: "seq device/probs mapped" now refused by the
                                       pair message; added the mirrored direction and a positive case proving both
                                       DraftDevice is accepted through all three dispatches; both mapped still accepted
test_dflash2_draft_probe_wiring.cpp    new test_plan_staging_agreement(): device-local + staging accepted, no staging
                                       named per half, mapped + staging named per half, half-staging refused, tap ring
                                       refused, staging extents still exact, staging-on-device-address still the alias
                                       refusal, mixed identity
test_dflash2_alloc_adapter.cpp         new case: device seq/probs allocate through alloc_device with no mapped call,
                                       ids and emb_rows_host still mapped, one mapped alloc per mapped entry,
                                       release frees through free_device/free_host and leaves nothing held
test_dflash2_draft_step.cpp            new case: a plan with seq_probs_device_local still runs the copy-back path and
                                       reports device_local_copy_back (the step never reads plan ownership)
test_dflash2_session.cpp        new case: the device_local_state fact reaches the session plan and its alloc
                                       and free counts
tests/terminal/test_nemochonk_tensorfold_flag.py
                                       five new pin tests: the arm parses with no value, the two exit-2 refusals sit
                                       before --info/tokenizer/device work, the fact reaches the plan through the
                                       session (never the flag), the load-side parity refusal sits before device
                                       setup, --help documents it and the default stays unchanged, and the three
                                       headers now say what the option changes
Also: PASS counters updated (selector 7 stages, buffers 5, draft step 29) so no test prints a stale total.

CHECKS RUN (all by this lane, same day, no GPU, no engine boot)
host build   cmake -S engine -B out/option_a_device_state_host_20261228 -G Ninja -DSTRATA_BUILD_TESTS=ON
             -DSTRATA_BUILD_NEMOCHONK_PACK=ON -DCMAKE_BUILD_TYPE=Release -> exit 0
ctest        out/option_a_device_state_host_20261228: ctest -R 'dflash2|nemochonk|ncpack|verify' -j 4
             -> 32/32 registered pass, 1 skipped (act_avx512_verify, no AVX-512 on this box), 0 failed, 10.4 s
             final rebuild after the usage-text change: same 32/32, 1 skipped, 0 failed
each binary  run directly, all exit 0, so no PASS line hides a failed CHECK:
             test_dflash2_buffers [PASS 5/5], test_dflash2_session [PASS 14/14],
             test_dflash2_selector_launch [PASS 7/7], test_dflash2_draft_step [PASS 29/29],
             test_dflash2_alloc_adapter PASS, test_dflash2_draft_probe_wiring PASS
pytest       tests/terminal/test_nemochonk_tensorfold_flag.py with STRATA_NEMOCHONK_BIN set to the built
             standalone binary -> 35 passed, 0 skipped (the real-CLI test runs instead of skipping; without the
             variable it is 34 passed, 1 skipped)
standalone   cmake -S engine/src/nemochonk -B out/option_a_device_state_gfx906_20261228 with the runbook's ROCm
             6.1.0 gfx906 settings -> cfg exit 0, build target strata-nemochonk exit 0, no error lines, binary
             4.5M sha256 37f745ae9be284b8a43f38fca83abdde3b7a17ed17f7df87446c5fabd46f8bf7
             (an earlier identical-source build with only the usage text since changed hashed 4d58e723...e51)
ldd          under LD_LIBRARY_PATH=.../rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib: libamdhip64.so.6 and
             libhipblas.so.2 from /opt/rocm-6.1.0/lib, librocblas.so.4 from the xnack tree (expected)
CLI          real standalone binary, all before any device work. Four combinations, all exit 2:
               device-state alone                     -> "needs --dflash2-draft-probe N" (its own text)
               device-state --bench (no probe)         -> the same parity text, not the bench text
               probe 5 --bench device-state            -> the pre-existing "--dflash2-draft-probe has no seam in
                                                         the --bench path" text
               probe 5 device-state (no weights)       -> the pre-existing "--tensorfold-weights DIR" text
             So every bad combination is refused, but the new bench arm is a backstop that never decides: an
             earlier check answers first in both bench cases. That is the design's stated order (its block goes
             after the bench check and after the probe helper) and the comment in main now says so.
             --help prints the new block immediately after --dflash2-draft-probe.
ldd re-check  after the final rebuild: libamdhip64.so.6 and libhipblas.so.2 from /opt/rocm-6.1.0/lib,
             librocblas.so.4 from the xnack tree (same three as above)
out/window_binaries_20261227 was not touched. The two new build dirs are under out/ and git-ignored.

DEVIATIONS FROM THE DESIGN
- R8/R7 precedence: the design lists the plan-versus-staging stage as one block. It is implemented with the
  staging-agreement rule before the per-entry rules, so a half-staging pair is named as such rather than as one
  entry disagreeing. Every message the design names exists and is tested.
- A sizing bug in the design's own snippet, found and fixed before the first passing build:
  std::vector<uint32_t> seq_host_staging{16, 0u} is brace init and yields a TWO element vector, so the staging
  extent check would have refused every device-local probe with "64 bytes, expected exactly 64". Both vectors are
  now paren-sized from nc_dflash2_probe_seq_bytes / nc_dflash2_probe_probs_bytes, so an extent change cannot
  desync them from the gate.
- The design's "mixed ownership, both staging" case is unreachable through the pair rule order in that stage; the
  test asserts the message that actually fires (the probs host-mapped/staging disagreement). No behaviour is lost:
  a mixed plan never reaches the gate at all, because the selector validator refuses it first (R0).

NOT DONE / NEEDS A GPU WINDOW
- No engine boot, no probe request, no real hipMalloc of 64/60 bytes, no real D2H landing in the staging array.
  Section 9's window list still stands: DPROBE status=Drafted with 15 ids and 15 probs, the JSON member, and the
  mode read from the step result, not from the DPROBE line.
- Nothing staged or committed; committing goes through the git lane.
