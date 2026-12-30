NemoChonk decode TG: step 0 implementation journal (decode timer)
date 2026-12-30, branch nemochonk-merge, HEAD cc68e54148, uncommitted working tree.
plan journal/nemochonk_decode_tg_30tps_implementation_plan_20261229.md rev 4 (Oracle APPROVED), section 1 (step 0,
the decode timer). Design journal/nemochonk_decode_tg_30tps_design_20261229.md, section 4.1.
scope: step 0 only. Section 2 (D2 width) is already landed and was not touched here. Sections 3-5 are boots and
policy work, not this lane.
revision 2, 2026-12-30: Oracle reviewed rev 1 of this implementation and refused it on three defects (g at a verify
pass, cold_wait_ms on the super-chunk path, one clock read on the default path) plus one wording note. All four are
fixed below; the fix lines are listed under REVIEW FIXES (REVISION 2).

WHAT WAS IMPLEMENTED
Section 1 of rev 4, all six edits (1.3 a-f), one file: engine/src/nemochonk/nc_engine.cu.
Everything is behind one new environment variable, STRATA_NC_STREAM_STATS_DECODE. Unset, empty or "0" is the shipped
behaviour: a decode call still ends the request window, no [nc-decode] line is printed, and no new timing call is
made on the hot path. Level 0 of STRATA_NC_STREAM_STATS still prints nothing whatever the new variable says.

FILE BY FILE, WITH LINE REFERENCES (working tree after the change; nc_engine.cu is 9,340 lines)

nc_engine.cu
  95-104    nc_stream_stats_decode(): the one new env switch, read once (function static), non-null and not "0".
  207-280   NcStreamStats gains the per-call fields of 1.3 a: call_mark_ms, call_mark_bytes, call_mark_rchar, the
            seven phase marks (call_base_router_sync_ms, ..._cold_read_ms, ..._h2d_copy_ms, ..._gpu_sync_ms,
            ..._cpu_join_ms, ..._promo_ms, ..._promo_read_ms), call_base_read_wait_ms, call_base_batches, the NcStats
            marks base_cpu_expert_misses / base_lru_promotions / base_cold_experts, the call deltas misses_call /
            promo_call / cold_experts_call, the union counters union_experts / union_passes / miss_tokens, and
            cold_wait_ms. NcStats itself is unchanged: it keeps only the cumulative counters the deltas are taken from.
  306-329   mark_call(): opens one call's window against the request accumulators. Called from begin() at 303, and
            only when enabled (so the instrument-off path keeps its old cost), so the first call of a request has a
            mark too; called again from both forward entry points on every later call.
  333-337   count_pass(): the one union-counting helper of 1.3 e, so the two sites cannot drift.
  2816      print_stream_stats() now takes the stream state by reference (it writes the call deltas it prints); the
            [nc-stream] line itself is byte-identical.
  2864-2900 The [nc-decode] line of 1.3 d, printed only when STRATA_NC_STREAM_STATS_DECODE is on and the call is 1
            to 6 tokens (chunk_tokens <= nc_verify_legacy_rows), i.e. a decode step, a verify pass, or by that same
            width a short prefill call - see deviation 1. Fields: call_tokens,
            call_wall_ms, misses, misses_per_token, promotions, cold_experts, volume_MiB, volume_MiB_per_token,
            rchar_delta, union_experts, union_passes, miss_tokens, union_per_pass, misses_per_pass_token, g, then
            the seven phase accumulators rebased to the call mark, cold_wait_ms, read_wait_ms (rebased) and
            batches (rebased).
  3579-3582 MoeDispatchPlan gains router_done_ms (1.3 f): when this layer's router wait finished, under st only.
  3720 sync_and_dispatch_moe sets plan.router_done_ms right after the ev_router wait is booked.
  3880      count site 1 (1.3 e, T == 1 packet branch): cpu_groups.size() + cold_pcie.size() into count_pass, after
            the k-loop and before plan.n_gpu_tasks = gcnt.
  3963-3980 count site 2 (T > 1 grouped branch): the non-empty cpu_buckets entries, at the end of the bucket build
            and before the promote candidates are taken. cold_pcie is still empty there, so it is not added.
  4824-4841 cold_wait_ms bracket of 1.3 f: the read-site t_wait is taken before read_expert_blob and, for the first
            expert of the first batch of the layer (base == 0 && si == 0), the gap from plan.router_done_ms to that
            mark is added. The batch event wait stays gpu_sync_ms and the read stays cold_read_ms; the H2D block is
            not part of it.
  4549-4564 the same bracket mirrored on the super-chunk path (finish_moe_routed_superchunk): t_wait before the
            read, added for cbase == 0 && si == 0 against plan.router_done_ms, so a super-chunk decode pass reports
            its host gap instead of 0.
  8357-8375 forward_input_impl: st_dec, the gate becomes enabled && (T > 1 || st_dec), the existing force-close of the
            request window is guarded with !st_dec, and a later call takes a new mark.
  8721-8733 forward_superchunk: the same "|| st_dec" and mark_call, so a super-chunk boot's decode legs are not
            silent (1.1).

FLAGS
  STRATA_NC_STREAM_STATS_DECODE   unset | 0 = shipped behaviour; any other non-empty value = decode line on.
                                  Still needs STRATA_NC_STREAM_STATS >= 1 for anything to print.
No CLI flag was added, no default was changed, no allocation, buffer or kernel is touched.

DEFAULT PATH PRESERVATION
Every new statement is either (a) in a function only reached under the new switch, (b) a field initialiser, or (c)
inside an if (st) / if (st_dec) / if (enabled) branch. The statements that are not: the two "|| st_dec" gate
expressions (evaluate to the old value when st_dec is false) and the "&& !st_dec" guard on the force-close (same).
With STRATA_NC_STREAM_STATS unset the whole instrument is off as before, so the default path prints nothing new and
takes no extra clock read: reset_stats() calls begin() unconditionally and begin() now calls mark_call() only when
enabled, and the mark_call() else-branch of both forward entry points runs only when the request window is already
active, which cannot happen with the instrument off.

COMPILE CHECK (CPU only, no boot, no GPU, no engine process, no port contact)
Tool: run/compile_check_nc_engine_gfx906.sh (existing script, ROCm 6.1.0 clang++, --offload-arch=gfx906,
--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15, -O1 -std=c++20 -Wall -Wextra -Werror=return-type,
-DSTRATA_USE_HIP=1, the hip_compat forced include). It compiles objects; it never links and never runs.
Baseline (untouched tree, OUT=run/obj-decodetimer-baseline, log run/decodetimer_baseline_20261230.txt):
  exit 0, 245 warnings for gfx906 + 245 for host (490 "warning:" lines), all -Wunused-result from nc_mmproj.hpp.
Revision 1 of this change (OUT=run/obj-decodetimer, logs run/decodetimer_compile1..6_20261230.txt):
  exit 0, same 490, same kinds.
Revision 2, the Oracle fixes (OUT=run/obj-decodetimer-rev2, final log run/decodetimer_rev2_final_20261230.txt;
run/decodetimer_rev2_compile_20261230.txt is the same run before the last doc-only edits):
  exit 0, 245 + 245 = 490 "warning:" lines; a line-for-line diff of the warning kinds against the baseline log is
  identical (490 x "warning: ignoring return value of function declared with 'nodiscard' attribute
  [-Wunused-result]"). No new warning, none removed, no error.
The recorded binaries under out/window_binaries_20261230_wave3_build5/ were not touched, and no ninja target was
rebuilt: the object compile above is the check, and it uses the same flags configure.sh records.

NOT TESTED
  GPU boot, any decode leg, any measurement. The line's own numbers (g, cold_wait_ms, per-call volume) have never been
  produced by this build; they exist from the first boot that sets both variables. No unit test was run (none covers
  this print path, and the unit binary needs no GPU but was out of this lane's scope).
  The [nc-decode] line is unverified at runtime, so its field set is the plan's list, not a measured one.

DEVIATIONS FROM THE PLAN
1. Print condition, and its real width. The plan says the second line prints when st_dec; taken alone that would
   print a line per prefill chunk as well, which is noise the plan does not want. The line prints when
   (chunk_tokens == 1 || chunk_tokens <= nc_verify_legacy_rows) && nc_stream_stats_decode(), i.e. for any call of 1
   to 6 tokens: a decode step, a verify pass, and also a short prefill call of 2-6 tokens. That width is deliberate
   (it is exactly the verify window and it is one comparison), but it is wider than "decode and verify only", so a
   2-6 token prefill call prints one [nc-decode] line beside its [nc-stream] line. The decode arms of section 7 send
   T == 1 steps and prefill sends thousands of tokens in one call, so no leg of that window is affected.
2. g. g = (union_experts / union_passes) / (misses / miss_tokens): the union of missed experts per pass, over one
   token's misses in that same pass (design :186). misses counts every token of every pass, so a pass's own miss
   count is misses / miss_tokens, and that is the design's "missed experts of one token". At T == 1 both readings
   agree and g is 1; at T = 6 with U = 150 and m = 100 per token it is 1.5, which is the number section 2.6 needs.
   The line prints union_per_pass and misses_per_pass_token (the two terms of g) beside g, so the ratio can be
   checked from the line alone. The plan's prose ("union_experts / (misses per pass at T=1)") is the same ratio at
   T == 1; the printed form is the one that stays defined for the multi-token passes where g is measured.
3. cold_wait_ms needs a start marker the plan does not name. The plan gives the two brackets (the router wait and
   the read site) but no place to hold the first instant. One field was added to MoeDispatchPlan (router_done_ms,
   set under st only) for that, rather than recomputing the router wait.
4. cold_wait_ms is recorded once per layer pass, at the first cold read of the layer: base == 0 && si == 0 on the
   chunk-major path (4829-4843) and cbase == 0 && si == 0 on the super-chunk path (4549-4564). A pass whose misses
   are all host-resident has no cold read, so it adds 0, not a gap.
5. The plan's 1.3 c lists host_file_stream_bytes among the NcStats deltas to record in begin(); it is recorded in
   mark_call() instead, which begin() calls, because the same value is the call mark for a later call of the same
   request. Result is the same delta.
Everything else follows the plan as written: the flag name, the gate, the two count sites, the helper, the
[nc-stream] line untouched, NcStats untouched, nc_engine.cu the only file.

REVIEW FIXES (REVISION 2, Oracle refusal of 2026-12-30)
1 HIGH g at a verify pass. Rev 1 computed (union_experts / miss_tokens) / (misses / miss_tokens), which simplifies
  to union_experts / misses and is g_true / T: 1 at T == 1 (so the error was invisible there) and 6x too small on a
  6-row pass (U = 150, V = 6, m = 100 gave 0.25 instead of 1.5). Now union_per_pass / miss_per_token_pass, i.e.
  (union_experts / union_passes) / (misses / miss_tokens), with the comment rewritten (2864-2872). The old printed
  field misses_per_pass (misses / union_passes, T times the T == 1 value) is gone from the line; the line now prints
  union_per_pass and misses_per_pass_token, the two terms of g (2878, 2886).
2 MEDIUM cold_wait_ms on the super-chunk path. finish_moe_routed_superchunk's cold read had no bracket, so a
  --superchunk boot reported cold_wait_ms = 0 for every decode pass. Mirrored the chunk-major bracket at the
  super-chunk read site (4549-4564): t_wait before read_expert_blob, added for cbase == 0 && si == 0 against
  plan.router_done_ms, which that path's sync_and_dispatch_moe call already sets.
3 LOW one clock read on the default path. begin() ended with an unconditional mark_call(), and reset_stats() calls
  begin() unconditionally, so an instrument-off process paid one nc_mono_ms() per request. The call is now guarded
  by if (enabled) (301-303). With the instrument off, begin() makes no clock read and no new field is marked.
4 Note, not a defect: the print condition is effectively T <= 6, so a short prefill call of 2-6 tokens also prints
  [nc-decode]. Deviation 1 above now says so instead of claiming "decode and verify only".

FILES
  engine/src/nemochonk/nc_engine.cu   +184 -8
  journal/nemochonk_decode_tg_30tps_implementation_20261229.md  new (this file)
Compile logs and the object dirs are under run/ (untracked) and out/ is untouched. Nothing committed, nothing pushed.
