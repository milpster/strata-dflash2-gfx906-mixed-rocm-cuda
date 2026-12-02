# The DFlash tap collector and --pipeline-windows: the workaround verdict (2026-12-02)

Provenance: the tap-collector workaround investigation lane (remote, read-only, static analysis,
deepseek v4.1 flash #high), worktree /mnt/srcds/Strata-wt-helper-ipc, HEAD 1ef4da78c8. This doc
transcribes its findings for review and record. Nothing was booted, no GPU was touched, :8009 was not
approached. Every magnitude below is code arithmetic over the champion's geometry (hidden 2560, five
taps, kVerifyMaxT 8, --spec 5, --dflash-block 7) unless it cites a doc or an engine log. Line cites are
at 1ef4da78c8 and were re-read at the worktree's current HEAD d0205aa5a9, which differs by one bench
script only, so generate.cpp is unchanged. Oracle round 8: verdict SOUND with two MAJORs — the
verdicts confirmed, the mechanism sections corrected by this revision (see the note at the end).

The operator's order ("ok we want to work around that") commissioned this. The verdict returns two
decisions to the operator — D1 the MTP draft-layer fetch and D2 the gate — and lands no code.

## Headline

The collector's serialization is NOT what blocks `--dflash` x `--pipeline-windows`, and removing it
does not unlock the combination. The blocker is a dataflow fact (C1 below): a DFlash draft for window
K+1 is conditioned on window K's TARGET taps, which exist only after window K's LAST stage runs — while
the pipeline needs K+1's drafts BEFORE that, so that stage 0 can launch K+1 speculatively. No amount of
async D2H, stream plumbing or double buffering changes when those bytes are produced. The MTP drafter
escapes the same fact because its only target input is one residual row that the last stage has already
produced, and its chain is its own autoregressive roll-out, not a function of the next window's taps.

The collector's serialization is nevertheless real and worth removing — for the SERIAL loop, where it
costs one host-synchronized copy per window on the decode critical path. That is the cheap half, and it
is all of the cheap half.

## The collector map

| element | where | what it is / what it assumes |
|---|---|---|
| The contract | include/strata/core/dflash_tap_collect.hpp:62 | `// Serial-only by design: --pipeline-windows overlap with dflash + split is refused.` The header states the refusal; the collector itself never enforces it. |
| The implementation | src/core/dflash_tap_collect.cpp — enable() :178-245, reset_staging() :280-297, stage() :299-380, assemble() :382+ | Planes on the drafter's device; pinned host staging for FOREIGN taps only; kSlots = 2 (hpp:97) for the prefill chain's two chunks; every metadata mutation under mu_. |
| The ownership plan | include/strata/core/dflash_tap_plan.hpp:31 (owner[]), :69-76 (derivation), :37-38 | A stage owns the tap whose boundary layer sits in its `[lb, le)`; the plan REFUSES a boundary owned by no stage or by two. Line 38 is the second statement of the limit: "Serial-only semantics: this plan describes the ordered per-window collection; overlapped window loops are the caller's to refuse." |
| The enable sites | generate.cpp:8193 (tap_plan.build), :8205 (enable: planes + pinned slots + the F2 events), :8209 (set_stream) | Enabled only when the split's tap plan builds; the collector is armed for the whole session, not per window. |
| The drafter's card | generate.cpp:8159-8161 | `OnDevice on_dflash(last_st ? last_st->dev : -1)` then `cudaGetDevice(&dev)`: the drafter, and therefore the collector's planes, live on the LAST stage's device. Every other stage's tap slice is foreign. |
| The producer sites | generate.cpp:13529-13552 (`df_collect_f32`, the one window collector), :20965 (the request's decode), :23623 (the serve decode) | Each stage that owns a foreign tap calls stage(); the drafter's device calls assemble(). The two decode call sites are the serial loop's. |
| The consumer | generate.cpp:23643-23725 | assemble()'s planes feed `add_context_f32` (:23687) or the remote kDraftReq round (:23657), then `propose` (:23723). This is where the drafted rows are computed. |
| The reset | generate.cpp:19577 | `reset_staging()` at every request start: slot bindings, rows guards and staged flags from an aborted request never survive into the next. |

## What it collects

Five taps, fixed by the artifact and not by the flag: the draft model declares target taps
`[5,15,25,35,45]`, captured at the NEXT-layer boundary, so the capture ids are **6 / 16 / 26 / 36 / 46**
(dflash_tap_plan.hpp:2-4; the artifact's own line in the s3 engine log). At `--layer-split 30`:

| stage | layers | taps it owns | transport |
|---|---|---|---|
| stage 0 (CUDA0) | [0, 30) | 6, 16, 26 | FOREIGN — compact D2H into pinned staging, then H2D on the drafter's stream |
| stage 1 (CUDA1, the drafter's card) | [30, 48) | 36, 46 | local — D2D inside assemble(), never touches the host |

Sizes, arithmetic at hidden 2560 and kVerifyMaxT = 8 (`kVerifyMaxT` is defined at
verify_kernels.hpp:25 as `= kWindowMaxT`; the value chain is window_limits.hpp:15 `STRATA_VERIFY_MAX_T`
default 8, :23 `kWindowMaxT = STRATA_VERIFY_MAX_T`):

- **240 KiB of foreign payload per decode window**: 3 foreign taps x 8 rows x 2560 x 4 B. This is the
  plane-capped figure; at the champion's effective window it is 150 KiB (footnote 2).
- **+400 KiB per stage** for a second tap plane: 5 taps x 8 rows x 2560 x 4 B = 409,600 B.
- **The prompt BF16 path**: 5 taps x chunk rows x 2560 x 2 B — ~200 MiB at an 8192 chunk, 400.0 MiB at
  the champion's `--prefill 16384`, plus the 0.39 MiB FP32 window plane. Pinned staging is 2 slots x
  3 foreign taps x (16384 x 2560 x 2 + 8 x 2560 x 4) = 480.5 MiB.
- The s3 engine log prints exactly that, and one thing more: `planes 400.4 MiB on CUDA1, pinned staging
  480.5 MiB defer=0 async_d2h=0` (helper-stage3-window-20261202/logs/stage3-s3-engine.log:25). The
  champion runs with the async path OFF and the deferral OFF.

## The two paths

stage() has two ways to move a foreign tap slice, and the decode loop takes the slow one by
construction.

| | blocking path (what the decode loop uses) | async path (F2) |
|---|---|---|
| gate | none | `s.d2h_ev[t] != nullptr && slice.stream != nullptr && async_d2h_on()` (cpp:344) |
| the copy | `cudaMemcpy` D2H, held under mu_ (cpp:370) | `cudaMemcpyAsync` on the PRODUCER's own stream, lock RELEASED for the enqueue (cpp:345-367) |
| completion | the copy has returned; `staged[t] = true` immediately (:374) | the staging worker drains the event and sets the flag (worker_start at cpp:133, started from enable at cpp:243; the queue push at cpp:363, the drain loop cpp:110-128) |
| arming | default | STRATA_DF_ASYNC_D2H=1 AND a stream on the slice (hpp:170-180) |
| who passes a stream | nobody | the PROMPT wiring only: generate.cpp:12696 `{stage, data, stride, rows, st.stream}` and :12704-12706 (main_cs, stages[k]->stream) |

The decode slices carry no stream: generate.cpp:13539 builds `{st, taps, stride, rows}` with the fifth
member defaulted to nullptr. So on the decode path `async_d2h` is false however the env is set, and
the collector pays a blocking D2H per foreign tap per window, inside the mutex, on the thread that then
has to feed the drafter. That is the serialization the header warns about — and it is a wiring gap, not
a design limit.

## Why the windows schedule cannot supply the taps

The pipelined decode loop (generate.cpp:22419-22440, :22861-22899, :22980-23026) is built on one
assumption, stated in its own comment: "Stage 0 (the first card) runs window K+1 while stage 1 verifies
window K, on the guess that K is accepted whole and that its bonus token is the drafter's" (:22419-22421).

- **B launches speculatively.** While A runs on the last stage, B is launched one stage behind on each
  front stage, after A is committed there and its GDN snapshot is taken (:22861-22899). A wrong guess
  costs the speculative window: the snapshot is restored and K's commit is replayed with its real
  count (:22421-22423, :23002-23007).
- **The drafter chain launches at A's verdict.** `mtp.set_source_R(V1(A).final_R(0))` then
  `mtp.chain_launch(A.T, outp, A.p, a, B.tok + 1, B.T - 1, ...)` (:22983-22986): the chain is
  teacher-forced through B's drafts, and its outputs are B's bonus guess plus the drafts for the window
  AFTER next. The wrong-guess branch does the same with no forcing (:23012-23014).
- **The MTP's only target input is one residual row region, D2D.** set_source_R points at row a of the
  last stage's final residual; stage_source_R copies T x hc x n_embd floats device-to-device into the
  drafter's bound buffer (mtp.cpp:1916-1925). One row the last stage has just produced — that is the
  entire target-side dependency of the MTP chain.

Now put DFlash in that slot. `add_context_f32` feeds the drafter the window's five tap planes, and
`propose` then computes the next block from the drafter's own context cells (dflash.hpp:183-196). So
the drafts for window K+1 need window K's taps — all five planes, three of them from stage 0, two from
stage 1 — and those planes are complete only when K's LAST stage has run. That is precisely the moment
at which the pipeline wants the drafts to have ALREADY been used. The MTP gets away with it because it
is an autoregressive roll-out over a single row that arrives at that moment; DFlash's draft is a
function of a tensor that arrives at that moment.

## The workaround: what is cheap, and why it still does not deliver

### 3a — the cheap part (real, and worth doing on its own)

1. **Pass the verifier's stream in the decode Slice.** The member exists (hpp:89-95); the prompt path
   already fills it (:12696). The decode site (:13539) would pass the stage's verifier stream.
2. **Double-buffer the per-stage tap planes at the window parity index.** With two windows in flight
   the same plane would be written by K+1's producer while K's consumer reads it. The parity index the
   loop already carries (`A.seq & 1`, :22876) selects the buffer. Cost: **+400 KiB** per stage.
3. **The async machinery already exists**: the branch (cpp:344-367), the staging worker (cpp:134, 243),
   the per-tap completion events (armed at enable, :230-242), the drain rules in reset_staging/disable.
   No new kernel, no new protocol.

That removes ~240 KiB (150 KiB at the champion's window) of host-synchronized copy per window from the
decode critical path. It does not, and cannot, remove the wait on stage 1's taps.

### 3b — why the combination still does not run

Two independent blockers in the pipelined path itself, and one variant that looks like an escape:

- **The pipelined decode loop has no dflash branch.** It is written around the MTP chain end to end:
  `chain_kind` (:22485), `chain_launch` (:22985, :23014), `set_source_R` (:22983, :23012),
  `chain_outputs_ready` gating B's width. A dflash tuple has no object to put in those calls, and no
  schedule that would make its drafts arrive early enough if it had one (C1).
- **pl_prepare requires the MTP — and it crashes before it can say so.** generate.cpp:13554-13572
  calls `mtp.prepare_prefill` at :13562 and `mtp.prepare_chain` at :13563, in that order and
  unconditionally with respect to the drafter choice. prepare_prefill's third statement reads
  `g_->n_head` (mtp.cpp:1508), and `g_` is a `const ModelGeometry*` that only `load()` ever sets
  (mtp.hpp:268, mtp.cpp:271/279). With `--dflash` there is no MTP at all — the two are mutually
  exclusive at startup (:8074-8078, exit 2) — so `g_` is still nullptr when the first pipelined
  request reaches :13562: **the engine SEGFAULTS in prepare_prefill.** prepare_chain's guard
  `"mtp: chains need set_force_capture before load"` (mtp.cpp:1930) is never consulted, and no `ERR`
  line is ever printed — pl_prepare's failure path (:22439-22441) is not reached.
- **The mtp-loaded variant is not the feature either.** Loading an MTP beside `--dflash` additionally
  requires lifting the :8074-8078 exit 2. In that shape generate.cpp:7942 has already armed force
  capture *before* the load at :7943, so prepare_chain PASSES and the pipelined loop runs — drafting
  through the **MTP chain** while the dflash drafter sits inert. That is an MTP tuple wearing a
  `--dflash` flag, not a dflash x windows pipeline, and it measures nothing about DFlash.

So lifting the CLI gate does not produce the feature, and which rows are lifted decides only which
wrong thing it produces: the **serial loop** (lift :6534-6535 alone — a dflash tuple soft-offs at
:6531 first, see the verdict table), a **segfault** on the first pipelined request (no MTP loaded), or
an **MTP pipeline with a dead dflash drafter** (MTP loaded). None of the three is dflash x windows.

## The constraints, and the asymmetry

| id | constraint | cost / verdict |
|---|---|---|
| **C1** | A DFlash draft for K+1 is conditioned on K's target taps (three foreign planes from the last stage). The pipeline needs K+1's drafts before K's last stage runs. | **HARD — no resolution.** No stream, buffer, collector or schedule change moves the production time of the input. The only escape is a different drafter architecture: one whose draft does not read the next window's target activations — i.e. the MTP's own autoregressive chain. |
| **C2** | Two windows in flight write the same per-stage tap plane; the plane must be double-buffered at the window parity. | **CHEAP — +400 KiB per stage.** Bookkeeping and one more allocation; the parity index already exists. |
| C3 | The decode Slice carries no stream, so the async branch can never arm on the decode path (:13539 vs :12696). | Cheap — one aggregate member, already exercised by the prompt path. |
| C4 | The async path's completion must still land the `staged` flag with its L14 meaning (bytes complete and drained), so the consumer's bounded wait stays honest. | Cheap — the worker already owns it (cpp:133 worker_start, started at :243). |
| C5 | The pipelined decode loop is written around the MTP chain; a dflash drafter has no branch there. | Structural — a second schedule, not a patch. |
| C6 | pl_prepare requires the MTP, and reaches it through a null geometry: prepare_prefill (:13562) dereferences `g_` at mtp.cpp:1508 before prepare_chain (:13563) is called; with --dflash nothing loaded an MTP, so `g_` is nullptr (mtp.hpp:268, set only at mtp.cpp:271/279). | **Structural — and it makes 3b fatal rather than slow: the request SEGFAULTS, it does not report ERR.** |

C2, C3 and C4 are the cheap half and are worth doing for the serial loop. C1 is the whole verdict, and
it is not a cost: it is a dependency. C5 and C6 are why the cheap half cannot be assembled into the
feature even if C1 were somehow paid.

## The gate sketch, and why it should not be landed as a workaround

If it were landed, the shape would be `STRATA_DFLASH_TAP_OVERLAP` with the env key as the kill
switch. The sites are NOT a simple pair, and the earlier sketch of one of them was wrong:

| site | what it would change | does it arm the path? |
|---|---|---|
| generate.cpp:6534-6535 | the `--dflash` row of the pipeline scope check | **NO — this row is SHADOWED for every legal dflash tuple.** The ternary chain reaches `o.mtp.empty() || o.spec < 2` at :6531 first, and a dflash tuple always has an empty `o.mtp` (:8074-8078), so :6531 fires and the later row is never evaluated. |
| generate.cpp:6531 | the `"it needs the MTP drafter (--mtp, --spec)"` row | **Required to be bypassed as well.** Without it a dflash tuple soft-offs to `pipeline_windows = 0` — the serial loop, which is a silent degradation, not a failure. |
| generate.cpp:8074-8078 | the `--dflash` + `--mtp` mutual exclusion | Required only for the MTP-loaded variant — and that variant is not the feature (3b). |
| generate.cpp:8205-8209 | the collector's parity double buffer and the decode stream plumbing at enable() | The cheap half (C2/C3), independently useful. |

Unset, every site is inert and the default path is byte-identical.

**The caveat, and the reason not to do it:** the full arming set cannot produce a working dflash x
windows pipeline (C1), so what it produces depends on which rows were lifted — and the honest answer is
worse than the refusal it would replace:

- **Lift :6534-6535 alone** (the sketched single site): nothing changes. The tuple soft-offs at :6531
  and **decodes serially**. A silent fallback is the one outcome a kill-switch arm must never give,
  because the leg measures the serial loop and the numbers look plausible.
- **Lift :6531 too**: the request reaches pl_prepare and **SEGFAULTS** in prepare_prefill
  (mtp.cpp:1508, C6) — the engine dies, no `ERR`, no message naming what the user set.
- **Also lift :8074-8078 and load an MTP**: the pipeline runs, drafting through the **MTP chain** while
  the dflash drafter is inert. A measurement of the MTP tuple, labelled dflash.

A segfault is strictly worse than the startup refusal it replaces, and a silent serial fallback is
worse still — it is a wrong number rather than a failure. Both would also hide the real cause from the
next investigation, which is what the misread refusal text already did once (see the verdict table).

## The extension findings

**The MTP's chain is already the architecture C1 asks for.** `set_force_capture` (mtp.hpp:175) captures
the round and step graphs with the forcing kernel; the forced tokens are an int32[16] mapped array per
step (`m_force_`, mapped 64 B at mtp.cpp:424; `-1` = the step's own pick); `src_R_` is the last
stage's final residual rows; the calls pass `final_R(0)` — the pointer to row 0 of the window's
T-row residual region (verify.cpp:1331, `R_ + t * hc * n_embd`), which is the region the chain's
catch-up consumes — and stage_source_R copies T rows D2D into the bound buffer (mtp.cpp:1916-1925). The
outputs land in `chain_tok_[8]` / `chain_prob_[8]` (mtp.hpp:299-300). Its target-side input is one row region and its draft is a
roll-out, not a function of the next window's taps. That is exactly why it can be launched at K's
verdict and still be useful for K+2.

**The DFlash2 counterpart is deeper, not cheaper.** Upstream's drafter consumes the target's taps at
the positions it DRAFTS: `context()` (dflash2.cpp:970) and `context_async()` (:990) append the taps
for the committed rows, and `draft_launch` calls `record_context(taps, n_new, ...)` (:1019, :1050) for
the rows being drafted. Those activations belong to the target run that has not happened yet. A
pipeline over that drafter would need future target activations, which is a feature, not a
refactor — and the repo already says so in the refusal text it uses for the DFlash2 case
(:6529-6530: "DFlash2 drafts from the finished window's taps on every stage, so the next window's
drafts cannot exist while this one still runs (the speculative window the MTP's chain makes has no
DFlash2 counterpart)").

**The build gate is an operator decision, not proposed here.** CMakeLists.txt:105-130: the two DFlash2
runtimes are mutually exclusive at configure time, and this box builds with
`-DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF`, so upstream's drafter is not compiled into the
serving binary. Turning it on is a build decision with its own validation, and this doc does not ask
for it.

## The F3 consequence

- **The +10% gate is not reachable through a dflash tuple.** With C1 in place, no dflash tuple can
  enter the pipelined decode loop, so no amount of collector work turns `--dflash` into an F3 arm.
- **The MTP-draft tuple is the only bootable path**, and the stage-4 F3 arm set
  (stage4-f3-armset-2026-12-02.md) stands unchanged: A0b is the number, A1 the comparator, and the
  dflash tuple is a reference, not an arm.
- **Pricing, for the record.** The overlap costs 160 MiB per stage (`kPipeWindowMib`, generate.cpp:6783)
  plus the GDN snapshot term — 96 MiB estimated (`kPipeSnapMib`, :6784) or 2 x `gdn_snapshot_bytes` as
  actually allocated (:8800) — plus the drafter's own reserve. That last term is where the swap shows:
  `kDrafterMib = 1000` on the last stage (stage_reserve.hpp:19) is priced only for `--mtp` or
  `--draft dflash2` (:5804, :6018). The champion's dflash drafter — 521.4 MiB of weights, 580.6 MiB
  held per the s3 elog — is priced NOWHERE. Swapping to the MTP tuple therefore adds a 1000 MiB
  reservation the dflash tuple never declared; the A/B remains clean because both arms of the F3 set
  carry the same reservation, but the champion's own headroom is smaller than its footprint line
  suggests.

## Verdicts

| item | verdict |
|---|---|
| Collector overlap | **CHEAP, worth doing for the serial loop alone.** ~240 KiB (150 KiB at the champion's window) of host-synchronized copy per decode window comes off the critical path with the machinery that already exists. Independent of any dflash/pipeline decision. |
| `--dflash` x `--pipeline-windows` | **INFEASIBLE.** C1: generate.cpp:22983-22986 (the chain's one-row source) against dflash.hpp:183-196 (the draft reads the window's taps); :13539 (no stream) is a symptom, not the cause. |
| DFlash2 as the escape | **DEEP / feature-shaped.** dflash2.cpp:1019, :1050, :970, :990: it needs future target activations. |
| The refusal | **REWORD — but as near-dead-text hygiene, not as a fix.** generate.cpp:6534-6535 is a SHADOWED row: for every legal dflash tuple `o.mtp` is empty (:8074-8078), so the ternary chain stops at :6531 first and the user sees `"it needs the MTP drafter (--mtp, --spec)"` — the correct cause. The collector text at :6535 prints only on a dflash+mtp+windows tuple, which :8074-8078 kills moments later. So what sent this investigation at the collector was **this record's own reading of the shadowed row**, not the message the engine gives. Rewording :6535 changes no user-visible behaviour for mtp-empty tuples; it stays worth doing only so the dead text stops misleading the next reader. A one-string byte-identity deviation, the operator's decision, separate from this record. |

## What the operator decides

- **D1 — the fetch.** The MTP draft layer is not on this box; the F3 tuple needs a one-time
  5.2 GB fetch + pack (stage4-f3-armset-2026-12-02.md, correction 3).
- **D2 — the gate.** Whether the shadowed :6535 text is reworded (a one-string deviation, near-dead-text
  hygiene only — it changes no user-visible behaviour), and whether the collector overlap of C2/C3/C4 is
  scheduled as a standalone serial-loop change.

## Footnotes

1. **The champion runs `--dflash-block 7`, and the "block 3" form is not in any persisted
   document.** The block-3 reference arm existed only in the DISPATCH TEXT of the original task, not in
   the record: the stage-4 F3 arm set correctly carries block 7 at its :57, :64 and :118, so nobody
   should go looking for a block-3 arm in the repo — there is none. The value is still worth recording
   because block 3 is a real historical tuple: the 2026-11-04/05 config sweep's DF3 arm
   (prod-perf-analysis-2026-12-01.md:33, DF3 = block 3, flat), measured on the Swift-1.5-era draft
   artifact that predates the current one. Verified twice for the champion: the config
   (helper-stage3-window-20261202/configs/stage3-s3.json: `--dflash-block 7`) and the s3 engine log's
   boot line. A reference arm must carry 7: block 3 shortens the window (`dflash_k` clamps to
   `--spec - 1` at generate.cpp:8134, so block 3 with spec 5 gives T = 4 rows, not 5) and changes both
   the acceptance rate and the per-window payload, so the arm would measure a different tuple than the
   one it is a reference for.
2. **240 KiB vs 150 KiB.** 240 KiB is 3 foreign taps x 8 rows (kVerifyMaxT, the plane's row cap) x
   2560 x 4 B (the symbol is verify_kernels.hpp:25; window_limits.hpp:15/:23 carry the value). The
   per-window transfer uses the window's ACTUAL rows: `dflash_k` is clamped to
   `--spec - 1` (generate.cpp:8134), so `--dflash-block 7` with `--spec 5` gives dflash_k = 4, a
   T = 5-row window, and 150 KiB of foreign payload (the s3 elog prints "pass K=4"). Both numbers are
   given because the plane is allocated at the cap while the copy is not.
3. The 400.4 MiB plane figure in the s3 log is the FP32 window plane (0.39 MiB) plus the BF16 prompt
   plane (400.0 MiB at `--prefill 16384`); the ~200 MiB quoted in the findings is the same BF16 plane
   at the 8192 default chunk.

## Oracle round 8

Verdict **SOUND with two MAJORs**. All three verdicts were confirmed and are unchanged: C1 INFEASIBLE
(collector overlap cannot unlock the combination), collector overlap CHEAP (worth doing for the serial
loop), DFlash2 DEEP/feature-shaped.

Both MAJORs were in the mechanism, not the conclusion, and both were corrected by this revision:

| # | correction | effect on the verdict |
|---|---|---|
| 1 | The quoted `ERR mtp: chains need set_force_capture before load` never prints. prepare_prefill runs first (:13562) and dereferences a null `g_` at mtp.cpp:1508, so the request SEGFAULTS before prepare_chain's guard (:1930). The mtp-loaded variant passes the guard (:7942 arms force capture before the :7943 load) and drafts through the MTP chain with the dflash drafter inert. | Unchanged and STRENGTHENED: a segfault is strictly worse than an ERR, so "do not land the gate" holds harder. |
| 2 | generate.cpp:6534-6535 is a SHADOWED row. Every legal dflash tuple has an empty `o.mtp` (:8074-8078), so :6531 fires first with "it needs the MTP drafter (--mtp, --spec)". The sketched single-site lift is therefore insufficient — alone it leaves the tuple soft-offing to the serial loop — and the REWORD survives only as near-dead-text hygiene. | Unchanged: the path is still unreachable. The reason the investigation looked at the collector first was this record's own reading of the shadowed row, not the engine's message. |

NICE items folded in the same revision: the `final_R(0)` prose (verify.cpp:1331), the `kVerifyMaxT`
symbol (verify_kernels.hpp:25) versus its value chain (window_limits.hpp:15/:23), the collector's
worker/queue cites (cpp:133, :363, drain loop :110-128), footnote 1's note that the block-3 arm lived
only in dispatch text, and `reset_staging`'s true range (:280-297).
