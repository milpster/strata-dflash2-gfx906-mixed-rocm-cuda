# Stage-4 F3 arm set — the MTP-draft tuple constraint map (2026-12-02)

Provenance: the F3 arm-set investigation lane (remote, read-only, deepseek v4.1 flash #high), verified
against the worktree /mnt/srcds/Strata-wt-helper-ipc @ helper-ipc-diet 58433c8c55. Oracle round 5
independently confirmed the dflash layer-split refusal exists (generate.cpp:6536). This doc transcribes
the lane's findings for review and record; oracle round 6 verdict: SOUND — the doc stands as the
stage-4 window design basis. Its five NICE items (the journal pairing, the fetch-size label, the
STRATA_CACHE_SPILL note, the off-form equivalence, the draft_vocab note) are folded in by this commit.
All line cites are at 58433c8c55
(the pending round-5 string revert shifts generate.cpp by ~1 line). The stage-4 lane report's blocker
description is corrected in three places below.

## The blocker's true shape (three corrections to the lane report)

1. The dflash + layer-split refusal is a SOFT off, not an exit: generate.cpp:6535-6541 prints
   "--pipeline-windows N is off: not with --dflash on a layer split (the cross-GPU tap collector is
   serial)" and sets pipeline_windows = 0 — the engine boots without the feature. The HARD exit
   (return 2) is the helper-scope check at generate.cpp:5336-5338 — the refusal the stage-4 lift arms.
2. The obvious baseline arm (same tuple, windows >= 2, helper attached, env unset) is NOT bootable:
   exit 2 at :5336. The only bootable "feature-off" form drops the --pipeline-windows flag itself (A1).
   An equivalent exists: --pipeline-windows 0 (4245 clamps to 0..2; pw_auto false at 6497) reaches the
   same pipeline_windows = 0 as the absent flag on gfx906, where the auto default is gfx12-only — every
   downstream check gates on > 0. A1 keeps the absent-flag choice as specced.
3. No MTP draft layer exists on this box (find over /mnt/srcds returns no mtp/ folder; only
   /mnt/srcds/ai/{iq3s,iq3xxs-ud}/dense.bin). --mtp is mandatory for windows >= 2, so a one-time
   5.2 GB fetch + pack is a hard prerequisite (P1), not a convenience. The 5.2 GB is a manifest-derived
   estimate, not a measured download: it is the mtp.* tensor bytes in the checkpoint's safetensors index
   and shard headers (tools/mtp_fetch.py inventory), so a proxy or a partial run can differ.

## The requirement chain for --pipeline-windows >= 2

| # | requirement | enforced at (generate.cpp) | text / behaviour |
|---|---|---|---|
| 1 | --serve | 4689 (split), 6524 (windows) | "it needs --serve" |
| 2 | a layer split, each stage on its own GPU | 4671 -> 4741, then 6525-6527 | stages exist only under --layer-split; --split-device alone creates none |
| 3 | MTP drafter + --spec >= 2 | 6532 | "it needs the MTP drafter (--mtp, --spec)" |
| 4 | no --batch slots | 6533 | "not with --batch slots" |
| 5 | no --peer-device, no helper caches, no --adapt-async on 3+ stages | 6528, 6534, 6537 | named per case |
| 6 | not dflash on a layer split | 6535-6536 | soft off (see correction 1) |
| 7 | helper side: windows >= 2 + the helper socket requires the env | 5294-5298, 5336-5338, 5359-5362 | the armed refusal, exit 2 |
| 8 | the env arms both the check and the client cap | expert_helper_socket.cpp:292-293 | cap = kMaxWindowSlots : 1 |
| 9 | auto-default is gfx12-only | 6498-6520 | on gfx906 the flag must be explicit |

## The escape analysis — there is none

dflash and --pipeline-windows >= 2 are mutually exclusive on any bootable tuple:
- dflash off needs --mtp (requirement 3), but --dflash and --mtp are mutually exclusive (8075-8079).
- Stages are created only under --layer-split (4671); split_same (one GPU) is refused at 6525;
  w4 without split is refused at 6526 ("it needs a layer split on two GPUs").
- --draft dflash2 is worse: refused beside --pipeline-windows (7951) and returns 2 on this build
  (STRATA_HAVE_DFLASH2=OFF, 6443).

## The champion tuple vs the MTP tuple

Authoritative: prod-config-champion-20261202-pipe.json (args + layer_split: 30) and the s3 engine log
(helper-stage3-window-20261202/logs/stage3-s3-engine.log, the promoted shape). The champion runs:
--dflash /mnt/srcds/dflash2/artifacts/inco-dflash2-q4_0.gguf --dflash-block 7 (plus
STRATA_DFLASH_SAMPLED=1), --layer-split 30 (2 stages on --gpu 0,1), --spec 5 (no --mtp),
no --pipeline-windows (auto is gfx12-only, so gfx906 resolves off), the helper on trial sockets
(--expert-helper-socket/-socket2, slots 4600, timeout 10000), --kv int8 --max-context 262144
--kv-resident 262144 --kv-resident-mib 4096 --prefill 16384 --spec-min-p 0.5 --vram-reserve-mib 256
--vram-reserve-later-mib 192 --expert-cache auto --pcie-frac 0 --suffix-draft 0, the conversation-cache
block. For an MTP-draft tuple exactly three args change (everything else stays byte-identical):
remove --dflash + --dflash-block 7; add --mtp <data>/mtp/rt + --mtp-draft-vocab <data>/draft_vocab.bin
+ --pipeline-windows 2; env: +STRATA_MTP_STAGE0=1 +STRATA_HELPER_PIPELINE_WINDOWS=1,
-STRATA_DFLASH_SAMPLED. STRATA_MTP_STAGE0=1 is NOT optional on gfx906: mtp_first_default_on is
gfx12-only (2950-2956), and without it the drafter shares the last card with its window (6545-6556
prints the serial-loop warning).

## The harness constraints the arms inherit (diag_boot.sh -> sep-trial-launcher.sh)

- :8009 only; the trial sockets run/trial-spill40.sock / -2.sock are fixed.
- BIN_DIR/rpcw-hip/strata is asserted against WANT_SHA from /proc/<pid>/exe — needs the stage-4 pin
  (the parent's stage4_makepin.sh, post-relink).
- The launcher scrubs STRATA_DF_*, STRATA_DFLASH_*, STRATA_DUMP_*, STRATA_WINDOW_*,
  STRATA_PREFILL_HELPER from the parent env — STRATA_HELPER_PIPELINE_WINDOWS and STRATA_MTP_STAGE0
  pass through, but they belong in the arm config's env block anyway: the /proc environ capture in
  diag_boot.sh:144-145 is broken (the addendum's correction #2), so the arm config is the only
  artifact-backed proof.
- Requires --conversation-cache-dir (the champion has it); STRATA_RAM_BUDGET_MIB=36864, helper slots
  4600, DIAG_FILL_MIB=7500 unchanged; the helper process always spawns (env -i, --socket2 required).
- Per-boot identity lines to assert (replacing the broken environ capture): the ARMED line
  ("expert-helper: the --pipeline-windows 2 coexistence is ARMED (STRATA_HELPER_PIPELINE_WINDOWS=1)",
  :5300), the serve line ("--pipeline-windows 2: two verifiers per stage, 2 stages overlap across
  windows (decode too; the GDN snapshots beside the window)", 13512-13515) — and NOT the silent serial
  fallback ("the GDN snapshot of stage N ... does not fit; the decode stays serial", 13491). Key the
  elog per arm (the s1 elog carried 37 boots of a different tuple from the pre-fix arm base).

## The arm set (all five boot through diag_boot.sh, :8009, trial sockets)

| arm | args | env | role |
|---|---|---|---|
| A0b gate | MTP tuple + --pipeline-windows 2, helper 2 sockets | STRATA_HELPER_PIPELINE_WINDOWS=1, STRATA_MTP_STAGE0=1 | the feature, tuned placement. THE F3 NUMBER. |
| A1 baseline | MTP tuple, NO --pipeline-windows, helper 2 sockets | key absent, STRATA_MTP_STAGE0=1 (inert) | same tuple, feature off — the only bootable off-form. The comparator |
| A2 F3 literal | A0b minus the expert_helper_socket/_socket2 keys | STRATA_HELPER_PIPELINE_WINDOWS=1 | windows WITHOUT the helper tier — the plan's design target (plan:158, 180) |
| A0 placement control | A0b with STRATA_MTP_STAGE0=0 | same | separates the overlap gain from the drafter placement |
| P0 parity leg | A0b config, env key unset | — | expect exit 2 with the refusal text — the kill-switch proof |

Optional sixth: A3 = A0b without --expert-helper-socket2 (one channel) — decides the lane report's
point (5) advisory. Notes that will otherwise cost a leg: STRATA_HELPER_PIPELINE_WINDOWS is
value-aware (atoi != 0, both sites) — writing "0" is a real off, and "0" + windows + the helper is the
exit-2 tuple, not a baseline. STRATA_CACHE_SPILL must stay off: the champion env pins it to '0' (off —
enabled() is env[0] != '0', cache_spill.hpp:31). An arm that set it to 1 would have generate.cpp:4856-4858
set expert_cache_remote[0] = INT_MAX before the windows check reads the helper-cache line (6523), so the
feature soft-offs through the "not with the helper caches" case (6537) — the same silent-degradation
class as correction 1. Requirement: the arm configs pin STRATA_CACHE_SPILL to '0' or leave it absent.
Soak legs must NOT carry a repetition penalty (22427-22436: "a request
with repetition penalties decodes serially"); sampling stays at the champion's temperature 1.0 /
top_k 20 / min_p 0 / repetition_penalty 1.0, cap 1024. VRAM pricing: kPipeWindowMib = 160 per stage
(6784) + kPipeSnapMib = 96 (6785) + kDrafterMib = 1000 on the drafter's card (stage_reserve.hpp:19);
the champion's dflash footprint is unpriced today (5805 prices only --mtp/dflash2); A0b vs A1 differ
identically, so the A/B stays clean. A2 still runs the helper PROCESS (the launcher always spawns it;
the 3080 keeps its fill) — "no helper tier attached", not "no helper process"; name that in the record.

## The F3 gate as written: not measurable on a stalling windows-2 tuple, and 7-16% short on the tuple alone (premise corrected 2026-12-02)

**Correction, 2026-12-02 (after the stage-4 window).** The "MTP decodes roughly half as fast" premise
below is dead, and the "unreachable by construction" conclusion goes with it. The stage-4 window measured
a1 (the same pin + MTP tuple, no --pipeline-windows) at **39.6 / 36.3 tok/s on tg120k** and
**35.3 / 36.5 on tg200k** per-request rates - near parity with the champion's dflash rows **42.3 / 35.6**
(F3 doc:118). Against a1's best per-shape rate the +10% gate values **46.5 / 39.2 sit 16.0% and 7.4%
above**, not a factor of two: the gate is **reachable in principle**. What is true is narrower: the
windows-2 tuple **produced no decode number at all** (5/5 stalls on the tg120k first leg), so the F3
measurement as designed - A0b-vs-A1 on a windows tuple - is **impossible this way**, and the defect
investigation is in flight (bench/fault-va/out/windows2-stall-defect-investigation-2026-12-02.md). The
honest form is "not measurable on a stalling windows-2 tuple; the tuple alone sits 7-16% short of the
gate". Numbers and reasoning: bench/fault-va/out/stage4-window-record-2026-12-02.md, sections 3.3-3.4
and 10 (D-DEFECT, D-AB). The body below is kept as written - the history stands, the premise does not.

The gate (plan:161: decode soak >= +10% tps vs the promoted tuple) references the champion's
dflash-block-7 rows: TG 120k 42.3 tok/s (gate 46.5), TG 200k 35.6 tok/s (gate 39.2). The only same-box
drafter A/B (journal 2026-10-24, one-shot, no split) measured MTP 12.94 tok/s vs dflash q4_0 block 5
25.35 tok/s — MTP is roughly half. Pairing note: that is a long-vs-short pairing — 25.35 is the short
row (journal:305-306, "decode 13.16 / 12.94 tok/s (short/long)"), and the dflash long row failed at
prefill. Same-regime, the pairing is MTP 13.16 (short) vs dflash 25.35: MTP at ~52%. Either way the
"roughly half" conclusion and the unreachability below stand. Consequences:

1. The champion's soak row cannot be the F3 denominator: A0b vs 42.3/35.6 reads about -50%, entirely
   the drafter swap — a false negative by construction.
2. What survives: A0b vs A1 (the feature's own delta inside one tuple — the number that answers
   "is the exclusion load-bearing / does the overlap pay") and A0b vs A2 (the plan's design target).
   Both legitimate; neither is "+10% on the promoted tuple".
3. What is lost outright: a shipping-decision number. No bootable tuple carries windows 2 AND the
   dflash drafter, so stage 4 can only ever be evaluated on a tuple that decodes roughly half as fast
   as the tuple it would replace. A clean A0b >= +10% vs A1 still does not make stage 4 promotable —
   promoting it means shipping the MTP drafter. Memory-row and acceptance-rate comparability vs the
   champion rows are likewise lost (different drafter, differently-priced footprint). The champion
   rows remain an absolute anchor and a same-day cross-tier reference — not the F3 denominator.

Recommendation (the lane's): run A0b / A1 / A2 / A0 / P0 in one same-day window on the
game-coexistence venue; report A0b-vs-A1 as the F3 number, A0b-vs-A2 as the design-target check, and
state the unreachability explicitly. P1 (the MTP layer) is the operator decision that comes first:
a 5.2 GB fetch (manifest-derived estimate; tools/mtp_fetch.py fetch, pinned rev de4b8e4d43b9, repo
Qwen/Qwen3.8-Flash-Next) + pack (tools/mtp_pack.py --experts q2_0 -> mtp-q2_0.gguf, 0.71 GB;
tools/mtp_rt.py -> <data>/mtp/rt writes experts.bin, dense.bin, dense.txt) + draft_vocab.bin — which is
already in the repo at data/draft_vocab.bin (415 KB), so the P1 fetch is only the MTP block itself.

## Operator decisions pending

D1: the MTP fetch + pack (the hard prerequisite; CPU/disk/network only, no GPU, no prod touch).
D2: the F3 gate rewrite (A0b-vs-A1 as the F3 number; the +10% vs the PIPE champion recorded as
unreachable by construction). **Superseded by the stage-4 window's outcome (2026-12-02):** the gate is
reachable in principle (a1 measures 39.6/36.3 and 35.3/36.5 against the champion's 42.3/35.6; the gate
values 46.5/39.2 sit 16.0% and 7.4% above a1's best per-shape rate), and the windows-2 tuple produced no
decode number at all, so the rewrite is moot for this pin - the honest form is "not measurable on a
stalling windows-2 tuple; the tuple alone sits 7-16% short of the gate". The operator's ruling replaced it:
bench/fault-va/out/stage4-window-record-2026-12-02.md section 10 rules the castagna native A/B a GO
(D-AB) and dispatches the windows-2 stall defect lane (D-DEFECT). D1 was executed before that window
(bench/fault-va/out/mtp-layer-fetch-record-2026-12-02.md @ 65ba091c99).
