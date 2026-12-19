Knob-existence finding - TOPK_FIT17 / TOPK_REG are dead keys on the measured arms pin (2026-12-03)

Provenance: parent investigation, read-only. Sources: the pin README, strings probes of the pinned binary,
git grep at the pin build commit, git branch --contains and merge-base --is-ancestor checks. No GPU work, nothing on :8009.

Facts
1. The measured arms pin: run/castagna-ab-pin-20261203-fix1/rpcw-hip/strata, sha256 28c31860..., built from
   helper-ipc-diet @ 321023f602 (the pin README records engine, source commit and build options).
2. strings of the pinned binary contains NO STRATA_GFX906_TOPK_FIT17, NO STRATA_GFX906_TOPK_REG, and no
   GFX906_TOPK string in any form. The complete TOPK env inventory of the binary:
   STRATA_DFLASH2_SERIAL_TOPK, STRATA_DFLASH2_TILED_TOPK, STRATA_LOGPOS_TOPK, STRATA_TOPK_OLD,
   STRATA_TOPK_REG_MIN_BLOCKS, STRATA_TOPK_STREAM.
3. git grep at commit 321023f602: no FIT17 / GFX906_TOPK read site anywhere in src/ or include/; the key
   appears only in bench/ab-v0210/arm*.json configs (dead keys in those configs too, on this pin's binary).
4. The read site was added by upstream commit 53f5d5dfd7 (2026-10-17, gfx906: add opt-in Q2 spreading and
   bounded FIT17 with parity tests), carried on branches mtp-room and upstream-sync only.
   merge-base --is-ancestor 53f5d5dfd7 321023f602 is FALSE: the pin's source never contained the knob.
5. Therefore A1.json's STRATA_GFX906_TOPK_FIT17=1 and STRATA_GFX906_TOPK_REG=2 never reached the engine in
   any of the 14 castagna legs or the DIV-A1 window. Every measured arm diverged WITHOUT the FIT17 path active.
6. Consequence for the oracle-designed next window (one boot, A1 + TOPK_FIT17=0, pass = 21/21 byte-identical
   first-logits): a NO-OP on the measured pin. The staged config configs/A1-fit17off.json (48c262d3af) flips
   a dead key; kept as a record, marked inert here.
7. The top-k selection knobs that DO exist in the pinned binary are the six listed in fact 2; a bisect on
   this pin must use those. A bisect on FIT17 requires a new engine build that includes 53f5d5dfd7 - which
   breaks sha-comparability with the 14 measured legs and every DIV-A1 artifact (different binary).

Decision routing: the window design belongs to the oracle; this finding goes to the same oracle session for
redesign. Comparability rule reminder: any new pin must be named in every report as a different binary.

ADDENDUM (2026-12-03, per oracle-adjudication-binary-confound-2026-12-03.md): EVERY arm in the
castagna window carries the two dead TOPK keys — all 14 legs ran the same fix1 binary
(28c31860, per-record engine_sha256), so no arm's knob comparison is privileged; the keys are
dead window-wide.
