# P1: resume the continuation at the reply's end (2026-11-28)

Branch `helper-ipc-diet`, worktree `/mnt/srcds/Strata-wt-helper-ipc`, from `fa817a8112`.
CPU build only; no boot, no GPU, no `:8009`, no push.

## The mechanism, from the seam's own engine log

The practical leg's first request parks to disk (RAM ceiling 512 MiB) and its park line reads
`disk park streamed 239906 tokens ... anchor=239388 pair=239388`: the conversation is 239,906
tokens (239,393 prompt + 513 reply), but the file's anchor is the deepest **prompt-path**
checkpoint.  Checkpoints land at the 16k cadence and the boundary kinds, never on generated
tokens, so the continuation's restore stops at 239,388 and re-reads the reply (the measured
`239,388 reused + 535 read`).  This is the card's second option, not "keep the live list":
the seam is a disk park, so the published anchor is the lever.

## The change (opt-in until W2)

- The gen-end anchor (`STRATA_GEN_ANCHOR`) stays **opt-in**: `gen_anchor_on` is OFF for unset,
  empty, `0` and garbage; only a truthy value turns it on.  The default flip happens ONLY after
  the W2 parity + `STATE_HASH` window passes - a separate change, recorded here.
- The anchor's length is the **verifier's committed frontier** (`gen_committed`, set where a
  finished request swaps `consumed` into `live`), not a sampled-but-unfed token: the capture is
  refused (`gen_T_committed`) when the two differ.
- A `STRATA_TRACE` diagnostic on the resume ladder: when the live state does not extend the
  prompt, it prints the first differing token (or the differing picture), so W2 reads the seam.
- The anchor's RAM gate is `may_evict=false`: a refused anchor is harmless, an evicted parked
  conversation is a cache-policy change on the serve path.

## Where STRATA_GEN_ANCHOR=1 must be set for W2

The W2 boots are generated: `bench/fault-va/w2_finish.sh` -> `bench/ab-v0210/rpcprof/port_ab_boot.sh`
from a frozen plan/manifest (the env is not a shell default).  The diag path's only override hook
is `diag_boot.sh --set-env`, whose allowlist is `bench/fault-va/diag_boot.sh:118`
(`SETENV_ALLOWED`) and does not contain `STRATA_GEN_ANCHOR`.  The parent must therefore add
`STRATA_GEN_ANCHOR=1` either to the W2 boot's plan/manifest env (the generated
`PORT_AB_PLAN`) or to that allowlist before the leg; this repo change deliberately does not
touch the harness.

## The code-derived expected reuse (R2)

`gen_T = gen_committed = live.size()` after the swap, i.e. the committed frontier - the same
239,906 tokens the park writes.  The plan's A/B expects `reused 239,903 + ~20` (3 lower); the
3-token difference is exactly what the W2 judge line distinguishes.  The anchor is refused if
`gen_committed` is not the selected length, so a wrong L cannot be published.

## When the fix does not apply (old behaviour)

`STRATA_GEN_ANCHOR` unset/empty/0/garbage; conversations below `STRATA_GEN_ANCHOR_MIN_TOKENS`
(32,768); disk tier off; a cancelled request; `!live_ok`; `prompt_cache=0`; a checkpoint already
at T; a refused `ckpt_ram_room` copy (no eviction); a length that is not the committed frontier.
None of those adds an anchor, and the resume ladder is unchanged.

## Correctness and parity

No generated token changes: the anchor is a state copy at the committed length, using the same
`checkpoint_save` path as every periodic checkpoint and the existing `ring_pair_capture`.  A
continuation that does not start with the tokens still falls back to the old checkpoint chain.
There is **no CPU test for the end-of-request anchor**; the token-level runtime parity is the
engine's `STRATA_CKPT_REREAD` (checkpoint restore vs batched re-read) plus `STATE_HASH` on the
W2 boot, so parity is **UNCONFIRMED** until that window.  `conv_cache_knobs_test` covers the
knob matrix (unset/empty/0/1/garbage) and the gate's terms with the default OFF.

## Evidence

`build-906/strata` sha `31e49f37a9809e11112c2ddb6b274d9fe61735d307249469d5394239ad150ded`
(from `4aa3a7036b`); `ninja -C build-906 strata` exit 0; tests
`conv_cache_test`, `conv_cache_knobs_test`, `slot_history_test`,
`expert_cache_ring_pick_test` all exit 0.  ldd unchanged.
