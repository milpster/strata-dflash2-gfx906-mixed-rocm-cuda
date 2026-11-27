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

## The change

- The gen-end anchor (`STRATA_GEN_ANCHOR`'s existing path) is now **on by default** at its own
  gate: `gen_anchor_on_by_default()`; `STRATA_GEN_ANCHOR=0` opts out.  It captures one
  checkpoint at `gen_T` (the verified complete-request boundary) before the park, so the park
  publishes `anchor=gen_T` with its draft pair and the next continuation resumes at the reply's
  end.  The gate (>= 32,768 tokens, disk tier on, `live_ok`, not cancelled, no checkpoint at T,
  the RAM floor) is unchanged; the small-context warm-TG cost that made it opt-in lives below
  the 32,768 gate.
- A `STRATA_TRACE` diagnostic on the resume ladder: when the live state does not extend the
  prompt, it prints the first differing token (or the differing picture), so W2 can read the
  seam's path directly.

## When the fix does not apply (old behaviour)

`STRATA_GEN_ANCHOR=0`; conversations below `STRATA_GEN_ANCHOR_MIN_TOKENS` (32,768); disk tier
off; a cancelled request; `!live_ok`; `prompt_cache=0`; a checkpoint already at T; a refused
`ckpt_ram_room` copy.  None of those adds an anchor, and the resume ladder is unchanged.

## Correctness and parity

No generated token changes: the anchor is a state copy at the length the request already
reached (after `ver.wait_commit` and with `pp_exact`), using the same `checkpoint_save` path
as every periodic checkpoint, and its pair uses the existing `ring_pair_capture`.  A
continuation that does not start with the tokens still falls back to the old checkpoint chain.
There is **no CPU test for the end-of-request anchor**; the runtime parity is the engine's own
`STRATA_CKPT_REREAD` (checkpoint restore vs batched re-read) on the W2 boot, so token-level
parity here is **UNCONFIRMED** until that window.

## Evidence

`build-906/strata` sha `4aa3a7036b7e4b876729e6b3f9c4aaf69072c72b07bf08dd91b87a7262b1abf2`
(from `5beadb6042`); `ninja -C build-906 strata` exit 0; ldd resolves `libhipblas.so.2` and
`libamdhip64.so.6` → `/opt/rocm-6.1.0/lib`, `librocblas.so.4` →
`/home/srcds/rocm-gfx906-xnack/lib`; tests
`conv_cache_test`, `conv_cache_knobs_test`, `slot_history_test`,
`expert_cache_ring_pick_test` all exit 0.  ldd unchanged.
