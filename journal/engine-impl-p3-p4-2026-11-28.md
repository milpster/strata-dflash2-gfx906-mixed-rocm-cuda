# P3 + P4 (batch 3): warmer read-ahead and the Dm group fold (2026-11-28)

Branch `helper-ipc-diet`, worktree `/mnt/srcds/Strata-wt-helper-ipc`, from `aa43b8db33`.
CPU build only; no boot, no GPU, no `:8009`, no push.

## Pin check

`bash /tmp/opencode/b3pin/pincheck.sh` does not exist (the cancelled lane left only
`/tmp/opencode/b3pin/out.txt`, a 59-byte "No such file" line), so every pin was re-read by
hand at HEAD `aa43b8db33`.  The plan's numbers were taken at `5f0ddfcd30`; batch 1/2 shifted
`prefill.cpp`:

Re-read a second time after the batch-3 repair (F1/F3 edits), on the tree this commit
contains; the base commit is `cc4b89c7c3` plus this repair:

| plan pin | line on this tree | what |
|---|---|---|
| `prefill.cpp:6176-6190` | `6279-6297` | the routed-only walk's `m.warmer->submit(l + 1)` block |
| `prefill.cpp:4170-4200` | `4100-4121` | P3's new submit block in the stream-all plan builder |
| `prefill.cpp:2154` | `2211` | Dm's carve (`dm_rows`) |
| `prefill.cpp:6459` | `6586` | the down product's `dn.dst` (group-relative under P4a) |
| `prefill.cpp:6772` | `6903/6905/6907` | `moe_combine_peer16` / `moe_combine_peer` / `moe_combine` |
| `prefill.cpp:2993/3041` | `1826` | the Dm term in `moe_set_bytes` (bytes_needed's counter) |
| — (new) | `6574-6580` | P4a's fail-closed group-rows check (F1) |
| — (new) | `3764-3771` | P4a's per-chunk refusal (peer/helper/CPU share/STRATA_MMQ_WS) |

## P3 — commit `1fda6764d0`

The stream-all plan builder now submits each layer's file-tier experts and the previous
chunk's list for l+1 to the warmer while the issuer copies — the same one-layer look-ahead
the routed-only walk has.  Gate: `m.warmer` exists only with `STRATA_PREFILL_WARM=1`
(opt-in); unset, the block is skipped, the expert list is not built, and the streamed walk is
output-identical.  The card's
"a read-ahead window can hold a 30 GB chunk" stays UNCONFIRMED (W7 prices it).

## P4a — commit `cc4b89c7c3`

`STRATA_PF_DM_GROUP=1` (opt-in) sizes `Dm` for one expert group (`group_cap_rows`, the
GU/H rule: ~1.5 GB less at T = 16,384) and folds each group into `m.bo` as its down
product lands: `moe_shared_init` once per layer, then `moe_group_add` after every group's
down (one thread per (token, column), no races, k order within the group); the chunk-wide
`moe_combine` is not run.  `carve` and `moe_set_bytes` use the same `dm_rows()`, so the
loan's accounting and the allocation agree.  A group whose rows pass `dm_rows()` is refused
before the down product (F1, `prefill.cpp:6574-6580`), the same fail-closed rule the
group-scratch path has.

Static refusals: the FP16/WMMA path, `STRATA_MMQ_DIRECT`, the fused path, group scratch and
tail scales.  Per-chunk refusals: the peer GPU, the prompt helper, the CPU share and
`STRATA_MMQ_WS` (`ws::mode() != 0`) — they all write Dm at absolute/chunk rows (the
weight-stationary path's `wl.dm = m.Dm`, `wl.rows = T*K`, is a CUDA-only path, dead on gfx906).  A
refusal fails the request with a message; no layout is mixed.

Default (env unset): Dm is T*K rows, no new kernel is called, byte-identical to the last
release.  The bits change on the opt-in path (group order, not `moe_combine`'s k order), as
the card says; W6 checks it with `STRATA_PREFILL_DUMP_R`.  Layer-major already used one
group's rows of Dm and is unaffected by the smaller buffer.

P4b (tap planes), P4c (Xs/Hh — gated on P2a's per-layer print, W1) and P4d/P4e (planner,
refill; depend on the loan line) are not in this batch.

### W6 readiness (F2): the validated tuple is refused

The deployed/validated serve config has `STRATA_PREFILL_HELPER=1` and
`STRATA_PREFILL_CPU_SHARE=auto`, and both write Dm at absolute rows, so P4a's per-chunk
refusal (`prefill.cpp:3764-3767`) fails **every** chunk on that tuple — W6 as planned would
measure nothing.  The fold is not extended to those writers in this repair.  W6 must run a
named config variant with `STRATA_PREFILL_HELPER=0` and `STRATA_PREFILL_CPU_SHARE=0`;
that is a **different serving shape than prod's**, so the P4a numbers are not prod-comparable.
This is a decision for the parent/operator: measure P4a on the variant, or fund extending the
fold to the helper/CPU-share writers.


## Evidence

`build-906/strata` sha `31e49f37a9…` (batch 2) → `8e0b19fcff…` (P3) → `90dfebfbb9…` (P4a) →
`4ee94e32fd…` (batch-3 repair);
`ninja -C build-906 strata` exit 0 after each.  Tests: `prefill_plan_test`, `share_rules_test`,
`pipeline_chunks_test`, `conv_cache_knobs_test` exit 0.  `prefill_mmq_scatter_test` and
`shared_expert_parity` need a ROCm device ("no ROCm-capable device is detected") and were
SKIPPED by the no-GPU rule.  ldd unchanged.
