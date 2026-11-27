# P3 + P4 (batch 3): warmer read-ahead and the Dm group fold (2026-11-28)

Branch `helper-ipc-diet`, worktree `/mnt/srcds/Strata-wt-helper-ipc`, from `aa43b8db33`.
CPU build only; no boot, no GPU, no `:8009`, no push.

## Pin check

`bash /tmp/opencode/b3pin/pincheck.sh` does not exist (the cancelled lane left only
`/tmp/opencode/b3pin/out.txt`, a 59-byte "No such file" line), so every pin was re-read by
hand at HEAD `aa43b8db33`.  The plan's numbers were taken at `5f0ddfcd30`; batch 1/2 shifted
`prefill.cpp`:

| plan pin | current line | what |
|---|---|---|
| `prefill.cpp:6176-6190` | `6204-6225` | the routed-only walk's `m.warmer->submit(l + 1)` block |
| `prefill.cpp:4170-4200` | `3993-4095` | the stream-all plan builder / issuer (P3's new block) |
| `prefill.cpp:2154` | `2208` | Dm's carve |
| `prefill.cpp:6459` | `6576` | the down product's `dn.dst` |
| `prefill.cpp:6772` | `6880` | the chunk-wide `moe_combine` |
| `prefill.cpp:2993/3041` | `1823` | the Dm term in `moe_set_bytes` (bytes_needed's counter) |

## P3 — commit `1fda6764d0`

The stream-all plan builder now submits each layer's file-tier experts and the previous
chunk's list for l+1 to the warmer while the issuer copies — the same one-layer look-ahead
the routed-only walk has.  Gate: `m.warmer` exists only with `STRATA_PREFILL_WARM=1`
(opt-in); unset, the block is skipped and the streamed walk is byte-identical.  The card's
"a read-ahead window can hold a 30 GB chunk" stays UNCONFIRMED (W7 prices it).

## P4a — commit `cc4b89c7c3`

`STRATA_PF_DM_GROUP=1` (opt-in) sizes `Dm` for one expert group (`group_cap_rows`, the
GU/H rule: ~1.5 GB less at T = 16,384) and folds each group into `m.bo` as its down
product lands: `moe_shared_init` once per layer, then `moe_group_add` after every group's
down (one thread per (token, column), no races, k order within the group); the chunk-wide
`moe_combine` is not run.  `carve` and `moe_set_bytes` use the same `dm_rows()`, so the
loan's accounting and the allocation agree.

Static refusals: the FP16/WMMA path, `STRATA_MMQ_DIRECT`, the fused path, group scratch and
tail scales.  Per-chunk refusals: the peer GPU, the prompt helper and the CPU share (they
write Dm at absolute rows).  A refusal fails the request with a message; no layout is mixed.

Default (env unset): Dm is T*K rows, no new kernel is called, byte-identical to the last
release.  The bits change on the opt-in path (group order, not `moe_combine`'s k order), as
the card says; W6 checks it with `STRATA_PREFILL_DUMP_R`.  Layer-major already used one
group's rows of Dm and is unaffected by the smaller buffer.

P4b (tap planes), P4c (Xs/Hh — gated on P2a's per-layer print, W1) and P4d/P4e (planner,
refill; depend on the loan line) are not in this batch.

## Evidence

`build-906/strata` sha `31e49f37a9…` (batch 2) → `8e0b19fcff…` (P3) → `90dfebfbb9…` (P4a);
`ninja -C build-906 strata` exit 0 after each.  Tests: `prefill_plan_test`, `share_rules_test`,
`pipeline_chunks_test`, `conv_cache_knobs_test` exit 0.  `prefill_mmq_scatter_test` and
`shared_expert_parity` need a ROCm device ("no ROCm-capable device is detected") and were
SKIPPED by the no-GPU rule.  ldd unchanged.
