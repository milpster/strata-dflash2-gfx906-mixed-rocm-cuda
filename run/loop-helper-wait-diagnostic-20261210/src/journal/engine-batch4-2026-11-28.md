# Implementation batch 4 (2026-11-28): the gates bundle's code items

Branch `helper-ipc-diet`, worktree `/mnt/srcds/Strata-wt-helper-ipc`, from `c0bfea852b`.
CPU build only; no boot, no GPU, no `:8009`, no push.  Routing:
`bench/fault-va/out/gates-routing-2026-11-28.md`.

| item | commit | gate / default | what landed |
|---|---|---|---|
| 1 | `eb923ac53a` | none (constant + debug path) | `group_cap_rows` T+3*avg → T+4*avg; `STRATA_PREFILL_DUMP_R` writes `{path}.{stage_lb_}` |
| 2 | `74f8623112` | `STRATA_PF_DM_GROUP_F16=1`, default off | Dm sized to one group on the FP16 path; the per-expert run_impl branch refused fail-closed |
| 4 | `74f8623112` | `STRATA_PREFILL_TIMING` | FP16 down launch config printed once per role |
| 3 | `e96dd6e572` | `STRATA_STATE_HASH` | hash lambda + a mount-boundary print at L = resume |

## Round-2 repair (oracle R1-R5)

- **R1:** STRATA_PF_DM_GROUP_F16 is INERT unless the layer-major walk will actually run
  (STRATA_PREFILL_LAYER_MAJOR=1, plus STRATA_LM_HIP=1 on AMD).  The boot prints
  "STRATA_PF_DM_GROUP_F16=1 is ignored: the served per-expert FP16 branch cannot fold; enable layer-major";
  the request-wide refusal now only fires when a fold can run, and its message names the gate that fired.
  The window's B4 arm re-scopes to the layer-major tuple or drops (parent/oracle decision).
- **R2:** Dm has its own dm_cap_rows (T + 4*avg); group_cap_rows (the group-scratch path) is back to
  T + 3*avg, so the constant bump no longer relaxes an unrelated, bit-affecting opt-in.
- **R3:** the layer-major STRATA_PREFILL_DUMP_R site writes {path}.{stage_lb_} too.
- **R4:** tests/prefill/caps_test.cpp covers the two caps at both measured shapes and the F16 gate's
  truth table (env, MMQ path, group scratch, tail scales, layer-major availability).
- **R5:** STATE_HASH now prints at=mount|end so the two lines are distinguishable.
- **F1 (round 3, fixed):** the layer-major walk's group bound is now the arm's own Dm cap, not just
  its G: `Gg = lm_group_bound(G, dm_rows(m.T, n_expert))` caps the group's rows (a hotter group
  becomes more, smaller groups - the sub-ranging the follow-up wanted), an expert that alone passes the
  cap is refused, and both layer-major down sites carry a belt-and-suspenders refusal before they write
  Dm.  The same guard covers STRATA_PF_DM_GROUP=1 on layer-major (latent there).  `caps_test` pins the
  bound, including the W6 bundle's 32,230-row group.

## Pins (current tree)

`group_cap_rows` `prefill.cpp:1736-1746`; `pf_dm_group_f16`/`dm_group_any`/`dm_rows`
`:1772-1802`; DUMP_R `:7209-7218` (per-stage path); per-expert FP16 refusal `:6671-6680`;
FP16 config print `:2331-2341`; hash lambda `generate.cpp:19713-19825`, calls at the RAM
restore `:20162`, the disk restore `:20322` and the request end `:23810`.

## Follow-ups filed (do not implement in this batch)

- **Sub-ranging a hot group** for P4a (reuse `m.sub_first`/`m.sub`, `prefill.cpp:1801+`)
  instead of the heuristic cap: exact, so no corpus can re-refuse.  The cap is still a
  heuristic (a 16-expert group is bounded by min(16T, TK) = 163,840 rows).
- **Converting the run_impl per-expert FP16 branch** to group-relative rows instead of
  refusing it under `STRATA_PF_DM_GROUP_F16`.  The routing names
  `prefill.cpp:8126/:8129` as the "super-chunk FP16 branch"; the source shows that is
  the LAYER-MAJOR walk (off by default on this build).  The served run_impl FP16 branch
  indexes Dm by the chunk-global `m.off[e]` (`:6661`), so the gate refuses it and does
  nothing on that branch until the conversion lands.  This is the one source-vs-routing
  disagreement in the batch.
- `STRATA_PREFILL_DUMP_R_ALL` shares the same two-stage fopen hazard; not changed here.

## Tests

CPU-runnable: `caps_test` covers both caps at the measured shapes and the F16 gate truth
table; the state-hash path is gate-only and needs a runtime window; the config print is
`STRATA_PREFILL_TIMING`-only.
Focused suite (all exit 0 on the batch's binary): `prefill_plan_test`,
`share_rules_test`, `pipeline_chunks_test`, `conv_cache_test`,
`conv_cache_knobs_test`, `slot_history_test`, `expert_cache_ring_pick_test`.

## Runtime requirements

- The cap bump + DUMP_R path: one W6 re-run on the fixed cap, then the FP16 arm.
- The F16 gate: only meaningful where the group-relative FP16 branch runs (layer-major),
  and oracle it with `STRATA_PREFILL_DUMP_R` (now per stage).
- The W2 pair: `STRATA_GEN_ANCHOR=1 STRATA_STATE_HASH=1` and `STRATA_CKPT_REREAD=1`
  with `--adapt-swaps 0`; compare the mount-boundary hash at the same L.

## Addendum (2026-11-28, the combined window's A1.1): the fold's group formation, not the cap check

The combined window's B2 leg (`STRATA_PF_DM_GROUP=1`, dec144k prefill 16) refused at chunk 3:

```
strata prefill: P4a: Dm holds 36864 rows (one expert group's), ...
strata serve: prefill: STRATA_PF_DM_GROUP=1: a group of 39840 rows passes the group-sized Dm's 36864 rows
```

- **Defect (the group FORMATION, not the check):** the chunk-major MMQ walk (src/prefill/prefill.cpp, `compute()`'s
  group tail) forms its groups by **expert count only** — 16 experts per group, no row bound — and only the
  **scratch** arm (`STRATA_PF_GROUP_SCRATCH`) built per-group sub-ranges at its cap. P4a's fold reuses that walk but
  had no sub-ranges, so a skewed group's rows reached Dm directly and the F1 fail-closed check (correctly) refused.
- **Where 39,840 comes from:** 16 experts × 2,490 rows. At T = 16,384 and K = 10 the layer routes 163,840 rows over
  512 experts (avg 320 rows/expert, group avg 5,120); this shape's hottest group holds 16 experts averaging 2,490
  rows. It is **not** a round-up of 36,864 (which is T + 4·avg, 64-aligned) — it is the real skew of the routing at
  that shape, and it is why a bigger constant cannot fix this (it would give back the fold's 654/604-slot gain).
- **Fix:** `group_sub_ranges(bounds, j0, j1, cap)` in include/strata/prefill/caps.hpp — form ranges of a group's
  experts while `bounds[b] - bounds[a] <= cap` — and the walk now uses it whenever `range_cap > 0`, where
  `range_cap = group_cap > 0 ? group_cap : (pf_dm_group() ? dm_cap_rows(T, n_expert) : 0)`. The scratch arm's
  `group_cap` path is unchanged in behaviour (same split rule, now through the shared helper); the fold gains the
  same sub-ranging, so a hot group becomes several ranges, each folded into `m.bo` with `moe_group_add` over its
  absolute slot rows and written at Dm's row 0. With neither arm `range_cap` is 0, no range is formed, and the
  default path is byte-identical.
- **The F1 cap check is untouched.** The check still refuses any range above the cap (and an expert that alone
  passes it, which cannot be split) — its message now names the fold ("an expert of N rows passes the group-sized
  Dm's M rows") or the scratch, by which arm is armed.
- **Bounds table:** `bounds_ints()` sizes the sub-range tables when either arm is on (the fold previously assumed
  only the scratch arm could append); the fold's table overflow now names `STRATA_PF_DM_GROUP=1`.
- **Test:** `tests/prefill/caps_test.cpp` pins the split at the refused shape — a 39,840-row 16-expert group at the
  36,864 cap splits into [0,14) (34,860 rows) and [14,16) (4,980 rows), every range within the cap, the rows covered
  exactly once; a group of 36,800 rows stays whole; one expert over the cap stays alone (the caller refuses); a
  partial last group with a zero-row expert splits correctly; and cap 0 (the default path) never splits.
- **GPU validation:** rides the next window (the B2 leg re-run). Not run here: CPU build and tests only.
