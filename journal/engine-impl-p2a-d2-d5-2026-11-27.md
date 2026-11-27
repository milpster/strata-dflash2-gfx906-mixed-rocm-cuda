# Engine batch: P2a counters, D2 ring, D5 stream (2026-11-27)

Branch `helper-ipc-diet`, worktree `/mnt/srcds/Strata-wt-helper-ipc`, from `5f0ddfcd30`.
No boot, no GPU work, prod `:8009` untouched. Builds CPU only (`ninja -C build-906 strata`).

| commit | item |
|---|---|
| `483f0d05a1` | P2a: per-product MMQ counters + `bytes_streamed` |
| `eed70101f9` | D2: explicit `STRATA_PREFILL_RING` below `stream_all_min()` |
| `9aa6bf0abb` | D5: selectable stream in `fill_slot_queued` |

**P2a output shape** (only with `STRATA_PREFILL_TIMING=1`):

```
strata prefill mmq config: group 16 experts | gate/up type T 1280 x 2560, ld_dst 1280, 10 row-tiles | down type T 2560 x 640, ld_dst 2560, 20 row-tiles | N of 48 layers (layer L's types)
strata prefill timing: chunk C MMQ groups gate/up G down G | sum(maxr) gate/up R down R | sum(ngx) gate/up X down X | experts B blobs N (M MiB) this chunk
```

`bytes_streamed` accumulates on every expert H2D path: the **threaded issuer** (the default; its two
copy sites add to `iss_bytes`, which the join adds to `stats_.bytes_streamed`), the **inline fallback**
`issue_until` (`STRATA_PREFILL_ISSUER=0`), the **staged walk** and **layer-major**. All of those
`bytes_streamed` additions run **unconditionally** (no print and no stream change; they are not
`pt.on`-guarded). Only the per-product MMQ counter increments and every new `fprintf` are under
`pt.on` / `STRATA_PREFILL_TIMING`.
The helper's cache share is already printed per request by `generate.cpp:24175`
(`prefill helper source: N blobs / M MiB`), so no second accumulator was added.

**Limits.** The counters cover the batched walk's local MMQ launches (both the
group-scratch and whole-group branches). A layer split is **not** a gap: both stages
run the same `run_impl` at `:6423/:6439/:6478/:6496`, so W1's 0-29 / 30-47 shape hits
the counters on both stages and each prints its own chunk line - the falsification is
armed for W1. The genuinely uncounted paths are `PeerPrefill`'s expert share
(`src/prefill/prefill.cpp:6022`, `:6101`) and layer-major's maxr/ngx (`:8051`, `:8059`;
layer-major does add `bytes_streamed`). D5 adds the parameter only; the hit-admit call
site still uses `fill_slot` (P6c's reviewed switch).

**Evidence.** `build-906/strata` sha `20b86c871d…` → `5beadb6042…`; ldd resolves
`libhipblas.so.2`/`libamdhip64.so.6` → `/opt/rocm-6.1.0/lib`, `librocblas.so.4` →
`/home/srcds/rocm-gfx906-xnack/lib`. Tests: `expert_cache_ring_pick_test`,
`prefill_plan_test`, `share_rules_test`, `pipeline_chunks_test` all exit 0.
