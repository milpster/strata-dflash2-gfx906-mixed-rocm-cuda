# Independent verification of the report's numbers — 2026-11-26

Two sets were re-derived from the records rather than read from the report. Both match.

## Short shapes and TTFT (verified by the parent)

From `out/port-ab-20261123/records/W2-{A,B}-sht-*/{arm}-{shape}.json`, claim legs only.

| claim | report | re-derived | match |
|---|---|---|---|
| pp2k A (r1, r2) | 76.05 | 74.20, 77.90 → **76.05** | yes |
| pp2k B | 88.0 (n=1) | 88.00 (r2) | yes |
| pp8k A (r1, r2) | 181.45 | 181.50, 181.40 → **181.45** | yes |
| pp8k B | 206.2 (n=1) | 206.20 | yes |
| ttft3 turn-1 A (`ttft_client_s`) | 20.849 | 20.839, 20.858 → **20.849** | yes |
| ttft3 turn-1 B | 14.601 | 14.601 | yes |
| ttft3 inter-turn A | 6.904 | 6.903, 6.752, 7.101, 6.860 → **6.905** | yes (rounding) |
| ttft3 inter-turn B | 3.577 | 3.426, 3.729 → **3.578** | yes (rounding) |

### The one number that looks like a discrepancy and is not

`B-pp2k` has **two** records: 86.00 and 88.00. Pooling them would give 87.00 and would look like
the report was wrong. It is not: the 86.00 belongs to `W2-B-sht-r1`, the boot the gate discards —
its evidence carries both a restart and an unclean kernel fingerprint:

```
W2-B-sht-r1: boot contains a restart (generation 1, 1 supervisor event(s), 0 engine line(s))
W2-B-sht-r1: kernel journal fingerprint is not clean: amdgpu 0000:09:00.0: ring page1 timeout,
             signaled seq=32746, emitted seq=32748
```

That is why arm B is **n=1** on every short shape, and why the report says so on every row. The
sample rule is not decoration: without it this record would have entered the B mean and quietly
moved it by 1 tok/s.

## Note on method

The first pass of this check pooled the discarded boot, because it read records by glob instead of
by the schedule's sample membership. A verification is only as good as its sample rule, which is
the same failure the harness itself had on 2026-11-24 (a boot that restarted measured a recovering
pair). Checking a claim means re-deriving it **under the contract's own rules**, not just
re-computing an average.
