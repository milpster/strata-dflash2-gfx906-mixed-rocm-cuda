# review: cold-fill validation window, 2026-11-29

audience: the operator and the fixer lane. scope: the completed window report, its artifacts and the source that
produced the failure. read-only: no boot, no GPU work, no :8009 traffic.
tags: [M] measured in the named artifact, [D] derived by reading it, [S] source, [U] unverified.
sources: bench/fault-va/out/coldfill-2026-11-29.md (7ed518b5f7) and its logs/, records/, configs/, samples/;
logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261129-090449-2182354.log and -helper.log; the engine tree
/mnt/srcds/Strata-wt-helper-ipc at 5d0315b48f (the tree ce71b12b was built from).

## 0. the five answers

| # | question | answer |
|---|---|---|
| 1 | F2 prefill win then decode death | **both real; the death is the capacity error, but not the term the report names.** It is the stager's post-prompt refill asking for the prompt's whole lent set while the 18.15 GiB pin holds the pool. The refused byte state was never printed, so the cause is [D], not [M]. Fix: **evictable pins**, capped at 16.8 GiB |
| 2 | W1 guard | **stopping was right** (W2 was unrunnable once F2 died) **and the guard is mis-specified**: it stops on a metric window>1 must move. W1 also broke the standing 2 GiB boot-cache rule (2,060 MiB), so the leg is not a state-matched pair at all |
| 3 | F1 refutes L2? | **no, L2 holds.** The per-chunk series settles it: hits 11.35 + 15.58 GiB in chunks 1-2, **0 from chunk 3** (C0: 6.42 + 17.07, 0 from chunk 3). The fill buys 3.45 GiB of 344.07 acquired = **1.0 %**. Verdict 2 must be withdrawn |
| 4 | C0 out of band = the O(1) index? | **out of band is [M]; the attribution is [U] and not promotion-ready.** The window build carries >=8 pool commits (5a43e481fa..033f29d948) and there is **no knob for the index** [S], so no leg in this matrix can isolate it. Decode also gained +13.8 %, which a prefill hit-test cannot explain |
| 5 | round 2 | 4 legs, R0..R3 in section 6; R3 conditional |

## 1. F2: what is measured, what is inferred

| fact | value | source |
|---|---|---|
| refusal text | `the engine reported an error: refilling a lent slot failed: No buffer space available` then `400 invalid request` then `the engine stopped unexpectedly (exit code 1)` | [M] serve log :48-52, quoted correctly by the report §4 |
| tokens generated | **0**, 258 s | [M] serve log :49 |
| prefill | 143,888 tok, GPU timeline 217,763 ms, wall 218,054 ms, 9/9 chunks both strands | [M] F2.engine.log :143 |
| error class | `std::errc::no_buffer_space` from `PoolExpertStore::acquire` inside the stager's refill | [M] text is `ec.message()`; [S] generate.cpp:20891-20894 -> 20883 -> 21955-21957 |
| refusal site | the **post-prompt final refill** (`for (const int64_t to : cuts) if (win && !refill(err))`), i.e. the last act of the prompt, before any window or decode step | [D] the message text comes from the `printf("ERR ...")` sites; the only site with the pool diagnostic (generate.cpp:24605-24615) sits on the copy path and **did not print** (0 occurrences on all four legs) [M] |
| pool state at the refusal | **never printed** | [M] `managed pool at the refusal` = 0 in C0/F1/F2/W1 logs, while the string is present in the binary [M] `strings` |

So the report's §4 sentence "the pool is at capacity with every remaining entry either pinned or held by a borrower"
is the right shape of the answer but it is asserted, not measured. Mark it [D] and instrument it (below).

### 1.1 the arithmetic the report never does

| term | bytes | source |
|---|---:|---|
| pool usable | 34,357,071,872 = 32.00 GiB | [M] store line |
| pin (9,493 pairs) | 18.15 GiB | [M] fill line |
| free after the fill, before the request | **13.85 GiB** | [D] |
| prompt path's lent slots, CUDA0 | 4,024 slots = 7.45 GiB | [M] "the prompt path borrows 4024 CUDA0 cache slots" |
| prompt path's lent slots, CUDA1 | 3,752 slots = 7.44 GiB | [M] |
| **boundary peak = pin + lent set** | **33.04 GiB > 32.00** | [D] |

The loans are given back **by** the refill (generate.cpp:20864-20868: "Every participant gives its loan back here"),
so the refill lifts them one part at a time while the pin stays whole. That is why the failure lands on the first
post-prompt refill and never inside prefill: during prefill the cache's own entries are the victims and the loop
succeeds; at the boundary the victims' ranges are still lent, and `lru_.erase(victim)` (cache:157) drops only the
cache's reference. This also corrects two report statements:

- "the fill pinned 18.15 GiB and left 2,048 MiB of slack" [report §4] - 2,048 MiB is the **cap subtraction**, not a
  reservation; 13.85 GiB was actually free [D]. The slack can therefore never be the binding term on this tuple, and
  "the slack floor does not cover the decode refill" is true but does not explain the failure.
- "the decode working set" - the missing term is the **prompt's lent set at the boundary**, 14.9 GiB [M] on this
  tuple, not a decode-side quantity. A decode step routes a few hundred pairs; it is the give-back that is large.

### 1.2 the one fix

**Make the pin evictable, and cap the fill at 16.8 GiB.**

- Evictable: drop the `if (!it->pinned)` skip at cache:145-160 (or demote pins to the LRU tail and evict them only
  after every unpinned entry). The pin then degrades into a re-read under pressure instead of a hard abort - the
  failure mode the pool already handles everywhere else.
- **Second owner warning**: the pin's lease is held twice, by the cache entry (cache:98, :115) and by the store's
  `pinned_` vector (pool_expert_store.cpp:272). Evicting the cache entry alone frees no bytes because the store still
  holds the range. The change must drop `pinned_` too, or the fill should stop keeping `pinned_` and let the cache
  entry be the sole owner.
- Cap, as the rule that would have prevented this window:
  `pin_max = usable - sum(participant lent slots x blob) - ring - blob_max` = 32.00 - 14.89 - 0.31 - 0.003 =
  **16.8 GiB**. F2 pinned 18.15, over by 1.37 GiB. The lent set is a function of the prompt shape, so this cap is
  request-dependent; that is the argument for evictability as the primary guarantee and the cap as its belt.

A sized hard pin is the weaker option: it works only for the prompt shape it was sized against, and this window
shows the overshoot is 8 %, i.e. well inside what a different prompt can move.

## 2. F1: the fill is swept, exactly as L2 predicted

CUDA0 pool hits per chunk, GiB [M] extract-C0/F1:

| leg | c1 | c2 | c3..c9 | total |
|---|---:|---:|---:|---:|
| C0 | 6.42 | 17.07 | 0 | 21.88 |
| F1 (fill, no pin) | 11.35 | 15.58 | **0** | 25.08 |

The 21.88 GiB the control earns is the boot-resident set, not the fill; the fill's marginal contribution is
3.45 GiB out of 344.07 GiB acquired = **1.0 %**, and it is gone by chunk 3 of 9 [D]. F1's +5.0 % read / -7.2 % wall
stay inside the noise the report already declares. So verdict 2 ("a surprise ... the fill is swept to zero hits is
refuted") is an artifact of comparing 9-chunk totals and should read: **the unpinned fill survives one chunk; L2
confirmed; fill without a pin is worth ~1 %**.

## 3. W1: the guard stopped on the wrong quantity, and the leg broke the state rule

- Config delta: STRATA_POOL_READ_WINDOW=8 only [M] configs diff.
- CUDA0 (binding) 342.72 vs 344.07 GiB = -0.39 %; CUDA1 311.12 vs 296.35 = **+4.99 %** [M].
- Boot-start page cache 17,430 vs 15,370 = **2,060 MiB**, i.e. outside the 2 GiB matching rule that the readknob
  window itself enforced ("within 589 MiB, far inside the 2 GiB rule", readknob-2026-11-29.md:73) [M]. W1 and C0 are
  therefore not a state-matched pair and the delta is attributable to neither concurrency nor anything else yet.
- The report's candidate (a) (two threads miss the same pair) is **not testable from this data**: on the binding
  strand the per-chunk miss bytes are byte-identical, and a concurrency duplicate would hit both strands. Candidate
  (b) (boot cache) **cannot produce a read total delta at all** - a warmer cache moves bytes from miss to hit, it does
  not add acquires [D]. Drop (b), keep (a) as a hypothesis and count duplicates at cache:293 instead of guessing.

Re-specification:

1. precondition: boot-start page cache within 2 GiB of the reference leg, else re-run the leg and do not judge it;
2. routing: binding-strand per-chunk miss bytes byte-identical (they are the fingerprint of the same work);
3. non-binding strand: the duplicate-read excess is an **expected cost** with a bound (<= +8 %), reported, not a stop;
4. stop only on: a fault, a refusal, a request that does not complete, or a routing mismatch.

## 4. C0: out of band [M], cause [U], not promotion-ready

366.1 read / 429.58 s / strand 348,976 vs the band 305.7-309.8 / 481.3-558.8 / 418,358 (K0) [M]. The band's spread
is 1.3 %, so this is 2.2x its own noise - a real effect. But:

- the binary is the whole pool series (5a43e481fa, 47a40ae633, 847aeb5828, e68a47a31d, 0fbc2c471f, 5aa565cfe3,
  15e4a8db3e, 023eda0d0f, 033f29d948), not "the O(1) index" [S];
- **there is no index knob** [S] grep STRATA_POOL_* - so no leg can isolate it;
- cold TG moved too: 30.6 vs 26.9, while the four K legs span 25.2-27.5 on one binary [M]. A prefill hit-test does
  not move decode like that;
- the gap is 4 h of machine time (K0 04:19, C0 08:45) [M].

**One isolated rep is required before promotion**: old (87d26778) vs new (ce71b12b), alternating, 2 boots each,
same config, boot cache within 2 GiB, same helper. Promote on >=10 % read AND >=5 % gen reproduced in both boots.
The index itself carries no adverse signal in this window (0 faults, 0 refusals, hits/misses consistent, identical
binding-strand chunk bytes at window 1) - the claim is what is unsupported, not the code.

## 5. claims checked

| claim | verdict |
|---|---|
| 0 faults on all four legs | [M] true (0 "Memory access fault", 0 "GPU hang") |
| 0 copy refusals / 0 "no room to copy expert" | [M] true; F2's failure is the pool acquire, as stated |
| probes byte-identical within a boot | [M] true (C0/W1 4bfca41d 80 chars, F1 42fbcbed 83 chars); F2's probe failed 503, reported |
| "cross-leg byte equality is not achievable on this box" | [U] overstated. The only two probes that differ are C0 vs **F1** - same binary, same config except the fill - while C0 vs W1 differ by a knob and are **identical**. The fill is not observation-neutral on the reply channel, and that is unexplained |
| "CUDA0 read total identical across C0/F1/F2 (344.07)" | [M] true, but the column is hit+miss = **acquired** bytes, not disk reads. The real disk traffic is the miss column: F2 CUDA0 188.85 vs C0 322.19 = **-41.4 %**, CUDA1 168.60 vs 272.21 = -38.1 %. That is the lever's headline and the report buries it |
| F2 "hit 18.02 GiB per chunk, not the predicted 25.9" | [M] the ceiling is the pin itself: 9,493 pairs are each touched ~once per chunk, so 18.02 ~= 18.15. The guess missed the ceiling, not the mechanism - already priced in the impl review |
| F2 has no judge row / no memory block | correct caveat [M] |

## 6. round 2, minimal

| leg | change vs C0 | answers | pass |
|---|---|---|---|
| R0 | none (new binary, fill off, window 1) | same-day control, boot cache within 2 GiB | completes; identical binding-strand chunk bytes to C0 |
| R1 | fill + **evictable** pin, cap 16.8 GiB | liveness, and the hit rate that survives eviction | completes; miss bytes <= 0.75 x R0 |
| R2 | fill + **hard** pin 16.8 GiB | sized vs evictable at one size - the operator's question | completes; miss bytes <= R1's |
| R3 | R1/R2 winner + window 8 | the two levers interact (W2, never run) | completes; non-binding excess <= +8 %; binding identical |

Four boots, R3 conditional. Every leg prints the pool state at any acquire refusal (move generate.cpp:24605-24615
into refill_issue, 20883).

Decision rules, in order: (1) a leg that cannot finish the cold request is not a measurement; (2) judge disk reads
(miss bytes), never hit+miss; (3) keep a pin only if miss bytes fall >=25 % with cold TG flat (<= +/-3 %); (4) the
probe must be identical within the boot and any per-leg probe diff against R0 must be explained before a promotion.

## 7. edits the report needs

1. verdict 2: withdraw the L2 refutation, cite the per-chunk series (§2 here).
2. verdict 5 / §4: mark the mechanism [D] and say the refusal diagnostic did not print.
3. verdict 1: mark the index attribution [U]; the binary carries the whole pool series and has no index knob.
4. §3 table: rename "read GiB" to "acquired GiB" and add a "disk GiB" column (miss).
5. §3: drop boot-cache as a cause of a read-total delta; add the 2,060 MiB state-rule breach to the caveats.
6. §4: replace "decode working set" with "the prompt's lent set at the boundary" and give 14.9 GiB.
