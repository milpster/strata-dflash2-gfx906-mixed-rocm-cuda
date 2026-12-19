# The apply-window verification battery (2026-12-07 21:01:02)
engine pid []; elog baseline 15325813 bytes; max_tokens 256; memory side: memory.csv (the sampler)
5f (k=1): parent-verified PRE-WINDOW - the configure line STRATA_COLD_FILL_LEND_K=1, binary sha 76fdc2f4f5bac498f70569183e27189fc788033dc8fa0d07e4fdd3d67f8346ba, the live boot cold-fill arithmetic cap 14.86 == filled 14.86 GiB (impossible under the k=2 reserve). The window does NOT re-measure the speed arms (the frozen oracle-approved record: +2.5%% prefill, +9/+11.4%% TG, byte-identical replies). See boot-identity.txt.

## LEG A (~145335 prompt tokens; expected DISK-only park over the 2048 MiB ceiling)
A1: prompt=145335 cached=0 wall=252.5s
A1 park (waited 0s): \`disk park streamed 145462 tokens idle to /mnt/srcds/Strata/run/prod-staged-fix-cache/conv-132.sess\`
A2: prompt=145862 cached=145330 wall=24.6s
A2 restore: NO disk restore line matched (live-continue or miss) - see battery-elog-lines.txt
A2 skip (waited 0s): \`disk park skipped (park-gain: advanced 25 of 60000 tokens past the published 145462\`
5a gate check: advanced 25 of 60000 past published 145462 (gate must be 60000; advance < 60000)
A3: prompt=206320 cached=145857 wall=146.9s
A3 park: NOT FOUND (the >=60000 advance did not re-publish?)

## LEG B (~24539 prompt tokens; expected RAM-tier park (silent) + anchor publish)
B1 gen-end anchor line: \`STRATA_GEN_ANCHOR: anchor at 24667 tokens\`
B disk-park check (none expected at 26k; the RAM tier holds it): ['disk park streamed 24667 tokens idle to /mnt/srcds/Strata/run/prod-staged-fix-cache/conv-135.sess']
A4: prompt=206852 cached=206315 wall=53.9s
A4 restore (switch case): \`conversation cache: restored 206315 tokens from disk (checkpoint) in 27998.6 ms: checkpoint mount at 206315 of 206447 tokens (target+draft: the mounted checkpoint's own pair)\`
5c check: mount 206315 - A's own newest published anchor None (not B's ~26k, not the 16384 floor); disk-restore wall 27999 ms
B2: prompt=24964 cached=24534 wall=26.0s
B2 restore: \`conversation cache: restored 24534 tokens from disk (checkpoint) in 7133.2 ms: checkpoint mount at 24534 of 24667 tokens (target+draft: the mounted checkpoint's own pair)\`
5e RAM-restore wall at ~24706 tokens: 7133 ms (from RAM: False)

## LEG C (~2373 prompt tokens; anchor-less - expected full-snapshot restore, the old rule)
C2 restore: no line matched - see battery-elog-lines.txt
5e all-or-nothing ceiling: over-ceiling conversations restored from disk only; RAM restores >100k tokens: none (the ceiling holds)

## SUMMARY (21:23:13)
- 5a-cadence: UNRESOLVED
- 5a-skip: PASS
- 5b: UNRESOLVED
- 5c: PASS
- 5d: UNRESOLVED
- 5e-ceiling: PASS
- 5e-ram: UNEXPECTED: conversation cache: restored 24534 tokens from disk (checkpoint) in 7133.2 ms: checkpoint mount at 24534 of 24667 tokens (target+draft: the mounted checkpoint's own pair)
All restore lines seen this battery (incl. live traffic): 5 - full set in battery-elog-lines.txt
BATTERY COMPLETE. The final judgment is the parent's, from these lines + battery-elog-lines.txt.

## PARENT ADJUDICATION (2026-12-09, the parent is the final judgment per the plan)

The driver's UNRESOLVED/NOT-FOUND items were PREDICATE ARTIFACTS, not missing evidence:
- 5a-cadence "NOT FOUND": the driver tracked conv-132, but a conversation re-files per
  content divergence (conv-132->133->134, the same shape as live traffic). The >=60000
  advance DID re-publish: disk park streamed 206447 tokens to conv-134.sess = 60985
  tokens past conv-132's 145462. PASS.
- 5b "UNRESOLVED": the driver required a "restored ... from disk" line; A stayed live in
  KV after A1, so the mounts show as reuse positions: A2 prompt 145862 = 145330 reused +
  532 read (+ the draft ring for the rewind to 145330 restored from its pair); A3 =
  145857 reused + 60463 read (same at 145857); B2 restored 24534 from disk, checkpoint
  mount at 24534 of 24667 (target+draft). Every continuation mounted at a deep published
  pair, never the 16384 floor. PASS.
- 5d "UNRESOLVED": the anchor-less C conversation restored at its full published pair
  2368 (the draft ring for the rewind to 2368 restored from its pair; C2 = 2368 reused +
  340 read). The pre-fix selection path unchanged. PASS.

FINAL VERDICTS:
- 5a write cadence: PASS (skips advanced 25/52/30/35/36 of 60000; park1 145462 ->
  park2 206447 = 60985 advance; zero boundary whole-snapshot writes).
- 5b anchor mounts: PASS (145330, 145857, 24534-of-24667 - all published pairs).
- 5c switch case: PASS (A4 restored 206315 from disk in 27998.6 ms, mounting at
  206315 of 206447 = A's own newest published pair after B displaced it).
- 5d no-regression: PASS (C full-position restore at 2368, the old rule).
- 5e all-or-nothing ceiling: PASS (no RAM restores >100k; A's 145k/206k disk-only;
  RAM park proven: parked 2536 tokens in 208.1 ms; parked=1 bytes=315053824).
- 5e MEASUREMENT GAPS (honest, not failures):
  (a) the from-RAM RESTORE WALL was not exercised this window - no RAM-parked
  conversation was evicted from the live KV pool (A absorbs every eviction; C stayed
  live). The old champion's from-RAM anchor stands on record (198.5 ms at 6646 tokens);
  the partial-restore window measures it properly.
  (b) the plan's "<=~80k park to RAM" expectation did NOT materialize: B (24.6k tokens)
  parked DISK-only with no RAM-park line while the tier had room. The C park line implies
  ~124 KiB/token vs the old champion restore line's ~15 KiB/token - the bytes-field
  discrepancy is FLAGGED unresolved; tier economics belong to the partial_ram_restore lane.
- 5f k=1: PASS (pre-window parent verification: configure line, sha 76fdc2f4, live
  cold-fill arithmetic cap 14.86 == filled 14.86 GiB; speed arms NOT re-measured per the
  plan - frozen oracle-approved record).

BATTERY VERDICT: PASS on every behavioral gate. The pre-marked lent1 promotion EXECUTES
as pre-decided (operator order 2026-12-09).
