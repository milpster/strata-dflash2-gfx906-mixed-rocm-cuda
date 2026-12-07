# partial_ram_restore_for_conversation_cache - the plan (brief FILED; implementation PARKED until castagna completes)

Status: PARKED by operator order 2026-12-08 ("ok name the the conv cache plan and park for after castagna").
The implementation does NOT start until the castagna plan (anchor-mount fix -> its oracle review -> the apply window with park-gain 60000 + ram-mib 2048, the combined binary) is complete. The design brief landed 2026-12-09 and is filed below in full. Oracle review round 1 (2026-12-09): CHANGES REQUIRED - the design's core CONFIRMED (the restore half exists, is tested and runs in prod; the park half is the missing piece; the anchor fix is committed and composes on the same lattice), with eleven fixes APPLIED IN PLACE this round: the composite rewritten as a whole-session mount at T (the running state from the file's live-state regions, the finish at T, the shared bound); the head image's running state from the H checkpoint's own body; room = min(cache budget, ceiling); disk_on() kept in the gate; the immortal-head inverse drop rule; the find-and-restore-in-place path; the per-stage parts planner; the 6a/6b pass mechanics corrected; the no-draft corrections; the unsourced 80,061 figure withdrawn. Round 2 (2026-12-09): further changes, six items - ALL APPLIED IN PLACE: the tail write keeps its UNCHANGED offset (the round-1 "off - H" form would have shifted the tail down and corrupted every cell above the head - the pool is dense from cell 0); the shared >= T test moved into the PRECHECK (a fallback after the first pool write would be a half-applied T mount); target_prefix = 0 named (the state extent T independent of the K/V keep_from H); the w2 line contents un-swapped (line 148 = generations=3 bytes=4783; line 76 = the generations=2 bytes=3056 cut); the withdrawn 80,061 figure purged from Section 4 too; the payoff DENSITY-QUALIFIED (34-37% @31.7 - the 65,536 head is 19 MiB over budget at the measured density, the real head there is the 49,152 floor; 45-50% @36.8; ~55-62% @40; all modeled); plus the consistency set (the checkpoint-mount phrases dropped, the 1.4 cites fixed, the H <= U condition dropped, the interleaved percentages recomputed, the validation-bound claim marked a hypothesis). Round 3: four small edits, the design itself accepted - applied (the H-below-U case deleted, the 65,536 head density-qualified, the stale lattice rationale reworded, the mount floor de-U'd, the tables cleaned). ROUND 4 (2026-12-09): APPROVED - THE REVIEW IS CLOSED; the design is accepted, internally consistent and matching the code. The implementation stays parked behind castagna; the one open measurement gate (the validate/transfer pass split, step 5) is taken in the apply window.

 After castagna completes: the fixer implements in the same worktree (helper-ipc-diet) per the implementation plan (Section 2), then a LATER apply window.


The ordered feature: when a conversation's snapshot exceeds the RAM tier, the tier holds the portion that fits (the earliest-token head of the K/V); the restore composes that RAM portion with the disk remainder - a two-source composite restore. Removes today's all-or-nothing ceiling (generate.cpp:15008-15025). Decided context: RAM tier 2048 MiB (rides the castagna window), so this feature extends RAM coverage to oversized conversations; the disk publish (crash insurance) is unchanged.

Design-lane checklist (filled 2026-12-09):
- [x] The ceiling check's exact location + the prefix-split park semantics (Section 1.1, 1.3)
- [x] Existing partial/staged restore groundwork (Section 1.2 - the RESTORE side already exists and is tested; the missing half is the PARK side)
- [x] The composite-restore algorithm (Section 1.4; p<n / p<=shared respected)
- [x] The composition with the anchor-mount fix (Section 1.5; anchor-less cases byte-identical both ways)
- [x] Risks: RAM budget accounting, eviction of partial copies, crash semantics, VRAM staging, layer-split, DFlash ring (Section 1.6)
- [x] The test plan (Section 1.6 tables + Section 2 step coverage)
- [x] The payoff model at the decided 2048 MiB (Section 3; 512/4096 reference columns kept)

=====================================================================
THE DESIGN BRIEF (verbatim from the read-only design lane, surplus deepseek 1017, delivered 2026-12-09)
=====================================================================

SECTION 0 - SCOPE AND METHOD

Lane: read-only design. No boots, no GPU work, no writes to either tree, nothing on :8009. Prod untouched.

Method note: the serena MCP server did not answer in this lane (initial_instructions never returned; every call backgrounded and was abandoned), so exploration was done with direct reads, targeted grep and source diffs. All claims below are cited to file:line. Nothing here is measured by me; every number carries the record it came from.

Read-only findings stand on two trees: the main checkout /mnt/srcds/Strata, and the fixer tree /mnt/srcds/Strata-wt-helper-ipc (read only; branch helper-ipc-diet, HEAD f237b1573d - the round-1 review verified the anchor fix is COMMITTED there with a clean tracked tree, git diff empty; an earlier draft of this brief called it an uncommitted working-tree diff, corrected here).


SECTION 1 - THE DESIGN BRIEF

1.1 What happens today (the all-or-nothing shape)

The park path, in order (src/program/generate.cpp):
- 14914-14930: a layer split moves the checkpoint chain apart; the DISK park streams first ("The disk tier streams FIRST ... its outcome never touches the RAM cache's capacity, admission or copies").
- 14930: disk_park(src, cs, dwhy) - the full generation is streamed to the disk tier. It runs whether or not the RAM tier will take the image afterwards.
- 15010: apply_cache_ceiling() - the RAM ceiling frees published parked conversations (generate.cpp:13496-13522) so the incoming snapshot can be admitted.
- 15017-15025: THE CEILING CHECK. cache_ceiling = conversation_cache_ram_mib << 20; if it is positive, the disk tier is on, and the incoming estimate (whole image, all stages, plus DFlash) exceeds it, the park prints "parked to disk only" and returns at 15023 - the host image is never built. The comment at 15011-15016 states the reason (round-5 soak: 15 s / 28 s / 69 s parks at 14k-28k tokens faulting a GiB in and handing it back).
- 15026-15112: make_room() then the physical-RAM admission gate (evict_oldest loop), then 15092 conversation_snapshot_save, then 15112 conversations.put.
- 15138: apply_cache_ceiling() again after the put.

Why it is all-or-nothing, mechanically: the park always captures the whole conversation. conversation_state.cpp:578 takes upto = view.ids.size() for the save, and every K/V layer is saved to that extent (conversation_snapshot.cpp, conversation_kv_save at the same upto). There is no park that builds a shorter image. The ceiling is therefore a boolean gate, not a budget: the only two outcomes are "whole image in RAM" and "no image in RAM".

Budget accounting that already exists and needs no change: ConversationCache::bytes() is capacity-based (conversation_cache.hpp, SavedConversation::bytes / ConversationKv::bytes), put()/make_room()/can_fit() price the incoming image exactly, and the ceiling path frees one entry by index with drop() (conversation_cache.hpp drop(); generate.cpp:13496-13522). A prefix image is still an ordinary SavedConversation with fewer cells, so its bytes are priced by the same code. This is the cheap half of the feature.

1.2 Existing groundwork - the decisive finding (Q2)

The RESTORE side of a partial restore already exists, is tested, and runs in prod today:

| piece | where | what it does |
|---|---|---|
| conversation_kv_restore_prefix | include/strata/core/conversation_snapshot.hpp:36-41; src/core/conversation_snapshot.cpp:478-511 | writes the FIRST `upto` tokens of an image captured at `captured` tokens into the pool: the leading bytes of each part, because cells come first in the identity layout. Image untouched. |
| conversation_snapshot_restore_prefix | src/core/conversation_state.cpp:868-892 | validate, then the prefix for every owned QSA layer and the draft layer. Deliberately restores NO running state: the caller mounts a checkpoint at `upto` (the contract comment lives at conversation_snapshot.hpp:187-189; 882-884 is the bounds error message - round-1 cite fix). Refuses a layer split's stage images (874-878). |
| its prod user | src/program/generate.cpp:19637 | the neighbor-borrow path (a sibling subagent sharing a parked conversation's prefix) restores the donor's K/V prefix while the donor stays parked. |
| byte-equality proof | src/core/conversation_snapshot_test.cpp: refusal 242-245, restore 246-247, equality asserts 252-254 (round-1 cite fix) | "borrowed K/V equals the whole restore's prefix" - prefix restore + checkpoint mount reproduces exactly what a whole restore + rewind produces. |
| VRAM-slot variant | conversation_snapshot.cpp:490-500 | with STRATA_PARK_VRAM_MIB the prefix is the leading bytes of the slot too. |

The DISK side of a prefix-clipped mount LANDED with the anchor fix, COMMITTED on helper-ipc-diet (Section 1.5): DiskBestMatch::selected,
 DiskGeneration::ckpt_prefixes, and disk_prefix_clip(upto, offset, n) which drops every block at or past the mount prefix.

What does NOT exist (searched, not assumed): no partial/staged/split park (conversation_snapshot_save has no shorter-than-view form), no composite or two-source restore (grep for composite / two-source / partial restore across src and include returns only the prefix functions above and their test), no prefix truncation on park, and no notion of a RAM entry that covers only part of a published generation. The missing half of this feature is the PARK side, not the restore side.

Consequence for the plan: the feature is "build a shorter image at park, then compose with the disk mount" - not "invent a partial restore".

1.3 The ceiling-split semantics (the change at generate.cpp:15018)

Replace the boolean gate with a head budget:

  room  = min(cache budget, ram ceiling) - conversations.bytes() - held   (what the tier can add now; round-2 fix: the cache budget and the ram ceiling are SEPARATE caps - see 1.6)

  H     = the deepest checkpoint prefix of THIS conversation whose image bytes <= room
  if H >= 1 : build the image at H (cells [0,H), the chain's checkpoints with prefix <= H) and put() it
  else      : today's early return (parked to disk only), byte-identical to today

Two invariants that make this safe:
(a) H must be a real checkpoint prefix. The running state (GDN/conv state) is a recurrence over the token stream; it cannot be reconstructed at an arbitrary H from the state at T. So the head is only usable at a position the chain already holds a checkpoint for. The 16,384-token prompt cadence plus the gen-end anchors (STRATA_GEN_ANCHOR, generate.cpp:23145-23186) are exactly that lattice. This is why the feature belongs after the anchor fix: the anchor gives a dense, deep set of legal split points.
(b) The head is NOT crash insurance. The disk publish at 14930 is unchanged and stays the only durable copy; a partial RAM image is a warm-start accelerator only. A restart restores from disk exactly as today.

The image's shape: live.ids = tokens[0,H), live's running state = the H CHECKPOINT'S OWN BODY (adopted/moved from the chain - a fixed-size copy, no K/V; NEVER a trimmed view of the state at T: save() sets captured.live.ids = view.ids and captures the state at T BEFORE the K/V extent is chosen, conversation_state.cpp:550/567/578, and validation cannot detect the mismatch - it derives upto from live.ids and checks sizes only, 684-700), kv[j] = leading bytes for H cells, checkpoints = the chain's prefixes <= H, no draft K/V (see 1.6), no dflash_kv. This is a legal SavedConversation for every existing reader except that conversation_snapshot_restore() (whole) must never be called on it - so it needs a marker field, e.g. bool head_only, and restore() refuses it. A head saved without draft K/V must be RESTORED with draft == nullptr: the prod borrow call passes a live draft pointer, and validate rejects a layer-count mismatch (conversation_state.cpp:695) - it fails closed, but the plan states it (round-1 fix).


1.4 The composite-restore algorithm (Q3)

Today's whole restore (conversation_state.cpp:816-830): validate -> sync -> per-layer conversation_kv_restore (whole extent) -> the draft layer -> conversation_checkpoint_restore(image.live). A layer split restores the stage images one by one (generate.cpp:19690-19705), the draft living with the last stage. The disk restore (generate.cpp:14285-14460 + 14640-14760) is a two-pass sink read: manifest precheck, then a validation pass over every region, then the transfer pass writing blocks through the sink (conversation_kv_stream_write is declared at conversation_snapshot.hpp:86; conversation_file.hpp:386-398 is the sink contract - round-1 cite fix), with a per-stage/destination finish whose extent today is U, not T (worktree generate.cpp:15037 - see the composite's step 5).


The composite (only when a partial RAM head exists AND the disk generation is deeper):

  U = the disk lookup's selected prefix (the anchor fix's DiskBestMatch::selected), or T.
  H = the RAM head length. Both H and U are checkpoint prefixes of the same chain.

  the composite case (shared >= T, ANY H < T)  [ROUND-3 FIX: the old "H >= U useful /
    H < U drop the head" case split was the last leftover of the checkpoint-mount design -
    with the whole-T mount U bounds nothing, and a head shallower than the disk's selected
    checkpoint is still a valid, useful prefix of the same conversation (both match the
    prompt, so they agree on [0,H)); dropping it would forfeit the head's whole benefit.
    REWRITTEN PER THE ROUND-1 REVIEW: the composite is a

    WHOLE-SESSION MOUNT AT T, not a checkpoint mount at U plus a tail - the anchor fix
    deliberately does NOT write the file's running state when U < T (worktree
    generate.cpp:15054-15061, early return 15067-15068), so a checkpoint-mount-at-U
    composite would decode from T on U's running state, exactly the failure 1.3(a) guards]
    1  precheck everything (disk manifest, identities, the file's live-state regions at T, K/V
       growth to T, copy-stream readiness) BEFORE any pool write - the existing order at
       14600-14700, which is already the "safe miss before mutation" contract. THE SHARED TEST
       LIVES HERE (round-2 fix): if shared < T, do NOT start the composite at all - keep
       today's mount at U; a fallback chosen after the first pool write would be a
       half-applied T mount. With that, the tail interval below is always [H, T).

    2  quiesce (existing), then restore_prefix(H) from the RAM image -> pools hold [0,H).
    3  disk leg WITHOUT any checkpoint mount, called with target_prefix = 0 (round-2 fix): the
       file's live_state regions carry the running state AT T, and the state extent T is
       INDEPENDENT of the K/V keep_from H - today one U drives both (worktree
       generate.cpp:14700/15023/15037; passing selected would hit the U < T running-state skip
       at 15061). Write the K/V tail with each block's prefix below kv_u(H) SKIPPED and the
       remainder at its UNCHANGED offset, upto = T (round-2 fix: the pool is dense from cell 0
       and conversation_kv_stream_write bounds-checks the offset against the layout at upto,
       conversation_snapshot.cpp:542-559, conversation_snapshot.hpp:34-37 - the earlier
       "off - H" form would shift the tail down and corrupt every cell above the head);
       disk_prefix_skip therefore returns a TAKE-COUNT, not a new offset, mirroring the
       worktree's disk_prefix_clip which keeps the offset unchanged (generate.cpp:15020-15023).

    4  THE SHARED BOUND: eligibility is p <= shared, where shared is where the generation's
       tokens diverge from the prompt (worktree hpp 241-242, 247-250). The shared >= T test
       already ran in the step-1 precheck (round-2 fix), so the tail interval here is always
       [H, T) - writing past shared would put rows in for tokens the prompt does not have.

    5  THE FINISH EXTENT IS T, NOT U: the K/V finish is called with U today (worktree
       generate.cpp:15037; the MTP finish at main 14635) - the composite must finish at T or
       the claimed residency at T is false (round-1 fix).
    6  live.ids = the manifest's tokens, resume = T, from_live = true (the shared >= T test
       already passed in the step-1 precheck). The prompt then needs an empty re-read
       instead of re-reading [U,T).



  [ROUND-3 FIX: the old "case H < U: drop the head" is DELETED - the single composite rule
    above takes ANY H < T; U bounds nothing in the whole-T design.]



  case no disk generation  (RAM only)  [ROUND-1 NOTE: with disk_on() kept in the ceiling gate
    (the step-4 fix), this case is UNREACHABLE - the head is only built when the disk tier is on.
    Stated for completeness.]
    the partial image cannot complete a conversation: it is a head with no tail. Do not take it as a
    mount source. Today's behavior for the same prompt is a full re-read; keep that, and let the park
    replace the head on the next turn.


The mount floor is unchanged and must stay unchanged: a restore must leave at least one token to read. RAM best() requires n < prompt.size() (conversation_cache.hpp conversation_prefix), the disk lookup requires p < n and p <= shared (conversation_disk_cache.hpp:157-173 - round-2 cite fix; and the worktree's eligible() with the same bounds). A composite restore therefore may not mount at T == n;
 H inherits p < n exactly (round-3 fix: U is no longer a mount point in the whole-T design).


Target+draft across the split: of the draft's two pieces, only the DFlash ring is NOT linear in tokens (a bounded physical ring image, dflash_ring.hpp; a "head" of a ring image is meaningless); the MTP draft layer IS linear and prefix-able (round-1 correction of the brief's self-contradiction), but still comes from the disk leg - the RAM head carries no draft bytes. The MTP region needs the same tail treatment as the K/V in the disk leg (worktree generate.cpp:15089-15098; round-1 fix). The ring's horizon must agree with the mounted session
 or the drafter proposes from stale rows. The code already has the precedent and the answer: a rewind the ring cannot serve mounts target-only with a cold drafter (generate.cpp:19858-19880). Recommendation for the composite: the RAM head carries NO draft bytes at all; the draft layer and the ring come from the disk generation in the same read that supplies [H,T), so the ring horizon lands at T as it does today, and the pair is the disk generation's own. This keeps the RAM image simple, keeps the RAM cost down, and needs no ring arithmetic.

1.5 Composition with the in-flight anchor fix (Q4)

The fix in the worktree is a header-level change to the disk lookup plus its consumer in the same file:
- DiskGeneration::ckpt_prefixes - every checkpoint prefix the published manifest holds (filled by scan() and by the park's publish).
- DiskBestMatch{gen, selected}; best() now returns the deepest STRICTLY eligible candidate over {T} u ckpt_prefixes under (a) prompt prefix, (b) p < n, (c) p <= T, (d) p <= shared, (e) pictures below p equal - and explicitly records that a checkpoint's answer does not depend on the anchor/pair scalars.
- disk_prefix_clip(upto, offset, n) - the per-block clip arithmetic, with the comment that a restore's K/V clip is exactly this.
- The consumer: disk_restore gains `target_prefix`, computes U = min(target_prefix, T), requires a manifest checkpoint at U ("A restore to a checkpoint is only possible AT a checkpoint"), and clips every K/V block at U. Critically, the file "is still read and checksummed complete" (worktree src/program/generate.cpp:14643-14647).

How the two compose: without any new mechanism.
- The lattice is shared because H and the disk's candidates are both chain checkpoints (round-3 fix: since round 2 the composite mounts at T, and H comes from the RAM chain's own checkpoints - ckpt_prefixes/selected are the DISK side's candidates, not the head's).

- The anchor fix's clip is the head clip; the composite needs the tail clip (skip below H). Same arithmetic, one more helper (disk_prefix_skip(keep_from, offset, n)) next to disk_prefix_clip.
- No-regression requirement, both ways:
  * anchor fix alone, no RAM head: unchanged - RAM tier takes the whole image when it fits, the disk leg is untouched.
  * partial head alone, anchor fix off or anchor-less generation (a manual session save publishes no checkpoints; ckpt_prefixes is empty): a head is only built when the whole image does NOT fit the tier, so H < T always; without a checkpoint below T the composite simply never activates, and both paths are byte-identical to today (round-1 rewording - the original "H >= T" branch described an impossible image).

  * The ordering rule must be explicit: the RAM whole-image path keeps its priority (parked.tokens > resume, generate.cpp:19362 - round-1 cite fix, 19366 is a comment); the partial head is only consulted when the disk wins, i.e. disk_tokens > parked.tokens (19356-19364). Since a partial head's tokens H are shorter than the disk generation's T, the depth rule already places the disk first. AND the head is NOT reachable through today's paths (round-1 finding): when the disk wins the RAM take is skipped (borrow = false; the take at 19362 requires !disk_wins) and the borrow predicate refuses a head anyway (borrows() requires m.tokens < the deepest checkpoint, conversation_cache.hpp:387-394, and a head's deepest checkpoint equals its live length) - step 7 must add a find-and-restore-in-place branch (conversations.find(serial), the generate.cpp:19635 precedent), not reuse borrows().


1.6 Risks and costs (Q5)

| risk | statement | mitigation |
|---|---|---|
| head must be a checkpoint | the running state is a recurrence; H cannot be arbitrary | H = deepest chain checkpoint <= byte budget; the anchor fix densifies the lattice |
| the checksum contract | the disk read is TWO passes (round-1 correction): pass 1 streams and checksums EVERY region's full bytes into per-region sums AND a global payload hash (conversation_file.cpp:2092-2119, checked at 2155); pass 2 re-streams the same full regions into the sink with NO checksum (2159-2165). Regions are per layer/part over the FULL extent at T (conversation_file.hpp:299-306), so NO K/V region is "wholly below H" - a region-level skip predicate is a no-op | 6a = the write clip PLUS the pass-2 read skip (contract-preserving: all checksums live in pass 1; saves the second read AND the H2D copy - the brief's original 6a saved only the H2D copy because pass 2 reads the bytes before the write lambda drops them). 6b = the pass-1 read skip, the actual disk saving, and it REQUIRES deciding the global checksum's coverage: skip + a new "verified extent" contract, or per-range checksums in the file format - an oracle-reviewed contract change either way |
| payoff may be validation-bound | 13.7 s for ~1.5 GiB is ~110 MiB/s, far below H2D speed - the wall is HYPOTHESIZED to be disk read + checksum rather than the copy (from one measured number; round-2: the hypothesis step 5 tests) |
 do not promise a payoff from a write-side clip alone; the apply window must measure with the DCACHE validate/transfer lines (generate.cpp:13703-13710) |
| budget sharing | the head budget is room = min(the cache budget, the ram ceiling) - conversations.bytes() - held (round-1 fix: ConversationCache enforces --conversation-cache-mib as budget_ in put()/make_room(), conversation_cache.hpp:320-322/436-437, and ram-mib is a SEPARATE cap applied afterwards, generate.cpp:13368-13370/13496-13519 - a ceiling-sized H is refused by put() and lost when cache-mib < ram-mib). Within that budget, N interleaved conversations divide it: 1 -> ~80k tokens of head, 2 -> ~40k each, 4 -> ~20k each | state it in the log line; eviction order is unchanged (drop() walks at() in LRU order) |
| eviction of partial copies | drop_superseded's second rule drops an entry whose whole live state is a prefix of the outgoing conversation (conversation_cache.hpp, outgrew_live; the test is at conversation_cache_test.cpp:778-787). A head-only entry is exactly that shape, so a park of the same conversation would delete the head it is about to rebuild. WORSE (round-1 finding): the ceiling pass's drop test - parked_prefix_tokens(e->live.ids) >= e->live.ids.size(), generate.cpp:13505-13506 - only matches generations whose tokens are a PREFIX of the ids (conversation_disk_cache.cpp:283-292 skips longer generations), and a head's ids are SHORTER than its generation, so it scores 0 and is IMMORTAL: one full head can hold bytes() > ceiling forever, room <= 0, and no other conversation can ever get a head | the inverse rule: a head covered by a published generation of the same conversation IS droppable (step 8) + tests for both rules and the wedge case |
| crash semantics | a partial RAM image is not crash insurance | disk publish unchanged at generate.cpp:14930; nothing in this feature touches it |
| VRAM staging | two writes into the same pools must be ordered; restore_prefix refreshes residency at H, the disk finish refreshes at T | one order: RAM head, disk stream with the file's live state at T, finish at T (round-2: no checkpoint mount exists in the composite) |
| layer split (prod shape) | prod runs --layer-split (e.g. run/port-pair-240k.sh:25), so the image is per-stage stage_images; conversation_snapshot_restore_prefix refuses stage images (conversation_state.cpp:874-878) | the park must build a head per stage (each stage's own prefix extents), and the restore needs a per-stage prefix path. This is real extra work and must be in step 3 of the plan |
| DFlash ring | a ring image has no linear head | carry no draft in the head; take the draft + ring from the disk leg (1.4) |

Existing tests that cover the territory
 (and would cover this):

| test | file:line | relevance |
|---|---|---|
| prefix restore == whole restore's prefix, image untouched | src/core/conversation_snapshot_test.cpp:230-252 | the exact correctness oracle for a head image |
| ceiling walks at()/drop(), refuses pinned and guarded | src/core/conversation_cache_test.cpp:789-833 | the ceiling's accounting and eviction |
| evict_oldest / make_room / can_fit budget rules | src/core/conversation_cache_test.cpp:110-225 | the split's admission math |
| drop_superseded rules | src/core/conversation_cache_test.cpp:778-787 (round-2 cite fix; 466-471 is the borrows test) | the head-eviction risk above |
| disk lookup best()/parked_prefix_tokens | tests/core/conversation_disk_cache_test.cpp:240-310 (205 checks overall) | the candidate list the composite consumes |
| split-stage failure modes | src/core/conversation_split_failure_test.cpp | the per-stage contract |
| validation refusals | src/core/conversation_validation_test.cpp | the "never half-restore" contract |

Build wiring already exists:
 CMakeLists.txt:249-251 (conversation_cache_test) and 294-300 (conversation_disk_cache_test), so `cmake --build` + `ctest -R conversation` covers all of it.

New coverage required: (1) head plan picks the deepest checkpoint <= budget, and refuses when none fits; (2) head park + prefix restore + checkpoint mount == whole park + prefix restore; (3) composite reproduces exactly the same pools as a whole restore BOTH at H >= U and at H < U (round-3 fix: U bounds nothing in the whole-T design - a shallower head is still a valid, useful prefix; reuse the snapshot test's compare pattern); (4) no head (H == T, or none parked) falls back to today's mount (round-3 fix: the old "H < U drops the head" tested the deleted case); (5) head eviction under drop_superseded; (6) a layer split head per stage.


SECTION 2 - IMPLEMENTATION PLAN FOR THE FIXER LANE (parked behind castagna)

Sequencing: does not start until the castagna plan completes (anchor fix -> oracle -> apply window with park-gain 60000 + ram-mib 2048). Branch helper-ipc-diet, worktree /mnt/srcds/Strata-wt-helper-ipc. Every step builds and is test-verifiable on its own; no step may change the default path's bytes.

Step 0 - baseline gate. Record ctest -R conversation green on the tree as it stands. Verify the in-flight anchor fix has landed (DiskBestMatch, ckpt_prefixes, disk_prefix_clip present). Build check: cmake --build; ctest -R 'conversation_(cache|disk_cache|snapshot|validation|split_failure)'.

Step 1 - the head planner (pure host, no device). Add to include/strata/core/conversation_cache.hpp: a function taking the conversation's checkpoint prefixes with their image byte costs and a budget, returning the deepest fitting prefix (0 when none). Unit test in conversation_cache_test.cpp: monotone costs, exact fit, one byte short, empty chain, pinned/budget-zero.

Step 2 - the prefix park (single GPU first). Add a `upto` (head length) parameter to conversation_snapshot_save / conversation_snapshot_bytes / conversation_snapshot_capture_bytes in conversation_state.cpp + header: save at `upto` instead of view.ids.size() (conversation_state.cpp:578), keep only checkpoints with prefix <= upto, write no draft K/V. CRITICAL (round-1 fix): live must be built from the H CHECKPOINT'S OWN BODY (adopt/move; a fixed-size copy, no K/V), never a trimmed view - save() sets captured.live.ids = view.ids and captures the state at T (550, 567) before the K/V extent is chosen (578), and validation cannot see a state-at-T under ids-of-H (it derives upto from live.ids and checks sizes, 684-700). Mark the image head_only; restore it with draft == nullptr. Test: save at H then conversation_snapshot_restore_prefix(H) byte-equals the whole save's prefix (mirror conversation_snapshot_test.cpp:252-254).


Step 3 - the layer-split head. Same for the stage images: each stage's part saved at H with its own extents, and a per-stage prefix restore path (conversation_state.cpp:868-892 currently refuses stage images - extend, do not replace). ROUND-1 FIX: by the time the ceiling gate runs, a layer split has already moved the chain into cs and the view is cs.stage0 / cs.parts[k] (generate.cpp:14918-14924, 14934) - the head planner and the prefix filter operate on the PER-STAGE parts, never on checks. Test in a split fixture.


Step 4 - the ceiling split at the park. Replace generate.cpp:15017-15025 with: compute room = min(the cache budget, the ram ceiling) - conversations.bytes() - held (round-1 fix: budget_ from --conversation-cache-mib is enforced by put()/make_room(), conversation_cache.hpp:320-322/436-437; ram-mib is a separate later cap, generate.cpp:13368-13370/13496-13519 - an H sized to the ceiling alone is refused when cache-mib < ram-mib), H = planner(...) over the per-stage parts, if H == 0 keep today's log line and return true verbatim (byte-identical), else build the head via the step-2 path and put() it. KEEP the disk_on() term in the gate (round-1 fix: without it, over-ceiling parks skip RAM entirely when the disk tier is off - a behavior change, not byte-identical; with it kept, the composite's no-disk-generation case is unreachable). One stderr line naming H, the room, the image MiB and the disk file that covers the tail. Test: the existing ceiling log assertions plus a unit test of the decision function if one is factored out.


Step 5 - measurement gate before the disk side. On a real switch-back, capture the DCACHE validate/transfer split (disk_line, generate.cpp:13703-13710) to learn what fraction of the wall is read+checksum vs write. This decides step 6a vs 6b. Do not implement 6b without this number.

Step 6a - write clip + the pass-2 read skip (contract unchanged; round-1 fix: the brief's original 6a saved only the H2D copy because pass 2 reads the bytes before the write lambda drops them - the real safe win is BOTH). In disk_restore's K/V write lambda (generate.cpp:15011-15026 in the worktree; the earlier 14530-14540 cite was the reservation/publish block), skip each block's prefix below kv_u(H) and write the remainder at its UNCHANGED offset, upto = T (round-2 fix: the pool is dense from cell 0 and conversation_kv_stream_write bounds-checks the offset against the layout at upto, conversation_snapshot.cpp:542-559 - the earlier "off - H" form would shift the tail down and corrupt every cell above the head), with a new disk_prefix_skip(upto=H, offset, n) returning a TAKE-COUNT next to disk_prefix_clip (which keeps the offset, generate.cpp:15020-15023); AND skip the below-H bytes in the pass-2 transfer stream
 (conversation_file.cpp:2159-2165 carries no checksum, so the skip is contract-preserving). The MTP region needs the same tail treatment (worktree generate.cpp:15089-15098). All checksums stay in pass 1, untouched. Build + the composite equivalence test of step 7.


Step 6b - the pass-1 read skip (contract change, needs oracle sign-off; round-1 fix: the original region-level predicate was INOPERATIVE - regions are per layer/part over the full extent at T, conversation_file.hpp:299-306, so no K/V region is wholly below H). The skip must be byte-range-level inside pass 1, and it breaks the global payload hash (conversation_file.cpp:2092-2119, checked at 2155) - the decision it forces: skip + a new "verified extent" contract (the below-H bytes verified only by the RAM copy's provenance), or per-range checksums in the file format. Say which in the restore's log line. This is where the payoff lives if step 5 shows the validate pass dominates.


Step 7 - the composite restore in generate.cpp: a WHOLE-SESSION MOUNT AT T (round-1 fix; the original design's checkpoint-mount-at-U plus resume-at-T would decode from T on U's running state - the anchor fix skips the file's running state whenever U < T, worktree generate.cpp:15054-15061). THE SHARED TEST IS A PRECHECK (round-2 fix): if shared < T, do NOT start the composite at all - keep today's mount at U; a fallback chosen after the first pool write would be a half-applied T mount. When the disk wins and a partial head exists (ANY H < T; round-2 fix: the composite no longer depends on U - the old H <= U condition excluded the legal, better H > U case): restore_prefix(H), then the disk leg WITHOUT the checkpoint mount - the disk call takes target_prefix = 0 (the file's live_state at T; the state extent T is INDEPENDENT of the K/V keep_from H - today one U drives both, worktree generate.cpp:14700/15023/15037; passing selected would hit the U < T running-state skip at 15061), write the K/V tail [H, T) with each block's below-kv_u(H) prefix skipped and the remainder at its UNCHANGED offset (disk_prefix_skip returning a take-count; the pool is dense from cell 0 - round-2 fix: "off - H" would corrupt every cell above the head), and FINISH AT T (the finish extent is U today, worktree generate.cpp:15037 - the composite must pass T or the residency claim at T is a lie); resume = T. REACHABILITY (round-1 fix): the head is NOT reachable through today's paths - the RAM take is skipped when the disk wins (the take at generate.cpp:19362 requires !disk_wins) and borrows() refuses a head (conversation_cache.hpp:387-394) - add a find-and-restore-in-place branch (conversations.find(serial), the generate.cpp:19635 precedent). Test: composite result == whole restore result, byte for byte, on a CPU-only fixture.



Step 8 - bookkeeping. head_only marker in SavedConversation; drop_superseded keeps a head of the conversation being parked; the ceiling's drop() gains the INVERSE rule (round-1 fix: a head covered by a published generation of the same conversation IS droppable - today's test, parked_prefix_tokens(e->live.ids) >= e->live.ids.size() at generate.cpp:13505-13506, only matches generations whose tokens are a prefix of the ids, so a head scores 0 and is IMMORTAL, wedging the tier at room <= 0); the /metrics card gains a head-restore counter. Tests in conversation_cache_test.cpp (both drop rules + the immortality/wedge case).


Step 9 - docs + journal + oracle review, then the LATER apply window measures: the 113.9k restore wall with and without a head, the RAM-restore wall at 2048 MiB, the RAM cost (max_rss, min_avail), and one temp-0 sha equality check on a head-restored continuation.

SECTION 3 - THE PAYOFF MODEL (2048 MiB primary; 512 and 4096 for reference)

Scaling constant. The operator's figure is ~40 tokens per MiB of snapshot (bench/fault-va/out/operator-report-20261207-autonomous-window.md:619). Measured parks bracket it lower: 46,340 tokens -> 1,460 MiB = 31.7 tok/MiB (journal/prod-champion-2026-11-21.md:41); 63,835 -> 1,698 MiB = 37.6 (journal/pool-admission-fix-2026-11-21.md:334); the W2 tier line is at w2-A.engine.log:148 = generations=3, bytes=4783 (round-2 correction: line 76 is the generations=2 bytes=3056 cut - the round-1 parenthetical carried the two lines' contents swapped; the original brief's numbers were right, its line number was not) - the ~36.8 average is MODELED on a per-generation ~58.6k-token assumption the line does not state. The two measured bounds are shown; 36.8 is a model.



Measured walls and rates:
- 58,418-token disk mount: 13,725.6 ms (w2-A.engine.log:178) and 12,154.6 ms (w2-B.engine.log:86 - the other ARM's log, not the same one; round-1 cite fix) -> 0.208-0.235 ms/token, ~110 MiB/s.
- [WITHDRAWN per the round-1 review: the "80,061-token disk mount at 15,609.6 ms" figure has NO source in any log - the only 80,061 hits are prefill timings in a November window. Removed from the model.]

- 144k-token disk mounts: 20.8-21.6 s (operator report line 609) -> 0.145-0.150 ms/token.
- RAM restore: 12,175 tokens in 320-506 ms, 32,175 tokens in ~636 ms (journal/disk-cache-streaming-2026-11-07.md:279) -> ~24-50 tokens/ms, i.e. ~1.6-3.4 s for a 2048 MiB head.

Head length a tier buys (before checkpoint rounding):

| tier | @40 tok/MiB | @36.8 modeled | @31.7 measured | checkpoint-rounded @31.7 (the true floor) |
|---|---|---|---|---|
| 512 MiB | 20,480 | 18,800 | 16,230 | 0 - fits NO 16,384 checkpoint (round-1 correction: the old "worst case" column was computed at 36.8 and EXCEEDED the @31.7 column in every row - impossible for a worst case) |
| 2048 MiB | 81,920 | 75,000 | 65,000 | 49,152 |
| 4096 MiB | 163,840 | 150,700 | 129,800 | 114,688 |

The real lattice is NOT 16,384-aligned: W2 mounted at 58,418 of 58,865 (w2-A.engine.log:178) - the prompt cadence plus the gen-end anchors give irregular but denser split points (round-1 note).


Fraction of each measured conversation's restore served from RAM (bytes, hence wall, share):

| conversation | image @40 tok/MiB | 512 MiB | 2048 MiB | 4096 MiB |
|---|---|---|---|---|
| 29.0k | 725 MiB | 70.6% | 100% (fits whole) | 100% |
| 44.7k | 1,118 MiB | 45.8% | 100% (fits whole) | 100% |
| 46.2k | 1,155 MiB | 44.3% | 100% (fits whole) | 100% |
| 68.4k | 1,710 MiB | 29.9% | 100% (fits whole) | 100% |
| 113.9k | 2,848 MiB | 18.0% | 71.9% (800 MiB stays on disk) | 100% |

Checkpoint-rounded (on a 16,384 modeling grid; round-3 fixes: the real lattice is irregular - see the note above - and the 65,536 head is 36.8-density only): 2048 -> 65,536 (57.5%) at 36.8, or 49,152 (43.2%) at the measured 31.7, for the 113.9k case; 4096 unchanged at 100%; 512 is SCALE-DEPENDENT - at the measured 31.7 tok/MiB it fits no 16,384 checkpoint at all (H = 0), at 36.8 it holds 16,384 tokens = 56.5 / 36.7 / 35.5 / 24.0 / 14.4 % (round-1 correction).



Wall effect (model, proportional to bytes still read from disk):

| case | today | with partial head | saving |
|---|---|---|---|
| 113.9k @2048 | 16.5-22 s (0.145-0.195 ms/token; the 144k measurement scaled down) | [MODELED, round-2 correction, density-qualified] @31.7 tok/MiB the floor column rules out the 65,536 head (2,067 MiB > 2,048) and the head is 49,152 tokens = 43.2% of bytes: disk 56.8% -> 9.4-12.5 s + RAM ~1.0-2.0 s = 10.4-14.6 s | 34-37% @31.7 (head 49,152); 45-50% @36.8 (head 65,536, wall 8.3-12.1 s); ~55-62% @40 (head 81,920) |
| 113.9k @512 | same | disk 82% -> 13.5-18 s + RAM 0.6 s | 1-4 s (only 10-20%) |
| 68.4k and below @2048 | 12-16 s (disk) | not this feature: the whole image already fits the 2048 tier, so today's all-or-nothing serves it (RAM wall ~1.5 s) | n/a to partial |
| 58k @2048 | 12.2-13.7 s measured | fits whole today; RAM ~1.3 s | n/a to partial |

The decision-relevant reading for 2048 MiB:

- Partial restore's only MODELED beneficiary among the five conversations is the 113.9k outlier (no partial restore has ever run - nothing here is measured). The saving is DENSITY-QUALIFIED (round-2 correction: at the measured 31.7 tok/MiB the 65,536-token head is 2,067 MiB - 19 MiB OVER the 2048 tier - so the head there is the 49,152 floor): 34-37% (wall 16.5-22 s -> 10.4-14.6 s) at 31.7; 45-50% (8.3-12.1 s) at 36.8; ~55-62% at 40. The other four are already served at RAM speed by the 2048 tier alone.


- Its broader value is that the wall stops being "conversation size decides everything": any conversation past ~80k tokens keeps a RAM-served head, which matters on this box where the record holds a 228,966-token park (journal/prod-champion-2026-11-21.md:41) and agent conversations grow past 80k routinely.
- The interleaved caveat is not in the table: 2048 MiB is the tier's whole ceiling, so two resident conversations halve each head (~40k tokens, ~36% of a 113.9k restore - round-2 correction, the old figure was computed against ~80k) and four quarter it (~20k, ~18%).
 The operator's working shape (parent plus one subagent) means the realistic head is ~1 GiB, not 2 GiB.
- If step 5 shows the wall is dominated by the validation pass rather than the transfer, then step 6a (write-side clip, contract unchanged) buys little and step 6b (read-side skip, contract change) is what delivers this table. That is the one open measurement in this brief.

SECTION 4 - CITES (file:line)

src/program/generate.cpp:14914-14930 disk park streams first; 15010 apply_cache_ceiling; 15017-15025 the all-or-nothing ceiling check; 15026-15112 make_room, RAM admission, snapshot_save, put; 15138 ceiling again; 13373-13379 the boot line "a snapshot over it parks to disk only"; 13496-13522 apply_cache_ceiling implementation; 13703-13710 DCACHE phase lines; 14120-14260 disk_park (park-gain gate, manifest anchors, publish); 14285-14460 disk_restore precheck/limits; the K/V write lambda at 15011-15026 in the WORKTREE (round-1 cite fix; main 14530 is destination setup); 14643-14747 target_prefix, U = min(selected,T), checkpoint-at-U requirement, "the file is always read and checksummed complete"; the U<T running-state skip at 15054-15061 and the U-extent K/V finish at 15037 (worktree); 19339-19366 the RAM/disk lookup race and the depth rule (the take at 19362); 19633-19649 the neighbor-borrow user (call at 19637); 19690-19705 per-stage restore;
 19858-19880 cold-drafter precedent; 23145-23186 gen-end anchors.

Worktree src/program/generate.cpp:14643-14747 the same functions with target_prefix; 20191-20193 DiskBestMatch consumption.

include/strata/core/conversation_cache.hpp: ConversationCache (bytes, put, make_room, can_fit, drop, evict_oldest, drop_superseded, borrows, borrow-relevant conversation_prefix); SavedConversation::bytes; ConversationCheckpoint::bytes.

include/strata/core/conversation_disk_cache.hpp:157-173 best() today (p < n, p <= shared, never consults anchor/pair; 204-245 is reserve/publish/sidecars - round-1 cite fix); worktree: ckpt_prefixes, DiskBestMatch, disk_images_below_equal, disk_prefix_clip, the eligible bounds at hpp 241-250.


include/strata/core/conversation_snapshot.hpp:36-41 conversation_kv_restore_prefix contract; 188-216 the prefix restore pair; conversation_file.hpp:386-398 SessionRegionSink; 408-420 SessionReadV2Limits; 457-460 session_file_read_v2.

src/core/conversation_state.cpp:525/578 the save's upto = view.ids.size(); 816-830 whole restore order; 868-892 prefix restore (refuses stage images, no running state).

src/core/conversation_snapshot.cpp:478-511 conversation_kv_restore_prefix; 490-500 VRAM-slot variant.

src/core/conversation_snapshot_test.cpp:230-254 the prefix equality oracle (equality asserts 252-254). src/core/conversation_cache_test.cpp:110-225 budget; 778-787 superseded; 789-833 ceiling (466-471 is the borrows test - round-1 cite fix). tests/core/conversation_disk_cache_test.cpp:240-310 lookup; conversation_disk_cache.cpp:283-292 the prefix-match skip behind the immortal-head hazard. conversation_file.cpp:2092-2119 pass-1 checksums + the global payload hash (checked at 2155); 2159-2165 the pass-2 transfer; conversation_file.hpp:299-306 the per-layer/part regions over the full extent. CMakeLists.txt:249-251, 294-300 test wiring.


Measurements (round-2 corrected): w2-A.engine.log:148 (the tier line: generations=3, bytes=4783; line 76 is the generations=2 bytes=3056 cut), w2-A.engine.log:178 (13,725.6 ms @58,418), w2-B.engine.log:86 (12,154.6 ms @58,418); the 80,061 / 15,609.6 ms figure is WITHDRAWN (no source - round-1);
 bench/fault-va/out/operator-report-20261207-autonomous-window.md:609 (12.2-13.7 s @58k, 20.8-21.6 s @144k), :619 (~40 tok/MiB, the ladder); journal/prod-champion-2026-11-21.md:41 (46,340 -> 1,460 MiB, 228,966-token park); journal/pool-admission-fix-2026-11-21.md:334 (63,835 -> 1,698 MiB); journal/disk-cache-streaming-2026-11-07.md:279 (RAM restore 320-506 ms @12,175, ~636 ms @32,175).