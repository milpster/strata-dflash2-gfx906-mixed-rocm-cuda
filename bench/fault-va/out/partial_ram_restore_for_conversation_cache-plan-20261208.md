# partial_ram_restore_for_conversation_cache - the plan (PARKED until castagna completes)

Status: PARKED by operator order 2026-12-08 ("ok name the the conv cache plan and park for after castagna").
The implementation does NOT start until the castagna plan (anchor-mount fix -> its oracle review -> the apply window with park-gain 60000 + ram-mib 2048) is complete. The read-only design lane continues in parallel; its brief, payoff model, and implementation plan land in THIS file when it returns. After the castagna plan completes: oracle review of this brief, then the fixer implements in the same worktree (helper-ipc-diet), then a LATER apply window.

The ordered feature: when a conversation's snapshot exceeds the RAM tier, the tier holds the portion that fits (the earliest-token head of the K/V); the restore composes that RAM portion with the disk remainder - a two-source composite restore. Removes today's all-or-nothing ceiling (generate.cpp:15008-15025). Decided context: RAM tier 2048 MiB (rides the castagna window), so this feature extends RAM coverage to oversized conversations; the disk publish (crash insurance) is unchanged.

Sections to be filled by the design lane:
- [ ] The ceiling check's exact location + the prefix-split park semantics
- [ ] Existing partial/staged restore groundwork (if any)
- [ ] The composite-restore algorithm (target+draft pair across the split; p<n / p<=shared respected)
- [ ] The composition with the anchor-mount fix (same mount path; anchor-less cases byte-identical both ways)
- [ ] Risks: RAM budget accounting for partial fills, eviction of partial copies, crash semantics unchanged, VRAM staging
- [ ] The test plan (existing conversation-cache tests + new coverage)
- [ ] The payoff model at the decided 2048 MiB (fraction of each measured conversation's restore served from RAM; RAM-restore wall measurement)