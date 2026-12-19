# Review: quality-gate window 2026-11-29 (P0/P1/P2 on the promoted prod)

Audit of \`bench/fault-va/out/quality-gates-2026-11-29.md\` (ca10b69325) and
\`bench/fault-va/out/quality-gates-20261129/\`. Records and source only: no GPU work, no \`:8009\` traffic, no
boots. Audit helper: \`bench/fault-va/out/review-tg-ab/gate_audit.py\`.
Tags: [M] measured, [D] derived, [S] source/config, [U] unknown.

## 0. Verdicts

| # | check | verdict |
|---|---|---|
| 1 | byte-identity chain | **HOLDS [M].** I re-ran the chain independently: the five files (P0/P1/P2 + BISECT-v0236 + NIGHT-v0238) are one digest, \`d6d875bc966199a2\`, 5,263,820 B; every row's scored token equals the ids file's next token (4995/4995, 0 mismatch, all four files); the TSV is opened by the **engine** (\`generate.cpp:20201\`, \`fopen(...,"ab")\`) after \`quant_quality.py:129\` unlinks it, and \`quant_quality.py\` never writes the TSV. **No copy/cache path exists** - I read the whole file. The parsimonious read is (a) pinned numerics, not (b): the reference was produced on **this box, this pack, this ids file, this exact 48-argument command line** (see 1.2), so identity is the same computation, not a shared artifact |
| 2 | band placement | **HONEST but thin [M]/[S].** It is honest that the band has zero spread and says the gate cannot resolve below logpos precision; it understates the band (23 archived runs share the digest, not 4) and it does not say what would resolve below-precision change, nor does its reason for having no control hold (see 2.2). The resolution is also coarser than stated for KL/PPL, not just for the target logp |
| 3 | sha leg probe defect | **FIX IS A FALLBACK, NOT A UNION [M] - flag.** The fixed probe hashes **\`content\` OR \`reasoning_content\`, never both**. In three of the four probes \`content\` was empty, so the hash is the **thinking text truncated at 32 tokens** (80/71/68 chars, all inside the reasoning); in the fourth (arith) the hash is the **answer only** (13 chars) and the 54 chars of thinking are dropped. The claims are true as stated but the scope is not: the leg compares 32-token thinking prefixes, not replies |
| 4 | regime completeness | **COVERED with four gaps [S].** ppl, KLD, temp-0 sha and the historical comparison are all there and reproducible. Gaps: KLD is a **top-64 approximation** (never said), no full-vocabulary KL (the \`prompt\`/\`pcompare\` path exists and was not run), the promotion's **1-in-8 divergence is neither cleared nor quantified**, and gate B's wording understates what P2 switches off |
| 5 | commit hygiene | **ACCEPTABLE [M].** The 16 MB of TSVs are gitignored, byte-identical to the **tracked** \`bench/ab-v0210/quality/out/BISECT-v0236.tsv\` (same digest, verified against the committed blob: the file is unmodified in git), and the report records the digest. The 31 committed artifacts are the ones that carry provenance (stderr with the cold-fill line, seg.json with args, identity, boots, configs). Nothing needed is missing |

**Hand it to the operator: yes, as-is.** The gate result is sound and the identity claim survives independent
re-derivation. Three documentary additions are owed (section 5) and one of them - the sha leg's actual scope - changes
what the temp-0 result can be cited for, not whether it holds.

## 1. The identity chain, link by link

### 1.1 What I re-derived myself (not read from the report)

| link | result |
|---|---|
| digests | P0/P1/P2 = BISECT-v0236 = NIGHT-v0238 = \`d6d875bc966199a2f080bd27...\`, 5,263,820 B [M] |
| file is a function of the input | for every segment, row *j*'s target id == ids[*j*+1]; **4995 rows, 0 mismatch**, in all four files (\`gate_audit.py\`) [M] |
| the reference predates tonight | \`BISECT-v0236.tsv\` is tracked, unmodified in \`git status\`, committed 2026-11-16 (fe86926a45 / e8d0485700), mtime 2026-11-16 20:25 [M] |
| the reference ran this box and this pack | its \`.seg.json\`: \`--pack /mnt/srcds/ai/iq3xxs-ud\`, the same native/dense GGUF, \`--expert-cache 1 slots\`, and **48 effective args identical to tonight's P1 modulo the wrapper path** (difflib: one line differs) [M] |
| five binaries, not one | 36ecbe98 (v0233, Nov 15), 8ecccf88 (v0236p0, Nov 16), b0ec0109 (v0238p0, Nov 16), 87d26778 (Nov 28), 6bb8a506 (Nov 29) - all \`engine=0.1.57\`, all producing the same digest [M] |
| no writer but the engine | \`grep STRATA_LOGPOS src include\`: one \`fopen\`, in \`generate.cpp:20201\`; row text built in \`verify.cpp:3873-3925\` from a live \`cudaMemcpy\` of \`head_logits_\` [M] |
| the harness does not read a reference | \`quant_quality.py:122-190\`: \`out.unlink()\`, \`env["STRATA_LOGPOS"]=out\`, one \`Popen\` per arm, \`compare\` only reads. No copy, no cache, no shared intermediate [M] |
| three arms really ran different code paths | P1's stderr carries \`STRATA_COLD_FILL=3: ... filled 19003 pairs = 35.66 GiB in 23.9 s ... HARD pins\` and \`STRATA_RAM_BUDGET_MIB=36864\`; P0/P2 carry neither; PLE probe rates differ (71499 / 74601 / 62617 rows/s); three distinct stderr files, three distinct seg.json line ranges [M] |

### 1.2 Why "something shares" is the weaker hypothesis

The identity is not "two binaries agree on a metric"; it is **bit-identical float logits**. The writer prints the
target log-probability at \`%.9f\` from a double built out of **float** logits, so a 1-ulp float difference (~1e-6 at
a logit of ~10.9) would move the 6th decimal. Identity to the 9th means the logits themselves are equal bit for bit.
For a "shared file" explanation you would need a copy path in the code (none exists), or a human copy - and the
reference is a tracked, unmodified 2026-11-16 blob while tonight's three files were each written by a different
process 15 and 4 minutes apart with different stderr evidence. For a "determinism" explanation you need only that
the arithmetic on this path is unchanged across the five binaries. Given the reference ran the **same pack, same ids,
same 48 arguments** on the same cards, determinism is not merely possible, it is the expected outcome - and the P1
arm's 3.6x slower prompt read (5.6 vs 20 tok/s, derived: 4995 tokens / 893 s and / 249 s - the report's wall times are
internally consistent to 1 %) proves the bytes came through the **pool** path rather than the file path for P1. Same
logits through a different byte source is the real content of gate A.

### 1.3 What the identity does NOT establish (say it in the report)

1. **Scope of the scored path.** With \`STRATA_LOGPOS\` set the engine deliberately skips the pipelined prefill read
   (\`generate.cpp:20160-20162\`: "STRATA_LOGPOS reads every window's logits: the serial loop"), the harness pins
   \`--expert-cache 1\`, \`--prefill 512\`, \`STRATA_PREFILL_MMQ=0\`, \`STRATA_ROUTE_TAIL_SKIP=0\`, \`--kv fp16\`,
   \`--prompt-cache 0\`. So this gate scores the **serial decode window over 4,995 teacher-forced positions**, not
   the batched-prompt path and not the prod KV mode (prod runs int8 K/V per the qq docstring's \`--kv int8\` note). It
   is a correct and sufficient gate for "the promotion changed no arithmetic", and it is not a full-vocabulary or
   full-path quality gate.
2. **What "no change since 2026-11-16" is worth.** The report says this and is right; the stronger true statement is
   that **23 archived runs** spanning 2026-11-14 to 2026-11-24 (including the four \`qq0218-*\` port-0218 files) carry
   the same digest, so the band is not 4 runs, it is 23 over 10 days and 5 binaries. That is better evidence than
   the report claims.

## 2. Band placement and what the gate can resolve

### 2.1 The actual resolution, per quantity

| quantity | printed at | resolution on the underlying number |
|---|---|---|
| target log-prob | \`%.9f\` (\`verify.cpp:3920\`) | 1e-9 **absolute** on a double assembled from float logits; a 1-ulp float change (~1e-6 here) shows in the 6th decimal |
| top-64 log-probs | \`%.6f\` | 1e-6 per entry |
| KL (mean, p99) | 5 and 4 dp (\`compare\`) | 1e-5 / 1e-4, and only over **REF's top-64** with the run's 64th log-prob substituted for an unlisted token |
| PPL | 3 dp | ~1e-3 |

So "below logpos precision (9 dp)" is right for the target log-prob and too generous for KL/PPL, which is what the
operator cites ("ppl, kld"). Worth one sentence each rather than one blanket caveat [S].

### 2.2 The control that was not run - and the reason given does not hold

The report says "No perturbed-input control was run: a second engine cannot co-reside with prod on 2x16 GiB cards".
Two problems. First, a perturbed control does not need co-residency: the window already ran three arms **in
sequence**, so a fourth sequential arm with one numeric knob moved (\`STRATA_PREFILL_MMQ=1\`, \`--kv int8\`, or one
token changed in the ids) would answer "does this instrument move when the numbers move?" in one 4-minute run.
Second, **the answer already exists on disk**: the same archive holds 47 TSVs with **20 distinct digests** - e.g.
\`F1G-P1V-1\` and \`F1G-P1V-2\` differ from each other, \`H267TRACE\` and \`A\` differ from the anchor. The harness is
demonstrably not blind. Cite that instead of asserting it.

The genuinely unresolved case is a difference **below** the resolution of the recorded numbers - a change that leaves
all 4,995 target log-probs identical at 1e-9. For a promotion whose only change is which host buffer serves the
expert bytes, that is the expected outcome and no finer scalar in this file would see it. What would see it: the
full-vocabulary KL path (\`quant_quality.py prompt\` + \`pcompare\`, float32 logits) or
\`STRATA_STATE_HASH\`/\`STATE_HASH\` on the session. Recommend naming one as the escalation if the operator ever
needs to resolve below the TSV.

## 3. The temp-0 sha leg: what was actually hashed

\`sha_leg.py:49\`: \`text = content if content.strip() else thinking\`. Measured effect on tonight's runs:

| prompt | hashed text | chars | thinking chars | what the sha is |
|---|---|---|---|---|
| echo | thinking | 80 | 80 | **32-token thinking prefix**, no answer (the reply is still thinking; \`4bfca41d...\`) |
| code | thinking | 71 | 71 | same |
| prose | thinking | 68 | 68 | same |
| arith | **content** | 13 | 54 | the answer only; 54 chars of thinking unhashed |

So the leg is a **deterministic 32-token prefix hash**: for echo/code/prose it is the reasoning prefix, for arith the
answer. It is comparable across arms (all three arms use the same rule) and it does the job it was built for - it
would catch a divergence in the first 32 tokens of the thinking, which is exactly where the promotion's 1-in-8 case
sat. But the report's phrase "hashes the reply text (content, falling back to reasoning_content)" invites the reader
to think the whole reply was compared, and the answer was never produced on 3 of 4 prompts (\`max_tokens 32\` is
consumed inside thinking - the same debt the promotion already recorded). Recommend: hash
\`content + "\\n" + reasoning_content\` (or sha both separately) and raise max_tokens above the thinking block.

### 3.1 The 1-in-8 tension: not a tension, and not cleared either

Promotion: 8 runs of the **same** echo prompt, 1 divergent, on a boot **after a long measured leg**. Tonight: the
same prompt (\`probe_text.py\` and \`sha_leg.py\` use the identical wording and the same 32-token cap),
6 runs per arm (3 arms x 2 repeats) on **fresh boots with no preceding leg**. If the promotion's rate really is 1 in 8
per request, P(0 divergence in 6) = (7/8)^6 = **0.45** - so 0 of 6 is exactly what an unchanged engine produces. The
report should say that, and should say the other half: tonight's probes cannot clear the item because the condition
under which the divergence appeared (first greedy request after a measured leg, same boot) was not reproduced. That
is the honest one-line answer to "is it a tension": no, and the gate is not evidence either way.

## 4. Regime completeness

| operator asked | delivered | note |
|---|---|---|
| ppl | yes, per segment and overall (1.999 / 9.590 / 4.114 / 2.687 / 4.390 / 3.924) | identical to the 2026-11-16 anchor at every segment [M] |
| kld | yes, mean and p99, per segment and overall | **top-64 approximation**; say so, and note that p99 is only computed for "all" (the per-segment \`nan\` in \`compare-ref.txt\` is the harness, not a failure) |
| temp-0 sha | yes, 4 prompts x 2 repeats x 3 arms, 12/12 self-identical, 0/4 cross-arm | scope as in section 3; P2 duplicates P1 by script design (\`sha_legs.sh\`: \`probe_arm P2 $ROOT/run/champion-pin-20261129 $ROOT/prod-config-champion-20261129.json\`) |
| historical comparison | yes | should cite the **23-run** band and note the args are identical to the anchor's, which is what makes it comparable at all |
| honesty about the accident | yes, reported in its own section | cause verified in the server log verbatim: \`FileNotFoundError: ... 'bench/fault-va/out/quality-gates-20261129/prod-config-P2-knobsoff.json'\` (relative path, engine cwd \`run/port0218-server\`); 12 generations 19:32:01-19:36:25, then \`stop-prod.sh\` [M] |

Two smaller corrections:

1. **Gate B's wording.** \`qqGATE-P2.json\` has neither \`STRATA_COLD_FILL\`/\`POOL_READ_WINDOW\` **nor**
   \`STRATA_RAM_BUDGET_MIB\`, so P2 is not "the knobs off" but "the whole managed-pool env off" (P0 also has no pool
   line). That makes gate B a stronger contrast than "the knobs", not a weaker one - say "the promoted env vs none of
   it", because as written a reader thinks the pool was on and only the two knobs off.
2. **The identity table mixes legs.** \`identity-P*.txt\` belong to the **sha-leg boots** (helper logs 19:27:05 /
   19:28:16 / 19:29:27), not to the score arms, and P1's and P2's identity files carry the **same** exe sha
   (6bb8a506) because the script probes P2 on P1's pin and config. The score arms' provenance is the runner's own
   \`sha16\` gate (\`87d267784ae66fb4\` / \`6bb8a5067b8d2ae5\`, enforced before any arm runs) plus each
   \`.seg.json\` args and stderr. State where each arm's identity actually comes from.
3. Window start: P0.tsv is written 18:59:18 and its wall is 4m09s, so scoring began ~18:55, not 19:05 as the header
   says. Trivial, but the header is the one number a reader will quote.

## 5. Commit hygiene

Acceptable as done. The 16 MB of TSVs are under the gitignored \`bench/fault-va/out\` (\`.gitignore:3\`), are
**byte-identical to a tracked reference** (\`BISECT-v0236.tsv\`, unmodified in git), and their digest is in the report -
so the record reproduces without them, and the 31 committed files are precisely the provenance-bearing ones (stderr
with the cold-fill/pool lines, \`.seg.json\` with the 48 args, identity, boots, configs, the scripts). Two small asks:
print the **full 64-hex** digest rather than 16 hex, and note that re-running \`run_quality_gates.sh\` reproduces
\`compare-ref.txt\` but not \`compare-gateA/B\` (those came from separate \`compare\` invocations; the runner as
committed only compares each arm against the anchor).

## 6. Corrections owed (none changes the result)

1. State the sha leg's real scope: 3 of 4 probes hash a **32-token thinking prefix**, 1 hashes the answer only; hash
   both fields and raise the cap (test debt inherited from the promotion).
2. Give the per-quantity resolution (target logp 1e-9, KL 1e-5 over top-64, PPL 1e-3) instead of one "9 dp" caveat.
3. Replace the no-control sentence with the control that exists (20 distinct digests among 47 archived TSVs) and name
   the full-vocabulary KL / \`STATE_HASH\` path as the escalation.
4. Say the band is **23 runs / 10 days / 5 binaries**, and that the reference's effective args are identical to the
   arms' (that diff is the comparability claim).
5. Add the 1-in-8 arithmetic (P(0 in 6) = 0.45) and say the divergence condition was not reproduced, so the item stays
   open.
6. Gate B: "the whole managed-pool env off", not "the knobs off". Identity: say which leg each identity file belongs
   to. Fix the 19:05 header to ~18:55.

## 7. Bottom line

The gate is **trustworthy and needs no rerun**. The identity claim is real and I could not find a copy/cache
instrument explanation for it: the TSV is engine-written from live device logits, the file is unlinked per arm, every
row matches the ids input, the reference is a two-week-old tracked blob run on the same pack with the same 48
arguments, and the arm that produced the slower pool-served reads produced the same bits. The promotion changed no
arithmetic on the scored path, and 23 archived runs say the numerics on that path have not moved in ten days. What
the report owes is precision about its own scope - the sha hash is a 32-token prefix, the KL is top-64, the gate does
not score the batched-prompt or int8-KV paths - and a citation of the control it already has. Hand it to the operator
with those five sentences added.
