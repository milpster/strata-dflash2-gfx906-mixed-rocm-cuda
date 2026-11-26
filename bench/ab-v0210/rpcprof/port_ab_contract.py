#!/usr/bin/env python3
"""port_ab_contract.py - the frozen numbers of the Phase-2 A/B contract, in one place.

Everything the windows are gated on lives here: the byte targets of the frozen corpus, the
per-window boot groups (legs per boot), the pre-registered deltas, the claim rule, the
helper-fill band and the prerequisite-0 thresholds. port_ab_prepare.py writes this into the
manifest; the leg runner and the pre-window checker read the same values, so a number cannot
drift between them.

Sources (plan/measurement-contract-speed-attribution-faults.md, approved 2026-11-23):
  * byte target 323,200 B, frozen as corpus/pp239k.ctx323200.bin (sha256 210b16b3...): the
    engine served 58,423 prompt tokens on it in every W1 leg, both arms. That measured pair
    (323,200 B / 58,423 tokens = 5.5321 B per token) is the byte-per-token basis every other
    shape's byte target is scaled from. The 239,663-token figure was the generator's
    pre-freeze estimate (1.3486 B/token); it was ~4.1x off and no longer scales anything -
    see the corpus-shapes section for what it cost and the self-check that guards the basis;
  * prefill 287.1-348.2 tok/s and decode 21.6-22.1 tok/s measured on the 239,663 prompt;
  * boot 3-5 min (full-residency init);
  * pre-registered deltas: prefill 5 %, decode 8 %; n=2/arm (operator directive 2026-11-23
    evening, reduced from 3): 2v2 gives C(4,2)=6 allocations and a minimum exact two-sided
    p = 0.33, so this window is DESCRIPTIVE-ONLY; the 90 % exact/HL claim rule applies to a
    FOLLOW-UP window at n>=3 (3v3: C(6,3)=20, min p = 0.10), never to this one;
  * prerequisite 0: >=15 GiB MemAvailable pre-boot, non-engine RSS <=8 GiB, no non-pinned
    process above ~50 % of a core on the stage cores, >=40 GiB free for the cache dir.
  * W1f (operator directive 2026-11-24) is the claim-capable FOLLOW-UP to W1 after arm B was
    re-pinned to the promoted pool-fix engine 15d330ea: 3 boots per arm, so CLAIM's 90 %
    exact/HL rule applies to it. W1's four old-pin claim records stay untouched as the
    pre-amendment baseline. See the W1f entry.
  * W1d (operator directive 2026-11-23 23:00) is W1's window re-run with the ENGINE'S OWN
    DEFAULT VRAM margins: both reserve flags are absent instead of 256/192. It is a SEPARATE
    window with its own boot keys, so W1's evidence and config pins stay untouched. On this
    rig a default-margins boot measured today reserves 700 MiB per card (not 256/192), brings
    card0's expert cache up at 4,116 slots (not 5,739), leaves 728/648 MiB free VRAM after
    load, and flips the Foresight swap grant from 0 slots to card0:2/card1:8 - so a W1d
    result is NOT attributable to the reserves alone. See the W1d entry for the full note.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------- corpus shapes
# bytes are what champions_prepare.build_paired_prompt takes (exact byte length); tokens is
# the count the engine reports for that byte target. The generator freezes the BYTE target.
#
# THE BASIS IS THE MEASURED PAIR (corrected 2026-11-24), not the generator's old estimate:
#   measured   323,200 B  <->  58,423 prompt tokens   (the engine's own judge line, every W1
#              claim leg, both arms, on the frozen file corpus/pp239k.ctx323200.bin)
#   basis      323,200 / 58,423 = 5.5321 B per token
# The 239,663 figure this constant was first built on was the generator's pre-freeze estimate
# (323,200 / 239,663 = 1.3486 B/token, the ctx-threshold.sh ~0.742 tok/B rule of thumb). It
# said ~4.1x too few bytes per token, so every shape scaled through it came out ~4.1x SHORT:
# dec144k held ~35k tokens instead of 144k, pp2k/ttft2k held ~490 instead of 2,000 - below
# --conversation-cache-min-tokens 2048, so the TTFT leg's turns 2-3 would never have been
# served from a parked prefix, and port_ab_legs.py --check would have failed every W2 leg on
# the 0.9 served-token guard AFTER the boots were spent. Do not reintroduce that estimate.
MEASURED_PAIR = {"bytes": 323200, "tokens": 58423,
                 "file": "corpus/pp239k.ctx323200.bin",
                 "sha256": "210b16b32b8658e68b863442d3c2d9ebde7eb3c9d50b0cea8c28e7d045c0ea68",
                 "source": "engine judge line 'prompt N tokens ... read in', every W1 leg"}
BYTES_PER_TOKEN = MEASURED_PAIR["bytes"] / MEASURED_PAIR["tokens"]   # 5.5321 B/token


def bytes_for(tokens: int) -> int:
    return int(round(tokens * BYTES_PER_TOKEN))


# Self-check: the basis must reproduce the measured pair it was derived from, to within one
# page (4 KiB). A future edit to BYTES_PER_TOKEN (or to the pair) that would silently shrink
# every corpus again fails HERE, at import, instead of at boot time on the leg runner's guard.
assert abs(bytes_for(MEASURED_PAIR["tokens"]) - MEASURED_PAIR["bytes"]) <= 4096, (
    "BYTES_PER_TOKEN does not reproduce the measured pair: bytes_for("
    + str(MEASURED_PAIR["tokens"]) + ") = " + str(bytes_for(MEASURED_PAIR["tokens"]))
    + " B but the measured corpus is " + str(MEASURED_PAIR["bytes"]) + " B ("
    + MEASURED_PAIR["file"] + "). Re-derive the basis from a measured pair, never from an "
    "estimate.")


SHAPES = {
    # tokens_expected is the MEASURED count, not the estimate the byte target was scaled from.
    # The frozen corpus is corpus/pp239k.ctx323200.bin: 323,200 bytes, sha256
    # 210b16b32b8658e68b863442d3c2d9ebde7eb3c9d50b0cea8c28e7d045c0ea68. All four W1 claim
    # boots, both engines, served exactly 58,423 prompt tokens on it. The old 239,663 was the
    # generator's 1.3486 B/token estimate and no longer describes the frozen file; the BYTE
    # target (323,200), not the token estimate, is what the corpus generator freezes.
    "pp239k": {"tokens_expected": 58423, "bytes": 323200, "head_tag": "champs work=pp239k",
               "use": "W1 prefill rate, W3 prefill half of the 240k decode leg"},
    # 144,000 x 5.5321 B/token = 796,618 B -> expect ~144,000 served tokens (basis: the
    # measured 323,200 B <-> 58,423 tokens pair)
    "dec144k": {"tokens_expected": 144000, "bytes": bytes_for(144000),
                "use": "W2 144k decode (one prefill + 1024 generated), W4 2x2 decode shape"},
    # 2,000 x 5.5321 B/token = 11,064 B -> expect ~2,000 served tokens (same measured pair)
    "pp2k": {"tokens_expected": 2000, "bytes": bytes_for(2000),
             "use": "W2 short-PP 2k"},
    # 8,000 x 5.5321 B/token = 44,257 B -> expect ~8,000 served tokens (same measured pair)
    "pp8k": {"tokens_expected": 8000, "bytes": bytes_for(8000), "use": "W2 short-PP 8k"},
    # The TTFT leg has its OWN 2k prompt. Sharing pp2k's bytes would make its first turn a
    # conversation-cache hit inside a boot that already ran pp2k, so turn 1 would not be the
    # cold prefill the turn-latency shape means to measure. A different head tag diverges at
    # token zero (champions_prepare.build_paired_prompt).
    # 2,000 x 5.5321 B/token = 11,064 B -> expect ~2,000 served tokens (same measured pair);
    # it must stay well ABOVE --conversation-cache-min-tokens 2048 or turns 2-3 park nothing
    "ttft2k": {"tokens_expected": 2000, "bytes": bytes_for(2000),
               "head_tag": "champs work=ttft2k",
               "use": "W2 3-turn TTFT leg turn-1 prompt (distinct from pp2k: cold on purpose)"},
}

# The frozen 239k corpus is pinned as LITERALS above and is never recomputed through
# bytes_for(): it is the measured pair itself. This holds that pin against a drifted basis.
assert SHAPES["pp239k"]["bytes"] == MEASURED_PAIR["bytes"] and \
    SHAPES["pp239k"]["tokens_expected"] == MEASURED_PAIR["tokens"], (
        "pp239k must stay pinned at the measured 323,200 B / 58,423 tokens; it is the basis, "
        "not a shape derived from it")

# Generation caps and request kinds per leg. kind=prefill is one request: a fresh prefill
# plus the generation cap; the judge line reports both rates.
LEGS = {
    # kind=tg issues the SAME prompt twice: request 1 is the fresh prefill, request 2 the
    # cached re-run. The decode rate is request 2's gen rate (the contract's "request 2 of the
    # boot, 1024-token cap"); request 1's read rate is the prefill, already owned by W1.
    # Operator directive 2026-11-24 ("same infill as before plus 1024tg"): every pp239k window
    # generates 1,024 tokens in the SAME request as the 58,423-token prefill, so one judge line
    # yields both the prefill read rate and a TG rate that clears TG_CLAIM_MIN_GENERATED below.
    # The cap is a plain int because no window needs a different one (W3 already generated
    # 1,024). W1/W1d/W1f stay kind=prefill: ONE request, never the two-request cached re-run a
    # tg leg issues - the window's prefill claim metric is still request 1's read_tps, and its
    # gen_tps comes off that same judge line.
    "pp239k": {"kind": "prefill",
               # every prepared window names its kind here; kind_for otherwise falls back to
               # "prefill", and W3's tg (the cached re-run) is the one kind that must never be
               # lost to that default.
               "kind_by_window": {"W1": "prefill", "W1d": "prefill", "W1f": "prefill",
                                  "W3": "tg"},
               "max_tokens": 1024},
    # dec144k, 144k context. W2 keeps the two-request tg shape (request 1 the cold prefill,
    # request 2 the cached re-run, whose gen rate is the window's decode metric). W4 keeps the
    # same SHAPE - the same corpus, the same 1,024-token cap, the same two requests, so its boots
    # stay comparable to W2's - but makes NO TG CLAIM on it: its gate metric is request 1's
    # read_tps (see the W4 entry for why the TG floor cannot be met here). The decode numbers a
    # W4 leg still records are context only. tg_claim_by_window is the one switch that turns the
    # 1,000-generated floor off for that window, and claims_tg() is the only reader of it.
    # W5 (the 144k noise floor) runs this SAME leg in the SAME two-request tg form and at the
    # SAME 1,024 cap as W4, so its boots stay comparable to W2's/W4's 144k boots; it makes no TG
    # claim either (tg_claim_by_window W5: false, the same reason as W4 - the leg stops at ~512
    # generated at this cap, under the floor). W6 (kernel axis) and W7 (residency axis) run the
    # same 144k boot for the same comparability, and make no TG claim for the same reason. All
    # maps are per-window: every other window's kind, cap and claim rule are untouched.
    "dec144k": {"kind": "prefill",
                "kind_by_window": {"W2": "tg", "W4": "tg", "W5": "tg", "W6": "tg", "W7": "tg"},
                "max_tokens": {"W2": 1024, "W4": 1024, "W5": 1024, "W6": 1024, "W7": 1024},
                "tg_claim_by_window": {"W4": False, "W5": False, "W6": False, "W7": False}},
    "pp2k": {"kind": "prefill", "max_tokens": {"W2": 32}},
    "pp8k": {"kind": "prefill", "max_tokens": {"W2": 32}},
    "ttft3": {"kind": "ttft", "turns": 3, "max_tokens": 64, "corpus": "ttft2k"},
    # The PROD-SHAPE TG leg (W3p only). Same frozen pp239k corpus, same 1,024-token cap and the
    # same two-request tg shape as W3's leg, but served on the PROD SERVING SHAPE: thinking ON
    # (the config's 2,000-token reasoning budget and "high" effort apply, the request template
    # drops the effort override and sets enable_thinking true). Why it exists: with thinking
    # off the model ends its reply at EOS after ~518 tokens, so a thinking-off pp239k tail can
    # never clear TG_CLAIM_MIN_GENERATED; prod serves with thinking on, and its budget keeps
    # generation running to the cap. Not a claim leg and never pooled with one - see W3p.
    "pp239k-prodshape": {"kind": "tg", "corpus": "pp239k", "max_tokens": 1024},
    # The 2,048-CAP TG leg (W3t only). Operator request 2026-11-26: a TG rate that can be a
    # legitimate TG measurement. The W2 decode legs asked for 1,024 tokens and generation
    # stopped at 512-513, because with thinking ON the server's answer-room rule closes the
    # thinking at max_tokens - min(max(ANSWER_RESERVE_MIN 512, max_tokens // 4), max_tokens
    # // 2) = 1,024 - 512 = 512 (run/port0218-server/serve/server.py:5507, v0215/serve/
    # server.py:6405, ANSWER_RESERVE_MIN = 512 at :225); the reply then answers and ends at
    # EOS, so 6 of the 12 W2 legs produced no TG number at all. At max_tokens 2,048 the same
    # rule leaves 2,048 - min(max(512, 512), 1,024) = 1,536, and a leg under that cap
    # MEASURED 1,536 generated (records/W3p-B-pp-r2/B-pp239k-2048.json, judge line
    # "58435 tokens = 58430 reused + 5 ..., 1536 generated in 47308 ms (32.5 tok/s)").
    #
    # WHY A NEW SHAPE AND NOT A HIGHER CAP ON pp239k: pp239k's cap is a plain int (1,024) and
    # gen_tokens() returns it for EVERY window, so a new window that boots pp239k at kind tg
    # would silently keep the 1,024 cap and generate ~512 again - the exact silent pass this
    # leg exists to prevent. The cap therefore lives on its OWN shape, and the self-check
    # below fails at import if it is ever lowered under TG_CLAIM_MIN_GENERATED.
    #
    # WHY NOT THE AD-HOC RECORD'S NAME: records/W3p-B-pp-r2/B-pp239k-2048.json is an undeclared
    # manual leg. Naming this shape "pp239k-2048" would make port_ab_legs.check("W3p") read
    # that record as a DECLARED tg leg of the completed W3p window (it would become TG=tg and
    # gain a cap), changing what a finished window means. A distinct name keeps it a record W3p
    # does not schedule, exactly as it is today.
    #
    # Same serving shape as pp239k-prodshape, one cap higher: the prod-shape request template
    # and the prodshape config variant carry thinking ON (reasoning_budget_tokens 2,000, effort
    # high), which is what makes generation run to the cap instead of stopping at EOS around
    # 518. The cap-2,048 measurement above was made on exactly that shape.
    "pp239k-tg2048": {"kind": "tg", "corpus": "pp239k", "max_tokens": 2048},
    # The SPAN-INSTRUMENTED legs (W3s only). Same frozen corpora as the legs they shadow, same
    # single fresh request, but the engine's own span lines are ON (STRATA_ENGINE_SPANS=1, see
    # the W3s window and port_ab_configs.VARIANTS-adjacent env_extra hook). kind=prefill with a
    # 32-token cap: the ONE number these exist for is request 1's read_tps and the per-chunk /
    # per-layer breakdown behind it, so no cached re-run and no TG leg is spent. They are
    # DIAGNOSTIC shapes, never claim shapes - nothing here is poolable with a W1/W1f/W3/W2 rate.
    "dec144k-spans": {"kind": "prefill", "corpus": "dec144k", "max_tokens": 32},
    "pp239k-spans": {"kind": "prefill", "corpus": "pp239k", "max_tokens": 32},
}


# TG claim floor (operator directive 2026-11-24, contract line "Decode/TG measurement
# floor"): a gen_tps figure supports a TG statement only when that leg actually GENERATED at
# least this many tokens - the count the judge line reports, never the max_tokens cap, so a
# leg that stops early fails loudly instead of passing on its cap. A shorter tail is context
# only, never a TG rate. Every pp239k window now generates 1,024 tokens (operator directive
# 2026-11-24 "same infill as before plus 1024tg"), so its gen rate clears the floor; a leg
# below it cannot enter a TG claim sample.
TG_CLAIM_MIN_GENERATED = 1000


def kind_for(shape, window):
    return LEGS[shape].get("kind_by_window", {}).get(window) or LEGS[shape]["kind"]


def gen_tokens(shape, window):
    """How many tokens this leg's kind is meant to generate in this window (its own cap).

    The single place the TG gate reads a leg's intended generation count from; it is the same
    number port_ab_legs.commands() passes as --max-tokens. A plain int cap (pp239k: 1,024 in
    every window) applies as written; a per-window dict takes the window's own entry, and any
    window it does not name keeps the W2 cap the shape was built with.
    """
    entry = LEGS[shape]["max_tokens"]
    return int(entry) if isinstance(entry, int) else int(entry.get(window) or entry["W2"])


def claims_tg(shape, window):
    """True when this leg's kind produces a TG (decode) claim in this window.

    A leg's KIND and CAP are not the whole rule: a window can run a two-request tg-shaped leg
    and still make no TG claim on it, because its gate metric is a prefill rate. W4 is exactly
    that case (its 144k leg stops at ~512 generated, under the floor - see the W4 entry), so
    tg_claim_by_window names the windows where the leg is run for context only. Nothing else
    reads that key, and a window it does not name keeps the kind-and-cap rule unchanged.
    """
    if not LEGS[shape].get("tg_claim_by_window", {}).get(window, True):
        return False
    return LEGS[shape]["kind"] != "ttft" and gen_tokens(shape, window) >= TG_CLAIM_MIN_GENERATED


def corpus_shape(shape):
    """The frozen corpus a leg reads (the TTFT leg reads its own 2k shape)."""
    return LEGS[shape].get("corpus") or shape


# The request body every leg sends (pins sampling + reasoning; the driver adds messages and
# max_tokens only). Matched across arms by construction; the driver hashes it per leg.
REQUEST_TEMPLATE = {
    "temperature": 0,
    "enable_thinking": False,
    "reasoning_effort": "low",
    "stream": False,
}
TTFT_TEMPLATE = {**REQUEST_TEMPLATE, "stream": True}

# The PROD-SHAPE request template (W3p only): the same sampling, with thinking ON and no
# reasoning_effort override, so the config's own "high" applies - exactly the shape the
# promoted prod config serves. It is a SEPARATE frozen artifact (its own path and sha) so the
# claim template above can never be edited by a prod-shape run, and vice versa.
#   temperature 0 and stream false stay, as the claim template has them; the only differences
#   are enable_thinking true and the absence of reasoning_effort.
PRODSHAPE_TEMPLATE = {
    "temperature": 0,
    "enable_thinking": True,
    "stream": False,
}

REQUEST_TEMPLATES = {
    "claim": {"file": "request-template.json", "settings": REQUEST_TEMPLATE},
    "prodshape": {"file": "request-template-prodshape.json", "settings": PRODSHAPE_TEMPLATE},
}

# ------------------------------------------------------- diagnostic env (per window)
# The ONE environment a non-claim window is allowed to move on top of the frozen tuple's, and
# the only place it is written. It is NOT a VARIANTS overlay: a variant replaces serving
# IDENTITY keys (and expected_identity then demands them); an entry here turns on an
# ENGINE-SIDE INSTRUMENTATION switch, which changes what the engine LOGS, not what it serves.
# Both arms of the window carry the same keys, so an A-vs-B comparison is still between two
# arms that differ only in the declared structural pair.
#
#   W3s: STRATA_ENGINE_SPANS=1 - the engine's own per-layer / per-chunk / per-pass span lines
#        (src/prefill/prefill.cpp:3512 and :8694, gate text "L4/L5 (STRATA_ENGINE_SPANS=1)").
#        Any value turns the gate on (getenv(...) != nullptr), so "1" is used for legibility
#        and there is no "=0" that means off - the key must be ABSENT to be off.
#   W2t: STRATA_TRACE=1 - the engine's own ADMISSION trace (src/program/generate.cpp:23493):
#        "strata trace: admission of slot N: drain <ms>, prompt <ms> (read <ms>, windows <ms>,
#        K checkpoint(s) <ms> = sync + save + evict, rest <ms>), first window <ms>, slot copy
#        <ms>, slot freed <ms>, checkpoint copy <ms>". This is the line that says WHERE the
#        ttft3 inter-turn wall goes (6.904 s on arm A vs 3.577 s on arm B, a 3.5 s difference
#        inside a 99-token continuation after a conversation-cache eviction). Same mechanics as
#        W3s: it changes what the engine LOGS, not what it serves; both arms carry it; and it
#        must be ABSENT elsewhere (getenv(...) != nullptr is the gate, so there is no "=0").
#        No W2 boot ever had it set (grep -c 'strata trace:' = 0 in all twelve W2 logs), which
#        is why the gap was never attributed. W2's records are completed evidence and stay
#        untouched: the trace lives in a NEW window (W2t), never on W2's own boots.
WINDOW_ENV = {
    "W3s": {"STRATA_ENGINE_SPANS": "1"},
    "W2t": {"STRATA_TRACE": "1"},
    # W6 (the kernel axis, arm B only): the port engine's own int8 expert kernels OFF, so the
    # kernel class is isolated from residency. It changes which kernel class serves the same
    # frozen corpora, not what the leg asks for; its pass criterion is a LOG fact (the boot's
    # "prompt kernels: ... 48 of 48 layers on the int8 kernels" line must change or disappear -
    # see WINDOWS["W6"]["log_gate"] and port_ab_legs.boot_checks), and a boot that still prints
    # 48 of 48 is a void leg, not a null result. Arm B only, so "both arms" is not the rule here.
    "W6": {"STRATA_EXPERT_I8": "0"},
    # W8 (the 58k measurement the harness could not make): the PROMOTED production tuple sets
    # HSA_USERPTR_FOR_PAGED_MEM=0, but port_ab_boot.sh runs the engine under
    # `env -u HSA_USERPTR_FOR_PAGED_MEM` and no harness config carried it, so every long-context
    # leg measured a memory path production does not run. The cost is measured: the 58k shape
    # faulted 4 times in 7 attempts tonight (W3s-A r1, W3s-B r0, W3t r1, W3t r2) against 2 in ~30
    # at 144k, all the same XDMA permission fault the promoted fix was shown to remove (10/10
    # clean against a 4-in-9 baseline, journal/userptr0-cold58k-2026-11-25.md).
    #
    # This is a DECLARED change to the measured environment, scoped to ONE new window: no
    # completed window, record, config or pin moves, and W8 is not poolable with anything that
    # ran without it. Whether the harness should carry it for ALL windows is the operator's call;
    # until then this window is how a 58k rate can be measured at all.
    "W8": {"HSA_USERPTR_FOR_PAGED_MEM": "0"},
}


def window_env(window):
    """The diagnostic env additions a window's configs carry ({} for every other window)."""
    return dict(WINDOW_ENV.get(window) or {})


def log_gate(window):
    """The BOOT-LINE gate a knob window declares ({} for every other window).

    {"absent": [regex, ...], "why": "..."} - each regex is a line the window's boot must NO
    LONGER print for its knob to have bound. port_ab_legs.boot_checks reads each boot's own
    engine log and fails the boot when one still matches, so "the line changed or disappeared"
    is enforced by the harness, never assumed from a note. A window with no knob returns {} and
    is checked exactly as before.
    """
    return dict(WINDOWS[window].get("log_gate") or {})


# ------------------------------------------------------------------------------- windows
# n per arm. Operator directive 2026-11-23 (evening) reduced it to 2 (it was 3, then 5).
# At n=2 the window cannot support a confidence claim (2v2: C(4,2)=6 allocations, minimum
# exact two-sided p = 0.33), so its outputs are descriptive-only; see CLAIM below. Each
# window's claim boots are interleaved A B B A with the replicates numbered 1..2 per arm.
REPS = 2
INTERLEAVE = ("A", "B", "B", "A")
INTERLEAVE_PAIRS = (("A", 1), ("B", 1), ("B", 2), ("A", 2))

# W1f's follow-up n (operator directive 2026-11-24): CLAIM needs n>=3 per arm before any claim
# can be made, so W1f is 3 boots per arm - the only prepared window where INTERLEAVE_PAIRS
# (n=2) does not apply.
W1F_REPS = 3

# W1's approved contract range (5,400-9,000 s for its 4 claim boots = 1,350-2,250 s per boot).
# W1f's contract budget is DERIVED from it, never invented: W1f spends 8 boots - 6 claim
# (3 per arm, i.e. 1.5x W1's claim count) + the same 2 discarded warmups - so its range is
# W1's per-boot rate x 8.
W1_CONTRACT_BUDGET_S = [5400, 9000]
W1F_CLAIM_BOOTS = 2 * W1F_REPS                       # 6
W1F_BOOTS = W1F_CLAIM_BOOTS + 2                      # 6 claim + 2 warmup = 8
W1F_CONTRACT_BUDGET_S = [int(round(x * W1F_BOOTS / (2 * REPS))) for x in W1_CONTRACT_BUDGET_S]


def _abba_pairs(n):
    """Claim boots in mirrored interleave order: n=2 -> A B B A, n=3 -> A B B A A B.

    The ABBA block is continued, not restarted, so every arm's boots stay as far apart as the
    order allows and the first and last boot of a window belong to different arms. Reps are
    numbered 1..n per arm in their order of appearance, so n=2 reproduces INTERLEAVE_PAIRS
    exactly and W1's runbook cannot change.
    """
    block = ("A", "B", "B", "A")
    seen = {"A": 0, "B": 0}
    pairs = []
    i = 0
    while len(pairs) < 2 * n:
        arm = block[i % 4]
        seen[arm] += 1
        pairs.append((arm, seen[arm]))
        i += 1
    return tuple(pairs)


# A window's boots are grouped by the SHAPE they carry, and the group name is part of the
# boot key (W2-A-dec-r1 vs W2-A-sht-r1): two boot shapes of one window must never share a
# key, or the decode boot's cache dir and sockets collide with the short boot's and the
# second boot refuses (cache guard) or silently reuses the first one's state.
#   legs_per_boot = measured legs one boot carries (W2's short boot carries three)
#   warmup_boots  = discarded first-touch boots, one per arm per boot group; they count in
#                   the window's wall clock, so the budget derivation includes them.
WINDOWS = {
    "W1": {
        "name": "prefill rate, 239,663-token frozen corpus",
        "margins": "explicit",         # both reserve flags written from TUPLE (256/192)
        "boot_groups": {"pp": ["pp239k"]},
        "legs_per_boot": {"pp": 1},
        "boots_per_arm": REPS,
        "warmup_boots": 2,
        "budget_s": None,             # derived below, INCLUDING the two warmup boots
        "contract_budget_s": [5400, 9000],   # the contract's 1.5-2.5 h (claim boots only)
        "gate_metric": "read_tps",
        "delta": 0.05,
    },
    # Operator directive 2026-11-23 23:00: re-run W1's speed window with the ENGINE'S OWN
    # DEFAULT VRAM margins. Every W1d config has BOTH --vram-reserve-mib and
    # --vram-reserve-later-mib REMOVED (port_ab_configs.derive calls ensure_absent and records
    # each removal as an "operator-directive" delta); nothing else about the leg differs from
    # W1, which keeps writing 256/192. Purpose: see whether the XDMA permission fault that
    # recurs during the W1 claim sequence stops recurring under default margins.
    #
    # What a default-margins boot is KNOWN to change on this rig (measured today, 2026-11-23,
    # on the live faultdiff leg): the engine reserved 700 MiB on each card instead of 256/192;
    # card0's expert cache came up with 4,116 slots instead of 5,739; post-load free VRAM was
    # 728/648 MiB; and the Foresight swap grant FLIPPED from 0 slots to card0:2/card1:8.
    # ATTRIBUTION LIMIT: because the Foresight grant flips with the reserves, a W1d result is
    # NOT attributable to the reserves alone - it is the default-margins BOOT (reserves +
    # cache size + swap grant together) against W1's pinned tuple. W1d is descriptive-only for
    # that reason and for the n=2/arm reason CLAIM states; it must never be read as "the
    # reserves cost X".
    #
    # W1d has its own window id and therefore its own boot keys (W1d-*) and config paths, so
    # W1's records, evidence and manifest config pins are never overwritten.
    "W1d": {
        "name": "prefill rate, 239,663-token frozen corpus, engine-default VRAM margins "
                "(operator-directed rerun of W1)",
        "margins": "engine-default",   # both reserve flags REMOVED, not set
        "boot_groups": {"pp": ["pp239k"]},
        "legs_per_boot": {"pp": 1},
        "boots_per_arm": REPS,
        "warmup_boots": 2,
        "budget_s": None,             # derived below, identical boot shape to W1
        "contract_budget_s": [5400, 9000],   # inherited from W1 (same boot shape); the
                                             # contract itself says nothing about a
                                             # default-margins rerun
        "gate_metric": "read_tps",
        "delta": 0.05,
        "delta_note": "W1's pre-registered 5 % prefill delta is kept for reference only: W1d "
                      "is a separate, descriptive-only window (n=2/arm, and the boot differs in "
                      "more than the reserves)",
        "boot_identity_note": "engine-default margins: --vram-reserve-mib and "
                              "--vram-reserve-later-mib absent from the engine argv, so the "
                              "leg runner's tuple gate expects BOTH absent for a W1d boot",
    },
    # Operator directive 2026-11-24: arm B was re-pinned from 936efcc7 to the promoted
    # pool-fix engine 15d330ea (commit e39905a674), so W1's four claim records - measured on
    # the OLD pin - are the PRE-AMENDMENT BASELINE and stay exactly as they are (records,
    # evidence and manifest pins are never re-derived or overwritten). W1f is the
    # CLAIM-CAPABLE FOLLOW-UP window the contract demands before any claim can be made:
    # 3 boots per arm (3v3 gives C(6,3) = 20 allocations and a minimum exact two-sided
    # p = 0.10), so CLAIM["level"] (90 %, exact/Hodges-Lehmann) applies to THIS window and to
    # no other prepared one. It has its own window id and therefore its own boot keys
    # (W1f-*) and config paths, so W1's evidence cannot be disturbed.
    #
    # Boot shape is W1's unchanged: one 239,663-token prefill leg per boot, explicit margins
    # (256/192 from TUPLE), the same 5 % pre-registered prefill delta. Only n differs (3, not
    # 2), which is why the budget below is derived for 8 boots: 6 claim + 2 discarded
    # first-touch warmups (one per arm, as W1 spends).
    "W1f": {
        "name": "prefill rate, 239,663-token frozen corpus, follow-up at n=3/arm "
                "(claim-capable; arm B re-pinned to 15d330ea)",
        "margins": "explicit",         # both reserve flags written from TUPLE (256/192), as W1
        "boot_groups": {"pp": ["pp239k"]},
        "legs_per_boot": {"pp": 1},
        "boots_per_arm": W1F_REPS,     # the follow-up n: CLAIM["level"] applies at n>=3
        "warmup_boots": 2,             # discarded first-touch boot per arm, exactly as W1
        "budget_s": None,              # derived below, INCLUDING the two warmup boots (8)
        # W1's 5,400-9,000 s per-boot rate applied to W1f's 8 boots (see W1F_BOOTS): the claim
        # share is 6 boots = 1.5x W1's 4 claim boots, and the other two are the same discarded
        # first-touch warmups W1 spends. Nothing new is claimed about a per-boot cost.
        "contract_budget_s": W1F_CONTRACT_BUDGET_S,
        "contract_budget_note": "8 boots (6 claim + 2 warmup)",
        # 3 boots per arm in the ABBA order continued to n=3: A1 B1 B2 A2 A3 B3 (see
        # _abba_pairs). Every other prepared window keeps the n=2 INTERLEAVE_PAIRS.
        "interleave_pairs": _abba_pairs(W1F_REPS),
        "gate_metric": "read_tps",
        "delta": 0.05,
        "delta_note": "the same pre-registered 5 % prefill delta as W1, and the only prepared "
                      "window whose 90 % exact/HL interval is a claim; W1/W1d/W2/W3 stay "
                      "descriptive-only",
        "claim": "CLAIM-CAPABLE: 3v3 interleaved (C(6,3)=20 allocations, minimum exact "
                 "two-sided p = 0.10), so the contract's CLAIM level/method applies here - the "
                 "90 % interval must exclude 0 AND exceed the pre-registered 5 % delta. W1's "
                 "four records (old arm-B pin) are the baseline this window is read against; "
                 "they are never pooled into it.",
    },
    "W2": {
        "name": "144k decode + short-PP 2k/8k + 3-turn TTFT",
        "margins": "explicit",
        "boot_groups": {"dec": ["dec144k"], "sht": ["pp2k", "pp8k", "ttft3"]},
        "legs_per_boot": {"dec": 1, "sht": 3},
        "boots_per_arm": REPS * 2,    # 2 decode boots + 2 short boots per arm
        # one discarded first-touch boot per arm per boot group: the short one is the pilot
        # (its legs are recorded and excluded from the claim sample), the decode one is a
        # plain warmup. Without the decode warmup the first claim decode boot pays the rig's
        # first-touch cost that W1/W3 explicitly discard.
        "warmup_boots": 4,
        "pilot": {"boots_per_arm": 1, "group": "sht",
                  "note": "short-PP/TTFT pilot legs run first; their deltas are frozen into the "
                          "manifest before the claim legs and are excluded from the claim sample"},
        "decode_warmup": {"boots_per_arm": 1, "group": "dec",
                          "note": "discarded first-touch decode boot, as W1/W3 have"},
        "gate_metric": "gen_tps / ttft_s",
        # the TTFT delta is not pre-registered here: the W2 pilot's ttft_turn1_s /
        # ttft_inter_turn_s slots (pilot_deltas) are the only TTFT deltas a claim may use
        "delta": {"gen_tps": 0.08},
        "delta_note": "decode 8 % pre-registered; short-PP and TTFT deltas come from the W2 "
                      "pilot and are frozen in this manifest before the claim legs",
        "budget_s": None,             # derived below (the contract demanded a number here)
        "contract_budget_s": None,    # the contract carried no W2 budget until this froze
    },
    # ---------------------------------------------------------------------------- W2t
    # Operator request 2026-11-26: attribute the ttft3 INTER-TURN GAP. Measured: 6.904 s on
    # arm A against 3.577 s on arm B, a 3.5 s difference that sits somewhere in a 99-token
    # continuation after a conversation-cache eviction. The engine already prints the answer
    # when STRATA_TRACE is set (src/program/generate.cpp:23493-23506: the admission line's
    # drain / prompt / read / windows / K checkpoints = sync+save+evict / first window / slot
    # copy / slot freed / checkpoint copy), but no W2 boot had the flag (grep -c 'strata trace:'
    # = 0 in all twelve W2 logs), so the gap was never localised.
    #
    # Why a NEW window and not a change to W2: W2's twelve boots are completed evidence with
    # their own config pins; a window that boots with an env key W2 did not carry would either
    # have to rewrite those pins or run under a config the records never saw. W2t has its own
    # window id, so its boot keys are W2t-* and no W2 record, config or pin can move.
    #
    # Shape: EXACTLY the W2 short boot's ttft3 leg - one 3-turn conversation on the TTFT leg's
    # own cold 2k corpus (SHAPES.ttft2k, its own head tag so turn 1 is a cold prefill), 64-token
    # turns, the claim request template unchanged. Nothing about what the leg ASKS for moves;
    # the only difference from a W2 short boot is the declared env (STRATA_TRACE=1). That is
    # what makes its turns comparable to W2's: same leg, same template, same corpus, same tuple.
    #
    # Boots, as the contract requires of a descriptive window: REPS (2) claim boots per arm,
    # interleaved A B B A, PLUS one discarded first-touch warmup boot per arm (2), whose cost
    # is in the budget below. The warmups are not optional here: the first touch of a cold
    # engine is exactly the kind of cost that would be mistaken for the eviction gap.
    #
    # What it is NOT: a speed leg, and not poolable with W2's ttft3 sample. The trace writes a
    # line per admission to the engine's stderr, which adds wall time to the very number the
    # leg times, so a W2t inter-turn wall is an INSTRUMENTED wall and is never comparable to an
    # uninstrumented W2 turn. It answers "where inside the admission does the gap go", read as
    # the trace line's own phase split, per arm. The gate that it produced no trace at all is
    # enforced by bench/fault-va/w_ttft_trace.sh: a trace run whose engine log carries no
    # "strata trace: admission of slot" line is a FAILED run, never a silent pass.
    #
    # A note on the readers: this window carries ONLY ttft legs, so port_ab_legs.check()'s
    # span gate (it demands rpcprofile lines from any window that names a diagnostic env) is
    # unreachable here - a ttft record is handled and continued before that gate. The trace
    # requirement lives in the run script, where the engine log of each boot is read directly.
    "W2t": {
        "name": "3-turn TTFT with the engine admission trace ON (STRATA_TRACE=1): where the "
                "ttft3 inter-turn gap goes (A 6.904 s vs B 3.577 s measured on W2)",
        "margins": "explicit",          # the frozen 256/192 tuple, as W2's short boot
        "boot_groups": {"sht": ["ttft3"]},
        "legs_per_boot": {"sht": 1},
        "boots_per_arm": REPS,
        "warmup_boots": 2,              # one discarded first-touch boot per arm
        "budget_s": None,               # derived below, warmups included
        "contract_budget_s": None,      # the contract predates this leg
        "gate_metric": "ttft_s",
        "delta": None,
        "delta_note": "no pre-registered delta: the trace logging adds wall time to the "
                      "admission it describes, so a W2t inter-turn wall is an instrumented "
                      "wall and is not the quantity W2's pilot delta was stated for. The "
                      "window's output is the trace line's phase split, per arm",
        "request_template": "claim",    # the claim template unchanged: only the env moves
        "window_env": dict(WINDOW_ENV["W2t"]),
        # what the metric IS, carried into the manifest: the ttft/inter-turn walls are recorded
        # but are instrumented walls; the window's output is the admission line's phase split.
        # The trace's PRESENCE is a gate, and it lives where the engine log is read per boot.
        "metric_note": "per-admission phase split from the engine's STRATA_TRACE line ('strata "
                       "trace: admission of slot N: drain, prompt (read, windows, K "
                       "checkpoint(s) = sync+save+evict, rest), first window, slot copy, slot "
                       "freed, checkpoint copy'), read per arm; the leg's ttft/inter-turn walls "
                       "are recorded but are instrumented walls, never a speed. The trace's "
                       "presence is NOT optional: bench/fault-va/w_ttft_trace.sh fails a boot "
                       "whose engine log carries no 'strata trace: admission of slot' line",
        "poolable_with_claim_legs": False,
        "claim": "NOT A CLAIM LEG and never poolable: STRATA_TRACE makes the engine print an "
                 "admission line per request, and the wall that logging costs lands inside the "
                 "measurement. A W2t inter-turn wall may not be compared to a W2 ttft3 turn, "
                 "and an A-vs-B W2t difference may not be read as the size of the real gap. "
                 "What the window produces is each admission's own phase split (drain, prompt, "
                 "read, windows, checkpoints = sync + save + evict, first window, slot copy, "
                 "slot freed, checkpoint copy) per arm, DESCRIPTIVE at n=2/arm.",
        "measurement_caveat": "Trace ON: read the admission phase split within each arm, never "
                              "the wall across arms or against W2's ttft3.",
    },
    # ---------------------------------------------------------------------------- W2b
    # Operator request 2026-11-26 (journal/measurement-queue-2026-11-26.md, "The dead B slot,
    # precisely"): the SHORT-SHAPE CONTINUATION. W2's short claims are A1, A2 and B2 only - B1
    # is the dead boot (its evidence records "engine exited" and it never wrote pp8k or ttft3) -
    # so pp2k/pp8k are A=2/B=1 and every short-shape "lead" rests on a single B boot, with no
    # error bar at all.
    #
    # This window fills the n=4 ABBA block's UNFILLED slots, in the block's own order: B1 (the
    # dead slot's replacement, under a fresh key), A3, B3, B4, A4 (see _abba_pairs(4)). Pooled
    # with W2's rows that is A=4 / B=4 on pp2k and pp8k, which is what "4v4" means here.
    #
    # WHY A CONTINUATION AND NOT W2 AGAIN: W2's claim rows are completed evidence with their own
    # config pins; re-booting a W2 key is refused by the boot-record guard and would overwrite
    # the evidence of a key that already ran. A continuation under its own window id adds the
    # rows under fresh keys (W2b-*), and the POOLING is a declared fact (poolable_with_claim_legs
    # true) rather than an implicit reading of two windows' records.
    #
    # WHAT IT CANNOT DO: graduate ttft3. Every W2 ttft3 record carries engine_sha256 None, which
    # the harness reads as informational only (a weaker record, not a failed one), so the new
    # ttft3 legs stay NOTES unless they write a sha. pp2k and pp8k can pool. 4v4 is still
    # DESCRIPTIVE: the first A/B boots were measured in an earlier session than these, no test
    # was pre-registered for the pooled sample, and the arms are not independent draws.
    "W2b": {
        "name": "short-shape continuation (pp2k / pp8k / ttft3): the n=4 block's unfilled slots, "
                "poolable with W2's short claims",
        "margins": "explicit",          # the frozen 256/192 tuple, as W2's short boots
        "boot_groups": {"sht": ["pp2k", "pp8k", "ttft3"]},
        "legs_per_boot": {"sht": 3},
        # The block's unfilled slots, in the block's order. NOT an n=2 pair list and NOT
        # renumbered: A already holds 2 short claims in W2 and B holds 1, so this window plans
        # A=2 / B=3 boots and the pooled sample is 4v4. Rep numbers keep their meaning across
        # the two windows (W2b's r3 is the block's r3, never a renumbered r1).
        "interleave_pairs": (("B", 1), ("A", 3), ("B", 3), ("B", 4), ("A", 4)),
        "boots_per_arm": None,          # 2 A + 3 B by construction: B's extra boot is the
                                        # dead slot's replacement, not a sixth sample
        # A continuation, not a window opening a session: the block's boots were warmed in W2's
        # own pilot boots, and no discarded slot is declared here because the journal's cell
        # list is exactly the five unfilled ones. Declaring one would plan and pin a boot the
        # runner never fires (bench/fault-va/w_short_b.sh fires its PLAN_CELLS only).
        "warmup_boots": 0,
        "budget_s": None,               # derived below, 5 boots
        "contract_budget_s": None,      # the contract predates this window and states no budget
        "gate_metric": "read_tps",
        "delta": None,
        "delta_note": "no delta of its own: the continuation exists to give the SHORT-shape "
                      "sample a second and third boot per arm, and the rate it adds is read "
                      "against W2's pre-registered short-shape keys (short_pp_read_tps for "
                      "pp2k/pp8k, ttft_turn1_s for ttft3) once pooled. Nothing here can clear "
                      "a threshold by itself, and the pooled 4v4 is descriptive",
        "request_template": "claim",    # W2's short boots' own template, unchanged
        "metric_note": "pp2k and pp8k: request 1's read_tps, as W2's short claim rows; ttft3: "
                       "the three-turn TTFT/inter-turn walls, which stay a NOTE unless the new "
                       "records write an engine sha256 (W2's ttft3 records carry None, which the "
                       "harness treats as informational only)",
        # the point of the window: its rows are meant to be pooled with W2's, and with nothing
        # else. The flag is the declaration the journal asks for.
        "poolable_with_claim_legs": True,
        "claim": "A CONTINUATION, DESCRIPTIVE AT 4v4: pooling these rows with W2's short claims "
                 "gives A=4 / B=4 on pp2k and pp8k (B's dead r1 is replaced, not counted twice), "
                 "so the direction can be re-read on four boots an arm instead of one. It is "
                 "still not a significance test: no test was pre-registered for the pooled "
                 "sample, the first boots came from an earlier session, and one box supplies "
                 "every draw. ttft3 stays a NOTE at best (its records carry no engine sha). "
                 "Poolable with W2's short rows and with no other window's.",
        "measurement_caveat": "Pool only with W2's short claims, never across a swap regime: a "
                              "leg more than ~2 GiB from the run's first leg is out-of-band, "
                              "not a sample.",
    },
    "W3": {
        "name": "240k decode (each boot carries its own 239,663 prefill)",
        "margins": "explicit",
        "boot_groups": {"pp": ["pp239k"]},
        "legs_per_boot": {"pp": 1},
        "boots_per_arm": REPS,
        "warmup_boots": 2,
        "budget_s": None,
        "contract_budget_s": [4320, 7200],   # 1.2-2 h, claim boots only
        "gate_metric": "gen_tps",
        "delta": 0.08,
    },
    # ---------------------------------------------------------------------------- W4
    # The contract's 2x2 attribution window: A-engine+B-server and B-engine+A-server, two
    # boots per cross cell. It answers one question - does the A-vs-B effect follow the ENGINE
    # or the SERVER? - and its answer can only ever VETO an engine claim, never establish one.
    #
    # WHY THE GATE METRIC IS read_tps AND NOT gen_tps (changed 2026-11-25):
    #   W4's leg is dec144k with kind tg and a 1,024-token cap, so the harness's TG floor
    #   demands >= 1,000 tokens actually generated (TG_CLAIM_MIN_GENERATED) on every leg. This
    #   model cannot produce them at that cap in this harness. On all four W2 decode boots the
    #   server printed "thinking limited to 512 of max_tokens 1024 so the answer has room
    #   ("answer_room": false in the config turns this off)" and the legs generated 512-513
    #   tokens (measured 2026-11-24: W2-A-dec-r1 513, W2-A-dec-r2 513, W2-B-dec-r1 512,
    #   W2-B-dec-r2 512; W3-B-pp-r1 is the same 518/512 at the same cap).
    #   That is the answer-room guard: with thinking on and no budget of the request's own, the
    #   thinking is closed at max_tokens - min(max(ANSWER_RESERVE_MIN 512, max_tokens // 4),
    #   max_tokens // 2). At this cap the binding term is the 512 floor, NOT max_tokens // 4
    #   (which is 256 here): 1,024 - min(max(512, 256), 512) = 1,024 - 512 = 512. The reply
    #   then writes its answer and ends at EOS, so the judge line counts 512-518 generated, not
    #   the 1,024 cap. Code: serve/server.py:5501-5513 in run/port0218-server and :6399-6411 in
    #   v0215 (ANSWER_ROOM_MIN_CAP 1024 / ANSWER_RESERVE_MIN 512 at :222-225).
    #   It BITES because thinking is on: the claim request template's top-level
    #   "enable_thinking": false is not read by the chat path (serve/frontend.py:669-680 and
    #   :173-187 in run/port0218-server: only chat_template_kwargs.enable_thinking, or a
    #   reasoning_effort of "none", turns thinking off; the template's reasoning_effort "low"
    #   leaves it ON). Not this window's business to fix - it is why the cap, not the 1,024-token
    #   max_tokens, decides how many tokens a leg generates.
    #   The decode metric is therefore UNAVAILABLE at 144k in this harness at any cap the
    #   contract allows - raising it does not help (W3p measured 1,536 generated under a 2,048
    #   cap, and W3p only clears the floor because it runs with thinking ON and a 2,000-token
    #   budget, which is a different serving shape, a different window and not poolable here).
    #   read_tps is what the SAME legs already yield: request 1 of the same boot is a 143,893-
    #   token COLD prefill, measured A 322.4/318.9 (median 320.65) and B 298.7/312.5 (median
    #   305.60) tok/s across the W2 boots (n=2, descriptive). It is EOS-independent, above every
    #   floor, and it is the exact shape at which the arms differ - so it is the discriminating
    #   metric for this 2x2. The leg keeps its two-request tg shape (the decode numbers a W4
    #   boot records stay context only, tg_claim_by_window), and the cap stays 1,024: nothing
    #   about what the boot RUNS changes, only what the window is judged on.
    "W4": {
        "name": "2x2 engine x server cell (veto-only)",
        "margins": "explicit",
        "boot_groups": {"dec": ["dec144k"]},
        "legs_per_boot": {"dec": 1},
        "cells": ["A-engine+B-server", "B-engine+A-server"],
        "controls": ["A-engine+A-server", "B-engine+B-server"],
        "controls_note": "the two same-arm cells are already measured by W1-W3; W4 spends its "
                         "budget on the two cross cells so an engine claim can be vetoed",
        "boots_per_cell": 2,
        "warmup_boots": 0,
        "budget_s": None,
        "contract_budget_s": [2700, 3900],   # ~1 h - unchanged by the metric re-scope
        "metric_note": "read_tps of the leg's request 1 (the 143,893-token cold prefill, the same "
                       "judge line a decode leg already produces). The read rate is judged against "
                       "the pre-registered 5 % prefill delta, and it is the rate the cells must "
                       "reproduce for the pair's direction to stand",
        "gate_metric": "read_tps",
        # the SAME pre-registered prefill delta W1/W1d/W1f are read against (CLAIM
        # delta_pre_registered prefill_read_tps 0.05). Copied, not invented; the leg now gates on
        # the quantity that delta was stated for.
        "delta": 0.05,
        "delta_note": "decode 8 % pre-registered (CLAIM delta_pre_registered decode_gen_tps) is "
                      "KEPT AS HISTORY ONLY: when W4 gated on gen_tps this was its delta. The "
                      "decode metric cannot be measured at 144k here (all four W2 decode boots "
                      "generated 512-513 tokens at a 1,024 cap, under the 1,000-token TG floor), "
                      "so W4 gates on read_tps and carries the same 5 % prefill delta as W1 - "
                      "descriptive at 2 boots/cell, never a threshold this window can clear into "
                      "a claim",
        "claim": "VETO ONLY: with 2 boots/cell min exact p = 0.33; the cell can reject an engine "
                 "claim (the effect follows the server, or the cells disagree) but can never "
                 "establish one. Pair attribution stands until a cell vetoes it.",
    },
    # ---------------------------------------------------------------------------- W5
    # Operator request 2026-11-26 (journal/measurement-queue-2026-11-26.md, "Two windows the
    # runners need, and why they must be declared"): the 144k PREFILL NOISE FLOOR.
    #
    # The question it answers: is there ANY engine delta at 144k, or is the -4.7 % the earlier
    # 144k boots reported inside the noise? Those 2-boots-per-arm numbers had within-arm spreads
    # of 1.1 % (A) and 4.5 % (B), measured across swap levels from 2.9 to 13.8 GiB that
    # correlated with rate at r = -0.90. So this window does what those boots did not: the arms
    # are INTERLEAVED in the window's own ABBA order, every leg is reported with its
    # max_swap_used_mib / min_avail_mib beside its rate, and a leg more than 2 GiB from the run's
    # first leg is marked OUT-OF-BAND and dropped instead of pooled.
    #
    # WHY ITS OWN WINDOW: bench/fault-va/w_noise144k.sh measures exactly [dec144k] and refuses
    # any window whose claim rows carry another shape. W2 cannot serve - its claim rows carry
    # pp2k/pp8k/ttft3 beside dec144k - so a W2 boot fired from that runner would measure short
    # shapes and label them a 144k noise sample. W5's one boot group carries dec144k and nothing
    # else, so the runner's own validation and the window agree by construction.
    #
    # Boots: 4 claim boots per arm in the ABBA-continued order (A1 B1 B2 A2 A3 B3 B4 A4, see
    # _abba_pairs(4); C(8,4) = 70 allocations), plus the discarded first-touch boot per arm that
    # every prepared two-arm window spends (W1, W3, W3s, W2t all take 2). NOTE the disagreement
    # with the runner: w_noise144k.sh fires CLAIM rows only, so the two warmup slots are planned,
    # pinned and budgeted here but are not spent by that runner as it stands; the window follows
    # the contract's convention and the runner is the cheaper side to adjust.
    #
    # The leg is the 144k decode shape in the SAME two-request tg form, on the SAME frozen
    # corpus and at the SAME 1,024-token cap as W2's and W4's 144k boots (LEGS["dec144k"]
    # kind_by_window/max_tokens/tg_claim_by_window name W5), so nothing about what a boot RUNS
    # differs from the completed 144k boots. The window gates on request 1's read_tps (the
    # 143,893-token cold prefill); the decode numbers a boot still records are context only and
    # make no TG claim (the leg stops at ~512 generated at this cap, under the floor - the same
    # switch W4 sets).
    #
    # What it is NOT: a claim leg and not poolable with any other window's 144k boots. Its
    # output is a within-run statement - whether the between-arm delta is larger than each arm's
    # OWN spread - with each leg's memory beside it; a delta inside an arm's spread is not a
    # delta, and 4v4 on one box with one thermal history is descriptive, never a p-value.
    "W5": {
        "name": "144k prefill noise floor, arms interleaved (dec144k only, 4 claim boots/arm)",
        "margins": "explicit",          # the frozen 256/192 tuple, as W2's/W4's 144k boots
        "boot_groups": {"dec": ["dec144k"]},
        "legs_per_boot": {"dec": 1},
        "boots_per_arm": 4,
        "interleave_pairs": _abba_pairs(4),
        "warmup_boots": 2,              # one discarded first-touch boot per arm, as W1/W3/W3s
        "budget_s": None,               # derived below, warmups included
        "contract_budget_s": None,      # the contract predates this window and states no budget
        "gate_metric": "read_tps",
        "delta": None,
        "delta_note": "no pre-registered delta: the contract's pre-registered pairs (prefill 5 %, "
                      "decode 8 %) are stated for one prefill leg and one decode rate, not for a "
                      "noise-floor comparison, and W5's whole question is whether the between-arm "
                      "delta exceeds each arm's own spread. A number invented here would be a "
                      "threshold nobody pre-registered",
        "request_template": "claim",    # W2's/W4's 144k boots' own template, unchanged
        # what the metric IS, carried into the manifest: request 1's read rate, the
        # EOS-independent 143,893-token cold prefill every 144k leg already records.
        "metric_note": "read_tps of the leg's request 1 (the 143,893-token cold prefill), per "
                       "arm, with max_swap_used_mib / min_avail_mib beside it; a leg more than "
                       "~2 GiB from the run's first leg is OUT-OF-BAND and is dropped, never "
                       "adjusted. The decode numbers the same judge line records are context "
                       "only: the leg stops at ~512 generated at the 1,024 cap, under the "
                       "1,000-token TG floor, so no TG claim is made",
        "poolable_with_claim_legs": False,
        "claim": "NOT A CLAIM LEG and never poolable: it measures whether a 144k engine delta "
                 "exists at all, within one interleaved run, by comparing the between-arm delta "
                 "with each arm's OWN within-arm spread. At 4 boots/arm on one box with one "
                 "thermal and page-cache history, and with no test pre-registered for this "
                 "window, the honest output is 'the delta is (is not) larger than both arms' "
                 "spreads' - DESCRIPTIVE, never a significance statement and never a size to "
                 "quote. A rate measured in another swap regime is not this run's rate.",
        "measurement_caveat": "Every leg is read with its swap; an out-of-band leg is dropped, "
                              "not adjusted. Never pool a W5 leg with W2's/W4's 144k boots or "
                              "compare it to W1/W1f's 58k prefill legs.",
    },
    # ---------------------------------------------------------------------------- W6
    # Operator request 2026-11-26 (journal/measurement-queue-2026-11-26.md, "The knob legs need
    # two more windows"): the KERNEL axis. Arm B with STRATA_EXPERT_I8=0 turns OFF the port
    # engine's own int8 expert kernels, the one prefill axis that has a boot line of its own:
    # "strata: prompt kernels: every chunk runs 48 of 48 layers on the int8 kernels." (every B
    # boot). A therefore runs a different kernel class (FP16 dequant + GEMM; no boot line), and
    # until now nothing separated that class from residency.
    #
    # THE PASS CRITERION IS A LOG FACT, NOT A RESULT: if a W6 boot still prints "48 of 48 layers
    # on the int8 kernels", the env never reached the engine, nothing was isolated, and the leg
    # is VOID - a null result and an unbound knob must never read alike (the mmq "built=" trap).
    # It is declared in log_gate and ENFORCED by port_ab_legs.boot_checks (called by --check):
    # each W6 boot's own engine log is read, and a match fails the boot. metric_note says the
    # same thing to a human reading the manifest.
    #
    # Shape: one boot carries the three shapes (pp2k, pp8k, the 144k decode leg), arm B only -
    # the axis lives inside one arm, so there is no second arm to interleave with. Its rates are
    # read against B's own claim legs of the same shapes (W2's dec/sht rows), never pooled: the
    # kernel class is the declared difference.
    #
    # Boots: 2 claim boots (W3t's precedent for an arm-B-only window) + one discarded first-touch
    # boot, so the first-touch cost is not mistaken for the knob's effect.
    "W6": {
        "name": "kernel axis: arm B with STRATA_EXPERT_I8=0 (pp2k / pp8k / dec144k), "
                "gate on the int8 boot line changing",
        "margins": "explicit",          # the frozen 256/192 tuple, as every claim window
        # the group name is alphabetic on purpose: port_ab_legs.parse_boot_key accepts
        # [a-z]+ only, and a group with a digit would make the boot key unparseable (and with
        # it the evidence, the sample classes and the log gate).
        "boot_groups": {"kernels": ["pp2k", "pp8k", "dec144k"]},
        "legs_per_boot": {"kernels": 3},
        "arms": ("B",),                 # the axis lives inside B; see W3t's arm-B precedent
        "boots_per_arm": REPS,
        "warmup_boots": 1,              # one discarded first-touch boot (single arm)
        "budget_s": None,               # derived below
        "contract_budget_s": None,      # the contract predates this window and states no budget
        "gate_metric": "read_tps",
        "delta": None,
        "delta_note": "no pre-registered delta: the knob isolates one axis inside arm B, so "
                      "there is no pre-registered pair for it to move against. Its rates are "
                      "compared, descriptively at n=2, with B's own claim legs of the same "
                      "shapes; a difference is the size of the kernel axis, not a claim",
        "request_template": "claim",    # the corpora and the request are unchanged; only env moves
        "window_env": dict(WINDOW_ENV["W6"]),
        # the pass criterion, as the harness enforces it: this line must be GONE from every W6
        # boot's engine log. A match means the knob did not bind -> the boot is void.
        "log_gate": {
            "absent": [r"prompt kernels: every chunk runs 48 of 48 layers on the int8 kernels"],
            "why": "the boot still runs all 48 layers on the int8 kernels, so STRATA_EXPERT_I8=0 "
                   "did not reach the engine: the kernel axis was not isolated and the leg is "
                   "void, not a null result",
        },
        "metric_note": "pp2k and pp8k: request 1's read_tps; dec144k: request 1's read_tps (the "
                       "143,893-token cold prefill), as the same legs in B's claim windows. THE "
                       "PASS CRITERION IS ENFORCED FROM THE LOG: every W6 boot must have stopped "
                       "printing 'strata: prompt kernels: every chunk runs 48 of 48 layers on "
                       "the int8 kernels'; port_ab_legs --check reads each boot's engine log "
                       "(boot_checks, via WINDOWS['W6']['log_gate']) and fails the window if the "
                       "line is still there. If it is, the env did not bind and the leg is void",
        "poolable_with_claim_legs": False,
        "claim": "NOT A CLAIM LEG and never poolable: it isolates the KERNEL axis by running arm "
                 "B's same frozen corpora with the engine's int8 expert kernels disabled. What "
                 "it settles is whether that axis is large enough to matter at 2k/8k/144k, and "
                 "only if its own boot line changed - a boot that still prints 48 of 48 measured "
                 "the same kernels as every B claim leg and is void. At n=2 the comparison is "
                 "DESCRIPTIVE: a direction, never a significance statement, and never a size to "
                 "quote",
        "measurement_caveat": "Read every W6 boot's 'prompt kernels' line FIRST; a 48-of-48 line "
                              "voids the boot. The rates are B-with-knob, never a claim leg.",
    },
    # ---------------------------------------------------------------------------- W7
    # Operator request 2026-11-26 (same journal section): the RESIDENCY axis. The port engine
    # trims the stage weights by default (trim_stage_weights = true), the fork does not, which is
    # why B keeps 188 dense projection matrices (1,474.17 MiB) resident against A's 301
    # (2,331.54 MiB). --no-trim-stage-weights turns B's trimming off, so the dense set must move
    # toward A's - the declared difference is that one bare engine flag, on arm B only.
    #
    # THE PASS CRITERION IS A LOG FACT: the boot's "strata generate: N native projection
    # matrices, X MiB of weights" must stop reading 188 / 1,474.17. If it still does, the flag
    # did not bind and the leg is void. Declared in log_gate and ENFORCED by
    # port_ab_legs.boot_checks (called by --check) against each boot's own engine log; the exact
    # moved-to value is read by a human from the same line - the harness enforces "it moved",
    # never a particular target count.
    #
    # Shape: the 144k decode leg, arm B only, 2 claim boots (W3t's precedent) + one discarded
    # first-touch boot. The flag is carried by the "notrim" config VARIANT - the same VARIANTS
    # mechanism W3p uses for its serving-shape keys, extended to a bare engine flag in args_add,
    # so no arm base config, tuple value or existing pin moves.
    "W7": {
        "name": "residency axis: arm B with --no-trim-stage-weights (dec144k), gate on the dense "
                "matrix count moving off 188 / 1,474.17 MiB",
        "margins": "explicit",          # the frozen 256/192 tuple, as W5's 144k boots
        "boot_groups": {"dec": ["dec144k"]},
        "legs_per_boot": {"dec": 1},
        "arms": ("B",),                 # the axis lives inside B; see W3t's arm-B precedent
        "boots_per_arm": REPS,
        "warmup_boots": 1,              # one discarded first-touch boot (single arm)
        "budget_s": None,               # derived below
        "contract_budget_s": None,      # the contract predates this window and states no budget
        "gate_metric": "read_tps",
        "delta": None,
        "delta_note": "no pre-registered delta: the knob isolates the residency axis inside arm "
                      "B; its 144k read rate is compared descriptively with B's own 144k claim "
                      "boots (and A's, as context), never pooled and never asserted",
        "request_template": "claim",    # the corpus, cap and request are unchanged; only argv moves
        "config_variant": "notrim",     # args_add --no-trim-stage-weights, nothing else
        # the pass criterion, as the harness enforces it: the pre-knob residency line must be
        # GONE from every W7 boot's engine log.
        "log_gate": {
            "absent": [r"strata generate: 188 native projection matrices, 1474\.17 MiB of "
                       r"weights"],
            "why": "the boot still holds B's 188 matrices / 1,474.17 MiB, so "
                   "--no-trim-stage-weights did not bind: the residency axis was not isolated "
                   "and the leg is void, not a null result",
        },
        "metric_note": "read_tps of the leg's request 1 (the 143,893-token cold prefill), and the "
                       "boot's 'strata generate: N native projection matrices, X MiB of weights' "
                       "line. THE PASS CRITERION IS ENFORCED FROM THE LOG: every W7 boot must "
                       "have stopped printing 'strata generate: 188 native projection matrices, "
                       "1474.17 MiB of weights'; port_ab_legs --check reads each boot's engine "
                       "log (boot_checks, via WINDOWS['W7']['log_gate']) and fails the window if "
                       "the line is still there. The harness gates that the count MOVED; a human "
                       "reads the new N / X off the same line and compares it with A's 301 / "
                       "2,331.54 MiB - the harness does not assert a particular target",
        "poolable_with_claim_legs": False,
        "claim": "NOT A CLAIM LEG and never poolable: it isolates the RESIDENCY axis by turning "
                 "off arm B's default stage-weight trimming for the 144k leg. What it settles is "
                 "whether the dense-matrix residency (188 / 1,474.17 MiB against A's 301 / "
                 "2,331.54 MiB) is part of the 144k engine difference, and only if its own boot "
                 "line moved - a boot that still shows 188 / 1,474.17 is void. At n=2 the "
                 "comparison is DESCRIPTIVE",
        "measurement_caveat": "Read every W7 boot's 'native projection matrices' line FIRST; an "
                              "unchanged 188 / 1,474.17 voids the boot. The rate is B-with-knob, "
                              "never a claim leg.",
    },
    # ---------------------------------------------------------------------------- W8
    # The 58k measurement the harness could not make. Same leg and cap as W3t (a real TG rate
    # at 2,048), but on BOTH arms and with the promoted tuple's memory env (WINDOW_ENV["W8"] =
    # HSA_USERPTR_FOR_PAGED_MEM=0). Without that env the 58k shape faulted 4 times in 7 attempts
    # tonight, so a W8 boot is the first time this harness can ask a 58k question at all.
    #
    # What it is NOT: poolable with W3t (different env), nor with any claim leg. It is a TG rate
    # per arm at n=2, descriptive, plus the fault count that the env exists to reduce.
    "W8": {
        "name": "58k TG at a 2,048 cap, both arms, with the promoted HSA_USERPTR_FOR_PAGED_MEM=0",
        "margins": "explicit",
        "boot_groups": {"pp": ["pp239k-tg2048"]},
        "legs_per_boot": {"pp": 1},
        "arms": ("A", "B"),        # both arms: the point is a 58k rate per engine
        "boots_per_arm": REPS,
        "warmup_boots": 2,          # one first-touch boot per arm
        "budget_s": None,
        "contract_budget_s": None,
        "gate_metric": "gen_tps",
        "delta": None,
        "delta_note": "no pre-registered delta: the contract states none for a 58k TG rate, "
                      "and this window exists to make the measurement possible at all - the "
                      "rate per arm is descriptive and the fault count is the reported outcome",
        "request_template": "prodshape",
        "config_variant": "prodshape",
        "metric_note": "gen_tps of request 2 at the leg's own 2,048 cap, which must clear "
                       "TG_CLAIM_MIN_GENERATED (1,000) or the leg is not a TG measurement; "
                       "every boot's engine log is also read for the XDMA memory-access fault "
                       "the window's env is meant to prevent",
        "poolable_with_claim_legs": False,
        "claim": "NOT POOLABLE with W3t or any claim leg: the env differs from every other "
                 "window, so a W8 rate answers only \"what does this box do at 58k when the "
                 "engine runs production's memory path\". At n=2 it is descriptive.",
        "measurement_caveat": "The env is the DECLARED difference. It is the promoted prod "
                              "value, and applying it to the rest of the harness is the "
                              "operator's decision - so never compare a W8 leg with a leg "
                              "that ran without it.",
    },
    # ---------------------------------------------------------------------------- W3p
    # Operator request 2026-11-24: a PROD-SHAPE TG leg, opt-in and clearly labelled.
    #
    # The problem it measures: every thinking-off leg (W1/W1d/W1f/W3, template enable_thinking
    # false + config reasoning_budget_tokens 0) asks for 1,024 tokens but the model ends its
    # reply at EOS after ~518, so gen_tok never clears TG_CLAIM_MIN_GENERATED. The engine has
    # no EOS suppression (--min-tokens is a conversation-cache threshold, not a generation
    # floor) and no rebuild is wanted, so the only fix available is the shape prod actually
    # serves: the promoted prod config carries reasoning_budget_tokens 2000 and
    # reasoning_effort "high". With thinking on the model works through its budget, so
    # generation runs to the cap instead of stopping at EOS.
    #
    # What it is NOT: a claim leg, and not poolable with anything. It differs from the W3
    # claim leg in the request SHAPE (thinking on, 2,000-token budget) and therefore in the
    # tokens it generates, so a W3p rate may never be pooled with a W3/prefill rate - it is
    # comparable to prod's real serving shape and to nothing else in this harness. Its own
    # window id gives it its own boot keys (W3p-*) and its own config pins, so no W1/W1d/
    # W1f/W3 config, record or pin can be touched by running it.
    #
    # Arm B only: the variant exists to reproduce the PROMOTED PROD PAIR's serving shape
    # (port engine 15d330ea + run/port0218-server). Arm A runs a different server tree with
    # its own reasoning plumbing, so an A leg would answer a different question; booting it
    # would also spend wall clock on a shape nobody serves.
    "W3p": {
        "name": "prod-shape TG leg (thinking ON: reasoning_budget_tokens 2000, effort high; "
                "same 239,663-token frozen corpus and 1,024-token cap)",
        "margins": "explicit",          # as W3: the frozen 256/192 tuple
        "boot_groups": {"pp": ["pp239k-prodshape"]},
        "legs_per_boot": {"pp": 1},
        "arms": ("B",),
        "boots_per_arm": REPS,          # 2 claim-shape boots; descriptive only (see claim)
        "warmup_boots": 1,              # discarded first-touch boot per arm = 1 (arm B only)
        "budget_s": None,               # derived below, W3's arithmetic (same corpus + cap)
        "contract_budget_s": None,      # the contract predates this leg and states no number
        "gate_metric": "gen_tps",
        "delta": None,
        "delta_note": "no pre-registered delta: this leg has no thinking-off counterpart to "
                      "move against, because the thinking-off shape stops at EOS below the "
                      "1,000-generated floor",
        "request_template": "prodshape",   # out/request-template-prodshape.json (its own pin)
        "config_variant": "prodshape",    # port_ab_configs.VARIANTS["prodshape"] overlay
        # explicit, so a summary generator can ask instead of inferring from the variant name
        "poolable_with_claim_legs": False,
        "claim": "NOT A CLAIM LEG and never poolable: thinking is ON here, so the tokens "
                 "generated (the budget keeps generation running to the cap) are a different "
                 "quantity from every thinking-off prefill leg's. Its rates are comparable to "
                 "prod's real serving shape only; any A/B statement it supports is against "
                 "ANOTHER prod-shape boot, never against W1/W1d/W1f/W3.",
        "measurement_caveat": "TG with thinking ON: not poolable with the thinking-off prefill "
                              "legs. The one thing it settles is the earlier failure - a leg "
                              "that must clear TG_CLAIM_MIN_GENERATED can do so on this shape.",
    },
    # ---------------------------------------------------------------------------- W3t
    # Operator request 2026-11-26: a TG rate that can be a LEGITIMATE TG measurement.
    #
    # The failure it fixes: the answer-room rule caps thinking at max_tokens - min(max(512,
    # max_tokens // 4), max_tokens // 2), which is 512 at the contract's 1,024 cap. Six of the
    # twelve W2 legs therefore generated 512-513 tokens, under TG_CLAIM_MIN_GENERATED (1,000),
    # and produced no TG number at all. The question was whether a higher cap can clear the
    # floor in this harness or whether the cap is irrelevant. It is not irrelevant: at
    # max_tokens 2,048 the rule leaves 1,536, and the recorded leg under that cap generated
    # exactly 1,536 tokens (records/W3p-B-pp-r2/B-pp239k-2048.json).
    #
    # So this window is W3p's serving shape - the same 239,663-token frozen corpus, the
    # prod-shape request template and config variant (thinking ON: reasoning_budget_tokens
    # 2,000, effort high), arm B only for the same reason W3p is (the shape is the PROMOTED
    # PROD PAIR's; arm A runs a different server tree with its own reasoning plumbing, so an A
    # leg would answer a different question) - at the ONE declared difference that makes the
    # measurement possible: the leg's cap is 2,048 (LEGS["pp239k-tg2048"], its own shape, so a
    # future window cannot inherit the old 1,024 by accident).
    #
    # Why a new window and not W3p at 2,048: W3p's boots are completed evidence at the 1,024
    # cap. Moving its cap would rewrite what those records mean and re-key nothing, so the rate
    # they measured would silently become a rate measured at another cap. W3t has its own
    # window id (W3t-*), its own configs and pins; no W3p record, config or pin moves.
    #
    # Boots: REPS (2) claim boots on arm B, interleaved in the window's own order, plus one
    # discarded first-touch warmup boot - W3p's arithmetic, W3p's counts. The cap change moves
    # the generation term from 1,024 to 2,048 tokens in the budget derivation below.
    #
    # What it is NOT: a claim leg, and not poolable with W1/W1d/W1f/W3 (or W3p, whose cap is
    # different). Thinking is ON, so the tokens it generates are a different quantity from the
    # thinking-off prefill legs', and its cap is 2,048 where every claim leg runs 1,024. It
    # measures ONE thing the harness could not measure anywhere else: a real TG rate that
    # clears TG_CLAIM_MIN_GENERATED. bench/fault-va/w_tg2048.sh additionally ASSERTS the judge
    # line's generated count is >= 1,000 before it reports anything as a TG rate, and prints
    # "not a TG measurement" and exits non-zero below the floor.
    "W3t": {
        "name": "TG rate at a 2,048-token cap (answer-room leaves 1,536 to generate, so the "
                "1,000-token TG floor is reachable; prod-shape serving, arm B)",
        "margins": "explicit",          # the frozen 256/192 tuple, as W3/W3p
        "boot_groups": {"pp": ["pp239k-tg2048"]},
        "legs_per_boot": {"pp": 1},
        "arms": ("B",),                 # the prod pair's shape; see the W3p rationale above
        "boots_per_arm": REPS,
        "warmup_boots": 1,              # one discarded first-touch boot (arm B only)
        "budget_s": None,               # derived below (W3p's arithmetic at a 2,048 cap)
        "contract_budget_s": None,      # the contract predates this leg and states no number
        "gate_metric": "gen_tps",
        "delta": None,
        "delta_note": "no pre-registered delta: thinking is ON and the cap is 2,048, so neither "
                      "of the contract's pre-registered deltas (prefill 5 %, decode 8 %) was "
                      "stated for this quantity, and no other window measures it. The output is "
                      "a TG rate that clears the floor, plus its full range and memory",
        "request_template": "prodshape",   # thinking ON, no effort override (measured at 2,048)
        "config_variant": "prodshape",     # reasoning_budget_tokens 2000 / effort high
        # what the metric IS: request 2's gen rate at the leg's own 2,048 cap, and the floor is
        # asserted on the judge line's GENERATED count, never assumed from the cap.
        "metric_note": "gen_tps of the leg's request 2 (the cached re-run) at the leg's own "
                       "2,048-token cap; the judge line's GENERATED count must clear "
                       "TG_CLAIM_MIN_GENERATED (1,000) or the leg is not a TG measurement - "
                       "bench/fault-va/w_tg2048.sh asserts it and prints 'not a TG "
                       "measurement' below the floor",
        "poolable_with_claim_legs": False,
        "claim": "NOT A CLAIM LEG and never poolable: the serving shape is prod's (thinking ON, "
                 "2,000-token budget) and the cap is 2,048, so its gen_tps is comparable to "
                 "another W3t boot and to prod's own serving shape - never to a W1/W1d/W1f/W3 "
                 "thinking-off prefill leg, nor to a W3p leg at the 1,024 cap. At n=2 the "
                 "window is DESCRIPTIVE; what it settles is that a legitimate TG rate exists "
                 "and where it lies, not that either arm is faster.",
        "measurement_caveat": "TG with thinking ON at a 2,048 cap: the rate is a real TG rate "
                              "(the floor is met by the cap, not assumed) but it is not "
                              "poolable with any thinking-off claim leg.",
    },
    # ---------------------------------------------------------------------------- W3s
    # Operator request 2026-11-24: a SPAN-INSTRUMENTED prefill leg, to localise WHY the port
    # engine is slower than the fork at 144k prefill (measured A 320.7 vs B 305.6 tok/s, n=2,
    # DESCRIPTIVE). Nothing in this harness has ever carried the engine's own breakdown: all
    # four W1/W2/W3 engine logs of the Phase-2 window hold ZERO "rpcprofile:" lines, because
    # STRATA_ENGINE_SPANS was never set on any leg (git grep: the env appears only at
    # src/prefill/prefill.cpp:3512 and :8694, and no config in out/port-ab-20261123/configs/
    # carries it). A rate difference alone cannot say whether the port lost the time in the
    # layer walk, in intake, in a chunk tail, or outside the run.
    #
    # What it measures: the SAME 144k decode corpus and the SAME 239,663-token corpus the W2
    # decode and W3 legs read, as ONE fresh 32-token request per leg, with
    # STRATA_ENGINE_SPANS=1 in the config env (port_ab_contract.WINDOW_ENV["W3s"], the only
    # env difference from the frozen tuple - see derive()'s window_env hook). The engine then
    # writes "rpcprofile: chunk" per chunk, "rpcprofile: span" per walked layer and
    # "rpcprofile: pass"/"run" per run, which engine_breakdown.py reads.
    #
    # What it is NOT: a speed leg, and not poolable with anything. The spans cost wall time
    # (two clock reads per walked layer, one per chunk, plus a line per layer on stderr), so a
    # W3s tok/s is a number from an INSTRUMENTED run and is never comparable to an
    # uninstrumented leg's. The question it answers is "where does the port's time go", read
    # as shares of each arm's own instrumented wall; the A/B rate it prints is context only.
    # Its own window id gives it its own boot keys (W3s-*) and config pins, so no W1/W1d/W1f/
    # W2/W3/W3p config, record or pin can be touched by running it.
    #
    # Both arms: the difference to localise is between A and B, so a one-arm window would
    # answer nothing. Boot shape is W2's decode boot (one 144k leg per boot) with the W3 pp leg
    # carried in the same boot - both are one fresh request on the same pair, and the pp leg
    # second is the 239k context the fork/port difference was originally seen at.
    "W3s": {
        "name": "span-instrumented prefill (STRATA_ENGINE_SPANS=1): the 144k decode corpus and "
                "the 239,663-token corpus, one fresh request each, to localise the A-vs-B "
                "prefill difference",
        "margins": "explicit",                  # the frozen 256/192 tuple, as every claim boot
        "boot_groups": {"spans": ["dec144k-spans", "pp239k-spans"]},
        "legs_per_boot": {"spans": 2},
        "boots_per_arm": REPS,                  # 2 boots/arm, descriptive only
        "warmup_boots": 2,                      # one discarded first-touch boot per arm
        "budget_s": None,                       # derived below (W2 decode arithmetic + spans)
        "contract_budget_s": None,              # the contract predates this leg
        "gate_metric": "read_tps",
        "delta": None,
        "delta_note": "no pre-registered delta: an instrumented run's wall includes the span "
                      "logging, so its rate is not the quantity any pre-registered delta was "
                      "stated for. The window's output is a SHARE table, not a rate claim",
        # the claim template, unchanged: this window must not also move the request shape, or
        # the breakdown would describe a serving shape nobody measured a rate at
        "request_template": "claim",
        "window_env": dict(WINDOW_ENV["W3s"]),
        "poolable_with_claim_legs": False,
        "claim": "NOT A CLAIM LEG and never poolable: the engine's span logging adds wall time "
                 "(two clock reads per walked layer and one line per layer per chunk), so a "
                 "W3s rate is an instrumented rate and cannot be compared to an uninstrumented "
                 "leg's, nor can an A-vs-B W3s rate difference be read as the size of the "
                 "prefill difference. What the window produces is a per-segment SHARE table "
                 "per arm (engine_breakdown.py), and any statement about where the port loses "
                 "time is a statement about those shares, DESCRIPTIVE at n=2.",
        "measurement_caveat": "Spans are ON: read shares within each arm, never rates across "
                              "arms or against W1/W2/W3.",
    },
}


def window_arms(window):
    """The arms a window boots (both, unless the window names its own)."""
    return tuple(WINDOWS[window].get("arms") or ("A", "B"))

# --------------------------------------------------------------- helper fill (frozen band)
# The helper's own boot line is authoritative: "<rows> rows on <sock> (mirrored N/M slots,
# X GiB, device free at hello Y MiB)". --fill-mib 7000 caps both arms at 7000 MiB shell
# (6.84 GiB reported), which is BELOW the Phase-1 fills of 7.09 GiB (port, 3,816 rows) and
# 7.34 GiB (fork, 3,921 rows) - that is the point of the cap: it narrows the residual fill
# difference. The band is derived from the cap and the Phase-1 row size (1.87-1.92 MiB/row):
# 7000 / 1.92 = 3,646 .. 7000 / 1.87 = 3,743 rows; 6 % either side of the rows leaves room
# for the helper's own startup accounting. The GiB upper bound is 6.90 GiB (7065 MiB): 66 MiB
# over the cap for that accounting, and still far below the Phase-1 fills the cap must catch.
HELPER_FILL_BAND = {
    "rows": [3430, 3970],
    "gib": [6.55, 6.90],
    "arm_drift_max": 0.05,
    "basis": "fill-mib 7000 binds at ~6.84 GiB; Phase-1 row size 1.87-1.92 MiB/row -> "
             "3,646-3,743 rows; rows allow 6 % either side, GiB is 6.55-6.90 (the upper bound "
             "is 66 MiB over the 7,000 MiB cap, for the helper's startup accounting); checked "
             "per boot, never widened",
    "checked_from": "the helper's own boot line (EXPECTED_LINES.boot_helper)",
}

# --------------------------------------------------------------------- measured anchors
PREFILL_TPS = (287.1, 348.2)   # slowest, fastest (239,663-token pair)
DECODE_TPS = (21.6, 22.1)
BOOT_S = (180, 300)
W1_LEG_S = (690, 1150)         # contract's own per-leg range for the 239,663 leg


def _leg_s(tokens: int, cap: int, *, slow: bool) -> float:
    pf = tokens / (PREFILL_TPS[0] if slow else PREFILL_TPS[1])
    gen = cap / (DECODE_TPS[0] if slow else DECODE_TPS[1])
    return pf + gen


def budget_derivation() -> dict:
    """The arithmetic behind every window budget, with each term named and counted.

    The wall clock of a window includes its discarded first-touch boots, so every range here
    counts them. The contract's own numbers (1.5-2.5 h for W1, 1.2-2 h for W3) did not; they
    are kept beside the derivation as contract_budget_s.
    """
    short_fast = (_leg_s(2000, 32, slow=False) + _leg_s(8000, 32, slow=False)
                  + 3 * _leg_s(2000, 64, slow=False))
    short_slow = (_leg_s(2000, 32, slow=True) + _leg_s(8000, 32, slow=True)
                  + 3 * _leg_s(2000, 64, slow=True))
    # a decode boot issues the same 144k prompt twice (fresh, then cached): one prefill plus
    # two 1024-token generations
    dec_fast = _leg_s(144000, 1024, slow=False) + 1024 / DECODE_TPS[1]
    dec_slow = _leg_s(144000, 1024, slow=True) + 1024 / DECODE_TPS[0]
    # the 240k decode boot: 239,663 prefill + the same two generations
    w3_fast = _leg_s(239663, 1024, slow=False) + 1024 / DECODE_TPS[1]
    w3_slow = _leg_s(239663, 1024, slow=True) + 1024 / DECODE_TPS[0]
    # 2 arms x REPS claim boots, plus the discarded boots each window spends
    claim = 2 * REPS                                              # n=2/arm -> 4 claim boots
    w1_total = claim + WINDOWS["W1"]["warmup_boots"]              # 4 claim + 2 warmup = 6
    # W1f is the follow-up: the same boot shape as W1, 3 claim boots per arm plus the same two
    # discarded warmups. Its anchor rates are W1's (same leg, same boot), only the count differs.
    w1f_claim = 2 * WINDOWS["W1f"]["boots_per_arm"]                # 3/arm -> 6 claim boots
    w1f_total = w1f_claim + WINDOWS["W1f"]["warmup_boots"]         # 6 claim + 2 warmup = 8
    # W1d carries the identical boot shape (one 239,663 prefill leg per boot, 2 warmups), so
    # its range is W1's arithmetic and nothing new is claimed about default-margins speed.
    w1d_total = claim + WINDOWS["W1d"]["warmup_boots"]            # 4 claim + 2 warmup = 6
    # per-arm counts become per-window counts: one discarded boot per arm per boot group
    w2_dec_warmup = 2 * WINDOWS["W2"]["decode_warmup"]["boots_per_arm"]   # 2 arms x 1
    w2_sht_pilot = 2 * WINDOWS["W2"]["pilot"]["boots_per_arm"]            # 2 arms x 1
    w2_dec = claim + w2_dec_warmup                                # 4 claim + 2 warmup = 6
    w2_sht = claim + w2_sht_pilot                                 # 4 claim + 2 pilot  = 6
    w3_total = claim + WINDOWS["W3"]["warmup_boots"]              # 4 claim + 2 warmup = 6
    # W3p is W3's leg and W3's corpus on the prod serving shape, one arm only (B): its claim
    # boots are W3's two B reps and it spends one discarded first-touch boot.
    w3p_claim = len([p for p in claim_pairs("W3p")])               # arms(B) x REPS = 2
    w3p_total = w3p_claim + WINDOWS["W3p"]["warmup_boots"]         # 2 claim + 1 warmup = 3
    # W3s is a W2 decode boot plus the W3 pp leg in the SAME boot: the 144k leg's arithmetic
    # and the 239,663 leg's, one boot each (the boot is paid once for both legs). The spans'
    # own logging cost is real but has no measured anchor, so it is planned for by the two
    # discarded first-touch boots and by the leg ranges being the cheapest rate in the table -
    # deliberately, not by an invented per-layer cost.
    w3s_claim = len([p for p in claim_pairs("W3s")])               # both arms x REPS = 4
    w3s_total = w3s_claim + WINDOWS["W3s"]["warmup_boots"]         # 4 claim + 2 warmup = 6
    # W2t is one ttft3 leg per boot and NOTHING else: the same three 2k turns W2's short boot
    # spends, without pp2k/pp8k. Its claim boots are W2's count (both arms x REPS) plus one
    # discarded first-touch warmup per arm.
    w2t_claim = len([p for p in claim_pairs("W2t")])                # both arms x REPS = 4
    w2t_total = w2t_claim + WINDOWS["W2t"]["warmup_boots"]          # 4 claim + 2 warmup = 6
    # W3t is W3p's leg at a 2,048 cap: the prefill term is unchanged, the generation term is
    # the leg's own cap (2,048) twice - the fresh request and the cached re-run - and the boot
    # is paid once. Its own anchors are W3p's; only the cap moves.
    w3t_claim = len([p for p in claim_pairs("W3t")])                # arms(B) x REPS = 2
    w3t_total = w3t_claim + WINDOWS["W3t"]["warmup_boots"]          # 2 claim + 1 warmup = 3
    w3t_fast = _leg_s(239663, 2048, slow=False) + 2048 / DECODE_TPS[1]
    w3t_slow = _leg_s(239663, 2048, slow=True) + 2048 / DECODE_TPS[0]
    # W5 is W4's 144k decode boot, interleaved: four claim boots per arm (the ABBA block at
    # n=4) plus the discarded first-touch boot per arm every prepared two-arm window spends.
    w5_claim = len([p for p in claim_pairs("W5")])                 # both arms x 4 = 8
    w5_total = w5_claim + WINDOWS["W5"]["warmup_boots"]            # 8 claim + 2 warmup = 10
    # W2b is W2's short boot's leg set (2k + 8k + 3-turn TTFT) on the n=4 block's five unfilled
    # slots; no discarded slot is declared, so the count is the claim count.
    w2b_claim = len([p for p in claim_pairs("W2b")])               # B1 A3 B3 B4 A4 = 5
    w2b_total = w2b_claim + WINDOWS["W2b"]["warmup_boots"]         # 5 claim + 0 = 5
    # W6 is one boot carrying pp2k + pp8k + the 144k decode leg, arm B only: two claim boots plus
    # the one discarded first-touch boot. Its per-boot terms are W2's short terms without the
    # TTFT turns, plus W5's decode term.
    w6_boot_fast = _leg_s(2000, 32, slow=False) + _leg_s(8000, 32, slow=False) + dec_fast
    w6_boot_slow = _leg_s(2000, 32, slow=True) + _leg_s(8000, 32, slow=True) + dec_slow
    w6_claim = len([p for p in claim_pairs("W6")])                  # arm B x REPS = 2
    w6_total = w6_claim + WINDOWS["W6"]["warmup_boots"]             # 2 claim + 1 warmup = 3
    # W7 is the 144k decode boot, arm B only: two claim boots plus one discarded first-touch.
    w7_claim = len([p for p in claim_pairs("W7")])                  # arm B x REPS = 2
    w7_total = w7_claim + WINDOWS["W7"]["warmup_boots"]             # 2 claim + 1 warmup = 3
    w8_claim = len([p for p in claim_pairs("W8")])                  # both arms x REPS = 4
    w8_total = w8_claim + WINDOWS["W8"]["warmup_boots"]             # 4 claim + 2 warmup = 6
    w4_total = 4                                                  # 2 cells x 2 boots
    return {
        "anchors": {"prefill_tps": PREFILL_TPS, "decode_tps": DECODE_TPS, "boot_s": BOOT_S,
                    "w1_leg_s": W1_LEG_S, "source": "239,663-token pair + contract text"},
        "W1": {
            "boots": {"claim": claim, "warmup": WINDOWS["W1"]["warmup_boots"],
                      "total": w1_total},
            "terms": str(w1_total) + " boots x (239,663 prefill leg + boot) = 4 claim "
                     "(2 per arm) + 2 warmup; 690-1,150 s per leg, 180-300 s per boot",
            "range_s": [w1_total * W1_LEG_S[0] + w1_total * BOOT_S[0],
                        w1_total * W1_LEG_S[1] + w1_total * BOOT_S[1]],
        },
        "W1f": {
            "boots": {"claim": w1f_claim, "warmup": WINDOWS["W1f"]["warmup_boots"],
                      "total": w1f_total},
            "terms": str(w1f_total) + " boots x (239,663 prefill leg + boot) = 6 claim "
                     "(3 per arm, 1.5x W1's claim count) + 2 warmup; 690-1,150 s per leg, "
                     "180-300 s per boot - W1's anchors, W1's leg, only n differs",
            "range_s": [w1f_total * W1_LEG_S[0] + w1f_total * BOOT_S[0],
                        w1f_total * W1_LEG_S[1] + w1f_total * BOOT_S[1]],
            "note": "the follow-up window: derived from W1's measured anchors, never from a new "
                    "per-boot estimate",
        },
        "W1d": {
            "boots": {"claim": claim, "warmup": WINDOWS["W1d"]["warmup_boots"],
                      "total": w1d_total},
            "terms": str(w1d_total) + " boots x (239,663 prefill leg + boot) = 4 claim "
                     "(2 per arm) + 2 warmup; same shape as W1 (engine-default margins change "
                     "the boot, not the leg)",
            "range_s": [w1d_total * W1_LEG_S[0] + w1d_total * BOOT_S[0],
                        w1d_total * W1_LEG_S[1] + w1d_total * BOOT_S[1]],
            "note": "inherits W1's anchors; a default-margins boot has no separate speed "
                    "anchor and must not be given one before it is measured",
        },
        "W2": {
            "boots": {"decode_claim": claim, "decode_warmup": w2_dec_warmup,
                      "short_claim": claim, "short_pilot": w2_sht_pilot,
                      "total": w2_dec + w2_sht},
            "terms": str(w2_dec) + " decode boots x (144k prefill + 2 x 1024 gen + boot) "
                     "[4 claim + 2 warmup] + " + str(w2_sht) + " short boots x (2k + 8k + "
                     "3-turn TTFT + boot) [4 claim + 2 pilot]",
            "decode_boot_s": [round(dec_fast + BOOT_S[0], 1), round(dec_slow + BOOT_S[1], 1)],
            "short_boot_s": [round(short_fast + BOOT_S[0], 1), round(short_slow + BOOT_S[1], 1)],
            "range_s": [w2_dec * (dec_fast + BOOT_S[0]) + w2_sht * (short_fast + BOOT_S[0]),
                        w2_dec * (dec_slow + BOOT_S[1]) + w2_sht * (short_slow + BOOT_S[1])],
        },
        "W3": {
            "boots": {"claim": claim, "warmup": WINDOWS["W3"]["warmup_boots"],
                      "total": w3_total},
            "terms": str(w3_total) + " boots x (239,663 prefill + 2 x 1024 gen (fresh then "
                     "cached) + boot) = 4 claim + 2 warmup",
            "range_s": [w3_total * (w3_fast + BOOT_S[0]), w3_total * (w3_slow + BOOT_S[1])],
            "note": "the contract states 1.2-2 h for the claim boots; adding the two warmup "
                    "boots and the cached second generation is why the planning range is wider",
        },
        "W3p": {
            "boots": {"claim": w3p_claim, "warmup": WINDOWS["W3p"]["warmup_boots"],
                      "total": w3p_total},
            "terms": str(w3p_total) + " boots x (239,663 prefill + 2 x 1024 gen (fresh then "
                     "cached) + boot) = 2 claim (arm B only) + 1 warmup; W3's arithmetic, "
                     "unchanged - the same corpus and the same cap, only the request shape "
                     "(thinking on) differs",
            "range_s": [w3p_total * (w3_fast + BOOT_S[0]), w3p_total * (w3_slow + BOOT_S[1])],
            "note": "W3's anchors, W3's leg and cap: thinking on changes what the model writes, "
                    "not the wall-clock terms (a 2,000-token thinking budget is inside the "
                    "1,024-token cap the leg sets, so the generation still ends at the cap)",
        },
        "W3s": {
            "boots": {"claim": w3s_claim, "warmup": WINDOWS["W3s"]["warmup_boots"],
                      "total": w3s_total},
            "terms": str(w3s_total) + " boots x (144k prefill + 239,663 prefill + boot) = 4 claim "
                     "(2 per arm) + 2 warmup; the 144k leg without its two cached generations "
                     "(a 32-token tail) and no cached re-run anywhere",
            # the 144k term is the decode boot's prefill without its two 1,024-token
            # generations; the pp term is W3's prefill without its generations either
            "range_s": [w3s_total * (144000 / PREFILL_TPS[1] + 239663 / PREFILL_TPS[1]
                                     + 64 / DECODE_TPS[1] + BOOT_S[0]),
                        w3s_total * (144000 / PREFILL_TPS[0] + 239663 / PREFILL_TPS[0]
                                     + 64 / DECODE_TPS[0] + BOOT_S[1])],
            "note": "W1/W2/W3's measured prefill anchors; the span logging's own cost has no "
                    "measured anchor on this rig and is NOT estimated into the range - the "
                    "range is a planning floor, and a window that overruns it is evidence "
                    "about the span cost, not a harness defect",
        },
        "W4": {
            "boots": {"total": w4_total},
            "terms": str(w4_total) + " boots x (144k prefill + 2 x 1024 gen + boot)",
            "range_s": [w4_total * (dec_fast + BOOT_S[0]), w4_total * (dec_slow + BOOT_S[1])],
        },
        # W2t: one ttft3 leg per boot. The three turns are the SAME 2k turns W2's short boot
        # spends; the pp2k/pp8k legs are absent, which is why its boot is cheaper than W2's.
        "W2t": {
            "boots": {"claim": w2t_claim, "warmup": WINDOWS["W2t"]["warmup_boots"],
                      "total": w2t_total},
            "terms": str(w2t_total) + " boots x (3 turns of the TTFT leg's own 2k prompt + "
                     "boot) = 4 claim (2 per arm) + 2 warmup; the span/trace logging's own "
                     "cost is NOT estimated into the range",
            "range_s": [w2t_total * (3 * _leg_s(2000, 64, slow=False) + BOOT_S[0]),
                        w2t_total * (3 * _leg_s(2000, 64, slow=True) + BOOT_S[1])],
            "note": "W2's measured prefill/decode anchors, W2's short boot minus pp2k/pp8k; "
                    "the admission trace adds a stderr line per admission and has no measured "
                    "cost on this rig, so the range is a planning floor, not a ceiling",
        },
        # W3t: W3p's leg at a 2,048 cap - the prefill term is unchanged, the generation term is
        # the leg's own cap twice (fresh + cached re-run), one boot paid once, arm B only.
        "W3t": {
            "boots": {"claim": w3t_claim, "warmup": WINDOWS["W3t"]["warmup_boots"],
                      "total": w3t_total},
            "terms": str(w3t_total) + " boots x (239,663 prefill + 2 x 2048 gen (fresh then "
                     "cached) + boot) = 2 claim (arm B only) + 1 warmup; W3p's arithmetic with "
                     "the leg's own 2,048 cap in place of 1,024",
            "range_s": [w3t_total * (w3t_fast + BOOT_S[0]),
                        w3t_total * (w3t_slow + BOOT_S[1])],
            "note": "the generation term is the DECLARED cap (2,048), not the 1,536 the "
                    "answer-room rule leaves: planning counts the request's ceiling, and a leg "
                    "that stops earlier is shorter, never longer",
        },
        # W5: W4's 144k decode boot, four claim boots per arm plus one discarded first-touch
        # boot per arm. Nothing new is claimed about a per-boot cost.
        "W5": {
            "boots": {"claim": w5_claim, "warmup": WINDOWS["W5"]["warmup_boots"],
                      "total": w5_total},
            "terms": str(w5_total) + " boots x (144k prefill + 2 x 1024 gen + boot) = 8 claim "
                     "(4 per arm) + 2 warmup; W2's/W4's 144k leg arithmetic",
            "range_s": [w5_total * (dec_fast + BOOT_S[0]), w5_total * (dec_slow + BOOT_S[1])],
            "note": "identical per-boot terms to W4's cell and W2's decode boot. The budget "
                    "counts the two warmup slots the contract's two-arm windows spend, although "
                    "bench/fault-va/w_noise144k.sh fires claim rows only - the window's planner "
                    "never understates a run",
        },
        # W2b: W2's short boot, five boots - the n=4 block's unfilled slots, no discarded slot.
        "W2b": {
            "boots": {"claim": w2b_claim, "warmup": WINDOWS["W2b"]["warmup_boots"],
                      "total": w2b_total},
            "terms": str(w2b_total) + " boots x (2k + 8k + 3-turn TTFT + boot) = 5 claim "
                     "(A=2, B=3: B's extra boot replaces the dead slot) + 0 discarded",
            "range_s": [w2b_total * (short_fast + BOOT_S[0]),
                        w2b_total * (short_slow + BOOT_S[1])],
            "note": "W2's measured short-boot anchors; the continuation adds boots, not a new "
                    "per-boot cost",
        },
        # W6: one boot carries the three knob shapes, arm B only.
        "W6": {
            "boots": {"claim": w6_claim, "warmup": WINDOWS["W6"]["warmup_boots"],
                      "total": w6_total},
            "terms": str(w6_total) + " boots x (2k + 8k + 144k decode leg + boot) = 2 claim "
                     "(arm B) + 1 warmup; W2's short terms without the TTFT turns, plus W5's "
                     "decode term",
            "range_s": [w6_total * (w6_boot_fast + BOOT_S[0]),
                        w6_total * (w6_boot_slow + BOOT_S[1])],
            "note": "the knob changes which kernel class serves the same corpora; its own cost "
                    "has no measured anchor on this rig and is NOT estimated into the range - the "
                    "range is a planning floor, not a ceiling",
        },
        # W7: the 144k decode boot, arm B only.
        "W7": {
            "boots": {"claim": w7_claim, "warmup": WINDOWS["W7"]["warmup_boots"],
                      "total": w7_total},
            "terms": str(w7_total) + " boots x (144k prefill + 2 x 1024 gen + boot) = 2 claim "
                     "(arm B) + 1 warmup; W5's 144k decode terms",
            "range_s": [w7_total * (dec_fast + BOOT_S[0]), w7_total * (dec_slow + BOOT_S[1])],
            "note": "no-trim keeps more dense weights resident; whether that adds load or "
                    "cross-card traffic has no measured anchor, so the range is W5's decode boot "
                    "unchanged",
        },
        # W8: W3t's leg, both arms, at the same cap - the prefill and generation terms are W3t's,
        # doubled for the second arm, plus the two first-touch warmups.
        "W8": {
            "boots": {"claim": w8_claim, "warmup": WINDOWS["W8"]["warmup_boots"],
                      "total": w8_total},
            "terms": str(w8_total) + " boots x (239,663 prefill + 2 x 2048 gen + boot) = 4 claim "
                     "(2 per arm) + 2 warmup; W3t's arithmetic, two arms",
            "range_s": [w8_total * (w3t_fast + BOOT_S[0]), w8_total * (w3t_slow + BOOT_S[1])],
            "note": "same per-boot cost as W3t; the memory env adds no measured cost (the "
                    "promoted-fix journal found none) and the range is W3t's unchanged",
        },
    }


def margins_mode(window):
    """How this window's configs carry the VRAM reserves.

    "explicit"       - derive() writes --vram-reserve-mib / --vram-reserve-later-mib from
                       TUPLE (256/192), the frozen Phase-2 tuple.
    "engine-default" - derive() REMOVES both flags (ensure_absent), so the engine's own
                       defaults apply. See the W1d entry for what that changes on this rig and
                       why such a result is not attributable to the reserves alone.
    """
    return WINDOWS[window].get("margins", "explicit")


def config_variant(window):
    """The port_ab_configs.VARIANTS overlay this window's configs carry (None for the claim
    windows). W3p names "prodshape"; every other window names nothing, so its config is the
    frozen claim tuple unchanged."""
    return WINDOWS[window].get("config_variant")


def request_template(window):
    """Which frozen request template this window's legs send: "claim" (request-template.json,
    thinking off, the sampling/template every claim leg pins) or a named variant file
    (W3p: "prodshape" -> request-template-prodshape.json, thinking ON).

    The file NAME is fixed here so a leg can never be handed the wrong one by accident: the
    claim template is the one every existing record was measured with, and a window that wants
    another has to say which.
    """
    return WINDOWS[window].get("request_template") or "claim"


def claim_pairs(window):
    """(arm, rep) in boot order for the window's CLAIM boots.

    W1f is the one prepared window at n=3/arm (its own ABBA-continued order, A B B A A B);
    every n=2 window keeps INTERLEAVE_PAIRS, so its boot order cannot move. A window that
    names its own arms (W3p: arm B only, the prod pair's shape) keeps only those rows: the
    order is the frozen one, the absent arm's boots are dropped, and no rep is renumbered
    (W3p boots B r1 and B r2, exactly as W3's B rows are, so a rep number never means two
    different things across windows).
    """
    pairs = tuple(WINDOWS[window].get("interleave_pairs") or INTERLEAVE_PAIRS)
    arms = window_arms(window)
    return tuple((arm, rep) for arm, rep in pairs if arm in arms)


def shapes_of(window):
    """Every measured leg shape of a window, in boot-group order."""
    return [shape for shapes in WINDOWS[window]["boot_groups"].values() for shape in shapes]


# Self-check (2026-11-26): a leg that is declared to make a TG claim must be able to CLEAR the
# TG floor at the cap it is declared with. This is the silent-pass guard the W2 failure taught:
# gen_tokens() reads the SHAPE's max_tokens, so reusing a shape whose cap is under the floor in
# a new window (pp239k's plain 1,024 int) would keep the old cap, generate ~512 real tokens and
# leave the window quietly without a TG number. Fails at import, before any boot is spent.
for _window in WINDOWS:
    for _shape in shapes_of(_window):
        if claims_tg(_shape, _window):
            assert gen_tokens(_shape, _window) >= TG_CLAIM_MIN_GENERATED, (
                _window + "/" + _shape + " is declared to make a TG claim at a cap of "
                + str(gen_tokens(_shape, _window)) + " tokens, under the "
                + str(TG_CLAIM_MIN_GENERATED) + "-token floor: the leg cannot generate enough "
                "to be a TG measurement. Declare a shape whose own max_tokens clears the floor "
                "(see pp239k-tg2048) instead of inheriting a smaller cap.")

# ... and the one leg that exists BECAUSE of that rule: its cap is 2,048, it is a tg leg, and
# the answer-room rule leaves it 1,536 tokens to generate (measured 1,536 generated on exactly
# this shape at exactly this cap). Any edit that lowers it fails here, not at a boot.
assert gen_tokens("pp239k-tg2048", "W3t") == 2048 and kind_for("pp239k-tg2048", "W3t") == "tg", (
    "pp239k-tg2048 must stay a tg leg at a 2,048-token cap: that cap is what the answer-room "
    "rule leaves 1,536 of, and 1,536 is what the measured leg generated. Lowering it to 1,024 "
    "brings back the 512-token thinking cap that left six W2 legs with no TG number.")


def window_budget_s(window: str) -> list[int]:
    """The planning budget: ALWAYS the derived range (it includes the discarded boots)."""
    return [int(x) for x in budget_derivation()[window]["range_s"]]


def window_contract_budget_s(window: str):
    return WINDOWS[window]["contract_budget_s"]


# -------------------------------------------------------------------------- claim rule
# n=2/arm (operator directive 2026-11-23 evening). 2v2 has C(4,2) = 6 allocations and a
# minimum exact two-sided p = 0.33 (1/6 + 1/6): NO interval at this n reaches 90 % (or 95 %),
# so NOTHING this window produces can be a claim. Its honest outputs are the per-leg rates,
# full ranges and memory; a direction may be noted and must carry UNCONFIRMED. "confirm",
# "no difference" and "within delta" are all unsupported here. A follow-up window at n>=3
# (3v3: C(6,3)=20, min p = 0.10) restores the 90 % exact/HL rule stated in level/method.
CLAIM = {
    "level": 0.90,
    "level_note": "the level applies to a FOLLOW-UP window at n>=3 only; at n=2/arm the "
                  "minimum exact two-sided p is 0.33, so no 90 % (or 95 %) interval exists",
    "method": "exact / Hodges-Lehmann two-sided interval at n>=3 per arm for a follow-up "
              "window (3v3 gives C(6,3)=20 allocations, minimum exact p = 0.10). This window "
              "is n=2/arm: 2v2 gives C(4,2)=6 allocations, minimum exact two-sided p = 0.33, "
              "and the outputs are DESCRIPTIVE-ONLY",
    "outputs": ["descriptive: per-leg rates, full ranges, memory beside speed",
                "directional observation, explicitly marked UNCONFIRMED"],
    "confirm_when": "NOT SUPPORTED at n=2/arm (no interval reaches 90 %); a follow-up window "
                    "at n>=3 confirms only when its 90 % interval excludes 0 AND exceeds the "
                    "pre-registered delta",
    "within_delta_clause": "NOT SUPPORTED at n=2/arm. In a FOLLOW-UP window at n>=3 'within "
                           "+/-delta' is licensed ONLY when the entire 90% interval lies "
                           "inside +/-delta; a wide interval straddling the delta boundary is "
                           "INDETERMINATE, not 'within 5%'",
    "never": ["'confirm' at n=2/arm", "'no difference'", "'within delta' at n=2/arm",
              "'engine faster' before W4 decides"],
    "follow_up": "any claim (confirm, no difference, within delta) requires a FOLLOW-UP window "
                 "at n>=3 per arm; this window's records are that window's baseline and are "
                 "descriptive only",
    "report": "median + full range, speed beside memory, boot-state confounds named, every "
              "comparison labelled descriptive-only",
    "delta_pre_registered": {
        "prefill_read_tps": 0.05,
        "decode_gen_tps": 0.08,
        "short_pp_read_tps": "from the W2 pilot (per shape, frozen before the claim legs)",
        "short_pp_gen_tps": "from the W2 pilot",
        "ttft_turn1_s": "from the W2 pilot",
        "ttft_inter_turn_s": "from the W2 pilot",
    },
    "n_per_arm": REPS,
    "interleave": list(INTERLEAVE),
    "claim_window": "W1f",
    "claim_window_note": "W1f is the FOLLOW-UP at n=3/arm (arm B re-pinned to 15d330ea on "
                         "2026-11-24): 3v3 gives C(6,3)=20 allocations and a minimum exact "
                         "two-sided p = 0.10, so level/method/confirm_when above apply to W1f "
                         "and to no n=2 window. W1's four records are the pre-amendment "
                         "baseline it is read against and are never pooled into it.",
}

# The W2 pilot's delta slots. Null until port_ab_legs.py --freeze-pilot W2 fills them from the
# pilot records; the claim legs fail closed while any is null (a claim leg must never run on
# an unfrozen delta).
PILOT_DELTA_KEYS = {
    "pp2k": {"read_tps": None, "gen_tps": None},
    "pp8k": {"read_tps": None, "gen_tps": None},
    "ttft3": {"ttft_turn1_s": None, "inter_turn_s": None},
}


def pilot_deltas_template():
    return {"frozen": False, "frozen_at": None, "window": "W2",
            "source": "records of the W2 pilot boots (group sht, rep 0), 1 boot per arm",
            "deltas": {k: dict(v) for k, v in PILOT_DELTA_KEYS.items()},
            "samples": {}}


# --------------------------------------------------------------- prerequisite 0 (pre-boot)
PREREQ0 = {
    "mem_available_gib_min": 15,
    "nonengine_rss_gib_max": 8,
    "single_process_rss_gib_warn": 2,
    "stage_cores": [3, 5, 7, 9, 11, 13, 15],
    "core_hot_fraction": 0.5,
    "cache_free_gib_min": 40,
    "in_window_min_avail_gib": 12,   # SPEC-ab9 guard, recorded not gated during a leg
    "note": "pre-boot only: during a leg min_avail_mib is RECORDED against the expected "
            "9-12 GiB serving band, never gated",
}

# ------------------------------------------------------------- lines a leg/boot must show
# boot_tuple is PARSED as flag/value pairs, never matched in order: the engine argv's order
# is spec, reserve, reserve-later, dflash-block, and an order-sensitive regex silently matches
# nothing when it changes.
EXPECTED_LINES = {
    "judge": r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+)(?: of (\d+))? read in "
             r"(\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)",
    "judge_tail": r"drafts accepted (\d+) of (\d+), (\d+) checkpoints helper=reqs=(\d+) "
                  r"rows=(\d+) bytes=(\d+) timeouts=(\d+) fallbacks=(\d+)",
    "boot_started": r"engine started: ",
    "boot_helper": r"expert-helper: (\d+) rows on .* \(mirrored \d+/\d+ slots, ([\d.]+) GiB",
    "boot_helper_proxy": r"expert-helper proxy: (\d+) experts on .* \(fill report\)",
    "boot_cache": r"strata generate: expert cache (\d+) slots",
    "boot_split": r"layer split: .* runs layers 30-47",
    "boot_fs": r"foresight swap: .*granted (\d+) slots.*leaving (\d+) MiB",
    "dflash": r"dflash: .* trained block (\d+)",
    # The low-VRAM warning, in EVERY wording a server writes it. The three known spellings:
    #   fork server:  "... VRAM free with everything loaded - LOW: its window graphs ..."
    #   port server:  "<n> MiB of the card's memory are free at the start of this request.
    #                  ... Below 512 MiB the driver can move GPU memory to system RAM ..."
    #   older port:   "WARNING: only <n> MiB of VRAM free at the start of this request
    #                  (below 512 MiB): ..."
    # The count is a CONDITION count (how often a request started with too little VRAM), not a
    # fingerprint of one server's log format: matching only " - LOW:" counted 1 line on both
    # arms of W2 while arm A printed the #2065 wording twice and arm B the reworded sentence
    # twice (logs/W2-A-dec-r0-boot.log vs logs/W2-B-dec-r0-boot.log), so "LOW 1 vs 1" reported
    # equal conditions where the two arms' logs were simply spelled differently. No known line
    # matches two of the alternatives (measured over all 548 logs under out/), so the
    # alternatives cannot double-count one warning. "below 512 MiB" is deliberately
    # lower-case: the reworded port sentence spells it "Below 512 MiB" and is counted by its
    # own alternative, so making this case-insensitive would count that one line twice.
    "low_warning": r" - LOW:|below 512 MiB|are free at the start of this request",
    "non_finite": r"non-finite logits",
    "gpu_fault": r"Memory access fault by GPU node-",
    "restart": r"pair supervisor:.*(restart|recovered|recovering|exited)",
}

# Gates per window: (name, predicate in words). The leg runner implements them.
GATES = {
    "prefill": ["judge line present with reused == 0 (cold prompt, no cache reuse)",
                "served prompt-N equal across arms for the same shape (truncation guard)",
                "no non-finite logits; no GPU memory-access fault; no supervisor restart in the boot",
                "the engine's own 'engine started:' line carries the frozen tuple (parsed "
                "flag/value pairs: spec 5, reserves 256/192, dflash-block 7, helper slots 4,600)",
                "the helper's boot line reports a fill inside the frozen band, and the arms' "
                "fills differ by no more than the band's drift limit"],
    "decode": ["judge line present, gen_tps parsed from request 2, drafts accepted/total recorded",
               "helper reqs/rows/bytes and timeouts=0 fallbacks=0 recorded",
               "same discard gate as prefill (tuple, fill band, restart, fault fingerprint)"],
    "ttft": ["per-turn first-token time from the server's own event stream (first_token - queued) "
             "and from the client's first streamed delta; both recorded",
             "inter-turn wall = the NEXT turn's first token - the PREVIOUS turn's finish "
             "(not the client's idle gap)",
             "same discard gate; turn 1 must be a cold prefill of the TTFT leg's own corpus"],
}

# The one line the contract takes from the shell, kept next to the numbers it belongs to.
PREFLIGHT_NOTE = ("A-engine+B-server boots only with arm A's config (no --conversation-spill-mib); "
                  "the port tuple fed verbatim to the fork engine exits 2 at argv. See the "
                  "preflight section of the manifest.")
