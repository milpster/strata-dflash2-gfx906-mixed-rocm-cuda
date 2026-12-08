#!/usr/bin/env python3
"""Audit 2026-12-08: adversarial line set for the shipped DONE / GENERATION_TICK patterns."""
import re
import importlib.util, pathlib
spec = importlib.util.spec_from_file_location("ps", "/mnt/srcds/Strata/tools/mixed_gpu/pair_supervisor.py")
ps = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps)

cases = [
    # (line, must_disarm, why)
    ("[strata] done: 4 tokens in 1 s (42.9 tok/s) (length, cancel=False), expert cache 91.2% hit", True, "real done line (gen1)"),
    ("strata generate: done: 12 tokens", False, "engine-side wording is not anchored"),
    ("done: 12 tokens", False, "no [strata] anchor"),
    ("[strata] done: ", True, "bare emitter prefix only"),
    ("[strata] thinking: 30 of budget 49152 (max 65536) tokens, 30.5 tok/s, 71 s", True, "real phase tick (capped budget)"),
    ("[strata] thinking: 31 of max 65536 tokens, 30.2 tok/s, 21 s", True, "phase tick, no budget"),
    ("[strata] writing a tool call: execute: 119 of max 65536 tokens, 28.0 tok/s, 75 s", True, "real tool-call tick (digits in phase name)"),
    ("[strata] thinking capped at 4 of max_tokens 8 to leave room for the answer (budget 60000)", True, "real capped preamble (gen1/gen2)"),
    ("[strata] thinking capped at 49152 of max_tokens 65536 to leave room for the answer", False, "TRUNCATED capped line (test at :355) must not disarm"),
    ("[strata] thinking capped at 4 of max_tokens 8 to leave room", False, "fragment without suffix"),
    ("[strata] thinking limited to 8192 of max_tokens 16384 so the answer has room (\"answer_room\": false in the config turns this off)", True, "real limited preamble"),
    ("[strata] thinking limited to 8192 of max_tokens 16384", False, "truncated limited line must not disarm"),
    ("[strata] thinking limited to 8192 of max_tokens 16384 so the answer has", False, "truncated mid-suffix"),
    ("[strata] the reply reached max tokens while still thinking, so it has no answer", False, "post-done advisory"),
    ("[strata] reading the prompt: 53 of 58 tokens, 1 s so far", False, "read tick, not a disarm"),
    ("strata serve: prompt 57 tokens = 0 reused + 57 read in 2090 ms (27.3 tok/s), 4 generated", True, "engine summary (REQUEST_DONE)"),
    ("strata serve: prompt chunk auto: 16384 tokens", False, "chunk line must not match REQUEST_DONE"),
]
bad = 0
for line, want, why in cases:
    got = bool(ps.DONE.search(line) or ps.REQUEST_DONE.search(line) or ps.GENERATION_TICK.search(line))
    ok = got == want
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} disarm={int(got)} want={int(want)}  {why:58s} {line[:80]}")
print(f"\n{bad} mismatch(es)")
