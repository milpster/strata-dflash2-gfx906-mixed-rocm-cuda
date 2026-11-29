# round 3 - plan, knobs and two spec notes

Window 2026-11-29, round 3. Binary 6bb8a5067b8d2ae5 (round-2 pin, unchanged), helper 9d16742d, port 8009,
harness ab9_driver.py + the round-1 guards (1 Hz sampler, VmHWM, /proc/meminfo, text probes, boot-cache capture).

## The event (item A) - named, quantified, turned off

The 144,423-token request inside the round-2 cold walls is the HOST's reasoning-budget wrap-up continuation
(serve/server.py #123): the OpenAI frontend sends reasoning_effort=high from the server config; the thinking
reaches the answer_room cap (512 of max_tokens 1024, server.py:5515); the host then issues a SECOND native
generation INSIDE the same API request whose prompt is the first prompt plus the 530 thinking tokens:
143,893 + 530 = 144,423. It is not a second client request.

Why thinking ran at all: the parity body sent a TOP-LEVEL "enable_thinking": false, which the OpenAI frontend
does not read (it reads chat_template_kwargs), while "reasoning_effort": "low" was read and keeps thinking on.

Turned off for every round-3 leg by the pinned request template configs/request-template.json:
  {"temperature": 0, "enable_thinking": false, "reasoning_effort": "none",
   "chat_template_kwargs": {"enable_thinking": false}, "stream": false}
"none" is in the frontend's EFFORT table (None -> {"enable_thinking": false}), so both fields agree and the
config's "high" is not applied (with_shared skips it when chat_template_kwargs pins enable_thinking).
Recorded cost per leg from round 2 (not inferred): R2 16.69 s, R3 4.93 s, O0 4.24 s (warm leg); R0/R1 none -
the continuation fires only when the thinking actually reaches 512, so it was a lottery, not a constant.

## Note 1: the R2b/R3b COLD_FILL knob in the round-3 table contradicts the leg's own label

The table gives R2b COLD_FILL=2 and calls it "the n=2 rep of R2"; R2 ran COLD_FILL=3 (hard, non-evictable
pins). COLD_FILL=2 is R1's arm (evictable). Both readings are run and both are reported:
  R2b / R3b  COLD_FILL=2  exactly as tabled
  R2c / R3c  COLD_FILL=3  the same n=2 rep with R2's and R3's own knob, i.e. the arm that won (-36.0 % disk)
Decision rule 3 is answered for the nominated tuple from R2c/R3c and for the tabled legs from R2b/R3b.

## Note 2: leg D as sized cannot exceed the feasibility line - the knob is a ceiling, not a target

STRATA_COLD_FILL_MAX_MIB is applied as cap = min(cap, max_mib << 20) (generate.cpp:17144), and cap is already
usable - lent - ring - blob - slack. On this tuple that is 14.88 GiB, below 18432 MiB, so the leg fills to
14.88 GiB - exactly R2's fill - and the post-prompt refill still fits by construction. The leg is run as
tabled and whatever it prints is the answer: either the dump fires (and the arithmetic is checked against it)
or it survives and the leg measures that the refusal is unreachable through this knob.

## Legs

  D   COLD_FILL=3 MAX_MIB=18432            dump leg, 512-1024 TG, cold + warm
  R2b COLD_FILL=2                          as tabled
  R3b COLD_FILL=2 + STRATA_POOL_READ_WINDOW=8   as tabled
  R2c COLD_FILL=3                          rep of R2
  R3c COLD_FILL=3 + STRATA_POOL_READ_WINDOW=8   rep of R3

Same corpus (dec144k.ctx796618.bin, sha 6559450...), same max_tokens 1024, same two requests per leg (cold,
then the same prompt warm), same probes, same boot path (diag_boot.sh with WANT_SHA), same stop path.

Judging (decision rule 3): read tok/s, prefill wall, disk bytes. NOT gen, NOT acceptance, NOT the wall - the
wall is decomposed by decompose.py so the event term is explicit on every leg.
