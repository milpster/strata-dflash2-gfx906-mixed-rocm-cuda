#!/usr/bin/env python3
"""test_guard_verdict.py - synthetic engine logs that make guard_verdict.py prove itself.

Seventeen cases, including the two an independent lane reported as misclassified: an expected
seam whose ptr equals the fault address (must be NEGATIVE, and name the seam), and a fault in a
boot that printed no guard evidence while another boot did (must be GUARD ABSENT: arming is per
segment).

Fixtures only: no boot, no GPU, nothing on :8009.  Every file lands under
bench/fault-va/out/guard-verdict/ (gitignored), together with the expected exit code in
EXPECTED.json so the demonstration is reproducible rather than remembered.

Usage: test_guard_verdict.py [--dir DIR] [--run]

  --run  write the fixtures, then exercise every case and check BOTH the exit code and the verdict
         word against EXPECTED.json.  Exit status is 1 if any case disagrees.
"""
import argparse
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out" / "guard-verdict"   # gitignored: fixtures are generated, never committed

STAMP = "[strata] 2026-11-26 16:00:00 engine started: /tmp/fixture/strata --serve"
DELIM = "strata generate: file tier (experts.bin): pool 40 GiB, 44.9 GiB available"
HDR = "load_hparams: fixture log"


def boot(banner):
    return "%s\n%s\n%s\n" % (HDR, STAMP, DELIM.replace(": pool", ": %s, pool" % banner))


def hit(where, ptr, offset, base, nbytes, detail="layer=0 expert=0", copy_bytes=None):
    """A guard line.  copy_bytes= appends the new engine build's 'bytes=<n>' copy length."""
    if copy_bytes is not None:
        detail = "%s bytes=%d" % (detail, copy_bytes)
    return ("strata ptr-guard: HOST POINTER IN DEVICE PATH: where=%s ptr=%s offset=%d "
            "pool_base=%s pool_bytes=%d detail=%s\n" % (where, ptr, offset, base, nbytes, detail))


def cap(where, n=4):
    return ("strata ptr-guard: expected seam where=%s capped at %d lines (a known host handoff); "
            "further hits are counted, not printed\n" % (where, n))


def fault(node, agent, addr):
    return ("Memory access fault by GPU node-%d (Agent handle: %s) on address %s. "
            "Reason: Page not present or supervisor privilege.\n" % (node, agent, addr))


POOL_BASE = "0x7f4c90000000"
POOL_BYTES = 42949672960                     # 40 GiB
FAULT_ADDR = "0x7f4ca2dc0000"                # inside the pool range (offset 0x12dc0000)
TRUE_WHERE = "generate:adapt_copy_h2d.device_alias"

ARMED_RUNNER = (
    "[diag] guard arrived: STRATA_PTR_GUARD=1 (read from /proc/4242/environ)\n"
    "[diag]   HSA_USERPTR_FOR_PAGED_MEM=0 present (the production memory path)\n")
DISARMED_RUNNER = (
    "[diag] ABORT: STRATA_PTR_GUARD is ABSENT from /proc/4242/environ\n"
    "[diag]        an unguarded run would look like a clean result; no read was fired\n")


FIXTURES = {}


def fixture(name, *, log, expected_exit, expected_verdict, runner=None, note="", nul=False,
            manifest=None, expect=None, manifest_missing=False):
    """manifest= writes a native_experts.txt for --manifest; expect= asserts JSON fields.

    manifest_missing=True passes --manifest with a path that does not exist, to prove exit 2.
    """
    FIXTURES[name] = {
        "log": log.encode("utf-8"),
        "runner": None if runner is None else runner.encode("utf-8"),
        "manifest": None if manifest is None else manifest.encode("utf-8"),
        "manifest_missing": manifest_missing,
        "expected_exit": expected_exit,
        "expected_verdict": expected_verdict,
        "expect": expect or {},
        "note": note,
        "nul": nul,
    }


# 1 --------------------------------------------------------------- true hit: ptr equals the fault address
fixture("true-hit",
        log=boot("one")
        + "strata generate: profile loaded\n"
        + hit(TRUE_WHERE, FAULT_ADDR, 0x12DC0000, POOL_BASE, POOL_BYTES,
              detail="layer=7 expert=142")
        + fault(2, "0x124099d0", FAULT_ADDR),
        runner=ARMED_RUNNER, expected_exit=3, expected_verdict="TRUE HIT",
        note="the guard's ptr is the fault address: where= names the call site that leaked")

# 2 -------------------------------------------- negative: expected seams present, fault is a device VA
fixture("negative",
        log=boot("one")
        + hit("pool_adapter:blob_parts", "0x7f4c90001000", 0x1000, POOL_BASE, POOL_BYTES)
        + hit("pool_store:acquire", "0x7f4c90002000", 0x2000, POOL_BASE, POOL_BYTES)
        + hit("expert_source:fetch.src", "0x7f4c90003000", 0x3000, POOL_BASE, POOL_BYTES,
              detail="layer=3 expert=9")
        + cap("generate:pin_blobs.register", 4)
        + hit("generate:pin_blobs.register", "0x7f4c90004000", 0x4000, POOL_BASE, POOL_BYTES)
        # a device VA that happens to sit inside the pool's host range, and NO guard line names it
        + fault(2, "0x124099d0", "0x7f4c98016abc"),
        runner=ARMED_RUNNER, expected_exit=4, expected_verdict="UNRESOLVED",
        note="old-format log: no bytes= copy length anywhere, so containment cannot be tested")

# 3 ---------------------------------------------------------------- no fault: guard ran, nothing fought
fixture("no-fault",
        log=boot("one")
        + hit("pool_adapter:blob_stable", "0x7f4c90010000", 0x10000, POOL_BASE, POOL_BYTES)
        + hit("pool_store:acquire", "0x7f4c90011000", 0x11000, POOL_BASE, POOL_BYTES)
        + "strata generate: 1 cold read returned 200 in 18.4 s\n"
        + "strata serve: request completed\n",
        runner=ARMED_RUNNER, expected_exit=0, expected_verdict="NO FAULT",
        note="arming proven by the runner AND by the hits; no fault line")

# 3b ------- armed, no fault, and not a single guard line (a run that never handed a pool pointer)
fixture("armed-clean-no-lines",
        log=boot("one")
        + "strata generate: 1 cold read returned 200 in 17.9 s\n",
        runner=ARMED_RUNNER, expected_exit=0, expected_verdict="NO FAULT",
        note="arming proven, no fault, zero guard lines: a clean NO FAULT, not a missing instrument")

# 4 ------------------------------------------------------ instrument not armed: a fault, zero guard lines
fixture("not-armed",
        log=boot("one")
        + "strata generate: profile loaded\n"
        + fault(2, "0x124099d0", FAULT_ADDR),
        runner=DISARMED_RUNNER, expected_exit=5, expected_verdict="GUARD ABSENT",
        note="no 'strata ptr-guard:' line at all; proves nothing about the pointer path")

# 5 ------------------------------------------------- two engine starts: one true hit, one that is not
fixture("two-boots",
        log=boot("boot one")
        + hit(TRUE_WHERE, FAULT_ADDR, 0x12DC0000, POOL_BASE, POOL_BYTES,
              detail="layer=11 expert=233")
        + fault(2, "0x124099d0", FAULT_ADDR)                        # true hit, boot 1
        + "strata generate: boot one continued after the fault\n"
        + boot("boot two")                      # a second engine start appended to the same file
        + hit("pool_store:acquire", "0x7f4c9000a000", 0xA000, POOL_BASE, POOL_BYTES)
        + "strata generate: boot two served 1 read\n"
        + fault(1, "0x159c0410", "0x7f6646368000")                  # negative, boot 2
        + "strata generate: boot two ended\n",
        runner=ARMED_RUNNER, expected_exit=3, expected_verdict="TRUE HIT",
        note="two engine starts, two faults judged separately; exit 3 because a true hit exists")

# 6 --------------------------------------------- hex case: a decimal-equivalent print must still compare
fixture("hex-case",
        log=boot("one")
        # the guard prints lowercase, the fault prints UPPERCASE hex
        + hit(TRUE_WHERE, "0x7f4ca2dc0000", 0x12DC0000, POOL_BASE, POOL_BYTES)
        + fault(2, "0x124099d0", "0x7F4CA2DC0000"),
        runner=ARMED_RUNNER, expected_exit=3, expected_verdict="TRUE HIT",
        note="0x7f4ca2dc0000 == 0x7F4CA2DC0000 == 140725922103296, compared as integers")

fixture("decimal-case",
        log=boot("one")
        # the guard prints the pointer in decimal, the kernel prints it in hex: same address
        + hit(TRUE_WHERE, str(int(FAULT_ADDR, 16)), 0x12DC0000, POOL_BASE, POOL_BYTES)
        + fault(2, "0x124099d0", "0x7f4ca2dc0000"),
        runner=ARMED_RUNNER, expected_exit=3, expected_verdict="TRUE HIT",
        note="179967126568960 in decimal and 0x7f4ca2dc0000 in hex compare through int(), never str()")

# 7 ----------------------------------------------------- NUL bytes interleaved with real lines
fixture("nul-bytes",
        log=boot("one")
        + "strata generate: vision reader wrote a partial line\x00\x00\x00\n"
        + hit(TRUE_WHERE, FAULT_ADDR, 0x12DC0000, POOL_BASE, POOL_BYTES)
        + "strata generate: junk\x00run of NULs\x00\x00 inside one line\n"
        + fault(2, "0x124099d0", FAULT_ADDR),
        runner=ARMED_RUNNER, expected_exit=3, expected_verdict="TRUE HIT", nul=True,
        note="7 NUL bytes stripped first; the guard and fault lines still parse")

# 7b -------- a shared log: the pointer that matches lives in ANOTHER boot, so it must not be borrowed
fixture("cross-segment",
        log=boot("boot one")
        + fault(2, "0x124099d0", FAULT_ADDR)            # boot 1 faults, with no guard line of its own
        + boot("boot two")
        + hit(TRUE_WHERE, FAULT_ADDR, 0x12DC0000, POOL_BASE, POOL_BYTES)
        + "strata generate: boot two clean\n",
        runner=ARMED_RUNNER, expected_exit=5, expected_verdict="GUARD ABSENT",
        note="a hit printed in boot 2 must never answer boot 1's fault, and arming is per segment: "
             "boot 1 printed no guard evidence, so its fault is GUARD ABSENT, not a negative")

# 8a -------------------- an expected seam whose ptr IS the fault address and whose offset reconciles
fixture("expected-hit",
        log=boot("one")
        + hit("pool_store:acquire", FAULT_ADDR, 0x12DC0000, POOL_BASE, POOL_BYTES,
              detail="layer=5 expert=77")
        + fault(2, "0x124099d0", FAULT_ADDR),
        runner=ARMED_RUNNER, expected_exit=4, expected_verdict="UNRESOLVED",
        note="case (a): an EXPECTED seam never scores TRUE HIT; the matching seam is printed, and "
             "with no bytes= the containment test cannot run")

# 8b ------------ an expected seam whose ptr matches but whose offset does NOT reconcile -> ambiguous
fixture("expected-ambiguous",
        log=boot("one")
        # offset 0x1000 with base 0x7f4c90000000 reconciles to a DIFFERENT address than the ptr field
        + hit("pool_store:acquire", FAULT_ADDR, 0x1000, POOL_BASE, POOL_BYTES)
        + fault(2, "0x124099d0", FAULT_ADDR),
        runner=ARMED_RUNNER, expected_exit=4, expected_verdict="UNRESOLVED",
        note="expected-seam ptr equality is not a true hit; the line is listed, not dropped, and "
             "with no bytes= the containment test cannot run")

# 16 ---------- case (a) as reported: expected seam, ptr equals the fault address, offset reconciles
fixture("case-a-expected-seam",
        log=boot("one")
        + hit("pool_store:acquire", "0x7f4ca2dc0000", 0x12DC0000, POOL_BASE, POOL_BYTES)
        + fault(2, "0x124099d0", "0x7f4ca2dc0000"),
        runner=ARMED_RUNNER, expected_exit=4, expected_verdict="UNRESOLVED",
        note="independent-lane case (a): expected-seam ptr equality must not be TRUE HIT; the seam "
             "is named, and with no bytes= the containment test cannot run")

# 17 ---------- case (b) as reported: a fault in boot 2, no guard line in boot 2, one proof of arming
fixture("case-b-segment-arming",
        log=boot("boot one")
        + hit("pool_store:acquire", "0x7f4c9000a000", 0xA000, POOL_BASE, POOL_BYTES)
        + "strata generate: boot one clean\n"
        + boot("boot two")
        + "strata generate: boot two serves\n"
        + fault(1, "0x159c0410", "0x7f6646368000"),
        runner=ARMED_RUNNER, expected_exit=5, expected_verdict="GUARD ABSENT",
        note="independent-lane case (b): a boot that printed no guard evidence cannot yield a "
             "NEGATIVE; arming is judged per segment")

# 18 ------------- CONTAINED: the fault address is INSIDE a copy range whose length was recorded
FILL = "generate:refill.lease_fill"
fixture("contained-mid-range",
        log=boot("one")
        # a 2,662,400-byte copy from blob start 0x7f4ca2d80000; the fault is 262,144 bytes into it
        + hit(FILL, "0x7f4ca2d80000", 0x12D80000, POOL_BASE, POOL_BYTES,
              detail="layer=47 expert=210 slot=1943 fill=queued_staged", copy_bytes=2662400)
        + fault(2, "0x124099d0", "0x7f4ca2dc0000"),
        runner=ARMED_RUNNER, expected_exit=3, expected_verdict="CONTAINED",
        note="exact equality fails but a guarded copy-source range contains the address")

# 18b ------ the same shape as 18, but the OLD engine build: no bytes= token at all
fixture("no-bytes-old-format",
        log=boot("one")
        + hit(FILL, "0x7f4ca2d80000", 0x12D80000, POOL_BASE, POOL_BYTES,
              detail="layer=47 expert=210 slot=1943 fill=queued_staged")
        + fault(2, "0x124099d0", "0x7f4ca2dc0000"),
        runner=ARMED_RUNNER, expected_exit=4, expected_verdict="UNRESOLVED",
        note="old-format log: the guard line is a blob start with no copy length, so containment "
             "cannot be tested - neither confirmed nor excluded")

# 32a ---- conversation:<site>: an exact ptr match there is an expected seam, never TRUE HIT
fixture("conversation-exact",
        log=boot("one")
        + hit("conversation:kv_save", FAULT_ADDR, 0x12DC0000, POOL_BASE, POOL_BYTES,
              detail="role=src buf=kv_cache in_pool=1")
        + fault(2, "0x124099d0", FAULT_ADDR),
        runner=ARMED_RUNNER, expected_exit=4, expected_verdict="UNRESOLVED",
        expect={"faults.0.ambiguous_lines.0.expected_seam": True,
                "faults.0.matched_lines": [], "faults.0.containments": []},
        note="conversation: is an expected seam: exact ptr equality is listed, not scored as a "
             "TRUE HIT; with no bytes= the containment test cannot run")

# 32b ---- conversation:<site>: an address inside its recorded range is CONTAINED, site named
fixture("conversation-contained",
        log=boot("one")
        + hit("conversation:kv_load", "0x7f4ca2d80000", 0x12D80000, POOL_BASE, POOL_BYTES,
              detail="role=dst buf=kv_cache in_pool=1", copy_bytes=0x80000)
        + fault(2, "0x124099d0", "0x7f4ca2dc0000"),   # 0x40000 into the range
        runner=ARMED_RUNNER, expected_exit=3, expected_verdict="CONTAINED",
        expect={"faults.0.containments.0.where": "conversation:kv_load",
                "faults.0.containments.0.role": "dst",
                "faults.0.containments.0.buf": "kv_cache",
                "faults.0.containments.0.offset_in_range": 0x40000},
        note="a conversation-cache copy operand contains the fault address: CONTAINED, site+role "
             "named, offset inside the range reported")

# 32c ---- an in_pool=0 operand still participates: out-of-pool is the case that matters
fixture("conversation-out-of-pool",
        log=boot("one")
        + hit("conversation:kv_restore", "0x7f6646360000", 0x0, "0x7f6600000000", POOL_BYTES,
              detail="role=src buf=restore_scratch in_pool=0", copy_bytes=0x20000)
        + fault(1, "0x159c0410", "0x7f6646368000"),
        runner=ARMED_RUNNER, expected_exit=3, expected_verdict="CONTAINED",
        expect={"faults.0.containments.0.where": "conversation:kv_restore",
                "faults.0.containments.0.in_pool": "0",
                "faults.0.containments.0.offset_in_range": 0x8000},
        note="in_pool=0 must not exclude the line: an out-of-pool copy operand containing the "
             "fault address is CONTAINED")

# 19 ------- the upper bound is EXCLUSIVE: addr == ptr + bytes is outside the range
fixture("contained-boundary",
        log=boot("one")
        + hit(FILL, "0x7f4ca2d80000", 0x12D80000, POOL_BASE, POOL_BYTES,
              detail="layer=47 expert=210 slot=1943 fill=queued_staged", copy_bytes=0x40000)
        + fault(2, "0x124099d0", "0x7f4ca2dc0000"),   # exactly ptr + bytes
        runner=ARMED_RUNNER, expected_exit=4, expected_verdict="OUTSIDE GUARDED RANGES",
        note="ptr <= addr < ptr + bytes: the upper bound is exclusive, so ptr + bytes is outside")

# 20 ------- exact equality outranks containment, even when the same line carries a long range
fixture("contained-exact-start",
        log=boot("one")
        + hit(FILL, "0x7f4ca2dc0000", 0x12DC0000, POOL_BASE, POOL_BYTES,
              detail="layer=47 expert=210 slot=1943 fill=queued_staged", copy_bytes=2662400)
        + fault(2, "0x124099d0", "0x7f4ca2dc0000"),
        runner=ARMED_RUNNER, expected_exit=3, expected_verdict="TRUE HIT",
        note="addr == ptr is a TRUE HIT, which takes precedence over CONTAINED")

# 21 ------- two faults: one contained, one outside; both reported, exit 3 because one is contained
fixture("two-faults-contained-and-outside",
        log=boot("one")
        + hit(FILL, "0x7f4ca2d80000", 0x12D80000, POOL_BASE, POOL_BYTES,
              detail="layer=47 expert=210 slot=1943 fill=queued_staged", copy_bytes=2662400)
        + fault(2, "0x124099d0", "0x7f4ca2dc0000")     # contained (262,144 into the range)
        + "strata generate: still running\n"
        + fault(1, "0x159c0410", "0x7f6646368000"),    # far outside every recorded range
        runner=ARMED_RUNNER, expected_exit=3, expected_verdict="CONTAINED",
        note="each fault keeps its own verdict; one containment sets exit 3")

# 22 ------- a bytes= line printed AFTER the fault cannot contain it
fixture("bytes-after-fault",
        log=boot("one")
        + fault(2, "0x124099d0", "0x7f4ca2dc0000")
        + hit(FILL, "0x7f4ca2d80000", 0x12D80000, POOL_BASE, POOL_BYTES,
              detail="layer=47 expert=210 slot=1943 fill=queued_staged", copy_bytes=2662400),
        runner=ARMED_RUNNER, expected_exit=4, expected_verdict="OUTSIDE GUARDED RANGES",
        note="ordering: a range printed after the crash cannot describe the copy that faulted")

# 8c ---------------------------------------------------------- a fault line with no printed address
fixture("fault-no-address",
        log=boot("one")
        + hit("pool_store:acquire", "0x7f4c9000a000", 0xA000, POOL_BASE, POOL_BYTES)
        + fault(1, "0x1", "").replace(" on address . Reason: Page not present or supervisor privilege.",
                                       "")
        + "\n",
        runner=ARMED_RUNNER, expected_exit=2, expected_verdict="UNDECIDABLE",
        note="a fault with no address can be neither a true hit nor a negative; exit 2")

# 7c --------------- the guard aborts at a seam, so the run ends before any kernel fault is printed
fixture("aborted",
        log=boot("one")
        + hit(TRUE_WHERE, FAULT_ADDR, 0x12DC0000, POOL_BASE, POOL_BYTES)
        + "strata ptr-guard: aborting (STRATA_PTR_GUARD_ABORT=1)\n",
        runner=ARMED_RUNNER, expected_exit=3, expected_verdict="ABORTED",
        note="no fault line because the guard aborted first: exit 3 (a host pointer was caught) but "
             "NOT 'NO FAULT', and the word is not TRUE HIT because no address was compared")

# 8 ------------------------------------------- a guard line that looks like one but does not parse
fixture("unparsed",
        log=boot("one")
        + hit(TRUE_WHERE, FAULT_ADDR, 0x12DC0000, POOL_BASE, POOL_BYTES)
        # (a) missing fields entirely
        + ("strata ptr-guard: HOST POINTER IN DEVICE PATH: where=pool_adapter:blob_parts "
           "ptr=garbage offset=0xZZ pool_base=%s pool_bytes=%d\n" % (POOL_BASE, POOL_BYTES))
        # (b) all six fields present, but the numbers are not addresses
        + ("strata ptr-guard: HOST POINTER IN DEVICE PATH: where=pool_store:acquire "
           "ptr=not-a-pointer offset=NaN pool_base=?? pool_bytes=lots detail=(x)\n")
        # (c) a ptr-guard-tagged line of a form this parser does not know
        + "strata ptr-guard: something new the parser has never seen\n"
        + fault(2, "0x124099d0", FAULT_ADDR),
        runner=ARMED_RUNNER, expected_exit=3, expected_verdict="TRUE HIT",
        note="every unparsable line is reported with its raw text, never dropped")


# 24 ------------------------------------------------ --manifest: every recorded length agrees
MANIFEST_HEAD = "# strata native experts v4: layer gu_type d_type offset blob_bytes ...\n"
MANIFEST_OK = (MANIFEST_HEAD
               + "47 23 20 48929177600 2662400 3978036288 4423681088 3506177088 pack.gguf\n"
               + "46 23 20 0 2662400 1 2 3 pack.gguf\n")
fixture("manifest-match",
        log=boot("one")
        + hit(FILL, "0x7f4ca2d80000", 0x12D80000, POOL_BASE, POOL_BYTES,
              detail="layer=47 expert=210 slot=1943 fill=queued_staged", copy_bytes=2662400)
        + "strata ptr-guard: dedup summary: distinct where+offset=1 reused=0 suppressed_hits=0 "
          "ceiling_reached=0 ceiling_skips=0\n",
        manifest=MANIFEST_OK, expected_exit=0, expected_verdict="NO FAULT",
        expect={"manifest.result": "LENGTHS MATCH MANIFEST", "manifest.checked": 1,
                "manifest.mismatch_count": 0},
        note="the recorded copy length equals the manifest's blob_bytes for its layer")

# 25 ------------------------------------------- --manifest: one recorded length disagrees -> exit 2
fixture("manifest-mismatch",
        log=boot("one")
        + hit(FILL, "0x7f4ca2d80000", 0x12D80000, POOL_BASE, POOL_BYTES,
              detail="layer=47 expert=210 slot=1943 fill=queued_staged", copy_bytes=2662401)
        + "strata ptr-guard: dedup summary: distinct where+offset=1 reused=0 suppressed_hits=0 "
          "ceiling_reached=0 ceiling_skips=0\n",
        manifest=MANIFEST_OK, expected_exit=2, expected_verdict="LENGTH MISMATCH",
        expect={"manifest.result": "LENGTH MISMATCH", "manifest.mismatch_count": 1,
                "manifest.mismatches.0.line": 4,
                "manifest.mismatches.0.manifest_blob_bytes": 2662400},
        note="a wrong copy length invalidates the containment premise: exit 2 when no fault answer "
             "is stronger")

# 25b ---- a mismatch never overrides a CONTAINED answer: the fault verdict is the stronger code
fixture("manifest-mismatch-contained",
        log=boot("one")
        + hit(FILL, "0x7f4ca2d80000", 0x12D80000, POOL_BASE, POOL_BYTES,
              detail="layer=47 expert=210 slot=1943 fill=queued_staged", copy_bytes=2662401)
        + fault(2, "0x124099d0", "0x7f4ca2dc0000"),
        manifest=MANIFEST_OK, expected_exit=3, expected_verdict="CONTAINED",
        expect={"manifest.result": "LENGTH MISMATCH", "manifest.mismatch_count": 1},
        note="exit 3 is kept because the fault verdict is stronger; the mismatch is reported")

# 26 -------------------- --manifest: layer= but no bytes= is UNCHECKED, not a mismatch, exit stays 0
fixture("manifest-unchecked-line",
        log=boot("one")
        + hit(FILL, "0x7f4ca2d80000", 0x12D80000, POOL_BASE, POOL_BYTES,
              detail="layer=47 expert=210 slot=1943 fill=queued_staged")
        + "strata ptr-guard: dedup summary: distinct where+offset=1 reused=0 suppressed_hits=0 "
          "ceiling_reached=0 ceiling_skips=0\n",
        manifest=MANIFEST_OK, expected_exit=0, expected_verdict="NO FAULT",
        expect={"manifest.checked": 0, "manifest.unchecked_no_bytes": 1,
                "manifest.mismatch_count": 0, "manifest.result": "LENGTHS MATCH MANIFEST"},
        note="an old-format line has layer= but no bytes=: counted unchecked, never a mismatch")

# 27 ------------------------------------------------- --manifest: the file does not exist -> exit 2
fixture("manifest-missing",
        log=boot("one")
        + hit(FILL, "0x7f4ca2d80000", 0x12D80000, POOL_BASE, POOL_BYTES,
              detail="layer=47 expert=210 slot=1943 fill=queued_staged", copy_bytes=2662400),
        manifest_missing=True, expected_exit=2, expected_verdict=None,
        note="a missing manifest is a usage error: exit 2 before anything is analysed")

# 28 ------------- the guard's own dedup output: 'repeated:' is a repeat, not a hit and not unparsed
REPEATED = ("strata ptr-guard: repeated: where=pool_store:acquire offset=0x1a0871000 "
            "ptr=0x7f0fd1671000 hits=3\n")
SUMMARY = ("strata ptr-guard: dedup summary: distinct where+offset=2 reused=1 suppressed_hits=2 "
           "ceiling_reached=0 ceiling_skips=0\n")
fixture("dedup-repeated",
        log=boot("one")
        + hit("pool_store:acquire", "0x7f4c90001000", 0x1000, POOL_BASE, POOL_BYTES,
              detail="layer=1 expert=2 slot=3")
        + REPEATED
        + SUMMARY,
        expected_exit=0, expected_verdict="NO FAULT",
        expect={"guard.unparsed": [], "guard.repeat_line_count": 1,
                "dedup.repeat_lines": 1, "dedup.repeated_hits": 2,
                "dedup.summary_present": True, "dedup.summary.reused": 1,
                "guard.wheres.0.repeat_lines": 1, "guard.wheres.0.repeated_hits": 2},
        note="repeated: is counted under its where as repeats and never treated as a hit candidate")

# 29 ------------------------------- the ceiling notice: recognised, and marks output as a lower bound
CEILING = ("strata ptr-guard: dedup ceiling of 65536 distinct offsets reached: NEW offsets are no "
           "longer printed, this seam's output is a LOWER BOUND\n")
fixture("dedup-ceiling",
        log=boot("one")
        + hit("pool_store:acquire", "0x7f4c90001000", 0x1000, POOL_BASE, POOL_BYTES)
        + CEILING
        + "strata ptr-guard: dedup summary: distinct where+offset=65536 reused=0 suppressed_hits=0 "
          "ceiling_reached=1 ceiling_skips=12\n",
        expected_exit=0, expected_verdict="NO FAULT",
        expect={"dedup.ceiling_present": True, "dedup.summary.ceiling_reached": 1,
                "dedup.summary.skips": 12, "guard.unparsed": [],
                "guard.wheres.0.count_is_lower_bound": True},
        note="the ceiling notice is recognised and every seam's distinct count becomes a lower bound")

# 30 --------------------------- a hard fault kills the process before atexit: no summary must be said
fixture("dedup-no-summary",
        log=boot("one")
        + hit(FILL, "0x7f4ca2d80000", 0x12D80000, POOL_BASE, POOL_BYTES,
              detail="layer=47 expert=210 slot=1943 fill=queued_staged", copy_bytes=2662400)
        + fault(2, "0x124099d0", "0x7f4ca2dc0000"),
        expected_exit=3, expected_verdict="CONTAINED",
        expect={"dedup.summary_present": False},
        note="no dedup summary proves nothing about repeats: a hard fault exits before atexit")

# 31 ------------------------- only a genuinely unknown ptr-guard form is still reported as unparsed
fixture("dedup-unknown-form",
        log=boot("one")
        + hit("pool_store:acquire", "0x7f4c90001000", 0x1000, POOL_BASE, POOL_BYTES)
        + REPEATED
        + SUMMARY
        + CEILING
        + "strata ptr-guard: a form this parser has never seen\n",
        expected_exit=0, expected_verdict="NO FAULT",
        expect={"guard.unparsed.0.line": 8, "guard.repeat_line_count": 1},
        note="the three dedup forms are parsed; only the unknown form remains unparsed")


def build(root):
    root.mkdir(parents=True, exist_ok=True)
    index = {}
    for name, f in FIXTURES.items():
        log = root / ("%s.engine.log" % name)
        log.write_bytes(f["log"])
        entry = {"log": str(log), "expected_exit": f["expected_exit"],
                 "expected_verdict": f["expected_verdict"], "note": f["note"],
                 "nul_bytes": f["log"].count(b"\x00")}
        if f["runner"] is not None:
            run = root / ("%s.runner.log" % name)
            run.write_bytes(f["runner"])
            entry["runner"] = str(run)
        if f["manifest"] is not None:
            man = root / ("%s.manifest.txt" % name)
            man.write_bytes(f["manifest"])
            entry["manifest"] = str(man)
        if f["manifest_missing"]:
            entry["manifest"] = str(root / ("%s.DOES-NOT-EXIST.txt" % name))
            entry["manifest_missing"] = True
        entry["expect"] = f["expect"]
        index[name] = entry
    (root / "EXPECTED.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


def run(root, index):
    """Run the analyser over every fixture and check the exit code AND the verdict word."""
    import subprocess
    tool = HERE / "guard_verdict.py"
    bad = 0
    for name, e in index.items():
        cmd = ["python3", str(tool), e["log"], "--json", str(root / (name + ".json"))]
        if e.get("runner"):
            cmd += ["--runner-log", e["runner"]]
        if e.get("manifest"):
            cmd += ["--manifest", e["manifest"]]
        p = subprocess.run(cmd, capture_output=True, text=True)
        out = root / (name + ".json")
        if not out.exists() and e.get("manifest_missing"):
            # the tool refuses an unreadable manifest BEFORE analysing, so there is no JSON
            ok = p.returncode == e["expected_exit"] and "manifest" in (p.stderr or "")
            bad += 0 if ok else 1
            print("%-20s rc=%-2d exp=%-2d %-22s %s" % (name, p.returncode, e["expected_exit"],
                                                      "usage/refused", "PASS" if ok else "FAIL"))
            continue
        rep = json.loads(out.read_text())
        verdict = rep["verdict"]
        ok = p.returncode == e["expected_exit"] and verdict == e["expected_verdict"]
        detail = ""
        for path, want in (e.get("expect") or {}).items():
            got = rep
            for key in path.split("."):
                if isinstance(got, list) and key.isdigit():
                    got = got[int(key)] if int(key) < len(got) else None
                elif isinstance(got, dict):
                    got = got.get(key)
                else:
                    got = None
            if got != want:
                ok = False
                detail += " [%s=%r want %r]" % (path, got, want)
        bad += 0 if ok else 1
        print("%-20s rc=%-2d exp=%-2d %-22s exp=%-22s %s%s"
              % (name, p.returncode, e["expected_exit"], verdict, e["expected_verdict"],
                 "PASS" if ok else "FAIL", detail))
    print("%d fixture(s), %d failure(s)" % (len(index), bad))
    return 0 if not bad else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(OUT))
    ap.add_argument("--run", action="store_true",
                    help="also run guard_verdict.py over every fixture and check its exit code")
    a = ap.parse_args()
    root = pathlib.Path(a.dir)
    index = build(root)
    for name, e in index.items():
        print("%-20s exit %d  %-12s %s" % (name, e["expected_exit"], e["expected_verdict"],
                                           root / ("%s.engine.log" % name)))
    print("index: %s" % (root / "EXPECTED.json"))
    if a.run:
        print()
        return run(root, index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
