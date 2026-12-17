from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path("/mnt/srcds/Strata")
LADDER = ROOT / "run/pp-opt-warm-temp0-20261214/window3"
FROZEN = ROOT / "run/pp-opt-isolated-20261212"
FROZEN_RUN = FROZEN / "runs/part3b_b_scan_policy_off_2_retry"
# THE FASTEST MEASURED TWO-PASS BASIS ON THE PINNED ENGINE IS A DIFFERENT RUN FROM
# FROZEN_RUN, AND THE DIFFERENCE IS EXACTLY THE TWO TUNABLES THAT DECIDED IT.
# FROZEN_RUN (part3b_b_scan_policy_off_2_retry) is the scan-off REPRODUCIBILITY arm:
# STRATA_POOL_SCAN_RESIST=0 and STRATA_PREFILL_ATOMICS=not_allowed.  The saved fastest
# two-pass configuration on d995df88 is part3b_b, whose own config declares
# STRATA_POOL_SCAN_RESIST=1, STRATA_PREFILL_CPU_SHARE=auto, STRATA_PREFILL_HELPER=1 and
# carries NEITHER STRATA_PREFILL_ATOMICS NOR STRATA_IQ_MT_MIN.  The two configs are
# otherwise identical on every workload-bearing flag (77 args, --loop-passes 2,
# --prefill 16384, --spec 5, --suffix-draft 0, --dflash-block 7, --pcie-frac 0), and
# they differ only in those two env values and the conversation-cache path, which the
# cache-off transform drops.  A speed window must therefore measure part3b_b's tuple,
# not inherit the reproducibility arm's negations, so the arm below reads the saved
# fastest basis verbatim.  Legacy variants keep FROZEN_RUN and every gate that was
# written for it.
FASTEST_RUN = FROZEN / "runs/part3b_b"
FASTEST_ARM = "fastest_looped_speed"
# The values the saved fastest basis declares, restated here as the thing the running
# process is checked AGAINST.  prepare() proves the saved config still says the same,
# so this is a declaration that can be falsified, never a copy that drifts silently.
FASTEST_DECLARED_ENV = {
    "STRATA_POOL_SCAN_RESIST": "1",
    "STRATA_PREFILL_CPU_SHARE": "auto",
    "STRATA_PREFILL_HELPER": "1",
}
# Absence is a requirement, not an omission: an inherited value in the caller's shell
# would silently change the tuple this window reports, so the boot gate fails closed
# when either key is present on the engine process.
FASTEST_REQUIRED_ABSENT_ENV = ("STRATA_PREFILL_ATOMICS", "STRATA_IQ_MT_MIN")
LAUNCHER = ROOT / "launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh"
STOP_ALL = ROOT / "stop-all.sh"
ENGINE = Path("/mnt/srcds/Strata-wt-stack-s123-r2/build-stage-bin/rpcw-hip/strata")
ENGINE_SHA = "d995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2"
HELPER_REL = "rpcw-cuda/strata-expert-helper"
HELPER_SHA = "bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b"
PROD_ENGINE = ROOT / "run/candidate-pin-20261210-elide-devbuf/rpcw-hip/strata"
PROD_ENGINE_SHA = "54af717a24a0353758252c25ff43c5555fff05c26062f84daae73875f8cd8126"
ROCBLAS = Path("/home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1")
ROCBLAS_SHA = "2689620a99fa1ceafe7e5acbeb9e628ba6e366f64b71210a45e56143b84c9aab"
HEALTH = "http://127.0.0.1:8009/health"
MODEL = "swift-1.5-ud-iq3xxs-managed"
FROZEN_PAYLOAD_SHA = "1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581"
FROZEN_TOKEN_SHA = "2e24229a3f20a8d54b9e3183958675b7fbf20a38180929e3ec96323e4fd9154b"
FROZEN_TOKEN_COUNT = 699
# A LEG NOW DECLARES WHY IT RUNS, AND THE PURPOSE FIXES ITS REQUIRED SAMPLING.
# The operator's instruction of 2026-12-16 is "make sure to measure all speeds at
# temp 1 and default sampling params".  There are therefore two legitimate leg
# purposes with two different required temperatures, and two values only.  The
# regime items that stay fixed are the 154734-token prompt, two loops and no
# quality regression.
# A leg's purpose is DECLARED where the leg is configured (LEG_PURPOSES_BY_NAME,
# beside LEG_NAMES) and recorded in the leg record.  It is never inferred from the
# temperature observed, so a leg that declares a purpose and then sends a different
# temperature FAILS instead of being reinterpreted.  Both requirements are exact
# equality checks against a named constant and both fail closed: a missing or
# unparseable temperature is a failure, not a pass.  The zero constant below is
# unchanged and is still the determinism requirement; the one constant is added
# beside it, and neither is repurposed.  Oracle ruling, 2026-12-16.
LEG_PURPOSE_SPEED = "speed"
LEG_PURPOSE_DETERMINISM = "determinism"
LEG_PURPOSES = (LEG_PURPOSE_SPEED, LEG_PURPOSE_DETERMINISM)
REGIME_REQUEST_TEMPERATURE = 0.0
REGIME_SPEED_REQUEST_TEMPERATURE = 1.0
LEG_PURPOSE_REQUIRED_TEMPERATURE = {
    LEG_PURPOSE_SPEED: REGIME_SPEED_REQUEST_TEMPERATURE,
    LEG_PURPOSE_DETERMINISM: REGIME_REQUEST_TEMPERATURE,
}
# FIVE WARM LEGS, the same default as the plain runner.  The operator's
# repetition rule is five warm legs reported individually beside the mean and the
# spread, so warmup and the two existing repeats keep their names and two repeats
# extend the tuple in the same convention.  warmup stays graded; nothing here is a
# discarded warm-up, and a caller that needs fewer legs can still pass its own list
# to run_legs and judge.
LEG_NAMES = ("warmup", "warm_repeat_1", "warm_repeat_2", "warm_repeat_3",
             "warm_repeat_4")
# EACH LEG'S PURPOSE IS DECLARED HERE, WITH ITS NAME, before any request exists.
# Every leg this window runs is a SPEED leg under the operator's instruction of
# 2026-12-16; the DETERMINISM purpose stays declared as a value of its own because
# the token-identity comparisons still require it, and the map accepts it per name.
# Nothing reads a purpose off a temperature: a name missing from this map, or
# carrying a value outside LEG_PURPOSES, is refused by leg_purpose_for before a
# body is built, so a leg can never run without saying why it runs.
# Declared name by name for all five legs, so this map and LEG_NAMES are two
# independent statements that must agree; the harness compares them as sets and
# fails if they ever disagree.  Each new leg carries the same purpose as the legs
# that were already here, and warmup carries it too.
LEG_PURPOSES_BY_NAME = {
    "warmup": LEG_PURPOSE_SPEED,
    "warm_repeat_1": LEG_PURPOSE_SPEED,
    "warm_repeat_2": LEG_PURPOSE_SPEED,
    "warm_repeat_3": LEG_PURPOSE_SPEED,
    "warm_repeat_4": LEG_PURPOSE_SPEED,
}


def leg_purpose_for(name: str) -> str:
    # Fail-closed lookup: an undeclared or misspelled purpose raises instead of
    # defaulting, so a misconfigured window cannot be reinterpreted from what it
    # happened to send.
    purpose = LEG_PURPOSES_BY_NAME.get(name)
    if purpose not in LEG_PURPOSES:
        raise ValueError(
            f"leg {name!r} declares purpose {purpose!r}; expected one of {LEG_PURPOSES}")
    return purpose
# Explicit speed policies; unlisted arms take the legacy baseline route.
ATTN_SWIZZLE = "STRATA_GFX906_ATTN_QUERY_SWIZZLE"
ATTN_REDUCE12 = "STRATA_GFX906_ATTN_REDUCE12"
ATTN_LANECELL = "STRATA_ATTN_LANECELL"
ATTN_SWITCHES = (ATTN_SWIZZLE, ATTN_REDUCE12, ATTN_LANECELL)
ATTN_TRACES = (ATTN_SWIZZLE + "_TRACE", ATTN_REDUCE12 + "_TRACE")
# The alternate merge is reachable on gfx906 and can change speed without changing tokens.
ATTN_MERGE_V2 = "STRATA_ATTN_MERGE_V2"
ATTN_KEYS = ATTN_SWITCHES + ATTN_TRACES + (ATTN_MERGE_V2,)
ATTN_BASIS_SHA = "93fbacbc4007d737a4920b3e1a06e6eaf1b211b7542db62c12f9d72ed4f2fff9"
ARM_REGISTRY = {
    FASTEST_ARM: ("speed", FASTEST_RUN, {}),
    "part3e_swizzle": ("shared", FASTEST_RUN, {ATTN_SWIZZLE: "1"}),
    "part3e_swizzle_reduce12": ("shared", FASTEST_RUN, {ATTN_SWIZZLE: "1", ATTN_REDUCE12: "1"}),
    "part3e_lanecell": ("shared", FASTEST_RUN, {ATTN_LANECELL: "1"}),
}
ARM_ROUTES = {"baseline": None, "speed": "timed_speed", "shared": "timed_speed"}
SHARED_VARIANTS = tuple(v for v, (role, _, _) in ARM_REGISTRY.items() if role == "shared")


def uses_speed_route(variant: str | None) -> bool:
    role, _, _ = ARM_REGISTRY.get(variant, ("baseline", None, {}))
    return ARM_ROUTES[role] == "timed_speed"


def requires_unpinned_atomics_proof(variant: str | None) -> bool:
    # Only the three matched attention arms share the fastest atomics contract.
    return variant == FASTEST_ARM or variant in SHARED_VARIANTS


def arm_switches(variant: str) -> tuple[dict, tuple]:
    role, _, switches = ARM_REGISTRY[variant]
    if role != "shared":
        return {}, ()
    return switches, tuple(k for k in ATTN_KEYS if k not in switches)


def selected_variants(args) -> list:
    return [v.strip() for v in (getattr(args, "variants", "") or "").split(",") if v.strip()]


def shared_selection_problem(args) -> str:
    order = selected_variants(args)
    if not any(v in SHARED_VARIANTS for v in order):
        return ""
    if (len(order) != 1 or args.drafting != "on" or getattr(args, "lost_reruns", None) != 0
            or BOUNDARY_CAPTURE or STEP2_SEQUENCE or ENGINE_ENV or SINGLE_ARM_TRACE_COVERAGE
            or getattr(args, "untimed_boundary_capture", False)
            or getattr(args, "step2_sequence", False) or getattr(args, "engine_env", None)
            or getattr(args, "require_trace_coverage", False)):
        return "select exactly one timed arm with drafting on, --lost-reruns 0, and no diagnostics"
    return ""


DEFAULT_VARIANTS = "helper_mt_min_frozen,helper_mt_min_cpu0,helper_no_spec_mt_min"
KNOWN_VARIANTS = ("helper_mt_min_frozen", "helper_mt_min_cpu0", "helper_mt_min_only",
                  "helper_no_spec_mt_min",
                  "keep_helper_freeze", "keep_helper_freeze_no_borrow", "helper_off",
                  "freeze_adapt", "freeze_borrow", "no_spec_frozen",
                  FASTEST_ARM)
BOUNDARY_ONLY_VARIANTS = ("prefill_helper_off_mt_min_cpu0", "ple_per_token_mt_min_cpu0")
BOUNDARY_CONTROL_OVERRIDES = {
    "prefill_helper_off_mt_min_cpu0": ("STRATA_PREFILL_HELPER", "0"),
    "ple_per_token_mt_min_cpu0": ("STRATA_PLE_BATCH", "0"),
}
MT_MIN_VARIANTS = ("helper_mt_min_only", "helper_mt_min_cpu0",
                   "helper_mt_min_frozen", "helper_no_spec_mt_min")
MT_MIN_CPU0_VARIANTS = ("helper_mt_min_cpu0", "helper_mt_min_frozen", "helper_no_spec_mt_min")
MT_MIN_FROZEN_VARIANTS = ("helper_mt_min_frozen", "helper_no_spec_mt_min")
NO_BORROW_VARIANTS = ("freeze_borrow", "keep_helper_freeze_no_borrow")
HELPER_OFF_VARIANTS = ("helper_off", "freeze_adapt", "freeze_borrow")
FREEZE_VARIANTS = ("freeze_adapt", "freeze_borrow", "keep_helper_freeze",
                   "keep_helper_freeze_no_borrow", "no_spec_frozen")
CPU_SHARE_OFF_VARIANTS = ("freeze_adapt", "freeze_borrow", "keep_helper_freeze",
                          "keep_helper_freeze_no_borrow", "no_spec_frozen")
DFLASH_ARGS = ("--dflash", "--dflash-block", "--suffix-draft")
CACHE_DROP = ("--conversation-cache-dir", "--conversation-cache-disk-mib",
              "--conversation-cache-disk-ram-mib", "--conversation-cache-disk-idle-save",
              "--conversation-cache-ram-mib", "--conversation-cache-evict-page-cache",
              "--conversation-cache-min-tokens", "--conversation-cache-park-gain")
PROMPT_RE = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read")
TOKEN_RE = re.compile(r"^T(?: \d+)? (\d+)$", re.M)
STARTED_MARK = "engine started:"
STARTED_RE = re.compile(r"engine started: (.*)")
# THE SERVE LINE ALREADY PRINTS THE PER-LEG TIMINGS AND DRAFT COUNTS, so they are
# read here rather than recomputed.  PROMPT_RE keeps its meaning and its group
# numbering; this is a second, wider pattern over the same line, so no existing
# reader changes and leg_evidence's existing gates still read PROMPT_RE.
SERVE_TIMING_RE = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([0-9.]+) tok/s\), "
    r"(\d+) generated in (\d+) ms \(([0-9.]+) tok/s\), drafts accepted (\d+) of (\d+)")
VERIFY_ROUNDS_SOURCE_NOTE = (
    "no verify-round counter exists in the engine log: the decode timing line "
    "reports windows and verify time, not a count of verification rounds")
# The decode timing line prints the looped decode geometry per leg:
# "strata decode timing: 2 windows, avg T 3.00, 3.00 tokens/window, ...".  It is
# read off that line rather than derived, and a leg without the line records None
# with its reason.  Added 2026-12-16 for the per-leg completeness the oracle asks
# for: decode average T and tokens per window, beside the printed rates.
DECODE_TIMING_RE = re.compile(
    r"strata decode timing: (\d+) windows, avg T ([0-9.]+), ([0-9.]+) tokens/window")


def serve_measurements(leg_text: str) -> dict:
    # Per leg: prompt seconds, generated seconds, both printed rates, and the
    # accepted and offered draft counts, taken from the one serve line.  A leg
    # with no serve timing line, or more than one, records None with the reason
    # instead of silently picking a line.  verify_rounds is always None with its
    # reason: the log carries no such count, and inventing one from the window
    # count would be a different number wearing this name.
    lines = [ln for ln in leg_text.splitlines() if SERVE_TIMING_RE.search(ln)]
    # The decode geometry and the helper counters are read off THIS leg's own log
    # slice, so a leg that lost either line records None and the reason rather
    # than borrowing a neighbour's value.
    decode = [ln for ln in leg_text.splitlines() if DECODE_TIMING_RE.search(ln)]
    helper_lines = [ln for ln in leg_text.splitlines() if HELPER_RE.search(ln)]
    dm = DECODE_TIMING_RE.search(decode[-1]) if len(decode) == 1 else None
    hm = HELPER_RE.search(helper_lines[-1]) if len(helper_lines) == 1 else None
    decode_fields = {
        "decode_windows": int(dm.group(1)) if dm else None,
        "decode_avg_t": float(dm.group(2)) if dm else None,
        "decode_tokens_per_window": float(dm.group(3)) if dm else None,
        "decode_source": ("the leg's own decode timing line" if dm else
                          "no single decode timing line in the leg log"),
    }
    helper_fields = {
        "helper_reqs": int(hm.group(1)) if hm else None,
        "helper_rows": int(hm.group(2)) if hm else None,
        "helper_bytes": int(hm.group(3)) if hm else None,
        "helper_timeouts": int(hm.group(4)) if hm else None,
        "helper_fallbacks": int(hm.group(5)) if hm else None,
        "helper_source": ("the leg's own serve line" if hm else
                          "no single helper counter line in the leg log"),
    }
    if len(lines) != 1:
        reason = ("no serve timing line in the leg log" if not lines else
                  "more than one serve timing line in the leg log; not picking one")
        return {"prompt_tokens": None, "generated_tokens": None,
                "prompt_seconds": None, "prompt_tokens_per_second": None,
                "generated_seconds": None, "generated_tokens_per_second": None,
                "drafts_accepted": None, "drafts_offered": None,
                "verify_rounds": None, "source": reason,
                "verify_rounds_source": VERIFY_ROUNDS_SOURCE_NOTE,
                **decode_fields, **helper_fields}
    m = SERVE_TIMING_RE.search(lines[0])
    return {"prompt_tokens": int(m.group(1)), "generated_tokens": int(m.group(6)),
            "prompt_seconds": round(int(m.group(4)) / 1000.0, 3),
            "prompt_tokens_per_second": float(m.group(5)),
            "generated_seconds": round(int(m.group(7)) / 1000.0, 3),
            "generated_tokens_per_second": float(m.group(8)),
            "drafts_accepted": int(m.group(9)), "drafts_offered": int(m.group(10)),
            "verify_rounds": None,
            "source": "the leg's own serve timing line, recorded as printed",
            "verify_rounds_source": VERIFY_ROUNDS_SOURCE_NOTE,
            **decode_fields, **helper_fields}
RETRY_MARKERS_CI = ("non-finite", "retry")
RETRY_MARKERS_CS = ("NaN", "-nan")
USAGE_PROMPT_TOKENS = 154734

# max_tokens is RECORDED, NOT GATED, and the reason has changed with the purposes.
# For a DETERMINISM leg it still self-enforces through the frozen token count and
# token sha, so a cap too small truncates and changes them.  For a SPEED leg it does
# not: AT TEMPERATURE ONE A FIXED GENERATION CAP DOES NOT PRODUCE A FIXED TOKEN
# COUNT, because sampling may stop earlier or later, so token-count equality across
# legs is no longer a valid assertion for a speed leg.  Every assertion that legs
# share a token count is therefore scoped to determinism legs only, in judge()
# below.  If a count is still wanted to compare decode work between speed legs,
# EQUIVALENT DECODE WORK MUST BE ESTABLISHED PER WINDOW: it is no longer a
# constant, and no mechanism for it is invented here.
REQUEST_MAX_TOKENS = 3600
# The config's sampling block as this window is expected to carry it, from the
# window's base run config (run/pp-opt-isolated-20261212, part3b_b_scan).  The dict
# as a whole is still not an equality gate: the block is a DEFAULTS layer that the
# server normalises before use (aliases folded, floats cast, nulls dropped), so the
# raw file text is not what reaches the sampler, and an arm that spells an alias or
# adds a neutral key must not be voided.  THREE OF ITS KEYS DO NOW GATE, for SPEED
# legs only: top_p, top_k and min_p are compared with the server's NORMALISED echo
# of this block (truncation_keys_match_recorded_defaults).  Oracle ruling of
# 2026-12-16: recording them alone let a top_k of 1 or a top_p of 0.5 pass every
# gate while the report still claimed default sampling, which is a false
# certification of the operator's regime.
RECORDED_EXPECTED_CONFIG_SAMPLING_DEFAULTS = {
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
    "temperature": 1.0,
    "top_k": 20,
    "top_p": 0.95,
}
# THE TRUNCATION KEYS GATED FOR SPEED LEGS, AND THE FIELDS THE REQUEST MAY NOT ADD.
# At temperature zero truncation cannot remove rank 1 and so cannot change an
# argmax, which is why a DETERMINISM leg is not gated on these keys.  At
# temperature one the tail is what gets sampled, so a narrowed top_p, top_k or
# min_p changes the measurement itself while the leg is still called "default
# sampling"; that is what the speed-leg gate closes.  The second tuple restores, as
# a KEY-SET test, the property the old exact-dictionary check gave: the body
# builder emits only temperature, max_tokens, stream, chat_template_kwargs, model
# and messages, so any of these arriving inside a request is an unexpected field
# and fails closed.
TRUNCATION_KEYS_GATED_FOR_SPEED = ("top_p", "top_k", "min_p")
SENT_FIELDS_NOT_PERMITTED = ("top_p", "top_k", "min_p",
                             "presence_penalty", "frequency_penalty")
# THE WHOLE SET OF KEYS THE RUNNER INTENDS TO SEND.  build_chat_body emits these and
# nothing else, so the field-set gate is a subset test against this tuple: any key
# beyond it, including a seed, a truncation key or a penalty, fails closed.  This
# runner judges RECORDS rather than the in-flight body, so run_legs records the
# actual body's key set (request_body_fields) and this gate reads that; the
# sampling-as-sent dict is only the fallback for a record that predates it.
ALLOWED_REQUEST_BODY_FIELDS = ("model", "messages", "max_tokens", "temperature",
                               "stream", "chat_template_kwargs")
# THE END-OF-SEQUENCE SET THE FROZEN ENGINE ACTUALLY STOPS ON, read from the pin rather
# than assumed.  src/program/generate.cpp:1044 declares `eos_ids = {248044, 248046}`;
# the server never passes --eos-ids (its own EOS_IDS at serve/server.py:1212 is the same
# pair), so the engine default is the effective set.  The configured staged tokenizer
# resolves both markers to one id each (encode('<|endoftext|>') = [248044],
# encode('<|im_end|>') = [248046]), which is what lets the pair serve as proof that a
# reply ended by itself instead of being cut off by the generation cap.
ENGINE_EOS_IDS = (248044, 248046)
# THE TWO SERVE-LINE GATES THAT CLAIM A LEG DID DRAFT, positive counts only.  They are
# waived for one proven case (an early natural end of sequence, see
# early_natural_eos_proof).  drafts_counts_valid is deliberately NOT in this tuple: a
# missing, malformed or inverted count pair stays a hard refusal, so the waiver can
# never excuse a leg whose draft telemetry is absent or impossible.
DRAFT_POSITIVE_GATES = ("drafts_offered_gt0", "drafts_accepted_gt0")


def truncation_keys_match_recorded_defaults(normalised_defaults: dict | None) -> bool:
    # Compared against the server's normalised echo, never the raw config text, so
    # an alias or a neutral extra key is not a void.  An absent or empty echo is
    # not proof of a match and fails closed.
    if not normalised_defaults:
        return False
    return all(normalised_defaults.get(k) == RECORDED_EXPECTED_CONFIG_SAMPLING_DEFAULTS.get(k)
               for k in TRUNCATION_KEYS_GATED_FOR_SPEED)
NEUTRAL_REPETITION_PENALTY = 1.0
NEUTRAL_PRESENCE_PENALTY = 0.0
NEUTRAL_FREQUENCY_PENALTY = 0.0
SAMPLING_FIELDS_AS_SENT = ("temperature", "top_p", "top_k", "min_p", "seed",
                           "max_tokens", "stream")
WARM_FLAG = "--warm-repeat-determinism"
# WHETHER THE PINNED ENGINE PARSES THE WARM FLAG IS A PROPERTY OF THE BINARY, NOT
# OF THE WINDOW.  It was added unconditionally while the window pinned 638131f9,
# which carries it (54 occurrences of the literal in the binary, and the ON
# read-back line in its boot log).  The 2026-12-16 repin moved the window to
# d995df88 / c0a5b11fda, whose parser does not know the option at all: 0
# occurrences in the binary and 0 in src/program/generate.cpp (every other flag
# this window sends IS registered there, --pcie-frac at :4208 among them).  Sent
# to that binary the option exits 2 at argparse before serving -- "unknown
# argument: --warm-repeat-determinism" -- and the pair supervisor respawned it
# (boot log lines 7, 436, 865, ...).  The probe below reads the capability off
# the binary so the argv follows the pin instead of assuming every pin carries
# every flag.  An unreadable binary fails closed: it is never read as "absent".
WARM_FLAG_SUPPORT: dict | None = None
SERVE_COMPLETED_RE = re.compile(r"strata serve: prompt \d+ tokens =")
HELPER_RE = re.compile(r"helper=reqs=(\d+) rows=(\d+) bytes=(\d+) timeouts=(\d+) fallbacks=(\d+)")
WARM_RE = re.compile(r" warm_repeat_determinism=(\d+) helper_busy=(\d+)")
# THE SPEED ARM'S THREE STARTUP PROOFS AND ONE PER-REQUEST PROOF, each read off the
# line that actually carries it, never inferred:
#  - loop depth: printed at startup when the adapter is loaded ("loop depth fixed
#    T=2 (adapter declares 1)"), so it is a boot gate.
#  - the helper mirror: printed at startup by the helper's hello, naming rows and
#    the slot total, so it proves the helper attached with the expected residency.
#  - sampling: the server's own normalised echo at startup, the same line the leg
#    records read, gated here against the recorded thinking defaults.
#  - the loop plan audit lines are NOT startup lines.  They are graph-construction
#    lines printed when the request's graphs are built, so they are gated inside the
#    first leg's own log instead of at boot.  Requiring them at startup would demand
#    a request the five-leg regime does not have, and would fail on a good boot.
LOOP_DEPTH_RE = re.compile(r"loop depth fixed T=(\d+) \(adapter declares (\d+)\)")
HELPER_MIRRORED_RE = re.compile(
    r"expert-helper: (\d+) rows on .* \(mirrored (\d+)/(\d+) slots,")
STAGE_AUDIT_RE = re.compile(
    r"verify: loop plan audit ok: stage \[(\d+),(\d+)\) visits (\d+) passes \{([0-9,]+)\}")
DRAFTS_RE = re.compile(r"drafts accepted (\d+) of (\d+)")
SHARE_RB_RE = re.compile(r"prefill CPU share off \(read-back ([0-9.]+)\)")
MTMIN_RB_RE = re.compile(r"STRATA_IQ_MT_MIN=1 \(read-back (\d+)\)")
CLAIM_BATCH_OK = "helper busy answers fail the request; claim batch read-back 1"
ON_READBACK_MARK = "--warm-repeat-determinism ON:"
REFUSAL_SNIPPETS = (
    "--warm-repeat-determinism: STRATA_ROCBLAS_TUNING is set",
    "--warm-repeat-determinism: STRATA_HIPBLASLT_TUNING is set",
    "--warm-repeat-determinism: STRATA_HIPBLASLT_TABLE=",
    "--warm-repeat-determinism: STRATA_HELPER_PIPELINE_WINDOWS=",
    "--warm-repeat-determinism: read-back mismatch:",
)
EVIDENCE_LIMITATIONS = (
    "the flag does not pin the expert helper's arithmetic: the helper is a "
    "separate process running device kernels (generate.cpp note at the ON block)",
    "helper process identity is a best-effort /proc scan; the helper= stats on "
    "the completed serving line are the authoritative helper evidence",
    "the prefill-GEMM and loop-BLAS 'pin took' lines are created lazily; they "
    "are accepted from boot or post-leg full-log scans and a 'pin FAILED' line "
    "fails closed at any scan time",
    "/proc environ cannot show values the engine sets at runtime with setenv",
)
HELPER = ENGINE.parents[1] / HELPER_REL
PACK_DIR = Path("/mnt/srcds/ai/iq3xxs-ud")
# Enabled by --step2-sequence. The prompt helper is armed only on the
# primary prompt path, so coverage requires a well-formed trace
# for each native MoE layer in the boot's first-stage range, and no others.
# Repeated visits are legitimate; a missing layer is incomplete evidence.
STEP2_TRACE_COVERAGE = False
SINGLE_ARM_TRACE_COVERAGE = False
STEP2_TRACE_LINE_RE = re.compile(
    r"^strata claim-trace: layer=(\d+) tok=\d+ pairs=\d+ rows=\d+ sel=\d+ cand=\[([^\]]*)\]$")
STEP2_TRACE_CAND_RE = re.compile(r"^\d+/c\d+/r[01]/h[01]/s[01]/x[01]$")
# Step-2 in-window adjudication: the already-accepted offline reader is the
# only verdict source.  Its file is pinned by sha256 and every mismatch fails
# closed.  Rows 1-3 are demonstrated mismatches; row 6 is no-reproduction;
# rows 4 (unproven) and 5 (only-implied) never advance; anything else
# (-1, unknown rows, reader failures) is invalid evidence.
STEP2_READER = Path(__file__).resolve().parent / "analyze_boundary_capture.py"
STEP2_READER_SHA256 = "ff5b16b3aa2eff8abd445512f6dd1bb1bfdc2aa591fbeff467e0b9bc01e7b8f4"
STEP2_CLASS_BY_ROW = {1: "mismatch", 2: "mismatch", 3: "mismatch",
                      4: "ambiguous", 5: "ambiguous", 6: "identical"}
STEP2_SEQUENCE = False


PACK_TABLE = PACK_DIR / "native_experts.txt"
# Recorded sha of the pack's expert table, as step2_analyzer_handoff.txt
# lines 103-104 record it.  The table decides which layers count as expected,
# so a different file must fail closed rather than silently reshape the gate.
PACK_TABLE_SHA256 = "313b7a0e4adfdc49d5a3272a9a2c7bf3ac7aa7fa0fa7d055f3bd9b7fb2c5ee97"


def step2_expected_trace_layers() -> tuple:
    # Native MoE layer ids from the pack's expert table, pinned by sha.  The
    # pinned reader records the same anchor; a mismatch is a data problem and
    # a ValueError so the caller's existing fail-closed handling applies.
    actual = sha256_file(PACK_TABLE)
    if actual != PACK_TABLE_SHA256:
        raise ValueError(f"native expert table sha {actual} != pinned {PACK_TABLE_SHA256}")
    ids = []
    for ln in PACK_TABLE.read_text().splitlines():
        if not ln or ln.startswith("#"):
            continue
        ids.append(int(ln.split()[0]))
    return tuple(sorted(set(ids)))


STEP2_SPLIT_RE = re.compile(r"strata generate: layer split across 2 GPUs: CUDA0, then CUDA1 \(split ([0-9]+)\)")
STEP2_DENSE_RE = re.compile(r"strata generate: layer split: CUDA0 loads the dense weights of layers ([0-9]+)-([0-9]+) only")
STEP2_CARRIER_RE = re.compile(
    r"strata generate: layer split: CUDA([01]) "
    r"(loads the dense weights of layers|runs layers) ([0-9]+)-([0-9]+)")


def step2_claim_range(pin: dict, started_lines: list) -> dict:
    # A real boot prints the split size on the "across" line, the first-stage
    # range on the CUDA0 dense-weights line, and the same range again on the
    # later "CUDA0 runs layers" line; the CUDA1 lines carry the remainder.
    # The dense-weights line is the single range carrier, and every other
    # carrier must agree with it, or the boot is unreadable.
    across = pin.get("split_across_lines", [])
    dense = pin.get("split_dense_lines", [])
    result = {"known": False, "lo": None, "hi": None, "source": across + dense}
    if not started_lines:
        return {**result, "reason": "engine started line missing"}
    tokens = started_lines[-1].split()
    split_args = [tokens[i + 1] if i + 1 < len(tokens) else ""
                  for i, token in enumerate(tokens) if token == "--layer-split"]
    if not across and not dense and not split_args:
        return {**result, "known": True, "reason": "no split: whole pack table"}
    splits = []
    for ln in across:
        m = STEP2_SPLIT_RE.fullmatch(ln)
        if m is None:
            return {**result, "reason": "unreadable layer split across line"}
        splits.append(int(m.group(1)))
    if len(splits) != 1:
        return {**result, "reason": f"{len(splits)} layer split across lines, expected exactly 1"}
    size = splits[0]
    carriers = []
    for ln in dense:
        m = STEP2_CARRIER_RE.match(ln)
        if m is None:
            continue
        carriers.append((m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), ln))
    primary = [c for c in carriers if STEP2_DENSE_RE.fullmatch(c[4])]
    if len(primary) != 1:
        return {**result, "reason": f"{len(primary)} CUDA0 dense-weights lines, expected exactly 1"}
    _, _, lo, hi, _ = primary[0]
    if size < 1 or (lo, hi) != (0, size - 1):
        return {**result, "reason": f"split {size} disagrees with CUDA0 layers {lo}-{hi}"}
    seen = {}
    for device, kind, x_lo, x_hi, _ in carriers:
        if (device, kind) in seen:
            return {**result, "reason": f"duplicate CUDA{device} '{kind}' line"}
        seen[(device, kind)] = (x_lo, x_hi)
        if device == "0" and (x_lo, x_hi) != (lo, hi):
            return {**result, "reason": f"CUDA0 '{kind}' layers {x_lo}-{x_hi} disagrees with dense weights {lo}-{hi}"}
        if device == "1" and x_lo != size:
            return {**result, "reason": f"CUDA1 '{kind}' layers {x_lo}-{x_hi} disagrees with split {size}"}
    remainder = {v for (device, _), v in seen.items() if device == "1"}
    if len(remainder) > 1:
        return {**result, "reason": f"CUDA1 range carriers disagree: {sorted(remainder)}"}
    if split_args != [str(size)]:
        return {**result, "reason": f"split {size} disagrees with started --layer-split {split_args!r}"}
    return {**result, "known": True, "lo": lo, "hi": hi,
            "source": across + [c[4] for c in primary],
            "reason": "boot split lines agree with started --layer-split"}


OUT = LADDER
BOUNDARY_CAPTURE = False
BOUNDARY_VARIANT = None
DRAFTING = None
ENGINE_ENV = {}
# Names that --warm-repeat-determinism owns.  Source of the list: the engine
# worktree /mnt/srcds/Strata-wt-warm-repeat-determinism at commit 0e8782e2,
# file src/program/generate.cpp lines 4730-4812, which is the one place that
# either refuses these names outright or sets them itself under the flag.  The
# staged engine of this window is that build, so --engine-env must not touch
# them: a value set here would be overwritten or rejected inside the engine and
# the leg would no longer describe the tuple under test.
ENGINE_ENV_PINNED = {
    "STRATA_ROCBLAS_TUNING", "STRATA_HIPBLASLT_TUNING", "STRATA_HIPBLASLT_TABLE",
    "STRATA_HELPER_PIPELINE_WINDOWS", "STRATA_IQ_MT_MIN", "STRATA_PREFILL_CPU_SHARE",
    "STRATA_ADAPT_ASYNC", "STRATA_PREFILL_ATOMICS", "STRATA_PREFILL_HELPER_PIPE",
    "STRATA_CLAIM_BATCH", "STRATA_PREFILL_HELPER_TIMEOUT_MS",
}
ENGINE_ENV_STRIPPED = ("STRATA_DF_", "STRATA_DFLASH_", "STRATA_DUMP_", "STRATA_WINDOW_")
ENGINE_ENV_PATH_KEYS = {"STRATA_DBG_FEAT", "STRATA_DBG_ROUTE_OVERRIDE",
                        "STRATA_PREFILL_DUMP_R", "STRATA_PREFILL_DUMP_R_ALL"}


def boundary_env(adir: Path) -> dict:
    return {
        "STRATA_STATE_HASH_GDN": "1",
        "STRATA_STATE_HASH": "1",
        "STRATA_DUMP_FIRST_LOGITS": str(adir / "records" / "first-logits"),
        "STRATA_DF_TARGET_PROBE": "154734",
        "STRATA_DF_TARGET_LOGITS": str(adir / "records" / "second-token-logits.bin"),
        "STRATA_SPEC_TRACE": str(adir / "records" / "spec-trace.txt"),
        "STRATA_PREFILL_CLAIM_TRACE": "1",
    }


def boundary_marker(variant: str) -> dict:
    return {"kind": "untimed_boundary_capture", "variant": variant,
            "eligible_for_gate": False, "eligible_for_speed": False,
            "usable_as_gate": False, "usable_for_speed": False}


def boundary_variant_for(args):
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    if len(variants) != 1:
        return None
    v = variants[0]
    if (v == "helper_mt_min_cpu0" or v in BOUNDARY_ONLY_VARIANTS) and args.drafting == "on":
        return v
    if v == "helper_no_spec_mt_min" and args.drafting == "off":
        return v
    return None


def parse_engine_env(pairs: list[str]) -> dict:
    result = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or "\x00" in value:
            raise RuntimeError("--engine-env requires KEY=VALUE without NUL bytes")
        if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", key):
            raise RuntimeError(f"--engine-env key {key!r} is not a plain upper-case environment name")
        if key in ENGINE_ENV_PINNED:
            raise RuntimeError(f"--engine-env {key} is reserved by --warm-repeat-determinism")
        if key == "STRATA_PREFILL_HELPER" or key.startswith(ENGINE_ENV_STRIPPED):
            raise RuntimeError(f"--engine-env {key} is stripped by the launcher")
        if key.startswith(("LD_", "STRATA_PROD_")) or key in {
            "PATH", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION",
            "STRATA_LOG_TOKENS", "STRATA_DISK_BEST_TRACE",
        }:
            raise RuntimeError(f"--engine-env {key} is reserved for the runtime")
        if key in result and result[key] != value:
            raise RuntimeError(f"--engine-env {key} was given conflicting values")
        result[key] = value
    return result


def resolve_engine_env(pairs: dict, adir: Path, first: Path) -> dict:
    # Relative filenames are attempt-local; an absolute filename inside the first
    # attempt is rebased on retries so evidence is never overwritten by a retry.
    resolved = {}
    for key, value in pairs.items():
        path_key = key in ENGINE_ENV_PATH_KEYS or re.search(r"(?:^|_)(?:PATH|FILE|DIR|PREFIX)(?:_|$)", key)
        if path_key or "/" in value or value.startswith(("./", "../", "~")) or value in (".", ".."):
            try:
                if not value or value.startswith("~") or any(c in value for c in ":\\\n\r"):
                    raise ValueError
                if first.is_symlink() or adir.is_symlink():
                    raise ValueError
                dest = adir.resolve()
                path = Path(value)
                if path.is_absolute():
                    path = path.relative_to(first.resolve())
                target = (dest / path).resolve()
                if target == dest or not target.is_relative_to(dest):
                    raise ValueError
            except (OSError, ValueError, RuntimeError) as e:
                raise RuntimeError(f"--engine-env {key} must name a file inside the attempt output directory") from e
            value = str(target)
        resolved[key] = value
    return resolved


def without_engine_env(env) -> dict:
    return {key: value for key, value in env.items() if key not in ENGINE_ENV}


_spec = importlib.util.spec_from_file_location("phw", FROZEN / "phase0_window.py")
phw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(phw)


class BootFailed(RuntimeError):
    pass


class LegInvalid(RuntimeError):
    pass


class StopRequested(Exception):
    pass

class PortOccupied(BootFailed):
    pass

GPU_MARKERS = ("HW Exception by GPU", "reason :", "VRAM free", "pin FAILED")
BUCKETS = {
    "port_occupied_burn": None,
    "transient_engine_crash": "transient",
    "transient_engine_hang": "transient",
    "transient_boot_launch": "transient",
    "engine_pid_gone": "transient",
    "health_lost_between_legs": "transient",
    "engine_process_changed": "transient",
    "leg_timeout": "transient",
    "infra_unknown": "transient",
    "invalid_evidence": "evidence",
    "invalid_drafts": "evidence",
    "deterministic_path_or_config": "lost_replay",
    "deterministic_config_or_gate": "lost_replay",
    "deterministic_data": "lost_replay",
}

def last_log_lines(p: Path, n: int) -> list:
    try:
        raw = p.read_bytes().replace(b"\x00", b"").decode(errors="replace")
        return raw.splitlines()[-n:]
    except OSError:
        return []

def gpu_error_lines(adir: Path) -> list:
    out = []
    for name in ("logs/engine.log", "logs/boot-window.log"):
        for ln in last_log_lines(adir / name, 400):
            if any(m in ln for m in GPU_MARKERS):
                out.append(ln.strip()[:400])
    return out[:40]

def leg_failure_text(adir: Path, err: str) -> str:
    parts = [err]
    for p in sorted((adir / "records").glob("leg_*.json")):
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        parts.append(str(r.get("http_error") or ""))
        parts.append("same_process=" + str(r.get("same_process")))
    return "\n".join(parts)

def classify_boot_failure(text: str) -> str:
    if "health timeout" in text or "engine pid not found" in text:
        if any(m in text for m in GPU_MARKERS):
            return "transient_boot_launch"
        for m in ("it needs --native", "No such file or directory",
                  "REFUSING: existing socket", "usage:"):
            if m in text:
                return "deterministic_path_or_config"
        return "infra_unknown"
    return "deterministic_config_or_gate"

def classify_leg_failure(text: str) -> str:
    if "stopped unexpectedly" in text or "same_process=False" in text:
        return "transient_engine_crash"
    if "said nothing for" in text:
        return "transient_engine_hang"
    if "timed out" in text:
        return "leg_timeout"
    return "infra_unknown"

def classify_runtime_error(text: str) -> str:
    if "engine pid gone" in text:
        return "engine_pid_gone"
    if "health lost between legs" in text:
        return "health_lost_between_legs"
    return "infra_unknown"

def classify_leg_records(records: list | None) -> str:
    for r in records or []:
        if r.get("valid"):
            continue
        txt = (r.get("http_error") or "") + " same_process=" + str(r.get("same_process"))
        return classify_leg_failure(txt)
    return "infra_unknown"

def drain_ok() -> bool:
    for d in Path("/proc").glob("[0-9]*"):
        try:
            exe = os.readlink(str(d / "exe"))
        except OSError:
            continue
        if exe.endswith(("rpcw-hip/strata", "rpcw-cuda/strata-expert-helper")):
            return False
        try:
            cmd = (d / "cmdline").read_bytes()
        except OSError:
            continue
        if b"serve/server.py" in cmd or b"pair_supervisor.py" in cmd:
            return False
    try:
        pid = json.loads((ROOT / "run/prod-swift15-f16kv-mixed-supervisor.json")
                         .read_text()).get("supervisor_pid")
        if pid and b"pair_supervisor.py" in Path(f"/proc/{pid}/cmdline").read_bytes():
            return False
    except (OSError, ValueError):
        pass
    for sock in ("run/prod-iq3xxs-ud-mixed.sock", "run/prod-iq3xxs-ud-mixed2.sock"):
        if (ROOT / sock).exists():
            return False
    return True

def ensure_drained() -> bool:
    if stop_stack() == 0 and drain_ok():
        return True
    time.sleep(30)
    if stop_stack() != 0:
        return False
    return drain_ok()

def write_failure_json(adir: Path, att: dict, records: list | None) -> None:
    d = {"attempt": att.get("attempt"), "fail_class": att.get("fail_class"),
         "signature": att.get("signature"), "retry_of": att.get("retry_of"),
         "gpu_error_lines": gpu_error_lines(adir),
         "engine_log_tail": last_log_lines(adir / "logs/engine.log", 40),
         "boot_window_log_tail": last_log_lines(adir / "logs/boot-window.log", 40),
         "drain": att.get("drain")}
    if records is not None:
        d["legs"] = [{"leg": r.get("leg"), "http_status": r.get("http_status"),
                      "http_error": (r.get("http_error") or "")[:500],
                      "same_process": r.get("same_process"), "mem": r.get("mem")}
                     for r in records]
    else:
        legs = []
        for p in sorted((adir / "records").glob("leg_*.json")):
            try:
                r = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            legs.append({"leg": r.get("leg"), "http_status": r.get("http_status"),
                         "http_error": (r.get("http_error") or "")[:500],
                         "same_process": r.get("same_process"), "mem": r.get("mem")})
        if legs:
            d["legs"] = legs
    try:
        (adir / "records/failure.json").write_text(json.dumps(d, indent=1))
    except OSError:
        pass

def new_outcome(variant: str, lost_reruns: int) -> dict:
    return {"variant": variant, "attempts": [], "retries_used": 0, "burns": 0,
            "budgets": {"transient": 1, "evidence": lost_reruns, "lost_replay": lost_reruns},
            "bucket_used": {"transient": 0, "evidence": 0, "lost_replay": 0},
            "cap": lost_reruns + 2}

def retry_of_field(outcome: dict) -> dict | None:
    lf = outcome.get("last_fail")
    if not lf:
        return None
    return {"attempt": lf["attempt"], "fail_class": lf["fail_class"]}

def declare_lost(outcome: dict, att: dict, fail_class: str) -> None:
    outcome["status"] = "lost"
    outcome["lost_cause"] = {"fail_class": fail_class, "attempt": att.get("attempt"),
                             "signature": att.get("signature")}

def may_retry(outcome: dict, att: dict, fail_class: str) -> bool:
    bucket = BUCKETS.get(fail_class, "transient")
    if bucket is None:
        prev = outcome["attempts"][-2] if len(outcome["attempts"]) >= 2 else None
        if prev is not None and prev.get("real_attempt") is False:
            declare_lost(outcome, att, fail_class)
            return False
        if outcome["burns"] > 0:
            declare_lost(outcome, att, fail_class)
            return False
        outcome["burns"] += 1
        att["real_attempt"] = False
        log(f"VARIANT {outcome['variant']} attempt {att['attempt']}: burn ({fail_class}); free, once")
        return True
    budget = outcome["budgets"].get(bucket, 0)
    used = outcome["bucket_used"].get(bucket, 0)
    real_started = sum(1 for a in outcome["attempts"] if a.get("real_attempt", True))
    if real_started >= outcome["cap"]:
        declare_lost(outcome, att, fail_class)
        return False
    if used >= budget:
        declare_lost(outcome, att, fail_class)
        return False
    outcome["bucket_used"][bucket] = used + 1
    outcome["retries_used"] += 1
    log(f"VARIANT {outcome['variant']} attempt {att['attempt']}: {fail_class} -> retry {used + 1}/{budget} of {bucket}")
    return True

def retry_gate(outcome: dict, att: dict, adir: Path, fail_class: str,
               records: list | None = None) -> bool:
    att["fail_class"] = fail_class
    att["signature"] = (att.get("error") or fail_class)[:120]
    att["gpu_error_lines"] = gpu_error_lines(adir)
    outcome["last_fail"] = {"attempt": att["attempt"], "fail_class": fail_class}
    if not may_retry(outcome, att, fail_class):
        write_failure_json(adir, att, records)
        return False
    drained = ensure_drained()
    att["drain"] = drained
    if not drained:
        att["fail_class"] = "infra_drain_failed"
        declare_lost(outcome, att, "infra_drain_failed")
        write_failure_json(adir, att, records)
        return False
    write_failure_json(adir, att, records)
    return True


# THE SPEED ARM'S NO-RETRY RULE LIVES HERE, OUTSIDE THE SHARED BLOCK.  The block from
# GPU_MARKERS to the end of retry_gate is held byte-identical across three runners
# (test V18), so a rule that only one arm needs cannot live inside it.  The block's
# retry_gate resolves may_retry as a module global at call time, so rebinding that
# global below is the single choke point every retry already passes through: the
# transient bucket, the evidence and lost-replay buckets, and the burn/free-retry
# slot a port-occupied failure would otherwise take.
def retry_disabled_for(variant: str, lost_reruns: int) -> bool:
    # ONE MEASUREMENT, NEVER A REPLAY.  With --lost-reruns 0 the window claims a
    # single measured pass, so a second attempt would REPLACE the measurement that
    # failed instead of reporting it as it fell.  Legacy arms are untouched: this is
    # true only for the speed arm at exactly lost_reruns 0.
    return uses_speed_route(variant) and lost_reruns == 0


_block_may_retry = may_retry


def may_retry(outcome: dict, att: dict, fail_class: str) -> bool:
    if outcome.get("retry_disabled"):
        declare_lost(outcome, att, fail_class)
        log(f"VARIANT {outcome['variant']} attempt {att['attempt']}: {fail_class} -> "
            f"no retry (retry disabled: one measured pass)")
        return False
    return _block_may_retry(outcome, att, fail_class)




def stop_requested() -> bool:
    return (OUT / "STOP").exists()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url: str, timeout: float = 5.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except Exception as e:
        return None, str(e)


def build_chat_body(msgs: list, max_tokens: int,
                    purpose: str = LEG_PURPOSE_DETERMINISM) -> dict:
    # The ONE construction site of the chat request body.  Everything that needs
    # to know what was asked for reads this returned dict instead of restating
    # the values, so the record cannot drift from the request.
    # The temperature comes from the DECLARED PURPOSE through the named-constant
    # table, never from a per-call literal: a speed leg sends temperature one and
    # a determinism leg sends temperature zero.  The default is the determinism
    # value so that a caller written before legs had purposes keeps its exact old
    # behaviour.  An unknown purpose raises here rather than sending anything.
    temperature = LEG_PURPOSE_REQUIRED_TEMPERATURE[purpose]
    return {
        "model": MODEL, "messages": msgs, "max_tokens": max_tokens,
        "temperature": temperature, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def request_sampling_as_sent(body: dict) -> dict:
    # The request AS SENT: the sampling fields taken out of the body object that
    # goes on the wire.  Read from that object, never re-derived from constants
    # at record time, so editing the request without editing this record is
    # impossible by construction rather than by discipline.  Fields the body
    # does not carry are absent here too, so nothing is invented.  The body
    # carries temperature only: top_p, top_k and min_p come from the config's
    # defaults block instead, and are recorded separately below.
    return {k: body[k] for k in SAMPLING_FIELDS_AS_SENT if k in body}


def http_post_chat(msgs: list, max_tokens: int, timeout: float = 1800.0):
    # Kept for callers and tests that only have the messages; the body is still
    # built at build_chat_body, so there is only ever one construction site.
    return post_chat_body(build_chat_body(msgs, max_tokens), timeout)


def post_chat_body(body: dict, timeout: float = 1800.0):
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8009/v1/chat/completions", data=data,
        headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode()), "", round(time.time() - t0, 2)
    except urllib.error.HTTPError as e:
        return e.code, "", e.read().decode()[-2000:], round(time.time() - t0, 2)
    except Exception as e:
        return None, "", str(e)[-2000:], round(time.time() - t0, 2)


def engine_pid(expected: Path = ENGINE) -> int | None:
    for d in Path("/proc").glob("[0-9]*"):
        try:
            if Path(os.readlink(d / "exe")).resolve() == expected.resolve():
                return int(d.name)
        except OSError:
            continue
    return None


def proc_sha_and_ticks(pid: int) -> dict:
    exe = Path(os.readlink(f"/proc/{pid}/exe")).resolve()
    with open(f"/proc/{pid}/stat", "rb") as f:
        stat = f.read().decode(errors="replace")
    ticks = stat.rsplit(")", 1)[1].split()[19]
    return {"pid": pid, "exe": str(exe), "sha256": sha256_file(exe), "stat_start_ticks": int(ticks)}


def proc_mem(pid: int) -> dict:
    out = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(("VmHWM", "VmRSS")):
            k, v = line.split(":")
            out[k] = v.strip()
    return out


def host_mem() -> dict:
    mi = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":")
        mi[k] = int(v.strip().split()[0])
    return {"MemAvailable_mib": mi.get("MemAvailable", 0) // 1024,
            "SwapUsed_mib": max(0, mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) // 1024}


def vram_snapshot() -> dict:
    cards = {}
    try:
        for d in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
            dev = d.parent.name
            entry = {}
            for kind, fname in (("used", "mem_info_vram_used"), ("total", "mem_info_vram_total")):
                try:
                    entry[kind] = int((d / fname).read_text().strip())
                except OSError:
                    entry[kind] = None
            if entry["used"] is not None or entry["total"] is not None:
                cards[dev] = entry
        return {"tool": "sysfs-mem_info_vram", "cards": cards}
    except Exception as e:
        return {"tool": "sysfs-mem_info_vram", "error": str(e)[-200:]}


def expected_vram_cards(drm: Path = Path("/sys/class/drm")) -> set[str]:
    # Match ab9's inventory sources and key names. Do not require a successful
    # read of an AMD counter to expect that card's peak on every leg.
    cards = {p.parent.parent.name for p in drm.glob("card*/device/mem_info_vram_used")}
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return cards
    if result.returncode == 0:
        rows = [line for line in result.stdout.splitlines() if line.strip()]
        cards.update(f"nvidia{i}" for i in range(len(rows)))
    return cards


PIN_DIR = ENGINE.parent.parent
PIN_SUMS = PIN_DIR / "SHA256SUMS"
WORKTREE_RE = re.compile(rb"/[A-Za-z0-9._/-]*Strata-wt-[A-Za-z0-9._-]+")
BINARY_PROVENANCE = None


def parse_pin_sums(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) == 2:
            out[parts[1].lstrip("*")] = parts[0].lower()
    return out


def embedded_worktree(path: Path) -> str | None:
    # A worktree build embeds its build path in the binary (the same fact that
    # makes the build directory part of the sha).  Read in bounded chunks.
    try:
        with open(path, "rb") as f:
            tail = b""
            while True:
                chunk = f.read(4 << 20)
                if not chunk:
                    return None
                m = WORKTREE_RE.search(tail + chunk)
                if m:
                    return m.group(0).decode(errors="replace")
                tail = chunk[-160:]
    except OSError:
        return None


def worktree_head(path: str) -> str | None:
    try:
        res = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=15)
        head = (res.stdout or "").strip()
        ok = res.returncode == 0
    except Exception:
        # Provenance is recorded, never guessed: an unreadable worktree simply
        # leaves the head empty and the basis says so.
        return None
    return head if ok and len(head) == 40 else None


def declared_worktree(pin_dir: Path) -> str | None:
    # Only a metadata file can declare the source; the binaries are not a link.
    max_metadata_bytes = 1 << 20
    try:
        entries = sorted(p for p in pin_dir.rglob("*") if p.is_file())
    except OSError:
        return None
    for p in entries:
        if p.name == "SHA256SUMS" or p in (ENGINE, ENGINE.parent.parent / HELPER_REL):
            continue
        try:
            with p.open("rb") as f:
                raw = f.read(max_metadata_bytes + 1)
        except OSError:
            continue
        if len(raw) > max_metadata_bytes:
            continue
        text = raw.decode(errors="replace")
        m = re.search(r"/[A-Za-z0-9._/-]*Strata-wt-[A-Za-z0-9._-]+", text)
        if m:
            return m.group(0)
    return None


def binary_provenance() -> dict:
    # What the window record must carry: the sha256 of the staged binaries, the
    # pin directory's own SHA256SUMS, the binary mtimes and the source worktree
    # when the pin layout names one.  A mismatch with SHA256SUMS is a refusal
    # before any boot, never a note.
    prov = {"pin_dir": str(PIN_DIR), "engine_path": str(ENGINE),
            "helper_path": str(ENGINE.parent.parent / HELPER_REL),
            "engine_sha256": None, "helper_sha256": None,
            "engine_sha256_pinned": ENGINE_SHA, "helper_sha256_pinned": HELPER_SHA,
            "engine_mtime": None, "helper_mtime": None,
            "pin_sums_path": str(PIN_SUMS), "pin_sums_sha256": None,
            "pin_sums": None, "engine_matches_pin_sums": None,
            "helper_matches_pin_sums": None,
            "source_worktree": None, "source_worktree_head": None,
            "source_worktree_basis": None, "ok": False, "problems": []}
    problems = prov["problems"]
    try:
        prov["engine_sha256"] = sha256_file(ENGINE)
        prov["engine_mtime"] = ENGINE.stat().st_mtime_ns
    except OSError as e:
        problems.append(f"staged engine unreadable: {e}")
    try:
        helper = ENGINE.parent.parent / HELPER_REL
        prov["helper_sha256"] = sha256_file(helper)
        prov["helper_mtime"] = helper.stat().st_mtime_ns
    except OSError as e:
        problems.append(f"staged helper unreadable: {e}")
    try:
        prov["pin_sums_sha256"] = sha256_file(PIN_SUMS)
        sums = parse_pin_sums(PIN_SUMS)
        prov["pin_sums"] = sums
        prov["engine_matches_pin_sums"] = sums.get(f"{ENGINE.parent.name}/{ENGINE.name}") == prov["engine_sha256"]
        prov["helper_matches_pin_sums"] = sums.get(HELPER_REL) == prov["helper_sha256"]
        if not prov["engine_matches_pin_sums"]:
            problems.append(f"staged engine {prov['engine_sha256']} != pin SHA256SUMS entry "
                            f"{sums.get(f'{ENGINE.parent.name}/{ENGINE.name}')}")
        if not prov["helper_matches_pin_sums"]:
            problems.append(f"staged helper {prov['helper_sha256']} != pin SHA256SUMS entry "
                            f"{sums.get(HELPER_REL)}")
    except OSError as e:
        problems.append(f"pin SHA256SUMS unreadable: {e}")
    if prov["engine_sha256"] and prov["engine_sha256"] != ENGINE_SHA:
        problems.append(f"staged engine {prov['engine_sha256']} != runner pin {ENGINE_SHA}")
    if prov["helper_sha256"] and prov["helper_sha256"] != HELPER_SHA:
        problems.append(f"staged helper {prov['helper_sha256']} != runner pin {HELPER_SHA}")
    declared = declared_worktree(PIN_DIR)
    embedded = embedded_worktree(ENGINE)
    if declared:
        prov["source_worktree"] = declared
        prov["source_worktree_basis"] = "declared in the pin directory"
    elif embedded:
        prov["source_worktree"] = embedded
        prov["source_worktree_basis"] = ("embedded build path inside the staged engine; "
                                         "the pin directory records no worktree link")
    else:
        prov["source_worktree_basis"] = ("the pin directory records no worktree link and the "
                                         "staged engine embeds no build path: on-disk facts only")
    if prov["source_worktree"]:
        prov["source_worktree_head"] = worktree_head(prov["source_worktree"])
    prov["ok"] = not problems
    return prov


def warm_flag_capability(engine: Path | None = None) -> dict:
    # DOES THE PINNED ENGINE PARSE THE WARM FLAG?  Answered from the binary, once,
    # and recorded beside the provenance it qualifies.  The flag is a literal the
    # parser compares; a binary that does not contain the literal cannot accept
    # it, and src/program/generate.cpp:4418 prints "unknown argument: %s" for any
    # token it never compares.  The literal's presence is therefore the cheap,
    # offline test, and the boot still fails closed on the started-line gate if a
    # binary carried the string only in its help text.  An unreadable engine
    # raises: capability is never guessed as "absent" when the file cannot be read.
    global WARM_FLAG_SUPPORT
    engine = ENGINE if engine is None else engine
    if WARM_FLAG_SUPPORT is not None and Path(WARM_FLAG_SUPPORT["engine"]) == Path(engine):
        return WARM_FLAG_SUPPORT
    needle = WARM_FLAG.encode()
    hits = 0
    try:
        with open(engine, "rb") as f:
            tail = b""
            while True:
                chunk = f.read(4 << 20)
                if not chunk:
                    break
                hits += (tail + chunk).count(needle)
                tail = chunk[-(len(needle) - 1):] if len(needle) > 1 else b""
    except OSError as e:
        raise RuntimeError(
            f"cannot read {engine} to decide whether it parses {WARM_FLAG}: {e}; "
            f"refusing rather than assuming the flag is absent") from e
    WARM_FLAG_SUPPORT = {
        "flag": WARM_FLAG,
        "engine": str(engine),
        "engine_sha256": sha256_file(engine),
        "occurrences_in_engine": hits,
        "supported": hits > 0,
        "basis": ("the flag literal occurs in the engine binary; the parser compares the "
                  "same literal and prints 'unknown argument' for anything it does not "
                  "(src/program/generate.cpp:4418 on the pinned source)"),
        "not_applicable_when_unsupported": (
            "the ON read-back line, the claim batch read-back and the serve-line "
            "warm_repeat_determinism/helper_busy fields are the flag's own print lines and "
            "cannot exist on a binary that does not parse the flag; they are recorded as "
            "not_applicable with this reason, and the invariants they stood for are gated "
            "from the started argv and /proc environ instead (see the substitute gates)"),
    }
    return WARM_FLAG_SUPPORT


def warm_flag_supported() -> bool:
    return bool(warm_flag_capability().get("supported"))


MEM_PEAK_KEYS = ("max_rss_mib", "min_avail_mib", "max_swap_used_mib", "max_vram_mib")


MEM_SAMPLER_CLASS = None


def load_mem_sampler():
    # Operator directive 2026-11-12 (speed claims are never read apart from
    # their memory cost) already has one implementation: the per-leg peak
    # sampler in bench/ab-v0210/rpcprof/ab9_driver.py.  Reuse that class; do
    # not fork it, so both lanes measure the same way.
    global MEM_SAMPLER_CLASS
    if MEM_SAMPLER_CLASS is None:
        path = ROOT / "bench/ab-v0210/rpcprof/ab9_driver.py"
        spec = importlib.util.spec_from_file_location("ab9_mem_sampler", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        MEM_SAMPLER_CLASS = module.MemSampler
    return MEM_SAMPLER_CLASS


def start_leg_sampler(pid: int, bound: dict) -> dict:
    # The sampler watches the engine this runner booted and is bound the same
    # way the engine-env read-back binds it: pid plus stat_start_ticks.
    state = {"sampler": None, "error": None,
             "bound": {"pid": pid, "stat_start_ticks": bound.get("stat_start_ticks")}}
    try:
        sampler = load_mem_sampler()(pid)
        sampler.start()
        state["sampler"] = sampler
    except Exception as e:
        state["error"] = f"sampler start failed: {e}"[:400]
    return state


def stop_leg_sampler(state: dict) -> dict:
    # Peaks are evidence, never optional: a sampler that failed to start or to
    # read leaves an error behind, and the per-leg gate then fails closed.
    peaks = dict.fromkeys(MEM_PEAK_KEYS)
    rss_reset_ok = None
    sampler = state.get("sampler")
    if sampler is not None:
        try:
            sampler.stop_evt.set()
            sampler.join(10)
            rss_reset_ok = sampler.rss_reset_ok
            peaks = {"max_rss_mib": int(sampler.max_rss_mib),
                     "min_avail_mib": (None if sampler.min_avail_mib == 1 << 30
                                       else int(sampler.min_avail_mib)),
                     "max_swap_used_mib": int(sampler.max_swap_used_mib),
                     "max_vram_mib": dict(sampler.max_vram_mib)}
        except Exception as e:
            state["error"] = f"sampler read failed: {e}"[:400]
        if sampler.is_alive():
            state["error"] = state.get("error") or "sampler thread did not stop"
    return {**peaks, "mem_peak_rss_reset_ok": rss_reset_ok,
            "bound": state.get("bound"), "error": state.get("error")}


def engine_log_clean_text(log_path: Path, rng: tuple[int, int]) -> str:
    with open(log_path, "rb") as f:
        f.seek(rng[0])
        raw = f.read(rng[1] - rng[0])
    return raw.replace(b"\x00", b"").decode(errors="replace")


def wait_health(deadline_s: float) -> tuple[bool, str]:
    t_end = time.time() + deadline_s
    last = ""
    while time.time() < t_end:
        st, body = http_get(HEALTH)
        if st == 200 and isinstance(body, dict) and body.get("loaded"):
            return True, "ok"
        last = f"status={st} body={str(body)[:120]}"
        time.sleep(5)
    return False, f"timeout: {last}"


def server_pid() -> int | None:
    for d in Path("/proc").glob("[0-9]*"):
        try:
            cmd = (d / "cmdline").read_bytes().split(b"\x00")
        except OSError:
            continue
        if any(p.endswith(b"serve/server.py") for p in cmd):
            return int(d.name)
    return None


def newest_server_log() -> Path:
    cands = sorted(ROOT.glob("logs/prod-swift15-*.log"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


def server_log_slice(path: Path, rng: tuple[int, int]) -> str:
    if path is None:
        return ""
    with open(path, "rb") as f:
        f.seek(rng[0])
        raw = f.read(rng[1] - rng[0])
    return raw.replace(b"\x00", b"").decode(errors="replace")


def read_server_sampling_echo(log_path: Path) -> dict | None:
    # The server prints its OWN normalised sampling defaults at startup:
    # "[strata] sampling defaults from the config: k=v, k=v" (serve/server.py:10361-10364),
    # AFTER sampling_defaults_from_config folded aliases, cast floats and dropped
    # nulls.  Reading that line is what lets this runner judge what the server
    # actually computed instead of the raw file text, so an arm that spells
    # repeat_penalty instead of repetition_penalty is equivalent, not a void.
    # None means the line was not found, which fails closed: no proof it loaded.
    if log_path is None:
        return None
    try:
        text = log_path.read_text(errors="replace")
    except OSError:
        return None
    prefix = "[strata] sampling defaults from the config: "
    found = None
    for line in text.splitlines():
        if prefix in line:
            found = line.split(prefix, 1)[1]
    if found is None:
        return None
    out = {}
    for part in found.split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        try:
            out[k.strip()] = float(v.strip())
        except ValueError:
            out[k.strip()] = v.strip()
    return out


def shared_settings_path_for(window_config: Path) -> Path:
    # The server resolves the shared Chat settings from the config path it was
    # given: str(Path(a.config).with_suffix("")) + ".shared-settings.json"
    # (serve/server.py:10630), and loads them only when that file exists.
    return Path(str(Path(window_config).with_suffix("")) + ".shared-settings.json")


def shared_settings_nonempty(path: Path) -> bool:
    # The layer spread LAST before the request (serve/server.py:6409-6412), so a
    # value here can override a config penalty and move an argmax while every
    # other gate stays green.  A file that cannot be read is not proof of empty.
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True
    if not isinstance(raw, dict):
        return True
    return any(v is not None and v != "" for v in raw.values())


def strip_flag_value(args: list, flag: str) -> list:
    out = []
    skip = False
    for a in args:
        if skip:
            skip = False
            continue
        if a == flag:
            skip = True
            continue
        out.append(a)
    return out


def base_config(run_dir: Path = FROZEN_RUN) -> dict:
    # The basis is a parameter now, with FROZEN_RUN as the default so every legacy
    # variant keeps the exact config it was written against.  Only the fastest speed
    # arm passes a different directory, and prepare() proves what that directory
    # declares.  The cache-off transform below is the one intended change to any
    # basis: the conversation cache is dropped and both cache switches are forced to
    # 0, because a reused prompt is not a comparable prompt.
    cfg = json.loads((run_dir / "window-config.json").read_text())
    args, skip = [], False
    for a in cfg["args"]:
        if skip:
            skip = False
            continue
        if a in CACHE_DROP:
            skip = a not in ("--conversation-cache-disk-idle-save",
                             "--conversation-cache-evict-page-cache")
            continue
        if a == "--conversation-cache-mib":
            skip = True
            args += ["--conversation-cache-mib", "0"]
            continue
        args.append(a)
    args += ["--prompt-cache", "0"]
    cfg["args"] = args
    return cfg


def build_variant_config(variant: str, drafting: str, adir: Path) -> dict:
    if variant in BOUNDARY_CONTROL_OVERRIDES:
        cfg = build_variant_config("helper_mt_min_cpu0", drafting, adir)
        if BOUNDARY_CAPTURE and variant == BOUNDARY_VARIANT:
            cfg["env"].update(boundary_env(adir))
        key, val = BOUNDARY_CONTROL_OVERRIDES[variant]
        cfg["env"][key] = val
        return cfg
    # THE FASTEST SPEED ARM READS THE SAVED FASTEST BASIS, NOT THE REPRODUCIBILITY
    # ARM.  It is deliberately not a member of any forcing tuple below (no MT_MIN,
    # no CPU0, no FREEZE, no NO_BORROW), so nothing here rewrites the two tunables
    # that made part3b_b the fastest: STRATA_POOL_SCAN_RESIST=1 and PREFILL_CPU_SHARE
    # =auto stay as that config states them.  Its two required-absent keys are added
    # to env_unset so an INHERITED value in the caller's shell is dropped by the
    # server rather than silently changing the tuple this window reports
    # (serve/server.py:4785 "stated unset: drop any inherited value").
    speed = uses_speed_route(variant)
    cfg = base_config(ARM_REGISTRY[variant][1] if speed else FROZEN_RUN)
    if speed:
        switches, inactive = arm_switches(variant)
        unset = [k for k in (cfg.get("env_unset") or []) if k not in switches]
        cfg.setdefault("env", {}).update(switches)
        for k in FASTEST_REQUIRED_ABSENT_ENV + inactive:
            cfg.setdefault("env", {}).pop(k, None)
            if k not in unset:
                unset.append(k)
        cfg["env_unset"] = unset
    # The base config may carry an engine exe other than the pin: the server
    # starts the config's "exe" field, so the pinned engine must replace it
    # in every field that names a live engine path or sha, or the window
    # boots the wrong engine which exits on unknown flags.
    cfg["exe"] = str(ENGINE)
    if isinstance(cfg.get("engine"), dict):
        cfg["engine"]["path"] = str(ENGINE)
        cfg["engine"]["sha256"] = ENGINE_SHA
        if "source" in cfg["engine"]:
            cfg["engine"]["source"] = str(ENGINE)
    env = cfg.setdefault("env", {})
    args = list(cfg["args"])
    if drafting == "off" or variant == "no_spec_frozen":
        for f in DFLASH_ARGS:
            args = strip_flag_value(args, f)
    if variant == "helper_no_spec_mt_min":
        for f in ("--dflash", "--dflash-block"):
            args = strip_flag_value(args, f)
        args = strip_flag_value(args, "--spec")
        args = strip_flag_value(args, "--suffix-draft")
        args += ["--spec", "5", "--suffix-draft", "0"]
    if variant == "no_spec_frozen":
        args = strip_flag_value(args, "--spec")
    if variant in MT_MIN_FROZEN_VARIANTS and "--pcie-frac" not in args:
        args += ["--pcie-frac", "0"]
    if variant in HELPER_OFF_VARIANTS:
        env["STRATA_PREFILL_HELPER"] = "0"
    if variant in CPU_SHARE_OFF_VARIANTS or variant in MT_MIN_CPU0_VARIANTS:
        env["STRATA_PREFILL_CPU_SHARE"] = "0"
    if variant in MT_MIN_VARIANTS:
        env["STRATA_IQ_MT_MIN"] = "1"
    if variant in FREEZE_VARIANTS or variant in MT_MIN_FROZEN_VARIANTS:
        args += ["--adapt-min-gain", "1000000000", "--adapt-swaps", "0"]
    if variant in NO_BORROW_VARIANTS:
        args += ["--no-prefill-borrow"]
    if WARM_FLAG in args:
        log(f"REFUSING: {WARM_FLAG} already present in the base config args")
        sys.exit(2)
    # THE ARGV FOLLOWS THE PIN.  When the window's engine parses the flag it is
    # added exactly once, as before.  When it does not, sending it is not a
    # stricter window, it is a boot that never serves: the parser exits 2 on the
    # first token it does not know, before any model is loaded.  The capability is
    # read off the binary and recorded, never assumed, and the boot gate below
    # then requires the flag's ABSENCE on that pin, so an argv that drifted back
    # to sending it would still fail closed.
    if warm_flag_supported():
        args += [WARM_FLAG]   # added exactly once
    else:
        log(f"engine does not parse {WARM_FLAG} "
            f"(0 occurrences in {Path(ENGINE).name}); it is NOT added to argv")
    if BOUNDARY_CAPTURE and variant == BOUNDARY_VARIANT:
        env.update(boundary_env(adir))
    cfg["args"] = args
    cfg["log"] = str(adir / "logs/engine.log")
    return cfg


def validate_engine_env(pairs: dict, variant: str, adir: Path) -> None:
    effective = resolve_engine_env(pairs, adir, adir)
    cfg = build_variant_config(variant, "on", adir)
    base_env = base_config().get("env", {})
    for key, value in effective.items():
        if key in (cfg.get("env_unset") or []):
            raise RuntimeError(f"--engine-env {key} conflicts with configured env_unset")
        if any(key in env and str(env[key]) != value for env in (base_env, cfg["env"])):
            raise RuntimeError(f"--engine-env {key} conflicts with an existing config value")


def engine_env_effect(pairs: dict, variant: str, adir: Path) -> dict:
    # Per requested key: did the override set something the config did not
    # already carry ("changed"), or only restate an equal existing value
    # ("restated")?  A conflict is refused earlier, so both are the only cases.
    effective = resolve_engine_env(pairs, adir, adir)
    cfg = build_variant_config(variant, "on", adir)
    base_env = base_config().get("env", {})
    out = {}
    for key, value in effective.items():
        previous = None
        found = False
        for env in (base_env, cfg.get("env") or {}):
            if key in env:
                previous = env[key]
                found = True
        out[key] = {"requested": pairs[key], "value": value,
                    "effect": "restated" if found else "changed",
                    "changed": not found,
                    "previous_value": previous if found else None}
    return out


def variant_config(variant: str, drafting: str, adir: Path, *, engine_env: dict | None = None) -> dict:
    cfg = build_variant_config(variant, drafting, adir)
    if engine_env:
        cfg["env"].update(engine_env)
    (adir / "window-config.json").write_text(json.dumps(cfg, indent=1))
    return cfg


def attempt_dir(variant: str, i: int) -> Path:
    if i == 0:
        return OUT / variant
    suffix = "retry" if i == 1 else f"retry{i}"
    return OUT / f"{variant}_{suffix}"


def fastest_arm_startup_gates(adir: Path, started_lines: list) -> tuple[list, dict]:
    # THE SPEED ARM'S STARTUP PROOFS, required BEFORE the first leg exists.  Each is
    # read from the whole engine log rather than the filtered marker tail, because
    # the null bytes must be stripped and these lines are not in the marker grep.
    # Every one of them is a boot-time line; none of them is a graph-construction
    # line.  Missing or mismatched is a boot failure, so no leg runs against an
    # unproven tuple.
    problems = []
    evidence = {}
    try:
        raw = (adir / "logs/engine.log").read_bytes().replace(b"\x00", b"").decode(errors="replace")
    except OSError as e:
        return [f"engine log unreadable at boot: {e}"], evidence
    text = raw

    # 1. LOOP DEPTH. The adapter declares 1 and the window runs it twice; a boot
    # that silently ran the declared depth would measure a different network.
    depths = LOOP_DEPTH_RE.findall(text)
    evidence["loop_depth_lines"] = [m.group(0) for m in LOOP_DEPTH_RE.finditer(text)][:3]
    if not depths:
        problems.append("engine log lacks the 'loop depth fixed T=...' line at boot")
    else:
        t, declared = depths[-1]
        evidence["loop_depth_t"] = int(t)
        evidence["loop_depth_adapter_declares"] = int(declared)
        if int(t) != 2 or int(declared) != 1:
            problems.append(f"loop depth fixed T={t} (adapter declares {declared}); "
                            f"expected T=2 with the adapter declaring 1")

    # 2. THE HELPER MIRROR. The hello line names the rows and the slot total, so it
    # proves the helper attached with the expected residency instead of merely
    # existing as a process.
    mirrors = HELPER_MIRRORED_RE.findall(text)
    evidence["helper_mirrored_lines"] = [m.group(0) for m in HELPER_MIRRORED_RE.finditer(text)][:3]
    if not mirrors:
        problems.append("engine log lacks the expert-helper mirrored line at boot")
    else:
        rows, mirrored, slots = mirrors[-1]
        evidence["helper_rows"] = int(rows)
        evidence["helper_mirrored_slots"] = int(mirrored)
        evidence["helper_slots_total"] = int(slots)
        if int(rows) <= 0 or int(mirrored) <= 0 or int(slots) <= 0:
            problems.append(f"helper mirror line reads rows={rows} mirrored={mirrored}/{slots}; "
                            f"a non-positive count is not a working helper")

    # 3. SAMPLING. The server's own normalised echo, the same source the per-leg
    # default gates read.  Compared against the recorded thinking defaults with the
    # same helper the leg gate uses, so there is one definition, not two.
    echo = read_server_sampling_echo(newest_server_log())
    evidence["server_defaults_echo_normalised"] = echo
    if not echo:
        problems.append("server startup sampling echo missing or unparseable; "
                        "no proof the operator defaults were loaded")
    elif not truncation_keys_match_recorded_defaults(echo):
        problems.append("server startup sampling echo does not match the recorded "
                        f"thinking defaults {RECORDED_EXPECTED_CONFIG_SAMPLING_DEFAULTS}: "
                        f"echo={echo}")
    else:
        evidence["sampling_echo_matches_recorded_defaults"] = True
    return problems, evidence


def fastest_arm_env_gates(envr: dict) -> list:
    # THE SPEED ARM IS JUDGED AGAINST THE TUNABLES THE SAVED FASTEST BASIS
    # DECLARES, on the RUNNING process's own environment, so an inherited value in
    # the caller's shell cannot silently change the tuple this window reports.  Two
    # directions, both fail closed:
    #  - declared keys must be PRESENT with exactly the declared value.  A missing
    #    key is a failure, not "defaulted to the same thing": the claim is that this
    #    window measured part3b_b's tuple, and an unset variable does not support it.
    #  - the two overrides the basis deliberately does not carry must be ABSENT.
    #    STRATA_IQ_MT_MIN=1 or STRATA_PREFILL_ATOMICS=not_allowed present here would
    #    mean the reproducibility arm's tuple leaked into a speed window, which is
    #    precisely the substitution this arm exists to avoid.
    problems = []
    for key, want in FASTEST_DECLARED_ENV.items():
        got = envr.get(key)
        if got != want:
            problems.append(f"{key}={got!r} expected {want!r} (declared by the saved "
                            f"fastest basis {FASTEST_RUN.name})")
    for key in FASTEST_REQUIRED_ABSENT_ENV:
        got = envr.get(key)
        if got is not None:
            problems.append(f"{key}={got!r} must be ABSENT on the speed arm (the saved "
                            f"fastest basis does not set it; a value here would be the "
                            f"reproducibility arm's tuple)")
    return problems


def pinned_parser_option_literals() -> tuple[set | None, str]:
    # THE PINNED PARSER'S OWN OPTION SURFACE, read from the source the engine was
    # built from rather than from its help text.  The help dump is incomplete (it
    # omits --pcie-frac while the parser accepts it), so it cannot be used to decide
    # compatibility; the parser's string comparisons can.  A missing worktree is not
    # a failure: the return is (None, reason) and the caller records that the check
    # was unavailable instead of inventing a verdict.  The binary's own
    # "unknown argument: X" line at boot is the runtime proof that closes the gap.
    worktree = embedded_worktree(ENGINE) or declared_worktree(PIN_DIR)
    if not worktree:
        return None, "no source worktree recorded for the pinned engine"
    src = Path(worktree) / "src/program/generate.cpp"
    try:
        text = src.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return None, f"cannot read {src}: {e}"
    return set(re.findall(r'"(--[a-z0-9][a-z0-9-]*)"', text)), f"{src}"


def speed_config_problems(cfg: dict, run_dir: Path, variant: str = FASTEST_ARM) -> tuple[list, dict]:
    # OFFLINE VALIDATION OF A GENERATED SPEED CONFIG, run before anything starts so
    # an invalid speed tuple is refused at prepare instead of discovered at boot.
    # Four independent claims, each checked against the thing that can falsify it:
    #  1. every argv flag is one the pinned parser compares, and the warm flag is
    #     sent only where the binary contains it;
    #  2. the workload flags this regime fixes are exactly right;
    #  3. the env the arm declares is present with those values, and the two
    #     reproducibility overrides are absent (or explicitly unset);
    #  4. the sampling block is the recorded thinking defaults.
    problems = []
    evidence = {}
    args = list(cfg.get("args") or [])
    flags = [a for a in args if a.startswith("--")]
    opts, basis = pinned_parser_option_literals()
    evidence["parser_surface_basis"] = basis
    evidence["parser_surface_flags"] = len(opts) if opts is not None else None
    if opts is None:
        evidence["parser_surface_check"] = "unavailable"
    else:
        unknown = sorted({f for f in flags if f not in opts})
        evidence["parser_surface_check"] = "checked"
        evidence["unknown_flags"] = unknown
        if unknown:
            problems.append(f"argv carries flags the pinned parser does not compare: {unknown}")
    if WARM_FLAG in flags and not warm_flag_supported():
        problems.append(f"{WARM_FLAG} is in argv but the pinned engine does not parse it")
    if WARM_FLAG not in flags and warm_flag_supported():
        problems.append(f"{WARM_FLAG} is absent from argv but the pinned engine parses it")

    def flag_values(flag):
        return [args[i + 1] for i, t in enumerate(args[:-1]) if t == flag]

    for flag, want in (("--loop-passes", ["2"]), ("--prompt-cache", ["0"]),
                       ("--conversation-cache-mib", ["0"]), ("--pcie-frac", ["0"]),
                       ("--spec", ["5"]), ("--suffix-draft", ["0"])):
        got = flag_values(flag)
        if got != want:
            problems.append(f"{flag}={got!r} expected {want!r}")
    if "--dflash" not in flags:
        problems.append("argv lacks --dflash (drafting on)")
    if "--conversation-cache-dir" in flags:
        problems.append("argv still carries --conversation-cache-dir; the cache must be off")
    evidence["argv_flags"] = sorted(set(flags))
    evidence["loop_passes"] = flag_values("--loop-passes")
    evidence["prompt_cache"] = flag_values("--prompt-cache")
    evidence["conversation_cache_mib"] = flag_values("--conversation-cache-mib")

    env = cfg.get("env") or {}
    unset = cfg.get("env_unset") or []
    switches, inactive = arm_switches(variant)
    declared = {**FASTEST_DECLARED_ENV, **switches}
    absent = FASTEST_REQUIRED_ABSENT_ENV + inactive
    if variant in SHARED_VARIANTS:
        for key in sorted(set(env).intersection(unset)):
            problems.append(f"config env and env_unset overlap on {key}")
    evidence["declared_env"] = {k: env.get(k) for k in declared}
    evidence["required_absent_env"] = {k: ("absent" if k not in env else env.get(k))
                                       for k in absent}
    evidence["env_unset"] = list(unset)
    for key, want in declared.items():
        if env.get(key) != want:
            problems.append(f"config env {key}={env.get(key)!r} expected {want!r}")
    for key in absent:
        if key in env:
            problems.append(f"config env sets {key}={env.get(key)!r}; it must be absent " +
                            (f"on {variant}" if inactive else "on the fastest speed arm"))
        if key not in unset:
            problems.append(f"config env_unset lacks {key}; an inherited value would not be "
                            f"dropped and could change the tuple silently")

    sampling = cfg.get("sampling") or {}
    evidence["sampling"] = dict(sampling)
    for key, want in RECORDED_EXPECTED_CONFIG_SAMPLING_DEFAULTS.items():
        if sampling.get(key) != want:
            problems.append(f"config sampling {key}={sampling.get(key)!r} expected {want!r}")
    evidence["declared_basis"] = str(run_dir)
    return problems, evidence


def variant_gates(variant: str, envr: dict, started_lines: list) -> list:
    problems = []
    joined = " \n ".join(started_lines)
    if uses_speed_route(variant):
        problems += fastest_arm_env_gates(envr)
        switches, inactive = arm_switches(variant)
        for key, want in switches.items():
            if envr.get(key) != want:
                problems.append(f"{key}={envr.get(key)!r} expected {want!r} ({variant})")
        for key in inactive:
            if key in envr:
                problems.append(f"{key}={envr[key]!r} must be ABSENT ({variant})")
    if variant in BOUNDARY_CONTROL_OVERRIDES:
        key, val = BOUNDARY_CONTROL_OVERRIDES[variant]
        if envr.get(key) != val:
            problems.append(f"{key}={envr.get(key)!r} expected {val!r} (boundary control override)")
    if variant not in BOUNDARY_CONTROL_OVERRIDES and variant in HELPER_OFF_VARIANTS and envr.get("STRATA_PREFILL_HELPER") != "0":
        problems.append(f"STRATA_PREFILL_HELPER={envr.get('STRATA_PREFILL_HELPER')!r} expected 0")
    if variant not in BOUNDARY_CONTROL_OVERRIDES and variant not in HELPER_OFF_VARIANTS and envr.get("STRATA_PREFILL_HELPER") != "1":
        problems.append(f"STRATA_PREFILL_HELPER={envr.get('STRATA_PREFILL_HELPER')!r} expected 1")
    if variant in CPU_SHARE_OFF_VARIANTS and envr.get("STRATA_PREFILL_CPU_SHARE") != "0":
        problems.append(f"STRATA_PREFILL_CPU_SHARE={envr.get('STRATA_PREFILL_CPU_SHARE')!r} expected 0")
    if variant in FREEZE_VARIANTS or variant in MT_MIN_FROZEN_VARIANTS:
        if "--adapt-min-gain 1000000000" not in joined:
            problems.append("engine started line lacks --adapt-min-gain 1000000000")
        if "--adapt-swaps 0" not in joined:
            problems.append("engine started line lacks --adapt-swaps 0")
    if variant in NO_BORROW_VARIANTS and "--no-prefill-borrow" not in joined:
        problems.append("engine started line lacks --no-prefill-borrow")
    if variant == "no_spec_frozen":
        if "--dflash" in joined or "--spec " in f" {joined} ":
            problems.append(f"{variant} still has --dflash or --spec in the started line")
    if variant == "helper_no_spec_mt_min":
        tokens = started_lines[-1].split() if started_lines else []
        def flag_values(flag):
            return [tokens[i + 1] for i, t in enumerate(tokens[:-1]) if t == flag]
        if flag_values("--spec") != ["5"]:
            problems.append(f"helper_no_spec_mt_min --spec={flag_values('--spec')!r} expected ['5']")
        if flag_values("--suffix-draft") != ["0"]:
            problems.append(f"helper_no_spec_mt_min --suffix-draft={flag_values('--suffix-draft')!r} expected ['0']")
        for t in tokens:
            if t.startswith(("--dflash", "--draft", "--mtp", "--lookup")) and t != "--suffix-draft":
                problems.append(f"helper_no_spec_mt_min still has drafting token {t} in the started line")
    if variant in MT_MIN_VARIANTS:
        if envr.get("STRATA_IQ_MT_MIN") != "1":
            problems.append(f"STRATA_IQ_MT_MIN={envr.get('STRATA_IQ_MT_MIN')!r} expected 1 "
                            "(no boot-log proof line exists for this variable; "
                            "the process environment is the proof, recorded here)")
    if variant in MT_MIN_CPU0_VARIANTS and envr.get("STRATA_PREFILL_CPU_SHARE") != "0":
        problems.append(f"STRATA_PREFILL_CPU_SHARE={envr.get('STRATA_PREFILL_CPU_SHARE')!r} expected 0")
    if variant in MT_MIN_VARIANTS:
        wp = envr.get("STRATA_WINDOW_POPULATE")
        if wp is not None and wp != "0":
            problems.append(f"STRATA_WINDOW_POPULATE={wp!r} expected absent or 0")
    if variant in MT_MIN_FROZEN_VARIANTS and "--pcie-frac" not in joined:
        problems.append(f"engine started line lacks --pcie-frac 0 ({variant})")
    return problems


def pin_scan(log_path: Path, *, variant: str | None = None) -> dict:
    # Full-log scan (null bytes stripped), ported from the approved draft_on runner.
    # The ON read-back and claim batch lines print at boot; the prompt-GEMM and
    # loop-BLAS "pin took" lines are created lazily, so their presence is accepted
    # from boot or post-leg scans.  A "pin FAILED" line or a warm-repeat-determinism
    # refusal line fails closed at any scan time.
    with open(log_path, "rb") as f:
        raw = f.read()
    text = raw.replace(b"\x00", b"").decode(errors="replace")
    lines = text.splitlines()
    # Split lines belong to the last boot only.  A supervisor respawn inside one
    # attempt appends a second complete boot to the same log, and a whole-log
    # scan would then see two "layer split across" lines and refuse a valid
    # boot.  Each boot prints its split lines after its own "engine started"
    # line, so the segment after the last start line belongs to exactly one
    # boot.  A log with no start line (the harness hands in a bare excerpt) is
    # one uninterrupted segment and is scanned whole, as before.
    start_indexes = [i for i, ln in enumerate(lines) if STARTED_MARK in ln]
    boot_lines = lines[start_indexes[-1] + 1:] if start_indexes else lines
    on_lines = [ln for ln in lines if ON_READBACK_MARK in ln]
    share_zero = any(
        (m := SHARE_RB_RE.search(ln)) and float(m.group(1)) == 0.0
        for ln in on_lines)
    mtmin_one = any(
        (m := MTMIN_RB_RE.search(ln)) and int(m.group(1)) == 1
        for ln in on_lines)
    scan = {
        "pin_failed": [ln for ln in lines if "pin FAILED" in ln],
        "prefill_pin_took": [ln for ln in lines
                             if "strata prefill gemm" in ln and "(the pin took)" in ln],
        "loop_pin_took": [ln for ln in lines
                          if "strata loop_adapter" in ln and "(the pin took)" in ln],
        # THE FLAG'S OWN PRINT LINES EXIST ONLY WHERE THE FLAG IS PARSED.  The ON
        # read-back block and the claim batch read-back are emitted by the flag's
        # implementation, so on a pin that does not parse the flag their absence
        # says nothing about the invariants and cannot be read as a pass either.
        # They are therefore recorded as not-applicable WITH the capability, and
        # the invariants they carried (prefill CPU share off, STRATA_IQ_MT_MIN 1,
        # claim batch 1) are gated independently from /proc environ in
        # variant_gates and boundary_leg_gates.  On a pin that parses the flag
        # nothing here changes.
        "warm_flag_supported": warm_flag_supported(),
        "on_readback": on_lines,
        "on_readback_share_zero": bool(share_zero),
        "on_readback_mtmin_one": bool(mtmin_one),
        "claim_batch_1": [ln for ln in lines if CLAIM_BATCH_OK in ln],
        # On a pin that does not parse the flag this line is the positive claim
        # batch evidence: the parser prints it ONLY for a value other than 1.
        "claim_batch_armed_lines": [ln for ln in lines if "claim batch" in ln and "armed" in ln],
        "refusal_lines": [ln for ln in lines if any(s in ln for s in REFUSAL_SNIPPETS)],
        "split_across_lines": [ln for ln in boot_lines if "layer split across" in ln],
        "split_dense_lines": [ln for ln in boot_lines if "strata generate: layer split:" in ln],
    }
    if requires_unpinned_atomics_proof(variant):
        suffix = "' is not 'not_allowed': the pin is OFF"
        for site, component in (("prefill", "prefill gemm"), ("loop", "loop_adapter")):
            prefix = f"strata {component}: STRATA_PREFILL_ATOMICS='"
            scan[f"{site}_pin_off"] = [ln for ln in lines
                                        if prefix in ln and ln.rstrip().endswith(suffix)]
    return scan


def read_proc_environ(pid: int) -> dict:
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            raw = f.read()
    except OSError:
        return {}
    envr = {}
    for kv in raw.split(b"\x00"):
        if b"=" in kv:
            k, v = kv.split(b"=", 1)
            envr[k.decode()] = v.decode()
    return envr


def boundary_leg_gates(adir: Path, variant: str, records: list, identity: dict,
                       after_pin: dict, engine_env: dict | None = None) -> tuple[dict, dict]:
    # Per-leg capture condition checks.  A leg's evidence is admissible only when
    # its observed process identity (pid + stat_start_ticks) binds it to the exact
    # booted engine and every gate holds.  The prompt GEMM pin is accepted only
    # from the "(the pin took)" prefill line of this boot (boot or post-leg scan),
    # never from the loop_adapter line.  Claim traces: any trace line rejects the
    # helper-off arm; helper-on arms retain the per-leg layer list as evidence.
    # When trace coverage is required, the expected set is the pack's
    # native expert table restricted to the boot's first-stage layer range.
    gates = {}
    counts = {}
    boot_engine = identity.get("engine", {})
    boot_pin = identity.get("pin_scan", {})
    expected_cards = set(identity.get("expected_vram_cards", ()))
    for r in records:
        name = r["leg"]
        g = {}
        g["leg_bound_to_boot"] = bool(
            r.get("same_process")
            and (r.get("proc_before") or {}).get("pid") == boot_engine.get("pid")
            and (r.get("proc_before") or {}).get("stat_start_ticks") == boot_engine.get("stat_start_ticks")
            and (r.get("proc_after") or {}).get("pid") == boot_engine.get("pid")
            and (r.get("proc_after") or {}).get("stat_start_ticks") == boot_engine.get("stat_start_ticks"))
        try:
            env = read_proc_environ(boot_engine.get("pid", -1))
        except UnicodeError:
            if not engine_env:
                raise
            env = {}
        if engine_env:
            for key, value in engine_env.items():
                g[f"engine_env:{key}"] = env.get(key) == value
        g["proc_env_strata_prefill_claim_trace"] = env.get("STRATA_PREFILL_CLAIM_TRACE") == "1"
        helper_off_control = (variant in BOUNDARY_CONTROL_OVERRIDES
                              and BOUNDARY_CONTROL_OVERRIDES[variant][0] == "STRATA_PREFILL_HELPER")
        if helper_off_control:
            g["proc_env_strata_prefill_helper"] = env.get("STRATA_PREFILL_HELPER") == "0"
        else:
            g["proc_env_strata_prefill_helper"] = env.get("STRATA_PREFILL_HELPER") == "1"
        if variant in BOUNDARY_CONTROL_OVERRIDES and not helper_off_control:
            key, val = BOUNDARY_CONTROL_OVERRIDES[variant]
            g[f"proc_env_{key.lower()}"] = env.get(key) == val
        if boot_pin.get("warm_flag_supported", True):
            g["warm_on_share_zero"] = bool(boot_pin.get("on_readback_share_zero"))
            g["warm_on_mtmin_one"] = bool(boot_pin.get("on_readback_mtmin_one"))
        else:
            # NOT APPLICABLE IS RECORDED AS SUCH, and the invariants those two lines
            # stood for are NOT dropped: variant_gates already gates prefill CPU
            # share 0 and STRATA_IQ_MT_MIN 1 for every variant that declares them
            # (MT_MIN_CPU0_VARIANTS, CPU_SHARE_OFF_VARIANTS), from the booted
            # process's environ.  Restating them here was a second, stricter copy
            # that voided variants which never declared them, so it was removed
            # rather than kept beside the real gate.
            g["warm_on_readback_not_applicable_engine_lacks_flag"] = True
        g["prompt_gemm_pin_took"] = bool(boot_pin.get("prefill_pin_took") or after_pin.get("prefill_pin_took"))
        try:
            leg_text = (adir / f"records/leg_{name}.engine-log.txt").read_text()
            leg_log_readable = True
        except (OSError, ValueError):
            leg_text = ""
            leg_log_readable = False
        # Per-leg memory cost, from the shared ab9 sampler.  A sampler that
        # failed to start or to read is invalid evidence, never a silent gap.
        peaks = r.get("mem_peaks") or {}
        bound = peaks.get("bound") or {}
        g["mem_sampler_ok"] = not peaks.get("error")
        g["mem_sampler_bound_to_engine"] = bool(
            bound.get("pid") is not None
            and bound.get("pid") == boot_engine.get("pid")
            and bound.get("stat_start_ticks") == boot_engine.get("stat_start_ticks"))
        g["mem_peak_rss_mib_numeric"] = isinstance(peaks.get("max_rss_mib"), int) \
            and peaks["max_rss_mib"] > 0
        g["mem_peak_min_avail_mib_numeric"] = isinstance(peaks.get("min_avail_mib"), int) \
            and peaks["min_avail_mib"] > 0
        # SwapTotal minus SwapFree is machine-wide, not attributed to the engine.
        g["mem_peak_max_swap_used_mib_numeric"] = isinstance(peaks.get("max_swap_used_mib"), int) \
            and peaks["max_swap_used_mib"] >= 0
        vram = peaks.get("max_vram_mib")
        g["mem_peak_max_vram_mib_present"] = bool(vram) and set(vram) == expected_cards
        counts[f"{name}_mem_peaks"] = peaks
        g["leg_log_readable"] = leg_log_readable
        trace_marker_lines = [ln for ln in leg_text.splitlines() if "strata claim-trace:" in ln]
        trace_lines = [ln for ln in trace_marker_lines if "strata claim-trace: layer=" in ln]
        layers = []
        for ln in trace_lines:
            m = re.search(r"strata claim-trace: layer=(\d+)", ln)
            if m:
                layers.append(int(m.group(1)))
        counts[f"{name}_claim_trace_lines"] = len(trace_lines)
        counts[f"{name}_claim_trace_layers"] = layers[:64]
        if helper_off_control:
            # A missing or unreadable leg log cannot prove zero trace: the absence
            # gate passes only on a successful read with no claim-trace marker in
            # it. Any marker counts, so a torn or malformed line fails closed just
            # as the helper-on branch treats it.
            g["claim_trace_absent_helper_off"] = leg_log_readable and not trace_marker_lines
            counts[f"{name}_claim_trace_marker_lines"] = len(trace_marker_lines)
        elif STEP2_TRACE_COVERAGE or SINGLE_ARM_TRACE_COVERAGE:
            claim_range = step2_claim_range(boot_pin, identity.get("started_lines", []))
            lo, hi = claim_range["lo"], claim_range["hi"]
            try:
                expected = tuple(x for x in step2_expected_trace_layers()
                                 if claim_range["known"] and (lo is None or lo <= x <= hi))
            except (OSError, ValueError) as e:
                if not SINGLE_ARM_TRACE_COVERAGE:
                    raise
                expected = ()
                claim_range = {**claim_range, "known": False, "reason": f"unreadable native expert table: {e}"}
            g["step2_claim_range_known"] = claim_range["known"]
            counts[f"{name}_claim_trace_split_range"] = claim_range
            visits = {}
            malformed = []
            unexpected = []
            for ln in leg_text.splitlines():
                if "strata claim-trace:" not in ln:
                    continue
                m = STEP2_TRACE_LINE_RE.match(ln.strip())
                if not m:
                    malformed.append(ln.strip()[:120])
                    continue
                layer = int(m.group(1))
                if layer not in expected:
                    unexpected.append(layer)
                    continue
                cand_bad = [c for c in m.group(2).split(",")
                            if c and not STEP2_TRACE_CAND_RE.match(c)]
                if cand_bad:
                    malformed.append(ln.strip()[:120])
                    continue
                visits[layer] = visits.get(layer, 0) + 1
            missing = [x for x in expected if x not in visits]
            # Visit counts need not agree between legs.
            counts[f"{name}_claim_trace_visit_counts"] = visits
            counts[f"{name}_claim_trace_expected_layers"] = list(expected)
            counts[f"{name}_claim_trace_missing_layers"] = missing
            counts[f"{name}_claim_trace_unexpected_layers"] = unexpected
            counts[f"{name}_claim_trace_malformed_lines"] = malformed
            # An unknown range fails closed under both flags. Without the
            # known gate an unreadable split would empty the expected set and a
            # leg with no trace line at all would count as complete.
            g["step2_trace_layers_complete"] = bool(leg_log_readable
                                                    and claim_range["known"]
                                                    and not missing
                                                    and not unexpected
                                                    and not malformed
                                                    and (not SINGLE_ARM_TRACE_COVERAGE or expected))
        gates[name] = g
    return gates, counts


def draft_on_arg_gates(started_lines: list, variant: str = "") -> list:
    # Drafting ON plus the opt-in flag, proven on the actual started argv line
    # (ported verbatim from the approved draft_on runner).
    # IT IS ALSO THE SPEED ARM'S STARTED-LINE GATE.  The workload proofs it already
    # carries (--loop-passes 2, --prompt-cache 0, --conversation-cache-mib 0,
    # --pcie-frac 0, --dflash, --spec 5, --suffix-draft 0) are exactly the ones a
    # speed window must prove on the argv it really ran, so the same checks are used
    # rather than restated in a second function where the two could drift.  The
    # variant name is a parameter only so a failure message names the arm that
    # failed; the checks themselves are identical on every arm.
    problems = []
    if not started_lines:
        return ["no engine started line found in the boot log"]
    tokens = started_lines[-1].split()

    def flag_values(flag):
        return [tokens[i + 1] for i, t in enumerate(tokens[:-1]) if t == flag]

    # THE FLAG'S PRESENCE IS JUDGED AGAINST THE PIN, and both directions fail
    # closed.  A pin that parses it must carry it exactly once, as before.  A pin
    # that does not parse it must carry it ZERO times: if the argv drifted back to
    # sending it, the engine would exit 2 before serving, so requiring its absence
    # on the started line is the same refusal stated one step earlier.  What the
    # flag's ON block used to pin -- prefill CPU share off, STRATA_IQ_MT_MIN 1,
    # the atomics pin -- is gated independently of the flag from /proc environ
    # (variant_gates) and from the 'pin FAILED'/'atomics disallowed' scan, so this
    # pin keeps those invariants instead of inheriting them from a flag the binary
    # does not have.
    n_flag = sum(1 for t in tokens if t == WARM_FLAG)
    if warm_flag_supported():
        if n_flag != 1:
            problems.append(f"{WARM_FLAG} appears {n_flag} times in the started line, expected exactly 1")
    elif n_flag != 0:
        problems.append(f"{WARM_FLAG} appears {n_flag} times in the started line, but the "
                        f"pinned engine does not parse it: expected 0")
    if "--dflash" not in tokens:
        problems.append("drafting on: started line lacks --dflash")
    if flag_values("--spec") != ["5"]:
        problems.append(f"drafting on: --spec={flag_values('--spec')!r} expected ['5']")
    if flag_values("--suffix-draft") != ["0"]:
        problems.append(f"drafting on: --suffix-draft={flag_values('--suffix-draft')!r} expected ['0']")
    if flag_values("--loop-passes") != ["2"]:
        problems.append(f"loop passes: --loop-passes={flag_values('--loop-passes')!r} expected ['2']")
    if flag_values("--conversation-cache-mib") != ["0"]:
        problems.append(f"cache off: --conversation-cache-mib={flag_values('--conversation-cache-mib')!r} expected ['0']")
    if flag_values("--prompt-cache") != ["0"]:
        problems.append(f"cache off: --prompt-cache={flag_values('--prompt-cache')!r} expected ['0']")
    if flag_values("--pcie-frac") != ["0"]:
        problems.append(f"--pcie-frac={flag_values('--pcie-frac')!r} expected ['0']")
    if "--adapt-min-gain" in tokens or "--adapt-swaps" in tokens:
        problems.append(f"started line must NOT carry --adapt-min-gain/--adapt-swaps "
                        f"({variant or 'this variant'}: the freeze is not this arm's)")
    return problems


def boot(adir: Path, variant: str) -> dict:
    ok, why = wait_health(5)
    if ok:
        raise PortOccupied("something already serves :8009 before the window boot")
    env = {**(without_engine_env(os.environ) if ENGINE_ENV else os.environ),
           "STRATA_PROD_BIN": str(ENGINE.parents[1]),
           "STRATA_PROD_CONFIG": str(adir / "window-config.json"),
           "STRATA_PROD_WORK": str(OUT),
           "STRATA_LOG_TOKENS": str(adir / "tokens.txt"),
           "STRATA_DISK_BEST_TRACE": "1"}
    cmd = (f"setsid nohup {LAUNCHER} > {adir / 'logs/boot-window.log'} 2>&1 & echo $!")
    subprocess.run(["bash", "-c", cmd], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                   env=env, cwd=str(ROOT), start_new_session=True)
    log(f"boot {adir.name}: launcher started")
    ok, why = wait_health(900)
    if not ok:
        tail = subprocess.run(["bash", "-c", f"tail -c 4000 {adir / 'logs/engine.log'} 2>/dev/null | tr -d '\\0' | tail -12"],
                              capture_output=True, text=True).stdout
        (adir / "logs/boot-fail-tail.txt").write_text(tail)
        raise BootFailed(f"health timeout: {why}; tail: {tail[-300:]}")
    pid = engine_pid()
    if pid is None:
        raise BootFailed("engine pid not found")
    info = proc_sha_and_ticks(pid)
    envr = {}
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            raw_env = f.read()
        if requires_unpinned_atomics_proof(variant) and not raw_env.endswith(b"\x00"):
            raise ValueError("empty or unterminated child environment capture")
        for kv in raw_env.split(b"\x00"):
            if b"=" in kv:
                k, v = kv.split(b"=", 1)
                key = k.decode()
                if requires_unpinned_atomics_proof(variant) and (not key or key in envr):
                    raise ValueError("empty or duplicate child environment key")
                envr[key] = v.decode()
            elif kv and requires_unpinned_atomics_proof(variant):
                raise ValueError("child environment entry lacks '='")
        if requires_unpinned_atomics_proof(variant) and not envr:
            raise ValueError("empty child environment capture")
    except (OSError, ValueError) as e:
        if requires_unpinned_atomics_proof(variant):
            raise BootFailed(f"child environment capture failed: {e}") from e
        raise
    with open(f"/proc/{pid}/maps") as f:
        maps = f.read()
    identity = {
        "engine": info,
        "env": {k: envr.get(k) for k in
                ("STRATA_POOL_SCAN_RESIST", "STRATA_PREFILL_ATOMICS", "STRATA_VERIFY_PROFILE",
                 "HSA_OVERRIDE_GFX_VERSION", "LD_LIBRARY_PATH", "STRATA_LOG_TOKENS",
                 "STRATA_DISK_BEST_TRACE", "STRATA_LOOP_PLAN_AUDIT",
                 "STRATA_PREFILL_HELPER", "STRATA_PREFILL_CPU_SHARE",
                 "STRATA_IQ_MT_MIN", "STRATA_WINDOW_POPULATE")},
        "rocblas_mapped": str(ROCBLAS.parent) in maps,
        "rocblas_sha256": sha256_file(ROCBLAS),
        "helper_disk_sha256": sha256_file(HELPER),
        "helper_sha_expected": HELPER_SHA,
        "server_cmdline": Path(f"/proc/{server_pid()}/cmdline").read_text().replace("\x00", " ") if server_pid() else None,
    }
    if requires_unpinned_atomics_proof(variant):
        identity["child_env_capture_ok"] = True
    if variant in SHARED_VARIANTS:
        identity["env"].update({k: envr.get(k) for k in ATTN_KEYS})
    if BOUNDARY_CAPTURE and variant == BOUNDARY_VARIANT:
        expected_boundary = boundary_env(adir)
        identity["env"].update({k: envr.get(k) for k in expected_boundary})
        identity["boundary_capture"] = {**boundary_marker(variant), "env_expected": expected_boundary}
    problems = []
    if BOUNDARY_CAPTURE and variant == BOUNDARY_VARIANT:
        for k, v in boundary_env(adir).items():
            if envr.get(k) != v:
                problems.append(f"boundary env {k}={envr.get(k)!r} expected {v!r}")
    if info["sha256"] != ENGINE_SHA:
        problems.append(f"engine sha {info['sha256']}")
    if info["exe"] != os.path.realpath(ENGINE):
        problems.append(f"engine exe {info['exe']} != pinned {os.path.realpath(ENGINE)}")
    if not uses_speed_route(variant):
        # THE REPRODUCIBILITY ARM'S TUPLE, AND ONLY ON THE ARMS THAT DECLARE IT.
        # These two lines used to run unconditionally, which is what stopped the
        # window: the saved fastest basis deliberately runs scan resistance 1 and
        # carries neither PREFILL_ATOMICS nor IQ_MT_MIN, so a boot on its own valid
        # tuple was refused with exactly "STRATA_POOL_SCAN_RESIST != 0" and
        # "STRATA_PREFILL_ATOMICS != not_allowed".  The messages and their order are
        # untouched for every legacy variant; the fastest arm is judged by
        # variant_gates -> fastest_arm_env_gates against its own declared tuple
        # (present with the declared value, and the two overrides ABSENT).
        if envr.get("STRATA_POOL_SCAN_RESIST") != "0":
            problems.append("STRATA_POOL_SCAN_RESIST != 0")
        if envr.get("STRATA_PREFILL_ATOMICS") != "not_allowed":
            problems.append("STRATA_PREFILL_ATOMICS != not_allowed")
    if envr.get("HSA_OVERRIDE_GFX_VERSION") != "9.0.6":
        problems.append("HSA_OVERRIDE_GFX_VERSION != 9.0.6")
    if envr.get("STRATA_VERIFY_PROFILE"):
        problems.append("STRATA_VERIFY_PROFILE set")
    if envr.get("LD_LIBRARY_PATH") != "/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib":
        problems.append(f"LD_LIBRARY_PATH {envr.get('LD_LIBRARY_PATH')}")
    if not envr.get("STRATA_LOG_TOKENS"):
        problems.append("STRATA_LOG_TOKENS missing")
    if not identity["rocblas_mapped"]:
        problems.append("custom rocblas not mapped")
    if identity["helper_disk_sha256"] != HELPER_SHA:
        problems.append(f"companion helper sha {identity['helper_disk_sha256']} != pinned {HELPER_SHA}")
    markers = subprocess.run(
        ["bash", "-c",
         f"tail -c 200000 {adir / 'logs/engine.log'} | tr -d '\\0' | "
         f"grep -iE 'engine started|loop plan audit|rocblas|adaptive swaps|swaps/window|"
         f"warm-repeat-determinism|claim batch|atomics disallowed|read-back mismatch' | tail -200"],
        capture_output=True, text=True).stdout
    (adir / "records/boot_log_markers.txt").write_text(markers)
    started_lines = STARTED_RE.findall(markers.replace("[strata] ", ""))
    vgates = variant_gates(variant, envr, started_lines)
    problems += vgates
    if uses_speed_route(variant):
        # THE SPEED ROUTE'S STARTUP PROOFS, BEFORE ANY LEG.  Loop depth T=2 with the
        # adapter declaring 1, the helper's mirrored line, and the server's own
        # sampling echo gated against the recorded thinking defaults.  All three are
        # boot-time lines.  The two loop plan audit lines are NOT here on purpose:
        # they are graph-construction lines printed when a request's graphs are
        # built, so they are required in the first leg's own log instead of
        # demanding a request this regime does not have.
        sgates, sevent = fastest_arm_startup_gates(adir, started_lines)
        problems += sgates
        identity["speed_startup_gates"] = sevent
        # THE WORKLOAD PROOFS, ON THE ARGV THE ENGINE REALLY RAN.  The same checks the
        # draft-on capture arm uses, because they are the same claims: loop passes 2,
        # both caches 0, pcie-frac 0, drafting on with spec 5 and suffix-draft 0, and
        # no adaptive-swap overrides this arm does not declare.  Proven from the
        # started line, not from the config file the runner itself just wrote.
        workload = draft_on_arg_gates(started_lines, variant)
        problems += workload
        identity["speed_started_line_gates"] = workload
    if BOUNDARY_CAPTURE and variant == BOUNDARY_VARIANT and DRAFTING == "on":
        problems += draft_on_arg_gates(started_lines, variant)
    identity["started_lines"] = started_lines[-1:]
    identity["variant_gates"] = vgates
    pin = pin_scan(adir / "logs/engine.log", variant=variant)
    identity["pin_scan"] = pin
    identity["pin_scan_limitation"] = (
        "the prefill-GEMM and loop-BLAS 'pin took' lines are created lazily; their "
        "boot presence is recorded here and their absence is re-checked after the "
        "legs and fails closed there; a 'pin FAILED' line or a warm-repeat-"
        "determinism refusal line fails closed now")
    if requires_unpinned_atomics_proof(variant):
        identity["pin_scan_limitation"] = (
            "with a verified child environment and STRATA_PREFILL_ATOMICS absent, the "
            "positive pin markers are not applicable, not proof of an atomics mode; "
            "contradictory pin-took or pin-OFF markers, pin failures and refusals "
            "still fail closed")
    if pin["refusal_lines"]:
        problems.append("warm-repeat-determinism refusal line in the engine log; "
                        "the engine should have exited before serving (fail closed): "
                        + pin["refusal_lines"][-1][:200])
    if pin["pin_failed"]:
        problems.append("atomics 'pin FAILED' line in the engine log; refusing to run (fail closed)")
    if pin.get("warm_flag_supported", True):
        if not pin["on_readback"]:
            problems.append("engine log lacks the --warm-repeat-determinism ON read-back line at boot")
        else:
            if not pin["on_readback_share_zero"]:
                problems.append("ON read-back line lacks prefill CPU share read-back 0.0")
            if not pin["on_readback_mtmin_one"]:
                problems.append("ON read-back line lacks STRATA_IQ_MT_MIN read-back 1")
        if not pin["claim_batch_1"]:
            problems.append("engine log lacks the claim batch read-back 1 line (line 10416); "
                            "any other claim-batch value exits 2 before serving: boot failure")
    else:
        # THE ONE INVARIANT THAT WOULD OTHERWISE BE UNGUARDED HERE IS THE CLAIM
        # BATCH.  The flag's ON block printed it, and this pin never prints that
        # block, so it is read from two sources that do exist instead of being
        # waived:
        #  - /proc environ: the launcher's own value, which the read-back restated.
        #  - the engine log: the pinned parser prints "claim batch %lld armed"
        #    ONLY when the value is not 1 (src/prefill/prefill.cpp, the
        #    hp_batch_noted lambda), so on this pin the ABSENCE of that line is the
        #    positive evidence that the batch is 1.
        # Not restated here, because they are already gated on this path:
        #  - prefill CPU share 0: variant_gates, MT_MIN_CPU0_VARIANTS, which holds
        #    helper_mt_min_cpu0 (the ON read-back only restated the same value).
        #  - STRATA_IQ_MT_MIN 1: variant_gates, MT_MIN_VARIANTS, whose own comment
        #    records that /proc environ is the proof for this variable.
        #  - STRATA_PREFILL_ATOMICS not_allowed and the 'pin FAILED' scan: above.
        claim_env = envr.get("STRATA_CLAIM_BATCH")
        if claim_env not in (None, "", "1"):
            problems.append(f"STRATA_CLAIM_BATCH={claim_env!r} expected 1 or unset (default 1)")
        armed = pin.get("claim_batch_armed_lines") or []
        if armed:
            problems.append("engine log prints a claim batch other than 1, which exits 2 "
                            "before serving: " + armed[-1][:200])
    if STEP2_SEQUENCE and BOUNDARY_CONTROL_OVERRIDES.get(variant) != ("STRATA_PREFILL_HELPER", "0"):
        claim_range = step2_claim_range(pin, identity["started_lines"])
        identity["step2_claim_range"] = claim_range
        if not claim_range["known"]:
            problems.append(f"step-2 claim range unknown: {claim_range['reason']}")
    st, body = http_get(HEALTH)
    identity["health"] = {"status": st, "body": body}
    if BOUNDARY_CAPTURE and variant == BOUNDARY_VARIANT and not problems:
        identity["expected_vram_cards"] = sorted(expected_vram_cards())
    identity["problems"] = problems
    (adir / "records/boot_identity.json").write_text(json.dumps(identity, indent=1))
    log("boot identity: " + ("; ".join(problems) if problems else "ALL GATES PASS"))
    if problems:
        raise BootFailed("; ".join(problems))
    return identity


def build_msgs() -> list:
    docs = phw.build_documents(seed=20261208, doc_tokens=160000, small_doc_tokens=80000)
    return [{"role": "user", "content": docs["doc_a"] + phw.Q_A1}]


def first_leg_stage_audits(leg_text: str) -> tuple[list, dict]:
    # THE TWO STAGE AUDITS ARE GRAPH-CONSTRUCTION LINES, NOT STARTUP LINES.  The
    # pinned source builds them where the request's graphs are built
    # (src/core/verify.cpp:1612-1672), so a boot cannot print them and demanding
    # them at startup would require a request this five-leg regime does not have.
    # They are required here, in the FIRST LEG's own log slice, which is the request
    # that captures the graphs: that leg is the first opportunity the proof exists,
    # and it is still before leg two, so nothing is averaged over an unproven pass.
    # The stages are not hardcoded to 30/48: the split is read off the audits
    # themselves and required to CHAIN, so a different split cannot borrow this
    # window's numbers and silently pass.
    seen, order = {}, []
    for m in STAGE_AUDIT_RE.finditer(leg_text):
        key = (int(m.group(1)), int(m.group(2)))
        passes = sorted(int(x) for x in m.group(4).split(",") if x.strip() != "")
        entry = {"stage": list(key), "visits": int(m.group(3)), "passes": passes}
        if key not in seen:
            seen[key] = entry
            order.append(key)
    audits = [seen[k] for k in order]
    evidence = {"stage_audits": audits, "source": "the first leg's own engine log slice"}
    problems = []
    if len(audits) < 2:
        problems.append(f"first leg's log carries {len(audits)} distinct loop plan audit "
                        f"stage(s), expected both stages")
        return problems, evidence
    for a in audits:
        if a["visits"] != 2:
            problems.append(f"stage {a['stage']} visits {a['visits']}, expected 2")
        if a["passes"] != [0, 1]:
            problems.append(f"stage {a['stage']} passes {a['passes']}, expected [0, 1]")
    chained = all(audits[i]["stage"][1] == audits[i + 1]["stage"][0]
                  for i in range(len(audits) - 1))
    if not chained:
        problems.append("stage audits do not chain: "
                        + " then ".join(f"[{a['stage'][0]},{a['stage'][1]})" for a in audits))
    return problems, evidence


def run_legs(adir: Path, variant: str | None = None) -> list:
    token_log = adir / "tokens.txt"
    log_path = adir / "logs/engine.log"
    msgs = build_msgs()
    payload_sha = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()
    if payload_sha != FROZEN_PAYLOAD_SHA:
        raise LegInvalid(f"payload sha {payload_sha} != frozen {FROZEN_PAYLOAD_SHA}")
    # The body that goes on the wire is built ONCE PER LEG, inside the loop below,
    # from that leg's DECLARED PURPOSE, and the values recorded are read off that
    # same object.  request_sampling_as_sent is the request AS SENT.  It can no
    # longer be built once for the whole window: the two purposes require two
    # different temperatures and the temperature is part of the body.
    # TWO ORIGINS FOR THE HASH, ON PURPOSE: payload_sha above hashes the
    # messages alone and is compared with FROZEN_PAYLOAD_SHA exactly as before,
    # because every past arm's recorded payload_sha256 was computed that way and
    # repointing the reference would make every historical record unverifiable.
    # The whole-body hash below is a SEPARATE value under its own name; it covers
    # temperature, max_tokens, stream and chat_template_kwargs and is recorded,
    # NOT YET GATED (no pinned reference exists; pinning one is the operator's
    # decision, not this runner's).
    # The per-leg body is hashed with the same whole-body origin as before, so the
    # recorded body sha follows the leg's own purpose.
    # The per-attempt window-config.json THIS runner wrote, read back here.  No
    # RUNNER reads it after writing it; the launcher does pass it to the server,
    # which loads it as per-request defaults, so the file is read by the server,
    # just never checked by the side that wrote it.
    # Its "sampling" block is a DEFAULTS layer and is expected to DIFFER from the
    # request: the server spreads model-card defaults, then this block, then the
    # shared Chat settings, and then the request's own non-null fields win (merge
    # site serve/server.py:6409-6412 in /mnt/srcds/Strata).  temperature 1.0 in
    # the config beside a 0.0 request is therefore correct, and this runner
    # compares the config against the frozen expected DEFAULTS, never against the
    # request.  Forcing the two equal would change the regime, not enforce it.
    try:
        cfg_sampling = dict((json.loads((adir / "window-config.json").read_text())
                             .get("sampling") or {}))
        cfg_sampling_read = True
    except (OSError, ValueError):
        cfg_sampling = {}
        cfg_sampling_read = False
    srv_log_for_echo = newest_server_log()
    normalised_defaults = read_server_sampling_echo(srv_log_for_echo)
    shared_path = shared_settings_path_for(adir / "window-config.json")
    shared_nonempty = shared_settings_nonempty(shared_path)
    # THE LAYERS ARE RECORDED SIDE BY SIDE, and what stays unknowable is named
    # precisely.  The request body carries temperature only among the sampling
    # fields; top_p, top_k and min_p come from the operator-editable config block;
    # the shared Chat settings are spread last before the request.
    # CORRECTION 2026-12-16 (oracle ruling four): an earlier version of this
    # comment said an engine-side echo of the effective values "needs an engine
    # change and a rebuild".  That claim is FALSE and is withdrawn.  The server
    # already builds the per-request engine key (StrataEngine.sampling_keys,
    # serve/server.py:1757, used at :2356 and :2874) and already prints the
    # config's sampling block at startup (:10361-10364); this runner now reads that
    # startup echo, so no engine change or rebuild is needed for either.  What is
    # genuinely unknowable to this runner is the EFFECT of the shared settings
    # layer, because re-deriving the server's merge would be a guess dressed as a
    # measurement.  The closure chosen instead is the cheapest honest one: read the
    # shared settings file the server reads and REFUSE the leg when it is
    # non-empty.  That layer is the dangerous one because it is spread last and can
    # override a config penalty and move an argmax while every other gate is green.
    # STILL NOT ESTABLISHED HERE, recorded rather than asserted: whether the
    # engine's greedy path applies top_k and top_p at all.  That is not in the
    # arm's files and is not decided by this runner.
    effective_sampling = {
        "status": "not_yet_verified",
        "why": "assembled by the server from model-card defaults, the config "
               "sampling block and the shared settings, then the request; the "
               "runner does not re-implement that merge",
        "merge_site": "serve/server.py:6409-6412 in /mnt/srcds/Strata",
        "key_builder": "serve/server.py:1757 StrataEngine.sampling_keys "
                       "(used at :2356 and :2874)",
        "server_defaults_echo": "serve/server.py:10361-10364",
        "shared_settings_layer": {
            "path": str(shared_path),
            "nonempty": shared_nonempty,
            "closure": "refused when non-empty, see shared_settings_absent_or_empty",
        },
        "remaining_gap": "the merge itself is not re-derived here",
        "withdrawn_claim": "an earlier note said an engine-side echo needs an "
                           "engine change and a rebuild; that was false at the "
                           "time and is corrected here",
        "naming_note": "the gate dict carries sampling properties only: stream was "
                       "removed and max_tokens is recorded, so the gate name "
                       "matches its contents",
        "type_limitation": "values are compared, not types: temperature False "
                           "compares equal to 0.0. Recorded, not gated.",
        "staged_arm_gap": "the staged capture arm's leg records carry no sampling "
                          "key and no request-level max_tokens, and its runner "
                          "cannot be pinned to a commit; left as a recorded gap, "
                          "not backfilled or inferred",
    }
    records = []
    try:
        for name in LEG_NAMES:
            if stop_requested():
                log("STOP file found; ending the ladder")
                raise StopRequested(name)
            pid = engine_pid()
            if pid is None:
                raise RuntimeError(f"engine pid gone before {name}")
            before_proc = proc_sha_and_ticks(pid)
            before_mem, before_host, before_vram = proc_mem(pid), host_mem(), vram_snapshot()
            tok_before = token_log.stat().st_size
            log_before = log_path.stat().st_size
            srv_log = newest_server_log()
            srv_before = srv_log.stat().st_size if srv_log else 0
            log(f"LEG {name} start: pid={pid} tok_offset={tok_before} log_offset={log_before}")
            # THE LEG'S PURPOSE IS READ HERE, BEFORE THE BODY EXISTS, and it is the
            # only thing that decides the temperature.  leg_purpose_for raises on an
            # undeclared purpose, so no leg can reach the wire without a purpose,
            # and the purpose is never inferred from a temperature.
            purpose = leg_purpose_for(name)
            # The SAME body object built here is the one sent, and its bytes are
            # the ones hashed into request_body_sha256_unpinned_record, so the
            # record and the wire cannot disagree.
            req_body = build_chat_body(msgs, REQUEST_MAX_TOKENS, purpose)
            request_sampling = request_sampling_as_sent(req_body)
            body_sha = hashlib.sha256(json.dumps(req_body, sort_keys=True).encode()).hexdigest()
            sampler_state = start_leg_sampler(pid, before_proc)
            status, out, err, seconds = post_chat_body(req_body)
            peaks = stop_leg_sampler(sampler_state)
            tok_after = token_log.stat().st_size
            log_after = log_path.stat().st_size
            srv_after = srv_log.stat().st_size if srv_log else 0
            srv_text = server_log_slice(srv_log, (srv_before, srv_after))
            srv_done = [ln for ln in srv_text.splitlines() if "DONE" in ln]
            pid2 = engine_pid()
            after_proc = proc_sha_and_ticks(pid2) if pid2 else None
            after_mem = proc_mem(pid) if pid2 else {}
            try:
                with open(f"/proc/{pid}/clear_refs", "w") as f:
                    f.write("5")
            except OSError:
                pass
            after_host, after_vram = host_mem(), vram_snapshot()
            with open(token_log, "rb") as f:
                f.seek(tok_before)
                sidecar = f.read(tok_after - tok_before).replace(b"\x00", b"").decode(errors="replace")
            ids = [int(m) for m in TOKEN_RE.findall(sidecar)]
            answer = ""
            usage = {}
            finish = None
            if out:
                answer = (out.get("choices") or [{}])[0].get("message", {}).get("content") or ""
                finish = (out.get("choices") or [{}])[0].get("finish_reason")
                usage = out.get("usage") or {}
            cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)) or 0
            leg_text = engine_log_clean_text(log_path, (log_before, log_after))
            prompts = PROMPT_RE.findall(leg_text)
            completed_serve = [ln for ln in leg_text.splitlines()
                               if SERVE_COMPLETED_RE.search(ln) and PROMPT_RE.search(ln)]
            done_lines = [ln for ln in leg_text.splitlines() if "DONE" in ln]
            markers = [ln for ln in leg_text.splitlines()
                       if any(m.lower() in ln.lower() for m in RETRY_MARKERS_CI)
                       or any(m in ln for m in RETRY_MARKERS_CS)]
            same_proc = before_proc["pid"] == (after_proc or {}).get("pid") and \
                before_proc["stat_start_ticks"] == (after_proc or {}).get("stat_start_ticks", -1)
            valid = status == 200 and bool(answer) and same_proc
            rec = {
                "leg": name, "engine_pid": pid, "proc_before": before_proc,
                "proc_after": after_proc, "same_process": same_proc, "valid": valid,
                # The DECLARED purpose, in the record, beside the gates that were
                # judged against it.  It was declared before the body was built,
                # so a leg that declared one purpose and sent another temperature
                # shows up here as a failed gate rather than a reinterpretation.
                "purpose": purpose,
                "purpose_required_temperature": LEG_PURPOSE_REQUIRED_TEMPERATURE[purpose],
                # The sampling layers as recorded, plus the one hash that covers
                # the whole body.  "effective" is recorded, not computed.  The
                # GATED view of the defaults is the server's normalised startup
                # echo below, never the raw block here: the raw block differs by
                # spelling (aliases) and by harmless extra keys, so gating the RAW
                # BLOCK would void legitimate arms.  What does gate, for SPEED legs
                # only, is three keys of that normalised echo.  The gates that
                # judge these are in leg_evidence, beside usage_prompt_154734.
                "sampling": {"request_as_sent": request_sampling,
                             # The ACTUAL body's key set, recorded so the
                             # field-set gate judges what was really sent rather
                             # than the filtered sampling view, which would drop
                             # exactly the field the gate must catch.
                             "request_body_fields": sorted(req_body),
                             "config_defaults_as_read": cfg_sampling,
                             "config_defaults_read_ok": cfg_sampling_read,
                             "server_defaults_echo_normalised": normalised_defaults,
                             "shared_settings_path": str(shared_path),
                             "shared_settings_nonempty": shared_nonempty,
                             "effective": dict(effective_sampling)},
                # Named so a reader cannot mistake it for the gated sha beside it.
                "request_body_sha256_unpinned_record": body_sha,
                "request_body_sha256_comparison": "none",
                "payload_sha256": payload_sha, "http_status": status, "finish_reason": finish,
                "usage": usage, "prompt_tokens": usage.get("prompt_tokens"),
                "cached_tokens": cached, "completion_tokens": usage.get("completion_tokens"),
                "seconds": seconds, "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
                # THE PER-LEG MEASUREMENTS, one place, read from this leg's own
                # serve line: prompt and generated seconds, both printed rates,
                # and the accepted and offered draft counts.  verify_rounds is
                # None with its reason because the log prints no such count.
                "measurements": serve_measurements(leg_text),
                "token_count": len(ids), "token_ids_sha256": hashlib.sha256(
                    ",".join(map(str, ids)).encode()).hexdigest(),
                "token_log_offsets": [tok_before, tok_after],
                "log_offsets": [log_before, log_after],
                "prompt_lines": prompts, "done_line_count": len(done_lines),
                "done_lines": done_lines[:5], "retry_markers": markers[:10],
                "completed_serve_line_count": len(completed_serve),
                "completed_serve_lines": completed_serve[:5],
                "server_log_path": str(srv_log) if srv_log else None,
                "server_log_offsets": [srv_before, srv_after],
                "server_done_lines": srv_done[:5],
                "mem": {"before": before_mem, "after": after_mem,
                        "host_before": before_host, "host_after": after_host,
                        "vram_before": before_vram, "vram_after": after_vram,
                        "peaks": peaks},
                "mem_peaks": peaks,
                "http_error": err[-500:],
            }
            records.append(rec)
            (adir / f"records/leg_{name}.json").write_text(json.dumps(rec, indent=1))
            (adir / f"records/leg_{name}.engine-log.txt").write_text(leg_text)
            (adir / f"records/leg_{name}.token-ids.txt").write_text(",".join(map(str, ids)))
            log(f"LEG {name} done: status={status} finish={finish} valid={valid} "
                f"prompt={usage.get('prompt_tokens')} cached={cached} "
                f"completion={usage.get('completion_tokens')} ids={len(ids)} "
                f"sha={rec['token_ids_sha256'][:16]} reused_lines={prompts} "
                f"retry_markers={len(markers)} same_proc={same_proc}")
            if not valid:
                raise LegInvalid(
                    f"{name}: status={status} answer_empty={not answer} same_process={same_proc}")
            if uses_speed_route(variant) and name == LEG_NAMES[0]:
                # THE ORDER, STATED PLAINLY: startup proofs (loop depth, helper
                # mirror, sampling echo) are gated in boot(), BEFORE this leg is
                # built.  The two stage audits can only exist once a request's
                # graphs are built, so they are gated HERE, on the first leg's own
                # slice, and a failure raises before the loop reaches leg two.  The
                # five-leg regime is unchanged: no probe request is added.
                audit_problems, audit_evidence = first_leg_stage_audits(leg_text)
                rec["first_leg_stage_audits"] = audit_evidence
                rec["first_leg_stage_audit_problems"] = audit_problems
                (adir / f"records/leg_{name}.json").write_text(json.dumps(rec, indent=1))
                if audit_problems:
                    raise LegInvalid(f"{name}: loop plan audit: " + "; ".join(audit_problems))
            if name != LEG_NAMES[-1]:
                ok, why = wait_health(180)
                if not ok:
                    raise RuntimeError(f"health lost between legs: {why}")
                time.sleep(10)
    finally:
        cleanup_sess(adir)
    return records


def leg_evidence(r: dict, adir: Path) -> dict:
    # Ported verbatim from the approved draft_on runner (4539f876): per-leg
    # capture/evidence gates off the one completed serve line and the leg record.
    name = r["leg"]
    g = {}
    g["same_process"] = bool(r.get("same_process"))
    g["no_retry_markers"] = not (r.get("retry_markers") or [])
    g["usage_prompt_154734"] = r.get("prompt_tokens") == USAGE_PROMPT_TOKENS
    # The sampling regime, beside the other per-request regime properties, judged
    # on the NORMALISED defaults the server computed rather than on the raw file
    # block: the server folds aliases, casts floats and drops nulls before use
    # (sampling_defaults_from_config, serve/server.py:9637), so an arm that spells
    # repeat_penalty, the documented alias, is equivalent and must not be voided.
    # Penalties are gated because they add to the logits and can move an argmax,
    # for both purposes.  max_tokens is recorded only and, for a DETERMINISM leg,
    # self-enforces through the frozen token count and token sha.  stream is gone:
    # it is transport.
    # TRUNCATION (top_p, top_k, min_p) IS SCOPED BY PURPOSE.  The old rationale
    # here -- that truncation cannot remove rank 1 and so cannot change an argmax --
    # HOLDS ONLY AT TEMPERATURE ZERO, and it was written for DETERMINISM legs; it
    # is scoped to them now, not deleted.  At temperature one the truncated tail is
    # exactly what gets sampled, so a top_k of 1 or a top_p of 0.5 makes the leg
    # effectively greedy at temperature one while every other gate stays green and
    # the report still says default sampling.  SPEED legs are therefore covered by
    # truncation_keys_match_recorded_defaults, applied below for that purpose
    # only.  Oracle ruling of 2026-12-16, which voided the unscoped version.
    sent = (r.get("sampling") or {}).get("request_as_sent") or {}
    pen = (r.get("sampling") or {}).get("server_defaults_echo_normalised")
    rep = (pen or {}).get("repetition_penalty")
    pres = (pen or {}).get("presence_penalty")
    freq = (pen or {}).get("frequency_penalty")
    penalties_on = (rep not in (None, NEUTRAL_REPETITION_PENALTY)
                    or pres not in (None, NEUTRAL_PRESENCE_PENALTY)
                    or freq not in (None, NEUTRAL_FREQUENCY_PENALTY))
    # THE REQUIRED TEMPERATURE IS PER PURPOSE, and the purpose is the one the leg
    # DECLARED, read from the record rather than inferred from what was sent.  A
    # SPEED leg requires request temperature exactly one; a DETERMINISM leg
    # requires exactly zero, unchanged and not relaxed.  Both are exact equality
    # against a named constant and both fail closed: a missing or unparseable
    # temperature equals neither constant, so it fails rather than passing.
    declared = r.get("purpose")
    required_temperature = LEG_PURPOSE_REQUIRED_TEMPERATURE.get(declared)
    g["leg_purpose_declared"] = declared in LEG_PURPOSES
    g["request_temperature_matches_leg_purpose"] = (
        required_temperature is not None
        and sent.get("temperature") == required_temperature)
    # None means the server's startup echo was not found, which fails closed: no
    # proof the block was loaded at all.  The old "the file parsed" gate was
    # vacuous because it passed on an empty dict and on a block never loaded.
    # Empty counts as not parsed: an echo with no key=value pairs is no proof
    # that a block was loaded, which was the vacuous-gate defect.
    g["server_sampling_defaults_echo_parsed"] = bool(pen)
    g["penalties_neutral"] = not penalties_on
    g["penalty_last_n_absent_while_penalties_on"] = not (
        penalties_on and (pen or {}).get("penalty_last_n") is not None)
    # The shared settings layer is spread LAST before the request
    # (serve/server.py:6409-6412), so it can override a config penalty and move an
    # argmax while every other gate stays green.  Refused when non-empty.
    g["shared_settings_absent_or_empty"] = not (
        (r.get("sampling") or {}).get("shared_settings_nonempty"))
    # THE KEY-SET TEST, for every purpose.  The body builder emits only
    # temperature, max_tokens, stream, chat_template_kwargs, model and messages, so
    # a truncation key, a penalty or any other field arriving inside the request is
    # an unexpected field and fails closed.  This is the property the old
    # exact-dictionary check gave, restored as a set test rather than a value test.
    # It reads the RECORDED body key set when the record carries one, because the
    # sampling-as-sent dict is filtered and would silently drop exactly the field
    # this gate exists to catch; a record without it falls back to the filtered
    # view and still fails closed on the five named fields.
    sent_body_fields = (r.get("sampling") or {}).get("request_body_fields")
    judged_fields = sent_body_fields if sent_body_fields is not None else sent
    g["sent_fields_within_permitted_set"] = (
        all(k in ALLOWED_REQUEST_BODY_FIELDS for k in judged_fields)
        and not any(k in judged_fields for k in SENT_FIELDS_NOT_PERMITTED))
    if declared == LEG_PURPOSE_SPEED:
        # Truncation keys are gated for SPEED legs only; a DETERMINISM leg keeps
        # its own rationale, scoped above.
        g["truncation_keys_match_recorded_defaults"] = (
            truncation_keys_match_recorded_defaults(pen))
        # RESTORED 2026-12-16 (oracle item six): the config's sampling block is
        # judged as a WHOLE DICT against the thinking set, so an added key or a
        # stray value voids the leg instead of passing on three keys.  The block
        # is a defaults layer and legitimately carries temperature 1.0, so this is
        # a restore of the earlier gate, not a regeneration of the file.
        g["config_sampling_block_matches_thinking_set"] = (
            (r.get("sampling") or {}).get("config_defaults_as_read")
            == RECORDED_EXPECTED_CONFIG_SAMPLING_DEFAULTS)
        # RESTORED 2026-12-16 (oracle item six): the generation cap and the stream
        # flag are gated for SPEED legs.  The generated rate this window reports is
        # only comparable at the 3600 cap; a cap drift from 3600 silently measures
        # a different regime, so a drift voids the leg rather than passing.
        g["request_cap_3600_and_stream_false"] = (
            sent.get("max_tokens") == REQUEST_MAX_TOKENS
            and sent.get("stream") is False)
    g["usage_cached_zero"] = (r.get("cached_tokens") or 0) == 0
    g["ids_nonempty"] = (r.get("token_count") or 0) > 0
    g["ids_match_completion"] = (r.get("token_count") is not None
                                 and r.get("completion_tokens") is not None
                                 and r.get("token_count") == r.get("completion_tokens"))
    saved = adir / f"records/leg_{name}.token-ids.txt"
    try:
        g["token_hash_saved_matches"] = sha256_file(saved) == r.get("token_ids_sha256")
    except OSError:
        g["token_hash_saved_matches"] = False
    lines = r.get("completed_serve_lines") or []
    g["one_completed_serve_line"] = len(lines) == 1
    # THE TWO FLAG-DERIVED SERVE FIELDS ARE NAMED BY CAPABILITY.  They come from
    # the flag's own serve-line suffix ( warm_repeat_determinism=N helper_busy=M ),
    # which a pin that does not parse the flag never prints, so requiring them
    # there would void every clean leg.  On such a pin they are absent from the
    # key set entirely -- not present-and-False -- and their names say so; the
    # helper's health is still gated through helper_reqs/timeouts/fallbacks, which
    # every pin prints.
    flag_supported = warm_flag_supported()
    flag_keys = (("warm_flag_proof", "helper_busy_zero") if flag_supported
                 else ("warm_flag_proof_not_applicable_engine_lacks_flag",))
    serve_keys = ("serve_prompt_154734", "serve_zero_reuse", "helper_reqs_gt0",
                  "helper_timeouts_zero", "helper_fallbacks_zero",
                  *flag_keys,
                  "drafts_offered_gt0", "drafts_accepted_gt0",
                  "drafts_counts_valid")
    if len(lines) == 1:
        ln = lines[0]
        m = PROMPT_RE.search(ln)
        g["serve_prompt_154734"] = bool(m) and int(m.group(1)) == USAGE_PROMPT_TOKENS
        g["serve_zero_reuse"] = bool(m) and int(m.group(2)) == 0
        hm = HELPER_RE.search(ln)
        g["helper_reqs_gt0"] = bool(hm) and int(hm.group(1)) > 0
        g["helper_timeouts_zero"] = bool(hm) and int(hm.group(4)) == 0
        g["helper_fallbacks_zero"] = bool(hm) and int(hm.group(5)) == 0
        wm = WARM_RE.search(ln)
        if flag_supported:
            # The suffix is printed by the flag; a leg that lost it on such a pin
            # is still invalid evidence, exactly as before.
            g["warm_flag_proof"] = bool(wm) and wm.group(1) == "1"
            g["helper_busy_zero"] = bool(wm) and wm.group(2) == "0"
        else:
            # Named as not applicable, and gated on what the absence really means:
            # the suffix must in fact be absent, so a pin that DID print it while
            # claiming no support would fail here rather than pass quietly.
            g["warm_flag_proof_not_applicable_engine_lacks_flag"] = wm is None
        dm = DRAFTS_RE.search(ln)
        accepted = int(dm.group(1)) if dm else -1
        offered = int(dm.group(2)) if dm else -1
        g["drafts_offered_gt0"] = offered > 0
        g["drafts_accepted_gt0"] = accepted > 0
        g["drafts_counts_valid"] = 0 <= accepted <= offered
    else:
        for k in serve_keys:
            g[k] = False
    return g


def early_natural_eos_proof(r: dict, adir: Path) -> dict:
    # ONE NARROW WAIVER, AND ITS WHOLE CASE IS WRITTEN HERE.  A speed leg that ends
    # EARLY BY ITSELF -- the model emitted an end-of-sequence token some way under the
    # generation cap -- has no draft rounds to count: the engine stops the moment it
    # lands (generate.cpp:24255, 23348), so "drafts accepted > 0 of > 0" is false by
    # construction and says nothing about whether the leg measured cleanly.  That is
    # the ONLY case waived, and every part of the case is proven from this leg's own
    # record and its saved token file, never inferred:
    #   * finish_reason is exactly "stop" (not "length" -- a capped reply is refused);
    #   * the saved token vector is non-empty, its sha matches the record's, and its
    #     length matches the recorded count (so nothing was padded or truncated);
    #   * the vector's LAST id is in the effective EOS set of the frozen engine
    #     (ENGINE_EOS_IDS), which is what makes the end natural rather than a cut;
    #   * the request as sent carried no "stop" field (that would end it from outside)
    #     and stayed inside the permitted body field set;
    #   * the emitted count is strictly BELOW the cap that was sent.
    # Anything else -- a missing or corrupt token file, a last id outside the set, a
    # stop field, a count at or over the cap -- leaves proof["ok"] False and the leg is
    # refused exactly as before.  This function decides nothing on its own: it reports
    # the proof, and the speed consumer is the one that spends it.
    name = r.get("leg")
    sent = (r.get("sampling") or {}).get("request_as_sent") or {}
    body_fields = (r.get("sampling") or {}).get("request_body_fields")
    judged_fields = body_fields if body_fields is not None else sent
    cap = sent.get("max_tokens")
    count = r.get("token_count")
    ids: list = []
    saved_ok = False
    try:
        saved_text = (adir / f"records/leg_{name}.token-ids.txt").read_text()
        ids = [int(x) for x in saved_text.split(",") if x.strip()]
        saved_ok = sha256_file(adir / f"records/leg_{name}.token-ids.txt") == r.get("token_ids_sha256")
    except (OSError, ValueError):
        ids, saved_ok = [], False
    proof = {
        "finish_reason": r.get("finish_reason"),
        "finished_by_stop": r.get("finish_reason") == "stop",
        "token_hash_saved_matches": bool(saved_ok),
        "token_count_matches_vector": bool(ids) and count is not None and len(ids) == count,
        "last_token_id": ids[-1] if ids else None,
        "last_token_is_eos": bool(ids) and ids[-1] in ENGINE_EOS_IDS,
        "no_stop_in_sent_request": not any(k == "stop" for k in judged_fields),
        "sent_fields_permitted": (
            all(k in ALLOWED_REQUEST_BODY_FIELDS for k in judged_fields)
            and not any(k in judged_fields for k in SENT_FIELDS_NOT_PERMITTED)),
        "sent_cap": cap,
        "token_count": count,
        "count_below_sent_cap": (isinstance(cap, int) and isinstance(count, int)
                                 and 0 < count < cap),
    }
    proof["ok"] = bool(
        proof["finished_by_stop"]
        and proof["token_hash_saved_matches"]
        and proof["token_count_matches_vector"]
        and proof["last_token_is_eos"]
        and proof["no_stop_in_sent_request"]
        and proof["sent_fields_permitted"]
        and proof["count_below_sent_cap"])
    return proof


def attention_boot_binding(identity: dict, records: list) -> dict:
    # Reuse the existing before/after observations; never read the env per leg.
    keys = ("pid", "stat_start_ticks", "exe", "sha256")
    boot = identity.get("engine") or {}
    return {
        "child_env_captured": identity.get("child_env_capture_ok") is True,
        "five_ordered_legs": [rec.get("leg") for rec in records] == list(LEG_NAMES),
        "leg_engine_matches_boot": bool(all(boot.get(k) is not None for k in keys)
            and boot.get("sha256") == ENGINE_SHA
            and all(all((rec.get(when) or {}).get(k) == boot[k] for k in keys)
                    for rec in records for when in ("proc_before", "proc_after"))),
    }


def pin_evidence_gates(boot_pin: dict, after_pin: dict, *, variant: str | None = None,
                       identity: dict | None = None) -> dict:
    # The failure scans apply to every arm. The ON and claim batch read-backs are the flag's own
    # print lines: where the flag is parsed they are required exactly as before,
    # and where it is not they are replaced by the checks that CAN be made on that
    # pin rather than dropped -- for the claim batch, the "armed" line that the
    # parser prints only for a value other than 1, so its absence is the proof.
    gates = {
        "pin_failed_absent": not (boot_pin.get("pin_failed") or after_pin.get("pin_failed")),
        "refusal_lines_absent": not (boot_pin.get("refusal_lines") or after_pin.get("refusal_lines")),
        "prefill_pin_took_present": bool(boot_pin.get("prefill_pin_took") or after_pin.get("prefill_pin_took")),
        "loop_pin_took_present": bool(boot_pin.get("loop_pin_took") or after_pin.get("loop_pin_took")),
    }
    if requires_unpinned_atomics_proof(variant):
        # The pinned HIP prompt and loop handles log OFF only for a present,
        # invalid value; either scan can contradict the captured absence.
        for site in ("prefill", "loop"):
            key = f"{site}_pin_off"
            gates[f"unexpected_{key}_absent"] = not (boot_pin.get(key) or after_pin.get(key))
        # Boot writes this key explicitly, with null for absence. A missing record
        # or missing key is not proof; neither is a present but empty env value.
        identity = identity if isinstance(identity, dict) else {}
        env = identity.get("env")
        no_pin = (identity.get("child_env_capture_ok") is True
                  and isinstance(env, dict)
                  and "STRATA_PREFILL_ATOMICS" in env
                  and env["STRATA_PREFILL_ATOMICS"] is None)
        proof_key = ("fastest_verified_child_env_atomics_absent" if variant == FASTEST_ARM
                     else "attention_verified_child_env_atomics_absent")
        gates[proof_key] = no_pin
        if no_pin:
            gates["prefill_pin_took_not_applicable_atomics_unrequested"] = True
            gates["loop_pin_took_not_applicable_atomics_unrequested"] = True
            gates["unexpected_prefill_pin_took_absent"] = not gates.pop("prefill_pin_took_present")
            gates["unexpected_loop_pin_took_absent"] = not gates.pop("loop_pin_took_present")
    if boot_pin.get("warm_flag_supported", True):
        gates.update({
            "on_readback_present": bool(boot_pin.get("on_readback")),
            "on_readback_share_zero": bool(boot_pin.get("on_readback_share_zero")),
            "on_readback_mtmin_one": bool(boot_pin.get("on_readback_mtmin_one")),
            "claim_batch_1_present": bool(boot_pin.get("claim_batch_1")),
        })
    else:
        gates.update({
            "on_readback_not_applicable_engine_lacks_flag": True,
            "claim_batch_1_not_applicable_engine_lacks_flag": True,
            "claim_batch_other_than_1_absent": not (
                boot_pin.get("claim_batch_armed_lines")
                or after_pin.get("claim_batch_armed_lines")),
        })
    return gates

def capture_evidence_gates(adir: Path) -> tuple[dict, dict]:
    gates = {}
    counts = {}
    rec = adir / "records"
    fl_bytes = {}
    for n in (1, 2):
        try:
            size = (rec / f"first-logits.{n}").stat().st_size
        except OSError:
            size = 0
        fl_bytes[f"first-logits.{n}"] = size
        gates[f"first_logits_{n}_nonempty"] = size > 0
    counts["first_logits_bytes"] = fl_bytes
    try:
        bin_size = (rec / "second-token-logits.bin").stat().st_size
    except OSError:
        bin_size = 0
    rec_count = 0
    if bin_size >= 48:
        with open(rec / "second-token-logits.bin", "rb") as f:
            vocab = int.from_bytes(f.read(8), "little")
        if vocab > 0:
            rec_count = bin_size // (48 + vocab * 4)
    counts["second_token_logits_bytes"] = bin_size
    counts["second_token_logits_records"] = rec_count
    gates["second_token_logits_nonempty"] = bin_size > 0
    try:
        trace_size = (rec / "spec-trace.txt").stat().st_size
    except OSError:
        trace_size = 0
    counts["spec_trace_bytes"] = trace_size
    gates["spec_trace_nonempty"] = trace_size > 0
    gdn_serve = {}
    gdn_prefill = {}
    for name in LEG_NAMES:
        try:
            lines = (adir / f"records/leg_{name}.engine-log.txt").read_text().splitlines()
        except OSError:
            lines = []
        gdn_serve[name] = sum(1 for ln in lines if "STATE_HASH_GDN" in ln)
        gdn_prefill[name] = sum(1 for ln in lines if ln.startswith("strata prefill: GDN_HASH "))
    counts["state_hash_gdn_serve_lines_per_leg"] = gdn_serve
    counts["state_hash_gdn_serve_lines_total"] = sum(gdn_serve.values())
    counts["gdn_prefill_lines_per_leg"] = gdn_prefill
    counts["gdn_prefill_lines_total"] = sum(gdn_prefill.values())
    gdn_alt = {name: gdn_serve[name] + gdn_prefill[name] for name in LEG_NAMES}
    counts["gdn_hash_state_hash_gdn_lines_per_leg"] = gdn_alt
    counts["gdn_hash_state_hash_gdn_lines_total"] = sum(gdn_alt.values())
    gates["state_hash_gdn_all_legs"] = all(v > 0 for v in gdn_alt.values())
    gates["gdn_prefill_all_legs"] = all(v > 0 for v in gdn_prefill.values())
    return gates, counts

REPEAT_RATE_FIELDS = ("prompt_tokens_per_second", "generated_tokens_per_second")


def rate_mean_and_spread(values: list) -> dict:
    # REPORTING ONLY.  The mean is the arithmetic mean of the values that are
    # really numbers; the spread is stated both as max minus min and as the
    # population standard deviation (n divisor), so neither reading is hidden.
    # No bar, no threshold and no comparison is applied to any of it.
    nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not nums:
        return {"n": 0, "mean": None, "range_max_minus_min": None, "stdev": None,
                "reason": "no numeric value for any repeat leg"}
    n = len(nums)
    mean = sum(nums) / n
    var = sum((x - mean) ** 2 for x in nums) / n
    return {"n": n, "mean": round(mean, 4),
            "range_max_minus_min": round(max(nums) - min(nums), 4),
            "stdev": round(var ** 0.5, 4)}


def repeat_leg_grading(by: dict) -> dict:
    # SET WIDE GRADING OVER THE REPEAT LEGS.  The operator's rule is five warm
    # legs, each reported on its own beside the mean and the spread of both rates,
    # and a statement of whether the best new leg beats the best baseline leg.
    # So every leg gets its own row here; the mean and the spread are computed
    # over the rows; and the best new leg is named.  There is deliberately no
    # pass, no fail and no threshold, and nothing is gated on the spread: the
    # window's decision is still the pair gate, untouched, above.  The baseline
    # side stays explicit and empty because no baseline leg record is supplied to
    # this window, and a comparison is never invented to fill that slot.
    rows = []
    for name in list(LEG_NAMES) + [n for n in by if n not in LEG_NAMES]:
        r = by.get(name) or {}
        m = r.get("measurements") or {}
        rows.append({"leg": name,
                     "purpose": r.get("purpose"),
                     "prompt_tokens": m.get("prompt_tokens"),
                     "generated_tokens": m.get("generated_tokens"),
                     "prompt_seconds": m.get("prompt_seconds"),
                     "prompt_tokens_per_second": m.get("prompt_tokens_per_second"),
                     "generated_seconds": m.get("generated_seconds"),
                     "generated_tokens_per_second": m.get("generated_tokens_per_second"),
                     "drafts_accepted": m.get("drafts_accepted"),
                     "drafts_offered": m.get("drafts_offered"),
                     "verify_rounds": m.get("verify_rounds"),
                     "source": m.get("source")
                               or "leg record carries no measurements block",
                     "verify_rounds_source": m.get("verify_rounds_source")
                                             or VERIFY_ROUNDS_SOURCE_NOTE})
    measurable = [row for row in rows
                  if isinstance(row["generated_tokens_per_second"], (int, float))]
    best = (max(measurable, key=lambda row: row["generated_tokens_per_second"])
            if measurable else None)
    return {
        "scope": "set wide over the repeat legs; every leg reported individually",
        "legs": rows,
        "leg_count": len(rows),
        "missing_legs": [n for n in LEG_NAMES if n not in by],
        "rates": {f: rate_mean_and_spread([row[f] for row in rows])
                  for f in REPEAT_RATE_FIELDS},
        "best_new_leg": ({"leg": best["leg"],
                          "generated_tokens_per_second":
                              best["generated_tokens_per_second"]}
                         if best else None),
        "best_baseline_leg": {
            "leg": None, "generated_tokens_per_second": None,
            "reason": "no baseline leg record is supplied to this window, so no "
                      "baseline value exists to compare against"},
        "best_new_beats_best_baseline": {
            "value": None,
            "reason": "not evaluated: the baseline side is empty, and no "
                      "comparison is invented to stand in for it"},
        "threshold": "none: the mean and the spread are reported, never gated",
    }


def judge(records: list, adir: Path) -> dict:
    by = {r["leg"]: r for r in records}

    def diff(a: list, b: list):
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return {"first_diff_index": i, "a_token": x, "b_token": y}
        return None

    def cmp(leg_a: str, leg_b: str) -> dict:
        ra, rb = by.get(leg_a), by.get(leg_b)
        if not ra or not rb:
            return {"pass": False, "reason": "missing leg record"}
        ids_a = (adir / f"records/leg_{leg_a}.token-ids.txt").read_text()
        ids_b = (adir / f"records/leg_{leg_b}.token-ids.txt").read_text()
        la = [int(x) for x in ids_a.split(",") if x]
        lb = [int(x) for x in ids_b.split(",") if x]
        reused_ok = all(sum(int(p[1]) for p in r["prompt_lines"]) == 0 for r in (ra, rb))
        single = all(len(r["prompt_lines"]) == 1 and r["done_line_count"] <= 1 for r in (ra, rb))
        clean = all(not r["retry_markers"] for r in (ra, rb))
        # TOKEN IDENTITY IS A DETERMINISM ASSERTION, AND ONLY THAT.  At
        # temperature one a fixed generation cap does not produce a fixed token
        # count: sampling may stop earlier or later, so two speed legs of equal
        # decode work legitimately differ in length and in ids.  The identity of
        # the token ids across two legs is therefore required only when BOTH legs
        # declared the DETERMINISM purpose, where it is the whole point.  For a
        # SPEED pair the equality is not asserted and the two lengths are still
        # recorded as measurements.  Whether the two speed legs did equivalent
        # decode work is established per window; it is no longer a constant here.
        token_ids_identical = la == lb
        # The waiver is granted for ONE case only: a pair that DECLARED the speed
        # purpose on both legs.  Every other case keeps the identity requirement,
        # including a record whose purpose is missing or unreadable, so nothing is
        # loosened by the absence of a declaration -- the old unconditional
        # requirement is exactly what a pair without a declared speed purpose still
        # gets.
        token_identity_required = not all(
            (by.get(n) or {}).get("purpose") == LEG_PURPOSE_SPEED
            for n in (leg_a, leg_b))
        # "same" is the scoped form the pass expression below reads: it holds when
        # the ids really are identical, or when this pair is not required to be.
        same = token_ids_identical or not token_identity_required
        d = None if same else diff(la, lb)
        return {"pass": bool(same and reused_ok and single and clean
                             and ra["same_process"] and rb["same_process"]),
                "counts": [len(la), len(lb)],
                "byte_identical": token_ids_identical,
                "token_identity_required": token_identity_required,
                "token_identity_scope": ("determinism pair" if token_identity_required
                                         else "speed pair: ids recorded, not required to match"),
                "reused_zero": reused_ok, "single_generation_each": single,
                "no_retry_markers": clean, "same_process": [ra["same_process"], rb["same_process"]],
                "first_difference": d}

    vs_frozen = {}
    for name in LEG_NAMES:
        r = by.get(name)
        if not r:
            vs_frozen[name] = {"match": False, "reason": "missing leg record"}
            continue
        ids_txt = (adir / f"records/leg_{name}.token-ids.txt").read_text()
        n = len([x for x in ids_txt.split(",") if x])
        vs_frozen[name] = {
            # EMITTED REFERENCE ONLY, NEVER A GATE.  This compares against the
            # frozen 699-token and 2e24229a reference, which a SPEED leg at
            # temperature one will not match.  It stays emitted so the comparison
            # is visible, it is labelled with the purpose it belongs to, and
            # nothing reads it as a pass condition.
            "purpose": r.get("purpose"),
            "count_match_scope": "frozen reference, emitted only, never gated",
            "count_match": n == FROZEN_TOKEN_COUNT,
            "sha_match": r["token_ids_sha256"] == FROZEN_TOKEN_SHA,
            "payload_match": r["payload_sha256"] == FROZEN_PAYLOAD_SHA,
            "count": n, "sha256": r["token_ids_sha256"],
        }
    def one_engine() -> dict:
        vals = []
        for name in LEG_NAMES:
            r = by.get(name)
            if not r or not isinstance(r.get("proc_before"), dict):
                vals.append(None)
                continue
            pid = r["proc_before"].get("pid")
            ticks = r["proc_before"].get("stat_start_ticks")
            sha = r["proc_before"].get("sha256")
            if pid is None or ticks is None or not sha:
                vals.append(None)
                continue
            vals.append({"pid": pid, "stat_start_ticks": ticks, "engine_sha256": sha})
        same = all(v is not None for v in vals) and \
            len({(v["pid"], v["stat_start_ticks"], v["engine_sha256"]) for v in vals}) == 1
        return {"pass": bool(same), "legs": dict(zip(LEG_NAMES, vals))}

    warm_gate = cmp("warm_repeat_1", "warm_repeat_2")
    one = one_engine()
    warm_gate["pass"] = bool(warm_gate["pass"] and one["pass"])
    evidence = {name: leg_evidence(r, adir) for name, r in by.items()}
    missing_evidence = [name for name in LEG_NAMES if name not in evidence]
    return {
        "warm_gate_repeat1_vs_repeat2": warm_gate,
        "one_engine_process_all_legs": one,
        "evidence": evidence,
        "evidence_missing_legs": missing_evidence,
        # THE SET WIDE GRADING, beside the pair gate and not instead of it: every
        # leg on its own, the mean and the spread of both rates, and the named
        # best new leg.  Reporting only, no threshold, nothing gated on it.
        "repeat_leg_grading": repeat_leg_grading(by),
        "warmup_vs_repeat1": cmp("warmup", "warm_repeat_1"),
        "vs_frozen_699": vs_frozen,
        "frozen_reference": {"token_ids_sha256": FROZEN_TOKEN_SHA, "token_ids_count": FROZEN_TOKEN_COUNT},
    }


def command_output_tail(result) -> dict:
    def tail(output):
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        return (output or "")[-2000:]

    return {"stdout_tail": tail(result.stdout), "stderr_tail": tail(result.stderr)}


def stop_stack(*, evidence: dict | None = None) -> int:
    log("stop-all: stopping the window stack")
    r = subprocess.run(["bash", "-c", str(STOP_ALL)], capture_output=True, text=True)
    if evidence is not None:
        evidence["stop_all"] = command_output_tail(r)
    return 0 if r.returncode == 0 else (r.returncode or 1)


def cleanup_sess(adir: Path) -> None:
    gone = []
    for p in adir.rglob("*.sess"):
        p.unlink()
        gone.append(str(p))
    if gone:
        log(f".sess cleanup in {adir.name}: {len(gone)} removed")


def restore_port_free(evidence: dict) -> bool:
    try:
        r = subprocess.run(["ss", "-H", "-ltn", "sport = :8009"],
                           capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired) as e:
        log(f"restore: cannot verify port 8009: {e}")
        evidence["ss"] = {"exit_code": None, "error": f"{type(e).__name__}: {e}"}
        if isinstance(e, subprocess.TimeoutExpired):
            evidence["ss"].update(command_output_tail(e))
        return False
    free = r.returncode == 0 and not r.stdout.strip()
    if not free:
        evidence["ss"] = {"exit_code": r.returncode, **command_output_tail(r)}
    elif r.stderr:
        log(f"restore: ss warning: {command_output_tail(r)['stderr_tail']}")
    return free


def restore_drain_ok(evidence: dict) -> bool:
    # The stop script's quiet check cannot see every port holder or supervisor.
    for sample in range(6):
        if not drain_ok():
            evidence.update(failed_check="stack", sample=sample)
            return False
        if not restore_port_free(evidence):
            evidence.update(failed_check="port", sample=sample)
            return False
        if sample < 5:
            time.sleep(1)
    return True


def restore_after_drain(*, clear_attention: bool = False) -> dict | None:
    restore_env_args = {"clear_attention": True} if clear_attention else {}
    # Keep the bounded second stop used by Step 2 when the first drain fails.
    failures = []
    for attempt in range(2):
        if attempt:
            time.sleep(30)
        evidence = {"attempt": attempt}
        try:
            stop_exit_code = stop_stack(evidence=evidence)
        except (OSError, subprocess.TimeoutExpired) as e:
            log(f"restore: could not run stop-all: {e}")
            evidence["stop_all"] = {"error": f"{type(e).__name__}: {e}"}
            if isinstance(e, subprocess.TimeoutExpired):
                evidence["stop_all"].update(command_output_tail(e))
            stop_exit_code = None
        evidence["stop_exit_code"] = stop_exit_code
        if stop_exit_code != 0:
            evidence["failed_check"] = "stop_all"
        drained = stop_exit_code == 0 and restore_drain_ok(evidence)
        log(f"restore: stop_exit_code={stop_exit_code} drain={drained}")
        if drained:
            current = restore(drain=True, stop_exit_code=stop_exit_code, **restore_env_args)
            return current if clear_attention else None
        failures.append(evidence)
    restore(drain=False, stop_exit_code=stop_exit_code, failures=failures)


class RestoreRefused(RuntimeError):
    def __init__(self, stop_exit_code: int | None, failed_check: str | None):
        super().__init__("restore refused: window stack did not drain")
        self.stop_exit_code = stop_exit_code
        self.failed_check = failed_check


def write_restore_record(record: dict) -> None:
    (OUT / "records").mkdir(parents=True, exist_ok=True)
    (OUT / "records/restore.json").write_text(json.dumps(record, indent=1))


PROD_RESTORE_SOCKETS = ("prod-iq3xxs-ud-mixed.sock", "prod-iq3xxs-ud-mixed2.sock")


class RestoreUnverified(RuntimeError):
    pass


def restore(*, drain: bool | None = None, stop_exit_code: int | None = None,
            failures: list | None = None, clear_attention: bool = False) -> dict | None:
    if drain is False:
        res = {"stop_exit_code": stop_exit_code, "drain": False, "status": "refused_undrained"}
        if failures is not None:
            res["failures"] = failures
        write_restore_record(res)
        raise RestoreRefused(stop_exit_code, failures[-1]["failed_check"] if failures else None)
    log("restore: booting production via sanctioned launcher --recover")
    clean_env = without_engine_env(os.environ) if ENGINE_ENV or clear_attention else None
    if clear_attention:
        for key in ATTN_KEYS:
            clean_env.pop(key, None)
    cmd = (f"env -u STRATA_PROD_WORK -u STRATA_LOG_TOKENS -u STRATA_PROD_BIN"
           f" -u STRATA_PROD_CONFIG -u STRATA_DISK_BEST_TRACE"
           f" setsid nohup {LAUNCHER} --recover > {OUT / 'logs/boot-normal.log'} 2>&1 & echo $!")
    subprocess.run(["bash", "-c", cmd], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                   cwd=str(ROOT), start_new_session=True,
                   **({"env": clean_env} if clean_env is not None else {}))
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    probes = []
    for i in range(5):
        ok, why = wait_health(300)
        probes.append({"i": i, "ok": ok, "why": why, "at": time.strftime("%H:%M:%S")})
        log(f"restore health probe {i + 1}/5: {'OK' if ok else why}")
        if not ok:
            break
        if i < 4:
            time.sleep(30)
    pid = engine_pid(PROD_ENGINE)
    info = proc_sha_and_ticks(pid) if pid else None
    socks = {}
    for s in PROD_RESTORE_SOCKETS:
        path = ROOT / "run" / s
        connected = False
        if path.exists():
            try:
                c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                c.settimeout(3)
                c.connect(str(path))
                c.close()
                connected = True
            except OSError:
                connected = False
        socks[s] = {"exists": path.exists(), "accepts": connected}
    res = {"health_probes": probes, "engine": info,
           "engine_sha_ok": bool(info and info["sha256"] == PROD_ENGINE_SHA),
           "helper_sockets": socks}
    if drain is not None:
        res["drain"] = drain
    if stop_exit_code is not None:
        res["stop_exit_code"] = stop_exit_code
    write_restore_record(res)
    log(f"restore: engine_sha_ok={res['engine_sha_ok']} socks={socks} "
        f"probes_all_ok={all(p['ok'] for p in probes)}")
    return res if clear_attention else None


def restore_verification_failures(record: dict | None) -> list[str]:
    if not isinstance(record, dict) or not record:
        return ["missing_current_restore_evidence"]
    failures = []
    if (record.get("drain") is not True or type(record.get("stop_exit_code")) is not int
            or record["stop_exit_code"] != 0):
        failures.append("drain")
    engine = record.get("engine")
    if not isinstance(engine, dict) or engine.get("sha256") != PROD_ENGINE_SHA:
        failures.append("production_engine_sha256")
    sockets = record.get("helper_sockets")
    for name in PROD_RESTORE_SOCKETS:
        observed = sockets.get(name) if isinstance(sockets, dict) else None
        if (not isinstance(observed, dict) or observed.get("exists") is not True
                or observed.get("accepts") is not True):
            failures.append(f"helper_socket:{name}")
    probes = record.get("health_probes")
    if (not isinstance(probes, list) or len(probes) != 5
            or not all(isinstance(probe, dict) and type(probe.get("i")) is int
                       and probe["i"] == i and probe.get("ok") is True
                       for i, probe in enumerate(probes))):
        failures.append("five_health_probes")
    return failures


def restore_with_summary(summary: dict) -> None:
    attention = any(v in SHARED_VARIANTS for v in summary.get("variants_order", ()))
    if attention:
        summary.pop("restore_ok", None)
    try:
        if attention:
            record = restore_after_drain(clear_attention=True)
        else:
            restore_after_drain()
    except RestoreRefused as e:
        summary["status"] = "restore_refused"
        summary["restore"] = {"status": "restore_refused", "stop_exit_code": e.stop_exit_code,
                              "drain": False, "failed_check": e.failed_check}
        raise
    except BaseException as e:
        summary["status"] = "restore_error"
        # Same 2000-character bound as the output tails: a restore error can
        # carry a whole launcher dump, and the record must stay readable.
        message = f"{type(e).__name__}: {e}"
        summary["restore"] = {"status": "restore_error", "error": message[:2000]}
        try:
            write_restore_record(summary["restore"])
        except OSError as record_error:
            log(f"restore: could not write error record: {record_error}")
        raise
    if attention:
        # Only the result of this call is attributable to this restore. Never
        # adopt restore.json from an earlier invocation if no result came back.
        failures = restore_verification_failures(record)
        if failures:
            summary["status"] = "restore_unverified"
            summary["restore"] = {"status": "restore_unverified", "failed_checks": failures}
            raise RestoreUnverified("production restore unverified: " + ", ".join(failures))
    # Third-look note 1: a successful restore leaves a positive marker beside
    # the measurement status, so a missing marker is never read as success.
    summary["restore_ok"] = True


def staged_binary_pin_problems() -> list:
    # BOTH STAGED BINARIES ARE PINNED BY HASH, AND THE CHECK RUNS BEFORE ANY LIFECYCLE
    # ACTION.  The pins are the two constants this runner already carries, compared
    # against the two files the launcher actually executes: the engine at ENGINE and
    # the helper at BIN/rpcw-cuda/strata-expert-helper (launcher:50,87), which is
    # ENGINE.parents[1] / HELPER_REL here.  A missing file is a named refusal, not a
    # traceback: sha256_file would otherwise raise OSError partway through prepare.
    # The pin directory's SHA256SUMS is deliberately NOT used as evidence here -- it
    # is a mutable manifest, and a manifest that agrees with itself says nothing about
    # the bytes on disk.  This is the check that makes a wrong or missing helper a
    # refusal before stop-all, boot or any other lifecycle action can be reached.
    # CHECKED IN THIS ORDER, WITH THE TWO LEGACY MESSAGES KEPT BYTE FOR BYTE.  These
    # three files are the ones the launcher really executes (engine, custom rocblas,
    # helper).  A wrong engine or rocblas has always refused with its own sentence,
    # and that sentence is unchanged so nothing already reading it changes meaning.
    # The helper is the addition: it is staged beside the engine, it runs device
    # kernels the window's speed claim depends on, and before this check a wrong or
    # missing helper was discovered only after a boot.
    problems = []
    for label, path, want, mismatch in (
            ("engine", ENGINE, ENGINE_SHA, "window engine sha mismatch"),
            ("rocblas", ROCBLAS, ROCBLAS_SHA, "custom rocblas sha mismatch"),
            ("helper", HELPER, HELPER_SHA, "staged expert helper sha mismatch"),
    ):
        try:
            got = sha256_file(path)
        except OSError as e:
            problems.append({"file": label, "path": str(path), "pinned": want,
                             "reason": "unreadable",
                             "message": f"staged {label} unreadable at {path}: "
                                        f"{type(e).__name__}: {e}"})
            continue
        if got != want:
            problems.append({"file": label, "path": str(path), "pinned": want,
                             "found": got, "reason": "sha_mismatch",
                             "message": mismatch if label != "helper" else f"{mismatch}: "
                                        f"{got} != {want} ({path})"})
    return problems


def prepare(args) -> None:
    problem = shared_selection_problem(args)
    if problem:
        raise RuntimeError(problem)
    requested = selected_variants(args)
    # BEFORE ANYTHING ELSE, AND BEFORE ANY LIFECYCLE ACTION: the staged engine, the
    # custom rocblas and the staged helper must all be the pinned bytes.  This runs
    # first so a run started against the wrong staged build cannot get as far as a
    # boot, a leg, a retry's drain, stop-all, or a restore.  The manifest in the pin
    # directory is NOT consulted: it is mutable and a manifest that agrees with
    # itself says nothing about the bytes on disk.
    pin_problems = staged_binary_pin_problems()
    if pin_problems:
        first = pin_problems[0]
        try:
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "records").mkdir(exist_ok=True)
            (OUT / "records" / "prepare_refusal.json").write_text(json.dumps(
                {"refused": "staged_binary_pin", "problems": pin_problems}, indent=1))
        except OSError:
            pass
        # The first problem's sentence is what is raised, so a wrong engine or
        # rocblas keeps exactly the message it always had.
        raise RuntimeError(first["message"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    serve_dst = OUT / "serve"
    if not serve_dst.exists():
        shutil.copytree(FROZEN / "serve", serve_dst, symlinks=True)
        log(f"copied hooked server tree -> {serve_dst}")
    (OUT / "configs").mkdir(exist_ok=True)
    selected_shared = tuple(v for v in requested if v in SHARED_VARIANTS)
    config_variants = selected_shared or (KNOWN_VARIANTS + (BOUNDARY_ONLY_VARIANTS if BOUNDARY_CAPTURE else ()))
    for variant in config_variants:
        adir = attempt_dir(variant, 0)
        (adir / "logs").mkdir(parents=True, exist_ok=True)
        (adir / "records").mkdir(parents=True, exist_ok=True)
        cfg = variant_config(variant, args.drafting, adir)
        (OUT / "configs" / f"{variant}.json").write_text(json.dumps(cfg, indent=1))
        log(f"config written: configs/{variant}.json ({len(cfg['args'])} args)")
    if sha256_file(ENGINE) != ENGINE_SHA:
        raise RuntimeError("window engine sha mismatch")
    if sha256_file(ROCBLAS) != ROCBLAS_SHA:
        raise RuntimeError("custom rocblas sha mismatch")
    log("prepared: engine + rocblas pins verified")
    # THE SPEED ARM IS VALIDATED OFFLINE, HERE, BEFORE ANY LAUNCH.  An invalid speed
    # tuple is refused at prepare with the reasons named, so it cannot reach a boot
    # and cannot produce a leg whose pedigree is broken.  Nothing is weakened for the
    # legacy variants: this runs only for the arm it describes.
    # getattr: prepare() is also called by tests and by any caller that passes only
    # the drafting mode, and an absent variants field must not crash it.
    for variant in dict.fromkeys(v for v in requested if uses_speed_route(v)):
        cfg = json.loads((attempt_dir(variant, 0) / "window-config.json").read_text())
        _, basis, _ = ARM_REGISTRY[variant]
        problems, evidence = speed_config_problems(cfg, basis, variant)
        if variant in SHARED_VARIANTS:
            got = sha256_file(basis / "window-config.json")
            evidence.update(arm=variant, basis_sha256=got)
            if got != ATTN_BASIS_SHA:
                problems.append(f"{variant}: saved speed basis sha {got} != {ATTN_BASIS_SHA}")
        (OUT / "records").mkdir(exist_ok=True)
        (OUT / "records" / "speed_config_validation.json").write_text(
            json.dumps({"problems": problems, "evidence": evidence}, indent=1))
        if problems:
            raise RuntimeError("invalid speed config: " + "; ".join(problems))
        log("prepared: speed config validated offline (" +
            str(len(evidence.get("argv_flags") or [])) + " distinct flags)")


def run_variant(variant: str, lost_reruns: int, drafting: str) -> dict:
    outcome = new_outcome(variant, lost_reruns)
    if retry_disabled_for(variant, lost_reruns):
        # SET HERE, NOT IN new_outcome, because new_outcome is inside the block held
        # byte-identical across three runners.  Recorded in the outcome as well as
        # enforced in may_retry, so a saved record says WHY this arm never takes a
        # second attempt.
        outcome["retry_disabled"] = True
        outcome["retry_disabled_reason"] = (
            f"{variant} runs with --lost-reruns 0: one measurement, reported "
            "as it fell, never replaced by a replay")
    if BOUNDARY_CAPTURE and variant == BOUNDARY_VARIANT:
        outcome["diagnostic"] = boundary_marker(variant)
    i = 0
    while True:
        if stop_requested():
            log("STOP file found; ending the ladder")
            raise StopRequested(variant)
        if i > 0 and sum(1 for a in outcome["attempts"]
                         if a.get("real_attempt", True)) >= outcome["cap"]:
            lf = outcome.get("last_fail") or {}
            outcome["status"] = "lost"
            outcome["lost_cause"] = {"fail_class": lf.get("fail_class", "unknown"),
                                     "attempt": lf.get("attempt")}
            return outcome
        adir = attempt_dir(variant, i)
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "logs").mkdir(exist_ok=True)
        (adir / "records").mkdir(exist_ok=True)
        att = {"attempt": i, "dir": str(adir), "real_attempt": True,
               "fail_class": None, "signature": None, "retry_of": retry_of_field(outcome),
               "gpu_error_lines": [], "drain": None}
        if BOUNDARY_CAPTURE and variant == BOUNDARY_VARIANT:
            att["diagnostic"] = boundary_marker(variant)
            att["binary_provenance"] = BINARY_PROVENANCE
        outcome["attempts"].append(att)
        log(f"VARIANT {variant} attempt {i} -> {adir.name}")
        try:
            env_evidence = ({"engine_env": resolve_engine_env(ENGINE_ENV, adir, attempt_dir(variant, 0))}
                            if ENGINE_ENV else {})
            # The per-leg gates take only `engine_env`; the records beside it
            # additionally carry the coverage flag and, per requested key,
            # whether the override changed the config or only restated it.
            env_extras = {"require_trace_coverage": SINGLE_ARM_TRACE_COVERAGE}
            if ENGINE_ENV:
                env_extras["engine_env_effect"] = engine_env_effect(ENGINE_ENV, variant, adir)
            # The verdict carries these only when they say something new, so a
            # capture without them keeps its previous document byte for byte.
            if SINGLE_ARM_TRACE_COVERAGE:
                outcome["require_trace_coverage"] = True
            if "engine_env_effect" in env_extras:
                outcome["engine_env_effect"] = dict(env_extras["engine_env_effect"])
            variant_config(variant, drafting, adir, **env_evidence)
            (adir / "tokens.txt").touch()
            identity = boot(adir, variant)
            records = run_legs(adir, variant)
            verdict = judge(records, adir)
            if not (BOUNDARY_CAPTURE and variant == BOUNDARY_VARIANT):
                att["verdict"] = verdict
            invalid = [r["leg"] for r in records if not r.get("valid")]
            if invalid:
                att["status"] = "invalid_legs"
                att["invalid_legs"] = invalid
                log(f"VARIANT {variant} attempt {i}: invalid legs {invalid}; rerunning")
                if not retry_gate(outcome, att, adir, classify_leg_records(records), records):
                    if outcome.get("status") == "lost":
                        return outcome
                    continue
                i += 1
                continue
            if not verdict["one_engine_process_all_legs"]["pass"]:
                att["status"] = "invalid_legs"
                att["invalid_legs"] = ["one_engine_process_all_legs"]
                log(f"VARIANT {variant} attempt {i}: engine process changed between legs; setting lost; rerunning")
                if not retry_gate(outcome, att, adir, "engine_process_changed"):
                    if outcome.get("status") == "lost":
                        return outcome
                    continue
                i += 1
                continue
            if variant == "helper_no_spec_mt_min":
                bad_drafts = []
                for r in records:
                    leg_name = r.get("leg")
                    try:
                        leg_text = (adir / f"records/leg_{leg_name}.engine-log.txt").read_text()
                    except OSError:
                        bad_drafts.append(leg_name)
                        continue
                    completed = [ln for ln in leg_text.splitlines()
                                 if re.search(r"strata serve: prompt \d+ tokens =", ln) and PROMPT_RE.search(ln)]
                    if len(completed) != 1 or not re.search(r"drafts accepted 0 of 0(?!\d)", completed[0]):
                        bad_drafts.append(leg_name)
                if bad_drafts:
                    att["status"] = "invalid_drafts"
                    att["invalid_legs"] = bad_drafts
                    log(f"VARIANT {variant} attempt {i}: drafts not proven 0 of 0 in legs {bad_drafts}; fail closed, rerunning")
                    if not retry_gate(outcome, att, adir, "invalid_drafts"):
                        if outcome.get("status") == "lost":
                            return outcome
                        continue
                    i += 1
                    continue
            if uses_speed_route(variant):
                # THE SPEED ROUTE ENFORCES ITS PER-LEG EVIDENCE, IT DOES NOT MERELY RECORD
                # IT.  Without this branch the plain path wrote verdict["evidence"] into
                # the record and moved on, so a leg that reused prompt tokens, lost its
                # single serve line, or reported a non-zero helper timeout would have
                # been REPORTED rather than refused -- a measured number with a broken
                # pedigree.  Every gate in leg_evidence is read here and any false one
                # fails the attempt, which on --lost-reruns 0 stops the window instead of
                # retrying, because these conditions say the run did not measure what
                # it claims.  The same gate dict the capture arm uses, so the definition
                # of a valid leg is one definition.
                #
                # ONE WAIVER, AND IT IS SPENT HERE RATHER THAN IN leg_evidence, because
                # leg_evidence is the shared definition and the waiver belongs to this
                # route only.  A speed leg that ended EARLY BY ITSELF has no draft round
                # to count, so the two positive draft gates are false by construction.
                # early_natural_eos_proof proves that case from this leg's own record and
                # saved token file; the waiver then lifts EXACTLY those two keys, and only
                # for a leg whose every other gate is already green.  drafts_counts_valid
                # is never lifted: absent, malformed or inverted counts keep the leg
                # refused, so a leg cannot buy the waiver with broken telemetry.  The
                # proof and the waiver are both recorded, and with nothing waived the
                # list below is byte-for-byte the old one.
                by_leg = {r.get("leg"): r for r in records}
                early_eos = {leg: early_natural_eos_proof(by_leg.get(leg) or {}, adir)
                             for leg in verdict["evidence"]}
                waived = {leg for leg, gates in verdict["evidence"].items()
                          if early_eos[leg]["ok"]
                          and any(not ok for ok in gates.values())
                          and all(k in DRAFT_POSITIVE_GATES
                                  for k, ok in gates.items() if not ok)}
                att["early_natural_eos"] = early_eos
                att["draft_gates_waived_for_early_eos"] = sorted(waived)
                bad_evidence = [f"{leg}:{k}" for leg, gates in verdict["evidence"].items()
                                for k, ok in gates.items()
                                if not ok
                                and not (leg in waived and k in DRAFT_POSITIVE_GATES)]
                if verdict["evidence_missing_legs"]:
                    bad_evidence += [f"missing:{leg}" for leg in verdict["evidence_missing_legs"]]
                after_pin = pin_scan(adir / "logs/engine.log", variant=variant)
                att["pin_scan_after"] = after_pin
                (adir / "records/pin_scan_after.json").write_text(json.dumps(after_pin, indent=1))
                pin_gates = pin_evidence_gates(identity["pin_scan"], after_pin,
                                               variant=variant, identity=identity)
                att["pin_evidence_gates"] = pin_gates
                bad_evidence += [f"pin:{k}" for k, ok in pin_gates.items() if not ok]
                att["verified_leg_gates"] = verdict["evidence"]
                binding_evidence = {}
                if variant in SHARED_VARIANTS:
                    binding = attention_boot_binding(identity, records)
                    binding_evidence["attention_boot_binding"] = binding
                    att.update(binding_evidence)
                    bad_evidence += [f"attention:{k}" for k, ok in binding.items() if not ok]
                (adir / "records/evidence.json").write_text(json.dumps(
                    {"leg_gates": verdict["evidence"], "pin_gates": pin_gates,
                     "bad": bad_evidence, "limitations": EVIDENCE_LIMITATIONS,
                     **binding_evidence}, indent=1))
                if bad_evidence:
                    att["status"] = "invalid_evidence"
                    att["invalid_evidence"] = bad_evidence
                    log(f"VARIANT {variant} attempt {i}: bad leg evidence "
                        f"({len(bad_evidence)}): {bad_evidence[:6]}")
                    if not retry_gate(outcome, att, adir, "invalid_evidence", records):
                        if outcome.get("status") == "lost":
                            return outcome
                        continue
                    i += 1
                    continue
            if BOUNDARY_CAPTURE and variant == BOUNDARY_VARIANT and DRAFTING == "off":
                # Draft-off capture calls boundary_leg_gates only. The GDN
                # prefill gate is in capture_evidence_gates, scoped to draft-on windows.
                after_pin = pin_scan(adir / "logs/engine.log")
                att["pin_scan_after"] = after_pin
                (adir / "records/pin_scan_after.json").write_text(json.dumps(after_pin, indent=1))
                leg_gates, leg_counts = boundary_leg_gates(adir, variant, records, identity, after_pin)
                mem_peaks = {r["leg"]: r.get("mem_peaks") for r in records}
                att["boundary_leg_gates"] = leg_gates
                att["boundary_leg_counts"] = leg_counts
                bad_leg_evidence = [f"leg:{leg}:{k}" for leg, gs in leg_gates.items()
                                    for k, ok in gs.items() if not ok]
                if bad_leg_evidence:
                    att["status"] = "invalid_evidence"
                    att["invalid_evidence"] = bad_leg_evidence
                    (adir / "records/evidence.json").write_text(json.dumps(
                        {"boundary_leg_gates": leg_gates, "boundary_leg_counts": leg_counts,
                         "mem_peaks": mem_peaks, "binary_provenance": BINARY_PROVENANCE,
                         "bad": bad_leg_evidence, "limitations": EVIDENCE_LIMITATIONS}, indent=1))
                    log(f"VARIANT {variant} attempt {i}: bad leg evidence ({len(bad_leg_evidence)} gates); "
                        f"not a pass and not a completed mismatch; rerunning")
                    if not retry_gate(outcome, att, adir, "invalid_evidence"):
                        if outcome.get("status") == "lost":
                            return outcome
                        continue
                    i += 1
                    continue
            if BOUNDARY_CAPTURE and variant == BOUNDARY_VARIANT and DRAFTING == "on":
                after_pin = pin_scan(adir / "logs/engine.log")
                att["pin_scan_after"] = after_pin
                (adir / "records/pin_scan_after.json").write_text(json.dumps(after_pin, indent=1))
                bad_evidence = [f"{leg}:{k}" for leg, gates in verdict["evidence"].items()
                                for k, ok in gates.items() if not ok]
                if verdict["evidence_missing_legs"]:
                    bad_evidence += [f"missing:{leg}" for leg in verdict["evidence_missing_legs"]]
                pin_gates = pin_evidence_gates(identity["pin_scan"], after_pin)
                att["pin_evidence_gates"] = pin_gates
                bad_evidence += [f"pin:{k}" for k, ok in pin_gates.items() if not ok]
                cap_gates, cap_counts = capture_evidence_gates(adir)
                att["capture_evidence_gates"] = cap_gates
                bad_evidence += [f"capture:{k}" for k, ok in cap_gates.items() if not ok]
                leg_gates, leg_counts = boundary_leg_gates(adir, variant, records, identity, after_pin, **env_evidence)
                mem_peaks = {r["leg"]: r.get("mem_peaks") for r in records}
                att["boundary_leg_gates"] = leg_gates
                att["boundary_leg_counts"] = leg_counts
                bad_evidence += [f"leg:{leg}:{k}" for leg, gs in leg_gates.items()
                                 for k, ok in gs.items() if not ok]
                att["evidence_limitations"] = list(EVIDENCE_LIMITATIONS)
                if bad_evidence:
                    att["status"] = "invalid_evidence"
                    att["invalid_evidence"] = bad_evidence
                    (adir / "records/evidence.json").write_text(json.dumps(
                        {"leg_gates": verdict["evidence"], "pin_gates": pin_gates,
                         "capture_gates": cap_gates, "capture_counts": cap_counts,
                         "boundary_leg_gates": leg_gates, "boundary_leg_counts": leg_counts,
                         "mem_peaks": mem_peaks, "binary_provenance": BINARY_PROVENANCE,
                         "bad": bad_evidence, "limitations": EVIDENCE_LIMITATIONS,
                         **env_evidence, **env_extras}, indent=1))
                    log(f"VARIANT {variant} attempt {i}: bad capture/evidence ({len(bad_evidence)} gates); "
                        f"not a pass and not a completed mismatch; rerunning")
                    if not retry_gate(outcome, att, adir, "invalid_evidence"):
                        if outcome.get("status") == "lost":
                            return outcome
                        continue
                    i += 1
                    continue
                (adir / "records/evidence.json").write_text(json.dumps(
                    {"leg_gates": verdict["evidence"], "pin_gates": pin_gates,
                     "capture_gates": cap_gates, "capture_counts": cap_counts,
                     "boundary_leg_gates": leg_gates, "boundary_leg_counts": leg_counts,
                     "mem_peaks": mem_peaks, "binary_provenance": BINARY_PROVENANCE,
                     "bad": [],
                     "limitations": EVIDENCE_LIMITATIONS, **env_evidence, **env_extras}, indent=1))
                if STEP2_SEQUENCE:
                    # In-window adjudication with the pinned offline reader.
                    # The reader's class is recorded on every attempt and never
                    # gates the attempt: the 2026-12-15 16:44 ruling makes it
                    # report-only (gate-fix review note O6, which called the old
                    # fresh-attempt routing stricter than that ruling).  The
                    # advance rule is unchanged: run_step2_sequence moves on only
                    # for an adjudicated mismatch, so an invalid class stops the
                    # sequence unclassified instead of spending a boot on a
                    # retry.  A reader that cannot run at all is still refused by
                    # the pin pre-flight before the first boot, so an invalid
                    # class here is data about the arm, not a lost verification.
                    step2_res = step2_classify(adir)
                    att["step2_class"] = step2_res["class"]
                    att["step2_class_detail"] = step2_res
                    outcome["step2_class"] = step2_res["class"]
                    outcome["step2_class_detail"] = step2_res
                    if step2_res["class"] == "invalid":
                        step2_bad = [f"step2:{iss[:80]}" for iss in step2_res["issues"]]
                        if not step2_bad:
                            step2_bad = ["step2:classify_failed"]
                        att["step2_invalid"] = step2_bad
                        outcome["step2_invalid"] = step2_bad
                        (adir / "records/evidence.json").write_text(json.dumps(
                            {"leg_gates": verdict["evidence"], "pin_gates": pin_gates,
                             "capture_gates": cap_gates, "capture_counts": cap_counts,
                             "boundary_leg_gates": leg_gates, "boundary_leg_counts": leg_counts,
                             "mem_peaks": mem_peaks, "binary_provenance": BINARY_PROVENANCE,
                             "bad": [], "step2_analysis": step2_res,
                             "step2_invalid": step2_bad,
                             "limitations": EVIDENCE_LIMITATIONS,
                             **env_evidence, **env_extras}, indent=1))
                        log(f"VARIANT {variant} attempt {i}: step2 classify invalid "
                            f"({len(step2_bad)} issues); recorded, not retried "
                            f"(the reader class is report-only)")
                raw = {k: v for k, v in verdict["warm_gate_repeat1_vs_repeat2"].items() if k != "pass"}
                att["status"] = "diagnostic_complete"
                att["raw_comparison"] = raw
                outcome["status"] = "diagnostic_complete"
                outcome["raw_comparison"] = raw
                outcome["diagnostic"] = boundary_marker(variant)
                outcome["dir"] = str(adir)
                return outcome
            if verdict["warm_gate_repeat1_vs_repeat2"]["pass"]:
                att["status"] = "pass"
                outcome["status"] = "pass"
                outcome["dir"] = str(adir)
                return outcome
            att["status"] = "mismatch"
            outcome["status"] = "completed_mismatch"
            outcome["dir"] = str(adir)
            return outcome
        except BootFailed as e:
            att["status"] = "boot_failed"
            att["error"] = str(e)[-400:]
            log(f"VARIANT {variant} attempt {i}: boot failed: {att['error']}")
            if variant in NO_BORROW_VARIANTS:
                outcome["status"] = "skipped_boot_fail"
                return outcome
            if isinstance(e, PortOccupied):
                fail_class = "port_occupied_burn"
            else:
                fail_class = classify_boot_failure(att["error"] + "\n" +
                                                   "\n".join(last_log_lines(adir / "logs/engine.log", 40)) + "\n" +
                                                   "\n".join(last_log_lines(adir / "logs/boot-window.log", 40)))
            if not retry_gate(outcome, att, adir, fail_class):
                if outcome.get("status") == "lost":
                    return outcome
                continue
            i += 1
            continue
        except LegInvalid as e:
            att["status"] = "leg_invalid"
            att["error"] = str(e)[-400:]
            log(f"VARIANT {variant} attempt {i}: invalid leg: {att['error']}")
            fail_class = "deterministic_data" if "payload sha" in att["error"] else \
                classify_leg_failure(att["error"] + "\n" + leg_failure_text(adir, ""))
            if not retry_gate(outcome, att, adir, fail_class):
                if outcome.get("status") == "lost":
                    return outcome
                continue
            i += 1
            continue
        except RuntimeError as e:
            att["status"] = "attempt_error"
            att["error"] = str(e)[-400:]
            log(f"VARIANT {variant} attempt {i}: error: {att['error']}")
            if not retry_gate(outcome, att, adir, classify_runtime_error(att["error"])):
                if outcome.get("status") == "lost":
                    return outcome
                continue
            i += 1
            continue
        except StopRequested:
            raise
        except Exception as e:
            att["status"] = "attempt_error"
            att["error"] = str(e)[-400:]
            log(f"VARIANT {variant} attempt {i}: error: {att['error']}")
            if not retry_gate(outcome, att, adir, "infra_unknown"):
                if outcome.get("status") == "lost":
                    return outcome
                continue
            i += 1
            continue
        finally:
            stop_stack()
    outcome["status"] = "lost"
    outcome["lost_cause"] = {"fail_class": outcome.get("last_fail", {}).get("fail_class", "unknown"),
                             "attempt": outcome.get("last_fail", {}).get("attempt")}
    return outcome


def step2_next_arm(prev_class: str, prev_variant: str | None) -> str | None:
    # The step-2 sequence, driven ONLY by an already-adjudicated arm verdict
    # class supplied by the caller (the runner derives no verdict class
    # itself: a diagnostic pass or a completed timed run is not a boundary
    # equivalence verdict).  "mismatch" advances; identical, invalid,
    # ambiguous, cut and unknown all stop.  Baseline, then the
    # prefill-helper-off control only on a valid baseline mismatch, then the
    # PLE-per-token control only on a valid helper-off mismatch.
    if prev_class != "mismatch":
        return None
    if prev_variant == "helper_mt_min_cpu0":
        return "prefill_helper_off_mt_min_cpu0"
    if prev_variant == "prefill_helper_off_mt_min_cpu0":
        return "ple_per_token_mt_min_cpu0"
    return None


def step2_reader_pin_issue() -> str | None:
    try:
        h = sha256_file(STEP2_READER)
    except OSError as e:
        return f"reader missing or unreadable: {e}"
    if h != STEP2_READER_SHA256:
        return f"reader sha256 mismatch: {h}"
    return None


def step2_classify(adir: Path) -> dict:
    # In-window go/no-go for one finished arm: run the pinned offline reader
    # as a subprocess and map its verdict row to an arm class.  Fails closed
    # on a reader sha mismatch, a non-zero exit, a timeout, a missing or
    # unreadable report, or any unrecognized row; issues are recorded, never
    # dropped.  No comparison across arms happens here.
    res = {"class": "invalid", "row": None, "verdict": None, "issues": []}
    reader_issue = step2_reader_pin_issue()
    if reader_issue is not None:
        res["issues"].append(reader_issue)
        return res
    report = adir / "records/step2_analysis/report.json"
    split = adir / "records/step2_analysis/split"
    cmd = [sys.executable, str(STEP2_READER),
           "--attempt-dir", str(adir),
           "--split-dir", str(split),
           "--out", str(report)]
    for name in LEG_NAMES:
        leg_log = adir / "records" / f"leg_{name}.engine-log.txt"
        if leg_log.exists():
            cmd += ["--engine-log", str(leg_log)]
    try:
        p = subprocess.run(
            cmd,
            capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        res["issues"].append("reader timed out after 600s")
        return res
    if p.returncode != 0:
        res["issues"].append(f"reader exit {p.returncode}: "
                             + (p.stderr or p.stdout).strip()[-300:])
        return res
    try:
        doc = json.loads(report.read_text())
    except (OSError, ValueError) as e:
        res["issues"].append(f"report missing or unreadable: {e}")
        return res
    verdict = doc.get("verdict", {})
    row = verdict.get("selected_row")
    res["row"] = row
    res["verdict"] = {k: verdict.get(k) for k in ("F", "S", "G")}
    res["issues"] = list(doc.get("issues", []))
    if row not in STEP2_CLASS_BY_ROW:
        res["issues"].append(f"unrecognized selected_row {row!r}")
        return res
    res["class"] = STEP2_CLASS_BY_ROW[row]
    return res


def step2_adjudicate(outcome: dict) -> str:
    # The adapter handed to run_step2_sequence: return the class the runner
    # stored for this arm, or unknown when it is absent.
    return outcome.get("step2_class", "unknown")


def run_step2_sequence(args, adjudicate) -> dict:
    # --step2-sequence runs the baseline arm, the helper-off control only
    # after an admissible baseline mismatch, and the PLE control only after
    # an admissible helper-off mismatch. The CLI adjudicator takes the
    # pinned reader's classification stored in the finished arm outcome.
    # Attempt-level retries stay inside run_variant; a genuine mismatch is
    # data and is never retried here. The sequence owns recovery after
    # startup, including early exits, STOP and exceptions. Only an
    # admissible draft-on capture completion (diagnostic_complete with an
    # evidence dir) reaches the callback; lost, cut, timed or unknown
    # outcomes stop unclassified and can never be adjudicated into a
    # mismatch. Unsupported callback results fail closed. Save the
    # measurement result before recovery and keep it if recovery fails.
    global BOUNDARY_VARIANT
    if not (BOUNDARY_CAPTURE and DRAFTING == "on"):
        raise RuntimeError("step2 sequence requires untimed boundary capture with drafting on")
    reader_issue = step2_reader_pin_issue()
    if reader_issue is not None:
        raise RuntimeError(reader_issue)
    summary = {"step2": True, "arms": [], "status": "running"}

    def persist():
        (OUT / "ladder_status.json").write_text(json.dumps(summary, indent=1))

    persist()
    try:
        variant = "helper_mt_min_cpu0"
        while variant is not None:
            BOUNDARY_VARIANT = variant
            try:
                outcome = run_variant(variant, args.lost_reruns, "on")
            except StopRequested:
                summary["arms"].append({"variant": variant, "status": "stopped"})
                summary["status"] = "stopped"
                return summary
            if outcome.get("status") != "diagnostic_complete" or not outcome.get("dir"):
                summary["arms"].append({"variant": variant,
                                        "status": outcome.get("status"),
                                        "dir": outcome.get("dir"),
                                        "class": "unknown"})
                summary["status"] = "stopped_unknown"
                return summary
            try:
                arm_class = adjudicate(outcome)
            except Exception as e:
                summary["arms"].append({"variant": variant,
                                        "status": outcome.get("status"),
                                        "dir": outcome.get("dir"),
                                        "class": "unknown",
                                        "adjudication_error": f"{type(e).__name__}: {e}"})
                summary["status"] = "stopped_adjudication_error"
                raise
            arm = {"variant": variant, "status": outcome.get("status"),
                   "dir": outcome.get("dir"), "class": arm_class}
            summary["arms"].append(arm)
            if arm["class"] not in ("mismatch", "identical", "invalid",
                                    "ambiguous", "cut", "unknown"):
                summary["status"] = "stopped_adjudication_unsupported"
                return summary
            if arm["class"] != "mismatch":
                summary["status"] = "stopped_" + arm["class"]
                return summary
            variant = step2_next_arm(arm["class"], variant)
        summary["status"] = "sequence_complete"
        return summary
    except BaseException:
        if summary["status"] == "running":
            summary["status"] = "run_error"
        raise
    finally:
        summary["measurement_status"] = summary["status"]
        try:
            persist()
        finally:
            try:
                restore_with_summary(summary)
            except BaseException:
                (OUT / "ladder_verdict.json").write_text(json.dumps(summary, indent=1))
                raise
            finally:
                persist()


def faithful_measurement_status(summary: dict) -> tuple[str | None, str]:
    # A LABEL IS NOT A MEASUREMENT.  "measurement_complete" used to be the default
    # whenever the summary carried no status key, which is exactly the shape a lost,
    # zero-leg attempt produces: the window then wrote measurement_complete beside a
    # single boot_failed attempt and a lost variant, and only a reader comparing the
    # two documents could tell that no speed figure existed.  This derives the label
    # from what was actually achieved, and only for the fastest arm: every legacy
    # arm and every capture arm keeps its existing label byte for byte, because the
    # return is None there and the caller falls back to the old expression.
    order = [v for v in (summary.get("variants_order") or [])]
    if not any(uses_speed_route(v) for v in order):
        return None, ""
    explicit = summary.get("status")
    # An explicit outcome (stopped, run_error, or a restore failure) is
    # already the most precise thing known; it is passed through, not overwritten.
    if explicit in ("stopped", "run_error", "restore_refused", "restore_error", "restore_unverified"):
        return explicit, ""
    variants = summary.get("variants") or []
    if any(v.get("status") == "pass" for v in variants):
        return "measurement_complete", ""
    statuses = [str(v.get("status")) for v in variants] or ["no variant ran"]
    # NOT "complete": no variant reached a measured pass, so this window produced
    # no speed figure.  The reason names the real statuses, so the label can be
    # audited without opening the attempt records.
    return ("measurement_not_reached",
            "no measured repeat set: variant statuses " + ", ".join(statuses))


def run_ladder(args) -> None:
    problem = shared_selection_problem(args)
    if problem:
        raise RuntimeError(problem)
    summary = {"drafting": args.drafting, "lost_reruns": args.lost_reruns,
               "variants_order": selected_variants(args),
               "variants": []}
    # WHICH RESTORE PATH THE finally USES IS DECIDED ONCE, HERE.  The capture branch has
    # always used the checked path (restore_with_summary -> restore_after_drain), which
    # stops the stack as its own step, requires stop-all to exit 0, and verifies the
    # stack and port are quiet before it calls the sanctioned launcher.  The plain
    # branch called restore() directly, which launches --recover with no drain in front
    # of it.  The fastest timed arm is the one plain arm whose window matters, so it
    # takes the CHECKED path -- the existing one, not a second harness and not a second
    # launcher.  Every other plain arm keeps restore() exactly as before, so legacy
    # behavior is unchanged.
    checked_restore_path = BOUNDARY_CAPTURE or any(uses_speed_route(v) for v in summary["variants_order"])
    if BOUNDARY_CAPTURE and BOUNDARY_VARIANT:
        summary["diagnostic"] = boundary_marker(BOUNDARY_VARIANT)
        # Recorded only when the opt-in flag is set, so a capture without it
        # keeps the same status and verdict documents as before.
        if SINGLE_ARM_TRACE_COVERAGE:
            summary["require_trace_coverage"] = True
        if ENGINE_ENV:
            summary["engine_env"] = dict(ENGINE_ENV)
    stopped = False
    try:
        for variant in summary["variants_order"]:
            if (variant not in KNOWN_VARIANTS and variant not in SHARED_VARIANTS
                    and not (BOUNDARY_CAPTURE and variant == BOUNDARY_VARIANT)):
                log(f"REFUSING unknown variant {variant}")
                sys.exit(2)
            try:
                out = run_variant(variant, args.lost_reruns, args.drafting)
            except StopRequested:
                summary["variants"].append({"variant": variant, "status": "stopped"})
                (OUT / "ladder_status.json").write_text(json.dumps(summary, indent=1))
                stopped = True
                break
            summary["variants"].append(out)
            if BOUNDARY_CAPTURE and out.get("engine_env_effect"):
                summary["engine_env_effect"] = dict(out["engine_env_effect"])
            (OUT / "ladder_status.json").write_text(json.dumps(summary, indent=1))
            log(f"VARIANT {variant}: {out.get('status')}")
            if out.get("status") == "pass":
                break
    except BaseException:
        if BOUNDARY_CAPTURE:
            summary["status"] = "run_error"
        raise
    finally:
        if checked_restore_path:
            # THE CHECKED PATH, UNCHANGED: restore_with_summary -> restore_after_drain
            # stops the stack as its own step, requires stop-all to exit 0, and
            # verifies the stack and port are quiet before the sanctioned launcher is
            # called.  When the drain cannot be established it records a drain refusal
            # and raises RestoreRefused instead of launching, so a measurement is never
            # replayed on top of an undrained stack.
            if stopped:
                summary["status"] = "stopped"
            # THE SPEED ARM'S LABEL COMES FROM WHAT WAS ACHIEVED, NOT FROM THE
            # ABSENCE OF A STATUS KEY.  Everything else keeps the old expression
            # unchanged, so capture documents and legacy arms are byte-identical.
            faithful, faithful_reason = faithful_measurement_status(summary)
            if faithful is not None:
                measurement_status = faithful
                if faithful_reason:
                    summary["measurement_status_reason"] = faithful_reason
                # Written into the summary as well, so ladder_verdict.json carries
                # the same label as ladder_status.json instead of omitting it.
                summary["status"] = faithful
                summary["measurement_status"] = faithful
            else:
                measurement_status = summary.get("status", "measurement_complete")
            status_path = OUT / "ladder_status.json"
            try:
                status_path.write_text(json.dumps(dict(summary, status=measurement_status,
                                                       measurement_status=measurement_status), indent=1))
            finally:
                try:
                    restore_with_summary(summary)
                    # The status was written before the restore; a successful
                    # restore adds its marker, persisted here.
                    status_path.write_text(json.dumps(
                        dict(summary, status=measurement_status,
                             measurement_status=measurement_status), indent=1))
                except BaseException:
                    summary["measurement_status"] = measurement_status
                    status_path.write_text(json.dumps(summary, indent=1))
                    raise
                finally:
                    (OUT / "ladder_verdict.json").write_text(json.dumps(summary, indent=1))
        else:
            restore()
    if stopped:
        if not BOUNDARY_CAPTURE:
            summary["status"] = "stopped"
            (OUT / "ladder_verdict.json").write_text(json.dumps(summary, indent=1))
        log("LADDER STOPPED")
        return
    if not BOUNDARY_CAPTURE:
        (OUT / "ladder_verdict.json").write_text(json.dumps(summary, indent=1))
    log("LADDER DONE: " + json.dumps({v["variant"]: v.get("status") for v in summary["variants"]}))


def main() -> None:
    global OUT, BOUNDARY_CAPTURE, BOUNDARY_VARIANT, DRAFTING, STEP2_SEQUENCE, STEP2_TRACE_COVERAGE
    global BINARY_PROVENANCE
    global ENGINE_ENV, SINGLE_ARM_TRACE_COVERAGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(LADDER))
    ap.add_argument("--drafting", choices=["on", "off"], default="on")
    ap.add_argument("--variants", default=DEFAULT_VARIANTS)
    ap.add_argument("--lost-reruns", type=int, default=1)
    ap.add_argument("--untimed-boundary-capture", action="store_true")
    ap.add_argument("--step2-sequence", action="store_true")
    ap.add_argument("--engine-env", metavar="KEY=VALUE", action="append",
                    help="staged-engine setting for one draft-on capture arm; file paths are attempt-local")
    ap.add_argument("--require-trace-coverage", action="store_true",
                    help="require complete per-leg claim traces (none with the helper off)")
    args, extra = ap.parse_known_args()
    OUT = Path(args.out).resolve()
    cmd = extra[0] if extra else (sys.argv[-1] if sys.argv[-1] in ("prepare", "run", "restore") else "")
    if any(v in SHARED_VARIANTS for v in selected_variants(args)):
        problem = shared_selection_problem(args)
        if not problem and (extra not in (["prepare"], ["run"]) or OUT == LADDER.resolve()):
            problem = "needs prepare or run with an explicit fresh --out"
        if not problem and OUT.exists() and (not OUT.is_dir() or any(
                p.name != "run_console.log" or not p.is_file() or p.is_symlink() for p in OUT.iterdir())):
            problem = "--out must be fresh (only a regular run_console.log is allowed)"
        if problem:
            ap.error(problem)
    for enabled, option in ((args.engine_env, "--engine-env"),
                            (args.require_trace_coverage, "--require-trace-coverage")):
        if not enabled:
            continue
        # Refuse in the same voice as the other mode guards, and name the one
        # condition that failed instead of a bare traceback.
        if not args.untimed_boundary_capture:
            why = "needs --untimed-boundary-capture"
        elif extra != ["run"]:
            why = f"needs the run command, got {cmd!r}"
        elif args.step2_sequence:
            why = "not legal with --step2-sequence"
        elif args.drafting != "on":
            why = f"needs --drafting on, got {args.drafting!r}"
        elif boundary_variant_for(args) is None:
            why = "needs exactly one draft-on capture variant"
        else:
            continue
        print(f"REFUSING {option}: {why}")
        sys.exit(2)
    if args.untimed_boundary_capture and cmd not in ("prepare", "run"):
        print(f"REFUSING --untimed-boundary-capture with command {cmd!r}: only prepare or run")
        sys.exit(2)
    if args.step2_sequence and not args.untimed_boundary_capture:
        print("REFUSING --step2-sequence: it is legal only together with "
              "--untimed-boundary-capture (drafting on)")
        sys.exit(2)
    if args.step2_sequence and args.drafting != "on":
        print("REFUSING --step2-sequence with drafting off: the sequence runs "
              "the boundary capture with drafting on")
        sys.exit(2)
    if args.untimed_boundary_capture and cmd in ("prepare", "run"):
        selected = boundary_variant_for(args)
        if selected is None:
            print("REFUSING --untimed-boundary-capture: one eligible variant only "
                  "(helper_mt_min_cpu0, prefill_helper_off_mt_min_cpu0, or "
                  "ple_per_token_mt_min_cpu0 --drafting on; or "
                  "helper_no_spec_mt_min --drafting off)")
            sys.exit(2)
        if OUT.exists():
            bad = [str(x) for x in OUT.iterdir()
                   if not (x.name == "run_console.log" and x.is_file())]
            if bad:
                print(f"REFUSING --untimed-boundary-capture: --out is not fresh (only a pre-created run_console.log is allowed): {bad}")
                sys.exit(2)
        BOUNDARY_CAPTURE = True
        BOUNDARY_VARIANT = selected
        DRAFTING = args.drafting
        SINGLE_ARM_TRACE_COVERAGE = args.require_trace_coverage
        BINARY_PROVENANCE = binary_provenance()
        log("binary provenance: " + json.dumps({
            "ok": BINARY_PROVENANCE.get("ok"),
            "engine": BINARY_PROVENANCE.get("engine_sha256"),
            "helper": BINARY_PROVENANCE.get("helper_sha256"),
            "pin_sums": BINARY_PROVENANCE.get("pin_sums_sha256"),
            "worktree": BINARY_PROVENANCE.get("source_worktree"),
            "head": BINARY_PROVENANCE.get("source_worktree_head")}))
        if not BINARY_PROVENANCE.get("ok"):
            print("REFUSING --untimed-boundary-capture: the staged binaries do not match "
                  "the pin: " + "; ".join(BINARY_PROVENANCE.get("problems") or []))
            sys.exit(2)
        if args.engine_env:
            overrides = parse_engine_env(args.engine_env)
            validate_engine_env(overrides, selected, attempt_dir(selected, 0))
            ENGINE_ENV = overrides
        if args.step2_sequence:
            STEP2_SEQUENCE = True
            STEP2_TRACE_COVERAGE = True
    if not args.untimed_boundary_capture and cmd in ("prepare", "run"):
        requested = [v.strip() for v in args.variants.split(",") if v.strip()]
        boundary_requested = [v for v in requested if v in BOUNDARY_ONLY_VARIANTS]
        if boundary_requested:
            print(f"REFUSING boundary study controls {boundary_requested}: they run only "
                  "with --untimed-boundary-capture (drafting on)")
            sys.exit(2)
    if cmd == "prepare":
        prepare(args)
    elif cmd == "run":
        prepare(args)
        if args.step2_sequence:
            summary = run_step2_sequence(args, step2_adjudicate)
            (OUT / "ladder_verdict.json").write_text(json.dumps(summary, indent=1))
        else:
            run_ladder(args)
    elif cmd == "restore":
        restore()
    else:
        print("usage: run_warm_temp0_ladder.py [--out DIR] [--drafting on|off] "
              "[--variants LIST] [--lost-reruns N] [--untimed-boundary-capture] "
              "[--step2-sequence] [--engine-env KEY=VALUE] [--require-trace-coverage] prepare|run|restore")
        print("touch <out>/STOP to end the ladder safely")
        sys.exit(2)


if __name__ == "__main__":
    main()
