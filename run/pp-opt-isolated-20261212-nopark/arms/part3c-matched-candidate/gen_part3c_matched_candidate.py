#!/usr/bin/env python3
"""Generate six Part 3C matched-candidate arm JSONs (review only, no PINS update).

args = base live_3/helper_mt_min_cpu0 args + --warm-repeat-determinism appended once;
8192 variants additionally substitute the --prefill value 16384 -> 8192 (sibling
stage1_bracket_8192 convention; STRATA_LOOP_CHUNK_TOK stays 16384, loop_adapter.cu:35-38
clamps it to [256,16384] independently of --prefill).
env = base env exactly + STRATA_SELECT_SIMT per arm (0 = A role, 1/2 = B role).
exe = staged candidate pin, sha-asserted. No cache args added or removed.
"""
import copy, hashlib, json, os, sys

BASE = "/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/live_3/helper_mt_min_cpu0/window-config.json"
OUTDIR = "/mnt/srcds/Strata/run/pp-opt-isolated-20261212-nopark/arms/part3c-matched-candidate"
EXE = "/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/candidate-pin-warm-repeat-0e8782e2/rpcw-hip/strata"
EXE_SHA = "638131f96072725aee12a5442fd214d22cce4b90211f4e5703e3e48d8522016d"
HELPER = "/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/candidate-pin-warm-repeat-0e8782e2/rpcw-cuda/strata-expert-helper"
HELPER_SHA = "bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b"
ADAPTER = "/mnt/srcds/Strata/run/pp-opt-isolated-20261212/adapter/ckpt_final.safetensors"

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

base = json.load(open(BASE))
assert sha256(EXE) == EXE_SHA, "staged exe sha mismatch"
assert sha256(HELPER) == HELPER_SHA, "staged helper sha mismatch"
assert sha256(ADAPTER).startswith("021b46c8"), "adapter sha mismatch"

args16 = list(base["args"])
assert "--warm-repeat-determinism" not in args16
args16.append("--warm-repeat-determinism")
args8 = list(args16)
i = args8.index("--prefill")
assert args8[i + 1] == "16384"
args8[i + 1] = "8192"

FLAGGED = (
    "flagged for reviewer: (a) sibling part3c_simt1/2 arms carry conversation-cache disk/ram tier "
    "args; NOT restored here because the brief forbids cache changes and base live_3 omits them "
    "(both repro caches are disabled by --prompt-cache 0 / --conversation-cache-mib 0, the disk "
    "tier is inert); (b) env kept exact per base incl STRATA_PREFILL_ATOMICS=not_allowed and "
    "STRATA_POOL_SCAN_RESIST=0 (ladder-legacy values; differs from the sibling arms' "
    "auto/1); (c) lib_dirs set to the production pair like the sibling while LD_LIBRARY_PATH "
    "stays inline in env per base, so the correct rocblas path holds under either runner behavior"
)

for mode in (0, 1, 2):
    for prefill, args in ((16384, args16), (8192, args8)):
        name = f"part3c_matched_mode{mode}" + ("_8192" if prefill == 8192 else "")
        arm = copy.deepcopy(base)
        arm["args"] = args
        arm["env"] = dict(base["env"])
        arm["env"]["STRATA_SELECT_SIMT"] = str(mode)
        arm["exe"] = EXE
        arm["log"] = f"{OUTDIR}/{name}/logs/engine.log"
        arm["trial_note"] = (f"Part 3C matched candidate: prefill select FP32 scorer SIMT mode {mode} "
                             f"on the warm-repeat-determinism candidate engine 0e8782e2 (draft-on, helper on)")
        arm["derived_from"] = BASE
        arm["derived_note"] = (
            f"part3c_matched_mode{mode}{'_8192' if prefill == 8192 else ''}: base is the draft-on "
            f"live_3/helper_mt_min_cpu0/window-config.json (helper on, STRATA_IQ_MT_MIN=1, "
            f"STRATA_PREFILL_CPU_SHARE=0, --spec 5 --suffix-draft 0, DFlash block 7). Deltas vs base: "
            f"exe -> staged candidate-pin-warm-repeat-0e8782e2/rpcw-hip/strata sha {EXE_SHA[:8]} "
            f"(source commit 0e8782e2b574a65fd05c2f5512bcb03149dfa5ae over c0a5b11fda; helper "
            f"bd0e9971 in the same pin); --warm-repeat-determinism appended once (flag-only); "
            f"{'--prefill 16384->8192 and chunk_tokens (sibling stage1_bracket_8192 convention; STRATA_LOOP_CHUNK_TOK stays 16384)' if prefill == 8192 else 'no arg value changes'}; "
            f"STRATA_SELECT_SIMT={mode} is the only env delta (mode 0 = default A-role reference). "
            f"{FLAGGED}"
        )
        arm["chunk_tokens"] = prefill
        arm["engine"] = {
            "pin": "candidate_pin_warm_repeat_0e8782e2_hip",
            "path": EXE,
            "sha256": EXE_SHA,
            "size": os.path.getsize(EXE),
            "source": "/mnt/srcds/Strata-wt-warm-repeat-determinism/build-warm-repeat-hip/strata",
            "source_commit": "0e8782e2b574a65fd05c2f5512bcb03149dfa5ae",
            "helper_path": HELPER,
            "helper_sha256": HELPER_SHA,
            "parent_commit": "c0a5b11fda",
            "provenance": "SHA256SUMS in the pin dir lists exactly rpcw-hip/strata and rpcw-cuda/strata-expert-helper; sha256sum -c OK; staged binary byte-identical to the worktree build output",
        }
        arm["bracket"] = {
            "role": "A" if mode == 0 else "B",
            "name": name,
            "reference_arm": None if mode == 0 else f"part3c_matched_mode0{'_8192' if prefill == 8192 else ''}.json",
            "reference_note": ("A role: STRATA_SELECT_SIMT=0 is the engine default; carries the same "
                               "candidate-engine/flag deltas so A and B differ only in SIMT mode"
                               if mode == 0 else
                               "B role: only STRATA_SELECT_SIMT differs from the same-bracket A leg "
                               f"part3c_matched_mode0{'_8192' if prefill == 8192 else ''}.json"),
            "switches": ["STRATA_SELECT_SIMT"],
            "enable": {"STRATA_SELECT_SIMT": str(mode)},
            "note": "explicit role naming; no PINS update, review-only arm",
        }
        arm["reproducibility"] = {
            "purpose": "temp-0 sha gate reproducibility settings in one marked place per arm",
            "args_pair": "--prompt-cache 0 and --conversation-cache-mib 0 kept from base (live_3), unchanged positions",
            "warm_repeat_flag": "--warm-repeat-determinism appended once at the end of args",
            "strict_8192_note": ("8192 variant: --prefill and chunk_tokens set to 8192; "
                                 "STRATA_LOOP_CHUNK_TOK stays 16384 because loop_chunk_tok_cfg() clamps "
                                 "[256,16384] independently of --prefill (loop_adapter.cu:35-38), so the "
                                 "loop tile is identical across the bracket; only the prefill request "
                                 "chunking differs; exact delta vs the 16384 arm: one arg value"
                                 if prefill == 8192 else
                                 "16384 default variant matches base exactly in prefill and loop chunk"),
        }
        os.makedirs(f"{OUTDIR}/{name}/logs", exist_ok=True)
        with open(f"{OUTDIR}/{name}.json", "w") as f:
            json.dump(arm, f, indent=1)
            f.write(chr(10))
        print(f"{OUTDIR}/{name}.json")
print("OK")
