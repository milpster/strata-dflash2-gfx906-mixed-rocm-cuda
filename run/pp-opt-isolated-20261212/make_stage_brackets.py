#!/usr/bin/env python3
"""Generate the Stage 1/2/3 bracket arm configs from the Stage 0 gate arm.

The A leg is one shared config, always the Stage 0 engine 3231978d.  Each bracket
file is the B leg: the stage's own engine and only that stage's switches at their
enable values.  STRATA_PREFILL_ATOMICS never appears in a bracket arm; it stays in
the Stage 0 determinism gate.  STRATA_LOOP_ALLOC_CD, STRATA_PF_GEMM and
STRATA_WMMA_GEMM are stated unset on every leg.

The chunk size is the named field chunk_tokens; the matching --prefill arg and the
Stage 2 STRATA_LOOP_CHUNK_TOK value are derived from it.  Producing the 8192 retry
of any bracket is one flag:

    python3 make_stage_brackets.py --chunk-tokens 8192

which writes the same five files with a _8192 suffix alongside the 16384 set.
"""
import argparse
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GATE = ROOT / "arms" / "stage0_repro_gate.json"
PINS = ROOT / "PINS.json"

CUSTOM_LD = "/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib"
CUSTOM_DIRS = ["/home/srcds/rocm-gfx906-xnack/lib", "/opt/rocm-6.1.0/lib"]

# Decision 4: identical on every leg, A included.
CONSTANTS = {"STRATA_HIP_PROMPT_F16": "1", "STRATA_PREFILL_MMQ": "0"}
# Decision 3 (and the two GEMM switches): stated unset, enforced by serve/server.py.
UNSET = ["STRATA_LOOP_ALLOC_CD", "STRATA_PF_GEMM", "STRATA_WMMA_GEMM"]

STAGE_SOURCE_COMMIT = {1: "4b7489b833", 2: "d4bd612202", 3: "de2bbe28ed"}

# The complete set each stage introduced, at its enable value.  Stage 2's chunk
# value is filled from chunk_tokens.  Stage 1's ALLOC_CD stays unset per decision 3.
STAGE_ENABLE = {
    1: {"STRATA_PF_PER_EXPERT_GU": "1", "STRATA_LOOP_SKIP_UNUSED_BUFS": "1"},
    2: {"STRATA_LOOP_CHUNK_TOK": "{chunk}", "STRATA_LOOP_F16_CHUNK_TOK": "1024"},
    3: {"STRATA_POOL_SCAN_RESIST": "1"},
}
STAGE_NOTE = {
    1: "Stage 1 bracket: toggles PF_PER_EXPERT_GU and LOOP_SKIP_UNUSED_BUFS on; ALLOC_CD stays unset",
    2: "Stage 2 bracket: toggles LOOP_CHUNK_TOK and LOOP_F16_CHUNK_TOK on",
    3: "Stage 3 bracket: toggles POOL_SCAN_RESIST on",
}

# Operator parity ruling: Stage 1 and 3 must abort on a raw-id mismatch; Stage 2
# reports the divergence and keeps its speed number, marked as such.
STAGE_PARITY = {
    1: {"mode": "exact", "abort_on_mismatch": True, "compare": "raw T <id>",
        "record": "equal-or-abort", "speed_claim": "exact",
        "why": "Stage 1 changes arithmetic; a mismatch is a blocking bug"},
    2: {"mode": "report-divergence", "abort_on_mismatch": False,
        "compare": "raw T <id>", "record": "equal-or-first-differing-token-index",
        "speed_claim": "speed-with-divergence",
        "why": "Stage 2 divergence is reported, not an abort; speed is quoted with it"},
    3: {"mode": "exact", "abort_on_mismatch": True, "compare": "raw T <id>",
        "record": "equal-or-abort", "speed_claim": "exact",
        "why": "Stage 3 changes eviction only, never the arithmetic"},
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def retarget(cfg, name):
    """Point the per-run log and conversation cache at this arm's own directory."""
    cfg["log"] = str(ROOT / "arms" / name / "logs" / "engine.log")
    args = list(cfg.get("args") or [])
    if "--conversation-cache-dir" in args:
        args[args.index("--conversation-cache-dir") + 1] = str(
            ROOT / "arms" / name / "window-cache")
    cfg["args"] = args
    (ROOT / "arms" / name / "logs").mkdir(parents=True, exist_ok=True)
    (ROOT / "arms" / name / "window-cache").mkdir(parents=True, exist_ok=True)


def set_prefill(cfg, chunk):
    args = list(cfg.get("args") or [])
    if "--prefill" not in args:
        raise SystemExit("the gate arm has no --prefill arg")
    args[args.index("--prefill") + 1] = str(chunk)
    cfg["args"] = args


def base_config(chunk):
    """The campaign window config: the gate arm without the atomics pin."""
    cfg = copy.deepcopy(read_json(GATE))
    cfg.get("env", {}).pop("STRATA_PREFILL_ATOMICS", None)
    cfg["env"].update(CONSTANTS)
    cfg["env_unset"] = list(UNSET)
    cfg["lib_dirs"] = list(CUSTOM_DIRS)
    cfg["chunk_tokens"] = int(chunk)
    cfg["env_to_user"] = True
    set_prefill(cfg, int(chunk))
    return cfg


def engine_block(pins, stage):
    entry = pins["stage%d_engine" % stage]
    block = {"pin": "stage%d_engine" % stage, "path": entry["path"],
             "sha256": entry["sha256"], "size": entry["size"]}
    block["source"] = entry.get("source", "")
    if stage != 0:
        block["source_commit"] = STAGE_SOURCE_COMMIT[stage]
    return block


def a_config(pins, chunk):
    name = "stage_bracket_a"
    cfg = base_config(chunk)
    block = engine_block(pins, 0)
    cfg["exe"] = block["path"]
    cfg["engine"] = block
    cfg["bracket"] = {"role": "A", "stage": 0, "name": name,
                      "note": "single shared A: Stage 0 engine, atomics absent"}
    cfg["parity"] = {"mode": "reference",
                     "note": "A is the shared baseline; each B leg declares its own policy"}
    cfg["trial_note"] = "shared A leg for the Stage 1/2/3 brackets (Stage 0 engine)"
    cfg["derived_note"] = ("stage_bracket_a: Stage 0 engine 3231978d; atomics absent; "
                           "ALLOC_CD/PF_GEMM/WMMA_GEMM stated unset; "
                           "chunk_tokens=%d" % int(chunk))
    retarget(cfg, name)
    return name, cfg


def b_config(pins, stage, chunk):
    name = "stage%d_bracket" % stage
    cfg = base_config(chunk)
    block = engine_block(pins, stage)
    cfg["exe"] = block["path"]
    cfg["engine"] = block
    enable = {k: v.format(chunk=int(chunk)) for k, v in STAGE_ENABLE[stage].items()}
    cfg["env"].update(enable)
    cfg["parity"] = copy.deepcopy(STAGE_PARITY[stage])
    cfg["bracket"] = {
        "role": "B",
        "stage": stage,
        "a_leg": "stage_bracket_a.json",
        "a_leg_engine_sha256": pins["stage0_engine"]["sha256"],
        "switches": sorted(enable),
        "enable": enable,
        "note": STAGE_NOTE[stage],
    }
    cfg["trial_note"] = "Stage %d bracket B leg" % stage
    cfg["derived_note"] = (
        "stage%d_bracket: A=Stage 0 engine 3231978d; B=stage%d engine %s; %s; "
        "chunk_tokens=%d" % (stage, stage, block["sha256"][:8],
                             STAGE_NOTE[stage], int(chunk)))
    retarget(cfg, name)
    return name, cfg


def probe_config(pins, chunk):
    name = "atomics_unset_repeat_probe"
    cfg = base_config(chunk)
    entry = pins["loop_two_pass_engine"]
    block = {"pin": "loop_two_pass_engine", "path": entry["path"],
             "sha256": entry["sha256"], "size": entry["size"],
             "source": entry.get("source", "")}
    cfg["engine"] = block
    cfg["exe"] = block["path"]
    cfg["probe"] = {
        "kind": "atomics_unset_repeat",
        "pending_operator_signoff": True,
        "repeat_legs": 2,
        "compare": "raw token ids",
        "why": ("188c2852 produced 1081 and 680 tokens on one payload at the library "
                "default; this probe repeats the same payload twice with atomics unset"),
    }
    cfg["trial_note"] = "PROBE, pending operator sign-off, not part of any bracket"
    cfg["derived_note"] = ("atomics_unset_repeat_probe: loop-two-pass 188c2852, atomics "
                           "absent, two identical legs; chunk_tokens=%d" % int(chunk))
    retarget(cfg, name)
    return name, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-tokens", type=int, default=16384)
    args = ap.parse_args()
    if args.chunk_tokens < 256 or args.chunk_tokens > 16384:
        raise SystemExit("chunk must be within [256, 16384]")
    suffix = "" if args.chunk_tokens == 16384 else "_%d" % args.chunk_tokens
    pins = read_json(PINS)
    written = []
    name, cfg = a_config(pins, args.chunk_tokens)
    path = ROOT / "arms" / (name + suffix + ".json")
    path.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    written.append(path)
    for stage in (1, 2, 3):
        name, cfg = b_config(pins, stage, args.chunk_tokens)
        path = ROOT / "arms" / (name + suffix + ".json")
        path.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
        written.append(path)
    name, cfg = probe_config(pins, args.chunk_tokens)
    path = ROOT / "arms" / (name + suffix + ".json")
    path.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    written.append(path)
    for path in written:
        print("wrote %s" % path)


if __name__ == "__main__":
    main()
