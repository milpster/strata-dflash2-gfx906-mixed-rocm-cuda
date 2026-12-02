#!/usr/bin/env python3
"""Stage-3 (PP retune) arm generator: derive arm-s*.json from the CURRENT live prod config.

Plan: bench/fault-va/out/helper-pp-tg-viability-plan-2026-12-01.md, Stage 3 - the claim tier shaped
for 16,384-token chunks.  The M4b crossover put deep claims under water above T=2048 because the
send-path staging (q8 image, per-row D2H, reply gather) scales with claim depth; stage 1's 1d spans
say the claim cost is QUANT-bound - quant 64.3% of the span time, ksync 16.7%, pack 9.0%, upload
5.0% - which is the class the Q8_K image cuts.  So the retune drives the deep-claim crossover UP by
cutting that per-row wire cost, not by adding claims.

Every stage-3 lever is an ENV lever on the live config.  The arms never move the exe, never edit the
prod file, and never change a socket, a port or a slot count (the ab9 rule, from the ud socket-name
defect: what the launcher also carries comes from the live file, never re-invented).  Binary identity
is the pin's job (stage3_makepin.sh), not the arm's.

The grid, from the plan's own leg line (tier on/off x {Q8_K, PIPE} arms + the DEEP_TOK grid, the 80k
sha gate; the gate is two-tier: first >= 0 net vs tier-off, then >= +5% 80k infill tps, no fresh-18k
regression beyond noise; F4 governs if the losses reproduce at every DEEP_TOK):

  s0  tier OFF  (STRATA_PREFILL_HELPER=0)          the reference the ">= 0 net" tier is read against
  s1  tier on, PIPE "0" + Q8_K key ABSENT, DEEP_TOK 2048  today's tuple: the M4b loss, reproduced
  s2  tier on, Q8_K on (STRATA_EXPERT_HELPER_Q8K=1)    the Q8_K image alone, attributed
  s3  tier on, PIPE "1" + Q8_K key ABSENT               the M6 async claim lane alone, attributed
  s4  tier on, PIPE on + Q8_K on, DEEP_TOK 2048         the pin's default shape, both levers on
  s5  s4 with DEEP_TOK 8192                                  the sweep's first deep step
  s6  s4 with DEEP_TOK 16384                                 the chunk's full depth, one claim

THE KEYS ARE NOT ALL ALIKE - read this before adding a lever: the Q8_K gate is presence-only
(`std::getenv("STRATA_EXPERT_HELPER_Q8K") != nullptr` at src/core/expert_helper_socket.cpp:679 AND
src/core/remote_experts.cpp:568) and serve/server.py exports the config env verbatim (`env[str(k)] = str(v)`),
so OFF IS THE KEY'S ABSENCE, NEVER "0": writing "0" SETS the key and boots the lever ON.  PIPE (`atoi(v) != 0`,
src/prefill/prefill.cpp:3630), DEEP_TOK (`atoll`, :5477) and the tier itself (`atoi(hp_env) == 1`,
src/program/generate.cpp:12862 and :24613) are value-aware, so "0" is a real off there.  validate-arms3.py
rejects a present-but-"0" Q8_K for exactly this reason, and the pin README's per-arm image-format line is the
boot check that would have caught it: s1 and s3 must NOT report image_format 2.

DEEP_TOK is the size-adaptive claim threshold of M4c (a): at or below it a claim takes the deep caps
(kMaxRowsPerExpert / kMaxRowsPerLayer / kMaxSelTok), above it the claim falls back to the run-1 shallow
caps 256/256/64 - which is why big prompts kept run-1 behavior byte for byte once the crossover was found
(src/prefill/prefill.cpp:5477).  The sweep asks the plan's stage-3 question directly: with the per-row wire
cost cut by Q8_K and PIPE, how far up does the crossover actually move?  F4 governs the answer - if the
M4b losses reproduce at every DEEP_TOK on this tuple, the claim tier is at its architectural cap.

Both levers are ON by default under the trial pin (PIN_DEFAULT_ENV, and --runtime pin writes that boot
config): that is the plan's "PIPE default-on behind a trial pin".  The compiled defaults stay OFF, so a
binary from this branch booted WITHOUT the pin behaves byte for byte as the last release does - the
on-set lives in the pin's env and never in the engine's defaults, and s1 keeps the off pair available
as the comparison leg.  PIPE semantics as read here (not run): it resolves the helper attach once, a
bounded 250 ms settle, and "Legacy ON keeps today's behavior byte for byte" (src/prefill/prefill.cpp:3626-3633).

What is true in this branch about the Q8_K wire, read from the source and NOT run here: the engine
picks image_format 2 only with STRATA_EXPERT_HELPER_Q8K set, a peer that advertised kFeatureQ8K and
n_embd % 256 == 0 (src/core/expert_helper_socket.cpp:681); whether a LAYER belongs on the wire is the
helper's check, and a refusal answers with this transport's typed kError while the prompt tier's
same-layer CPU fallback serves the rows (src/core/expert_helper_socket.cpp:674-678).  The arm
therefore boots safe on a pack that does not want the wire, and each leg names the format that
actually landed: the serve line reports prompt_last_image_format (src/prefill/prefill.cpp:6906), and
the helper advertises the bit at tools/mixed_gpu/sidecar/helper_main.cpp:1453.
"""
import argparse
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROD = ROOT / "prod-config-swift15-f16kv-dflash-w4-q4_0-mixed.json"

# The harness plumbing every leg carries, exactly as ab9_mkconfig.py does it: the RPC profile feeds
# the record, STRATA_DBG_PROMPT_HELPER carries the claim spans and the image format the 1d collector
# reads.  Arms stay clean of it; --runtime adds it, so an arm file is the lever and nothing else.
PROFILE_ENV = {"STRATA_RPC_PROFILE": "1", "STRATA_DBG_PROMPT_HELPER": "1"}

LEVERS = {
    "s0": {
        "diff": ("tier OFF: STRATA_PREFILL_HELPER 1->0 (the plan's tier-off reference - the first "
                 "gate reads the retune arms' net against this row, and it is also the row that "
                 "kills the tier's measured -38 tok/s at 80k infill)"),
        "env": {"STRATA_PREFILL_HELPER": "0"},
    },
    "s1": {
        "diff": ("tier on with BOTH stage-3 levers off and DEEP_TOK at its compiled default 2048: PIPE "
                 "written \"0\" (value-aware, so a real off) and the Q8_K key ABSENT - its gate is "
                 "presence-only, so writing \"0\" would have set the wire ON.  Today's tuple: the M4b "
                 "deep-claim loss reproduced as a row, not assumed"),
        "env": {"STRATA_PREFILL_HELPER": "1", "STRATA_PREFILL_HELPER_PIPE": "0"},
    },
    "s2": {
        "diff": ("the Q8_K image alone: STRATA_EXPERT_HELPER_Q8K=1 (image_format 2 - the CPU "
                 "reference's own gate/up activation image, so the helper's grouped Q8_K kernel "
                 "reproduces the reference arithmetic).  Aimed by the 1d verdict: quant is 64.3% of "
                 "the claim span time, and this lever moves the image off the q8_1 staging the "
                 "crossover measured against"),
        "env": {"STRATA_PREFILL_HELPER": "1", "STRATA_PREFILL_HELPER_PIPE": "0",
                "STRATA_EXPERT_HELPER_Q8K": "1"},
    },
    "s3": {
        "diff": ("the M6 async claim lane ALONE: STRATA_PREFILL_HELPER_PIPE=1 (socket2 off the serial "
                 "channel, so a claim for layer N+1 is issued while layer N's compute runs) and the Q8_K "
                 "key ABSENT (presence-only gate - writing \"0\" would have made this PIPE+Q8_K, not PIPE "
                 "alone).  It removes the wire wait the per-row staging pays for, the crossover's other half"),
        "env": {"STRATA_PREFILL_HELPER": "1", "STRATA_PREFILL_HELPER_PIPE": "1"},
    },
    "s4": {
        "diff": ("both stage-3 levers on - PIPE + Q8_K - with DEEP_TOK written at 2048: THIS is the "
                 "trial pin's default boot shape (PIN_DEFAULT_ENV), so the pin is what the gate rows s5/s6 "
                 "later deepen"),
        "env": {"STRATA_PREFILL_HELPER": "1", "STRATA_PREFILL_HELPER_PIPE": "1",
                "STRATA_EXPERT_HELPER_Q8K": "1", "STRATA_PREFILL_HELPER_DEEP_TOK": "2048"},
    },
    "s5": {
        "diff": ("DEEP_TOK 2048 -> 8192 on the pin default (s4): ONE key.  With PIPE + Q8_K cutting the "
                 "staging the crossover was measured against, this is the first step of the sweep that asks "
                 "how far the deep-claim crossover moved up from the measured 2048"),
        "env": {"STRATA_PREFILL_HELPER": "1", "STRATA_PREFILL_HELPER_PIPE": "1",
                "STRATA_EXPERT_HELPER_Q8K": "1", "STRATA_PREFILL_HELPER_DEEP_TOK": "8192"},
    },
    "s6": {
        "diff": ("DEEP_TOK 2048 -> 16384 on the pin default (s4): ONE key, the sweep's top.  16384 is the "
                 "chunk size, so a claim is deep for any chunk this run takes - the ceiling row of the grid "
                 "and the row F4 is read on"),
        "env": {"STRATA_PREFILL_HELPER": "1", "STRATA_PREFILL_HELPER_PIPE": "1",
                "STRATA_EXPERT_HELPER_Q8K": "1", "STRATA_PREFILL_HELPER_DEEP_TOK": "16384"},
    },
}

# The trial pin's default environment: the plan's "Q8_K + PIPE default-on behind a trial pin".  A boot of
# the pin carries both levers with no extra env; the engine's own compiled defaults stay off, so nothing in
# this file changes what a binary from this branch does outside the pin.
PIN_DEFAULT_ENV = {"STRATA_PREFILL_HELPER": "1", "STRATA_PREFILL_HELPER_PIPE": "1",
                   "STRATA_EXPERT_HELPER_Q8K": "1"}


def lever_env(name: str) -> dict:
    """An arm's env delta; the pseudo-arm "pin" is the pin's own default-on environment."""
    return dict(PIN_DEFAULT_ENV) if name == "pin" else dict(LEVERS[name]["env"])


def lever_doc(name: str) -> str:
    return ("the trial pin's default boot shape: PIPE + Q8_K both on (stage 3's pin default)"
            if name == "pin" else LEVERS[name]["diff"])


def arm_config(name: str) -> dict:
    """The live prod config with this arm's env delta only - deep copy by round-trip."""
    cfg = json.loads(PROD.read_text())
    env = lever_env(name)
    cfg.setdefault("env", {}).update(env)
    return {"_ab9_diff": lever_doc(name), "_ab9_stage3": env, **cfg}


def write_arms() -> int:
    for name in LEVERS:
        out = HERE / f"arm-{name}.json"
        out.write_text(json.dumps(arm_config(name), indent=1, sort_keys=True) + "\n")
        print(f"ab9_mkarms3: {out.name} from {PROD.name} env={LEVERS[name]['env']}")
    return 0


def write_runtime(name: str, out_path: str, elog: str) -> int:
    """The bootable runtime config for one arm: the arm's env plus the harness plumbing, the
    harness-owned log (so the collector slices a private file) and the arm tag.  Mirrors
    ab9_mkconfig.py's contract; the prod file itself is never written."""
    cfg = arm_config(name)
    cfg["env"].update(PROFILE_ENV)
    cfg["log"] = elog
    cfg["_ab9_arm"] = name
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=1, sort_keys=True) + "\n")
    print(f"ab9_mkarms3: runtime arm={name} cfg={out} elog={elog} env={ {k: cfg['env'][k] for k in sorted(cfg['env']) if 'HELPER' in k or 'PREFILL' in k} }")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", metavar="ARM", help="write one bootable runtime config instead of the arm files")
    ap.add_argument("--out", help="runtime config path (with --runtime)")
    ap.add_argument("--elog", help="engine log path for this arm's boot (with --runtime)")
    a = ap.parse_args()
    if a.runtime:
        if not (a.out and a.elog):
            ap.error("--runtime needs --out and --elog")
        return write_runtime(a.runtime, a.out, a.elog)
    return write_arms()


if __name__ == "__main__":
    raise SystemExit(main())
