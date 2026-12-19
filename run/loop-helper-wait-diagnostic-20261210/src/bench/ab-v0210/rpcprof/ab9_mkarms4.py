#!/usr/bin/env python3
"""Stage-4 (expert-helper x pipeline-windows coexistence) arm generator: derive arm-a*.json from the
LIVE champion tuple.

Authority: bench/fault-va/out/stage4-f3-armset-2026-12-02.md (oracle round 6: SOUND) - the arm set,
the MTP-draft tuple delta, the soak discipline and the per-boot identity lines.  Plan:
bench/fault-va/out/helper-pp-tg-viability-plan-2026-12-01.md, stage 4 (plan:158, 180).

Sibling of ab9_mkarms3.py (stage 3), same contract: the arm files are the TUPLE and nothing else.
They never move the exe, never edit the prod file, and never change a port or a slot count - what
the launcher also carries comes from the base config, never re-invented.  Binary identity is the
pin's job (stage4_makepin.sh), not the arm's: the engine is drafter-agnostic, the config carries the
tuple.

THE TUPLE DELTA, verbatim from the F3 doc, encoded ONCE (mtp_tuple below) and nowhere else:
  remove --dflash <...>/inco-dflash2-q4_0.gguf and --dflash-block 7;
  add --mtp <MTP_RT_DIR>, --mtp-draft-vocab <repo>/data/draft_vocab.bin and --pipeline-windows 2;
  env: +STRATA_MTP_STAGE0=1 (mandatory on gfx906: mtp_first_default_on is gfx12-only, so without it
       the drafter shares the last card with its window and the boot prints the serial-loop note),
       +STRATA_HELPER_PIPELINE_WINDOWS=1 (the value-aware arming - A0b/A2/A0/A3 only),
       -STRATA_DFLASH_SAMPLED.
  STRATA_CACHE_SPILL is PINNED to '0' in every arm (round-6 NICE: at 1 the spill tier sets
  expert_cache_remote[0] before the windows check reads the helper-cache line, so the feature
  soft-offs silently - generate.cpp:4856-4858, 6523, 6537).
Everything else stays byte-same as the champion: trial sockets/slots/timeout come from the window's
boot config (--boot), the KV/prefill/reserve block, --gpu 0,1, --layer-split 30, --spec 5.

The arm set (F3 doc table; roles in ARMS below):

  a0b  MTP tuple + --pipeline-windows 2, helper 2 sockets   the feature, tuned placement. THE F3 NUMBER.
  a1   MTP tuple, NO --pipeline-windows, helper 2 sockets    same tuple, feature off - the only
                                                             bootable off-form. The comparator.
  a2   a0b without the helper tier attached                  windows WITHOUT the helper tier - the
                                                             plan's design target. NOTE: the F3 doc
                                                             says "minus the expert_helper_socket/
                                                             _socket2 keys"; that alone is NOT
                                                             bootable (the relief flags require the
                                                             socket, generate.cpp:5366-5372, and the
                                                             arena cap requires the relief, :5389-5393),
                                                             so the four relief args go too.  See the
                                                             notes file.
  a0   a0b with STRATA_MTP_STAGE0=0                          separates the overlap gain from the
                                                             drafter placement (value-aware: 0 keeps
                                                             the drafter on the last card).
  p0   a0b with the coexist env UNSET                        expect exit 2 with the refusal text -
                                                             the kill-switch proof (boot expectation).
  a3   a0b without --expert-helper-socket2                   one channel: decides the lane report's
                                                             point (5) advisory. Expect the
                                                             one-channel WARNING, not a refusal.
"""
import argparse
import json
import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]                      # bench/ab-v0210/rpcprof -> the tree root
BASE = ROOT / "prod-config-champion-20261202-pipe.json"

# The tree the TRIAL LAUNCHER runs from - not this worktree.  sep-trial-launcher.sh spawns the helper
# on the trial pair it resolves itself: ROOT=${STRATA_PROD_TREE:-/mnt/srcds/Strata}, SOCKET=$ROOT/run/
# trial-spill40.sock, SOCKET2=$ROOT/run/trial-spill40-2.sock (sep-trial-launcher.sh:37, 61-62).  A config
# that names the socket under any other tree cannot connect: the engine reads the path, the helper
# listens where its launcher put it.  Same root and same override the launcher uses.
LAUNCHER_TREE = pathlib.Path(os.environ.get("STRATA_PROD_TREE", "/mnt/srcds/Strata"))

# =============================================================================================
# THE ONE PARAMETER.  The MTP runtime dir the fetch lane creates (tools/mtp_rt.py -> <data>/mtp/rt:
# experts.bin, dense.bin, dense.txt).  Its real path is named by
# bench/fault-va/out/mtp-layer-fetch-record-2026-12-02.md when that lane lands.
# FILL THE LINE BELOW with that path (or pass --mtp-rt-dir) and re-run this generator.
# Nothing here creates, inspects or validates anything under it.
MTP_RT_DIR = "/mnt/srcds/ai/mtp/rt"
# =============================================================================================

DRAFT_VOCAB = ROOT / "data" / "draft_vocab.bin"     # in the repo (415 KB); the P1 fetch is only the MTP block
DFLASH_ARGS = ("--dflash", "/mnt/srcds/dflash2/artifacts/inco-dflash2-q4_0.gguf",
               "--dflash-block", "7")
# The harness plumbing every leg carries, exactly as ab9_mkarms3.py does it: the RPC profile feeds
# the record, STRATA_DBG_PROMPT_HELPER carries the claim spans.  Arms stay clean of it; --runtime
# adds it, so an arm file is the tuple and nothing else.
PROFILE_ENV = {"STRATA_RPC_PROFILE": "1", "STRATA_DBG_PROMPT_HELPER": "1"}

# The relief block that exists to manage the helper's arena.  Without a socket it is refused
# (generate.cpp:5366-5372), and its arena cap is refused without it (:5389-5393), so an arm that
# detaches the tier drops all four - that is what makes "no helper tier attached" bootable.
RELIEF_FLAGS = ("--expert-helper-ram-relief", "--expert-helper-ram-relief-packs")
RELIEF_PAIRS = ("--expert-helper-relief-hot-mib", "--expert-helper-relief-arena-cap-mib")

ARMS = {
    "a0b": {
        "windows": True, "coexist": True, "stage0": "1", "sockets": "both",
        "diff": ("the FEATURE arm: the MTP-draft tuple with --pipeline-windows 2 and the helper's two "
                 "sockets, STRATA_HELPER_PIPELINE_WINDOWS=1 and STRATA_MTP_STAGE0=1 (the drafter on the "
                 "first card). THE F3 NUMBER, read against a1"),
    },
    "a1": {
        "windows": False, "coexist": False, "stage0": "1", "sockets": "both",
        "diff": ("the same tuple with the feature OFF: the --pipeline-windows flag is ABSENT (the only "
                 "bootable off-form - windows>=2 with the helper and no env is the exit-2 refusal) and "
                 "STRATA_HELPER_PIPELINE_WINDOWS is absent. STRATA_MTP_STAGE0=1 stays but is inert "
                 "(mtp_first needs pipeline_windows>=2). The comparator"),
    },
    "a2": {
        "windows": True, "coexist": True, "stage0": "1", "sockets": "none",
        "diff": ("the DESIGN TARGET: a0b with the helper tier NOT ATTACHED (both socket keys gone, and the "
                 "four relief args that require a socket - generate.cpp:5366-5372, :5389-5393). The helper "
                 "PROCESS still runs (the launcher always spawns it; the 3080 keeps its fill) - 'no helper "
                 "tier attached', not 'no helper process'. Expect NO ARMED line and NO refusal"),
    },
    "a0": {
        "windows": True, "coexist": True, "stage0": "0", "sockets": "both",
        "diff": ("the PLACEMENT control: a0b with STRATA_MTP_STAGE0=0 (value-aware, so a real off) - the "
                 "drafter stays on the LAST card and the boot prints the serial-loop note. Separates the "
                 "overlap gain from the drafter placement"),
    },
    "p0": {
        "windows": True, "coexist": False, "stage0": "1", "sockets": "both",
        "diff": ("the KILL-SWITCH proof: a0b with STRATA_HELPER_PIPELINE_WINDOWS UNSET. Expect exit 2 and "
                 "the last release's refusal on stderr - a boot expectation, not a leg"),
    },
    "a3": {
        "windows": True, "coexist": True, "stage0": "1", "sockets": "one",
        "diff": ("the ONE-CHANNEL arm: a0b without --expert-helper-socket2. The armed path prints the "
                 "one-channel WARNING (the prompt tier and the draft lane queue behind two windows) and "
                 "boots - a warning, never a refusal. Decides the lane report's point (5)"),
    },
}


def _drop_flag(args, flag):
    """Remove a valueless flag from an argv list."""
    if flag not in args:
        raise SystemExit(f"ab9_mkarms4: {flag} is not in the base args")
    return [a for a in args if a != flag]


def _drop_pair(args, flag):
    """Remove a flag and its value from an argv list."""
    if flag not in args:
        raise SystemExit(f"ab9_mkarms4: {flag} is not in the base args")
    i = args.index(flag)
    return args[:i] + args[i + 2:]


def mtp_tuple(args, windows):
    """THE F3 DELTA, applied once, in place: the dflash pair out, the MTP pair (+ the windows pair) in."""
    if DFLASH_ARGS[0] not in args:
        raise SystemExit(f"ab9_mkarms4: {BASE.name} has no {DFLASH_ARGS[0]} block")
    i = args.index(DFLASH_ARGS[0])
    if tuple(args[i:i + len(DFLASH_ARGS)]) != DFLASH_ARGS:
        raise SystemExit(f"ab9_mkarms4: {BASE.name}: the --dflash block is not {DFLASH_ARGS}")
    repl = ["--mtp", MTP_RT_DIR, "--mtp-draft-vocab", str(DRAFT_VOCAB)]
    if windows:
        repl += ["--pipeline-windows", "2"]
    return args[:i] + repl + args[i + len(DFLASH_ARGS):]


def arm_config(name: str) -> dict:
    """The live champion config with this arm's tuple delta only - deep copy by round-trip."""
    spec = ARMS[name]
    cfg = json.loads(BASE.read_text())
    cfg["args"] = mtp_tuple(list(cfg["args"]), spec["windows"])
    env = cfg.setdefault("env", {})
    env.pop("STRATA_DFLASH_SAMPLED", None)
    env["STRATA_MTP_STAGE0"] = spec["stage0"]
    if spec["coexist"]:
        env["STRATA_HELPER_PIPELINE_WINDOWS"] = "1"
    else:
        env.pop("STRATA_HELPER_PIPELINE_WINDOWS", None)
    env["STRATA_CACHE_SPILL"] = "0"          # the round-6 NICE: pinned off in every arm

    keys_removed, args_removed = [], []
    if spec["sockets"] == "none":
        for flag in RELIEF_FLAGS:
            cfg["args"] = _drop_flag(cfg["args"], flag)
            args_removed.append(flag)
        for flag in RELIEF_PAIRS:
            cfg["args"] = _drop_pair(cfg["args"], flag)
            args_removed.append(flag)
        for key in ("expert_helper_socket", "expert_helper_socket2"):
            cfg.pop(key, None)
            keys_removed.append(key)
    elif spec["sockets"] == "one":
        cfg.pop("expert_helper_socket2", None)
        keys_removed.append("expert_helper_socket2")

    delta = {
        "args_removed": ["--dflash", "--dflash-block"] + args_removed,
        "args_added": ["--mtp", "--mtp-draft-vocab"] + (["--pipeline-windows"] if spec["windows"] else []),
        "keys_removed": keys_removed,
        "env_added": dict({"STRATA_MTP_STAGE0": spec["stage0"]},
                          **({"STRATA_HELPER_PIPELINE_WINDOWS": "1"} if spec["coexist"] else {})),
        "env_removed": ["STRATA_DFLASH_SAMPLED"],
        "env_pinned": {"STRATA_CACHE_SPILL": "0"},
    }
    return {"_ab9_diff": spec["diff"], "_ab9_stage4": delta, **cfg}


def write_arms() -> int:
    if MTP_RT_DIR.startswith("__"):
        print(f"ab9_mkarms4: WARNING: --mtp carries the placeholder {MTP_RT_DIR!r}; the arms are not "
              f"bootable until MTP_RT_DIR (or --mtp-rt-dir) names the fetch lane's runtime dir")
    for name in ARMS:
        out = HERE / f"arm-{name}.json"
        out.write_text(json.dumps(arm_config(name), indent=1, sort_keys=True) + "\n")
        print(f"ab9_mkarms4: {out.name} from {BASE.name} windows={ARMS[name]['windows']} "
              f"coexist={ARMS[name]['coexist']} stage0={ARMS[name]['stage0']} sockets={ARMS[name]['sockets']}")
    return 0


def write_runtime(name: str, out_path: str, elog: str, pin: str = "", boot: bool = False) -> int:
    """The bootable runtime config for one arm: the arm's tuple plus the harness plumbing, the
    harness-owned log (so the collector slices a private file) and the arm tag.  Mirrors
    ab9_mkarms3.py's contract; the base file itself is never written.

    --boot does what the stage-3 window did to its configs by hand: repoint the exe at the trial pin
    (<pin>/rpcw-hip/strata, the path diag_boot.sh boots and asserts against WANT_SHA) and the two
    helper sockets at the trial pair.  The pin stays under THIS tree (run/stage4-pin, stage-3's
    precedent); the sockets resolve under LAUNCHER_TREE, the main tree the helper's launcher runs
    from.  Without it the arm's own champion identity is kept."""
    cfg = arm_config(name)
    cfg["env"].update(PROFILE_ENV)
    cfg["log"] = elog
    cfg["_ab9_arm"] = name
    if boot:
        pin = pin or str(ROOT / "run" / "stage4-pin")
        cfg["exe"] = f"{pin}/rpcw-hip/strata"
        if "expert_helper_socket" in cfg:
            cfg["expert_helper_socket"] = str(LAUNCHER_TREE / "run" / "trial-spill40.sock")
        if "expert_helper_socket2" in cfg:
            cfg["expert_helper_socket2"] = str(LAUNCHER_TREE / "run" / "trial-spill40-2.sock")
    outp = pathlib.Path(out_path)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(cfg, indent=1, sort_keys=True) + "\n")
    print(f"ab9_mkarms4: runtime arm={name} cfg={outp} elog={elog} boot={boot} "
          f"env={ {k: cfg['env'][k] for k in sorted(cfg['env']) if 'MTP' in k or 'WINDOW' in k or 'CACHE_SPILL' in k} }")
    return 0


def main() -> int:
    global MTP_RT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--mtp-rt-dir", help="override MTP_RT_DIR for this run (the fetch record's path)")
    ap.add_argument("--runtime", metavar="ARM", help="write one bootable runtime config instead of the arm files")
    ap.add_argument("--out", help="runtime config path (with --runtime)")
    ap.add_argument("--elog", help="engine log path for this arm's boot (with --runtime)")
    ap.add_argument("--pin", help="trial pin dir (with --runtime --boot); default run/stage4-pin")
    ap.add_argument("--boot", action="store_true",
                    help="with --runtime: repoint exe at the pin and the sockets at the trial pair")
    a = ap.parse_args()
    if a.mtp_rt_dir:
        MTP_RT_DIR = a.mtp_rt_dir
    if a.runtime:
        if not (a.out and a.elog):
            ap.error("--runtime needs --out and --elog")
        return write_runtime(a.runtime, a.out, a.elog, a.pin or "", a.boot)
    return write_arms()


if __name__ == "__main__":
    raise SystemExit(main())
