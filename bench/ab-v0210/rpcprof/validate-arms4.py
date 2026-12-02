#!/usr/bin/env python3
"""ab9 stage-4 arm validator: the arm-a*.json set must be the F3 doc's arm set, and each arm must be
exactly the champion tuple plus its declared delta - no more, no less.

Why this file exists next to validate-arms3.py: stage 4 moves ARGS as well as env (the dflash pair
out, the MTP triple in), and two of its arms are boot-expectation arms rather than levers.  So the
checks are:

  (a) JSON parses; the arm is the base config plus the declared delta and nothing else
      (top-level keys, argv flags+values, env keys - each compared exactly);
  (b) value forms: --pipeline-windows exactly "2" where present and ABSENT on a1; --mtp and
      --mtp-draft-vocab present on every arm; STRATA_MTP_STAGE0 present on every arm ("0" is a real
      off: the gate is atoi != 0, generate.cpp:6547, :6671); STRATA_HELPER_PIPELINE_WINDOWS exactly
      "1" where declared and ABSENT otherwise (value-aware: "0" is a real off, and unset is the P0
      kill-switch form); STRATA_CACHE_SPILL present and exactly "0" in EVERY arm (round-6 NICE);
      STRATA_DFLASH_SAMPLED absent; no STRATA_WINDOW_* / STRATA_DFLASH* / STRATA_DF_* residue;
  (c) the tuple the launcher also carries is byte-same as the champion: exe, port (8009), host, gpu
      (0,1), layer_split (30), helper slots (4600), helper timeout (10000), cwd, backend, tokenizer,
      lib_dirs, sampling (temperature 1.0 / top_k 20 / min_p 0 / repetition_penalty 1.0 - the soak
      discipline; a request carrying a repetition penalty decodes serially, generate.cpp:22427);
  (d) every absolute path the arm references exists on disk - EXCEPT the MTP artifact, which the
      in-flight fetch lane has not created yet: that is reported ARTIFACT-PENDING, never FAIL;
  (e) the bootability rules the F3 doc's requirement chain implies (see boot() below), including the
      one the doc's A2 line does not spell out: a detached helper tier must also drop the four relief
      args (generate.cpp:5366-5372, :5389-5393) or the boot exits 2;
  (f) the arm-vs-arm invariants: a0b vs a1 differ only in the windows flag + the coexist env;
      a0b vs a2 only in the helper-tier attachment (the two socket keys + the four relief args);
      a0b vs a0 only in STRATA_MTP_STAGE0; a0b vs p0 only in the coexist env;
      a0b vs a3 only in expert_helper_socket2.

PASS / PASS (ARTIFACT-PENDING) / FAIL per arm; exit non-zero only on a hard fail.  Read-only: the
base config, the arm files and the launcher are never written, no process is touched, nothing boots.

Usage: validate-arms4.py [--verbose]
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "prod-config-champion-20261202-pipe.json"
DRAFT_VOCAB = str(ROOT / "data" / "draft_vocab.bin")

ARMS = ("a0b", "a1", "a2", "a0", "p0", "a3")

# The declared delta per arm, as the generator writes it (a1/p0 keep the key ABSENT, never "0").
WINDOWS = {"a0b": True, "a1": False, "a2": True, "a0": True, "p0": True, "a3": True}
COEXIST = {"a0b": True, "a1": False, "a2": True, "a0": True, "p0": False, "a3": True}
STAGE0 = {"a0b": "1", "a1": "1", "a2": "1", "a0": "0", "p0": "1", "a3": "1"}
SOCKETS = {"a0b": "both", "a1": "both", "a2": "none", "a0": "both", "p0": "both", "a3": "one"}
RELIEF_FLAGS = ("--expert-helper-ram-relief", "--expert-helper-ram-relief-packs")
RELIEF_PAIRS = ("--expert-helper-relief-hot-mib", "--expert-helper-relief-arena-cap-mib")

# the identity the launcher carries: byte-same as the champion, per the F3 doc
IDENTITY = {"port": 8009, "host": "127.0.0.1", "gpu": [0, 1], "layer_split": 30,
            "expert_helper_slots": 4600, "expert_helper_timeout": 10000, "backend": "hip",
            "cwd": "/mnt/srcds/Strata/v0215", "exe": None, "tokenizer": None, "lib_dirs": None,
            "sampling": None, "pack": None, "model_name": None}
# env that must never appear in a stage-4 arm (launcher-scrubbed families and the dead dflash keys)
ENV_FORBIDDEN = ("STRATA_DFLASH_SAMPLED", "STRATA_PW_WITH_BAT")


def canon(args):
    """argv -> {flag: [values...]} (a valueless flag maps to [None])."""
    out, i = {}, 0
    while i < len(args):
        a = args[i]
        if not isinstance(a, str) or not a.startswith("--"):
            raise ValueError(f"stray argv token {a!r} (every token is a flag or a flag's value)")
        if i + 1 < len(args) and isinstance(args[i + 1], str) and not args[i + 1].startswith("--"):
            out.setdefault(a, []).append(args[i + 1])
            i += 2
        else:
            out.setdefault(a, []).append(None)
            i += 1
    return out


def args_delta(base, arm):
    """The flags whose value list differs, with both sides."""
    kb, ka = canon(base), canon(arm)
    return {k: (kb.get(k), ka.get(k)) for k in set(kb) | set(ka) if kb.get(k) != ka.get(k)}


def env_delta(base, arm):
    eb, ea = base.get("env", {}), arm.get("env", {})
    return {k: (eb.get(k), ea.get(k)) for k in set(eb) | set(ea) if eb.get(k) != ea.get(k)}


def expected_args_delta(arm):
    removed = {"--dflash", "--dflash-block"}
    added = {"--mtp", "--mtp-draft-vocab"}
    if WINDOWS[arm]:
        added.add("--pipeline-windows")
    if SOCKETS[arm] == "none":
        removed |= set(RELIEF_FLAGS) | set(RELIEF_PAIRS)
    return removed, added


def expected_env_delta(arm):
    """{key: (base_value, arm_value)}; None means the key is absent on that side."""
    exp = {"STRATA_MTP_STAGE0": (None, STAGE0[arm]), "STRATA_DFLASH_SAMPLED": ("1", None)}
    if COEXIST[arm]:
        exp["STRATA_HELPER_PIPELINE_WINDOWS"] = (None, "1")
    return exp


def is_marker(v):
    return isinstance(v, str) and len(v) > 4 and v.startswith("__") and v.endswith("__")


def check(arm, base, verbose):
    """-> (fails, pendings, boot_lines, expect_line)"""
    bad, pend, boot = [], [], []
    path = HERE / f"arm-{arm}.json"
    if not path.exists():
        return [f"missing {path.name}"], [], [], ""
    try:
        cfg = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        return [f"JSON does not parse: {e}"], [], [], ""

    env, bargs = cfg.get("env", {}), base["args"]
    k = canon(cfg.get("args", []))
    kb = canon(bargs)

    # ---- (a) exactly the declared delta, nothing else -------------------------------------------
    added_keys = set(cfg) - set(base)
    removed_keys = set(base) - set(cfg)
    if added_keys != {"_ab9_diff", "_ab9_stage4"}:
        bad.append(f"(a) unexpected top-level keys {sorted(added_keys - {'_ab9_diff', '_ab9_stage4'})}")
    want_removed_keys = ({"expert_helper_socket", "expert_helper_socket2"} if SOCKETS[arm] == "none"
                         else {"expert_helper_socket2"} if SOCKETS[arm] == "one" else set())
    if removed_keys != want_removed_keys:
        bad.append(f"(a) top-level keys removed {sorted(removed_keys)} != declared {sorted(want_removed_keys)}")

    removed, added = expected_args_delta(arm)
    ad = args_delta(bargs, cfg.get("args", []))
    if set(ad) != removed | added:
        bad.append(f"(a) argv delta {sorted(ad)} != declared {sorted(removed | added)}")
    for flag in removed:
        if flag in k:
            bad.append(f"(a) {flag} still present on {arm} (declared removed)")
    for flag in added:
        if flag not in k:
            bad.append(f"(a) {flag} absent on {arm} (declared added)")

    ed = env_delta(base, cfg)
    exp = expected_env_delta(arm)
    if ed != exp:
        for key in sorted(set(ed) | set(exp)):
            if ed.get(key) != exp.get(key):
                bad.append(f"(a) env {key}: arm {ed.get(key, '<unchanged>')!r} != declared {exp.get(key, '<unchanged>')!r}")
    if env.get("STRATA_CACHE_SPILL") != "0":
        bad.append(f"(b) STRATA_CACHE_SPILL={env.get('STRATA_CACHE_SPILL')!r}; every arm pins it to '0' "
                   f"(at 1 the spill tier soft-offs the feature through the helper-caches case)")

    # ---- (b) value forms ------------------------------------------------------------------------
    pw = k.get("--pipeline-windows")
    if WINDOWS[arm]:
        if pw != ["2"]:
            bad.append(f"(b) --pipeline-windows {pw!r} != ['2']")
    elif pw is not None:
        bad.append(f"(b) a1 must carry NO --pipeline-windows at all (the only bootable off-form), got {pw!r}")
    mtp = k.get("--mtp")
    if not mtp or len(mtp) != 1:
        bad.append(f"(b) --mtp {mtp!r}: exactly one path expected")
    vocab = k.get("--mtp-draft-vocab")
    if vocab != [DRAFT_VOCAB]:
        bad.append(f"(b) --mtp-draft-vocab {vocab!r} != [{DRAFT_VOCAB!r}]")
    if env.get("STRATA_MTP_STAGE0") not in ("0", "1"):
        bad.append(f"(b) STRATA_MTP_STAGE0={env.get('STRATA_MTP_STAGE0')!r} must be '0' or '1' (atoi gate)")
    if COEXIST[arm] and env.get("STRATA_HELPER_PIPELINE_WINDOWS") != "1":
        bad.append(f"(b) STRATA_HELPER_PIPELINE_WINDOWS={env.get('STRATA_HELPER_PIPELINE_WINDOWS')!r} != '1'")
    if not COEXIST[arm] and "STRATA_HELPER_PIPELINE_WINDOWS" in env:
        bad.append("(b) STRATA_HELPER_PIPELINE_WINDOWS must be ABSENT on this arm (unset is the "
                   "kill-switch form; '0' would be a different, untested tuple)")
    for key in ENV_FORBIDDEN:
        if key in env:
            bad.append(f"(b) {key} must not be in a stage-4 arm")
    for key in env:
        if key.startswith(("STRATA_WINDOW_", "STRATA_DFLASH", "STRATA_DF_", "STRATA_DFLASH2_")):
            bad.append(f"(b) launcher-scrubbed env key {key} left in the arm")

    # ---- (c) the launcher-carried identity is the champion's ------------------------------------
    for key, want in IDENTITY.items():
        want = base.get(key) if want is None else want
        if cfg.get(key) != want:
            bad.append(f"(c) {key} {cfg.get(key)!r} != champion {want!r}")
    s = cfg.get("sampling", {})
    if (s.get("repetition_penalty"), s.get("temperature"), s.get("top_k"), s.get("min_p")) != (1.0, 1.0, 20, 0.0):
        bad.append(f"(c) sampling {s!r} is not the soak discipline (temp 1.0 / top_k 20 / min_p 0 / "
                   f"repetition_penalty 1.0 - a repetition penalty decodes serially, generate.cpp:22427)")

    # ---- (d) paths exist; the MTP artifact may not yet ------------------------------------------
    paths = [cfg.get("exe"), cfg.get("tokenizer"), cfg.get("cwd"), cfg.get("log")]
    paths += [p for p in cfg.get("lib_dirs", []) if isinstance(p, str)]
    paths += [v for vals in k.values() for v in vals
              if isinstance(v, str) and v.startswith("/")]
    for p in sorted({p for p in paths if isinstance(p, str)}):
        if not pathlib.Path(p).exists():
            bad.append(f"(d) missing path {p}")
    # the MTP artifact is the ONE path the fetch lane has not created yet: ARTIFACT-PENDING, not FAIL
    if mtp and mtp[0]:
        v = mtp[0]
        if not is_marker(v) and not v.startswith("/"):
            bad.append(f"(d) --mtp {v!r} is not an absolute path")
        elif not pathlib.Path(v).exists():
            pend.append(f"--mtp {v} (the fetch lane has not created it; "
                        f"mtp-layer-fetch-record-2026-12-02.md names the real path)")

    # ---- (e) bootability ------------------------------------------------------------------------
    if "--dflash" in k or "--dflash-block" in k:
        bad.append("(e) --dflash survived: dflash + a layer split soft-offs --pipeline-windows (generate.cpp:6535-6536)")
    if k.get("--spec") != ["5"]:
        bad.append(f"(e) --spec {k.get('--spec')!r}: windows>=2 needs --spec >= 2")
    if k.get("--batch") is not None:
        bad.append("(e) --batch is excluded beside the helper and beside windows (generate.cpp:5322)")
    if k.get("--peer-device") is not None:
        bad.append("(e) --peer-device is excluded with the helper")
    if cfg.get("layer_split") != 30 or cfg.get("gpu") != [0, 1]:
        bad.append("(e) stages exist only under a layer split on two GPUs (generate.cpp:4671, 6525-6527)")
    helper = "expert_helper_socket" in cfg
    if SOCKETS[arm] == "both":
        if not helper or "expert_helper_socket2" not in cfg:
            bad.append("(e) both socket keys expected")
        elif cfg["expert_helper_socket"] == cfg["expert_helper_socket2"]:
            bad.append("(e) socket2 must differ from socket (generate.cpp:5358)")
    if SOCKETS[arm] == "one" and ("expert_helper_socket2" in cfg or not helper):
        bad.append("(e) a3 must keep socket and drop socket2")
    if SOCKETS[arm] == "none":
        if helper or "expert_helper_socket2" in cfg:
            bad.append("(e) a2 must carry neither socket key")
        for flag in RELIEF_FLAGS + RELIEF_PAIRS:
            if flag in k:
                bad.append(f"(e) a2 keeps {flag} without a socket - the boot exits 2 "
                           f"(generate.cpp:5366-5372 relief, :5389-5393 arena cap)")
    if WINDOWS[arm] and "STRATA_MTP_STAGE0" not in env:
        bad.append("(e) gfx906: the drafter-on-first-card default is gfx12-only (generate.cpp:2950-2956), "
                   "so a windows arm must carry STRATA_MTP_STAGE0 explicitly")
    if WINDOWS[arm] and arm != "a0" and env.get("STRATA_MTP_STAGE0") != "1":
        bad.append("(e) only a0 may run STRATA_MTP_STAGE0=0 (the placement control); this arm must be '1'")

    # the per-arm boot expectation (what the harness must read out of the boot, not assume)
    if WINDOWS[arm] and helper and COEXIST[arm]:
        expect = ("ARMED line + serve line; NOT the serial fallback, NOT the refusal"
                  + ("" if SOCKETS[arm] == "both" else "; PLUS the one-channel WARNING"))
    elif WINDOWS[arm] and helper:
        expect = "exit 2 + the refusal '--pipeline-windows>=2 is excluded (two decode stages, one channel)'"
    elif WINDOWS[arm]:
        expect = "serve line only; NO ARMED line, NO refusal (the tier is not attached)"
    else:
        expect = "no --pipeline-windows line at all; the tuple serves with the drafter off the window path"
    boot.append(f"boot: windows={'2 via --pipeline-windows 2' if WINDOWS[arm] else 'off (flag absent)'} | "
                f"mtp={mtp[0] if mtp else 'MISSING'} | spec={k.get('--spec')} | split={cfg.get('layer_split')} "
                f"on gpu={cfg.get('gpu')} | helper={'2 sockets' if SOCKETS[arm] == 'both' else '1 socket' if SOCKETS[arm] == 'one' else 'not attached'} "
                f"| coexist env={'1' if COEXIST[arm] else 'absent'} | mtp_stage0={env.get('STRATA_MTP_STAGE0')}")
    if verbose:
        boot.append(f"    args: -{sorted(removed)} +{sorted(added)}  env: {sorted(ed)}")
    return bad, pend, boot, expect


def invariant(name, left, right, base, want_args, want_env, want_keys):
    a = json.loads((HERE / f"arm-{left}.json").read_text())
    b = json.loads((HERE / f"arm-{right}.json").read_text())
    ad = args_delta(a["args"], b["args"])
    ed = env_delta(a, b)
    kd = {k: (a.get(k), b.get(k)) for k in set(a) | set(b)
          if not k.startswith("_ab9") and k not in ("env", "args") and a.get(k) != b.get(k)}
    ok = set(ad) == want_args and set(ed) == want_env and set(kd) == want_keys
    detail = (f"argv {sorted(ad)} | env {sorted(ed)} | keys {sorted(kd)}")
    print(f"invariant {name}  {'PASS' if ok else 'FAIL'}  {detail}")
    return ok


def main():
    verbose = "--verbose" in sys.argv
    base = json.loads(BASE.read_text())
    fails = pend_all = 0
    for arm in ARMS:
        bad, pend, boot, expect = check(arm, base, verbose)
        status = "FAIL" if bad else ("PASS (ARTIFACT-PENDING)" if pend else "PASS")
        print(f"arm-{arm}  {status}")
        for line in boot:
            print(f"    {line}")
        print(f"    expect: {expect}")
        for p in pend:
            print(f"    ARTIFACT-PENDING {p}")
        for b in bad:
            print(f"    {b}")
        fails += bool(bad)
        pend_all += bool(pend)

    ok = True
    ok &= invariant("a0b vs a1 = the windows flag + the coexist env",
                    "a0b", "a1", base, {"--pipeline-windows"}, {"STRATA_HELPER_PIPELINE_WINDOWS"}, set())
    ok &= invariant("a0b vs a2 = the helper-tier attachment (2 socket keys + 4 relief args)",
                    "a0b", "a2", base, set(RELIEF_FLAGS) | set(RELIEF_PAIRS), set(),
                    {"expert_helper_socket", "expert_helper_socket2"})
    ok &= invariant("a0b vs a0 = STRATA_MTP_STAGE0 alone",
                    "a0b", "a0", base, set(), {"STRATA_MTP_STAGE0"}, set())
    ok &= invariant("a0b vs p0 = the coexist env alone",
                    "a0b", "p0", base, set(), {"STRATA_HELPER_PIPELINE_WINDOWS"}, set())
    ok &= invariant("a0b vs a3 = expert_helper_socket2 alone",
                    "a0b", "a3", base, set(), set(), {"expert_helper_socket2"})
    fails += (not ok)

    print()
    print("note: the F3 doc's A2 row reads 'A0b minus the expert_helper_socket/_socket2 keys'.  That is")
    print("      not bootable as written - the relief flags require a socket (:5366-5372) and the arena")
    print("      cap requires the relief (:5389-5393) - so a2 drops the four relief args as well, and the")
    print("      invariant above names them.  The socket2-only arm is a3 (the F3 doc's optional sixth).")
    print(f"validate-arms4: {'PASS' if fails == 0 else f'FAIL ({fails})'} "
          f"(base {BASE.name}; {pend_all} artifact-pending arm(s))")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
