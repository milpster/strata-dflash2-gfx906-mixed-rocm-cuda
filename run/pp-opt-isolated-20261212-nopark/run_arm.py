#!/usr/bin/env python3
"""Scope one arm config to the reviewed runner's window boot only.

The reviewed runner has one module-level CONFIG for both the window boot and the
champion restore.  Swapping CONFIG globally would restore the champion with the
arm config, so this adapter sets it only inside prepare_window(); the stop and
restore path keeps the production CONFIG.

It also owns the S/A1 token-ID gate:

  --solo-trace-mirror   the traced S parity boot: selects the project-owned mirror
                        through STRATA_PROD_WORK and sets STRATA_BATCH_TRACE=1.
                        Allowed only with --legs S --no-step5 --no-parity-gate.
  --solo-parity A B C   the three S comparison JSONs (30-30, 32-32, 30-32) that a
                        timed --legs A1 run must present.  preflight rejects
                        before STEP 1 unless each is identical, terminal-id
                        identical, and carries pins matching this A1 leg.
  --screening-a1        one development screening leg: --legs A1 only, passes the
                        harness --diagnostic-replay, and does not require
                        --solo-parity.  It writes screening_a1: true into the run
                        record, so the number is non-evidence, and refuses a
                        profiler environment (STRATA_VERIFY_PROFILE,
                        STRATA_ENGINE_SPANS, STRATA_HELPER_WAIT_TRACE).  A command
                        line decision only; never read from config or environment.
  --isolated-bracket-a1  one timed A1 leg of an A -> B -> A stage bracket: --legs A1
                        only, on a bracket arm (a "bracket" block, no
                        health_precondition), with an explicit --token-log.  It takes
                        no --solo-parity and is never --screening-a1, so the number is
                        not stamped as a screening result.  A command line decision
                        only; never read from config or environment.

And the helper-wait diagnostic replay (never timed, never a parity source):

  --helper-wait-diagnostic STAGE
                        one replay of the A1 request on the v3 probe engine with
                        the shipped helper under the staged nsys shim, with
                        STRATA_HELPER_WAIT_TRACE scoped to that window boot.  It
                        takes no --legs, no --solo-parity and no
                        --solo-trace-mirror, and forces one repeat.
  --helper-wait-capture  optional NVIDIA capture around the decode window, through
                        the staged D_capture_sequence.sh.  It takes no value: the
                        capture always lands in <report>/capture under the
                        evidence report, never in the staging tree.  Without the
                        switch the probe-only replay is the same path with the
                        capture off.
  --verify-profile      with --helper-wait-diagnostic only: pass
                        STRATA_VERIFY_PROFILE=1 (per-stage verify stamps,
                        verify.cpp:1211) and STRATA_ENGINE_SPANS=1 (the engine's
                        infill spans, prefill.cpp:3769) to the window boot and
                        record the effective values in the manifest's audit_env.
                        A profiled boot is perturbed diagnostic evidence, never
                        clean timing or parity.

Every non-window boot strips STRATA_PROD_WORK, STRATA_BATCH_TRACE,
STRATA_DISK_BEST_TRACE, PYTHONDONTWRITEBYTECODE, PYTHONPYCACHEPREFIX and
STRATA_HELPER_WAIT_TRACE; preflight refuses if the invoking environment carries
any of them, so an operator-selected production WORK or a diagnostic variable can
never be silently replaced or ride into a restore.

Usage:
  run_arm.py <arm-config.json> --execute --out <dir> --window-bin <pins> \
      --window-sha <sha> --legs <legs> [--no-step5] [--no-parity-gate] \
      [--solo-trace-mirror [--mirror-root DIR]] \
      [--solo-parity COMP30 COMP32 COMPCROSS]
  run_arm.py <split-30.json> --execute --out <dir> --window-bin <stage>/bin \
      --window-sha 5eea5359... --helper-wait-diagnostic <stage> \
      [--helper-wait-capture]

This is a config-scope adapter, not a new harness.
"""
import importlib.util
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import read_solo_trace
import solo_trace_selector as solo

# Detached round root: the runner and packet resolve to THIS directory so edits
# to the local copies never leak back into the shared convwindow bench or the
# loop-speed-readahead packet.
PACKET = Path(__file__).resolve().parent
RUNNER = PACKET / "run_phase0_window.py"
PINS_FILE = PACKET / "PINS.json"
EVIDENCE = PACKET / "evidence"
LAUNCHER = Path("/mnt/srcds/Strata/launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh")
SERVE_SERVER = Path("/mnt/srcds/Strata/run/port0218-server/serve/server.py")
SESS_TOKEN_COMPARE = Path("/mnt/srcds/Strata/tools/sess_token_compare.py")

DIAG_TRACE = "STRATA_HELPER_WAIT_TRACE"
# The five variables the solo selector already scopes, plus the diagnostic trace.
DIAG_VARS = solo.SCOPED_VARS + (DIAG_TRACE,)
# A diagnostic window boot carries the helper-wait trace and the runner's
# disk-best trace; the other scoped variables must still be absent.
DIAG_BAD_EXTRA = ("STRATA_PROD_WORK", "STRATA_BATCH_TRACE",
                  "PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")
# The profiled diagnostic boot's switches: per-stage verify stamps
# (verify.cpp:1211 reads STRATA_VERIFY_PROFILE) and the engine's own infill
# spans (prefill.cpp:3769 reads STRATA_ENGINE_SPANS).  Both are opt-in and
# diagnostic only; a clean leg, a parity boot and the restore never carry them.
PROFILE_VARS = ("STRATA_VERIFY_PROFILE", "STRATA_ENGINE_SPANS")

PROBE_ENGINE_SHA = "5eea5359d97b27b825a4d0cfd7b92a8c220b7c4229ebe368be22c3098eafa6d5"
DIAG_HELPER_SHA = "bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b"
DIAG_ADAPTER_SHA = "021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602"
DIAG_REQUEST_SHA = "1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581"
DIAG_PROMPT_TOKENS = 154734
DIAG_COMPLETION_TOKENS = 617

RESTORE_ENGINE_SHA = "54af717a24a0353758252c25ff43c5555fff05c26062f84daae73875f8cd8126"
RESTORE_CONFIG = Path("/mnt/srcds/Strata/prod-config-20261210-elide-devbuf.json")
RESTORE_CONFIG_SHA = "692deb815c5dd86ffdf4bc32ed959d116539eeee9c6f868056a8783eada4f7d3"
RESTORE_STATE = Path("/mnt/srcds/Strata/run/prod-swift15-f16kv-mixed-supervisor.json")

NSYS = Path("/usr/local/cuda/bin/nsys")
NSYS_VERSION_PREFIX = "NVIDIA Nsight Systems version "
# Display fallback only; the enforced pin is PINS.json nsys.version, the bare build.
NSYS_VERSION = "2025.5.2.266-255236693005v0"
NSYS_SESSION = "strata-helper-hw"

# The staged controller's own waits are bounded (1800 s boot, 900 s decode).  The
# adapter never waits after the leg has ended: after the leg it gives the
# controller a short stated grace to stop and export, then terminates it.
CAPTURE_GRACE_S = 120

# E's engine-log pass runs on every diagnostic path, bounded like the controller.
SUMMARY_TIMEOUT_S = 600

# A failed capture ends the nsys session it may have started.  --kill=none never
# signals a process, so this call raises no identity question.
NSYS_SHUTDOWN_TIMEOUT_S = 120

# A never-timed replay carries this marker so no reader can count it as a leg.
DIAG_MARKER = "diagnostic.json"

# 20 GiB floor + the park of the newest production sessions (summed at
# preflight from the production config's conversation cache) + 6.6 GiB for the
# window cache and the record's capture copy on an A1 leg + a capture reserve.
# The capture size has never been measured; 8 GiB is a conservative constant.
DISK_FLOOR_GIB = 20.0
COPY_TERM_GIB = 6.6
CAPTURE_RESERVE_GIB = 8.0


ARM_CONFIG = None
# Per-arm engine env overrides from --arm-env KEY=VAL / --arm-env-file JSON.
# Merged into the derived window config's env only; refused if they name a
# profiler or diagnostic switch, so a speed leg never carries one.
ARM_ENV: dict[str, str] = {}


def free_gib() -> float:
    st = os.statvfs(rb.ROOT)
    return st.f_bavail * st.f_frsize / (1 << 30)


def conversation_cache_dir(config: Path) -> Path | None:
    try:
        cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    args = [str(a) for a in cfg.get("args") or []]
    value = next((args[i + 1] for i, a in enumerate(args)
                  if a == "--conversation-cache-dir" and i + 1 < len(args)), None)
    return Path(value) if value else None


def disk_budget() -> dict:
    cache = conversation_cache_dir(RESTORE_CONFIG)
    if cache is None:
        raise read_solo_trace.GateError(
            f"{RESTORE_CONFIG} names no --conversation-cache-dir; the park term cannot be read")
    if not cache.is_dir():
        raise read_solo_trace.GateError(f"the production conversation cache is missing: {cache}")
    try:
        park, count, drift = rb.park_term(cache)
    except rb.MeasurementError as e:
        raise read_solo_trace.GateError(str(e)) from None
    need = DISK_FLOOR_GIB + park + drift + COPY_TERM_GIB + CAPTURE_RESERVE_GIB
    return {"free_gib": round(free_gib(), 2), "floor_gib": DISK_FLOOR_GIB,
            "park_gib": round(park, 2), "park_files": count, "park_dir": str(cache),
            "copy_drift_gib": round(drift, 2),
            "copy_gib": COPY_TERM_GIB, "capture_gib": CAPTURE_RESERVE_GIB,
            "need_gib": round(need, 2)}


def require_disk_budget() -> dict:
    b = disk_budget()
    if b["free_gib"] < b["need_gib"]:
        raise read_solo_trace.GateError(
            f"free space {b['free_gib']:.1f} GiB is below the diagnostic budget: "
            f"{b['floor_gib']:.0f} GiB floor + park {b['park_gib']:.2f} GiB "
            f"({b['park_files']} newest .sess in {b['park_dir']}) + copy drift "
            f"{b['copy_drift_gib']:.2f} GiB (largest counted) + "
            f"{b['copy_gib']:.1f} GiB copy term + {b['capture_gib']:.1f} GiB capture "
            f"reserve (conservative and unmeasured, nsys-rep plus sqlite) = "
            f"{b['need_gib']:.2f} GiB")
    return b


# The engine emits one plan-audit line per stage at graph construction:
# verify: loop plan audit ok: stage [lb,le) visits N passes {p,...} steps N
#   gdn ord0 X base Y alloc Z qsa ord0 X base Y alloc Z
# Any other "verify: loop plan ..." line is the abort text from the same function.
LOOP_PLAN_PREFIX = "verify: loop plan "
LOOP_PLAN_AUDIT_RE = re.compile(
    r"^verify: loop plan audit ok: stage \[(\d+),(\d+)\) visits (\d+) "
    r"passes \{([0-9,]+)\} steps (\d+) "
    r"gdn ord0 (-?\d+) base (-?\d+) alloc (-?\d+) "
    r"qsa ord0 (-?\d+) base (-?\d+) alloc (-?\d+)$")


GGUF_SCALARS = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                 10: 8, 11: 8, 12: 8}
GGUF_FORMATS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
                6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _gguf_string(fh, path: Path) -> str:
    size, = struct.unpack("<Q", fh.read(8))
    return fh.read(size).decode("utf-8", "replace")


def _gguf_value(fh, vtype: int, path: Path):
    """Read one GGUF metadata value, discarding arrays the audit does not use."""
    if vtype == 8:
        return _gguf_string(fh, path)
    if vtype == 9:
        elem, = struct.unpack("<I", fh.read(4))
        count, = struct.unpack("<Q", fh.read(8))
        if elem == 9:
            raise read_solo_trace.GateError(
                f"{path}: nested GGUF arrays are not supported")
        if elem == 8:
            for _ in range(count):
                _gguf_string(fh, path)
            return None
        if elem not in GGUF_SCALARS:
            raise read_solo_trace.GateError(
                f"{path}: unknown GGUF array element type {elem}")
        fh.read(GGUF_SCALARS[elem] * count)
        return None
    if vtype not in GGUF_FORMATS:
        raise read_solo_trace.GateError(f"{path}: unknown GGUF value type {vtype}")
    return struct.unpack(GGUF_FORMATS[vtype], fh.read(GGUF_SCALARS[vtype]))[0]


def gguf_metadata(path: Path, keys, optional=()) -> dict:
    """Read named metadata values from a GGUF header without loading tensors.

    The engine reads its geometry from the metadata shard of ``--native``
    (``GgufFile model_gguf(o.native_shards.front())``; generate.cpp:5493-5495 in
    /mnt/srcds/Strata and /mnt/srcds/Strata-wt-convwindow, :5626 in
    /mnt/srcds/Strata-wt-looped), so the audit check reads the same shard instead
    of carrying a copied constant.  Keys in ``optional`` may be absent.
    """
    wanted = set(keys)
    required = wanted - set(optional)
    found = {}
    try:
        with open(path, "rb") as fh:
            if fh.read(4) != b"GGUF":
                raise read_solo_trace.GateError(f"{path} is not a GGUF file")
            version, = struct.unpack("<I", fh.read(4))
            if version != 3:
                raise read_solo_trace.GateError(
                    f"{path} is GGUF v{version}; this check reads v3")
            struct.unpack("<Q", fh.read(8))  # tensor count
            kv_count, = struct.unpack("<Q", fh.read(8))
            for _ in range(kv_count):
                key = _gguf_string(fh, path)
                vtype, = struct.unpack("<I", fh.read(4))
                value = _gguf_value(fh, vtype, path)
                if key in wanted:
                    found[key] = value
                    if wanted <= set(found):
                        break
    except (OSError, struct.error) as e:
        raise read_solo_trace.GateError(
            f"cannot read the GGUF metadata of {path}: {e}") from None
    missing = required - set(found)
    if missing:
        raise read_solo_trace.GateError(
            f"{path} has no {', '.join(sorted(missing))} metadata")
    return found


GGUF_SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def _flag_values(args, flag):
    return [args[i + 1] for i, a in enumerate(args)
            if a == flag and i + 1 < len(args)]


def _metadata_shard(path: Path) -> Path:
    """The shard the engine opens for geometry: gguf_split_paths(path)[0].

    gguf_split_paths returns the metadata shard, ``00001``, first
    (gguf_split.hpp:19-23, the comment and the definition, the same in every
    tree); the engine opens it at generate.cpp:5493-5495 in /mnt/srcds/Strata
    and /mnt/srcds/Strata-wt-convwindow, :5626 in /mnt/srcds/Strata-wt-looped.
    """
    if path.is_dir():
        raise read_solo_trace.GateError(
            f"--native {path} is a directory; the engine opens a GGUF shard")
    match = GGUF_SPLIT_RE.search(path.name)
    if match is None:
        return path
    first, total = int(match.group(1)), int(match.group(2))
    if total < 1 or first < 1 or first > total:
        return path
    shard = path.with_name(
        path.name[:match.start(1)] + "00001" + path.name[match.end(1):])
    if not shard.is_file():
        raise read_solo_trace.GateError(f"the metadata shard is missing: {shard}")
    return shard


def _gguf_geometry(path: Path) -> dict:
    arch = gguf_metadata(path, {"general.architecture"})["general.architecture"]
    block_key = f"{arch}.block_count"
    nextn_key = f"{arch}.nextn_predict_layers"
    meta = gguf_metadata(path, {block_key, nextn_key}, optional={nextn_key})
    block = meta[block_key]
    if not isinstance(block, int) or block < 2:
        raise read_solo_trace.GateError(
            f"{path} names {block_key} {block!r}, not a layer count")
    # The engine reads nextn_predict_layers only for qwen35moe
    # (family_layout.hpp:63-67) and then subtracts n_mtp_layers, default 0
    # (family_layout.hpp:73, geometry.hpp:60).  Every other family ignores the
    # key, including qwen4exp: read_geometry (gguf_reader.hpp:677) reads block_count
    # from its keys[] list (gguf_reader.hpp:707-728, the same in every tree) and
    # never reads a nextn key.  So the raw block_count is the layer count there even
    # when the file carries nextn_predict_layers.
    mtp = 0
    if arch == "qwen35moe":
        nextn = meta.get(nextn_key, 0)
        if not isinstance(nextn, int) or nextn < 0:
            raise read_solo_trace.GateError(
                f"{path} names {nextn_key} {nextn!r}, not an MTP layer count")
        mtp = nextn
    if block - mtp < 2:
        raise read_solo_trace.GateError(
            f"{path}: {block_key} {block} minus {nextn_key} {mtp} is not a layer count")
    return {"path": path, "arch": arch, "block_count": block, "nextn": mtp,
            "layers": block - mtp}


def model_layer_count(config: Path) -> int:
    """The model's trunk layer count, from the metadata shard the engine reads.

    The engine sets ``o.native_shards = gguf_split_paths(--native)``
    (generate.cpp:4932 in /mnt/srcds/Strata and /mnt/srcds/Strata-wt-convwindow,
    :5025 in /mnt/srcds/Strata-wt-looped) and opens the first, metadata shard
    for geometry (generate.cpp:5493-5495 in the first two trees, :5626 in
    /mnt/srcds/Strata-wt-looped); gguf_split_paths returns ``00001`` first
    (gguf_split.hpp:19-23, the comment and the definition, the same in every
    tree).  It reads ``n_layers = block_count - n_mtp_layers``
    (family_layout.hpp:73), but fills n_mtp_layers from nextn_predict_layers
    only for qwen35moe (family_layout.hpp:63-67); every other family keeps the
    default 0 (geometry.hpp:60), so their layer count is the raw block_count
    even when the file carries the key.  If --native-dense-gguf names a
    different metadata shard, both must agree; a disagreement refuses rather
    than silently preferring one file.

    The staged split-30 file is qwen4exp with block_count 48 and no
    nextn_predict_layers, so today this is 48.  A qwen35moe pack subtracts its
    in-file MTP block; a qwen4exp file that carries nextn_predict_layers is
    still block_count, because the engine ignores that key for the family.
    """
    cfg = read_solo_trace._read_json(config)
    args = [str(a) for a in cfg.get("args") or []]
    native = _flag_values(args, "--native")
    if not native:
        raise read_solo_trace.GateError(
            f"{config} names no --native; the engine reads its geometry from that shard")
    shard = _metadata_shard(Path(native[0]))
    if not shard.is_file():
        raise read_solo_trace.GateError(f"the --native metadata shard is missing: {shard}")
    primary = _gguf_geometry(shard)
    dense = _flag_values(args, "--native-dense-gguf")
    if dense:
        dense_shard = _metadata_shard(Path(dense[0]))
        if not dense_shard.is_file():
            raise read_solo_trace.GateError(
                f"the --native-dense-gguf metadata shard is missing: {dense_shard}")
        other = _gguf_geometry(dense_shard)
        if (other["block_count"], other["nextn"]) != (primary["block_count"], primary["nextn"]):
            raise read_solo_trace.GateError(
                f"{config}: --native {shard} says block_count {primary['block_count']} "
                f"nextn {primary['nextn']}, but --native-dense-gguf {dense_shard} says "
                f"block_count {other['block_count']} nextn {other['nextn']}; the engine "
                "reads --native, and the flags must agree")
    return primary["layers"]


def expected_stages(split: int, layers: int) -> list:
    """The only stage set a layer split produces: [0,split) and [split,layers)."""
    if not isinstance(layers, int) or layers < 2:
        raise read_solo_trace.GateError(f"model layer count {layers!r} is not usable")
    if not isinstance(split, int) or not 0 < split < layers:
        raise read_solo_trace.GateError(
            f"layer split {split!r} is not between 0 and the model's {layers} layers")
    return [(0, split), (split, layers)]


def parse_loop_plan_audit(text: str, split: int, layers: int | None = None) -> list:
    """Parse the engine's full plan-audit record, per layer split.

    The emitter prints one audit line per verify-graph build, so the same stage
    range legitimately repeats.  Repeats are accepted only when every parsed
    field agrees; a range that repeats with different content is refused.  When
    the model's layer count is known, the stage set must be exactly
    [0,split) and [split,layers), covering every layer once with no gap or
    overlap; a single stage or any other bound is refused with both sets named.
    """
    expected = expected_stages(split, layers) if layers is not None else None
    if not isinstance(split, int) or split <= 0:
        raise read_solo_trace.GateError(
            f"layer split {split!r} is not a positive layer count")
    rows = []
    for line in text.splitlines():
        if not line.startswith(LOOP_PLAN_PREFIX):
            continue
        match = LOOP_PLAN_AUDIT_RE.match(line)
        if match is None:
            raise read_solo_trace.GateError(
                f"loop plan audit emitted a non-ok line: {line!r}")
        lb, le, visits, pass_text, steps, go, gb, ga, qo, qb, qa = match.groups()
        lb, le, visits, steps, go, gb, ga, qo, qb, qa = map(
            int, (lb, le, visits, steps, go, gb, ga, qo, qb, qa))
        passes = [int(p) for p in pass_text.split(",")]
        problems = []
        if not 0 <= lb < le:
            problems.append(f"stage [{lb},{le}) is not a forward range")
        if visits < 1:
            problems.append(f"visits {visits} is not positive")
        if not passes or passes != sorted(set(passes)) or passes[0] < 0:
            problems.append(f"passes {{{pass_text}}} is not a non-empty ordered set")
        if steps < 1:
            problems.append(f"steps {steps} is not positive")
        for label, ord0, base, alloc in (("gdn", go, gb, ga), ("qsa", qo, qb, qa)):
            if ord0 < 0:
                problems.append(f"{label} ord0 {ord0} is negative")
            if alloc < 1 or not 0 <= base <= alloc:
                problems.append(
                    f"{label} base {base} is not within [0, alloc {alloc}]")
        if problems:
            raise read_solo_trace.GateError(
                f"loop plan audit line is malformed: {line!r}: " + "; ".join(problems))
        rows.append({"stage": [lb, le], "visits": visits, "passes": passes,
                     "steps": steps,
                     "gdn": {"ord0": go, "base": gb, "alloc": ga},
                     "qsa": {"ord0": qo, "base": qb, "alloc": qa},
                     "split": split, "line": line})
    if not rows:
        raise read_solo_trace.GateError(
            f"no 'verify: loop plan audit ok' line after the boot offset for split {split}")
    by_stage = {}
    for row in rows:
        stage = tuple(row["stage"])
        seen = by_stage.get(stage)
        if seen is None:
            by_stage[stage] = row
            continue
        differing = [key for key in ("visits", "passes", "steps", "gdn", "qsa")
                     if seen[key] != row[key]]
        if differing:
            raise read_solo_trace.GateError(
                f"loop plan audit stage [{stage[0]},{stage[1]}) repeats with "
                f"different content: {', '.join(differing)}")
    ordered = sorted(by_stage.values(), key=lambda r: r["stage"][0])
    for prev, cur in zip(ordered, ordered[1:]):
        if cur["stage"][0] < prev["stage"][1]:
            raise read_solo_trace.GateError(
                f"loop plan audit stages overlap: {prev['stage']} and {cur['stage']}")
    if expected is not None:
        observed = [tuple(r["stage"]) for r in ordered]
        if observed != expected:
            raise read_solo_trace.GateError(
                f"loop plan audit stages {observed} do not match split {split} of "
                f"{layers} layers: expected {expected}")
    return ordered


def _arg_value(argv, name):
    if name in argv:
        i = argv.index(name)
        return argv[i + 1] if i + 1 < len(argv) else None
    prefix = name + "="
    return next((a.split("=", 1)[1] for a in argv if a.startswith(prefix)), None)


def _has_flag(argv, name):
    return name in argv or any(a.startswith(name + "=") for a in argv)


def _count_flag(argv, name):
    """Times argv carries a flag, counting the bare and =value forms alike."""
    return sum(1 for a in argv if a == name or a.startswith(name + "="))


def _take_arm_env(argv) -> dict[str, str]:
    """Pop the per-arm engine env overrides before the runner parses argv.

    --arm-env KEY=VAL may repeat; --arm-env-file PATH is a JSON object of the
    same pairs (the file is merged first, so a repeated --arm-env wins).  The
    overrides are merged into the derived window config's env only, so the
    restore boot keeps the production config's env untouched.

    A profiler or diagnostic switch is refused here: a clean speed leg must never
    carry STRATA_VERIFY_PROFILE / STRATA_ENGINE_SPANS / STRATA_HELPER_WAIT_TRACE
    (rules: a profiled boot is perturbed, never clean timing).  Refusing at parse
    time stops a typo from silently shipping a profiled "speed" leg.
    """
    merged: dict[str, str] = {}
    file_path = None
    kept: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--arm-env-file":
            if i + 1 >= len(argv) or argv[i + 1].startswith("-"):
                sys.exit("--arm-env-file needs a JSON path")
            file_path = Path(argv[i + 1]).resolve()
            i += 2
            continue
        if a.startswith("--arm-env-file="):
            file_path = Path(a.split("=", 1)[1]).resolve()
            i += 1
            continue
        if a == "--arm-env":
            if i + 1 >= len(argv) or argv[i + 1].startswith("-"):
                sys.exit("--arm-env needs KEY=VALUE")
            pairs = [argv[i + 1]]
            i += 2
            while i < len(argv) and not argv[i].startswith("-"):
                if "=" not in argv[i]:
                    break
                pairs.append(argv[i])
                i += 1
            for p in pairs:
                k, _, v = p.partition("=")
                if not k:
                    sys.exit(f"--arm-env {p!r}: empty KEY")
                merged[k] = v
            continue
        if a.startswith("--arm-env="):
            k, _, v = a.split("=", 1)[1].partition("=")
            if not k:
                sys.exit(f"--arm-env {a!r}: empty KEY")
            merged[k] = v
            i += 1
            continue
        kept.append(a)
        i += 1
    argv[:] = kept
    if file_path is not None:
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            sys.exit(f"--arm-env-file {file_path}: {e}")
        if not isinstance(data, dict):
            sys.exit(f"--arm-env-file {file_path}: a JSON object of KEY=VAL pairs is required")
        merged = {str(k): str(v) for k, v in data.items()} | merged
    refused = sorted(set(merged) & (set(PROFILE_VARS) | {DIAG_TRACE}))
    if refused:
        sys.exit("--arm-env refuses a profiler/diagnostic switch "
                 f"({', '.join(refused)}): a clean speed leg must not carry it")
    return merged


SCREENING_A1 = None


def _take_selector_args(argv):
    """Pop the adapter's own flags before the reviewed runner parses argv.

    The diagnostic mode is the only path that reaches an A1 replay without the
    three passed comparisons.  It is a separate opt-in mode: every clean leg
    (S or A1) still goes through the existing gate below, so a clean A1 can never
    reach the stop without --solo-parity.
    """
    global SCREENING_A1, ARM_ENV
    SCREENING_A1 = None
    ARM_ENV = _take_arm_env(argv)
    # The health precondition is an arm property: the Stage 0 gate carries it, a
    # bracket/speed arm must not (verify_stage_brackets.py rejects that).  It
    # becomes the runner's --health-precondition, and only that gate/determinism
    # leg is allowed to read GPU sysfs instead of carrying --no-gpu-smi.
    health = False
    if ARM_CONFIG is not None and Path(ARM_CONFIG).is_file():
        arm_cfg = read_solo_trace._read_json(ARM_CONFIG)
        if "health_precondition" in arm_cfg:
            if not isinstance(arm_cfg["health_precondition"], bool):
                sys.exit(f"{ARM_CONFIG}: health_precondition must be a JSON bool")
            health = arm_cfg["health_precondition"]
    if health and not _has_flag(argv, "--health-precondition"):
        argv.append("--health-precondition")
    mirror = None
    parity = None
    diag = None
    capture = None
    profile = None
    screening = None
    allow_gpu_smi = False
    if "--screening-a1" in argv:
        argv.remove("--screening-a1")
        screening = True
    if "--allow-gpu-smi" in argv:
        argv.remove("--allow-gpu-smi")
        allow_gpu_smi = True
    isolated = False
    if "--isolated-bracket-a1" in argv:
        argv.remove("--isolated-bracket-a1")
        isolated = True
    # Left in argv: the runner owns the flag and skips forcing the BLAS path.
    allow_blas_override = _has_flag(argv, "--allow-blas-override")
    if "--verify-profile" in argv:
        argv.remove("--verify-profile")
        profile = True
    if "--solo-trace-mirror" in argv:
        argv.remove("--solo-trace-mirror")
        mirror = solo.DEFAULT_MIRROR
    if "--mirror-root" in argv:
        i = argv.index("--mirror-root")
        if i + 1 >= len(argv):
            sys.exit("--mirror-root needs a directory")
        mirror = Path(argv[i + 1]).resolve()
        del argv[i:i + 2]
    if "--solo-parity" in argv:
        i = argv.index("--solo-parity")
        paths = argv[i + 1:i + 4]
        if len(paths) != 3 or any(p.startswith("-") for p in paths):
            sys.exit("--solo-parity needs three comparison JSON paths")
        parity = [Path(p).resolve() for p in paths]
        del argv[i:i + 4]
    if "--helper-wait-capture" in argv:
        i = argv.index("--helper-wait-capture")
        if i + 1 < len(argv) and not argv[i + 1].startswith("-"):
            sys.exit("--helper-wait-capture takes no value; the capture always lands "
                     "in <report>/capture under the evidence report")
        capture = True
        del argv[i]
    if "--helper-wait-diagnostic" in argv:
        i = argv.index("--helper-wait-diagnostic")
        if i + 1 >= len(argv) or argv[i + 1].startswith("-"):
            sys.exit("--helper-wait-diagnostic needs the staging directory")
        diag = Path(argv[i + 1]).resolve()
        del argv[i:i + 2]

    legs = _arg_value(argv, "--legs") or ""
    names = {x.strip() for x in legs.split(",") if x.strip()}
    if diag is not None:
        if screening:
            sys.exit("--screening-a1 is for a timed A1 leg, not --helper-wait-diagnostic")
        if isolated:
            sys.exit("--isolated-bracket-a1 is for a timed A1 leg, not "
                     "--helper-wait-diagnostic")
        if mirror is not None:
            sys.exit("--helper-wait-diagnostic never uses --solo-trace-mirror")
        if parity is not None:
            sys.exit("--helper-wait-diagnostic is not a parity run: no --solo-parity")
        if names:
            sys.exit("--helper-wait-diagnostic replays the A1 request once; it takes no "
                     "--legs (a clean S or A1 leg is a different run)")
        repeat = _arg_value(argv, "--repeat")
        if repeat not in (None, "1"):
            sys.exit("--helper-wait-diagnostic replays the request once; --repeat must be 1")
        argv += ["--legs", "A1"]
        for flag in ("--no-step5", "--no-parity-gate"):
            if flag not in argv:
                argv.append(flag)
        if repeat is None:
            argv += ["--repeat", "1"]
        if not _has_flag(argv, "--window-bin"):
            argv += ["--window-bin", str(diag / "bin")]
        if not _has_flag(argv, "--window-sha"):
            argv += ["--window-sha", PROBE_ENGINE_SHA]
        # The reviewed runner boots a diagnostic's own probe config
        # (exe = --window-bin) only under its --diagnostic-replay flag.  Without
        # it the runner compares the arm config's exe with the probe window and
        # refuses before boot (a diagnostic never boots an arm config).
        if not _has_flag(argv, "--diagnostic-replay"):
            argv.append("--diagnostic-replay")
    else:
        if capture is not None:
            sys.exit("--helper-wait-capture requires --helper-wait-diagnostic")
        if profile is not None:
            sys.exit("--verify-profile requires --helper-wait-diagnostic; a profiled boot "
                     "is diagnostic only (perturbed timing, never clean or parity evidence)")
        if isolated:
            problem = isolated_bracket_a1_problem(argv, names, parity is not None,
                                                  screening, allow_gpu_smi)
            if problem:
                sys.exit(problem)
        if screening:
            if names != {"A1"}:
                sys.exit("--screening-a1 requires --legs A1 (one development screening leg)")
            for flag in ("--no-step5", "--no-parity-gate"):
                if not _has_flag(argv, flag):
                    sys.exit(f"--screening-a1 requires {flag}: a screening run must "
                             "state its shape explicitly")
            if parity is not None:
                sys.exit("--screening-a1 is non-evidence; it takes no --solo-parity")
            leaked = [k for k in PROFILE_VARS + (DIAG_TRACE, "STRATA_VERIFY_TRACE")
                      if k in os.environ]
            if leaked:
                sys.exit("--screening-a1 refuses a profiler environment: unset "
                         f"{', '.join(leaked)}; a screening number must not carry "
                         "profiler perturbation")
            if not _has_flag(argv, "--diagnostic-replay"):
                argv.append("--diagnostic-replay")
        if screening:
            if not _has_flag(argv, "--window-bin"):
                argv += ["--window-bin", str(PACKET / "pins" / "loop-two-pass")]
            if not _has_flag(argv, "--window-sha"):
                argv += ["--window-sha",
                         "188c2852b1651588d929e045e6d0bc6c35bec862fcf30c87f0022cdcf1d63e17"]
        if "A1" in names:
            if mirror is not None:
                sys.exit("--solo-trace-mirror is for the traced S boots; A1 runs without it")
            if parity is None and not screening and not isolated:
                sys.exit("--legs A1 requires --solo-parity with the three comparison JSONs")
        if parity is not None and "A1" not in names:
            sys.exit("--solo-parity is only for --legs A1")
        if mirror is not None:
            if names != {"S"}:
                sys.exit("--solo-trace-mirror is only for a parity boot: --legs S is required")
            for flag in ("--no-step5", "--no-parity-gate"):
                if flag not in argv:
                    sys.exit(f"--solo-trace-mirror requires {flag}")
    # Every run composes the runner argv here, so the isolation switches are set
    # once and cannot depend on the operator remembering them.  A timed leg always
    # skips the rocm-smi/amd-smi reads; --allow-gpu-smi is diagnostic-only.
    if allow_gpu_smi and diag is None:
        sys.exit("--allow-gpu-smi is diagnostic-only and forbidden on a timed leg: "
                 "rocm-smi/amd-smi must not run inside the measured window")
    # A health-precondition (gate/determinism) leg may read GPU sysfs; every other
    # leg keeps the --no-gpu-smi isolation switch on a timed measurement.
    if not allow_gpu_smi and not health and not _has_flag(argv, "--no-gpu-smi"):
        argv.append("--no-gpu-smi")
    if _count_flag(argv, "--token-log") == 0:
        out = _arg_value(argv, "--out")
        if not out:
            sys.exit("run_arm needs --out so the mandatory --token-log can default "
                     "to <out>/tokens.txt inside the run's own output dir")
        argv += ["--token-log", str(Path(out).resolve() / "tokens.txt")]
    token_log_value = _arg_value(argv, "--token-log")
    if not token_log_value or token_log_value.startswith("-"):
        sys.exit("--token-log needs a file path")
    token_log_path = Path(token_log_value).resolve()
    leaked = sorted((set(os.environ) | set(ARM_ENV))
                    & (set(PROFILE_VARS) | {DIAG_TRACE}))
    gpu_reads = allow_gpu_smi or health
    asserts = [
        ("--no-gpu-smi supplied" if not gpu_reads
         else ("--allow-gpu-smi (diagnostic boot)" if allow_gpu_smi
               else "--health-precondition (gate/determinism)"), True),
        ("--token-log supplied exactly once", _count_flag(argv, "--token-log") == 1),
        ("no profiler/diagnostic key in the child env", not leaked),
    ]
    for label, ok in asserts:
        if not ok:
            sys.exit(f"composed argv/env assertion failed: {label}")
        print(f"[run_arm] asserted: {label}", flush=True)
    print(f"[run_arm] --token-log -> {token_log_path}", flush=True)
    if isolated:
        # The runner and the harness take the switch from here.  Only the solo-parity
        # requirement and the one-leg plan minimum are waived for it; --no-gpu-smi,
        # the pins, the engine sha256 and the rocBLAS boot gate above still apply.
        argv.append("--isolated-bracket-a1")
        print("[run_arm] --isolated-bracket-a1: one timed A1 bracket leg; --no-gpu-smi "
              "enforced; the solo-parity marker is not required", flush=True)

    # The engine BLAS is a runtime contract, not a link-time one: the window
    # config must carry the prod custom rocBLAS pair literally.  A caller that
    # names a different value is refused on a timed leg; a diagnostic must opt out.
    if allow_blas_override and diag is None:
        sys.exit("--allow-blas-override is diagnostic-only and forbidden on a timed "
                 "leg: a timed result must load the prod custom rocBLAS 4.1.0")
    blas_conflicts = []
    if ARM_CONFIG is not None and Path(ARM_CONFIG).is_file():
        arm_cfg = read_solo_trace._read_json(ARM_CONFIG)
        arm_env = arm_cfg.get("env") or {}
        if arm_env.get("LD_LIBRARY_PATH") not in (None, rb.CUSTOM_ROCBLAS_LD_LIBRARY_PATH):
            blas_conflicts.append(f"{ARM_CONFIG} env LD_LIBRARY_PATH="
                                  f"{arm_env.get('LD_LIBRARY_PATH')!r}")
        dirs = list(arm_cfg.get("lib_dirs") or [])
        if dirs and dirs != list(rb.CUSTOM_ROCBLAS_LIB_DIRS):
            blas_conflicts.append(f"{ARM_CONFIG} lib_dirs={dirs}")
        stated = [str(k) for k in (arm_cfg.get("env_unset") or [])]
        if stated:
            print(f"[run_arm] asserted: unset {', '.join(stated)}", flush=True)
    arm_ld = ARM_ENV.get("LD_LIBRARY_PATH")
    if arm_ld not in (None, rb.CUSTOM_ROCBLAS_LD_LIBRARY_PATH):
        blas_conflicts.append(f"--arm-env LD_LIBRARY_PATH={arm_ld!r}")
    if blas_conflicts:
        detail = "; ".join(blas_conflicts)
        if diag is None:
            sys.exit("refusing a timed leg: the custom rocBLAS LD_LIBRARY_PATH must "
                     f"be {rb.CUSTOM_ROCBLAS_LD_LIBRARY_PATH} ({detail})")
        if not allow_blas_override:
            sys.exit("custom rocBLAS override without --allow-blas-override "
                     f"({detail}); a diagnostic must opt out explicitly")
    print(f"[run_arm] asserted: LD_LIBRARY_PATH {rb.CUSTOM_ROCBLAS_LD_LIBRARY_PATH}"
          + ("" if not allow_blas_override else " (override allowed: diagnostic)"),
          flush=True)

    SCREENING_A1 = screening
    return mirror, parity, diag, capture, profile


def isolated_bracket_a1_problem(argv, names, has_parity, has_screening,
                                allow_gpu_smi) -> str:
    """The named refusal for an --isolated-bracket-a1 command line, or "" when valid.

    The switch is one timed leg of an A -> B -> A stage bracket, so it must state
    its whole shape on the command line: the A1 leg alone, a bracket arm, and the
    raw "T <id>" log the bracket's token comparison reads.  A screening number, a
    solo-parity run, a GPU read inside the measured window and the health gate are
    different runs and are refused here.
    """
    if has_screening:
        return ("--isolated-bracket-a1 and --screening-a1 are mutually exclusive: a "
                "timed bracket leg must not be stamped as a screening number")
    if has_parity:
        return "--isolated-bracket-a1 and --solo-parity are mutually exclusive"
    # Exactly one --legs: this adapter reads the first value and the runner's
    # argparse keeps the last, so a repeated flag could state two different legs.
    if names != {"A1"} or _count_flag(argv, "--legs") != 1:
        return ("--isolated-bracket-a1 requires --legs A1 exactly once (one timed A1 "
                f"leg); got {sorted(names) or 'no --legs'}")
    if allow_gpu_smi:
        return ("--isolated-bracket-a1 refuses --allow-gpu-smi: a timed bracket leg "
                "runs with --no-gpu-smi, never a rocm-smi/amd-smi read inside the "
                "measured window")
    token_log = _arg_value(argv, "--token-log") or ""
    if _count_flag(argv, "--token-log") != 1 or not token_log.strip() or token_log.startswith("-"):
        return ("--isolated-bracket-a1 requires an explicit --token-log PATH: every "
                "isolated bracket leg must record its raw 'T <id>' parity log")
    if ARM_CONFIG is None or not Path(ARM_CONFIG).is_file():
        return f"--isolated-bracket-a1 requires an existing arm config ({ARM_CONFIG})"
    arm_cfg = read_solo_trace._read_json(ARM_CONFIG)
    if arm_cfg.get("health_precondition"):
        return (f"--isolated-bracket-a1 refuses {ARM_CONFIG}: the arm carries "
                "health_precondition; the health gate is a separate leg that is "
                "never a timed bracket leg")
    bracket = arm_cfg.get("bracket")
    if not isinstance(bracket, dict) or bracket.get("role") not in ("A", "B"):
        return (f"--isolated-bracket-a1 refuses {ARM_CONFIG}: not a bracket arm (no "
                "\"bracket\" block with role A or B)")
    return ""


spec = importlib.util.spec_from_file_location("loop_window_runner", RUNNER)
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)


def nsys_version_line(path: Path) -> str:
    try:
        proc = subprocess.run([str(path), "--version"], capture_output=True, text=True,
                              timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        raise read_solo_trace.GateError(f"cannot run {path} --version: {e}") from None
    lines = (proc.stdout or "").splitlines()
    if proc.returncode != 0 or not lines:
        raise read_solo_trace.GateError(f"{path} --version failed: {proc.stderr[-200:]}")
    return lines[0].strip()


def _children(pid: int, proc_root: Path = Path("/proc")) -> list[int]:
    f = proc_root / str(pid) / "task" / str(pid) / "children"
    try:
        text = f.read_text(encoding="utf-8")
    except OSError:
        return []
    return [int(x) for x in text.split() if x.isdigit()]


def nsys_session_roots(proc_root: Path = Path("/proc"), session: str = NSYS_SESSION) -> list[int]:
    """The nsys launch processes of one recording session.

    The identity is the session the shim creates at boot, never a process name.
    """
    roots = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if f"--session-new={session}" in raw.replace(b"\0", b" ").decode(errors="replace"):
            roots.append(int(entry.name))
    return sorted(roots)


def tree_from_roots(roots, proc_root: Path = Path("/proc")) -> list[int]:
    """The recorded roots plus every descendant, re-read from children files."""
    seen: set[int] = set()
    stack = list(roots)
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        if not (proc_root / str(pid)).is_dir():
            continue
        seen.add(pid)
        stack.extend(_children(pid, proc_root))
    return sorted(seen)


def proc_start_ticks(pid: int, proc_root: Path = Path("/proc")) -> int | None:
    """Field 22 of /proc/<pid>/stat: the process start time in clock ticks.

    A pid is not an identity.  A recycled pid has a different start time, so a
    recorded pid is only signalled while the current start time still matches.
    """
    try:
        raw = (Path(proc_root) / str(pid) / "stat").read_text(encoding="utf-8")
        return int(raw.rsplit(") ", 1)[1].split()[19])
    except (OSError, IndexError, ValueError):
        return None


def _same_process(rec, start_of) -> bool:
    """The pid is still the process that was recorded: both starts must exist.

    An unreadable start time is never a match, so a record whose identity could
    not be read is skipped instead of being signalled.
    """
    start = rec.get("start")
    return start is not None and start_of(rec["pid"]) == start


def signal_tree_verified(records, kill=os.kill, alive=None, sleep=time.sleep,
                         term=signal.SIGTERM, start_of=None, proc_root=Path("/proc")):
    """TERM a recorded tree, then KILL survivors, re-checking identity each time.

    Every record names the pid and the start time read when the tree was
    recorded.  A pid that is gone, or whose start time changed, is skipped and
    never signalled, so the teardown net cannot hit a recycled pid.
    """
    start_of = start_of or (lambda pid: proc_start_ticks(pid, proc_root))
    if alive is None:
        def alive(rec):
            return _same_process(rec, start_of)

    def verified(rec):
        return _same_process(rec, start_of)

    for rec in records:
        if not verified(rec):
            continue
        try:
            kill(rec["pid"], term)
        except ProcessLookupError:
            pass
    deadline = time.time() + 15
    while time.time() < deadline and any(alive(r) for r in records):
        sleep(0.2)
    survivors = [r["pid"] for r in records if alive(r)]
    for pid in survivors:
        rec = next(r for r in records if r["pid"] == pid)
        if not verified(rec):
            continue
        try:
            kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return survivors


def restore_pin_errors(engine_sha, helper_sha, config_sha, env) -> list[str]:
    """The post-restore assertions, as a pure check for the offline tests."""
    errors = []
    if engine_sha != RESTORE_ENGINE_SHA:
        errors.append(f"restore engine sha {engine_sha} != {RESTORE_ENGINE_SHA}")
    if helper_sha != DIAG_HELPER_SHA:
        errors.append(f"restore helper sha {helper_sha} != {DIAG_HELPER_SHA}")
    if config_sha != RESTORE_CONFIG_SHA:
        errors.append(f"restore config sha {config_sha} != {RESTORE_CONFIG_SHA}")
    leaked = [k for k in DIAG_VARS + PROFILE_VARS if k in env]
    if leaked:
        errors.append(f"restore engine environ carries {', '.join(leaked)}")
    return errors


def required_pin_files(stage: Path | None = None) -> dict:
    """Every file this run loads or executes, keyed by its PINS.json entry name.

    The capture controller and the summarizer run only on the diagnostic path, so
    they are required only when a stage is named; a clean leg never executes them.
    """
    runner = Path(rb.__file__).resolve()
    files = {
        "launcher": LAUNCHER,
        "server": SERVE_SERVER,
        "run_arm": Path(__file__).resolve(),
        "run_phase0_window": runner,
        "phase0_window": Path(rb.HARNESS).resolve(),
        "read_solo_trace": Path(read_solo_trace.__file__).resolve(),
        "solo_trace_selector": Path(solo.__file__).resolve(),
        "selftest_safety": runner.parent / "selftest_safety.py",
        "sess_token_compare": SESS_TOKEN_COMPARE,
    }
    if stage is not None:
        files["capture_controller"] = (stage / "D_capture_sequence.sh").resolve()
        files["capture_summarizer"] = (stage / "E_summarize_capture.py").resolve()
    return files


class ArmRunbook(rb.Runbook):
    mirror = None
    parity = None
    diag = None
    # Per-arm engine env overrides (--arm-env/--arm-env-file), merged into the
    # derived window config's env.  Profiler/diagnostic switches are refused by
    # _take_arm_env, and asserted absent again in prepare_window().
    arm_env: dict = {}
    window_log_start = None
    capture = None
    verify_profile = None
    screening_a1 = None
    diag_audit_env: dict = {}
    diag_report = None
    diag_offset = None
    diag_pins: dict = {}
    diag_disk: dict = {}
    diag_roots: list = []
    diag_tree: list = []
    diag_completion: dict = {}
    diag_nsys_version = None
    capture_proc = None
    capture_result: dict = {}

    def preflight(self):
        leaked = [k for k in DIAG_VARS + PROFILE_VARS if k in os.environ]
        if leaked:
            raise rb.StepError(
                2, f"the invoking environment carries {', '.join(leaked)}; unset them "
                   "before a run (the restore strips them, so the restored server would differ)")
        if self.parity:
            try:
                self._check_solo_parity()
            except read_solo_trace.GateError as e:
                raise rb.StepError(2, str(e)) from None
        if self.diag is not None:
            try:
                self._check_diagnostic()
            except read_solo_trace.GateError as e:
                raise rb.StepError(2, str(e)) from None
        if self.mirror is not None:
            try:
                summary = solo.verify_mirror(self.mirror)
            except solo.MirrorError as e:
                raise rb.StepError(2, f"solo-trace mirror: {e}") from None
            self.say(f"[solo-trace] mirror {summary['mirror']}")
            self.say(f"[solo-trace] {summary['server_sha256']} (served baseline "
                     f"{summary['original_server_sha256']}, +1 btrace line, "
                     f"{summary['files']} files, {summary['bytes']} bytes)")
        try:
            self._check_runner_pin()
            self._check_pins_files()
        except read_solo_trace.GateError as e:
            raise rb.StepError(2, str(e)) from None
        return super().preflight()

    def _check_pins_files(self):
        """Every loaded or executed file is pinned, and every pinned path verifies.

        The required names are fixed in code so a missing pin cannot be papered
        over, and each is compared to the file actually used, after symlink
        resolution.  Any other entry that names a path and a sha256 is checked the
        same way, so a stale pin anywhere refuses.
        """
        pins = read_solo_trace._read_json(PINS_FILE) if PINS_FILE.is_file() else {}
        required = required_pin_files(self.diag)
        for name, path in required.items():
            entry = pins.get(name)
            if not isinstance(entry, dict) or not entry.get("sha256"):
                raise read_solo_trace.GateError(
                    f"{PINS_FILE} has no {name} entry with path and sha256; every "
                    "loaded or executed file must be pinned")
            actual = read_solo_trace._sha256(path)
            if actual != entry["sha256"]:
                raise read_solo_trace.GateError(
                    f"{name} {path} sha256 {actual} != pinned {entry['sha256']}")
        for name, entry in pins.items():
            if not isinstance(entry, dict) or not entry.get("path") \
                    or not entry.get("sha256"):
                continue
            path = Path(entry["path"])
            if not path.is_file():
                raise read_solo_trace.GateError(
                    f"pinned {name} file is missing: {path}")
            actual = read_solo_trace._sha256(path)
            if actual != entry["sha256"]:
                raise read_solo_trace.GateError(
                    f"pinned {name} path {path} sha256 {actual} != {entry['sha256']}")
        self.say(f"[pins] {len(required)} required files and "
                 f"{len(pins)} entries verified")

    def _check_runner_pin(self):
        """Every mode pins the runner file this adapter actually loads.

        RUNNER is loaded by absolute path, so the pin makes the reviewed runner the
        one under test; a different or edited file refuses before anything runs.
        """
        pins = read_solo_trace._read_json(PINS_FILE) if PINS_FILE.is_file() else {}
        entry = pins.get("runner")
        if not isinstance(entry, dict) or not entry.get("sha256"):
            raise read_solo_trace.GateError(
                f"{PINS_FILE} has no runner.sha256; the loaded runner must be pinned")
        loaded = Path(rb.__file__).resolve()
        actual = read_solo_trace._sha256(loaded)
        if actual != entry["sha256"]:
            raise read_solo_trace.GateError(
                f"loaded runner {loaded} sha256 {actual} != pinned runner "
                f"{entry['sha256']}")
        self.say(f"[runner] {loaded} sha256 {actual[:12]} matches the pin")

    def _a1_pins(self) -> dict:
        """The helper and adapter this A1 run will actually boot.

        prepare_window() symlinks <window-bin>/rpcw-cuda/strata-expert-helper to
        the champion helper when it is absent, and the adapter is the arm config's
        --loop-adapter.  Hash what will be used; a missing file fails closed.
        """
        helper = self.window_bin / "rpcw-cuda/strata-expert-helper"
        if not helper.is_file():
            helper = rb.CHAMPION_HELPER
        arm = json.loads(ARM_CONFIG.read_text(encoding="utf-8"))
        args = [str(a) for a in arm.get("args") or []]
        adapter = next((args[i + 1] for i, a in enumerate(args)
                        if a == "--loop-adapter" and i + 1 < len(args)), None)
        if adapter is None:
            raise read_solo_trace.GateError(
                f"{ARM_CONFIG} has no --loop-adapter; the A1 adapter cannot be pinned")
        for label, path in (("helper", helper), ("adapter", adapter)):
            if not Path(path).is_file():
                raise read_solo_trace.GateError(f"the A1 {label} is not an existing file: {path}")
        return {"helper_sha256": read_solo_trace._sha256(Path(helper)),
                "adapter_sha256": read_solo_trace._sha256(Path(adapter))}

    def _check_solo_parity(self):
        arm = json.loads(ARM_CONFIG.read_text(encoding="utf-8"))
        arm_split = arm.get("layer_split")
        own = self._a1_pins()
        pins = read_solo_trace._read_json(PINS_FILE) if PINS_FILE.is_file() else {}
        reader_entry = pins.get("read_solo_trace")
        reader_pin = reader_entry.get("sha256") if isinstance(reader_entry, dict) else None
        if not reader_pin:
            raise read_solo_trace.GateError(
                f"{PINS_FILE} has no read_solo_trace.sha256; a comparison cannot be "
                "proven to come from the pinned reader")
        comps = [(p, read_solo_trace._read_json(p)) for p in self.parity]
        for path, c in comps:
            first, second = c.get("first"), c.get("second")
            if not isinstance(first, list) or not isinstance(second, list):
                raise read_solo_trace.GateError(
                    f"{path}: the comparison carries no first/second token arrays; "
                    "identity cannot be recomputed from a stored boolean or digest")
            if not all(type(i) is int for i in first + second):
                raise read_solo_trace.GateError(
                    f"{path}: the comparison token arrays are not int lists")
            completion = c.get("completion_tokens")
            if not isinstance(completion, int) or completion < 1:
                raise read_solo_trace.GateError(
                    f"{path}: the comparison does not record its completion_tokens")
            if len(first) != len(second) or len(first) != completion:
                raise read_solo_trace.GateError(
                    f"{path}: token arrays have lengths {len(first)} and {len(second)}, "
                    f"not the request's {completion} completion tokens")
            digest = read_solo_trace.comparison_ids_sha256(first, second, completion)
            if c.get("ids_sha256") != digest:
                raise read_solo_trace.GateError(
                    f"{path}: ids digest {c.get('ids_sha256')!r} != recomputed {digest}; "
                    "the stored arrays are not the ids this comparison claims to compare")
            same = first == second
            terminal = first[-1] == second[-1]
            if not terminal:
                raise read_solo_trace.GateError(
                    f"{path}: terminal ids differ: {first[-1]!r} != {second[-1]!r}")
            if c.get("identical") is not same:
                raise read_solo_trace.GateError(
                    f"{path}: stored boolean disagrees with arrays: identical="
                    f"{c.get('identical')!r}, arrays equal={same}")
            if not same:
                raise read_solo_trace.GateError(
                    f"{path}: full token ids are not identical")
            if c.get("terminal_identical") is not terminal:
                raise read_solo_trace.GateError(
                    f"{path}: stored boolean disagrees with arrays: terminal_identical="
                    f"{c.get('terminal_identical')!r}, terminal ids equal={terminal}")
            for key, ids in (("first_terminal", first), ("second_terminal", second)):
                if c.get(key) != ids[-1]:
                    raise read_solo_trace.GateError(
                        f"{path}: stored {key} {c.get(key)!r} disagrees with the "
                        f"array's last id {ids[-1]!r}")
            reader = c.get("reader_sha256")
            if reader != reader_pin:
                raise read_solo_trace.GateError(
                    f"{path}: comparison not produced by the pinned reader: "
                    f"reader_sha256 {reader!r} != pinned {reader_pin}")
            invocation = c.get("reader_invocation")
            if not isinstance(invocation, dict) or \
                    invocation.get("reader_sha256") != reader_pin:
                raise read_solo_trace.GateError(
                    f"{path}: comparison does not name the pinned reader invocation")
            if c.get("reader_invocation_sha256") != \
                    read_solo_trace.invocation_sha256(invocation):
                raise read_solo_trace.GateError(
                    f"{path}: reader invocation digest disagrees with its content")
            for key, ids in (("first", first), ("second", second)):
                record = invocation.get(key) or {}
                if record.get("ids_sha256") != read_solo_trace.ids_sha256(ids):
                    raise read_solo_trace.GateError(
                        f"{path}: {key} invocation does not name the compared ids")
                if record.get("count") != len(ids):
                    raise read_solo_trace.GateError(
                        f"{path}: {key} invocation names {record.get('count')!r} ids, "
                        f"not the compared {len(ids)}")
            cp = c.get("pins") or {}
            if cp.get("complete") is not True:
                raise read_solo_trace.GateError(
                    f"{path}: the comparison does not carry complete engine/helper/adapter "
                    "pin provenance")
        if arm_split not in (30, 32):
            raise read_solo_trace.GateError(
                f"{ARM_CONFIG}: layer_split {arm_split!r} is not a parity split (30 or 32)")
        splits = sorted(tuple(sorted(c["pins"]["splits"])) for _, c in comps)
        if splits != [(30, 30), (30, 32), (32, 32)]:
            raise read_solo_trace.GateError(
                f"--solo-parity must name the three comparisons (30-30, 32-32, 30-32); "
                f"got {splits}")
        for path, c in comps:
            pins = c["pins"]
            if pins["engine_sha256"] != self.window_sha:
                raise read_solo_trace.GateError(
                    f"{path}: engine {pins['engine_sha256']} != this A1 leg's engine "
                    f"{self.window_sha}")
            for key in ("helper_sha256", "adapter_sha256"):
                if pins[key] != own[key]:
                    raise read_solo_trace.GateError(
                        f"{path}: {key} {pins[key]} != this A1 leg's {key} {own[key]}")
        for key in ("helper_sha256", "adapter_sha256"):
            values = {c["pins"][key] for _, c in comps}
            if len(values) != 1:
                raise read_solo_trace.GateError(
                    f"the three comparisons disagree on {key}: {sorted(map(str, values))}")
        if self.execute:
            self._write_solo_parity_marker(comps, reader_pin, own)

    def _write_solo_parity_marker(self, comps, reader_pin, own):
        """Record the recomputed parity proof the harness gate will require.

        The marker embeds the raw arrays, not just the booleans, so the harness can
        recompute identity and terminal equality on its own.
        """
        path = self.out / "solo-parity-ok.json"
        data = {
            "schema": 1,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "mode": "solo-parity",
            "reader_sha256": reader_pin,
            "pins": {"engine_sha256": self.window_sha,
                     "helper_sha256": own["helper_sha256"],
                     "adapter_sha256": own["adapter_sha256"]},
            "splits": [[30, 30], [30, 32], [32, 32]],
            "comparisons": [
                {"path": str(p), "sha256": read_solo_trace._sha256(p),
                 "pins": c["pins"], "reader_sha256": c["reader_sha256"],
                 "ids_sha256": c["ids_sha256"],
                 "reader_invocation": c["reader_invocation"],
                 "reader_invocation_sha256": c["reader_invocation_sha256"],
                 "completion_tokens": c["completion_tokens"],
                 "identical": c["identical"],
                 "terminal_identical": c["terminal_identical"],
                 "first_terminal": c["first_terminal"],
                 "second_terminal": c["second_terminal"],
                 "first": c["first"], "second": c["second"]}
                for p, c in comps],
        }
        self.out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        self.say(f"[solo-parity] marker -> {path} (reader {reader_pin[:12]}, "
                 f"engine {self.window_sha[:12]})")

    # ------------------------------------------------------ helper-wait diagnostic
    def _check_diagnostic(self):
        stage = self.diag
        bin_dir = (stage / "bin").resolve()
        if self.window_bin.resolve() != bin_dir:
            raise read_solo_trace.GateError(
                f"--window-bin {self.window_bin} is not the staged bin {bin_dir}")
        if self.window_sha != PROBE_ENGINE_SHA:
            raise read_solo_trace.GateError(
                f"--window-sha {self.window_sha} != probe engine {PROBE_ENGINE_SHA}")
        engine = bin_dir / "rpcw-hip/strata"
        if not engine.is_file():
            raise read_solo_trace.GateError(f"the probe engine is missing: {engine}")
        if not engine.resolve().is_relative_to(bin_dir):
            raise read_solo_trace.GateError(
                f"the probe engine resolves outside {bin_dir}: {engine.resolve()} "
                "(the runner requires the running exe under --window-bin)")
        engine_sha = read_solo_trace._sha256(engine)
        if engine_sha != PROBE_ENGINE_SHA:
            raise read_solo_trace.GateError(
                f"probe engine sha256 {engine_sha} != {PROBE_ENGINE_SHA}")
        real = stage / "real/rpcw-cuda/strata-expert-helper"
        if not real.is_file():
            raise read_solo_trace.GateError(f"the helper copy is missing: {real}")
        helper_sha = read_solo_trace._sha256(real)
        if helper_sha != DIAG_HELPER_SHA:
            raise read_solo_trace.GateError(
                f"helper copy sha256 {helper_sha} != shipped helper {DIAG_HELPER_SHA}")
        shim = bin_dir / "rpcw-cuda/strata-expert-helper"
        if not shim.is_file() or not os.access(shim, os.X_OK):
            raise read_solo_trace.GateError(f"the nsys shim is missing or not executable: {shim}")
        shim_sha = read_solo_trace._sha256(shim)
        pins = read_solo_trace._read_json(PINS_FILE) if PINS_FILE.is_file() else {}
        pinned_shim = (pins.get("helper_wait_shim") or {}).get("sha256") \
            if isinstance(pins.get("helper_wait_shim"), dict) else None
        if shim_sha == DIAG_HELPER_SHA:
            raise read_solo_trace.GateError(
                "the helper path holds the bare helper copy, not the nsys shim")
        if not pinned_shim:
            raise read_solo_trace.GateError(
                f"{PINS_FILE} carries no helper_wait_shim.sha256; the diagnostic "
                "refuses without the nsys shim pin (clean legs runs do not need it)")
        if shim_sha != pinned_shim:
            raise read_solo_trace.GateError(
                f"nsys shim sha256 {shim_sha} != pinned {pinned_shim}")
        arm = read_solo_trace._read_json(ARM_CONFIG)
        split = arm.get("layer_split")
        if split != 30:
            raise read_solo_trace.GateError(f"{ARM_CONFIG}: layer_split {split!r} != 30")
        args = [str(a) for a in arm.get("args") or []]
        adapter = next((args[i + 1] for i, a in enumerate(args)
                        if a == "--loop-adapter" and i + 1 < len(args)), None)
        if adapter is None:
            raise read_solo_trace.GateError(f"{ARM_CONFIG} has no --loop-adapter")
        if not Path(adapter).is_file():
            raise read_solo_trace.GateError(f"the adapter is missing: {adapter}")
        adapter_sha = read_solo_trace._sha256(Path(adapter))
        if adapter_sha != DIAG_ADAPTER_SHA:
            raise read_solo_trace.GateError(
                f"adapter sha256 {adapter_sha} != fixed-T=2 adapter {DIAG_ADAPTER_SHA}")
        arm_sha = read_solo_trace._sha256(ARM_CONFIG)
        configs = pins.get("configs")
        pinned_config = configs.get("split-30") if isinstance(configs, dict) else None
        if not pinned_config:
            raise read_solo_trace.GateError(
                f"{PINS_FILE} carries no configs.split-30 sha256; the diagnostic "
                "refuses without the arm config pin (the arm config digest cannot "
                "be verified)")
        if arm_sha != pinned_config:
            raise read_solo_trace.GateError(
                f"arm config sha256 {arm_sha} != pinned split-30 {pinned_config}")
        nsys_entry = pins.get("nsys")
        pinned_nsys = nsys_entry.get("version") if isinstance(nsys_entry, dict) else None
        if not pinned_nsys:
            raise read_solo_trace.GateError(
                f"{PINS_FILE} has no nsys.version; the diagnostic pins the installed build")
        line = nsys_version_line(NSYS)
        if not line.startswith(NSYS_VERSION_PREFIX):
            raise read_solo_trace.GateError(
                f"nsys --version printed {line!r}, not a {NSYS_VERSION_PREFIX!r} "
                f"line; pinned build {pinned_nsys!r}")
        build = line[len(NSYS_VERSION_PREFIX):].strip()
        if build != pinned_nsys:
            raise read_solo_trace.GateError(
                f"nsys build {build!r} != pinned {pinned_nsys!r} (line {line!r})")
        self.diag_nsys_version = build
        for name in ("D_capture_sequence.sh", "E_summarize_capture.py"):
            if not (stage / name).is_file():
                raise read_solo_trace.GateError(f"the staged script is missing: {stage / name}")
        if not os.access(stage / "D_capture_sequence.sh", os.X_OK):
            raise read_solo_trace.GateError(f"the capture controller is not executable: {stage}")
        if not (stage / "nsys").is_dir():
            raise read_solo_trace.GateError(f"the staging nsys dir is missing: {stage}/nsys")
        self._check_diagnostic_processes(stage)
        self.diag_disk = require_disk_budget()
        if self.verify_profile:
            self.say("[diag] audit env: "
                     + " ".join(f"{k}=1" for k in PROFILE_VARS)
                     + " (per-stage verify stamps and infill spans; diagnostic only, "
                       "never clean timing or parity)")
        self.say(f"[diag] disk: free {self.diag_disk['free_gib']:.1f} GiB vs need "
                 f"{self.diag_disk['need_gib']:.1f} GiB (20 GiB floor + park "
                 f"{self.diag_disk['park_gib']:.2f} GiB from "
                 f"{self.diag_disk['park_files']} .sess + copy drift "
                 f"{self.diag_disk['copy_drift_gib']:.2f} GiB (largest counted) + "
                 f"copy {COPY_TERM_GIB:.1f} GiB + "
                 f"capture {CAPTURE_RESERVE_GIB:.1f} GiB)")
        if not EVIDENCE.is_dir():
            raise read_solo_trace.GateError(f"the packet evidence dir is missing: {EVIDENCE}")
        self._check_archived_a1()
        if self.execute:
            self.diag_report = EVIDENCE / time.strftime("helper-wait-diagnostic-%Y%m%d-%H%M%S")
            if self.diag_report.exists():
                raise read_solo_trace.GateError(f"report dir already exists: {self.diag_report}")
        self.diag_pins = {
            "probe_engine": {"path": str(engine), "sha256": engine_sha},
            "helper": {"path": str(real), "sha256": helper_sha},
            "shim": {"path": str(shim), "sha256": shim_sha},
            "adapter": {"path": adapter, "sha256": adapter_sha},
            "config": {"path": str(ARM_CONFIG), "sha256": arm_sha},
            "restore": {"engine_sha256": RESTORE_ENGINE_SHA,
                        "helper_sha256": DIAG_HELPER_SHA,
                        "config": str(RESTORE_CONFIG), "config_sha256": RESTORE_CONFIG_SHA},
        }
        self.say(f"[diag] helper-wait diagnostic: probe engine {engine_sha[:12]} "
                 f"helper {helper_sha[:12]} adapter {adapter_sha[:12]} split {split}")
        self.say(f"[diag] nsys {self.diag_nsys_version or NSYS_VERSION} "
                 f"session {NSYS_SESSION}; "
                 f"capture {'on -> ' + str(self.capture) if self.capture else 'off (probe only)'}")
        if not self.execute:
            self.say("[diag] plan: stop, boot the probe engine with the helper under the nsys "
                     "shim, start the capture controller BEFORE the request, replay the A1 "
                     "request once (never timed), stop the decode window, summarize, restore "
                     "and verify")
            self.say(f"[diag] capture step: {stage}/D_capture_sequence.sh --engine-log "
                     f"<engine log> --engine-offset <printed by boot> --out "
                     f"{self.diag_report or '<evidence>/helper-wait-diagnostic-<ts>'}/capture")
            self.say(f"[diag] summary step: {stage}/E_summarize_capture.py --engine-log "
                     f"<engine log> --engine-offset <same> --layer-split 30 --nsys-sqlite "
                     f"<capture>/helper-hw.sqlite")
            self.say(f"[diag] teardown step: sweep the recorded session tree "
                     f"({NSYS_SESSION} launch process and its real helper child)")
            self.say("[diag] no timed-leg step: the A1 request is replayed once and never "
                     "measured; it is not parity evidence")

    def _check_diagnostic_processes(self, stage: Path):
        helpers = rb.pids_matching(("strata-expert-helper",))
        engines = rb.pids_matching(("rpcw-hip/strata",))
        supervisors = rb.pids_matching(("pair_supervisor.py",))
        stage_s = str(stage)
        strays = [pid for pid in helpers + engines
                  if stage_s in " ".join(rb.proc_cmdline(pid))]
        if strays:
            raise read_solo_trace.GateError(
                f"staged helper or engine already running (pids {strays}); stop it first")
        if len(helpers) > 1 or len(engines) > 1 or len(supervisors) > 1:
            raise read_solo_trace.GateError(
                f"leftover processes: helpers={helpers} engines={engines} "
                f"supervisors={supervisors}; stop the extras first")
        sessions = subprocess.run([str(NSYS), "sessions", "list", "-f", "plain"],
                                  capture_output=True, text=True, timeout=60)
        if NSYS_SESSION in (sessions.stdout or ""):
            raise read_solo_trace.GateError(
                f"nsys session {NSYS_SESSION} already exists; shut it down first")

    def _check_archived_a1(self):
        """Read the replay identity from the accepted A1 record named in PINS.json.

        The entry fixes both the absolute path and the file sha, so a changed or
        substituted record is refused before anything is stopped, and the archive
        stays the source of truth rather than a constant that can drift.
        """
        pins = read_solo_trace._read_json(PINS_FILE) if PINS_FILE.is_file() else {}
        entry = pins.get("archived_a1")
        if not isinstance(entry, dict) or not entry.get("path") or not entry.get("sha256"):
            raise read_solo_trace.GateError(
                f"{PINS_FILE} has no archived_a1 entry with path and sha256; the "
                "replay identity must name the accepted A1 record")
        path = Path(entry["path"])
        if not path.is_absolute():
            raise read_solo_trace.GateError(
                f"archived_a1.path is not absolute: {entry['path']!r}")
        if not path.is_file():
            raise read_solo_trace.GateError(
                f"the archived A1 record is missing or not a regular file: {path}")
        actual = read_solo_trace._sha256(path)
        if actual != entry["sha256"]:
            raise read_solo_trace.GateError(
                f"archived A1 record sha256 {actual} != pinned {entry['sha256']} ({path})")
        leg = read_solo_trace._read_json(path)
        missing = [k for k in ("payload_sha256", "prompt_tokens", "completion_tokens")
                   if k not in leg]
        if missing:
            raise read_solo_trace.GateError(
                f"archived A1 record {path} lacks {', '.join(missing)}")
        archived = leg.get("payload_sha256")
        stamp = (leg.get("prompt_tokens"), leg.get("completion_tokens"))
        if archived != DIAG_REQUEST_SHA:
            raise read_solo_trace.GateError(
                f"archived A1 payload {archived!r} != the replay pin {DIAG_REQUEST_SHA}")
        if stamp != (DIAG_PROMPT_TOKENS, DIAG_COMPLETION_TOKENS):
            raise read_solo_trace.GateError(
                f"archived A1 tokens {stamp} != pinned "
                f"{(DIAG_PROMPT_TOKENS, DIAG_COMPLETION_TOKENS)}")
        self.say(f"[diag] archived A1 record {path}: sha256 {actual[:12]}, payload "
                 f"{archived[:12]} match the pins")

    def _ensure_report(self) -> Path:
        """Create the report dir at its first write and mark it as a replay."""
        if self.diag_report is None:
            raise rb.StepError(2, "the diagnostic report dir was never planned")
        if not self.diag_report.exists():
            self.diag_report.mkdir(parents=True)
            (self.diag_report / DIAG_MARKER).write_text(json.dumps({
                "mode": "helper-wait-diagnostic",
                "timed": False,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "stage": str(self.diag),
                "note": "never timed; not a leg and not parity evidence",
            }, indent=1), encoding="utf-8")
        return self.diag_report

    def _write_manifest(self, extra: dict | None = None) -> Path | None:
        if self.diag_report is None:
            return None
        data = {
            "schema": 1,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "mode": "helper-wait-diagnostic",
            "stage": str(self.diag),
            "capture": bool(self.capture),
            "pins": self.diag_pins,
            "request": {"prompt_tokens": DIAG_PROMPT_TOKENS,
                        "completion_tokens": DIAG_COMPLETION_TOKENS,
                        "payload_sha256": DIAG_REQUEST_SHA},
            "nsys": {"version": self.diag_nsys_version or NSYS_VERSION,
                     "session": NSYS_SESSION,
                     "tree_roots": list(self.diag_roots)},
            "disk": dict(self.diag_disk,
                         capture_reserve_source="conservative, unmeasured"),
            "audit_env": dict(self.diag_audit_env),
        }
        if extra:
            data.update(extra)
        path = self._ensure_report() / "manifest.json"
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        self.say(f"[diag] manifest -> {path}")
        return path

    def _record_tree(self):
        self.diag_roots = nsys_session_roots()
        if not self.diag_roots:
            return
        tree = tree_from_roots(self.diag_roots)
        self.diag_tree = [{"pid": pid, "start": proc_start_ticks(pid)}
                          for pid in tree]
        self.say(f"[diag] recorded nsys session tree {tree} "
                 f"(roots {self.diag_roots})")

    def _window_log(self) -> Path:
        """The log of the derived window config the window boot actually uses.

        engine_log() reads the runner's module CONFIG, which is the production
        config outside prepare_window(), so a window boot must take the path from
        the derived config or the capture tails the production log and never sees
        the decode marker.
        """
        cfg = read_solo_trace._read_json(self.window_config())
        log = cfg.get("log")
        if not log:
            raise rb.StepError(4, f"{self.window_config()} names no log file")
        return Path(log)

    def _capture_argv(self) -> list:
        out = self._ensure_report() / "capture"
        return [str(self.diag / "D_capture_sequence.sh"),
                "--engine-log", str(self._window_log()),
                "--engine-offset", str(self.diag_offset or 0),
                "--out", str(out)]

    def _start_capture(self):
        argv = self._capture_argv()
        self.say(f"[diag] capture: {' '.join(argv)}")
        log = open(self.diag_report / "capture-controller.log", "a")
        self.capture_proc = subprocess.Popen(argv, stdout=log, stderr=log,
                                             start_new_session=True)
        self.say(f"[diag] capture controller pid {self.capture_proc.pid}; the request "
                 "is issued only after the controller is watching")

    def _capture_session_exists(self) -> bool:
        """Whether nsys still lists the capture session.

        The controller discards its own shutdown status (D:75), so a successful
        capture can leave the session behind and make the next preflight refuse.
        """
        try:
            done = subprocess.run([str(NSYS), "sessions", "list", "-f", "plain"],
                                  capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as e:
            self.say(f"[diag] cannot list nsys sessions ({e}); teardown left to the operator")
            return False
        return NSYS_SESSION in (done.stdout or "")

    def _shutdown_nsys_session(self) -> dict:
        """End the diagnostic session when it is still listed; never signals.

        Run after every capture outcome: a controller that exits 3, 4 or 5 never
        reaches its own shutdown, and a successful one discards its shutdown
        status, so the session would otherwise survive.  --kill=none makes the
        call idempotent, and a non-zero status is recorded, not fatal.
        """
        argv = [str(NSYS), "shutdown", f"--session={NSYS_SESSION}", "--kill=none"]
        try:
            done = subprocess.run(argv, capture_output=True, text=True,
                                  timeout=NSYS_SHUTDOWN_TIMEOUT_S)
            result = {"exit": done.returncode,
                      "output": ((done.stdout or "") + (done.stderr or "")).strip()[:400]}
        except subprocess.TimeoutExpired:
            result = {"exit": None, "timed_out": True}
        except OSError as e:
            result = {"exit": None, "error": str(e)[:300]}
        self.say(f"[diag] nsys shutdown --session={NSYS_SESSION} --kill=none: "
                 f"exit {result['exit']}" + (" (timed out)" if result.get("timed_out") else ""))
        return result

    def _finish_capture(self) -> dict:
        """Bounded: the leg has ended, so the controller gets one short grace.

        The engine-side summary is written on every path and the records are copied
        into the report first; only the NVIDIA artifact is gated.  A failed capture
        is recorded in the manifest and never hides the helper-wait lines the
        engine log already holds.
        """
        report = self._ensure_report()
        proc = self.capture_proc
        rc = None
        if proc is not None:
            try:
                rc = proc.wait(timeout=CAPTURE_GRACE_S)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    rc = proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    rc = None
                self.say(f"[diag] capture controller still running {CAPTURE_GRACE_S}s after "
                         "the leg ended; stopped (the stop marker was never seen)")
        out = report / "capture"
        rep = out / "helper-hw.nsys-rep"
        sql = out / "helper-hw.sqlite"
        artifact_ok = bool(rc == 0 and rep.is_file() and sql.is_file())
        argv = [sys.executable, str(self.diag / "E_summarize_capture.py"),
                "--engine-log", str(self._window_log()),
                "--engine-offset", str(self.diag_offset or 0),
                "--layer-split", "30"]
        if sql.is_file():
            argv += ["--nsys-sqlite", str(sql)]
        summary = report / "summary.txt"
        timed_out = False
        code = None
        try:
            done = subprocess.run(argv, capture_output=True, text=True,
                                  timeout=SUMMARY_TIMEOUT_S)
            body = (done.stdout or "") + (done.stderr or "")
            code = done.returncode
        except subprocess.TimeoutExpired as e:
            timed_out = True
            body = (e.stdout or "") + (e.stderr or "")
            if isinstance(body, bytes):
                body = body.decode(errors="replace")
        summary.write_text(body, encoding="utf-8")
        text = summary.read_text(encoding="utf-8", errors="replace")
        match = re.search(r"^records: (\d+)", text, re.MULTILINE)
        records = int(match.group(1)) if match else 0
        if (self.out / "records").is_dir() and not (report / "records").exists():
            shutil.copytree(self.out / "records", report / "records")
        shutdown = None
        if not artifact_ok:
            shutdown = self._shutdown_nsys_session()
            marker = report / "capture-failed.txt"
            marker.write_text(f"controller rc={rc} nsys-rep={rep.is_file()} "
                              f"sqlite={sql.is_file()} "
                              f"shutdown_exit={shutdown.get('exit')}\n", encoding="utf-8")
            self.say(f"[diag] capture incomplete (rc={rc}); engine-side records kept "
                     f"({records}); see {marker}")
        leftover = None
        if self._capture_session_exists():
            leftover = self._shutdown_nsys_session()
        self.say(f"[diag] summary -> {summary} (records {records}"
                 + (", timed out" if timed_out else "") + ")")
        self.capture_result = {"ok": artifact_ok, "controller_rc": rc,
                               "records": records, "summary_exit": code,
                               "summary_timed_out": timed_out,
                               "summary_timeout_s": SUMMARY_TIMEOUT_S,
                               "nsys_rep": rep.is_file(), "sqlite": sql.is_file(),
                               "nsys_shutdown": shutdown,
                               "nsys_shutdown_after": leftover}
        return self.capture_result

    def _check_diagnostic_leg(self):
        """Gate the replay's identity, not its answer length.

        The probe engine need not reproduce the accepted run's completion, so only
        prompt_tokens and payload_sha256 are gated; completion_tokens and its delta
        from the accepted 617 are recorded and reported, never a failure.
        """
        leg_path = self.out / "records/A1/leg.json"
        if not leg_path.is_file():
            raise rb.StepError(4, f"the diagnostic replay wrote no {leg_path}")
        leg = read_solo_trace._read_json(leg_path)
        problems = []
        if leg.get("http_status") != 200:
            problems.append(f"http_status={leg.get('http_status')!r}")
        if leg.get("prompt_tokens") != DIAG_PROMPT_TOKENS:
            problems.append(f"prompt_tokens={leg.get('prompt_tokens')!r}")
        if leg.get("payload_sha256") != DIAG_REQUEST_SHA:
            problems.append(f"payload_sha256={leg.get('payload_sha256')!r}")
        if problems:
            raise rb.StepError(4, "the diagnostic replay is not the A1 request: "
                                  + ", ".join(problems))
        completion = leg.get("completion_tokens")
        delta = completion - DIAG_COMPLETION_TOKENS if isinstance(completion, int) else None
        self.diag_completion = {"completion_tokens": completion,
                               "accepted": DIAG_COMPLETION_TOKENS, "delta": delta}
        if completion != DIAG_COMPLETION_TOKENS:
            line = (f"[diag] replay completion_tokens {completion!r} differs from the "
                    f"accepted {DIAG_COMPLETION_TOKENS} (delta {delta!r}); recorded, "
                    "not gated")
            self.say(line)
            summary = self.diag_report / "summary.txt" if self.diag_report else None
            if summary is not None and summary.is_file():
                with summary.open("a", encoding="utf-8") as fh:
                    fh.write("\n" + line + "\n")
        self.say(f"[diag] replay matches the A1 request (prompt {DIAG_PROMPT_TOKENS}, "
                 f"payload {DIAG_REQUEST_SHA[:12]}; completion {completion!r})")

    # ---------------------------------------------------------------- boot/verify
    def _assert_boot_env(self, diagnostic: bool):
        engine = self.window_engine() if diagnostic else rb.ENGINE
        pids = rb.resolve_serve_engines((engine,))
        if len(pids) != 1:
            raise rb.StepError(3 if diagnostic else 5,
                               f"expected one engine for {engine}, found {pids}")
        env = rb.proc_env(pids[0])
        if diagnostic:
            if env.get(DIAG_TRACE) not in ("1", "true", "TRUE"):
                raise rb.StepError(3, f"diagnostic engine has no {DIAG_TRACE}=1: "
                                      f"value={env.get(DIAG_TRACE)!r}")
            if self.verify_profile:
                values = {k: env.get(k) for k in PROFILE_VARS}
                missing = [k for k, v in values.items()
                           if v not in ("1", "true", "TRUE")]
                if missing:
                    raise rb.StepError(
                        3, "profiled diagnostic engine has no "
                           f"{', '.join(missing)}=1: values={values}")
                self.diag_audit_env = {k: values[k] for k in PROFILE_VARS}
            else:
                present = [k for k in PROFILE_VARS if k in env]
                if present:
                    raise rb.StepError(
                        3, f"diagnostic engine carries {', '.join(present)} "
                           "without --verify-profile")
            bad = [k for k in DIAG_BAD_EXTRA if k in env]
        else:
            bad = [k for k in DIAG_VARS + PROFILE_VARS if k in env]
        if bad:
            raise rb.StepError(5, f"engine environ carries {', '.join(bad)}")
        audit = (" " + " ".join(f"{k}={self.diag_audit_env[k]}" for k in PROFILE_VARS)
                 if diagnostic and self.diag_audit_env else "")
        self.say(f"[diag] engine {pids[0]} environ: {DIAG_TRACE} "
                 f"{'=1' if diagnostic else 'absent'}{audit}; no override variables")

    def _assert_restore_pins(self):
        state = read_solo_trace._read_json(RESTORE_STATE) if RESTORE_STATE.is_file() else {}
        engine_pid = state.get("engine_pid")
        helper_pid = state.get("helper_pid")
        if not engine_pid or not Path(f"/proc/{engine_pid}").exists():
            raise rb.StepError(5, f"restore engine pid {engine_pid} is not alive")
        engine_exe = Path(os.readlink(f"/proc/{engine_pid}/exe")).resolve()
        helper_exe = Path(os.readlink(f"/proc/{helper_pid}/exe")).resolve() \
            if helper_pid and Path(f"/proc/{helper_pid}/exe").exists() else None
        errors = restore_pin_errors(read_solo_trace._sha256(engine_exe),
                                    read_solo_trace._sha256(helper_exe) if helper_exe else "missing",
                                    read_solo_trace._sha256(rb.CONFIG),
                                    rb.proc_env(engine_pid))
        if engine_exe != rb.ENGINE.resolve():
            errors.append(f"restore engine exe {engine_exe} != {rb.ENGINE.resolve()}")
        if errors:
            raise rb.StepError(5, "post-restore assertion failed: " + "; ".join(errors))
        self.say("[diag] restore verified: engine/helper/config pins, engine environ clean")
        self._write_manifest({"restore": {"engine_pid": engine_pid, "helper_pid": helper_pid,
                                          "verified": True}})

    def prepare_window(self):
        production = rb.CONFIG
        rb.CONFIG = ARM_CONFIG
        # Merge the per-arm env overrides into the derived window config only.
        self.env_overrides = dict(type(self).arm_env)
        try:
            super().prepare_window()
        finally:
            rb.CONFIG = production
        # A speed leg (not a --helper-wait-diagnostic / --verify-profile boot) must
        # have no profiler switch in the window config env it will boot with.
        if self.execute and self.diag is None:
            derived = json.loads(self.window_config().read_text(encoding="utf-8"))
            env = derived.get("env") or {}
            present = [k for k in PROFILE_VARS if k in env]
            if present:
                raise rb.StepError(
                    2, "speed-leg window config carries a profiler switch "
                       f"({', '.join(present)}); a clean leg must not be profiled")

    def boot(self, traced, window=False):
        saved = os.environ.pop(DIAG_TRACE, None)
        saved_profile = {k: os.environ.pop(k, None) for k in PROFILE_VARS}
        production = rb.CONFIG
        if window:
            # A window boot measures the log named by the arm-derived config.
            # The production CONFIG would give the offset of a different file than
            # the one the audit later scans, so the offset and the scanned file must
            # come from this one source (the diagnostic path needs the same).
            rb.CONFIG = ARM_CONFIG
        try:
            if self.diag is not None and window:
                os.environ[DIAG_TRACE] = "1"
                if self.verify_profile:
                    for k in PROFILE_VARS:
                        os.environ[k] = "1"
            try:
                start = solo.scoped_boot(self, super().boot, traced, window, self.mirror)
            except solo.MirrorError as e:
                raise rb.StepError(3 if traced else 5, f"solo-trace mirror: {e}") from None
            if self.execute:
                if self.diag is not None and window:
                    self._assert_boot_env(diagnostic=True)
                elif not window:
                    self._assert_boot_env(diagnostic=False)
            if window:
                self.window_log_start = start
            if self.diag is not None and window:
                self.diag_offset = start
                if self.execute:
                    self._record_tree()
            return start
        finally:
            rb.CONFIG = production
            if saved is None:
                os.environ.pop(DIAG_TRACE, None)
            else:
                os.environ[DIAG_TRACE] = saved
            for k, v in saved_profile.items():
                os.environ.pop(k, None)
                if v is not None:
                    os.environ[k] = v

    def run_legs(self) -> int:
        # The controller is watching the engine log before the harness sends the
        # request, so the decode-start marker cannot be missed.
        if self.diag is not None and self.execute:
            self._write_manifest({"started": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            if self.capture:
                self._start_capture()
        captured = {"ok": True, "records": None}
        try:
            rc = super().run_legs()
        finally:
            if self.diag is not None and self.execute and self.capture:
                captured = self._finish_capture()
        if rc == 0 and self.diag is not None and self.execute:
            self._check_diagnostic_leg()
            if self.capture:
                if not captured.get("records"):
                    raise rb.StepError(4, "the diagnostic replay produced no engine-side "
                                          "helper-wait records (summary.txt records 0)")
                if not captured.get("ok"):
                    self.say("[diag] capture artifact incomplete; engine-side records kept "
                             "and named in the manifest")
            self._write_manifest({"capture": captured,
                                  "replay": self.diag_completion,
                                  "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        if self.screening_a1 and self.execute:
            self._record_screening_a1()
        return rc

    def _record_screening_a1(self):
        """Mark the harness run record as a screening number, never evidence."""
        path = self.out / "records" / "run.json"
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            self.say(f"[screening] {path}: no harness run record ({e}); "
                     "screening_a1 not stamped")
            return
        if not isinstance(run, dict):
            self.say(f"[screening] {path}: harness run record is not a JSON object; "
                     "screening_a1 not stamped")
            return
        run["screening_a1"] = True
        run["screening_a1_reason"] = (
            "--screening-a1: one timed A1 leg under the harness --diagnostic-replay; "
            "development screening only, never parity or promotion evidence")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(run, indent=1), encoding="utf-8")
        self.say(f"[screening] {path}: screening_a1 true (non-evidence)")

    def stop_pair(self, engines=None):
        # Sweep before the restore boot: the recorded session tree only, never a
        # process name, so a same-named production helper started by the restore
        # is out of scope.  Runs in the rollback path's finally as well.
        try:
            super().stop_pair(engines=engines)
        finally:
            if self.diag is not None and self.execute:
                tree = self._verified_tree()
                if tree:
                    self.say(f"[diag] teardown: recorded session tree "
                             f"{[r['pid'] for r in tree]}")
                    survivors = signal_tree_verified(tree)
                    if survivors:
                        self.say(f"[diag] teardown survivors after KILL: {survivors}")
                else:
                    self.say("[diag] teardown: no recorded session process")

    def _verified_tree(self) -> list:
        """Every recorded pid that still matches, plus the tree under matching roots.

        A recorded child can be reparented by a shutdown that killed nothing, so
        walking the roots alone would drop it; the recorded pids are therefore kept
        too, and a recycled pid is skipped before it is ever signalled.
        """
        pids: set[int] = set()
        roots = []
        for rec in self.diag_tree:
            now = proc_start_ticks(rec["pid"])
            if now is not None and now == rec.get("start"):
                pids.add(rec["pid"])
                roots.append(rec["pid"])
            else:
                self.say(f"[diag] teardown: skip pid {rec['pid']} "
                         f"(recorded start {rec.get('start')}, now {now})")
        if roots:
            pids.update(tree_from_roots(roots))
        return [{"pid": pid, "start": proc_start_ticks(pid)} for pid in sorted(pids)]

    def _check_loop_plan_audit(self):
        """Require the split's boot-proof plan audit content after the leg.

        The window log is read from the window boot offset, so a stale line from
        an earlier boot cannot satisfy it.  The record is parsed in full: a bare
        "audit ok" prefix is not evidence.
        """
        cfg = read_solo_trace._read_json(self.window_config())
        env = cfg.get("env") or {}
        if str(env.get("STRATA_LOOP_PLAN_AUDIT", "")) in ("", "0"):
            raise rb.StepError(
                5, f"{self.window_config()} does not set STRATA_LOOP_PLAN_AUDIT=1; "
                   "the split's plan audit cannot be read")
        split = cfg.get("layer_split")
        try:
            layers = model_layer_count(self.window_config())
        except read_solo_trace.GateError as e:
            raise rb.StepError(5, f"loop plan audit: {e}") from None
        log = self._window_log()
        size = log.stat().st_size
        start = self.window_log_start or 0
        if size <= start:
            raise rb.StepError(
                5, f"the window log did not grow past the window boot offset "
                   f"({start} -> {size}): {log}")
        text = log.open("rb").read()[start:size].decode("utf-8", "replace")
        try:
            rows = parse_loop_plan_audit(text, split, layers)
        except read_solo_trace.GateError as e:
            raise rb.StepError(5, f"loop plan audit: {e}") from None
        self.say(f"[audit] split {split} of {layers} layers: {len(rows)} stage(s): "
                 + "; ".join(f"[{r['stage'][0]},{r['stage'][1]}) visits {r['visits']} "
                             f"passes {r['passes']} steps {r['steps']}" for r in rows))

    def verify_normal_boot(self, log_start):
        super().verify_normal_boot(log_start)
        if self.execute and self.window_log_start is not None:
            self._check_loop_plan_audit()
        if self.diag is not None and self.execute:
            self._assert_restore_pins()


def main() -> int:
    global ARM_CONFIG
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit("usage: run_arm.py <arm-config.json> [--out DIR] [--token-log PATH] ...\n"
                 "  --no-gpu-smi is injected for every run automatically;\n"
                 "  --allow-gpu-smi is diagnostic-only and forbidden on timed legs;\n"
                 "  --token-log defaults to <out>/tokens.txt and is mandatory;\n"
                 "  --isolated-bracket-a1 runs one timed A1 leg of a stage bracket; it\n"
                 "  takes --legs A1, a bracket arm and an explicit --token-log, and is\n"
                 "  never --screening-a1, --solo-parity or --allow-gpu-smi;\n"
                 "  LD_LIBRARY_PATH is forced to the custom rocBLAS pair on a timed\n"
                 "  leg; --allow-blas-override is diagnostic-only and refused on one")
    ARM_CONFIG = Path(sys.argv.pop(1)).resolve()
    (ArmRunbook.mirror, ArmRunbook.parity, ArmRunbook.diag,
     ArmRunbook.capture, ArmRunbook.verify_profile) = _take_selector_args(sys.argv)
    ArmRunbook.screening_a1 = SCREENING_A1
    ArmRunbook.arm_env = dict(ARM_ENV)
    rb.Runbook = ArmRunbook
    return rb.main()


if __name__ == "__main__":
    sys.exit(main())
