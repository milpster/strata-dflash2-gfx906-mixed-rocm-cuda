#!/usr/bin/env python3
"""Read, gate and compare the solo token-ID trace of one S parity boot.

The gate is fail-closed: it accepts exactly the reviewed solo btrace form in the
launcher's timestamped log, exactly completion_tokens ids, and exactly one finished
S leg whose payload, prompt and completion counts match the reviewed S request.  A
missing, extra, malformed or ambiguous trace, a missing leg, or a selector record
that does not name the mirror stops the run; nothing is written on failure."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
import time
from pathlib import Path

S_PAYLOAD_SHA256 = "16ccf23bf37180cf20ee80ed7beee7af4f183de49231c99e4add884725bc922b"
S_PROMPT_TOKENS = 75976
S_COMPLETION_TOKENS = 2
TRACE_LINE = re.compile(r"^\[batch-trace\] \d+ solo< T (\d+)$")
LAUNCH_LINE = re.compile(
    r"Starting mixed backend on 127\.0\.0\.1:8009; log: (\S+); helper: (\S+)")
LOG_NAME = re.compile(r"^prod-swift15-f16kv-dflash-w4-q4_0-mixed-\d{8}-\d{6}-\d+\.log$")
ENGINE_LINE = re.compile(r"^\[engine\] pid=\d+ exe=\S+ sha256=([0-9a-f]{64})$")
# The harness (phase0_window.py) writes these into the same --out directory as the
# leg subdirectory: run.json/ledger.json/report.txt at the end, boot/ (boot snapshot)
# and evidence/ (park captures) around the legs, and one directory per leg.
HARNESS_FILES = ("run.json", "ledger.json", "report.txt")
HARNESS_DIRS = ("boot", "evidence")


class GateError(RuntimeError):
    pass


def _require(ok, message):
    if not ok:
        raise GateError(message)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise GateError(f"cannot read {path}: {e}") from None
    except ValueError as e:
        raise GateError(f"{path} is not JSON: {e}") from None


def _boot_pins(run: Path, helper_log: Path) -> dict:
    """Hash the engine, helper and adapter the boot records already name.

    The runner writes "[engine] pid=... exe=... sha256=..." and the window boot
    command with STRATA_PROD_BIN=... into runbook-report.txt; window-config.json
    carries layer_split and --loop-adapter.  The launcher's "helper:" field is the
    helper log, not the binary, so the helper is
    <STRATA_PROD_BIN>/rpcw-cuda/strata-expert-helper and its log is kept as a
    record only.  Hashing the named files binds the pins to the actual boot; a
    path that does not exist fails closed.
    """
    cfg = _read_json(run / "window-config.json")
    split = cfg.get("layer_split")
    _require(isinstance(split, int) and split > 0, f"window config has no layer_split: {split!r}")
    args = [str(a) for a in cfg.get("args") or []]
    adapter_path = next((args[i + 1] for i, a in enumerate(args)
                         if a == "--loop-adapter" and i + 1 < len(args)), None)
    _require(adapter_path is not None, "window config has no --loop-adapter; the adapter cannot be pinned")
    report = run / "runbook-report.txt"
    _require(report.is_file(), f"missing {report}")
    lines = report.read_text(encoding="utf-8", errors="replace").splitlines()
    stop = next((i for i, line in enumerate(lines)
                 if line.startswith(("[restore]", "[boot-normal]"))), len(lines))
    engine = next((m.group(1) for line in lines[:stop]
                   for m in [ENGINE_LINE.match(line)] if m), None)
    _require(engine is not None, f"no window [engine] sha256 line in {report}")
    bin_dir = next((m.group(1) for line in lines[:stop]
                    for m in [re.search(r"\bSTRATA_PROD_BIN=(\S+)", line)] if m), None)
    _require(bin_dir is not None,
             f"no STRATA_PROD_BIN=... in the window boot command in {report}")
    helper = Path(bin_dir) / "rpcw-cuda/strata-expert-helper"
    _require(helper.is_absolute() and helper.is_file(),
             f"the boot helper is not an existing absolute file: {helper}")
    adapter = Path(adapter_path)
    _require(adapter.is_absolute() and adapter.is_file(),
             f"the --loop-adapter is not an existing absolute file: {adapter}")
    return {
        "engine_sha256": engine,
        "helper_sha256": _sha256(helper),
        "adapter_sha256": _sha256(adapter),
        "split": split,
        "adapter_path": adapter_path,
        "helper_path": str(helper),
        "helper_log": str(helper_log),
        "complete": True,
        "recorded": {"engine": "runbook-report.txt", "split": "window-config.json",
                     "helper": "STRATA_PROD_BIN in runbook-report.txt",
                     "adapter": "window-config.json"},
    }


def read_run(run_dir: Path, expect_prompt: int = S_PROMPT_TOKENS,
             expect_completion: int = S_COMPLETION_TOKENS,
             expect_payload: str = S_PAYLOAD_SHA256) -> dict:
    run = Path(run_dir).resolve()
    _require(not (run / "diagnostic.json").is_file(),
             f"{run} is a helper-wait diagnostic replay (diagnostic.json); "
             "it is never a timed leg and never parity evidence")
    boot = run / "boot-window.log"
    _require(boot.is_file(), f"missing {boot}")
    text = boot.read_text(encoding="utf-8", errors="replace")
    refs = LAUNCH_LINE.findall(text)
    _require(len(refs) == 1,
             f"expected one launcher 'Starting mixed backend ... log:' line in {boot}, found {len(refs)}")
    log_path = Path(refs[0][0])
    helper_log = Path(refs[0][1])
    _require(log_path.is_absolute(), f"launcher log is not absolute: {log_path}")
    _require(LOG_NAME.match(log_path.name), f"not a launcher timestamped log name: {log_path.name}")
    _require(log_path.is_file(), f"launcher log missing: {log_path}")

    traced = [line for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
              if "solo<" in line]
    ids = []
    for line in traced:
        match = TRACE_LINE.match(line)
        _require(match is not None, f"malformed solo trace line: {line!r}")
        ids.append(int(match.group(1)))
    _require(len(ids) == expect_completion,
             f"trace has {len(ids)} ids; the finished request has {expect_completion} completion tokens")

    records = run / "records"
    _require(records.is_dir(), f"missing {records}")
    entries = {p.name: p for p in records.iterdir()}
    leg_dirs = {name for name, p in entries.items() if p.is_dir() and (p / "leg.json").is_file()}
    _require(leg_dirs == {"S"},
             f"expected exactly the one S leg directory (with leg.json), found {sorted(leg_dirs)}")
    for name in HARNESS_DIRS:
        if name in entries:
            _require(entries[name].is_dir(), f"records/{name} is not a directory")
    for name in HARNESS_FILES:
        _require(entries.get(name, None) is not None and entries[name].is_file(),
                 f"records/{name} is missing (the harness did not finish)")
    allowed = set(leg_dirs) | set(HARNESS_DIRS) | set(HARNESS_FILES)
    unexpected = set(entries) - allowed
    _require(not unexpected,
             f"unexpected entries under records: {sorted(unexpected)}")
    leg = _read_json(records / "S/leg.json")
    _require(leg.get("leg") == "S", f"leg is not S: {leg.get('leg')!r}")
    _require(leg.get("http_status") == 200, f"the S request did not finish with 200: {leg.get('http_status')!r}")
    _require(leg.get("prompt_tokens") == expect_prompt,
             f"prompt_tokens {leg.get('prompt_tokens')!r} != {expect_prompt}")
    _require(leg.get("completion_tokens") == expect_completion,
             f"completion_tokens {leg.get('completion_tokens')!r} != {expect_completion}")
    _require(leg.get("payload_sha256") == expect_payload,
             f"payload_sha256 {leg.get('payload_sha256')!r} != {expect_payload}")

    selector = _read_json(run / "solo-trace-window.json")
    _require(selector.get("window") is True, "the boot record is not a window boot")
    _require(selector.get("selected") == "mirror", "the boot record does not name the traced mirror")
    server_sha = selector.get("server_sha256") or ""
    _require(re.fullmatch(r"[0-9a-f]{64}", server_sha) is not None,
             f"the boot record has no mirrored server sha256: {server_sha!r}")

    sess = None
    captures = leg.get("captures") or []
    if len(captures) == 1 and captures[0].get("capture"):
        path = Path(captures[0]["capture"])
        if path.is_file():
            raw = path.read_bytes()
            _require(len(raw) % 4 == 0, f"the .sess capture is not int32 aligned: {path}")
            _require(len(raw) // 4 == expect_prompt + 1,
                     f"the .sess capture has {len(raw) // 4} tokens, expected {expect_prompt + 1}")
            gen0 = struct.unpack("<i", raw[-4:])[0]
            _require(gen0 == ids[0], "the .sess last token does not match the first traced id")
            sess = {"capture": str(path), "tokens": len(raw) // 4, "gen0": gen0,
                    "sha256": _sha256(path), "role": "corroboration only; terminal id is not stored"}

    return {
        "backbone": "solo StrataEngine.generate T reader",
        "pins": _boot_pins(run, helper_log),
        "payload_sha256": expect_payload,
        "prompt_tokens": expect_prompt,
        "completion_tokens": expect_completion,
        "ids": ids,
        "terminal_id": ids[-1],
        "count": len(ids),
        "run_dir": str(run),
        "boot_window_log": str(boot),
        "launcher_log": str(log_path),
        "launcher_log_sha256": _sha256(log_path),
        "mirror": selector.get("mirror"),
        "server_sha256": server_sha,
        "sess": sess,
        "read_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def ids_sha256(ids) -> str:
    """Digest one id array, so an invocation's identity can name it."""
    return hashlib.sha256(
        json.dumps(list(ids), separators=(",", ":")).encode("utf-8")).hexdigest()


def comparison_ids_sha256(first, second, completion: int) -> str:
    """Digest the compared ids with their shape, binding the stored arrays."""
    payload = {"first": list(first), "second": list(second),
               "shape": [len(first), len(second), completion]}
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":"),
                   sort_keys=True).encode("utf-8")).hexdigest()


def _invocation_identity(record: dict) -> dict:
    ids = record.get("ids")
    return {"run_dir": str(record.get("run_dir") or ""),
            "launcher_log": str(record.get("launcher_log") or ""),
            "launcher_log_sha256": record.get("launcher_log_sha256"),
            "read_at": record.get("read_at"),
            "server_sha256": record.get("server_sha256"),
            "payload_sha256": record.get("payload_sha256"),
            "prompt_tokens": record.get("prompt_tokens"),
            "completion_tokens": record.get("completion_tokens"),
            "count": record.get("count"),
            "ids_sha256": ids_sha256(ids) if isinstance(ids, list) else None}


def invocation_sha256(invocation: dict) -> str:
    """Digest a comparison invocation, including the two read invocations."""
    return hashlib.sha256(
        json.dumps(invocation, separators=(",", ":"),
                   sort_keys=True).encode("utf-8")).hexdigest()


def compare(first: dict, second: dict) -> dict:
    for key in ("payload_sha256", "prompt_tokens", "completion_tokens"):
        _require(first[key] == second[key], f"{key} differs: {first[key]!r} != {second[key]!r}")
    _require(first["server_sha256"] == second["server_sha256"],
             "the two runs did not use the same mirrored server")
    fp, sp = first["pins"], second["pins"]
    for key in ("engine_sha256", "helper_sha256", "adapter_sha256"):
        _require(fp[key] == sp[key], f"{key} differs between the two boots: {fp[key]!r} != {sp[key]!r}")
    pins = {
        "engine_sha256": fp["engine_sha256"],
        "helper_sha256": fp["helper_sha256"],
        "adapter_sha256": fp["adapter_sha256"],
        "splits": [fp["split"], sp["split"]],
        "complete": bool(fp.get("complete") and sp.get("complete")),
    }
    same = first["ids"] == second["ids"]
    terminal = first["terminal_id"] == second["terminal_id"]
    invocation = {"reader_sha256": _sha256(Path(__file__).resolve()),
                  "first": _invocation_identity(first),
                  "second": _invocation_identity(second)}
    return {"identical": same, "terminal_identical": terminal, "pins": pins,
            "completion_tokens": first["completion_tokens"],
            # Provenance for the adapter: the pinned reader file plus the two read
            # invocations that produced these arrays.  Different invocations stay
            # distinguishable, and the ids digest binds the arrays to the output.
            "reader_sha256": invocation["reader_sha256"],
            "ids_sha256": comparison_ids_sha256(first["ids"], second["ids"],
                                                first["completion_tokens"]),
            "reader_invocation": invocation,
            "reader_invocation_sha256": invocation_sha256(invocation),
            "first": first["ids"], "second": second["ids"],
            "first_terminal": first["terminal_id"], "second_terminal": second["terminal_id"],
            "server_sha256": first["server_sha256"],
            "payload_sha256": first["payload_sha256"]}


def _write(result: dict, run_dir: Path, out: Path | None) -> None:
    dest = out or (run_dir / "evidence")
    if dest.suffix:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result, indent=1), encoding="utf-8")
        return
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "solo-token-ids.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (dest / "solo-token-ids.txt").write_text(
        "\n".join([
            f"solo_ids {' '.join(str(i) for i in result['ids'])}",
            f"terminal_id {result['terminal_id']}",
            f"payload_sha256 {result['payload_sha256']}",
            f"prompt_tokens {result['prompt_tokens']} completion_tokens {result['completion_tokens']}",
            f"server_sha256 {result['server_sha256']}",
            f"launcher_log {result['launcher_log']}",
            f"launcher_log_sha256 {result['launcher_log_sha256']}",
        ]) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    one = sub.add_parser("read")
    one.add_argument("--run-dir", required=True)
    one.add_argument("--expect-prompt", type=int, default=S_PROMPT_TOKENS)
    one.add_argument("--expect-completion", type=int, default=S_COMPLETION_TOKENS)
    one.add_argument("--expect-payload", default=S_PAYLOAD_SHA256)
    one.add_argument("--out", default="")
    two = sub.add_parser("compare")
    two.add_argument("first")
    two.add_argument("second")
    two.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.cmd == "read":
        run = Path(args.run_dir)
        result = read_run(run, args.expect_prompt, args.expect_completion, args.expect_payload)
        _write(result, run, Path(args.out) if args.out else None)
        print(f"solo ids: {result['ids']}  terminal: {result['terminal_id']}")
        print(f"launcher log: {result['launcher_log']} sha256 {result['launcher_log_sha256'][:16]}")
        return 0
    if args.cmd == "compare":
        first = _read_json(Path(args.first))
        second = _read_json(Path(args.second))
        result = compare(first, second)
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"first  ids {result['first']} terminal {result['first_terminal']}")
        print(f"second ids {result['second']} terminal {result['second_terminal']}")
        print(f"identical: {result['identical']}")
        print(f"terminal identical: {result['terminal_identical']}")
        return 0 if result["identical"] else 1
    ap.error("unknown command")
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except GateError as e:
        print(f"SOLO-TRACE GATE FAILED: {e}", file=sys.stderr, flush=True)
        sys.exit(2)
