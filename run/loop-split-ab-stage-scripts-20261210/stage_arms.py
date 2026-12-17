#!/usr/bin/env python3
"""Offline staging for the split-30 vs split-32 loop A/B.

Reads existing artifacts/configs and writes only under the new staging root and
the owned worktree fixture dir. No process, port, GPU, network or engine call.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("/mnt/srcds/Strata/run/loop-split-ab-20261210")
WT = Path("/mnt/srcds/Strata-wt-convwindow/bench/conv-cache-window/split-ab-20261210")
BASE = Path("/mnt/srcds/Strata/run/loop-window-20261210/alias-1/window-config.json")
ENGINE = Path("/mnt/srcds/Strata-wt-looped/build-looped/strata")
HELPER = Path("/mnt/srcds/Strata/run/candidate-pin-20261210-elide-devbuf/rpcw-cuda/strata-expert-helper")
ADAPTER = Path("/mnt/srcds/Strata/run/loop-window-20261210/adapter/ckpt_final.safetensors")
ADAPTER_JSON = Path("/mnt/srcds/Strata/run/loop-window-20261210/adapter/ckpt_final.json")
PRIOR_PIN_ENGINE = Path("/mnt/srcds/Strata/run/candidate-pin-20261210-looped-two-pass/rpcw-hip/strata")
RESTORE_ENGINE = Path("/mnt/srcds/Strata/run/candidate-pin-20261210-elide-devbuf/rpcw-hip/strata")
RESTORE_CONFIG = Path("/mnt/srcds/Strata/prod-config-20261210-elide-devbuf.json")
RESTORE_STATE = Path("/mnt/srcds/Strata/run/prod-swift15-f16kv-mixed-supervisor.json")

EXPECT = {
    "engine": "5d3cfab21a8b68eb75ffbd98723eb8df80d279caa50a0c3c1d9d746ead9586ae",
    "helper": "bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b",
    "adapter": "021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602",
    "adapter_json": "18abd13b055cfa771783d9141380b9f27cd800b1da2613f620a1fd86eacaf8b7",
    "restore_engine": "54af717a24a0353758252c25ff43c5555fff05c26062f84daae73875f8cd8126",
    "restore_helper": "bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def link(target: Path, where: Path) -> None:
    where.parent.mkdir(parents=True, exist_ok=True)
    if where.is_symlink():
        if where.resolve() == target.resolve():
            return
        where.unlink()
    elif where.exists():
        raise SystemExit(f"refusing to replace existing {where}")
    where.symlink_to(target)


def arg_index(args: list, flag: str) -> int:
    if args.count(flag) != 1:
        raise SystemExit(f"{flag} appears {args.count(flag)} times")
    return args.index(flag)


def replace_arg(args: list, flag: str, value: str) -> None:
    args[arg_index(args, flag) + 1] = value


def diff_paths(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            out += diff_paths(a.get(key), b.get(key), f"{path}.{key}" if path else key)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, f"len {len(a)}", f"len {len(b)}"))
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff_paths(x, y, f"{path}[{i}]")
        return out
    if a != b:
        out.append((path, a, b))
    return out


if ROOT.exists():
    raise SystemExit(f"refusing to reuse existing staging {ROOT}")
if not BASE.is_file():
    raise SystemExit(f"missing base config {BASE}")

actual = {name: sha256(path) for name, path in {
    "engine": ENGINE, "helper": HELPER, "adapter": ADAPTER,
    "adapter_json": ADAPTER_JSON, "restore_engine": RESTORE_ENGINE,
    "restore_helper": HELPER,
}.items()}
bad = {k: (actual[k], EXPECT[k]) for k in EXPECT if actual[k] != EXPECT[k]}
if bad:
    raise SystemExit(f"artifact sha mismatch: {bad}")

ROOT.mkdir(parents=True)
for sub in ("pins/loop-two-pass/rpcw-hip", "pins/loop-two-pass/rpcw-cuda",
            "adapter", "arms/split-30/logs", "arms/split-32/logs",
            "runs", "evidence"):
    (ROOT / sub).mkdir(parents=True, exist_ok=True)

link(ENGINE, ROOT / "pins/loop-two-pass/rpcw-hip/strata")
link(HELPER, ROOT / "pins/loop-two-pass/rpcw-cuda/strata-expert-helper")
link(ADAPTER, ROOT / "adapter/ckpt_final.safetensors")
link(ADAPTER_JSON, ROOT / "adapter/ckpt_final.json")

base = json.loads(BASE.read_text(encoding="utf-8"))
args = base.get("args") or []
if base.get("layer_split") != 30:
    raise SystemExit(f"unexpected base layer_split {base.get('layer_split')!r}")
if any(flag in args for flag in ("--layer-split", "--split-skip-if-fits", "--peer-device")):
    raise SystemExit("base args already carry a split flag")
if "split_skip_if_fits" in base or "split_fallback" in base:
    raise SystemExit("base config carries split_skip_if_fits/split_fallback")
if args[arg_index(args, "--loop-passes") + 1] != "2":
    raise SystemExit("base --loop-passes is not 2")
if args[arg_index(args, "--kv-resident") + 1] != "262144":
    raise SystemExit("base --kv-resident is not 262144")
if args[arg_index(args, "--max-context") + 1] != "262144":
    raise SystemExit("base --max-context is not 262144")

WT.mkdir(parents=True, exist_ok=True)
(WT / "configs").mkdir(exist_ok=True)
configs = {}
for split in (30, 32):
    arm = ROOT / f"arms/split-{split}"
    cfg = json.loads(json.dumps(base))
    cfg["exe"] = str(ROOT / "pins/loop-two-pass/rpcw-hip/strata")
    cfg["layer_split"] = split
    cfg["log"] = str(arm / "logs/engine.log")
    cfg.setdefault("env", {})["STRATA_LOOP_PLAN_AUDIT"] = "1"
    replace_arg(cfg["args"], "--conversation-cache-dir", str(arm / "window-cache"))
    replace_arg(cfg["args"], "--loop-adapter", str(ROOT / "adapter/ckpt_final.safetensors"))
    cfg["derived_from"] = str(BASE)
    cfg["split_ab_note"] = (
        "loop split A/B arm: one engine/helper/adapter, T=2, 262144 KV cells, "
        "audit via config env; only layer_split, log and cache dir differ")
    text = json.dumps(cfg, indent=1) + "\n"
    (WT / "configs" / f"split-{split}.json").write_text(text, encoding="utf-8")
    (arm / "config.json").symlink_to(WT / "configs" / f"split-{split}.json")
    configs[split] = cfg

diff = diff_paths(configs[30], configs[32])
cache_i = arg_index(configs[30]["args"], "--conversation-cache-dir") + 1
allowed = {"layer_split", "log", f"args[{cache_i}]"}
unexpected = [d for d in diff if d[0] not in allowed]
if unexpected:
    raise SystemExit(f"unexpected structural config differences: {unexpected}")
for path, _, _ in diff:
    if path.startswith("args[") and path != f"args[{cache_i}]":
        raise SystemExit(f"unexpected arg difference at {path}")

pins = {
    "purpose": "offline staging for split-30 vs split-32 loop adapter A/B",
    "created": "2026-12-10",
    "engine": {"path": str(ENGINE), "size": ENGINE.stat().st_size, "sha256": actual["engine"]},
    "helper": {"path": str(HELPER), "size": HELPER.stat().st_size, "sha256": actual["helper"]},
    "adapter": {"path": str(ADAPTER), "size": ADAPTER.stat().st_size, "sha256": actual["adapter"]},
    "adapter_json": {"path": str(ADAPTER_JSON), "size": ADAPTER_JSON.stat().st_size,
                     "sha256": actual["adapter_json"]},
    "prior_pin_engine": {"path": str(PRIOR_PIN_ENGINE),
                         "sha256": sha256(PRIOR_PIN_ENGINE),
                         "status": "DO NOT USE: differs from the requested final build"},
    "restore": {"engine": str(RESTORE_ENGINE), "engine_sha256": actual["restore_engine"],
                "helper": str(HELPER), "helper_sha256": actual["restore_helper"],
                "config": str(RESTORE_CONFIG), "config_sha256": sha256(RESTORE_CONFIG),
                "state": str(RESTORE_STATE)},
    "staged_bin": str(ROOT / "pins/loop-two-pass"),
    "staged_adapter": str(ROOT / "adapter/ckpt_final.safetensors"),
    "base_config": {"path": str(BASE), "sha256": sha256(BASE)},
    "configs": {f"split-{s}": sha256(WT / "configs" / f"split-{s}.json") for s in (30, 32)},
    "audit_env": {"STRATA_LOOP_PLAN_AUDIT": "1", "mechanism": "config env -> serve/server.py child_env"},
    "split_arg": {"split-30": "--layer-split 30", "split-32": "--layer-split 32",
                  "mechanism": "config layer_split -> serve/server.py engine_args"},
}
(ROOT / "PINS.json").write_text(json.dumps(pins, indent=1) + "\n", encoding="utf-8")

lines = []
for name in ("engine", "helper", "adapter", "adapter_json", "restore_engine", "restore_helper"):
    lines.append(f"{actual[name]}  {name}")
for name in ("configs",):
    for key, value in pins[name].items():
        lines.append(f"{value}  {key}")
lines.append(f"prior-pin-engine {sha256(PRIOR_PIN_ENGINE)}  {PRIOR_PIN_ENGINE}  DO-NOT-USE")
(ROOT / "evidence/sha256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

proof = [
    "split reaches the engine",
    "base config: layer_split=30, no --layer-split/--split-skip-if-fits/--peer-device,",
    "no split_skip_if_fits, no split_fallback.",
    "serve/server.py:4020 layer_split_value() returns 'auto' only for absent/blank/'auto';",
    "an explicit int returns its validated decimal string ('30' or '32').",
    "serve/server.py:4208 engine_args() appends ['--layer-split', value] only when the args",
    "do not already carry --layer-split; our args do not.",
    "serve/server.py:4211 adds --split-skip-if-fits only with config split_skip_if_fits; absent.",
    "serve/server.py:4065 layer_split_of() is true (2 GPUs, no --peer-device).",
    "Therefore split-30 boots --layer-split 30 and split-32 boots --layer-split 32; an auto",
    "placement is unreachable because the key is explicit and no skip-if-fits flag is passed.",
]
(ROOT / "evidence/split-arg-proof.txt").write_text("\n".join(proof) + "\n", encoding="utf-8")

audit = [
    "audit env reaches the engine",
    "Both staged configs carry env.STRATA_LOOP_PLAN_AUDIT = '1'.",
    "serve/server.py:4748 child_env(cfg) starts from os.environ, then at 4760-4761 copies",
    "every cfg['env'] key/value into the engine environment.",
    "The launcher runs serve/server.py with --config <cfg>; it does not strip the key.",
    "A shell export is therefore unnecessary; the config env is the carrier, and it overrides",
    "the parent process environment for that key.",
    "Expected engine log marker: 'verify: loop plan audit ok' (prior split-30 evidence:",
    "loop-window-20261210/alias-1/records/S/engine.log.txt:109).",
]
(ROOT / "evidence/audit-env-proof.txt").write_text("\n".join(audit) + "\n", encoding="utf-8")

diff_out = [
    f"structural diff split-30 -> split-32: {len(diff)} changed path(s)",
    f"allowed: layer_split (split boundary), log (distinct output), args[{cache_i}] (distinct scratch)",
]
for path, a, b in diff:
    diff_out.append(f"CHANGED {path}: {a!r} -> {b!r}")
diff_out.append(f"UNCHANGED: {len(diff_paths({k: v for k, v in configs[30].items() if k not in ('layer_split','log')}, {k: v for k, v in configs[32].items() if k not in ('layer_split','log')}))} path(s) checked")
(ROOT / "evidence/config-structural-diff.txt").write_text("\n".join(diff_out) + "\n", encoding="utf-8")

a1 = [
    "A1 identity to preserve",
    "prior payload_sha256 1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581",
    "prior prompt_tokens 154734",
    "seed 20261208; doc sha_a 08967bc880ce95476ce9b6a2d840cf4d2bcb0f806dada4ff0b4850178e671208",
    "doc sha_s af8263336c1dbde0c7f2402300bd00076331f197f6708ec4dc9f1e0925b17507",
    "S prior payload_sha256 16ccf23bf37180cf20ee80ed7beee7af4f183de49231c99e4add884725bc922b",
    "S prior prompt_tokens 75976",
    "Gate: a timed A1 replay must log the same payload_sha256 and prompt_tokens=154734.",
    "GAP: the harness records answer_sha256/completion_tokens but not engine token IDs;",
    "use the answer hash + completion token count as the available identity gate and flag",
    "the absent token-ID stream before any timed conclusion.",
]
(ROOT / "evidence/a1-identity.txt").write_text("\n".join(a1) + "\n", encoding="utf-8")

restore = [
    "restore path (static inspection + offline selftest, not simulated as passed live)",
    "run_phase0_window.py:842 stop_pair stops supervisor, serve/server.py, serve engines,",
    "helpers, rechecks port/health, and now asserts both cards free.",
    "run_phase0_window.py:936 assert_restore_preconditions refuses a restore boot while an",
    "engine serves, :8009 listens, /health answers or a card is busy.",
    "run_phase0_window.py:1800-1813 finally restores when restore_needed and --execute;",
    "RESTORE OK is printed only after verify_normal_boot.",
    "run_phase0_window.py:1043 verify_normal_boot checks /health and the restored engine.",
    "selftest_safety.py covers the stop/restore obligations offline; run it before any live run.",
    "GAP: no live health/identity evidence exists until the operator-gated run.",
]
(ROOT / "evidence/restore-proof.txt").write_text("\n".join(restore) + "\n", encoding="utf-8")

print("staged", ROOT)
print("engine", actual["engine"])
print("helper", actual["helper"])
print("adapter", actual["adapter"])
print("config diff paths", [p for p, _, _ in diff])
print("pins", ROOT / "PINS.json")
