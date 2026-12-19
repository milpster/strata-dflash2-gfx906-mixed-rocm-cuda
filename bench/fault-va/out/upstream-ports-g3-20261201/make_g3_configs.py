#!/usr/bin/env python3
"""G3 arm configs: champion vs candidate engine, teacher-forced logprob TSV yardstick
(tools/quant_quality.py run). Base = the promoted champion's prod config
(prod-config-champion-20261130-poolfix.json). The two arms differ ONLY in "exe" (the pinned
binaries). The args are narrowed from the prod args by one explicit drop list, identical in
both arms, because the harness cannot take those tokens:

  harness-owned (tools/quant_quality.py FIXED / DROP_VALUE / DROP_FLAG):
    --expert-cache, --prefill, --max-context, --kv, --kv-resident, --pcie-frac,
    --suffix-draft, --conversation-cache-mib, --vision (the tool drops/replaces them anyway)
  helper client (args carry no socket: the launcher supplies expert_helper_socket from its JSON
  fields, which quant_quality ignores; generate.cpp:5256 REFUSES --expert-helper-ram-relief
  with no socket, exit 2; the yardstick's fixed layer is "no helper"):
    --expert-helper-slots, --expert-helper-ram-relief, --expert-helper-ram-relief-packs,
    --expert-helper-relief-hot-mib, --expert-helper-relief-arena-cap-mib
  drafts (make_qq_configs.py precedent: no drafts; the scored logits are the target model's):
    --dflash, --dflash-block
  optional conversation-cache disk/RAM tiers (not prompt-cache; the run is hermetic and must
  not write prod's staged cache dir):
    --conversation-cache-dir, --conversation-cache-disk-mib, --conversation-cache-disk-ram-mib,
    --conversation-cache-disk-idle-save, --conversation-cache-ram-mib,
    --conversation-cache-min-tokens, --conversation-cache-park-gain,
    --conversation-cache-evict-page-cache

cwd = /mnt/srcds/Strata for both arms (every model path is absolute). env = the prod config's
env unchanged (quant_quality's FIXED_ENV then pins STRATA_ROUTE_TAIL_SKIP=0,
STRATA_PREFILL_CPU_SHARE=0, STRATA_PCIE_FRAC_DEFAULT=old in both arms).
"""
import json
import pathlib
import sys

ROOT = pathlib.Path("/mnt/srcds/Strata")
PROD_CONFIG = ROOT / "prod-config-champion-20261130-poolfix.json"
OUT = ROOT / "bench/fault-va/out/upstream-ports-g3-20261201"

ARMS = {
    "champion": ROOT / "run/champion-pin-20261130-poolfix/rpcw-hip/strata",
    "candidate": ROOT / "run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata",
}

DROP_VALUE = [
    "--expert-cache", "--adapt-every", "--pcie-frac", "--suffix-draft", "--prompt-cache",
    "--max-context", "--prefill", "--kv", "--kv-resident", "--conversation-cache-mib", "--eos-ids",
    "--expert-helper-slots", "--expert-helper-relief-hot-mib", "--expert-helper-relief-arena-cap-mib",
    "--dflash", "--dflash-block",
    "--conversation-cache-dir", "--conversation-cache-disk-mib", "--conversation-cache-disk-ram-mib",
    "--conversation-cache-ram-mib", "--conversation-cache-min-tokens", "--conversation-cache-park-gain",
]
DROP_FLAG = [
    "--vision", "--expert-helper-ram-relief", "--expert-helper-ram-relief-packs",
    "--conversation-cache-disk-idle-save", "--conversation-cache-evict-page-cache",
]


def narrow(args):
    out, dropped, i = [], [], 0
    while i < len(args):
        a = args[i]
        if a in DROP_VALUE:
            dropped.append((a, args[i + 1] if i + 1 < len(args) else None))
            i += 2
            continue
        if a in DROP_FLAG:
            dropped.append((a, None))
            i += 1
            continue
        out.append(a)
        i += 1
    return out, dropped


def main() -> int:
    prod = json.loads(PROD_CONFIG.read_text())
    args, dropped = narrow(prod["args"])
    known = set(DROP_VALUE) | set(DROP_FLAG)
    stray = [a for a in prod["args"] if a.startswith("--") and a not in known and a not in args]
    if stray:
        raise SystemExit(f"unhandled prod args: {stray}")
    OUT.mkdir(parents=True, exist_ok=True)
    cfgs = {}
    for name, exe in ARMS.items():
        cfgs[name] = {
            "exe": str(exe),
            "args": list(args),
            "cwd": str(ROOT),
            "tokenizer": prod["tokenizer"],
            "model_name": f"g3-{name}-upstream-ports",
            "lib_dirs": list(prod["lib_dirs"]),
            "env": dict(prod["env"]),
        }
        p = OUT / f"qqG3-{name.upper()}.json"
        p.write_text(json.dumps(cfgs[name], indent=1) + "\n")
        json.loads(p.read_text())
        print("wrote", p, "args", len(args))
    a, b = cfgs["champion"], cfgs["candidate"]
    assert a["args"] == b["args"] and a["env"] == b["env"] and a["cwd"] == b["cwd"], "arms differ beyond exe"
    print("arms identical except exe: OK")
    print("dropped from the prod args:")
    for k, v in dropped:
        print(f"  {k}" + (f" {v}" if v is not None else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
