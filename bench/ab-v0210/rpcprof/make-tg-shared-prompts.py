#!/usr/bin/env python3
# make-tg-shared-prompts.py - the SHARED prompt files for the atomics pin clean TG window.
# Deterministic: the ab9 driver's own seeded filler (rng 1729) with a FIXED shared tag
# (arm=ATOMICS-TG-SHARED), so BOTH arms see identical bytes: identical tokens, identical KV,
# and at temp 0 identical replies - generation length and draft acceptance paired by design.
# usage: make-tg-shared-prompts.py [OUT_DIR]
import hashlib, pathlib, sys
sys.path.insert(0, "/mnt/srcds/Strata/bench/ab-v0210/rpcprof")
from ab9_driver import build_prompt
ARM = "ATOMICS-TG-SHARED"
OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
    "/mnt/srcds/Strata/bench/ab-v0210/rpcprof/out/ab9-atomics-pin-tg-20261205/prompts")
SHAPES = {"warm": 512, "tg16k": 88400, "tg64k": 354000, "tg180k": 995000}
OUT.mkdir(parents=True, exist_ok=True)
for leg, size in SHAPES.items():
    p = build_prompt(ARM, leg, size)
    b = p.encode()
    assert len(b) == size, (leg, len(b), size)
    (OUT / f"{leg}.txt").write_bytes(b)
    print(f"{leg}: {size} B sha256={hashlib.sha256(b).hexdigest()}")
