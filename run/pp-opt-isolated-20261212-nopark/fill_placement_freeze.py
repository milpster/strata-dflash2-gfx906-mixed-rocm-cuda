#!/usr/bin/env python3
import json
from pathlib import Path

ROOT = Path("/mnt/srcds/Strata/run/pp-opt-isolated-20261212-nopark")
ARMS = [
    "arms/part3c_simt1.json",
    "arms/part3c_simt2.json",
    "arms/part3d_down_dense_tuned.json",
    "arms/part3e_swizzle.json",
    "arms/part3e_swizzle_reduce12.json",
]
FILL = "freeze_via_warm_repeat_determinism_flag; engine-internal; argv freeze flags intentionally absent"

for rel in ARMS:
    p = ROOT / rel
    raw = p.read_text(encoding="utf-8")
    arm = json.loads(raw)
    assert arm["reproducibility"]["placement_freeze_key"] == "placement_freeze_window3", rel
    assert arm.get("placement_freeze_window3") == [], rel
    arm["placement_freeze_window3"] = FILL
    p.write_text(json.dumps(arm, indent=1) + "\n", encoding="utf-8")
    print(f"filled {rel}")
print("done")
