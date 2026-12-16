import importlib.util, json, sys
from pathlib import Path

ARM = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/control_arm_three_warm_legs_fresh_boot_20261216")
SRC = ARM / "run_warm_temp0_ladder.boundary_candidate.exported.py"

spec = importlib.util.spec_from_file_location("lane", SRC)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

m.OUT = ARM
m.BOUNDARY_CAPTURE = True
m.BOUNDARY_VARIANT = "helper_mt_min_cpu0"
m.DRAFTING = "on"

cmd = sys.argv[1]

if cmd == "boot":
    ident = m.boot(ARM, "helper_mt_min_cpu0")
    print("BOOT_IDENTITY_OK")
    print(json.dumps({"engine": ident["engine"], "helper_disk_sha256": ident["helper_disk_sha256"],
                      "rocblas_mapped": ident["rocblas_mapped"],
                      "health": ident["health"]["status"],
                      "started_lines": ident["started_lines"]}, indent=1))
elif cmd == "legs":
    records = m.run_legs(ARM)
    verdict = m.judge(records, ARM)
    (ARM / "records" / "judge.json").write_text(json.dumps(verdict, indent=1))
    print("JUDGE")
    print(json.dumps(verdict, indent=1))
else:
    print("usage: driver.py boot|legs")
    sys.exit(2)
