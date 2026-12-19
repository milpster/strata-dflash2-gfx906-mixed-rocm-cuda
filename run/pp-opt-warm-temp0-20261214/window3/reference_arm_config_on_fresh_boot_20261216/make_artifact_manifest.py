import hashlib
from pathlib import Path

ARM = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/reference_arm_config_on_fresh_boot_20261216")
NL = chr(10)
rows = []
for p in sorted(ARM.rglob("*")):
    if not p.is_file():
        continue
    rel = p.relative_to(ARM)
    if "__pycache__" in str(rel):
        continue
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    rows.append(h.hexdigest() + "  " + str(p.stat().st_size).rjust(10) + "  " + str(rel))
header = "sha256  bytes  path (all artifacts of the 2026-12-16 reference-config-on-fresh-boot arm, sorted by path)"
text = NL.join([header] + rows) + NL
(ARM / "records" / "artifact_sha256_manifest.txt").write_text(text)
print(text)
