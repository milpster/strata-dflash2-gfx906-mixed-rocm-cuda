import re, sys
elog = "bench/fault-va/out/gpu-stage-profile-20261208/a1-clean/logs/cmp-champ.engine.log"
raw = open(elog, "rb").read().replace(b"\x00", b"").decode("utf-8", "replace")
line = [l for l in raw.splitlines() if "streamed set" in l]
print("lines:", len(line))
if line:
    print("verbatim:", line[-1][:180])
    print("residency_of pattern hits:", re.findall(r"\((\d+) helper-resident", raw)[-3:])
    print("fixed pattern hits:", re.findall(r"(\d+) helper-resident", raw)[-3:])
