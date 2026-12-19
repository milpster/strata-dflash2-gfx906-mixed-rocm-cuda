import re, os

logs = [
 "bench/fault-va/out/gpu-stage-profile-20261208/a1-clean/logs/cmp-champ.engine.log",
 "bench/fault-va/out/gpu-stage-profile-20261208/a2-profile/logs/cmp-champ.engine.log",
]
pat = re.compile(r"(\d+) helper-resident")
for p in logs:
    raw = open(p, "rb").read()
    txt = raw.replace(b"\x00", b"").decode("utf-8", "replace")
    boots = txt.count("engine started:")
    occ = [l for l in txt.splitlines() if "helper-resident" in l]
    print("##", p)
    print("  boots=%d helper-resident-lines=%d all-pattern-hits=%s" % (boots, len(occ), pat.findall(txt)))
    for l in occ:
        print("   |", l[:150])
    print("  residency_of() ->", (pat.findall(txt)[-1] if pat.findall(txt) else "n/a"))
