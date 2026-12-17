import json
rec = json.load(open("bench/fault-va/out/gpu-stage-profile-20261208/a1-clean/records/cmp-champ-p1-pp80k.json"))
elog = rec["elog"]
a = rec.get("elog_start")
raw = open(elog, "rb").read()
off = raw.find(b"helper-resident")
print("elog_start =", a)
print("cold-fill offset =", off, "| precedes slice:", off < (a or 0))
print("slice contains it:", b"helper-resident" in raw[a:a + 400000])
