import json
d=json.load(open("/mnt/srcds/Strata/prod-config-20261209-convfix-k1.json"))
a=d["args"]
print("nargs",len(a))
for i,x in enumerate(a):
    if str(x) in ("--prefill","--ctx","--max-ctx","--prompt-cache-spread"):
        print(i,x,"->",a[i+1] if i+1<len(a) else None)
print("ctx_like",[x for x in a if "ctx" in str(x) or "context" in str(x)])
