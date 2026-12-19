import json
a=json.load(open("/mnt/srcds/Strata/prod-config-20261208-park-gain-60000-ram-2048-armed.json"))
c=json.load(open("/mnt/srcds/Strata/prod-config-20261209-convfix-k1.json"))
def walk(o,path=""):
    if isinstance(o,dict):
        for k,v in o.items():
            yield from walk(v,path+"/"+str(k))
    elif isinstance(o,list):
        for i,v in enumerate(o):
            yield from walk(v,path+"/"+str(i))
    elif isinstance(o,str):
        yield path,o
print("--- refs to run/candidate-pin in convfix config ---")
for p,v in walk(c):
    if "candidate-pin" in v: print(p,"=",v)
print("--- env diff ---")
ea=a.get("env") or {}; ec=c.get("env") or {}
for k in sorted(set(ea)|set(ec)):
    if ea.get(k)!=ec.get(k): print("DIFF",k,"armed=",ea.get(k),"convfix=",ec.get(k))
print("env keys",len(ec),"identical:",ea==ec)
print("--- field diff ---")
for k in sorted(set(a)|set(c)):
    if a.get(k)!=c.get(k):
        av,cv=a.get(k),c.get(k)
        if k=="args":
            d=[i for i,(x,y) in enumerate(zip(av,cv)) if x!=y]
            print("args differ at",d,"lens",len(av),len(cv))
        else:
            print("DIFF",k,"| armed:",repr(av)[:200],"| convfix:",repr(cv)[:200])
