import re,collections,sys
p="logs/engine-prod-faultval-pin.log"
M=2*1024*1024
ptr=re.compile(rb"ptr=0x([0-9a-fA-F]+)")
bywhere=collections.defaultdict(lambda:[0,0,collections.Counter()])
n=0
with open(p,"rb") as f:
    for line in f:
        if b"strata ptr-guard:" not in line: continue
        m=ptr.search(line)
        if not m: continue
        w=re.search(rb"where=(\S+)",line)
        w=w.group(1).decode() if w else "?"
        v=int(m.group(1),16); o=v%M
        e=bywhere[w]; e[0]+=1
        if o>=3*M//4: e[1]+=1
        e[2][o//(256*1024)]+=1
        n+=1
print("total",n)
for w,(c,t,b) in sorted(bywhere.items(), key=lambda kv:-kv[1][0])[:8]:
    s=sum(b.values())
    print("%-32s n=%-8d top_q=%5.1f%%  blocks=%s"%(w,c,100.0*t/c if c else 0,[round(100.0*b[i]/s,1) for i in range(8)]))
