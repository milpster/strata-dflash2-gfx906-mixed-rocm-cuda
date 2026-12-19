import re,sys,collections
p="logs/engine-prod-faultval-pin.log"
pat=re.compile(rb"pool_base=0x([0-9a-fA-F]+)")
n=0;top=0;buckets=collections.Counter()
with open(p,"rb") as f:
    for line in f:
        if b"pool_base=" not in line: continue
        m=pat.search(line)
        if not m: continue
        base=int(m.group(1),16)
        # sample every 512th to bound work
        n+=1
        if n%512: continue
        o=base%(2*1024*1024)
        buckets[o//(256*1024)]+=1
        if o>=3*(2*1024*1024)//4: top+=1
s=sum(buckets.values())
print("pool-base samples", s, "top-quarter", top, "%.1f%%"%(100.0*top/s) if s else "")
print("per 256KiB block:", [100.0*buckets[i]/s for i in range(8)] if s else "")
