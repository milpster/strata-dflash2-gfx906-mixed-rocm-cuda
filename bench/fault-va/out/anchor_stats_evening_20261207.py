#!/usr/bin/env python3
# anchor_stats_after_20261207.py - 6.4/6.5/5 stats for the STRATA_GEN_ANCHOR=1 region
import re, statistics as st, json, sys
SPL="bench/fault-va/out/anchor-splits-evening-20261207.txt"
ANC="bench/fault-va/out/anchor-lines-evening-20261207.txt"
sp=re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)")
reqs=[]
for line in open(SPL):
    m=sp.search(line)
    if m:
        p,r,rd,rt,rtps,g,gt,gtps=m.groups()
        reqs.append(dict(p=int(p),r=int(r),rd=int(rd),g=int(g),gtps=float(gtps),raw=line.strip()))
tp=sum(x["p"] for x in reqs); trd=sum(x["rd"] for x in reqs); tr=sum(x["r"] for x in reqs)
cont=[x for x in reqs if x["r"]>0]
gaps=[x["p"]-x["r"] for x in cont]
print("=== 6.4 ===")
print("requests:",len(reqs))
print("total prompt tokens:",tp)
print("total reused tokens:",tr)
print("total read tokens:",trd)
print("read fraction: %.4f%%"%(100*trd/tp))
print("continuations (reused>0):",len(cont))
if gaps:
    print("mean gap: %.1f"%st.mean(gaps))
    print("median gap: %.1f"%st.median(gaps))
    print("min gap:",min(gaps)," max gap:",max(gaps))
print("5 smallest-gap continuations (verbatim):")
for x in sorted(cont,key=lambda x:x["p"]-x["r"])[:5]:
    print("  gap=%5d | %s"%(x["p"]-x["r"],x["raw"]))
print("\n=== 6.5 sub-16384 requests ===")
small=[x for x in reqs if x["p"]<16384]
print("sub-16k requests:",len(small))
for x in small:
    print("  prompt=%6d reused=%6d read=%6d gen=%4d gen_tps=%.1f"%(x["p"],x["r"],x["rd"],x["g"],x["gtps"]))
ap=re.compile(r"anchor at (\d+) tokens")
anchor_prompts=[]
pair=targetonly=skipped=0
costs=[]; side=set()
for line in open(ANC):
    m=ap.search(line)
    if m: anchor_prompts.append(int(m.group(1)))
    if "pair captured" in line: pair+=1
    if "not legal here, target-only" in line: targetonly+=1
    if "skipped" in line: skipped+=1
    c=re.search(r"in ([\d.]+) ms",line)
    if c and "anchor at" in line: costs.append(float(c.group(1)))
    s=re.search(r"sidecar (\d+) MiB",line)
    if s: side.add(s.group(1))
print("anchor 'anchor at' lines:",len(anchor_prompts)," min anchor prompt:",min(anchor_prompts) if anchor_prompts else None)
print("sub-16k anchors:",[p for p in anchor_prompts if p<16384])
print("\n=== 5 anchor summary ===")
print("pair captured:",pair," not legal here target-only:",targetonly," skipped:",skipped)
if costs: print("mean anchor cost: %.1f ms (n=%d, min %.1f max %.1f)"%(st.mean(costs),len(costs),min(costs),max(costs)))
print("sidecar sizes seen:",sorted(side))
