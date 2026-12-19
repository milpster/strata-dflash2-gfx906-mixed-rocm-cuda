#!/usr/bin/env python3
# Compare OLD vs NEW gate on PARSEABLE-record paths: codes 0/2/3/4/5 must be identical.
import json, os, shutil, subprocess, sys
ROOT="/mnt/srcds/Strata"; D=os.path.join(ROOT,"run/a1-audit-20261208/parse_fix_audit")
OLD=os.path.join(D,"gate_old.py"); NEW=os.path.join(ROOT,"bench/fault-va/speed_window_leg_gate.py")
GOOD=os.path.join(ROOT,"bench/fault-va/out/speed-window-20261208/.gate-proof/dec08-lent2-prefill.json")
BLOG=os.path.join(ROOT,"bench/fault-va/out/speed-window-20261208/logs/speed-lent2-boot.log")
def run(gate,rec,blog=BLOG,bs=0,be=1):
    p=subprocess.run([sys.executable,gate,"--record",rec,"--blog",blog,"--bs",str(bs),"--wait-seconds","0"]+([] if be is None else ["--be",str(be)]),capture_output=True,text=True)
    return p.returncode
def copy(tag):
    p=os.path.join(D,tag+".json")
    for s in ("",".INVALID"):
        try: os.remove(p+s)
        except FileNotFoundError: pass
    shutil.copyfile(GOOD,p); return p
print("case                 OLD NEW")
p=copy("p_clean"); print(f"{'clean':20s} {run(OLD,p,bs=0,be=1)}   {run(NEW,p,bs=0,be=1)}")
p=copy("p_missing"); print(f"{'missing-record':20s} {run(OLD,p+'.nope')}   {run(NEW,p+'.nope')}")
p=copy("p_truncslice"); print(f"{'truncated-slice':20s} {run(OLD,p,be=10**12)}   {run(NEW,p,be=10**12)}")
p=copy("p_emptyslice"); print(f"{'empty-slice':20s} {run(OLD,p,bs=0,be=0)}   {run(NEW,p,bs=0,be=0)}")
p=copy("p_unreadblog"); print(f"{'unreadable-blog':20s} {run(OLD,p,blog='/nonexistent/x.log')}   {run(NEW,p,blog='/nonexistent/x.log')}")
# foreign: synthesize done line
raw=open(BLOG,'rb').read()
junk=b"[strata] done: 1 tokens in 1 s SYNTHETIC\n"
synth=os.path.join(D,"synth.log"); open(synth,'wb').write(raw[:0]+junk+raw)
p=copy("p_foreign"); print(f"{'foreign':20s} {run(OLD,p,blog=synth,bs=0,be=len(junk))}   {run(NEW,p,blog=synth,bs=0,be=len(junk))}")
# short: duplicate requests
p=copy("p_short"); d=json.load(open(p)); d["requests"]=d["requests"]*2; json.dump(d,open(p,"w"))
print(f"{'done<expected':20s} {run(OLD,p,bs=0,be=1)}   {run(NEW,p,bs=0,be=1)}")
