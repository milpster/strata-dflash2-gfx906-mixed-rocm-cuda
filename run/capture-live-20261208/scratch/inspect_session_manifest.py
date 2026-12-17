#!/usr/bin/env python3
"""Read-only inspector for Strata v2 session files (conversation cache generations).

Reproduces manifest_v2_impl / read_v2_impl from src/core/conversation_file.cpp
(commit f237b1573d) without writing anything: same header checks, same manifest
checks, same directory/size agreement, same region table + checksums.

Usage: inspect_session_manifest.py FILE [--max-tokens N] [--max-checkpoints N] [--max-stages N]
"""
import sys, struct, hashlib

P1=0x9E3779B185EBCA87; P2=0xC2B2AE3D27D4EB4F; P3=0x165667B19E3779F9
P4=0x85EBCA77C2B2AE63; P5=0x27D4EB2F165667C5
M=(1<<64)-1
def rotl(x,r): return ((x<<r)|(x>>(64-r)))&M
def round1(acc,w): return (rotl((acc+w*P2)&M,31)*P1)&M

class Hasher:
    def __init__(self,seed=0):
        self.l=[(seed+P1+P2)&M,(seed+P2)&M,seed&M,(seed-P1)&M]
        self.pend=b""; self.total=0
    def block(self,p):
        for i in range(4): self.l[i]=round1(self.l[i],struct.unpack_from("<Q",p,8*i)[0])
    def update(self,data):
        self.total+=len(data); buf=self.pend+data; i=0
        while len(buf)-i>=32: self.block(buf[i:i+32]); i+=32
        self.pend=buf[i:]
    def digest(self):
        h=(rotl(self.l[0],1)+rotl(self.l[1],7)+rotl(self.l[2],12)+rotl(self.l[3],18))&M
        for l in self.l:
            h^=round1(0,l); h=(h*P1+P4)&M
        h=(h+self.total)&M
        p=self.pend; i=0
        while len(p)-i>=8: h^=round1(0,struct.unpack_from("<Q",p,i)[0]); h=(rotl(h,27)*P1+P4)&M; i+=8
        while i<len(p): h^=p[i]*P5; h=(rotl(h,11)*P1)&M; i+=1
        h^=h>>33; h=(h*P2)&M; h^=h>>29; h=(h*P3)&M; h^=h>>32
        return h

def h64(b,seed=0):
    x=Hasher(seed); x.update(b); return x.digest()

MAGIC=b"STRSESS\x02"; END=b"STRSEND\x02"
KH=64; KT=32

def main():
    path=sys.argv[1]
    lim={"max_tokens":2**31,"max_checkpoints":2**31,"max_stages":64,
         "max_manifest_bytes":2**40,"max_regions":2**31}
    i=2
    while i<len(sys.argv):
        k=sys.argv[i].lstrip("-").replace("-","_"); lim[k]=int(sys.argv[i+1]); i+=2
    f=open(path,"rb",buffering=0)
    import os
    size=os.fstat(f.fileno()).st_size
    rep=[]
    def bad(msg): rep.append(("REFUSE",msg))
    h=f.read(KH)
    if len(h)<KH: bad("file shorter than header"); print(rep); return
    magic=h[:8]; version,hsize=struct.unpack_from("<II",h,8)
    model,config,payload,mbytes,r1,hh=struct.unpack_from("<QQQQQQ",h,16)
    rows=[("file",path),("size",size),("magic",magic),("version",version),("hsize",hsize),
          ("model",model),("config",config),("payload",payload),("manifest_bytes",mbytes),
          ("r1",r1),("header_hash",hh),("header_hash_calc",h64(h[:56]))]
    if magic!=MAGIC: bad("not a Strata v2 session file (magic)")
    if hh!=h64(h[:56]): bad("header checksum mismatch")
    if version!=2: bad("unsupported version")
    if hsize!=KH or r1: bad("invalid header fields")
    if size<KH+KT: bad("size below minimum")
    if payload>size-KH-KT or mbytes>size-KH-KT: bad("size does not match the header")
    if mbytes>lim["max_manifest_bytes"]: bad("manifest over max_manifest_bytes")
    md=f.read(mbytes)
    # sections
    off=0; seen=0; info={}
    while True:
        tag,body=struct.unpack_from("<IQ",md,off); off+=12
        if tag==0:
            if body: bad("terminator names bytes")
            break
        sec=md[off:off+body]; off+=body
        if tag==0x5459414C:   # layout
            geom=struct.unpack_from("<18q",sec,0)
            n=struct.unpack_from("<Q",sec,18*8)[0]
            stages=[struct.unpack_from("<qqq",sec,18*8+8+24*j) for j in range(min(n,64))]
            info["stages"]=n; info["geometry"]=geom; info["stage0"]=stages[0] if stages else None
            if n>lim["max_stages"]: bad(f"layout names {n} stages over max_stages")
        elif tag==0x54465244:  # draft
            info["draft"]=struct.unpack_from("<qQqqqqq",sec,0)
        elif tag==0x4E4B4F54:  # tokens
            cvec=struct.unpack_from("<Q",sec,0)[0]
            info["tokens"]=(body-16)//4; info["cvec"]=cvec
        elif tag==0x47414D49:  # images
            info["images"]=struct.unpack_from("<Q",sec,0)[0]
        elif tag==0x54535043:  # checkpoints
            n=struct.unpack_from("<Q",sec,0)[0]; info["checkpoints"]=n
            cks=[struct.unpack_from("<QQQq"+"q"*7+"QQQ"+"q"*7,sec,8+104*j) for j in range(min(n,64))]
            info["ckpt_prefixes"]=[c[0] for c in cks]
            info["ckpt_pairs"]=sum(1 for c in cks if c[17])   # ring_id
        elif tag==0x4B534452:  # regions
            n=struct.unpack_from("<Q",sec,0)[0]; info["regions"]=n
            tot=0; kinds={}
            for j in range(n):
                k=struct.unpack_from("<q",sec,8+56*j)[0]; b=struct.unpack_from("<Q",sec,8+56*j+40)[0]
                tot+=b; kinds[k]=kinds.get(k,0)+1
            info["region_bytes"]=tot; info["region_kinds"]=kinds
        if off>len(md): bad("manifest section overruns"); break
    if off!=len(md): bad(f"manifest parse stopped at {off} of {len(md)}")
    tok=info.get("tokens",0); ck=info.get("checkpoints",0); st=info.get("stages",0)
    if tok>lim["max_tokens"]: bad(f"tokens {tok} over max_tokens {lim['max_tokens']}")
    if ck>lim["max_checkpoints"]: bad(f"checkpoints {ck} over max_checkpoints {lim['max_checkpoints']}")
    if info.get("regions",0)>lim["max_regions"]: bad(f"regions {info['regions']} over max_regions")
    table_bytes=8+8*info.get("regions",0)
    if info.get("region_bytes",0)!=payload-mbytes: bad("region bytes != payload - manifest_bytes")
    if KH+payload+table_bytes+KT!=size: bad(f"size {size} != {KH+payload+table_bytes+KT} from directory")
    # region table + checksums
    f.seek(KH+payload)
    tb=f.read(table_bytes)
    tcount=struct.unpack_from("<Q",tb,0)[0]
    if tcount!=info.get("regions"): bad(f"table names {tcount} regions, manifest {info.get('regions')}")
    th=h64(tb)
    t=f.read(KT) if False else None
    f.seek(size-KT); t=f.read(KT)
    ph,mh,thf=struct.unpack_from("<QQQ",t,0); end=t[24:]
    mh_calc=h64(md)
    if mh!=mh_calc: bad("manifest checksum mismatch")
    if thf!=th: bad("region table checksum mismatch")
    if end!=END: bad("bad committed marker")
    rows += [("manifest_len_calc_ok",None)]
    for k,v in info.items(): rows.append((k,v))
    rows += [("table_count",tcount),("manifest_hash",mh),("manifest_hash_calc",mh_calc),
             ("table_hash",thf),("table_hash_calc",th),("committed_marker",end),("payload_hash",ph)]
    for k,v in rows: print(f"{k}\t{v}")
    print("VERDICT\t" + ("REFUSE" if any(r[0]=="REFUSE" for r in rep) else "ACCEPT"))
    for r in rep: print("WHY\t%s"%r[1])

main()
