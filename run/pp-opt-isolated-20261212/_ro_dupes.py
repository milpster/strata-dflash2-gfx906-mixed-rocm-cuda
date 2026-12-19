
def load(p):
    t=[]
    for ln in open(p):
        s=ln.split()
        if len(s)>=2 and s[0]=='T':
            try: t.append(int(s[1]))
            except: pass
    return t
for tag,p in [('r2a','/mnt/srcds/Strata/run/pp-opt-isolated-20261212/runs/stage0_gate_r2a/tokens.txt'),
              ('r2b','/mnt/srcds/Strata/run/pp-opt-isolated-20261212/runs/stage0_gate_r2b/tokens.txt')]:
    raw=open(p).read().splitlines()
    a=load(p)
    adj=[i for i in range(1,len(a)) if a[i]==a[i-1]]
    print(tag,'total_lines',len(raw),'parsed_T',len(a),'adjacent_dupes',len(adj),'first_adj_idx',adj[:5])
    # also count any line not matching 'T <int>'
    bad=[ (n+1,repr(l)) for n,l in enumerate(raw) if not (len(l.split())>=2 and l.split()[0]=='T' and l.split()[1].lstrip('-').isdigit())]
    print(tag,'non_T_lines',len(bad),bad[:5])
