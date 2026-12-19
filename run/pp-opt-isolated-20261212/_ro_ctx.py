
def load(p):
    t=[]
    for ln in open(p):
        s=ln.split()
        if len(s)>=2 and s[0]=='T':
            try: t.append(int(s[1]))
            except: pass
    return t
a=load('/mnt/srcds/Strata/run/pp-opt-isolated-20261212/runs/stage0_gate_r2a/tokens.txt')
b=load('/mnt/srcds/Strata/run/pp-opt-isolated-20261212/runs/stage0_gate_r2b/tokens.txt')
print('A 0..32', a[:33])
print('B 0..32', b[:33])
# longest common subsequence length around the divergence to show partial re-alignment vs pure insertion
def lcs_len(x,y):
    px=len(x); py=len(y)
    prev=[0]*(py+1)
    for i in range(1,px+1):
        cur=[0]*(py+1)
        xi=x[i-1]
        for j in range(1,py+1):
            cur[j]=prev[j-1]+1 if xi==y[j-1] else max(prev[j],cur[j-1])
        prev=cur
    return prev[py]
# use a bounded window to keep it cheap
print('LCS(a[0:60],b[0:60])=',lcs_len(a[:60],b[:60]))
# how far does the pure-insertion hypothesis a[:7]+a[8:] == b[:len(a)-1] hold?
hyp = a[:7]+a[8:]
n=min(len(hyp),len(b))
eq=sum(1 for i in range(n) if hyp[i]==b[i])
print('pure-insertion a-minus-16315 equals b positions:', eq, 'of', n)
brk=next((i for i in range(n) if hyp[i]!=b[i]),None)
print('pure-insertion first mismatch at',brk, 'hyp',hyp[brk] if brk is not None else None,'b',b[brk] if brk is not None else None)
