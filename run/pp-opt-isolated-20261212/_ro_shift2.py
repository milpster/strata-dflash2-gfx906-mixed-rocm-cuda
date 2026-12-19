
def load(p):
    t=[]
    for ln in open(p):
        s=ln.split()
        if len(s)>=2 and s[0]=='T':
            try: t.append(int(s[1]))
            except: pass
    return t
A='/mnt/srcds/Strata/run/pp-opt-isolated-20261212/runs/stage0_gate_r2a/tokens.txt'
B='/mnt/srcds/Strata/run/pp-opt-isolated-20261212/runs/stage0_gate_r2b/tokens.txt'
a=load(A); b=load(B)
print('len_a',len(a),'len_b',len(b))
cp=0
while cp<min(len(a),len(b)) and a[cp]==b[cp]: cp+=1
print('common_prefix_len',cp)
print('a[cp]',a[cp],'b[cp]',b[cp],'a[cp+1]',a[cp+1],'b[cp+1]',b[cp+1])

# R1: b[i]==a[i+1] over full overlap i=0..min(len_b,len_a-1)-1
N=min(len(b), len(a)-1)
m1=sum(1 for i in range(N) if b[i]==a[i+1])
brk1=next((i for i in range(N) if b[i]!=a[i+1]), None)
print('R1 b[i]==a[i+1] matches',m1,'of',N,'first_break',brk1, (f'b={b[brk1]} a_next={a[brk1+1]}' if brk1 is not None else ''))
# R1 restricted to i>=cp
m1b=sum(1 for i in range(cp,N) if b[i]==a[i+1])
brk1b=next((i for i in range(cp,N) if b[i]!=a[i+1]), None)
print('R1 from i>=cp matches',m1b,'of',N-cp,'first_break',brk1b,(f'b={b[brk1b]} a_next={a[brk1b+1]} b_next? a[{brk1b}]={a[brk1b]}' if brk1b is not None else ''))

# R2: a[i]==b[i+1]
M=min(len(a), len(b)-1)
m2=sum(1 for i in range(M) if a[i]==b[i+1])
brk2=next((i for i in range(M) if a[i]!=b[i+1]), None)
print('R2 a[i]==b[i+1] matches',m2,'of',M,'first_break',brk2)

# tail: does b end where a ended relative shift? compare a[k:] vs b[k+1:] for k>=cp
k=cp
same_tail=0; diff_tail=[]
while k<len(a)-1 and k<len(b):
    if a[k+1]==b[k]: same_tail+=1
    else:
        if len(diff_tail)<5: diff_tail.append((k,a[k+1],b[k]))
    k+=1
print('tail_from_cp matches',same_tail,'of',min(len(a)-1-cp,len(b)-cp),'first_diffs',diff_tail)

# what is a[-1] vs b around index len(a)
print('a[-1]',a[-1],'b[len_a-1]',b[len(a)-1],'b[len_a]',b[len(a)] if len(b)>len(a) else None)
