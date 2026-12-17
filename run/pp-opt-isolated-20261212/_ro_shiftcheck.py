
import json

def load(p):
    toks = []
    with open(p) as f:
        for ln in f:
            s = ln.strip()
            if not s: continue
            parts = s.split()
            if parts[0] == 'T' and len(parts) >= 2:
                try: toks.append(int(parts[1]))
                except ValueError: pass
    return toks

a = load('/mnt/srcds/Strata/run/pp-opt-isolated-20261212/runs/stage0_gate_r2a/tokens.txt')
b = load('/mnt/srcds/Strata/run/pp-opt-isolated-20261212/runs/stage0_gate_r2b/tokens.txt')
print('len_a', len(a), 'len_b', len(b))

# common prefix
i = 0
while i < min(len(a), len(b)) and a[i] == b[i]:
    i += 1
print('common_prefix_len', i)
if i < min(len(a), len(b)):
    print('first mismatch idx', i, 'a[i]', a[i], 'b[i]', b[i])

# shift relation: a[x] == b[x-1] for x>=1 over overlap of shifted compare
# Compare a[1:] vs b[0:] i.e. a[x] == b[x-1]
n = min(len(a), len(b)+0)
cnt = 0
firstbreak = None
for x in range(1, len(b)+1):
    if x < len(a):
        if a[x] == b[x-1]:
            cnt += 1
        elif firstbreak is None:
            firstbreak = x
print('shift_matches a[x]==b[x-1] count', cnt)
print('shift_total_compared', min(len(a)-1, len(b)))
print('shift_first_break', firstbreak, ('a[x]='+str(a[firstbreak]) if firstbreak else ''), ('b[x-1]='+str(b[firstbreak-1]) if firstbreak else ''))

# also check the reverse: b[x]==a[x-1]
cnt2 = 0
firstbreak2 = None
for x in range(1, len(a)+1):
    if x < len(b):
        if b[x] == a[x-1]:
            cnt2 += 1
        elif firstbreak2 is None:
            firstbreak2 = x
print('shift_matches b[x]==a[x-1] count', cnt2)
print('shift2_total_compared', min(len(b)-1, len(a)))
print('shift2_first_break', firstbreak2)
