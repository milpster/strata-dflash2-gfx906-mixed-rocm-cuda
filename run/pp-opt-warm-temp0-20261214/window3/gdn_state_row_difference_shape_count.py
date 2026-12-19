import sys
from collections import Counter

ARMS = {
 'step2': '/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/step2_sequence_20261215_2/helper_mt_min_cpu0_retry/records',
 'boundary': '/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/boundary_capture_staged_engine_draft_on_2/helper_mt_min_cpu0_retry/records',
}
LEGS = ['leg_warmup', 'leg_warm_repeat_1', 'leg_warm_repeat_2']
PAIRS = [('leg_warmup','leg_warm_repeat_1'), ('leg_warmup','leg_warm_repeat_2'), ('leg_warm_repeat_1','leg_warm_repeat_2')]
ZERO = '8383'
BASE = {34: 23, 14: 13}

def parse(p):
    raw = open(p, 'rb').read().replace(b'\x00', b'')
    return [[t.decode() for t in ln.split(b'GDN_HASH', 1)[1].split()] for ln in raw.split(b'\n') if b'GDN_HASH' in ln]

def st(xs):
    return (min(xs), max(xs), round(sum(xs)/len(xs), 4), len(xs))

data = {}
for arm, d in ARMS.items():
    for leg in LEGS:
        data[(arm, leg)] = parse(d + '/' + leg + '.engine-log.txt')

print('S1 LINES_AND_WIDTHS')
for k in sorted(data):
    L = data[k]
    print(' ', k[0], k[1], 'lines', len(L), 'widths', dict(sorted(Counter(len(x) for x in L).items())),
          'strict_alternate', all(len(L[i]) != len(L[i+1]) for i in range(len(L)-1)))

print('S2 ALIGNED_WIDTH_MISMATCHES')
for arm in ARMS:
    for a, b in PAIRS:
        print(' ', arm, a, b, sum(1 for i in range(40) if len(data[(arm,a)][i]) != len(data[(arm,b)][i])))

print('S3 UNIFORM_ZERO_LINES')
for k in sorted(data):
    u = {}
    for i, ln in enumerate(data[k], 1):
        w = len(ln)
        if all(ln[p] == ZERO for p in range(BASE[w], w)):
            u.setdefault(w, []).append(i)
    print(' ', k[0], k[1], 'w34', u.get(34), 'w14', u.get(14),
          'zero_tokens_total', sum(1 for ln in data[k] for v in ln if v == ZERO),
          'lines_with_any_zero', sum(1 for ln in data[k] if any(v == ZERO for v in ln)))

print('S4 SAME_WIDTH_PAIRS_BASE_IDENTICAL_TAIL_DIFFERS')
for k in sorted(data):
    L = data[k]
    found = {34: [], 14: []}
    for i in range(len(L)):
        for j in range(i+1, len(L)):
            if len(L[i]) != len(L[j]):
                continue
            w = len(L[i])
            if all(L[i][p] == L[j][p] for p in range(BASE[w])) and any(L[i][p] != L[j][p] for p in range(BASE[w], w)):
                found[w].append((i+1, j+1))
    print(' ', k[0], k[1], 'w34_n', len(found[34]), found[34], 'w14_n', len(found[14]), found[14])

print('S5 UNIQUE_LINES_PER_LEG')
for k in sorted(data):
    print(' ', k[0], k[1], 'unique', len(set(tuple(x) for x in data[k])), 'of', len(data[k]))

print('S6 TALLY_BASE_ONLY')
for arm in ARMS:
    for a, b in PAIRS:
        La, Lb = data[(arm, a)], data[(arm, b)]
        tot = diff = 0
        per = []
        w_per = {34: [], 14: []}
        sets = {34: Counter(), 14: Counter()}
        agree_pos = Counter(); seen_pos = Counter()
        for i in range(40):
            ra, rb = La[i], Lb[i]
            w = len(ra)
            d = [p for p in range(BASE[w]) if ra[p] != rb[p]]
            for p in range(BASE[w]):
                seen_pos[p] += 1
                if ra[p] == rb[p]:
                    agree_pos[p] += 1
            tot += BASE[w]; diff += len(d); per.append(len(d)); w_per[w].append(len(d))
            sets[w][tuple(d)] += 1
        print(' ', arm, a, 'vs', b, 'compared', tot, 'differ', diff, 'frac', round(diff/tot, 6),
              'agree', tot - diff, 'per_line', st(per), 'w34', st(w_per[34]), 'w14', st(w_per[14]),
              'distinct_sets34', len(sets[34]), 'distinct_sets14', len(sets[14]))
        print('    distinct_sets34_detail', {str(kk): v for kk, v in sets[34].items()})
        print('    distinct_sets14_detail', {str(kk): v for kk, v in sets[14].items()})
        print('    agree_by_pos', {p: agree_pos[p] for p in sorted(seen_pos) if agree_pos[p]})

print('S7 TALLY_ALL_POSITIONS')
for arm in ARMS:
    for a, b in PAIRS:
        La, Lb = data[(arm, a)], data[(arm, b)]
        tot = diff = 0; per = []
        for i in range(40):
            ra, rb = La[i], Lb[i]
            w = len(ra)
            d = sum(1 for p in range(w) if ra[p] != rb[p])
            tot += w; diff += d; per.append(d)
        print(' ', arm, a, 'vs', b, 'compared', tot, 'differ', diff, 'frac', round(diff/tot, 6),
              'per_line', st(per), 'observed_agreements', tot - diff, 'chance_agreements', round(tot/65536, 5))

print('S8 NON_FORCED_AGREEMENTS_BASE')
for arm in ARMS:
    for a, b in PAIRS:
        La, Lb = data[(arm, a)], data[(arm, b)]
        cnt = Counter()
        for i in range(40):
            ra, rb = La[i], Lb[i]
            w = len(ra)
            for p in range(BASE[w]):
                if ra[p] == rb[p] and not (ra[p] == ZERO and rb[p] == ZERO):
                    cnt[p] += 1
        print(' ', arm, a, 'vs', b, dict(sorted(cnt.items())), 'total', sum(cnt.values()))

print('S9 POS0_AGREEMENT_LINE_INDICES')
for arm in ARMS:
    for a, b in PAIRS:
        w34 = [i+1 for i in range(40) if len(data[(arm,a)][i]) == 34 and data[(arm,a)][i][0] == data[(arm,b)][i][0]]
        w14 = [i+1 for i in range(40) if len(data[(arm,a)][i]) == 14 and data[(arm,a)][i][0] == data[(arm,b)][i][0]]
        print(' ', arm, a, 'vs', b, 'w34_lines', w34, 'n', len(w34), 'w14_lines', w14, 'n', len(w14))

print('S10 LINE1_ENTRY0')
for k in sorted(data):
    print(' ', k[0], k[1], 'line1_entry0', data[k][0][0], 'line1_w', len(data[k][0]))
