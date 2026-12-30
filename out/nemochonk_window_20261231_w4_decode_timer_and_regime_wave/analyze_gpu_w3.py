#!/usr/bin/env python3
import sys

def load(path):
    rows = []
    with open(path) as f:
        hdr = f.readline().strip().split(',')
        for line in f:
            parts = line.rstrip('\n').split(',')
            if len(parts) != len(hdr):
                continue
            rows.append(dict(zip(hdr, parts)))
    return rows

def num(v):
    try:
        return float(v)
    except Exception:
        return None

def main():
    path = sys.argv[1]
    rows = [r for r in load(path) if num(r.get('eng_read_bytes_mib', 'nan')) is not None and num(r['eng_read_bytes_mib']) >= 0]
    if not rows:
        print('no samples')
        return
    b2 = [num(r['c2_busy']) for r in rows if num(r['c2_busy']) is not None]
    b3 = [num(r['c3_busy']) for r in rows if num(r['c3_busy']) is not None]
    both = sum(1 for r in rows if (num(r['c2_busy']) or 0) > 50 and (num(r['c3_busy']) or 0) > 50)
    only3 = sum(1 for r in rows if (num(r['c2_busy']) or 0) <= 50 and (num(r['c3_busy']) or 0) > 50)
    only2 = sum(1 for r in rows if (num(r['c2_busy']) or 0) > 50 and (num(r['c3_busy']) or 0) <= 50)
    neither = len(rows) - both - only3 - only2
    sclk3 = {}
    for r in rows:
        v = r['c3_sclk']
        try:
            v = int(float(v))
        except Exception:
            continue
        sclk3[v] = sclk3.get(v, 0) + 1
    hwm = [num(r['eng_hwm_mib']) for r in rows if num(r['eng_hwm_mib']) is not None]
    swapnz = sum(1 for r in rows if num(r.get('eng_vmswap_kb', '0')) not in (None, 0))
    av = [num(r['avail_mib']) for r in rows if num(r['avail_mib']) is not None]
    v2 = [num(r['c2_vram_mib']) for r in rows if num(r['c2_vram_mib']) is not None]
    v3 = [num(r['c3_vram_mib']) for r in rows if num(r['c3_vram_mib']) is not None]
    print('samples %d from %s' % (len(rows), path))
    print('busy shares: both>50 %d (%.1f%%), only card3 %d (%.1f%%), only card2 %d (%.1f%%), neither %d (%.1f%%)' %
          (both, 100.0*both/len(rows), only3, 100.0*only3/len(rows), only2, 100.0*only2/len(rows), neither, 100.0*neither/len(rows)))
    if b2:
        print('card2 busy mean %.1f max %.0f' % (sum(b2)/len(b2), max(b2)))
    if b3:
        print('card3 busy mean %.1f max %.0f' % (sum(b3)/len(b3), max(b3)))
    print('card3 sclk dominant %s' % (sorted(sclk3.items(), key=lambda kv: -kv[1])[:4],))
    if hwm:
        print('engine VmHWM peak %.1f GiB' % (max(hwm)/1024.0))
    print('engine VmSwap nonzero samples %d' % swapnz)
    if av:
        print('MemAvailable min %d MiB' % int(min(av)))
    if v2 and v3:
        print('VRAM peak card2 %d MiB (headroom %d), card3 %d MiB (headroom %d)' %
              (int(max(v2)), 16368-int(max(v2)), int(max(v3)), 16368-int(max(v3))))

main()
