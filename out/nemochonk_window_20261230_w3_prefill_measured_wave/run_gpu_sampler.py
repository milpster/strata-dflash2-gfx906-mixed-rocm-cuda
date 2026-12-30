#!/usr/bin/env python3
import os, sys, time

OUT = sys.argv[1]
DUR = float(sys.argv[2]) if len(sys.argv) > 2 else 3600.0
INT = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
PIDF = '/mnt/srcds/land-nemochonk/merge/run/nemochonk-probe-8010.pid'
SELFPID = OUT + '.pid'
open(SELFPID, 'w').write(str(os.getpid()))
HZ = os.sysconf('SC_CLK_TCK')
CARDS = ('card2', 'card3')
BASE = {'card2': '/sys/class/drm/card2/device', 'card3': '/sys/class/drm/card3/device'}
HWMON = {'card2': '/sys/class/drm/card2/device/hwmon/hwmon5', 'card3': '/sys/class/drm/card3/device/hwmon/hwmon6'}

def rd(p):
    try:
        with open(p) as f:
            return f.read().strip()
    except Exception:
        return ''

def dpm(card, name):
    got = '-1'
    for line in rd(BASE[card] + '/' + name).splitlines():
        if '*' in line:
            got = line.split(':')[0].strip()
    return got

def mib(path):
    v = rd(path)
    try:
        return '%d' % (int(v) // 1048576)
    except Exception:
        return '-1'

def pid_of():
    return ''.join(ch for ch in rd(PIDF) if ch.isdigit())

def status(pid):
    st = rd('/proc/%s/status' % pid)
    d = {}
    for line in st.splitlines():
        k, _, v = line.partition(':')
        d[k] = v.split()[0] if v.split() else ''
    return d

def io(pid):
    d = {}
    for line in rd('/proc/%s/io' % pid).splitlines():
        k, _, v = line.partition(': ')
        d[k] = v.strip()
    return d

def meminfo():
    d = {}
    for line in rd('/proc/meminfo').splitlines():
        k, v = line.split(':', 1)
        d[k] = int(v.split()[0])
    return d.get('MemAvailable', 0) // 1024, (d.get('SwapTotal', 0) - d.get('SwapFree', 0)) // 1024

hdr = ['t', 'epoch', 'elapsed_s', 'c2_busy', 'c3_busy', 'c2_power_w', 'c3_power_w', 'c2_sclk', 'c3_sclk',
       'c2_mclk', 'c3_mclk', 'c2_vram_mib', 'c3_vram_mib', 'c2_temp_c', 'c3_temp_c',
       'eng_user_pct', 'eng_sys_pct', 'eng_threads', 'eng_rss_mib', 'eng_hwm_mib', 'eng_vmswap_kb',
       'eng_rchar_mib', 'eng_read_bytes_mib', 'avail_mib', 'swap_used_mib']
with open(OUT, 'w') as f:
    f.write(','.join(hdr) + '\n')

t0 = time.monotonic()
prev = None
n = 0
while True:
    el = time.monotonic() - t0
    if el > DUR:
        break
    row = [time.strftime('%H:%M:%S', time.localtime()), '%.0f' % time.time(), '%.3f' % el]
    for c in CARDS:
        row.append(rd(BASE[c] + '/gpu_busy_percent') or '-1')
    for c in CARDS:
        p = rd(HWMON[c] + '/power1_average') or rd(HWMON[c] + '/power1_input')
        try:
            row.append('%.2f' % (int(p) / 1e6))
        except Exception:
            row.append('-1')
    for c in CARDS:
        row.append(dpm(c, 'pp_dpm_sclk'))
    for c in CARDS:
        row.append(dpm(c, 'pp_dpm_mclk'))
    for c in CARDS:
        row.append(mib(BASE[c] + '/mem_info_vram_used'))
    for c in CARDS:
        row.append(rd(HWMON[c] + '/temp1_input') or '-1')
    pid = pid_of()
    if pid and os.path.isdir('/proc/' + pid):
        try:
            parts = rd('/proc/%s/stat' % pid).split()
            cur = (int(parts[13]), int(parts[14]))
        except Exception:
            cur = None
        try:
            with open('/proc/stat') as f:
                bt = sum(int(x) for x in f.readline().split()[1:])
        except Exception:
            bt = 0
        if cur is not None and prev is not None and prev[0] == pid and bt > prev[3]:
            row.append('%.0f' % (100.0 * (cur[0] - prev[1]) / HZ / ((bt - prev[3]) / HZ)))
            row.append('%.0f' % (100.0 * (cur[1] - prev[2]) / HZ / ((bt - prev[3]) / HZ)))
        else:
            row.extend(['-1', '-1'])
        if cur is not None:
            prev = (pid, cur[0], cur[1], bt)
        try:
            row.append('%d' % sum(1 for _ in os.listdir('/proc/%s/task' % pid)))
        except Exception:
            row.append('-1')
        st = status(pid)
        try:
            row.append('%d' % (int(st.get('VmRSS', '0')) // 1024))
        except Exception:
            row.append('-1')
        try:
            row.append('%d' % (int(st.get('VmHWM', '0')) // 1024))
        except Exception:
            row.append('-1')
        row.append(st.get('VmSwap', '-1').replace(' kB', '') or '-1')
        io_d = io(pid)
        try:
            row.append('%.1f' % (int(io_d.get('rchar', 0)) / 1048576.0))
        except Exception:
            row.append('-1')
        try:
            row.append('%.1f' % (int(io_d.get('read_bytes', 0)) / 1048576.0))
        except Exception:
            row.append('-1')
    else:
        row.extend(['-1'] * 11)
    avail, swap = meminfo()
    row.append(str(avail))
    row.append(str(swap))
    with open(OUT, 'a') as f:
        f.write(','.join(row) + '\n')
    n += 1
    slp = t0 + n * INT - time.monotonic()
    if slp > 0:
        time.sleep(slp)

print('samples', n, 'into', OUT)
