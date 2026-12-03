#!/usr/bin/env python3
"""Registration-wiring audit for HIP host executables (static, no GPU).

Generalised to N fatbins (the engine has 68, gr_parity 8, the guard 1). For each
executable it checks, and only checks:

  B. container  every wrapper in .hipFatBinSegment has magic HIPF(0x48495046),
                version 1, and a data pointer inside .hip_fatbin; every blob's
                bundle table tiles [ptr, ptr+extent) inside the section and the
                blobs do not overlap each other.
  A. names      the mangled name strings actually handed to __hipRegisterFunction
                (read from the disassembly of __hip_register_globals*, not from a
                whole-file strings dump) diffed against the code objects' FUNC
                names.  REG-ONLY = registered but absent from the image;
                IMG-ONLY = in the image but never registered.
  C. ctor       every __hip_module_ctor* must appear in .init_array; a ctor that
                is not called means that fatbin is never registered at all.
  D. descriptor every 64-byte .kd against gfx906 limits (LDS 64 KiB, kernarg
                4096 B, 256 VGPR).

usage: audit_guard_registration.py <exe> [...]
Exit 1 if a hard defect is found.  Scratch work goes to /tmp/opencode/regprobe.
"""
import os, re, struct, subprocess, sys

BUNDLER = '/opt/rocm-6.1.0/llvm/bin/clang-offload-bundler'
GFX = 'hipv4-amdgcn-amd-amdhsa--gfx906'
TMP = '/tmp/opencode/regprobe'
HIPF = 0x48495046


def sh(*a, **kw):
    return subprocess.run(a, capture_output=True, text=True, **kw)


def phdrs(exe):
    segs = []
    for ln in sh('readelf', '-lW', exe).stdout.splitlines():
        p = ln.split()
        if len(p) >= 6 and p[0] == 'LOAD':
            segs.append((int(p[1], 16), int(p[2], 16), int(p[4], 16)))
    return segs


def v2o(segs, va):
    for off, vaddr, filesz in segs:
        if vaddr <= va < vaddr + filesz:
            return off + (va - vaddr)
    return None


def sections(exe):
    secs = {}
    for ln in sh('readelf', '-SW', exe).stdout.splitlines():
        m = re.match(r'\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)', ln)
        if m:
            secs[m.group(1)] = dict(type=m.group(2), addr=int(m.group(3), 16),
                                    off=int(m.group(4), 16), size=int(m.group(5), 16))
    return secs


def syms(exe):
    out = []
    for ln in sh('readelf', '-sW', exe).stdout.splitlines():
        p = ln.split()
        if len(p) >= 8 and re.fullmatch(r'[0-9a-f]{8,16}', p[1] or ''):
            try:
                out.append(dict(addr=int(p[1], 16), size=int(p[2]), typ=p[3], name=p[7]))
            except ValueError:
                pass
    return out


def cstr(data, off):
    if off is None:
        return ''
    end = data.find(b'\0', off)
    return data[off:end].decode('ascii', 'replace') if end > off else ''


def bundle_extent(blob):
    """(numBundles, extent, [(triple, off, size)]); entry = Offset,Size,TripleLen,Triple."""
    if blob[:24] != b'__CLANG_OFFLOAD_BUNDLE__':
        return None
    n = struct.unpack_from('<Q', blob, 24)[0]
    p, ents, end = 32, [], 32
    for _ in range(n):
        off, size, tl = struct.unpack_from('<QQQ', blob, p)
        p += 24
        trip = blob[p:p + tl].decode('ascii', 'replace')
        p += tl
        ents.append((trip, off, size))
        end = max(end, off + size)
    return n, end, ents


def audit(exe):
    import hashlib
    print('=' * 78)
    print('exe:', exe)
    h = hashlib.sha256(open(exe, 'rb').read()).hexdigest()
    st = os.stat(exe)
    print('sha256:', h)
    print('size:', st.st_size, ' mtime:', __import__('datetime').datetime.fromtimestamp(st.st_mtime))
    data = open(exe, 'rb').read()
    segs = phdrs(exe)
    sec = sections(exe)
    sy = syms(exe)
    hard = 0

    fat = sec.get('.hip_fatbin')
    seg = sec.get('.hipFatBinSegment')
    if not fat or not seg:
        print('  NO .hip_fatbin / .hipFatBinSegment')
        return 1

    # ---------- B. containers ----------
    nwrap = seg['size'] // 24
    wraps = []
    for i in range(nwrap):
        o = seg['off'] + 24 * i
        magic, ver, ptr, z = struct.unpack_from('<IIQQ', data, o)
        wraps.append((magic, ver, ptr))
    print('  .hip_fatbin  0x%x..0x%x (%d B)   .hipFatBinSegment %d wrapper(s)'
          % (fat['addr'], fat['addr'] + fat['size'], fat['size'], nwrap))
    bad = 0
    for i, (magic, ver, ptr) in enumerate(wraps):
        ok = (magic == HIPF and ver == 1 and fat['addr'] <= ptr < fat['addr'] + fat['size'])
        if not ok:
            print('   *** wrapper[%d] magic=0x%08x ver=%d ptr=0x%x INVALID' % (i, magic, ver, ptr))
            bad += 1
    if bad:
        hard += bad
    ptrs = sorted(set(w[2] for w in wraps))
    print('   wrappers valid: %d/%d   distinct data pointers: %d' % (nwrap - bad, nwrap, len(ptrs)))
    # tile the section
    ext = []
    for i, ptr in enumerate(ptrs):
        off = v2o(segs, ptr)
        blob = data[off:fat['off'] + fat['size']]
        be = bundle_extent(blob)
        if be is None:
            print('   *** blob @0x%x is not a __CLANG_OFFLOAD_BUNDLE__' % ptr)
            hard += 1
            continue
        n, end, ents = be
        ext.append((ptr, end))
        limit = (ptrs[i + 1] if i + 1 < len(ptrs) else fat['addr'] + fat['size']) - ptr
        trips = ','.join(e[0] for e in ents)
        flag = '' if end <= limit else '  *** OVERRUNS next blob/section by %d' % (end - limit)
        print('   blob[%d] @0x%x n=%d extent=%d limit=%d %s%s'
              % (i, ptr, n, end, limit, 'OK' if not flag else '', flag))
        if end > limit:
            hard += 1
    if ext:
        covered = sum(e[1] for e in ext)
        print('   blobs: %d, payload bytes %d, section %d, gap %d (alignment padding, not a defect)'
              % (len(ext), covered, fat['size'], fat['size'] - covered))

    # ---------- C. ctors in .init_array ----------
    ia = sec.get('.init_array')
    inits = []
    if ia:
        for i in range(ia['size'] // 8):
            inits.append(struct.unpack_from('<Q', data, ia['off'] + 8 * i)[0])
    ctors = [s for s in sy if re.fullmatch(r'__hip_module_ctor.*', s['name'])]
    missing = [c for c in ctors if c['addr'] not in inits]
    print('   .init_array entries %d   __hip_module_ctor* %d   ctor not in init_array: %d'
          % (len(inits), len(ctors), len(missing)))
    for c in missing[:10]:
        print('   *** NEVER CALLED: %s @0x%x' % (c['name'], c['addr']))
    hard += len(missing)

    # ---------- A. registration names ----------
    # clang inlines __hip_register_globals into __hip_module_ctor when a TU has
    # few kernels, so both symbols are scanned as registration regions.
    rgs = [s for s in sy if re.fullmatch(r'__hip_(register_globals|module_ctor).*', s['name'])]
    seen = set()
    allreg = []
    for rg in rgs:
        if rg['addr'] in seen:
            continue
        seen.add(rg['addr'])
        nxt = min((s['addr'] for s in sy if s['addr'] > rg['addr']), default=rg['addr'] + 0x800000)
        dis = sh('objdump', '-d', '--start-address=0x%x' % rg['addr'],
                 '--stop-address=0x%x' % nxt, exe).stdout
        pend, cnt = None, 0
        hostobj = None
        for ln in dis.splitlines():
            # the host-side handle the runtime will key on: rsi in both ABIs
            m2 = re.search(r'lea\s+-?0x[0-9a-f]+\(%rip\),%rsi\s+#\s+([0-9a-f]+)', ln)
            if m2:
                hostobj = int(m2.group(1), 16)
            m3 = re.search(r'mov\s+\$0x([0-9a-f]+),%esi', ln)
            if m3:
                hostobj = int(m3.group(1), 16)
            # PIE build: lea 0x..(%rip),%rcx  # <addr>
            m = re.search(r'lea\s+-?0x[0-9a-f]+\(%rip\),%rcx\s+#\s+([0-9a-f]+)', ln)
            if m:
                pend = int(m.group(1), 16)
                continue
            # non-PIE build: mov $imm32,%ecx   (absolute address)
            m = re.search(r'mov\s+\$0x([0-9a-f]+),%ecx', ln)
            if m:
                pend = int(m.group(1), 16)
                continue
            if 'call' in ln and '__hipRegisterFunction' in ln and pend is not None:
                allreg.append((cstr(data, v2o(segs, pend)), hostobj))
                pend, cnt = None, cnt + 1
        print('   %-34s @0x%x  registrations %d' % (rg['name'], rg['addr'], cnt))
    regset = set(n for n, _h in allreg if n)
    # the handle registered must be the address the kernel's own launch stub passes to
    # hipLaunchKernel; a mismatch makes every launch return hipErrorInvalidDeviceFunction
    objaddr = {}
    for s in sy:
        if s['typ'] == 'OBJECT' and s['name'] not in objaddr:
            objaddr[s['name']] = s['addr']
    mism = [(n, h, objaddr.get(n)) for n, h in allreg
            if n and h is not None and n in objaddr and objaddr[n] != h]
    print('   registered handle == kernel object address: %d/%d match, %d mismatch'
          % (len(allreg) - len(mism), len(allreg), len(mism)))
    for n, h, o in mism[:8]:
        print('   *** MISMATCH registered 0x%x vs object 0x%x  %s' % (h, o, n[:90]))
    hard += len(mism)

    # ---------- images ----------
    os.makedirs(TMP, exist_ok=True)
    img = set()
    nk = 0
    kdbad = []
    for i, ptr in enumerate(ptrs):
        off = v2o(segs, ptr)
        blob = data[off:fat['off'] + fat['size']]
        be = bundle_extent(blob)
        if not be:
            continue
        n, end, ents = be
        for trip, o, size in ents:
            if not trip.startswith('hipv4-amdgcn') or size == 0:
                continue
            open(TMP + '/b.bin', 'wb').write(blob[:end])
            r = sh(BUNDLER, '--unbundle', '--type=o', '--targets=' + trip,
                   '-input=b.bin', '-output=i.o', cwd=TMP)
            if r.returncode != 0:
                print('   *** unbundle blob[%d] failed: %s' % (i, r.stderr.strip()[:160]))
                hard += 1
                continue
            ob = TMP + '/i.o'
            isym = sh('readelf', '-sW', ob).stdout
            for ln in isym.splitlines():
                p = ln.split()
                if len(p) >= 8 and p[3] == 'FUNC':
                    img.add(p[7])
            odata = open(ob, 'rb').read()
            osc = sections(ob)
            ro = osc.get('.rodata')
            for ln in isym.splitlines():
                p = ln.split()
                if len(p) >= 8 and p[3] == 'OBJECT' and p[7].endswith('.kd') and int(p[2]) == 64:
                    nk += 1
                    o2 = ro['off'] + (int(p[1], 16) - ro['addr'])
                    gs, ps, ks, _ = struct.unpack_from('<IIII', odata, o2)
                    vg = ((struct.unpack_from('<I', odata, o2 + 0x30)[0] & 0x3f) + 1) * 4
                    if gs > 65536 or ks > 4096 or vg > 256:
                        kdbad.append((p[7], gs, ks, vg))

    only_reg = sorted(regset - img)
    only_img = sorted(img - regset)
    print('   registered names %d   image FUNC names %d' % (len(regset), len(img)))
    print('   REG-ONLY (registered, absent from image): %d' % len(only_reg))
    for n in only_reg[:8]:
        print('      ', n[:110])
    print('   IMG-ONLY (in image, never registered)   : %d' % len(only_img))
    for n in only_img[:8]:
        print('      ', n[:110])
    if only_reg or only_img:
        hard += 1
    print('   descriptors checked %d   violations %d' % (nk, len(kdbad)))
    for b in kdbad[:6]:
        print('   *** LDS=%d kernarg=%d VGPR=%d %s' % (b[1], b[2], b[3], b[0][:80]))
    hard += len(kdbad)
    return hard


if __name__ == '__main__':
    rc = 0
    for e in sys.argv[1:]:
        rc += audit(e)
    print('')
    print('VERDICT:', 'CLEAN' if rc == 0 else '%d hard defect(s)' % rc)
    sys.exit(1 if rc else 0)
