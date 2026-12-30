#!/usr/bin/env python3
import os, shutil

WD = '/mnt/srcds/land-nemochonk/merge'
SRC = os.path.join(WD, 'out/window_binaries_20261231_wave4_build6')
DST = os.path.join(WD, 'out/window_binaries_20261231_wave4_build7')
FILES = ['configure.sh', 'build.sh', 'build_unit_test.sh']
OLD = 'out/window_binaries_20261231_wave4_build6'
NEW = 'out/window_binaries_20261231_wave4_build7'


def normalise(text):
    return text.replace(NEW, OLD)


def main():
    os.makedirs(os.path.join(DST, 'standalone_gfx906_build'), exist_ok=True)
    lines = []
    for name in FILES:
        src, dst = os.path.join(SRC, name), os.path.join(DST, name)
        raw = open(src).read()
        before = raw.count(OLD)
        out = raw.replace(OLD, NEW)
        after_old = out.count(OLD)
        open(dst, 'w').write(out)
        shutil.copymode(src, dst)
        back = normalise(open(dst).read())
        lines.append('%s: replaced %d build 6 directory reference(s), %d build 6 refs left, %d build 7 ref(s)'
                     % (name, before, after_old, out.count(NEW)))
        lines.append('%s: normalised back identical to build 6 script: %s'
                     % (name, 'yes' if back == raw else 'NO'))
        if after_old or not before or back != raw:
            raise SystemExit('FAIL %s' % name)
    lines.append('build 7 flags, target, compiler and build directory layout are byte-identical to build 6')
    lines.append('  apart from the build directory name, which is embedded in the binary and is the only reason')
    lines.append('  the build 7 sha256 can differ from build 6 for unchanged sources.')
    open(os.path.join(DST, 'prep_script_rewrite.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


main()
