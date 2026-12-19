import glob, os, sys
for root in sys.argv[1:]:
    print('##', root)
    for f in sorted(glob.glob(os.path.join(root, '**', '*.engine.log'), recursive=True)):
        raw = open(f, 'rb').read().replace(b'\x00', b'')
        seen = 0
        for line in raw.split(b'\n'):
            if b'streamed set' in line:
                seen += 1
                if seen <= 6:
                    print('  %s [%d] %s' % (os.path.relpath(f, root), seen, line.decode('utf-8','replace')[:200]))
        print('  %s boots=%d streamed-set-lines=%d' % (os.path.relpath(f, root), raw.count(b'engine started:'), seen))
