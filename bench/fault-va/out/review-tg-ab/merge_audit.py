import subprocess, sys, json, re
def g(rev, f):
    return subprocess.run(['git','show',rev+':'+f],capture_output=True,text=True).stdout
def diff_lines(a,b,f):
    d=subprocess.run(['git','diff','-U0',a,b,'--',f],capture_output=True,text=True).stdout
    add=[l[1:].strip() for l in d.splitlines() if l.startswith('+') and not l.startswith('+++') and l[1:].strip()]
    rem=[l[1:].strip() for l in d.splitlines() if l.startswith('-') and not l.startswith('---') and l[1:].strip()]
    return add,rem
mode=sys.argv[1]
if mode=='lost':
    f=sys.argv[2]
    m=g('cdea737e41',f)
    for rev,lbl in (('c36f4109fd','MAIN'),('c6c5c01353','BRANCH')):
        add,_=diff_lines('919c4214',rev,f)
        for l in add:
            if l not in m: print(lbl,'LOST:',l[:190])
elif mode=='packrefs':
    files=subprocess.run(['git','ls-files'],capture_output=True,text=True).stdout.split()
    pats=['iq3xxs-15','iq3xxs-ud']
    for f in files:
        try: t=open(f,errors='ignore').read()
        except Exception: continue
        if 'iq3xxs-15' in t: print('  15:',f)
elif mode=='includes':
    f=sys.argv[2]
    for rev in ('c36f4109fd','c6c5c01353','cdea737e41'):
        print('==',rev)
        for l in g(rev,f).splitlines()[:40]:
            if l.startswith('#include'): print('  ',l)
