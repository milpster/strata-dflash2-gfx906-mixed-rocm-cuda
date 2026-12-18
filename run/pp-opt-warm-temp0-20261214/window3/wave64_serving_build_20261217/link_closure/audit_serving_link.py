import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys

s = Path(sys.argv[1]).resolve()
b = s / 'build'
e = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else s / 'static-evidence'
e.mkdir(exist_ok=False)
ninja = '/home/srcds/.pyenv/versions/3.11.9/bin/ninja'
rocm = Path('/opt/rocm-6.1.0')
fixture = re.compile(r'(?i)iq_parity|(?:hip_)?q2_zero|synthetic_parity|check_cuda|3f synthetic GPU API failure|3f flat-f16-|3f flat-f32 count|3f gate-up-f16-|nvfp4-synth|q2_0-synth')

def save(name, text):
    (e / name).write_text(text)

def run(args):
    return subprocess.check_output([str(x) for x in args], cwd=b, stderr=subprocess.PIPE, text=True)

def check(kind, data):
    for line in data.splitlines():
        if fixture.search(line):
            raise SystemExit(f'REJECT {kind}: {line[:800]}')

def sha(p):
    with p.open('rb') as fd:
        return hashlib.file_digest(fd, 'sha256').hexdigest()

for name in ('build.ninja', 'CMakeCache.txt', 'compile_commands.json', 'CMakeFiles/rules.ninja'):
    shutil.copy2(b / name, e / Path(name).name)
for tool, name in [('graph','ninja_graph.dot'), ('query','ninja_query.txt'), ('inputs','ninja_inputs.txt'), ('deps','ninja_linker_dependencies.txt'), ('commands','ninja_commands.txt')]:
    save(name, run([ninja, '-t', tool, 'strata']))
commands = (e / 'ninja_commands.txt').read_text().splitlines()
link = commands[-1]
save('strata_link_command.txt', link + '\n')
check('reachable Ninja commands', '\n'.join(commands))
check('reachable Ninja graph', (e / 'ninja_graph.dot').read_text())
check('linker dependencies', (e / 'ninja_linker_dependencies.txt').read_text())
argv = shlex.split(link)
assert argv[:2] == [':','&&'] and argv[-2:] == ['&&',':'], argv
assert argv[2] == str(rocm / 'llvm/bin/clang++'), argv[2]
inputs = [x for x in argv[3:-2] if x.endswith(('.a','.o')) or re.search(r'\.so(?:\.\d+)*$', x)]
project_archives = list(dict.fromkeys(x for x in inputs if x.endswith('.a') and not x.startswith('/')))
assert len(project_archives) == 9, project_archives
assert [x for x in inputs if x.endswith('.o')] == ['CMakeFiles/strata.dir/src/program/generate.cpp.o'], inputs
save('link_explicit_ordered_inputs.txt', '\n'.join(inputs) + '\n')
by_output = {}
for entry in json.loads((e / 'compile_commands.json').read_text()):
    key = entry.get('output')
    if key is None:
        line = shlex.split(entry['command'])
        key = line[line.index('-o') + 1]
    by_output[str((b / key).resolve().relative_to(b))] = entry
objects = [x for x in inputs if x.endswith('.o')]
queries = []
member_rows = []
for a in project_archives:
    q = run([ninja, '-t', 'query', a])
    queries.append(q)
    graph_objects = [line.strip() for line in q.splitlines() if line.startswith('    ') and line.strip().endswith('.o')]
    members = run(['/usr/bin/ar', 't', a]).splitlines()
    assert [Path(x).name for x in graph_objects] == members, (a, graph_objects, members)
    check(a, '\n'.join(members))
    member_rows.extend(f'{a}\t{m}\t{o}' for m, o in zip(members, graph_objects))
    objects.extend(graph_objects)
save('archive_ninja_queries.txt', '\n'.join(queries))
save('project_archive_members.tsv', 'archive\tmember\tobject path\n'+'\n'.join(member_rows)+'\n')
assert len(set(objects)) == len(objects)
assert set(objects) <= by_output.keys(), set(objects)-by_output.keys()
subset = [by_output[x] for x in objects]
save('strata_compile_commands.json', json.dumps(subset, indent=2)+'\n')
save('strata_objects_and_sources.tsv', '\n'.join(f'{o}\t{by_output[o]["file"]}' for o in objects)+'\n')
check('project object/source list', (e / 'strata_objects_and_sources.tsv').read_text())
repair = [entry for entry in subset if 'STRATA_IQ_DEQUANT_GFX906_PAIRS=1' in entry['command']]
assert len(repair) == 1 and repair[0]['file'].endswith('/src/kernels/cuda/iq_kernels.cu') and '--offload-arch=gfx906' in repair[0]['command'], repair
assert not any('STRATA_P2_DIAGNOSTICS' in x['command'] for x in subset)
save('dequant_compile_command.txt', repair[0]['command']+'\n')

rsprefs = []
for cmd in commands:
    rsprefs.extend(x for x in shlex.split(cmd) if re.search(r'(^|,)@|\.rsp$', x))
assert not rsprefs, rsprefs
cfg = rocm / 'lib/llvm/bin'
for n in ('clang++.cfg', 'rocm.cfg'):
    shutil.copy2(cfg / n, e / n)
assert (e / 'clang++.cfg').read_text().strip() == '@rocm.cfg'
assert set(shlex.split((e / 'rocm.cfg').read_text())) == {'-Wl,--enable-new-dtags','--rocm-path=<CFGDIR>/../../..','-frtlib-add-rpath'}
save('response_file_review.txt', 'No @response references or .rsp paths in any expanded strata closure command. CMake rules.ninja contains rsp templates for other targets; those templates do not establish use. The ROCm clang++.cfg includes @rocm.cfg. Both files are archived and contain only the documented default driver flags, no object/archive inputs. Driver -### output is separately checked for @response references.\n')
envfile = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else s / 'allowlisted_environment.txt'
allow = dict(line.split('=',1) for line in envfile.read_text().splitlines())
dry = subprocess.run([argv[2], '-###', *argv[3:-2]], cwd=b, env=allow, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
save('link_driver_dry_run.txt', dry)
assert 'error:' not in dry, dry
ld_lines = [shlex.split(l) for l in dry.splitlines() if l.startswith(' ') and 'ld.lld' in l]
assert len(ld_lines) == 1, ld_lines
ld = ld_lines[0]
assert not any(x.startswith('@') or x.endswith('.rsp') for x in ld), ld
check('compiler driver linker input', dry)

deps_raw = (e / 'ninja_linker_dependencies.txt').read_text().splitlines()
assert deps_raw and 'strata: #deps' in deps_raw[0] and '(VALID)' in deps_raw[0], deps_raw[:4]
deps = list(dict.fromkeys(x.strip() for x in deps_raw[1:] if x.startswith('    ')))
assert set(inputs) <= set(deps), (set(inputs)-set(deps), deps)
link_files = list(dict.fromkeys((b / p).resolve(strict=True) for p in deps))
archives = [p for p in link_files if p.suffix == '.a']
explicit_os = [x for x in ld if x.startswith('/') and x.endswith(('.a','.o'))]
assert set(Path(p).resolve() for p in explicit_os) <= set(link_files)
for p in link_files:
    check('resolved linker input', str(p))
save('resolved_link_inputs_sha256.txt', ''.join(f'{sha(p)}  {p}\n' for p in link_files))
all_members = []
for p in archives:
    out = run(['/usr/bin/ar','t',p])
    check(f'archive members: {p}', out)
    all_members.extend(f'{p}\t{x}' for x in out.splitlines())
save('all_link_archive_members.tsv', '\n'.join(all_members)+'\n')
for p in link_files:
    with p.open('rb') as f:
        prefix = f.read(8)
    if prefix.startswith((b'\x7fELF', b'!<arch>\n', b'!<thin>\n')):
        args = ['/usr/bin/nm','-A','-C','--defined-only']
        if '.so.' in p.name or p.suffix == '.so':
            args.append('-D')
        syms = subprocess.run([*args, p], cwd=b, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
        check(f'input symbols: {p}', syms)
    else:
        raw = p.read_text()
        check(f'linker script: {p}', raw)
        save('linker_script_'+p.name+'.txt', raw)
    with subprocess.Popen(['/usr/bin/strings', '-a', p], cwd=b, stdout=subprocess.PIPE, text=True, errors='replace') as proc:
        for line in proc.stdout:
            check(f'input strings: {p}', line)
        assert proc.wait() == 0, p

binary = b / 'strata'
syms = run(['/usr/bin/nm','-a','-C','--defined-only',binary])
check('binary symbols', syms)
paired = [x for x in syms.splitlines() if re.search(r'dequant_(flat|gu)_pairs_kernel', x)]
assert len(paired) >= 6, paired
save('linked_dequant_host_symbols.txt', '\n'.join(paired)+'\n')
elf = run(['/usr/bin/readelf','-SWd',binary])
save('linked_elf_sections_and_dynamic.txt',elf)
with subprocess.Popen(['/usr/bin/strings', '-a', binary], cwd=b, stdout=subprocess.PIPE, text=True, errors='replace') as proc:
    for line in proc.stdout:
        check('binary strings', line)
    assert proc.wait() == 0

objdump = rocm / 'llvm/bin/llvm-objcopy'
fat = e / 'strata_hip_fatbin.bin'
subprocess.run([objdump,'--dump-section',f'.hip_fatbin={fat}',binary,e / 'elf_scratch_copy'],cwd=b,check=True)
(e/'elf_scratch_copy').unlink()
payload = fat.read_bytes()
fat.unlink()
image_rows = []
for magic in re.finditer(b'\x7fELF\x02\x01', payload):
    offset = magic.start()
    hdr = struct.unpack_from('<16sHHIQQQIHHHHHH',payload,offset)
    if hdr[2] != 224:
        continue
    pos, ent, count = hdr[6], hdr[11], hdr[12]
    assert ent == 64 and count > 0
    end = pos + ent * count
    for j in range(count):
        section = struct.unpack_from('<IIQQQQIIQQ',payload,offset+pos+j*ent)
        if section[1] != 8:
            end = max(end, section[4]+section[5])
    image = e / 'embedded_device_scratch.elf'
    image.write_bytes(payload[offset:offset+end])
    sy = run([rocm/'llvm/bin/llvm-readelf','-hsW',image])
    check(f'embedded device image {offset}: symbols', sy)
    paired_device = {x.split()[-1] for x in sy.splitlines() if 'pairs_kernel' in x}
    if paired_device:
        notes = run([rocm/'llvm/bin/llvm-readelf','-n',image])
        target = [x for x in notes.splitlines() if x.startswith('amdhsa.target:')]
        assert len(target) == 1 and target[0].endswith('--gfx906'), target
        assert sum('dequant_flat_pairs_kernel' in x and x.endswith('.kd') for x in paired_device) == 2, paired_device
        assert sum('dequant_gu_pairs_kernel' in x and x.endswith('.kd') for x in paired_device) == 1, paired_device
        image_rows.append(f'ELF image at .hip_fatbin offset 0x{offset:x}, {end} bytes, SHA-256 {sha(image)}\n'+'\n'.join(target+sorted(paired_device)))
    image.unlink()
assert len(image_rows) == 1, (len(image_rows), image_rows)
save('linked_dequant_device_symbols.txt', '\n\n'.join(image_rows)+'\n')
summary = f'PASS: {len(objects)} compile objects (including 1 direct object), {len(project_archives)} project archives / {len(member_rows)} project archive members matched to Ninja object paths, {len(link_files)} actual depfile inputs including {len(archives)} total static archives / {len(all_members)} archive member entries. No response inputs in closure commands/driver link, other than the inspected Clang default config include. No probe object names or fixture-only definitions/strings in the link closure or resulting binary. Linked gfx906 code contains all three paired kernel descriptors.\n'
save('static_audit_result.txt',summary)
print(summary,end='')
