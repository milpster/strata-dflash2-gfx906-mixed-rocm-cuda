"""Live revision-3 binding for one arm in the window owner's dedicated worker."""

import http.client
import json
import os
from pathlib import Path
import time
from types import ModuleType

import linux_transport as host
from route_adapter import HERE, HOST, PORT, Refusal, digest, file_sha, read_json, require

PORT_DIR = HERE.parent / 'part3c_selector_evidence_port_revision3_20261217'
PORT_SHA = '7dc43d86d9cfe6bf28a2f78dc206934600336a30aedf1b498dfada68928ebdaf'
SERVER_SHA = 'beaacc55d325e6bad553b5a7442d548fab9ffb0e18f84defe491c8a067a579e5'
PROFILE_PINS = {
    '0': '23d018d24148f780f6ee04abecc72a1ea8e8435a70f291a3b66708d07b181178',
    '1': 'fef9f8d21314d1013387b723b2a992afd6e14cd808b08750f93c9fa22512d04c',
    '2': '19ce24302f3a3e7b7a45ddb764f00a958f2cccea7e102626aa2f46211fa6c44f',
}


def read_profile(mode):
    require(type(mode) is str and mode in PROFILE_PINS, 'arm_profile_unknown')
    try:
        raw = (HERE / f'mode_{mode}.json').read_bytes()
    except OSError as exc:
        raise Refusal('arm_profile_pin') from exc
    require(digest(raw) == PROFILE_PINS[mode], 'arm_profile_pin')
    return read_json(raw)


def load_port():
    path = PORT_DIR / 'selector_evidence_port.py'
    raw = path.read_bytes()
    require(digest(raw) == PORT_SHA, 'selector_port_pin')
    mod = ModuleType('part3c_selector_evidence_port_revision3')
    mod.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), vars(mod))
    return mod


def request(path, timeout, body=None):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    start = time.monotonic()
    try:
        args = {} if body is None else {'body': json.dumps(body).encode(),
                                         'headers': {'Content-Type': 'application/json'}}
        conn.request('GET' if body is None else 'POST', path, **args)
        response = conn.getresponse()
        raw = response.read()
        return (response.status, json.loads(raw) if response.status == 200 else '',
                '' if response.status == 200 else raw[-2000:].decode(errors='replace'),
                round(time.monotonic() - start, 2))
    except (OSError, ValueError, http.client.HTTPException) as exc:
        return None, '', str(exc)[-2000:], round(time.monotonic() - start, 2)
    finally:
        conn.close()


class Callbacks:
    def __init__(self, route, profile, cfg, archived, port, baseline, runner, out, owner):
        self.route, self.profile, self.cfg, self.archived = route, profile, cfg, archived
        self.port, self.baseline, self.runner, self.out, self.owner = port, baseline, runner, out, owner
        self.launch = host.OwnedLaunch()
        self.adir = out / port.ARM
        self.helper = runner.HELPER.resolve()
        self.selected = False
        self.owner_entered = False
        self.posts = 0

    def standalone_stop(self):
        host.assert_arm_admission()
        self.owner_entered = True
        return self.owner['standalone_stop']()

    def independent_quiet(self):
        host.assert_arm_admission()
        return self.owner['independent_quiet']()

    def checked_restore(self):
        # Revision 3 calls recovery even if our precondition rejects before owner entry.
        if not self.owner_entered:
            return
        self.stop_stack()
        if self.launch.spawned:
            host.assert_production_down()
        else:
            host.assert_arm_admission()
        receipt = self.owner['checked_restore']()
        evidence_ref = receipt.get('evidence_ref') if type(receipt) is dict else None
        require(type(receipt) is dict and receipt.get('restore_verified') is True
                and type(evidence_ref) is str and bool(evidence_ref.strip()),
                'production_restore_unverified')
        return receipt

    def stop_stack(self):
        return self.launch.close()

    def select_mode(self, adir, variant):
        require(not self.selected, 'arm_mode_already_selected')
        self.selected = True
        require((adir, variant) == (self.adir, self.port.ARM), 'arm_boot_target')
        host.assert_arm_admission()
        self.route.verify(self.profile, self.archived)
        generated = read_json((adir / 'window-config.json').read_bytes())
        effective = {**self.cfg, 'log': str(adir / 'logs/engine.log')}
        require(generated == effective, 'arm_config_digest')
        runtime_path = adir / 'launch-config.json'
        with runtime_path.open('xb') as f:
            f.write(json.dumps(effective, indent=1).encode())
        work = self.out / 'serve/server.py'
        require(file_sha(work, 'arm_server_pin') == SERVER_SHA, 'arm_server_pin')
        runtime = {**self.baseline.RUNTIME, 'STRATA_PROD_CONFIG': str(runtime_path),
                   'STRATA_PROD_WORK': str(self.out), 'STRATA_PROD_BIN': str(self.route.exe.parents[1]),
                   'STRATA_LOG_TOKENS': str(adir / 'tokens.txt'), 'STRATA_DISK_BEST_TRACE': '1'}
        self.launch.start(self.route, runtime, adir / 'logs/boot-window.log')

    def live(self):
        return self.launch.observe(self.helper) and self.launch.owns_listener()

    def wait_health(self, timeout):
        if self.posts == 1:
            self.first_marker()
        end = time.monotonic() + timeout
        while (remaining := end - time.monotonic()) > 0:
            if self.live():
                status, body, _, _ = request('/health', min(5, remaining))
                if status == 200 and isinstance(body, dict) and body.get('loaded'):
                    return True, 'ok'
            time.sleep(min(1, max(0, end - time.monotonic())))
        return False, 'owned arm did not report loaded health'

    def newest_server_log(self):
        self.launch.peers()
        lines = (self.adir / 'logs/boot-window.log').read_text(errors='replace').splitlines()
        prefix = f'Starting mixed backend on {HOST}:{PORT}; log: '
        starts = [x[len(prefix):].split('; helper: ', 1)[0] for x in lines if x.startswith(prefix)]
        require(len(starts) == 1, 'arm_generation_changed', 'expected one launcher log announcement')
        path = Path(starts[0])
        require(path.parent == self.route.launcher.parent / 'logs' and path.resolve() == path,
                'arm_server_log_unowned')
        stdout = host.PROC / str(self.launch.server.pid) / 'fd/1'
        require(os.readlink(stdout) == str(path), 'arm_server_log_unowned')
        return path

    def engine_pid(self):
        require(self.live(), 'arm_generation_changed')
        return self.launch.engine.pid

    def proc_sha_and_ticks(self, pid):
        require(pid == self.engine_pid(), 'arm_engine_identity')
        result = host.proc_identity(pid)
        require(result['stat_start_ticks'] == self.launch.engine.ticks, 'arm_engine_identity')
        return result

    def read_environ(self, pid):
        require(pid == self.engine_pid(), 'arm_engine_identity')
        return (host.PROC / str(pid) / 'environ').read_bytes()

    def reset_rss_peak(self, pid):
        self.proc_sha_and_ticks(pid)
        (host.PROC / str(pid) / 'clear_refs').write_text('5')

    def boot(self, adir, variant):
        self.select_mode(adir, variant)
        ok, why = self.wait_health(900)
        require(ok, 'arm_not_ready', why)
        pid = self.engine_pid()
        first = self.proc_sha_and_ticks(pid)
        child_env = self.port.parse_environ(self.read_environ(pid))
        require(first == self.proc_sha_and_ticks(pid), 'arm_engine_identity')
        observed = child_env.get(self.port.SELECTOR.encode())
        require(observed == self.profile['mode'].encode(), 'arm_mode_mismatch')
        env = {os.fsdecode(k): os.fsdecode(v) for k, v in child_env.items()}
        log = adir / 'logs/engine.log'
        started = self.runner.STARTED_RE.findall(log.read_bytes().replace(b'\x00', b'').decode(errors='replace'))
        require(len(started) == 1, 'arm_generation_changed', 'expected one engine start')
        self.runner.newest_server_log = self.newest_server_log
        startup_problems, startup = self.runner.fastest_arm_startup_gates(adir, started)
        problems = (self.runner.variant_gates(variant, env, started) + startup_problems
                    + self.runner.draft_on_arg_gates(started, variant))
        pin_scan = self.runner.pin_scan(log, variant=variant)
        require(child_env.get(b'STRATA_CLAIM_BATCH') in (None, b'', b'1')
                and not pin_scan['claim_batch_armed_lines'], 'arm_boot_workload')
        require(not env.get('STRATA_VERIFY_PROFILE')
                and env.get('LD_LIBRARY_PATH') == self.baseline.RUNTIME['LD_LIBRARY_PATH']
                and env.get('STRATA_LOG_TOKENS') == str(adir / 'tokens.txt'), 'arm_boot_workload')
        require(str(self.runner.ROCBLAS.parent) in (host.PROC / str(pid) / 'maps').read_text(),
                'arm_boot_workload', 'pinned rocBLAS not mapped')
        helper_sha = file_sha(host.PROC / str(self.launch.helper.pid) / 'exe', 'arm_helper_pin')
        require(helper_sha == self.runner.HELPER_SHA, 'arm_helper_pin')
        identity = {'engine': first, 'helper_disk_sha256': helper_sha, 'problems': problems,
                    'child_env_capture_ok': True, 'env': {self.port.ATOMICS: env.get(self.port.ATOMICS)},
                    'pin_scan': pin_scan, 'started_lines': started, 'speed_startup_gates': startup,
                    'observed_selector_mode': observed.decode()}
        self.port.save(adir / 'records/boot_identity.json', identity)
        require(not problems, 'arm_boot_workload', '; '.join(problems))
        return identity

    def first_marker(self):
        path = self.adir / 'records/leg_warmup.selector-evidence.json'
        try:
            record = read_json(path.read_bytes())
            evidence = record['evidence']
            offset = evidence[self.profile['first_request_marker']['field']]
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise Refusal('arm_first_marker_missing') from exc
        require(record.get('status') == 'graded' and evidence.get('mode') == self.profile['mode'],
                'arm_first_marker_mismatch')
        expected = self.profile['first_request_marker']['line']
        if expected is None:
            require(offset is None, 'arm_first_marker_mismatch')
        else:
            require(type(offset) is list and len(offset) == 2
                    and all(type(n) is int for n in offset) and 0 <= offset[0] < offset[1],
                    'arm_first_marker_missing')
            with (self.adir / 'logs/engine.log').open('rb') as f:
                f.seek(offset[0])
                row = f.read(offset[1] - offset[0]).replace(b'\x00', b'')
            require(row == (expected + '\n').encode(), 'arm_first_marker_mismatch')

    def post_chat_body(self, body):
        require(self.posts < len(self.port.LEGS), 'arm_extra_post')
        if self.posts:
            self.first_marker()
        require(self.live(), 'arm_listener_unowned')
        self.posts += 1
        return request('/v1/chat/completions', 1800, body)

    def bind(self):
        names = self.port.LIFECYCLE + self.port.RUNTIME
        reuse = ('proc_mem', 'host_mem', 'vram_snapshot', 'start_leg_sampler', 'stop_leg_sampler')
        return {name: getattr(self.runner if name in reuse else time if name == 'sleep' else self, name)
                for name in names}


def run_arm(*, route, mode, output_name, standalone_stop, independent_quiet, checked_restore):
    """Production must already be stopped; the owner supplies lifecycle hooks."""
    owner = dict(standalone_stop=standalone_stop, independent_quiet=independent_quiet,
                 checked_restore=checked_restore)
    require(all(callable(op) for op in owner.values()), 'window_owner_lifecycle_missing')
    profile = read_profile(mode)
    port = load_port()
    baseline = port.load_pinned(port.BASELINE, port.BASELINE_SHA, 'part3c_live_baseline')
    archived = read_json(port.pinned_bytes(baseline.OUT / port.ARCHIVED_CONFIG, port.ARCHIVED_CONFIG_SHA))
    cfg = route.verify(profile, archived)
    host.assert_arm_admission()
    require(type(output_name) is str and Path(output_name).name == output_name, 'output_outside_port')
    out = PORT_DIR / output_name
    runner = port.load_pinned(baseline.RUNNER, baseline.RUNNER_SHA, 'part3c_live_callback_helpers')
    bound = Callbacks(route, profile, cfg, archived, port, baseline, runner, out, owner)
    return port.execute_selector_window(mode=mode, out=out, **bound.bind())
