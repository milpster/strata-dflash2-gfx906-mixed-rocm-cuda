"""Explicit, digest-pinned boot route for the in-place Part 3C window."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ENGINE = Path('/mnt/srcds/Strata-wt-stack-s123-r2/build-stage-bin/rpcw-hip/strata')
ENGINE_SHA = 'd995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2'
LAUNCHER = ROOT / 'launch-prod-fastest-on-record-6e2b48f4-9d16742d.sh'
LAUNCHER_SHA = '1226104b3c9546deb2f4ce07160af3616dd648c44deae98b9f7d96a2fd260ce0'
HOST, PORT = '127.0.0.1', 8009


class Refusal(RuntimeError):
    def __init__(self, code, detail=''):
        self.code = code
        super().__init__(f'{code}: {detail}' if detail else code)


def require(ok, code, detail=''):
    if not ok:
        raise Refusal(code, detail)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path, code):
    try:
        with path.open('rb') as f:
            return hashlib.file_digest(f, 'sha256').hexdigest()
    except OSError as exc:
        raise Refusal(code, str(path)) from exc


def unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError('duplicate JSON key')
    return result


def read_json(raw):
    return json.loads(raw, object_pairs_hook=unique_object)


@dataclass(frozen=True)
class BootRoute:
    exe: Path
    engine_sha256: str
    config: Path
    config_sha256: str
    launcher: Path
    host: str
    port: int

    def verify(self, profile, archived):
        require(self.engine_sha256 == ENGINE_SHA, 'route_engine_digest')
        require(self.host == HOST and type(self.port) is int and self.port == PORT, 'route_endpoint')
        require(self.exe == ENGINE and self.exe.resolve() == self.exe, 'route_engine_path')
        require(file_sha(self.exe, 'route_engine_digest') == ENGINE_SHA, 'route_engine_digest')
        require(self.launcher == LAUNCHER and self.launcher.resolve() == self.launcher,
                'route_launcher_pin')
        require(file_sha(self.launcher, 'route_launcher_pin') == LAUNCHER_SHA, 'route_launcher_pin')
        try:
            require(self.config.is_absolute() and self.config.resolve(strict=True) == self.config
                    and self.config.is_file(), 'route_config_pin')
            raw = self.config.read_bytes()
            require(digest(raw) == self.config_sha256, 'route_config_pin')
            cfg = read_json(raw)
        except (OSError, ValueError) as exc:
            raise Refusal('route_config_pin') from exc
        require(type(cfg) is dict, 'route_config_pin')
        require(cfg.get('host') == HOST and type(cfg.get('port')) is int and cfg['port'] == PORT,
                'route_endpoint')
        require(cfg.get('exe') == str(self.exe), 'route_engine_path')
        engine = cfg.get('engine')
        require(isinstance(engine, dict) and engine.get('sha256') == ENGINE_SHA, 'route_engine_digest')
        args = cfg.get('args')
        require(isinstance(args, list) and all(type(arg) is str for arg in args), 'route_config_pin')
        for flag in ('--prompt-cache', '--conversation-cache-mib'):
            require(args.count(flag) == 1 and args[args.index(flag) + 1:args.index(flag) + 2] == ['0'],
                    'arm_caches_not_disabled', flag)
        require(not any(arg.startswith(('--conversation-cache-dir', '--conversation-cache-disk-'))
                        for arg in args), 'arm_caches_not_disabled', 'disk tier enabled')
        env, unset = cfg.get('env'), cfg.get('env_unset')
        require(type(env) is dict and type(unset) is list and env.get('STRATA_SELECT_SIMT') == profile['mode']
                and 'STRATA_SELECT_SIMT' not in unset, 'arm_config_mode_mismatch')
        require(config_digest(cfg, archived) == profile['config_sha256'], 'arm_config_digest')
        return cfg


def config_digest(cfg, archived):
    """Pin every effective config field except the per-window engine log path."""
    require(isinstance(cfg.get('log'), str), 'route_config_pin')
    try:
        return digest(json.dumps({**cfg, 'log': archived['log']}, sort_keys=True,
                                 separators=(',', ':'), allow_nan=False).encode())
    except ValueError as exc:
        raise Refusal('route_config_pin') from exc
