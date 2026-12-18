"""Pinned Strata server entry for a single engine start. Not a host adapter."""

import hashlib
from pathlib import Path
import sys
from types import ModuleType


def serve(argv):
    source, expected, *args = argv
    path = Path(source)
    if (path != Path('/mnt/srcds/Strata/v0215/serve/server.py') or path.resolve(strict=True) != path
            or len(args) != 8 or args[:3] != ['--engine', 'strata', '--config']
            or args[4:] != ['--host', '127.0.0.1', '--port', '8009']):
        raise RuntimeError('unexpected trial server argv')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise RuntimeError('trial server source pin mismatch')
    server = ModuleType('_controls_pinned_server')
    server.__file__ = str(path)
    sys.modules[server.__name__] = server
    exec(compile(raw, str(path), 'exec'), vars(server))
    start = server.StrataEngine.__init__
    started = False

    def once(self, *args, **kwargs):
        nonlocal started
        if started:
            raise server.EngineDied('controls trial engine respawn refused')
        started = True
        return start(self, *args, **kwargs)

    def no_restart(self, *args, **kwargs):
        raise server.EngineDied('controls trial engine respawn refused')

    server.StrataEngine.__init__ = once
    server.StrataEngine.restart = no_restart
    server.Vision.restart = no_restart
    return server.main(args)


if __name__ == '__main__':
    raise SystemExit(serve(sys.argv[1:]))
