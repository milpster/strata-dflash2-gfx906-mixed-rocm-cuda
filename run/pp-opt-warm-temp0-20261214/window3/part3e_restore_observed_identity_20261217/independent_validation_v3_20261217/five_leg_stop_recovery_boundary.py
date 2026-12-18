"""Offline handoff primitive; no CLI, runner import, or production bindings."""


class HandoffError(RuntimeError):
    pass


def run_with_stop_recovery(*, standalone_stop, independent_quiet, invoke_runner,
                           checked_restore):
    """Run after preflight. The runner must use the supplied callback for checked restore.

    The trusted adapter must capture the original checked-restore primitive before
    binding the callback, and both calls must share this guard in-process. No
    detached child, verdict-file inference, or second restore on uncertainty.
    """
    recovery_started = False
    recovery_returned = False

    def restore_once():
        nonlocal recovery_started, recovery_returned
        if recovery_started:
            raise HandoffError("checked recovery already started; will not repeat")
        recovery_started = True
        result = checked_restore()
        recovery_returned = True
        return result

    try:
        if standalone_stop() != 0:
            raise HandoffError("standalone stop failed")
        if independent_quiet() is not True:
            raise HandoffError("independent quiet check failed")
        result = invoke_runner(restore_once)
        if not recovery_started:
            raise HandoffError("runner returned without entering checked recovery")
        if not recovery_returned:
            raise HandoffError("checked recovery started but did not return successfully")
        return result
    except (Exception, SystemExit, KeyboardInterrupt):
        if not recovery_started:
            restore_once()
        raise
