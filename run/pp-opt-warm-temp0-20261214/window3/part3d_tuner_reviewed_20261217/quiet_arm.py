"""Part 3D bindings for the existing window owners. Importing starts nothing."""

import json
from types import ModuleType

from selected_case_tuner import HERE, WINDOW, pinned

DRAFT = WINDOW / 'variant_arm_readiness_offline_20261217/06_down_projection_quiet_arm.py'
DRAFT_SHA = '8b4ab6ae7a79d0c810247fc6954f69e05f23562ae15c125873e64e5d507432a8'
ON_CONFIG = HERE / 'table_on_config.json'
ON_SHA = 'a07c15a623cc36c5fa7a03cc57004d302095dd0c191e7ffa994cc8d34ff7c2ff'


def _draft():
    raw = pinned(DRAFT, DRAFT_SHA, 'QUIET_ADAPTER_PIN_MISMATCH')
    draft = ModuleType('pinned_quiet_adapter')
    draft.__file__ = str(DRAFT)
    exec(compile(raw, str(DRAFT), 'exec'), vars(draft))
    return draft


def configs():
    """Verify both configs through the predecessor's unchanged quiet-pair check."""
    draft = _draft()
    tuned = json.loads(pinned(ON_CONFIG, ON_SHA, 'QUIET_CONFIG_PIN_MISMATCH'))
    if tuned != draft.expected_config():
        raise draft.OperationRefused('QUIET_CONFIG_PAIR_MISMATCH')
    control = draft.PREDECESSOR / 'arm_configs/03_down_projection_default_control.json'
    return tuned, json.loads(pinned(control, draft.DEFAULT_SHA, 'QUIET_CONTROL_PIN_MISMATCH'))


def bind_arm(runner_path, runner_sha, entry, adir, *, trial_boot, post_chat_body):
    """Use as the owner's Part 3D branch of io.bind_arm; dispatcher owns teardown."""
    draft = _draft()
    if entry.get('config') != {'path': str(ON_CONFIG), 'sha256': ON_SHA}:
        raise draft.OperationRefused('QUIET_CONFIG_PIN_MISMATCH')
    if not callable(trial_boot) or not callable(post_chat_body):
        raise draft.OperationRefused('MISSING_WINDOW_OWNER_HOOKS')
    runner = draft.bind_arm(runner_path, runner_sha, entry, adir,
                            trial_boot=trial_boot, post_chat_body=post_chat_body)
    runner.post_named_control_leg = lambda name, body: runner.post_chat_body(body)
    return runner
