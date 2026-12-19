from __future__ import annotations

import sys
from pathlib import Path

W = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3")
HELPER = (W / "retry_spec_helper_block.txt").read_text()
P1 = (W / "retry_spec_apply_part1.txt").read_text()
P2 = (W / "retry_spec_apply_part2.txt").read_text()
NS = {"W": W, "HELPER": HELPER}
exec(P1, NS)
exec(P2, NS)

def evid_pair(indent):
    n = indent * " "
    c = (indent + 4) * " "
    c8 = (indent + 8) * " "
    old = (n + 'log(f"VARIANT {variant} attempt {i}: bad capture/evidence ({len(bad_evidence)} gates); "\n'
           + c + 'f"not a pass and not a completed mismatch; rerunning")\n'
           + n + "continue\n")
    new = (n + 'log(f"VARIANT {variant} attempt {i}: bad capture/evidence ({len(bad_evidence)} gates); "\n'
           + c + 'f"not a pass and not a completed mismatch; rerunning")\n'
           + n + 'if not retry_gate(outcome, att, adir, "invalid_evidence"):\n'
           + c + 'if outcome.get("status") == "lost":\n'
           + c8 + "return outcome\n"
           + c + "continue\n"
           + n + "i += 1\n"
           + n + "continue\n")
    return old, new

FILES = {
    "boundary": W / "run_warm_temp0_ladder.boundary_candidate.py",
    "draft_on": W / "run_warm_temp0_ladder.draft_on.py",
    "part3d": W / "run_part3d_tuned_table_window.py",
}

COMMON = [
    ("STOPSTACK", NS["STOPSTACK_OLD"], NS["STOPSTACK_NEW"]),
    ("OUTCOME", NS["OUTCOME_OLD"], NS["OUTCOME_NEW"]),
    ("CLASS", NS["CLASS_OLD"], NS["CLASS_NEW"]),
    ("PORT_OCCUPIED", NS["PORT_OCCUPIED_OLD"], NS["PORT_OCCUPIED_NEW"]),
    ("LOOP", NS["LOOP_OLD"], NS["LOOP_NEW"]),
    ("INVALID_LEGS", NS["INVALID_LEGS_OLD"], NS["INVALID_LEGS_NEW"]),
    ("HANDLERS_TAIL", NS["HANDLERS_TAIL_OLD"], NS["HANDLERS_TAIL_NEW"]),
]

EXTRA = {
    "boundary": [
        ("DRAFTS_CONT", NS["DRAFTS_CONT_OLD"], NS["DRAFTS_CONT_NEW"]),
        ("ONE_PROC", NS["ONE_PROC_CONT_OLD"], NS["ONE_PROC_CONT_NEW"]),
        ("EVIDENCE_CONT", *evid_pair(20)),
        ("BOOTFAIL", NS["BOOTFAIL_SKIP_OLD"], NS["BOOTFAIL_SKIP_NEW"]),
    ],
    "draft_on": [
        ("ONE_PROC", NS["ONE_PROC_DRAFTON_OLD"], NS["ONE_PROC_DRAFTON_NEW"]),
        ("EVIDENCE_CONT", *evid_pair(16)),
        ("BOOTFAIL", NS["BOOTFAIL_SKIP_OLD"], NS["BOOTFAIL_SKIP_NEW"]),
    ],
    "part3d": [
        ("ONE_PROC", NS["ONE_PROC_DRAFTON_OLD"], NS["ONE_PROC_DRAFTON_NEW"]),
        ("EVIDENCE_CONT", *evid_pair(16)),
        ("BOOTFAIL", NS["BOOTFAIL_PLAIN_OLD"], NS["BOOTFAIL_PLAIN_NEW"]),
    ],
}

MARKER = 'class PortOccupied(BootFailed):\n    pass\n'

def apply(name: str, path: Path) -> list:
    src = path.read_text()
    report = []
    for tag, old, new in COMMON + EXTRA[name]:
        n = src.count(old)
        if n != 1:
            report.append(f"{name}/{tag}: ANCHOR_COUNT={n} REFUSING")
            return report
        src = src.replace(old, new)
        report.append(f"{name}/{tag}: ok")
    if src.count(MARKER) != 1:
        report.append(f"{name}/helper-insert: MARKER_COUNT={src.count(MARKER)} REFUSING")
        return report
    src = src.replace(MARKER, MARKER + "\n" + HELPER)
    report.append(f"{name}/helper-insert: ok")
    path.write_text(src)
    return report

all_lines = []
for name, path in FILES.items():
    all_lines += apply(name, path)
print("\n".join(all_lines))
sys.exit(0 if all(l.endswith("ok") for l in all_lines) else 1)
