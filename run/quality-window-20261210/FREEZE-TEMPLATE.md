Quality window 20261210 - freeze template (not signed)

This file is a skeleton. Section 8.3 of the plan must be frozen before the first
request of the 12-hour quality run. The JSON beside it holds the same fields.
A value of null means the number is not known yet and must be filled at the run.

Fill before the first request:
- Part A: dataset path and sha256, the 164 problem ids, prompt text per item.
- Part B: items-part-b-ordered.json (operator order), its sha256, prompt texts.
- Pinned EvalPlus and LiveCodeBench revisions: git commit and file hashes.
- Request seed (no published value), plus the already fixed request block.
- Exact grader command lines for both parts, sandbox argv, memory limits.
- Engine sha256 values: incumbent, candidate, helper (plan gives prefixes only).
- Window start time and each clock point; measured grading time.

Check before the first request:
- The pinned input file still hashes to d0fdef6d...176c.
- Recompute the section 8.3 hash and compare to 6f0e14ba...5d2a8. A mismatch
  means the plan changed and the freeze is void.
- Request block reads xhigh, budget 0, max output 80000, 1.0/0.95/20.
- timeout_s 4500 is passed explicitly, not the module default 1800.
- Both graders pass on reference solutions and recorded outputs inside bwrap.
- free -g shows at least the confirmed floor before grading starts.
- Production is reserved by the operator, with no other session restarting it.
- Incumbent boot identity and both helper connections are asserted.
- Template still says freeze_complete false until the hash step is done.

Signing order:
1. Item lists and prompt texts.
2. Request block.
3. Graders and sandbox.
4. Hash of section 8.3, then set freeze_complete true.

Never fill a value that is not measured or stated in the plan.
Record with each null field the command that produced its value.
