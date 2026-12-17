STRATA QUALITY WINDOW 2026-12-10 - GRADER READINESS
Status: READY. Both graders and both datasets are installed and verified on 2026-12-10.

INTERPRETER AND VENV
venv path: /mnt/srcds/Strata/run/quality-window-20261210/venv
base interpreter: /home/srcds/.pyenv/versions/3.11.9/bin/python3 (Python 3.11.9)
The Strata .venv was not touched. pip freeze: grading/requirements-frozen.txt.

PINNED PACKAGES
evalplus==0.3.1 (PyPI), dataset release v0.1.10 (HUMANEVAL_PLUS_VERSION in evalplus/data/humaneval.py)
livecodebench: no PyPI distribution exists. Vendored from source commit 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24
  repository https://github.com/LiveCodeBench/LiveCodeBench
  copy: grader/livecodebench_vendor/lcb_runner (official package name of that commit)
  shim: grader/livecodebench_vendor/livecodebench re-exports codegen_metrics and check_correctness
  activation: plain .pth venv/lib/python3.11/site-packages/livecodebench_vendor.pth (one line, vendor dir)
  The pip editable finder mapped only 'lcb_runner' and had no 'livecodebench' module; it was removed.
  sha256 of the grading files:
    lcb_runner/evaluation/compute_code_generation_metrics.py 073f388cc78bf0eb0ad35eaeb8bb509c0a3664963e5305d2be13d6b6eb6f3d21
    lcb_runner/evaluation/testing_util.py b7cb6a8a69807bb868150a61742e25d7bb5328bbe01d514471b6ec43c9fa9ed2
    lcb_runner/evaluation/utils_execute.py fb86e4c0834ccedd3f057006410909aeb79d9970db54838a9bed79d7039624fa
    lcb_runner/evaluation/pass_k_utils.py 6af3ee55d40f96fa06fa511bd5e43d94b19604750e82454b4b3c1f45c5199010
    livecodebench/__init__.py d197fd626b88dfc5e93440c220ace3feeb11ea181571ccd5373145bdf7317228
  Import proofs:
    venv/bin/python -c "from livecodebench import codegen_metrics"
    venv/bin/python -c "from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics"

PART A DATASET
source: https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz
files: datasets/HumanEvalPlus.jsonl.gz sha256 272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101
       datasets/HumanEvalPlus-v0.1.10.jsonl sha256 42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f
evalplus identity: get_human_eval_plus_hash() = md5 of the decompressed jsonl bytes (evalplus/data/humaneval.py);
  the value is not hardcoded in the 0.3.1 wheel, it is computed at run time and written to the result json as "hash".
computed dataset_hash fe585eb4df8c88d844eeb463ea4d0302, expected fe585eb4df8c88d844eeb463ea4d0302 -> MATCH
rows 164, completeness_check passed. evalplus's own downloader produced a byte-identical cache file (sha256 42526ec0...).
Set HUMANEVAL_OVERRIDE_PATH to the local jsonl to grade offline.

PART B DATASET
file: datasets/lcb_test6.jsonl (raw test6.jsonl of dataset livecodebench/code_generation_lite, version_tag v6)
sha256 bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5, 175 rows, 134303240 bytes.
Private test cases are base64(zlib(pickle(json))) and decode with the pinned loader in
lcb_runner/benchmarks/code_generation.py (CodeGenerationProblem.__post_init__).
Item identity is question_id. The operator's T1 list carries no question id and is matched by text per the plan,
so grading needs the sample built from the matched question_id.

SANDBOX
evalplus 0.3.1 executes solutions in a forked multiprocessing.Process (eval/__init__.py unsafe_execute), not a
subprocess and not a container. It calls reliability_guard, which sets RLIMIT_AS/DATA/STACK to
EVALPLUS_MAX_MEMORY_BYTES (default 4 GiB) and disables subprocess and os functions.
Timeout per task: min(EVALPLUS_TIMEOUT_PER_TASK or 60, sum(time limits)) + 1 s, plus 1 s when not fast_check
(eval/__init__.py:236). Do not set EVALPLUS_TIMEOUT_PER_TASK to a string: evalplus compares it with a float and
raises TypeError '<' not supported between float and str.
Under prlimit --as=2GiB, EVALPLUS_MAX_MEMORY_BYTES must be <= 2 GiB or setrlimit raises
ValueError: not allowed to raise maximum limit. Use EVALPLUS_MAX_MEMORY_BYTES=2147483648.
Verified command (bwrap: no network, read-only root, window dir writable, 2 GiB address space, one worker):
  prlimit --as=2147483648 bwrap --unshare-net --unshare-pid --die-with-parent \
    --ro-bind / / --bind <window> <window> --tmpfs /tmp --dev /dev --proc /proc --chdir <window> \
    venv/bin/python -m evalplus.evaluate humaneval --samples SAMPLES.jsonl --parallel 1
Result: pass@1 0.833 on 5 canonical solutions plus 1 known-wrong (5/6). Exit 0, 20.92 s wall.
LiveCodeBench: codegen_metrics uses multiprocessing.Process per generation with timeout 6 s default
(plan's codegen_metrics call), and run_test calls the same reliability_guard (4 GiB default).

PART A GRADING COMMAND (the real 164-item run)
export XDG_CACHE_HOME=<window>/cache
export HUMANEVAL_OVERRIDE_PATH=<window>/datasets/HumanEvalPlus-v0.1.10.jsonl
export EVALPLUS_MAX_MEMORY_BYTES=2147483648
prlimit --as=2147483648 bwrap <flags above> venv/bin/python -m evalplus.evaluate humaneval --samples ARMA_SAMPLES.jsonl --parallel 1
Contracts: samples need all 164 task_ids (evalplus asserts len(completion_id) == len(problems)); each row is
{"task_id": "HumanEval/N", "completion": "<answer text after the prompt>"} or {"solution": "<full code>"}.
The prompt is the dataset prompt; a canonical_solution is body-only and must go in "completion".

PART B GRADING COMMAND (the frozen Part B items)
from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics
codegen_metrics(samples_list, generations_list, k_list=[1], num_process_evaluate=1, timeout=6)
samples_list entries are problem.get_evaluation_sample(): {"input_output": json.dumps({"inputs": [...],
"outputs": [...], "fn_name": ...})} built from public+private test cases; generations_list is one list per item.

MEASURED RATES AND PROJECTIONS
Part A: 6 items in 20.92 s single worker under bwrap = 3.49 s/item. 164 items -> ~572 s ~ 9.5 min
  (plus ground-truth pickle build for the full set on first run; the 6-item build took 0.06 s cached, 12.4 s first).
Part B: 5 items in 0.22 s single worker = 0.044 s/item. 60 items -> ~2.7 s.
  Correctness: abc387_b passes with a correct solution; abc387_f, abc387_a, abc387_c, abc388_d score 0 with a
  runs-but-wrong submission; a deliberately wrong submission scores 0 (pass@1 0.0). Grading is negligible against
  generation; trivial submissions grade faster than real model output, so treat 0.044 s/item as a lower bound.

BLOCKERS
None. Network was open for pinned packages, datasets and the pinned LiveCodeBench commit.
Note: the first evalplus run before XDG_CACHE_HOME was set wrote one ground-truth pickle to ~/.cache/evalplus; later
runs use <window>/cache. No interpreter outside the window venv was installed into.
