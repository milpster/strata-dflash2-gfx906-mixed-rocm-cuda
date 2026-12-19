"""Compatibility shim for the LiveCodeBench grader at commit 28fef95e.

The pinned source distribution installs its package as `lcb_runner`, so
`import livecodebench` has no module of its own. This shim re-exports the
official `codegen_metrics` unchanged from the vendored copy.
"""
from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics
from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness

__all__ = ["codegen_metrics", "check_correctness"]
