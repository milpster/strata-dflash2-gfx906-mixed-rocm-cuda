"""Which Markdown files are current pages and which are archived history.

One list, used by the release check (tools/release_manifest.py) and the link check (tools/check_links.py), so the two
agree about what "current" means.  Standard library only.
"""
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Folders that are never scanned: dependencies, build output, version control, other people's code.
SKIP_DIRS = {".git", "node_modules", "third_party", "dist", "target", "build", "__pycache__", ".venv", "venv"}

# Archived material: dated reports, finished campaigns, release notes, measurement logs.  They keep the versions and
# the links they had when they were written.  (Folders end in "/"; "docs/release-notes-" is a file-name prefix.)
ARCHIVE_PREFIXES = (
    "docs/history/",
    "docs/bench-results/",
    "phaseA-tests/",
    "docs/release-notes-",
    # Fork layout: agent campaign folders are dated logs and a fork twin of docs/bench-results, so they are history too.
    "run/",
    "bench/results/",
)

# Single archived pages.  The old-layout app copies under apps/host/ that have a mirror in docs/history/apps/host/ were read
# with the versions and links of when they were written.  The rest of apps/host/docs/ is live fork documentation (for
# example design-system-notes.md and interaction-guidelines.md) and stays checked, so no prefix covers that folder.
ARCHIVE_FILES = (
    "apps/host/audit-fixes/PROGRESS.md",
    "apps/host/docs/README-historical.md",
    "apps/host/docs/chat-shell-2026-10-06.md",
    "apps/host/docs/design-improvements-2026-10-05.md",
    "apps/host/docs/engine-models-onboarding-2026-10-05.md",
    "apps/host/docs/persona-review-2026-10-05/decision-report.md",
    "apps/host/docs/persona-review-2026-10-05/implementation-verification.md",
    "apps/host/docs/user-feedback-2026-10-05.md",
    "apps/host/docs/user-feedback-2026-10-06.md",
)


def rel(path):
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def is_archived(relpath):
    return relpath in ARCHIVE_FILES or any(relpath.startswith(p) for p in ARCHIVE_PREFIXES)


def _skipped(relpath):
    parts = relpath.split("/")
    return any(p in SKIP_DIRS for p in parts[:-1]) or (len(parts) > 1 and parts[0].startswith("wt-"))


def _git_markdown(root):
    """The .md files git knows about (tracked, plus untracked files that are not ignored), or None outside a git tree.
    Ignored build trees (for example a llama.cpp copy under build-*/_deps) are therefore never scanned."""
    try:
        r = subprocess.run(["git", "-C", root, "ls-files", "-z", "-co", "--exclude-standard", "--", "*.md"],
                           capture_output=True, text=True, encoding="utf-8", timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return [p for p in r.stdout.split("\0") if p and os.path.isfile(os.path.join(root, p))]


def markdown_files(root=None):
    """Every .md file under the repository as (relative path, archived?), sorted."""
    root = root or ROOT
    listed = _git_markdown(root)
    if listed is not None:
        return sorted((r, is_archived(r)) for r in listed if not _skipped(r))
    out = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not (d.startswith("wt-") and base == root)]
        for name in files:
            if name.endswith(".md"):
                r = os.path.relpath(os.path.join(base, name), root).replace(os.sep, "/")
                out.append((r, is_archived(r)))
    return sorted(out)


def current_pages(root=None):
    return [r for r, archived in markdown_files(root) if not archived]
