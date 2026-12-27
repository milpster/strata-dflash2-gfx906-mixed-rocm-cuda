#!/usr/bin/env bash
# stage_merge_index_20261226.sh - stage the nemochonk merge worktree into the git index.
# Usage: journal/stage_merge_index_20261226.sh [--dry-run] [--with-journal] [--with-brainfile]
# A real run needs an explicit operator go (Oracle ruling ses_d4de63e84ffeLhTEZcR045BRrN).
# It only writes the index plus status snapshots under out/final_offline_verify_20261224/.
# It never commits, pushes, edits tracked files, or stages journal/*.sh and out/ content.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd -P)
cd "$ROOT"

DRY_RUN=0
WITH_JOURNAL=0
WITH_BRAINFILE=0

usage() {
  printf '%s\n' \
    "usage: journal/stage_merge_index_20261226.sh [--dry-run] [--with-journal] [--with-brainfile]" \
    "" \
    "  --dry-run        print the exact git commands and file lists, stage nothing" \
    "  --with-journal   also stage untracked journal markdown (journal/**/*.md only)" \
    "  --with-brainfile also stage brainfile.txt (left unstaged by default)"
}

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --with-journal) WITH_JOURNAL=1 ;;
    --with-brainfile) WITH_BRAINFILE=1 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'error: unknown argument: %s\n' "$arg" >&2; usage >&2; exit 2 ;;
  esac
done

ENGINE_DIRS=(
  engine/include/strata/nemochonk
  engine/src/nemochonk
  engine/tests/nemochonk
)
NON_ENGINE=(
  serve/test_progress_reused.py
  terminal/tests/__init__.py
  terminal/tests/terminal/test_fork_layout_move_guard.py
  tests/terminal/test_nemochonk_prefill_wiring.py
  tests/terminal/test_nemochonk_tensorfold_flag.py
  tools/test_check_harness_steps.py
  tools/test_setup_installed_layout.py
)
ESSENTIAL=(
  engine/CMakeLists.txt
  docs/history/LINK-BASELINE.md
  tools/check
  engine/CMakePresets.json
  .github/workflows/check.yml
  tests/terminal/test_docker_files.py
  .gitignore
  .gitattributes
)
SNAPSHOT_DIR=out/final_offline_verify_20261224
FAILS=0

fail() { printf 'FAIL: %s\n' "$*" >&2; FAILS=$((FAILS + 1)); }
die() { printf 'REFUSING: %s\n' "$*" >&2; exit 1; }
step() { printf '\n== %s\n' "$*"; }
show() { printf '  + %s\n' "$*"; }
run() {
  if [[ $DRY_RUN -eq 1 ]]; then
    show "$@"
    return 0
  fi
  show "$@"
  "$@"
}

if [[ ! -e "$ROOT/.git" ]]; then
  die "not a git working tree: $ROOT"
fi
TOPLEVEL=$(git rev-parse --show-toplevel)
if [[ $TOPLEVEL != "$ROOT" ]]; then
  die "script root $ROOT is not the git toplevel $TOPLEVEL"
fi

MODE=REAL
if [[ $DRY_RUN -eq 1 ]]; then MODE=dry-run; fi
printf 'repo root: %s\nmode     : %s\n' "$ROOT" "$MODE"

step "preflight"
mapfile -t unmerged < <(git diff --name-only --diff-filter=U)
mapfile -t staged_deleted < <(git diff --cached --name-only --diff-filter=D)
mapfile -t worktree_deleted < <(git ls-files --deleted)
printf 'unmerged paths     : %d\n' "${#unmerged[@]}"
printf 'staged deletions   : %d\n' "${#staged_deleted[@]}"
printf 'worktree deletions : %d\n' "${#worktree_deleted[@]}"
if (( ${#unmerged[@]} > 0 )); then
  for f in "${unmerged[@]}"; do printf '  ! %s\n' "$f"; done
  die "unmerged paths present; resolve them before staging"
fi
if (( ${#staged_deleted[@]} > 0 )); then
  for f in "${staged_deleted[@]}"; do printf '  ! %s\n' "$f"; done
  die "staged deletions present in the index"
fi
if (( ${#worktree_deleted[@]} > 0 )); then
  for f in "${worktree_deleted[@]}"; do printf '  ! %s\n' "$f"; done
  die "tracked files are deleted in the worktree; git add -u would stage those deletions"
fi

step "required untracked set"
mapfile -t engine_untracked < <(git ls-files --others --exclude-standard -- "${ENGINE_DIRS[@]}")
non_engine=()
missing_required=()
for p in "${NON_ENGINE[@]}"; do
  if [[ ! -e $p ]]; then
    missing_required+=("$p")
    continue
  fi
  if git ls-files --error-unmatch -- "$p" >/dev/null 2>&1; then
    printf '  note: already tracked, handled by add -u: %s\n' "$p"
    continue
  fi
  non_engine+=("$p")
done
if (( ${#missing_required[@]} > 0 )); then
  for f in "${missing_required[@]}"; do printf '  ! %s\n' "$f"; done
  die "required untracked paths are missing from the worktree"
fi
required_all=("${engine_untracked[@]}" "${non_engine[@]}")
printf 'engine untracked   : %d\n' "${#engine_untracked[@]}"
printf 'non-engine untracked: %d of %d listed\n' "${#non_engine[@]}" "${#NON_ENGINE[@]}"
printf 'required total     : %d\n' "${#required_all[@]}"
for f in "${engine_untracked[@]}"; do printf '  = %s\n' "$f"; done
for f in "${non_engine[@]}"; do printf '  = %s\n' "$f"; done

step "unexpected untracked check"
mapfile -t all_untracked < <(git ls-files --others --exclude-standard)
unexpected=()
for f in "${all_untracked[@]}"; do
  case "$f" in
    out/*|verify_plan_review/*|journal/*) continue ;;
  esac
  matched=0
  for d in "${ENGINE_DIRS[@]}"; do
    if [[ $f == "$d/"* ]]; then matched=1; break; fi
  done
  if (( matched == 0 )); then
    for p in "${NON_ENGINE[@]}"; do
      if [[ $f == "$p" ]]; then matched=1; break; fi
    done
  fi
  if (( matched == 0 )); then
    unexpected+=("$f")
  fi
done
printf 'untracked total    : %d\n' "${#all_untracked[@]}"
printf 'unexpected         : %d\n' "${#unexpected[@]}"
if (( ${#unexpected[@]} > 0 )); then
  for f in "${unexpected[@]}"; do printf '  ! %s\n' "$f"; done
  die "unexpected untracked files outside out/, verify_plan_review/, journal/ and the required set"
fi

journal_md=()
journal_other=0
if (( WITH_JOURNAL == 1 )); then
  step "journal markdown set (--with-journal)"
  while IFS= read -r f; do
    if [[ $f == *.md ]]; then
      journal_md+=("$f")
    else
      journal_other=$((journal_other + 1))
    fi
  done < <(git ls-files --others --exclude-standard -- journal)
  printf 'journal md untracked : %d\n' "${#journal_md[@]}"
  printf 'journal odd files    : %d (never staged, includes journal/*.sh)\n' "$journal_other"
  for f in "${journal_md[@]}"; do printf '  = %s\n' "$f"; done
fi

mapfile -t pre_unstaged < <(git diff --name-only)
pre_untracked_count=${#all_untracked[@]}
printf '\nunstaged tracked modifications before: %d\n' "${#pre_unstaged[@]}"

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
BEFORE_SNAPSHOT="$SNAPSHOT_DIR/index_stage_before_$STAMP.status"
AFTER_SNAPSHOT="$SNAPSHOT_DIR/index_stage_after_$STAMP.status"
if [[ $DRY_RUN -eq 1 ]]; then
  printf 'snapshots that a real run writes: %s , %s\n' "$BEFORE_SNAPSHOT" "$AFTER_SNAPSHOT"
else
  mkdir -p "$SNAPSHOT_DIR"
  git status --porcelain > "$BEFORE_SNAPSHOT"
  printf 'before snapshot: %s\n' "$BEFORE_SNAPSHOT"
fi

step "staging plan"
run git add -u -- . ':(exclude)brainfile.txt'
if (( ${#engine_untracked[@]} > 0 )); then
  run git add -- "${engine_untracked[@]}"
else
  show "git add -- <engine untracked> (none)"
fi
if (( ${#non_engine[@]} > 0 )); then
  run git add -- "${non_engine[@]}"
else
  show "git add -- <non-engine untracked> (none)"
fi
if (( ${#journal_md[@]} > 0 )); then
  run git add -- "${journal_md[@]}"
elif (( WITH_JOURNAL == 1 )); then
  show "git add -- <journal markdown> (none)"
fi
if (( WITH_BRAINFILE == 1 )); then
  run git add -- brainfile.txt
else
  show "brainfile.txt left unstaged (pass --with-brainfile to stage it)"
fi

if [[ $DRY_RUN -eq 1 ]]; then
  step "post-checks skipped (dry-run)"
  printf '%s\n' \
    "  git diff --name-only empty (brainfile.txt excluded by design)" \
    "  unmerged paths 0, staged deletions 0" \
    "  no staged path under out/ or verify_plan_review/" \
    "  no staged added .so/.o/.a and no staged added ELF blob" \
    "  index blob equals worktree for ${#ESSENTIAL[@]} essential paths" \
    "  required untracked files all staged (count drops to 0)"
  step "summary (dry-run, nothing staged)"
  dry_mods=0
  for f in "${pre_unstaged[@]}"; do
    if [[ $f == brainfile.txt ]] && (( WITH_BRAINFILE == 0 )); then continue; fi
    dry_mods=$((dry_mods + 1))
  done
  printf 'would stage tracked modifications : %d (unstaged before: %d)\n' "$dry_mods" "${#pre_unstaged[@]}"
  printf 'would stage engine untracked      : %d\n' "${#engine_untracked[@]}"
  printf 'would stage non-engine untracked  : %d\n' "${#non_engine[@]}"
  printf 'would stage journal markdown      : %d\n' "${#journal_md[@]}"
  printf 'would stage brainfile.txt         : %s\n' "$([[ $WITH_BRAINFILE -eq 1 ]] && echo yes || echo no)"
  printf 'untracked files left             : %d\n' "$pre_untracked_count"
  printf 'no commit, no push, index untouched\n'
  exit 0
fi

step "post-checks"
git status --porcelain > "$AFTER_SNAPSHOT"
printf 'after snapshot : %s\n' "$AFTER_SNAPSHOT"

mapfile -t residual < <(git diff --name-only | grep -vxF 'brainfile.txt' || true)
printf 'unstaged tracked files (brainfile.txt excluded): %d\n' "${#residual[@]}"
if (( ${#residual[@]} > 0 )); then
  for f in "${residual[@]}"; do printf '  ! %s\n' "$f"; done
  fail "unstaged tracked changes remain; git diff --name-only is not empty"
fi
if git diff --name-only --quiet -- brainfile.txt; then
  printf 'brainfile.txt      : unmodified\n'
else
  printf 'brainfile.txt      : modified and intentionally unstaged\n'
fi

mapfile -t unmerged_after < <(git diff --name-only --diff-filter=U)
mapfile -t staged_deleted_after < <(git diff --cached --name-only --diff-filter=D)
printf 'unmerged paths after : %d\n' "${#unmerged_after[@]}"
printf 'staged deletions after: %d\n' "${#staged_deleted_after[@]}"
if (( ${#unmerged_after[@]} > 0 )); then fail "unmerged paths present in the index"; fi
if (( ${#staged_deleted_after[@]} > 0 )); then fail "staged deletions present in the index"; fi

mapfile -t staged_out_scope < <(git diff --cached --name-only | grep -E '^(out|verify_plan_review)/' || true)
printf 'staged under out/ or verify_plan_review/: %d\n' "${#staged_out_scope[@]}"
if (( ${#staged_out_scope[@]} > 0 )); then
  for f in "${staged_out_scope[@]}"; do printf '  ! %s\n' "$f"; done
  fail "paths under out/ or verify_plan_review/ are staged"
fi

mapfile -t added_paths < <(git diff --cached --name-only --diff-filter=A)
artifact_added=()
for f in "${added_paths[@]}"; do
  case "$f" in
    *.so|*.o|*.a|*.so.*) artifact_added+=("$f") ;;
  esac
done
printf 'staged added files   : %d\n' "${#added_paths[@]}"
printf 'staged added .so/.o/.a: %d\n' "${#artifact_added[@]}"
if (( ${#artifact_added[@]} > 0 )); then
  for f in "${artifact_added[@]}"; do printf '  ! %s\n' "$f"; done
  fail "build artifacts staged as added files"
fi

elf_candidates=()
if (( ${#added_paths[@]} > 0 )); then
  added_probe="$SNAPSHOT_DIR/.staged_added_$STAMP.txt"
  elf_probe="$SNAPSHOT_DIR/.staged_elf_$STAMP.txt"
  printf '%s\n' "${added_paths[@]}" | LC_ALL=C sort > "$added_probe"
  git grep --cached -l -F -e $'\177ELF' -- > "$elf_probe" 2>/dev/null || true
  LC_ALL=C awk 'NR==FNR{seen[$0]=1;next} ($0 in seen)' "$added_probe" "$elf_probe" > "$added_probe.elf"
  mapfile -t elf_candidates < "$added_probe.elf"
  rm -f "$added_probe" "$elf_probe" "$added_probe.elf"
fi
printf 'staged added ELF blobs: %d\n' "${#elf_candidates[@]}"
for f in "${elf_candidates[@]}"; do
  magic=$( ( git show ":$f" 2>/dev/null | head -c 4 | od -An -tx1 | tr -d ' \n' ) || true )
  if [[ $magic == 7f454c46 ]]; then
    printf '  ! %s\n' "$f"
    fail "staged added file is ELF: $f"
  else
    printf '  note: git grep match without ELF magic: %s (%s)\n' "$f" "${magic:-empty}"
  fi
done

step "essential index/worktree equality"
for p in "${ESSENTIAL[@]}"; do
  if [[ ! -e $p ]]; then
    fail "essential path missing from worktree: $p"
    continue
  fi
  wt_hash=$(git hash-object -- "$p")
  idx_hash=$(git rev-parse ":$p" 2>/dev/null || true)
  if [[ -z $idx_hash ]]; then
    fail "essential path not in index: $p"
  elif [[ $wt_hash != "$idx_hash" ]]; then
    fail "index blob differs from worktree: $p (worktree ${wt_hash:0:12} index ${idx_hash:0:12})"
  else
    printf '  ok %s %s\n' "${wt_hash:0:12}" "$p"
  fi
done

step "required untracked files remaining"
still_untracked=()
if (( ${#required_all[@]} > 0 )); then
  mapfile -t still_untracked < <(git ls-files --others --exclude-standard -- "${required_all[@]}")
fi
printf 'required untracked before: %d\n' "${#required_all[@]}"
printf 'required untracked after : %d\n' "${#still_untracked[@]}"
if (( ${#still_untracked[@]} > 0 )); then
  for f in "${still_untracked[@]}"; do printf '  ! %s\n' "$f"; done
  fail "required files are still untracked"
fi

step "summary"
staged_total=$(git diff --cached --name-only | wc -l | tr -d ' ')
untracked_after=$(git ls-files --others --exclude-standard | wc -l | tr -d ' ')
newly_staged=0
for f in "${pre_unstaged[@]}"; do
  if [[ $f == brainfile.txt ]] && (( WITH_BRAINFILE == 0 )); then continue; fi
  if ! git diff --name-only --quiet -- "$f"; then continue; fi
  newly_staged=$((newly_staged + 1))
done
printf 'staged tracked modifications : %d of %d unstaged before\n' "$newly_staged" "${#pre_unstaged[@]}"
printf 'staged engine untracked      : %d\n' "${#engine_untracked[@]}"
printf 'staged non-engine untracked  : %d\n' "${#non_engine[@]}"
printf 'staged journal markdown      : %d\n' "${#journal_md[@]}"
printf 'brainfile.txt staged         : %s\n' "$([[ $WITH_BRAINFILE -eq 1 ]] && echo yes || echo no)"
printf 'index entries staged in total: %s\n' "$staged_total"
printf 'untracked files before/after : %d / %s\n' "$pre_untracked_count" "$untracked_after"
printf 'snapshots                    : %s , %s\n' "$BEFORE_SNAPSHOT" "$AFTER_SNAPSHOT"
printf 'checks failed                : %d\n' "$FAILS"
printf 'no commit, no push performed\n'

if (( FAILS > 0 )); then
  printf 'RESULT: FAIL\n' >&2
  exit 1
fi
printf 'RESULT: OK\n'
