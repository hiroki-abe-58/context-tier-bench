#!/usr/bin/env bash
# Replace the GitHub repository contents with this directory tree, structure intact.
#
# Run from inside the extracted context-tier-bench/ directory:
#
#     cd context-tier-bench && ./push.sh
#
# The script refuses to run anywhere else. Creating a git repository in the
# wrong directory -- a projects folder, or $HOME -- is easy to do by accident
# and annoying to undo, so the guards below are deliberately strict.
set -euo pipefail

REMOTE="git@github.com:hiroki-abe-58/context-tier-bench.git"

# --- Guard 1: are we where we think we are? ---------------------------------
# Marker files that only exist together in this project. If any is missing,
# this is not the repository root and we must not touch it.
REQUIRED=("pyproject.toml" "src/context_tier_bench/__init__.py" "tests/test_strategies.py")

for marker in "${REQUIRED[@]}"; do
    if [[ ! -f "$marker" ]]; then
        echo "refusing to run: $PWD does not look like context-tier-bench" >&2
        echo "  missing: $marker" >&2
        echo "  cd into the extracted context-tier-bench/ directory first." >&2
        exit 1
    fi
done

# --- Guard 2: is a parent directory already a git repository? ---------------
# Running git init inside someone else's working tree creates nested repos and
# a lot of confusion. Bail out and let a human decide.
parent="$(cd .. && pwd)"
while [[ "$parent" != "/" ]]; do
    if [[ -d "$parent/.git" ]]; then
        echo "refusing to run: a parent directory is already a git repository" >&2
        echo "  found: $parent/.git" >&2
        echo "  move this directory somewhere outside that repository first." >&2
        exit 1
    fi
    parent="$(dirname "$parent")"
done

# --- Guard 3: confirm before force-pushing ----------------------------------
echo "About to replace the contents of:"
echo "  $REMOTE"
echo "with the tree at:"
echo "  $PWD"
echo
find . -path ./.git -prune -o -type f -print | sort | sed 's/^/  /'
echo
read -r -p "Force-push this tree? [y/N] " reply
[[ "$reply" == "y" || "$reply" == "Y" ]] || { echo "aborted."; exit 1; }

# --- Do it ------------------------------------------------------------------
find . -name '.DS_Store' -delete
rm -rf .git

git init -q
git add .
git commit -qm "Tiered vs flat context cost model with tests and reproducible results"
git branch -M main
git remote add origin "$REMOTE"
git push -f -u origin main

echo
echo "Pushed. Verify the tree renders with directories:"
echo "  https://github.com/hiroki-abe-58/context-tier-bench"
