#!/usr/bin/env bash
# sync_github.sh — Push current LaTeX source to GitHub (clean, no large files)
# Run from repo root: bash scripts/sync_github.sh
set -e

REMOTE="github"
TARGET_BRANCH="main"

echo "=== GitHub sync: creating clean snapshot ==="

# Save current branch
CURRENT=$(git rev-parse --abbrev-ref HEAD)

# Create orphan snapshot
git checkout --orphan _github_tmp
git reset HEAD -- .
git add -A
git commit -m "GitHub sync: $(git log $CURRENT -1 --pretty='%s') [$(date +%Y-%m-%d)]"

# Force push to GitHub main
git push $REMOTE _github_tmp:$TARGET_BRANCH --force

# Return to working branch
git checkout -f $CURRENT
git branch -D _github_tmp

echo "=== Done: pushed to github/$TARGET_BRANCH ==="
