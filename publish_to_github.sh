#!/usr/bin/env bash
# =============================================================================
# publish_to_github.sh — One-Command Publisher & Release Trigger for 5mic
# Target Repository: https://github.com/5ivesaw/5mic
# =============================================================================
set -euo pipefail

REPO_URL="${1:-https://github.com/5ivesaw/5mic.git}"

echo "🎙️ Preparing 5mic repository for publishing to ${REPO_URL}..."

if [ ! -d ".git" ]; then
    git init
    git branch -M main
fi

if git remote get-url origin >/dev/null 2>&1; then
    git remote set-url origin "${REPO_URL}"
else
    git remote add origin "${REPO_URL}"
fi

git add -A
if ! git diff --cached --quiet; then
    git commit -m "feat: initial release of 5mic — Real-Time Frankenstein Voice Mimic Engine"
fi

git tag -f v1.0.0

echo "🚀 Pushing main branch and v1.0.0 tag to ${REPO_URL} (triggers GitHub Actions Windows + Linux builds)..."
git push -u origin main --force
git push origin v1.0.0 --force

echo "✅ Published! Check https://github.com/5ivesaw/5mic/actions for your Windows & Linux builds."
