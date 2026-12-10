#!/usr/bin/env bash
# Remove packaging build outputs without touching dev data or asset symlinks.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

rm -rf \
  "$REPO_ROOT/build" \
  "$REPO_ROOT/dist/Diastole.app" \
  "$REPO_ROOT/dist/Diastole" \
  "$REPO_ROOT/dist/3D_assets" \
  "$REPO_ROOT/dist/assets" \
  "$REPO_ROOT/dist/.cache" \
  "$REPO_ROOT/dist/outputs"

echo "Removed PyInstaller outputs from build/ and dist/."
echo "Kept: assets/magenta-rt-v2 symlinks, .cache/ and outputs/."
