#!/usr/bin/env bash
set -euo pipefail

# Fetches the pinned Blood UI workspace packages (pkg/abi, pkg/verify, pkg/ui)
# from anomalyco/blood so the repository stays lightweight while remaining 100% reproducible.

BLOOD_TAG="${BLOOD_TAG:-v0.0.23}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -f "$REPO_ROOT/pkg/ui/package.blood" && -f "$REPO_ROOT/pkg/abi/package.blood" && -f "$REPO_ROOT/pkg/verify/package.blood" ]]; then
  echo "[type-negative] pkg/ already present — skipping fetch."
  exit 0
fi

# Fast path: reuse local ~/.blood/src if already cloned
if [[ -d "$HOME/.blood/src/pkg/ui" && -d "$HOME/.blood/src/pkg/abi" && -d "$HOME/.blood/src/pkg/verify" ]]; then
  echo "[type-negative] Copying Blood UI packages from ~/.blood/src/pkg ..."
  mkdir -p "$REPO_ROOT/pkg"
  cp -a "$HOME/.blood/src/pkg/abi" "$HOME/.blood/src/pkg/verify" "$HOME/.blood/src/pkg/ui" "$REPO_ROOT/pkg/"
  exit 0
fi

echo "[type-negative] Sparse-cloning Blood ${BLOOD_TAG} UI packages from anomalyco/blood ..."
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

git clone --depth 1 --branch "$BLOOD_TAG" --filter=blob:none --sparse \
  https://github.com/anomalyco/blood.git "$TMP_DIR/blood"
git -C "$TMP_DIR/blood" sparse-checkout set pkg/abi pkg/verify pkg/ui

mkdir -p "$REPO_ROOT/pkg"
cp -a "$TMP_DIR/blood/pkg/abi" "$TMP_DIR/blood/pkg/verify" "$TMP_DIR/blood/pkg/ui" "$REPO_ROOT/pkg/"
echo "[type-negative] Blood UI packages ready in ./pkg/"
