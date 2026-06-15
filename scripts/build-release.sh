#!/usr/bin/env bash
set -euo pipefail

# Build the kvcdn release binary using Dagger and export it to ./dist/.
#
# Requires the Dagger CLI: https://docs.dagger.io/install
#
# Usage:
#   ./scripts/build-release.sh

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if ! command -v dagger >/dev/null 2>&1; then
    echo "dagger CLI not found. Install from https://docs.dagger.io/install" >&2
    exit 1
fi

mkdir -p "$REPO_ROOT/dist"

cd "$REPO_ROOT/ci/dagger"
dagger call release --src="$REPO_ROOT" export --path="$REPO_ROOT/dist"

ls -lh "$REPO_ROOT/dist/kvcdn-x86_64-unknown-linux-gnu.tar.gz"
