#!/usr/bin/env bash
# Builds opalrig-<version>.tar.gz, a HiveOS "custom miner" package:
#   opalrig/{opalrig, h-manifest.conf, h-config.sh, h-run.sh, h-stats.sh, README.md}
# Build on a system whose glibc is not newer than the rigs' (HiveOS images
# are Ubuntu 20.04/22.04 based); CI does this in an ubuntu:20.04 container.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-$ROOT/dist}
MAX_GLIBC=${MAX_GLIBC:-2.31}
VERSION=$(sed -n 's/^project(opalrig VERSION \([0-9.]*\).*/\1/p' "$ROOT/CMakeLists.txt")
[[ -n $VERSION ]] || { echo "cannot read version from CMakeLists.txt"; exit 1; }

cmake -S "$ROOT" -B "$ROOT/build-hiveos" -DCMAKE_BUILD_TYPE=Release -DOPALRIG_PORTABLE=ON
cmake --build "$ROOT/build-hiveos" -j"$(nproc)"
BIN=$ROOT/build-hiveos/opalrig

need=$(objdump -T "$BIN" | grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' | sort -uV | tail -1)
if [[ $(printf '%s\n%s\n' "$need" "$MAX_GLIBC" | sort -V | tail -1) != "$MAX_GLIBC" ]]; then
  echo "error: binary needs glibc $need, HiveOS rigs may only have $MAX_GLIBC."
  echo "       Build on Ubuntu 20.04 (or set MAX_GLIBC=$need if you know your rigs are newer)."
  exit 1
fi

STAGE=$(mktemp -d)
mkdir -p "$STAGE/opalrig" "$OUT"
cp "$BIN" "$STAGE/opalrig/"
strip "$STAGE/opalrig/opalrig" || true
cp "$ROOT"/hiveos/h-*.sh "$STAGE/opalrig/"
sed "s/@VERSION@/$VERSION/" "$ROOT/hiveos/h-manifest.conf" > "$STAGE/opalrig/h-manifest.conf"
cp "$ROOT/README.md" "$STAGE/opalrig/"
chmod +x "$STAGE"/opalrig/opalrig "$STAGE"/opalrig/h-*.sh
tar -C "$STAGE" -czf "$OUT/opalrig-$VERSION.tar.gz" opalrig
rm -rf "$STAGE"
echo "$OUT/opalrig-$VERSION.tar.gz (requires glibc >= $need)"
