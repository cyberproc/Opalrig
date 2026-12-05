#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
. ./h-manifest.conf
[[ ! -f $CUSTOM_CONFIG_FILENAME ]] && { . ./h-config.sh || exit 1; }
. "$CUSTOM_CONFIG_FILENAME"

mkdir -p "$(dirname "$CUSTOM_LOG_BASENAME")"
export LD_LIBRARY_PATH="$PWD:${LD_LIBRARY_PATH}"
# shellcheck disable=SC2086  # EXTRA is intentionally word-split
./opalrig "${ARGS[@]}" $EXTRA "$@" 2>&1 | tee --append "$CUSTOM_LOG_BASENAME.log"
