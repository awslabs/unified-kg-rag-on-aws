#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Smoke-test the console a wheel carries: install WHEEL with the console
# extra into a clean virtual environment, start `run-console --backend local`
# from an empty directory (no source checkout, no UKR_CONSOLE_WEB_DIRECTORY)
# and check that GET / serves INDEX, the built client's index.html, byte for
# byte.
#
# Usage: smoke_console_wheel.sh WHEEL INDEX [PORT]
set -euo pipefail

wheel=$(realpath "$1")
index=$(realpath "$2")
port=${3:-8599}
token="wheel-smoke-token-0123456789"
work=$(mktemp -d)
pid=
cleanup() {
  if [ -n "$pid" ]; then kill "$pid" 2>/dev/null || true; fi
  rm -rf "$work"
}
trap cleanup EXIT

uv venv -q --python 3.12 "$work/venv"
VIRTUAL_ENV="$work/venv" uv pip install -q "${wheel}[console]"
mkdir "$work/workspace"
cd "$work"
unset UKR_CONSOLE_WEB_DIRECTORY
UKR_CONSOLE_TOKEN=$token "$work/venv/bin/run-console" --backend local \
  --source-directory "$work/workspace" --cache-directory "$work/cache" \
  --port "$port" > "$work/console.log" 2>&1 &
pid=$!
# Until the server answers at all (000: no connection yet), or exits.
status=000
for _ in $(seq 60); do
  status=$(curl -s -o "$work/served.html" -w '%{http_code}' \
    -H "X-Console-Token: $token" "http://127.0.0.1:$port/") || status=000
  if [ "$status" != 000 ] || ! kill -0 "$pid" 2>/dev/null; then break; fi
  sleep 1
done
if [ "$status" != 200 ] || ! cmp "$work/served.html" "$index"; then
  echo "GET / answered HTTP $status, not the client's index.html; the console's log:" >&2
  cat "$work/console.log" >&2
  exit 1
fi
echo "GET / served the packaged client's index.html ($(wc -c < "$index") bytes)"
