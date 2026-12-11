#!/usr/bin/env bash
# Launch the Alibi Datasette record explorer on the host (read-only snapshot).
#
# Binds 127.0.0.1 by default: Datasette has no auth and this is the full
# financial DB, so it is NOT exposed on the LAN. Reach it from another machine
# via an SSH tunnel (`ssh -L 8001:localhost:8001 <host>`) or Tailscale. To expose
# it deliberately, set ALIBI_DATASETTE_HOST=0.0.0.0 and put auth in front.
#
# Datasette + plugins are a uv tool (no project-dependency coupling), installed
# once into uv's tool directory and run from there. Not `uv tool run`: its
# environment lives in uv's cache, and the running process holds the cache lock,
# which blocks the weekly `uv cache prune` (2026-11-30). Upgrade by hand:
# `uv tool upgrade datasette`.
set -euo pipefail

cd "$(dirname "$0")/.."

HOST="${ALIBI_DATASETTE_HOST:-127.0.0.1}"
PORT="${ALIBI_DATASETTE_PORT:-8001}"
DB="data/explore/alibi-explore.db"

# Ensure a snapshot exists before serving.
[ -f "$DB" ] || scripts/datasette_snapshot.sh

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
TOOL_PY="$(uv tool dir)/datasette/bin/python"
if ! "$TOOL_PY" -c 'import datasette_vega' 2>/dev/null; then
  uv tool install --quiet --force --with datasette-vega datasette >&2
fi

exec "$(uv tool dir --bin)/datasette" \
  --immutable "$DB" \
  --metadata datasette/metadata.yaml \
  --host "$HOST" \
  --port "$PORT" \
  --setting sql_time_limit_ms 8000 \
  --setting default_page_size 50 \
  --setting max_returned_rows 2000
