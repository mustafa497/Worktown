#!/bin/sh
# Container entrypoint for the Worktown API.
# WORKTOWN_ROOT is the persistent volume; clients/ and data/ live under it.
# First boot on an empty volume: copy in the clients baked into the image, then
# rebuild the knowledge base from their docs (local embedding only, no API key needed).
set -e

ROOT="${WORKTOWN_ROOT:?set WORKTOWN_ROOT to the volume mount, e.g. /data}"
SEED="${WORKTOWN_SEED:-/app/seed}"
mkdir -p "$ROOT/clients" "$ROOT/data"

if [ -z "$(ls -A "$ROOT/clients")" ] && [ -d "$SEED/clients" ]; then
  cp -R "$SEED/clients/." "$ROOT/clients/"
  echo "start: seeded $ROOT/clients from the image"
fi

# One-off repair, off by default: WORKTOWN_RESEED=1 copies seed files missing from the
# volume (never overwrites) and re-runs incremental ingest for every client. Unset it
# afterwards, or documents deleted in the UI come back on the next boot.
if [ "${WORKTOWN_RESEED:-}" = "1" ] && [ -d "$SEED/clients" ]; then
  cp -Rn "$SEED/clients/." "$ROOT/clients/" 2>/dev/null || true
  echo "start: reseed copied missing files into $ROOT/clients"
  REINGEST=1
fi

if [ ! -f "$ROOT/data/worktown.db" ] || [ "${REINGEST:-}" = "1" ]; then
  for dir in "$ROOT"/clients/*/; do
    id=$(basename "$dir")
    [ -f "$dir/client.yaml" ] || continue
    echo "start: building knowledge base for $id"
    wt ingest "$id" || echo "start: ingest failed for $id (continuing)"
  done
fi

exec wt serve --host 0.0.0.0 --port "${PORT:-8000}"
