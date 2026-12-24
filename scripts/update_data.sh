#!/usr/bin/env bash
# Scheduled data update (run daily by launchd; see scripts/install_schedule.sh).
# Every run fetches games played since the last update and refreshes the
# predictions for the next few days' probable starters. Features, the
# benchmark model and the reports are rebuilt only when new games came in,
# so offseason runs take seconds. Output is appended to logs/update.log.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p logs
exec >> logs/update.log 2>&1
echo "=== Update started $(date '+%Y-%m-%d %H:%M:%S') ==="
appearances() { "$PY" -c "import json; print(json.load(open('data/raw/manifest.json'))['pitcher_appearances'])" 2>/dev/null || echo 0; }
before=$(appearances)
"$PY" src/fetch_data.py --incremental
after=$(appearances)
if [[ "$after" != "$before" || ! -f data/processed/features.parquet ]]; then
  echo "New pitcher appearances: $before -> $after; rebuilding."
  "$PY" src/build_features.py
  "$PY" src/train.py
  "$PY" src/evaluate.py
else
  echo "No new games since the last update; skipping the rebuild."
fi
"$PY" src/predict_upcoming.py --days 3
echo "=== Update finished $(date '+%Y-%m-%d %H:%M:%S') ==="
