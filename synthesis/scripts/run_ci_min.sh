#!/usr/bin/env bash
# Smoke-scale Clinical Integration run; reuses the preprocess output of run_kc_min.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-src}"
: "${OPENAI_API_KEY:?export OPENAI_API_KEY first}"
PY="${PYTHON:-python3}"

PRE_DIR="${PRE_DIR:-output/sample_preprocessed}"
OUT_DIR="${OUT_DIR:-output/ci}"
EMBED="${EMBED:-BAAI/bge-m3}"

# The whole sample document is ~650 characters, below the default CI window minimum (1000).
"$PY" -m meddox.cli.main generate \
  --input-processed-json "$PRE_DIR/processed_docs/sample_demo.processed.json" \
  --summary-db "$PRE_DIR/summary_db.json" \
  --output "$OUT_DIR" \
  --synthesis-mode clinical \
  --all-heading-levels \
  --ci-min-chunk-chars 200 \
  --reflector-period 1 \
  --embedding-model-path "$EMBED" \
  --device "${DEVICE:-cpu}"

echo "Done. Output: $OUT_DIR"
