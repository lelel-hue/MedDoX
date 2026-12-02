#!/usr/bin/env bash
# Smoke-scale Knowledge Construction run on the fictional sample document.
# Requires OPENAI_API_KEY (and OPENAI_BASE_URL for a non-OpenAI gateway). Role models default to
# meddox.multi_agent_models; override with MEDDOX_*_MODEL. Section summaries use OPENAI_MODEL.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-src}"
: "${OPENAI_API_KEY:?export OPENAI_API_KEY first}"
PY="${PYTHON:-python3}"

PRE_DIR="${PRE_DIR:-output/sample_preprocessed}"
OUT_DIR="${OUT_DIR:-output/kc}"
EMBED="${EMBED:-BAAI/bge-m3}"

# The sample sections are ~200 characters, so --summary-ratio is raised from 0.10 to 0.5;
# otherwise every section is below the minimum summary length and the summary bank is empty.
"$PY" -m meddox.cli.main preprocess \
  --input-json examples/sample_content_list.json \
  --output-dir "$PRE_DIR" \
  --doc-id sample_demo \
  --summary-ratio 0.5

"$PY" -m meddox.cli.main generate \
  --input-processed-json "$PRE_DIR/processed_docs/sample_demo.processed.json" \
  --summary-db "$PRE_DIR/summary_db.json" \
  --output "$OUT_DIR" \
  --synthesis-mode knowledge \
  --limit 1 \
  --max-questions 1 \
  --reflector-period 1 \
  --embedding-model-path "$EMBED" \
  --device "${DEVICE:-cpu}"

echo "Done. Output: $OUT_DIR"
