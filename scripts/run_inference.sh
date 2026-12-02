#!/usr/bin/env bash
# MedDoX experience retrieval + in-context generation with a local LLM.
# Required env: LLM_MODEL_PATH, EMBED_MODEL_PATH, RERANKER_MODEL_PATH (local model directories)
# Required env: QUERIES (JSONL), KC_POOL / CI_POOL (dataset.json files or synthesis output directories)
# Optional env: PRIMEKG_KG_CSV, GPUS (e.g. "0,1" or "cpu"), PYTHON
# Extra arguments are forwarded to inference/meddox.py.
set -euo pipefail
: "${QUERIES:?set QUERIES=/path/to/queries.jsonl}"
: "${KC_POOL:?set KC_POOL=\"/path/to/kc_output ...\"}"
: "${CI_POOL:?set CI_POOL=\"/path/to/ci_output ...\"}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC2086
"${PYTHON:-python3}" "$ROOT/inference/meddox.py" --queries "$QUERIES" --kc-pool $KC_POOL --ci-pool $CI_POOL \
  ${GPUS:+--gpus "$GPUS"} "$@"
