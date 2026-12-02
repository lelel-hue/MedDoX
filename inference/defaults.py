"""Shared defaults for MedDoX experience retrieval (see configs/paper_defaults.yaml)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_INFERENCE_DIR = Path(__file__).resolve().parent
REPO_ROOT = _INFERENCE_DIR.parent

_CONFIGS = REPO_ROOT / "configs"
if str(_CONFIGS) not in sys.path:
    sys.path.insert(0, str(_CONFIGS))
from load_defaults import experience_is_accepted, load_paper_defaults  # noqa: E402

PAPER = load_paper_defaults()
_EXP = PAPER["experience_retrieval"]

DEFAULT_OUT_DIR = REPO_ROOT / "outputs"

# Score(q*, e_i) = α·Dense + β·BM25 + σ·Dense_KW
EXP_W_DENSE = float(_EXP["w_dense"])
EXP_W_BM25 = float(_EXP["w_bm25"])
EXP_W_KEYWORD = float(_EXP["w_keyword"])
EXP_FINAL_TOP_K = int(_EXP["final_top_k"])
EXP_DENSE_TOP_K = int(_EXP["dense_top_k"])
EXP_SPARSE_TOP_K = int(_EXP["sparse_top_k"])
EXP_RERANK_POOL_SIZE = int(_EXP["rerank_pool_size"])
EXP_EMBED_BATCH_SIZE = int(_EXP["embed_batch_size"])
EXP_MAX_CONTEXT_CHARS = int(_EXP["max_context_chars"])
EXP_TEMPERATURE = float(_EXP["temperature"])
EXP_MAX_NEW_TOKENS = int(_EXP["max_new_tokens"])
EXP_BM25_K1 = float(_EXP["bm25_k1"])
EXP_BM25_B = float(_EXP["bm25_b"])

# Keyword-side PrimeKG expansion k_i -> k_i^exp
EXP_KG_MAX_SEED_TERMS = int(_EXP["primekg_max_seed_terms"])
EXP_KG_MAX_NEIGHBORS_PER_SEED = int(_EXP["primekg_max_neighbors_per_seed"])
EXP_KG_MAX_EXPANDED_TERMS = int(_EXP["primekg_max_expanded_terms"])

# Environment variable names for model / data paths
ENV_LLM_MODEL = "LLM_MODEL_PATH"
ENV_EMBED_MODEL = "EMBED_MODEL_PATH"
ENV_RERANKER_MODEL = "RERANKER_MODEL_PATH"
ENV_LOCAL_GPUS = "LOCAL_LLM_GPUS"
ENV_EMBED_DEVICE = "RAG_EMBED_DEVICE"
ENV_RERANK_DEVICE = "RAG_RERANK_DEVICE"
ENV_PRIMEKG_KG_CSV = "PRIMEKG_KG_CSV"


def env_path(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    return Path(value).expanduser()


def resolve_model_path(cli_value: str | None, *env_names: str) -> str | None:
    if cli_value:
        return str(Path(cli_value).expanduser().resolve())
    for name in env_names:
        path = env_path(name)
        if path is not None:
            return str(path.resolve())
    return None
