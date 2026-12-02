# MedDoX experience synthesis

This directory is the multi-agent synthesis driver of MedDoX. It turns MinerU `content_list` exports of medical documents
into evidence-grounded experience records in two stages: Knowledge Construction (`--synthesis-mode knowledge`) and
Clinical Integration (`--synthesis-mode clinical`).

English prompt specifications and the architecture guide are in [`../prompt/readme.md`](../prompt/readme.md). The driver
ships the Chinese prompt instantiations used for the Chinese medical textbooks in our experiments.

## Install

Python ≥ 3.10. The full setup (models, environment variables, end-to-end walkthrough) is in the
[top-level README](../README.md). For the synthesis driver alone:

```bash
cd synthesis
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # add [azure] for --llm-backend azure
```

`meddox-syn` is equivalent to `python3 -m meddox.cli.main`. For `--help` or `preprocess --dry-run` without installing:

```bash
export PYTHONPATH=src
python3 -m meddox.cli.main --help
```

## Agents and role models

| Role | Module | Flag | Default |
|------|--------|------|---------|
| Planner | `agents/planner.py` | `--planner-model` | `gpt-5.4-mini` |
| Entity Miner (KC) | `agents/entity_miner.py` | `--entity-miner-model` | `gpt-5.4-mini` |
| Examiner | `agents/best_of_n_examiner.py`, `agents/clinical_examiner.py` | `--examiner-model` | `gpt-5.2` |
| Student | `agents/student.py`, `agents/clinical_student.py` | `--student-model` | `gpt-5.2` |
| Judge | `agents/judge.py` | `--judge-model` | `claude-sonnet-4-7` |
| Reflector | `agents/reflector.py` | `--reflector-model` | `gpt-5.4-mini` |
| Consistency Refiner (CI) | `agents/consistency_refiner.py` | `--consistency-refiner-model` | `gpt-5.2` |
| Summary reranker (CI Student) | `agents/summary_relevance_rerank.py` | `--summary-rerank-model` | `gpt-5.4-mini` |

Each flag can also be set with the matching `MEDDOX_*_MODEL` environment variable (for example `MEDDOX_JUDGE_MODEL`).
All roles use the OpenAI-compatible gateway in `OPENAI_API_KEY` / `OPENAI_BASE_URL`; if `ANTHROPIC_BASE_URL` /
`ANTHROPIC_AUTH_TOKEN` are set, the Judge uses that gateway instead. Section summaries written during `preprocess` use
`OPENAI_MODEL`, and optional table/image enrichment uses `ENRICHMENT_API_KEY` / `ENRICHMENT_BASE_URL` / `ENRICHMENT_MODEL`
(DashScope-compatible endpoint by default). The Student
retriever and the Reflector memory bank use BGE-M3 (`BAAI/bge-m3`; pass `--embedding-model-path` or set
`MEDDOX_EMBEDDING_MODEL_PATH` for a local copy).

The two stages are orchestrated by `orchestration/knowledge_construction_board.py` and
`orchestration/clinical_integration_board.py`, which implement Algorithms E.1 and E.2 of the Supplementary Material over a
shared blackboard state (`state/agent_state.py`).

## Key options

| Option | Default | Meaning |
|--------|---------|---------|
| `--max-revision-rounds` | 2 | Maximum rounds R per sample (Algorithm E.2) |
| `--judge-mode` | `unified` | One Judge call scores all three dimensions (`per-metric`: one call per dimension) |
| `--reflector-period` | 10 | Reflector distills rules after K new trajectories |
| `--reflector-memory` | – | Optional memory-bank file to load and update |
| `--kc-coverage-rho` | 0.8 | KC stops a document unit once entity coverage reaches ρ |
| `--best-of-n` / `--best-of-n-candidates` | on / 3 | KC Best-of-N Examiner |
| `--ci-chunk-size` / `--ci-chunk-overlap` | 4000 / 500 | CI overlapping windows (characters) |
| `--ci-min-chunk-chars` | 1000 | CI skips sections shorter than this; lower it for short documents |
| `preprocess --summary-ratio` | 0.10 | Summary length ratio; sections with length × ratio < 80 are not summarized |

Run `meddox-syn generate --help` for the full list.

## Commands

```bash
# Structure-only preview (no LLM)
python3 -m meddox.cli.main preprocess \
  --input-json examples/sample_content_list.json \
  --output-dir output/sample_preview \
  --doc-id sample_demo \
  --dry-run

# Smoke runs on the sample document (require an API key and the embedder)
EMBED=/abs/path/to/bge-m3 bash scripts/run_kc_min.sh     # writes output/kc
EMBED=/abs/path/to/bge-m3 bash scripts/run_ci_min.sh     # writes output/ci
```

The scripts also read `PYTHON` (interpreter, default `python3`) and `DEVICE` (embedder device, default `cpu`).

`examples/sample_content_list.json` is a fictional short document for wiring checks, not a medical source.

Outputs per run: `dataset.json` (accepted experiences only), `traces.json` (full trajectories, including Judge scores and
revision rounds), `chunk_skips.json`, `reflector_memory.json` (Reflector memory bank), and `token_usage.json`.
`dataset.json` keeps the source text (`document_unit`, `retrieved_context_full`); remove these fields before sharing
records derived from documents you are not allowed to redistribute.

## Not included

- Synthesized experience repositories
- Source documents or their MinerU exports
- Azure endpoint tables (configure `MEDDOX_AZURE_ENDPOINTS_JSON` yourself if you use `--llm-backend azure`)
