# MedDoX inference

Hybrid retrieval over synthesized experiences, then in-context generation with a local chat LLM. Entry point: `meddox.py`. Retrieval weights and the experience schema are in [`../prompt/inference/hybrid_retrieval.md`](../prompt/inference/hybrid_retrieval.md) and [`../configs/paper_defaults.yaml`](../configs/paper_defaults.yaml).

Run from the repository root:

```bash
export EMBED_MODEL_PATH=models/bge-m3
export RERANKER_MODEL_PATH=models/bge-reranker-v2-m3
export LLM_MODEL_PATH=models/target-llm

python inference/meddox.py --queries queries.jsonl --query-field case_report \
  --kc-pool out/book/kc --ci-pool out/book/ci \
  --out-dir out/infer
```

`scripts/run_inference.sh` wraps the same command. Set `QUERIES`, `KC_POOL`, and `CI_POOL`; optional `GPUS` (`0,1` or `cpu`). Extra arguments are forwarded.

## Inputs

- `--queries`: JSONL. The id is read from `_id`, `ID`, or `id` (generated if missing). The query text comes from `--query-field` (default `case_report`). Other fields are copied to the output.
- `--kc-pool` / `--ci-pool`: one or more `dataset.json` files or synthesis output directories (searched recursively). Only experiences with `judge_eval.decision == "PASS"` are indexed.
- Model paths may be flags (`--model-path`, `--embed-model`, `--reranker-model`) or `LLM_MODEL_PATH`, `EMBED_MODEL_PATH`, `RERANKER_MODEL_PATH`. They must be local directories.
- `--gpus`: one generation worker per GPU, or `cpu`. Default is `0` when CUDA is available, otherwise `cpu`. `--embed-device` and `--rerank-device` follow the same rule.
- PrimeKG is optional. Pass `kg.csv` from the [PrimeKG release](https://github.com/mims-harvard/PrimeKG) with `--primekg-kg-csv` or `PRIMEKG_KG_CSV`. Without it, keyword expansion is off. Extend the Chinese-to-English lexicon with `--primekg-cn-lexicon my_lexicon.json` (`{"肌痛": "Myalgia"}`).

## Flags

| Flag | Role |
|------|------|
| `--w-dense` `--w-bm25` `--w-keyword` | Fusion weights (default 0.5 / 0.2 / 0.3) |
| `--dense-top-k` `--sparse-top-k` `--rerank-pool-size` `--final-top-k` | Candidate pool and number of injected experiences (default top 3) |
| `--retrieval-only` | Write retrieval and stop, without loading the target LLM |
| `--smoke` | Load the target LLM and generate one short answer |
| `--fresh` | Ignore answers already in `answers.jsonl` |
| `--prompt-template` | Replace `prompt/inference/answer_with_experience.txt`; must contain `{rag_context}` and `{query}` |

Embeddings are cached in `--cache-dir`.

## Outputs

| File | Content |
|------|---------|
| `answers.jsonl` | Input fields plus `answer` |
| `retrieval.jsonl` | Top experiences, channel scores, and the injected context |
| `traces.jsonl` | Full prompt and generation metadata |
| `run_summary.json` | Run summary |

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `CUDA is not available` | `--gpus cpu`, or install a CUDA build of PyTorch |
| `Set --embed-model or EMBED_MODEL_PATH` | Download local model directories (`hf download`, see the top-level README) |
