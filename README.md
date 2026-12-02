# MedDoX

Code for **"MedDoX: Multi-Agent Experience Learning for Document-Grounded Clinical Reasoning"** (AAAI 2027).

Repository: <https://github.com/lelel-hue/MedDoX>

MedDoX turns medical documents into a reusable repository of structured reasoning experiences. A multi-agent system
synthesizes the experiences in two stages, Knowledge Construction (KC) and Clinical Integration (CI). At inference time
the experiences are retrieved as in-context exemplars for any LLM, with no parameter updates.

This repository contains the core method:

- `synthesis/`: the multi-agent experience synthesis pipeline (document preprocessing, KC, CI);
- `inference/`: hybrid experience retrieval and in-context generation;
- `prompt/`: English prompt-level specifications of every agent, plus the architecture guide.

The synthesized experience repository is **not** released. Build your own with `synthesis/` from documents you have the
right to use.

**Contents:**
[Method overview](#method-overview) ·
[Installation](#installation) ·
[Quick start](#quick-start-sample-document) ·
[Your own documents](#running-on-your-own-documents) ·
[Inference](#inference-with-experiences) ·
[Configuration](#configuration-reference) ·
[Output formats](#output-formats) ·
[Troubleshooting](#troubleshooting)

## Method overview

- Experience record `e_i = (q_i, a_i, r_i, C_i, m_i, k_i)`: question or case, answer, reasoning trajectory, supporting
  evidence, the Judge's reflective comment, and keywords.
- Agents: Planner, Entity Miner (KC), Examiner, Student, Judge, Reflector, and Consistency Refiner (CI), coordinated through
  a shared blackboard state (Algorithms E.1 and E.2 in the Supplementary Material).
- Judge: weighted score `S = 0.30·rel + 0.45·med + 0.25·rea` on a 1–5 scale; a sample is accepted when `S ≥ τ = 3.5` and
  every dimension passes; at most `R = 2` rounds per sample, with failures routed to question or answer revision and weak
  evidence activating the extended summary retrieval channel.
- Reflector: distills batches of trajectories into Don't rules (failures), Do rules and exemplars (high-quality samples),
  stored in a memory bank M and injected into later Planner / Examiner / Student prompts.
- Inference: `Score = α·Dense(q*, q_i⊕a_i) + β·BM25(q*, q_i⊕a_i) + σ·DenseKW(q*, k_i^exp)` with
  `(α, β, σ) = (0.5, 0.2, 0.3)`; `k_i^exp` expands the experience keywords with PrimeKG phenotype/disease relations.
  Candidates are reranked with `bge-reranker-v2-m3` and the Top-3 experiences are injected as demonstrations.

The full data flow, agent prompts, and dynamic mechanisms are documented in [`prompt/readme.md`](prompt/readme.md).
Default hyperparameters are collected in [`configs/paper_defaults.yaml`](configs/paper_defaults.yaml).

### Repository layout

```
synthesis/                 synthesis driver, installed as the `meddox-syn` command (details: synthesis/README.md)
  src/meddox/agents/       Planner, Entity Miner, Examiner, Student, Judge, Reflector, Consistency Refiner
  src/meddox/orchestration KC / CI boards (Algorithms E.1 and E.2)
  examples/                fictional sample document (MinerU content_list format)
  scripts/                 run_kc_min.sh, run_ci_min.sh (smoke runs on the sample)
inference/meddox.py        hybrid experience retrieval + in-context generation with a local LLM
prompt/                    agent prompt specifications and the architecture guide
configs/                   paper_defaults.yaml and its loader
scripts/run_inference.sh   wrapper around inference/meddox.py
```

### Prompt language

The synthesis experiments use Chinese medical textbooks, so the runtime synthesis prompts in `synthesis/` are Chinese and
are kept verbatim. [`prompt/`](prompt/) contains English specifications with the same semantics. The inference prompt
template is [`prompt/inference/answer_with_experience.txt`](prompt/inference/answer_with_experience.txt).

## Installation

Requirements:

- Python ≥ 3.10. Commands below use bash syntax (Linux/macOS, or Git Bash/WSL on Windows).
- An OpenAI-compatible chat-completions API for the synthesis agents (any gateway that serves the models you choose).
- Hugging Face models: [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) (synthesis and inference),
  [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) (inference), and a target chat LLM in
  Hugging Face format (inference).
- GPU: optional. Synthesis only needs the embedder (CPU is fine). Inference generation runs on one or more GPUs, or on CPU
  for small models.

```bash
git clone https://github.com/lelel-hue/MedDoX.git
cd MedDoX
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install torch                      # choose the build for your CUDA version: https://pytorch.org/get-started/locally/
pip install -r requirements.txt        # inference dependencies
pip install -e synthesis               # synthesis driver; provides the `meddox-syn` command
meddox-syn --help
```

Download the models once (the `hf` command comes with `huggingface_hub`, installed above):

```bash
hf download BAAI/bge-m3 --local-dir models/bge-m3
hf download BAAI/bge-reranker-v2-m3 --local-dir models/bge-reranker-v2-m3
hf download Qwen/Qwen2.5-7B-Instruct --local-dir models/target-llm    # any chat LLM; this one is only an example
```

## Quick start (sample document)

This walks through the whole method on [`synthesis/examples/sample_content_list.json`](synthesis/examples/sample_content_list.json),
a fictional three-section document. All commands are run from the repository root.

### Step 0. Configure the LLM gateway

```bash
export OPENAI_API_KEY=sk-...                         # never commit keys
export OPENAI_BASE_URL=https://api.openai.com/v1     # or any OpenAI-compatible endpoint
export OPENAI_MODEL=gpt-5.4-mini                     # model used to write section summaries during preprocessing
export MEDDOX_EMBEDDING_MODEL_PATH=models/bge-m3     # Student retriever and Reflector memory embedder
```

Each agent has its own model (defaults in [Configuration](#configuration-reference)). If your gateway does not serve the
defaults, point every role at models it does serve, for example:

```bash
for role in PLANNER ENTITY_MINER EXAMINER STUDENT JUDGE REFLECTOR SUMMARY_RERANK CONSISTENCY_REFINER; do
  export MEDDOX_${role}_MODEL=gpt-4o-mini
done
```

Windows PowerShell uses `$env:OPENAI_API_KEY = "sk-..."` instead of `export`.

### Step 1. Preprocess: document forest and summary bank

```bash
meddox-syn preprocess \
  --input-json synthesis/examples/sample_content_list.json \
  --output-dir out/demo/pre --doc-id demo \
  --summary-ratio 0.5
```

This writes `out/demo/pre/processed_docs/demo.processed.json` (the document tree) and `out/demo/pre/summary_db.json`
(one summary and keyword list per heading). `--summary-ratio 0.5` is only needed because the sample sections are about
200 characters long; with the default `0.10`, sections shorter than 800 characters get no summary. Keep the default for
real books.

### Step 2. Knowledge Construction

```bash
meddox-syn generate --synthesis-mode knowledge \
  --input-processed-json out/demo/pre/processed_docs/demo.processed.json \
  --summary-db out/demo/pre/summary_db.json \
  --output out/demo/kc \
  --reflector-period 2 --reflector-memory out/demo/memory.json
```

Each level-2/3 heading becomes a document unit x. For each unit the Entity Miner extracts entities, the Planner reads
the memory bank and assigns question types and difficulties, and the Best-of-N Examiner, Student, and Judge iterate
until entity coverage reaches ρ = 0.8 or T = 7 examination rounds. `--reflector-period 2` makes the Reflector run after
every 2 trajectories so that the memory bank fills up on this tiny document; the paper setting is K = 10 (the default).

### Step 3. Clinical Integration

```bash
meddox-syn generate --synthesis-mode clinical --all-heading-levels \
  --input-processed-json out/demo/pre/processed_docs/demo.processed.json \
  --summary-db out/demo/pre/summary_db.json \
  --output out/demo/ci \
  --ci-min-chunk-chars 200 \
  --reflector-period 2 --reflector-memory out/demo/memory.json
```

CI slides 4000-character windows (500 overlap) over each top-level heading. The Planner checks that a window supports a
clinical case, the Examiner writes the case with a reference trajectory r̃, the Student answers from summary-recalled
external evidence, the Consistency Refiner reconciles r̃ with the Student's reasoning, and the Judge decides.
`--ci-min-chunk-chars 200` is only needed because the whole sample is about 650 characters; the default drops windows
shorter than 1000 characters. Passing the same `--reflector-memory` file lets CI reuse the memory bank M built in KC.

Steps 1 and 2 can also be run as one command:
`meddox-syn pipeline --input-json <content_list.json> --output <dir> --doc-id <id> [generate options]`, which writes
`<dir>/preprocess/` and `<dir>/results/`.

### Step 4. Inference with the synthesized experiences

```bash
cat > out/demo/queries.jsonl <<'EOF'
{"id": "case1", "case_report": "女，28岁。5天前与发热同事密切接触，现体温39.1℃，伴双上臂和大腿肌肉酸痛。最可能的诊断是什么？"}
{"id": "case2", "case_report": "青岚热轻型患者退热时，对乙酰氨基酚应如何使用？"}
EOF

export EMBED_MODEL_PATH=models/bge-m3
export RERANKER_MODEL_PATH=models/bge-reranker-v2-m3
export LLM_MODEL_PATH=models/target-llm

python inference/meddox.py --queries out/demo/queries.jsonl \
  --kc-pool out/demo/kc --ci-pool out/demo/ci --out-dir out/demo/infer
```

The answers are in `out/demo/infer/answers.jsonl`, and the retrieved experiences and the injected context are in
`out/demo/infer/retrieval.jsonl`. Add `--retrieval-only` to inspect retrieval without loading the target LLM, and
`--gpus cpu` to generate on CPU when no GPU is available.

### Smoke scripts

`synthesis/scripts/run_kc_min.sh` and `run_ci_min.sh` run steps 1–3 at the smallest scale (one unit, one question) with
`python -m meddox.cli.main`, so they also work without `pip install -e synthesis`:

```bash
export OPENAI_API_KEY=... OPENAI_BASE_URL=... OPENAI_MODEL=...
EMBED=$PWD/models/bge-m3 bash synthesis/scripts/run_kc_min.sh    # writes synthesis/output/kc
EMBED=$PWD/models/bge-m3 bash synthesis/scripts/run_ci_min.sh    # writes synthesis/output/ci
```

They accept `PYTHON`, `PRE_DIR`, `OUT_DIR`, `EMBED`, and `DEVICE` environment variables. Relative `EMBED` paths are
resolved from `synthesis/`, so pass an absolute path or a Hugging Face id there.

## Running on your own documents

### 1. Convert documents to MinerU `content_list.json`

Parse each PDF with [MinerU](https://github.com/opendatalab/MinerU) and use its `*_content_list.json`. The file is a JSON
array of blocks in reading order:

```json
[
  {"type": "text", "text": "第一章 发热", "text_level": 1, "page_idx": 3},
  {"type": "text", "text": "病因", "text_level": 2, "page_idx": 3},
  {"type": "text", "text": "发热是指……", "page_idx": 3},
  {"type": "table", "table_body": "<table>…</table>", "table_caption": ["表1 …"], "page_idx": 4},
  {"type": "image", "img_path": "images/fig1.jpg", "img_caption": ["图1 …"], "page_idx": 4}
]
```

Blocks with `text_level` are headings (1 = chapter, 2 = section, …); the following body blocks belong to the most recent
heading. Table and image blocks are kept only if they are converted to text by enrichment (below).

### 2. Preprocess

```bash
meddox-syn preprocess --input-json book_content_list.json --output-dir out/book/pre --doc-id book
```

- Figure and table enrichment (optional): add `--enrichment-backend cloud` and set `ENRICHMENT_API_KEY`,
  `ENRICHMENT_BASE_URL`, and `ENRICHMENT_MODEL` (an OpenAI-compatible vision model; defaults to DashScope `qwen3.5-flash`).
  Image paths are resolved relative to the `content_list.json` file.
- `--summary-levels` (default `1 2 3`) selects which heading levels get summaries; sections longer than
  `--max-summary-chunk` characters (default 4000) are summarized in windows and merged.
- `--dry-run` writes `summary_chunks_preview.json` without calling any LLM, which is useful for checking the heading
  structure first.

### 3. Synthesize

```bash
# Knowledge Construction
meddox-syn generate --synthesis-mode knowledge \
  --input-processed-json out/book/pre/processed_docs/book.processed.json \
  --summary-db out/book/pre/summary_db.json --output out/book/kc \
  --reflector-memory out/book/memory.json

# Clinical Integration
meddox-syn generate --synthesis-mode clinical --all-heading-levels \
  --input-processed-json out/book/pre/processed_docs/book.processed.json \
  --summary-db out/book/pre/summary_db.json --output out/book/ci \
  --reflector-memory out/book/memory.json
```

Useful options (run `meddox-syn generate --help` for all of them):

| Option | Purpose |
|--------|---------|
| `--limit N` / `--random-chunks --random-seed S` | Process the first N units, or a random sample of N units |
| `--focus-uid UID` / `--focus-mode {subtree,exact}` | Restrict synthesis to one chapter or section |
| `--levels 2 3` / `--all-heading-levels` | Heading levels used as KC document units |
| `--max-qa N` / `--max-questions N` | Cap accepted experiences per run / questions per unit |
| `--chunk-concurrency N` | Concurrent document units (default 80; lower it if your gateway rate-limits) |
| `--judge-concurrency N` | Global cap on concurrent Claude Judge calls (default 5) |
| `--resume` | Continue an interrupted run in the same `--output` directory, skipping finished units |
| `--summary-data-root DIR` | Use a merged summary bank: every subfolder of DIR holding `summary_db.json` (and `processed_docs/`) is loaded, so the Student can retrieve across books |

Results are written after every finished document unit, so an interrupted run loses at most the units in flight.

## Inference with experiences

```bash
python inference/meddox.py --queries queries.jsonl --query-field case_report \
  --kc-pool out/book/kc --ci-pool out/book/ci \
  --model-path models/target-llm --embed-model models/bge-m3 --reranker-model models/bge-reranker-v2-m3 \
  --primekg-kg-csv data/primekg/kg.csv \
  --gpus 0,1 --out-dir out/infer
```

- `--queries`: JSONL, one query per line. The id is read from `_id`, `ID`, or `id` (generated if missing); the query text
  from `--query-field` (default `case_report`). All other fields are copied to the output.
- `--kc-pool` / `--ci-pool`: one or more `dataset.json` files or synthesis output directories (searched recursively).
  Only experiences accepted by the Judge (`judge_eval.decision == "PASS"`) are indexed.
- Model paths can also come from `LLM_MODEL_PATH`, `EMBED_MODEL_PATH`, and `RERANKER_MODEL_PATH`; they must be local
  directories.
- `--gpus`: one generation worker per listed GPU, or `cpu`. The default is `0` when CUDA is available and `cpu` otherwise;
  `--embed-device` and `--rerank-device` follow the same rule.
- PrimeKG (optional): download `kg.csv` from the [PrimeKG release](https://github.com/mims-harvard/PrimeKG) and pass it via
  `--primekg-kg-csv` or `PRIMEKG_KG_CSV`. Without it, `k_i^exp = k_i` (keyword expansion is disabled). Chinese keywords are
  matched to PrimeKG English names through a built-in phenotype lexicon; extend it with
  `--primekg-cn-lexicon my_lexicon.json` (`{"肌痛": "Myalgia", ...}`).
- Retrieval weights and sizes: `--w-dense`, `--w-bm25`, `--w-keyword`, `--dense-top-k`, `--sparse-top-k`,
  `--rerank-pool-size`, `--final-top-k` (defaults from `configs/paper_defaults.yaml`).
- `--retrieval-only` stops after retrieval; `--smoke` loads the target LLM and generates one short answer; reruns skip
  queries already in `answers.jsonl` unless `--fresh` is given. Embeddings are cached in `--cache-dir`.
- `--prompt-template` replaces [`prompt/inference/answer_with_experience.txt`](prompt/inference/answer_with_experience.txt);
  the template must contain `{rag_context}` and `{query}`.

`scripts/run_inference.sh` wraps the same command (`QUERIES`, `KC_POOL`, `CI_POOL`, optional `GPUS`, extra arguments are
forwarded).

## Configuration reference

### Synthesis: models and gateway

| Role | Flag | Environment variable | Default |
|------|------|----------------------|---------|
| Planner | `--planner-model` | `MEDDOX_PLANNER_MODEL` | `gpt-5.4-mini` |
| Entity Miner | `--entity-miner-model` | `MEDDOX_ENTITY_MINER_MODEL` | `gpt-5.4-mini` |
| Examiner | `--examiner-model` | `MEDDOX_EXAMINER_MODEL` | `gpt-5.2` |
| Student | `--student-model` | `MEDDOX_STUDENT_MODEL` | `gpt-5.2` |
| Judge | `--judge-model` | `MEDDOX_JUDGE_MODEL` | `claude-sonnet-4-7` |
| Reflector | `--reflector-model` | `MEDDOX_REFLECTOR_MODEL` | `gpt-5.4-mini` |
| Consistency Refiner (CI) | `--consistency-refiner-model` | `MEDDOX_CONSISTENCY_REFINER_MODEL` | `gpt-5.2` |
| Summary reranker (CI Student) | `--summary-rerank-model` | `MEDDOX_SUMMARY_RERANK_MODEL` | `gpt-5.4-mini` |
| Section summaries (preprocess) | – | `OPENAI_MODEL` | `qwen-flash` |

| Variable | Meaning |
|----------|---------|
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | Gateway used by all agents (required) |
| `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN` | Optional separate OpenAI-compatible gateway for the Judge only |
| `MEDDOX_EMBEDDING_MODEL_PATH` | BGE-M3 directory or Hugging Face id (same as `--embedding-model-path`; default `BAAI/bge-m3`) |
| `ENRICHMENT_API_KEY`, `ENRICHMENT_BASE_URL`, `ENRICHMENT_MODEL` | Figure/table enrichment (`--enrichment-backend cloud`) |
| `MEDDOX_MAX_CONCURRENCY`, `MEDDOX_JUDGE_CONCURRENCY` | Same as `--chunk-concurrency`, `--judge-concurrency` |
| `MEDDOX_TOKEN_VERBOSE=0` | Silence the per-call token log |
| `MEDDOX_LLM_BACKEND=azure`, `MEDDOX_AZURE_TENANT_ID`, `MEDDOX_AZURE_ENDPOINTS_JSON` | Optional Azure OpenAI routing (`pip install -e "synthesis[azure]"`, Azure CLI login) |

### Paper hyperparameters

| Symbol | Meaning | Value | How to change |
|--------|---------|-------|---------------|
| w_rel / w_med / w_rea | Judge weights | 0.30 / 0.45 / 0.25 | `synthesis/src/meddox/agents/judge.py` (`metric_weight`) |
| τ | Judge acceptance threshold (overall and per dimension) | 3.5 | `agents/judge.py` (`PASS_THRESHOLD`, `fail_threshold`) |
| R | Maximum rounds per sample | 2 | `--max-revision-rounds` |
| ρ | KC entity-coverage threshold | 0.8 | `--kc-coverage-rho` (`--no-kc-coverage-stop` disables it) |
| T | KC maximum examination rounds per unit | 7 | `KnowledgeConstructionBoard.MAX_EXAMINATION_ROUNDS`; `--max-questions` lowers it |
| N, α, β, γ | Best-of-N Examiner candidates and reward weights | 3, 1, 1, 0.02 | `--best-of-n-candidates`, `MEDDOX_BEST_OF_N_{ALPHA,BETA,GAMMA}`; `--no-best-of-n` uses a single-question Examiner |
| K | Reflector batch size | 10 | `--reflector-period` |
| – | Memory injection: top rules / exemplars, min similarity | 2 / 1, 0.28 | `MEDDOX_MEMORY_INJECT_MIN_SCORE` |
| – | CI window size / overlap (characters) | 4000 / 500 | `--ci-chunk-size`, `--ci-chunk-overlap` |
| – | Student evidence chunks C(q) | 5 | `--rag-top-k` |
| α, β, σ | Inference fusion weights | 0.5, 0.2, 0.3 | `--w-dense`, `--w-bm25`, `--w-keyword` |
| – | Rerank pool / injected experiences | 20 / 3 | `--rerank-pool-size`, `--final-top-k` |

`--judge-mode per-metric` scores the three Judge dimensions in three separate calls instead of one.

## Output formats

Each `meddox-syn generate` run writes to `--output`:

| File | Content |
|------|---------|
| `dataset.json` | Accepted experiences (JSON array) |
| `traces.json` | Full trajectory of every question: all rounds, Judge scores, routing, retrieval details, memory injection |
| `chunk_skips.json` | Document units skipped by the Planner or by a stage-specific gate, with the reason |
| `reflector_memory.json` | Reflector state: recent trajectories and the memory bank M (Do / Don't rules, exemplars) |
| `token_usage.json` | Token usage per agent step |

An experience in `dataset.json` maps to `e = (q, a, r, C, m, k)` as follows:

| Field | Meaning |
|-------|---------|
| `question` | q |
| `answer` | a |
| `cot_info.thought_process` | r (reasoning trajectory); `cot_info.evidence_index` lists the cited evidence |
| `retrieved_context_full` | C (evidence used by the Student) |
| `reflection` | m (the Judge's reflective comment) |
| `keywords` | k |
| `judge_eval` | Decision, weighted score, per-dimension scores and reasons |
| `qa_id`, `source`, `document_unit`, `params` | Id (`qa_…` for KC, `ci_…` for CI), heading path, source unit text, task type and difficulty |
| `examiner_reference` (CI) | The Examiner's reference reasoning r̃ and answer |

`document_unit` and `retrieved_context_full` contain source text. Remove them before sharing experiences derived from
documents you are not allowed to redistribute.

`inference/meddox.py` writes `answers.jsonl` (input fields plus `answer`), `retrieval.jsonl` (top experiences with dense,
BM25, keyword, and rerank scores, and the injected context), `traces.jsonl` (full prompt and generation metadata), and
`run_summary.json`.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `Error code: 404` / `model not found` during synthesis | Your gateway does not serve a default role model; set the `MEDDOX_*_MODEL` variables (Step 0) |
| Preprocess prints `skip too_short` for every section, or `summary_db.json` is empty | Sections are shorter than `80 / --summary-ratio` characters; raise `--summary-ratio` for short documents |
| `Loaded 0 chunks` and `[WARN] No document units selected` in CI | All windows are shorter than `--ci-min-chunk-chars` (default 1000); lower it |
| `Loaded 0 chunks` in KC | No heading at `--levels` (default 2 3); use `--levels 1 2` or `--all-heading-levels` |
| `reflector_memory.json` has no rules after a small run | The Reflector runs every K = 10 trajectories; lower `--reflector-period` |
| Rate-limit errors | Lower `--chunk-concurrency` and `--judge-concurrency` |
| `CUDA is not available` in inference | Use `--gpus cpu`, or install a CUDA build of PyTorch |
| `Set --embed-model or EMBED_MODEL_PATH` | Inference needs local model directories; download them with `hf download` (see Installation) |

## License

The code is released under the MIT License (see `LICENSE`). Third-party resources are listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
