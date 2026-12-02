# MedDoX

Code for **"MedDoX: Multi-Agent Experience Learning for Document-Grounded Clinical Reasoning"** (AAAI 2027).

Repository: <https://github.com/lelel-hue/MedDoX>

MedDoX turns medical documents into structured reasoning experiences (Knowledge Construction, then Clinical Integration) and retrieves them as in-context exemplars. The experience repository is not released; build your own from documents you have the right to use.

- [`synthesis/`](synthesis/README.md): synthesis driver (`meddox-syn`)
- [`inference/`](inference/README.md): retrieval and in-context generation
- [`prompt/`](prompt/readme.md): English prompt specifications

Commands use bash and run from the repository root. On Windows PowerShell, set variables with `$env:NAME = "value"`.

## Install

Python ≥ 3.10. Synthesis needs an OpenAI-compatible chat API. Inference needs the local models below (a GPU is optional; use `--gpus cpu` without one).

```bash
git clone https://github.com/lelel-hue/MedDoX.git
cd MedDoX
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install torch                      # match your CUDA build: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
pip install -e synthesis               # provides meddox-syn

hf download BAAI/bge-m3 --local-dir models/bge-m3
hf download BAAI/bge-reranker-v2-m3 --local-dir models/bge-reranker-v2-m3
hf download Qwen/Qwen2.5-7B-Instruct --local-dir models/target-llm   # example chat LLM
```

## Configure

```bash
export OPENAI_API_KEY=sk-...
export OPENAI_BASE_URL=https://api.openai.com/v1
export OPENAI_MODEL=gpt-5.4-mini
export MEDDOX_EMBEDDING_MODEL_PATH=models/bge-m3
```

If the gateway does not serve the default role models, point every role at one it does:

```bash
for role in PLANNER ENTITY_MINER EXAMINER STUDENT JUDGE REFLECTOR SUMMARY_RERANK CONSISTENCY_REFINER; do
  export MEDDOX_${role}_MODEL=gpt-4o-mini
done
```

## Sample document

[`synthesis/examples/sample_content_list.json`](synthesis/examples/sample_content_list.json) is a short fictional document. `--summary-ratio 0.5`, `--ci-min-chunk-chars 200`, and `--reflector-period 2` are only for that sample; omit them for real books.

```bash
meddox-syn preprocess \
  --input-json synthesis/examples/sample_content_list.json \
  --output-dir out/demo/pre --doc-id demo --summary-ratio 0.5

meddox-syn generate --synthesis-mode knowledge \
  --input-processed-json out/demo/pre/processed_docs/demo.processed.json \
  --summary-db out/demo/pre/summary_db.json \
  --output out/demo/kc \
  --reflector-period 2 --reflector-memory out/demo/memory.json

meddox-syn generate --synthesis-mode clinical --all-heading-levels \
  --input-processed-json out/demo/pre/processed_docs/demo.processed.json \
  --summary-db out/demo/pre/summary_db.json \
  --output out/demo/ci --ci-min-chunk-chars 200 \
  --reflector-period 2 --reflector-memory out/demo/memory.json
```

Smallest smoke runs, without `pip install -e synthesis`:

```bash
EMBED=$PWD/models/bge-m3 bash synthesis/scripts/run_kc_min.sh
EMBED=$PWD/models/bge-m3 bash synthesis/scripts/run_ci_min.sh
```

## Your own documents

Parse each PDF with [MinerU](https://github.com/opendatalab/MinerU) and pass its `*_content_list.json`.

```bash
meddox-syn preprocess \
  --input-json book_content_list.json --output-dir out/book/pre --doc-id book

meddox-syn generate --synthesis-mode knowledge \
  --input-processed-json out/book/pre/processed_docs/book.processed.json \
  --summary-db out/book/pre/summary_db.json --output out/book/kc \
  --reflector-memory out/book/memory.json

meddox-syn generate --synthesis-mode clinical --all-heading-levels \
  --input-processed-json out/book/pre/processed_docs/book.processed.json \
  --summary-db out/book/pre/summary_db.json --output out/book/ci \
  --reflector-memory out/book/memory.json
```

Preprocess and Knowledge Construction can also be one command: `meddox-syn pipeline --input-json <content_list.json> --output <dir> --doc-id <id>`.

## Inference

`queries.jsonl` is one JSON object per line. The query text is the `case_report` field.

```bash
export EMBED_MODEL_PATH=models/bge-m3
export RERANKER_MODEL_PATH=models/bge-reranker-v2-m3
export LLM_MODEL_PATH=models/target-llm

python inference/meddox.py --queries queries.jsonl \
  --kc-pool out/book/kc --ci-pool out/book/ci --out-dir out/infer
```

Answers are in `out/infer/answers.jsonl`. Add `--retrieval-only` to skip generation, or `--gpus cpu` to run on CPU.

## License

MIT. See `LICENSE` and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
