# Third-party components and data terms

No third-party datasets or model weights are bundled with this repository.

| Component | Used by | Terms |
|-----------|---------|-------|
| PrimeKG `kg.csv` | `inference/meddox.py` (optional keyword expansion) | Downloaded by the user; dataset released under CC BY 4.0 (Harvard Dataverse). |
| BGE-M3, bge-reranker-v2-m3 | synthesis (Student retrieval, Reflector memory) and inference | Downloaded by the user; see the upstream model cards. |
| Target LLMs and API models | synthesis agents and inference | Subject to the respective model licenses and API terms. |
| Medical documents used for synthesis | `synthesis/` | Not distributed; use only documents you have the right to process. |

`synthesis/examples/sample_content_list.json` is a fictional document written for wiring checks.
