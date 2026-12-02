#!/usr/bin/env python3
"""
MedDoX experience retrieval for inference.

The experience repository E produced by the synthesis pipeline (Knowledge Construction and
Clinical Integration ``dataset.json`` files) is used as external memory for a target LLM.
Each experience e_i = (q_i, a_i, r_i, C_i, m_i, k_i) is indexed by three channels:

    Score(q*, e_i) = α·Dense(q*, q_i ⊕ a_i) + β·BM25(q*, e_i) + σ·Dense_KW(q*, k_i^exp)

- Dense / Dense_KW use BGE-M3 cosine similarity; BM25 uses mixed English / CJK tokens.
- k_i^exp expands the experience keywords k_i with one-hop PrimeKG phenotype <-> disease
  relations (local kg.csv). Without a kg.csv, k_i^exp = k_i.
- The fused candidates are reranked with bge-reranker-v2-m3, and the Top-k experiences are
  formatted as in-context demonstrations (q_i, r_i, a_i, C_i, m_i, k_i) for the query.

Input queries are JSONL rows with an id (``_id`` / ``ID`` / ``id``) and a text field
(``--query-field``, default ``case_report``); other fields are copied to the output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from defaults import (
    DEFAULT_OUT_DIR,
    ENV_EMBED_DEVICE,
    ENV_EMBED_MODEL,
    ENV_LLM_MODEL,
    ENV_LOCAL_GPUS,
    ENV_PRIMEKG_KG_CSV,
    ENV_RERANK_DEVICE,
    ENV_RERANKER_MODEL,
    EXP_BM25_B,
    EXP_BM25_K1,
    EXP_DENSE_TOP_K,
    EXP_EMBED_BATCH_SIZE,
    EXP_FINAL_TOP_K,
    EXP_KG_MAX_EXPANDED_TERMS,
    EXP_KG_MAX_NEIGHBORS_PER_SEED,
    EXP_KG_MAX_SEED_TERMS,
    EXP_MAX_CONTEXT_CHARS,
    EXP_MAX_NEW_TOKENS,
    EXP_RERANK_POOL_SIZE,
    EXP_SPARSE_TOP_K,
    EXP_TEMPERATURE,
    EXP_W_BM25,
    EXP_W_DENSE,
    EXP_W_KEYWORD,
    REPO_ROOT,
    env_path,
    experience_is_accepted,
    resolve_model_path,
)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

RETRIEVAL_SCHEMA_VERSION = "v4_qa_dense_bm25_kwexp_dense"

DEFAULT_PROMPT_TEMPLATE = REPO_ROOT / "prompt" / "inference" / "answer_with_experience.txt"

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(x, **kwargs):  # type: ignore[misc]
        return x


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"Skipping line {line_no} due to JSON error: {exc}", file=sys.stderr)
    return rows


def load_jsonl_ids(path: Path) -> set[str]:
    return {str(r.get("_id") or "") for r in load_jsonl(path) if r.get("_id")}


def load_queries(path: Path, query_field: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for n, row in enumerate(load_jsonl(path)):
        query = str(row.get(query_field) or "").strip()
        if not query:
            continue
        qid = str(row.get("_id") or row.get("ID") or row.get("id") or "").strip() or f"q{n:06d}"
        rows.append({**row, "_id": qid, "query": query})
    return rows


def _shorten(text: str, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1] + "…"


# ---------------------------------------------------------------------------
# Experience repository
# ---------------------------------------------------------------------------


def _parse_keywords(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(t).strip() for t in raw if str(t).strip()]
    if isinstance(raw, str):
        return [t.strip() for t in re.split(r"[,，;；、\n]", raw) if t.strip()]
    return []


def _evidence_text(rec: dict[str, Any]) -> str:
    cot = rec.get("cot_info") or {}
    snippet = cot.get("rag_snippet") if isinstance(cot, dict) else None
    if isinstance(snippet, str) and snippet.strip():
        return snippet
    ctx = rec.get("retrieved_context_full")
    return ctx if isinstance(ctx, str) else ""


def pack_experience(rec: dict[str, Any], stage: str) -> dict[str, Any]:
    qa_id = str(rec.get("qa_id") or "").strip()
    question = str(rec.get("question") or "").strip()
    answer = str(rec.get("answer") or "").strip()
    cot = rec.get("cot_info") or {}
    reasoning = str(cot.get("thought_process") or "").strip() if isinstance(cot, dict) else ""
    return {
        "doc_id": f"{stage.lower()}::{qa_id}",
        "stage": stage,
        "qa_id": qa_id,
        "source": str(rec.get("source") or "").strip(),
        "question": question,
        "answer": answer,
        "reasoning": reasoning,
        "evidence": _evidence_text(rec),
        "reflection": str(rec.get("reflection") or "").strip(),
        "keywords": _parse_keywords(rec.get("keywords")),
        "retrieval_text": f"Question: {question}\nAnswer: {answer}",
    }


def _iter_pool_files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(path.rglob("dataset.json"))
    return [path]


def load_experience_repository(kc_paths: list[Path], ci_paths: list[Path]) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    skipped = 0
    for stage, paths in (("KC", kc_paths), ("CI", ci_paths)):
        for root in paths:
            for fp in _iter_pool_files(root):
                rows = json.loads(fp.read_text(encoding="utf-8"))
                if not isinstance(rows, list):
                    raise ValueError(f"{fp}: expected a JSON array of experiences")
                for rec in rows:
                    if experience_is_accepted(rec):
                        docs.append(pack_experience(rec, stage))
                    else:
                        skipped += 1
    if skipped:
        print(f"[experience] skipped {skipped} records not accepted by the Judge", file=sys.stderr)
    return docs


# ---------------------------------------------------------------------------
# Keyword-side PrimeKG expansion: k_i -> k_i^exp
# ---------------------------------------------------------------------------

# Chinese symptom -> English phenotype bridge for matching Chinese keywords against PrimeKG.
# Extend via --primekg-cn-lexicon JSON.
DEFAULT_CN_PHEN_LEXICON: dict[str, str] = {
    "蛋白尿": "Proteinuria",
    "血尿": "Hematuria",
    "水肿": "Edema",
    "发热": "Fever",
    "皮疹": "Skin rash",
    "关节痛": "Arthralgia",
    "关节肿痛": "Arthritis",
    "肌无力": "Muscle weakness",
    "抽搐": "Seizure",
    "惊厥": "Seizure",
    "头痛": "Headache",
    "呼吸困难": "Dyspnea",
    "气促": "Dyspnea",
    "咳嗽": "Cough",
    "胸痛": "Chest pain",
    "腹痛": "Abdominal pain",
    "恶心": "Nausea",
    "呕吐": "Vomiting",
    "黄疸": "Jaundice",
    "淋巴结肿大": "Lymphadenopathy",
    "消瘦": "Weight loss",
    "乏力": "Fatigue",
    "苍白": "Pallor",
    "紫癜": "Purpura",
    "口腔溃疡": "Oral ulcer",
    "肌酐升高": "Elevated creatinine",
    "少尿": "Oliguria",
    "无尿": "Anuria",
    "多尿": "Polyuria",
    "尿频": "Polyuria",
    "高血压": "Hypertension",
    "低血压": "Hypotension",
    "心动过速": "Tachycardia",
    "心悸": "Palpitations",
    "肝脾肿大": "Hepatosplenomegaly",
    "脾大": "Splenomegaly",
    "肝大": "Hepatomegaly",
    "光过敏": "Photosensitivity",
    "口干": "Xerostomia",
    "眼干": "Dry eyes",
    "雷诺现象": "Raynaud phenomenon",
    "雷诺": "Raynaud phenomenon",
}


def merge_cn_phen_lexicon(base: dict[str, str], extra_path: Path | None) -> dict[str, str]:
    out = dict(base)
    if extra_path is None:
        return out
    p = extra_path.expanduser().resolve()
    if not p.is_file():
        print(f"[PrimeKG] Chinese lexicon file not found, skipping: {p}", file=sys.stderr)
        return out
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        for k, v in raw.items():
            ks, vs = str(k).strip(), str(v).strip()
            if ks and vs:
                out[ks] = vs
    return out


class PrimeKGKeywordExpander:
    """One-hop phenotype <-> disease neighbourhood from a local PrimeKG kg.csv."""

    _MAX_NGRAM = 8

    def __init__(self, csv_path: Path) -> None:
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("PrimeKG expansion requires pandas: pip install pandas") from exc

        csv_path = csv_path.expanduser().resolve()
        print(f"[PrimeKG] Loading {csv_path} ...", file=sys.stderr)
        cols = ["relation", "x_name", "x_type", "y_name", "y_type"]
        df = pd.read_csv(csv_path, usecols=cols, low_memory=False, dtype=str).fillna("")
        is_phen_x = df["x_type"].str.contains("phenotype", case=False)
        is_phen_y = df["y_type"].str.contains("phenotype", case=False)
        positive = ~df["relation"].str.contains("negative", case=False)
        edges = df[positive & ((is_phen_x & df["y_type"].eq("disease")) | (is_phen_y & df["x_type"].eq("disease")))]

        self._neighbors: dict[str, list[str]] = defaultdict(list)
        self._canonical: dict[str, str] = {}
        for x, xt, y in zip(edges["x_name"], edges["x_type"], edges["y_name"]):
            x, y = x.strip(), y.strip()
            if not x or not y:
                continue
            phen, dis = (x, y) if "phenotype" in xt.lower() else (y, x)
            self._neighbors[phen].append(dis)
            self._neighbors[dis].append(phen)
        for name in list(self._neighbors):
            self._neighbors[name] = list(dict.fromkeys(self._neighbors[name]))
            if len(name) >= 3:
                self._canonical.setdefault(name.lower(), name)
        print(f"[PrimeKG] {len(edges)} phenotype-disease relations, {len(self._canonical)} terms.", file=sys.stderr)

    def _match_terms(self, text: str) -> list[str]:
        words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", text)
        hits: list[str] = []
        for n in range(min(self._MAX_NGRAM, len(words)), 0, -1):
            for i in range(len(words) - n + 1):
                name = self._canonical.get(" ".join(words[i : i + n]).lower())
                if name and name not in hits:
                    hits.append(name)
        return hits

    def expand(
        self,
        keywords: list[str],
        *,
        cn_lexicon: dict[str, str],
        max_seed_terms: int,
        max_neighbors_per_seed: int,
        max_expanded_terms: int,
    ) -> list[str]:
        seeds: list[str] = []
        for kw in keywords:
            bridged = [kw] + [en for zh, en in cn_lexicon.items() if zh in kw]
            for text in bridged:
                for name in self._match_terms(text):
                    if name not in seeds:
                        seeds.append(name)
        seeds = seeds[:max_seed_terms]
        known = {k.lower() for k in keywords}
        out: list[str] = []
        for s in seeds:
            if s.lower() not in known and s not in out:
                out.append(s)
            for nb in self._neighbors.get(s, [])[:max_neighbors_per_seed]:
                if nb.lower() not in known and nb not in out:
                    out.append(nb)
        return out[:max_expanded_terms]


def keyword_embed_text(keywords: list[str], expanded: list[str]) -> str:
    if not keywords and not expanded:
        return ""
    text = "Keywords: " + ", ".join(keywords)
    if expanded:
        text += "\nRelated (PrimeKG): " + ", ".join(expanded)
    return text


def expand_repository_keywords(
    docs: list[dict[str, Any]],
    *,
    kg_csv: Path | None,
    cn_lexicon: dict[str, str],
    max_seed_terms: int,
    max_neighbors_per_seed: int,
    max_expanded_terms: int,
) -> None:
    expander = PrimeKGKeywordExpander(kg_csv) if kg_csv is not None else None
    for d in docs:
        expanded: list[str] = []
        if expander is not None and d["keywords"]:
            expanded = expander.expand(
                d["keywords"],
                cn_lexicon=cn_lexicon,
                max_seed_terms=max_seed_terms,
                max_neighbors_per_seed=max_neighbors_per_seed,
                max_expanded_terms=max_expanded_terms,
            )
        d["keywords_expanded"] = expanded
        d["keyword_embed_text"] = keyword_embed_text(d["keywords"], expanded)


# ---------------------------------------------------------------------------
# Indexes
# ---------------------------------------------------------------------------

_RE_EN = re.compile(r"[a-z0-9]+")
_RE_CJK_BLOCK = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_mixed(text: str) -> list[str]:
    t = (text or "").lower()
    out: list[str] = list(_RE_EN.findall(t))
    for block in _RE_CJK_BLOCK.findall(t):
        if len(block) == 1:
            out.append(block)
            continue
        out.extend(list(block))
        out.extend(block[i : i + 2] for i in range(len(block) - 1))
    return out


class BM25Index:
    def __init__(self, tokenized_docs: list[list[str]], k1: float = EXP_BM25_K1, b: float = EXP_BM25_B) -> None:
        self.k1 = k1
        self.b = b
        self.N = len(tokenized_docs)
        self.doc_len = np.array([len(x) for x in tokenized_docs], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.N > 0 else 1.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.idf: dict[str, float] = {}
        for i, toks in enumerate(tokenized_docs):
            for term, c in Counter(toks).items():
                self.postings[term].append((i, c))
        for term, plist in self.postings.items():
            df = len(plist)
            self.idf[term] = math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))

    def score(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float32)
        if not query_tokens or self.N == 0:
            return scores
        for term in set(query_tokens):
            if term not in self.postings:
                continue
            idf = self.idf.get(term, 0.0)
            for doc_id, tf in self.postings[term]:
                denom = tf + self.k1 * (1.0 - self.b + self.b * self.doc_len[doc_id] / max(self.avgdl, 1e-6))
                scores[doc_id] += idf * (tf * (self.k1 + 1.0) / max(denom, 1e-6))
        return scores


def _safe_norm(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.clip(n, 1e-12, None)


def _std_norm(x: np.ndarray) -> np.ndarray:
    mu = float(x.mean())
    sd = float(x.std())
    if sd < 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mu) / sd).astype(np.float32)


def _cache_key(paths: list[Path], *extra: str) -> str:
    parts: list[str] = [RETRIEVAL_SCHEMA_VERSION, *extra]
    for root in paths:
        for p in _iter_pool_files(root):
            st = p.stat()
            parts.append(f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}")
    return hashlib.sha256("||".join(parts).encode("utf-8")).hexdigest()[:16]


def encode_or_load(
    embedder: Any,
    texts: list[str],
    *,
    cache_path: Path,
    batch_size: int,
    label: str,
) -> np.ndarray:
    """Encode texts with BGE-M3; empty texts get zero rows."""
    if cache_path.is_file():
        emb = np.load(cache_path)
        print(f"[{label}] loaded cache: {cache_path.name}, shape={emb.shape}", file=sys.stderr)
        return emb
    get_dim = getattr(embedder, "get_embedding_dimension", None) or embedder.get_sentence_embedding_dimension
    out = np.zeros((len(texts), int(get_dim())), dtype=np.float32)
    idx = [i for i, t in enumerate(texts) if t.strip()]
    if idx:
        enc = embedder.encode(
            [texts[i] for i in idx],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        out[idx] = _safe_norm(np.asarray(enc, dtype=np.float32))
    np.save(cache_path, out)
    print(f"[{label}] built cache: {cache_path.name}, shape={out.shape}", file=sys.stderr)
    return out


class Reranker:
    def __init__(self, model_path: Path, device: str, max_length: int = 512) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_path), trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()
        self.max_length = max_length

    def score_pairs(self, query: str, docs: list[str], batch_size: int = 16) -> list[float]:
        scores: list[float] = []
        for i in range(0, len(docs), batch_size):
            feats = self.tokenizer(
                [[query, d] for d in docs[i : i + batch_size]],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            feats = {k: v.to(self.device) for k, v in feats.items()}
            with self.torch.inference_mode():
                logits = self.model(**feats).logits
                batch_scores = logits[:, 1] if logits.ndim == 2 and logits.shape[1] > 1 else logits.view(-1)
                scores.extend(batch_scores.detach().float().cpu().tolist())
        return scores


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def retrieve(
    queries: list[str],
    docs: list[dict[str, Any]],
    *,
    embedder: Any,
    doc_emb: np.ndarray,
    keyword_emb: np.ndarray,
    bm25: BM25Index,
    reranker: Reranker,
    dense_top_k: int,
    sparse_top_k: int,
    rerank_pool_size: int,
    final_top_k: int,
    w_dense: float,
    w_bm25: float,
    w_keyword: float,
) -> tuple[list[list[int]], list[list[dict[str, Any]]]]:
    q = embedder.encode(
        queries,
        batch_size=8,
        normalize_embeddings=True,
        show_progress_bar=len(queries) > 16,
        convert_to_numpy=True,
    )
    q = _safe_norm(np.asarray(q, dtype=np.float32))
    dense_all = q @ doc_emb.T
    kw_all = q @ keyword_emb.T

    all_idx: list[list[int]] = []
    all_dbg: list[list[dict[str, Any]]] = []
    for i, query in enumerate(tqdm(queries, desc="retrieve")):
        dense = dense_all[i]
        kw = kw_all[i]
        sparse = bm25.score(tokenize_mixed(query))
        cand = sorted(set(np.argsort(-dense)[:dense_top_k].tolist() + np.argsort(-sparse)[:sparse_top_k].tolist()))
        fused = w_dense * _std_norm(dense[cand]) + w_bm25 * _std_norm(sparse[cand]) + w_keyword * _std_norm(kw[cand])
        pool = [cand[t] for t in np.argsort(-fused)][:rerank_pool_size]

        rr = reranker.score_pairs(query, [docs[j]["retrieval_text"] for j in pool])
        order = np.argsort(-np.asarray(rr, dtype=np.float32))[:final_top_k]
        idx = [pool[k] for k in order]
        all_idx.append(idx)
        all_dbg.append(
            [
                {
                    "doc_id": docs[pool[k]]["doc_id"],
                    "stage": docs[pool[k]]["stage"],
                    "dense_score": float(dense[pool[k]]),
                    "bm25_score": float(sparse[pool[k]]),
                    "keyword_dense_score": float(kw[pool[k]]),
                    "rerank_score": float(rr[k]),
                }
                for k in order
            ]
        )
    return all_idx, all_dbg


def format_experience(rank: int, d: dict[str, Any]) -> str:
    lines = [f"[Experience rank={rank} | stage={d['stage']}]", f"Question: {_shorten(d['question'], 200)}"]
    if d["reasoning"]:
        lines.append(f"Reasoning: {_shorten(d['reasoning'], 180)}")
    lines.append(f"Answer: {_shorten(d['answer'], 220)}")
    if d["evidence"]:
        lines.append(f"Evidence: {_shorten(d['evidence'], 140)}")
    if d["reflection"]:
        lines.append(f"Reflection: {_shorten(d['reflection'], 120)}")
    if d["keywords"]:
        lines.append(f"Keywords: {_shorten(', '.join(d['keywords']), 100)}")
    return "\n".join(lines)


def build_prompt_context(idx: list[int], docs: list[dict[str, Any]], *, max_context_chars: int) -> str:
    parts: list[str] = []
    used = 0
    for rank, j in enumerate(idx, start=1):
        block = format_experience(rank, docs[j])
        remain = max_context_chars - used
        if remain <= 40:
            break
        if len(block) > remain:
            block = _shorten(block, remain)
        parts.append(block)
        used += len(block) + 5
    return "\n---\n".join(parts)


# ---------------------------------------------------------------------------
# Local generation
# ---------------------------------------------------------------------------


def _dtype():
    import torch

    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _bind_device(physical_gpu: str) -> str | None:
    """Pin this process to one physical GPU (or to CPU); return an error message if unavailable."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if physical_gpu == "cpu" else physical_gpu
    import torch

    if physical_gpu != "cpu" and not torch.cuda.is_available():
        return f"GPU {physical_gpu}: CUDA is not available (use --gpus cpu to generate on CPU)"
    return None


def _load_model_tokenizer(model_path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=_dtype(), device_map="auto", trust_remote_code=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=_dtype(), device_map="auto", trust_remote_code=True
        )
    model.eval()
    return model, tok


def _generate_one(model: Any, tokenizer: Any, user_text: str, *, max_new_tokens: int, temperature: float):
    import torch

    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer([text], return_tensors="pt")
    dev = next(model.parameters()).device
    inputs = {k: v.to(dev) for k, v in inputs.items()}
    gen_kw: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0}
    if temperature > 0:
        gen_kw["temperature"] = temperature
        gen_kw["top_p"] = 0.9
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, **gen_kw)
    prompt_len = inputs["input_ids"].shape[1]
    gen_ids = out[0][prompt_len:].tolist()
    answer = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    meta = {"latency_s": round(time.time() - t0, 3), "prompt_tokens": int(prompt_len), "new_tokens": len(gen_ids)}
    return answer, meta


def _worker_generate(payload: dict[str, Any]) -> dict[str, Any]:
    gpu = str(payload["physical_gpu"])
    err = _bind_device(gpu)
    if err:
        return {"ok": False, "error": err}

    rows: list[dict[str, Any]] = json.loads(payload["rows_json"])
    template: str = payload["prompt_template"]
    model, tokenizer = _load_model_tokenizer(payload["model_path"])
    ans_lines: list[str] = []
    trace_lines: list[str] = []
    for row in rows:
        prompt = template.format(rag_context=row["rag_context"], query=row["query"])
        answer, meta = _generate_one(
            model,
            tokenizer,
            prompt,
            max_new_tokens=int(payload["max_new_tokens"]),
            temperature=float(payload["temperature"]),
        )
        out_row = {k: v for k, v in row.items() if k not in {"rag_context", "retrieval_debug"}}
        out_row["answer"] = answer
        ans_lines.append(json.dumps(out_row, ensure_ascii=False))
        trace_lines.append(
            json.dumps(
                {
                    "_id": row["_id"],
                    "prompt": prompt,
                    "answer": answer,
                    "generation": meta,
                    "retrieval_top": row.get("retrieval_debug", []),
                    "physical_gpu": gpu,
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                },
                ensure_ascii=False,
            )
        )
    Path(payload["answers_part"]).write_text("\n".join(ans_lines) + ("\n" if ans_lines else ""), encoding="utf-8")
    Path(payload["traces_part"]).write_text("\n".join(trace_lines) + ("\n" if trace_lines else ""), encoding="utf-8")
    return {"ok": True, "gpu": gpu, "count": len(rows)}


def _append_file(dest: Path, src: Path) -> None:
    if not src.is_file() or src.stat().st_size == 0:
        return
    with dest.open("a", encoding="utf-8") as out:
        out.write(src.read_text(encoding="utf-8"))


def generate_answers(
    rows: list[dict[str, Any]],
    *,
    model_path: str,
    physical_gpus: list[str],
    prompt_template: str,
    out_dir: Path,
    answers_path: Path,
    traces_path: Path,
    max_new_tokens: int,
    temperature: float,
) -> None:
    n_workers = min(len(physical_gpus), max(1, len(rows)))
    shards: list[list[dict[str, Any]]] = [rows[i::n_workers] for i in range(n_workers)]
    tmp_dir = out_dir / "_tmp_workers"
    tmp_dir.mkdir(exist_ok=True)
    payloads = []
    for wi, (gpu, shard) in enumerate(zip(physical_gpus, shards)):
        if not shard:
            continue
        payloads.append(
            {
                "physical_gpu": gpu,
                "rows_json": json.dumps(shard, ensure_ascii=False),
                "model_path": model_path,
                "prompt_template": prompt_template,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "answers_part": str((tmp_dir / f"answers_{wi}.jsonl").resolve()),
                "traces_part": str((tmp_dir / f"traces_{wi}.jsonl").resolve()),
            }
        )
    print(f"[generate] {len(payloads)} workers on GPUs {[p['physical_gpu'] for p in payloads]}", file=sys.stderr)
    with mp.get_context("spawn").Pool(len(payloads)) as pool:
        for res in tqdm(pool.imap_unordered(_worker_generate, payloads), total=len(payloads), desc="generate"):
            if not res.get("ok"):
                raise RuntimeError(res.get("error", "unknown worker error"))
    for p in payloads:
        _append_file(answers_path, Path(p["answers_part"]))
        _append_file(traces_path, Path(p["traces_part"]))
    shutil.rmtree(tmp_dir, ignore_errors=True)


def smoke_test(model_path: str, physical_gpu: str) -> int:
    err = _bind_device(physical_gpu)
    if err:
        print(err, file=sys.stderr)
        return 1
    model, tokenizer = _load_model_tokenizer(model_path)
    text, _ = _generate_one(model, tokenizer, "Answer with one word: yes or no. Is this a test?", max_new_tokens=16, temperature=0.0)
    print(json.dumps({"ok": True, "sample_output": text}, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="MedDoX experience retrieval + in-context generation with a local LLM")
    ap.add_argument("--queries", type=Path, help="Query JSONL (one row per case)")
    ap.add_argument("--query-field", default="case_report", help="Field holding the query text")
    ap.add_argument("--kc-pool", type=Path, nargs="+", default=[], help="Knowledge Construction dataset.json file(s) or directories")
    ap.add_argument("--ci-pool", type=Path, nargs="+", default=[], help="Clinical Integration dataset.json file(s) or directories")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR / "meddox_inference")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_OUT_DIR / "_experience_index_cache")
    ap.add_argument("--model-path", default=None, help=f"Local target LLM directory (or set {ENV_LLM_MODEL})")
    ap.add_argument("--prompt-template", type=Path, default=DEFAULT_PROMPT_TEMPLATE, help="Template with {rag_context} and {query}")
    ap.add_argument("--embed-model", type=Path, default=None, help=f"BGE-M3 directory (or set {ENV_EMBED_MODEL})")
    ap.add_argument("--reranker-model", type=Path, default=None, help=f"bge-reranker-v2-m3 directory (or set {ENV_RERANKER_MODEL})")
    ap.add_argument("--primekg-kg-csv", type=Path, default=None, help=f"PrimeKG kg.csv for keyword expansion (or set {ENV_PRIMEKG_KG_CSV})")
    ap.add_argument("--primekg-cn-lexicon", type=Path, default=None, help='Optional JSON {"中文症状": "English phenotype", ...}')
    ap.add_argument("--primekg-max-seed-terms", type=int, default=EXP_KG_MAX_SEED_TERMS)
    ap.add_argument("--primekg-max-neighbors-per-seed", type=int, default=EXP_KG_MAX_NEIGHBORS_PER_SEED)
    ap.add_argument("--primekg-max-expanded-terms", type=int, default=EXP_KG_MAX_EXPANDED_TERMS)
    ap.add_argument(
        "--gpus",
        default=os.environ.get(ENV_LOCAL_GPUS) or None,
        help='Comma-separated physical GPU ids (one generation worker per GPU), or "cpu" (default: 0 if CUDA is available, else cpu)',
    )
    ap.add_argument("--embed-device", default=os.environ.get(ENV_EMBED_DEVICE) or None, help="Default: cuda:0 if available, else cpu")
    ap.add_argument("--rerank-device", default=os.environ.get(ENV_RERANK_DEVICE) or None, help="Default: cuda:0 if available, else cpu")
    ap.add_argument("--embed-batch-size", type=int, default=EXP_EMBED_BATCH_SIZE)
    ap.add_argument("--w-dense", type=float, default=EXP_W_DENSE, help="α: dense similarity to q_i ⊕ a_i")
    ap.add_argument("--w-bm25", type=float, default=EXP_W_BM25, help="β: BM25")
    ap.add_argument("--w-keyword", type=float, default=EXP_W_KEYWORD, help="σ: dense similarity to k_i^exp")
    ap.add_argument("--dense-top-k", type=int, default=EXP_DENSE_TOP_K)
    ap.add_argument("--sparse-top-k", type=int, default=EXP_SPARSE_TOP_K)
    ap.add_argument("--rerank-pool-size", type=int, default=EXP_RERANK_POOL_SIZE)
    ap.add_argument("--final-top-k", type=int, default=EXP_FINAL_TOP_K, help="Experiences injected as demonstrations")
    ap.add_argument("--max-context-chars", type=int, default=EXP_MAX_CONTEXT_CHARS)
    ap.add_argument("--max-queries", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=EXP_MAX_NEW_TOKENS)
    ap.add_argument("--temperature", type=float, default=EXP_TEMPERATURE)
    ap.add_argument("--fresh", action="store_true", help="Discard previous outputs in --out-dir")
    ap.add_argument("--retrieval-only", action="store_true", help="Write retrieval.jsonl and stop")
    ap.add_argument("--smoke", action="store_true", help="Load the target LLM and generate one token sequence")
    args = ap.parse_args()

    import torch

    has_cuda = torch.cuda.is_available()
    args.gpus = args.gpus or ("0" if has_cuda else "cpu")
    args.embed_device = args.embed_device or ("cuda:0" if has_cuda else "cpu")
    args.rerank_device = args.rerank_device or ("cuda:0" if has_cuda else "cpu")
    model_path = resolve_model_path(args.model_path, ENV_LLM_MODEL)
    physical_gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if "cpu" in physical_gpus:
        physical_gpus = ["cpu"]
    if not physical_gpus:
        print('Specify --gpus (e.g. "0,1" or "cpu").', file=sys.stderr)
        return 1
    if args.smoke:
        if not model_path:
            print(f"Set --model-path or {ENV_LLM_MODEL}.", file=sys.stderr)
            return 1
        return smoke_test(model_path, physical_gpus[0])

    embed_model = args.embed_model or env_path(ENV_EMBED_MODEL)
    reranker_model = args.reranker_model or env_path(ENV_RERANKER_MODEL)
    kg_csv = args.primekg_kg_csv or env_path(ENV_PRIMEKG_KG_CSV)
    errors: list[str] = []
    if args.queries is None or not args.queries.is_file():
        errors.append(f"--queries not found: {args.queries}")
    if not args.kc_pool and not args.ci_pool:
        errors.append("Provide at least one --kc-pool or --ci-pool")
    for p in [*args.kc_pool, *args.ci_pool]:
        if not p.exists():
            errors.append(f"experience pool not found: {p}")
    if embed_model is None or not embed_model.is_dir():
        errors.append(f"Set --embed-model or {ENV_EMBED_MODEL}")
    if reranker_model is None or not reranker_model.is_dir():
        errors.append(f"Set --reranker-model or {ENV_RERANKER_MODEL}")
    if not model_path and not args.retrieval_only:
        errors.append(f"Set --model-path or {ENV_LLM_MODEL}")
    if not args.prompt_template.is_file():
        errors.append(f"--prompt-template not found: {args.prompt_template}")
    if min(args.w_dense, args.w_bm25, args.w_keyword) < 0 or args.w_dense + args.w_bm25 + args.w_keyword <= 0:
        errors.append("fusion weights must be non-negative with a positive sum")
    if args.final_top_k <= 0 or args.final_top_k > args.rerank_pool_size:
        errors.append("--final-top-k must be in [1, --rerank-pool-size]")
    if errors:
        for e in errors:
            print(e, file=sys.stderr)
        return 1
    if kg_csv is not None and not kg_csv.is_file():
        print(f"PrimeKG kg.csv not found: {kg_csv}", file=sys.stderr)
        return 1
    if kg_csv is None:
        print(f"[PrimeKG] No kg.csv (--primekg-kg-csv / {ENV_PRIMEKG_KG_CSV}); keyword expansion disabled.", file=sys.stderr)

    out_dir = args.out_dir.expanduser().resolve()
    if args.fresh and out_dir.is_dir():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir.expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    answers_path = out_dir / "answers.jsonl"
    traces_path = out_dir / "traces.jsonl"
    retrieval_path = out_dir / "retrieval.jsonl"

    queries = load_queries(args.queries, args.query_field)
    if args.max_queries > 0:
        queries = queries[: args.max_queries]
    done = load_jsonl_ids(answers_path) if not args.retrieval_only else set()
    work = [r for r in queries if r["_id"] not in done]
    print(f"[queries] {len(queries)} total, {len(work)} pending", file=sys.stderr)

    if work:
        from sentence_transformers import SentenceTransformer

        docs = load_experience_repository(args.kc_pool, args.ci_pool)
        if not docs:
            print("Experience repository is empty.", file=sys.stderr)
            return 1
        cn_lex = merge_cn_phen_lexicon(DEFAULT_CN_PHEN_LEXICON, args.primekg_cn_lexicon)
        expand_repository_keywords(
            docs,
            kg_csv=kg_csv,
            cn_lexicon=cn_lex,
            max_seed_terms=args.primekg_max_seed_terms,
            max_neighbors_per_seed=args.primekg_max_neighbors_per_seed,
            max_expanded_terms=args.primekg_max_expanded_terms,
        )
        n_expanded = sum(1 for d in docs if d["keywords_expanded"])
        print(f"[experience] {len(docs)} experiences, {n_expanded} with PrimeKG-expanded keywords", file=sys.stderr)

        pools = [*args.kc_pool, *args.ci_pool]
        embed_sig = str(embed_model.resolve())
        kw_sig = hashlib.sha256(
            "\n".join(d["keyword_embed_text"] for d in docs).encode("utf-8")
        ).hexdigest()[:16]
        embedder = SentenceTransformer(str(embed_model), device=args.embed_device)
        doc_emb = encode_or_load(
            embedder,
            [d["retrieval_text"] for d in docs],
            cache_path=cache_dir / f"qa_emb_{_cache_key(pools, embed_sig)}.npy",
            batch_size=args.embed_batch_size,
            label="QAIndex",
        )
        keyword_emb = encode_or_load(
            embedder,
            [d["keyword_embed_text"] for d in docs],
            cache_path=cache_dir / f"kw_emb_{_cache_key(pools, embed_sig, kw_sig)}.npy",
            batch_size=args.embed_batch_size,
            label="KeywordIndex",
        )
        bm25 = BM25Index([tokenize_mixed(d["retrieval_text"]) for d in docs])
        reranker = Reranker(reranker_model, device=args.rerank_device)

        top_idx, debug = retrieve(
            [r["query"] for r in work],
            docs,
            embedder=embedder,
            doc_emb=doc_emb,
            keyword_emb=keyword_emb,
            bm25=bm25,
            reranker=reranker,
            dense_top_k=args.dense_top_k,
            sparse_top_k=args.sparse_top_k,
            rerank_pool_size=args.rerank_pool_size,
            final_top_k=args.final_top_k,
            w_dense=args.w_dense,
            w_bm25=args.w_bm25,
            w_keyword=args.w_keyword,
        )
        del embedder, reranker
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        with retrieval_path.open("a" if not args.retrieval_only else "w", encoding="utf-8") as f:
            for row, idx, dbg in zip(work, top_idx, debug):
                row["rag_context"] = build_prompt_context(idx, docs, max_context_chars=args.max_context_chars)
                row["retrieval_debug"] = dbg
                for item, j in zip(dbg, idx):
                    item["keywords_expanded"] = docs[j]["keywords_expanded"]
                f.write(json.dumps({"_id": row["_id"], "top_experiences": dbg, "rag_context": row["rag_context"]}, ensure_ascii=False) + "\n")

    if work and not args.retrieval_only:
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            pass
        generate_answers(
            work,
            model_path=model_path or "",
            physical_gpus=physical_gpus,
            prompt_template=args.prompt_template.read_text(encoding="utf-8"),
            out_dir=out_dir,
            answers_path=answers_path,
            traces_path=traces_path,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )

    summary = {
        "queries": len(queries),
        "answered": len(load_jsonl_ids(answers_path)),
        "answers_path": str(answers_path),
        "retrieval_path": str(retrieval_path),
        "primekg_kg_csv": str(kg_csv) if kg_csv else None,
        "fusion_weights": {"alpha_dense": args.w_dense, "beta_bm25": args.w_bm25, "sigma_keyword": args.w_keyword},
        "final_top_k": args.final_top_k,
        "retrieval_only": args.retrieval_only,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
