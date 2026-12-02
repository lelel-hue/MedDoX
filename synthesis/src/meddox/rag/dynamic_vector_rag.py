from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

import torch

from meddox.config import DEFAULT_EMBEDDING_MODEL_PATH

try:
    from sentence_transformers import SentenceTransformer, util
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "未找到 sentence_transformers 包，请先安装：\n"
        "    pip install -U sentence-transformers\n"
    ) from e


class DynamicVectorRAG:
    """
    每道题动态构建语料库（字符串列表），编码为向量后做相似度检索。
    用于"把样本源段落 + summary 检索段落载入数据库，再对问题做 Top-k RAG"。
    """

    def __init__(
        self,
        embedding_model_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        model_path = str(embedding_model_path or "").replace("\r", "").replace("\n", "").strip()
        if not model_path:
            model_path = str(os.getenv("MEDDOX_EMBEDDING_MODEL_PATH", "")).strip()
        if not model_path:
            model_path = DEFAULT_EMBEDDING_MODEL_PATH
        self.embed_model = SentenceTransformer(model_path, device=device)

    def retrieve(self, query: str, corpus: Sequence[str], top_k: int = 3) -> List[Dict[str, Any]]:
        texts = [str(x).strip() for x in corpus if str(x).strip()]
        if not texts:
            return []

        query_emb = self.embed_model.encode(query, convert_to_tensor=True)
        doc_embs = self.embed_model.encode(texts, convert_to_tensor=True)

        cos_scores = util.cos_sim(query_emb, doc_embs)[0]
        k = min(int(top_k), int(cos_scores.shape[0]))
        if k <= 0:
            return []

        top = torch.topk(cos_scores, k=k)
        hits: List[Dict[str, Any]] = []
        for rank, (score, idx) in enumerate(zip(top[0], top[1]), start=1):
            hits.append(
                {
                    "rank": rank,
                    "ref": f"[Ref {rank}]",
                    "score": float(score),
                    "text": texts[int(idx)],
                }
            )
        return hits

    @staticmethod
    def format_hits(hits: List[Dict[str, Any]]) -> str:
        blocks = []
        for h in hits:
            blocks.append(f"{h['ref']}: {h['text']}")
        return "\n\n".join(blocks).strip()
