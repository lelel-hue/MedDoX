from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from meddox.config import DEFAULT_EMBEDDING_MODEL_PATH

try:
    from sentence_transformers import SentenceTransformer, util
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "未找到 sentence_transformers 包，请先安装：\n"
        "    pip install -U sentence-transformers\n"
    ) from e


def _as_str(x: Any) -> str:
    return str(x).strip()


@dataclass
class MemoryItem:
    """
    记忆库 M 的条目：
    - kind: rule（Do / Don't 规则）/ exemplar（高分范例）
    - text: 注入 prompt 的短文本
    - meta: 供可视化与调试
    - embedding: 可选，落盘时保存（list[float]）
    """

    item_id: str
    kind: str
    text: str
    meta: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "kind": self.kind,
            "text": self.text,
            "meta": dict(self.meta),
            "embedding": list(self.embedding) if isinstance(self.embedding, list) else None,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "MemoryItem":
        return MemoryItem(
            item_id=_as_str(d.get("item_id", "")),
            kind=_as_str(d.get("kind", "")),
            text=_as_str(d.get("text", "")),
            meta=(d.get("meta") if isinstance(d.get("meta"), dict) else {}) or {},
            embedding=(d.get("embedding") if isinstance(d.get("embedding"), list) else None),
        )


class MemoryBank:
    """
    Reflector 记忆库 M（本地 sentence-transformers 向量检索）：
    - 支持 add_many(): 写入 + 编码向量
    - 支持 search(): cosine top-k 检索 + 阈值过滤
    - 支持 save/load(): JSON 落盘，便于可视化检查

    说明：
    - 这里不做复杂索引（FAISS/Annoy），因为经验条目规模通常远小于语料库；
      后续可替换为 ANN，但对外接口保持不变即可。
    """

    def __init__(self, *, embedding_model_path: Optional[str] = None, device: Optional[str] = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        model_path = str(embedding_model_path or "").replace("\r", "").replace("\n", "").strip()
        if not model_path:
            model_path = str(os.getenv("MEDDOX_EMBEDDING_MODEL_PATH", "")).strip()
        if not model_path:
            model_path = DEFAULT_EMBEDDING_MODEL_PATH
        self.model = SentenceTransformer(model_path, device=device)

        self._items: List[MemoryItem] = []
        # cache tensor embeddings for fast search
        self._emb_tensors: List[torch.Tensor] = []

    @property
    def items(self) -> List[MemoryItem]:
        return list(self._items)

    def add_many(self, items: Sequence[MemoryItem]) -> int:
        new_items = [it for it in items if it and it.text.strip()]
        if not new_items:
            return 0
        texts = [it.text for it in new_items]
        embs = self.model.encode(texts, convert_to_tensor=True)
        # 单条 encode 在部分 sentence-transformers 版本下为 [dim] 或 [1,dim]；多句为 [n, dim]。
        # 对单条时 **不要** 在已是 [1, dim] 时再次 unsqueeze，否则会得到 [1,1,dim]，存库后 stack 会与其它 [dim] 向量不兼容。
        if embs.dim() == 1:
            embs = embs.unsqueeze(0)
        for i, it in enumerate(new_items):
            vec = embs[i].view(-1).contiguous()
            it.embedding = vec.detach().cpu().tolist()
            self._items.append(it)
            self._emb_tensors.append(vec)
        return len(new_items)

    def search(
        self,
        query: str,
        *,
        kind: Optional[str] = None,
        top_k: int = 3,
        min_score: float = 0.25,
    ) -> List[Dict[str, Any]]:
        q = _as_str(query)
        if not q:
            return []
        if not self._items:
            return []

        indices = list(range(len(self._items)))
        if kind:
            indices = [i for i in indices if self._items[i].kind == kind]
        if not indices:
            return []

        q_emb = self.model.encode(q, convert_to_tensor=True)
        if q_emb.dim() == 1:
            q_emb = q_emb.unsqueeze(0)
        cand_embs = torch.stack(
            [self._emb_tensors[i].view(-1) for i in indices],
            dim=0,
        )
        scores = util.cos_sim(q_emb, cand_embs)[0]
        k = min(int(top_k), int(scores.shape[0]))
        if k <= 0:
            return []

        top = torch.topk(scores, k=k)
        out: List[Dict[str, Any]] = []
        for rank, (score, local_idx) in enumerate(zip(top[0], top[1]), start=1):
            s = float(score)
            if s < float(min_score):
                continue
            idx = indices[int(local_idx)]
            it = self._items[idx]
            out.append(
                {
                    "rank": rank,
                    "score": s,
                    "item_id": it.item_id,
                    "kind": it.kind,
                    "text": it.text,
                    "meta": dict(it.meta),
                }
            )
        return out

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"items": [it.to_dict() for it in self._items]}, f, ensure_ascii=False, indent=2)

    def load_json(self, path: str | Path) -> int:
        p = Path(path)
        if not p.exists():
            return 0
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = data.get("items", []) if isinstance(data, dict) else []
        return self.load_items(items)

    def load_items(self, items: Any) -> int:
        if not isinstance(items, list):
            return 0

        loaded: List[MemoryItem] = []
        for raw in items:
            if not isinstance(raw, dict):
                continue
            it = MemoryItem.from_dict(raw)
            if not it.text:
                continue
            loaded.append(it)

        # rebuild tensor cache; if embedding exists, use it; else encode
        self._items = []
        self._emb_tensors = []
        texts_to_encode: List[Tuple[int, str]] = []
        for i, it in enumerate(loaded):
            self._items.append(it)
            if isinstance(it.embedding, list) and it.embedding:
                self._emb_tensors.append(
                    torch.tensor(it.embedding, device=self.device).view(-1).contiguous()
                )
            else:
                texts_to_encode.append((i, it.text))
                self._emb_tensors.append(torch.zeros(1, device=self.device))  # placeholder

        if texts_to_encode:
            texts = [t for _, t in texts_to_encode]
            embs = self.model.encode(texts, convert_to_tensor=True)
            if embs.dim() == 1:
                embs = embs.unsqueeze(0)
            for j, (idx, _) in enumerate(texts_to_encode):
                vec = embs[j].view(-1).contiguous()
                self._emb_tensors[idx] = vec
                self._items[idx].embedding = vec.detach().cpu().tolist()

        return len(self._items)

