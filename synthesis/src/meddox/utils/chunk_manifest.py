"""跨书 5% 文档块清单：抽样与按书过滤共用同一套 resume key。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional


def load_manifest(path: str | Path) -> Dict:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"chunk manifest 不是对象: {p}")
    books = data.get("books")
    if not isinstance(books, dict):
        raise ValueError(f"chunk manifest 缺少 books: {p}")
    return data


def keys_for_book(path: str | Path, book: str) -> Optional[List[str]]:
    """返回该书的 chunk key 列表。manifest 里没有这本书时返回 None。"""
    data = load_manifest(path)
    books = data.get("books") or {}
    if book not in books:
        return None
    raw = books.get(book) or []
    if not isinstance(raw, list):
        return []
    out: List[str] = []
    seen = set()
    for item in raw:
        k = str(item or "").strip()
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(k)
    return out
