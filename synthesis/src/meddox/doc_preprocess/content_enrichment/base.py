from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

from bs4 import BeautifulSoup


def resolve_image_path(item: Dict[str, Any], json_path: Path) -> Optional[Path]:
    img_path = item.get("img_path")
    if not img_path:
        return None

    p = (json_path.parent / img_path).resolve()
    if p.exists():
        return p

    fallback = (json_path.parent / "images" / Path(str(img_path)).name).resolve()
    if fallback.exists():
        return fallback

    return None


def html_table_to_plain_text(
    table_html: str,
    caption: Optional[List[str]] = None,
    footnote: Optional[List[str]] = None,
) -> str:
    soup = BeautifulSoup(table_html, "html.parser")
    rows = soup.find_all("tr")

    parsed_rows = []
    for tr in rows:
        cells = tr.find_all(["td", "th"])
        row = [cell.get_text(" ", strip=True) for cell in cells]
        if row:
            parsed_rows.append(row)

    parts = []

    if caption:
        parts.append("表题：" + " ".join(caption))

    if parsed_rows:
        parts.append("表格内容：")
        header = parsed_rows[0]
        parts.append(" | ".join(header))

        for row in parsed_rows[1:]:
            if len(row) < len(header):
                row = row + [""] * (len(header) - len(row))
            parts.append(" | ".join(row))

    if footnote:
        parts.append("表注：" + " ".join(footnote))

    return "\n".join(parts).strip()


def remove_bbox(data: Any) -> Any:
    if isinstance(data, list):
        for item in data:
            remove_bbox(item)
    elif isinstance(data, dict):
        data.pop("bbox", None)
        for value in data.values():
            remove_bbox(value)
    return data


def drop_empty_text_items(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    for item in data:
        if item.get("type") == "text" and re.sub(r"\s+", " ", str(item.get("text", ""))).strip() == "":
            continue
        kept.append(item)
    return kept


class ContentEnricher(ABC):
    """图表 → 文字 enrichment 的统一接口"""

    @abstractmethod
    def enrich_table(self, item: Dict[str, Any], json_path: Path) -> str:
        ...

    @abstractmethod
    def enrich_image(self, item: Dict[str, Any], json_path: Path) -> str:
        ...

    def enrich_content_list(
        self,
        data: List[Dict[str, Any]],
        json_path: Path,
        skip_if_text_exists: bool = True,
        on_progress: Any = None,
    ) -> List[Dict[str, Any]]:
        """遍历 content list，为 table/image 填充 text 字段。"""
        for idx, item in enumerate(data):
            item_type = item.get("type")

            if skip_if_text_exists and item.get("text"):
                continue

            try:
                if item_type == "table":
                    item["text"] = self.enrich_table(item, json_path)
                elif item_type == "image":
                    item["text"] = self.enrich_image(item, json_path)
            except Exception as e:
                print(f"[ERROR] idx={idx}, type={item_type}, err={e}")
                item["text"] = item.get("text", "")

            if on_progress:
                on_progress(idx, len(data))

        return data

    @staticmethod
    def clean_data(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        data = remove_bbox(data)
        data = drop_empty_text_items(data)
        return data

    @staticmethod
    def load_json(path: Path) -> List[Dict[str, Any]]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def save_json(data: List[Dict[str, Any]], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
