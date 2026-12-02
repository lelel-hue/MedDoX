"""出题 Examiner 使用的章节路径：与 Board 落盘 source 一致，并格式化为仅命题者可见的提示块。"""

from __future__ import annotations

from typing import Any, Dict, Optional

from meddox.doc_preprocess.document_book import DocumentBook


def format_chunk_source_path(book: Optional[DocumentBook], meta: Optional[Dict[str, Any]]) -> str:
    """
    与 ``KnowledgeConstructionBoard._format_source_path`` 一致：自顶向下标题路径（父 / … / 当前节），
    长节子段附加 ``[子段 i/n]``。
    """
    meta = dict(meta or {})
    title_fb = (meta.get("title") or "").strip()
    heading_uid = meta.get("heading_uid")
    if book is None or not heading_uid:
        return title_fb
    try:
        path_titles = book.get_path_titles(str(heading_uid))
        if not path_titles:
            return title_fb
        parts = [str(t).strip() for t in path_titles if str(t).strip()]
        s = " / ".join(parts)
        sub_i = meta.get("subchunk_index")
        sub_n = meta.get("subchunk_total")
        if sub_i is not None and sub_n is not None:
            try:
                s = f"{s} [子段 {int(sub_i)}/{int(sub_n)}]"
            except (TypeError, ValueError):
                pass
        return s or title_fb
    except Exception:
        return title_fb


def build_examiner_chapter_path_section(chunk_metadata: Optional[Dict[str, Any]]) -> str:
    """
    注入 Examiner 提示：稳定展示 ``chunk_metadata[\"source_path\"]``（若无则用 ``title``）。
    命题纪律：路径不得写入题干。
    """
    md = dict(chunk_metadata or {})
    path = str(md.get("source_path") or "").strip()
    if not path:
        path = str(md.get("title") or "").strip()
    if not path:
        return ""
    note = (
        "以下路径仅帮助你判断本段教材在全书标题层级中的位置与主题归属，便于聚焦可考要点；"
        "不得在题干中复述或罗列该路径，不得出现「根据本章/上文/某节」等指向材料的措辞（仍须遵守既有命题纪律）。"
    )
    return f"【本章路径定位（仅供命题者理解语境，不得写入题干）】\n{note}\n路径：{path}\n\n"
