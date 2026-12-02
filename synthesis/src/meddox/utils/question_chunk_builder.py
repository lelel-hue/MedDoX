"""
从 DocumentBook 构建与 `generate` 子命令一致的「出题用 chunk」列表，并支持无放回随机抽样。

用于：脚本中复现 `meddox.cli.main` 的 chunk 构建逻辑，或从整本书中随机取若干节出题。
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, TYPE_CHECKING, Sequence

from meddox.utils.chunk_text_split import (
    DEFAULT_IMMEDIATE_CHUNK_MAX_CHARS,
    split_context_items_into_string_chunks,
    split_text_by_max_chars,
    split_text_sliding_window,
)

if TYPE_CHECKING:
    from meddox.doc_preprocess.document_book import DocumentBook


def _merge_short_pieces(pieces: List[str], min_chars: int) -> List[str]:
    """将过短的滑窗/切段结果并入邻段，使每段（在可能情况下）至少 ``min_chars`` 字。"""
    parts = [p.strip() for p in pieces if p and p.strip()]
    if not parts:
        return []
    if min_chars <= 0:
        return parts
    out: List[str] = []
    buf = parts[0]
    for p in parts[1:]:
        if len(buf) < min_chars or len(p) < min_chars:
            buf = f"{buf}\n\n{p}"
        else:
            out.append(buf)
            buf = p
    out.append(buf)
    return [x for x in out if len(x) >= min_chars]


def build_question_chunks_for_book(
    book: "DocumentBook",
    section_uids: Sequence[str],
    max_immediate_chars: int = DEFAULT_IMMEDIATE_CHUNK_MAX_CHARS,
    chunk_overlap: int = 0,
    *,
    text_scope: str = "immediate",
    min_chars_per_chunk: int = 0,
    min_chars_source: int = 0,
) -> List[Dict[str, Any]]:
    """
    将 `section_uids`（通常为 `iter_section_uids_for_question_chunks` 的返回）展开为
    与 `generate` 中相同的 chunk 字典列表（长节可能拆成多段并带 `subchunk_index`）。

    * *text_scope* ``immediate``：每节为「直到下一标题前」的互斥 slice（与 Knowledge Construction 的小节切分一致）；
      ``full_subtree``：每节为 :meth:`DocumentBook.get_context` 整子树（含子标题下正文）——
      通常由调用方先 :func:`filter_section_uids_for_full_subtree_root_level` 只保留最浅层标题，避免重复。
    * *chunk_overlap* > 0 时（如 Clinical Integration 阶段 ``--ci-chunk-overlap``），超长时用滑窗切分；否则用无重叠按字断。
    * *min_chars_per_chunk* / *min_chars_source* 用于 Clinical Integration：过短节丢弃，过短子段尽量合并后仍不足则丢弃。
    """
    chunks: List[Dict[str, Any]] = []
    chunk_max = int(max_immediate_chars)
    ov = max(0, int(chunk_overlap))
    scope = (text_scope or "immediate").strip().lower()
    use_subtree = scope in ("full_subtree", "full", "subtree")
    m_piece = int(min_chars_per_chunk) if min_chars_per_chunk else 0
    m_src = int(min_chars_source) if min_chars_source else 0
    if chunk_max > 0 and m_piece > 0 and chunk_max < m_piece:
        chunk_max = m_piece

    for uid in section_uids:
        item = book.get_item_ref(uid)
        level = item.get("text_level")
        if level is None:
            continue
        lv = int(level)
        if use_subtree:
            ctx = book.get_context(uid, target_level=lv)
        else:
            ctx = book.get_immediate_context(uid, target_level=lv)
        if not ctx:
            continue
        title = ctx.get("target_heading_title") or uid
        full_text = ctx.get("text") or ""
        if not str(full_text).strip():
            continue
        if m_src > 0 and len(str(full_text).strip()) < m_src:
            continue
        parent_lv = lv - 1
        retrieval_core = ""
        if parent_lv >= 1:
            parent_md = book.get_section_markdown(uid, parent_lv)
            if parent_md and str(parent_md).strip():
                retrieval_core = str(parent_md).strip()
        if not retrieval_core:
            retrieval_core = str(full_text).strip()
        meta_extra: Dict[str, Any] = {
            "chunk_text_scope": "full_subtree" if use_subtree else "immediate",
        }
        if parent_lv >= 1:
            meta_extra["retrieval_core_parent_level"] = parent_lv
        base_chunk: Dict[str, Any] = {
            "title": title,
            "full_text": full_text,
            "heading_uid": uid,
            "chunk_text_level": lv,
            "retrieval_core_text": retrieval_core,
            **meta_extra,
        }
        text_s = str(full_text)
        context_items = list(ctx.get("items") or [])
        if chunk_max > 0 and len(text_s) > chunk_max:
            if context_items:
                raw_pieces = split_context_items_into_string_chunks(
                    context_items,
                    max_chars=chunk_max,
                    overlap=ov,
                )
            elif ov > 0:
                raw_pieces = split_text_sliding_window(text_s, window=chunk_max, overlap=ov)
            else:
                raw_pieces = split_text_by_max_chars(text_s, chunk_max)
            if m_piece > 0:
                pieces = _merge_short_pieces(raw_pieces, m_piece)
            else:
                pieces = [p for p in raw_pieces if p and p.strip()]
            if not pieces:
                continue
            n = len(pieces)
            for si, st in enumerate(pieces):
                entry = dict(base_chunk)
                entry["full_text"] = st
                entry["title"] = f"{title} [段 {si + 1}/{n}]"
                entry["subchunk_index"] = si + 1
                entry["subchunk_total"] = n
                chunks.append(entry)
        else:
            if m_piece > 0 and len(str(full_text).strip()) < m_piece:
                continue
            chunks.append(base_chunk)

    return chunks


def sample_random_question_chunks(
    chunks: List[Dict[str, Any]],
    n: Optional[int] = None,
    *,
    seed: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    在已构建的 chunk 列表上做**无放回**随机抽取。

    - ``n is None``：对全部 chunk 做洗牌（Fisher–Yates，随机顺序不丢项）。
    - ``n`` 为整数：随机抽取 min(n, len(chunks)) 个（``random.sample``）。

    参数 *seed* 可固定，便于复现实验结果。
    """
    if not chunks:
        return []
    rng = random.Random(seed) if seed is not None else None
    if n is not None:
        k = min(int(n), len(chunks))
        if k <= 0:
            return []
        if rng is not None:
            return rng.sample(chunks, k=k)
        return random.sample(chunks, k=k)
    out = chunks[:]
    if rng is not None:
        rng.shuffle(out)
    else:
        random.shuffle(out)
    return out


def expand_synthesis_chunks(
    book: "DocumentBook",
    chunk_uids: Sequence[str],
    *,
    synthesis_mode: str,
    levels: Optional[Sequence[int]],
    ci_chunk_text_scope: str = "full_subtree",
    ci_min_chunk_chars: int = 1000,
    ci_chunk_size: int = 4000,
    ci_chunk_overlap: int = 500,
) -> List[Dict[str, Any]]:
    """与 ``generate`` 相同的 Knowledge Construction / Clinical Integration 切块。``levels is None`` 表示调用方已经按全部标题级别筛过 uid。"""
    mode = (synthesis_mode or "knowledge").strip()
    if mode == "clinical":
        from meddox.doc_preprocess.document_book import filter_section_uids_for_full_subtree_root_level

        h_scope = (ci_chunk_text_scope or "full_subtree").strip().lower()
        h_min = int(ci_min_chunk_chars or 0)
        h_size = int(ci_chunk_size or 4000)
        h_ov = int(ci_chunk_overlap or 0)
        if h_min > 0 and h_size < h_min:
            print(f"[WARN] --ci-chunk-size ({h_size}) < --ci-min-chunk-chars ({h_min})，已把窗长提至 {h_min}。")
            h_size = h_min
        uids_ci = list(chunk_uids)
        if h_scope == "full_subtree":
            level_list = None if levels is None else list(levels)
            uids_ci = filter_section_uids_for_full_subtree_root_level(book, uids_ci, level_list)
            if uids_ci:
                mlv = book.sections_by_uid[uids_ci[0]].level
                print(
                    f"[INFO] clinical: 正文为每节整棵子树（--ci-chunk-text-scope full_subtree），"
                    f"仅最浅层标题 L{mlv} 共 {len(uids_ci)} 节；"
                    f"滑窗 {h_size} 字、重叠 {h_ov} 字、每题段落至少 {h_min} 字（可配 --ci-min-chunk-chars）。"
                )
            else:
                print("[WARN] clinical full_subtree 过滤后无标题节，将不产生 chunk。")
        else:
            print(
                f"[INFO] clinical: text_scope=immediate（与 Knowledge Construction 相同的小节互斥切分）；"
                f"滑窗 {h_size} 字、重叠 {h_ov} 字、每题段落至少 {h_min} 字。"
            )
        return build_question_chunks_for_book(
            book,
            uids_ci,
            max_immediate_chars=h_size,
            chunk_overlap=h_ov,
            text_scope="full_subtree" if h_scope == "full_subtree" else "immediate",
            min_chars_per_chunk=h_min if h_min > 0 else 0,
            min_chars_source=h_min if h_min > 0 else 0,
        )
    return build_question_chunks_for_book(
        book,
        list(chunk_uids),
        max_immediate_chars=DEFAULT_IMMEDIATE_CHUNK_MAX_CHARS,
    )
