import re
from typing import Dict, List, Optional, Tuple

# 句末标点：用于滑窗切块后向左右对齐到完整句子（含英文句点与省略号）
_SENTENCE_END_RE = re.compile(r"[。！？…．.!?]")


def _expand_slice_to_sentence_bounds(
    text: str,
    start: int,
    end: int,
    max_expand_per_side: int,
) -> Tuple[int, int]:
    """
    在 [start, end) 基础上向左右扩展到「最近」句末标点之后（左）与下一句末（右）。
    若在单侧扫描范围内找不到句末标点：左侧保持 start，右侧延伸至扫描上界或文末。
    """
    n = len(text)
    start = max(0, min(start, n))
    end = max(start, min(end, n))

    # 向左：在 [start - max_expand_per_side, start) 内找最后一个句末标点，块从其「后一字符」起
    lo = start
    left_lo = max(0, start - max_expand_per_side)
    segment_left = text[left_lo:start]
    last_after_punct: Optional[int] = None
    for m in _SENTENCE_END_RE.finditer(segment_left):
        last_after_punct = left_lo + m.end()
    if last_after_punct is not None:
        lo = last_after_punct

    # 向右：从 end 起在至多 max_expand_per_side 字符内找第一个句末标点，块包含到该标点
    hi = end
    right_hi = min(n, end + max_expand_per_side)
    segment_right = text[end:right_hi]
    m = _SENTENCE_END_RE.search(segment_right)
    if m is not None:
        hi = end + m.end()
    else:
        hi = right_hi

    lo = max(0, min(lo, hi))
    hi = max(lo, min(hi, n))
    return lo, hi


def split_markdown_by_headers(
    markdown_text: str,
    min_chunk_length: int = 200,
    min_section_body_chars: int = 50,
) -> List[Dict[str, str]]:
    text = re.sub(r"\n{3,}", "\n\n", markdown_text)
    header_pattern = re.compile(r"(^#{1,3}\s+.*$)", re.MULTILINE)
    parts = header_pattern.split(text)
    chunks = []

    if parts[0].strip():
        intro_text = parts[0].strip()
        if len(intro_text) >= min_chunk_length:
            chunks.append({"id": 0, "title": "Introduction", "content": intro_text, "full_text": intro_text})

    chunk_id = 1
    for i in range(1, len(parts), 2):
        title = parts[i].strip()
        content = parts[i + 1].strip() if i + 1 < len(parts) else ""
        full_text = f"{title}\n\n{content}"
        if len(content) >= min_section_body_chars:
            chunks.append(
                {
                    "id": chunk_id,
                    "title": title,
                    "content": content,
                    "full_text": full_text,
                }
            )
            chunk_id += 1
    return chunks


def sliding_window_chunks(
    text: str,
    max_chars: int,
    overlap: int,
    *,
    expand_to_sentence_bounds: bool = True,
    max_expand_per_side: Optional[int] = None,
) -> List[str]:
    """
    按字符滑窗切分（适合中文段落）。overlap 不宜过大，避免语料高度重复。

    若 expand_to_sentence_bounds 为 True：每个滑窗先按 max_chars 取片，再向左右扩展到
    最近句末标点（见 _SENTENCE_END_RE），减少条首条尾的「半句」断裂感；单侧最多扩展
    max_expand_per_side（默认与 max_chars 取较大），避免无句号长句无限拉长。
    """
    text = (text or "").strip()
    if not text:
        return []

    max_chars = max(200, int(max_chars))
    overlap = min(max(0, int(overlap)), max_chars // 3)
    stride = max_chars - overlap
    if stride <= 0:
        stride = max_chars

    expand_side = max_expand_per_side if max_expand_per_side is not None else max(max_chars, 600)

    out: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        raw_end = min(i + max_chars, n)
        lo, hi = (i, raw_end)
        if expand_to_sentence_bounds:
            lo, hi = _expand_slice_to_sentence_bounds(text, i, raw_end, expand_side)
        piece = text[lo:hi].strip()
        if piece:
            out.append(piece)
        if i + max_chars >= n:
            break
        i += stride
    return out


def section_markdown_to_fine_rag_chunks(
    markdown_text: str,
    section_label: str,
    *,
    min_header_chunk_length: int = 120,
    min_section_body_chars: int = 40,
    max_window_chars: int = 900,
    window_overlap: int = 100,
) -> List[str]:
    """
    粗筛命中的一节 Markdown：先按 #～### 切块，再对过长块做轻量滑窗 + overlap；
    滑窗片会按句末标点向左右扩展对齐，减轻条首条尾半截句问题。
    每条带 [来自: …] 前缀，便于作答与 Judge 对照溯源。
    """
    text = (markdown_text or "").strip()
    if not text:
        return []

    label = (section_label or "").strip() or "检索节"
    prefix = f"[来自: {label}]\n\n"

    parts = split_markdown_by_headers(
        text,
        min_chunk_length=min_header_chunk_length,
        min_section_body_chars=min_section_body_chars,
    )

    base_units: List[str] = []
    if not parts:
        base_units = [text]
    else:
        for p in parts:
            ft = (p.get("full_text") or "").strip()
            if ft:
                base_units.append(ft)

    if not base_units:
        base_units = [text]

    out: List[str] = []
    seen: set[str] = set()
    for unit in base_units:
        if len(unit) <= max_window_chars:
            block = prefix + unit
            if block not in seen:
                seen.add(block)
                out.append(block)
            continue
        for w in sliding_window_chunks(unit, max_window_chars, window_overlap):
            block = prefix + w
            if block not in seen:
                seen.add(block)
                out.append(block)
    return out
