"""按最大字符数切分长文本，优先在段落/句读边界断开。"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

# 与 MinerU 等导出一致：图、表行上若带有「text」说明，整段作为原子单位，不在切题 chunk 时截断
_ATOMIC_ITEM_TYPES = frozenset({"image", "table"})

# 「直接从属」正文超过该长度时自动切为多段分别出题（所有标题级别通用；非 CLI 配置项）。
DEFAULT_IMMEDIATE_CHUNK_MAX_CHARS = 1500


def split_text_by_max_chars(text: str, max_chars: int) -> List[str]:
    """
    将 *text* 切分为多段，每段 ``len`` 不超过 *max_chars*（与 Python ``len(str)`` 一致，按 Unicode 码位计）。

    优先在 ``\\n\\n``、``\\n``、``。``、``；``、``，``、空格处向后回溯断点；无合适断点时硬切 *max_chars*。
    """
    text = (text or "").strip()
    if not text:
        return []
    if max_chars <= 0:
        return [text]
    if len(text) <= max_chars:
        return [text]

    parts: List[str] = []
    i = 0
    n = len(text)
    seps = ("\n\n", "\n", "。", "；", "，", " ")
    min_piece = 32

    while i < n:
        if n - i <= max_chars:
            tail = text[i:].strip()
            if tail:
                parts.append(tail)
            break

        window_end = i + max_chars
        window = text[i:window_end]
        best = -1
        for sep in seps:
            p = window.rfind(sep)
            if p >= min_piece:
                cand = p + len(sep)
                best = max(best, cand)

        if best < min_piece:
            parts.append(text[i:window_end].rstrip())
            i = window_end
        else:
            piece = text[i : i + best].strip()
            if piece:
                parts.append(piece)
            i += best

        while i < n and text[i].isspace():
            i += 1

    return [p for p in parts if p]


def split_text_sliding_window(text: str, window: int, overlap: int) -> List[str]:
    """
    滑窗切分：每窗 ``window`` 字符、相邻窗重叠 ``overlap`` 字符（步长 = window - overlap）。

    用于 Clinical Integration 阶段：在保持约 ``window`` 字语境的同时，边界材料因重叠而不被切断。
    """
    text = (text or "").strip()
    if not text:
        return []
    w = int(window)
    o = max(0, int(overlap))
    if w <= 0:
        return [text]
    if o >= w:
        o = max(0, w // 8)
    step = max(1, w - o)
    if len(text) <= w:
        return [text]
    parts: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + w, n)
        piece = text[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= n:
            break
        start += step
    return [p for p in parts if p]


def _item_chunk_line(item: Dict[str, Any]) -> str:
    return str(item.get("text") or "").strip()


def item_is_atomic_chunk(item: Dict[str, Any]) -> bool:
    """图、表行的正文说明不参与硬截断；其它类型仍可按字切段。"""
    typ = str(item.get("type") or "text").strip().lower()
    return typ in _ATOMIC_ITEM_TYPES


def _rows_from_context_items(items: List[Dict[str, Any]]) -> List[Tuple[str, bool]]:
    rows: List[Tuple[str, bool]] = []
    for it in items:
        t = _item_chunk_line(it)
        if not t:
            continue
        rows.append((t, item_is_atomic_chunk(it)))
    return rows


def split_context_items_into_string_chunks(
    items: List[Dict[str, Any]],
    max_chars: int,
    overlap: int = 0,
    *,
    joiner: str = "\n",
) -> List[str]:
    """
    按文档 item 顺序拼出题段落；``image`` / ``table`` 的整条 ``text`` 不在切题 chunk 时截断。
    超长普通 ``text`` 类型 item 仍调用 ``split_text_by_max_chars``。

    *overlap* > 0 时在扁平串上滑窗；若窗口与某原子段相交则扩展窗口至包含该段全文。
    """
    rows = _rows_from_context_items(items)
    if not rows:
        return []
    mc = int(max_chars)
    if mc <= 0:
        return [joiner.join(r[0] for r in rows)]
    ov = max(0, int(overlap))
    if ov > 0:
        return _split_rows_sliding_atomic(rows, mc, ov, joiner=joiner)
    return _pack_rows_greedy(rows, mc, joiner=joiner)


def _pack_rows_greedy(rows: List[Tuple[str, bool]], max_chars: int, *, joiner: str) -> List[str]:
    chunks: List[str] = []
    buf: List[str] = []

    def current_len() -> int:
        return len(joiner.join(buf)) if buf else 0

    def flush() -> None:
        nonlocal buf
        if buf:
            chunks.append(joiner.join(buf))
            buf = []

    for text, atomic in rows:
        seg_len = len(text)
        add_len = seg_len + (len(joiner) if buf else 0)

        if atomic:
            if seg_len > max_chars:
                flush()
                chunks.append(text)
                continue
            if current_len() + add_len > max_chars and current_len() > 0:
                flush()
            buf.append(text)
            continue

        if seg_len > max_chars:
            flush()
            for piece in split_text_by_max_chars(text, max_chars):
                chunks.append(piece)
            continue

        if current_len() + add_len <= max_chars:
            buf.append(text)
        else:
            flush()
            buf = [text]

    flush()
    return [c for c in chunks if c]


def _flat_offsets(rows: List[Tuple[str, bool]], joiner: str) -> Tuple[str, List[Tuple[int, int, bool]]]:
    parts: List[str] = []
    spans: List[Tuple[int, int, bool]] = []
    pos = 0
    for i, (text, atomic) in enumerate(rows):
        if i > 0:
            pos += len(joiner)
        start = pos
        end = pos + len(text)
        spans.append((start, end, atomic))
        parts.append(text)
        pos = end
    return joiner.join(parts), spans


def _expand_window_for_atomic_spans(
    spans: List[Tuple[int, int, bool]],
    n: int,
    start: int,
    end: int,
) -> Tuple[int, int]:
    """若 [start,end) 与某原子段相交且未完整包含，则扩展至包含这些原子段全文。"""
    start = max(0, min(int(start), n))
    end = max(start, min(int(end), n))
    guard = 0
    while guard < len(spans) + 5:
        guard += 1
        changed = False
        for s, e, atomic in spans:
            if not atomic:
                continue
            if end <= s or start >= e:
                continue
            if start <= s and end >= e:
                continue
            ns = min(start, s)
            ne = max(end, e)
            if ns != start or ne != end:
                start, end = ns, ne
                changed = True
        if not changed:
            break
    return max(0, start), min(n, end)


def _split_rows_sliding_atomic(rows: List[Tuple[str, bool]], window: int, overlap: int, *, joiner: str) -> List[str]:
    full, spans = _flat_offsets(rows, joiner)
    n = len(full)
    if n == 0:
        return []
    w = max(200, int(window))
    o = max(0, int(overlap))
    if o >= w:
        o = max(0, w // 8)
    step = max(1, w - o)
    out: List[str] = []
    pos = 0
    while pos < n:
        raw_end = min(pos + w, n)
        s, e = _expand_window_for_atomic_spans(spans, n, pos, raw_end)
        piece = full[s:e].strip()
        if piece:
            out.append(piece)
        if raw_end >= n:
            break
        pos += step
    return [p for p in out if p]


def format_question_chunks_overview(
    chunks: List[Dict[str, Any]],
    *,
    max_title_len: int = 72,
) -> str:
    """
    对 ``build_question_chunks_for_book`` 返回的 chunk 字典列表生成纯文本总览：
    条数、合计/最短/最长/均长（按 ``len(full_text)``，Unicode 码位），以及每条序号与字数（可选截断标题）。
    """
    lines: List[str] = []
    n = len(chunks)
    lengths = [len(str(c.get("full_text") or "")) for c in chunks]
    total = sum(lengths)
    lines.append("=== 出题 chunk 总览（与 generate 切分一致）===")
    lines.append(f"chunk条数={n} | 全文字符合计={total}")
    if n:
        lines.append(f"最短={min(lengths)} | 最长={max(lengths)} | 均长={total // n}")
    for i, ch in enumerate(chunks, start=1):
        title = str(ch.get("title") or "").strip().replace("\n", " ")
        if len(title) > max_title_len:
            title = title[: max_title_len - 1] + "…"
        lv = ch.get("chunk_text_level")
        si, st = ch.get("subchunk_index"), ch.get("subchunk_total")
        sub = "" if si is None or st is None else f" 子段{si}/{st}"
        lines.append(f"  #{i:5d}\t{lengths[i - 1]:6d}字\tL{lv}{sub}\t{title}")
    return "\n".join(lines)
