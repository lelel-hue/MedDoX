from __future__ import annotations

import concurrent.futures
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import openai

from meddox.doc_preprocess.document_book import (
    DocumentBook,
    _nonempty_text,
    _normalize_text,
    _safe_int,
)
from meddox.utils.token_usage import TokenUsageTracker


def _strip_code_fence(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    return text.strip()


def _safe_json_loads(text: str) -> Dict[str, Any]:
    raw = _strip_code_fence(text)
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
        return {"summary": str(data), "keywords": []}
    except Exception:
        pass

    match = re.search(r"\{[\s\S]*\}", raw)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return data
            return {"summary": str(data), "keywords": []}
        except Exception:
            pass

    return {"summary": raw, "keywords": []}


def _dedup_keep_order(items: List[str]) -> List[str]:
    seen = set()
    result = []
    for x in items:
        x = str(x).strip()
        if not x:
            continue
        if x not in seen:
            seen.add(x)
            result.append(x)
    return result


def _safe_filename(name: str) -> str:
    name = name.strip()
    name = re.sub(r"[^\w\u4e00-\u9fff\-\.]+", "_", name)
    return name or "document"


def _doc_id_from_processed_json_path(path: Union[str, Path]) -> str:
    """从 `*.processed.json` 路径还原 doc_id（与 CLI 的 stem.replace 规则一致）。"""
    p = Path(path)
    stem = p.stem
    if stem.endswith(".processed"):
        return stem[: -len(".processed")]
    return stem


def scan_summarydata_root(
    data_root: Union[str, Path],
) -> Tuple[List[Tuple[str, Path]], Dict[str, Path]]:
    """
    扫描教材 summarydata 根目录：每个子目录可含 `summary_db.json` 与 `processed_docs/*.processed.json`。
    返回 ( [(学科目录名, summary_db.json 路径), ...], doc_id -> 对应 processed json 绝对路径 )。
    """
    data_root = Path(data_root).resolve()
    if not data_root.is_dir():
        raise NotADirectoryError(f"不是目录: {data_root}")

    subject_summary_paths: List[Tuple[str, Path]] = []
    doc_id_to_json: Dict[str, Path] = {}

    for sub in sorted(data_root.iterdir(), key=lambda x: x.name):
        if not sub.is_dir():
            continue
        sp = sub / "summary_db.json"
        if sp.is_file():
            subject_summary_paths.append((sub.name, sp.resolve()))
        pdir = sub / "processed_docs"
        if not pdir.is_dir():
            continue
        for js in sorted(pdir.glob("*.processed.json")):
            did = _doc_id_from_processed_json_path(js)
            rp = js.resolve()
            doc_id_to_json[did] = rp
            # 兼容 save_processed_documents 的安全文件名（特殊字符会被替换为 "_"）
            doc_id_to_json[_safe_filename(did)] = rp

    return subject_summary_paths, doc_id_to_json


def _format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _estimate_summary_char_limit(
    text_len: int,
    ratio: float = 0.10,
    min_chars: int = 80,
    max_chars: int = 1000
) -> int:
    text_len = max(0, int(text_len))
    ratio = max(0.01, float(ratio))
    limit = int(text_len * ratio)

    if limit < min_chars:
        limit = min_chars
    if limit > max_chars:
        limit = max_chars
    return limit


def _split_text_into_summary_chunks(text: str, max_chunk: int) -> List[str]:
    """按最大字符数切段，优先在换行处断开。"""
    text = text or ""
    max_chunk = int(max_chunk)
    if max_chunk <= 0 or len(text) <= max_chunk:
        return [text]
    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chunk, n)
        if end < n:
            nl = text.rfind("\n", start, end)
            if nl > start:
                end = nl + 1
        chunks.append(text[start:end])
        start = end
    return chunks


def _child_heading_offsets_from_context_items(
    context_items: List[Dict[str, Any]],
    child_level: int,
) -> Tuple[str, List[Tuple[int, str]]]:
    """
    与 get_context(skip_empty_text=True, include_heading_lines=True) 一致地拼接正文，
    并记录 text_level==child_level 的标题在正文中的起始字符偏移。
    """
    text_lines: List[str] = []
    offsets: List[Tuple[int, str]] = []
    pos = 0
    for cur in context_items:
        cur_text = _nonempty_text(cur.get("text"))
        if not cur_text:
            continue
        tl = _safe_int(cur.get("text_level"))
        if tl == child_level:
            offsets.append((pos, cur_text))
        text_lines.append(cur_text)
        pos += len(cur_text) + 1
    section_text = "\n".join(text_lines).strip()
    return section_text, offsets


def _directory_titles_in_chunk(
    offsets: List[Tuple[int, str]],
    chunk_start: int,
    chunk_end: int,
) -> List[str]:
    titles = []
    for off, title in offsets:
        if off >= chunk_start and off < chunk_end:
            titles.append(title)
    return titles


class CLIProgress:

    def __init__(self, total: int, prefix: str = "Progress", width: int = 30):
        self.total = max(0, int(total))
        self.total_safe = max(1, self.total)
        self.prefix = prefix
        self.width = max(10, int(width))
        self.current = 0
        self.start_time = time.time()
        self._last_line_len = 0

    def render(self, extra: str = "") -> None:
        ratio = self.current / self.total_safe
        filled = int(self.width * ratio)
        bar = "█" * filled + "·" * (self.width - filled)

        elapsed = time.time() - self.start_time
        rate = self.current / elapsed if elapsed > 0 else 0.0
        remaining = max(0, self.total - self.current)
        eta = remaining / rate if rate > 0 else 0.0

        line = (
            f"{self.prefix} |{bar}| "
            f"{self.current}/{self.total} "
            f"{ratio * 100:6.2f}% "
            f"elapsed={_format_seconds(elapsed)} "
            f"eta={_format_seconds(eta)}"
        )
        if extra:
            line += f"  {extra}"

        pad = max(0, self._last_line_len - len(line))
        print("\r" + line + (" " * pad), end="", flush=True)
        self._last_line_len = len(line)

        if self.current >= self.total:
            print()

    def set(self, current: int, extra: str = "") -> None:
        self.current = min(max(0, int(current)), self.total)
        self.render(extra=extra)

    def update(self, advance: int = 1, extra: str = "") -> None:
        self.current = min(self.total, self.current + advance)
        self.render(extra=extra)


class MedDocAgent:
    """
    多文档医学文档 Agent：
    - 构建文档树
    - 为 section 生成摘要和关键词
    - 基于摘要与关键词做检索
    - 输出可直接喂给 RAG 的 markdown 内容
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        token_tracker: Optional[TokenUsageTracker] = None,
        openai_client: Optional[Any] = None,
    ):
        self.books: Dict[str, DocumentBook] = {}
        self.summary_db_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.info_base: List[Dict[str, Any]] = []

        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.model = model or os.getenv("OPENAI_MODEL", "qwen-flash")
        self.token_tracker = token_tracker
        self._injected_openai_client = openai_client

        # OpenAI client is kept thread-local to avoid cross-thread surprises when
        # summary generation runs with concurrency > 1.
        self._client_local = threading.local()

    # ---------- 文档加载 ----------

    def add_document_from_data(self, doc_id: str, data: List[Dict[str, Any]]) -> DocumentBook:
        if doc_id in self.books:
            raise ValueError(f"Document already exists: {doc_id}")
        book = DocumentBook(doc_id=doc_id, items=data)
        self.books[doc_id] = book
        return book

    def add_document_from_file(self, json_path: Union[str, Path], doc_id: Optional[str] = None) -> DocumentBook:
        json_path = Path(json_path)
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            if "items" in data and isinstance(data["items"], list):
                items = data["items"]
            else:
                raise ValueError("JSON 顶层是 dict，但未找到 items 字段")
        elif isinstance(data, list):
            items = data
        else:
            raise ValueError("JSON 格式不合法，必须是 list 或带 items 的 dict")

        doc_id = doc_id or json_path.stem
        return self.add_document_from_data(doc_id=doc_id, data=items)

    def get_book(self, doc_id: str) -> DocumentBook:
        if doc_id not in self.books:
            raise KeyError(f"Unknown doc_id: {doc_id}")
        return self.books[doc_id]

    # ---------- 基本访问能力 ----------

    def locate(self, doc_id: str, index_or_uid: Union[int, str]) -> Dict[str, Any]:
        return self.get_book(doc_id).locate(index_or_uid)

    def get_context(
        self,
        doc_id: str,
        index_or_uid: Union[int, str],
        target_level: int,
        skip_empty_text: bool = True,
        include_heading_lines: bool = True
    ) -> Optional[Dict[str, Any]]:
        return self.get_book(doc_id).get_context(
            index_or_uid=index_or_uid,
            target_level=target_level,
            skip_empty_text=skip_empty_text,
            include_heading_lines=include_heading_lines
        )

    def get_immediate_context(
        self,
        doc_id: str,
        index_or_uid: Union[int, str],
        target_level: int,
        skip_empty_text: bool = True,
        include_heading_lines: bool = True
    ) -> Optional[Dict[str, Any]]:
        return self.get_book(doc_id).get_immediate_context(
            index_or_uid=index_or_uid,
            target_level=target_level,
            skip_empty_text=skip_empty_text,
            include_heading_lines=include_heading_lines,
        )

    def get_section_markdown(
        self,
        doc_id: str,
        index_or_uid: Union[int, str],
        target_level: int
    ) -> Optional[str]:
        return self.get_book(doc_id).get_section_markdown(
            index_or_uid=index_or_uid,
            target_level=target_level
        )

    def print_forest(self, max_level: Optional[int] = None) -> None:
        for doc_id, book in self.books.items():
            print(book.tree_as_text(max_level=max_level))
            print()

    # ---------- LLM 调用 ----------

    def _ensure_client(self) -> None:
        if self._injected_openai_client is not None:
            self._client_local.client = self._injected_openai_client
            return
        if getattr(self._client_local, "client", None) is None:
            if not self.api_key:
                raise RuntimeError(
                    "未提供 API Key。请在初始化 MedDocAgent 时传入 api_key，或设置环境变量 OPENAI_API_KEY。"
                )
            self._client_local.client = openai.OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
            )

    def _chat(
        self,
        messages: List[Dict[str, str]],
        step: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        self._ensure_client()
        chat = self._client_local.client.chat.completions.create(
            model=self.model,
            messages=messages
        )
        if self.token_tracker:
            self.token_tracker.record(
                step=step or "med_doc_agent.chat",
                response=chat,
                metadata=metadata,
            )
        content = chat.choices[0].message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = []
            for x in content:
                if isinstance(x, dict):
                    texts.append(str(x.get("text", "")))
                else:
                    texts.append(str(x))
            return "".join(texts)
        return str(content)

    def _normalize_llm_summary_payload(
        self,
        payload: Dict[str, Any],
        fallback_title: str = ""
    ) -> Dict[str, Any]:
        summary = str(payload.get("summary", "")).strip()

        raw_keywords = payload.get("keywords", [])
        if not isinstance(raw_keywords, list):
            raw_keywords = [str(raw_keywords)]

        keywords = _dedup_keep_order([str(x).strip() for x in raw_keywords if str(x).strip()])

        if fallback_title and fallback_title not in keywords and len(keywords) < 8:
            keywords.append(fallback_title)

        return {
            "summary": summary,
            "keywords": keywords[:8],
        }

    def _summarize_once(
        self,
        section_text: str,
        path_titles: List[str],
        level: int,
        summary_ratio: float = 0.10,
        min_summary_chars: int = 80,
        max_summary_chars: int = 1000,
        summary_source_max_chars: Optional[int] = 12000,
        *,
        chunk_index: Optional[int] = None,
        chunk_total: Optional[int] = None,
        directory_level: Optional[int] = None,
        directory_titles: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        effective_ratio = max(0.01, float(summary_ratio))
        text_len = len(section_text)
        raw_char_limit = int(text_len * effective_ratio)
        if raw_char_limit < int(min_summary_chars):
            return {
                "skipped": True,
                "summary": "",
                "keywords": [],
                "summary_char_limit": raw_char_limit,
            }

        summary_char_limit = _estimate_summary_char_limit(
            text_len=text_len,
            ratio=summary_ratio,
            min_chars=min_summary_chars,
            max_chars=max_summary_chars
        )

        prompt_source_text = section_text
        if summary_source_max_chars and summary_source_max_chars > 0 and len(section_text) > summary_source_max_chars:
            prompt_source_text = section_text[:summary_source_max_chars]

        chunk_hint = ""
        if chunk_index is not None and chunk_total is not None and chunk_total > 1:
            chunk_hint = (
                f"\n当前为分段摘要：第 {chunk_index}/{chunk_total} 段；请只概括**本段**正文"
                f"（同一章节其它段落另有摘要，请勿假设你已看到全书）。"
            )

        dir_block = ""
        dl = directory_level
        if dl is not None:
            dtitles = directory_titles or []
            if dtitles:
                lines = "\n".join(f"- {t}" for t in dtitles)
                dir_block = (
                    f"\n本段结构目录（text_level={dl} 子标题，仅列出落在你本段正文范围内的标题）：\n{lines}\n"
                )
            else:
                dir_block = (
                    f"\n本段结构目录（text_level={dl}）：本段内未出现该级子标题。\n"
                )

        prompt = f"""
你是一个医学文档整理助手。
你的任务是：仅根据提供的原文，不要补充外部知识，为某个章节生成一个简要摘要和关键词。

要求：
1. 摘要尽量自然、清晰，长度不超过 {summary_char_limit} 个中文字符。
2. 给出 6 个关键词，尽量贴近原文术语。输出的关键词里面加入本段的标题。
3. 输出严格 JSON，不要输出任何额外解释。
{chunk_hint}

输出格式：
{{
  "summary": "中文摘要",
  "keywords": ["1", "2", "3", "4", "5", "6"]
}}

章节路径：{" > ".join(path_titles) if path_titles else "未知路径"}
章节级别：Level {level}
{dir_block}
原文：
{prompt_source_text}
""".strip()

        messages = [
            {
                "role": "system",
                "content": "你是一个严格依据原文进行简要总结的医学文档助手，只输出 JSON。"
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        meta = {
            "level": level,
            "path": " > ".join(path_titles) if path_titles else "",
            "source_chars": len(prompt_source_text),
        }
        if chunk_index is not None:
            meta["chunk_index"] = chunk_index
        if chunk_total is not None:
            meta["chunk_total"] = chunk_total

        raw = self._chat(
            messages,
            step="preprocess.generate_summary",
            metadata=meta,
        )
        payload = _safe_json_loads(raw)
        result = self._normalize_llm_summary_payload(
            payload,
            fallback_title=path_titles[-1] if path_titles else ""
        )
        result["summary_char_limit"] = summary_char_limit
        return result

    # ---------- Summary 任务状态 ----------

    def get_summary_task_status(
        self,
        doc_ids: Optional[List[str]] = None,
        levels: Tuple[int, ...] = (1, 2, 3)
    ) -> Dict[str, Any]:
        target_doc_ids = doc_ids or list(self.books.keys())

        total_sections = 0
        completed_sections = 0
        pending_items = []

        for doc_id in target_doc_ids:
            book = self.get_book(doc_id)
            section_uids = book.iter_section_uids(levels=list(levels))

            for heading_uid in section_uids:
                total_sections += 1
                item = book.get_item_ref(heading_uid)
                if _nonempty_text(item.get("summary")):
                    completed_sections += 1
                else:
                    sec = book.get_section(heading_uid)
                    pending_items.append({
                        "doc_id": doc_id,
                        "heading_uid": heading_uid,
                        "title": sec.title,
                        "level": sec.level,
                        "heading_pos": sec.heading_pos,
                    })

        return {
            "doc_ids": target_doc_ids,
            "levels": list(levels),
            "total_sections": total_sections,
            "completed_sections": completed_sections,
            "pending_sections": total_sections - completed_sections,
            "pending_items": pending_items,
        }

    # ---------- Summary 生成 ----------

    def _build_summary_entry(
        self,
        book: DocumentBook,
        heading_uid: str,
        context: Dict[str, Any],
        summary_payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        sec = book.get_section(heading_uid)
        path_titles = [x["title"] for x in context.get("path", [])]

        entry = {
            "summary_id": f"{book.doc_id}:{heading_uid}:summary",
            "doc_id": book.doc_id,
            "heading_uid": heading_uid,
            "heading_pos": sec.heading_pos,
            "level": sec.level,
            "title": sec.title,
            "path_titles": path_titles,
            "summary": summary_payload.get("summary", ""),
            "keywords": summary_payload.get("keywords", []),
            "page_span": context.get("page_span", []),
            "start_pos": context.get("start_pos"),
            "end_pos": context.get("end_pos"),
            "content_char_len": len(context.get("text", "")),
            "summary_char_limit": summary_payload.get("summary_char_limit"),
        }
        if summary_payload.get("chunk_count") is not None:
            entry["chunk_count"] = summary_payload["chunk_count"]
        if summary_payload.get("max_summary_chunk") is not None:
            entry["max_summary_chunk"] = summary_payload["max_summary_chunk"]
        if summary_payload.get("summary_directory_child_level") is not None:
            entry["summary_directory_child_level"] = summary_payload[
                "summary_directory_child_level"
            ]
        return entry

    def dry_run_summary_chunks(
        self,
        doc_ids: Optional[List[str]] = None,
        levels: Tuple[int, ...] = (1, 2, 3),
        max_summary_chunk: int = 4000,
        summary_ratio: float = 0.10,
        min_summary_chars: int = 80,
    ) -> Dict[str, Any]:
        """
        仅按与 generate_summaries 相同的规则计算切段与「深一级」子标题目录，不调用 LLM。
        用于校验 max_summary_chunk / summary_levels 下的切块规模。
        """
        target_doc_ids = doc_ids or list(self.books.keys())
        mchunk = _safe_int(max_summary_chunk) if max_summary_chunk is not None else 0
        if mchunk is None:
            mchunk = 0

        sections_out: List[Dict[str, Any]] = []
        total_chunks = 0
        multi_chunk_sections = 0

        for doc_id in target_doc_ids:
            book = self.get_book(doc_id)
            for heading_uid in book.iter_section_uids(levels=list(levels)):
                heading_item = book.get_item_ref(heading_uid)
                level = _safe_int(heading_item.get("text_level"))
                if level is None:
                    continue

                context = book.get_context(heading_uid, target_level=level)
                if not context:
                    continue

                items = context.get("items") or []
                child_level = int(level) + 1
                section_text, offsets = _child_heading_offsets_from_context_items(
                    items, child_level
                )
                if not section_text.strip():
                    continue

                clen = len(section_text)
                if mchunk > 0 and clen > mchunk:
                    chunks = _split_text_into_summary_chunks(section_text, mchunk)
                else:
                    chunks = [section_text]

                if len(chunks) > 1:
                    multi_chunk_sections += 1

                path_titles = [x["title"] for x in context.get("path", [])]
                sec = book.get_section(heading_uid)

                chunk_rows: List[Dict[str, Any]] = []
                pos = 0
                eff_ratio = max(0.01, float(summary_ratio))
                for i, ch in enumerate(chunks):
                    cs, ce = pos, pos + len(ch)
                    pos = ce
                    dir_titles = _directory_titles_in_chunk(offsets, cs, ce)
                    tlen = len(ch)
                    raw_limit = int(tlen * eff_ratio)
                    would_skip = raw_limit < int(min_summary_chars)
                    chunk_rows.append({
                        "chunk_index": i + 1,
                        "char_start": cs,
                        "char_end": ce,
                        "char_len": tlen,
                        "directory_child_level": child_level,
                        "directory_titles": dir_titles,
                        "would_skip_min_ratio": would_skip,
                    })

                total_chunks += len(chunks)
                sections_out.append({
                    "doc_id": doc_id,
                    "heading_uid": heading_uid,
                    "heading_pos": sec.heading_pos,
                    "title": sec.title,
                    "level": level,
                    "path_titles": path_titles,
                    "content_char_len": clen,
                    "chunk_count": len(chunks),
                    "max_summary_chunk": mchunk if mchunk > 0 else None,
                    "chunks": chunk_rows,
                })

        return {
            "doc_ids": target_doc_ids,
            "summary_levels": list(levels),
            "max_summary_chunk": mchunk,
            "summary_ratio": summary_ratio,
            "min_summary_chars": min_summary_chars,
            "sections": sections_out,
            "stats": {
                "total_sections": len(sections_out),
                "total_chunks": total_chunks,
                "sections_with_multiple_chunks": multi_chunk_sections,
            },
        }

    def generate_summaries(
        self,
        doc_ids: Optional[List[str]] = None,
        levels: Tuple[int, ...] = (1, 2, 3),
        overwrite: bool = False,
        max_generate: Optional[int] = None,
        summary_ratio: float = 0.10,
        min_summary_chars: int = 80,
        max_summary_chars: int = 1000,
        summary_source_max_chars: Optional[int] = 12000,
        max_summary_chunk: int = 4000,
        sleep_seconds: float = 0.0,
        concurrency: int = 1,
        summary_db_path: Optional[Union[str, Path]] = None,
        processed_docs_dir: Optional[Union[str, Path]] = None,
        autosave_every: int = 1,
        autosave_on_error: bool = True,
        show_progress: bool = True,
        stop_on_error: bool = False,
    ) -> List[Dict[str, Any]]:
        results = []
        target_doc_ids = doc_ids or list(self.books.keys())
        max_generate_int = _safe_int(max_generate) if max_generate is not None else None
        if max_generate_int is not None and max_generate_int <= 0:
            max_generate_int = 0

        if summary_db_path:
            summary_db_path = Path(summary_db_path)
            if summary_db_path.exists():
                try:
                    self.load_summary_db(summary_db_path)
                except Exception as e:
                    print(f"[WARN] load_summary_db failed: {e}")

        status_before = self.get_summary_task_status(
            doc_ids=target_doc_ids,
            levels=levels
        )

        total_sections = status_before["total_sections"]
        completed_sections = status_before["completed_sections"]
        pending_sections = status_before["pending_sections"]

        if show_progress:
            print(
                f"[Summary Task] docs={len(target_doc_ids)} "
                f"total={total_sections} completed={completed_sections} "
                f"pending={pending_sections} overwrite={overwrite}"
            )

        progress = CLIProgress(total_sections, prefix="Summaries", width=32)
        progress.set(completed_sections if not overwrite else 0)

        processed_new_count = 0
        concurrency = max(1, _safe_int(concurrency) or 1)
        lock = threading.Lock()

        def _save_checkpoint() -> None:
            if summary_db_path:
                self.save_summary_db(summary_db_path)
            if processed_docs_dir:
                self.save_processed_documents(processed_docs_dir)

        # Build an execution plan first so we can run concurrently.
        jobs: List[Tuple[str, str]] = []
        for doc_id in target_doc_ids:
            book = self.get_book(doc_id)
            for heading_uid in book.iter_section_uids(levels=list(levels)):
                jobs.append((doc_id, heading_uid))

        def _process_one(job: Tuple[str, str]) -> Tuple[str, str, str, Optional[Dict[str, Any]], Optional[Exception]]:
            doc_id, heading_uid = job
            book = self.get_book(doc_id)
            heading_item = book.get_item_ref(heading_uid)
            level = _safe_int(heading_item.get("text_level"))
            if level is None:
                return (doc_id, heading_uid, "skip_invalid_level", None, None)

            existing_summary = _nonempty_text(heading_item.get("summary"))
            key = (doc_id, heading_uid)

            if existing_summary and not overwrite:
                # Ensure summary_db has an entry even for existing summaries.
                if key not in self.summary_db_map:
                    context = book.get_context(heading_uid, target_level=level)
                    if context:
                        summary_payload = {
                            "summary": existing_summary,
                            "keywords": heading_item.get("summary_meta", {}).get("keywords", []),
                            "summary_char_limit": heading_item.get("summary_meta", {}).get("summary_char_limit"),
                        }
                        entry = self._build_summary_entry(book, heading_uid, context, summary_payload)
                        return (doc_id, heading_uid, "existing", entry, None)
                return (doc_id, heading_uid, "existing", None, None)

            try:
                context = book.get_context(heading_uid, target_level=level)
                if not context:
                    return (doc_id, heading_uid, "skip_no_context", None, None)

                items = context.get("items") or []
                # 目录：比本节标题深一级（text_level = level + 1）的子标题，落在各切段范围内
                child_level = int(level) + 1
                section_text, offsets = _child_heading_offsets_from_context_items(
                    items, child_level
                )
                if not section_text.strip():
                    return (doc_id, heading_uid, "skip_empty", None, None)

                mchunk = _safe_int(max_summary_chunk) if max_summary_chunk is not None else 0
                if mchunk is None:
                    mchunk = 0
                if mchunk > 0 and len(section_text) > mchunk:
                    chunks = _split_text_into_summary_chunks(section_text, mchunk)
                else:
                    chunks = [section_text]

                # 多段时每段不再套用全文级的 source 截断（避免吞掉段外后又吞段内）
                per_chunk_source_cap: Optional[int]
                if len(chunks) > 1:
                    per_chunk_source_cap = None
                else:
                    per_chunk_source_cap = summary_source_max_chars

                path_titles = [x["title"] for x in context["path"]]
                chunk_payloads: List[Dict[str, Any]] = []
                pos = 0
                for i, ch in enumerate(chunks):
                    cs, ce = pos, pos + len(ch)
                    pos = ce
                    dir_titles = _directory_titles_in_chunk(offsets, cs, ce)
                    ci = i + 1
                    ct = len(chunks)
                    cp = self._summarize_once(
                        section_text=ch,
                        path_titles=path_titles,
                        level=level,
                        summary_ratio=summary_ratio,
                        min_summary_chars=min_summary_chars,
                        max_summary_chars=max_summary_chars,
                        summary_source_max_chars=per_chunk_source_cap,
                        chunk_index=ci if ct > 1 else None,
                        chunk_total=ct if ct > 1 else None,
                        directory_level=child_level,
                        directory_titles=dir_titles,
                    )
                    chunk_payloads.append(cp)

                ok_parts: List[Tuple[int, str]] = []
                merged_kw_raw: List[str] = []
                for i, cp in enumerate(chunk_payloads):
                    if cp.get("skipped"):
                        continue
                    t = str(cp.get("summary", "")).strip()
                    if t:
                        ok_parts.append((i + 1, t))
                    merged_kw_raw.extend(cp.get("keywords") or [])

                if not ok_parts:
                    if existing_summary:
                        summary_payload_for_entry = {
                            "summary": existing_summary,
                            "keywords": heading_item.get("summary_meta", {}).get("keywords", []),
                            "summary_char_limit": heading_item.get("summary_meta", {}).get("summary_char_limit"),
                        }
                        entry = self._build_summary_entry(book, heading_uid, context, summary_payload_for_entry)
                        return (doc_id, heading_uid, "skip_too_short_existing", entry, None)
                    return (doc_id, heading_uid, "skip_too_short", None, None)

                if len(ok_parts) == 1:
                    merged_summary = ok_parts[0][1]
                else:
                    merged_summary = "\n\n".join(
                        f"【第{idx}/{len(chunks)}段】{txt}"
                        for idx, txt in ok_parts
                    )

                merged_keywords = _dedup_keep_order([str(x).strip() for x in merged_kw_raw if str(x).strip()])[:8]
                overall_limit = _estimate_summary_char_limit(
                    text_len=len(section_text),
                    ratio=summary_ratio,
                    min_chars=min_summary_chars,
                    max_chars=max_summary_chars,
                )

                summary_payload = {
                    "summary": merged_summary,
                    "keywords": merged_keywords,
                    "summary_char_limit": overall_limit,
                    "chunk_count": len(chunks),
                    "max_summary_chunk": mchunk if mchunk > 0 else None,
                    "summary_directory_child_level": child_level,
                }

                entry = self._build_summary_entry(book, heading_uid, context, summary_payload)
                entry["_summary_payload"] = summary_payload
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)
                return (doc_id, heading_uid, "ok", entry, None)
            except Exception as e:
                return (doc_id, heading_uid, "error", None, e)

        def _commit_result(doc_id: str, heading_uid: str, status: str, entry: Optional[Dict[str, Any]], err: Optional[Exception]) -> None:
            nonlocal processed_new_count
            book = self.get_book(doc_id)
            heading_item = book.get_item_ref(heading_uid)
            level = _safe_int(heading_item.get("text_level"))

            key = (doc_id, heading_uid)
            title_short = ""
            try:
                title_short = book.get_section(heading_uid).title[:20]
            except Exception:
                title_short = heading_uid[:20]

            if status in {"ok"} and entry:
                summary_payload = entry.pop("_summary_payload", {})
                heading_item["summary"] = summary_payload.get("summary", "")
                heading_item["summary_meta"] = {
                    "keywords": summary_payload.get("keywords", []),
                    "generated_by": self.model,
                    "generated_at": int(time.time()),
                    "summary_char_limit": summary_payload.get("summary_char_limit"),
                    "chunk_count": summary_payload.get("chunk_count"),
                    "max_summary_chunk": summary_payload.get("max_summary_chunk"),
                    "summary_directory_child_level": summary_payload.get(
                        "summary_directory_child_level"
                    ),
                }
                self.summary_db_map[key] = entry
                results.append(entry)
                processed_new_count += 1
                if autosave_every > 0 and processed_new_count % autosave_every == 0:
                    _save_checkpoint()
                if show_progress:
                    progress.update(extra=f"ok | {doc_id} | L{level if level is not None else '-'} | {title_short}")
                return

            if status in {"existing", "skip_too_short_existing"} and entry:
                self.summary_db_map[key] = entry
                if show_progress:
                    progress.update(extra=f"{status} | {doc_id} | L{level if level is not None else '-'} | {title_short}")
                return

            if status.startswith("skip_"):
                if show_progress:
                    extra = status.replace("skip_", "skip ")
                    progress.update(extra=f"{extra} | {doc_id} | L{level if level is not None else '-'} | {title_short}")
                return

            if status == "error":
                print(f"\n[ERROR] summary failed: doc_id={doc_id}, heading_uid={heading_uid}, error={err}")
                if autosave_on_error:
                    try:
                        _save_checkpoint()
                    except Exception as save_err:
                        print(f"[WARN] autosave_on_error failed: {save_err}")
                if stop_on_error:
                    _save_checkpoint()
                    raise err  # type: ignore[misc]
                if show_progress:
                    progress.update(extra=f"error | {doc_id}")
                return

        # Execute
        if concurrency <= 1:
            for job in jobs:
                if max_generate_int is not None and len(results) >= max_generate_int:
                    _save_checkpoint()
                    if show_progress:
                        print(f"[Summary Early Stop] max_generate={max_generate_int} reached.")
                    return results
                doc_id, heading_uid, status, entry, err = _process_one(job)
                _commit_result(doc_id, heading_uid, status, entry, err)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                future_to_job = {}
                # Submit all, but honor max_generate by stopping commits once reached.
                for job in jobs:
                    future_to_job[ex.submit(_process_one, job)] = job

                for fut in concurrent.futures.as_completed(future_to_job):
                    doc_id, heading_uid = future_to_job[fut]
                    try:
                        doc_id, heading_uid, status, entry, err = fut.result()
                    except Exception as e:
                        doc_id, heading_uid, status, entry, err = doc_id, heading_uid, "error", None, e

                    with lock:
                        if max_generate_int is not None and len(results) >= max_generate_int:
                            continue
                        _commit_result(doc_id, heading_uid, status, entry, err)

        _save_checkpoint()

        if show_progress:
            status_after = self.get_summary_task_status(
                doc_ids=target_doc_ids,
                levels=levels
            )
            print(
                f"[Summary Done] total={status_after['total_sections']} "
                f"completed={status_after['completed_sections']} "
                f"pending={status_after['pending_sections']} "
                f"newly_generated={len(results)}"
            )

        return results

    # ---------- Summary DB ----------

    @property
    def summary_db(self) -> List[Dict[str, Any]]:
        values = list(self.summary_db_map.values())
        values.sort(key=lambda x: (x["doc_id"], x.get("heading_pos", 0)))
        return values

    def save_summary_db(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.summary_db, f, ensure_ascii=False, indent=2)

    def _apply_entry_to_book_item(
        self,
        doc_id: str,
        entry: Dict[str, Any],
    ) -> None:
        heading_uid = entry["heading_uid"]
        if doc_id not in self.books or heading_uid not in self.books[doc_id].item_by_uid:
            return
        item = self.books[doc_id].item_by_uid[heading_uid]
        item["summary"] = entry.get("summary", "")
        meta = {
            "keywords": entry.get("keywords", []),
            "summary_char_limit": entry.get("summary_char_limit"),
        }
        if entry.get("chunk_count") is not None:
            meta["chunk_count"] = entry["chunk_count"]
        if entry.get("max_summary_chunk") is not None:
            meta["max_summary_chunk"] = entry["max_summary_chunk"]
        if entry.get("summary_directory_child_level") is not None:
            meta["summary_directory_child_level"] = entry["summary_directory_child_level"]
        item["summary_meta"] = meta

    def reapply_all_summaries_to_books(self) -> None:
        """将 `summary_db_map` 中摘要写回已加载的 DocumentBook 条目（在延后加载 processed 后调用）。"""
        for entry in self.summary_db_map.values():
            self._apply_entry_to_book_item(entry["doc_id"], entry)

    def _ingest_summary_data(
        self,
        data: List[Dict[str, Any]],
        source_subject: Optional[str] = None,
    ) -> None:
        if not isinstance(data, list):
            raise ValueError("summary_db 数据必须是 list")

        for entry in data:
            if not isinstance(entry, dict):
                continue
            e = entry
            if source_subject and "source_subject" not in e:
                e = {**e, "source_subject": source_subject}
            doc_id = e["doc_id"]
            heading_uid = e["heading_uid"]
            self.summary_db_map[(doc_id, heading_uid)] = e
            self._apply_entry_to_book_item(doc_id, e)

    def load_summary_db(self, path: Union[str, Path]) -> None:
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._ingest_summary_data(data)

    def load_summary_data_root(
        self,
        data_root: Union[str, Path],
        require_at_least_one_summary: bool = True,
    ) -> Dict[str, Any]:
        """
        合并多本教材的 `summary_db.json`（如 summarydata/内科学、外科学/... 各一），
        并自动为 summary 条目中出现的 `doc_id` 加载 `processed_docs` 下对应 JSON，以支持跨书关键词检索与正文展开。
        已存在于 `self.books` 的 `doc_id` 不会重复加载（可与当前合成用 `--input-processed-json` 先装一本）。
        """
        subject_paths, doc_id_to_json = scan_summarydata_root(data_root)
        if require_at_least_one_summary and not subject_paths:
            root = Path(data_root)
            raise FileNotFoundError(
                f"在 {root} 下各子目录中未找到任何 summary_db.json，"
                "请确认路径为如 .../summarydata 且子目录内含有 summary_db.json"
            )

        for _subject, sp in subject_paths:
            with open(sp, "r", encoding="utf-8") as f:
                part = json.load(f)
            if not isinstance(part, list):
                raise ValueError(f"summary_db 文件必须是 list: {sp}")
            self._ingest_summary_data(part, source_subject=_subject)

        need_doc_ids = {e["doc_id"] for e in self.summary_db_map.values()}
        loaded: List[str] = []
        missing: List[str] = []

        for did in sorted(need_doc_ids):
            if did in self.books:
                continue
            p = doc_id_to_json.get(did) or doc_id_to_json.get(_safe_filename(did))
            if not p or not Path(p).is_file():
                missing.append(did)
                print(
                    f"[WARN] summary 中出现 doc_id={did!r}，"
                    f"但无法在 summarydata 下找到 processed_docs 对应 .processed.json，"
                    f"该条命中时仅能返回 summary 无正文"
                )
                continue
            self.add_document_from_file(p, doc_id=did)
            loaded.append(did)

        self.reapply_all_summaries_to_books()

        return {
            "data_root": str(Path(data_root).resolve()),
            "summary_files_merged": len(subject_paths),
            "unique_doc_ids_in_map": len(need_doc_ids),
            "auto_loaded_books": loaded,
            "missing_processed_for_doc_ids": missing,
        }

    def rebuild_summary_db_from_books(self) -> None:
        self.summary_db_map = {}
        for doc_id, book in self.books.items():
            for heading_uid in book.iter_section_uids():
                item = book.get_item_ref(heading_uid)
                level = _safe_int(item.get("text_level"))
                if level is None:
                    continue
                if not _nonempty_text(item.get("summary")):
                    continue

                context = book.get_context(heading_uid, target_level=level)
                if not context:
                    continue

                sm = item.get("summary_meta") or {}
                payload = {
                    "summary": item.get("summary", ""),
                    "keywords": sm.get("keywords", []),
                    "summary_char_limit": sm.get("summary_char_limit"),
                    "chunk_count": sm.get("chunk_count"),
                    "max_summary_chunk": sm.get("max_summary_chunk"),
                    "summary_directory_child_level": sm.get("summary_directory_child_level"),
                }
                entry = self._build_summary_entry(book, heading_uid, context, payload)
                self.summary_db_map[(doc_id, heading_uid)] = entry

    # ---------- 检索 ----------

    def _score_summary_entry(
        self,
        entry: Dict[str, Any],
        keywords: List[str]
    ) -> Tuple[float, Dict[str, Any]]:
        title = entry.get("title", "")
        summary = entry.get("summary", "")
        path_titles = " ".join(entry.get("path_titles", []))
        gen_keywords = " ".join(entry.get("keywords", []))

        fields = {
            "title": (title, 4.0),
            "summary": (summary, 2.5),
            "path": (path_titles, 3.0),
            "keywords": (gen_keywords, 5.0),
        }

        matched_keywords = []
        detail = {}
        raw_score = 0.0
        norm_kw_count = 0
        core_matched_count = 0
        field_count_cap = 2  # Prevent repeated keyword stacking in one field from dominating.

        for idx, kw in enumerate(keywords):
            nkw = _normalize_text(kw)
            if not nkw:
                continue
            norm_kw_count += 1

            kw_hit = False
            kw_score = 0.0
            kw_importance = 1.2 if idx < 2 else 1.0  # Core keywords (first 2) are more important.

            for field_name, (field_text, weight) in fields.items():
                nfield = _normalize_text(field_text)
                if nkw and nkw in nfield:
                    count = min(nfield.count(nkw), field_count_cap)
                    cur = count * weight
                    kw_score += cur
                    detail[field_name] = detail.get(field_name, 0.0) + cur
                    kw_hit = True

            if kw_hit:
                matched_keywords.append(kw)
                if idx < 2:
                    core_matched_count += 1
                raw_score += kw_score * kw_importance

        matched_keyword_count = len(matched_keywords)
        coverage_ratio = (matched_keyword_count / norm_kw_count) if norm_kw_count > 0 else 0.0
        # Penalize one-keyword hits and reward broad relevance across query terms.
        final_score = raw_score * (coverage_ratio ** 2)

        return final_score, {
            "matched_keywords": matched_keywords,
            "field_score_detail": detail,
            "raw_score": raw_score,
            "final_score": final_score,
            "matched_keyword_count": matched_keyword_count,
            "coverage_ratio": coverage_ratio,
            "core_matched_count": core_matched_count,
            "total_keywords": norm_kw_count,
        }

    def search_by_keywords(
        self,
        keywords: Union[str, List[str]],
        top_k: int = 5,
        doc_ids: Optional[List[str]] = None,
        context_level: Optional[int] = None,
        min_score: float = 1.0
    ) -> Dict[str, Any]:
        if isinstance(keywords, str):
            kw_list = [x.strip() for x in re.split(r"[，,；;\s]+", keywords) if x.strip()]
        else:
            kw_list = [str(x).strip() for x in keywords if str(x).strip()]

        kw_list = _dedup_keep_order(kw_list)

        if not self.summary_db_map:
            self.rebuild_summary_db_from_books()

        if not kw_list:
            result = {
                "query_keywords": [],
                "results": [],
                "message": "No valid keywords."
            }
            self.info_base.append(result)
            return result

        allowed_docs = set(doc_ids) if doc_ids else None

        scored = []
        for entry in self.summary_db:
            if allowed_docs and entry["doc_id"] not in allowed_docs:
                continue
            final_score, score_detail = self._score_summary_entry(entry, kw_list)
            if final_score >= min_score:
                scored.append((final_score, score_detail, entry))

        scored.sort(
            key=lambda x: (
                -int(x[1].get("matched_keyword_count", 0)),
                -float(x[1].get("coverage_ratio", 0.0)),
                -float(x[1].get("raw_score", 0.0)),
                x[2]["doc_id"],
                x[2].get("heading_pos", 0),
            )
        )

        top_k = max(1, int(top_k))
        single_match_quota = max(1, top_k // 2)  # top_k=5 -> 2
        multi_match_target = max(1, top_k - single_match_quota)  # top_k=5 -> 3

        multi_hits = [x for x in scored if int(x[1].get("matched_keyword_count", 0)) >= 2]
        single_hits = [x for x in scored if int(x[1].get("matched_keyword_count", 0)) == 1]

        selected: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
        selected.extend(multi_hits[:multi_match_target])

        if len(selected) < top_k:
            for item in multi_hits[multi_match_target:]:
                if len(selected) >= top_k:
                    break
                selected.append(item)

        if len(selected) < top_k:
            singles_used = 0
            for item in single_hits:
                if len(selected) >= top_k or singles_used >= single_match_quota:
                    break
                selected.append(item)
                singles_used += 1

        # Backfill: if multi-hit candidates are scarce, allow extra single-hit entries.
        if len(selected) < top_k:
            used_ids = {(x[2]["doc_id"], x[2].get("heading_uid")) for x in selected}
            for item in single_hits:
                key = (item[2]["doc_id"], item[2].get("heading_uid"))
                if key in used_ids:
                    continue
                selected.append(item)
                used_ids.add(key)
                if len(selected) >= top_k:
                    break

        scored = selected[:top_k]

        results = []
        for rank, (score, score_detail, entry) in enumerate(scored, start=1):
            e_doc = entry["doc_id"]
            book = None
            if e_doc in self.books:
                book = self.get_book(e_doc)
            else:
                print(
                    f"[WARN] search_by_keywords: 未加载 doc_id={e_doc!r} 的 DocumentBook，"
                    f"节 {entry.get('heading_uid')} 无正文，仅返回 summary"
                )

            used_level = context_level if context_level is not None else entry["level"]
            markdown_content: Optional[str] = None
            if book is not None:
                markdown_content = book.get_section_markdown(
                    entry["heading_uid"],
                    target_level=used_level
                )
                if markdown_content is None and used_level != entry["level"]:
                    used_level = entry["level"]
                    markdown_content = book.get_section_markdown(
                        entry["heading_uid"],
                        target_level=used_level
                    )

            results.append({
                "rank": rank,
                "score": round(score, 4),
                "raw_score": round(float(score_detail.get("raw_score", 0.0)), 4),
                "coverage_ratio": round(float(score_detail.get("coverage_ratio", 0.0)), 4),
                "matched_keyword_count": int(score_detail.get("matched_keyword_count", 0)),
                "doc_id": e_doc,
                "source_subject": entry.get("source_subject", ""),
                "title": entry["title"],
                "level": entry["level"],
                "retrieved_context_level": used_level,
                "path_titles": entry.get("path_titles", []),
                "page_span": entry.get("page_span", []),
                "matched_keywords": score_detail.get("matched_keywords", []),
                "summary": entry.get("summary", ""),
                "short_summary": entry.get("short_summary", ""),
                "content": markdown_content or ""
            })

        result = {
            "query_keywords": kw_list,
            "results": results,
            "created_at": int(time.time())
        }

        self.info_base.append(result)
        return result

    # ---------- 保存 ----------

    def save_processed_documents(self, output_dir: Union[str, Path]) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for doc_id, book in self.books.items():
            filename = _safe_filename(doc_id) + ".processed.json"
            book.save_processed_items(output_dir / filename)

    def save_info_base(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.info_base, f, ensure_ascii=False, indent=2)
