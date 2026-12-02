from __future__ import annotations

import bisect
import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union


def _safe_int(x: Any) -> Optional[int]:
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _nonempty_text(text: Any) -> str:
    return str(text or "").strip()


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").lower())


def filter_section_uids_for_full_subtree_root_level(
    book: "DocumentBook",
    section_uids: List[str],
    user_levels: Optional[List[int]],
) -> List[str]:
    """
    取「最浅层」标题 UID（在 user_levels 展开后取 min level；user_levels 为 None 时取
    当前 *section_uids* 中出现的最小 text_level），用于 *full_subtree* 正文的粗粒度
    划分：每节用 :meth:`DocumentBook.get_context` 含整子树，避免与更深层标题重复同一段。
    """
    if not section_uids:
        return []
    if user_levels is None:
        min_lv = min(book.sections_by_uid[u].level for u in section_uids)
    else:
        min_lv = min(_expand_levels_for_question_coverage([int(x) for x in user_levels]))
    return [u for u in section_uids if book.sections_by_uid[u].level == min_lv]


def _expand_levels_for_question_coverage(levels: List[int]) -> Set[int]:
    """
    当用户只给一个级别 L（例如仅 4）时，自动并入 L-1，避免「只有更浅标题下正文、没有 L 子标题」的语料被漏掉。
    若用户显式列出多个级别，则不再自动扩展，以免引入未请求的更浅标题 chunk。
    """
    s = {int(x) for x in levels}
    if len(s) == 1:
        lone = next(iter(s))
        if lone > 1:
            s.add(lone - 1)
    return s


@dataclass
class SectionNode:
    uid: str
    heading_pos: int
    level: int
    title: str
    parent_uid: Optional[str] = None
    children_uids: List[str] = field(default_factory=list)
    start_pos: int = 0
    end_pos: int = 0
    page_start: Optional[int] = None
    page_end: Optional[int] = None


class DocumentBook:
    """
    单本书 / 单个文档。
    输入：MinerU 导出的扁平 JSON 列表
    输出：带索引、带路径、带 section tree 的文档对象
    """

    def __init__(self, doc_id: str, items: List[Dict[str, Any]]):
        self.doc_id = doc_id
        self.items: List[Dict[str, Any]] = copy.deepcopy(items)

        self.item_by_uid: Dict[str, Dict[str, Any]] = {}
        self.sections_by_uid: Dict[str, SectionNode] = {}
        self.root_section_uids: List[str] = []
        self.heading_uids_by_level: Dict[int, List[str]] = {}

        self._initialize_items()
        self._sorted_heading_positions: List[int] = []
        self._build_sections()
        self._annotate_heading_paths()

    def _initialize_items(self) -> None:
        for pos, item in enumerate(self.items):
            item["doc_id"] = self.doc_id
            item["pos"] = pos
            item["uid"] = f"{self.doc_id}:item:{pos:08d}"
            item["index"] = item["uid"]
            item.setdefault("summary", None)
            item.setdefault("summary_meta", {})
            item.setdefault("heading_path", {})

            lvl = _safe_int(item.get("text_level"))
            if lvl is not None:
                item["text_level"] = lvl

            self.item_by_uid[item["uid"]] = item

    def _build_sections(self) -> None:
        stack: List[str] = []

        for pos, item in enumerate(self.items):
            level = _safe_int(item.get("text_level"))
            if level is None:
                continue

            uid = item["uid"]
            title = _nonempty_text(item.get("text"))

            while stack:
                top_uid = stack[-1]
                top_sec = self.sections_by_uid[top_uid]
                if top_sec.level >= level:
                    popped_uid = stack.pop()
                    self.sections_by_uid[popped_uid].end_pos = pos - 1
                else:
                    break

            parent_uid = stack[-1] if stack else None
            sec = SectionNode(
                uid=uid,
                heading_pos=pos,
                level=level,
                title=title,
                parent_uid=parent_uid,
                start_pos=pos,
                end_pos=len(self.items) - 1,
                page_start=item.get("page_idx"),
                page_end=item.get("page_idx"),
            )
            self.sections_by_uid[uid] = sec

            if parent_uid:
                self.sections_by_uid[parent_uid].children_uids.append(uid)
            else:
                self.root_section_uids.append(uid)

            self.heading_uids_by_level.setdefault(level, []).append(uid)
            stack.append(uid)

        while stack:
            popped_uid = stack.pop()
            self.sections_by_uid[popped_uid].end_pos = len(self.items) - 1

        for sec in self.sections_by_uid.values():
            page_list = []
            for i in range(sec.start_pos, sec.end_pos + 1):
                page = self.items[i].get("page_idx")
                if page is not None:
                    page_list.append(page)
            if page_list:
                sec.page_start = min(page_list)
                sec.page_end = max(page_list)

        self._sorted_heading_positions: List[int] = sorted(
            sec.heading_pos for sec in self.sections_by_uid.values()
        )

    def _annotate_heading_paths(self) -> None:
        current_heads: Dict[int, str] = {}

        for item in self.items:
            level = _safe_int(item.get("text_level"))
            if level is not None:
                current_heads[level] = item["uid"]
                for k in list(current_heads.keys()):
                    if k > level:
                        current_heads.pop(k, None)

            item["heading_path"] = {
                str(k): v for k, v in sorted(current_heads.items(), key=lambda x: x[0])
            }

    def resolve_uid(self, index_or_uid: Union[int, str]) -> str:
        if isinstance(index_or_uid, int):
            if 0 <= index_or_uid < len(self.items):
                return self.items[index_or_uid]["uid"]
            raise KeyError(f"Invalid integer index: {index_or_uid}")

        if isinstance(index_or_uid, str):
            if index_or_uid in self.item_by_uid:
                return index_or_uid
            if index_or_uid.isdigit():
                idx = int(index_or_uid)
                if 0 <= idx < len(self.items):
                    return self.items[idx]["uid"]
            raise KeyError(f"Invalid uid/index: {index_or_uid}")

        raise KeyError(f"Unsupported index type: {type(index_or_uid)}")

    def get_item(self, index_or_uid: Union[int, str]) -> Dict[str, Any]:
        uid = self.resolve_uid(index_or_uid)
        return copy.deepcopy(self.item_by_uid[uid])

    def get_item_ref(self, index_or_uid: Union[int, str]) -> Dict[str, Any]:
        uid = self.resolve_uid(index_or_uid)
        return self.item_by_uid[uid]

    def get_path_list(self, index_or_uid: Union[int, str]) -> List[Dict[str, Any]]:
        uid = self.resolve_uid(index_or_uid)
        item = self.item_by_uid[uid]
        path = []

        for level_str, head_uid in sorted(item.get("heading_path", {}).items(), key=lambda x: int(x[0])):
            head_item = self.item_by_uid.get(head_uid)
            if head_item:
                path.append({
                    "level": int(level_str),
                    "uid": head_uid,
                    "title": _nonempty_text(head_item.get("text"))
                })
        return path

    def get_path_titles(self, index_or_uid: Union[int, str]) -> List[str]:
        return [x["title"] for x in self.get_path_list(index_or_uid)]

    def locate(self, index_or_uid: Union[int, str]) -> Dict[str, Any]:
        uid = self.resolve_uid(index_or_uid)
        item = self.item_by_uid[uid]
        path_map = item.get("heading_path", {})

        level_items = {}
        for lv in [1, 2, 3]:
            head_uid = path_map.get(str(lv))
            level_items[f"level_{lv}"] = copy.deepcopy(self.item_by_uid[head_uid]) if head_uid else None

        return {
            "doc_id": self.doc_id,
            "query_index": uid,
            "item": copy.deepcopy(item),
            "path": self.get_path_list(uid),
            **level_items
        }

    def iter_section_uids(self, levels: Optional[List[int]] = None) -> List[str]:
        uids = list(self.sections_by_uid.keys())
        uids.sort(key=lambda x: self.sections_by_uid[x].heading_pos)

        if levels is None:
            return uids

        level_set = set(levels)
        return [uid for uid in uids if self.sections_by_uid[uid].level in level_set]

    def _immediate_item_end_pos(self, heading_pos: int) -> int:
        """
        紧邻切片：从标题行所在 item 起，直到「文档顺序中下一个任意级别标题行」之前最后一个 item（含）。
        """
        pts = self._sorted_heading_positions
        if not pts:
            return len(self.items) - 1
        idx = bisect.bisect_right(pts, heading_pos)
        if idx < len(pts):
            return pts[idx] - 1
        return len(self.items) - 1

    def iter_section_uids_for_question_chunks(self, levels: Optional[List[int]] = None) -> List[str]:
        """
        用于出题的标题 UID 列表（文档顺序）。

        正文采用「直接从属」切片（见 :meth:`get_immediate_context`），各级别 chunk 在 item 序列上互斥。

        当 ``levels`` 仅含一个整数 L>1 时，会自动并入 L-1，避免只选 L 时漏掉仅出现在更浅标题下的正文；
        若传入多个级别则不再自动扩展。
        """
        uids = list(self.sections_by_uid.keys())
        uids.sort(key=lambda x: self.sections_by_uid[x].heading_pos)
        if levels is None:
            return uids
        allowed = _expand_levels_for_question_coverage(list(levels))
        return [uid for uid in uids if self.sections_by_uid[uid].level in allowed]

    def build_question_chunks(
        self,
        levels: Optional[List[int]] = None,
        max_immediate_chars: int = 2000,
    ) -> List[Dict[str, Any]]:
        """
        将本书按 `levels` 规则展开为与 `generate` 子命令一致的字典列表（长节可拆成多子段）。
        与 :func:`meddox.utils.question_chunk_builder.build_question_chunks_for_book` 相同逻辑。
        """
        from meddox.utils.question_chunk_builder import build_question_chunks_for_book

        uids = self.iter_section_uids_for_question_chunks(levels=levels)
        return build_question_chunks_for_book(self, uids, max_immediate_chars)

    def sample_random_question_chunks(
        self,
        levels: Optional[List[int]] = None,
        n: Optional[int] = None,
        *,
        max_immediate_chars: int = 2000,
        seed: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        在本书中随机抽取用于出题的 chunk 列表：先 :meth:`build_question_chunks` 得全集，
        再对「最终条数」做无放回随机（*n* 为 ``None`` 时等价于全集随机乱序，见
        :func:`meddox.utils.question_chunk_builder.sample_random_question_chunks`）。
        """
        from meddox.utils.question_chunk_builder import sample_random_question_chunks

        all_chunks = self.build_question_chunks(levels=levels, max_immediate_chars=max_immediate_chars)
        return sample_random_question_chunks(all_chunks, n=n, seed=seed)

    def get_section(self, heading_uid: str) -> SectionNode:
        if heading_uid not in self.sections_by_uid:
            raise KeyError(f"Not a heading uid: {heading_uid}")
        return self.sections_by_uid[heading_uid]

    def get_context(
        self,
        index_or_uid: Union[int, str],
        target_level: int,
        skip_empty_text: bool = True,
        include_heading_lines: bool = True
    ) -> Optional[Dict[str, Any]]:
        uid = self.resolve_uid(index_or_uid)
        item = self.item_by_uid[uid]

        path_map = item.get("heading_path", {})
        heading_uid = path_map.get(str(target_level))

        if heading_uid is None:
            self_level = _safe_int(item.get("text_level"))
            if self_level == target_level and uid in self.sections_by_uid:
                heading_uid = uid

        if heading_uid is None:
            return None

        sec = self.sections_by_uid[heading_uid]
        context_items = []
        text_lines = []

        for pos in range(sec.start_pos, sec.end_pos + 1):
            cur = self.items[pos]
            cur_text = _nonempty_text(cur.get("text"))

            if skip_empty_text and not cur_text:
                continue

            context_items.append(copy.deepcopy(cur))

            if include_heading_lines:
                if cur_text:
                    text_lines.append(cur_text)
            else:
                if _safe_int(cur.get("text_level")) is None and cur_text:
                    text_lines.append(cur_text)

        return {
            "doc_id": self.doc_id,
            "source_item_uid": uid,
            "target_level": target_level,
            "target_heading_uid": heading_uid,
            "target_heading_title": sec.title,
            "path": self.get_path_list(heading_uid),
            "start_pos": sec.start_pos,
            "end_pos": sec.end_pos,
            "page_span": [sec.page_start, sec.page_end],
            "text": "\n".join(text_lines).strip(),
            "items": context_items
        }

    def get_immediate_context(
        self,
        index_or_uid: Union[int, str],
        target_level: int,
        skip_empty_text: bool = True,
        include_heading_lines: bool = True
    ) -> Optional[Dict[str, Any]]:
        """
        与 :meth:`get_context` 相同的定位规则，但正文范围仅限「该标题行之后、文档顺序下一任意级别标题行之前」，
        不包含子标题及其正文，从而在按级别遍历出题时与兄弟/子 chunk 互斥。
        """
        uid = self.resolve_uid(index_or_uid)
        item = self.item_by_uid[uid]

        path_map = item.get("heading_path", {})
        heading_uid = path_map.get(str(target_level))

        if heading_uid is None:
            self_level = _safe_int(item.get("text_level"))
            if self_level == target_level and uid in self.sections_by_uid:
                heading_uid = uid

        if heading_uid is None:
            return None

        sec = self.sections_by_uid[heading_uid]
        start_pos = sec.heading_pos
        end_pos = self._immediate_item_end_pos(sec.heading_pos)
        context_items: List[Dict[str, Any]] = []
        text_lines: List[str] = []
        page_list: List[int] = []

        for pos in range(start_pos, end_pos + 1):
            cur = self.items[pos]
            cur_text = _nonempty_text(cur.get("text"))

            if skip_empty_text and not cur_text:
                continue

            context_items.append(copy.deepcopy(cur))

            if include_heading_lines:
                if cur_text:
                    text_lines.append(cur_text)
            else:
                if _safe_int(cur.get("text_level")) is None and cur_text:
                    text_lines.append(cur_text)

            pg = cur.get("page_idx")
            if pg is not None:
                try:
                    page_list.append(int(pg))
                except (TypeError, ValueError):
                    pass

        page_span: List[Optional[int]]
        if page_list:
            page_span = [min(page_list), max(page_list)]
        else:
            page_span = [sec.page_start, sec.page_end]

        return {
            "doc_id": self.doc_id,
            "source_item_uid": uid,
            "target_level": target_level,
            "target_heading_uid": heading_uid,
            "target_heading_title": sec.title,
            "path": self.get_path_list(heading_uid),
            "start_pos": start_pos,
            "end_pos": end_pos,
            "page_span": page_span,
            "text": "\n".join(text_lines).strip(),
            "items": context_items,
        }

    def section_items_to_markdown(
        self,
        items: List[Dict[str, Any]],
        base_level: Optional[int] = None
    ) -> str:
        blocks: List[str] = []

        for item in items:
            text = _nonempty_text(item.get("text"))
            if not text:
                continue

            level = _safe_int(item.get("text_level"))
            if level is not None:
                if base_level is None:
                    md_level = max(1, min(6, level))
                else:
                    md_level = max(1, min(6, level - base_level + 1))
                blocks.append(f"{'#' * md_level} {text}")
            else:
                blocks.append(text)

        return "\n\n".join(blocks).strip()

    def get_section_markdown(
        self,
        index_or_uid: Union[int, str],
        target_level: int
    ) -> Optional[str]:
        uid = self.resolve_uid(index_or_uid)
        item = self.item_by_uid[uid]

        path_map = item.get("heading_path", {})
        heading_uid = path_map.get(str(target_level))

        if heading_uid is None:
            self_level = _safe_int(item.get("text_level"))
            if self_level == target_level and uid in self.sections_by_uid:
                heading_uid = uid

        if heading_uid is None:
            return None

        sec = self.sections_by_uid[heading_uid]
        context_items = []

        for pos in range(sec.start_pos, sec.end_pos + 1):
            cur = self.items[pos]
            if _nonempty_text(cur.get("text")):
                context_items.append(copy.deepcopy(cur))

        return self.section_items_to_markdown(context_items, base_level=sec.level)

    def tree_as_text(self, max_level: Optional[int] = None) -> str:
        lines = [f"# Document Tree: {self.doc_id}"]

        def dfs(uid: str, depth: int):
            sec = self.sections_by_uid[uid]
            if max_level is not None and sec.level > max_level:
                return
            lines.append(
                f"{'  ' * depth}- [L{sec.level}] {sec.title} "
                f"({uid}, pos={sec.heading_pos}, span={sec.start_pos}-{sec.end_pos})"
            )
            for child_uid in sec.children_uids:
                dfs(child_uid, depth + 1)

        for uid in self.root_section_uids:
            dfs(uid, 0)
        return "\n".join(lines)

    def save_processed_items(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.items, f, ensure_ascii=False, indent=2)
