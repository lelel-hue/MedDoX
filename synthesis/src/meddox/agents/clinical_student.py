"""Clinical Integration 的 Student：核心依据=本段原文；RAG 语料=父级章节+重排后的 summary 正文；优先用 [Ref] 作扩展推理。"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Set

from openai import AsyncOpenAI

from meddox.agents.summary_relevance_rerank import SummaryRelevanceReranker
from meddox.config import PROMPT_OUTPUT_ZH_ONLY
from meddox.doc_preprocess.med_doc_agent import MedDocAgent
from meddox.rag.dynamic_vector_rag import DynamicVectorRAG
from meddox.rag.simple_rag import section_markdown_to_fine_rag_chunks
from meddox.state.agent_state import AgentState
from meddox.utils.token_usage import TokenUsageTracker


class ClinicalStudent:
    @staticmethod
    def _coerce_text(v: Any) -> str:
        """兼容模型偶发返回 list/object，统一收敛为字符串，避免下游 .strip() 崩溃。"""
        if isinstance(v, str):
            return v.strip()
        if isinstance(v, list):
            return "\n".join(str(x).strip() for x in v if str(x).strip()).strip()
        if isinstance(v, dict):
            try:
                return json.dumps(v, ensure_ascii=False)
            except Exception:
                return str(v).strip()
        return str(v or "").strip()

    def __init__(
        self,
        client_gpt: AsyncOpenAI,
        med_doc_agent: MedDocAgent,
        doc_id: str,
        vector_rag: DynamicVectorRAG,
        reranker: SummaryRelevanceReranker,
        token_tracker: TokenUsageTracker | None = None,
        *,
        student_model: Optional[str] = None,
        rag_top_k: int = 5,
        rag_max_window_chars: int = 900,
        rag_window_overlap: int = 100,
        rag_min_header_chunk: int = 120,
        rag_min_section_body_chars: int = 40,
        rag_max_corpus_items: int = 200,
    ):
        from meddox.multi_agent_models import DEFAULT_STUDENT_MODEL

        self.client_gpt = client_gpt
        self.med_doc_agent = med_doc_agent
        self.doc_id = doc_id
        self.vector_rag = vector_rag
        self.reranker = reranker
        self.token_tracker = token_tracker
        self.student_model = student_model if student_model is not None else DEFAULT_STUDENT_MODEL
        self.rag_top_k = max(1, int(rag_top_k))
        self.rag_max_window_chars = rag_max_window_chars
        self.rag_window_overlap = rag_window_overlap
        self.rag_min_header_chunk = rag_min_header_chunk
        self.rag_min_section_body_chars = rag_min_section_body_chars
        self.rag_max_corpus_items = max(1, int(rag_max_corpus_items))

    def _build_external_corpus(
        self, parent_text: str, results: List[Dict[str, Any]]
    ) -> List[str]:
        _seen: Set[str] = set()
        out: List[str] = []

        def _add_chunks(chunks: List[str]) -> None:
            for c in chunks:
                t = c.strip()
                if not t or t in _seen:
                    continue
                _seen.add(t)
                out.append(t)

        pt = (parent_text or "").strip()
        if pt:
            _add_chunks(
                section_markdown_to_fine_rag_chunks(
                    pt,
                    "父级章节",
                    min_header_chunk_length=self.rag_min_header_chunk,
                    min_section_body_chars=self.rag_min_section_body_chars,
                    max_window_chars=self.rag_max_window_chars,
                    window_overlap=self.rag_window_overlap,
                )
            )
        for r in results or []:
            content = (r.get("content") or "").strip()
            if not content:
                content = (r.get("summary") or "").strip()
            if not content:
                continue
            subj = (r.get("source_subject") or "").strip()
            path_titles = r.get("path_titles") or []
            title = (r.get("title") or "").strip()
            if isinstance(path_titles, list) and path_titles:
                label = " / ".join(str(x).strip() for x in path_titles if str(x).strip())
            else:
                label = title
            if not label:
                label = "检索节"
            if subj:
                label = f"[{subj}] {label}"
            sc = section_markdown_to_fine_rag_chunks(
                content,
                f"参考资料·{label}",
                min_header_chunk_length=self.rag_min_header_chunk,
                min_section_body_chars=self.rag_min_section_body_chars,
                max_window_chars=self.rag_max_window_chars,
                window_overlap=self.rag_window_overlap,
            )
            for c in sc:
                t = c.strip()
                if t and t not in _seen:
                    _seen.add(t)
                    out.append(t)
        if len(out) > self.rag_max_corpus_items:
            out = out[: self.rag_max_corpus_items]
        return out

    async def answer(
        self,
        state: AgentState,
        *,
        wide_summary_k: int = 28,
        rerank_keep: int = 12,
        keyword_relevance_weight: float = 0.45,
    ) -> Dict[str, Any]:
        q = (state.current_question or "").strip()
        qid = state.qa_id or ""
        # Examiner 给出的关键词 k 匹配 summary bank：宽召回后再由 LLM 重排
        kws = [str(x).strip() for x in (state.keywords or []) if str(x).strip()]
        state.enhanced_keywords = list(kws)
        try:
            kw_ret = self.med_doc_agent.search_by_keywords(
                kws, top_k=max(4, int(wide_summary_k)), doc_ids=None, min_score=0.0
            )
        except Exception:
            kw_ret = {"query_keywords": kws, "results": []}
        if not isinstance(kw_ret, dict):
            kw_ret = {"query_keywords": kws, "results": []}
        raw_results = list(kw_ret.get("results") or [])
        ranked = await self.reranker.rerank_results(
            q,
            raw_results,
            question_id=qid,
            kw_weight=keyword_relevance_weight,
        )
        kept = ranked[: max(0, int(rerank_keep))]
        state.summary_retrieval = {
            "query_keywords": kws,
            "results": kept,
            "rerank": True,
        }

        parent = (getattr(state, "retrieval_core_text", None) or "").strip()
        if not parent:
            parent = (state.original_text or "").strip()

        corpus = self._build_external_corpus(parent, kept)
        if not corpus and parent:
            corpus = [parent]
        state.rag_corpus = corpus
        hits = self.vector_rag.retrieve(state.current_question, corpus=corpus, top_k=self.rag_top_k)
        state.rag_hits = hits
        rag_text = self.vector_rag.format_hits(hits)

        core_block = (state.original_text or "").strip()
        combined = (
            f"【核心依据】（本段教材原文，病例与判分应与此一致；推理可标注【核心依据】）：\n{core_block}\n\n"
            f"【参考资料】（父级及摘要库扩展内容，已编号为 [Ref n]；**优先用此类扩展知识完成鉴别与规范表述）：\n{rag_text}"
        )
        state.retrieved_context = combined
        if (getattr(state, "style", None) or "").strip():
            style_l = f"- 风格：{state.style}\n"
        else:
            style_l = ""
        exp_s = (getattr(state, "experience_student", None) or "").strip()
        exp_prefix = f"{exp_s}\n\n" if exp_s else ""
        revision_block = ""
        if state.status == "revising_a" and (state.revision_feedback or "").strip():
            revision_block = f"""
【Judge 上一轮审核反馈（请逐条对照改进；仍须严格依据下方材料作答，不得编造）】
{state.revision_feedback}
"""
        prompt = f"""
{exp_prefix}你是一名临床推理教授。请基于下方材料回答病例题。本题要求**综合**「核心依据」与「参考资料」：
- 病例所依据的事实与可评分结论须与【核心依据】一致；
- 对诊断标准、治疗原则、**教材级扩展表述**等，尽量引用【参考资料】中的 [Ref n] 作依据并配合【核心依据】作闭合推理。

{PROMPT_OUTPUT_ZH_ONLY}
- 在 thought_process 中分步展开，每一小节末用 **【核心依据】** 或 **[Ref n]** 标注信息来源，避免无索引断言。
- final_answer 为中文结构化简答/分析，主结论后同样附标签。
- 正文中不要出现「根据材料」「原文说」等元语言。
{revision_block}
【允许使用的材料】
{combined}

【任务】
- 任务类型：{state.task_type}
- 难度：{state.difficulty}
{style_l}- 题目：{q}

仅输出 JSON：
{{
  "thought_process": "...",
  "final_answer": "...",
  "evidence_index": [{{"ref": "【核心依据】或[Ref 1]", "supports": "..."}}]
}}
""".strip()
        try:
            res = await self.client_gpt.chat.completions.create(
                model=self.student_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            if self.token_tracker:
                self.token_tracker.record(
                    step="clinical_student.generate",
                    response=res,
                    question_id=qid,
                )
            raw = json.loads(res.choices[0].message.content)
        except Exception:
            return {
                "thought_process": "Error",
                "final_answer": "（生成失败）",
                "evidence_index": [],
            }
        return {
            "thought_process": self._coerce_text(raw.get("thought_process")),
            "final_answer": self._coerce_text(raw.get("final_answer")),
            "evidence_index": raw.get("evidence_index")
            if isinstance(raw.get("evidence_index"), list)
            else [],
        }
