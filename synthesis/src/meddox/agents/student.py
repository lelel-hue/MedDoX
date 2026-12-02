import json
from typing import List, Literal, Optional, Set

from openai import AsyncOpenAI

from meddox.config import PROMPT_OUTPUT_ZH_ONLY
from meddox.multi_agent_models import DEFAULT_STUDENT_MODEL
from meddox.doc_preprocess.med_doc_agent import MedDocAgent
from meddox.rag.dynamic_vector_rag import DynamicVectorRAG
from meddox.rag.simple_rag import section_markdown_to_fine_rag_chunks
from meddox.state.agent_state import AgentState
from meddox.utils.token_usage import TokenUsageTracker

RagChunkMode = Literal["section", "fine"]


def _retrieval_core_plain(state: AgentState) -> str:
    """RAG 语料首条与「核心依据」正文：优先上级章节全文，否则本题 chunk。"""
    t = (getattr(state, "retrieval_core_text", None) or "").strip()
    return t if t else (state.original_text or "").strip()


class Student:
    def __init__(
        self,
        client_gpt: AsyncOpenAI,
        med_doc_agent: MedDocAgent,
        doc_id: str,
        vector_rag: DynamicVectorRAG,
        summary_top_k: int = 8,
        rag_top_k: int = 5,
        rag_chunk_mode: RagChunkMode = "fine",
        rag_max_window_chars: int = 900,
        rag_window_overlap: int = 100,
        rag_min_header_chunk: int = 120,
        rag_min_section_body_chars: int = 40,
        rag_max_corpus_items: int = 220,
        token_tracker: TokenUsageTracker | None = None,
        *,
        student_model: Optional[str] = None,
    ):
        self.client_gpt = client_gpt
        self.med_doc_agent = med_doc_agent
        self.doc_id = doc_id
        self.vector_rag = vector_rag
        self.summary_top_k = summary_top_k
        self.rag_top_k = rag_top_k
        self.rag_chunk_mode = rag_chunk_mode
        self.rag_max_window_chars = rag_max_window_chars
        self.rag_window_overlap = rag_window_overlap
        self.rag_min_header_chunk = rag_min_header_chunk
        self.rag_min_section_body_chars = rag_min_section_body_chars
        self.rag_max_corpus_items = max(1, int(rag_max_corpus_items))
        self.token_tracker = token_tracker
        self.student_model = student_model if student_model is not None else DEFAULT_STUDENT_MODEL

    async def _enhance_keywords(self, question: str, keywords: List[str], question_id: str = "") -> List[str]:
        prompt = f"""
你是医学检索词优化助手。基于题目和初始关键词，输出 5 个更可检索的关键词，要求：
{PROMPT_OUTPUT_ZH_ONLY}
- 固定 5 个，短语优先，不要太长
- 优先使用标准术语；可替换为同义词、常用缩写或全称
- 可加入关键检查项、治疗方式、药物类别等检索要素
- 不得引入题目无关疾病或方案
- 每个词独立可检索，避免空泛描述

题目：
{question}

初始关键词：
{json.dumps(keywords, ensure_ascii=False)}

仅输出 JSON：
{{"keywords": ["k1","k2","k3","k4","k5"]}}
""".strip()

        res = await self.client_gpt.chat.completions.create(
            model=self.student_model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        if self.token_tracker:
            self.token_tracker.record(
                step="student.enhance_keywords",
                response=res,
                question_id=question_id,
            )
        data = json.loads(res.choices[0].message.content)
        kws = data.get("keywords", [])
        if not isinstance(kws, list):
            return keywords[:5]
        kws = [str(x).strip() for x in kws if str(x).strip()]
        return (kws[:5] if kws else keywords[:5])

    async def answer_process(self, state: AgentState) -> dict:
        if not state.use_summary_retrieval:
            # 仅用核心检索范围（上级章节或 original_text）作向量检索库，不查 summary bank
            state.enhanced_keywords = []
            retrieval = {"query_keywords": [], "results": [], "skipped_summary_retrieval": True}
            state.summary_retrieval = retrieval
            results = []
        else:
            # 扩展检索通道：用 Examiner 给出的关键词 k 匹配 summary bank S
            keywords = [str(x).strip() for x in (state.keywords or []) if str(x).strip()]
            state.enhanced_keywords = list(keywords)

            retrieval = {"query_keywords": keywords, "results": []}
            try:
                # 不按 doc_id 过滤：summary 库可为多本书合并，靠关键词在全书摘要中命中对应段落
                retrieval = self.med_doc_agent.search_by_keywords(
                    keywords,
                    top_k=self.summary_top_k,
                    doc_ids=None,
                )
            except Exception:
                retrieval = {"query_keywords": keywords, "results": []}

            # 无命中时改写检索词后重试一次
            if not (retrieval.get("results") or []):
                enhanced = await self._enhance_keywords(state.current_question, keywords, question_id=state.qa_id)
                state.enhanced_keywords = enhanced
                try:
                    retrieval = self.med_doc_agent.search_by_keywords(
                        enhanced,
                        top_k=self.summary_top_k,
                        doc_ids=None,
                    )
                except Exception:
                    retrieval = {"query_keywords": enhanced, "results": []}
            state.summary_retrieval = retrieval

            results = retrieval.get("results", []) or []

        if self.rag_chunk_mode == "fine":
            # 上级章「核心依据」常含多节（如 第一节 急性 + 第二节 慢性）。若将整段 core
            # 作为单条语料，向量检索只能返回这一条，其开头多为一节 急性胰腺炎，与问「慢性」
            # 的题干在 Judge「检索相关性」上表现为跑题。此处：
            # 1) 先对本节 original_text 细粒度切块并优先入池；
            # 2) 再对 core 切块并入池（与 summary 子块同逻辑），按题取向量 Top-k 能落到正确小节。
            corpus: List[str] = []
            _seen: Set[str] = set()

            def _add_chunks(chunks: List[str]) -> None:
                for c in chunks:
                    t = c.strip()
                    if not t or t in _seen:
                        continue
                    _seen.add(t)
                    corpus.append(c)

            orig = (getattr(state, "original_text", None) or "").strip()
            if orig:
                _add_chunks(
                    section_markdown_to_fine_rag_chunks(
                        orig,
                        "本段出题节",
                        min_header_chunk_length=self.rag_min_header_chunk,
                        min_section_body_chars=self.rag_min_section_body_chars,
                        max_window_chars=self.rag_max_window_chars,
                        window_overlap=self.rag_window_overlap,
                    )
                )
            core = _retrieval_core_plain(state)
            if core:
                sub = section_markdown_to_fine_rag_chunks(
                    core,
                    "核心依据",
                    min_header_chunk_length=self.rag_min_header_chunk,
                    min_section_body_chars=self.rag_min_section_body_chars,
                    max_window_chars=self.rag_max_window_chars,
                    window_overlap=self.rag_window_overlap,
                )
                if sub:
                    _add_chunks(sub)
                else:
                    if core.strip() not in _seen:
                        _seen.add(core.strip())
                        corpus.append(core)
            for r in results:
                content = (r.get("content") or "").strip()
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
                sub_chunks = section_markdown_to_fine_rag_chunks(
                    content,
                    label,
                    min_header_chunk_length=self.rag_min_header_chunk,
                    min_section_body_chars=self.rag_min_section_body_chars,
                    max_window_chars=self.rag_max_window_chars,
                    window_overlap=self.rag_window_overlap,
                )
                corpus.extend(sub_chunks)
            if len(corpus) > self.rag_max_corpus_items:
                corpus = corpus[: self.rag_max_corpus_items]
        else:
            corpus = [_retrieval_core_plain(state) or (state.original_text or "")]
            for r in results:
                content = (r.get("content") or "").strip()
                if content:
                    corpus.append(content)

        state.rag_corpus = corpus
        hits = self.vector_rag.retrieve(state.current_question, corpus=corpus, top_k=self.rag_top_k)
        state.rag_hits = hits
        rag_context = self.vector_rag.format_hits(hits)

        core_block = _retrieval_core_plain(state)
        combined_context = (
            f"【核心依据】（出题节对应的上级标题下完整内容；用于向量检索与作答）:\n{core_block}\n\n"
            f"【参考资料】（检索片段，已编号；细粒度模式下每条可含「[来自: …]」标明粗筛章节，[Ref n] 与下方编号一致，供审核追溯）:\n{rag_context}"
        )
        state.retrieved_context = combined_context

        scope_note = ""
        if isinstance(state.summary_retrieval, dict) and state.summary_retrieval.get("skipped_summary_retrieval"):
            scope_note = """
【材料范围说明】当前未启用全书 summary 检索通道，「参考资料」仅来自「核心依据」同一语料范围的向量检索结果；请仍按要求完成溯源标注；若材料不足请明确写「信息不足」。
""".strip()

        revision_block = ""
        if state.status == "revising_a" and state.revision_feedback.strip():
            revision_block = f"""
【Judge 上一轮审核反馈（请逐条对照改进；仍须严格仅依据下方材料作答，不得编造）】
{state.revision_feedback}

"""

        experience_block = ""
        if getattr(state, "experience_student", "").strip():
            experience_block = f"""
{state.experience_student}
"""

        scope_prefix = (scope_note + "\n") if scope_note else ""
        _style_line = f"- 风格：{state.style}\n" if (getattr(state, "style", None) or "").strip() else ""
        prompt = f"""
你是资深医学专业教授。你只能使用下方「允许使用的材料」中的信息组织答案；不得引入材料中未出现且无法从材料直接推出的具体事实（剂量、药名细节、数值等若材料未给则不得编造）。
{PROMPT_OUTPUT_ZH_ONLY}
若材料不足以回答：明确写「信息不足」，列出缺失的关键信息，并仅基于已有材料给出可做的推断。
{scope_prefix}{experience_block}
{revision_block}
【允许使用的材料】
{combined_context}

【任务与表达要求】
- 任务类型：{state.task_type}
- 难度：{state.difficulty}
{_style_line}- 题目：{state.current_question}

【思维链（长推理）要求】
- 模型可内部进行充分推理。
- 在 thought_process 中写完整、分步的核心推理过程，覆盖：审题与关键信息提取 → 鉴别/分析框架 → 结合参考材料核对 → 排除与取舍 → 结论依据汇总。
- 在输出推理的过程中，需要明确目前的推理是否正确，进行反思后再继续推理。

【最终答案要求】
- final_answer 使用医学用语，中文直接作答，不要冗余解释。
- 每个重要结论后附溯源标签，格式示例：「……建议 xxx。[Ref 2]【核心依据】」
- 正文中禁止出现「根据原文」「资料显示」「检索片段」等元话语；只允许出现上述 【核心依据】 与 [Ref n] 标签。

【证据索引】
- evidence_index 为数组，每条记录一个你在答案中实际用到的来源标签与用途，便于审计。示例元素：
  {{"ref": "[Ref 1]", "supports": "支撑了关于…的论断"}}
- supports 字段限 15 字以内，概括即可。

【长度控制】
- thought_process ≤ 700字
- final_answer ≤ 600字
- evidence_index ≤ 5 条

【输出格式】
仅输出一个 JSON 对象，键名固定为：
{{
  "thought_process": "（长文本）",
  "final_answer": "（结构化答案，带溯源标签）",
  "evidence_index": [{{"ref": "【核心依据】或[Ref n]", "supports": "..."}}]
}}
"""
        try:
            final_res = await self.client_gpt.chat.completions.create(
                model=self.student_model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            if self.token_tracker:
                self.token_tracker.record(
                    step="student.generate_answer",
                    response=final_res,
                    question_id=state.qa_id,
                    metadata={"status": state.status, "task_type": state.task_type},
                )
            raw = json.loads(final_res.choices[0].message.content)
        except Exception:
            return {
                "thought_process": "Error",
                "final_answer": "生成失败，请重试。",
                "evidence_index": [],
            }

        thought = raw.get("thought_process") or ""
        final = raw.get("final_answer") or ""
        evidence = raw.get("evidence_index")
        if not isinstance(evidence, list):
            evidence = []

        return {
            "thought_process": thought,
            "final_answer": final,
            "evidence_index": evidence,
        }
