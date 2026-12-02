"""Clinical Integration 的 Examiner：从文档窗口构造中文临床病例开放题，并给出内部推理 r̃、确定性答案与关键词 k。"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from openai import AsyncOpenAI

from meddox.config import PROMPT_OUTPUT_ZH_ONLY
from meddox.doc_preprocess.med_doc_agent import MedDocAgent
from meddox.multi_agent_models import DEFAULT_EXAMINER_MODEL
from meddox.utils.examiner_source_path import build_examiner_chapter_path_section
from meddox.utils.token_usage import TokenUsageTracker


class ClinicalExaminer:
    def __init__(
        self,
        client: AsyncOpenAI,
        token_tracker: TokenUsageTracker | None = None,
        *,
        model: Optional[str] = None,
    ) -> None:
        self.client = client
        self.token_tracker = token_tracker
        self.model = model if model is not None else DEFAULT_EXAMINER_MODEL

    @staticmethod
    def _trunc(s: str, n: int) -> str:
        t = (s or "").strip()
        if len(t) <= n:
            return t
        return t[: n - 12] + "\n…（截断）"

    @staticmethod
    def _normalize_summary_search_keywords(raw: Any) -> List[str]:
        """去重保序；条数由模型决定，不做固定条数截断。"""
        out: List[str] = []
        if isinstance(raw, list):
            for x in raw:
                s = str(x).strip()
                if s and s not in out:
                    out.append(s)
        return out

    async def generate_case_package(
        self,
        source_paragraph: str,
        med_doc: MedDocAgent,
        question_id: str = "",
        *,
        experience_examiner: str = "",
        external_case_style: str = "",
        chapter_path_hint: str = "",
        previous_question: str = "",
        revision_feedback: str = "",
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        返回 (result_dict, token_meta)。
        result_dict: summary_search_keywords, case_question,
        examiner_thought_process, examiner_final_answer, optional keys。
        传入 previous_question / revision_feedback 时为 Judge 判定后的问题修订。
        """
        _ = med_doc
        text = (source_paragraph or "").strip()
        preview = self._trunc(text, 12000)

        few_shot_note = """
病例叙述风格可对标：先年龄性别与主诉，再现病史要点，再体查/辅助检查关键一句话；避免多选题/选项/字母编号；
设问为**开放简答**（如「最可能的诊断是什么？依据？」），且答案应仅依赖病例与教材该段能支持的线索，不引入段外具体数值或虚构项目。
""".strip()
        exp_block = (experience_examiner or "").strip()
        if exp_block:
            exp_block = exp_block + "\n\n"
        ext_style = (external_case_style or "").strip()
        if ext_style:
            ext_style = ext_style + "\n\n"

        revision_block = ""
        if (previous_question or "").strip() and (revision_feedback or "").strip():
            revision_block = f"""
【修订任务】上一版病例题未通过 Judge 审核，请在同一教材段落范围内重新命制（可保留合理部分），并逐条对照反馈改进：
【上一版题目】
{previous_question.strip()}
【Judge 反馈】
{revision_feedback.strip()}

"""

        path_section = ""
        if (chapter_path_hint or "").strip():
            path_section = build_examiner_chapter_path_section(
                {"source_path": str(chapter_path_hint).strip()}
            )

        prompt = f"""
你是资深临床医学教务专家。请基于【教材原文段落】命制**一道**中文**开放式**临床病例问答题，并**同时**写出你的标准推理与标准答案（本步用于质控，题干中不得引用来历）。

{PROMPT_OUTPUT_ZH_ONLY}
{path_section}{exp_block}{few_shot_note}
{ext_style}{revision_block}
【教材原文段落】
{preview}

**硬性命题要求（必须全部满足）**：

【总体原则】
- 仅允许使用【教材原文段落】中明确支持的信息。
- 如段落不足以支持复杂诊断，应主动缩小设问范围。

1) `case_question`
- 包含：年龄、性别、主诉、现病史要点、关键体征或检查（原文可支持内容）。
- 必须为开放式简答题，题目清晰，简洁。
- 信息必须充分且收敛，使答案在常规临床认知下高度唯一。
- 不得出现“根据原文/段落”等表述。
- 不得设计可能存在合理并列答案的情境。

2) `examiner_thought_process`
- 逐步推理（篇幅简练：分步列出要点即可，勿长篇铺陈或重复题干）。
- 每一步必须明确指出对应的病例信息。
- 不得跳步或泛泛而谈。

3) `examiner_final_answer`
- 给出明确结论。
- 给出简要的依据说明。

4) `summary_search_keywords`
- 若干条字符串（3-6条为宜）：专用于检索全书 summary 数据库（疾病名、综合征、关键检查、药物/治疗类别等），短语优先。
- 须与 `case_question` 及段落语义一致；不要空泛词。

【自检要求】
- 若去掉任一关键线索会导致答案不唯一，或段落不足以支持复杂诊断，请补充必要信息或缩小设问。
- 若发现使用了段落外的开放性知识，必须删除。

只输出一个 JSON 对象，键名固定为：
{{
  "summary_search_keywords": ["...", "..."],
  "case_question": "（全中文，病例+问题）",
  "examiner_thought_process": "（全中文，逐步推理，可标（1）（2））",
  "examiner_final_answer": "（全中文，结论与要点，便于评分）"
}}
""".strip()

        try:
            res = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            if self.token_tracker:
                self.token_tracker.record(
                    step="clinical_examiner.generate",
                    response=res,
                    question_id=question_id,
                )
            data = json.loads(res.choices[0].message.content or "{}")
        except Exception as e:  # noqa: BLE001
            return (
                {
                    "error": str(e),
                    "summary_search_keywords": [],
                    "case_question": "",
                    "examiner_thought_process": "",
                    "examiner_final_answer": "",
                },
                {"ok": False},
            )

        cq = str(data.get("case_question", "") or "").strip()
        et = str(data.get("examiner_thought_process", "") or "").strip()
        ea = str(data.get("examiner_final_answer", "") or "").strip()
        if not cq or not et or not ea:
            return (
                {
                    "error": "incomplete_examiner_json",
                    "summary_search_keywords": self._normalize_summary_search_keywords(data.get("summary_search_keywords")),
                    "case_question": cq,
                    "examiner_thought_process": et,
                    "examiner_final_answer": ea,
                },
                {"ok": False},
            )
        sk = self._normalize_summary_search_keywords(data.get("summary_search_keywords"))
        return (
            {
                "summary_search_keywords": sk,
                "case_question": cq,
                "examiner_thought_process": et,
                "examiner_final_answer": ea,
            },
            {"ok": True},
        )
