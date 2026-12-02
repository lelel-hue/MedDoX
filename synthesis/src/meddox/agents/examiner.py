import json
from typing import List, Optional

from openai import AsyncOpenAI

from meddox.config import (
    KNOWLEDGE_VERIFIABLE_EXAMINER_ADDENDUM,
    MEDICAL_TASKS,
    PROMPT_OUTPUT_ZH_ONLY,
    get_difficulty_spec_for_examiner,
    get_task_rule_for_examiner,
)
from meddox.multi_agent_models import DEFAULT_EXAMINER_MODEL
from meddox.state.agent_state import AgentState
from meddox.utils.examiner_source_path import build_examiner_chapter_path_section
from meddox.utils.token_usage import TokenUsageTracker


async def generate_question_keywords(
    client: AsyncOpenAI,
    question: str,
    *,
    model: Optional[str] = None,
    token_tracker: TokenUsageTracker | None = None,
    question_id: str = "",
) -> List[str]:
    """Examiner 为问题 q 给出关键词 k（Student 用于匹配 summary bank，并随经验入库）。"""
    prompt = f"""
你是医学信息抽取助手。请从题目中抽取 5 个最关键的医学关键词/短语（疾病、症状体征、检查、治疗、药物、并发症、机制等），要求：
{PROMPT_OUTPUT_ZH_ONLY}
- 只抽取题干中明确出现或可直接指代的概念（不要凭空补充）
- 中文优先，必要时可中英混合
- 固定输出 5 个（不足则用更泛化但仍在题干语义内的词补足）

题目：
{question}

仅输出 JSON：
{{"keywords": ["k1","k2","k3","k4","k5"]}}
""".strip()
    try:
        res = await client.chat.completions.create(
            model=model or DEFAULT_EXAMINER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        if token_tracker:
            token_tracker.record(step="examiner.keywords", response=res, question_id=question_id)
        kws = json.loads(res.choices[0].message.content or "{}").get("keywords", [])
    except Exception:
        return []
    if not isinstance(kws, list):
        return []
    return [str(x).strip() for x in kws if str(x).strip()][:5]


class Examiner:
    def __init__(
        self,
        client: AsyncOpenAI,
        token_tracker: TokenUsageTracker | None = None,
        *,
        model: Optional[str] = None,
    ):
        self.client = client
        self.token_tracker = token_tracker
        self.model = model if model is not None else DEFAULT_EXAMINER_MODEL

    async def generate_question(self, state: AgentState) -> str:
        task_spec = MEDICAL_TASKS.get(state.task_type.split(" (")[0], MEDICAL_TASKS.get("Clinical Diagnosis"))
        if not task_spec:
            for k, v in MEDICAL_TASKS.items():
                if k in state.task_type:
                    task_spec = v
                    break

        em = bool(getattr(state, "knowledge_stage", False))
        base_task_rule = task_spec["rule"] if task_spec else "按任务类型生成医学问答任务。"
        task_rule = get_task_rule_for_examiner(base_task_rule, knowledge_verifiable=em)
        difficulty_rule = get_difficulty_spec_for_examiner(state.difficulty, knowledge_verifiable=em)

        experience_block = ""
        if getattr(state, "experience_examiner", "").strip():
            experience_block = f"""
{state.experience_examiner}
"""

        verifiable_block = ""
        if em:
            verifiable_block = f"""
{KNOWLEDGE_VERIFIABLE_EXAMINER_ADDENDUM}

"""

        style_line = ""
        if (getattr(state, "style", None) or "").strip():
            style_line = f"Style = {state.style}\n\n"

        path_section = build_examiner_chapter_path_section(
            getattr(state, "chunk_metadata", None) or {}
        )

        prompt = f"""
你是一位资深的医学训练数据构建专家。目标：产出严谨、可评分、可复现的医学问答任务（简答/分析），并严格遵循参数。

{path_section}【知识来源（仅供提炼知识点，不得在题干中提及来源）】
{state.original_text}

{experience_block}
{verifiable_block}【硬性约束】
{PROMPT_OUTPUT_ZH_ONLY}
- 严禁泄露题源：不得出现"根据/结合/参考/文中/上述/本段/片段/资料显示"等指向来源的措辞。
- 必须为主观简答/分析题：禁止选择题/判断题/填空题/给选项（不得出现 A/B/C/D 或"正确的是"）。
- 题干独立成立、信息自洽、可客观评分；避免无边界开放问题。
- 题干所涉事实、结论须能在上文本段中核对；不虚构病史、未给出的检查/数值、院外知识。

【严格参数】
Task = {state.task_type}
Difficulty = {state.difficulty}
{style_line}【本 Task 的任务规范】
{task_rule}

【本 Difficulty 的约束】
- {difficulty_rule}

【上一轮反馈（仅在修订题目时参考；来自 Judge）】
{state.revision_feedback if state.status == 'revising_q' else '无'}

【输出要求】
- 只输出**简体中文**题目文本，不输出答案/解析/评分细则/任何额外说明，也不输出任何英文思考或分析段。
- 按任务、难度与要点来构造用于训练的提问任务。

现在开始生成任务：仅输出中文题干。
""".strip()

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        if self.token_tracker:
            self.token_tracker.record(
                step="examiner.generate_question",
                response=response,
                question_id=state.qa_id,
                metadata={
                    "task_type": state.task_type,
                    "difficulty": state.difficulty,
                    "knowledge_stage": em,
                },
            )
        return (response.choices[0].message.content or "").strip()
