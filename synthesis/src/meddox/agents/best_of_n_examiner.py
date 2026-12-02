"""Knowledge Construction 的 Best-of-N Examiner。

一次 LLM 调用生成 N 道候选题干（JSON），再按确定性奖励
R(q) = α·|tail ∩ q| − β·maxJaccard(q, history) − γ·LenPen(q) 选优：
最大化长尾实体覆盖、最小化与已接受问题的冗余。
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from openai import AsyncOpenAI

from meddox.config import (
    KNOWLEDGE_VERIFIABLE_EXAMINER_ADDENDUM,
    MEDICAL_TASKS,
    PROMPT_OUTPUT_ZH_ONLY,
    BEST_OF_N,
    BEST_OF_N_HARD_MAX_CHARS,
    BEST_OF_N_NGRAM_N,
    BEST_OF_N_ALPHA,
    BEST_OF_N_BETA,
    BEST_OF_N_GAMMA,
    BEST_OF_N_SOFT_MAX_CHARS,
    get_difficulty_spec_for_examiner,
    get_task_rule_for_examiner,
)
from meddox.multi_agent_models import DEFAULT_EXAMINER_MODEL
from meddox.state.agent_state import AgentState
from meddox.utils.examiner_source_path import build_examiner_chapter_path_section
from meddox.utils.best_of_n_metrics import compute_reward
from meddox.utils.token_usage import TokenUsageTracker


def _build_candidate_prompt_batch(
    state: AgentState,
    core_pool: List[str],
    tail_pool: List[str],
    task_rule: str,
    difficulty_rule: str,
    batch_count: int,
) -> str:
    """与 `_build_candidate_prompt` 相同约束，但要求一次输出 JSON，内含 `batch_count` 条题干。"""
    core_block = "、".join(core_pool) if core_pool else "（未识别到候选核心实体，请紧扣标题主题与段落要点出题）"
    tail_block = "、".join(tail_pool) if tail_pool else "（无候选长尾实体时可仅靠 Context 中的要点命题）"
    experience_block = ""
    if getattr(state, "experience_examiner", "").strip():
        experience_block = f"""
{state.experience_examiner}
"""

    verifiable_block = ""
    if getattr(state, "knowledge_stage", False):
        verifiable_block = f"""
{KNOWLEDGE_VERIFIABLE_EXAMINER_ADDENDUM}
"""

    path_section = build_examiner_chapter_path_section(
        getattr(state, "chunk_metadata", None) or {}
    )
    n = max(1, int(batch_count))

    return f"""
你是一位资深的医学训练数据构建专家。目标：产出严谨、可评分、可复现的医学问答任务（简答/分析），并严格遵循参数。

{path_section}【知识来源段落 Context（仅供提炼知识点，不得在题干中提及来源）】
{state.original_text}

{experience_block}
【严格参数】
Task = {state.task_type}
Difficulty = {state.difficulty}
Style = {state.style}

请结合上述 Task、Difficulty 与【知识来源段落 Context】，从下列候选中选用适合本次命题的实体：**核心 1–2 个、长尾 1–3 个**（忌堆砌与任务无关的实体）；该选用固定用于下方全部 **{n}** 道候选题干，仅可在表述或切入点上变化。

【候选核心实体】
{core_block}

【候选长尾实体】
{tail_block}

{verifiable_block}
【硬性约束】
{PROMPT_OUTPUT_ZH_ONLY}
- 严禁泄露题源：不得出现"根据/结合/参考/文中/上述/本段/片段/资料显示"等指向来源的措辞。
- 必须为主观简答/分析题：禁止选择题/判断题/填空题/给选项（不得出现 A/B/C/D 或"正确的是"）。
- 必须独立成题、信息自洽且具备客观评分标准；将设问**收紧**为**仅本段能回答**的归纳或抽取，尽量不引入段落未给的信息。
- **避免**：虚构完整患者故事与检查数据；需多跳鉴别未写明的疾病、依赖指南/专家共识/流行病学事实；过宽的「请诊断」「请给治疗方案」等难以唯一判分的开放题。

【本 Task 的任务规范】
{task_rule}

【本 Difficulty 的约束】
- {difficulty_rule}

【上一轮反馈（仅在修订题目时参考；来自 Judge）】
{state.revision_feedback if state.status == 'revising_q' else '无'}

【输出要求】
**仅输出一个合法 JSON 对象**（不要 markdown 围栏）：顶层键 `"questions"`，值为长度恰好 **{n}** 的数组；每项为一道**简体中文**主观题干（每题 ≤80 字）。不得输出答案、解析、评分细则、思考过程或其它键。
示例：{{"questions": ["题干1", "题干2", ...]}}

现在开始：输出 JSON 对象。
""".strip()


def _parse_questions_json(raw: str, expected: int) -> List[str]:
    """解析批量题干 JSON；失败或条数不足时用空串占位（与 expected 对齐）。"""
    expected = max(1, int(expected))
    out: List[str] = []
    try:
        data = json.loads(raw or "{}")
        qs = data.get("questions") if isinstance(data, dict) else None
        if isinstance(qs, list):
            for x in qs:
                out.append(_strip_question(str(x)))
    except json.JSONDecodeError:
        pass
    while len(out) < expected:
        out.append("")
    return out[:expected]


def _strip_question(text: str) -> str:
    if not text:
        return ""
    s = text.strip()
    s = re.sub(r"^题目[：:]\s*", "", s)
    s = re.sub(r"^问题[：:]\s*", "", s)
    return s.strip()


class BestOfNExaminer:
    def __init__(
        self,
        client: AsyncOpenAI,
        token_tracker: TokenUsageTracker | None = None,
        *,
        n_candidates: int | None = None,
        alpha: float | None = None,
        beta: float | None = None,
        gamma: float | None = None,
        ngram_n: int | None = None,
        soft_max_chars: int | None = None,
        hard_max_chars: int | None = None,
        examiner_model: Optional[str] = None,
    ):
        self.client = client
        self.token_tracker = token_tracker
        self.examiner_model = examiner_model if examiner_model is not None else DEFAULT_EXAMINER_MODEL
        self.n_candidates = n_candidates if n_candidates is not None else BEST_OF_N
        self.alpha = alpha if alpha is not None else BEST_OF_N_ALPHA
        self.beta = beta if beta is not None else BEST_OF_N_BETA
        self.gamma = gamma if gamma is not None else BEST_OF_N_GAMMA
        self.ngram_n = ngram_n if ngram_n is not None else BEST_OF_N_NGRAM_N
        self.soft_max_chars = soft_max_chars if soft_max_chars is not None else BEST_OF_N_SOFT_MAX_CHARS
        self.hard_max_chars = hard_max_chars if hard_max_chars is not None else BEST_OF_N_HARD_MAX_CHARS

    async def _generate_candidates_batch(self, prompt: str, state: AgentState) -> List[str]:
        """一次 API 调用生成 `n_candidates` 条题干（JSON），仅记录一步 token。"""
        response = await self.client.chat.completions.create(
            model=self.examiner_model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        if self.token_tracker:
            self.token_tracker.record(
                step="best_of_n.candidates_batch",
                response=response,
                question_id=state.qa_id,
                metadata={
                    "task_type": state.task_type,
                    "difficulty": state.difficulty,
                    "n_candidates": self.n_candidates,
                },
            )
        raw = response.choices[0].message.content or "{}"
        parsed = _parse_questions_json(raw, self.n_candidates)
        if not any(str(x).strip() for x in parsed):
            # JSON 解析失败时退回：整段非 JSON 文本当作单候选，其余为空
            fallback = _strip_question(raw)
            parsed = [fallback] + [""] * (max(1, int(self.n_candidates)) - 1)
            parsed = parsed[: self.n_candidates]
        return parsed

    async def generate_question(self, state: AgentState) -> str:
        bucket = state.bon_bucket
        if bucket is None:
            raise ValueError("BestOfNExaminer 需要 state.bon_bucket（含 core_entities、tail_remain、q_history）")

        tail_remain: List[str] = list(bucket.get("tail_remain") or [])
        q_history: List[str] = list(bucket.get("q_history") or [])
        core_entities: List[str] = list(bucket.get("core_entities") or [])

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

        # 核心实体有放回（始终可选），长尾实体无放回（PASS 后从 tail_remain 移除）；具体选用由模型按 Task/Difficulty 在 prompt 内完成。
        prompt = _build_candidate_prompt_batch(
            state,
            list(core_entities),
            list(tail_remain),
            task_rule,
            difficulty_rule,
            self.n_candidates,
        )

        candidates = await self._generate_candidates_batch(prompt, state)

        best_q = ""
        best_meta: Dict[str, Any] = {}
        best_r = float("-inf")
        cand_traces: List[Dict[str, Any]] = []

        for cand in candidates:
            if not cand:
                continue
            m = compute_reward(
                cand,
                tail_remain,
                q_history,
                core_entities=core_entities,
                alpha=self.alpha,
                beta=self.beta,
                gamma=self.gamma,
                ngram_n=self.ngram_n,
                soft_max_chars=self.soft_max_chars,
                hard_max_chars=self.hard_max_chars,
            )
            cand_traces.append(
                {
                    "question": cand,
                    **m,
                }
            )
            if m["reward"] > best_r:
                best_r = m["reward"]
                best_q = cand
                best_meta = dict(m)

        if not best_q:
            best_q = _strip_question(candidates[0]) if candidates else ""

        # 暂存本题的选择信息：只有 PASS 后才提交进文档单元级别 q_history / tail_remain
        try:
            state.bon_pending = {
                "question": best_q,
                "entity_pool_snapshot": {
                    "core_entities": core_entities,
                    "tail_remain_before": list(tail_remain),
                    "q_history_before": list(q_history),
                },
            }
        except Exception:
            # 不能影响主流程
            pass

        bucket["last_bon_debug"] = {
            "chosen": best_meta,
            "candidates": cand_traces,
            "anchor_policy": "prompt_select_from_full_pools",
            "entity_pool_snapshot": {
                "core_entities": core_entities,
                "tail_remain": list(tail_remain),
                "q_history": list(q_history),
            },
            "n_candidates": self.n_candidates,
            "batch_single_call": True,
            "alpha": self.alpha,
            "beta": self.beta,
            "gamma": self.gamma,
        }
        return best_q

    def apply_selection_side_effects(self, state: AgentState, chosen_question: str) -> None:
        """将选中题目写入历史，并从 tail_remain 移除已被消耗的长尾实体（供同一文档单元后续题目使用）。"""
        bucket = state.bon_bucket
        if bucket is None:
            return
        q_hist: List[str] = bucket.setdefault("q_history", [])
        q_hist.append(chosen_question)

        tail_rem: List[str] = bucket.setdefault("tail_remain", [])
        qn = re.sub(r"\s+", "", chosen_question.lower())
        new_remain: List[str] = []
        for ent in tail_rem:
            en = re.sub(r"\s+", "", str(ent).lower())
            if len(en) >= 2 and en in qn:
                continue
            new_remain.append(ent)
        bucket["tail_remain"] = new_remain
