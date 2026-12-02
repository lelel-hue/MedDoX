"""Consistency Refiner：对齐 Examiner 内部推理 r̃ 与 Student 证据推理 r；结论一致则保留 r，中间步骤缺失则按证据优先补全，核心诊断/治疗原则冲突则弃题。"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from openai import AsyncOpenAI

from meddox.config import PROMPT_OUTPUT_ZH_ONLY
from meddox.multi_agent_models import DEFAULT_CONSISTENCY_REFINER_MODEL
from meddox.utils.token_usage import TokenUsageTracker


class ConsistencyRefiner:
    def __init__(
        self,
        client: AsyncOpenAI,
        token_tracker: TokenUsageTracker | None = None,
        *,
        model: Optional[str] = None,
    ) -> None:
        self.client = client
        self.token_tracker = token_tracker
        self.model = model if model is not None else DEFAULT_CONSISTENCY_REFINER_MODEL

    @staticmethod
    def _t(s: str, n: int) -> str:
        x = (s or "").strip()
        if len(x) <= n:
            return x
        return x[: n - 20] + "\n…（截断）"

    async def evaluate(
        self,
        *,
        source_paragraph: str,
        case_question: str,
        examiner_cot: str,
        examiner_answer: str,
        student_cot: str,
        student_answer: str,
        question_id: str = "",
    ) -> Dict[str, Any]:
        prompt = f"""
{PROMPT_OUTPUT_ZH_ONLY}
你是医学答题一致性总审。比较两套来源：
- **A（Examiner）**：基于【教材原段】命制的标准推理与标准答案，视为内部自洽参照。
- **B（Student）**：主要依据「父级+摘要库」外证材料写的推理与最终答。

请判断 A 与 B 在**主要诊断/关键结论/核心处理方向**上是否**严重冲突**（互斥、明显一真一假）。

规则：
- 若**严重冲突**（verdict=drop）：整题应丢弃，不可用于训练。
- 若**无明显冲突**但 B 有逻辑小缺口、术语欠严谨（verdict=patch）：在保持 B 以外证框架为主的前提下，用 A 的要点**小幅修补** B 的 thought_process 与 final_answer（可补充内部知识以闭合逻辑），不要整个推翻 B。
- 若**高度一致**（verdict=ok）：patched 字段与输入 B 相同即可。

【教材原段（截断）】
{self._t(source_paragraph, 4000)}

【病例题】
{self._t(case_question, 500)}

【A 标准推理】
{self._t(examiner_cot, 2000)}

【A 标准答】
{self._t(examiner_answer, 2000)}

【B 学生推理】
{self._t(student_cot, 2000)}

【B 学生最终答】
{self._t(student_answer, 2000)}

仅输出 JSON：
{{
  "verdict": "drop" | "patch" | "ok",
  "conflict_severity": "none" | "mild" | "major",
  "reason": "1-4 句简要叙述理由",
  "patched_thought_process": "（verdict=ok 时等于 B 原文；patch 时写修补后全文）",
  "patched_final_answer": "（verdict=ok 时等于 B 原文；patch 时写修补后全文）"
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
                    step="consistency_refiner", response=res, question_id=question_id
                )
            data = json.loads(res.choices[0].message.content or "{}")
        except Exception as e:  # noqa: BLE001
            return {
                "verdict": "drop",
                "conflict_severity": "major",
                "reason": f"评审失败，保守弃题: {e}",
                "patched_thought_process": student_cot,
                "patched_final_answer": student_answer,
            }

        verdict = str(data.get("verdict", "drop")).strip().lower()
        if verdict not in ("drop", "patch", "ok"):
            verdict = "drop"
        sev = str(data.get("conflict_severity", "") or "").strip().lower()
        if sev not in ("none", "mild", "major"):
            sev = {"drop": "major", "patch": "mild", "ok": "none"}[verdict]
        pt = str(data.get("patched_thought_process", "") or "").strip() or student_cot
        pa = str(data.get("patched_final_answer", "") or "").strip() or student_answer
        if verdict == "ok":
            pt = student_cot
            pa = student_answer
        return {
            "verdict": verdict,
            "conflict_severity": sev,
            "reason": str(data.get("reason", "") or "").strip(),
            "patched_thought_process": pt,
            "patched_final_answer": pa,
        }
