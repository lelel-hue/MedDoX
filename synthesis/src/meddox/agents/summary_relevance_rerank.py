"""对 summary 关键词初检结果用小型 LLM 与题干做相关性打分，与关键词分合并排序。"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional

from openai import AsyncOpenAI

from meddox.config import PROMPT_OUTPUT_ZH_ONLY
from meddox.multi_agent_models import DEFAULT_SUMMARY_RERANK_MODEL
from meddox.utils.token_usage import TokenUsageTracker


def _norm_keyword_score(final_score: float) -> float:
    try:
        x = float(final_score)
    except (TypeError, ValueError):
        x = 0.0
    return max(0.0, min(1.0, 1.0 - math.exp(-0.25 * max(x, 0.0))))


class SummaryRelevanceReranker:
    def __init__(
        self,
        client: AsyncOpenAI,
        token_tracker: TokenUsageTracker | None = None,
        *,
        model: Optional[str] = None,
        summary_max_chars: int = 1500,
        long_summary_threshold: int = 2000,
    ) -> None:
        self.client = client
        self.token_tracker = token_tracker
        self.model = model if model is not None else DEFAULT_SUMMARY_RERANK_MODEL
        self.summary_max_chars = max(200, int(summary_max_chars))
        self.long_summary_threshold = max(200, int(long_summary_threshold))

    @staticmethod
    def _clip_summary(s: str, n: int = 1500) -> str:
        t = (s or "").replace("\n", " ").strip()
        if len(t) <= n:
            return t
        return t[: n - 3] + "..."

    def _summary_for_rerank(self, entry: Dict[str, Any]) -> str:
        """构造传给 reranker 的摘要文本：超长优先 short_summary，最终再按上限截断。"""
        summary = str((entry or {}).get("summary", "") or "").strip()
        short_summary = str((entry or {}).get("short_summary", "") or "").strip()
        if len(summary) > self.long_summary_threshold and short_summary:
            chosen = short_summary
        else:
            chosen = summary
        return self._clip_summary(chosen, self.summary_max_chars)

    async def score_batch(
        self, question: str, entries: List[Dict[str, Any]], question_id: str = ""
    ) -> List[float]:
        """
        对 *entries*（summary_db 检索结果子列表）逐条返回 0.0–1.0 相关度分。
        与 batch 等长；失败时返回 0.5。
        """
        if not entries:
            return []
        q = (question or "").strip()[:2000]
        block_lines: List[str] = []
        for i, e in enumerate(entries):
            title = (e.get("title") or "")[:200]
            sm = self._summary_for_rerank(e if isinstance(e, dict) else {})
            block_lines.append(
                f"[{i}] "
                + json.dumps(
                    {
                        "title": title,
                        "summary": sm,
                    },
                    ensure_ascii=False,
                )
            )
        payload = "\n\n".join(block_lines)
        prompt = f"""
{PROMPT_OUTPUT_ZH_ONLY}
你是医学检索相关性评分员。对下面若干「教材摘要」条目，分别判断其与【临床病例题】相关的程度（0.0=无关，1.0=强相关、可直接辅助作答）。

【病例题】
{q}

【摘要条目】
{payload}

仅输出 JSON 对象，键 "scores" 为长度 {len(entries)} 的数组，与 [0]..[{len(entries) - 1}] 一一对应，每个元素为 0.0 到 1.0 的数字。
不要输出任何解释、前言或后记；不要复述条目内容。
例：{{"scores": [0.1, 0.85, 0.4, ...]}}
""".strip()
        try:
            res = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            if self.token_tracker:
                self.token_tracker.record(
                    step="summary_relevance_rerank.score_batch",
                    response=res,
                    question_id=question_id,
                )
            data = json.loads(res.choices[0].message.content or "{}")
            raw = data.get("scores")
            if not isinstance(raw, list) or len(raw) != len(entries):
                return [0.5] * len(entries)
            out: List[float] = []
            for v in raw:
                try:
                    f = float(v)
                except (TypeError, ValueError):
                    f = 0.5
                f = max(0.0, min(1.0, f))
                out.append(f)
            return out
        except Exception:
            return [0.5] * len(entries)

    async def rerank_results(
        self,
        question: str,
        keyword_results: List[Dict[str, Any]],
        question_id: str = "",
        *,
        kw_weight: float = 0.45,
        batch_size: int = 6,
    ) -> List[Dict[str, Any]]:
        """
        为每条 result 增加 `llm_relevance` 与 `rerank_combined`（加权平均），并按 combined 降序排序。
        """
        if not keyword_results:
            return []
        w_kw = max(0.0, min(1.0, float(kw_weight)))
        w_ll = 1.0 - w_kw
        enriched: List[Dict[str, Any]] = []
        for i in range(0, len(keyword_results), int(batch_size)):
            batch = list(keyword_results[i : i + int(batch_size)])
            llm_s = await self.score_batch(question, batch, question_id=question_id)
            for e, lsc in zip(batch, llm_s):
                fs = 0.0
                if isinstance(e, dict) and e.get("score") is not None:
                    try:
                        fs = float(e.get("score", 0.0) or 0.0)
                    except (TypeError, ValueError):
                        fs = 0.0
                nk = _norm_keyword_score(fs)
                comb = w_kw * nk + w_ll * lsc
                d = dict(e)
                d["llm_relevance"] = round(lsc, 4)
                d["rerank_combined"] = round(comb, 4)
                d["kw_norm"] = round(nk, 4)
                enriched.append(d)
        enriched.sort(key=lambda x: float(x.get("rerank_combined", 0) or 0.0), reverse=True)
        return enriched
