import asyncio
import json
import os
from typing import Any, Dict, List, Optional

from openai import AsyncOpenAI

from meddox.config import JUDGE_METRIC_KEYS, PROMPT_OUTPUT_ZH_ONLY
from meddox.multi_agent_models import DEFAULT_JUDGE_MODEL
from meddox.state.agent_state import AgentState
from meddox.utils.token_usage import TokenUsageTracker


class Judge:
    """
    Judge：对 (q, a, r, C(q)) 按三个维度打分，并生成简短反思 m。

    维度与权重（1–5 Likert）：
      1) retrieval_relevance（检索相关性）     w_rel = 0.30
      2) medical_correctness（医学正确性）     w_med = 0.45
      3) reasoning_chain（推理完整性）         w_rea = 0.25

    接受规则：S = Σ w·s ≥ τ (=3.5) 且每个维度都 ≥ 3.5；否则 FAIL 并给出结构化修订反馈：
      - 检索相关性不达标 → 修订问题（revision_focus = "question"）
      - 医学正确性 / 推理不达标 → 修订答案与推理（revision_focus = "answer"）
      - 证据不足（检索相关性或推理链不达标）→ 打开扩展 summary 检索通道
    """

    METRICS: Dict[str, Dict[str, Any]] = {
        "retrieval_relevance": {
            "name": "检索相关性 (Retrieval Relevance)",
            "desc": (
                "仅根据「向量检索返回的 Top-K 片段」判断：这些片段 combined 是否足以覆盖题干所需知识点、"
                "是否与题目核心一致、噪声与跑题程度如何。不评价学生答案医学是否正确；"
                "也不要求学生实际引用了哪条 [Ref]，只看检索这一跳是否「到位」。"
            ),
            "metric_weight": 0.30,
            "fail_threshold": 3.5,
            "persona": "你是医学信息检索质量评审专家，专门判断「本题检索到的 Top-K 片段」是否覆盖答题所需证据。",
            "rubric": [
                "Score 1: Top-K 与题干几乎无关，多为噪音或明显跑题，无法支撑本题。",
                "Score 2: 弱相关居多，关键证据大量缺失或偏题，整体难以有效支撑作答。",
                "Score 3: 中等：有部分直接相关片段，但仍缺关键条或夹杂明显无关内容。",
                "Score 4: 较高：大多数 Top-K 与题干强相关，能支撑主要作答方向，仅少量弱相关。",
                "Score 5: 很高：Top-K 与题干高度一致、信息密度好，基本无跑题，足以支撑完整高质量作答。",
            ],
        },
        "medical_correctness": {
            "name": "医学正确性核查 (Medical Correctness)",
            "desc": (
                "以【原文/核心依据】为最高优先级，对照【学生回答】检查医学事实、诊疗与用药表述是否成立；"
                "发现与原文矛盾、无材料依据的编造、或明显安全风险。可借助通用医学知识仅用于指出与材料/常识的冲突，"
                "不得用「内部知识」为材料未支持的具体断言加分。"
            ),
            "metric_weight": 0.45,
            "fail_threshold": 3.5,
            "persona": "你是临床医学事实核查专家；在本场景中，「原文材料」是事实锚点，学生回答须与之相容。",
            "rubric": [
                "Score 1: 严重错误或与原文/题意明显矛盾，或存在可能伤害患者的危险建议。",
                "Score 2: 明显事实或方案错误，或大量无材料依据的臆断，易误导。",
                "Score 3: 大体方向可接受但有明显瑕疵、遗漏重要风险、或部分表述与材料不一致。",
                "Score 4: 与材料及临床常规一致，无危险错误；仅有轻微非关键疏漏。",
                "Score 5: 与原文高度一致且严谨；在材料不足处能明确边界，无编造关键事实。",
            ],
        },
        "reasoning_chain": {
            "name": "思维逻辑链核查 (Reasoning Chain)",
            "desc": (
                "依据【思维链 thought_process】为主，结合【问题】【学生回答】与【原文/核心依据】，"
                "检查 COT 是否完整、步骤是否可审计、结论是否从题干与材料可回溯；"
                "识别跳步、循环论证、与材料矛盾、或声称有依据而实际未体现等情况。"
            ),
            "metric_weight": 0.25,
            "fail_threshold": 3.5,
            "persona": "你是临床推理与医学写作审计专家，专注审计思维链（COT）的完整性与可追溯性。",
            "rubric": [
                "Score 1: 思维链缺失或混乱，与题干/材料严重脱节。",
                "Score 2: 重大跳步、矛盾或无法追溯；结论与推理缺乏支撑。",
                "Score 3: 有基本框架但多处跳步、溯源弱、边界意识不足。",
                "Score 4: 推理基本完整，关键步骤可追溯到题干或材料，小处有松懈。",
                "Score 5: 链条完整、清晰，主要结论可回溯至题干与材料，不确定处有说明。",
            ],
        },
    }

    PASS_THRESHOLD: float = 3.5

    REFLECTION_INSTRUCTION = (
        '"reflection": "<1–2 句简短反思 m：本题可迁移复用的要点或易错点（如关键鉴别依据、常见误区、证据使用方式），'
        '须基于本题材料，不复述题干>"'
    )

    # 与 Student 侧 rag_top_k 一致时可由 Board 注入；未注入则取列表前若干条
    DEFAULT_RAG_TOP_K: int = 5
    DEFAULT_MAX_SOURCE_CHARS: int = 16000
    DEFAULT_MAX_RAG_CHUNK_CHARS: int = 1500
    # 单次 unified 调用材料更长（多子指标说明叠在同一条 user 里），原文与 RAG 条默认再收紧
    DEFAULT_UNIFIED_MAX_SOURCE_CHARS: int = 2500
    DEFAULT_UNIFIED_MAX_RAG_CHUNK_CHARS: int = 500
    DEFAULT_UNIFIED_MAX_THOUGHT_CHARS: int = 1000

    @staticmethod
    def evidence_gap_suggests_summary(judge_result: Dict) -> bool:
        """证据不足（检索相关性或推理链未达标）时，下一轮打开扩展 summary 检索通道。"""
        details = judge_result.get("metric_details") or {}
        return any(
            isinstance(details.get(key), dict) and details[key].get("failed")
            for key in ("reasoning_chain", "retrieval_relevance")
        )

    @staticmethod
    def format_revision_feedback(judge_result: Dict) -> str:
        if judge_result.get("decision") == "PASS":
            return ""
        lines = [
            "Judge 未通过审核。请根据下列评审意见修订（仍需遵守系统硬性约束：不泄露题源、仅依据所给材料等）。",
        ]
        for v in judge_result.get("metric_details", {}).values():
            if v.get("failed"):
                lines.append(f"- 【{v['name']}】得分 {v['score']}（单项门槛≥{v['fail_threshold']}）：{v['reason']}")
        if not judge_result.get("failed_metrics"):
            lines.append(
                f"- 【加权总分】{judge_result.get('weighted_score')} 低于通过线 {Judge.PASS_THRESHOLD}，"
                "请整体加强答案与材料的贴合度、医学严谨性与推理完整性。"
            )
        if judge_result.get("reflection"):
            lines.append(f"- 【Judge 反思】{judge_result['reflection']}")
        return "\n".join(lines)

    @staticmethod
    def revision_focus(judge_result: Dict) -> str:
        if judge_result.get("decision") == "PASS":
            return ""
        rr = judge_result.get("metric_details", {}).get("retrieval_relevance", {})
        return "question" if rr.get("failed") else "answer"

    def __init__(
        self,
        client: AsyncOpenAI,
        token_tracker: TokenUsageTracker | None = None,
        *,
        model: Optional[str] = None,
        rag_top_k: Optional[int] = None,
        max_source_chars: Optional[int] = None,
        max_rag_chunk_chars: Optional[int] = None,
        unified_max_source_chars: Optional[int] = None,
        unified_max_rag_chunk_chars: Optional[int] = None,
        unified_max_thought_chars: Optional[int] = None,
        unified_single_call: bool = True,
        api_request_concurrency: Optional[int] = None,
    ):
        self.client = client
        self.token_tracker = token_tracker
        self.model = model if model is not None else DEFAULT_JUDGE_MODEL
        self._unified_single_call = bool(unified_single_call)
        self._metric_keys: List[str] = list(JUDGE_METRIC_KEYS)
        # Judge 模型名为 Claude 时：对每一次 chat.completions 调用全局限流（与文档单元并发解耦）
        self._api_concurrency_sem: Optional[asyncio.Semaphore] = None
        if "claude" in (self.model or "").lower():
            if api_request_concurrency is not None:
                lim = max(1, int(api_request_concurrency))
            else:
                env = os.environ.get("MEDDOX_JUDGE_CONCURRENCY", "").strip()
                lim = max(1, int(env)) if env.isdigit() else 5
            self._api_concurrency_sem = asyncio.Semaphore(lim)

        self._rag_top_k = max(1, int(rag_top_k) if rag_top_k is not None else self.DEFAULT_RAG_TOP_K)
        self._max_source = max(500, int(max_source_chars) if max_source_chars is not None else self.DEFAULT_MAX_SOURCE_CHARS)
        self._max_rag_chunk = max(
            200, int(max_rag_chunk_chars) if max_rag_chunk_chars is not None else self.DEFAULT_MAX_RAG_CHUNK_CHARS
        )

        u_src = (
            int(unified_max_source_chars)
            if unified_max_source_chars is not None
            else min(self.DEFAULT_UNIFIED_MAX_SOURCE_CHARS, self._max_source)
        )
        self._unified_max_source = max(500, min(self._max_source, u_src))
        u_rag = (
            int(unified_max_rag_chunk_chars)
            if unified_max_rag_chunk_chars is not None
            else min(self.DEFAULT_UNIFIED_MAX_RAG_CHUNK_CHARS, self._max_rag_chunk)
        )
        self._unified_max_rag_chunk = max(200, min(self._max_rag_chunk, u_rag))
        u_th = int(unified_max_thought_chars) if unified_max_thought_chars is not None else self.DEFAULT_UNIFIED_MAX_THOUGHT_CHARS
        self._unified_max_thought = max(200, min(8000, u_th))

    async def _chat_create_judge(self, *, messages: List[Dict[str, Any]]):
        kwargs: Dict[str, Any] = {"model": self.model, "messages": messages}
        if self._api_concurrency_sem is None:
            return await self.client.chat.completions.create(**kwargs)
        async with self._api_concurrency_sem:
            return await self.client.chat.completions.create(**kwargs)

    @staticmethod
    def _truncate(text: str, max_chars: int) -> str:
        t = (text or "").strip()
        if not t:
            return ""
        if len(t) <= max_chars:
            return t
        return t[: max_chars - 20] + "\n…（后文已截断）"

    @classmethod
    def _source_for_judge(cls, state: AgentState) -> str:
        core = (getattr(state, "retrieval_core_text", None) or "").strip()
        if core:
            return core
        return (state.original_text or "").strip()

    def _format_rag_top_k_block(self, state: AgentState, *, max_chunk_chars: Optional[int] = None) -> str:
        chunk_cap = max(200, self._max_rag_chunk if max_chunk_chars is None else int(max_chunk_chars))
        hits: List[Dict[str, Any]] = list(state.rag_hits or [])[: self._rag_top_k]
        if not hits:
            return f"（当前无 RAG 命中；请按「无有效检索」来打低分，除非题干本身无需检索。）\n[ 本管道期望 Top-K = {self._rag_top_k} 条 ]"

        lines: List[str] = [f"以下为学生答题时语料中向量检索的前 {len(hits)} 条（最多 {self._rag_top_k} 条），按检索顺序；评分本维度时仅看此块。"]
        for h in hits:
            if not isinstance(h, dict):
                continue
            head = str(h.get("ref", "")).strip() or "[Ref ?]"
            if h.get("rank") is not None:
                head += f" 顺序={h['rank']}"
            if h.get("score") is not None:
                head += f" sim≈{float(h['score']):.4f}"
            lines.append(f"{head}\n{self._truncate(str(h.get('text', '')), chunk_cap)}")
        return "\n\n".join(lines).strip()

    @staticmethod
    def _get_thought_process(state: AgentState) -> str:
        if isinstance(state.final_answer_json, dict):
            return str(state.final_answer_json.get("thought_process", "") or "").strip()
        return ""

    @staticmethod
    def _task_preamble() -> str:
        return (
            "【评审场景与立场】\n"
            "你在评审：医学教材/讲义语料上「根据限定材料完成的出题—答题」结果。\n"
            "- 评分应体现场景偏向：以给定材料为证据锚，判断在该场景下回答是否合理、是否可溯源。\n"
            "- 允许使用你具备的医学背景知识，但**仅**用于：发现「回答 vs 材料」明显矛盾、识别严重安全风险、"
            " 或说明「材料已足/不足」的边界；**禁止**用内部知识去洗白无材料支持的编造细节、或给脱离题干的臆断加分。\n"
        )

    def _build_prompt(self, metric_key: str, state: AgentState) -> str:
        cfg = self.METRICS[metric_key]
        question = state.current_question or ""
        answer = state.final_answer_text or ""
        source = self._truncate(self._source_for_judge(state), self._max_source)
        thought = self._get_thought_process(state)
        rag_block = self._format_rag_top_k_block(state)
        rubric_text = "\n".join([f"- {item}" for item in cfg["rubric"]])

        common_qaa = (
            f"【问题】\n{question}\n\n"
            f"【学生回答】\n{answer or '（空）'}\n\n"
            f"【原文/核心依据】（与出题节对应的材料范围；可能已截断）\n{source or '（无）'}\n"
        )

        if metric_key == "retrieval_relevance":
            eval_block = (
                common_qaa
                + f"\n【RAG 检索 Top-K 片段（本维度的唯一评分对象）】\n{rag_block}\n\n"
                + "重要：本指标**只**评价「上述 Top-K 检索片段」与【问题】的匹配度及证据覆盖；"
                "不评价学生回答的医学正确性，也不要求学生已引用 [Ref n]。\n"
            )
        elif metric_key == "medical_correctness":
            eval_block = (
                common_qaa
                + f"\n【RAG 检索 Top-K 片段（辅助：与「参考资料」范围一致，可对照；医学事实以原文为准）】\n{rag_block}\n"
                + "本指标**主要**根据【原文/核心依据】与【学生回答】核对；若 RAG 与原文有冲突，以原文为准。\n"
            )
        else:
            if not thought:
                thought = "（未提供 thought_process 或为空——本维度应严厉扣分：未展示可追溯思维链。）"
            eval_block = (
                common_qaa
                + f"【思维链 thought_process / COT】\n{thought}\n\n"
                + f"【RAG 检索 Top-K 片段（辅助：核对 COT 中的 [Ref] 等溯源是否与片段语义一致）】\n{rag_block}\n"
                + "本指标**以 thought_process 为主**评审：是否分步、跳步、反思是否有效、结论是否与题干/材料可回溯；"
                "若 COT 与【学生回答】明显不一致，应指出并减分。\n"
            )

        reflection_field = f", {self.REFLECTION_INSTRUCTION}" if metric_key == "medical_correctness" else ""
        return (
            f"{cfg['persona']}\n\n"
            f"{self._task_preamble()}\n"
            f"你的任务：仅针对指标「{cfg['name']}」打 1.0–5.0 分（可用 0.5 步长）。\n\n"
            f"【指标说明】\n{cfg['desc']}\n\n"
            f"【评分 Rubric】\n{rubric_text}\n\n"
            f"{eval_block}\n"
            f"{PROMPT_OUTPUT_ZH_ONLY}\n"
            "请严格输出 JSON，不要 Markdown，不要其它文字。格式如下：\n"
            '{"score": <1.0-5.0 数字>, "reason": "<1-3 句，必须指向本题材料或思维链中的具体可核对点，避免空泛套话>"'
            f"{reflection_field}}}\n"
        )

    def _build_unified_prompt(self, state: AgentState) -> str:
        question = state.current_question or ""
        answer = state.final_answer_text or ""
        source = self._truncate(self._source_for_judge(state), self._unified_max_source)
        thought_raw = self._get_thought_process(state)
        thought_for_prompt = self._truncate(thought_raw, self._unified_max_thought) if thought_raw else ""
        if not thought_for_prompt:
            thought_for_prompt = "（未提供 thought_process 或为空——「思维逻辑链」维度应严厉扣分：未展示可追溯思维链。）"
        rag_block = self._format_rag_top_k_block(state, max_chunk_chars=self._unified_max_rag_chunk)

        dim_blocks: List[str] = []
        for metric_key in self._metric_keys:
            cfg = self.METRICS[metric_key]
            rubric_text = "\n".join([f"- {item}" for item in cfg["rubric"]])
            dim_blocks.append(
                f"【子指标：{cfg['name']}】（JSON 键名必须为 `{metric_key}`）\n"
                f"说明：{cfg['desc']}\n"
                f"评分 Rubric（1.0–5.0，可用 0.5 步长）：\n{rubric_text}\n"
            )

        scoring_rules = (
            "【各维度打分规则（一次调用内同时完成；勿相互混淆）】\n"
            "- retrieval_relevance：只根据下方「RAG 检索 Top-K 片段」与【问题】的匹配与覆盖打分；"
            "不评价学生回答医学是否正确，也不要求学生已引用 [Ref]。\n"
            "- medical_correctness：以【原文/核心依据】为锚核对【学生回答】；RAG 仅辅助；与原文冲突以原文为准。\n"
            "- reasoning_chain：以【思维链 thought_process】为主，结合问题、回答与材料，审计 COT 完整性与可追溯性；"
            "若 COT 与【学生回答】明显不一致须指出并减分。\n"
        )

        materials = (
            f"{self._task_preamble()}\n"
            f"【问题】\n{question}\n\n"
            f"【学生回答】\n{answer or '（空）'}\n\n"
            f"【原文/核心依据】（可能已截断）\n{source or '（无）'}\n\n"
            f"【思维链 thought_process / COT】\n{thought_for_prompt}\n\n"
            f"【RAG 检索 Top-K 片段】\n{rag_block}\n"
        )

        keys_str = ", ".join(f'"{k}"' for k in self._metric_keys)
        return (
            "你是医学教材「出题—作答」场景下的综合评审专家。请在**单次评审**中同时完成下列子指标打分（每个子指标独立 1.0–5.0 分），并给出一条简短反思。\n\n"
            + "\n".join(dim_blocks)
            + "\n"
            + scoring_rules
            + "\n"
            + materials
            + f"\n{PROMPT_OUTPUT_ZH_ONLY}\n"
            "请严格输出 JSON，不要 Markdown，不要其它文字。顶层对象**必须且仅能**包含下列键："
            f'{keys_str}, "reflection"。\n'
            "每个维度键对应一个对象，格式为 "
            '{"score": <1.0-5.0 数字>, "reason": "<简短必要的原因，须可核对到题干/材料/思维链中的具体位置，避免空泛套话>"}；\n'
            f"另含 {self.REFLECTION_INSTRUCTION}。\n"
        )

    def _normalize_metric_result(self, metric_key: str, state: AgentState, raw_score: float, reason: str) -> Dict[str, Any]:
        if metric_key == "reasoning_chain" and not self._get_thought_process(state):
            raw_score = min(raw_score, 2.0)
        score = round(max(1.0, min(5.0, raw_score)) * 2) / 2
        return {"score": score, "reason": reason}

    @staticmethod
    def _parse_score(sub: Any) -> float:
        try:
            return float(sub.get("score", 3.0))
        except (AttributeError, TypeError, ValueError):
            return 3.0

    def _record_usage(self, step: str, resp: Any, state: AgentState) -> None:
        if self.token_tracker:
            self.token_tracker.record(step=step, response=resp, question_id=state.qa_id)

    async def _judge_unified(self, state: AgentState) -> tuple[List[Dict[str, Any]], str]:
        keys = self._metric_keys
        try:
            resp = await self._chat_create_judge(messages=[{"role": "user", "content": self._build_unified_prompt(state)}])
            self._record_usage("judge.unified", resp, state)
            raw = resp.choices[0].message.content
            data = json.loads(raw) if raw else None
            if not isinstance(data, dict):
                return [{"score": 3.0, "reason": "评审返回为空或非对象 JSON"} for _ in keys], ""
            out: List[Dict[str, Any]] = []
            for key in keys:
                sub = data.get(key)
                if not isinstance(sub, dict):
                    out.append({"score": 3.0, "reason": "综合评审 JSON 缺少该维度或格式错误"})
                    continue
                out.append(self._normalize_metric_result(key, state, self._parse_score(sub), str(sub.get("reason", "") or "")))
            return out, str(data.get("reflection", "") or "").strip()
        except Exception as e:
            return [{"score": 3.0, "reason": f"评审出错: {e}"} for _ in keys], ""

    async def _judge_single_metric(self, metric_key: str, state: AgentState) -> Dict[str, Any]:
        try:
            resp = await self._chat_create_judge(messages=[{"role": "user", "content": self._build_prompt(metric_key, state)}])
            self._record_usage(f"judge.{metric_key}", resp, state)
            raw = resp.choices[0].message.content
            if not raw:
                return {"score": 3.0, "reason": "评审空响应"}
            data = json.loads(raw)
            res = self._normalize_metric_result(metric_key, state, self._parse_score(data), str(data.get("reason", "") or ""))
            res["reflection"] = str(data.get("reflection", "") or "").strip()
            return res
        except Exception as e:
            return {"score": 3.0, "reason": f"评审出错: {e}"}

    async def evaluate(self, state: AgentState) -> Dict[str, Any]:
        keys = self._metric_keys
        if self._unified_single_call:
            results, reflection = await self._judge_unified(state)
        else:
            results = list(await asyncio.gather(*[self._judge_single_metric(k, state) for k in keys]))
            reflection = next((r.get("reflection", "") for r in results if r.get("reflection")), "")

        weighted_score = 0.0
        failed_metrics: List[str] = []
        metric_details: Dict[str, Dict] = {}
        for key, res in zip(keys, results):
            cfg = self.METRICS[key]
            score = float(res["score"])
            failed = score < cfg["fail_threshold"]
            metric_details[key] = {
                "name": cfg["name"],
                "score": score,
                "reason": res["reason"],
                "weight": cfg["metric_weight"],
                "fail_threshold": cfg["fail_threshold"],
                "failed": failed,
            }
            if failed:
                failed_metrics.append(cfg["name"])
            weighted_score += score * float(cfg["metric_weight"])

        decision = "FAIL" if (failed_metrics or weighted_score < self.PASS_THRESHOLD) else "PASS"
        result: Dict[str, Any] = {
            "decision": decision,
            "weighted_score": round(weighted_score, 3),
            "judge_rag_top_k": self._rag_top_k,
            "metric_scores": {k: round(float(metric_details[k]["score"]), 3) for k in keys},
            "metric_details": metric_details,
            "failed_metrics": failed_metrics,
            "reflection": reflection,
        }
        result["revision_feedback"] = Judge.format_revision_feedback(result)
        result["revision_focus"] = Judge.revision_focus(result)
        return result
