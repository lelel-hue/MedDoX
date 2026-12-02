import asyncio
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional

from openai import AsyncOpenAI

from meddox.config import MEMORY_INJECT_MIN_SCORE, PROMPT_OUTPUT_ZH_ONLY, REFLECTOR_PERIOD
from meddox.multi_agent_models import DEFAULT_REFLECTOR_MODEL
from meddox.utils.memory_bank import MemoryBank, MemoryItem

logger = logging.getLogger(__name__)

Role = Literal["planner", "examiner", "student"]

_REFLECTOR_PROMPTS = {
    "knowledge": """
你是 MedDoX 知识构建阶段（Knowledge Construction）的 Reflector。下面是最近一批题目的完整生成轨迹压缩版（出题 → 检索作答 → Judge），
其中 decision=FAIL 的为失败样本，decision=PASS 的为通过样本；每条带有 Judge 的分项失败原因与反思 m。
请据此蒸馏可复用的学习策略：
1) dont_rules：从**失败样本**中识别反复出现的错误模式（含 Planner 对段落取舍与题型 / 难度分配不当），抽象为 2–6 条「Don't」规则；
2) do_rules：从**高质量通过样本**中提炼有效的规划 / 出题 / 检索 / 推理 / 写作策略，抽象为 2–6 条「Do」规则；
3) exemplar_ids：从 decision=PASS 的样本中选出 0–2 个最具代表性的高分样本的 qa_id，作为范例保留。
要求：规则是可直接注入 Planner / Examiner / Student 提示词的短句，每条不超过 80 字，不复述教材原文；
规则须帮助在**仅据教材段可核对**的前提下生成更易通过评审的题与答案。
""",
    "clinical": """
你是 MedDoX 临床整合阶段（Clinical Integration）的 Reflector。下面是最近一批临床病例的完整生成轨迹压缩版
（病例命制 → 外证检索作答 → Consistency Refiner → Judge），decision=FAIL 的为失败样本，decision=PASS 的为通过样本；
每条带有 Judge 的分项失败原因与反思 m。请据此蒸馏可复用的学习策略：
1) dont_rules：从**失败样本**中识别反复出现的错误模式（如段落证据不足仍被选入、病例不可判分、外证与核心依据冲突、推理跳步），抽象为 2–6 条「Don't」规则；
2) do_rules：从**高质量通过样本**中提炼有效策略（如适合命制病例的段落特征、鉴别诊断的组织方式、引用规范、信息不足时的处理），抽象为 2–6 条「Do」规则；
3) exemplar_ids：从 decision=PASS 的样本中选出 0–2 个最具代表性的高分样本的 qa_id，作为范例保留。
要求：规则是可直接注入 Planner / Examiner / Student 提示词的短句，每条不超过 80 字，不复述教材原文。
""",
}

_REFLECTOR_OUTPUT = (
    '只输出 JSON，格式：{"dont_rules": ["..."], "do_rules": ["..."], "exemplar_ids": ["qa_id", ...]}'
)


def _compact_ws(s: str) -> str:
    s = re.sub(r"[ \t]+", " ", (s or "").strip())
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def _truncate_chars(s: str, limit: int) -> str:
    s = s or ""
    if len(s) <= limit:
        return s
    return s[: max(0, limit - 3)] + "..."


@dataclass
class Episode:
    qa_id: str
    task_type: str
    difficulty: str
    question: str
    decision: str
    weighted_score: float = 0.0
    failed_metrics: List[str] = field(default_factory=list)
    revision_focus: str = ""
    revision_feedback: str = ""
    reflection: str = ""
    answer: str = ""
    ts: int = field(default_factory=lambda: int(time.time()))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def reflector_chat_messages(*, stage: str, episodes: List[Episode]) -> List[Dict[str, str]]:
    payload = [
        {
            "qa_id": e.qa_id,
            "task_type": e.task_type,
            "difficulty": e.difficulty,
            "decision": e.decision,
            "weighted_score": e.weighted_score,
            "failed_metrics": e.failed_metrics,
            "revision_focus": e.revision_focus,
            "judge_feedback": _truncate_chars(e.revision_feedback, 280),
            "judge_reflection": _truncate_chars(e.reflection, 160),
            "question": _truncate_chars(e.question, 200),
            "answer": _truncate_chars(e.answer, 240) if e.decision == "PASS" else "",
        }
        for e in episodes
    ]
    content = _truncate_chars(json.dumps(payload, ensure_ascii=False), 6000)
    return [
        {"role": "user", "content": _compact_ws(_REFLECTOR_PROMPTS[stage]) + f"\n{PROMPT_OUTPUT_ZH_ONLY}\n{_REFLECTOR_OUTPUT}"},
        {"role": "user", "content": f"最近轨迹（JSON，已截断）：\n{content}"},
    ]


class Reflector:
    """
    Reflector：跨样本积累可复用的学习策略。

    - 批量记录完整生成轨迹（每条含 Judge 评分、失败原因与反思 m）；
    - 每累积 K 条轨迹，调用 LLM 蒸馏：失败样本 → Don't 规则；高质量样本 → Do 规则；
      并保留代表性高分样本作为范例；
    - 全部写入记忆库 M（MemoryBank），后续按当前生成状态检索并注入 Planner / Examiner / Student 提示词
      （对应 Algorithm E.1/E.2 中的 Planner(x, M)、Examiner(·, M)、Student(q, C, M)）。
    """

    def __init__(
        self,
        *,
        period: int = REFLECTOR_PERIOD,
        max_recent_episodes: int = 60,
        prompt_budget_chars_planner: int = 1000,
        prompt_budget_chars_examiner: int = 1600,
        prompt_budget_chars_student: int = 1200,
        top_k_rules: int = 2,
        top_k_exemplars: int = 1,
        min_score: float = MEMORY_INJECT_MIN_SCORE,
        item_max_chars: int = 260,
        embedding_model_path: Optional[str] = None,
        memory_path: Optional[str] = None,
        model: Optional[str] = None,
        stage: str = "knowledge",
    ):
        self.period = max(1, int(period))
        self.max_recent_episodes = max(self.period, int(max_recent_episodes))
        self.prompt_budget_chars_planner = int(prompt_budget_chars_planner)
        self.prompt_budget_chars_examiner = int(prompt_budget_chars_examiner)
        self.prompt_budget_chars_student = int(prompt_budget_chars_student)
        self.top_k_rules = int(top_k_rules)
        self.top_k_exemplars = int(top_k_exemplars)
        self.min_score = float(min_score)
        self.item_max_chars = int(item_max_chars)
        self.model = model or DEFAULT_REFLECTOR_MODEL
        self.stage = "clinical" if (stage or "").strip().lower() in ("clinical", "ci") else "knowledge"

        self._recent: List[Episode] = []
        self._pending: List[Episode] = []
        self._stats: Dict[str, int] = {"episodes_total": 0, "reflections_total": 0}
        self._lock = asyncio.Lock()
        self._memory = MemoryBank(embedding_model_path=embedding_model_path)
        self._memory_path = memory_path
        if self._memory_path:
            try:
                self._memory.load_json(self._memory_path)
            except Exception:
                logger.warning("Reflector: failed to load memory bank from %s", self._memory_path)

    # -----------------------------
    # Recording trajectories
    # -----------------------------
    def _push(self, ep: Episode) -> None:
        self._recent.append(ep)
        self._recent = self._recent[-self.max_recent_episodes :]
        self._pending.append(ep)
        self._pending = self._pending[-3 * self.period :]
        self._stats["episodes_total"] += 1

    def record_exception(self, *, qa_id: str, question: str, err: str, task_type: str = "", difficulty: str = "") -> None:
        self._push(
            Episode(
                qa_id=qa_id or "",
                task_type=task_type or "",
                difficulty=difficulty or "",
                question=_truncate_chars(_compact_ws(question), 500),
                decision="EXCEPTION",
                failed_metrics=["SystemError"],
                revision_feedback=_truncate_chars(_compact_ws(err), 600),
            )
        )

    def record_outcome(self, state: Any, judge_res: Dict[str, Any]) -> Episode:
        decision = str(judge_res.get("decision", "") or "")
        try:
            weighted = float(judge_res.get("weighted_score", 0.0))
        except (TypeError, ValueError):
            weighted = 0.0
        failed = [str(x) for x in (judge_res.get("failed_metrics") or []) if str(x).strip()]
        ep = Episode(
            qa_id=str(getattr(state, "qa_id", "") or ""),
            task_type=str(getattr(state, "task_type", "") or ""),
            difficulty=str(getattr(state, "difficulty", "") or ""),
            question=_truncate_chars(_compact_ws(getattr(state, "current_question", "") or ""), 700),
            decision=decision,
            weighted_score=weighted,
            failed_metrics=failed,
            revision_focus=str(judge_res.get("revision_focus", "") or ""),
            revision_feedback=_truncate_chars(_compact_ws(str(judge_res.get("revision_feedback", "") or "")), 900),
            reflection=_truncate_chars(_compact_ws(str(judge_res.get("reflection", "") or "")), 300),
            answer=_truncate_chars(_compact_ws(getattr(state, "final_answer_text", "") or ""), 900),
        )
        self._push(ep)
        return ep

    # -----------------------------
    # Batched LLM reflection
    # -----------------------------
    async def reflect(self, client: Optional[AsyncOpenAI]) -> Optional[Dict[str, Any]]:
        """M ← Reflector(E_x, M)：待处理轨迹达到 K 条时蒸馏 Do / Don't 规则与范例并写入记忆库。"""
        if client is None or len(self._pending) < self.period:
            return None
        async with self._lock:
            if len(self._pending) < self.period:
                return None
            window = list(self._pending)
            try:
                res = await client.chat.completions.create(
                    model=self.model,
                    messages=reflector_chat_messages(stage=self.stage, episodes=window),
                    response_format={"type": "json_object"},
                )
                data = json.loads(res.choices[0].message.content or "{}")
            except Exception as exc:
                logger.warning("Reflector: reflection call failed, will retry with the next batch: %s", exc)
                return None
            if not isinstance(data, dict):
                return None
            done = {id(e) for e in window}
            self._pending = [e for e in self._pending if id(e) not in done]
            added = self._write_memory(window, data)
            self._stats["reflections_total"] += 1
            if self._memory_path:
                try:
                    self._memory.save_json(self._memory_path)
                except Exception:
                    logger.warning("Reflector: failed to save memory bank to %s", self._memory_path)
            return added

    @staticmethod
    def _clean_list(raw: Any) -> List[str]:
        if not isinstance(raw, list):
            return []
        return [_truncate_chars(_compact_ws(str(x)), 160) for x in raw if _compact_ws(str(x))][:6]

    def _write_memory(self, window: List[Episode], data: Dict[str, Any]) -> Dict[str, int]:
        ts = int(time.time())
        existing = {it.text for it in self._memory.items}
        items: List[MemoryItem] = []
        for rule_type, key in (("dont", "dont_rules"), ("do", "do_rules")):
            for i, text in enumerate(self._clean_list(data.get(key)), start=1):
                prefix = "Don't：" if rule_type == "dont" else "Do："
                body = text if text.startswith(prefix) else prefix + text
                if body in existing:
                    continue
                items.append(
                    MemoryItem(
                        item_id=f"{rule_type}_{ts}_{i}",
                        kind="rule",
                        text=_truncate_chars(body, self.item_max_chars),
                        meta={"type": rule_type, "stage": self.stage, "window": len(window)},
                    )
                )

        passed = {e.qa_id: e for e in window if e.decision == "PASS" and e.question}
        chosen = [passed[q] for q in (data.get("exemplar_ids") or []) if isinstance(q, str) and q in passed][:2]
        for e in chosen:
            text = f"Q：{_truncate_chars(e.question, 160)}\nA（要点）：{_truncate_chars(e.answer, 160)}"
            if e.reflection:
                text += f"\n要点：{_truncate_chars(e.reflection, 100)}"
            items.append(
                MemoryItem(
                    item_id=f"ex_{ts}_{e.qa_id}",
                    kind="exemplar",
                    text=_truncate_chars(_compact_ws(text), self.item_max_chars),
                    meta={"qa_id": e.qa_id, "stage": self.stage, "weighted_score": e.weighted_score},
                )
            )
        self._memory.add_many(items)
        return {
            "added_rules": sum(1 for it in items if it.kind == "rule"),
            "added_exemplars": sum(1 for it in items if it.kind == "exemplar"),
        }

    # -----------------------------
    # Memory retrieval + prompt injection
    # -----------------------------
    def build_prompt_addition(self, *, role: Role, state: Any) -> str:
        """按当前生成状态从记忆库检索 Top-k Do/Don't 规则与范例，低于相似度阈值则不注入。

        role="planner" 时 state 只需提供 ``original_text``（文档单元 x）。
        """
        task_type = str(getattr(state, "task_type", "") or "")
        difficulty = str(getattr(state, "difficulty", "") or "")
        paragraph = str(getattr(state, "original_text", "") or "")
        question = str(getattr(state, "current_question", "") or "")
        clinical = self.stage == "clinical"

        if role == "planner":
            query = paragraph[:1500]
            query += " 临床病例 证据充分 可编病例 段落取舍" if clinical else " 可学习医学知识 题型 难度 段落取舍"
            budget = self.prompt_budget_chars_planner
        elif role == "examiner":
            query = f"{task_type} {difficulty}\n{paragraph}"
            if clinical:
                query += " 临床病例 开放式 诊断 鉴别 可验证 可判分 参考推理"
            budget = self.prompt_budget_chars_examiner
        else:
            query = f"{task_type} {difficulty}\n{question}\n{paragraph[:500]}"
            if clinical:
                query += " summary RAG [Ref] 外证 鉴别 核心依据 溯源"
            budget = self.prompt_budget_chars_student
        query = _truncate_chars(_compact_ws(query), 1800)

        rules = self._memory.search(query, kind="rule", top_k=self.top_k_rules, min_score=self.min_score)
        exemplars = self._memory.search(query, kind="exemplar", top_k=self.top_k_exemplars, min_score=self.min_score)
        if not rules and not exemplars:
            return ""

        stage_label = "临床整合" if clinical else "知识构建"
        lines: List[str] = [f"【Reflector 记忆注入 · {stage_label} · {role.capitalize()}】"]
        if rules:
            lines.append("Do / Don't 规则：")
            lines += [f"- {_truncate_chars(_compact_ws(str(h.get('text', ''))), self.item_max_chars)}" for h in rules]
        if exemplars:
            lines.append("高分范例：")
            lines += [f"- {_truncate_chars(_compact_ws(str(h.get('text', ''))), self.item_max_chars)}" for h in exemplars]
        return _truncate_chars("\n".join(lines) + "\n", budget)

    # -----------------------------
    # Persistence
    # -----------------------------
    def restore_exported(self, data: Dict[str, Any]) -> None:
        """恢复一次运行落盘的 Reflector 状态，便于同一批抽样续跑。"""
        if not isinstance(data, dict):
            return
        stats = data.get("stats") if isinstance(data.get("stats"), dict) else {}
        self._stats.update({k: int(v) for k, v in stats.items() if isinstance(v, (int, float))})
        fields = set(Episode.__dataclass_fields__)
        self._recent = [Episode(**{k: v for k, v in raw.items() if k in fields}) for raw in data.get("recent_episodes") or [] if isinstance(raw, dict)]
        self._pending = [Episode(**{k: v for k, v in raw.items() if k in fields}) for raw in data.get("pending_episodes") or [] if isinstance(raw, dict)]
        bank = data.get("memory_bank") if isinstance(data.get("memory_bank"), dict) else {}
        self._memory.load_items(bank.get("items") or [])

    def export_memory(self) -> Dict[str, Any]:
        return {
            "stats": dict(self._stats),
            "recent_episodes": [e.to_dict() for e in self._recent],
            "pending_episodes": [e.to_dict() for e in self._pending],
            "memory_bank": {"items": [it.to_dict() for it in self._memory.items]},
            "memory_bank_path": self._memory_path,
            "retrieval_config": {
                "top_k_rules": self.top_k_rules,
                "top_k_exemplars": self.top_k_exemplars,
                "min_score": self.min_score,
                "item_max_chars": self.item_max_chars,
            },
        }
