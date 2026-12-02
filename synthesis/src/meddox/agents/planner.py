import json
import random
from typing import Any, Dict, List, Optional, Sequence, Set

from openai import AsyncOpenAI

from meddox.config import (
    DIFFICULTY_SPECS,
    MEDICAL_TASKS,
    PROMPT_OUTPUT_ZH_ONLY,
    cap_planner_plan_items_by_text_len,
)
from meddox.multi_agent_models import DEFAULT_PLANNER_MODEL
from meddox.planning.dynamic_constraint_matrix import (
    normalize_density,
    normalize_knowledge_types,
)
from meddox.utils.token_usage import TokenUsageTracker

_CLINICAL_SUITABILITY_REASON_MAX_CHARS = 72


def _memory_block(memory_context: str) -> str:
    mem = (memory_context or "").strip()
    if not mem:
        return ""
    return (
        f"{mem}\n"
        "（以上为 Reflector 从此前生成轨迹中总结的规则与范例，请参考其判断段落取舍与规划；与本提示中的硬性约束冲突时以约束为准。）"
    )


class Planner:
    """
    Planner：p ← Planner(x, M)。

    - Knowledge Construction：判断文档单元 x 是否包含可学习的医学知识，并分配题型与难度（``plan_samples``）；
    - Clinical Integration：判断 x 是否提供足以支撑病例式临床推理的上下文证据（``evaluate_clinical_suitability``）。

    两个入口都接收 ``memory_context``：由 Reflector 从记忆库 M 按 x 检索得到的 Do / Don't 规则与范例。
    """

    def __init__(
        self,
        client: AsyncOpenAI,
        token_tracker: TokenUsageTracker | None = None,
        *,
        model: Optional[str] = None,
    ):
        self.client = client
        self.token_tracker = token_tracker
        self.model = model if model is not None else DEFAULT_PLANNER_MODEL

    async def plan_samples(
        self,
        text: str,
        *,
        constraint_matrix_enabled: bool = False,
        extraction_ok: bool = True,
        density: Optional[str] = None,
        knowledge_types: Optional[List[str]] = None,
        allowed_tasks: Optional[Sequence[str]] = None,
        allowed_difficulties: Optional[Sequence[str]] = None,
        min_plan_items: int = 3,
        max_plan_items: int = 6,
        target_pass_count: Optional[int] = None,
        task_key_allowlist: Optional[Sequence[str]] = None,
        memory_context: str = "",
    ) -> Dict:
        planner_task_keys: List[str] = list(MEDICAL_TASKS.keys())
        if task_key_allowlist:
            _flt = [t for t in task_key_allowlist if t in MEDICAL_TASKS]
            if _flt:
                planner_task_keys = _flt
        task_keys = planner_task_keys
        planner_narrow: bool = bool(
            task_key_allowlist
            and any(t for t in (task_key_allowlist or []) if t in MEDICAL_TASKS)
        )
        min_plan_items = max(1, int(min_plan_items))
        max_plan_items = max(min_plan_items, int(max_plan_items))
        min_plan_items, max_plan_items = cap_planner_plan_items_by_text_len(
            text, min_items=min_plan_items, max_items=max_plan_items
        )
        ktypes = normalize_knowledge_types(knowledge_types or [])
        d_canon = normalize_density(density)

        allowed_task_set: Optional[Set[str]] = set(allowed_tasks) if allowed_tasks is not None else None
        allowed_diff_set: Optional[Set[str]] = set(allowed_difficulties) if allowed_difficulties is not None else None

        matrix_active = bool(
            constraint_matrix_enabled and extraction_ok and allowed_task_set is not None and allowed_diff_set is not None
        )

        def _snapshot(extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            snap: Dict[str, Any] = {
                "constraint_matrix_enabled": constraint_matrix_enabled,
                "extraction_ok": extraction_ok,
                "density": d_canon or density,
                "knowledge_types": ktypes,
                "allowed_tasks": sorted(allowed_task_set) if allowed_task_set is not None else None,
                "allowed_difficulties": sorted(allowed_diff_set) if allowed_diff_set is not None else None,
                "planner_min_groups": min_plan_items,
                "planner_max_groups": max_plan_items,
                "target_pass_count": target_pass_count,
                "planner_task_key_allowlist": list(task_keys) if planner_narrow else None,
            }
            if extra:
                snap.update(extra)
            return snap

        if matrix_active and not allowed_task_set:
            return {
                "score": 2,
                "reason": "动态约束矩阵：当前段落的知识类型与信息密度组合下，不存在任何允许的任务类型，跳过样本规划。",
                "sample_plan": [],
                "constraint_snapshot": _snapshot(),
            }

        if matrix_active:
            ex_tasks = [t for t in task_keys if t in allowed_task_set]
            task_subset = {k: MEDICAL_TASKS[k] for k in ex_tasks}
            diff_subset = {d: DIFFICULTY_SPECS[d] for d in allowed_diff_set if d in DIFFICULTY_SPECS}
            example_tasks = ex_tasks[:2] if len(ex_tasks) >= 2 else (ex_tasks + [ex_tasks[0]])[:2]
            diff_list = sorted(allowed_diff_set)
            d0 = diff_list[0] if diff_list else "适中"
            d1 = diff_list[min(1, len(diff_list) - 1)] if diff_list else "适中"
            example_plan = [
                {"task": example_tasks[0], "difficulty": d0},
                {"task": example_tasks[1], "difficulty": d1},
            ]
            constraint_block = f"""
【段落信息画像（已由独立抽取模型给出，请视为事实约束）】
- 信息密度：{d_canon or density}
- 知识实体类型：{json.dumps(ktypes, ensure_ascii=False)}

【动态约束矩阵（必须遵守）】
你只能规划满足以下集合的样本；**禁止**使用集合外的 task 或 difficulty（否则样本将被丢弃）：
- 允许的 task（key 必须完全相等）：{json.dumps(ex_tasks, ensure_ascii=False)}
- 允许的 difficulty：{json.dumps(sorted(allowed_diff_set), ensure_ascii=False)}

【本步可用的任务类型子集】：{json.dumps(task_subset, ensure_ascii=False)}
【本步可用的难度子集】：{json.dumps(diff_subset, ensure_ascii=False)}
""".strip()
        else:
            ex = task_keys
            task_subset = {k: MEDICAL_TASKS[k] for k in ex}
            diff_subset = DIFFICULTY_SPECS
            t0, t1 = ex[0], (ex[1] if len(ex) > 1 else ex[0])
            example_plan = [
                {"task": t0, "difficulty": "困难"},
                {"task": t1, "difficulty": "适中"},
            ]
            constraint_block = ""
            if ktypes or d_canon:
                constraint_block = f"""
【段落信息画像（已由独立抽取模型给出，仅供参考；本步不启用矩阵硬过滤）】
- 信息密度：{d_canon or density or "（未识别）"}
- 知识实体类型：{json.dumps(ktypes, ensure_ascii=False)}
""".strip()

        matrix_req_line = (
            "5. **若启用动态约束矩阵**：sample_plan 中每一条的 task 与 difficulty 必须同时落在允许集合内。\n"
            if matrix_active
            else ""
        )
        target_hint = (
            f"当前 chunk 的目标 PASS 数约为 {int(target_pass_count)}，请围绕该目标给出参数组合。"
            if target_pass_count is not None
            else "请基于文本复杂度给出合理数量的参数组合。"
        )
        memory_block = _memory_block(memory_context)
        _t0 = task_keys[0]
        _t1 = task_keys[1] if len(task_keys) > 1 else task_keys[0]
        if planner_narrow:
            strategy_block = f"""3. **策略**（可验证 knowledge 导向：**不要**安排病例式诊断/鉴别诊断、也不要开放「请给首诊/首治」类临床推断；**只**能使用上表列出的任务 key）：
   - 从原文**可直引**的疾病机制、风险与并发症/禁忌、可列举的征象、监测要点出发设计考点；避免虚构完整患者叙事、多项检查与多跳未写明鉴别。
   - 在「{_t0}」与「{_t1}」之间**轮换**或**分散**安排，并搭配不同难度，保持组合多样化。
   - 若段内明显偏病理生理/药理学机制，可**多**安排「{_t0}」；若**原文**明确列举不良反应、监护、预后等，可安排「{_t1}」。
   - {target_hint}""".strip()
        else:
            strategy_block = f"""3. **策略**：
   - 优先选择能考察文本核心临床决策、鉴别诊断、用药细节的考点。
   - 组合应多样化（任务类型、难度尽量分散）。
   - 如果文本适合推理/诊断，多安排 '{_t0}'。
   - 如果文本包含治疗方案/用药，安排 '{_t1}'。
   - {target_hint}""".strip()

        prompt = f"""
你是一名医学训练数据合成负责人。请阅读以下文本片段，并规划问答样本生成方案。
{PROMPT_OUTPUT_ZH_ONLY}

【文本片段】：{text[:1500]}...
{constraint_block}
{memory_block}

【可用任务类型（task 字段必须使用以下 key 之一）】：{json.dumps(task_subset, ensure_ascii=False)}
【可用难度】：{json.dumps(diff_subset, ensure_ascii=False)}

【要求】：
1. 评分 (0-5)。< 3 分表示无数据合成价值（如目录、版权声明等），直接返回空计划。
2. 如果有价值，请设计 **{min_plan_items} 到 {max_plan_items} 个** 最适合该文本内容的具体样本配置（用于后续生成问答训练样本）。
{strategy_block}
4. **task 字段的值必须严格等于上方"可用任务类型"的某个 key，不可自行编造任务名。**
{matrix_req_line}
输出 JSON 格式（不要解释过程，不要输出多余字段）:
{{
    "score": 4,
    "reason": "不超过20字的简要说明",
    "sample_plan": {json.dumps(example_plan, ensure_ascii=False)}
}}
""".strip()

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            if self.token_tracker:
                self.token_tracker.record(
                    step="planner.plan_samples",
                    response=response,
                    metadata={
                        "text_preview_len": min(len(text), 1500),
                        "matrix_active": matrix_active,
                        "memory_injected": bool(memory_block),
                    },
                )
            result = json.loads(response.choices[0].message.content)
            self._validate_plan(result)
            self._canonicalize_plan_difficulties(result)
            if planner_narrow:
                self._enforce_planner_task_allowlist(result, planner_task_keys)
            if matrix_active and allowed_task_set and allowed_diff_set:
                self._filter_plan_to_constraints(result, allowed_task_set, allowed_diff_set)
            self._trim_plan_size(result, min_plan_items=min_plan_items, max_plan_items=max_plan_items)
            result["constraint_snapshot"] = _snapshot()
            return result
        except Exception as e:
            print(f"Planner Error: {e}")
            fb_tasks = list(allowed_task_set) if matrix_active and allowed_task_set else task_keys
            fb_diffs = list(allowed_diff_set) if matrix_active and allowed_diff_set else ["适中"]
            return {
                "score": 3,
                "sample_plan": [
                    {
                        "task": fb_tasks[i % len(fb_tasks)],
                        "difficulty": fb_diffs[i % len(fb_diffs)],
                    }
                    for i in range(3)
                ],
                "constraint_snapshot": _snapshot({"planner_error": str(e)}),
            }


    async def evaluate_clinical_suitability(self, text: str, *, memory_context: str = "") -> Dict[str, Any]:
        """
        Clinical Integration 阶段：判断文档窗口是否提供足以支撑病例式临床推理的上下文证据。
        返回 dict: suitable (bool), score (1-5), reason (str)。
        """
        t = (text or "").strip()
        preview = t[:5000]
        memory_block = _memory_block(memory_context)
        prompt = f"""
你是一名医学教材数据策划。判断下面「教材段落」是否适合命制**临床病例式开放问答题**（给出患者简况、症状体征、检查等，要求答题者做出**可据材料核对的**主要诊断或关键鉴别结论）。

{PROMPT_OUTPUT_ZH_ONLY}
**不适合**举例：纯机制/分子通路/无临床情境的纯理论阐述；仅概念定义与列举、无诊疗线索；过短无法支撑自洽、可评分的病例设问。
**适合**举例：含临床表现、诊断标准、检查解读、治疗原则等，可**严格依据段落信息**编出短病例并唯一或明确判分。

【段落】
{preview}

{memory_block}

**输出要求**：仅一个 JSON 对象，键只能是 suitable、score、reason；不要 Markdown、不要分析过程、不要多余字段。
- reason：不超过 20 个字的一句话结论（例如「有症状与诊断要点可用」或「纯机制无病例线索」）。
- 禁止输出「思考」「推理」「首先」等长篇说明；禁止重复段落内容。

示例：{{"suitable":true,"score":4,"reason":"含临床表现与诊断标准可编病例"}}
""".strip()
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            if self.token_tracker:
                self.token_tracker.record(
                    step="planner.clinical_suitability",
                    response=response,
                    metadata={"text_len": len(t), "memory_injected": bool(memory_block)},
                )
            data = json.loads(response.choices[0].message.content)
        except Exception as e:  # noqa: BLE001
            return {
                "suitable": False,
                "score": 1,
                "reason": f"评估失败，保守拒绝: {e}",
            }
        score = int(data.get("score", 0) or 0)
        score = max(1, min(5, score))
        suitable = bool(data.get("suitable", False)) and score >= 3
        reason = str(data.get("reason", "") or "").strip()
        if len(reason) > _CLINICAL_SUITABILITY_REASON_MAX_CHARS:
            reason = reason[: _CLINICAL_SUITABILITY_REASON_MAX_CHARS - 1] + "…"
        return {
            "suitable": suitable,
            "score": score,
            "reason": reason,
        }

    @staticmethod
    def _validate_plan(result: Dict) -> None:
        """修正 LLM 返回的 task 字段，确保与 MEDICAL_TASKS key 严格匹配"""
        valid_keys = set(MEDICAL_TASKS.keys())
        for item in result.get("sample_plan", []):
            if not isinstance(item, dict):
                continue
            task = item.get("task", "")
            if task not in valid_keys:
                matched = _fuzzy_match_task(task, valid_keys)
                item["task"] = matched
            if "style" not in item:
                item["style"] = ""

    @staticmethod
    def _canonicalize_plan_difficulties(result: Dict) -> None:
        """常见别名映射到 DIFFICULTY_SPECS 的 key。"""
        alias = {"中等": "适中", "极难": "困难"}
        for item in result.get("sample_plan", []) or []:
            d = str(item.get("difficulty", "") or "").strip()
            item["difficulty"] = alias.get(d, d)

    @staticmethod
    def _enforce_planner_task_allowlist(
        result: Dict[str, Any], allowed: Sequence[str]
    ) -> None:
        allow = [t for t in allowed if t in MEDICAL_TASKS]
        if not allow:
            return
        allowed_set = set(allow)
        for item in result.get("sample_plan", []) or []:
            if not isinstance(item, dict):
                continue
            t = item.get("task", "")
            if t not in allowed_set:
                item["task"] = allow[0]

    @staticmethod
    def _filter_plan_to_constraints(result: Dict, allowed_tasks: Set[str], allowed_difficulties: Set[str]) -> None:
        """丢弃矩阵不允许的条目；若全部丢弃则压低 score。"""
        plan = result.get("sample_plan", []) or []
        kept: List[Dict[str, Any]] = []
        for item in plan:
            if not isinstance(item, dict):
                continue
            t = item.get("task", "")
            d = str(item.get("difficulty", "") or "").strip()
            if t in allowed_tasks and d in allowed_difficulties:
                kept.append(item)
        result["sample_plan"] = kept
        if not kept:
            result["score"] = min(int(result.get("score", 3) or 0), 2)
            prev = str(result.get("reason", "") or "")
            suffix = "（已由动态约束矩阵过滤掉全部违规项。）"
            result["reason"] = (prev + suffix).strip() if prev else suffix.strip("（）")

    @staticmethod
    def _trim_plan_size(result: Dict[str, Any], *, min_plan_items: int, max_plan_items: int) -> None:
        plan = [x for x in (result.get("sample_plan", []) or []) if isinstance(x, dict)]
        if len(plan) > max_plan_items:
            result["sample_plan"] = plan[:max_plan_items]
            return
        if len(plan) >= min_plan_items:
            result["sample_plan"] = plan
            return
        if not plan:
            result["sample_plan"] = []
            return
        # 规划条目不足时，循环复用已有组合补齐最小值
        idx = 0
        padded = plan[:]
        while len(padded) < min_plan_items:
            base = dict(plan[idx % len(plan)])
            padded.append(base)
            idx += 1
        result["sample_plan"] = padded[:max_plan_items]

    @staticmethod
    def build_random_plan(
        *,
        task_keys: Sequence[str],
        difficulty_keys: Sequence[str],
        styles: Sequence[str],
        n_items: int,
        exclude_configs: Optional[Set[str]] = None,
    ) -> List[Dict[str, str]]:
        """当 planner 配置耗尽时，基于可用矩阵做随机参数兜底。"""
        n_items = max(1, int(n_items))
        tasks = [str(x).strip() for x in task_keys if str(x).strip()]
        diffs = [str(x).strip() for x in difficulty_keys if str(x).strip()]
        sty = [str(x).strip() for x in styles if str(x).strip()]
        if not sty:
            sty = [""]
        if not tasks or not diffs:
            return []

        exclude = set(exclude_configs or set())
        all_combos: List[tuple[str, str, str]] = []
        for t in tasks:
            for d in diffs:
                for s in sty:
                    sig = f"{t}||{d}||{s}"
                    if sig not in exclude:
                        all_combos.append((t, d, s))
        if not all_combos:
            # 全部组合都用过时允许复用，避免卡死
            all_combos = [(t, d, s) for t in tasks for d in diffs for s in sty]

        random.shuffle(all_combos)
        picked = all_combos[:n_items]
        if len(picked) < n_items:
            while len(picked) < n_items:
                picked.append(random.choice(all_combos))
        return [{"task": t, "difficulty": d, "style": s} for (t, d, s) in picked]


def _fuzzy_match_task(task: str, valid_keys: set) -> str:
    task_lower = task.lower().strip()
    for key in valid_keys:
        if key.lower() in task_lower or task_lower in key.lower():
            return key
    first_word = task.split()[0].lower() if task.split() else ""
    for key in valid_keys:
        if key.lower().startswith(first_word):
            return key
    return list(valid_keys)[0]
