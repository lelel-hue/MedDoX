"""
动态约束矩阵：根据段落「信息密度」与「知识实体类型」限制 Planner 可选的 task 与 difficulty。
"""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

# 与实体抽取 Prompt 中枚举保持一致（模型必须从中多选）
KNOWLEDGE_TYPE_LABELS: Tuple[str, ...] = (
    "概念与定义",
    "临床表现与体征",
    "诊断与鉴别诊断",
    "用药与治疗方案",
    "病理与生理机制",
    "风险、禁忌与并发症",
)

# 下列类型在 _tasks_from_knowledge_types 中有「题型」显式映射；其余（当前仅「概念与定义」）不收紧为 ∅，允许全 MEDICAL_TASKS。
KNOWLEDGE_TYPES_WITH_EXPLICIT_TASK_MAP: FrozenSet[str] = frozenset(
    {
        "临床表现与体征",
        "诊断与鉴别诊断",
        "用药与治疗方案",
        "病理与生理机制",
        "风险、禁忌与并发症",
    }
)

_DENSITY_ALIASES = {
    "低": "低",
    "中": "中",
    "高": "高",
    "low": "低",
    "medium": "中",
    "high": "高",
    "l": "低",
    "m": "中",
    "h": "高",
}

# 英文 / 简写 → 规范中文类型（用于纠正模型输出）
_KTYPE_ALIASES: Tuple[Tuple[str, str], ...] = (
    ("concept", "概念与定义"),
    ("definition", "概念与定义"),
    ("临床", "临床表现与体征"),
    ("manifestation", "临床表现与体征"),
    ("sign", "临床表现与体征"),
    ("symptom", "临床表现与体征"),
    ("诊断", "诊断与鉴别诊断"),
    ("鉴别", "诊断与鉴别诊断"),
    ("differential", "诊断与鉴别诊断"),
    ("用药", "用药与治疗方案"),
    ("治疗", "用药与治疗方案"),
    ("剂量", "用药与治疗方案"),
    ("treatment", "用药与治疗方案"),
    ("dosage", "用药与治疗方案"),
    ("病理", "病理与生理机制"),
    ("机制", "病理与生理机制"),
    ("pathophysiology", "病理与生理机制"),
    ("mechanism", "病理与生理机制"),
    ("风险", "风险、禁忌与并发症"),
    ("禁忌", "风险、禁忌与并发症"),
    ("并发症", "风险、禁忌与并发症"),
    ("risk", "风险、禁忌与并发症"),
)


def normalize_density(raw: Any) -> Optional[str]:
    """返回规范值「低」「中」「高」，无法识别则 None。"""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    key = s.lower()
    if key in _DENSITY_ALIASES:
        return _DENSITY_ALIASES[key]
    if s in _DENSITY_ALIASES:
        return _DENSITY_ALIASES[s]
    return None


def normalize_knowledge_types(raw: Any) -> List[str]:
    """将模型输出规范为 KNOWLEDGE_TYPE_LABELS 的子集（去重保序）。"""
    if not isinstance(raw, list):
        return []
    seen: Set[str] = set()
    out: List[str] = []
    canonical_set = set(KNOWLEDGE_TYPE_LABELS)

    for item in raw:
        s = str(item or "").strip()
        if not s:
            continue
        if s in canonical_set:
            norm = s
        else:
            norm = _fuzzy_knowledge_type(s)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def _fuzzy_knowledge_type(s: str) -> Optional[str]:
    sl = s.lower()
    for label in KNOWLEDGE_TYPE_LABELS:
        if s == label or label in s or s in label:
            return label
    for needle, label in _KTYPE_ALIASES:
        if needle in sl or needle in s:
            return label
    return None


def _tasks_from_knowledge_types(knowledge_types: Iterable[str]) -> Set[str]:
    """
    维度 B：由知识类型推导允许的 task key（与 config.MEDICAL_TASKS 一致）。

    段落常为混合知识形态；原先仅有少数类型映射到题型，「概念与定义」等会得到 ∅，
    导致动态矩阵整条否决。现规则：若含任一**未**单独绑定题型的知识维度（如「概念与定义」），
    则不再收紧，退回允许全部题型（仍受密度维度的 task/difficulty 约束）。
    """
    from meddox.config import MEDICAL_TASKS

    kt: Set[str] = set(knowledge_types)
    if not kt:
        return set()

    tasks: Set[str] = set()
    if "诊断与鉴别诊断" in kt or "临床表现与体征" in kt:
        tasks.add("Clinical Diagnosis")
    if "用药与治疗方案" in kt:
        tasks.add("Treatment Plan")
    if "病理与生理机制" in kt:
        tasks.add("Pathophysiology")
    if "风险、禁忌与并发症" in kt:
        tasks.add("Risk Management")

    all_keys = set(MEDICAL_TASKS.keys())
    if kt - KNOWLEDGE_TYPES_WITH_EXPLICIT_TASK_MAP:
        return all_keys
    if not tasks:
        return all_keys
    return tasks


def apply_dynamic_constraint_matrix(
    density: Optional[str],
    knowledge_types: Sequence[str],
) -> Tuple[FrozenSet[str], FrozenSet[str]]:
    """
    返回 (allowed_task_keys, allowed_difficulties)。

    若密度无法识别，视为无可用组合（调用方应对「抽取失败回退」另行处理）。
    """
    d = normalize_density(density)
    if d is None:
        return frozenset(), frozenset()

    k_list = normalize_knowledge_types(list(knowledge_types))
    tasks_b = _tasks_from_knowledge_types(k_list)

    if d == "低":
        tasks_a = {"Treatment Plan", "Clinical Diagnosis"}
        allowed_tasks_f = frozenset(tasks_a & tasks_b)
        if not allowed_tasks_f:
            return frozenset(), frozenset()
        return allowed_tasks_f, frozenset({"简单"})

    if d == "中":
        allowed_tasks_f = frozenset(tasks_b)
        if not allowed_tasks_f:
            return frozenset(), frozenset()
        return allowed_tasks_f, frozenset({"简单", "适中"})

    if d == "高":
        allowed_tasks_f = frozenset(tasks_b)
        if not allowed_tasks_f:
            return frozenset(), frozenset()
        return allowed_tasks_f, frozenset({"适中", "困难"})

    return frozenset(), frozenset()


def constraint_matrix_summary(
    density: Optional[str],
    knowledge_types: Sequence[str],
    allowed_tasks: FrozenSet[str],
    allowed_difficulties: FrozenSet[str],
) -> Dict[str, Any]:
    return {
        "density": normalize_density(density) or density,
        "knowledge_types": normalize_knowledge_types(list(knowledge_types)),
        "allowed_tasks": sorted(allowed_tasks),
        "allowed_difficulties": sorted(allowed_difficulties),
    }
