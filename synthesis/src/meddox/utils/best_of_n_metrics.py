"""Best-of-N Examiner 的确定性奖励：长尾实体命中计数、字符 n-gram Jaccard 冗余、长度惩罚。"""

from __future__ import annotations

import re
from typing import Iterable, List, Tuple


def normalize_for_match(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", "", s)
    return s


def char_ngrams(s: str, n: int = 3) -> frozenset[str]:
    s = normalize_for_match(s)
    if not s:
        return frozenset()
    if len(s) < n:
        return frozenset({s})
    return frozenset(s[i : i + n] for i in range(len(s) - n + 1))


def ngram_jaccard(a: str, b: str, n: int = 3) -> float:
    A = char_ngrams(a, n)
    B = char_ngrams(b, n)
    if not A and not B:
        return 0.0
    inter = len(A & B)
    union = len(A | B)
    return inter / union if union else 0.0


def max_history_similarity(question: str, history: Iterable[str], n: int = 3) -> float:
    hist = [h for h in history if h and str(h).strip()]
    if not hist:
        return 0.0
    return max(ngram_jaccard(question, h, n=n) for h in hist)


def count_entity_hits(question: str, entities: Iterable[str]) -> Tuple[int, List[str]]:
    """字符串子串匹配：统计有多少个给定实体出现在问题中；返回命中个数与命中列表。"""
    qn = normalize_for_match(question)
    hits: List[str] = []
    seen: set[str] = set()
    for ent in entities:
        en = normalize_for_match(str(ent))
        if len(en) < 2:
            continue
        if en in qn and en not in seen:
            seen.add(en)
            hits.append(str(ent).strip())
    return len(hits), hits


def length_excess_penalty(question: str, soft_max_chars: int, hard_max_chars: int) -> float:
    """
    防止模型堆砌无关文本刷实体命中：
    - 超过 soft_max 后线性惩罚；
    - 超过 hard_max 后额外二次惩罚（强烈压制冗长输出）。
    """
    L = len(normalize_for_match(question))
    if L <= soft_max_chars:
        return 0.0
    linear = L - soft_max_chars
    extra = 0.0
    if L > hard_max_chars:
        extra = (L - hard_max_chars) ** 1.5
    return float(linear + extra)


def compute_reward(
    question: str,
    tail_entities: List[str],
    q_history: List[str],
    *,
    core_entities: List[str] | None = None,
    alpha: float,
    beta: float,
    gamma: float,
    ngram_n: int = 3,
    soft_max_chars: int = 160,
    hard_max_chars: int = 320,
) -> dict:
    n_new, hit_entities = count_entity_hits(question, tail_entities)
    core_hit: List[str] = []
    if core_entities:
        qn = normalize_for_match(question)
        for c in core_entities:
            cn = normalize_for_match(str(c))
            if len(cn) >= 2 and cn in qn:
                core_hit.append(str(c).strip())

    sim = max_history_similarity(question, q_history, n=ngram_n)
    len_pen = length_excess_penalty(question, soft_max_chars, hard_max_chars)
    # core_entities 是锚点，由 prompt 约束其出现，不参与正向计数；仅 tail_entities 计入 α 项。
    reward = alpha * float(n_new) - beta * sim - gamma * len_pen
    return {
        "reward": reward,
        "n_new": n_new,
        "core_hit": core_hit,
        "hit_entities": hit_entities,
        "sim_max": sim,
        "length_penalty_term": len_pen,
        "char_len": len(normalize_for_match(question)),
    }
