from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

from openai import AsyncOpenAI

from meddox.multi_agent_models import DEFAULT_ENTITY_MINER_MODEL
from meddox.planning.dynamic_constraint_matrix import (
    KNOWLEDGE_TYPE_LABELS,
    normalize_density,
    normalize_knowledge_types,
)
from meddox.utils.token_usage import TokenUsageTracker


def _dedup_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for x in items:
        s = str(x or "").strip()
        if not s:
            continue
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _clean_entity(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"\s+", "", s)
    return s


def _adaptive_layer_limits(n_chars: int) -> tuple[int, int]:
    """
    按段落字符长度给出 (max_core, max_tail) 上限；从约 200 字起分档，短段更小、档位更细。
    """
    n = max(0, int(n_chars))
    if n <= 200:
        return 2, 5
    if n <= 400:
        return 3, 8
    if n <= 650:
        return 3, 10
    if n <= 950:
        return 4, 12
    if n <= 1400:
        return 4, 15
    if n <= 2000:
        return 5, 17
    if n <= 2800:
        return 3, 20
    if n <= 3800:
        return 3, 24
    if n <= 5000:
        return 3, 28
    if n <= 6500:
        return 3, 30
    return 4, 34


def _adaptive_flat_entity_cap(n_chars: int, hard_max: int) -> int:
    c, t = _adaptive_layer_limits(n_chars)
    cap = c + t + 4
    return max(5, min(int(hard_max), cap))


class EntityMiner:
    def __init__(
        self,
        client: AsyncOpenAI,
        token_tracker: Optional[TokenUsageTracker] = None,
        *,
        max_entities: int = 40,
        model: Optional[str] = None,
    ) -> None:
        self.client = client
        self.token_tracker = token_tracker
        self.max_entities = max(5, int(max_entities))
        self.model = model if model is not None else DEFAULT_ENTITY_MINER_MODEL

    async def extract_entity_layers(
        self,
        text: str,
        *,
        title: str = "",
        question_id: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        max_core: int = 3,
        max_tail: int = 60,
    ) -> Dict[str, Any]:
        """
        抽取“分层实体列表”（核心实体/长尾实体）。

        返回 dict：
        {
          "core_entities": ["..."],
          "tail_entities": ["..."],
          "density": "低" | "中" | "高" | None,
          "knowledge_types": [...],
          "extraction_ok": bool,
        }

        max_core / max_tail 会与「按段落长度自适应」的上限取 min，避免短段仍抽 60 条长尾。
        """
        paragraph = (text or "").strip()
        if not paragraph:
            return {
                "core_entities": [],
                "tail_entities": [],
                "density": None,
                "knowledge_types": [],
                "extraction_ok": False,
            }

        n_chars = len(paragraph)
        ad_core, ad_tail = _adaptive_layer_limits(n_chars)
        max_core = max(1, min(int(max_core), 5, ad_core))
        max_tail = max(5, min(int(max_tail), ad_tail))
        title = (title or "").strip()
        prompt = f"""
你是医学文本结构化抽取助手。你的任务是：从给定段落中识别并抽取可用于医学问答与知识检索的「医学名词锚点实体」，并对段落进行知识类型归类及信息密度判定。

【只抽什么】
- 医学相关「名词短语」：疾病与诊断名、药物或药物类别、检查/检验/影像项目名称、体征与典型症状名、治疗方式或术式名、并发症/禁忌证/不良反应等专有表述。
- 每条必须是原文中连续出现的子串（不得改写、不得外推、不得补全未写出的内容）。

【不要抽什么】
- 单独动词、副词、空洞连接词（如「进行」「给予」「采用」「可以」「因此」）。
- 泛化词（如「患者」「治疗」「检查」「药物」单独出现且无具体所指）。
- 整句或半句抄录；不要带标点结尾的长复述。
- 同一概念多种说法只保留一条（去冗余）；列表宁少勿滥。

【分层含义】
- core_entities：段落主题锚点，优先与章节标题语义一致；每条 2～10 字为宜。
- tail_entities：在 core 之外的、属于展开说明或细节的、仍有命题价值的医学名词（如具体药名、指标名、人群限定）。

【数量硬上限（必须遵守）】
- core_entities：≤ {max_core} 条
- tail_entities：≤ {max_tail} 条
（段落约 {n_chars} 字，宁可少抽也不要超过上限。）

【信息密度 density（必填，单选）】
必须从以下三档中选一（字符串）：
- 「低」：概念定义 / 单点描述 / 单一维度
- 「中」：标准流程 / 典型表现 / 单病种常规机制
- 「高」：多机制交互 / 综合治疗策略 / 鉴别诊断网络 / 分层决策

【段落知识类型 knowledge_types（必填，多选）】
从以下标签中选出段落实际涉及的类型（可多项，勿编造未出现的内容）：
{json.dumps(list(KNOWLEDGE_TYPE_LABELS), ensure_ascii=False)}

【输出】
仅输出一个 JSON 对象，不要解释、不要 Markdown。例如：
{{
  "core_entities": ["…"],
  "tail_entities": ["…"],
  "density": "低",
  "knowledge_types": ["用药与治疗方案"]
}}

【段落】
{paragraph[:8000]}
""".strip()

        if title:
            prompt = f"【章节标题】\n{title}\n\n" + prompt

        resp = None
        try:
            resp = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            if self.token_tracker:
                self.token_tracker.record(
                    step="entity_miner.extract_entity_layers",
                    response=resp,
                    question_id=question_id or None,
                    metadata=metadata,
                )
            raw_content = (resp.choices[0].message.content if resp and resp.choices else None) or ""
            data = json.loads(raw_content)
        except Exception as e:
            preview = ""
            try:
                if resp is not None and getattr(resp, "choices", None):
                    preview = (resp.choices[0].message.content or "")[:500]
            except Exception:
                pass
            logger.warning(
                "extract_entity_layers: JSON 解析或接口失败，已回退为空实体池。error=%r preview=%r",
                e,
                preview,
            )
            return {
                "core_entities": [],
                "tail_entities": [],
                "density": None,
                "knowledge_types": [],
                "extraction_ok": False,
            }

        core = data.get("core_entities", [])
        if not isinstance(core, list):
            core = []
        core = [_clean_entity(str(x)) for x in core if str(x).strip()]
        core = _dedup_keep_order([c for c in core if len(c) >= 2 and not c.isdigit()])[:max_core]

        tail = data.get("tail_entities", [])
        if not isinstance(tail, list):
            tail = []
        tail = [_clean_entity(str(x)) for x in tail if str(x).strip()]
        tail = _dedup_keep_order([t for t in tail if len(t) >= 2 and not t.isdigit()])[:max_tail]

        # 轻量标题对齐：确保 core_entities 与标题强相关
        core2: List[str] = core[:]
        if title:
            title_n = _clean_entity(title).lower()
            # 如果 core 里没有任何标题命中实体，则从（core+tail）中补充标题命中项
            def _hit_title(x: str) -> bool:
                xn = _clean_entity(x).lower()
                return bool(xn) and (xn in title_n or title_n in xn)

            if not any(_hit_title(c) for c in core2):
                pool = _dedup_keep_order(core2 + tail)
                hits = [x for x in pool if _hit_title(x)]
                if hits:
                    core2 = _dedup_keep_order(hits + core2)[:max_core]

        # 去掉 tail 中与 core 完全重复的项，保持分层更清晰
        core_set = set(core2)
        tail2 = [t for t in tail if t not in core_set]

        if not core2:
            # 兜底：没有 core 时，用 tail 的前几项当 core（仍不消耗）
            core2 = tail2[:max_core]
            tail2 = tail2[max_core:]

        raw_density = data.get("density")
        d_norm = normalize_density(raw_density)
        raw_ktypes = data.get("knowledge_types", [])
        if not isinstance(raw_ktypes, list):
            raw_ktypes = []
        k_norm = normalize_knowledge_types(raw_ktypes)

        return {
            "core_entities": core2,
            "tail_entities": tail2,
            "density": d_norm,
            "knowledge_types": k_norm,
            "extraction_ok": d_norm is not None,
        }

    async def extract_entities(self, text: str, *, question_id: str = "", metadata: Optional[Dict[str, Any]] = None) -> List[str]:
        paragraph = (text or "").strip()
        if not paragraph:
            return []

        n_chars = len(paragraph)
        eff_max = _adaptive_flat_entity_cap(n_chars, self.max_entities)
        prompt = f"""
你是医学信息抽取助手。从下列段落抽取「实体池」（医学名词/名词短语），用于后续出题。

【只抽】
疾病与诊断名、药物或药物类别、检查/检验/影像项目名称、典型症状与体征名、治疗或术式名、并发症/禁忌证/不良反应等原文中出现的专有表述。
每条须为原文连续子串；不得外推补全，也不要添加未写出的内容。

【不抽】
单独动词、副词、连接词；无具体所指的泛词（单独「患者」「治疗」「药物」等）；整句抄录。

【数量】
最多 {eff_max} 条（段落约 {n_chars} 字，宁少勿滥）；按重要性排序；同一概念只保留一条。

【输出】
仅输出 JSON：{{"entities": ["e1","e2"]}}

【段落】
{paragraph[:8000]}
""".strip()

        try:
            resp = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens = min(768, max(160, 64 + eff_max * 24)),
                response_format={"type": "json_object"},
            )
            if self.token_tracker:
                self.token_tracker.record(
                    step="entity_miner.extract_entities",
                    response=resp,
                    question_id=question_id or None,
                    metadata=metadata,
                )
            data = json.loads(resp.choices[0].message.content)
            raw = data.get("entities", [])
            if not isinstance(raw, list):
                raw = []
            ents = [_clean_entity(str(x)) for x in raw if str(x).strip()]
            ents = [e for e in ents if len(e) >= 2 and not e.isdigit()]
            ents = _dedup_keep_order(ents)
            return ents[:eff_max]
        except Exception:
            return []

