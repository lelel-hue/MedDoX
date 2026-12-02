from __future__ import annotations

import base64
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

from openai import OpenAI

from meddox.doc_preprocess.content_enrichment.base import (
    ContentEnricher,
    html_table_to_plain_text,
    resolve_image_path,
)
from meddox.utils.token_usage import TokenUsageTracker


class CloudContentEnricher(ContentEnricher):
    """使用云端 OpenAI 兼容 API（如 DashScope）做图表 → 文字 enrichment"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        text_model: Optional[str] = None,
        vision_model: Optional[str] = None,
        use_llm_for_table_rewrite: bool = True,
        fallback_to_vision_for_table: bool = False,
        max_retry: int = 1,
        retry_sleep: float = 1.0,
        token_tracker: Optional[TokenUsageTracker] = None,
    ):
        self.api_key = api_key or os.getenv("ENRICHMENT_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("ENRICHMENT_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        default_model = os.getenv("ENRICHMENT_MODEL", "qwen3.5-flash")
        self.text_model = text_model or default_model
        self.vision_model = vision_model or default_model
        self.use_llm_for_table_rewrite = use_llm_for_table_rewrite
        self.fallback_to_vision_for_table = fallback_to_vision_for_table
        self.max_retry = max_retry
        self.retry_sleep = retry_sleep
        self.token_tracker = token_tracker

        if not self.api_key:
            raise ValueError("Cloud enrichment 需要 API Key。请设置 ENRICHMENT_API_KEY 或 OPENAI_API_KEY 环境变量。")

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def _call_text_llm(self, prompt: str) -> str:
        last_err = None
        for attempt in range(1, self.max_retry + 1):
            try:
                completion = self.client.chat.completions.create(
                    model=self.text_model,
                    messages=[
                        {"role": "system", "content": "你是一名医学教材内容整理助手。"},
                        {"role": "user", "content": prompt},
                    ],
                )
                if self.token_tracker:
                    self.token_tracker.record(
                        step="preprocess.enrichment.text",
                        response=completion,
                        metadata={"backend": "cloud", "model": self.text_model},
                    )
                return completion.choices[0].message.content.strip()
            except Exception as e:
                last_err = e
                print(f"[WARN] call_text_llm failed, attempt={attempt}/{self.max_retry}, err={e}")
                time.sleep(self.retry_sleep)
        raise last_err  # type: ignore[misc]

    def _call_vision_llm(self, image_path: Path, prompt: str) -> str:
        suffix = image_path.suffix.lower()
        mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
        mime_type = mime_map.get(suffix, "image/jpeg")

        with open(image_path, "rb") as f:
            image_base64 = base64.b64encode(f.read()).decode("utf-8")

        image_data_url = f"data:{mime_type};base64,{image_base64}"

        last_err = None
        for attempt in range(1, self.max_retry + 1):
            try:
                completion = self.client.chat.completions.create(
                    model=self.vision_model,
                    messages=[
                        {"role": "system", "content": "你是一名医学教材图像内容整理助手。"},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": image_data_url}},
                            ],
                        },
                    ],
                )
                if self.token_tracker:
                    self.token_tracker.record(
                        step="preprocess.enrichment.vision",
                        response=completion,
                        metadata={"backend": "cloud", "model": self.vision_model},
                    )
                return completion.choices[0].message.content.strip()
            except Exception as e:
                last_err = e
                print(f"[WARN] call_vision_llm failed, attempt={attempt}/{self.max_retry}, err={e}")
                time.sleep(self.retry_sleep)
        raise last_err  # type: ignore[misc]

    def enrich_table(self, item: Dict[str, Any], json_path: Path) -> str:
        table_body = item.get("table_body")
        caption = item.get("table_caption", [])
        footnote = item.get("table_footnote", [])

        if table_body:
            raw_text = html_table_to_plain_text(table_body, caption, footnote)

            if self.use_llm_for_table_rewrite:
                prompt = f"""
请将下面的医学教材表格整理成适合作为 JSON 字段 "text" 的中文文字。
要求：
1. 保留表题信息。
2. 概括表格核心内容。
3. 尽量按"项目—主要功能—缺乏症/临床表现"的逻辑表达。
4. 不要编造，不要遗漏明显关键信息。
5. 输出纯文本，不要使用 Markdown 表格，不要加标题，不要解释你的处理过程。
6. 风格应接近教材正文，便于检索和后续切分。

表格原文：
{raw_text}
""".strip()
                try:
                    return self._call_text_llm(prompt)
                except Exception as e:
                    print(f"[WARN] rewrite table text failed, fallback to raw text. err={e}")
                    return raw_text
            else:
                return raw_text

        if self.fallback_to_vision_for_table:
            image_path = resolve_image_path(item, json_path)
            if image_path:
                prompt = (
                    "请识别这张医学教材表格，并整理成适合作为 JSON 字段 text 的中文文字。"
                    "要求保留表题，概括表中各项目的主要内容，不要编造，不要输出 Markdown 表格。"
                )
                return self._call_vision_llm(image_path, prompt)

        return ""

    def enrich_image(self, item: Dict[str, Any], json_path: Path) -> str:
        image_path = resolve_image_path(item, json_path)
        if not image_path:
            return ""

        caption = item.get("img_caption") or item.get("image_caption") or []
        if isinstance(caption, list):
            caption_text = " ".join(caption)
        else:
            caption_text = str(caption)

        prompt = f"""
请根据这张医学教材图片，生成适合作为 JSON 字段 text 的中文文字。
要求：
1. 如果有图题，请结合图题理解图片内容。
2. 重点描述图中传达的医学信息。
3. 不要泛泛地说"这是一张图片"。
4. 不要编造图中无法确认的细节。
5. 输出纯文本，不要使用 Markdown。

图题：{caption_text}
""".strip()

        return self._call_vision_llm(image_path, prompt)
