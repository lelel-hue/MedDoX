from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

# 设为 1/true/on：在 token_usage.json 的每条 step 中额外写入 usage_raw（网关返回的完整 usage），
# 便于核对 completion_tokens 是否含 reasoning、是否与可见正文一致（对照各厂商 OpenAI 兼容文档）。
_ENV_RAW_USAGE = "MEDDOX_TOKEN_RAW_USAGE"
# 设为 1：在每条 step 中写入 reasoning_content（若网关/SDK 在 choices[0].message 中返回“思考/推理”正文；
# 与 message.content 不同，属模型链上思考，部分 OpenAI 兼容实现放在 model_extra）。
_ENV_CAPTURE_REASONING = "MEDDOX_TOKEN_CAPTURE_REASONING"
# 正整数：reasoning 文本最大字符数，超出则截断；未设置或 0 表示不截断（注意 token_usage.json 会很大）。
_ENV_REASONING_MAX_CHARS = "MEDDOX_TOKEN_REASONING_MAX_CHARS"


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except Exception:
        return 0


def _env_flag(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def _object_to_jsonable(obj: Any) -> Any:
    """把 SDK / 网关返回的 usage 及嵌套对象转成可 json.dump 的结构。"""
    if obj is None:
        return None
    if isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _object_to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_object_to_jsonable(x) for x in obj]
    model_dump = getattr(obj, "model_dump", None)
    if callable(model_dump):
        try:
            return _object_to_jsonable(model_dump(mode="json"))
        except TypeError:
            try:
                return _object_to_jsonable(model_dump())
            except Exception:
                pass
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        d = vars(obj)
        if d:
            return {k: _object_to_jsonable(v) for k, v in d.items() if not str(k).startswith("_")}
    # 类属性 / __slots__ 等：vars 可能为空，按常见 CompletionUsage 字段探测
    usage_like_keys = (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_tokens_details",
        "completion_tokens_details",
    )
    picked: Dict[str, Any] = {}
    for k in usage_like_keys:
        if hasattr(obj, k):
            picked[k] = _object_to_jsonable(getattr(obj, k))
    if picked:
        return picked
    return str(obj)


def usage_object_to_dict(usage: Any) -> Dict[str, Any]:
    """
    从 chat.completions 响应里的 usage 对象抽取完整字段（含 completion_tokens_details.reasoning_tokens 等）。
    供调试或与网关文档对照；正常流程仍只用 _extract_usage 里的三个整数。
    """
    if usage is None:
        return {}
    out = _object_to_jsonable(usage)
    return out if isinstance(out, dict) else {"_wrapped": out}


def _reasoning_max_chars() -> int:
    v = (os.getenv(_ENV_REASONING_MAX_CHARS) or "").strip()
    if not v:
        return 0
    try:
        return max(0, int(v))
    except Exception:
        return 0


def _clip_reasoning_text(s: str, max_chars: int) -> str:
    t = (s or "").strip()
    if not t or max_chars <= 0 or len(t) <= max_chars:
        return t
    return t[: max(0, max_chars - 12)] + "\n…(截断)"


def extract_assistant_reasoning_from_response(response: Any) -> Optional[str]:
    """
    从非流式 chat.completions 响应中取出「思考/推理」文本（若存在）。
    兼容：reasoning_content、reasoning、thinking_content 及 Pydantic model_extra 里同名字段。
    """
    if response is None:
        return None
    try:
        choices = getattr(response, "choices", None) or []
        if not choices:
            return None
        ch0 = choices[0]
        msg = getattr(ch0, "message", None)
        if msg is None:
            return None
        for key in (
            "reasoning_content",
            "reasoning",
            "thinking_content",
            "reasoning_text",
        ):
            v = getattr(msg, key, None)
            if isinstance(v, str) and v.strip():
                return v
        me = getattr(msg, "model_extra", None)
        if isinstance(me, dict):
            for key in (
                "reasoning_content",
                "reasoning",
                "thinking_content",
                "reasoning_text",
            ):
                v = me.get(key)
                if isinstance(v, str) and v.strip():
                    return v
        if hasattr(msg, "model_dump"):
            try:
                d = msg.model_dump(mode="json")
            except Exception:
                d = None
            if isinstance(d, dict):
                for key in (
                    "reasoning_content",
                    "reasoning",
                    "thinking_content",
                    "reasoning_text",
                ):
                    v = d.get(key)
                    if isinstance(v, str) and v.strip():
                        return v
    except Exception:
        return None
    return None


class TokenUsageTracker:
    """统一记录全局与单题级别的 token 消耗。"""

    def __init__(self, verbose: Optional[bool] = None) -> None:
        self._lock = threading.Lock()
        if verbose is None:
            verbose = os.getenv("MEDDOX_TOKEN_VERBOSE", "1").strip().lower() not in {"0", "false", "off", "no"}
        self.verbose = bool(verbose)
        self._capture_raw_usage = _env_flag(_ENV_RAW_USAGE, default=False)
        self._capture_reasoning = _env_flag(_ENV_CAPTURE_REASONING, default=False)
        self._totals: Dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "calls": 0,
        }
        self._steps = []
        self._questions: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _extract_usage(usage: Any) -> Dict[str, int]:
        if usage is None:
            return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        prompt_tokens = _safe_int(getattr(usage, "prompt_tokens", 0))
        completion_tokens = _safe_int(getattr(usage, "completion_tokens", 0))
        total_tokens = _safe_int(getattr(usage, "total_tokens", 0))
        if total_tokens <= 0:
            total_tokens = prompt_tokens + completion_tokens
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }

    def ensure_question(self, question_id: str, meta: Optional[Dict[str, Any]] = None) -> None:
        if not question_id:
            return
        with self._lock:
            if question_id not in self._questions:
                self._questions[question_id] = {
                    "question_id": question_id,
                    "meta": meta or {},
                    "totals": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "calls": 0,
                    },
                    "steps": [],
                }
            elif meta:
                self._questions[question_id]["meta"].update(meta)

    def record(
        self,
        step: str,
        response: Any = None,
        question_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, int]:
        raw_usage_obj = getattr(response, "usage", None) if response is not None else None
        usage = self._extract_usage(raw_usage_obj) if response is not None else self._extract_usage(None)
        event = {
            "time": int(time.time()),
            "step": step,
            "question_id": question_id or "",
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
            "model": getattr(response, "model", ""),
            "metadata": metadata or {},
        }
        if self._capture_raw_usage:
            event["usage_raw"] = usage_object_to_dict(raw_usage_obj)
            rid = getattr(response, "id", None)
            if rid:
                event["response_id"] = str(rid)
        if self._capture_reasoning and response is not None:
            rtxt = extract_assistant_reasoning_from_response(response)
            if rtxt:
                event["reasoning_content"] = _clip_reasoning_text(rtxt, _reasoning_max_chars())
                event["reasoning_content_chars"] = len(rtxt)
        with self._lock:
            self._totals["prompt_tokens"] += usage["prompt_tokens"]
            self._totals["completion_tokens"] += usage["completion_tokens"]
            self._totals["total_tokens"] += usage["total_tokens"]
            self._totals["calls"] += 1
            self._steps.append(event)

            if question_id:
                if question_id not in self._questions:
                    self._questions[question_id] = {
                        "question_id": question_id,
                        "meta": {},
                        "totals": {
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                            "calls": 0,
                        },
                        "steps": [],
                    }
                q = self._questions[question_id]
                q["totals"]["prompt_tokens"] += usage["prompt_tokens"]
                q["totals"]["completion_tokens"] += usage["completion_tokens"]
                q["totals"]["total_tokens"] += usage["total_tokens"]
                q["totals"]["calls"] += 1
                q["steps"].append(event)
        if self.verbose:
            qid = f", qa_id={question_id}" if question_id else ""
            extra = ""
            if self._capture_reasoning and event.get("reasoning_content_chars"):
                extra = f" reasoning_chars={event['reasoning_content_chars']}"
            print(
                f"[TOKEN] step={step}{qid} "
                f"prompt={usage['prompt_tokens']} "
                f"completion={usage['completion_tokens']} "
                f"total={usage['total_tokens']}{extra}"
            )
        return usage

    def get_question_usage(self, question_id: str) -> Dict[str, Any]:
        with self._lock:
            q = self._questions.get(question_id)
            if not q:
                return {
                    "question_id": question_id,
                    "meta": {},
                    "totals": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "calls": 0,
                    },
                    "steps": [],
                }
            return {
                "question_id": q["question_id"],
                "meta": dict(q["meta"]),
                "totals": dict(q["totals"]),
                "steps": list(q["steps"]),
            }

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            questions = []
            for _qid, q in self._questions.items():
                questions.append(
                    {
                        "question_id": q["question_id"],
                        "meta": dict(q["meta"]),
                        "totals": dict(q["totals"]),
                        "steps": list(q["steps"]),
                    }
                )
            questions.sort(key=lambda x: x["question_id"])
            return {
                "totals": dict(self._totals),
                "steps": list(self._steps),
                "questions": questions,
            }

    def preload(self, data: Dict[str, Any]) -> None:
        """接上已落盘的用量，后续记录继续累加，避免续跑覆盖前一批。"""
        if not isinstance(data, dict):
            return
        totals = data.get("totals") if isinstance(data.get("totals"), dict) else {}
        steps = [dict(x) for x in (data.get("steps") or []) if isinstance(x, dict)]
        questions: Dict[str, Dict[str, Any]] = {}
        for raw in data.get("questions") or []:
            if not isinstance(raw, dict):
                continue
            qid = str(raw.get("question_id") or "")
            if not qid:
                continue
            questions[qid] = {
                "question_id": qid,
                "meta": dict(raw.get("meta") or {}),
                "totals": dict(raw.get("totals") or {}),
                "steps": [dict(x) for x in (raw.get("steps") or []) if isinstance(x, dict)],
            }
        with self._lock:
            self._totals = {
                "prompt_tokens": int(totals.get("prompt_tokens") or 0),
                "completion_tokens": int(totals.get("completion_tokens") or 0),
                "total_tokens": int(totals.get("total_tokens") or 0),
                "calls": int(totals.get("calls") or 0),
            }
            self._steps = steps
            self._questions = questions

    def save_json(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
