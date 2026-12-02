"""Per-chunk emit buffer.

并行执行下，让每个 chunk 在自己的协程内通过 ContextVar 收集产出，
然后由 Board 在 chunk 完成后按 chunk_index 顺序合并到全局列表，并落盘。
这样最终文件中的写入顺序与串行执行完全一致。
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ChunkBuffer:
    chunk_index: int
    qa: List[Dict[str, Any]] = field(default_factory=list)
    traces: List[Dict[str, Any]] = field(default_factory=list)
    skips: List[Dict[str, Any]] = field(default_factory=list)


# Active buffer for the currently running chunk (per-task / per-context).
CURRENT_CHUNK_BUFFER: ContextVar[Optional[ChunkBuffer]] = ContextVar(
    "med_syn_current_chunk_buffer", default=None
)
