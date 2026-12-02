"""Per-role chat model names for MedDoX synthesis (same API gateway, different model ids)."""

from __future__ import annotations

import os
from dataclasses import dataclass


DEFAULT_PLANNER_MODEL = "gpt-5.4-mini"
DEFAULT_ENTITY_MINER_MODEL = "gpt-5.4-mini"
DEFAULT_EXAMINER_MODEL = "gpt-5.2"
DEFAULT_STUDENT_MODEL = "gpt-5.2"
DEFAULT_JUDGE_MODEL = "claude-sonnet-4-7"
DEFAULT_REFLECTOR_MODEL = "gpt-5.4-mini"
DEFAULT_SUMMARY_RERANK_MODEL = "gpt-5.4-mini"
DEFAULT_CONSISTENCY_REFINER_MODEL = "gpt-5.2"


def _env_model(name: str, default: str) -> str:
    v = os.environ.get(name, "").strip()
    return v or default


@dataclass(frozen=True)
class MultiAgentModelConfig:
    """Role defaults; override via constructor, CLI flags or environment variables."""

    planner_model: str = DEFAULT_PLANNER_MODEL
    entity_miner_model: str = DEFAULT_ENTITY_MINER_MODEL
    examiner_model: str = DEFAULT_EXAMINER_MODEL
    student_model: str = DEFAULT_STUDENT_MODEL
    judge_model: str = DEFAULT_JUDGE_MODEL
    reflector_model: str = DEFAULT_REFLECTOR_MODEL
    summary_rerank_model: str = DEFAULT_SUMMARY_RERANK_MODEL
    consistency_refiner_model: str = DEFAULT_CONSISTENCY_REFINER_MODEL

    @classmethod
    def from_env(cls) -> MultiAgentModelConfig:
        return cls(
            planner_model=_env_model("MEDDOX_PLANNER_MODEL", DEFAULT_PLANNER_MODEL),
            entity_miner_model=_env_model("MEDDOX_ENTITY_MINER_MODEL", DEFAULT_ENTITY_MINER_MODEL),
            examiner_model=_env_model("MEDDOX_EXAMINER_MODEL", DEFAULT_EXAMINER_MODEL),
            student_model=_env_model("MEDDOX_STUDENT_MODEL", DEFAULT_STUDENT_MODEL),
            judge_model=_env_model("MEDDOX_JUDGE_MODEL", DEFAULT_JUDGE_MODEL),
            reflector_model=_env_model("MEDDOX_REFLECTOR_MODEL", DEFAULT_REFLECTOR_MODEL),
            summary_rerank_model=_env_model("MEDDOX_SUMMARY_RERANK_MODEL", DEFAULT_SUMMARY_RERANK_MODEL),
            consistency_refiner_model=_env_model("MEDDOX_CONSISTENCY_REFINER_MODEL", DEFAULT_CONSISTENCY_REFINER_MODEL),
        )
