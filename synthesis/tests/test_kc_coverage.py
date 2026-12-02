"""Unit tests for Knowledge Construction coverage stopping. No API calls."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meddox.planning.entity_coverage import (
    coverage_counts,
    coverage_ratio,
    entities_used_in_experience,
    entity_universe,
    should_stop_knowledge_coverage,
)


def test_coverage_ratio_intersection_over_zx():
    z_x = entity_universe(["糖尿病", "胰岛素", "低血糖", "酮症酸中毒", "血糖"])
    z_cov = ["糖尿病", "胰岛素", "其他无关"]
    cov = coverage_ratio(z_cov, z_x)
    n, d = coverage_counts(z_cov, z_x)
    assert d == 5 and n == 2
    assert cov == 2 / 5


def test_coverage_undefined_when_zx_empty():
    assert coverage_ratio(["a"], []) is None
    assert should_stop_knowledge_coverage(
        coverage=None, rho=0.8, t=0, max_rounds=4, zx_empty=True
    ) is False


def test_entities_used_from_question_and_keywords():
    z_x = entity_universe(["肺炎", "发热", "胸部CT", "白细胞"])
    used = entities_used_in_experience(
        z_x,
        question="患者因发热就诊，胸部CT提示肺炎。",
        answer="考虑社区获得性肺炎。",
        keywords=["发热"],
    )
    assert used == entity_universe(["肺炎", "发热", "胸部CT"])


def test_loop_stops_when_coverage_reaches_rho():
    """Mock sequential KC loop: accept experiences until Cov >= 0.8, then stop."""
    z_x = entity_universe(["EntA", "EntB", "EntC", "EntD", "EntE"])
    rho = 0.8
    T = 7
    planned = [
        {"q": "covers EntA plus EntB", "k": ["EntA", "EntB"]},
        {"q": "covers EntC plus EntD", "k": ["EntC", "EntD"]},
        {"q": "covers EntE", "k": ["EntE"]},
        {"q": "should not run", "k": ["EntA"]},
    ]
    z_cov: set[str] = set()
    ran = 0
    for t, item in enumerate(planned):
        cov = coverage_ratio(z_cov, z_x)
        if should_stop_knowledge_coverage(
            coverage=cov, rho=rho, t=t, max_rounds=T, zx_empty=False
        ):
            break
        ran += 1
        z_cov |= entities_used_in_experience(z_x, question=item["q"], keywords=item["k"])
    # After two accepted items: A,B,C,D → 4/5 = 0.8 → third (and fourth) must not run
    assert ran == 2
    assert coverage_ratio(z_cov, z_x) == 0.8
    assert should_stop_knowledge_coverage(
        coverage=coverage_ratio(z_cov, z_x),
        rho=rho,
        t=ran,
        max_rounds=T,
        zx_empty=False,
    )


def test_loop_respects_examination_round_cap():
    z_x = entity_universe(["EntA", "EntB", "EntC", "EntD", "EntE"])
    z_cov: set[str] = set()
    T = 2
    ran = 0
    for t in range(10):
        cov = coverage_ratio(z_cov, z_x)
        if should_stop_knowledge_coverage(
            coverage=cov, rho=0.8, t=t, max_rounds=T, zx_empty=False
        ):
            break
        ran += 1
        z_cov |= entities_used_in_experience(z_x, question="only EntA", keywords=["EntA"])
    assert ran == 2
    assert coverage_ratio(z_cov, z_x) == 1 / 5


if __name__ == "__main__":
    test_coverage_ratio_intersection_over_zx()
    test_coverage_undefined_when_zx_empty()
    test_entities_used_from_question_and_keywords()
    test_loop_stops_when_coverage_reaches_rho()
    test_loop_respects_examination_round_cap()
    print("ok: 5 KC coverage tests passed")
