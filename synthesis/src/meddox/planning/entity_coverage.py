"""Knowledge Construction coverage (paper, Algorithm E.1 and main-text definition).

For a paragraph / document unit x, let Zx be its entity set (Entity Miner) and
Zcov the entities already covered by accepted questions. The coverage ratio is

    Cov(x) = |Zcov ∩ Zx| / |Zx|

The Knowledge Construction loop (Algorithm E.1) is

    while Cov(Zcov, Zx) < ρ and t < T

so synthesis for the current unit stops when Cov >= ρ or the examination-round
cap T is reached. Coverage is not applied in the Clinical Integration stage.

ρ is the coverage threshold (τ is the Judge acceptance threshold). The default
ρ = 0.8 is set by ``--kc-coverage-rho`` / ``configs/paper_defaults.yaml``.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional, Sequence

_WS = re.compile(r"\s+")


def normalize_entity(text: str) -> str:
    return _WS.sub("", (text or "").strip()).casefold()


def entity_universe(items: Iterable[str] | None) -> set[str]:
    """Canonical entity strings for Zx (first spelling kept per normalized key)."""
    out: dict[str, str] = {}
    for raw in items or []:
        s = str(raw).strip()
        key = normalize_entity(s)
        if len(key) < 2:
            continue
        out.setdefault(key, s)
    return set(out.values())


def _norm_set(items: Iterable[str]) -> set[str]:
    return {normalize_entity(x) for x in items if normalize_entity(x)}


def coverage_ratio(z_cov: Iterable[str], z_x: Iterable[str]) -> Optional[float]:
    """Return |Zcov ∩ Zx| / |Zx|, or None when Zx is empty (ratio is undefined)."""
    zx = _norm_set(z_x)
    if not zx:
        return None
    zc = _norm_set(z_cov)
    return len(zc & zx) / len(zx)


def coverage_counts(z_cov: Iterable[str], z_x: Iterable[str]) -> tuple[int, int]:
    zx = _norm_set(z_x)
    zc = _norm_set(z_cov)
    return len(zc & zx), len(zx)


def should_stop_knowledge_coverage(
    *,
    coverage: Optional[float],
    rho: float,
    t: int,
    max_rounds: int,
    zx_empty: bool,
    enabled: bool = True,
) -> bool:
    """True when the KC while-loop in Algorithm E.1 should not start another round.

    ``t`` is the number of examination rounds already finished (0 before the first).
    """
    if t >= max(0, int(max_rounds)):
        return True
    if not enabled or zx_empty or coverage is None:
        return False
    return float(coverage) >= float(rho)


def entities_used_in_experience(
    z_x: Iterable[str],
    *,
    question: str = "",
    answer: str = "",
    keywords: Sequence[str] | None = None,
    examiner_entities: Sequence[str] | None = None,
) -> set[str]:
    """Entities(e): members of Zx used by an accepted experience.

    An entity counts as used if the Examiner recorded it for this question, or if
    its normalized form occurs in the question, answer, or keywords.
    """
    universe = entity_universe(z_x)
    if not universe:
        return set()
    by_norm = {normalize_entity(z): z for z in universe}
    used: set[str] = set()
    for raw in examiner_entities or []:
        key = normalize_entity(str(raw))
        if key in by_norm:
            used.add(by_norm[key])
    hay = " ".join(
        [
            question or "",
            answer or "",
            " ".join(str(x) for x in (keywords or [])),
            " ".join(str(x) for x in (examiner_entities or [])),
        ]
    )
    hay_n = normalize_entity(hay)
    if not hay_n:
        return used
    for key, orig in by_norm.items():
        if key and key in hay_n:
            used.add(orig)
    return used
