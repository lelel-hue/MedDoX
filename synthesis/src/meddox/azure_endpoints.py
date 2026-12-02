"""Optional Azure OpenAI routing for the synthesis driver.

No endpoints are bundled. To use ``--llm-backend azure``, set ``MEDDOX_AZURE_ENDPOINTS_JSON`` to a JSON
object mapping model-family names to a list of
``{"endpoints": "https://....openai.azure.com/", "speed": <int>, "model": "<deployment>"}``.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional


def get_endpoints() -> Dict[str, List[Dict[str, Any]]]:
    raw = (os.environ.get("MEDDOX_AZURE_ENDPOINTS_JSON") or "").strip()
    if not raw:
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("MEDDOX_AZURE_ENDPOINTS_JSON must be a JSON object")
    return data


def select_endpoint(model: str) -> Optional[Dict[str, Any]]:
    """Pick one endpoint record for *model*, or None if Azure routing is not configured."""
    table = get_endpoints()
    if not table:
        return None
    key = (model or "").strip()
    rows = table.get(key) or table.get(key.split("/")[-1]) or []
    if not rows:
        # family fallback: prefix before first hyphen+digit or whole name
        for fam, cand in table.items():
            if key.startswith(str(fam)):
                rows = cand
                break
    if not rows:
        return None
    return rows[0]
