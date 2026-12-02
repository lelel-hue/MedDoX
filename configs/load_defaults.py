"""Load configs/paper_defaults.yaml with no third-party YAML dependency."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CONFIGS_DIR = Path(__file__).resolve().parent
DEFAULT_YAML = CONFIGS_DIR / "paper_defaults.yaml"


def _parse_scalar(token: str) -> Any:
    token = token.strip()
    if token in {"", "~", "null", "Null", "NULL"}:
        return None
    if token in {"true", "True", "TRUE"}:
        return True
    if token in {"false", "False", "FALSE"}:
        return False
    if len(token) >= 2 and token[0] == token[-1] and token[0] in {"'", '"'}:
        return token[1:-1]
    try:
        if token.startswith("0") and token not in {"0"} and not token.startswith("0."):
            return token
        if any(c in token for c in ".eE") and token.replace(".", "", 1).replace("-", "", 1).replace("+", "", 1).replace("e", "", 1).replace("E", "", 1).isdigit() or (
            token.count(".") == 1 and token.replace(".", "", 1).replace("-", "", 1).isdigit()
        ):
            return float(token)
    except ValueError:
        pass
    try:
        return int(token)
    except ValueError:
        return token


def _strip_comment(line: str) -> str:
    in_single = in_double = False
    out = []
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            break
        out.append(ch)
        i += 1
    return "".join(out).rstrip()


def _parse_yaml_subset(text: str) -> Any:
    raw_lines = text.splitlines()
    items: list[tuple[int, str]] = []
    for line in raw_lines:
        stripped = _strip_comment(line)
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        items.append((indent, stripped.strip()))

    def parse_block(idx: int, indent: int) -> tuple[Any, int]:
        if idx >= len(items):
            return {}, idx
        if items[idx][1].startswith("- "):
            seq: list[Any] = []
            while idx < len(items) and items[idx][0] == indent and items[idx][1].startswith("- "):
                val = items[idx][1][2:].strip()
                seq.append(_parse_scalar(val))
                idx += 1
            return seq, idx

        mapping: dict[str, Any] = {}
        while idx < len(items) and items[idx][0] == indent:
            key, sep, rest = items[idx][1].partition(":")
            if not sep:
                raise ValueError(f"YAML parse error: {items[idx][1]!r}")
            key = key.strip()
            rest = rest.strip()
            idx += 1
            if rest:
                mapping[key] = _parse_scalar(rest)
            else:
                if idx < len(items) and items[idx][0] > indent:
                    child, idx = parse_block(idx, items[idx][0])
                    mapping[key] = child
                else:
                    mapping[key] = None
        return mapping, idx

    value, end = parse_block(0, items[0][0] if items else 0)
    if end != len(items):
        raise ValueError("YAML parse error: unconsumed input")
    return value


def load_paper_defaults(path: Path | None = None) -> dict[str, Any]:
    path = path or DEFAULT_YAML
    raw = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(raw)
    except Exception:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = _parse_yaml_subset(raw)
    if not isinstance(data, dict):
        raise ValueError(f"paper defaults must be a mapping: {path}")
    return data


def experience_is_accepted(row: dict[str, Any]) -> bool:
    """Only Judge-accepted experiences enter the repository.

    Records without a `judge_eval.decision` are kept; an explicit non-PASS decision is dropped.
    """
    ev = row.get("judge_eval")
    if not isinstance(ev, dict):
        return True
    decision = str(ev.get("decision") or "").strip().upper()
    if not decision:
        return True
    return decision == "PASS"
