"""全书生成断点续跑：用稳定 chunk 键合并已有产物并跳过已完成 chunk。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


def chunk_resume_key(meta: Optional[Dict[str, Any]]) -> str:
    """用于标识「同一本书内一书页/滑窗子段」的稳定键（与 chunk builder 的 meta 对齐）。"""
    m = dict(meta or {})
    hid = str(m.get("heading_uid") or "").strip()
    si_raw = m.get("subchunk_index")
    st_raw = m.get("subchunk_total")
    try:
        si_n = int(si_raw) if si_raw is not None and str(si_raw).strip() != "" else 0
    except (TypeError, ValueError):
        si_n = 0
    try:
        st_n = int(st_raw) if st_raw is not None and str(st_raw).strip() != "" else 0
    except (TypeError, ValueError):
        st_n = 0
    if hid:
        return f"h:{hid}|{si_n}|{st_n}"
    title = str(m.get("title") or "").strip()
    return f"t:{title}|{si_n}|{st_n}"


def _key_from_trace_row(row: Dict[str, Any]) -> Optional[str]:
    if not isinstance(row, dict):
        return None
    if row.get("resume_chunk_key"):
        return str(row["resume_chunk_key"])
    return chunk_resume_key(
        {
            "heading_uid": row.get("heading_uid"),
            "subchunk_index": row.get("subchunk_index"),
            "subchunk_total": row.get("subchunk_total"),
            "title": row.get("title"),
        }
    )


def _key_from_skip_row(row: Dict[str, Any]) -> Optional[str]:
    if not isinstance(row, dict):
        return None
    if row.get("resume_chunk_key"):
        return str(row["resume_chunk_key"])
    return chunk_resume_key(
        {
            "heading_uid": row.get("heading_uid"),
            "subchunk_index": row.get("subchunk_index"),
            "subchunk_total": row.get("subchunk_total"),
            "title": row.get("title"),
        }
    )


def max_kc_qa_counter(dataset_rows: List[Dict[str, Any]]) -> int:
    n = 0
    for r in dataset_rows:
        if not isinstance(r, dict):
            continue
        qid = str(r.get("qa_id") or "")
        m = re.match(r"^qa_(\d+)$", qid)
        if m:
            n = max(n, int(m.group(1)))
    return n


def max_ci_qa_n(dataset_rows: List[Dict[str, Any]]) -> int:
    n = 0
    for r in dataset_rows:
        if not isinstance(r, dict):
            continue
        qid = str(r.get("qa_id") or "")
        m = re.match(r"^ci_(\d+)$", qid)
        if m:
            n = max(n, int(m.group(1)))
    return n


def max_kc_qa_counter_from_traces(trace_rows: List[Any]) -> int:
    """含 Examiner 失败等仅写入 traces、未进 dataset 的情形。"""
    n = 0
    for r in trace_rows:
        if not isinstance(r, dict):
            continue
        qid = str(r.get("qa_id") or "")
        m = re.match(r"^qa_(\d+)$", qid)
        if m:
            n = max(n, int(m.group(1)))
    return n


def max_ci_qa_n_from_traces(trace_rows: List[Any]) -> int:
    n = 0
    for r in trace_rows:
        if not isinstance(r, dict):
            continue
        qid = str(r.get("qa_id") or "")
        m = re.match(r"^ci_(\d+)$", qid)
        if m:
            n = max(n, int(m.group(1)))
    return n


def load_resume_bundle(output_dir: Path) -> Tuple[Set[str], List[Any], List[Any], List[Any], int, int]:
    """
    读取已有输出目录，返回：
    - completed_chunk_keys：已成功解析的 chunk 键集合（用于跳过）
    - dataset, traces, skips：列表副本（并入 Board）
    - qa_counter_kc：knowledge 的 qa 序号续用
    - qa_n_ci：clinical 的 hc 序号续用
    """
    keys: Set[str] = set()
    dataset: List[Any] = []
    traces: List[Any] = []
    skips: List[Any] = []

    ds_path = output_dir / "dataset.json"
    if ds_path.is_file():
        try:
            raw = json.loads(ds_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                dataset = list(raw)
        except Exception:
            pass

    tr_path = output_dir / "traces.json"
    if tr_path.is_file():
        try:
            raw = json.loads(tr_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                traces = list(raw)
                for row in traces:
                    k = _key_from_trace_row(row) if isinstance(row, dict) else None
                    _bad = chunk_resume_key({"heading_uid": "", "title": ""})
                    if k and k != _bad:
                        keys.add(k)
        except Exception:
            pass

    sk_path = output_dir / "chunk_skips.json"
    if sk_path.is_file():
        try:
            raw = json.loads(sk_path.read_text(encoding="utf-8"))
            arr = None
            if isinstance(raw, dict):
                arr = raw.get("skips")
            elif isinstance(raw, list):
                arr = raw
            if isinstance(arr, list):
                skips = list(arr)
                for row in skips:
                    k = _key_from_skip_row(row) if isinstance(row, dict) else None
                    _bad = chunk_resume_key({"heading_uid": "", "title": ""})
                    if k and k != _bad:
                        keys.add(k)
        except Exception:
            pass

    ds_rows = [x for x in dataset if isinstance(x, dict)]
    tr_rows = [x for x in traces if isinstance(x, dict)]
    q_kc = max(max_kc_qa_counter(ds_rows), max_kc_qa_counter_from_traces(tr_rows))
    q_ci = max(max_ci_qa_n(ds_rows), max_ci_qa_n_from_traces(tr_rows))
    return keys, dataset, traces, skips, q_kc, q_ci
