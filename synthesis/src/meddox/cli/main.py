import argparse
import asyncio
import json
import os
import re
import sys
from dataclasses import replace
from pathlib import Path

from meddox.config import DEFAULT_EMBEDDING_MODEL_PATH, MAX_REVISION_ROUNDS, REFLECTOR_PERIOD
from meddox.multi_agent_models import MultiAgentModelConfig
from meddox.utils.token_usage import TokenUsageTracker


def _llm_backend_from_args(args: argparse.Namespace) -> str:
    v = getattr(args, "llm_backend", None)
    if v is not None and str(v).strip():
        return str(v).strip().lower()
    return os.environ.get("MEDDOX_LLM_BACKEND", "openai").strip().lower()


def _register_llm_backend_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--llm-backend",
        choices=["openai", "azure"],
        default=None,
        metavar="BACKEND",
        help=(
            "LLM backend: openai uses OPENAI_API_KEY + OPENAI_BASE_URL (default); "
            "azure uses Azure CLI login and MEDDOX_AZURE_ENDPOINTS_JSON routing (requires azure-identity). "
            "Or set MEDDOX_LLM_BACKEND."
        ),
    )
    p.add_argument(
        "--azure-tenant-id",
        type=str,
        default=None,
        metavar="UUID",
        help="Azure AD tenant ID (overrides MEDDOX_AZURE_TENANT_ID)",
    )
    p.add_argument(
        "--azure-api-version",
        type=str,
        default=None,
        metavar="VER",
        help="Azure OpenAI API version (overrides MEDDOX_AZURE_OPENAI_API_VERSION; default 2025-03-01-preview)",
    )


def _register_multi_agent_model_args(p: argparse.ArgumentParser) -> None:
    """Per-role chat models (shared OPENAI_BASE_URL / OPENAI_API_KEY gateway)."""
    p.add_argument(
        "--planner-model",
        type=str,
        default=None,
        metavar="MODEL",
        help="Planner model (default gpt-5.4-mini; MEDDOX_PLANNER_MODEL or this flag)",
    )
    p.add_argument(
        "--examiner-model",
        type=str,
        default=None,
        metavar="MODEL",
        help="Examiner model (default gpt-5.2; MEDDOX_EXAMINER_MODEL or this flag)",
    )
    p.add_argument(
        "--student-model",
        type=str,
        default=None,
        metavar="MODEL",
        help="Student model (default gpt-5.2; MEDDOX_STUDENT_MODEL or this flag)",
    )
    p.add_argument(
        "--entity-miner-model",
        type=str,
        default=None,
        metavar="MODEL",
        help="Entity Miner model (default gpt-5.4-mini; MEDDOX_ENTITY_MINER_MODEL or this flag)",
    )
    p.add_argument(
        "--judge-model",
        type=str,
        default=None,
        metavar="MODEL",
        help="Judge model (default claude-sonnet-4-7; MEDDOX_JUDGE_MODEL or this flag)",
    )
    p.add_argument(
        "--reflector-model",
        type=str,
        default=None,
        metavar="MODEL",
        help="Reflector / experience-memory model (default gpt-5.4-mini; MEDDOX_REFLECTOR_MODEL or this flag)",
    )
    p.add_argument(
        "--summary-rerank-model",
        type=str,
        default=None,
        metavar="MODEL",
        help="Summary-index reranker (default gpt-5.4-mini; MEDDOX_SUMMARY_RERANK_MODEL or this flag)",
    )
    p.add_argument(
        "--consistency-refiner-model",
        type=str,
        default=None,
        metavar="MODEL",
        help="Consistency Refiner (default gpt-5.2; MEDDOX_CONSISTENCY_REFINER_MODEL or this flag)",
    )


def _resolve_chunk_concurrency(args: argparse.Namespace, models: MultiAgentModelConfig) -> int:
    """Document-unit concurrency: MEDDOX_MAX_CONCURRENCY / --chunk-concurrency; default 80 (independent of Judge rate limits)."""
    _ = models
    env = os.environ.get("MEDDOX_MAX_CONCURRENCY", "").strip()
    if env.isdigit():
        return max(1, int(env))
    cli = getattr(args, "chunk_concurrency", None)
    if cli is not None:
        return max(1, int(cli))
    return 80


def _multi_agent_models_from_cli_args(args: argparse.Namespace) -> MultiAgentModelConfig:
    base = MultiAgentModelConfig.from_env()
    kw = {}
    for name in (
        "planner_model",
        "examiner_model",
        "student_model",
        "entity_miner_model",
        "judge_model",
        "reflector_model",
        "summary_rerank_model",
        "consistency_refiner_model",
    ):
        v = getattr(args, name, None)
        if v is not None and str(v).strip():
            kw[name] = str(v).strip()
    return replace(base, **kw) if kw else base


def _register_preprocess_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--doc-id", type=str, default=None, help="Document ID (default: input file stem)")
    p.add_argument(
        "--enrichment-backend",
        choices=["cloud", "skip"],
        default="skip",
        help="Figure/table enrichment: cloud = OpenAI-compatible vision API (ENRICHMENT_* env vars); skip (default)",
    )
    p.add_argument("--summary-levels", type=int, nargs="+", default=[1, 2, 3], help="Heading levels for which to write summaries")
    p.add_argument("--summary-ratio", type=float, default=0.10, help="Summary length as a fraction of the source text")
    p.add_argument("--summary-concurrency", type=int, default=1, help="Summary-generation concurrency (default: 1)")
    p.add_argument(
        "--max-summary-chunk",
        type=int,
        default=4000,
        metavar="N",
        help="If a section exceeds N characters, summarize it in windows (default 4000); <=0 disables length splitting",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Write a summary-window preview only (summary_chunks_preview.json); no LLM calls and no summary_db",
    )


def _register_generate_args(p: argparse.ArgumentParser) -> None:
    """Synthesis arguments shared by `generate` and `pipeline` (identical defaults)."""
    p.add_argument(
        "--summary-data-root",
        type=str,
        default=None,
        metavar="DIR",
        help=(
            "Merge summary banks: root directory whose subfolders each contain summary_db.json; "
            "corresponding processed_docs/*.processed.json files are loaded to expand retrieval text"
        ),
    )
    p.add_argument(
        "--synthesis-mode",
        choices=["knowledge", "clinical"],
        default="knowledge",
        help=(
            "Synthesis stage: knowledge = Knowledge Construction (KC); "
            "clinical = Clinical Integration (CI: overlapping windows, case construction, Consistency Refiner)"
        ),
    )

    # ---- document units ----
    p.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=[2, 3],
        help=(
            "Keep only these heading levels (default 2 3). Body text is the exclusive slice until the next heading; "
            "a single L>1 also includes L-1. Use --all-heading-levels to cover every heading."
        ),
    )
    p.add_argument("--all-heading-levels", action="store_true", help="Do not filter by heading level (overrides --levels)")
    p.add_argument("--limit", type=int, default=None, help="Limit the number of document units; with --random-chunks this is the sample size")
    p.add_argument("--random-chunks", action="store_true", help="Sample document units at random (use with --limit)")
    p.add_argument("--random-seed", type=int, default=None, help="Random seed for --random-chunks")
    p.add_argument(
        "--focus-uid",
        action="append",
        default=None,
        metavar="UID",
        help="Restrict generation to these heading UIDs (repeatable); 'doc_id:item:00001234' or 'item:00001234'",
    )
    p.add_argument(
        "--focus-mode",
        choices=["subtree", "exact"],
        default="subtree",
        help="Focus match: subtree = heading and its descendants; exact = that heading only (default: subtree)",
    )
    p.add_argument("--max-questions", type=int, default=None, help="KC: max questions per document unit (caps the examination rounds T)")
    p.add_argument("--max-qa", type=int, default=None, help="Max accepted experiences in this run")

    # ---- Knowledge Construction ----
    p.add_argument(
        "--kc-coverage-rho",
        dest="kc_coverage_rho",
        type=float,
        default=0.8,
        help="KC: stop a document unit once entity coverage Cov=|Zcov ∩ Zx|/|Zx| >= ρ (Algorithm E.1; default 0.8)",
    )
    p.add_argument(
        "--kc-coverage-stop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="KC: enable coverage-based stopping (default: on)",
    )
    p.add_argument(
        "--best-of-n",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="KC: Best-of-N Examiner over core / long-tail entities (default: on)",
    )
    p.add_argument(
        "--best-of-n-candidates",
        type=int,
        default=None,
        metavar="N",
        help="KC: Best-of-N candidates per question (default: MEDDOX_BEST_OF_N, else 3)",
    )
    p.add_argument(
        "--disable-dynamic-constraint-matrix",
        action="store_true",
        help="KC: do not restrict the Planner's task/difficulty choices with the dynamic constraint matrix",
    )

    # ---- Clinical Integration ----
    p.add_argument("--ci-chunk-size", type=int, default=4000, help="CI: window length in characters (default 4000)")
    p.add_argument("--ci-chunk-overlap", type=int, default=500, help="CI: window overlap in characters (default 500)")
    p.add_argument(
        "--ci-chunk-text-scope",
        choices=["full_subtree", "immediate"],
        default="full_subtree",
        help="CI text scope: full_subtree = full subtree under each heading, then slide; immediate = same slices as KC",
    )
    p.add_argument("--ci-min-chunk-chars", type=int, default=1000, help="CI: minimum characters per window; shorter windows are merged or dropped")
    p.add_argument("--ci-wide-summary-k", type=int, default=28, help="CI: summary keyword shortlist size before reranking")
    p.add_argument("--ci-rerank-keep", type=int, default=12, help="CI: reranked summaries kept in the evidence pool")
    p.add_argument("--ci-keyword-relevance-weight", type=float, default=0.45, help="CI: keyword weight in the summary rerank score (0-1)")

    # ---- Student retrieval ----
    p.add_argument("--summary-top-k", type=int, default=8, help="KC: keyword retrieval top-k over the summary bank")
    p.add_argument("--rag-top-k", type=int, default=5, help="Top-K evidence chunks C(q)")
    p.add_argument(
        "--rag-chunk-mode",
        choices=["fine", "section"],
        default="fine",
        help="KC evidence granularity: fine = sliding windows within sections; section = one item per section",
    )
    p.add_argument("--rag-max-window-chars", type=int, default=900, help="Sliding-window length for fine-grained evidence chunks")
    p.add_argument("--rag-window-overlap", type=int, default=100, help="Sliding-window overlap for fine-grained evidence chunks")
    p.add_argument("--rag-min-header-chunk", type=int, default=120, help="Minimum preface length when splitting on headings")
    p.add_argument("--rag-min-section-body", type=int, default=40, help="Short section bodies below this length are merged")
    p.add_argument("--rag-max-corpus-items", type=int, default=220, help="Max candidate chunks sent to the embedding model")
    p.add_argument(
        "--embedding-model-path",
        type=str,
        default=None,
        help=(
            f"SentenceTransformer directory or Hugging Face id (default {DEFAULT_EMBEDDING_MODEL_PATH}; "
            "override with MEDDOX_EMBEDDING_MODEL_PATH)"
        ),
    )
    p.add_argument("--device", type=str, default=None, help="Embedding device (cuda/cpu)")

    # ---- Judge / revision / Reflector ----
    p.add_argument(
        "--judge-mode",
        choices=["unified", "per-metric"],
        default="unified",
        help="Judge: unified = one call scores all three dimensions (default); per-metric = one call per dimension",
    )
    p.add_argument("--judge-max-source-chars", type=int, default=8000, help="Judge: max characters of the source evidence")
    p.add_argument("--judge-max-rag-chunk", type=int, default=1000, help="Judge: max characters per evidence snippet")
    p.add_argument(
        "--max-revision-rounds",
        type=int,
        default=MAX_REVISION_ROUNDS,
        metavar="R",
        help=f"Maximum rounds per sample in Algorithm E.2 (default {MAX_REVISION_ROUNDS}; MEDDOX_MAX_REVISION_ROUNDS)",
    )
    p.add_argument(
        "--reflector-period",
        type=int,
        default=REFLECTOR_PERIOD,
        metavar="K",
        help=f"Reflector batch size: distill rules after K new trajectories (default {REFLECTOR_PERIOD}; MEDDOX_REFLECTOR_PERIOD)",
    )
    p.add_argument(
        "--reflector-memory",
        type=str,
        default=None,
        metavar="JSON",
        help="Optional memory-bank file M to load at start and update after each reflection",
    )

    _register_multi_agent_model_args(p)
    _register_llm_backend_args(p)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume: read dataset.json / traces.json / chunk_skips.json under the output directory and skip finished units",
    )
    p.add_argument(
        "--chunk-concurrency",
        type=int,
        default=None,
        metavar="N",
        help="Max concurrent document units (default 80; MEDDOX_MAX_CONCURRENCY)",
    )
    p.add_argument(
        "--judge-concurrency",
        type=int,
        default=None,
        metavar="N",
        help="Global cap on concurrent Judge API calls for Claude judge models (default 5; MEDDOX_JUDGE_CONCURRENCY)",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meddox-syn",
        description="MedDoX synthesis: multi-agent experience construction (KC / CI)",
    )
    sub = parser.add_subparsers(dest="command", help="Subcommands")

    pre = sub.add_parser("preprocess", help="Document preprocess: figure/table enrichment and summary bank")
    pre.add_argument("--input-json", type=str, required=True, help="Path to a MinerU content_list.json export")
    pre.add_argument("--output-dir", type=str, required=True, help="Output directory")
    _register_preprocess_args(pre)
    pre.add_argument("--skip-summary", action="store_true", help="Skip summary generation (enrichment and cleaning only)")
    _register_llm_backend_args(pre)

    gen = sub.add_parser("generate", help="Multi-agent experience synthesis")
    gen.add_argument("--input-processed-json", type=str, required=True, help="Path to a preprocessed document JSON")
    gen.add_argument(
        "--summary-db",
        type=str,
        default=None,
        help="Path to one summary_db.json (ignored when --summary-data-root is set)",
    )
    gen.add_argument("--output", type=str, required=True, help="Output directory")
    gen.add_argument("--doc-id", type=str, default=None, help="Document ID")
    gen.add_argument(
        "--chunk-manifest",
        type=str,
        default=None,
        metavar="JSON",
        help="Run only the document units listed for this book in the manifest",
    )
    _register_generate_args(gen)

    pipe = sub.add_parser("pipeline", help="End-to-end: preprocess then generate")
    pipe.add_argument("--input-json", type=str, required=True, help="Path to a MinerU content_list.json export")
    pipe.add_argument("--output", type=str, required=True, help="Output directory")
    _register_preprocess_args(pipe)
    _register_generate_args(pipe)

    return parser


def _run_preprocess(args, token_tracker: TokenUsageTracker | None = None) -> Path:
    """Run preprocess; return the output directory."""
    from meddox.doc_preprocess.content_enrichment.base import ContentEnricher
    from meddox.doc_preprocess.med_doc_agent import MedDocAgent

    input_path = Path(args.input_json)
    output_dir = Path(args.output_dir if hasattr(args, "output_dir") else args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    doc_id = args.doc_id or input_path.stem

    data = ContentEnricher.load_json(input_path)
    data = ContentEnricher.clean_data(data)

    if args.enrichment_backend == "cloud":
        from meddox.doc_preprocess.content_enrichment.cloud_api import CloudContentEnricher
        enricher = CloudContentEnricher(token_tracker=token_tracker)
        data = enricher.enrich_content_list(data, input_path)
        print("[INFO] Cloud enrichment finished")
    else:
        print("[INFO] Skipping figure/table enrichment")

    enriched_path = output_dir / f"{doc_id}_enriched.json"
    ContentEnricher.save_json(data, enriched_path)
    print(f"[INFO] Enriched JSON written to {enriched_path}")

    skip_summary = getattr(args, "skip_summary", False)
    dry_run = getattr(args, "dry_run", False)

    if dry_run:
        agent = MedDocAgent(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
            model=os.getenv("OPENAI_MODEL"),
            token_tracker=token_tracker,
            openai_client=None,
        )
        agent.add_document_from_data(doc_id=doc_id, data=data)
        summary_levels = tuple(getattr(args, "summary_levels", [1, 2, 3]))
        summary_ratio = getattr(args, "summary_ratio", 0.10)
        max_summary_chunk = int(getattr(args, "max_summary_chunk", 4000) or 0)
        preview = agent.dry_run_summary_chunks(
            doc_ids=[doc_id],
            levels=summary_levels,
            max_summary_chunk=max_summary_chunk,
            summary_ratio=summary_ratio,
            min_summary_chars=80,
        )
        preview_path = output_dir / "summary_chunks_preview.json"
        with open(preview_path, "w", encoding="utf-8") as f:
            json.dump(preview, f, ensure_ascii=False, indent=2)
        st = preview.get("stats") or {}
        print(
            f"[INFO] --dry-run: window preview written to {preview_path} "
            f"(sections={st.get('total_sections')}, chunks={st.get('total_chunks')}, "
            f"multi_chunk_sections={st.get('sections_with_multiple_chunks')})"
        )
        return output_dir

    if skip_summary:
        print("[INFO] Skipping summary generation")
        return output_dir

    _be = _llm_backend_from_args(args)
    _sync_oc = None
    if _be == "azure":
        from meddox.llm_clients import build_sync_llm_client

        _sync_oc = build_sync_llm_client(
            backend="azure",
            azure_tenant_id=getattr(args, "azure_tenant_id", None),
            azure_api_version=getattr(args, "azure_api_version", None),
        )

    agent = MedDocAgent(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        model=os.getenv("OPENAI_MODEL"),
        token_tracker=token_tracker,
        openai_client=_sync_oc,
    )
    agent.add_document_from_data(doc_id=doc_id, data=data)

    summary_db_path = output_dir / "summary_db.json"
    processed_docs_dir = output_dir / "processed_docs"

    summary_levels = tuple(getattr(args, "summary_levels", [1, 2, 3]))
    summary_ratio = getattr(args, "summary_ratio", 0.10)
    summary_concurrency = getattr(args, "summary_concurrency", 1)
    max_summary_chunk = int(getattr(args, "max_summary_chunk", 4000) or 0)

    agent.generate_summaries(
        doc_ids=[doc_id],
        levels=summary_levels,
        summary_ratio=summary_ratio,
        concurrency=summary_concurrency,
        max_summary_chunk=max_summary_chunk,
        summary_db_path=summary_db_path,
        processed_docs_dir=processed_docs_dir,
        show_progress=True,
    )

    print(f"[INFO] Preprocess finished. Output directory: {output_dir}")
    return output_dir



async def _run_generate(args, token_tracker: TokenUsageTracker | None = None):
    """Run multi-agent experience synthesis"""
    from meddox.doc_preprocess.med_doc_agent import MedDocAgent
    from meddox.llm_clients import build_async_llm_clients, build_sync_llm_client
    from meddox.orchestration.knowledge_construction_board import KnowledgeConstructionBoard
    from meddox.rag.dynamic_vector_rag import DynamicVectorRAG
    from meddox.utils.generation_resume import chunk_resume_key, load_resume_bundle
    from meddox.utils.question_chunk_builder import sample_random_question_chunks

    processed_json = Path(args.input_processed_json)
    summary_data_root = getattr(args, "summary_data_root", None) or None
    summary_db_arg = getattr(args, "summary_db", None) or None

    synthesis_mode = str(getattr(args, "synthesis_mode", "knowledge") or "knowledge")

    if not processed_json.exists():
        print(f"Processed JSON not found: {processed_json}")
        return

    _be = _llm_backend_from_args(args)
    _sync_oc = None
    if _be == "azure":
        _sync_oc = build_sync_llm_client(
            backend="azure",
            azure_tenant_id=getattr(args, "azure_tenant_id", None),
            azure_api_version=getattr(args, "azure_api_version", None),
        )
    client_gpt, judge_client = build_async_llm_clients(
        backend=_be,
        azure_tenant_id=getattr(args, "azure_tenant_id", None),
        azure_api_version=getattr(args, "azure_api_version", None),
    )

    med_doc = MedDocAgent(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        model=os.getenv("OPENAI_MODEL"),
        token_tracker=token_tracker,
        openai_client=_sync_oc,
    )

    doc_id = args.doc_id or processed_json.stem.replace(".processed", "").replace("_enriched", "")
    med_doc.add_document_from_file(processed_json, doc_id=doc_id)

    if summary_data_root:
        root = Path(summary_data_root)
        if not root.is_dir():
            print(f"Summary-data root is missing or not a directory: {root}")
            return
        stats = med_doc.load_summary_data_root(root)
        print(
            f"[INFO] Merged summary bank: files={stats.get('summary_files_merged', 0)}, "
            f"auto-loaded books={len(stats.get('auto_loaded_books', []))}"
        )
    elif summary_db_arg:
        summary_db_path = Path(summary_db_arg)
        if not summary_db_path.exists():
            print(f"summary_db not found: {summary_db_path}")
            return
        if summary_db_path.is_dir():
            print(f"[INFO] Loading {summary_db_path} as a summary-data root")
            med_doc.load_summary_data_root(summary_db_path)
        else:
            med_doc.load_summary_db(summary_db_path)
    else:
        print("Provide --summary-data-root or --summary-db to load the summary bank")
        return

    book = med_doc.get_book(doc_id)
    if getattr(args, "all_heading_levels", False):
        _levels_arg = None
    else:
        _levels_arg = list(args.levels)
    chunk_uids = book.iter_section_uids_for_question_chunks(levels=_levels_arg)
    if getattr(args, "all_heading_levels", False):
        print(f"[INFO] --all-heading-levels: using all {len(chunk_uids)} headings (no level filter).")

    focus_uids = getattr(args, "focus_uid", None) or []
    focus_uids = [str(x).strip() for x in focus_uids if str(x).strip()]
    focus_mode = str(getattr(args, "focus_mode", "subtree") or "subtree").strip().lower()
    if focus_uids:
        focus_set = set(focus_uids)
        item_token_re = re.compile(r"item:(\d{8,})$", re.IGNORECASE)
        # Extract item:######## from a full uid or a bare item id so a drifted doc_id still matches
        suffix_tokens: set[str] = set()
        for raw in focus_uids:
            m = item_token_re.search(raw.replace(" ", ""))
            if m:
                suffix_tokens.add(f"item:{m.group(1)}")

        def _head_uid_hits(huid: str) -> bool:
            s = str(huid)
            if s in focus_set:
                return True
            for tok in suffix_tokens:
                if s.endswith(tok) or s.endswith(":" + tok):
                    return True
            return False

        def _is_under_focus(suid: str) -> bool:
            if _head_uid_hits(suid):
                return True
            if focus_mode == "exact":
                return False
            # subtree: a unit belongs if its heading_path contains any focus uid
            try:
                item = book.get_item_ref(suid)
            except Exception:
                return False
            hp = item.get("heading_path", {}) or {}
            for _lv, head_uid in (hp.items() if isinstance(hp, dict) else []):
                if _head_uid_hits(str(head_uid)):
                    return True
            return False

        before = len(chunk_uids)
        chunk_uids = [u for u in chunk_uids if _is_under_focus(u)]
        after = len(chunk_uids)
        print(f"[INFO] focus-uid applied: kept={after}/{before}, mode={focus_mode}, focus_uids={focus_uids}")
        if after == 0 and before > 0:
            print(
                "[WARN] focus-uid matched no document unit. Check:"
                "1) use a UID from this book (or --focus-uid item:00002313);"
                "2) use --focus-mode subtree for a whole chapter;"
                "3) --levels must include the heading level of that section (or use two adjacent levels)."
            )

    if not getattr(args, "random_chunks", False) and args.limit is not None:
        chunk_uids = chunk_uids[: args.limit]

    from meddox.utils.question_chunk_builder import expand_synthesis_chunks

    chunks = expand_synthesis_chunks(
        book,
        chunk_uids,
        synthesis_mode=synthesis_mode,
        levels=None if _levels_arg is None else list(args.levels),
        ci_chunk_text_scope=str(getattr(args, "ci_chunk_text_scope", "full_subtree") or "full_subtree"),
        ci_min_chunk_chars=int(getattr(args, "ci_min_chunk_chars", 1000) or 0),
        ci_chunk_size=int(getattr(args, "ci_chunk_size", 4000) or 4000),
        ci_chunk_overlap=int(getattr(args, "ci_chunk_overlap", 500) or 0),
    )
    if getattr(args, "random_chunks", False):
        rseed = getattr(args, "random_seed", None)
        if args.limit is not None:
            chunks = sample_random_question_chunks(chunks, n=args.limit, seed=rseed)
        else:
            chunks = sample_random_question_chunks(chunks, n=None, seed=rseed)

    manifest_path = getattr(args, "chunk_manifest", None)
    if manifest_path:
        from meddox.utils.chunk_manifest import keys_for_book
        from meddox.utils.generation_resume import chunk_resume_key as _chunk_key

        book_name = os.environ.get("MEDDOX_BOOK_NAME", "").strip() or processed_json.stem
        wanted = keys_for_book(manifest_path, book_name)
        if wanted is None:
            print(f"[WARN] chunk-manifest has no entries for {book_name}; nothing to generate.")
            chunks = []
        else:
            order = {k: i for i, k in enumerate(wanted)}
            kept = [c for c in chunks if _chunk_key(c) in order]
            kept.sort(key=lambda c: order[_chunk_key(c)])
            print(f"[INFO] chunk-manifest filter: {len(kept)}/{len(chunks)} in {book_name}")
            chunks = kept

    if getattr(args, "random_chunks", False):
        print(
            f"Loaded {len(chunks)} document units (random sample, seed={getattr(args, 'random_seed', None)!r}). "
            f"Starting generation..."
        )
    else:
        print(f"Loaded {len(chunks)} chunks. Starting generation...")
    if not chunks:
        hint = (
            f"CI drops windows shorter than --ci-min-chunk-chars ({getattr(args, 'ci_min_chunk_chars', 1000)}); "
            "lower it for short documents."
            if synthesis_mode == "clinical"
            else "check --levels / --all-heading-levels / --focus-uid / --limit."
        )
        print(f"[WARN] No document units selected; {hint}")

    models_cfg = _multi_agent_models_from_cli_args(args)
    chunk_conc = _resolve_chunk_concurrency(args, models_cfg)
    out_path = Path(args.output)
    do_resume = bool(getattr(args, "resume", False))
    resume_rd = resume_rt = resume_rs = None
    resume_q_kc = resume_q_ci = 0
    if do_resume:
        if not out_path.is_dir():
            print("[WARN] --resume needs an existing output directory; starting fresh")
            do_resume = False
        elif not (out_path / "dataset.json").is_file() and not (out_path / "chunk_skips.json").is_file():
            print("[WARN] --resume did not find dataset.json or chunk_skips.json; starting fresh")
            do_resume = False
    if do_resume:
        _keys, resume_rd, resume_rt, resume_rs, resume_q_kc, resume_q_ci = load_resume_bundle(out_path)
        print(
            f"[INFO] Resume: merged {len(resume_rd)} experiences, {len(resume_rt)} traces, {len(resume_rs)} skips; "
            f"finished unit keys={len(_keys)}"
        )
        if _keys:
            n_plan = len(chunks)
            chunks = [c for c in chunks if chunk_resume_key(c) not in _keys]
            print(f"[INFO] Resume: remaining units {len(chunks)} / planned {n_plan}")
    mjc = getattr(args, "judge_concurrency", None)
    mj_model_l = str(models_cfg.judge_model or "").lower()
    if "claude" in mj_model_l:
        mj_note = f"Judge (Claude) global API concurrency = {mjc if mjc is not None else 5} (MEDDOX_JUDGE_CONCURRENCY or --judge-concurrency)"
    else:
        mj_note = "Judge model is not Claude; the Claude-specific rate limit is off"
    print(f"[INFO] document-unit concurrency = {chunk_conc}; {mj_note}")

    embedding_model_path = str(getattr(args, "embedding_model_path", "") or "")
    embedding_model_path = embedding_model_path.replace("\r", "").replace("\n", "").strip() or DEFAULT_EMBEDDING_MODEL_PATH

    judge_unified = str(getattr(args, "judge_mode", "unified") or "unified") == "unified"
    max_revision_rounds = int(getattr(args, "max_revision_rounds", MAX_REVISION_ROUNDS) or MAX_REVISION_ROUNDS)
    reflector_period = int(getattr(args, "reflector_period", REFLECTOR_PERIOD) or REFLECTOR_PERIOD)
    reflector_memory = getattr(args, "reflector_memory", None) or None

    vector_rag = getattr(args, "vector_rag", None)
    if vector_rag is None:
        vector_rag = DynamicVectorRAG(
            embedding_model_path=embedding_model_path,
            device=args.device,
        )

    if synthesis_mode == "clinical":
        from meddox.orchestration.clinical_integration_board import ClinicalIntegrationBoard


        board = ClinicalIntegrationBoard(
            med_doc_agent=med_doc,
            doc_id=doc_id,
            vector_rag=vector_rag,
            token_tracker=token_tracker,
            client_gpt=client_gpt,
            judge_client=judge_client,
            max_total_approved=args.max_qa,
            rag_top_k=args.rag_top_k,
            rag_max_window_chars=args.rag_max_window_chars,
            rag_window_overlap=args.rag_window_overlap,
            rag_min_header_chunk=args.rag_min_header_chunk,
            rag_min_section_body_chars=getattr(args, "rag_min_section_body", 40),
            rag_max_corpus_items=args.rag_max_corpus_items,
            wide_summary_k=int(getattr(args, "ci_wide_summary_k", 28) or 28),
            summary_rerank_keep=int(getattr(args, "ci_rerank_keep", 12) or 12),
            summary_keyword_weight=float(getattr(args, "ci_keyword_relevance_weight", 0.45) or 0.45),
            multi_agent_models=models_cfg,
            judge_max_source_chars=int(getattr(args, "judge_max_source_chars", 8000) or 8000),
            judge_max_rag_chunk_chars=int(getattr(args, "judge_max_rag_chunk", 1000) or 1000),
            embedding_model_path=embedding_model_path,
            device=getattr(args, "device", None),
            judge_unified=judge_unified,
            max_revision_rounds=max_revision_rounds,
            reflector_period=reflector_period,
            reflector_memory_path=reflector_memory,
            chunk_concurrency=chunk_conc,
            judge_api_concurrency=mjc,
            resume_qa_dataset=resume_rd if do_resume else None,
            resume_process_traces=resume_rt if do_resume else None,
            resume_chunk_skips=resume_rs if do_resume else None,
            resume_qa_n=resume_q_ci if do_resume else 0,
        )
    else:
        board = KnowledgeConstructionBoard(
            med_doc_agent=med_doc,
            doc_id=doc_id,
            vector_rag=vector_rag,
            client_gpt=client_gpt,
            judge_client=judge_client,
            chunk_concurrency=chunk_conc,
            max_questions_per_chunk=args.max_questions,
            max_total_approved=args.max_qa,
            summary_top_k=args.summary_top_k,
            rag_top_k=args.rag_top_k,
            rag_chunk_mode=args.rag_chunk_mode,
            rag_max_window_chars=args.rag_max_window_chars,
            rag_window_overlap=args.rag_window_overlap,
            rag_min_header_chunk=args.rag_min_header_chunk,
            rag_min_section_body_chars=args.rag_min_section_body,
            rag_max_corpus_items=args.rag_max_corpus_items,
            token_tracker=token_tracker,
            use_best_of_n=getattr(args, "best_of_n", True),
            best_of_n_candidates=getattr(args, "best_of_n_candidates", None),
            multi_agent_models=models_cfg,
            kc_coverage_rho=getattr(args, "kc_coverage_rho", 0.8),
            kc_coverage_enabled=getattr(args, "kc_coverage_stop", True),
            enable_dynamic_constraint_matrix=not getattr(args, "disable_dynamic_constraint_matrix", False),
            judge_unified=judge_unified,
            max_revision_rounds=max_revision_rounds,
            reflector_period=reflector_period,
            reflector_memory_path=reflector_memory,
            embedding_model_path=embedding_model_path,
            resume_qa_dataset=resume_rd if do_resume else None,
            resume_process_traces=resume_rt if do_resume else None,
            resume_chunk_skips=resume_rs if do_resume else None,
            resume_qa_counter=resume_q_kc if do_resume else 0,
            judge_api_concurrency=mjc,
        )

    # Persist atomically after each finished document unit
    try:
        board.set_persist_dir(args.output, background=(_be == "azure"))
    except AttributeError:
        pass

    # Progress bar counts finished document units (dataset/skip counts are live)
    try:
        from tqdm.asyncio import tqdm as _tqdm  # type: ignore
        _has_tqdm = True
    except Exception:
        _tqdm = None
        _has_tqdm = False

    async def _wrap(coro):
        await coro
        if _pbar is not None:
            _pbar.update(1)
            _pbar.set_postfix(
                qa=len(board.qa_dataset),
                skip=len(board.chunk_skips),
                refresh=False,
            )

    _pbar = None
    if _has_tqdm:
        _pbar = _tqdm(total=len(chunks), desc="chunks", unit="chunk")
    chunk_tasks = [
        _wrap(
            board.process_single_chunk(
                chunk["full_text"],
                meta={
                    "title": chunk["title"],
                    "heading_uid": chunk.get("heading_uid"),
                    "chunk_text_level": chunk.get("chunk_text_level"),
                    "retrieval_core_parent_level": chunk.get("retrieval_core_parent_level"),
                    "retrieval_core_text": chunk.get("retrieval_core_text") or "",
                    "subchunk_index": chunk.get("subchunk_index"),
                    "subchunk_total": chunk.get("subchunk_total"),
                },
                chunk_index=idx,
            )
        )
        for idx, chunk in enumerate(chunks)
    ]
    await asyncio.gather(*chunk_tasks)
    if _pbar is not None:
        _pbar.close()

    try:
        await board.flush_pending_persist()
    except AttributeError:
        pass
    board.save_results(args.output)
    print(f"\nAll completed. Data saved to {args.output}")


async def _run_pipeline(args):
    """End-to-end: preprocess + generate"""
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    token_tracker = TokenUsageTracker()

    args.output_dir = str(output_dir / "preprocess")
    _run_preprocess(args, token_tracker=token_tracker)

    if getattr(args, "dry_run", False):
        print("[INFO] pipeline: --dry-run, skipping generate")
        return

    preprocess_dir = output_dir / "preprocess"
    doc_id = args.doc_id or Path(args.input_json).stem

    processed_docs_dir = preprocess_dir / "processed_docs"
    processed_files = list(processed_docs_dir.glob("*.processed.json"))
    if not processed_files:
        enriched = preprocess_dir / f"{doc_id}_enriched.json"
        if enriched.exists():
            processed_files = [enriched]

    if not processed_files:
        print("[ERROR] Preprocess did not write a processed JSON file")
        return

    summary_db_path = preprocess_dir / "summary_db.json"
    ext_root = getattr(args, "summary_data_root", None) or None
    if not ext_root and not summary_db_path.exists():
        print("[ERROR] Preprocess did not write summary_db.json, and --summary-data-root was not set")
        return

    gen_args = argparse.Namespace(**vars(args))
    gen_args.input_processed_json = str(processed_files[0])
    gen_args.summary_db = None if ext_root else str(summary_db_path)
    gen_args.output = str(output_dir / "results")
    gen_args.doc_id = doc_id
    gen_args.chunk_manifest = None
    await _run_generate(gen_args, token_tracker=token_tracker)

    token_path = output_dir / "token_usage.json"
    token_tracker.save_json(token_path)
    totals = token_tracker.to_dict().get("totals", {})
    print(
        "[INFO] Pipeline token usage | "
        f"calls={totals.get('calls', 0)} "
        f"prompt={totals.get('prompt_tokens', 0)} "
        f"completion={totals.get('completion_tokens', 0)} "
        f"total={totals.get('total_tokens', 0)} "
        f"saved={token_path}"
    )


def cli_entry():
    parser = _build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    if args.command == "preprocess":
        token_tracker = TokenUsageTracker()
        out_dir = _run_preprocess(args, token_tracker=token_tracker)
        token_path = Path(out_dir) / "token_usage.json"
        token_tracker.save_json(token_path)
        totals = token_tracker.to_dict().get("totals", {})
        print(
            "[INFO] Preprocess token usage | "
            f"calls={totals.get('calls', 0)} "
            f"prompt={totals.get('prompt_tokens', 0)} "
            f"completion={totals.get('completion_tokens', 0)} "
            f"total={totals.get('total_tokens', 0)} "
            f"saved={token_path}"
        )
    elif args.command == "generate":
        token_tracker = TokenUsageTracker()
        asyncio.run(_run_generate(args, token_tracker=token_tracker))
        token_path = Path(args.output) / "token_usage.json"
        token_tracker.save_json(token_path)
        totals = token_tracker.to_dict().get("totals", {})
        print(
            "[INFO] Generate token usage | "
            f"calls={totals.get('calls', 0)} "
            f"prompt={totals.get('prompt_tokens', 0)} "
            f"completion={totals.get('completion_tokens', 0)} "
            f"total={totals.get('total_tokens', 0)} "
            f"saved={token_path}"
        )
    elif args.command == "pipeline":
        asyncio.run(_run_pipeline(args))
    else:
        parser.print_help()


if __name__ == "__main__":
    cli_entry()
