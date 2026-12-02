import asyncio
import json
import os
import tempfile
from types import SimpleNamespace
from typing import Any, ClassVar, Dict, List, Optional

from meddox.utils.chunk_buffer import CURRENT_CHUNK_BUFFER, ChunkBuffer

from openai import AsyncOpenAI

from meddox.agents.planner import Planner
from meddox.agents.examiner import Examiner, generate_question_keywords
from meddox.agents.best_of_n_examiner import BestOfNExaminer
from meddox.agents.judge import Judge
from meddox.agents.student import Student
from meddox.config import (
    API_KEY_GPT,
    BASE_URL_GPT,
    DEFAULT_EMBEDDING_MODEL_PATH,
    KNOWLEDGE_FORBIDDEN_PLANNER_TASK_KEYS,
    KNOWLEDGE_MATRIX_EMPTY_FALLBACK_TASK,
    KNOWLEDGE_PLANNER_TASK_ALLOWLIST,
    KNOWLEDGE_PLANNER_TASK_FALLBACK,
    MAX_REVISION_ROUNDS,
    MEDICAL_TASKS,
    REFLECTOR_PERIOD,
)
from meddox.multi_agent_models import MultiAgentModelConfig
from meddox.agents.entity_miner import EntityMiner
from meddox.doc_preprocess.med_doc_agent import MedDocAgent
from meddox.planning.dynamic_constraint_matrix import apply_dynamic_constraint_matrix
from meddox.planning.entity_coverage import (
    coverage_counts,
    coverage_ratio,
    entities_used_in_experience,
    entity_universe,
    should_stop_knowledge_coverage,
)
from meddox.rag.dynamic_vector_rag import DynamicVectorRAG
from meddox.state.agent_state import AgentState
from meddox.agents.reflector import Reflector
from meddox.utils.generation_resume import chunk_resume_key
from meddox.utils.token_usage import TokenUsageTracker


class KnowledgeConstructionBoard:
    """Knowledge Construction stage (Algorithm E.1, p.stage = Knowledge) over a blackboard state."""

    # Planner: units scoring below this floor are treated as non-informative and skipped
    PLANNER_MIN_SCORE: ClassVar[int] = 3
    # Maximum examination rounds T per document unit
    MAX_EXAMINATION_ROUNDS: ClassVar[int] = 7

    def __init__(
        self,
        med_doc_agent: MedDocAgent,
        doc_id: str,
        vector_rag: DynamicVectorRAG,
        chunk_concurrency: int = 10,
        max_questions_per_chunk: Optional[int] = None,
        max_total_approved: Optional[int] = None,
        summary_top_k: int = 8,
        rag_top_k: int = 5,
        rag_chunk_mode: str = "fine",
        rag_max_window_chars: int = 900,
        rag_window_overlap: int = 100,
        rag_min_header_chunk: int = 120,
        rag_min_section_body_chars: int = 40,
        rag_max_corpus_items: int = 220,
        token_tracker: Optional[TokenUsageTracker] = None,
        use_best_of_n: bool = False,
        best_of_n_candidates: Optional[int] = None,
        entity_miner: Optional[EntityMiner] = None,
        multi_agent_models: Optional[MultiAgentModelConfig] = None,
        judge_unified: bool = True,
        judge_api_concurrency: Optional[int] = None,
        max_revision_rounds: int = MAX_REVISION_ROUNDS,
        reflector_period: int = REFLECTOR_PERIOD,
        reflector_memory_path: Optional[str] = None,
        embedding_model_path: Optional[str] = None,
        enable_dynamic_constraint_matrix: bool = True,
        client_gpt: Optional[Any] = None,
        judge_client: Optional[Any] = None,
        resume_qa_dataset: Optional[List[Any]] = None,
        resume_process_traces: Optional[List[Any]] = None,
        resume_chunk_skips: Optional[List[Any]] = None,
        resume_qa_counter: int = 0,
        kc_coverage_rho: float = 0.8,
        kc_coverage_enabled: bool = True,
        **kwargs: Any,
    ):
        _ = kwargs
        # Before planning questions: entity/density/knowledge-type signals feed the dynamic constraint matrix (same as the CLI)
        self.enable_dynamic_constraint_matrix = bool(enable_dynamic_constraint_matrix)
        self.kc_coverage_rho = float(kc_coverage_rho)
        self.kc_coverage_enabled = bool(kc_coverage_enabled)
        self.med_doc_agent = med_doc_agent
        self.doc_id = doc_id
        self.client_gpt = client_gpt or AsyncOpenAI(api_key=API_KEY_GPT, base_url=BASE_URL_GPT)
        self.token_tracker = token_tracker or TokenUsageTracker()
        self.use_best_of_n = use_best_of_n
        self._entity_miner = entity_miner
        self.multi_agent_models = (
            multi_agent_models if multi_agent_models is not None else MultiAgentModelConfig.from_env()
        )
        self.max_revision_rounds = max(1, int(max_revision_rounds))

        self.planner = Planner(
            self.client_gpt, token_tracker=self.token_tracker, model=self.multi_agent_models.planner_model
        )
        if use_best_of_n:
            self.examiner = BestOfNExaminer(
                self.client_gpt,
                token_tracker=self.token_tracker,
                n_candidates=best_of_n_candidates,
                examiner_model=self.multi_agent_models.examiner_model,
            )
        else:
            self.examiner = Examiner(
                self.client_gpt, token_tracker=self.token_tracker, model=self.multi_agent_models.examiner_model
            )
        self.student = Student(
            client_gpt=self.client_gpt,
            med_doc_agent=med_doc_agent,
            doc_id=doc_id,
            vector_rag=vector_rag,
            summary_top_k=summary_top_k,
            rag_top_k=rag_top_k,
            rag_chunk_mode=rag_chunk_mode,  # type: ignore[arg-type]
            rag_max_window_chars=rag_max_window_chars,
            rag_window_overlap=rag_window_overlap,
            rag_min_header_chunk=rag_min_header_chunk,
            rag_min_section_body_chars=rag_min_section_body_chars,
            rag_max_corpus_items=rag_max_corpus_items,
            token_tracker=self.token_tracker,
            student_model=self.multi_agent_models.student_model,
        )
        self.judge = Judge(
            judge_client if judge_client is not None else self.client_gpt,
            token_tracker=self.token_tracker,
            model=self.multi_agent_models.judge_model,
            rag_top_k=rag_top_k,
            unified_single_call=bool(judge_unified),
            api_request_concurrency=judge_api_concurrency,
        )
        # Reflector: batched Do / Don't rules and exemplars in the memory bank M (shares the RAG embedding model)
        _emb = (str(embedding_model_path or "")).replace("\r", "").replace("\n", "").strip() or DEFAULT_EMBEDDING_MODEL_PATH
        self.reflector = Reflector(
            period=reflector_period,
            embedding_model_path=_emb,
            memory_path=reflector_memory_path,
            model=self.multi_agent_models.reflector_model,
            stage="knowledge",
        )

        self.max_questions_per_chunk = max_questions_per_chunk
        self.max_total_approved = max_total_approved

        self._chunk_sem = asyncio.Semaphore(max(1, int(chunk_concurrency)))
        self.qa_dataset = list(resume_qa_dataset or [])
        self.process_traces = list(resume_process_traces or [])
        # Record skipped units (planner rejection or budget exhausted) to chunk_skips.json
        self.chunk_skips = list(resume_chunk_skips or [])
        self._qa_counter = int(resume_qa_counter or 0)

        # ---- Incremental persist, committed in chunk_index order ----
        self._persist_dir: Optional[str] = None
        self._persist_in_background: bool = False
        self._save_lock = asyncio.Lock()
        # chunk_index -> ChunkBuffer for finished units waiting their commit turn (serial write order)
        self._pending_chunks: Dict[int, ChunkBuffer] = {}
        self._next_commit_index: int = 0
        self._persist_task: Optional[asyncio.Task[None]] = None
        self._persist_dirty: bool = False
        self._persist_error: Optional[str] = None

    def _format_source_path(self, meta: Optional[Dict[str, Any]]) -> str:
        """
        Expand the source field from a single heading title to a root-to-leaf heading path,
        and append [window i/n] when a long section is split.
        """
        from meddox.utils.examiner_source_path import format_chunk_source_path

        try:
            book = self.med_doc_agent.get_book(self.doc_id)
        except Exception:
            book = None
        return format_chunk_source_path(book, dict(meta or {}))

    def _get_entity_miner(self) -> EntityMiner:
        if self._entity_miner is None:
            self._entity_miner = EntityMiner(
                self.client_gpt,
                token_tracker=self.token_tracker,
                model=self.multi_agent_models.entity_miner_model,
            )
        return self._entity_miner

    def _enrich_skip(self, meta: Dict[str, Any], rec: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(rec)
        out.setdefault("heading_uid", meta.get("heading_uid"))
        out["subchunk_index"] = meta.get("subchunk_index")
        out["subchunk_total"] = meta.get("subchunk_total")
        out["resume_chunk_key"] = chunk_resume_key(meta)
        return out

    # ---------- Incremental persist (per-unit buffers, ordered commit) ----------
    def set_persist_dir(self, output_dir: Optional[str], *, background: bool = False) -> None:
        """Set the incremental-persist directory; None flushes only in save_results."""
        self._persist_dir = output_dir
        self._persist_in_background = bool(background)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

    def _emit_qa(self, item: Dict[str, Any]) -> None:
        buf = CURRENT_CHUNK_BUFFER.get()
        if buf is not None:
            buf.qa.append(item)
        else:
            self.qa_dataset.append(item)

    def _emit_trace(self, item: Dict[str, Any]) -> None:
        buf = CURRENT_CHUNK_BUFFER.get()
        if buf is not None:
            buf.traces.append(item)
        else:
            self.process_traces.append(item)

    def _emit_skip(self, item: Dict[str, Any]) -> None:
        buf = CURRENT_CHUNK_BUFFER.get()
        if buf is not None:
            buf.skips.append(item)
        else:
            self.chunk_skips.append(item)

    async def _commit_chunk_buffer(self, buf: ChunkBuffer) -> None:
        """Merge buffers into the main lists in chunk_index order and persist atomically.

        If a lower index is still running, park this buffer in _pending_chunks
        until it is this unit's turn, so the on-disk order matches a serial run.
        """
        async with self._save_lock:
            self._pending_chunks[buf.chunk_index] = buf
            flushed = False
            while self._next_commit_index in self._pending_chunks:
                cur = self._pending_chunks.pop(self._next_commit_index)
                if self.max_total_approved is None:
                    self.qa_dataset.extend(cur.qa)
                else:
                    remain = max(0, int(self.max_total_approved) - len(self.qa_dataset))
                    if remain > 0:
                        self.qa_dataset.extend(cur.qa[:remain])
                self.process_traces.extend(cur.traces)
                self.chunk_skips.extend(cur.skips)
                self._next_commit_index += 1
                flushed = True
            do_persist = bool(flushed and self._persist_dir)
            out_dir = self._persist_dir
        if do_persist and out_dir:
            if self._persist_in_background:
                await self._trigger_background_persist()
            else:
                self._write_results_atomic(out_dir)

    async def _trigger_background_persist(self) -> None:
        """Start a background persist (coalesces frequent commits so generation is not blocked)."""
        if not self._persist_dir:
            return
        async with self._save_lock:
            if self._persist_error:
                raise RuntimeError(f"Incremental persist already failed: {self._persist_error}")
            self._persist_dirty = True
            task = self._persist_task
            if task is None or task.done():
                self._persist_task = asyncio.create_task(self._background_persist_worker())

    async def _background_persist_worker(self) -> None:
        while True:
            async with self._save_lock:
                if not self._persist_dir:
                    self._persist_dirty = False
                    self._persist_task = None
                    return
                if not self._persist_dirty:
                    self._persist_task = None
                    return
                self._persist_dirty = False
                out_dir = self._persist_dir
            try:
                await asyncio.to_thread(self._write_results_atomic, out_dir)
            except Exception as e:
                async with self._save_lock:
                    self._persist_error = str(e)
                    self._persist_task = None
                return

    async def flush_pending_persist(self) -> None:
        """Wait for background persist; raise if a previous persist failed."""
        task: Optional[asyncio.Task[None]]
        async with self._save_lock:
            task = self._persist_task
            err = self._persist_error
        if err:
            raise RuntimeError(f"Incremental persist failed: {err}")
        if task is not None:
            await task
        async with self._save_lock:
            err2 = self._persist_error
        if err2:
            raise RuntimeError(f"Incremental persist failed: {err2}")

    def _write_atomic(self, path: str, payload: Any) -> None:
        d = os.path.dirname(path) or "."
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".", suffix=".tmp", dir=d)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _write_results_atomic(self, output_dir: str) -> None:
        self._write_atomic(os.path.join(output_dir, "dataset.json"), self.qa_dataset)
        self._write_atomic(os.path.join(output_dir, "traces.json"), self.process_traces)
        self._write_atomic(
            os.path.join(output_dir, "token_usage.json"), self.token_tracker.to_dict()
        )
        self._write_atomic(
            os.path.join(output_dir, "chunk_skips.json"),
            {
                "planner_min_score": int(self.PLANNER_MIN_SCORE),
                "skips": self.chunk_skips,
            },
        )
        try:
            self._write_atomic(
                os.path.join(output_dir, "reflector_memory.json"),
                self.reflector.export_memory(),
            )
        except Exception:
            pass

    async def _generate_question(self, state: AgentState) -> None:
        """(q, k) <- Examiner / ReviseQuestion."""
        state.experience_examiner = self.reflector.build_prompt_addition(role="examiner", state=state)
        state.current_question = await self.examiner.generate_question(state)
        state.log_event("Examiner", state.current_question, "Generate Question")
        state.keywords = await generate_question_keywords(
            self.client_gpt,
            state.current_question,
            model=self.multi_agent_models.examiner_model,
            token_tracker=self.token_tracker,
            question_id=state.qa_id,
        ) if (state.current_question or "").strip() else []

    async def run_lifecycle(self, state: AgentState):
        """Inner-loop iterative synthesis (Algorithm E.2) with at most R revision rounds."""
        try:
            while state.iteration < state.max_iterations:
                state.iteration += 1

                if state.status in ["drafting_q", "revising_q"]:
                    await self._generate_question(state)
                    if not (state.current_question or "").strip():
                        state.log_event("Examiner", "(empty question; sample aborted)", "Generate Question (aborted)")
                        state.status = "failed"
                        return
                    state.status = "answering"

                if state.status in ["answering", "revising_a"]:
                    state.experience_student = self.reflector.build_prompt_addition(role="student", state=state)
                    ans_json = await self.student.answer_process(state)

                    state.final_answer_json = ans_json
                    state.final_answer_text = ans_json.get("final_answer", "")
                    state.log_event("Student", json.dumps(ans_json, ensure_ascii=False), "Answer")

                    state.status = "reviewing"

                if state.status == "reviewing":
                    judge_res = await self.judge.evaluate(state)
                    state.judge_result = judge_res
                    state.revision_feedback = judge_res.get("revision_feedback", "")

                    judge_log = (
                        f"Decision: {judge_res['decision']} | "
                        f"WeightedScore: {judge_res['weighted_score']} | "
                        f"RevisionFocus: {judge_res.get('revision_focus', 'N/A')} | "
                        f"RetrievalRelevance: {judge_res['metric_scores'].get('retrieval_relevance', 'N/A')} | "
                        f"MedicalCorrectness: {judge_res['metric_scores'].get('medical_correctness', 'N/A')} | "
                        f"ReasoningChain: {judge_res['metric_scores'].get('reasoning_chain', 'N/A')}\n"
                        f"FailedMetrics: {judge_res['failed_metrics']}\n"
                        + "\n".join(
                            f"  [{v['name']}] {v['score']}/5 — {v['reason']}" for v in judge_res["metric_details"].values()
                        )
                        + f"\nReflection: {judge_res.get('reflection', '')}"
                        + f"\n【修订反馈】\n{state.revision_feedback or '（通过）'}"
                    )
                    state.log_event("Judge", judge_log, "Judge")

                    try:
                        self.reflector.record_outcome(state, judge_res)
                    except Exception:
                        pass

                    if judge_res["decision"] == "PASS":
                        # Only after a PASS is this question added to the unit-level history and entity use
                        if self.use_best_of_n and isinstance(self.examiner, BestOfNExaminer) and state.bon_bucket is not None:
                            try:
                                self.examiner.apply_selection_side_effects(state, state.current_question)
                            except Exception:
                                pass
                        state.status = "approved"
                        return

                    # Weak evidence: activate the extended summary retrieval channel
                    if Judge.evidence_gap_suggests_summary(judge_res):
                        state.use_summary_retrieval = True

                    focus = judge_res.get("revision_focus") or Judge.revision_focus(judge_res)
                    state.status = "revising_q" if focus == "question" else "revising_a"

            if state.status != "approved":
                state.status = "failed"
        except Exception as e:
            print(f"Error in lifecycle: {e}")
            state.log_event("System", str(e), "Error")
            try:
                self.reflector.record_exception(
                    qa_id=state.qa_id,
                    question=state.current_question or "(no question yet)",
                    err=str(e),
                    task_type=state.task_type,
                    difficulty=state.difficulty,
                )
            except Exception:
                pass
            state.status = "failed"

    async def process_single_chunk(
        self, chunk_text: str, meta: Dict, chunk_index: Optional[int] = None
    ):
        """Process one document unit.

        When chunk_index is set, enable ordered commit and incremental persist:
        this unit's outputs go to a coroutine-local buffer; after it finishes the board
        merges in chunk_index order and persists atomically (same order as a serial run).
        """
        async with self._chunk_sem:
            if chunk_index is None:
                await self._process_single_chunk_impl(chunk_text, meta)
                return
            buf = ChunkBuffer(chunk_index=int(chunk_index))
            token = CURRENT_CHUNK_BUFFER.set(buf)
            try:
                await self._process_single_chunk_impl(chunk_text, meta)
            finally:
                CURRENT_CHUNK_BUFFER.reset(token)
            await self._commit_chunk_buffer(buf)

    async def _process_single_chunk_impl(self, chunk_text: str, meta: Dict):
        meta = dict(meta or {})
        source_path = self._format_source_path(meta)
        meta["source_path"] = source_path
        min_sc = int(self.PLANNER_MIN_SCORE)
        title_hint = (meta.get("title") or "").strip() or "(untitled)"

        if self.max_total_approved is not None and len(self.qa_dataset) >= self.max_total_approved:
            rec = {
                "kind": "max_qa_reached",
                "title": title_hint,
                "heading_uid": meta.get("heading_uid"),
                "reason": f"accepted-experience count {len(self.qa_dataset)} reached the --max-qa cap {self.max_total_approved}; this unit is skipped",
            }
            self._emit_skip(self._enrich_skip(meta, rec))
            print(f"  [SKIP] {title_hint!r}: reached the --max-qa cap; remaining units are skipped.")
            return

        ex_layers = await self._get_entity_miner().extract_entity_layers(
            chunk_text,
            title=str(meta.get("title", "") or ""),
            metadata={"source": source_path, "stage": "planner_pre_extract"},
        )
        ex_layers = ex_layers if isinstance(ex_layers, dict) else {}
        d_raw = ex_layers.get("density")
        k_raw = ex_layers.get("knowledge_types", [])
        if not isinstance(k_raw, list):
            k_raw = []
        ext_ok = bool(ex_layers.get("extraction_ok", False))
        meta["planner_entity_extraction"] = {
            "density": d_raw,
            "knowledge_types": k_raw,
            "extraction_ok": ext_ok,
            "core_entities": list(ex_layers.get("core_entities", []) or []),
            "tail_entities": list(ex_layers.get("tail_entities", []) or []),
        }

        plan_args: Dict[str, Any] = {
            "density": d_raw,
            "knowledge_types": k_raw,
            "extraction_ok": ext_ok,
        }
        mat_on = self.enable_dynamic_constraint_matrix and ext_ok
        if mat_on:
            at_m, ad_m = apply_dynamic_constraint_matrix(d_raw, k_raw)
            al_tasks = set(at_m) & set(KNOWLEDGE_PLANNER_TASK_ALLOWLIST)
            al_diffs = set(ad_m) & {"简单", "适中"}
            # After the Knowledge Construction allowlist, the matrix may have no remaining task; fall back so the unit is not skipped
            if not al_tasks:
                fb = (KNOWLEDGE_MATRIX_EMPTY_FALLBACK_TASK or "").strip()
                if fb in MEDICAL_TASKS:
                    al_tasks = {fb}
                    fb_m = meta.setdefault("planner_matrix_fallback", {})
                    if isinstance(fb_m, dict):
                        fb_m["empty_task_intersection"] = True
                        fb_m["fallback_task"] = fb
                    print(
                        f"  [Planner] no task after the KC allowlist intersection; falling back to {fb!r} | {title_hint!r} | "
                        f"density={d_raw!r} ktypes={k_raw!r}"
                    )
                else:
                    rec = {
                        "kind": "planner_matrix_no_task",
                        "title": title_hint,
                        "heading_uid": meta.get("heading_uid"),
                        "reason": "Dynamic constraint matrix (after the Knowledge Construction allowlist) left no task and no fallback is configured; skipping this unit",
                        "planner_entity_extraction": meta["planner_entity_extraction"],
                    }
                    self._emit_skip(self._enrich_skip(meta, rec))
                    print(
                        f"  [SKIP] planner constraints: no task and no fallback | {title_hint!r} | "
                        f"density={d_raw!r} ktypes={k_raw!r}"
                    )
                    return
            if not al_diffs:
                # If the matrix yields no difficulty (often together with an empty task intersection), fall back to simple/moderate
                al_diffs = {"简单", "适中"}
                if isinstance(meta.get("planner_matrix_fallback"), dict):
                    meta["planner_matrix_fallback"]["empty_difficulty_intersection"] = True
            plan_args["constraint_matrix_enabled"] = True
            plan_args["allowed_tasks"] = sorted(al_tasks)
            plan_args["allowed_difficulties"] = sorted(al_diffs)
            plan_args["task_key_allowlist"] = sorted(al_tasks)
        else:
            plan_args["task_key_allowlist"] = list(KNOWLEDGE_PLANNER_TASK_ALLOWLIST)
        if mat_on or ext_ok or d_raw or k_raw:
            print(
                f"  [Planner] unit profile density={d_raw!r} extraction_ok={ext_ok} "
                f"matrix={mat_on} | ktypes={k_raw!r}"
            )
        exp_p = self.reflector.build_prompt_addition(
            role="planner", state=SimpleNamespace(original_text=chunk_text.strip())
        )
        plan_res = await self.planner.plan_samples(chunk_text, memory_context=exp_p, **plan_args)

        score = plan_res.get("score", 0)
        sample_plan = plan_res.get("sample_plan")
        if not isinstance(sample_plan, list):
            sample_plan = []

        if sample_plan:
            remapped: List[str] = []
            for cfg in sample_plan:
                if not isinstance(cfg, dict):
                    continue
                _tk = (cfg or {}).get("task", "")
                if _tk in KNOWLEDGE_FORBIDDEN_PLANNER_TASK_KEYS:
                    cfg["task"] = KNOWLEDGE_PLANNER_TASK_FALLBACK
                    remapped.append(str(_tk))
            if remapped:
                prev_m = (meta or {}).get("knowledge_planner_remap", {})
                if not isinstance(prev_m, dict):
                    prev_m = {}
                prev_m["forbidden_to_fallback"] = remapped
                meta["knowledge_planner_remap"] = prev_m

        if sample_plan:
            kept: List[Dict[str, Any]] = []
            dropped: List[str] = []
            for cfg in sample_plan:
                try:
                    diff = str((cfg or {}).get("difficulty", "") or "").strip()
                except Exception:
                    diff = ""
                if diff in ("简单", "适中"):
                    kept.append(cfg)
                else:
                    dropped.append(diff or "(empty)")
            sample_plan = kept
            if dropped:
                meta["knowledge_gate"] = {"dropped_difficulties": dropped, "kept_len": len(kept)}

        if score < min_sc or not sample_plan:
            ersn = (plan_res.get("reason") or "").strip() or "(no model rationale)"
            prts: List[str] = []
            if score < min_sc:
                prts.append(f"score {score} is below the floor {min_sc} (not informative enough)")
            if not sample_plan:
                prts.append("no allowed question type remains after the Knowledge Construction difficulty allowlist")
            pr_line = "; ".join(prts) if prts else "synthesis conditions not met"
            rec = {
                "kind": "planner_reject",
                "title": title_hint,
                "heading_uid": meta.get("heading_uid"),
                "reason": pr_line,
                "planner_reason": ersn,
                "planner_score": score,
                "min_score_threshold": min_sc,
                "sample_plan_len": len(sample_plan),
                "planner_memory_injected": bool(exp_p),
            }
            self._emit_skip(self._enrich_skip(meta, rec))
            print(
                f"  [SKIP] Planner rejected: {title_hint!r} | {pr_line} | model note: {ersn}"
            )
            return

        # Attach the planner result to chunk metadata for traces
        meta["planner_plan"] = {
            "score": plan_res.get("score"),
            "reason": plan_res.get("reason", ""),
            "sample_plan": plan_res.get("sample_plan", []),
            "constraint_snapshot": plan_res.get("constraint_snapshot"),
            "memory_injected": bool(exp_p),
        }

        cap = int(self.MAX_EXAMINATION_ROUNDS)
        if self.max_questions_per_chunk is not None:
            cap = min(cap, self.max_questions_per_chunk)
        if self.max_total_approved is not None:
            cap = min(cap, max(0, self.max_total_approved - len(self.qa_dataset)))
        if cap == 0:
            rec = {
                "kind": "no_slot_for_questions",
                "title": title_hint,
                "heading_uid": meta.get("heading_uid"),
                "reason": "After applying the remaining --max-questions / --max-qa budget, this unit has 0 question slots",
            }
            self._emit_skip(self._enrich_skip(meta, rec))
            print(
                f"  [SKIP] {title_hint!r}: question budget exhausted (cap=0)."
            )
            return
        sample_plan = sample_plan[:cap]
        print(f"  -> Chunk '{meta.get('title')}' planned {len(sample_plan)} training questions.")

        bon_bucket = None
        if self.use_best_of_n:
            # Reuse the Entity Miner result already obtained before the Planner
            layers = ex_layers if isinstance(ex_layers, dict) else {}
            core_entities = layers.get("core_entities", []) if isinstance(layers, dict) else []
            tail_entities = layers.get("tail_entities", []) if isinstance(layers, dict) else []
            if not isinstance(core_entities, list):
                core_entities = []
            if not isinstance(tail_entities, list):
                tail_entities = []
            core_entities = [str(x).strip() for x in core_entities if str(x).strip()]
            tail_entities = [str(x).strip() for x in tail_entities if str(x).strip()]

            bon_bucket = {
                # Anchor entities: reusable, not consumed
                "core_entities": core_entities,
                # Tail entities: consumed, to differentiate later questions
                "tail_remain": list(tail_entities),
                "q_history": [],
                # Trace: original layered entity lists
                "entity_layers": {"core_entities": list(core_entities), "tail_entities": list(tail_entities)},
            }

        states = []
        # Knowledge Construction coverage (Algorithm E.1): sequential examination
        # rounds on this document unit x, updating Zcov after each accepted experience.
        zx_source = []
        if isinstance(ex_layers, dict):
            zx_source.extend(ex_layers.get("core_entities", []) or [])
            zx_source.extend(ex_layers.get("tail_entities", []) or [])
        z_x = entity_universe(zx_source)
        z_cov: set[str] = set()
        rho = float(self.kc_coverage_rho)
        max_rounds = len(sample_plan)
        coverage_rounds: list[dict] = []

        for t, config in enumerate(sample_plan):
            cov = coverage_ratio(z_cov, z_x)
            if should_stop_knowledge_coverage(
                coverage=cov,
                rho=rho,
                t=t,
                max_rounds=max_rounds,
                zx_empty=not z_x,
                enabled=self.kc_coverage_enabled,
            ):
                n_hit, n_zx = coverage_counts(z_cov, z_x)
                if (
                    self.kc_coverage_enabled
                    and z_x
                    and cov is not None
                    and cov >= rho
                ):
                    print(
                        f"  [KC coverage] stop: Cov={cov:.3f} "
                        f"(|Zcov∩Zx|={n_hit}/|Zx|={n_zx}) >= ρ={rho} "
                        f"after t={t} examination rounds (T={max_rounds}) | {title_hint!r}"
                    )
                    self._emit_skip(
                        self._enrich_skip(
                            meta,
                            {
                                "kind": "kc_coverage_reached",
                                "title": title_hint,
                                "heading_uid": meta.get("heading_uid"),
                                "reason": (
                                    f"Knowledge Construction coverage Cov={cov:.3f} "
                                    f"({n_hit}/{n_zx}) reached ρ={rho}; remaining planned "
                                    f"questions not started"
                                ),
                                "coverage": cov,
                                "rho": rho,
                                "t": t,
                                "T": max_rounds,
                                "Zx_size": n_zx,
                                "Zcov_size": n_hit,
                            },
                        )
                    )
                break

            task = config.get("task", "")
            if task not in MEDICAL_TASKS:
                task = list(MEDICAL_TASKS.keys())[0]
            self._qa_counter += 1
            qa_id = f"qa_{self._qa_counter:06d}"
            self.token_tracker.ensure_question(
                qa_id,
                meta={
                    "source": source_path,
                    "task": task,
                    "difficulty": config.get("difficulty", "适中"),
                },
            )

            diff = str(config.get("difficulty", "适中") or "").strip() or "适中"
            # Retrieval starts from x and its parent chapter; the Judge opens the summary channel on weak evidence
            state = AgentState(
                original_text=chunk_text,
                retrieval_core_text=str((meta or {}).get("retrieval_core_text", "") or "").strip(),
                chunk_metadata=meta,
                task_type=task,
                difficulty=diff,
                style=(config.get("style") or "") if isinstance(config, dict) else "",
                qa_id=qa_id,
                bon_bucket=bon_bucket,
                use_summary_retrieval=False,
                knowledge_stage=True,
                max_iterations=self.max_revision_rounds,
            )
            # Sequential within a document unit so Zcov can be updated (Alg. E.1).
            # Chunk-level parallelism is unchanged (_chunk_sem).
            await self.run_lifecycle(state)
            states.append(state)

            used: set[str] = set()
            if state.status == "approved":
                exam_ents = []
                bucket = state.bon_bucket if isinstance(state.bon_bucket, dict) else {}
                debug = bucket.get("last_bon_debug") if isinstance(bucket, dict) else None
                if isinstance(debug, dict):
                    chosen = debug.get("chosen") or {}
                    if isinstance(chosen, dict):
                        for key in ("entities", "used_entities", "selected_entities", "entity_used"):
                            val = chosen.get(key)
                            if isinstance(val, list):
                                exam_ents.extend(str(x) for x in val)
                    snap = debug.get("entity_pool_snapshot") if isinstance(debug.get("entity_pool_snapshot"), dict) else {}
                    # entities consumed from the tail pool this round
                    before = snap.get("tail_remain_before") or snap.get("tail_remain") or []
                    after = (bucket.get("tail_remain") or []) if isinstance(bucket, dict) else []
                    if isinstance(before, list) and isinstance(after, list):
                        after_n = {str(x).strip() for x in after}
                        exam_ents.extend(str(x) for x in before if str(x).strip() not in after_n)
                used = entities_used_in_experience(
                    z_x,
                    question=str(state.current_question or ""),
                    answer=str(state.final_answer_text or ""),
                    keywords=list(state.keywords or []) + list(state.enhanced_keywords or []),
                    examiner_entities=exam_ents,
                )
                z_cov |= used
            cov_after = coverage_ratio(z_cov, z_x)
            n_hit, n_zx = coverage_counts(z_cov, z_x)
            cov_s = f"{cov_after:.3f}" if cov_after is not None else "undefined"
            print(
                f"  [KC coverage] t={t + 1}/{max_rounds} status={state.status} "
                f"Cov={cov_s} (|Zcov∩Zx|={n_hit}/|Zx|={n_zx}) ρ={rho} "
                f"used={sorted(used)} | {title_hint!r}"
            )
            coverage_rounds.append(
                {
                    "t": t + 1,
                    "qa_id": state.qa_id,
                    "status": state.status,
                    "coverage": cov_after,
                    "used_entities": sorted(used),
                    "Zcov_intersect": n_hit,
                    "Zx_size": n_zx,
                }
            )

        meta["kc_coverage"] = {
            "Zx": sorted(z_x),
            "Zcov": sorted(z_cov),
            "rho": rho,
            "T": max_rounds,
            "enabled": self.kc_coverage_enabled,
            "final_coverage": coverage_ratio(z_cov, z_x),
            "rounds": coverage_rounds,
        }

        for state in states:
            mj = state.judge_result
            qa_usage = self.token_tracker.get_question_usage(state.qa_id)
            summary_retrieval = state.summary_retrieval if isinstance(state.summary_retrieval, dict) else {}
            summary_results = summary_retrieval.get("results", []) if isinstance(summary_retrieval.get("results", []), list) else []
            _orig_passage = (getattr(state, "original_text", None) or "").strip()
            _retrieval_core = (getattr(state, "retrieval_core_text", None) or "").strip()
            trace_item = {
                "qa_id": state.qa_id,
                "source": source_path,
                "heading_uid": meta.get("heading_uid"),
                "subchunk_index": meta.get("subchunk_index"),
                "subchunk_total": meta.get("subchunk_total"),
                "resume_chunk_key": chunk_resume_key(meta),
                "status": state.status,
                "params": {"task": state.task_type, "difficulty": state.difficulty},
                "planner": (state.chunk_metadata or {}).get("planner_plan"),
                "question": state.current_question,
                # Source text of this question (usually the current section or window); compare with parent_context length to see if a long section was split
                "document_unit": _orig_passage,
                "parent_context_chars": len(_retrieval_core),
                "retrieval_debug": {
                    "use_summary_retrieval": getattr(state, "use_summary_retrieval", True),
                    "rag_chunk_mode": getattr(self.student, "rag_chunk_mode", "section"),
                    "rag_fine_params": {
                        "max_window_chars": getattr(self.student, "rag_max_window_chars", None),
                        "window_overlap": getattr(self.student, "rag_window_overlap", None),
                        "min_header_chunk": getattr(self.student, "rag_min_header_chunk", None),
                        "min_section_body_chars": getattr(self.student, "rag_min_section_body_chars", None),
                        "max_corpus_items": getattr(self.student, "rag_max_corpus_items", None),
                    },
                    "rag_corpus_size": len(state.rag_corpus or []),
                    "keywords": list(state.keywords or []),
                    "enhanced_keywords": list(state.enhanced_keywords or []),
                    "summary_query_keywords": list(summary_retrieval.get("query_keywords", []) or []),
                    "summary_retrieval_topk": [
                        {
                            "rank": r.get("rank"),
                            "score": r.get("score"),
                            "doc_id": r.get("doc_id"),
                            "source_subject": r.get("source_subject", ""),
                            "title": r.get("title"),
                            "level": r.get("level"),
                            "retrieved_context_level": r.get("retrieved_context_level"),
                            "path_titles": r.get("path_titles", []),
                            "page_span": r.get("page_span", []),
                            "matched_keywords": r.get("matched_keywords", []),
                            "summary": r.get("summary", ""),
                            "content_preview": (r.get("content", "") or "")[:500],
                        }
                        for r in summary_results
                    ],
                    "rag_hits": [
                        {
                            "rank": h.get("rank"),
                            "ref": h.get("ref"),
                            "score": h.get("score"),
                            "text_preview": (h.get("text", "") or "")[:800],
                        }
                        for h in (state.rag_hits or [])
                    ],
                    "rag_context_preview": (state.retrieved_context or "")[:2500],
                },
                "judge_eval": {
                    "decision": mj.get("decision", "N/A"),
                    "weighted_score": mj.get("weighted_score", 0.0),
                    "metric_scores": mj.get("metric_scores", {}),
                    "failed_metrics": mj.get("failed_metrics", []),
                    "metric_details": mj.get("metric_details", {}),
                    "reflection": mj.get("reflection", ""),
                    "revision_feedback": mj.get("revision_feedback", ""),
                    "revision_focus": mj.get("revision_focus", ""),
                },
                "token_usage": qa_usage,
                "history": state.history,
                "best_of_n": (
                    {
                        "last_bon_debug": (state.bon_bucket or {}).get("last_bon_debug"),
                        "tail_remain_snapshot": (state.bon_bucket or {}).get("tail_remain"),
                        "q_history_len": len((state.bon_bucket or {}).get("q_history") or []),
                        "core_entities": (state.bon_bucket or {}).get("core_entities"),
                        "entity_layers": (state.bon_bucket or {}).get("entity_layers"),
                    }
                    if self.use_best_of_n
                    else None
                ),
            }
            self._emit_trace(trace_item)
            # Terminal preview of the document_unit field; long text is truncated
            _ptxt = f"document_unit (qa={state.qa_id}) chars={len(_orig_passage)}"
            print(f"  -- {_ptxt} | parent retrieval_core chars={len(_retrieval_core)}")
            if _orig_passage:
                if len(_orig_passage) <= 2000:
                    print("  " + _orig_passage.replace("\n", "\n  "))
                else:
                    _pv = _orig_passage[:2000]
                    print("  " + _pv.replace("\n", "\n  ") + f"\n  ... ({len(_orig_passage)} chars total; full text is traces.document_unit)")

            if state.status == "approved":
                thought_process = state.final_answer_json.get("thought_process", "")
                full_rag = state.retrieved_context
                rag_summary = full_rag[:500] + "..." if len(full_rag) > 500 else full_rag
                self._emit_qa(
                    {
                        "qa_id": state.qa_id,
                        "source": source_path,
                        "document_unit": (getattr(state, "original_text", None) or "").strip(),
                        "params": {"task": state.task_type, "difficulty": state.difficulty},
                        "question": state.current_question,
                        "answer": state.final_answer_text,
                        "retrieved_context_full": full_rag,
                        "keywords": list(state.keywords or []),
                        "cot_info": {
                            "thought_process": thought_process,
                            "rag_snippet": rag_summary,
                            "evidence_index": state.final_answer_json.get("evidence_index", []),
                        },
                        "reflection": mj.get("reflection", ""),
                        "judge_eval": trace_item["judge_eval"],
                    }
                )

        # M <- Reflector(E_x, M): batched reflection once the pending trajectories reach K
        try:
            await self.reflector.reflect(self.client_gpt)
        except Exception:
            pass

    def save_results(self, output_dir):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        # Flush any leftover pending buffers (should already be empty) in index order
        if self._pending_chunks:
            for idx in sorted(self._pending_chunks.keys()):
                cur = self._pending_chunks.pop(idx)
                if self.max_total_approved is None:
                    self.qa_dataset.extend(cur.qa)
                else:
                    remain = max(0, int(self.max_total_approved) - len(self.qa_dataset))
                    if remain > 0:
                        self.qa_dataset.extend(cur.qa[:remain])
                self.process_traces.extend(cur.traces)
                self.chunk_skips.extend(cur.skips)
        self._write_results_atomic(output_dir)
        totals = self.token_tracker.to_dict().get("totals", {})
        print(
            "Token usage | "
            f"calls={totals.get('calls', 0)} "
            f"prompt={totals.get('prompt_tokens', 0)} "
            f"completion={totals.get('completion_tokens', 0)} "
            f"total={totals.get('total_tokens', 0)}"
        )
        print(f"Saved {len(self.qa_dataset)} QA pairs.")

