"""Clinical Integration stage: one case-based question per overlapping document window (Algorithm E.1, p.stage = Clinical)."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from types import SimpleNamespace
from typing import Any, ClassVar, Dict, List, Optional

from meddox.utils.chunk_buffer import CURRENT_CHUNK_BUFFER, ChunkBuffer

from openai import AsyncOpenAI

from meddox.agents.planner import Planner
from meddox.agents.consistency_refiner import ConsistencyRefiner
from meddox.agents.clinical_examiner import ClinicalExaminer
from meddox.agents.clinical_student import ClinicalStudent
from meddox.agents.judge import Judge
from meddox.agents.summary_relevance_rerank import SummaryRelevanceReranker
from meddox.agents.examiner import generate_question_keywords
from meddox.config import (
    API_KEY_GPT,
    BASE_URL_GPT,
    DEFAULT_EMBEDDING_MODEL_PATH,
    MAX_REVISION_ROUNDS,
    REFLECTOR_PERIOD,
)
from meddox.doc_preprocess.med_doc_agent import MedDocAgent
from meddox.multi_agent_models import MultiAgentModelConfig
from meddox.rag.dynamic_vector_rag import DynamicVectorRAG
from meddox.state.agent_state import AgentState
from meddox.agents.reflector import Reflector
from meddox.utils.generation_resume import chunk_resume_key
from meddox.utils.token_usage import TokenUsageTracker


class ClinicalIntegrationBoard:
    """Parallel to ``KnowledgeConstructionBoard``; ``process_single_chunk`` runs one case through Algorithm E.2."""

    SUITABILITY_MIN_SCORE: ClassVar[int] = 3

    def __init__(
        self,
        med_doc_agent: MedDocAgent,
        doc_id: str,
        vector_rag: DynamicVectorRAG,
        token_tracker: Optional[TokenUsageTracker] = None,
        max_total_approved: Optional[int] = None,
        rag_top_k: int = 5,
        rag_max_window_chars: int = 900,
        rag_window_overlap: int = 100,
        rag_min_header_chunk: int = 120,
        rag_min_section_body_chars: int = 40,
        rag_max_corpus_items: int = 200,
        wide_summary_k: int = 28,
        summary_rerank_keep: int = 12,
        summary_keyword_weight: float = 0.45,
        multi_agent_models: Optional[MultiAgentModelConfig] = None,
        judge_unified: bool = True,
        judge_max_source_chars: int = 8000,
        judge_max_rag_chunk_chars: int = 1000,
        max_revision_rounds: int = MAX_REVISION_ROUNDS,
        reflector_period: int = REFLECTOR_PERIOD,
        reflector_memory_path: Optional[str] = None,
        embedding_model_path: Optional[str] = None,
        device: Optional[str] = None,
        client_gpt: Optional[Any] = None,
        judge_client: Optional[Any] = None,
        judge_api_concurrency: Optional[int] = None,
        chunk_concurrency: int = 10,
        resume_qa_dataset: Optional[List[Dict[str, Any]]] = None,
        resume_process_traces: Optional[List[Dict[str, Any]]] = None,
        resume_chunk_skips: Optional[List[Dict[str, Any]]] = None,
        resume_qa_n: int = 0,
    ) -> None:
        self.med_doc_agent = med_doc_agent
        self.doc_id = doc_id
        self.token_tracker = token_tracker or TokenUsageTracker()
        self.max_total_approved = max_total_approved
        self.wide_summary_k = int(wide_summary_k)
        self.summary_rerank_keep = int(summary_rerank_keep)
        self.summary_keyword_weight = float(summary_keyword_weight)

        self.client_gpt = client_gpt or AsyncOpenAI(api_key=API_KEY_GPT, base_url=BASE_URL_GPT)
        self.multi_agent_models = (
            multi_agent_models if multi_agent_models is not None else MultiAgentModelConfig.from_env()
        )
        self.max_revision_rounds = max(1, int(max_revision_rounds))

        self.planner = Planner(
            self.client_gpt, token_tracker=self.token_tracker, model=self.multi_agent_models.planner_model
        )
        self.clinical_examiner = ClinicalExaminer(
            self.client_gpt, token_tracker=self.token_tracker, model=self.multi_agent_models.examiner_model
        )
        self.reranker = SummaryRelevanceReranker(
            self.client_gpt,
            token_tracker=self.token_tracker,
            model=self.multi_agent_models.summary_rerank_model,
        )
        self.clinical_student = ClinicalStudent(
            client_gpt=self.client_gpt,
            med_doc_agent=med_doc_agent,
            doc_id=doc_id,
            vector_rag=vector_rag,
            reranker=self.reranker,
            token_tracker=self.token_tracker,
            student_model=self.multi_agent_models.student_model,
            rag_top_k=rag_top_k,
            rag_max_window_chars=rag_max_window_chars,
            rag_window_overlap=rag_window_overlap,
            rag_min_header_chunk=rag_min_header_chunk,
            rag_min_section_body_chars=rag_min_section_body_chars,
            rag_max_corpus_items=rag_max_corpus_items,
        )
        self.consistency = ConsistencyRefiner(
            self.client_gpt,
            token_tracker=self.token_tracker,
            model=self.multi_agent_models.consistency_refiner_model,
        )
        self.judge = Judge(
            judge_client if judge_client is not None else self.client_gpt,
            token_tracker=self.token_tracker,
            model=self.multi_agent_models.judge_model,
            rag_top_k=rag_top_k,
            max_source_chars=judge_max_source_chars,
            max_rag_chunk_chars=judge_max_rag_chunk_chars,
            unified_single_call=bool(judge_unified),
            api_request_concurrency=judge_api_concurrency,
        )
        _emb = (str(embedding_model_path or "")).replace("\r", "").replace("\n", "").strip() or DEFAULT_EMBEDDING_MODEL_PATH
        self.reflector = Reflector(
            period=reflector_period,
            embedding_model_path=_emb,
            memory_path=reflector_memory_path,
            model=self.multi_agent_models.reflector_model,
            stage="clinical",
        )

        self._chunk_sem = asyncio.Semaphore(max(1, int(chunk_concurrency)))
        self._qa_n = int(resume_qa_n or 0)
        self.qa_dataset = list(resume_qa_dataset or [])
        self.process_traces = list(resume_process_traces or [])
        self.chunk_skips: List[Dict[str, Any]] = list(resume_chunk_skips or [])

        # ---- Incremental persist, committed in chunk_index order ----
        self._persist_dir: Optional[str] = None
        self._persist_in_background: bool = False
        self._save_lock = asyncio.Lock()
        self._pending_chunks: Dict[int, ChunkBuffer] = {}
        self._next_commit_index: int = 0
        self._persist_task: Optional[asyncio.Task[None]] = None
        self._persist_dirty: bool = False
        self._persist_error: Optional[str] = None

    def _format_source_path(self, meta: Optional[Dict[str, Any]]) -> str:
        """与 knowledge 一致：完整标题路径 + 子段标注，便于 Examiner 与 traces 对齐。"""
        from meddox.utils.examiner_source_path import format_chunk_source_path

        try:
            book = self.med_doc_agent.get_book(self.doc_id)
        except Exception:
            book = None
        s = format_chunk_source_path(book, dict(meta or {}))
        return s or (dict(meta or {}).get("title") or "").strip() or "(无标题)"

    def _enrich_skip(self, meta: Dict[str, Any], rec: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(rec)
        out.setdefault("heading_uid", meta.get("heading_uid"))
        out["subchunk_index"] = meta.get("subchunk_index")
        out["subchunk_total"] = meta.get("subchunk_total")
        out["resume_chunk_key"] = chunk_resume_key(meta)
        return out

    # ---------- Incremental persist (per-unit buffers, ordered commit) ----------
    def set_persist_dir(self, output_dir: Optional[str], *, background: bool = False) -> None:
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
        if not self._persist_dir:
            return
        async with self._save_lock:
            if self._persist_error:
                raise RuntimeError(f"增量落盘已失败：{self._persist_error}")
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
        task: Optional[asyncio.Task[None]]
        async with self._save_lock:
            task = self._persist_task
            err = self._persist_error
        if err:
            raise RuntimeError(f"增量落盘失败：{err}")
        if task is not None:
            await task
        async with self._save_lock:
            err2 = self._persist_error
        if err2:
            raise RuntimeError(f"增量落盘失败：{err2}")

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
            {"synthesis": "clinical", "skips": self.chunk_skips},
        )
        try:
            self._write_atomic(
                os.path.join(output_dir, "reflector_memory.json"),
                self.reflector.export_memory(),
            )
        except Exception:
            pass

    async def process_single_chunk(
        self, chunk_text: str, meta: Dict[str, Any], chunk_index: Optional[int] = None
    ) -> None:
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

    def _skip(self, meta: Dict[str, Any], kind: str, title: str, reason: str, **extra: Any) -> None:
        rec: Dict[str, Any] = {"kind": kind, "synthesis": "clinical", "title": title, "reason": reason}
        rec.update(extra)
        self._emit_skip(self._enrich_skip(meta, rec))

    async def _examine(
        self,
        chunk_text: str,
        source_path: str,
        state: Any,
        *,
        qa_id: str = "",
        previous_question: str = "",
        revision_feedback: str = "",
    ) -> Dict[str, Any]:
        """(q, k, r~) <- Examiner / ReviseQuestion."""
        exp_e = self.reflector.build_prompt_addition(role="examiner", state=state)
        ex_pack, em = await self.clinical_examiner.generate_case_package(
            chunk_text,
            self.med_doc_agent,
            question_id=qa_id,
            experience_examiner=exp_e,
            chapter_path_hint=source_path,
            previous_question=previous_question,
            revision_feedback=revision_feedback,
        )
        ex_pack = dict(ex_pack or {})
        ex_pack["ok"] = bool(em.get("ok")) and not ex_pack.get("error") and bool(
            (ex_pack.get("case_question") or "").strip()
        )
        ex_pack["experience_examiner"] = exp_e
        return ex_pack

    def _apply_examiner_pack(self, st: AgentState, ex_pack: Dict[str, Any]) -> None:
        st.experience_examiner = ex_pack.get("experience_examiner", "")
        st.current_question = (ex_pack.get("case_question") or "").strip()
        st.examiner_reasoning = ex_pack.get("examiner_thought_process", "")
        st.examiner_answer = ex_pack.get("examiner_final_answer", "")
        kws = ex_pack.get("summary_search_keywords") or []
        st.keywords = [str(x).strip() for x in kws if str(x).strip()] if isinstance(kws, list) else []
        st.log_event("Examiner", st.current_question, "Generate Case")

    async def _process_single_chunk_impl(self, chunk_text: str, meta: Dict[str, Any]) -> None:
        meta = dict(meta or {})
        source_path = self._format_source_path(meta)
        title_hint = source_path

        if self.max_total_approved is not None and len(self.qa_dataset) >= self.max_total_approved:
            self._skip(meta, "max_qa_reached", title_hint, "已达 max-qa 上限")
            return

        exp_p = self.reflector.build_prompt_addition(
            role="planner", state=SimpleNamespace(original_text=chunk_text.strip())
        )
        suit = await self.planner.evaluate_clinical_suitability(chunk_text, memory_context=exp_p)
        suit["memory_injected"] = bool(exp_p)
        if not suit.get("suitable") or int(suit.get("score", 0) or 0) < int(self.SUITABILITY_MIN_SCORE):
            self._skip(
                meta, "clinical_unsuitable", title_hint, suit.get("reason") or "段落不足以支撑临床病例推理", suitability=suit
            )
            return

        qa_id = ""
        try:
            pre = SimpleNamespace(
                task_type="Clinical Diagnosis",
                difficulty="困难",
                original_text=chunk_text.strip(),
                current_question="",
            )
            ex_pack = await self._examine(chunk_text, source_path, pre)
            if not ex_pack["ok"]:
                self._skip(
                    meta, "clinical_examiner_failed", title_hint, ex_pack.get("error") or "Examiner 未生成完整病例包"
                )
                return

            self._qa_n += 1
            qa_id = f"ci_{self._qa_n:06d}"

            st = AgentState(
                original_text=chunk_text.strip(),
                retrieval_core_text=str((meta or {}).get("retrieval_core_text", "") or "").strip(),
                chunk_metadata={**meta, "suitability": suit},
                task_type="Clinical Diagnosis",
                difficulty="困难",
                style="",
                qa_id=qa_id,
                use_summary_retrieval=True,
                max_iterations=self.max_revision_rounds,
            )
            self._apply_examiner_pack(st, ex_pack)
            if not st.keywords:
                st.keywords = await generate_question_keywords(
                    self.client_gpt,
                    st.current_question,
                    model=self.multi_agent_models.examiner_model,
                    token_tracker=self.token_tracker,
                    question_id=qa_id,
                )
            st.status = "answering"

            rounds: List[Dict[str, Any]] = []
            ans: Dict[str, Any] = {}
            co: Dict[str, Any] = {}
            mj: Dict[str, Any] = {}
            dropped = False

            # Inner-loop iterative synthesis (Algorithm E.2) with at most R revision rounds
            while st.iteration < st.max_iterations:
                st.iteration += 1

                if st.status == "revising_q":
                    ex_pack = await self._examine(
                        chunk_text,
                        source_path,
                        st,
                        qa_id=qa_id,
                        previous_question=st.current_question,
                        revision_feedback=st.revision_feedback,
                    )
                    if not ex_pack["ok"]:
                        st.log_event("Examiner", ex_pack.get("error") or "incomplete case package", "Revise Case (failed)")
                        break
                    self._apply_examiner_pack(st, ex_pack)

                st.experience_student = self.reflector.build_prompt_addition(role="student", state=st)
                ans = await self.clinical_student.answer(
                    st,
                    wide_summary_k=self.wide_summary_k,
                    rerank_keep=self.summary_rerank_keep,
                    keyword_relevance_weight=self.summary_keyword_weight,
                )
                st.final_answer_json = {
                    "thought_process": ans.get("thought_process", ""),
                    "final_answer": ans.get("final_answer", ""),
                    "evidence_index": ans.get("evidence_index", []),
                }
                st.final_answer_text = (ans.get("final_answer", "") or "").strip()
                st.log_event("Student", json.dumps(st.final_answer_json, ensure_ascii=False), "Answer")

                co = await self.consistency.evaluate(
                    source_paragraph=chunk_text,
                    case_question=st.current_question,
                    examiner_cot=st.examiner_reasoning,
                    examiner_answer=st.examiner_answer,
                    student_cot=st.final_answer_json.get("thought_process", ""),
                    student_answer=st.final_answer_text,
                    question_id=qa_id,
                )
                st.log_event("ConsistencyRefiner", json.dumps(co, ensure_ascii=False), "Reconcile")
                if co.get("verdict") == "drop" or str(co.get("conflict_severity", "")) == "major":
                    dropped = True
                    rounds.append({"round": st.iteration, "consistency": co})
                    break
                if str(co.get("verdict", "")) == "patch" and (
                    co.get("patched_thought_process") or co.get("patched_final_answer")
                ):
                    st.final_answer_json["thought_process"] = co.get("patched_thought_process") or st.final_answer_json.get(
                        "thought_process", ""
                    )
                    st.final_answer_json["final_answer"] = co.get("patched_final_answer") or st.final_answer_text
                    st.final_answer_text = (st.final_answer_json.get("final_answer", "") or "").strip()

                mj = await self.judge.evaluate(st)
                st.judge_result = mj
                st.revision_feedback = mj.get("revision_feedback", "")
                st.log_event(
                    "Judge",
                    f"Decision: {mj.get('decision')} | WeightedScore: {mj.get('weighted_score')} | "
                    f"FailedMetrics: {mj.get('failed_metrics')}\nReflection: {mj.get('reflection', '')}",
                    "Judge",
                )
                rounds.append(
                    {
                        "round": st.iteration,
                        "question": st.current_question,
                        "consistency": co,
                        "decision": mj.get("decision"),
                        "weighted_score": mj.get("weighted_score"),
                        "failed_metrics": mj.get("failed_metrics", []),
                    }
                )
                try:
                    self.reflector.record_outcome(st, mj)
                except Exception:
                    pass

                if mj.get("decision") == "PASS":
                    st.status = "approved"
                    break

                # Weak evidence: the extended summary channel is always active in this stage
                if Judge.evidence_gap_suggests_summary(mj):
                    st.use_summary_retrieval = True
                focus = mj.get("revision_focus") or Judge.revision_focus(mj)
                st.status = "revising_q" if focus == "question" else "revising_a"

            if st.status != "approved":
                st.status = "failed"

            judge_eval = {
                "decision": mj.get("decision", "N/A"),
                "weighted_score": mj.get("weighted_score", 0.0),
                "metric_scores": mj.get("metric_scores", {}),
                "failed_metrics": mj.get("failed_metrics", []),
                "metric_details": mj.get("metric_details", {}),
                "reflection": mj.get("reflection", ""),
                "revision_feedback": mj.get("revision_feedback", ""),
                "revision_focus": mj.get("revision_focus", ""),
            }
            trace: Dict[str, Any] = {
                "synthesis": "clinical",
                "qa_id": qa_id,
                "source": source_path,
                "heading_uid": meta.get("heading_uid"),
                "subchunk_index": meta.get("subchunk_index"),
                "subchunk_total": meta.get("subchunk_total"),
                "resume_chunk_key": chunk_resume_key(meta),
                "status": "dropped" if dropped else st.status,
                "suitability": suit,
                "question": st.current_question,
                "keywords": list(st.keywords or []),
                "original_text": chunk_text,
                "retrieval_core_text": st.retrieval_core_text,
                "experience_injection": {
                    "planner": bool(exp_p),
                    "examiner": bool((st.experience_examiner or "").strip()),
                    "student": bool((st.experience_student or "").strip()),
                },
                "examiner_reference": {
                    "reasoning": st.examiner_reasoning,
                    "answer": st.examiner_answer,
                },
                "student_pre_consistency": ans,
                "consistency": co,
                "retrieval_debug": {
                    "summary_retrieval": st.summary_retrieval,
                    "rag_hits": st.rag_hits,
                },
                "final_answer": st.final_answer_json,
                "judge_eval": judge_eval,
                "rounds": rounds,
                "history": st.history,
                "token_usage": self.token_tracker.get_question_usage(qa_id),
            }
            self._emit_trace(trace)

            if dropped:
                self._skip(
                    meta, "clinical_consistency_drop", title_hint,
                    co.get("reason") or "Examiner 推理与 Student 证据推理在核心诊断/治疗原则上冲突", consistency=co,
                )
            elif st.status == "approved":
                self._emit_qa(
                    {
                        "synthesis": "clinical",
                        "qa_id": qa_id,
                        "source": source_path,
                        "document_unit": chunk_text,
                        "params": {"task": st.task_type, "difficulty": st.difficulty},
                        "question": st.current_question,
                        "answer": st.final_answer_text,
                        "examiner_reference": {
                            "reasoning": st.examiner_reasoning,
                            "answer": st.examiner_answer,
                        },
                        "retrieved_context_full": st.retrieved_context,
                        "keywords": list(st.keywords or []),
                        "cot_info": {
                            "thought_process": st.final_answer_json.get("thought_process", ""),
                            "evidence_index": st.final_answer_json.get("evidence_index", []),
                        },
                        "reflection": mj.get("reflection", ""),
                        "judge_eval": judge_eval,
                    }
                )
        except Exception as e:  # noqa: BLE001
            try:
                self.reflector.record_exception(
                    qa_id=qa_id or "(clinical)",
                    question="(clinical)",
                    err=str(e),
                    task_type="Clinical Diagnosis",
                    difficulty="困难",
                )
            except Exception:
                pass
            self._skip(meta, "clinical_error", title_hint, str(e))

        # M <- Reflector(E_x, M): batched reflection once the pending trajectories reach K
        try:
            await self.reflector.reflect(self.client_gpt)
        except Exception:
            pass

    def save_results(self, output_dir: str) -> None:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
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
            f"total={totals.get('total_tokens', 0)}"
        )
        print(f"Saved {len(self.qa_dataset)} QA pairs (clinical).")
