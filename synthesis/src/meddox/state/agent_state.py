from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class AgentState(BaseModel):
    """Shared blackboard state B for one sample (Algorithm E.2)."""

    original_text: str
    # 向量 RAG 与「核心依据」使用的正文范围：通常为出题节上一级的整节 Markdown（由 CLI/Book 注入）；为空则回退为 original_text
    retrieval_core_text: str = ""
    chunk_metadata: Dict
    task_type: str
    difficulty: str
    style: str
    qa_id: str = ""

    current_question: str = ""
    # Examiner 给出的问题关键词 k（Student 用于匹配 summary bank S；随经验一起入库）
    keywords: List[str] = Field(default_factory=list)
    retrieved_context: str = ""
    final_answer_text: str = ""
    final_answer_json: Dict = {}

    # Student 在 summary 检索无命中时改写的检索词
    enhanced_keywords: List[str] = Field(default_factory=list)
    summary_retrieval: Dict[str, Any] = Field(default_factory=dict)
    rag_corpus: List[str] = Field(default_factory=list)
    rag_hits: List[Dict[str, Any]] = Field(default_factory=list)
    # True：启用扩展 summary 检索通道；KC 阶段初始为 False，Judge 判定证据不足后由 Board 打开
    use_summary_retrieval: bool = True
    # Knowledge Construction：Examiner 使用「可验证·简单/适中」出题规范
    knowledge_stage: bool = False
    # Clinical Integration：Examiner 基于内部医学先验给出的参考推理 r̃ 与答案
    examiner_reasoning: str = ""
    examiner_answer: str = ""

    judge_result: Dict = {}
    revision_feedback: str = ""

    iteration: int = 0
    max_iterations: int = 2

    history: List[Dict] = Field(default_factory=list)

    # Reflector 从记忆库 M 检索并注入到 prompt 的短记忆块（严格受预算裁剪）
    experience_examiner: str = ""
    experience_student: str = ""

    status: Literal["drafting_q", "answering", "reviewing", "revising_q", "revising_a", "approved", "failed"] = "drafting_q"

    # Mutable dict shared inside a document unit; typed as Any so Pydantic does not copy it and drop in-place writes.
    bon_bucket: Optional[Any] = None

    # Best-of-N：本题候选选择的暂存信息；只有 PASS 后才提交进文档单元级别的 q_history / tail_remain。
    bon_pending: Dict[str, Any] = Field(default_factory=dict)

    def log_event(self, role: str, content: str, action: str):
        self.history.append(
            {
                "round": self.iteration,
                "role": role,
                "action": action,
                "content": content,
            }
        )
