import os
from typing import Tuple

# ---------- OpenAI-compatible gateway ----------
API_KEY_GPT = os.environ.get("OPENAI_API_KEY")
BASE_URL_GPT = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")

# ---------- 并发控制 ----------
# 文档单元并发：cli._resolve_chunk_concurrency（默认 80；MEDDOX_MAX_CONCURRENCY / --chunk-concurrency 优先）。
# Judge 使用 Claude 时：每次 API 请求的全局并发见 MEDDOX_JUDGE_CONCURRENCY（默认 5）或 --judge-concurrency。
MAX_CONCURRENCY = int(os.environ.get("MEDDOX_MAX_CONCURRENCY", "80"))

# ---------- Judge 修订轮数 R 与 Reflector 周期 K ----------
MAX_REVISION_ROUNDS = int(os.environ.get("MEDDOX_MAX_REVISION_ROUNDS", "2"))
REFLECTOR_PERIOD = int(os.environ.get("MEDDOX_REFLECTOR_PERIOD", "10"))
MEMORY_INJECT_MIN_SCORE = float(os.environ.get("MEDDOX_MEMORY_INJECT_MIN_SCORE", "0.28"))

# ---------- 全链路 LLM：自然语言统一为简体中文（减少英文 CoT/说明进入题干、JSON 值等）----------
PROMPT_OUTPUT_ZH_ONLY = (
    "【语言】除 JSON 键名、任务类型英文 key、以及医学通用英文缩写/符号（如 CT、INR、AP、NF-κB 等）外，"
    "回复中的自然语言请使用**简体中文**；不要另用英文写思考过程、分步分析或与交付无关的说明。"
)

# ---------- Best-of-N Examiner：R(q) = α·|tail ∩ q| − β·maxJaccard − γ·LenPen ----------
BEST_OF_N = int(os.environ.get("MEDDOX_BEST_OF_N", "3"))
BEST_OF_N_ALPHA = float(os.environ.get("MEDDOX_BEST_OF_N_ALPHA", "1.0"))
BEST_OF_N_BETA = float(os.environ.get("MEDDOX_BEST_OF_N_BETA", "1.0"))
BEST_OF_N_GAMMA = float(os.environ.get("MEDDOX_BEST_OF_N_GAMMA", "0.02"))
BEST_OF_N_SOFT_MAX_CHARS = int(os.environ.get("MEDDOX_BEST_OF_N_SOFT_MAX_CHARS", "120"))
BEST_OF_N_HARD_MAX_CHARS = int(os.environ.get("MEDDOX_BEST_OF_N_MAX_CHARS", "240"))
BEST_OF_N_NGRAM_N = int(os.environ.get("MEDDOX_BEST_OF_N_NGRAM_N", "3"))

# ---------- 任务列表 ----------
MEDICAL_TASKS = {
    "Clinical Diagnosis": {
        "name": "临床诊断推理",
        "desc": "基于症状/体征/检查结果推断疾病。",
        "rule": "题干应提供一组临床表现或检查结果（Case Study），要求推断最可能的诊断及鉴别诊断。",
    },
    "Treatment Plan": {
        "name": "治疗方案决策",
        "desc": "针对特定病情制定药物或手术方案。",
        "rule": "题干明确诊断或病情阶段，询问首选药物、剂量调整、手术指征或禁忌证。",
    },
    "Pathophysiology": {
        "name": "机制与原理",
        "desc": "解释疾病发生发展的医学原理。",
        "rule": "询问'为什么'会出现某症状，或药物起效的'作用机制'，要求深度解释生理病理过程。",
    },
    "Risk Management": {
        "name": "风险与并发症",
        "desc": "识别潜在风险、副作用及预后判断。",
        "rule": "询问某种治疗的严重不良反应、疾病的并发症预警信号或长期预后评估。",
    },
    "Medical Knowledge QA": {
        "name": "医学知识问答",
        "desc": "基于教材原文的可核对知识点问答，不涉及病例式临床诊断。",
        "rule": (
            "围绕本段已写明的定义、标准、分期、机制要点、列举项、数据或条文设问；以**抽取、复述、归纳或判断改述是否成立**为主。"
            "**禁止**要求推断患者诊断、鉴别诊断链、或未在段内给出的检查结论；不设完整病例叙事，不使用「最可能诊断」「首选检查以确诊」等需临床推理链才能唯一判分的设问。"
        ),
    },
}

# 动态约束矩阵与 knowledge 白名单求交后若无可用 task，Planner 使用该题型兜底（避免纯诊断/表现维度段落被整块跳过）
KNOWLEDGE_MATRIX_EMPTY_FALLBACK_TASK: str = "Medical Knowledge QA"

KNOWLEDGE_FORBIDDEN_PLANNER_TASK_KEYS: frozenset = frozenset(
    {
        "Clinical Diagnosis",  # 临床诊断推理（明确 Case/鉴别诊断）
    }
)
# 与 MEDICAL_TASKS 顺序一致地排除上述 key，供 Planner 白名单
KNOWLEDGE_PLANNER_TASK_ALLOWLIST: tuple = tuple(
    k for k in MEDICAL_TASKS if k not in KNOWLEDGE_FORBIDDEN_PLANNER_TASK_KEYS
)
# 当模型仍返回禁用 task 时的兜底重映射
KNOWLEDGE_PLANNER_TASK_FALLBACK: str = (
    "Pathophysiology" if "Pathophysiology" in MEDICAL_TASKS else next(iter(MEDICAL_TASKS))
)

DIFFICULTY_SPECS = {
    "简单": "单一知识点、直接问核心定义/要点/常用剂量范围或基本处理。",
    "适中": "标准流程/常见情境，需要 2–3 步决策或包含监测/随访要点。",
    "困难": "复杂合并情况/鉴别诊断/冲突信息，需要权衡与分层处理；含临床病例式综合推理。",
}

# Knowledge Construction 阶段 Examiner 对「简单 / 适中」使用下列可验证定义
KNOWLEDGE_VERIFIABLE_DIFFICULTY_SPECS = {
    "简单": (
        "聚焦本段原文、答案可据原文**逐句或逐点核对**；以**抽取与复述**为主：定义、标准、分期、"
        "具体数值/阈值、药物或机制在原文的表述、列举条文中已列项。一题一要点，**禁止**需院外知识或长链临床推理才能判分。"
    ),
    "适中": (
        "仍须**完全**立足本段原文；允许：在材料**已同时给出**的前提下做**受控**对比/鉴别/归纳、"
        "对原文某句的**改述是否成立**的辨析、在段落内**有限**的关联（仅原文出现过的信息）。"
        "若材料未给出对照关系，**不要**出对比或鉴别题；避免整例病例式诊断、避免开放「首选处理」等需指南补全的设问。"
    ),
}

KNOWLEDGE_VERIFIABLE_EXAMINER_ADDENDUM = """
【可验证设问（Knowledge Construction 阶段；简单/适中若不符合下列精神则视为不合格题）】
- **目标**：判分人仅凭上文段落即可判定对误，不依赖外证；答案应**确定、可复现**。
- **推荐题型**：
  1) **抽取/列举**：从原文中找出或列出已写明的要点、标准、征象、药物、步骤等；
  2) **受控改述/判断**：在原文有明确表述时，设问某说法是否为原文所支持或改述是否准确；
  3) **对比/鉴别**：仅当原文**并列**给出两类/两种情形/两种标准时，要求概括异同、适用条件等；
  4) 原文允许时的**极短**机理解释，且结论句能在原文**直接找到依据**（避免教材外知识）。
- **避免**：虚构完整患者故事与检查数据；需多跳鉴别未写明的疾病、依赖指南/专家共识/流行病学事实；过宽的「请诊断」「请给治疗方案」等难以唯一判分的开放题。若 Planner 的 Task 偏「临床诊断/复杂决策」，请将设问**收紧**为**仅本段能回答**的归纳或抽取，不得引入段落未给的信息。""".strip()


def get_difficulty_spec_for_examiner(difficulty: str, *, knowledge_verifiable: bool) -> str:
    d = (difficulty or "").strip()
    if knowledge_verifiable and d in KNOWLEDGE_VERIFIABLE_DIFFICULTY_SPECS:
        return KNOWLEDGE_VERIFIABLE_DIFFICULTY_SPECS[d]
    return DIFFICULTY_SPECS.get(d, "按标注难度体现知识与决策复杂度。")


def get_task_rule_for_examiner(base_rule: str, *, knowledge_verifiable: bool) -> str:
    if not knowledge_verifiable:
        return base_rule
    return (
        f"{base_rule}\n\n"
        "【可验证模式·任务对齐】在保持与 Task 角色一致的前提下，设问应使答案**仅**依赖上文段落可判定，不新增检查/病史；"
        "若 Task 名称易导向开放「诊断/处置」长推理，请改为**本段能唯一或明确判分**的抽取、改述、材料内对比或简归纳。"
    )

def cap_planner_plan_items_by_text_len(
    text: str, *, min_items: int, max_items: int
) -> Tuple[int, int]:
    """
    按文档单元正文长度收紧 Planner 的 min/max 规划条数，避免短段落被规划出过多重复题目
    （:meth:`Planner._trim_plan_size` 在条数不足时会循环复用同一组参数凑满 ``min_plan_items``）。

    长度分档为经验默认；*min_items* / *max_items* 保留为调用方接口参数。
    """
    _ = (min_items, max_items)
    t = len((text or "").strip())
    if t > 3000:
        return 3, 8
    if t <= 150:
        return 1, 1
    if t <= 300:
        return 1, 2
    if t <= 500:
        return 1, 3
    if t <= 800:
        return 1, 4
    if t <= 1000:
        return 1, 5
    if t <= 1500:
        return 1, 6
    if t <= 2000:
        return 1, 7
    if t <= 2500:
        return 1, 7
    return 2, 5


# ---------- Embedding（Student RAG 与 Reflector 记忆库共用；默认走 Hugging Face Hub）----------
DEFAULT_EMBEDDING_MODEL_PATH = (
    (os.environ.get("MEDDOX_EMBEDDING_MODEL_PATH") or "").strip()
    or "BAAI/bge-m3"
)

# ---------- Judge 三个评分维度（加权分 ≥ τ 且每个维度均达到最低要求）----------
JUDGE_METRIC_KEYS: Tuple[str, ...] = (
    "retrieval_relevance",
    "medical_correctness",
    "reasoning_chain",
)
