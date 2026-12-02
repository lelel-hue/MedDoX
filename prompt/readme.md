# MedDoX: Prompt Templates & Architecture Guide

This directory provides **prompt templates** and a **system architecture specification** for MedDoX, so that the
Cognitively Layered Experiences synthesis described in the paper can be reproduced independently of this codebase.

Runtime placeholders are denoted `{name}` (document spans, task parameters, retrieved context, prior feedback, etc.).

> **Note on language.** Our experiments use **Chinese medical textbooks**, and the synthesis pipeline runs with
> Chinese prompt instantiations (`synthesis/src/meddox/`) that carry the same semantics as the English templates below.
> Generated QA content follows the document language. Adapt `{output_constraints}` for other corpora.

---

## 1. Overview

MedDoX organizes a target document collection as an explorable **document forest**. A multi-agent system performs
QA-driven interaction to synthesize structured, reusable **experiences** into an external repository \(\mathcal{E}\).
At inference time, \(\mathcal{E}\) is retrieved as general external memory; Top-\(k\) instances are formatted as
in-context learning (ICL) exemplars for arbitrary foundation models.

Two cognitively progressive stages share one unified pipeline:

| Abbr. | Stage | Unit Granularity | Objective |
|-------|-------|------------------|-----------|
| **KC** | **Knowledge Construction** | Document units (sections / paragraphs) | Verifiable foundational medical knowledge |
| **CI** | **Clinical Integration** | Large overlapping windows | Case-based integrated clinical reasoning |

Both stages share the same agent roles; they differ in chunking, Examiner item format, Student retrieval, and quality
control.

### 1.1 Agent Roles

| Agent | Function |
|-------|----------|
| **Planner** | Reads memory M; excludes non-informative units; KC: assigns question type and difficulty; CI: checks that the window supports case-based reasoning |
| **Entity Miner** | (KC) Extracts core / long-tail entities, density, and knowledge types |
| **Examiner** | Generates the question q and its keywords k; KC uses Best-of-\(N\); CI also emits an internal reasoning trajectory \(\tilde{r}\) |
| **Student** | Open-book answering grounded in retrieved evidence C: reasoning r and answer a |
| **Judge** | Scores retrieval relevance, medical correctness, and reasoning; PASS/FAIL, revision feedback, and a brief reflective comment m |
| **Reflector** | Distills batches of trajectories into Don't rules, Do rules, and exemplars stored in a memory bank M |
| **Consistency Refiner** | (CI) Reconciles \(\tilde{r}\) with the evidence-grounded r |

---

## 2. End-to-End Data Flow

```
Preprocessing
  └─ Document forest F + summary memory bank S

For each document unit x:
  ├─ [KC]  Entity Miner → Planner(x, M) → while Cov < ρ: (Examiner → Student → Judge)* → E
  └─ [CI]  Planner(x, M) (suitability) → Examiner (q, k, r̃) → (Student → Consistency Refiner → Judge)* → E
  └─ Reflector updates M (batched)

At inference:
  Query q* → hybrid retrieval over E → cross-encoder rerank → ICL exemplars → target LLM
```

`*` Inner-loop iterative synthesis (Algorithm E.2): at most \(R = 2\) rounds per sample. A Judge FAIL is routed to
question revision (retrieval-relevance failure) or answer revision (other failures); weak evidence activates the
extended summary retrieval channel.

---

## 3. KC: Knowledge Construction Stage

### 3.1 Pipeline

| Step | Agent | Prompt |
|------|-------|--------|
| 1 | Entity Miner | `entity_miner/KC_entity_miner.txt` |
| 2 | Planner | `planner/KC_planner.txt` (+ `planner/medical_tasks.json`) |
| 3 | Examiner (Best-of-\(N\)) | `examiner/KC_examiner.txt`, then `examiner/KC_examiner_keywords.txt` for k |
| 4 | Student | `student/KC_student.txt` |
| 5 | Judge | `judge/judge.txt` |
| 6 | Reflector | `reflector/KC_reflector.txt` |

Each `(task, difficulty)` configuration from the Planner enters the iterative loop (§4.3).

### 3.2 Entity Coverage Termination

Let \(\mathcal{Z}_x\) be the entity set of unit \(x\) and \(\mathcal{Z}_{\mathrm{cov}}\) the entities covered by
accepted questions:

\[
\operatorname{Cov}(x)=\frac{|\mathcal{Z}_{\mathrm{cov}} \cap \mathcal{Z}_x|}{|\mathcal{Z}_x|}
\]

Synthesis on \(x\) continues while \(\operatorname{Cov}(x) < \rho\) and \(t < T\) (Algorithm E.1), with
\(\rho = 0.8\) and at most \(T = 7\) examination rounds per unit.

### 3.3 KC Constraints

- Difficulty restricted to simple / moderate verifiable items.
- Open case-style prompts lacking unique adjudication are disallowed.
- Examiner items reduce to span-verifiable extraction, controlled paraphrase, or material-internal comparison.

---

## 4. Dynamic Mechanisms

The following stateful components are maintained at runtime; they are not fully specified inside static prompts.

### 4.1 Dynamic Constraint Matrix (KC · Planner)

**Input:** Entity Miner `density` (low / medium / high) and `knowledge_types`.

**Output:** whitelist of allowed `(task, difficulty)` pairs, injected into `{constraint_block}` in `KC_planner.txt` as a
hard constraint. This prevents, e.g., clinical-diagnosis tasks on purely mechanistic spans.

### 4.2 Best-of-\(N\) Selection (KC · Examiner)

Core entities are sampled with replacement and long-tail entities without replacement.

**Inputs:**
- Candidate stems \(\{q_j\}_{j=1}^{N}\) (single LLM call, JSON array)
- Remaining tail-entity pool \(\mathcal{Z}_{\mathrm{tail}}^{\mathrm{rem}}\)
- Accepted-question history \(\mathcal{Q}_{\mathrm{acc}}\)

**Reward** (deterministic; no additional LLM):

\[
R(q)=\alpha \cdot |\mathcal{Z}_{\mathrm{tail}}^{\mathrm{rem}} \cap q|
      - \beta \cdot \max_{q'\in \mathcal{Q}_{\mathrm{acc}}} \mathrm{Jaccard}_n(q, q')
      - \gamma \cdot \mathrm{LenPen}(q)
\]

**Selection:** \(q^\star = \arg\max_j R(q_j)\)

**Side effects** (committed only after Judge PASS):
- \(\mathcal{Q}_{\mathrm{acc}} \leftarrow \mathcal{Q}_{\mathrm{acc}} \cup \{q^\star\}\)
- Remove entities in \(q^\star\) from \(\mathcal{Z}_{\mathrm{tail}}^{\mathrm{rem}}\)

### 4.3 Inner-Loop Iterative Synthesis (Algorithm E.2)

```
status ← drafting
loop (at most R = 2 rounds):
  if status ∈ {drafting, revising_question}:
      inject memory M → Examiner → (q, k)
  inject memory M → Student → (r, a) on evidence C
  [CI] Consistency Refiner(r̃, r): conflict → discard sample
  Judge → (s, m)
  if PASS: accept e = (q, a, r, C, m, k)
  else:
      retrieval_relevance failed → revising_question, else → revising_answer
      weak evidence (retrieval_relevance or reasoning_chain failed) → activate extended summary retrieval
  Reflector records the trajectory
```

- `{revision_feedback}` (Judge reasons plus reflection) is injected on revision rounds.
- KC retrieval starts from \(x\) and its parent chapter; the summary channel (keywords k matched against S) is
  activated after a weak-evidence failure. CI uses summary recall and reranking from the first round.

### 4.4 Reflector and Memory Bank M

**Write path:** every Judge outcome (PASS or FAIL) enters a trajectory buffer. At the end of each document unit, once
\(K = 10\) new trajectories have accumulated, the Reflector distills Don't rules (failures), Do rules (high-quality
samples), and representative high-scoring exemplars into M.

**Read path:** before Planner / Examiner / Student calls, M is queried with the current generation state
(Planner: the document unit x; Examiner / Student: task, difficulty, paragraph, question):
- Top-2 **rules** (Do / Don't)
- Top-1 **exemplar**

Entries below similarity 0.28 are not injected; injection uses `{memory_block}` (Planner) or `{experience_block}`
(Examiner / Student) with a strict character budget. Hard constraints (e.g., the dynamic constraint matrix) take
precedence over injected rules.

### 4.5 Consistency Refinement (CI)

The Examiner produces \((\tilde{r}, \tilde{a})\) from internal medical priors; the Student produces \((r, a)\) from
external evidence.

| Verdict | Action |
|---------|--------|
| `ok` | Conclusions aligned; retain the evidence-grounded r |
| `patch` | Intermediate steps missing; complete the chain under evidence priority |
| `drop` | Conflict in the core diagnosis or essential treatment principles; discard the sample |

Prompt: `consistency/CI_consistency_refiner.txt`

---

## 5. CI: Clinical Integration Stage

- **Units:** large overlapping windows (4000 characters, 500 overlap) preserving contextual coherence.
- **Yield:** one open clinical case per window.

| Step | Agent | Prompt |
|------|-------|--------|
| 1 | Planner (suitability) | `planner/CI_planner.txt` |
| 2 | Examiner (case package) | `examiner/CI_examiner.txt` |
| 3 | Student | `student/CI_student.txt` |
| 4 | Consistency Refiner | `consistency/CI_consistency_refiner.txt` |
| 5 | Judge | `judge/judge.txt` |
| 6 | Reflector | `reflector/CI_reflector.txt` |

The Examiner outputs `(case_question, examiner_thought_process, examiner_final_answer, summary_search_keywords)`, i.e.
\((q, \tilde{r}, \tilde{a}, k)\). The Student performs keyword recall over S, relevance reranking, and dense retrieval,
and integrates [Core Evidence] with [Ref n] citations.

---

## 6. Experience Repository & Inference Retrieval

### 6.1 Record Schema

\(e_i = (q_i,\, a_i,\, r_i,\, C_i,\, m_i,\, k_i)\)

| Field | Description | `dataset.json` field |
|-------|-------------|----------------------|
| \(q_i\) | Question / case | `question` |
| \(a_i\) | Final answer | `answer` |
| \(r_i\) | Reasoning trajectory | `cot_info.thought_process` |
| \(C_i\) | Supporting evidence | `retrieved_context_full`, `cot_info.evidence_index` |
| \(m_i\) | Judge reflective comment | `reflection` |
| \(k_i\) | Keyword set | `keywords` |

KC and CI experiences coexist in \(\mathcal{E}\) and are tagged with `stage ∈ {KC, CI}` at indexing time.

### 6.2 Hybrid Retrieval at Inference

\[
\mathrm{Score}(q^\ast, e_i)
= \alpha\,\mathrm{Dense}(q^\ast, e_i)
+ \beta\,\mathrm{BM25}(q^\ast, e_i)
+ \sigma\,\mathrm{Dense}_{\mathrm{KW}}(q^\ast, e_i),
\qquad (\alpha, \beta, \sigma) = (0.5, 0.2, 0.3)
\]

Dense scoring uses BGE-M3; keyword dense scoring uses PrimeKG-expanded \(k_i^{\mathrm{exp}}\). Candidates are reranked
with **bge-reranker-v2-m3** and the Top-3 are injected. See [`inference/hybrid_retrieval.md`](inference/hybrid_retrieval.md).

---

## 7. Prompt Directory

```
prompt/
├── readme.md
├── planner/
│   ├── KC_planner.txt
│   ├── CI_planner.txt
│   └── medical_tasks.json
├── entity_miner/
│   └── KC_entity_miner.txt
├── examiner/
│   ├── KC_examiner.txt
│   ├── KC_examiner_keywords.txt
│   └── CI_examiner.txt
├── student/
│   ├── KC_student.txt
│   └── CI_student.txt
├── judge/
│   └── judge.txt
├── consistency/
│   └── CI_consistency_refiner.txt
├── reflector/
│   ├── KC_reflector.txt
│   └── CI_reflector.txt
└── inference/
    ├── hybrid_retrieval.md
    └── answer_with_experience.txt
```

### 7.1 Output Constraints Placeholder

`{output_constraints}` is injected into each agent call. For Chinese corpora (our setting):

```
[Language] Except for JSON keys, task-type English keys, and standard medical abbreviations,
produce all natural language in Simplified Chinese.
```

Replace accordingly for English or multilingual corpora. KC verifiable-item rules are injected via `{verifiable_block}`
in `KC_examiner.txt`.

---

## 8. Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Planner minimum score | 3 | Units below are treated as non-informative |
| Max revision rounds \(R\) | 2 | Per sample (Algorithm E.2) |
| Max examination rounds \(T\) | 7 | Per KC document unit |
| Coverage threshold \(\rho\) | 0.8 | KC stopping criterion |
| Best-of-\(N\) | 3 | Examiner candidates |
| \(\alpha, \beta, \gamma\) | 1.0, 1.0, 0.02 | Best-of-\(N\) reward weights |
| Judge weights (rel, med, rea) | 0.30, 0.45, 0.25 | 1–5 Likert per dimension |
| Judge threshold \(\tau\) / dimension minimum | 3.5 / 3.5 | Acceptance criteria |
| Reflector batch \(K\) | 10 | Trajectories per reflection |
| Memory injection min similarity | 0.28 | Below threshold: no injection |
| CI window / overlap | 4000 / 500 characters | Clinical Integration units |
| Retrieval \(\alpha, \beta, \sigma\) | 0.5, 0.2, 0.3 | Inference fusion weights |
| Injected experiences | Top-3 | After cross-encoder reranking |

Defaults are also collected in [`../configs/paper_defaults.yaml`](../configs/paper_defaults.yaml). Default role models
for each agent are listed in [`../synthesis/README.md`](../synthesis/README.md).
