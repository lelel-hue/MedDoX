# Experience Retrieval for Inference

At inference time, the experience repository \(\mathcal{E}\) serves as external memory. Hybrid retrieval selects Top-\(k\)
experiences formatted as in-context learning (ICL) demonstrations for a target LLM. Implementation:
`inference/meddox.py`.

## Experience Record

Each experience \(e_i = (q_i, a_i, r_i, C_i, m_i, k_i)\):

| Field | Role |
|-------|------|
| \((q_i, a_i)\) | BM25 + dense semantic similarity (BGE-M3) |
| \(k_i\) | Keyword-level dense similarity after PrimeKG expansion |
| \(r_i, C_i, m_i\) | ICL assembly only |

Only experiences accepted by the Judge are indexed; each is tagged `stage ∈ {KC, CI}`.

## Retrieval Procedure

Given a clinical query \(q^\ast\):

1. **BM25**\((q^\ast, e_i)\): lexical match between \(q^\ast\) and \(q_i \oplus a_i\)
2. **Dense**\((q^\ast, e_i) = \mathrm{sim}(\mathbf{h}_{q^\ast}, \mathbf{h}_{q_i \oplus a_i})\) with BGE-M3
3. **Dense\(_{KW}\)**\((q^\ast, e_i) = \mathrm{sim}(\mathbf{h}_{q^\ast}, \mathbf{h}_{k_i^{\mathrm{exp}}})\), where
   \(k_i^{\mathrm{exp}}\) adds one-hop PrimeKG phenotype ↔ disease neighbors of \(k_i\) (negative relations excluded;
   Chinese keywords are mapped to PrimeKG names through a phenotype lexicon)
4. **Fusion** over the union of the dense and BM25 candidate pools (scores z-normalized per channel):
   \[
   \mathrm{Score}(q^\ast, e_i)
   = \alpha\,\mathrm{Dense}
   + \beta\,\mathrm{BM25}
   + \sigma\,\mathrm{Dense}_{\mathrm{KW}},
   \qquad (\alpha, \beta, \sigma) = (0.5, 0.2, 0.3)
   \]
5. The top 20 fused candidates are reranked with the **bge-reranker-v2-m3** cross-encoder; the Top-3 become demonstrations.

## ICL Format

```
[Experience rank=1 | stage=KC]
Question: {q_i}
Reasoning: {r_i}
Answer: {a_i}
Evidence: {C_i}
Reflection: {m_i}
Keywords: {k_i}
---
[Experience rank=2 | stage=CI]
...
```

Fields are truncated to fit the context budget. The concatenated block fills `{rag_context}` in
`answer_with_experience.txt`, followed by the query \(q^\ast\).

## Relation to the Synthesis Pipeline

| Phase | Retrieval Target | Method |
|-------|------------------|--------|
| KC · Student | Unit x, its parent chapter, and (after weak evidence) summary-matched sections | Keyword matching on S + dense chunk retrieval |
| CI · Student | Parent chapter + summary-matched sections | Keyword recall → relevance reranking → dense chunk retrieval |
| **Inference** | Experience repository \(\mathcal{E}\) | BM25 + BGE-M3 + PrimeKG-KW + cross-encoder |

Synthesis **constructs** experiences; inference **consumes** them.
