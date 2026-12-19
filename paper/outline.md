# Workshop Paper Outline (4 pages + references/appendix)

Title: When Does Retrieved Memory Help? Budgeted Hybrid Memory for Long-History Personalization

Authors: Ashwitha Bathini and Shajahan Mohammed (co-researchers; both contribute to research direction, experimental design, analysis, and writing; both review and approve the final manuscript before submission)

## Abstract (125 words, exact numbers from final runs)
Problem, fixed-budget memory selection, hybrid finding, threshold/regime finding, efficiency number.

## 1. Introduction
- Long histories help personalization, but reading all of them is costly and can dilute signal.
- Production systems (Meta Long Memory Search) select history by retrieval; public evidence on selection rules at matched budgets is missing.
- Contributions: (1) matched-budget comparison of recency, top-k, MMR, hybrid with a fixed ranker; (2) regime analysis by history length, drift, seasonality/gap; (3) practical threshold and allocation guidance; (4) open code and reproducible protocol.
- Figure 1: accuracy vs events-read curves, hybrid vs LastN, full-history reference line.

## 2. Related Work
- Sequential recommendation and bounded windows: SASRec, BERT4Rec, HSTU.
- Long-history modeling: SIM, RecMem, PerSRec/PHSTU, BehaveRec, HORIZON.
- Retrieval and diversity: RAG, MMR, AutoMR, RaSeRec, ReLLa.
- LLM long-term memory: LongMemEval, LoCoMo, MemGPT, Mem0, Zep, A-Mem.
- Gap paragraph from literature-matrix.md.

## 3. Method
- Problem setup: history H, budget B, memory selection function, fixed ranker.
- Memory methods: LastN, random, top-k, MMR(lambda), hybrid splits.
- Query construction from recent context; embeddings; complexity in events read.

## 4. Experiments
- Datasets and splits (MovieLens 1M, Amazon Reviews), positives definition, leave-last-out, full ranking.
- Baselines and budgets; metrics Recall@10/NDCG@10/events read; seeds and bootstrap CIs.
- Main table: methods x budgets.
- Regime figures: history-length bands; drift tertiles; time-gap strata.
- Ablations: hybrid split ratio, MMR lambda, query size, ranker upgrade (SASRec-style).
- Efficiency: quality per event read; threshold analysis.

## 5. Discussion and Limitations
- When to deploy hybrid memory; when recency is enough.
- Limits: public datasets vs production, single-target evaluation, training-free retrieval, genre drift proxy.
- Negative or boundary results reported as found.

## 6. Conclusion
One-paragraph answer to the title question.

## Appendix
Per-dataset tables, hyperparameters, reproducibility checklist, ethics/data statement.
