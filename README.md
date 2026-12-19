# When Does Retrieved Memory Help? Budgeted Hybrid Memory for Long-History Personalization

An independent research project on memory and retrieval for personalized AI systems.

**Authors:** Ashwitha Bathini and Shajahan Mohammed

**Contribution statement:** Ashwitha Bathini and Shajahan Mohammed are co-researchers on this work. Both contribute to the research direction, experimental design, analysis, and writing. Shajahan Mohammed additionally brings software engineering review and validation, including code and architecture review, tests, and reproducibility checks. Both authors review and approve the final manuscript before any submission.

- Ashwitha Bathini — MS Data Science, University of Memphis. GitHub: ashwithabathini. LinkedIn: https://www.linkedin.com/in/ashwithabathini/
- Shajahan Mohammed — Software Development Engineer (3 years). GitHub: shajahanme. LinkedIn: https://www.linkedin.com/in/shajahanme/

## Claim under test
Under a fixed context budget, hybrid memory that combines a recent block with retrieved long-term events beats both recency-only and retrieval-only memory, but the gain appears only above a history-length threshold and depends on interest drift and seasonality, with MMR-style selection helping mainly in high-drift, long-history regimes.

## Why this study
Production systems increasingly treat long user histories as a retrieval problem rather than feeding ever-longer raw sequences. Meta's Long Memory Search Modeling post reports production gains from selective long history, but publishes no matched-budget ablation of recency vs retrieval vs hybrid selection, and no analysis of when MMR beats top-k. This project runs that missing study on public data with a fixed ranker, matched event budgets, and user-regime stratification.

Motivating synthetic rebuild (labelled synthetic, not paper evidence): retrieval AUC 0.7416 reading 200 events vs full history 0.7587 reading 2,000 at H=2000; MMR vs top-k regime-dependent; a recent block beside retrieved context mattered more than the MMR lambda. Repo: https://github.com/ashwithabathini/meta-long-memory-search

## v1 design (MovieLens 1M)
- Positives: ratings >= 4, time-ordered per user; users with at least 21 positives.
- Split: temporal leave-last-out. Last positive is the test target; everything before it is history.
- Embeddings: SVD item embeddings (dim 64) from training histories only; test targets excluded from embedding training.
- Ranker (fixed across methods): candidate score = mean of top-3 cosine similarities to selected memory items. Full ranking over all non-history items.
- Retrieval query: mean embedding of the 5 most recent history events.
- Methods at budgets 20/50/100/200 events read: LastN, random, top-k retrieval, MMR (lambda 0.5/0.7/0.9), hybrid recent+retrieved (top-k and MMR), plus full history as a non-budget-matched reference.
- Metrics: Recall@10, NDCG@10, MRR@10, events read. Stratified by history-length band, genre-drift tertile (JS divergence, first vs second half), and time gap to target.
- Headline comparison includes a paired bootstrap 95% CI over users (hybrid_topk minus LastN at budget 50).

## Run
```
python3 src/run_v1.py
python3 -c "import sys; sys.path.insert(0,'src'); import test_memory as t; t.test_mmr_returns_budget_unique(); t.test_hybrid_split_sizes(); t.test_lastn_is_most_recent(); t.test_rank_metrics_hit_and_miss(); print('4/4 tests passed')"
```
Data: MovieLens 1M from GroupLens (https://files.grouplens.org/datasets/movielens/ml-1m.zip), stored outside the repo under the goal's hidden_files. Outputs land in results/.

## Files
- `literature-matrix.md` — 20 verified sources, gap analysis, closest competitors, citation list
- `paper/outline.md` — workshop paper outline
- `src/run_v1.py` — v1 experiment
- `src/v2_common.py`, `src/run_v2_sasrec.py`, `src/run_v2_amazon.py`, `src/analyze_v2.py` — v2 learned ranker, Amazon replication, analysis
- `src/test_memory.py`, `src/test_v2.py` — unit tests for selection, metrics, SASRec (13/13 passing)
- `results/` — v1 and v2 tables, summaries, charts

## v1 results (2026-12-18, see WEEK1_REPORT.md)
MovieLens 1M, 5,084 users, full ranking. MMR (lambda 0.5) at budget 20 reaches Recall@10 0.1068 vs LastN 0.0759 and full history 0.0576. MMR beats LastN by +2.46pp at B50 (95% CI [1.93, 2.97]) and beats top-k by +1.10pp [0.67, 1.51]. Hybrid beats LastN but loses to pure MMR, so H1 is revised: spend the budget on diversity-aware retrieval rather than a forced recent block. Gains grow with history length (0pp at 20-49 events where budget covers history, +4.92pp at 200+), supporting the threshold hypothesis. Smaller selected memory beats larger memory under this ranker; the v2 learned-ranker run tests whether that dilution curve is ranker-dependent.

## v2 results (2026-12-18, see WEEK2_REPORT.md)
SASRec-style learned ranker (val Recall@10 0.2413 MovieLens) with identical memory selection, plus Amazon Beauty replication (primary n=709; secondary min-history-10 n=2,716). Headline: **memory-selection gains are strongly ranker-dependent.** On MovieLens the MMR edge over LastN collapses from +2.46pp (similarity ranker, B50) to +0.33pp [−0.20, +0.85] under SASRec, and the dilution curve reverses (MMR B20−B200 = −1.16pp [−1.89, −0.41]; larger memory wins, peaking at B100). No hybrid recent-block share (25/50/75%) dominates. What survives across rankers and datasets: efficiency (20-50 selected events match or beat full-history quality; MovieLens SASRec MMR B50 0.2325 vs full 0.2297) and selection quality at tight budgets (random memory collapses at B20 under SASRec, 0.1521 vs 0.2207). On Amazon, 20 MMR-selected events beat full history under both rankers (+1.41pp SASRec, +1.55pp sim); Amazon histories are short (median 28), so budgets >=50 saturate and the long-history threshold test is underpowered there. Caveat: the ranker is trained on contiguous histories and tested on selected subsets; memory-augmented training is the v3 robustness check.

## Originality and attribution
Everything in this repo is our own work: the experiments, code, tables, charts, and writing. Prior work is summarized in our own words in `literature-matrix.md`, with authors, venue, and arXiv or source links on every entry. Numbers taken from other papers are labelled "as reported" and credited to their authors; Meta's production figures are Meta's, not ours. No text is copied from the papers we cite.

## Honest limits of v1
- MovieLens 1M is one dataset with movie-genre structure; Amazon Reviews scale-up is planned before any submission.
- The fixed ranker is a memory-based similarity ranker, deliberately simple so memory selection is the only moving part. A SASRec-style ranker is the planned Week 3-4 upgrade.
- SVD embeddings are training-free retrieval representations; learned retrievers (AutoMR, RaSeRec style) are related work, not v1 methods.
- Single held-out target per user; multi-target and rolling evaluation are future work.
- Nothing here is submitted or published yet. Results are reported as run, including where they contradict the hypotheses.

## Roadmap
1. v1 MovieLens results and go/no-go on H1 — done (GO, claim narrowed)
2. SASRec-style ranker fed by each memory method; Amazon Reviews replication — done (v2: selection gains are ranker-dependent; dilution reverses on MovieLens, persists on Amazon)
3. v3: memory-augmented SASRec training, seed sensitivity, longer-history dataset (MovieLens 20M / Amazon Books), query-size ablation
4. 4-page workshop draft, arXiv preprint, workshop submission (2027)
5. Optional secondary validation on LongMemEval_S
