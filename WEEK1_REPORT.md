# Week 1 Report — Long Memory First Paper (2026-12-18)

Authors: Ashwitha Bathini and Shajahan Mohammed (co-researchers)

## What was done
- Research project started: independent research on memory and retrieval for personalized AI systems.
- Literature matrix v1: 20 verified sources in `literature-matrix.md`. Gap confirmed: no prior work isolates memory selection at matched budgets with a fixed ranker.
- Paper repo set up with claim, outline, code, tests (5/5 passing). Shajahan Mohammed added as co-researcher and co-author (her direction 2026-12-18: he is part of the research like her), including his engineering review and validation role.
- v1 experiment run on real data: MovieLens 1M, 5,084 users with 20+ positive history events, temporal leave-last-out, full ranking over 3,883 items, SVD embeddings (dim 64) trained without test targets, fixed similarity ranker, budgets 20/50/100/200.

## Headline results (Recall@10, full ranking)
| Method | B=20 | B=50 | B=100 | B=200 |
|---|---:|---:|---:|---:|
| MMR lambda=0.5 | **0.1068** | **0.0838** | **0.0688** | 0.0596 |
| MMR lambda=0.7 | 0.1001 | 0.0779 | 0.0649 | **0.0608** |
| Top-k retrieval | 0.0930 | 0.0728 | 0.0627 | 0.0592 |
| Hybrid top-k | 0.0936 | 0.0702 | 0.0616 | 0.0586 |
| LastN | 0.0759 | 0.0592 | 0.0582 | 0.0578 |
| Random | 0.0504 | 0.0561 | 0.0565 | 0.0581 |
| Full history | 0.0576 (all events, median history 73) | | | |

Paired bootstrap 95% CIs (2,000 resamples over users):
- MMR 0.5 minus LastN: B20 +3.09pp [2.42, 3.80]; B50 +2.46pp [1.93, 2.97]; B100 +1.06pp [0.69, 1.42]
- MMR 0.5 minus Top-k: B20 +1.38pp [0.77, 2.01]; B50 +1.10pp [0.67, 1.51]
- Hybrid top-k minus LastN: B50 +1.10pp [0.69, 1.51]
- Hybrid top-k minus MMR 0.5: B50 -1.36pp [-1.81, -0.92] (hybrid is worse than pure MMR)

## Hypothesis verdicts (honest)
- **H1 (hybrid beats recency and pure retrieval): partially rejected.** Hybrid beats LastN at every budget, but pure MMR retrieval beats hybrid. Forcing half the budget into a recent block wastes budget when the retrieval query is already built from recent context; MMR selects relevant recent items on its own. Revised claim: spend the budget on diversity-aware retrieval; a forced recent block is not needed under a recent-based query. A split-ratio sweep (0/25/50/75% recent) in v2 will test whether a smaller recent block helps.
- **H2 (MMR helps mainly high-drift users): rejected as stated.** MMR 0.5's edge over top-k at B50 is largest for low-drift users (+1.47pp [0.59, 2.36]), then mid-drift (+1.30pp), then high-drift (+0.53pp, CI touches 0). Interpretation to test in v2: stable users have broad but consistent taste that diversity selection covers well; drifting users' next item follows their recent shift, so relevance matters more. Drift-by-history-length interaction analysis is queued.
- **H3 (gains appear above a history-length threshold): strongly supported.** At B50, MMR 0.5 minus LastN is 0.00pp for histories of 20-49 (budget covers the whole history, so selection cannot matter), +2.51pp [1.47, 3.63] at 50-99, about +4.6pp at 100-199, and +4.92pp [3.01, 6.69] at 200+. Retrieval value grows with history length, consistent with BehaveRec's threshold finding.
- **Budget curve (new finding): smaller selected memory beats larger memory.** MMR at B20 (0.1068) beats full history (0.0576) by 4.9pp while reading 20 events instead of a median 73. Retrieval methods degrade as budget grows toward full history; random memory improves with budget. Caution: this curve is partly ranker-dependent (top-3 mean similarity can be diluted by noisy neighbors). The v2 SASRec-style ranker tests whether the dilution curve survives a learned ranker. The synthetic rebuild showed the same dilution pattern (retrieval at H=200 beat full history), so v1 replicates it on real data under this ranker.
- **Seasonal-return signal (small n, treat as exploratory):** users whose target came 180+ days after their last history event (n=73) show LastN 0.0274 vs MMR 0.7/0.9 at 0.0822. Direction matches the Meta seasonal-motivation story; needs a larger seasonal sample (Amazon data) before claiming.

## Protocol notes reviewers will care about
- Full ranking over all 3,883 items, not sampled negatives. Absolute Recall@10 values are therefore far below sampled-negative numbers in SASRec-style papers; only relative comparisons are meaningful here.
- Test targets excluded from embedding training. Ranker fixed across methods. Random baseline included. Paired per-user bootstrap CIs reported.
- Bug found and fixed during analysis: genre vectors were all zero in the first run (pandas `Series.item` method shadowed the item column), so drift strata were recomputed post-hoc from saved records in `src/analyze_v1.py`. Drift affects only stratification, not selection or scoring; main tables are unaffected. A regression test now covers it (5/5 tests passing).

## v2 plan (next)
1. SASRec-style learned ranker fed by each memory method; check whether MMR edge and dilution curve survive.
2. Hybrid split-ratio sweep (0/25/50/75% recent) and query-size ablation.
3. Amazon Reviews replication (second dataset, larger seasonal sample).
4. Drift x history-length interaction; per-user win/loss analysis for hybrid vs MMR.
5. Professor list v1 (15-20 labs in recsys/retrieval/LLM memory) alongside experiments.

## Files
- `results/v1_by_budget.csv`, `v1_by_stratum.csv`, `v1_by_drift.csv`, `v1_by_gap.csv`, `v1_by_band_b20.csv`, `v1_paired_cis.json`, `v1_summary.json`, `v1_records.csv`
- Charts: `results/v1_budget_chart.png`, `results/v1_band_chart.png`
- Code: `src/run_v1.py`, `src/analyze_v1.py`, `src/test_memory.py`
