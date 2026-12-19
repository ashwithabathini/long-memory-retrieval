# Week 2 Report — v2: Learned Ranker + Amazon Replication (2026-12-18)

Authors: Ashwitha Bathini and Shajahan Mohammed (co-researchers)

## What was done
- **SASRec-style learned ranker** (causal transformer, item embedding dim 64 tied output, 2 layers, 2 heads, max_len 200, dropout 0.2, full-softmax cross-entropy, Adam lr 1e-3, batch 256, early stopping on validation Recall@10). Trained on histories excluding the test target; the last history item is the validation target (training sequences truncated before it). At test time each memory method's selected events are fed in chronological order and all non-history items are scored by dot product with the final representation. Full ranking, no sampled negatives.
- **Memory selection identical to v1** (same SVD embeddings from training histories only, same recent-5 query), so v2 isolates the ranker and dataset. Methods: LastN, top-k, MMR 0.5, MMR 0.7, hybrid with recent-block shares 25%/50%/75% (MMR 0.7 retrieval; hybrid50 = v1's hybrid_mmr), random (3 reps), full history (truncated to most recent 200, labelled). Budgets 20/50/100/200. Metrics Recall@10, NDCG@10, MRR@10, events read. Paired bootstrap 95% CIs over users (2,000 resamples, seed 20261218).
- **Amazon Beauty 5-core replication** with both rankers. Primary cohort: 709 users with >=21 positives (history >=20), 12,086 items, median history 28, max 173. Because the primary cohort is under 800 users, a secondary labelled cohort with >=11 positives (2,716 users) was also run; the >=21 cohort stays primary. Amazon drift is embedding-based: 1 - cosine between mean SVD embeddings of the first and second history halves (Amazon metadata categories are too messy for a genre-style drift; MovieLens keeps the v1 genre JS-divergence drift).
- Training outcomes: MovieLens best epoch 78, val Recall@10 0.2413 (stopped epoch 93); Amazon primary best epoch 128, val 0.2313 (stopped 143); Amazon min10 best epoch 64, val 0.1561 (stopped 79).

## Headline results

### MovieLens 1M, SASRec ranker (Recall@10, full ranking, n=5,084)
| Method | B=20 | B=50 | B=100 | B=200 |
|---|---:|---:|---:|---:|
| MMR lambda=0.5 | 0.2207 | **0.2325** | 0.2331 | **0.2323** |
| MMR lambda=0.7 | 0.2207 | 0.2293 | 0.2337 | 0.2321 |
| Top-k | 0.2179 | 0.2297 | **0.2351** | 0.2319 |
| Hybrid25 | 0.2238 | 0.2297 | 0.2339 | 0.2311 |
| Hybrid50 | 0.2256 | 0.2299 | 0.2329 | 0.2305 |
| Hybrid75 | **0.2268** | 0.2290 | 0.2319 | 0.2301 |
| LastN | 0.2219 | 0.2292 | 0.2315 | 0.2297 |
| Random | 0.1521 | 0.2041 | 0.2202 | 0.2277 |
| Full history | 0.2297 | | | |

For comparison, the v1 similarity ranker on the same users: MMR 0.5 = 0.1068 / 0.0838 / 0.0688 / 0.0596; LastN = 0.0759 / 0.0592 / 0.0582 / 0.0578; full = 0.0576.

### Amazon Beauty, primary cohort (Recall@10, n=709)
| Ranker / method | B=20 | B=50 | B=100 | B=200 |
|---|---:|---:|---:|---:|
| SASRec MMR 0.5 | **0.1862** | 0.1707 | 0.1721 | 0.1721 |
| SASRec top-k | 0.1791 | 0.1707 | 0.1721 | 0.1721 |
| SASRec LastN | 0.1735 | 0.1721 | 0.1721 | 0.1721 |
| SASRec full | 0.1721 | | | |
| Sim MMR 0.5 | 0.1086 | 0.0945 | 0.0931 | 0.0931 |
| Sim LastN | 0.1072 | 0.0945 | 0.0931 | 0.0931 |
| Sim full | 0.0931 | | | |

Budgets >=50 saturate on Amazon primary: the median history is 28 events, so at B=50 most selections coincide with the full history and methods become identical by construction. The informative Amazon budget is B=20. The secondary min10 cohort (n=2,716) shows the same saturation pattern with smaller absolute numbers (SASRec full 0.1248; sim MMR B20 0.0593 vs full 0.0530).

### Key paired comparisons (Recall@10 differences, pp)
**Does the MMR edge survive the learned ranker? Mostly no on MovieLens; yes at tight budgets on Amazon.**
- MovieLens SASRec, MMR 0.5 − LastN: B20 −0.12 [−0.83, +0.61]; B50 +0.33 [−0.20, +0.85]; B100 +0.16 [−0.16, +0.47]; B200 +0.26 [+0.04, +0.47]. Only B200 excludes 0, and the effect is ~8x smaller than under the similarity ranker (B50 +2.46 [+1.93, +2.95]).
- MovieLens SASRec, MMR 0.5 − top-k: B50 +0.28 [−0.18, +0.73]; B20 +0.28 [−0.45, +1.00]. Not significant (similarity ranker: +1.10 at B50).
- Amazon primary SASRec, MMR 0.5 − LastN at B20: **+1.27 [+0.14, +2.40]** (significant); similarity ranker same comparison +0.14 [−0.71, +0.99]. Amazon min10 at B50: SASRec +0.18 [+0.04, +0.37], sim +0.15 [+0.04, +0.29] — significant but tiny, driven by the 50-99 band (below).

**Does the dilution curve survive? It reverses on MovieLens and persists on Amazon.**
- MovieLens SASRec, MMR 0.5 B20 − B200: **−1.16 [−1.89, −0.41]** (larger memory wins). LastN −0.79 [−1.44, −0.12]; top-k −1.40 [−2.16, −0.65]. Similarity ranker: +4.72 [+3.93, +5.53]. The v1 dilution curve was largely an artifact of the similarity ranker: a learned ranker uses extra events productively, peaking around B=100.
- Amazon primary, MMR 0.5 B20 − B200 (≈ full history there): SASRec **+1.41 [+0.28, +2.54]**; sim **+1.55 [+0.42, +2.68]**. Twenty selected events beat the full history under both rankers. Amazon min10 SASRec: +0.00 [−0.26, +0.26] (most min10 histories are <=20 events, so B20 covers them and selection cannot matter).
- Efficiency survives everywhere: MovieLens SASRec MMR at B20 reaches 0.2207, 96% of full-history quality (0.2297) while reading 20 events instead of a median 73; at B50 MMR (0.2325) exceeds full history. Selection quality still matters at tight budgets: random memory at B20 collapses to 0.1521 under SASRec vs 0.2207 for MMR.

**Which hybrid recent-block share is best under SASRec? None dominates.**
- MovieLens SASRec vs MMR 0.7 at B50: hybrid25 +0.04 [−0.26, +0.33]; hybrid50 +0.06 [−0.31, +0.43]; hybrid75 −0.04 [−0.49, +0.39]. At B20 the hybrids trend slightly ahead (hybrid75 +0.61 [−0.02, +1.20]; hybrid50 +0.49 [−0.02, +1.04]; hybrid25 +0.31 [−0.06, +0.69]) — a recent block may help a learned ranker at very tight budgets, opposite to the similarity ranker where hybrid lost to pure MMR, but no split is significantly best. Amazon differences are smaller still and mostly exactly 0 at B>=50 by saturation.

**Does the history-length threshold replicate? Directionally on Amazon's one binding band; weakened under SASRec on MovieLens.**
- MovieLens SASRec, MMR 0.5 − LastN at B50 by band: 20-49: 0.00 (budget covers history); 50-99: +0.28 [−0.63, +1.26]; 100-199: +1.29 [−0.26, +2.92]; 200+: −0.27 [−2.19, +1.50]. The v1 monotone growth (0 → +2.51 → +4.55 → +4.92) flattens and reverses at 200+ under SASRec; no band excludes 0.
- Amazon: only the 50-99 band (n=86) has histories long enough for B=50 to bind, and there the gain is large but unstable across cohorts/models: min10 SASRec +5.81 [+1.16, +10.47], min10 sim +4.65 [+1.16, +9.30], primary SASRec −1.16 [−3.49, 0.00] at B50 but +3.49 [−1.16, +9.30] at B20 (both rankers). With n=86 (and n=7 at 100-199), Amazon cannot confirm or refute the threshold; it is consistent with large retrieval gains exactly where histories exceed the budget, measured with wide uncertainty. MovieLens remains the threshold evidence base, and there the threshold is a similarity-ranker phenomenon that weakens under SASRec.

**Drift (H2) and drift x history:** Under SASRec, MMR 0.5 − top-k at B50 by drift tertile: low +0.53 [−0.29, +1.36], mid +0.41 [−0.30, +1.18], high −0.12 [−0.88, +0.59] — same ordering as v1 (edge largest for low-drift users), all non-significant. Drift x history cells are all non-significant (largest: mid-drift x history>=100, +1.69 [−0.37, +3.75]). H2 stays rejected as stated. The seasonal-return stratum remains tiny (MovieLens gap>180d n=73: SASRec B50 top-k and hybrid75 0.0822 (6/73) vs LastN and MMR 0.0685 (5/73), vs the similarity ranker's LastN 0.0274 (2/73) in v1; Amazon n=20) — still exploratory only, and the v1 seasonal signal does not clearly persist under SASRec at this sample size.

## Hypothesis updates (honest)
- **H1 (hybrid beats recency and pure retrieval): rejected under both rankers, differently.** Similarity ranker: hybrid beats LastN but loses to pure MMR. SASRec: hybrid, MMR, top-k, and LastN are statistically indistinguishable at B>=50 on MovieLens; hybrids trend ahead only at B20. Revised claim: under a recent-based query, no allocation of a fixed budget between recent and retrieved events reliably beats diversity-aware retrieval alone, and under a strong sequence ranker the allocation barely matters at moderate budgets.
- **H2 (MMR helps mainly high-drift users): rejected again.** The MMR-over-top-k edge is largest for low-drift users under both rankers (significant only under the similarity ranker). Diversity selection appears to help stable users with broad taste; drifting users' next item follows their recent shift, where relevance (top-k) is competitive.
- **H3 (gains appear above a history-length threshold): supported under the similarity ranker; weakened under SASRec.** The threshold is real for a ranker that cannot itself weigh long histories. A learned ranker compresses the threshold effect because it already discounts stale events through attention.
- **Dilution curve: ranker artifact on MovieLens, real but small on Amazon.** Smaller-beats-larger reverses under SASRec on MovieLens (−1.16pp) and persists on Amazon primary under both rankers (+1.4-1.6pp), where "larger" means the full short history. The durable, cross-ranker finding is efficiency: 20-50 well-selected events match or beat full-history quality at a fraction of the events read.
- **New v2 headline:** memory-selection gains are strongly ranker-dependent. A strong sequence model absorbs most of the selection effect on MovieLens-scale histories (MMR edge +2.46pp → +0.33pp ns), while selection quality still matters at tight budgets (random collapses at B20 under both rankers) and selected-20 beats full history on Amazon under both rankers.

## Protocol notes and deviations
- **Train/test input-distribution caveat:** SASRec is trained on contiguous histories but tested on selected memory subsets (non-contiguous for retrieval methods). This mirrors deploying a pretrained sequence ranker behind a memory compressor, but it may disadvantage retrieval methods whose inputs break contiguity. A memory-augmented training variant (train on selected subsets) is the key v3 robustness check; v2 conclusions about retrieval under SASRec are conditional on this caveat.
- **Epoch cap deviation:** the planned ~80-epoch cap was raised to 200 with patience 15. At batch 256 there are only ~20 optimizer steps per MovieLens epoch, and validation Recall@10 was still climbing at epoch 4 (0.043); an 80-epoch cap risked an underfit ranker. Early stopping on validation Recall@10 decided stopping (MovieLens epoch 93, best 78). Learning rate, architecture, and objective are as planned.
- **Implementation notes:** embeddings initialized at std 0.02 (default N(0,1) init makes full-softmax logits explode); loss computed at valid target positions only (identical objective, less compute); length-grouped batches with absolute positional indices (identical math to fixed 200-padding, verified by batch-independence and causality tests). Two runtime restarts interrupted training; per-epoch checkpointing (added after the first restart) restored model and optimizer state, so no epochs were lost after epoch 61 of the MovieLens run.
- **Amazon cohort reality:** Beauty 5-core histories are short (primary median 28 vs MovieLens 73). Budgets 50/100/200 mostly coincide with full history; long-history bands are thin (50-99: n=86; 100-199: n=7; 200+: n=0). Amazon therefore tests the small-budget regime and cross-dataset direction, not the long-history threshold. A longer-history Amazon category (Books/Movies) or MovieLens 20M is needed for a powered threshold replication.
- SASRec trained per cohort on cohort users only (comparable to v1 embeddings); a ranker trained on all 22,269 Amazon users would be stronger. Single training seed per ranker; seed sensitivity is v3 work. Test targets excluded from embedding training, ranker training, and selection throughout; full ranking everywhere.

## v3 plan (next)
1. Memory-augmented SASRec training (train on memory-selected subsets) to remove the input-distribution caveat — the decisive robustness check for the "ranker absorbs selection" claim.
2. Seed sensitivity: 3 SASRec seeds on MovieLens; report seed variance beside every headline CI.
3. Longer-history replication: MovieLens 20M or Amazon Books/Movies with the same protocol, powered 200+ band.
4. Query-size ablation (recent 3/5/10) and per-user win/loss analysis for MMR vs LastN under SASRec.
5. Draft the 4-page workshop paper around the ranker-dependence finding and the efficiency result; professor list v1 alongside.

## Files
- Code: `src/v2_common.py`, `src/run_v2_sasrec.py`, `src/run_v2_amazon.py`, `src/analyze_v2.py`, `src/test_v2.py` (13/13 tests passing with v1 suite)
- Results: `results/v2_by_budget.csv`, `v2_by_band.csv`, `v2_by_drift.csv`, `v2_paired_cis.json`, `v2_summary.json`, per-run records and training logs
- Charts: `results/v2_budget_chart.png` (dilution reversal), `results/v2_amazon_band_chart.png` (Amazon budget curves + band gains)
- Runtimes (this machine, 1.5 shared cores): MovieLens SASRec train+eval 4,174s; Amazon sim 761s; Amazon SASRec primary 2,166s; Amazon SASRec min10 2,582s. PyTorch 2.16.0+cpu in the goal venv.
