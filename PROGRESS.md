# Research Progress Log

Paper: *When Does Retrieved Memory Help? Budgeted Hybrid Memory for Long-History Personalization*
Authors: Ashwitha Bathini and Shajahan Mohammed (co-researchers)

This log is the running record of the research. Detailed numbers live in the linked reports; this page is the timeline a reader can scan in two minutes.

## 2026-12-18 — Week 1: first real-data results

- Literature matrix v1 complete (20 sources). Gap confirmed: prior work scales models, compresses history into learned slots, or learns retrievers end to end. Nobody isolates memory *selection* at matched budgets with a fixed ranker. See `literature-matrix.md`.
- v1 experiment run on MovieLens 1M: 5,084 users, temporal leave-last-out, full ranking, fixed similarity ranker, budgets of 20/50/100/200 events read.
- Headline: MMR diversity-aware retrieval at budget 20 reached Recall@10 0.1068, vs LastN 0.0759 and full history 0.0576. Reading 20 well-chosen events beat reading the entire history.
- Retrieval gains grow with history length: 0 points at 20-49 history events, +4.92 points at 200+ events (budget 50).
- Hypotheses updated honestly: hybrid recent+retrieved beats LastN but loses to pure MMR, so the claim narrowed to diversity-aware retrieval allocation. MMR's edge was largest for low-drift users, the opposite of the original drift hypothesis. Smaller selected memory beat larger memory under this ranker (dilution curve), flagged as possibly ranker-dependent.
- Go/no-go criteria were fixed in writing before the results were read. Verdict: GO with the claim narrowed. See `week1-go-nogo-and-review-pack.md`.
- Shajahan Mohammed added as co-researcher and co-author.
- Full report: `WEEK1_REPORT.md`. Tests: 7/7 passing.

## 2026-12-18 — Week 2: v2 learned ranker + Amazon replication

- SASRec-style learned ranker (val Recall@10 0.2413 on MovieLens) fed by each memory method, selection identical to v1. Headline: memory-selection gains are strongly ranker-dependent. The MMR edge over LastN collapses from +2.46pp (similarity ranker) to +0.33pp (not significant) under SASRec, and the dilution curve reverses on MovieLens (larger memory wins, peaking at budget 100). No hybrid recent-block share (25/50/75%) dominates.
- What survives across rankers: efficiency. 20-50 selected events match or beat full-history quality (SASRec MMR at B50: 0.2325 vs full 0.2297), and selection quality matters at tight budgets (random memory collapses at B20).
- Amazon Beauty replication (primary n=709, secondary n=2,716): 20 MMR-selected events beat full history under both rankers (+1.41pp SASRec, +1.55pp similarity). Amazon histories are short (median 28), so larger budgets saturate and the long-history threshold test is underpowered there.
- Full report: `WEEK2_REPORT.md`. Tests: 13/13 passing.

## 2026-12-19 — Published

- Repository published: https://github.com/ashwithabathini/long-memory-retrieval
- Shajahan Mohammed invited as collaborator (Write access).
- LinkedIn milestone post published: https://www.linkedin.com/feed/update/urn:li:share:7540134365817774081/ (chart attached, Shajahan mentioned and invited as post collaborator).
- Framing corrected the same day: this is independent research, and the repo and post now say so plainly. We also re-checked the published text for originality: prior work is paraphrased and credited, reported numbers are labelled as reported, and the experiments, code, and writing are our own.

## In progress — Week 3: v3 robustness

- Memory-augmented SASRec training (train on selected subsets) to remove the train/test input-distribution caveat.
- Seed sensitivity (3 seeds) and a longer-history dataset (MovieLens 20M / Amazon Books).
- Workshop draft (4 pages) around the ranker-dependence and efficiency findings.

## Next milestones

- Workshop draft (4 pages) once v3 robustness checks land.
- arXiv preprint after v3.
- Workshop submission in 2027.
