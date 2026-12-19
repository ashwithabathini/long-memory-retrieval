# Long Memory Paper — Week 1 Go/No-Go and Review Pack

Prepared 2026-12-18, before the v1 MovieLens results are read. The decision rules below are fixed now, on purpose, so the results get judged against criteria set in advance rather than explained after the fact. If you want a different bar, change it before we open the results table together.

Paper: *When Does Retrieved Memory Help? Budgeted Hybrid Memory for Long-History Personalization*
Authors: Ashwitha Bathini and Shajahan Mohammed (co-researchers)
Claim under test: under a fixed context budget, hybrid memory (recent block + retrieved long-term events) beats recency-only and retrieval-only memory, but the gain appears only above a history-length threshold and depends on drift, with MMR helping mainly in high-drift, long-history regimes.

v1 setup, as running: MovieLens 1M, positives are ratings >= 4, temporal leave-last-out, 5,084 users with at least 21 positives. Fixed ranker for every method (mean of top-3 cosine similarities to selected memory items, SVD item embeddings dim 64 built from training histories only, test targets excluded). Budgets: 20 / 50 / 100 / 200 events read. Methods: LastN, random, top-k retrieval, MMR at lambda 0.5 / 0.7 / 0.9, hybrid top-k, hybrid MMR, plus full history as a non-budget-matched reference. Metrics: Recall@10, NDCG@10, MRR@10, events read. Strata: history-length band, genre-drift tertile, time gap to target. Headline test: paired bootstrap 95% CI over users for hybrid_topk minus LastN at budget 50.

---

## 1. Decision rules (fixed before results)

Primary metric: **Recall@10**. Primary comparison: **hybrid_topk vs LastN at budget 50**, with budget 100 as the supporting comparison. Everything else is secondary or exploratory, and the paper will say so.

### GO — proceed to Week 3-4 as planned (SASRec-style ranker + Amazon Reviews replication)
All three hold:
1. hybrid_topk beats LastN at budget 50, and the paired bootstrap 95% CI for the difference excludes 0.
2. The direction is the same at budget 100 (hybrid_topk >= LastN; CI may include 0 there).
3. The gain is concentrated where the claim predicts: the long-history band shows a larger hybrid-minus-LastN gap than the short-history band.

What GO means: the allocation claim survives a fixed simple ranker on real data. Next spend goes to a stronger ranker and a second dataset, which is exactly what a workshop reviewer will ask for.

### CONDITIONAL GO — proceed, but narrow the claim
Any of these patterns:
- Hybrid beats LastN overall but the CI at budget 50 includes 0, while the long-history band alone shows a clear positive gap. Narrowed claim: hybrid memory helps long-history users; recency is enough below the threshold. That is still a publishable, useful result, and it matches BehaveRec's threshold framing.
- Top-k retrieval alone matches or beats hybrid. Narrowed claim: retrieval is doing the work and the recent block adds little with this ranker. The paper then tests whether a learned ranker changes that, instead of claiming hybrid superiority now.
- MMR beats top-k only in the high-drift tertile at small budgets (20 or 50), not overall. Keep MMR as a regime finding, not a headline.

### REFRAME — do not abandon, change the question before spending more
Any of these patterns:
- LastN matches or beats every retrieval method at every budget, in every stratum. With a similarity ranker this can happen because the ranker itself is recency-friendly. Honest reframe: "retrieved memory does not help a memory-based ranker; the benefit, if any, needs a learned sequence ranker." The next experiment (SASRec-style ranker fed by each memory method) becomes the decisive test, and v1 becomes the negative-control section of the paper rather than the headline.
- Random selection matches top-k retrieval. That would mean selection quality is not what drives any gain, and the retrieval query or embeddings need work before any claim is made. Fix the query/embeddings first, rerun, and only then judge.
- Full history beats everything by a wide margin at all budgets. Then the budget story is weak on MovieLens (histories are short enough that reading everything is cheap), and Amazon Reviews with longer histories becomes the primary dataset sooner.

### Hard stops (any one pauses the paper until fixed)
- Any sign of leakage: test target influencing embeddings, query, or selection. The v1 design excludes targets from embedding training; Shajahan's review (Section 3) verifies this in code, not just in the README.
- Results that change materially when the seed changes. v1 uses seed 20261218; a seed-sensitivity check is part of the Week 2 list before any number goes into a draft.
- A stratum with too few users to support its claim. Small-stratum results get reported as exploratory with counts shown, never as headline findings.

### Effect-size honesty
Recall@10 with a simple similarity ranker on MovieLens 1M will be modest in absolute terms. That is expected and fine: the paper's contribution is the *comparison at matched budgets with a fixed ranker*, not a leaderboard number. Any absolute gain under roughly half a point of Recall@10 will be described as small even if statistically clear, and the efficiency framing (quality per event read, distance to full-history quality) will carry equal weight in the write-up.

---

## 2. How we will read the results table together (15 minutes)

1. Main table first: Recall@10 by method x budget. Check the primary comparison and its CI before looking at anything else.
2. Efficiency read: hybrid at 100 vs full history. How much quality is kept while reading how many fewer events?
3. Regime reads, in this order: history-length bands (threshold test), drift tertiles (MMR test), time-gap strata (seasonality proxy).
4. Sanity checks: random baseline behaves like a floor; LastN improves or holds as budget grows; no method wins by reading more events than its budget (events-read column must match the budget).
5. Then, and only then, apply Section 1 and name the outcome GO, CONDITIONAL GO, or REFRAME in one sentence. That sentence goes at the top of the Week 2 plan.

Questions the v1 table cannot answer, so we will not ask it to: whether a learned ranker changes the ranking of methods; whether Amazon-scale histories behave the same; whether learned retrievers (AutoMR/RaSeRec style) beat training-free retrieval. Those are Weeks 3-8, listed in the outline already.

---

## 3. Shajahan's co-researcher checklist

Shajahan Mohammed is co-researcher and co-author on this paper alongside Ashwitha: research direction, experimental design, analysis, and writing, plus engineering review and validation (code and architecture review, tests and reproducibility checks, results validation before anything is published). Paste-ready list for him:

- [ ] Fresh clone / fresh copy of the paper project, install requirements, run the 7 unit tests. Confirm 7/7 pass without local state.
- [ ] Rerun `python3 src/run_v1.py` end to end. Confirm the headline numbers reproduce exactly (same seed), and note runtime and machine.
- [ ] Leakage check in code: confirm the test target item is excluded from SVD embedding training, and that the retrieval query uses only history events, never the target.
- [ ] Budget check: confirm every method's events-read count equals its stated budget, and hybrid splits are exactly half recent / half retrieved at each budget.
- [ ] Ranking check: confirm candidates exclude the user's history items, ranking is over the full item set (not a sampled candidate pool), and Recall@10/NDCG@10/MRR@10 match a hand-checked example for one user.
- [ ] Bootstrap check: confirm resampling is paired by user (same users resampled for both methods), 1,000 resamples, seed fixed.
- [ ] Strata check: confirm history bands, drift tertiles, and time-gap strata are computed from history only, and per-stratum user counts are printed with the tables.
- [ ] Write-up check: every number in any draft matches `results/v1_summary.json` or the CSVs; synthetic Meta rebuild numbers are never presented as paper evidence; limits section matches what v1 actually did.
- [ ] Sign-off line for the repo: "Engineering review and validation: Shajahan Mohammed — code and architecture review, tests and reproducibility checks. v1 run reproduced on [date]."

Two gaps I already see for his list: there is no test yet for the bootstrap pairing or for candidate exclusion in ranking. Adding those two tests is a good first task for him, and it strengthens the repo for PhD applications too.

---

## 4. Week 2-4 plan (runs the same under GO or CONDITIONAL GO)

Week 2: seed-sensitivity reruns (3 seeds), hybrid split-ratio sweep (25/75, 50/50, 75/25), query-size check (recent 3 / 5 / 10), per-stratum counts added to every table. Draft the Method and Experiments sections from the outline while numbers settle.
Week 3: SASRec-style ranker fed by each memory method, same budgets and strata. This is the reviewer-proofing step: it shows whether the allocation finding survives a learned ranker.
Week 4: Amazon Reviews replication (sequential split, same protocol), first full results tables for the 4-page workshop draft, literature matrix v2 (resolve the flagged uncertainties: MMR original scores, SIM offline numbers, HORIZON drop figures, RaSeRec gains, PerSRec table values, and venue checks for the 2026 preprints).

Under REFRAME, Week 3 moves up to Week 2 and the Amazon replication waits until the ranker question is settled.

---

## 5. Professor fit starter list (verify before any contact)

Drawn from the literature matrix so every name connects to a paper already in your related work. US PhD labs first, since your current plan is a US Fall 2028 cycle. Affiliations and whether a lab is taking students change yearly, so treat this as a reading list to verify in Months 1-3, not a contact list yet. No outreach until the workshop draft exists; the roadmap's Month 4-6 timing stands.

- **Julian McAuley, UC San Diego** — SASRec's senior author; sequential recommendation and large-scale personalization. Your fixed-ranker allocation study speaks directly to his line of work. Read first: SASRec, then his recent LLM-for-recommendation work.
- **Kai-Wei Chang, UCLA** — LongMemEval co-author; long-term memory evaluation for LLMs. Your regime analysis (when retrieved memory helps, when it does not) is the recommender-side counterpart to LongMemEval's findings. Read first: LongMemEval.
- **Mohit Bansal, UNC Chapel Hill** — LoCoMo co-author; long-context conversational memory. Useful if your statement leans toward LLM memory labs. Read first: LoCoMo.
- **Yongfeng Zhang, Rutgers** — A-Mem co-author; memory systems for LLM agents and recommendation. Bridges your Long Memory paper and your agent work in one lab. Read first: A-Mem.
- **Joseph Gonzalez and Ion Stoica, UC Berkeley** — MemGPT co-authors; systems for LLM memory and serving. A systems-leaning fit if the efficiency angle (quality per event read) becomes central. Read first: MemGPT.
- **Wang-Cheng Kang** — SASRec first author, now in industry research; not a PhD advisor target, but his later work on generative recommendation is worth tracking for related work.
- **Amit Sharma, Microsoft Research** — HORIZON co-author; long-horizon user modeling benchmarks. Industry lab, so treat as a collaborator/letter-adjacent contact later, not an advisor. Read first: HORIZON.
- **Fuli Feng (USTC) and Weinan Zhang (Shanghai Jiao Tong)** — AutoMR and RecMem/ReLLa lines. Strongest technical competitors to your claim; outside the US cycle, so they anchor your related work and reviewer-proofing rather than your application list. Read first: AutoMR, RecMem.

For each name, the Month 1-3 task is the same: confirm current lab and recent papers, note the one result of yours that would interest them, and record it in the goal workspace. Fifteen to twenty verified names is the target before any email is drafted.

---

## 6. Verdict against these criteria (applied 2026-12-18, after v1 finished)

The criteria above were fixed at 11:35 AM CT while the v1 run was still executing; results were read after the run completed at about 11:41 AM CT. Judged against Section 1:

**GO on the primary comparison, with the claim narrowed (CONDITIONAL GO pattern also triggered).**

1. hybrid_topk beats LastN at B50 with CI excluding 0: **yes**, +1.10pp, 95% CI [0.69, 1.51], n=5,084.
2. Same direction at B100: **yes**, +0.33pp [0.12, 0.59].
3. Gain concentrated in long-history bands: **yes**. B50 hybrid-minus-LastN by band: 20-49 events 0.00pp (budget covers history), 50-99 +1.05pp, 100-199 +2.23pp, 200+ +2.05pp.

Conditional narrowing triggered: top-k and MMR retrieval alone beat hybrid (MMR 0.5 minus hybrid_topk at B50: +1.36pp [0.92, 1.81]). Per Section 1, the narrowed claim stands: retrieval selection is doing the work; the forced recent block adds little with this ranker and recent-based query. MMR's edge over top-k is overall, not only high-drift, so MMR is a headline finding with a regime caveat (edge largest for low-drift users), to be probed in v2.

No hard stops triggered: no leakage found in design (targets excluded from embedding training; Shajahan's code check still to run), random baseline behaves as a floor (0.0504 at B20 rising to 0.0581 at B200), full history does not dominate (0.0576). Seed-sensitivity reruns remain Week 2 work before any draft numbers are final. Small-stratum results (time gap over 180 days, n=73) are reported as exploratory only.

Outcome sentence for Week 2: **GO to Week 3-4 as planned (SASRec-style ranker + Amazon Reviews replication), with the paper's claim narrowed to diversity-aware retrieval allocation and the hybrid recent block demoted to an ablation.**

The two test gaps named in Section 3 (bootstrap pairing, candidate exclusion) were added on 2026-12-18; the suite is now 7/7 tests passing.

## 7. What v1 will not claim, whatever the table shows

- No production or Meta-scale claims. Meta's 1% CTR / 1.2% conversion lifts are Meta's A/B results, cited as motivation only.
- No claim that MMR is generally better than top-k. At most: better in a named regime, at named budgets, on named data.
- No cross-dataset generality until Amazon Reviews is run.
- No "state of the art" language. The contribution is a controlled allocation study with a fixed ranker, open code, and regime guidance.
- Synthetic rebuild numbers (AUC 0.7416 vs 0.7587) stay labelled synthetic and out of the paper's evidence tables.
