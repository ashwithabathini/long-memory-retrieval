# Literature Matrix v1 — Long Memory First Paper

**Paper:** *When Does Retrieved Memory Help? Budgeted Hybrid Memory for Long-History Personalization*
**Authors:** Ashwitha Bathini and Shajahan Mohammed (co-researchers)
**Prepared:** 2026-12-18
**Claim under test:** Under a fixed context budget, hybrid recent + retrieved memory beats recency-only and retrieval-only memory above a history-length threshold, with MMR-style selection helping mainly in high-drift / seasonal regimes.
**Synthetic rebuild that motivates the claim (labelled synthetic, not paper evidence):** retrieval AUC 0.7416 reading 200 events vs full history 0.7587 reading 2,000 at H=2000; MMR vs top-k regime-dependent; a recent block beside retrieved context mattered more than the MMR lambda.

**Verification rule used in this matrix:** Every headline number below was read on an original source (arXiv HTML/PDF, ACL Anthology, NeurIPS proceedings, CMU-hosted PDF, or the official Meta Engineering post) unless the field explicitly says **not verified**. Production numbers reported by companies (Meta, Alibaba) are reported as their numbers, not independently reproduced. arXiv-only 2026 papers are labelled as preprints even when a venue acceptance is stated on the arXiv page.

---

## 1. Meta Long Memory Search Modeling (industry system post)

- **Full title:** Meta Long Memory Search Modeling: How Meta Is Scaling Extended History Context for Ads Recommendation Modeling
- **Authors:** Xiaoyu Chen, Ruichen Wang, Xiao Yang, Pan Chen, Matt Iannone, Min Yun
- **Year / venue:** 2026, Engineering at Meta blog post, Dec 4, 2026 (not peer-reviewed)
- **Problem:** Ads rankers using LastN (last N events/days) discard older signals such as seasonal shopping and slow consideration cycles, while feeding full histories costs linearly to quadratically and rolling-window training causes catastrophic forgetting.
- **Method:** Treats history scaling as retrieval, mirroring RAG: ad request as query, engagement history chunked by time/topic/source as index, learned retrieval scoring, MMR to balance relevance with diversity, retrieved units augment the ranker as embeddings, training examples, or sequence events. Infrastructure: weekly time chunking, quantized representations, vector-index nearest-neighbor search, asynchronous index preparation.
- **Dataset / benchmark:** Meta production ads ranking (Facebook Feed and Reels). No public dataset.
- **Headline result as reported:** 1% CTR lift on Facebook Feed and Reels, 1.2% conversion-rate lift, 5–10x more compute-efficient / better modeling ROI than linear history scaling, deployed in production since 2025, with minimal end-to-end serving overhead. These are Meta's production numbers, not independently verified.
- **Limitation / gap:** No public data, no matched-budget ablation of LastN vs retrieval vs hybrid, no stratification by history length or drift, and no public MMR-lambda analysis. The post states MMR is used but does not show when MMR beats top-k.
- **How Ashwitha's paper differs / builds on it:** This is the direct inspiration and the system her rebuild reproduced in miniature. Her paper turns Meta's production claim into a public, falsifiable study: matched event budgets, LastN vs top-k vs MMR vs hybrid recent+retrieved, stratified by history length and drift/seasonality, on public data. Meta shows selective long history can pay at scale; her paper asks *when* it pays and *which selection rule* pays under a fixed budget.

## 2. SASRec

- **Full title:** Self-Attentive Sequential Recommendation
- **Authors:** Wang-Cheng Kang, Julian McAuley
- **Year / venue:** 2018, ICDM 2018 (arXiv:1808.09781)
- **Problem:** Markov-chain models use only the last action(s); RNNs can capture longer semantics but need dense data and are slower. Sequential recommendation needs a model that captures long-term semantics while basing predictions on relatively few relevant actions.
- **Method:** Causal self-attention over item embeddings plus positional embeddings; at each step the model attends to relevant past items to predict the next item. Default: 2 self-attention blocks, shared item embeddings, max length 50 (200 for ML-1M).
- **Dataset / benchmark:** Amazon Beauty (52,024 users, 57,289 items, avg 7.6 actions/user), Amazon Games (31,013 users, avg 9.3), Steam (334,730 users, avg 11.0), MovieLens-1M (6,040 users, avg 163.5). Leave-last-out style split, 100 sampled negatives.
- **Headline result as reported:** Best on all four datasets on Hit@10 and NDCG@10; average gains of 6.9% Hit Rate and 9.6% NDCG over the strongest baseline. Examples: Beauty Hit@10 0.4854 / NDCG@10 0.3219; ML-1M Hit@10 0.8245 / NDCG@10 0.5905. Order-of-magnitude faster per epoch than CNN/RNN baselines.
- **Limitation / gap:** Input is truncated to the most recent n actions, so "long-term" means attention inside a bounded recent window. Attention cost is O(n^2 d). No retrieval from beyond the window, no budget-matched comparison of recency vs retrieval, and sampled-negative evaluation is now known to be a weaker protocol than full ranking.
- **How Ashwitha's paper differs / builds on it:** SASRec is the natural ranker backbone and the strongest simple baseline family for her study. Her contribution is orthogonal: she holds the ranker fixed and varies *which* history the ranker is allowed to read under a budget, including history older than any fixed recent window. A SASRec-style model fed hybrid memory vs the same model fed LastN is a clean Week 3–4 upgrade.

## 3. BERT4Rec

- **Full title:** BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer
- **Authors:** Fei Sun, Jun Liu, Jian Wu, Changhua Pei, Xiao Lin, Wenwu Ou, Peng Jiang
- **Year / venue:** 2019, CIKM 2019 (arXiv:1904.06690)
- **Problem:** Left-to-right sequential models restrict each item's representation to past context and assume rigidly ordered behavior sequences.
- **Method:** Deep bidirectional Transformer trained with a Cloze (masked-item) objective: randomly mask items and predict them from both left and right context; at test time append [mask] at the end and rank from its hidden vector. Max length N=50 for Beauty/Steam, N=200 for ML-1m/ML-20m.
- **Dataset / benchmark:** Beauty, Steam, ML-1m, ML-20m.
- **Headline result as reported:** Best on all four datasets on all metrics; average improvements over the strongest baselines of 7.24% HR@10, 11.03% NDCG@10, and 11.46% MRR. Example: ML-20m HR@10 0.7473 vs SASRec 0.7136. Length analysis: Beauty prefers N=20, ML-1m prefers N=200; larger N does not consistently help because it adds noise as well as information.
- **Limitation / gap:** Still bounded by a fixed maximum sequence length with quadratic O(n^2 d) cost, and its own length ablation shows more history can hurt. Bidirectionality is about representation inside the window, not about selecting which distant history enters the window.
- **How Ashwitha's paper differs / builds on it:** BERT4Rec's N-ablation is early evidence for her framing: history length has an optimum that depends on the dataset's sequence-length regime. Her paper generalizes that observation from "how long a window" to "which events, selected how, at a fixed budget," and stratifies by user rather than only by dataset.

## 4. HSTU / Generative Recommenders

- **Full title:** Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations
- **Authors:** Jiaqi Zhai, Lucy Liao, Xing Liu, Yueming Wang, Rui Li, Xuan Cao, Leon Gao, Zhaojie Gong, Fangda Gu, Michael He, Yinghai Lu, Yu Shi
- **Year / venue:** 2024, ICML 2024 (arXiv:2402.17152)
- **Problem:** Industrial DLRMs with high-cardinality heterogeneous features fail to scale with compute, while recommendation data are non-stationary streaming sequences of tens of billions of daily actions.
- **Method:** Reformulates ranking and retrieval as sequential transduction (Generative Recommenders) with the HSTU encoder, a fused, simplified attention design for high-cardinality non-stationary vocabularies, plus M-FALCON training/inference algorithms.
- **Dataset / benchmark:** Synthetic data, public MovieLens and Amazon Reviews, and production deployment on a large internet platform.
- **Headline result as reported:** Up to 65.8% NDCG improvement over baselines on synthetic and public datasets; 5.3x–15.2x faster than FlashAttention2-based Transformers on 8,192-length sequences; 1.5-trillion-parameter model improving online A/B metrics by 12.4% (Meta-reported production result).
- **Limitation / gap:** Scaling the sequence model is the lever; the paper does not ask whether a small retrieved subset at a fixed budget can match a long raw sequence for identifiable user regimes, and trillion-parameter training is out of reach for independent replication.
- **How Ashwitha's paper differs / builds on it:** HSTU represents the "scale the model and the raw sequence" axis. Her paper studies the complementary "select the history" axis at fixed budget and modest compute, which is exactly the axis Meta's Long Memory post argues is under-explored. HSTU-style backbones appear in RecMem and PerSRec below, so citing HSTU anchors her related-work scaling discussion.

## 5. MMR

- **Full title:** The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries
- **Authors:** Jaime Carbonell, Jade Goldstein
- **Year / venue:** 1998, SIGIR 1998 (pages 335–336)
- **Problem:** Pure relevance ranking fills top positions with near-duplicate documents, wasting the user's limited attention and the summarizer's limited space.
- **Method:** Maximal Marginal Relevance: greedily select the document maximizing lambda * Sim(document, query) − (1 − lambda) * max Sim(document, already-selected documents). Lambda=1 recovers relevance ranking; lambda=0 gives maximal diversity.
- **Dataset / benchmark:** Text retrieval and summarization evaluations (TIPSTER-era ad-hoc retrieval and single-/multi-document summarization, plus a small user pilot). Exact benchmark scores: **not verified** from the original PDF in this pass beyond the qualitative findings below.
- **Headline result as reported:** Preliminary results indicate benefits for MMR diversity ranking in document retrieval and single-document summarization, with the clearest advantage in non-redundant multi-document summaries. In the user pilot described in the paper, 80% of users chose the MMR method. The paper also reports no significant statistical difference between some lambda settings (lambda=1, 0.7, 0.3) on one measure, which is itself evidence that lambda effects are regime-dependent.
- **Limitation / gap:** MMR was designed for document lists, not user histories. It has no notion of recency, temporal drift, seasonality, or a protected recent block, and lambda is usually set by hand.
- **How Ashwitha's paper differs / builds on it:** She imports MMR into history selection and tests the question MMR's own paper leaves open: for which users does diversity selection actually beat relevance-only top-k? Her synthetic rebuild found MMR wins only in some regimes and that a hybrid recent block mattered more than lambda; the paper tests that on real histories with drift/seasonality strata.

## 6. RAG

- **Full title:** Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
- **Authors:** Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, Douwe Kiela
- **Year / venue:** 2020, NeurIPS 2020 (arXiv:2005.11401)
- **Problem:** Parametric language models store knowledge in weights but cannot easily access, update, or show provenance for it, lagging on knowledge-intensive tasks.
- **Method:** Combines a pre-trained seq2seq generator (BART, parametric memory) with a dense vector index of Wikipedia accessed by a DPR retriever (non-parametric memory), fine-tuned end-to-end by marginalizing over top-k retrieved passages (RAG-Sequence and RAG-Token variants).
- **Dataset / benchmark:** Open-domain QA (Natural Questions, TriviaQA, WebQuestions, CuratedTrec), MS-MARCO generation, Jeopardy question generation, FEVER fact verification. Non-parametric memory: December 2018 Wikipedia dump split into 21M 100-word chunks.
- **Headline result as reported:** State of the art on three open-domain QA tasks at the time. RAG-Sequence exact match: Natural Questions 44.5, TriviaQA 56.8 / 68.0 (two splits), WebQuestions 45.2, CuratedTrec 52.2. FEVER within 4.3% of state-of-the-art pipeline models that use strong retrieval supervision. Generation judged more specific, diverse, and factual than BART.
- **Limitation / gap:** Retrieval is top-k by relevance to the input; there is no diversity selection, no recency structure, and no analysis of how much retrieved context is worth reading under a budget. The "memory" is a static external corpus, not a person's evolving history.
- **How Ashwitha's paper differs / builds on it:** RAG supplies the conceptual template Meta explicitly adapts: query, index, retrieval, augmentation. Her paper asks the RAG question RAG does not: when the corpus is one user's long history and the budget is fixed, how should selection trade off relevance, diversity, and recency?

## 7. SIM (Search-based Interest Model)

- **Full title:** Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction
- **Authors:** Pi Qi, Xiaoqiang Zhu, Guorui Zhou, Yujing Zhang, Zhe Wang, Lejian Ren, Ying Fan, Kun Gai
- **Year / venue:** 2020, CIKM 2020 (arXiv:2006.05639)
- **Problem:** Lifelong behavior sequences (tens of thousands of events) cannot be fed whole to CTR models; prior industrial solutions such as MIMN scaled to about 1,000-length sequences.
- **Method:** Two cascaded search units: a General Search Unit retrieves a candidate-relevant subsequence (Sub user Behavior Sequence) from arbitrary-length history, then an Exact Search Unit models the precise candidate-to-subsequence relationship with attention.
- **Dataset / benchmark:** Alibaba industrial display-advertising data and deployment; public offline details are limited in the sources read here, so offline benchmark numbers are **not verified** in this pass.
- **Headline result as reported:** Deployed in Alibaba display advertising since 2019 with 7.1% CTR lift and 4.4% RPM lift (company-reported); models behavior sequences up to length 54,000, described as pushing the state of the art to 54x the prior length.
- **Limitation / gap:** Retrieval is candidate-conditioned relevance search for CTR; it does not compare diversity selection (MMR) against top-k, does not protect a recent block, and does not stratify gains by history length or drift on public data.
- **How Ashwitha's paper differs / builds on it:** SIM is the closest industrial ancestor of "search the lifelong history, then model the subset," and ReLLa/AutoMR cite it as the traditional-model reference. Her paper differs by making selection itself the object of study at matched budgets on public data, rather than proposing one production search architecture.

## 8. LongMemEval

- **Full title:** LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory
- **Authors:** Di Wu, Hongwei Wang, Wenhao Yu, Yuwei Zhang, Kai-Wei Chang, Dong Yu
- **Year / venue:** 2025, ICLR 2025 (arXiv:2410.10813)
- **Problem:** Memory in chat assistants is usually tested one session at a time. This benchmark asks a harder question: can an assistant still use what it learned after many sessions have piled up?
- **Method:** The authors wrote 500 questions and buried each answer inside long, generated user-assistant conversations that can be stretched to different lengths. Every question targets one of five skills: pulling out a stated fact, reasoning across sessions, handling time, noticing when facts change, and knowing when to abstain. They also split memory design into indexing, retrieval, and reading stages, and test design choices at each stage, such as breaking histories into sessions, expanding keys with facts, and expanding queries with time cues.
- **Dataset / benchmark:** LongMemEval_S at approximately 115k tokens per problem; LongMemEval_M with 500 sessions at approximately 1.5M tokens. Oracle setting uses only evidence sessions.
- **Headline result as reported:** Long-context LLMs show a 30%–60% performance drop on LongMemEval_S versus oracle; state-of-the-art commercial systems achieved only 30%–70% accuracy in a much simpler setting. Example from the paper's table: GPT-4o oracle 0.870 vs LongMemEval_S 0.606 (30.3% drop).
- **Limitation / gap:** It evaluates assistant memory QA, not recommendation. It shows long context alone degrades, but it does not study budgeted selection rules (top-k vs MMR vs hybrid recent+retrieved) as the independent variable, nor history-length thresholds for when memory helps.
- **How Ashwitha's paper differs / builds on it:** LongMemEval is her planned secondary validation: if hybrid memory wins on recommendation data, testing whether the same selection pattern holds for assistant memory QA (accuracy by question type vs tokens read) bridges recsys and LLM-memory research. It also supplies the indexing/retrieval/reading vocabulary for her method section.

## 9. LoCoMo

- **Full title:** Evaluating Very Long-Term Conversational Memory of LLM Agents
- **Authors:** Adyasha Maharana, Dong-Ho Lee, Sergey Tulyakov, Mohit Bansal, Francesco Barbieri, Yuwei Fang
- **Year / venue:** 2024, ACL 2024 Long Papers, pages 13851–13870 (arXiv:2402.17753)
- **Problem:** Long-term dialogue evaluation previously spanned at most about five chat sessions, too short to test memory over months-long interactions.
- **Method:** Machine-human pipeline generating very long dialogues grounded in personas and temporal event graphs, verified by human annotators. Benchmark tasks: question answering, event summarization, and multi-modal dialogue generation.
- **Dataset / benchmark:** LoCoMo. The ACL version reports 10 very long conversations averaging about 600 turns and 16K tokens over up to 32 sessions (the arXiv v1 reports 50 dialogues averaging 300 turns and 9K tokens over up to 35 sessions; the version difference is noted here so the paper cites the ACL version consistently).
- **Headline result as reported:** Long-context LLMs and RAG improve QA memory by 12–20% over baselines but still lag human performance by 36% overall and by 41% on temporal reasoning (ACL version).
- **Limitation / gap:** Conversational QA over generated dialogues; retrieval is a baseline strategy, not a studied selection policy, and there is no budget-matched hybrid recent+retrieved comparison or drift stratification.
- **How Ashwitha's paper differs / builds on it:** LoCoMo is the benchmark Mem0, Zep, and A-Mem report on, so it anchors the LLM-memory side of her related work. Her primary contribution stays in recommendation histories; LoCoMo/LongMemEval-style QA is supporting evidence that "more context" is not the same as "well-selected memory."

## 10. BehaveRec

- **Full title:** BehaveRec: When Does Long-Term Behavioral History Help Sequential Recommendation? A Study with Session, History, and Community Signals
- **Authors:** Aysenur Inan, Reza Yousefi Maragheh, Jayesh Uddhav Kudase, Selene Xu, Kaushiki Nag, Jianpeng Xu, Sushant Kumar
- **Year / venue:** 2026, arXiv preprint (arXiv:2610.36239, submitted Oct 26, 2026); venue acceptance **not verified** on the arXiv page read here
- **Problem:** Sequential models predict from recent session interactions, limiting personalization when short-term signals are weak; longer history and community signals are often assumed to help universally.
- **Method:** Three-signal framework: causal session transformer, bidirectional User History Encoder over a 90-day window, and GraphSAGE over a user-user graph built from behavioral embedding similarity, blended per user by a learned gate.
- **Dataset / benchmark:** Industrial dataset of 137M sequences from 12.6M users, plus three public datasets spanning history-rich (MovieLens) to history-sparse (Amazon) regimes. Headline results are for category-level intent prediction.
- **Headline result as reported:** +3.2% R@5 over SASRec on the industrial dataset (larger-capacity SASRec still trails by 2.5%). Dose-response by history length: advantage negligible below roughly 10 interactions, growing monotonically to +0.017 R@5 for users with 101+ events. Derived deployment rule: roughly 20 interactions per user. Model size 5.67M parameters, trains on a single GPU in under two days. A preliminary single-run item-level check is directionally mixed and scoped by the authors as an open question.
- **Limitation / gap:** It studies *whether* long-term signals help, using a gated multi-signal architecture, not *which selection rule* should choose history under a fixed event budget. Headline claims are category-level; item-level results are explicitly preliminary. No MMR/top-k/hybrid selection comparison.
- **How Ashwitha's paper differs / builds on it:** This is the closest competitor in framing ("when does long history help?") and the strongest external support for her threshold hypothesis. Her differentiator: she isolates memory *selection* at matched budgets (LastN vs top-k vs MMR vs hybrid) with a fixed ranker, and stratifies by drift/seasonality as well as history length. BehaveRec's threshold is about adding signals; hers is about allocating a fixed budget.

## 11. HORIZON

- **Full title:** HORIZON: A Benchmark for In-the-wild User Behaviour Modeling
- **Authors:** Arnav Goel, Pranjal A Chitale, Bhawna Paliwal, Bishal Santra, Amit Sharma
- **Year / venue:** 2026, Findings of ACL 2026, pages 30060–30078 (arXiv:2604.17259)
- **Problem:** User-modeling benchmarks focus on short sessions and single-domain next-item prediction, hindering robust, generalizable user models over long, cross-domain histories.
- **Method:** Reformulates user modeling on three axes (dataset, task, evaluation): unified cross-domain histories from Amazon Reviews 2023, a global temporal cutoff with four-quadrant evaluation (seen/unseen users x temporally aligned/extrapolation), plus LLM-based query-rewriting retrieval and long-horizon generation tasks.
- **Dataset / benchmark:** 54.51M users, 34.52M items, 485.89M interactions, average user history length 9.07, cross-domain with timestamps, open-source.
- **Headline result as reported:** The benchmark exposes large generalization gaps under temporal extrapolation and unseen-user evaluation relative to in-distribution evaluation. Specific Recall@100 drop figures seen in secondary summaries (roughly 40–46% in-distribution to 11–17% under temporal extrapolation) are **not verified** from the ACL paper text read in this pass and should be re-checked in the PDF tables before citing.
- **Limitation / gap:** A benchmark, not a memory-selection method. Average history length is short (9.07), e-commerce English data only, and experiments use subsets for compute reasons, per secondary summaries of the paper's limitations.
- **How Ashwitha's paper differs / builds on it:** HORIZON justifies evaluating memory methods under temporal extrapolation and by history-length strata rather than only random in-distribution splits. Her paper can adopt HORIZON-style temporal evaluation discipline on a tractable subset while studying selection rules HORIZON does not compare.

## 12. RecMem

- **Full title:** RecMem: Recurrent Memory Compression for Long-Sequence Generative Recommendation
- **Authors:** Haoyi Hu, Gaoyang Guo, Yunjia Xi, Wen Chen, Weiwen Liu, Jian Wu, Yuning Jiang, Weinan Zhang
- **Year / venue:** 2026, NeurIPS 2026 accepted per arXiv page (arXiv:2611.17921)
- **Problem:** Generative recommenders benefit from long histories, but processing cost grows with history length; memory mechanisms should keep context bounded without losing predictive signal or stability as histories grow.
- **Method:** Recurrent memory compression guided by space invariance, semantic fidelity, and lifelong evolvability: historical segments update 16 fixed memory slots via slot-wise forget-gated updates in a bifurcated encoder-decoder; the decoder reads memory slots plus 200 recent items (216-token context). Stream-consistency training aligns sequential and packed processing, with a history-length-independent stability bound under stated assumptions.
- **Dataset / benchmark:** MerRec, standard protocol evaluating prediction positions 1,200–1,999, plus an extended long-history analysis to 10,000 interactions on a 6,442-user cohort.
- **Headline result as reported:** With a 216-token decoder context vs 1,200 tokens for HSTU-1200, RecMem retains 87.9% of HSTU-1200's Recall@10 and 97.0% of its Recall@200 (42.36% vs 48.18% Recall@10; 72.20% vs 74.44% Recall@200). It outperforms PHSTU and the evaluated recent-only and retrieval baselines, including a retrieval control (Ret-HSTU-16) that prepends 16 retrieved items to the recent 200 at the same 216-token context. On anchors whose target last occurred in the oldest 20% of the prefix, RecMem-Stream improves Recall@10 over recent-only by 1.188 percentage points (95% user-clustered bootstrap interval [1.133, 1.241]).
- **Limitation / gap:** Compression into learned slots is opaque compared with explicit retrieval: it does not identify which past events matter, does not compare selection rules (top-k vs MMR vs hybrid splits), and is evaluated on one benchmark family with an HSTU backbone at a scale beyond a first-paper compute budget.
- **How Ashwitha's paper differs / builds on it:** RecMem is the strongest 2026 competitor on the "bounded context" claim and even includes a matched-context retrieval control. Her differentiator is interpretability and regime analysis: explicit event selection, budget sweeps, MMR-vs-top-k, hybrid split ratios, and drift/seasonality strata that explain *which* history helps *whom*. RecMem asks how to compress; she asks what to select.

## 13. ReLLa

- **Full title:** ReLLa: Retrieval-enhanced Large Language Models for Lifelong Sequential Behavior Comprehension in Recommendation
- **Authors:** Jianghao Lin, Rong Shan, Chenxu Zhu, Kounianhua Du, Bo Chen, Shigang Quan, Ruiming Tang, Yong Yu, Weinan Zhang
- **Year / venue:** 2024, WWW 2024 (arXiv:2308.11131)
- **Problem:** "Lifelong sequential behavior incomprehension": LLMs fail to extract useful information from long behavior sequences even far below their context limits. On MovieLens-1M, Vicuna-13B peaks at K=15 behaviors and declines for larger K, while SIM keeps improving.
- **Method:** Semantic User Behavior Retrieval (SUBR) replaces recent-K behaviors with semantically relevant-K behaviors for zero-shot recommendation; Retrieval-enhanced Instruction Tuning (ReiT) mixes original and retrieval-enhanced samples for few-shot tuning.
- **Dataset / benchmark:** BookCrossing, MovieLens-1M, MovieLens-25M; CTR-style AUC evaluation.
- **Headline result as reported:** With less than 10% of training samples, few-shot ReLLa outperforms full-data traditional CTR models including SIM: AUC 0.7575 vs SIM 0.7541 (BookCrossing), 0.8033 vs 0.7992 (MovieLens-1M), 0.8477 vs 0.8344 (MovieLens-25M). Zero-shot results are mixed on MovieLens-25M AUC (Vicuna-13B 0.7503 vs SUBR ReLLa 0.7324) though log loss and accuracy improve.
- **Limitation / gap:** Retrieval is semantic relevance to the target item, which is unavailable in generative recommendation and does not test diversity selection or a protected recent block. The finding that longer context hurts LLMs is shown, but the budget-allocation question (recent vs retrieved split) is not isolated.
- **How Ashwitha's paper differs / builds on it:** ReLLa's "relevant-K beats recent-K" is the LLM-side analogue of her claim, and its K-curve (performance peaks then declines) supports her threshold framing. She differs by comparing relevant-K (top-k), diverse-K (MMR), recent-K (LastN), and hybrid-K at the same K with a non-LLM ranker, so selection effects are not confounded with LLM comprehension limits.

## 14. AutoMR

- **Full title:** Leveraging Memory Retrieval to Enhance LLM-based Generative Recommendation
- **Authors:** Chengbing Wang, Yang Zhang, Fengbin Zhu, Jizhi Zhang, Tianhao Shi, Fuli Feng
- **Year / venue:** 2025, WWW Companion 2025 (arXiv:2412.17593)
- **Problem:** LLM generative recommenders are limited by context windows to recent interactions, neglecting long-term interests; manual retrieval design is hard because there is no candidate item to query with.
- **Method:** Automatic Memory-Retrieval: store LLM-encoded long histories in external memory, annotate each memory element by how much including it reduces the perplexity of the ground-truth item, and train an MLP retriever (KL loss to the annotations) to select useful memory for the generator. Short-term context is the most recent 10 behaviors; the rest is long-term memory.
- **Dataset / benchmark:** Amazon Book and Amazon Movie (2017 slice; first 10 months train, remaining split validation/test; max sequence length 100, sequences shorter than 20 filtered out). Full-ranking Recall and NDCG.
- **Headline result as reported:** Best on both datasets. Book: Recall@1 0.0291, Recall@5 0.0379, NDCG@5 0.0338 (vs BIGRec 0.0281 / 0.0360 / 0.0323). Movie: Recall@1 0.0601, Recall@5 0.0638, NDCG@5 0.0621 (vs BIGRec 0.0575 / 0.0616 / 0.0597). Beats random retrieval; case analysis shows retrieved memories include distant-past interactions.
- **Limitation / gap:** The retriever learns utility from ground-truth perplexity annotations, which is a training-time oracle signal; the paper does not compare simple selection rules at matched budgets, does not sweep the recent/retrieved split, and does not stratify by drift or seasonality. Gains over BIGRec are small in absolute terms.
- **How Ashwitha's paper differs / builds on it:** AutoMR already uses a hybrid structure (recent 10 + retrieved memory), which validates her architecture choice, but it treats the split as fixed and the retriever as learned. Her paper studies the split and the selection rule themselves, including whether a simple hybrid with MMR can match a learned retriever in identifiable regimes, which is a cheaper and more interpretable claim.

## 15. RaSeRec

- **Full title:** RaSeRec: Retrieval-Augmented Sequential Recommendation
- **Authors:** Xinping Zhao, Baotian Hu, Yan Zhong, Shouzheng Huang, Zihao Zheng, Meng Wang, Haofen Wang, Min Zhang
- **Year / venue:** 2024/2025, arXiv preprint (arXiv:2412.18378, v3 Feb 2025); peer-reviewed venue **not verified** in this pass
- **Problem:** Sequential recommenders suffer preference drift (models trained on past data cannot accommodate evolving preferences) and implicit memory (head patterns dominate parametric learning, long-tail patterns are hard to recall).
- **Method:** Dynamic memory bank with two-stage training: collaborative-based pre-training that learns to recommend and retrieve, then retrieval-augmented fine-tuning that learns to refine user representations with retrieved memories.
- **Dataset / benchmark:** Three Amazon datasets: Beauty, Sports, Clothing.
- **Headline result as reported:** Consistently beats SSL-augmented baselines across backbones. Example (BERT4Rec backbone, Beauty): HR@5 0.0534, HR@10 0.0787, NDCG@5 0.0344, NDCG@10 0.0426 vs DuoRec 0.0505 / 0.0759 / 0.0318 / 0.0400. Secondary summaries report average gains of about 4.58% HR@5 and 8.37% NDCG@5 over the strongest baselines; treat those averages as **not verified** until checked against the paper's Table 2 in full.
- **Limitation / gap:** Retrieval augments representations during training; it is not a test-time budgeted selection policy over a user's own long history, and drift is simulated rather than stratified by observed user drift/seasonality. Amazon Beauty/Sports/Clothing histories are short on average, limiting long-history conclusions.
- **How Ashwitha's paper differs / builds on it:** RaSeRec retrieves memories to fix drift and long-tail recall in model training. Her paper retrieves from the target user's own history at prediction time under an explicit event budget and measures when that helps by user regime, which is a different and more deployment-facing question.

## 16. MemGPT

- **Full title:** MemGPT: Towards LLMs as Operating Systems
- **Authors:** Charles Packer, Sarah Wooders, Kevin Lin, Vivian Fang, Shishir G. Patil, Ion Stoica, Joseph E. Gonzalez
- **Year / venue:** 2023, arXiv preprint (arXiv:2310.08560, revised Feb 2024); later presented at ICML 2024 per secondary sources, venue claim **not verified** from an official proceedings page in this pass
- **Problem:** Fixed context windows handicap LLMs on long documents and multi-session chat that require remembering, reflecting, and evolving over long-term interactions.
- **Method:** OS-inspired virtual context management: main context as RAM, external storage as disk, with function calls letting the LLM page data between tiers and manage control flow with interrupts.
- **Dataset / benchmark:** Multi-session chat (augmented Multi-Session Chat with a Deep Memory Retrieval task and conversation-opener task) and document analysis (retriever-reader QA over Wikipedia/Natural Questions, plus a nested key-value retrieval task).
- **Headline result as reported:** Deep Memory Retrieval accuracy: GPT-4 Turbo 35.3% fixed-context vs 93.4% with MemGPT; GPT-4 32.1% vs 92.5%; GPT-3.5 Turbo 38.7% vs 66.9%. Nested key-value: fixed-context GPT-4 falls to 0% by 3 nesting levels while MemGPT with GPT-4 maintains accuracy across tested depths.
- **Limitation / gap:** The agent decides paging through function calls, so selection quality depends on backbone instruction-following; there is no matched-budget comparison of selection policies and no analysis of recency vs relevance vs diversity trade-offs.
- **How Ashwitha's paper differs / builds on it:** MemGPT frames the budget problem (what fits in context) that her paper formalizes for personalization. She replaces agent-chosen paging with explicit, measurable selection policies and evaluates them at identical budgets, which MemGPT's system evaluation does not isolate.

## 17. Mem0

- **Full title:** Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory
- **Authors:** Prateek Chhikara, Dev Khant, Saket Aryan, Taranjeet Singh, Deshraj Yadav
- **Year / venue:** 2025, arXiv preprint (arXiv:2504.19413); ECAI 2025 acceptance claimed in secondary sources, **not verified** from an official proceedings page in this pass
- **Problem:** Production AI agents need scalable long-term memory that extracts, consolidates, and retrieves salient information from ongoing conversations without full-history prompting costs.
- **Method:** Memory-centric architecture that dynamically extracts and consolidates conversational facts into a vector store, with a graph-memory variant for relational structure; retrieval supplies relevant memories at response time.
- **Dataset / benchmark:** LoCoMo, compared against LoCoMo baselines, ReadAgent, MemoryBank, MemGPT, and A-Mem under GPT-4o-mini evaluation in the comparisons read here.
- **Headline result as reported:** 26% relative improvement in the LLM-as-a-Judge metric over OpenAI's memory baseline; graph variant about 2% higher overall than base Mem0; 91% lower p95 latency and over 90% token-cost saving versus full-context approaches (company-reported system numbers).
- **Limitation / gap:** A production system paper: memory quality is judged by LLM-as-a-Judge QA accuracy, selection is relevance-based fact retrieval, and there is no budget-matched study of recency vs relevance vs diversity or of user-history regimes. Numbers are self-reported.
- **How Ashwitha's paper differs / builds on it:** Mem0 shows industry demand for budgeted memory with latency and token-cost accounting, which supports her efficiency metrics (events read, cost per prediction). Her paper contributes the controlled selection science Mem0 does not: same budget, same ranker, different selection rules, stratified outcomes.

## 18. Zep

- **Full title:** Zep: A Temporal Knowledge Graph Architecture for Agent Memory
- **Authors:** Preston Rasmussen, Pavlo Paliychuk, Travis Beauvais, Jack Ryan, Daniel Chalef
- **Year / venue:** 2025, arXiv preprint (arXiv:2501.13956)
- **Problem:** Agent memory needs temporally aware synthesis of unstructured conversation and structured business data, including how facts change over time.
- **Method:** Graphiti, a temporally-aware knowledge graph engine that dynamically synthesizes conversational and structured data into episode, entity, and community tiers while maintaining historical relationships and validity periods; retrieval and reranking use BGE-m3 embeddings/reranker in the reported experiments.
- **Dataset / benchmark:** Deep Memory Retrieval (DMR, from MemGPT) and LongMemEval.
- **Headline result as reported:** DMR 94.8% vs MemGPT 93.4%; on LongMemEval, accuracy improvements of up to 18.5% with about 90% lower response latency versus baseline implementations (company-reported).
- **Limitation / gap:** Knowledge-graph memory answers "what is true and when," not "which past events should a ranker read under a budget." No selection-rule ablation, no drift/seasonality stratification, and system numbers are self-reported.
- **How Ashwitha's paper differs / builds on it:** Zep's temporal validity idea is relevant to her knowledge-update and drift analysis: retrieved history can be stale. Her paper can borrow the temporal lens (stratify by time gap and interest change) while keeping the object of study as budgeted event selection for prediction, not graph memory construction.

## 19. A-Mem

- **Full title:** A-Mem: Agentic Memory for LLM Agents
- **Authors:** Wujiang Xu, Zujie Liang, Kai Mei, Hang Gao, Juntao Tan, Yongfeng Zhang
- **Year / venue:** 2025, NeurIPS 2025 (arXiv:2502.12110)
- **Problem:** LLM agent memory systems rely on static, predetermined memory operations and struggle with complex multi-hop reasoning over long conversational histories.
- **Method:** Zettelkasten-inspired agentic memory: each memory becomes a structured note with LLM-generated keywords, tags, and contextual descriptions; the system autonomously links notes and evolves existing memories as new ones arrive.
- **Dataset / benchmark:** LoCoMo and DialSim, across six foundation models, against LoCoMo, ReadAgent, MemoryBank, and MemGPT baselines.
- **Headline result as reported:** On LoCoMo with GPT-4o-mini, multi-hop ROUGE-L 44.27 vs LoCoMo baseline 18.09 (more than double), with METEOR 23.43 vs 7.61 and SBERT 70.49 vs 52.30. On DialSim, F1 3.45 vs LoCoMo 2.55 and MemGPT 1.18. Reported token use about 1,200–2,500 tokens vs about 16,900 for LoCoMo/MemGPT baselines.
- **Limitation / gap:** Memory organization quality depends on the underlying LLM's note generation; evaluation is conversational QA, not recommendation or budgeted event selection, and selection diversity/recency trade-offs are not isolated.
- **How Ashwitha's paper differs / builds on it:** A-Mem shows structured, evolving memory beats flat retrieval for multi-hop QA at far lower token cost, reinforcing her efficiency framing. Her paper differs by studying selection over behavioral event histories for next-item prediction, where recency and seasonality have measurable structure that conversational notes do not.

## 20. PerSRec / Personalized HSTU

- **Full title:** Efficient Sequential Recommendation for Long Term User Interest Via Personalization
- **Authors:** Qiang Zhang, Hanchao Yu, Ivan Ji, Chen Yuan, Yi Zhang, Chihuang Liu, Xiaolong Wang, Christopher E. Lambert, Ren Chen, Chen Kovacs, Xinzhu Bei, Renqin Cai, Rui Li, Lizhu Zhang, Xiangjun Fan, Qunshu Zhang, Benyu Zhang
- **Year / venue:** 2026, arXiv preprint (arXiv:2601.03479); venue **not verified** in this pass
- **Problem:** Sequential models such as HSTU and HLLM improve with longer interaction histories but become computationally inefficient on long histories.
- **Method:** Compresses long user histories into learnable personalized tokens (personal experts), cached as KV state, and combines them with recent interactions at inference. Applied to HSTU (as Personalized HSTU / PHSTU) and HLLM backbones.
- **Dataset / benchmark:** MerRec and EB-NeRD per secondary summaries; MerRec sequence-length scaling from 128 to 2,000 is reported in the paper text read here.
- **Headline result as reported:** The method preserves long-sequence recommendation quality while processing only a short recent sequence plus compressed tokens at inference. Exact Recall figures from the results table are **not verified** in this pass because the table columns could not be read reliably from the extracted text; re-check the PDF table before citing any number. RecMem's comparison reports PHSTU at 215–227 decoder context with Recall@10 32.74 on MerRec, well below RecMem-Stream, which is a useful cross-check that compression quality varies sharply by method.
- **Limitation / gap:** Like RecMem, compression is learned and opaque; the retained state grows with the number of segment summaries up to a cap (per RecMem's characterization), and there is no explicit selection-rule or drift-regime analysis.
- **How Ashwitha's paper differs / builds on it:** PerSRec/PHSTU and RecMem define the compression frontier her explicit-retrieval approach must be compared against conceptually: learned tokens vs selected events at the same context size. Her paper's edge is interpretability (which events, from when, for which users) and a budget-allocation rule a practitioner can apply without training a compressor.

---

## Gap paragraph (adaptable for the paper introduction)

Long user histories contain predictive signal that recency windows discard, yet feeding longer raw histories to sequence models is costly and, past a point, counterproductive: bidirectional and self-attentive recommenders already show length optima that depend on the dataset's sequence-length regime, LLM recommenders lose accuracy as behavior context grows well before their context limits, and long-context assistants drop sharply when forced to read sustained histories. Industry systems have responded by treating history as a retrieval problem, searching lifelong behavior for candidate-relevant subsequences, compressing histories into fixed memory slots, or retrieving diverse long-term signals into production rankers, and recent work shows the value of long-term signals is itself regime-dependent, negligible for short histories and growing with history richness. What remains unmeasured is the allocation question underneath all of these systems: under a fixed budget of events a model may read, how should that budget be split between recent behavior and retrieved long-term behavior, and which selection rule — relevance-only top-k or diversity-aware selection — should fill the retrieved portion, for which users? Existing work either scales the model, compresses the history into learned state, learns a retriever end-to-end, or evaluates memory QA accuracy, without isolating selection at matched budgets or stratifying gains by history length, drift, and seasonality. We address this gap with a controlled study of budgeted hybrid memory for long-history personalization, comparing recency-only, retrieval-only, and hybrid recent-plus-retrieved memory under identical event budgets and a fixed ranker, and characterizing when retrieved memory helps, when diversity selection helps, and when recency alone is the right default.

## Five closest competitors and the sharpest differentiator vs each

1. **BehaveRec (2026)** — Closest in question ("when does long-term history help?") and already reports a history-length dose-response and an approximate 20-interaction deployment threshold. **Differentiator:** BehaveRec adds gated session/history/community signals and asks whether to include long-term signals; Ashwitha allocates a *fixed* event budget among recency, top-k retrieval, MMR retrieval, and hybrid splits with a fixed ranker, and adds drift/seasonality strata BehaveRec does not isolate. Her claim is about selection, not signal inclusion.
2. **RecMem (NeurIPS 2026)** — Closest on bounded context: 16 memory slots plus 200 recent items (216 tokens) retaining 87.9% of HSTU-1200 Recall@10, with a matched-context retrieval control. **Differentiator:** RecMem compresses history into opaque learned slots; Ashwitha selects explicit events and explains the gain by user regime (history length, time gap, drift, seasonality) and by selection rule (top-k vs MMR vs hybrid split). RecMem optimizes the compressor; she derives the allocation rule.
3. **Meta Long Memory Search Modeling (2026)** — Closest in system design: RAG-style history retrieval with MMR in production, 1% CTR and 1.2% conversion lifts reported. **Differentiator:** Meta's evidence is closed production data with no public matched-budget ablation. Ashwitha's paper is the public, reproducible version of the question Meta's post raises but does not answer: at the same budget, when does MMR beat top-k, and when does hybrid beat both?
4. **AutoMR (WWW Companion 2025)** — Closest in architecture: recent 10 behaviors plus learned memory retrieval for generative recommendation, best on Amazon Book/Movie. **Differentiator:** AutoMR fixes the recent/retrieved split and learns the retriever from ground-truth perplexity annotations. Ashwitha sweeps the split and the selection rule, including training-free MMR, and reports where simple selection matches or beats learned retrieval by regime, at far lower implementation cost.
5. **ReLLa (WWW 2024)** — Closest in finding: relevant-K retrieval rescues LLMs from lifelong behavior incomprehension, with performance peaking then declining as K grows. **Differentiator:** ReLLa's retrieval is semantic relevance to a target item inside an LLM scorer, so selection effects are entangled with LLM comprehension. Ashwitha holds a conventional ranker fixed and varies only memory selection, separating "the model cannot use long context" from "the wrong history was selected."

## BibTeX-ready citation list (title / authors / year / venue / URL only)

1. Meta Long Memory Search Modeling: How Meta Is Scaling Extended History Context for Ads Recommendation Modeling — Xiaoyu Chen, Ruichen Wang, Xiao Yang, Pan Chen, Matt Iannone, Min Yun — 2026 — Engineering at Meta — https://engineering.fb.com/2026/12/04/ml-applications/meta-long-memory-search/
2. Self-Attentive Sequential Recommendation — Wang-Cheng Kang, Julian McAuley — 2018 — ICDM 2018 — https://arxiv.org/abs/1808.09781
3. BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer — Fei Sun, Jun Liu, Jian Wu, Changhua Pei, Xiao Lin, Wenwu Ou, Peng Jiang — 2019 — CIKM 2019 — https://arxiv.org/abs/1904.06690
4. Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations — Jiaqi Zhai, Lucy Liao, Xing Liu, Yueming Wang, Rui Li, Xuan Cao, Leon Gao, Zhaojie Gong, Fangda Gu, Michael He, Yinghai Lu, Yu Shi — 2024 — ICML 2024 — https://arxiv.org/abs/2402.17152
5. The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries — Jaime Carbonell, Jade Goldstein — 1998 — SIGIR 1998 — https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf
6. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks — Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, Douwe Kiela — 2020 — NeurIPS 2020 — https://arxiv.org/abs/2005.11401v4
7. Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction — Pi Qi, Xiaoqiang Zhu, Guorui Zhou, Yujing Zhang, Zhe Wang, Lejian Ren, Ying Fan, Kun Gai — 2020 — CIKM 2020 — https://arxiv.org/pdf/2006.05639
8. LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory — Di Wu, Hongwei Wang, Wenhao Yu, Yuwei Zhang, Kai-Wei Chang, Dong Yu — 2025 — ICLR 2025 — https://export.arxiv.org/abs/2410.10813
9. Evaluating Very Long-Term Conversational Memory of LLM Agents — Adyasha Maharana, Dong-Ho Lee, Sergey Tulyakov, Mohit Bansal, Francesco Barbieri, Yuwei Fang — 2024 — ACL 2024 — https://aclanthology.org/2024.acl-long.747/
10. BehaveRec: When Does Long-Term Behavioral History Help Sequential Recommendation? A Study with Session, History, and Community Signals — Aysenur Inan, Reza Yousefi Maragheh, Jayesh Uddhav Kudase, Selene Xu, Kaushiki Nag, Jianpeng Xu, Sushant Kumar — 2026 — arXiv preprint — https://arxiv.org/abs/2610.36239
11. HORIZON: A Benchmark for In-the-wild User Behaviour Modeling — Arnav Goel, Pranjal A Chitale, Bhawna Paliwal, Bishal Santra, Amit Sharma — 2026 — Findings of ACL 2026 — https://aclanthology.org/2026.findings-acl.1503/
12. RecMem: Recurrent Memory Compression for Long-Sequence Generative Recommendation — Haoyi Hu, Gaoyang Guo, Yunjia Xi, Wen Chen, Weiwen Liu, Jian Wu, Yuning Jiang, Weinan Zhang — 2026 — NeurIPS 2026 — https://arxiv.org/abs/2611.17921v1
13. ReLLa: Retrieval-enhanced Large Language Models for Lifelong Sequential Behavior Comprehension in Recommendation — Jianghao Lin, Rong Shan, Chenxu Zhu, Kounianhua Du, Bo Chen, Shigang Quan, Ruiming Tang, Yong Yu, Weinan Zhang — 2024 — WWW 2024 — https://ar5iv.labs.arxiv.org/html/2308.11131
14. Leveraging Memory Retrieval to Enhance LLM-based Generative Recommendation — Chengbing Wang, Yang Zhang, Fengbin Zhu, Jizhi Zhang, Tianhao Shi, Fuli Feng — 2025 — WWW Companion 2025 — https://arxiv.org/html/2412.17593v1
15. RaSeRec: Retrieval-Augmented Sequential Recommendation — Xinping Zhao, Baotian Hu, Yan Zhong, Shouzheng Huang, Zihao Zheng, Meng Wang, Haofen Wang, Min Zhang — 2025 — arXiv preprint — http://arxiv.org/abs/2412.18378v1
16. MemGPT: Towards LLMs as Operating Systems — Charles Packer, Sarah Wooders, Kevin Lin, Vivian Fang, Shishir G. Patil, Ion Stoica, Joseph E. Gonzalez — 2023 — arXiv preprint — https://arxiv.org/html/2310.08560v1
17. Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory — Prateek Chhikara, Dev Khant, Saket Aryan, Taranjeet Singh, Deshraj Yadav — 2025 — arXiv preprint — https://arxiv.org/pdf/2504.19413
18. Zep: A Temporal Knowledge Graph Architecture for Agent Memory — Preston Rasmussen, Pavlo Paliychuk, Travis Beauvais, Jack Ryan, Daniel Chalef — 2025 — arXiv preprint — https://arxiv.org/pdf/2501.13956
19. A-Mem: Agentic Memory for LLM Agents — Wujiang Xu, Zujie Liang, Kai Mei, Hang Gao, Juntao Tan, Yongfeng Zhang — 2025 — NeurIPS 2025 — https://papers.neurips.cc/paper_files/paper/2025/file/19909c36f51abc4856b4560aff3d36d6-Paper-Conference.pdf
20. Efficient Sequential Recommendation for Long Term User Interest Via Personalization — Qiang Zhang, Hanchao Yu, Ivan Ji, Chen Yuan, Yi Zhang, Chihuang Liu, Xiaolong Wang, Christopher E. Lambert, Ren Chen, Chen Kovacs, Xinzhu Bei, Renqin Cai, Rui Li, Lizhu Zhang, Xiangjun Fan, Qunshu Zhang, Benyu Zhang — 2026 — arXiv preprint — http://arxiv.org/html/2601.03479

## Uncertainties to resolve in matrix v2

- MMR original benchmark scores, SIM offline numbers, HORIZON Recall@100 drop figures, RaSeRec average-gain percentages, PerSRec exact table values, and the venue claims for MemGPT (ICML), Mem0 (ECAI), BehaveRec, RaSeRec, and PerSRec are marked not verified above and need PDF-table or proceedings-page checks before they appear in the paper.
- LoCoMo dataset size differs between arXiv v1 (50 dialogues, 300 turns, 9K tokens, up to 35 sessions) and the ACL version (10 dialogues, about 600 turns, 16K tokens, up to 32 sessions). Cite the ACL version.
- All 2026 arXiv papers (BehaveRec, RecMem, PerSRec, HORIZON) should be re-checked for final venue versions and updated numbers before submission, since preprints may change.
