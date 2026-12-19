"""Long Memory Paper v1: budgeted memory selection on MovieLens 1M.

Task: next-item prediction (leave-last-out on positive interactions, rating >= 4).
Ranker is held fixed across memory methods: a candidate item is scored by the
mean of its top-3 cosine similarities to the selected memory items, using
SVD item embeddings built only from training histories (test targets excluded).
Memory methods differ only in which history events the ranker may read.

Methods at budget B (events read):
  lastn        most recent B events
  full         all history events (reference, not budget matched)
  random       B random events (seeded)
  topk         B events most similar to the recent-context query
  mmr          greedy MMR selection of B events (lambda sweep)
  hybrid_topk  B/2 recent + B/2 retrieved from older history (top-k)
  hybrid_mmr   B/2 recent + B/2 retrieved from older history (MMR)

Query for retrieval: mean embedding of the 5 most recent history events.
Metrics: Recall@10 (= Hit@10, single target), NDCG@10, MRR@10, events read.
Strata: history-length band, genre-drift tertile (JS divergence between
first-half and second-half genre distributions), time gap to target.

Outputs: results/v1_by_budget.csv, results/v1_by_stratum.csv,
results/v1_summary.json, results/v1_budget_chart.png
"""

import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

SEED = 20261218
BUDGETS = [20, 50, 100, 200]
MMR_LAMBDAS = [0.5, 0.7, 0.9]
QUERY_RECENT = 5
MIN_HISTORY = 20
EMB_DIM = 64
TOP_SIM_K = 3
N_BOOT = 1000

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(BASE)),
    "hidden_files", "long-memory-paper-data", "ml-1m",
)
RESULTS_DIR = os.path.join(BASE, "results")


def load_data():
    ratings = pd.read_csv(
        os.path.join(DATA_DIR, "ratings.dat"), sep="::", engine="python",
        names=["user", "item", "rating", "ts"], encoding="latin-1",
    )
    movies = pd.read_csv(
        os.path.join(DATA_DIR, "movies.dat"), sep="::", engine="python",
        names=["item", "title", "genres"], encoding="latin-1",
    )
    return ratings, movies


def build_sequences(ratings):
    """Positive interactions (rating>=4), time-ordered per user.

    Returns dict user -> (items array, timestamps array) for users with
    at least MIN_HISTORY + 1 positives (history + test target).
    """
    pos = ratings[ratings.rating >= 4].sort_values(["user", "ts"])
    seqs = {}
    for user, g in pos.groupby("user"):
        if len(g) >= MIN_HISTORY + 1:
            seqs[int(user)] = (g.item.values.astype(int), g.ts.values.astype(np.int64))
    return seqs


def build_embeddings(seqs, all_items):
    """SVD item embeddings from training histories only (test target excluded)."""
    item_index = {it: i for i, it in enumerate(all_items)}
    users = sorted(seqs)
    user_index = {u: i for i, u in enumerate(users)}
    mat = np.zeros((len(users), len(all_items)), dtype=np.float32)
    for u in users:
        items, _ = seqs[u]
        for it in items[:-1]:  # exclude test target
            mat[user_index[u], item_index[it]] = 1.0
    # TF-IDF style column weighting, then row-normalize
    df = mat.sum(axis=0)
    idf = np.log((len(users) + 1) / (df + 1)) + 1.0
    mat = mat * idf.astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms
    # Truncated SVD via eigendecomposition of item covariance (items x items is 3706^2, fine)
    cov = mat.T @ mat
    evals, evecs = np.linalg.eigh(cov.astype(np.float64))
    idx = np.argsort(evals)[::-1][:EMB_DIM]
    emb = evecs[:, idx] * np.sqrt(np.maximum(evals[idx], 0))
    emb = emb.astype(np.float64)
    n = np.linalg.norm(emb, axis=1, keepdims=True)
    n[n == 0] = 1.0
    emb = emb / n
    popularity = df.astype(np.float64)
    return emb, item_index, popularity


def genre_vectors(movies, all_items):
    genres = sorted({g for gs in movies.genres for g in gs.split("|")})
    g_index = {g: i for i, g in enumerate(genres)}
    gv = np.zeros((len(all_items), len(genres)))
    item_index = {it: i for i, it in enumerate(all_items)}
    for _, row in movies.iterrows():
        item_id = row["item"]  # row.item is the Series.item method, not the column
        if item_id in item_index:
            for g in row["genres"].split("|"):
                gv[item_index[item_id], g_index[g]] = 1.0
    return gv


def js_divergence(p, q):
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def mmr_order(relevance, sim_matrix, max_budget, lam):
    """Vectorized greedy MMR ordering; prefixes give smaller budgets."""
    n = len(relevance)
    max_budget = min(max_budget, n)
    order = []
    taken = np.zeros(n, dtype=bool)
    max_sim_to_sel = np.zeros(n)
    for step in range(max_budget):
        div = max_sim_to_sel if step > 0 else 0.0
        scores = lam * relevance - (1 - lam) * div
        scores[taken] = -np.inf
        best = int(np.argmax(scores))
        order.append(best)
        taken[best] = True
        max_sim_to_sel = np.maximum(max_sim_to_sel, sim_matrix[:, best])
    return order


def mmr_select(relevance, sim_matrix, budget, lam):
    """Greedy MMR over candidate positions. relevance: (n,), sim_matrix: (n, n)."""
    return mmr_order(relevance, sim_matrix, budget, lam)


def select_memory(method, hist_idx, emb, budget, rng):
    """Return positions into hist_idx selected as memory."""
    h = len(hist_idx)
    budget = min(budget, h)
    if method == "lastn":
        return list(range(h - budget, h))
    if method == "full":
        return list(range(h))
    if method == "random":
        return sorted(rng.choice(h, size=budget, replace=False).tolist())
    hist_emb = emb[hist_idx]
    query = hist_emb[-QUERY_RECENT:].mean(axis=0)
    query = query / max(np.linalg.norm(query), 1e-12)
    relevance = hist_emb @ query
    if method == "topk":
        return sorted(np.argsort(-relevance)[:budget].tolist())
    if method.startswith("mmr_"):
        lam = float(method.split("_")[1])
        sim = hist_emb @ hist_emb.T
        return sorted(mmr_select(relevance, sim, budget, lam))
    if method.startswith("hybrid_"):
        n_recent = budget // 2
        n_retr = budget - n_recent
        recent_pos = list(range(h - n_recent, h))
        older_pos = list(range(0, h - n_recent))
        if not older_pos or n_retr == 0:
            return recent_pos
        older_emb = hist_emb[older_pos]
        older_rel = older_emb @ query
        if method == "hybrid_topk":
            chosen = np.argsort(-older_rel)[:n_retr].tolist()
        else:  # hybrid_mmr uses lambda 0.7
            sim = older_emb @ older_emb.T
            chosen = mmr_select(older_rel, sim, n_retr, 0.7)
        return sorted(recent_pos + [older_pos[i] for i in chosen])
    raise ValueError(method)


def score_candidates(memory_idx, emb, seen_mask):
    """Fixed ranker: mean of top-TOP_SIM_K cosine similarities to memory."""
    sims = emb @ emb[memory_idx].T  # (n_items, |memory|)
    k = min(TOP_SIM_K, sims.shape[1])
    top = np.partition(sims, -k, axis=1)[:, -k:]
    scores = top.mean(axis=1)
    scores[seen_mask] = -np.inf
    return scores


def score_from_sims(sims_all, sel_positions, seen_mask):
    """Same fixed ranker, scoring from a precomputed candidate x history sim matrix."""
    sims = sims_all[:, sel_positions]
    k = min(TOP_SIM_K, sims.shape[1])
    top = np.partition(sims, -k, axis=1)[:, -k:]
    scores = top.mean(axis=1).copy()
    scores[seen_mask] = -np.inf
    return scores


def rank_metrics(scores, target_idx, k=10):
    order = np.argsort(-scores)[:k]
    hit = int(target_idx in order)
    if hit:
        rank = int(np.where(order == target_idx)[0][0]) + 1
        return hit, 1.0 / math.log2(rank + 1), 1.0 / rank
    return 0, 0.0, 0.0


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    ratings, movies = load_data()
    seqs = build_sequences(ratings)
    all_items = sorted(movies.item.unique().tolist())
    emb, item_index, popularity = build_embeddings(seqs, all_items)
    gv = genre_vectors(movies, all_items)
    print(f"users with >= {MIN_HISTORY}+1 positives: {len(seqs)}")
    print(f"items: {len(all_items)}, embedding dim: {emb.shape[1]}")

    methods = ["lastn", "full", "random", "topk"] + [f"mmr_{l}" for l in MMR_LAMBDAS] + ["hybrid_topk", "hybrid_mmr"]
    records = []
    user_strata = {}

    for user, (items, ts) in sorted(seqs.items()):
        hist_items, target = items[:-1], items[-1]
        hist_idx = np.array([item_index[it] for it in hist_items])
        target_idx = item_index[target]
        seen_mask = np.zeros(len(all_items), dtype=bool)
        seen_mask[hist_idx] = True

        h = len(hist_idx)
        half = h // 2
        drift = js_divergence(gv[hist_idx[:half]].sum(axis=0), gv[hist_idx[half:]].sum(axis=0))
        gap_days = (ts[-1] - ts[-2]) / 86400.0
        band = "20-49" if h < 50 else "50-99" if h < 100 else "100-199" if h < 200 else "200+"
        user_strata[user] = {"history_len": int(h), "drift": float(drift), "gap_days": float(gap_days), "band": band}

        # Per-user precomputation: candidate x history similarities and
        # retrieval orderings are computed once and reused across budgets.
        hist_emb = emb[hist_idx]
        sims_all = emb @ hist_emb.T
        query = hist_emb[-QUERY_RECENT:].mean(axis=0)
        query = query / max(np.linalg.norm(query), 1e-12)
        relevance = hist_emb @ query
        sim_hist = hist_emb @ hist_emb.T
        topk_order = np.argsort(-relevance).tolist()
        mmr_orders = {lam: mmr_order(relevance, sim_hist, max(BUDGETS), lam) for lam in MMR_LAMBDAS}

        def cached_select(method, budget):
            b = min(budget, h)
            if method == "lastn":
                return list(range(h - b, h))
            if method == "full":
                return list(range(h))
            if method == "topk":
                return sorted(topk_order[:b])
            if method.startswith("mmr_"):
                return sorted(mmr_orders[float(method.split("_")[1])][:b])
            if method.startswith("hybrid_"):
                n_recent = b // 2
                n_retr = b - n_recent
                recent_pos = list(range(h - n_recent, h))
                older_pos = list(range(0, h - n_recent))
                if not older_pos or n_retr == 0:
                    return recent_pos
                older_rel = relevance[older_pos]
                if method == "hybrid_topk":
                    chosen = np.argsort(-older_rel)[:n_retr].tolist()
                else:
                    older_sim = sim_hist[np.ix_(older_pos, older_pos)]
                    chosen = mmr_order(older_rel, older_sim, n_retr, 0.7)
                return sorted(recent_pos + [older_pos[i] for i in chosen])
            raise ValueError(method)

        for budget in BUDGETS:
            for method in methods:
                if method == "full" and budget != BUDGETS[0]:
                    continue  # full is budget-independent; record once
                reps = 3 if method == "random" else 1
                for rep in range(reps):
                    if method == "random":
                        sel = sorted(rng.choice(h, size=min(budget, h), replace=False).tolist())
                    else:
                        sel = cached_select(method, budget)
                    scores = score_from_sims(sims_all, sel, seen_mask)
                    hit, ndcg, mrr = rank_metrics(scores, target_idx)
                    records.append({
                        "user": user, "budget": budget, "method": method, "rep": rep,
                        "recall10": hit, "ndcg10": ndcg, "mrr10": mrr,
                        "events_read": len(sel), "history_len": h, "band": band,
                        "drift": drift, "gap_days": gap_days,
                    })

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(RESULTS_DIR, "v1_records.csv"), index=False)

    by_budget = (
        df.groupby(["method", "budget"])[["recall10", "ndcg10", "mrr10", "events_read"]]
        .mean().reset_index()
    )
    by_budget.to_csv(os.path.join(RESULTS_DIR, "v1_by_budget.csv"), index=False)

    # Drift tertiles for stratification at budget 50
    strata_df = pd.DataFrame(user_strata).T
    drift_cuts = strata_df.drift.quantile([1/3, 2/3]).values
    def drift_label(d):
        return "low_drift" if d <= drift_cuts[0] else "mid_drift" if d <= drift_cuts[1] else "high_drift"
    df["drift_band"] = df.drift.map(drift_label)
    df["gap_band"] = np.where(df.gap_days > 180, "gap_gt_180d", "gap_le_180d")

    focus = df[df.budget == 50]
    by_stratum = (
        focus.groupby(["band", "method"])[["recall10", "ndcg10", "events_read"]].mean().reset_index()
    )
    by_stratum.to_csv(os.path.join(RESULTS_DIR, "v1_by_stratum.csv"), index=False)
    by_drift = (
        focus.groupby(["drift_band", "method"])[["recall10", "ndcg10"]].mean().reset_index()
    )
    by_drift.to_csv(os.path.join(RESULTS_DIR, "v1_by_drift.csv"), index=False)

    # Bootstrap CI for headline comparison at B=50: hybrid_topk vs lastn (per-user paired)
    piv = focus.pivot_table(index="user", columns="method", values="recall10", aggfunc="mean")
    paired = piv[["hybrid_topk", "lastn", "topk", "hybrid_mmr"]].dropna()
    diffs = (paired.hybrid_topk - paired.lastn).values
    boot = []
    n = len(diffs)
    for _ in range(N_BOOT):
        boot.append(diffs[rng.integers(0, n, n)].mean())
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

    summary = {
        "dataset": "MovieLens 1M, positives rating>=4, temporal leave-last-out",
        "n_users": int(len(seqs)),
        "min_history": MIN_HISTORY,
        "budgets": BUDGETS,
        "headline_b50_recall10": {m: float(paired[m].mean()) for m in paired.columns},
        "hybrid_topk_minus_lastn_b50": {"mean_diff": float(diffs.mean()), "ci95": ci, "n_users": int(n)},
        "history_len_stats": {
            "min": int(strata_df.history_len.min()), "median": float(strata_df.history_len.median()),
            "max": int(strata_df.history_len.max()),
        },
        "drift_tertile_cuts": [float(c) for c in drift_cuts],
        "seed": SEED,
    }
    with open(os.path.join(RESULTS_DIR, "v1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(by_budget.pivot(index="method", columns="budget", values="recall10").round(4))
    print("\nB=50 by history band (Recall@10):")
    print(by_stratum.pivot(index="method", columns="band", values="recall10").round(4))
    print("\nB=50 by drift band (Recall@10):")
    print(by_drift.pivot(index="method", columns="drift_band", values="recall10").round(4))
    print("\nSummary:", json.dumps(summary, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in ["lastn", "topk", "mmr_0.7", "hybrid_topk", "hybrid_mmr", "random"]:
            sub = by_budget[by_budget.method == method]
            ax.plot(sub.budget, sub.recall10, marker="o", label=method)
        full_r = by_budget[by_budget.method == "full"].recall10.values[0]
        ax.axhline(full_r, linestyle="--", color="gray", label="full history")
        ax.set_xlabel("Events read (budget)")
        ax.set_ylabel("Recall@10")
        ax.set_title("MovieLens 1M v1: Recall@10 vs memory budget")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "v1_budget_chart.png"), dpi=150)
        print("chart saved")
    except Exception as e:
        print("chart skipped:", e)


if __name__ == "__main__":
    main()
