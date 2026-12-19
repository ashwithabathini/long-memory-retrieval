"""Shared v2 utilities: dataset loading, memory selection, metrics, bootstrap.

Memory selection is identical to v1 (src/run_v1.py) so that v2 isolates the
ranker and the dataset as the only changes:
  - SVD item embeddings (dim 64) from training histories only (test target excluded)
  - retrieval query = mean embedding of the 5 most recent history events
  - methods: lastn, full, random, topk, mmr_0.5, mmr_0.7,
    hybrid25 / hybrid50 / hybrid75 (recent-block share of budget;
    retrieved part selected by MMR lambda=0.7 from older history).
    hybrid50 is identical to v1's hybrid_mmr.
  - budgets 20/50/100/200 events read; full ranking over all non-history items.

Datasets:
  - movielens: MovieLens 1M (same loaders as v1; drift = genre JS divergence)
  - amazon: Amazon Beauty 5-core reviews; positives rating>=4; drift is
    embedding-based: 1 - cosine(mean SVD embedding of first history half,
    mean SVD embedding of second history half). Amazon metadata categories
    are too messy for a genre-style drift, so the embedding definition is
    used and stated wherever Amazon drift appears.
"""

import gzip
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_v1 import (  # noqa: E402
    EMB_DIM,
    MIN_HISTORY,
    QUERY_RECENT,
    genre_vectors,
    js_divergence,
    load_data,
    mmr_order,
    rank_metrics,
    score_from_sims,
)

SEED = 20261218
BUDGETS = [20, 50, 100, 200]
METHODS = [
    "lastn", "full", "random", "topk", "mmr_0.5", "mmr_0.7",
    "hybrid25", "hybrid50", "hybrid75",
]
HYBRID_SHARES = {"hybrid25": 0.25, "hybrid50": 0.50, "hybrid75": 0.75}
HYBRID_MMR_LAMBDA = 0.7
N_BOOT = 2000

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOAL_DIR = os.path.dirname(os.path.dirname(BASE))
ML_DIR = os.path.join(GOAL_DIR, "hidden_files", "long-memory-paper-data", "ml-1m")
AMAZON_FILE = os.path.join(
    GOAL_DIR, "hidden_files", "long-memory-paper-data", "amazon", "reviews_Beauty_5.json.gz"
)
RESULTS_DIR = os.path.join(BASE, "results")


# ---------------------------------------------------------------- datasets

def build_embeddings_from_seqs(seqs_idx, n_items, emb_dim=EMB_DIM):
    """SVD item embeddings from training histories only (test target excluded).

    seqs_idx: dict user -> (item index array, ts array); last item is the
    test target and is excluded from embedding training. Same TF-IDF-style
    weighting and truncated SVD as v1's build_embeddings.
    """
    users = sorted(seqs_idx)
    user_index = {u: i for i, u in enumerate(users)}
    mat = np.zeros((len(users), n_items), dtype=np.float32)
    for u in users:
        items, _ = seqs_idx[u]
        for it in items[:-1]:
            mat[user_index[u], it] = 1.0
    df = mat.sum(axis=0)
    idf = np.log((len(users) + 1) / (df + 1)) + 1.0
    mat = mat * idf.astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms
    if mat.shape[1] <= mat.shape[0]:
        # item-side covariance (v1 path)
        cov = mat.T @ mat
        evals, evecs = np.linalg.eigh(cov.astype(np.float64))
        idx = np.argsort(evals)[::-1][:emb_dim]
        emb = evecs[:, idx] * np.sqrt(np.maximum(evals[idx], 0))
    else:
        # user-side gram matrix; item embeddings = M^T U (== V * sqrt(Lambda))
        gram = mat @ mat.T
        evals, evecs = np.linalg.eigh(gram.astype(np.float64))
        idx = np.argsort(evals)[::-1][:emb_dim]
        emb = (mat.T @ evecs[:, idx].astype(np.float32)).astype(np.float64)
    emb = emb.astype(np.float64)
    n = np.linalg.norm(emb, axis=1, keepdims=True)
    n[n == 0] = 1.0
    emb = emb / n
    return emb


def load_movielens():
    """Returns dict with seqs_idx (user -> (item idx array, ts)), n_items, drift fn data."""
    ratings, movies = load_data()
    pos = ratings[ratings.rating >= 4].sort_values(["user", "ts"])
    all_items = sorted(movies.item.unique().tolist())
    item_index = {it: i for i, it in enumerate(all_items)}
    seqs = {}
    for user, g in pos.groupby("user"):
        if len(g) >= MIN_HISTORY + 1:
            seqs[int(user)] = (
                np.array([item_index[it] for it in g.item.values], dtype=int),
                g.ts.values.astype(np.int64),
            )
    gv = genre_vectors(movies, all_items)
    return {"seqs": seqs, "n_items": len(all_items), "genre_vectors": gv, "name": "movielens"}


def load_amazon(min_history=MIN_HISTORY):
    """Amazon Beauty 5-core: positives rating>=4, time-ordered per user.

    Returns seqs for users with at least min_history+1 positives, plus counts
    for the >=21 primary cohort and the >=11 secondary cohort.
    """
    rows = []
    with gzip.open(AMAZON_FILE, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["overall"] >= 4:
                rows.append((d["reviewerID"], d["asin"], int(d["unixReviewTime"])))
    df = pd.DataFrame(rows, columns=["user", "item", "ts"]).sort_values(["user", "ts"])
    all_items = sorted(df.item.unique().tolist())
    item_index = {it: i for i, it in enumerate(all_items)}
    seqs, counts = {}, {"n_users_ge21": 0, "n_users_ge11": 0, "n_users_total": 0}
    for user, g in df.groupby("user"):
        counts["n_users_total"] += 1
        if len(g) >= 11:
            counts["n_users_ge11"] += 1
        if len(g) >= 21:
            counts["n_users_ge21"] += 1
        if len(g) >= min_history + 1:
            seqs[user] = (
                np.array([item_index[it] for it in g.item.values], dtype=int),
                g.ts.values.astype(np.int64),
            )
    return {"seqs": seqs, "n_items": len(all_items), "genre_vectors": None,
            "name": "amazon", "counts": counts}


def history_band(h):
    if h < 20:
        return "10-19"  # only present in the Amazon secondary (min-history-10) cohort
    return "20-49" if h < 50 else "50-99" if h < 100 else "100-199" if h < 200 else "200+"


def user_strata(dataset, emb):
    """Per-user history_len, band, drift, gap_days. Drift definition depends
    on dataset: genre JS divergence (MovieLens) or embedding-based (Amazon)."""
    strata = {}
    gv = dataset.get("genre_vectors")
    for user, (items, ts) in dataset["seqs"].items():
        hist = items[:-1]
        h = len(hist)
        half = h // 2
        if gv is not None:
            drift = js_divergence(gv[hist[:half]].sum(axis=0), gv[hist[half:]].sum(axis=0))
        else:
            a = emb[hist[:half]].mean(axis=0)
            b = emb[hist[half:]].mean(axis=0)
            denom = max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
            drift = float(1.0 - (a @ b) / denom)
        strata[user] = {
            "history_len": int(h),
            "band": history_band(h),
            "drift": float(drift),
            "gap_days": float((ts[-1] - ts[-2]) / 86400.0),
        }
    return strata


# ------------------------------------------------------- memory selection

class UserSelector:
    """Per-user cached retrieval orderings; selection identical to v1."""

    def __init__(self, hist_idx, emb):
        self.hist_idx = hist_idx
        self.h = len(hist_idx)
        hist_emb = emb[hist_idx]
        query = hist_emb[-QUERY_RECENT:].mean(axis=0)
        query = query / max(np.linalg.norm(query), 1e-12)
        self.relevance = hist_emb @ query
        self.sim_hist = hist_emb @ hist_emb.T
        self.topk_order = np.argsort(-self.relevance).tolist()
        self.mmr_orders = {
            lam: mmr_order(self.relevance, self.sim_hist, max(BUDGETS), lam)
            for lam in (0.5, 0.7)
        }

    def select(self, method, budget, rng=None):
        """Return sorted positions into the history (chronological order)."""
        h = self.h
        b = min(budget, h)
        if method == "lastn":
            return list(range(h - b, h))
        if method == "full":
            return list(range(h))
        if method == "random":
            return sorted(rng.choice(h, size=b, replace=False).tolist())
        if method == "topk":
            return sorted(self.topk_order[:b])
        if method.startswith("mmr_"):
            return sorted(self.mmr_orders[float(method.split("_")[1])][:b])
        if method in HYBRID_SHARES:
            n_recent = int(round(b * HYBRID_SHARES[method]))
            n_recent = max(0, min(b, n_recent))
            n_retr = b - n_recent
            recent_pos = list(range(h - n_recent, h)) if n_recent > 0 else []
            older_pos = list(range(0, h - n_recent))
            if not older_pos or n_retr == 0:
                return sorted(recent_pos)
            older_rel = self.relevance[older_pos]
            older_sim = self.sim_hist[np.ix_(older_pos, older_pos)]
            chosen = mmr_order(older_rel, older_sim, n_retr, HYBRID_MMR_LAMBDA)
            return sorted(recent_pos + [older_pos[i] for i in chosen])
        raise ValueError(method)


def seen_mask(hist_idx, n_items):
    mask = np.zeros(n_items, dtype=bool)
    mask[hist_idx] = True
    return mask


# ------------------------------------------------------------- similarity

def evaluate_similarity(dataset, emb, strata, rng):
    """v1 fixed similarity ranker over all methods/budgets. Returns records."""
    records = []
    n_items = dataset["n_items"]
    for user, (items, ts) in sorted(dataset["seqs"].items(), key=lambda kv: str(kv[0])):
        hist_idx, target_idx = items[:-1], int(items[-1])
        mask = seen_mask(hist_idx, n_items)
        sel_engine = UserSelector(hist_idx, emb)
        sims_all = emb @ emb[hist_idx].T
        st = strata[user]
        for budget in BUDGETS:
            for method in METHODS:
                if method == "full" and budget != BUDGETS[0]:
                    continue
                reps = 3 if method == "random" else 1
                for rep in range(reps):
                    sel = sel_engine.select(method, budget, rng)
                    scores = score_from_sims(sims_all, sel, mask)
                    hit, ndcg, mrr = rank_metrics(scores, target_idx)
                    records.append({
                        "user": user, "dataset": dataset["name"], "ranker": "sim",
                        "method": method, "budget": budget, "rep": rep,
                        "recall10": hit, "ndcg10": ndcg, "mrr10": mrr,
                        "events_read": len(sel), **st,
                    })
    return records


# -------------------------------------------------------------- bootstrap

def paired_ci(piv, a, b, rng, n_boot=N_BOOT):
    """Paired per-user bootstrap CI for mean(a - b). piv: users x methods."""
    diffs = (piv[a] - piv[b]).dropna().values
    n = len(diffs)
    if n == 0:
        return {"mean_diff": float("nan"), "ci95": [float("nan")] * 2, "n_users": 0}
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = diffs[idx].mean(axis=1)
    return {
        "mean_diff": float(diffs.mean()),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "n_users": int(n),
    }


def pivot_recall(df, budget=None):
    sub = df if budget is None else df[df.budget == budget]
    return sub.pivot_table(index="user", columns="method", values="recall10", aggfunc="mean")
