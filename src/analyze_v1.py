"""Post-hoc v1 analysis: corrected drift strata and paired CIs.

The v1 run stored drift=0 for every user due to a genre-vector bug
(pandas Series.item method shadowed the item column). Drift only affects
stratification, not method selection or scoring, so main results are
unaffected. This script recomputes drift correctly, merges it into the
saved per-user records, and produces corrected strata tables plus paired
bootstrap CIs. It does not rerun the experiment.
"""

import json
import os

import numpy as np
import pandas as pd

import run_v1

SEED = 20261218
N_BOOT = 2000
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(BASE, "results")


def paired_ci(piv, a, b, rng):
    diffs = (piv[a] - piv[b]).dropna().values
    n = len(diffs)
    boot = [diffs[rng.integers(0, n, n)].mean() for _ in range(N_BOOT)]
    return {
        "mean_diff": float(diffs.mean()),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "n_users": int(n),
    }


def main():
    rng = np.random.default_rng(SEED)
    ratings, movies = run_v1.load_data()
    seqs = run_v1.build_sequences(ratings)
    all_items = sorted(movies.item.unique().tolist())
    item_index = {it: i for i, it in enumerate(all_items)}
    gv = run_v1.genre_vectors(movies, all_items)
    assert gv.sum() > 0

    drift_by_user = {}
    entropy_by_user = {}
    for user, (items, ts) in seqs.items():
        hist = np.array([item_index[it] for it in items[:-1]])
        half = len(hist) // 2
        drift_by_user[user] = run_v1.js_divergence(
            gv[hist[:half]].sum(axis=0), gv[hist[half:]].sum(axis=0)
        )
        g = gv[hist].sum(axis=0)
        p = g / max(g.sum(), 1e-12)
        entropy_by_user[user] = float(-np.sum(p[p > 0] * np.log(p[p > 0])))

    df = pd.read_csv(os.path.join(RESULTS, "v1_records.csv"))
    df["drift"] = df.user.map(drift_by_user)
    df["genre_entropy"] = df.user.map(entropy_by_user)
    cuts = df.drop_duplicates("user").drift.quantile([1 / 3, 2 / 3]).values
    df["drift_band"] = np.where(
        df.drift <= cuts[0], "low_drift", np.where(df.drift <= cuts[1], "mid_drift", "high_drift")
    )
    df["gap_band"] = np.where(df.gap_days > 180, "gap_gt_180d", "gap_le_180d")
    df.to_csv(os.path.join(RESULTS, "v1_records.csv"), index=False)

    focus50 = df[df.budget == 50]
    by_drift = focus50.groupby(["drift_band", "method"])[["recall10", "ndcg10"]].mean().reset_index()
    by_drift.to_csv(os.path.join(RESULTS, "v1_by_drift.csv"), index=False)
    by_gap = focus50.groupby(["gap_band", "method"])[["recall10", "ndcg10"]].mean().reset_index()
    by_gap.to_csv(os.path.join(RESULTS, "v1_by_gap.csv"), index=False)

    focus20 = df[df.budget == 20]
    by_band20 = focus20.groupby(["band", "method"])[["recall10", "ndcg10", "events_read"]].mean().reset_index()
    by_band20.to_csv(os.path.join(RESULTS, "v1_by_band_b20.csv"), index=False)

    cis = {}
    for budget in [20, 50, 100]:
        piv = df[df.budget == budget].pivot_table(index="user", columns="method", values="recall10", aggfunc="mean")
        cis[f"b{budget}"] = {
            "mmr_0.5_minus_lastn": paired_ci(piv, "mmr_0.5", "lastn", rng),
            "mmr_0.5_minus_topk": paired_ci(piv, "mmr_0.5", "topk", rng),
            "hybrid_topk_minus_lastn": paired_ci(piv, "hybrid_topk", "lastn", rng),
            "hybrid_topk_minus_mmr_0.5": paired_ci(piv, "hybrid_topk", "mmr_0.5", rng),
        }
    # Per-band CIs at B=50 for the two headline comparisons
    cis["b50_by_band"] = {}
    for band, sub in focus50.groupby("band"):
        piv = sub.pivot_table(index="user", columns="method", values="recall10", aggfunc="mean")
        cis["b50_by_band"][band] = {
            "mmr_0.5_minus_lastn": paired_ci(piv, "mmr_0.5", "lastn", rng),
            "hybrid_topk_minus_lastn": paired_ci(piv, "hybrid_topk", "lastn", rng),
        }
    # Per-drift-band CIs at B=50: does MMR's edge over topk grow with drift?
    cis["b50_by_drift"] = {}
    for band, sub in focus50.groupby("drift_band"):
        piv = sub.pivot_table(index="user", columns="method", values="recall10", aggfunc="mean")
        cis["b50_by_drift"][band] = {
            "mmr_0.5_minus_topk": paired_ci(piv, "mmr_0.5", "topk", rng),
            "mmr_0.5_minus_lastn": paired_ci(piv, "mmr_0.5", "lastn", rng),
        }
    cis["drift_tertile_cuts"] = [float(c) for c in cuts]
    with open(os.path.join(RESULTS, "v1_paired_cis.json"), "w") as f:
        json.dump(cis, f, indent=2)

    print("drift cuts:", cuts)
    print("\nB=50 by drift (Recall@10):")
    print(by_drift.pivot(index="method", columns="drift_band", values="recall10").round(4))
    print("\nB=50 by gap (Recall@10):")
    print(by_gap.pivot(index="method", columns="gap_band", values="recall10").round(4))
    print("\nB=20 by history band (Recall@10):")
    print(by_band20.pivot(index="method", columns="band", values="recall10").round(4))
    print("\nPaired CIs:")
    print(json.dumps(cis, indent=2))


if __name__ == "__main__":
    main()
