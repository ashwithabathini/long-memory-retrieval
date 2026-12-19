"""v2 analysis: cross-ranker and cross-dataset comparisons with paired CIs.

Reads v1 MovieLens similarity records plus all v2 record files, produces:
  results/v2_by_budget.csv        mean metrics by dataset x ranker x method x budget
  results/v2_by_band.csv          Recall@10 by history band (B=50)
  results/v2_by_drift.csv         Recall@10 by drift tertile (B=50)
  results/v2_paired_cis.json      key paired bootstrap 95% CIs (2,000 resamples)
  results/v2_summary.json         headline numbers for WEEK2_REPORT.md
  results/v2_budget_chart.png     MovieLens Recall@10 vs budget, SASRec vs sim
  results/v2_amazon_band_chart.png Amazon MMR-LastN gain by history band

Drift tertiles are computed within each dataset x cohort from user drift
values (MovieLens: genre JS divergence; Amazon: embedding-based, see
v2_common). v1 method hybrid_mmr is the same selection as v2 hybrid50
(50% recent + MMR-0.7 retrieved) and is renamed for cross-ranker tables.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2_common import RESULTS_DIR, SEED, paired_ci, pivot_recall  # noqa: E402

BAND_ORDER = ["10-19", "20-49", "50-99", "100-199", "200+"]
DRIFT_ORDER = ["low_drift", "mid_drift", "high_drift"]


def load_records():
    frames = {}
    v1 = pd.read_csv(os.path.join(RESULTS_DIR, "v1_records.csv"))
    v1["dataset"] = "movielens"
    v1["ranker"] = "sim"
    v1["method"] = v1.method.replace({"hybrid_mmr": "hybrid50"})
    frames["movielens_sim"] = v1
    for key, fname in [
        ("movielens_sasrec", "v2_movielens_sasrec_records.csv"),
        ("amazon_sim", "v2_amazon_sim_records.csv"),
        ("amazon_sasrec", "v2_amazon_sasrec_records.csv"),
        ("amazon_sim_min10", "v2_amazon_sim_records_min10.csv"),
        ("amazon_sasrec_min10", "v2_amazon_sasrec_records_min10.csv"),
    ]:
        path = os.path.join(RESULTS_DIR, fname)
        if os.path.exists(path):
            frames[key] = pd.read_csv(path)
    return frames


def add_drift_bands(df):
    users = df.drop_duplicates("user")[["user", "drift"]]
    cuts = users.drift.quantile([1 / 3, 2 / 3]).values
    def lab(d):
        return "low_drift" if d <= cuts[0] else "mid_drift" if d <= cuts[1] else "high_drift"
    df = df.copy()
    df["drift_band"] = df.drift.map(lab)
    df["gap_band"] = np.where(df.gap_days > 180, "gap_gt_180d", "gap_le_180d")
    return df, [float(c) for c in cuts]


def ci_entry(piv, a, b, rng):
    if a not in piv.columns or b not in piv.columns:
        return None
    out = paired_ci(piv, a, b, rng)
    out["mean_diff_pp"] = out["mean_diff"] * 100
    out["ci95_pp"] = [c * 100 for c in out["ci95"]]
    return out


def budget_diff_ci(df, method, b_lo, b_hi, rng):
    """Paired per-user CI for recall(method, b_lo) - recall(method, b_hi)."""
    p_lo = pivot_recall(df, budget=b_lo)[method]
    p_hi = pivot_recall(df, budget=b_hi)[method]
    piv = pd.DataFrame({"lo": p_lo, "hi": p_hi})
    return ci_entry(piv, "lo", "hi", rng)


def band_ci(df, a, b, budget, rng):
    out = {}
    sub = df[df.budget == budget]
    for band in BAND_ORDER:
        band_df = sub[sub.band == band]
        if band_df.user.nunique() < 30:
            if band_df.user.nunique() > 0:
                out[band] = {"n_users": int(band_df.user.nunique()),
                             "note": "too few users for a CI; means only"}
            continue
        piv = pivot_recall(band_df, budget=budget)
        out[band] = ci_entry(piv, a, b, rng)
    return out


def main():
    rng = np.random.default_rng(SEED)
    frames = load_records()
    cis, summary = {}, {}

    all_frames = []
    for key, df in frames.items():
        df, cuts = add_drift_bands(df)
        frames[key] = df
        summary[key] = {
            "n_users": int(df.user.nunique()),
            "drift_tertile_cuts": cuts,
            "band_counts": df.drop_duplicates("user").band.value_counts().to_dict(),
            "gap_gt_180d_n": int((df.drop_duplicates("user").gap_days > 180).sum()),
        }
        all_frames.append(df)
    combined = pd.concat(all_frames, ignore_index=True)

    by_budget = (
        combined.groupby(["dataset", "ranker", "method", "budget"])[
            ["recall10", "ndcg10", "mrr10", "events_read"]
        ].mean().reset_index()
    )
    by_budget.to_csv(os.path.join(RESULTS_DIR, "v2_by_budget.csv"), index=False)

    focus = combined[combined.budget == 50]
    by_band = (
        focus.groupby(["dataset", "ranker", "band", "method"])["recall10"].mean().reset_index()
    )
    by_band.to_csv(os.path.join(RESULTS_DIR, "v2_by_band.csv"), index=False)
    by_drift = (
        focus.groupby(["dataset", "ranker", "drift_band", "method"])["recall10"].mean().reset_index()
    )
    by_drift.to_csv(os.path.join(RESULTS_DIR, "v2_by_drift.csv"), index=False)

    # ---- key paired comparisons -------------------------------------------
    for key in ["movielens_sasrec", "movielens_sim", "amazon_sim", "amazon_sasrec",
                "amazon_sim_min10", "amazon_sasrec_min10"]:
        if key not in frames:
            continue
        df = frames[key]
        entry = {}
        for budget in [20, 50, 100, 200]:
            piv = pivot_recall(df, budget=budget)
            entry[f"mmr05_minus_lastn_b{budget}"] = ci_entry(piv, "mmr_0.5", "lastn", rng)
        piv50 = pivot_recall(df, budget=50)
        piv20 = pivot_recall(df, budget=20)
        entry["mmr05_minus_topk_b50"] = ci_entry(piv50, "mmr_0.5", "topk", rng)
        entry["mmr05_minus_topk_b20"] = ci_entry(piv20, "mmr_0.5", "topk", rng)
        entry["mmr07_minus_lastn_b50"] = ci_entry(piv50, "mmr_0.7", "lastn", rng)
        entry["hybrid50_minus_lastn_b50"] = ci_entry(piv50, "hybrid50", "lastn", rng)
        for hyb in ["hybrid25", "hybrid50", "hybrid75"]:
            entry[f"{hyb}_minus_mmr07_b50"] = ci_entry(piv50, hyb, "mmr_0.7", rng)
            entry[f"{hyb}_minus_mmr07_b20"] = ci_entry(piv20, hyb, "mmr_0.7", rng)
        # dilution: small budget minus large budget, paired per user
        entry["dilution_mmr05_b20_minus_b200"] = budget_diff_ci(df, "mmr_0.5", 20, 200, rng)
        entry["dilution_lastn_b20_minus_b200"] = budget_diff_ci(df, "lastn", 20, 200, rng)
        entry["dilution_topk_b20_minus_b200"] = budget_diff_ci(df, "topk", 20, 200, rng)
        # full history reference (recorded at budget 20 in both v1 and v2)
        full_piv = pivot_recall(df, budget=20)
        entry["mmr05_b20_minus_full"] = ci_entry(full_piv, "mmr_0.5", "full", rng)
        entry["lastn_b200_minus_full"] = ci_entry(
            pd.DataFrame({"l200": pivot_recall(df, 200)["lastn"], "full": full_piv["full"]}),
            "l200", "full", rng,
        )
        # history-band threshold
        entry["mmr05_minus_lastn_b50_by_band"] = band_ci(df, "mmr_0.5", "lastn", 50, rng)
        entry["mmr05_minus_lastn_b20_by_band"] = band_ci(df, "mmr_0.5", "lastn", 20, rng)
        # drift tertiles: MMR edge over top-k
        drift_entry = {}
        for dband in DRIFT_ORDER:
            sub = df[(df.budget == 50) & (df.drift_band == dband)]
            drift_entry[dband] = ci_entry(pivot_recall(sub, 50), "mmr_0.5", "topk", rng)
        entry["mmr05_minus_topk_b50_by_drift"] = drift_entry
        cis[key] = entry

    # drift x history interaction (MovieLens SASRec, B50): MMR-topk by
    # drift tertile x history<100 / >=100
    if "movielens_sasrec" in frames:
        df = frames["movielens_sasrec"]
        inter = {}
        for dband in DRIFT_ORDER:
            for hlab, hmask in [("hist_lt100", df.history_len < 100),
                                ("hist_ge100", df.history_len >= 100)]:
                sub = df[(df.budget == 50) & (df.drift_band == dband) & hmask]
                inter[f"{dband}|{hlab}"] = ci_entry(pivot_recall(sub, 50), "mmr_0.5", "topk", rng)
        cis["movielens_sasrec"]["drift_x_history_mmr05_minus_topk_b50"] = inter

    with open(os.path.join(RESULTS_DIR, "v2_paired_cis.json"), "w") as f:
        json.dump(cis, f, indent=2)

    # ---- headline tables for the report -----------------------------------
    for key, df in frames.items():
        tab = df.groupby(["method", "budget"]).recall10.mean().unstack()
        summary[key]["recall10_by_budget"] = {
            m: {str(b): float(tab.loc[m, b]) for b in tab.columns if not pd.isna(tab.loc[m, b])}
            for m in tab.index
        }
    with open(os.path.join(RESULTS_DIR, "v2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ---- charts ------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods_plot = ["lastn", "topk", "mmr_0.5", "mmr_0.7", "hybrid50"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, key, title in [
        (axes[0], "movielens_sim", "MovieLens 1M — similarity ranker (v1)"),
        (axes[1], "movielens_sasrec", "MovieLens 1M — SASRec ranker (v2)"),
    ]:
        if key not in frames:
            continue
        tab = frames[key].groupby(["method", "budget"]).recall10.mean().unstack()
        for m in methods_plot:
            if m in tab.index:
                ax.plot(tab.columns, tab.loc[m], marker="o", label=m)
        if "full" in tab.index:
            ax.axhline(float(tab.loc["full", 20]), linestyle="--", color="gray", label="full history")
        ax.set_xlabel("Events read (budget)")
        ax.set_title(title)
        ax.set_xscale("log")
        ax.set_xticks([20, 50, 100, 200])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Recall@10")
    axes[1].legend(fontsize=8)
    fig.suptitle("Recall@10 vs memory budget: does the dilution curve survive a learned ranker?")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v2_budget_chart.png"), dpi=150)
    plt.close(fig)

    # Amazon chart: budget curves (primary cohort, both rankers) + band
    # gains at B=20, the only budget that binds for most Amazon users
    # (median history 28; at B>=50 selections coincide with full history).
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    for key, ls in [("amazon_sim", "-"), ("amazon_sasrec", "--")]:
        if key not in frames:
            continue
        tab = frames[key].groupby(["method", "budget"]).recall10.mean().unstack()
        ranker = "sim" if key.endswith("sim") else "SASRec"
        for m in ["lastn", "mmr_0.5", "topk"]:
            ax.plot(tab.columns, tab.loc[m], marker="o", linestyle=ls, label=f"{m} ({ranker})")
        ax.axhline(float(tab.loc["full", 20]), linestyle=":", color="gray")
    ax.set_xlabel("Events read (budget)")
    ax.set_ylabel("Recall@10")
    ax.set_title("Amazon Beauty (primary, n=709): budget curves")
    ax.set_xscale("log")
    ax.set_xticks([20, 50, 100, 200])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[1]
    bands_plot = ["20-49", "50-99"]
    x = np.arange(len(bands_plot))
    width = 0.38
    for i, (key, label) in enumerate([("amazon_sim", "similarity ranker"),
                                      ("amazon_sasrec", "SASRec ranker")]):
        if key not in cis:
            continue
        band_cis = cis[key]["mmr05_minus_lastn_b20_by_band"]
        means, lo_err, hi_err = [], [], []
        for band in bands_plot:
            e = band_cis.get(band)
            means.append(e["mean_diff_pp"])
            lo_err.append(e["mean_diff_pp"] - e["ci95_pp"][0])
            hi_err.append(e["ci95_pp"][1] - e["mean_diff_pp"])
        ax.bar(x + (i - 0.5) * width, means, width=width, label=label,
               yerr=[lo_err, hi_err], capsize=3, error_kw={"lw": 1})
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["20-49\n(n=616)", "50-99\n(n=86)"])
    ax.set_xlabel("History-length band (events)")
    ax.set_ylabel("MMR 0.5 − LastN Recall@10 gain (pp, B=20)")
    ax.set_title("Amazon Beauty: retrieval gain by history band (95% CI)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v2_amazon_band_chart.png"), dpi=150)
    plt.close(fig)

    print("analysis done")
    for key in cis:
        e = cis[key].get("mmr05_minus_lastn_b50") or {}
        d = cis[key].get("dilution_mmr05_b20_minus_b200") or {}
        print(f"{key}: MMR-LastN B50 {e.get('mean_diff_pp', float('nan')):+.2f}pp "
              f"{[round(c, 2) for c in e.get('ci95_pp', [])]} | "
              f"dilution B20-B200 {d.get('mean_diff_pp', float('nan')):+.2f}pp "
              f"{[round(c, 2) for c in d.get('ci95_pp', [])]}")


if __name__ == "__main__":
    main()
