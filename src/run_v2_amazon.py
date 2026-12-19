"""v2 Amazon Beauty replication with the v1 fixed similarity ranker.

Same protocol as v1 (see v2_common): positives rating>=4, temporal
leave-last-out, SVD embeddings (dim 64) from training histories only,
query = mean of 5 most recent, methods/budgets identical to the SASRec
run so the two rankers are directly comparable on Amazon.

Primary cohort: users with >=21 positives (history >=20), matching v1.
If that cohort is under ~800 users, a secondary labelled cohort with
>=11 positives (history >=10) is also run; the >=21 cohort stays primary.

Drift on Amazon is embedding-based (1 - cosine between mean SVD embeddings
of the first and second history halves); see v2_common.user_strata.

Usage: python run_v2_amazon.py
Outputs: results/v2_amazon_sim_records.csv (+ v2_amazon_sim_records_min10.csv
         for the secondary cohort when triggered), results/v2_amazon_cohorts.json
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2_common import (  # noqa: E402
    RESULTS_DIR,
    SEED,
    build_embeddings_from_seqs,
    evaluate_similarity,
    load_amazon,
    user_strata,
)


def run_cohort(min_history, suffix):
    dataset = load_amazon(min_history=min_history)
    emb = build_embeddings_from_seqs(dataset["seqs"], dataset["n_items"])
    strata = user_strata(dataset, emb)
    rng = np.random.default_rng(SEED)
    records = evaluate_similarity(dataset, emb, strata, rng)
    df = pd.DataFrame(records)
    out = os.path.join(RESULTS_DIR, f"v2_amazon_sim_records{suffix}.csv")
    df.to_csv(out, index=False)
    print(f"min_history={min_history}: {len(dataset['seqs'])} users, "
          f"{dataset['n_items']} items -> {out}")
    print(df.groupby(["method", "budget"]).recall10.mean().unstack().round(4))
    return dataset, df


def main():
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    primary, _ = run_cohort(20, "")
    cohorts = {"primary_min_history": 20, "primary_n_users": len(primary["seqs"]),
               **primary["counts"], "n_items": primary["n_items"]}
    if len(primary["seqs"]) < 800:
        secondary, _ = run_cohort(10, "_min10")
        cohorts["secondary_min_history"] = 10
        cohorts["secondary_n_users"] = len(secondary["seqs"])
    with open(os.path.join(RESULTS_DIR, "v2_amazon_cohorts.json"), "w") as f:
        json.dump(cohorts, f, indent=2)
    print(f"done in {time.time() - t0:.0f}s; cohorts: {cohorts}")


if __name__ == "__main__":
    main()
