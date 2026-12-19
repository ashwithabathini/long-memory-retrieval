import numpy as np

from run_v1 import mmr_select, rank_metrics, select_memory


def test_mmr_returns_budget_unique():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(30, 8))
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    rel = emb @ emb[0]
    sim = emb @ emb.T
    sel = mmr_select(rel, sim, 10, 0.7)
    assert len(sel) == 10 and len(set(sel)) == 10


def test_hybrid_split_sizes():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(200, 8))
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    hist_idx = np.arange(100)
    sel = select_memory("hybrid_topk", hist_idx, emb, 50, rng)
    assert len(sel) == 50
    recent = set(range(75, 100))
    assert recent.issubset(set(sel))


def test_lastn_is_most_recent():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(50, 4))
    sel = select_memory("lastn", np.arange(40), emb, 10, rng)
    assert sel == list(range(30, 40))


def test_genre_vectors_nonzero():
    import pandas as pd

    from run_v1 import genre_vectors

    movies = pd.DataFrame(
        {"item": [1, 2], "title": ["A", "B"], "genres": ["Action|Comedy", "Drama"]}
    )
    gv = genre_vectors(movies, [1, 2])
    assert gv.sum() == 3
    assert (gv.sum(axis=1) > 0).all()


def test_candidate_exclusion():
    from run_v1 import score_from_sims

    sims_all = np.array([[0.9, 0.1], [0.8, 0.2], [0.0, 0.5]])
    seen = np.array([True, False, False])
    scores = score_from_sims(sims_all, [0, 1], seen)
    assert scores[0] == -np.inf
    assert np.argmax(scores) == 1


def test_bootstrap_pairing():
    import pandas as pd

    from analyze_v1 import paired_ci

    rng = np.random.default_rng(0)
    piv = pd.DataFrame({"a": [1.0, 0.0, 1.0, 0.0], "b": [0.0, 0.0, 0.0, 0.0]})
    out = paired_ci(piv, "a", "b", rng)
    assert out["mean_diff"] == 0.5
    assert out["ci95"][0] <= 0.5 <= out["ci95"][1]
    same = paired_ci(piv, "a", "a", rng)
    assert same["mean_diff"] == 0.0 and same["ci95"] == [0.0, 0.0]


def test_rank_metrics_hit_and_miss():
    scores = np.array([0.1, 0.9, 0.5, 0.2])
    hit, ndcg, mrr = rank_metrics(scores, 1)
    assert hit == 1 and ndcg == 1.0 and mrr == 1.0
    hit, ndcg, mrr = rank_metrics(scores, 0, k=2)
    assert hit == 0 and ndcg == 0.0
