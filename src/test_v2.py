"""v2 tests: hybrid share sizes, chronological selection, embedding drift,
SASRec forward shape / causality / padding invariance, bootstrap pairing."""

import numpy as np
import pandas as pd

from v2_common import UserSelector, paired_ci, pivot_recall


def _toy_selector(h=100, n_items=200, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    emb = rng.normal(size=(n_items, dim))
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    hist_idx = np.arange(h)
    return UserSelector(hist_idx, emb), emb, hist_idx


def test_hybrid_share_sizes():
    sel_engine, _, _ = _toy_selector(h=100)
    rng = np.random.default_rng(0)
    for method, n_recent in [("hybrid25", 25), ("hybrid50", 50), ("hybrid75", 75)]:
        sel = sel_engine.select(method, 100, rng)
        assert len(sel) == 100
        assert set(range(100 - n_recent, 100)).issubset(set(sel))
    sel = sel_engine.select("hybrid25", 50, rng)  # 25% of 50 rounds to 12 or 13
    assert len(sel) == 50
    assert set(range(88, 100)).issubset(set(sel))


def test_selection_chronological_and_budgeted():
    sel_engine, _, _ = _toy_selector(h=80)
    rng = np.random.default_rng(0)
    for method in ["lastn", "topk", "mmr_0.5", "mmr_0.7", "hybrid25", "hybrid50", "hybrid75", "random"]:
        sel = sel_engine.select(method, 20, rng)
        assert sel == sorted(sel), method
        assert len(sel) == 20 and len(set(sel)) == 20, method
    assert sel_engine.select("full", 20, rng) == list(range(80))


def test_embedding_drift_definition():
    from v2_common import user_strata

    emb = np.eye(4, dtype=float)
    # first half all item 0, second half all item 1 -> orthogonal means -> drift 1
    seqs = {"u": (np.array([0, 0, 1, 1, 2]), np.array([0, 1, 2, 3, 4]))}
    dataset = {"seqs": seqs, "n_items": 4, "genre_vectors": None, "name": "toy"}
    st = user_strata(dataset, emb)
    assert abs(st["u"]["drift"] - 1.0) < 1e-9
    assert st["u"]["history_len"] == 4


def test_paired_ci_v2():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "user": [1, 1, 2, 2, 3, 3],
        "method": ["a", "b"] * 3,
        "budget": [50] * 6,
        "recall10": [1, 0, 1, 0, 0, 0],
    })
    piv = pivot_recall(df, budget=50)
    out = paired_ci(piv, "a", "b", rng)
    assert out["n_users"] == 3
    assert abs(out["mean_diff"] - 2 / 3) < 1e-9


def test_sasrec_forward_and_causality():
    import torch

    from run_v2_sasrec import SASRec, pad_batch

    torch.manual_seed(0)
    model = SASRec(n_items=50)
    model.eval()
    seq = [3, 7, 11, 5, 9]
    with torch.no_grad():
        s1 = model.scores(pad_batch([seq]))
        assert s1.shape == (1, 50)
        # causality: changing the last token must not change reps at earlier positions
        reps_a = model.encode_all(pad_batch([seq]))
        seq2 = seq[:-1] + [42]
        reps_b = model.encode_all(pad_batch([seq2]))
        assert torch.allclose(reps_a[0, :-1], reps_b[0, :-1], atol=1e-5)
        # batch independence: scoring alongside a longer sequence must not
        # change this sequence's scores (fixed-length left padding)
        s2 = model.scores(pad_batch([seq, list(range(1, 50))]))[0:1]
        assert torch.allclose(s1, s2, atol=1e-5)


def test_sasrec_training_smoke():
    import torch

    from run_v2_sasrec import SASRec, pad_batch

    torch.manual_seed(0)
    model = SASRec(n_items=30)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = pad_batch([[1, 2, 3, 4], [5, 6, 7, 8, 9]])
    y = torch.tensor([4, 9]) - 1  # next-item targets as item indices
    logits = model.scores(x)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    opt.step()
    assert np.isfinite(float(loss.item()))


if __name__ == "__main__":
    test_hybrid_share_sizes()
    test_selection_chronological_and_budgeted()
    test_embedding_drift_definition()
    test_paired_ci_v2()
    test_sasrec_forward_and_causality()
    test_sasrec_training_smoke()
    print("6/6 v2 tests passed")
