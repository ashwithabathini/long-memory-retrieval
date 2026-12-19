"""v2 learned ranker: SASRec-style causal transformer fed by each memory method.

Protocol (comparable to v1; only the ranker changes):
  - Temporal leave-last-out on positives (rating>=4); last positive is the
    test target; everything before it is history.
  - SASRec trained on histories EXCLUDING the test target. The last history
    item is the validation target for early stopping: training sequences are
    truncated before it, and validation scores it from the truncated input.
  - Model: item embedding dim 64 (tied output), learned positional
    embeddings, max_len 200, 2 causal transformer layers, 2 heads,
    dropout 0.2, full-softmax cross-entropy over all items, Adam lr 1e-3,
    batch 256, up to 80 epochs, early stopping (patience 10) on validation
    Recall@10 with full ranking.
  - Test: each memory method's selected events (selection identical to v1,
    see v2_common.UserSelector) are fed in chronological order; candidates
    are scored by dot product with the final-position representation; full
    ranking over all non-history items.
  - Caveat (stated in WEEK2_REPORT.md): the ranker is trained on contiguous
    histories but tested on selected memory subsets, an input-distribution
    shift. This mirrors deployment of a pretrained sequence ranker behind a
    memory compressor; a memory-augmented training variant is v3 work.

Usage: python run_v2_sasrec.py movielens|amazon
Outputs: results/v2_<dataset>_sasrec_records.csv,
         results/v2_<dataset>_sasrec_train.json (val curve, best epoch)
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_v1 import rank_metrics  # noqa: E402
from v2_common import (  # noqa: E402
    BUDGETS,
    METHODS,
    RESULTS_DIR,
    SEED,
    UserSelector,
    build_embeddings_from_seqs,
    load_amazon,
    load_movielens,
    seen_mask,
    user_strata,
)

MAX_LEN = 200
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 2
DROPOUT = 0.2
LR = 1e-3
BATCH = 256
# Epoch cap raised from the planned ~80 to 200: at batch 256 there are only
# ~20 optimizer steps per epoch on MovieLens, and validation Recall@10 was
# still climbing slowly at epoch 4 (0.043) with loss ~7.06, so an 80-epoch
# cap risked an underfit ranker. Early stopping on validation Recall@10
# (patience 15) decides the actual stopping point; disclosed in
# WEEK2_REPORT.md as a protocol deviation.
MAX_EPOCHS = 200
PATIENCE = 15
INFER_BATCH = 512


class SASRecBlock(nn.Module):
    """Pre-norm causal transformer block with an explicit finite attention
    mask (future positions and padding keys get -1e9, never -inf, so no
    NaNs arise at padding positions)."""

    def __init__(self, d_model=D_MODEL):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, N_HEADS, dropout=DROPOUT, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(),
            nn.Dropout(DROPOUT), nn.Linear(4 * d_model, d_model),
        )
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x, attn_mask, pad_mask):
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + self.drop(attn_out)
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        x = x + self.drop(self.ffn(self.norm2(x)))
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return x


class SASRec(nn.Module):
    def __init__(self, n_items, d_model=D_MODEL, max_len=MAX_LEN):
        super().__init__()
        self.n_items = n_items
        self.d_model = d_model
        self.max_len = max_len
        # token 0 = padding; item i (0-based) -> token i+1
        self.item_emb = nn.Embedding(n_items + 1, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([SASRecBlock(d_model) for _ in range(N_LAYERS)])
        self.final_norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(DROPOUT)
        # standard SASRec-scale init; default N(0,1) embeddings make the
        # full-softmax logits explode (initial CE ~32 instead of ~ln(n_items))
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

    def encode_all(self, tokens):
        B, L = tokens.shape
        # absolute positions: the most recent token is always position
        # max_len-1, so shorter (dynamically padded) batches give identical
        # representations to full-length padding
        pos = (torch.arange(L, device=tokens.device) + (self.max_len - L)).unsqueeze(0).expand(B, L)
        pad_mask = tokens == 0
        x = self.drop(self.item_emb(tokens) + self.pos_emb(pos))
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=tokens.device), diagonal=1)
        # combined additive mask (B, L, L): block future keys and padding keys
        blocked = causal.unsqueeze(0) | pad_mask.unsqueeze(1)
        attn_mask = torch.where(
            blocked, torch.full_like(blocked, -1e9, dtype=torch.float32),
            torch.zeros((), dtype=torch.float32, device=tokens.device),
        ).repeat_interleave(N_HEADS, dim=0)  # (B*heads, L, L) for MHA
        for block in self.blocks:
            x = block(x, attn_mask, pad_mask)
        return self.final_norm(x)

    def encode(self, tokens):
        """tokens: (B, L) long, left-padded with 0. Returns final-position reps (B, d)."""
        return self.encode_all(tokens)[:, -1, :]

    def scores(self, tokens):
        """(B, n_items) scores by dot product with tied item embeddings."""
        h = self.encode(tokens)
        return h @ self.item_emb.weight[1:].T


def pad_batch(seqs_tokens, max_len=MAX_LEN):
    """Left-pad token lists to the batch's longest sequence (capped at
    max_len, most recent kept). Positional indices are absolute (see
    encode_all), so results are identical to padding every batch to
    max_len; dynamic length only saves compute."""
    seqs = [s[-max_len:] for s in seqs_tokens]
    L = max(len(s) for s in seqs)
    out = np.zeros((len(seqs), L), dtype=np.int64)
    for i, s in enumerate(seqs):
        out[i, L - len(s):] = s
    return torch.from_numpy(out)


def train_sasrec(seqs, n_items, seed=SEED, ckpt_path=None):
    """Train on histories truncated before the last history item.

    Training: shifted next-item prediction with full-softmax CE on every
    position of the truncated sequence. Validation: predict the last
    history item from the truncated sequence (full ranking, items in the
    input excluded). Returns (model, train_info).

    Checkpointing: after every epoch the best state, optimizer state, and
    val curve are written to ckpt_path; if that file exists on entry,
    training resumes from the next epoch (a runtime restart during the
    first v2 attempt killed training at epoch 2 with no checkpoint).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    users = sorted(seqs, key=str)
    train_inputs, val_inputs, val_targets, val_seen = [], [], [], []
    for u in users:
        items, _ = seqs[u]
        hist = items[:-1]              # excludes test target
        trunc = hist[:-1]              # excludes validation target
        val_target = int(hist[-1])
        train_inputs.append([int(i) + 1 for i in trunc])
        val_inputs.append([int(i) + 1 for i in trunc])
        val_targets.append(val_target)
        val_seen.append(set(int(i) for i in trunc))

    model = SASRec(n_items)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best_val, best_state, best_epoch, bad_epochs = -1.0, None, -1, 0
    val_curve = []
    start_epoch = 0
    rng = np.random.default_rng(seed)
    if ckpt_path and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["opt_state"])
        best_val, best_state = ckpt["best_val"], ckpt["best_state"]
        best_epoch, bad_epochs = ckpt["best_epoch"], ckpt["bad_epochs"]
        val_curve = ckpt["val_curve"]
        start_epoch = ckpt["last_epoch"] + 1
        print(f"resumed from checkpoint: last epoch {ckpt['last_epoch']}, "
              f"best val {best_val:.4f} at epoch {best_epoch}", flush=True)

    def validate():
        model.eval()
        hits = 0
        with torch.no_grad():
            for s in range(0, len(val_inputs), INFER_BATCH):
                batch = pad_batch(val_inputs[s:s + INFER_BATCH])
                sc = model.scores(batch).numpy()
                for j in range(sc.shape[0]):
                    u_idx = s + j
                    row = sc[j].copy()
                    row[list(val_seen[u_idx])] = -np.inf
                    hit, _, _ = rank_metrics(row, val_targets[u_idx])
                    hits += hit
        return hits / len(val_inputs)

    # length-grouped batches (shuffled batch order each epoch): same
    # objective, far less padding compute on this CPU
    by_len = sorted(range(len(train_inputs)), key=lambda i: len(train_inputs[i]))
    len_batches = [by_len[s:s + BATCH] for s in range(0, len(by_len), BATCH)]

    for epoch in range(start_epoch, MAX_EPOCHS):
        model.train()
        batch_order = rng.permutation(len(len_batches))
        total_loss, n_batches = 0.0, 0
        for bi in batch_order:
            idxs = len_batches[bi]
            batch_seqs = [train_inputs[i] for i in idxs]
            # shifted targets: predict token t+1 from position t
            inputs = [seq[:-1] for seq in batch_seqs]
            targets = [seq[1:] for seq in batch_seqs]
            L = min(MAX_LEN, max(len(a) for a in inputs))
            x = np.zeros((len(inputs), L), dtype=np.int64)
            y = np.full((len(inputs), L), -100, dtype=np.int64)
            for i, (a, b) in enumerate(zip(inputs, targets)):
                a, b = a[-L:], b[-L:]
                x[i, L - len(a):] = a
                y[i, L - len(b):] = b
            x_t, y_t = torch.from_numpy(x), torch.from_numpy(y)
            reps = model.encode_all(x_t)                       # (B, L, d)
            # full-softmax CE at valid target positions only (padding
            # positions carry no loss; gathering them first is a pure
            # compute saving, the objective is unchanged)
            valid = y_t > 0
            reps_v = reps[valid]                               # (n_valid, d)
            logits = reps_v @ model.item_emb.weight[1:].T      # (n_valid, n_items)
            loss = nn.functional.cross_entropy(logits, y_t[valid] - 1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1
        val_r10 = validate()
        val_curve.append({"epoch": epoch, "train_loss": total_loss / max(n_batches, 1),
                          "val_recall10": val_r10})
        print(f"epoch {epoch}: loss {total_loss / max(n_batches, 1):.4f} val R@10 {val_r10:.4f}",
              flush=True)
        if val_r10 > best_val:
            best_val, best_epoch, bad_epochs = val_r10, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
        if ckpt_path:
            torch.save({
                "model_state": model.state_dict(), "opt_state": opt.state_dict(),
                "best_state": best_state, "best_val": best_val,
                "best_epoch": best_epoch, "bad_epochs": bad_epochs,
                "val_curve": val_curve, "last_epoch": epoch,
            }, ckpt_path)
        if bad_epochs >= PATIENCE:
            print(f"early stop at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    info = {"best_epoch": best_epoch, "best_val_recall10": best_val, "val_curve": val_curve}
    return model, info


def evaluate_sasrec(model, dataset, emb, strata, rng):
    """Score every (user, method, budget) with the trained ranker."""
    model.eval()
    n_items = dataset["n_items"]
    jobs = []  # (user, method, budget, rep, tokens, events_read)
    meta = {}
    for user, (items, ts) in sorted(dataset["seqs"].items(), key=lambda kv: str(kv[0])):
        hist_idx, target_idx = items[:-1], int(items[-1])
        sel_engine = UserSelector(hist_idx, emb)
        meta[user] = {"target": target_idx, "mask": seen_mask(hist_idx, n_items)}
        for budget in BUDGETS:
            for method in METHODS:
                if method == "full" and budget != BUDGETS[0]:
                    continue
                reps = 3 if method == "random" else 1
                for rep in range(reps):
                    sel = sel_engine.select(method, budget, rng)
                    tokens = [int(hist_idx[p]) + 1 for p in sel]
                    jobs.append((user, method, budget, rep, tokens, len(sel)))

    records = []
    with torch.no_grad():
        for s in range(0, len(jobs), INFER_BATCH):
            chunk = jobs[s:s + INFER_BATCH]
            batch = pad_batch([j[4] for j in chunk])
            sc = model.scores(batch).numpy()
            for j, (user, method, budget, rep, tokens, n_read) in enumerate(chunk):
                row = sc[j].copy()
                row[meta[user]["mask"]] = -np.inf
                hit, ndcg, mrr = rank_metrics(row, meta[user]["target"])
                records.append({
                    "user": user, "dataset": dataset["name"], "ranker": "sasrec",
                    "method": method, "budget": budget, "rep": rep,
                    "recall10": hit, "ndcg10": ndcg, "mrr10": mrr,
                    "events_read": n_read, **strata[user],
                })
    return records


def main():
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "movielens"
    min_history = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    suffix = "" if min_history == 20 else f"_min{min_history}"
    torch.set_num_threads(4)
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    dataset = load_movielens() if dataset_name == "movielens" else load_amazon(min_history=min_history)
    emb = build_embeddings_from_seqs(dataset["seqs"], dataset["n_items"])
    strata = user_strata(dataset, emb)
    print(f"{dataset_name}: {len(dataset['seqs'])} users, {dataset['n_items']} items")

    ckpt_path = os.path.join(RESULTS_DIR, f"v2_{dataset_name}_sasrec_ckpt{suffix}.pt")
    model, info = train_sasrec(dataset["seqs"], dataset["n_items"], ckpt_path=ckpt_path)
    print(f"trained: best epoch {info['best_epoch']}, val R@10 {info['best_val_recall10']:.4f}, "
          f"{time.time() - t0:.0f}s")
    with open(os.path.join(RESULTS_DIR, f"v2_{dataset_name}_sasrec_train{suffix}.json"), "w") as f:
        json.dump(info, f, indent=2)

    rng = np.random.default_rng(SEED)
    records = evaluate_sasrec(model, dataset, emb, strata, rng)
    df = pd.DataFrame(records)
    out = os.path.join(RESULTS_DIR, f"v2_{dataset_name}_sasrec_records{suffix}.csv")
    df.to_csv(out, index=False)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f"wrote {out} ({len(df)} rows), total {time.time() - t0:.0f}s")
    print(df.groupby(["method", "budget"]).recall10.mean().unstack().round(4))


if __name__ == "__main__":
    main()
