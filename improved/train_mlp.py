"""
Improved MLP classifier. Differences from punish_weakness.py:
  - plain BCE loss (a proper scoring rule -> honest probabilities), no punish_weakness term
  - recency sample weights instead of the patch-based weight
  - ReLU activations, inputs centred AND scaled
  - side-swap augmentation in training, symmetric averaging at prediction time
  - early stopping on VALIDATION log loss (the 2026 test set is never used to pick anything)
  - optional --gold: adds out-of-fold gold-chain predictions as inputs

Usage:  python train_mlp.py            -> predictions/mlp.csv
        python train_mlp.py --gold     -> predictions/mlp_gold.csv
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

from common import (HERE, TRAIN_END, Scaler, gold_chain_extra, load_games, metrics,
                    recency_weights, save_predictions, split, symmetric_predict, with_extra)

torch.manual_seed(0)
EPOCHS, PATIENCE, BATCH = 60, 6, 256


class Classifier(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def main():
    use_gold = "--gold" in sys.argv
    name = "mlp_gold" if use_gold else "mlp"
    extra = gold_chain_extra() if use_gold else None

    train, val, test = split(load_games())
    X, y = with_extra(train, extra)
    w = np.concatenate([recency_weights(train["date"], TRAIN_END)] * 2)
    sc = Scaler().fit(X)
    Xt = torch.tensor(sc.transform(X), dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    wt = torch.tensor(w / w.mean(), dtype=torch.float32)

    model = Classifier(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    def predict(Xdf):
        model.eval()
        with torch.no_grad():
            return torch.sigmoid(model(torch.tensor(sc.transform(Xdf[X.columns]), dtype=torch.float32))).numpy()

    best, best_state, bad = np.inf, None, 0
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss = (bce(model(Xt[b]), yt[b]) * wt[b]).mean()
            loss.backward()
            opt.step()
        pv = symmetric_predict(predict, val, extra)
        m = metrics(val["blue_win"], pv)
        print(f"epoch {epoch + 1:02d}  val log loss {m['log_loss']:.4f}  brier {m['brier']:.4f}  "
              f"acc {m['accuracy']:.4f}  ece {m['ece']:.4f}", flush=True)
        if m["log_loss"] < best - 1e-4:
            best, best_state, bad = m["log_loss"], {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
    torch.save({"state": best_state, "columns": list(X.columns), "mean": sc.mean, "std": sc.std},
               os.path.join(HERE, "models", f"{name}.pt"))

    pv, pt = symmetric_predict(predict, val, extra), symmetric_predict(predict, test, extra)
    print(name, "best val", {k: round(v, 4) for k, v in metrics(val["blue_win"], pv).items()})
    save_predictions(name, (val, test), pv, pt)


if __name__ == "__main__":
    main()
