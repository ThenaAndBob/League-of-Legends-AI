"""
Gold-chain regressors (predict gold/xp/cs/kill differences at 10/15/20 from pre-game
features), but stacked WITHOUT leakage:

  - training games get OUT-OF-FOLD predictions: 5 folds, each fold predicted by a
    model that never saw it. So the classifier learns how much to trust these
    predictions on games they weren't trained on, like at prediction time.
  - validation/test games get predictions from a model trained on all training games.

One multi-output net (same shape as the original Regressor) instead of three, with a
masked loss so games from leagues without snapshot data still count for other targets.

Output: improved/data/gold_chain_preds.csv  (gameid, swap, pred_* columns)
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import HERE, TARGETS, Scaler, load_games, oriented, split

torch.manual_seed(0)
np.random.seed(0)
N_FOLDS = 5
EPOCHS = 20
PATIENCE = 3


class Regressor(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 1024), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(1024, 256), nn.ReLU(),
            nn.Linear(256, n_out),
        )

    def forward(self, x):
        return self.net(x)


def masked_mse(pred, target):
    m = ~torch.isnan(target)
    return ((pred - torch.nan_to_num(target)) ** 2 * m).sum() / m.sum().clamp(min=1)


def fit(X, T, seed):
    """Train on (X, T); early stopping on a random 10% inner holdout."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    hold, tr = idx[: len(X) // 10], idx[len(X) // 10:]
    xs = Scaler().fit(X[tr])
    t_mean, t_std = np.nanmean(T[tr], 0), np.nanstd(T[tr], 0) + 1e-8
    Xt = torch.tensor(xs.transform(X), dtype=torch.float32)
    Tt = torch.tensor((T - t_mean) / t_std, dtype=torch.float32)
    model = Regressor(X.shape[1], T.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-4)
    best, best_state, bad = np.inf, None, 0
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.tensor(rng.permutation(tr))
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            loss = masked_mse(model(Xt[b]), Tt[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            h = masked_mse(model(Xt[hold]), Tt[hold]).item()
        if h < best - 1e-4:
            best, best_state, bad = h, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    print(f"    stopped at epoch {epoch + 1}, holdout MSE (standardised) {best:.4f}", flush=True)

    def predict(Xn):
        model.eval()
        with torch.no_grad():
            z = model(torch.tensor(xs.transform(Xn), dtype=torch.float32)).numpy()
        return z * t_std + t_mean
    return predict


def both_orientations(df):
    Xb, _, Tb = oriented(df, False)
    Xr, _, Tr = oriented(df, True)
    return Xb.to_numpy(float), Xr.to_numpy(float), Tb, Tr


def frame(df, swap, P):
    out = pd.DataFrame(P, columns=["pred_" + t.replace("target_", "") for t in TARGETS])
    out.insert(0, "swap", int(swap))
    out.insert(0, "gameid", df["gameid"].to_numpy())
    return out


def main():
    train, val, test = split(load_games())
    Xb, Xr, Tb, Tr = both_orientations(train)
    n = len(train)
    print(f"train games {n:,}, targets available on "
          f"{(~np.isnan(Tb).all(1)).mean():.0%} of them")

    oof_b, oof_r = np.zeros_like(Tb), np.zeros_like(Tr)
    folds = np.random.default_rng(1).integers(0, N_FOLDS, n)   # by game: both orientations share a fold
    for k in range(N_FOLDS):
        print(f"  fold {k + 1}/{N_FOLDS}", flush=True)
        tr, ho = folds != k, folds == k
        pred = fit(np.vstack([Xb[tr], Xr[tr]]), np.vstack([Tb[tr], Tr[tr]]), seed=k)
        oof_b[ho], oof_r[ho] = pred(Xb[ho]), pred(Xr[ho])

    print("  full model (for val/test)", flush=True)
    pred = fit(np.vstack([Xb, Xr]), np.vstack([Tb, Tr]), seed=99)
    parts = [frame(train, False, oof_b), frame(train, True, oof_r)]
    for d in (val, test):
        db, dr, _, _ = both_orientations(d)
        parts += [frame(d, False, pred(db)), frame(d, True, pred(dr))]

    # how good are the regressors on validation games? (R^2 per target, blue orientation)
    _, _, Tv, _ = both_orientations(val)
    Pv = pred(both_orientations(val)[0])
    for j, t in enumerate(TARGETS):
        m = ~np.isnan(Tv[:, j])
        r2 = 1 - np.mean((Pv[m, j] - Tv[m, j]) ** 2) / np.var(Tv[m, j])
        print(f"    val R^2 {t.replace('target_', ''):>16}: {r2:.3f}")

    out = pd.concat(parts, ignore_index=True)
    path = os.path.join(HERE, "data", "gold_chain_preds.csv")
    out.to_csv(path, index=False)
    print(f"  wrote {path}")


if __name__ == "__main__":
    main()
