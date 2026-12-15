"""
Logistic regression on team Elo + the margin ratings (data/margin_features.csv, difference columns only):
the simple reference the referee measured. Fit on training games from 2022 (before 2025-07; the ratings need
some history), C chosen on 2025 H2.
    python3 improved/train_logreg_margin.py   -> predictions/logreg_elo_margin.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import HERE, load_games, log_loss, metrics, model_folder, save_predictions, split, write_info

FROM = pd.Timestamp("2022-01-01")


def design(df, M):
    m = M.reindex(df["gameid"]).reset_index(drop=True)
    cols = [c for c in m.columns if c.startswith("margin_") and not c.endswith("_sd")]
    X = m[cols].copy()
    X["elo_diff"] = (df["blue_elo"] - df["red_elo"]).to_numpy() / 100
    return X


def main():
    M = pd.read_csv(os.path.join(HERE, "data", "margin_features.csv"))
    M = M[M["swap"] == 0].drop(columns="swap").set_index("gameid")
    train, val, test = split(load_games())
    train = train[train["date"] >= FROM]
    X, Xv, Xt = design(train, M), design(val, M), design(test, M)
    best = None
    for C in [0.001, 0.01, 0.1, 1.0]:
        lr = LogisticRegression(C=C, max_iter=2000).fit(X, train["blue_win"])
        ll = log_loss(val["blue_win"].to_numpy(), lr.predict_proba(Xv)[:, 1])
        print(f"  C={C}: val log loss {ll:.4f}")
        if best is None or ll < best[0]:
            best = (ll, C, lr)
    _, C, lr = best
    pv, pt = lr.predict_proba(Xv)[:, 1], lr.predict_proba(Xt)[:, 1]   # intercept = blue-side advantage
    mv = metrics(val["blue_win"], pv)
    print("logreg_elo_margin best val", {k: round(v, 4) for k, v in mv.items()}, "C", C)
    save_predictions("logreg_elo_margin", (val, test), pv, pt)
    model_folder("logreg_elo_margin")
    write_info("logreg_elo_margin", "Logistic regression on Elo difference + margin-rating differences",
               {}, settings={"C": C, "fit_from": str(FROM.date()),
                             "coef": dict(zip(X.columns, np.round(lr.coef_[0], 4).tolist())),
                             "intercept": float(lr.intercept_[0])}, val_metrics=mv, sets=(train, val, test))


if __name__ == "__main__":
    main()
