"""
Simple baselines every real model has to beat:
  constant      - always predict the training-set blue-side win rate
  elo_only      - logistic regression on team Elo difference + side
  logreg_all    - logistic regression on all pre-game features
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

from common import (Scaler, augmented, load_games, metrics, oriented,
                    save_predictions, split, symmetric_predict)


def main():
    train, val, test = split(load_games())
    print(f"train {len(train):,}  val {len(val):,}  test {len(test):,} games")

    rate = train["blue_win"].mean()
    save_predictions("baseline_constant", (val, test), np.full(len(val), rate), np.full(len(test), rate))

    Xtr, ytr, _ = augmented(train)
    for name, cols in (("baseline_elo_only", ["diff_elo", "t1_is_blue"]), ("baseline_logreg_all", list(Xtr.columns))):
        sc = Scaler().fit(Xtr[cols])
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(Xtr[cols]), ytr)
        fn = lambda X: lr.predict_proba(sc.transform(X[cols]))[:, 1]
        pv, pt = symmetric_predict(fn, val), symmetric_predict(fn, test)
        print(name, "val", {k: round(v, 4) for k, v in metrics(val["blue_win"], pv).items()})
        save_predictions(name, (val, test), pv, pt)


if __name__ == "__main__":
    main()
