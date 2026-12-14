"""
Simple baselines every real model has to beat:
  constant      - always predict the training-set blue-side win rate
  elo_only      - logistic regression on team Elo difference + side
  logreg_all    - logistic regression on all pre-game features
"""
import json
import os
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression

from common import (Scaler, augmented, load_games, metrics, model_folder, oriented,
                    save_predictions, split, symmetric_predict, write_info)

DESCRIPTION = {
    "baseline_constant": "Always predict the training-set blue-side win rate",
    "baseline_elo_only": "Logistic regression on team Elo difference + side",
    "baseline_logreg_all": "Logistic regression on all new pre-game features",
}


def main():
    train, val, test = split(load_games())
    print(f"train {len(train):,}  val {len(val):,}  test {len(test):,} games")

    rate = train["blue_win"].mean()
    save_predictions("baseline_constant", (val, test), np.full(len(val), rate), np.full(len(test), rate))
    with open(os.path.join(model_folder("baseline_constant"), "model.json"), "w", encoding="utf-8") as f:
        json.dump({"p_blue": float(rate)}, f, indent=2)
    write_info("baseline_constant", DESCRIPTION["baseline_constant"],
               {"model.json": "p_blue: the probability predicted for every game"},
               val_metrics=metrics(val["blue_win"], np.full(len(val), rate)), sets=(train, val, test))

    Xtr, ytr, _ = augmented(train)
    for name, cols in (("baseline_elo_only", ["diff_elo", "t1_is_blue"]), ("baseline_logreg_all", list(Xtr.columns))):
        sc = Scaler().fit(Xtr[cols])
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(Xtr[cols]), ytr)
        fn = lambda X: lr.predict_proba(sc.transform(X[cols]))[:, 1]
        pv, pt = symmetric_predict(fn, val), symmetric_predict(fn, test)
        print(name, "val", {k: round(v, 4) for k, v in metrics(val["blue_win"], pv).items()})
        save_predictions(name, (val, test), pv, pt)
        with open(os.path.join(model_folder(name), "model.pkl"), "wb") as f:
            pickle.dump({"model": lr, "columns": cols, "mean": sc.mean, "std": sc.std}, f)
        write_info(name, DESCRIPTION[name],
                   {"model.pkl": "pickle of {model: sklearn LogisticRegression, columns, mean, std}; "
                                 "p = model.predict_proba((X[columns] - mean) / std)[:, 1], averaged over both "
                                 "side orientations (common.symmetric_predict)"},
                   settings={"C": 1.0, "max_iter": 2000, "side_swap_augmentation": True},
                   val_metrics=metrics(val["blue_win"], pv), sets=(train, val, test))


if __name__ == "__main__":
    main()
