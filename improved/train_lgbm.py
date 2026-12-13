"""
Gradient-boosted trees (LightGBM) on the same features, same time split, same
side-swap augmentation and recency weights. Early stopping on validation log loss.

Usage:  python train_lgbm.py           -> predictions/lgbm.csv
        python train_lgbm.py --gold    -> predictions/lgbm_gold.csv
"""
import os
import sys

import lightgbm as lgb
import numpy as np

from common import (HERE, TRAIN_END, gold_chain_extra, load_games, metrics, recency_weights,
                    save_predictions, split, symmetric_predict, with_extra)

PARAMS = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, seed=0)


def main():
    use_gold = "--gold" in sys.argv
    name = "lgbm_gold" if use_gold else "lgbm"
    extra = gold_chain_extra() if use_gold else None

    train, val, test = split(load_games())
    X, y = with_extra(train, extra)
    w = np.concatenate([recency_weights(train["date"], TRAIN_END)] * 2)
    Xv, yv = with_extra(val, extra)

    booster = lgb.train(PARAMS, lgb.Dataset(X, y, weight=w), num_boost_round=5000,
                        valid_sets=[lgb.Dataset(Xv, yv)],
                        callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(200)])
    print(f"best iteration {booster.best_iteration}")
    os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
    booster.save_model(os.path.join(HERE, "models", f"{name}.txt"))

    fn = lambda Xdf: booster.predict(Xdf[X.columns], num_iteration=booster.best_iteration)
    pv, pt = symmetric_predict(fn, val, extra), symmetric_predict(fn, test, extra)
    print(name, "best val", {k: round(v, 4) for k, v in metrics(val["blue_win"], pv).items()})

    imp = sorted(zip(X.columns, booster.feature_importance("gain")), key=lambda t: -t[1])[:12]
    print("top features by gain:", ", ".join(f"{c}" for c, _ in imp))
    save_predictions(name, (val, test), pv, pt)


if __name__ == "__main__":
    main()
