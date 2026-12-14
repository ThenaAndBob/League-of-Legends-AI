"""
LightGBM WITHOUT draft information: for betting before champion select.

The other models use the champions picked (champion win rate on the patch, champion games, player-on-
champion record), which are only known once the draft is done. This model drops those 4 features
(x3 columns: team 1, team 2, difference) and keeps only what's known before the draft:
team and player Elo, form, rest, roster continuity, team win rate on the patch, head-to-head,
series score, playoffs / international / game number, and side.

Note: side, game_in_series and series_wins are known before each game's draft, but for games 2+
of a series they're only known once the earlier games are over (fine for betting between maps;
for a pre-match series price use game 1).

Same settings, split and early stopping as train_lgbm.py.
    python3 improved/train_lgbm_nodraft.py   ->  models/lgbm_nodraft/, predictions/lgbm_nodraft.csv
"""
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import (TRAIN_END, augmented, load_games, metrics, model_folder, recency_weights, save_predictions,
                    split, symmetric_predict, write_info)
from train_lgbm import PARAMS

DRAFT = ("champ_wr_mean", "champ_log_games", "player_champ_log_games", "player_champ_wr")


def no_draft(X):
    return X[[c for c in X.columns if not c.endswith(DRAFT)]]


def main():
    name = "lgbm_nodraft"
    train, val, test = split(load_games())
    X, y, _ = augmented(train)
    X = no_draft(X)
    w = np.concatenate([recency_weights(train["date"], TRAIN_END)] * 2)
    Xv, yv, _ = augmented(val)
    Xv = no_draft(Xv)
    print(f"{X.shape[1]} features (draft features removed)")

    booster = lgb.train(PARAMS, lgb.Dataset(X, y, weight=w), num_boost_round=5000,
                        valid_sets=[lgb.Dataset(Xv, yv)],
                        callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(200)])
    print(f"best iteration {booster.best_iteration}")
    folder = model_folder(name)
    booster.save_model(os.path.join(folder, "model.txt"), num_iteration=booster.best_iteration)

    fn = lambda Xdf: booster.predict(Xdf[X.columns], num_iteration=booster.best_iteration)
    pv, pt = symmetric_predict(fn, val), symmetric_predict(fn, test)
    mv = metrics(val["blue_win"], pv)
    print(name, "best val", {k: round(v, 4) for k, v in mv.items()})
    save_predictions(name, (val, test), pv, pt)
    pd.DataFrame({"feature": X.columns, "gain": booster.feature_importance("gain")}).sort_values(
        "gain", ascending=False).to_csv(os.path.join(folder, "feature_importance.csv"), index=False)
    write_info(name, "LightGBM on the new features WITHOUT draft information (champions): for pre-draft betting",
               {"model.txt": "LightGBM booster, trimmed to the best iteration; p = booster.predict(X[booster.feature_name()]), "
                             "averaged over both side orientations (common.symmetric_predict)",
                "feature_importance.csv": "total gain per feature"},
               settings={**PARAMS, "num_boost_round": 5000, "early_stopping": 200,
                         "best_iteration": booster.best_iteration, "recency_half_life_days": 365,
                         "removed_features": list(DRAFT), "gold_chain_inputs": False},
               val_metrics=mv, sets=(train, val, test))


if __name__ == "__main__":
    main()
