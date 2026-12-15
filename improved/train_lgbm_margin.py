"""
LightGBM + the margin ratings (margin_ratings.py -> data/margin_features.csv) as extra inputs.

Same settings, split, recency weights and early stopping as train_lgbm_nodraft.py / train_lgbm_draft.py --rolling.

    python3 improved/train_lgbm_margin.py nodraft         -> lgbm_nodraft_margin        (pre-draft)
    python3 improved/train_lgbm_margin.py draft_rolling   -> lgbm_draft_rolling_margin  (+ walk-forward draft value)
    add --players for *_margin_players (also data/margin_player_features.csv);
    add --base to train the same model WITHOUT the margin inputs, saved as *_refit: a same-code, same-input
    reference (data/draft_rolling_preds.csv changed after predictions/lgbm_draft_rolling.csv was written).
"""
import argparse
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import (HERE, TRAIN_END, load_games, metrics, model_folder, recency_weights, save_predictions, split,
                    symmetric_predict, with_extra, write_info)
from train_lgbm import PARAMS
from train_lgbm_nodraft import DRAFT

MARGIN = os.path.join(HERE, "data", "margin_features.csv")
DRAFT_PREDS = os.path.join(HERE, "data", "draft_rolling_preds.csv")
PLAYERS = os.path.join(HERE, "data", "margin_player_features.csv")


def by_swap(path, what):
    if not os.path.exists(path):
        sys.exit(f"{path} not found: run {what} first.")
    d = pd.read_csv(path)
    return {s: d[d["swap"] == s].drop(columns="swap").drop_duplicates("gameid").set_index("gameid") for s in (0, 1)}


def make_extra(use_margin, use_draft, use_players=False):
    parts = []
    if use_margin:
        parts.append(by_swap(MARGIN, "margin_ratings.py"))
    if use_players:
        parts.append(by_swap(PLAYERS, "margin_players.py"))
    if use_draft:
        parts.append(by_swap(DRAFT_PREDS, "draft_rolling.py"))

    def extra(df, swap):
        cols = []
        for p in parts:
            e = p[int(swap)].reindex(df["gameid"]).reset_index(drop=True)
            cols.append(e)
        if use_margin:
            n = int(cols[0].iloc[:, 0].isna().sum())
            if n:
                sys.exit(f"{n} games have no margin features: rerun margin_ratings.py")
        return pd.concat(cols, axis=1) if cols else None
    return extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["nodraft", "draft_rolling"])
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--players", action="store_true", help="also the player-following ratings -> *_margin_players")
    a = ap.parse_args()
    use_draft = a.kind == "draft_rolling"
    name = f"lgbm_{a.kind}_" + ("refit" if a.base else "margin_players" if a.players else "margin")
    extra = make_extra(not a.base, use_draft, a.players and not a.base)
    if a.base and not use_draft:
        extra = None

    train, val, test = split(load_games())

    def X_of(df):
        if extra is None:
            from common import augmented
            X, y, _ = augmented(df)
        else:
            X, y = with_extra(df, extra)
        if not use_draft:
            X = X[[c for c in X.columns if not c.endswith(DRAFT)]]
        return X, y

    X, y = X_of(train)
    Xv, yv = X_of(val)
    w = np.concatenate([recency_weights(train["date"], TRAIN_END)] * 2)
    print(f"{name}: {X.shape[1]} features")
    booster = lgb.train(PARAMS, lgb.Dataset(X, y, weight=w), num_boost_round=5000, valid_sets=[lgb.Dataset(Xv, yv)],
                        callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(500)])
    print(f"best iteration {booster.best_iteration}")
    folder = model_folder(name)
    booster.save_model(os.path.join(folder, "model.txt"), num_iteration=booster.best_iteration)
    fn = lambda Xdf: booster.predict(Xdf[X.columns], num_iteration=booster.best_iteration)
    pv, pt = symmetric_predict(fn, val, extra), symmetric_predict(fn, test, extra)
    mv = metrics(val["blue_win"], pv)
    print(name, "best val", {k: round(v, 4) for k, v in mv.items()})
    save_predictions(name, (val, test), pv, pt)
    imp = pd.DataFrame({"feature": X.columns, "gain": booster.feature_importance("gain")}).sort_values("gain", ascending=False)
    imp.to_csv(os.path.join(folder, "feature_importance.csv"), index=False)
    print("top features:", ", ".join(imp["feature"].head(8)))
    write_info(name, f"LightGBM {'without' if a.kind == 'nodraft' else 'with'} draft information"
               + ("" if a.base else " + margin ratings (data/margin_features.csv)")
               + (" + player-following margin ratings (data/margin_player_features.csv)" if a.players and not a.base else "")
               + (" [same-code reference refit]" if a.base else ""),
               {"model.txt": "LightGBM booster", "feature_importance.csv": "total gain per feature"},
               settings={**PARAMS, "num_boost_round": 5000, "early_stopping": 200,
                         "best_iteration": booster.best_iteration, "recency_half_life_days": 365,
                         "margin_inputs": not a.base, "player_margin_inputs": a.players and not a.base, "draft_input": "draft_t1" if use_draft else None},
               val_metrics=mv, sets=(train, val, test))


if __name__ == "__main__":
    main()
