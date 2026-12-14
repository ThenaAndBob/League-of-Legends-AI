"""
LightGBM retrained every MONTH on all earlier games (walk-forward), instead of once on games up to June 2025.
Every validation (2025 H2) and test (2026) game is scored by a model trained only on games before its
month, so the model keeps up with new teams, players and metas, as it would in real use.

    python3 improved/train_lgbm_rolling.py                  plain features          -> lgbm_monthly
    python3 improved/train_lgbm_rolling.py --draft rolling  + pro-only draft value  -> lgbm_draft_monthly
                                                            (data/draft_rolling_preds.csv, draft_rolling.py)
    python3 improved/train_lgbm_rolling.py --draft soloq    + solo-queue + pro draft value -> lgbm_soloq_monthly
                                                            (data/draft_soloq_stack.csv, draft_soloq.py)

The draft value of every game, training games included, is itself walk-forward (from a draft model
trained only on games before that game's month), so LightGBM learns how far to trust an honest forecast.

Rounds are fixed (no early stopping is possible inside a walk-forward): the validation-chosen best
iteration of the matching once-trained model (lgbm / lgbm_draft_rolling). Those were chosen on 2025 H2,
so the VALIDATION scores here are slightly flattering; the 2026 TEST scores are honest.

Predictions go to predictions/<name>.csv (same layout as the other models), so compare_all.py and its
bootstrap test compare them on the same games.
"""
import argparse
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import (HERE, MODEL_DIR, load_games, metrics, model_folder, recency_weights, save_predictions, split,
                    symmetric_predict, with_extra, write_info)
from train_lgbm import PARAMS

DRAFT_FILES = {"rolling": os.path.join(HERE, "data", "draft_rolling_preds.csv"),
               "soloq": os.path.join(HERE, "data", "draft_soloq_stack.csv")}
NAMES = {None: "lgbm_monthly", "rolling": "lgbm_draft_monthly", "soloq": "lgbm_soloq_monthly"}
ROUNDS_FROM = {None: "lgbm", "rolling": "lgbm_draft_rolling", "soloq": "lgbm_draft_rolling"}


def draft_extra(kind):
    path = DRAFT_FILES[kind]
    if not os.path.exists(path):
        sys.exit(f"{path} not found: run {'draft_rolling.py' if kind == 'rolling' else 'draft_soloq.py'} first.")
    d = pd.read_csv(path)
    by_swap = {s: d[d["swap"] == s].drop(columns="swap").drop_duplicates("gameid").set_index("gameid") for s in (0, 1)}

    def extra(df, swap):
        return by_swap[int(swap)].reindex(df["gameid"]).reset_index(drop=True)
    return extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", choices=["rolling", "soloq"])
    a = ap.parse_args()
    name = NAMES[a.draft]
    t0 = time.time()
    with open(os.path.join(MODEL_DIR, ROUNDS_FROM[a.draft], "info.json"), encoding="utf-8") as f:
        rounds = int(json.load(f)["settings"]["best_iteration"])
    extra = draft_extra(a.draft) if a.draft else None
    games = load_games()
    train, val, test = split(games)
    scored = pd.concat([val, test])
    month = scored["date"].dt.to_period("M")
    print(f"{name}: {rounds} rounds (from models/{ROUNDS_FROM[a.draft]}), retrained monthly "
          f"{month.min()} .. {month.max()}")

    p = pd.Series(np.nan, index=scored.index)
    for m in sorted(month.unique()):
        start = m.start_time
        fit = games[games["date"] < start]
        rows = scored[month == m]
        X, y = with_extra(fit, extra)
        if a.draft:
            missing = int(X["draft_t1"].isna().sum() // 2)
        w = np.concatenate([recency_weights(fit["date"], start)] * 2)
        b = lgb.train(PARAMS, lgb.Dataset(X, y, weight=w), num_boost_round=rounds)
        fn = lambda Xdf, b=b, cols=list(X.columns): b.predict(Xdf[cols])
        p[rows.index] = symmetric_predict(fn, rows, extra)
        miss_now = ""
        if a.draft:
            e = extra(rows, False)["draft_t1"]
            miss_now = f"; draft value missing for {missing:,} training and {int(e.isna().sum())} scored games (blank)"
        print(f"  {m}: {len(rows):5,} games, trained on {len(fit):,}{miss_now}  ({time.time() - t0:.0f}s)", flush=True)

    pv, pt = p[val.index].to_numpy(), p[test.index].to_numpy()
    save_predictions(name, (val, test), pv, pt)
    mv, mt = metrics(val["blue_win"], pv), metrics(test["blue_win"], pt)
    print(f"{name}: validation {mv['log_loss']:.4f} (slightly flattering: rounds chosen on it), "
          f"test {mt['log_loss']:.4f}, accuracy {mt['accuracy']:.1%}")
    model_folder(name)
    write_info(name, f"LightGBM retrained monthly on all earlier games (walk-forward)"
               + (f", + {a.draft} draft value" if a.draft else ""),
               {"(predictions/" + name + ".csv)": "validation and test predictions; no single model is saved "
                "(one per month). For new games use the final models (train_final*.py)"},
               settings={**PARAMS, "num_boost_round": rounds, "rounds_from": ROUNDS_FROM[a.draft],
                         "refit": "monthly, on all games before the month", "recency_half_life_days": 365,
                         "draft_input": a.draft},
               val_metrics=mv, sets=(train, val, test), test_log_loss=mt["log_loss"])


if __name__ == "__main__":
    main()
