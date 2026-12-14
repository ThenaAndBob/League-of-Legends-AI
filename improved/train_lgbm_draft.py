"""
LightGBM + the draft model's prediction (draft_model.py) as one extra input.

The draft input is the draft advantage of team 1 in log-odds (side advantage left out; the classifier
has the side itself). Training games use OUT-OF-FOLD draft predictions, validation/test games the draft
model trained on all training games, so LightGBM learns how much to trust the draft on games the draft
model didn't see. Same settings, split and early stopping as train_lgbm.py; all its other inputs kept.

    python3 improved/draft_model.py          (first: writes data/draft_preds.csv)
    python3 improved/train_lgbm_draft.py     -> models/lgbm_draft/, predictions/lgbm_draft.csv
    python3 improved/train_lgbm_draft.py --rolling
        uses the monthly walk-forward draft model instead (draft_rolling.py, data/draft_rolling_preds.csv)
        -> models/lgbm_draft_rolling/, predictions/lgbm_draft_rolling.csv.  Games before 2019 have no
        draft value (blank: LightGBM treats it as missing).
"""
import os
import sys

import lightgbm as lgb
import pandas as pd

from common import (HERE, TRAIN_END, load_games, metrics, model_folder, recency_weights, save_predictions, split,
                    symmetric_predict, with_extra, write_info)
from train_lgbm import PARAMS
import numpy as np

ROLLING = "--rolling" in sys.argv
PREDS = os.path.join(HERE, "data", "draft_rolling_preds.csv" if ROLLING else "draft_preds.csv")


def draft_extra():
    if not os.path.exists(PREDS):
        sys.exit(f"{PREDS} not found: run {'draft_rolling.py' if ROLLING else 'draft_model.py'} first.")
    d = pd.read_csv(PREDS)
    by_swap = {s: d[d["swap"] == s].drop(columns="swap").drop_duplicates("gameid").set_index("gameid") for s in (0, 1)}

    def extra(df, swap):
        e = by_swap[int(swap)].reindex(df["gameid"]).reset_index(drop=True)
        n = int(e["draft_t1"].isna().sum())
        if n:
            print(f"  {n:,} games have no draft prediction: left blank (LightGBM treats it as missing)")
        return e
    return extra


def main():
    name = "lgbm_draft_rolling" if ROLLING else "lgbm_draft"
    extra = draft_extra()
    train, val, test = split(load_games())
    X, y = with_extra(train, extra)
    w = np.concatenate([recency_weights(train["date"], TRAIN_END)] * 2)
    Xv, yv = with_extra(val, extra)
    booster = lgb.train(PARAMS, lgb.Dataset(X, y, weight=w), num_boost_round=5000, valid_sets=[lgb.Dataset(Xv, yv)],
                        callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(200)])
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
    print("draft_t1 rank by gain:", int(np.where(imp["feature"].to_numpy() == "draft_t1")[0][0]) + 1, "of", len(imp))
    write_info(name, "LightGBM on the new features + " + ("monthly walk-forward draft-model prediction" if ROLLING
                                                          else "out-of-fold draft-model prediction"),
               {"model.txt": "LightGBM booster (needs data/draft_preds.csv-style draft_t1 input)",
                "feature_importance.csv": "total gain per feature"},
               settings={**PARAMS, "num_boost_round": 5000, "early_stopping": 200,
                         "best_iteration": booster.best_iteration, "recency_half_life_days": 365, "draft_input": "draft_t1"},
               val_metrics=mv, sets=(train, val, test))


if __name__ == "__main__":
    main()
