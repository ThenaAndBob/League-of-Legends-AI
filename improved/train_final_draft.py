"""
FINAL LightGBMs for the two betting moments, trained on ALL games (no held-out score; see train_final.py):

  lgbm_nodraft_final   before champion select: no champion information at all
                       (same features as models/lgbm_nodraft; rounds = its validation best iteration)
  lgbm_draft_final     after champion select: all features + the draft model's draft advantage (draft_t1)
                       (same as models/lgbm_draft_rolling; rounds = its validation best iteration)
  lgbm_soloq_final     the same with the solo-queue + pro draft model's value instead (only once
                       draft_soloq.py has written data/draft_soloq_stack.csv; same rounds; new games get
                       their value from models/draft_soloq_final, draft_soloq.py --final)

lgbm_draft_final's training games get the WALK-FORWARD draft value (data/draft_rolling_preds.csv: each
game scored by a draft model trained only on earlier games), so LightGBM learns how far to trust an honest
draft forecast. Games before 2019 have none (blank; LightGBM treats it as missing). New games get theirs
from models/draft_final (draft_final.py), trained on everything up to the latest game.

    python3 improved/train_final_draft.py      (needs draft_rolling.py, train_lgbm_nodraft.py and
                                                train_lgbm_draft.py --rolling to have run)
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import MODEL_DIR, augmented, load_games, model_folder, recency_weights, with_extra, write_info
from train_final import NO_HOLDOUT, test_score
from train_lgbm import PARAMS
from train_lgbm_nodraft import no_draft

ROLLING = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "draft_rolling_preds.csv")
SOLOQ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "draft_soloq_stack.csv")


def rounds_of(name):
    path = os.path.join(MODEL_DIR, name, "info.json")
    if not os.path.exists(path):
        sys.exit(f"{path} not found: train {name} first.")
    with open(path, encoding="utf-8") as f:
        return int(json.load(f)["settings"]["best_iteration"])


def save(name, booster, X, games, end, description, ref, extra_settings):
    folder = model_folder(name)
    booster.save_model(os.path.join(folder, "model.txt"))
    pd.DataFrame({"feature": X.columns, "gain": booster.feature_importance("gain")}).sort_values(
        "gain", ascending=False).to_csv(os.path.join(folder, "feature_importance.csv"), index=False)
    write_info(name, description,
               {"model.txt": "LightGBM booster; p = booster.predict(X[booster.feature_name()]), averaged over both "
                             "side orientations (common.symmetric_predict)",
                "feature_importance.csv": "total gain per feature"},
               settings={**PARAMS, **extra_settings, "recency_half_life_days": 365, "recency_end": str(end.date())},
               sets=None, split="none: trained on every game (no validation or test set)",
               trained_on={"games": int(len(games)), "from": str(games["date"].min().date()), "to": str(end.date())},
               held_out_score=NO_HOLDOUT.format(ref=f"models/{ref}", score=test_score(ref)))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--soloq", action="store_true",
                    help="also train lgbm_soloq_final (off by default: solo queue tested no better, 2026-12-15)")
    soloq = ap.parse_args().soloq
    games = load_games()
    end = games["date"].max()
    w = np.concatenate([recency_weights(games["date"], end)] * 2)
    print(f"all games: {len(games):,}, {games['date'].min().date()} .. {end.date()}")

    # before the draft
    n = rounds_of("lgbm_nodraft")
    X, y, _ = augmented(games)
    X = no_draft(X)
    print(f"lgbm_nodraft_final: {X.shape[1]} features, {n} rounds")
    b = lgb.train(PARAMS, lgb.Dataset(X, y, weight=w), num_boost_round=n)
    save("lgbm_nodraft_final", b, X, games, end,
         "FINAL LightGBM without champion information, all games (for betting BEFORE champion select)",
         "lgbm_nodraft", {"num_boost_round": n, "removed_features": [
             "champ_wr_mean", "champ_log_games", "player_champ_log_games", "player_champ_wr"]})

    # after the draft
    if not os.path.exists(ROLLING):
        sys.exit(f"{ROLLING} not found: run draft_rolling.py first.")
    n = rounds_of("lgbm_draft_rolling")
    with_draft(games, w, end, ROLLING, n, "lgbm_draft_final",
               "FINAL LightGBM + walk-forward draft value, all games (for betting AFTER champion select); "
               "new games' draft value from models/draft_final")
    if not soloq:
        print("lgbm_soloq_final: not trained (pass --soloq; solo queue tested no better than pro-only)")
    elif os.path.exists(SOLOQ):
        with_draft(games, w, end, SOLOQ, n, "lgbm_soloq_final",
                   "FINAL LightGBM + walk-forward solo-queue + pro draft value, all games (AFTER champion "
                   "select); new games' draft value from models/draft_soloq_final")
    else:
        print(f"lgbm_soloq_final: not trained, {SOLOQ} doesn't exist yet (run draft_soloq.py once the "
              "solo-queue games are in)")


def with_draft(games, w, end, path, n, name, description):
    d = pd.read_csv(path)
    by_swap = {s: d[d["swap"] == s].drop(columns="swap").drop_duplicates("gameid").set_index("gameid") for s in (0, 1)}

    def extra(df, swap):
        return by_swap[int(swap)].reindex(df["gameid"]).reset_index(drop=True)

    X, y = with_extra(games, extra)
    blank = int(X["draft_t1"].isna().sum() // 2)
    dates = pd.concat([games["date"]] * 2, ignore_index=True)
    recent = int((X["draft_t1"].isna() & (dates >= "2019-01-01")).sum() // 2)
    if recent:
        sys.exit(f"{name}: {recent:,} games from 2019 on have no draft value in {os.path.basename(path)}: it is "
                 "out of date. Run draft_rolling.py --update (or draft_soloq.py) first.")
    print(f"{name}: {X.shape[1]} features, {n} rounds; {blank:,} games have no draft value: left blank "
          "(LightGBM treats it as missing)")
    b = lgb.train(PARAMS, lgb.Dataset(X, y, weight=w), num_boost_round=n)
    save(name, b, X, games, end, description, "lgbm_draft_rolling",
         {"num_boost_round": n, "draft_input": f"draft_t1 from {os.path.basename(path)} (walk-forward)"})


if __name__ == "__main__":
    main()
