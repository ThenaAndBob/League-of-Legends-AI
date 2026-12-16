"""
FINAL margin LightGBMs for the two betting moments, trained on ALL games (no held-out score; see train_final.py):

  lgbm_nodraft_margin_final   before champion select: lgbm_nodraft's features + margin ratings + player-following
                              margin ratings (as models/lgbm_nodraft_margin_players; rounds = its validation best)
  lgbm_draft_margin_final     after champion select: the same + the walk-forward draft value (draft_t1)
                              (as models/lgbm_draft_rolling_margin_players; rounds = its validation best)

Training games get the walk-forward margin features (data/margin_features.csv, data/margin_player_features.csv)
and draft values (data/draft_rolling_preds.csv). New games get theirs from the ratings after the last game
(margin_live.py) and models/draft_final.

    python3 improved/train_final_margin.py   (needs margin_ratings.py, margin_players.py, draft_rolling.py and
                                              train_lgbm_margin.py {nodraft,draft_rolling} --players to have run)
"""
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import load_games, recency_weights, with_extra
from train_final_draft import rounds_of, save
from train_lgbm import PARAMS
from train_lgbm_margin import make_extra
from train_lgbm_nodraft import DRAFT


def main():
    games = load_games()
    end = games["date"].max()
    w = np.concatenate([recency_weights(games["date"], end)] * 2)
    print(f"all games: {len(games):,}, {games['date'].min().date()} .. {end.date()}")
    for name, ref, draft in (("lgbm_nodraft_margin_final", "lgbm_nodraft_margin_players", False),
                             ("lgbm_draft_margin_final", "lgbm_draft_rolling_margin_players", True)):
        n = rounds_of(ref)
        extra = make_extra(True, draft, True)          # exits if any game lacks margin features
        X, y = with_extra(games, extra)
        if not draft:
            X = X[[c for c in X.columns if not c.endswith(DRAFT)]]
        else:
            dates = pd.concat([games["date"]] * 2, ignore_index=True)
            recent = int((X["draft_t1"].isna() & (dates >= "2019-01-01")).sum() // 2)
            if recent:
                sys.exit(f"{name}: {recent:,} games from 2019 on have no draft value: draft_rolling_preds.csv is "
                         "out of date. Run draft_rolling.py --update first.")
        print(f"{name}: {X.shape[1]} features, {n} rounds (from models/{ref})")
        b = lgb.train(PARAMS, lgb.Dataset(X, y, weight=w), num_boost_round=n)
        save(name, b, X, games, end,
             f"FINAL LightGBM {'+ walk-forward draft value ' if draft else 'without champion information '}"
             "+ margin ratings + player-following margin ratings, all games (for betting "
             f"{'AFTER' if draft else 'BEFORE'} champion select); new games' margin features from margin_live.py",
             ref, {"num_boost_round": n, "margin_inputs": "data/margin_features.csv + data/margin_player_features.csv",
                   "draft_input": "draft_t1 (walk-forward)" if draft else None})


if __name__ == "__main__":
    main()
