"""
Player-following margin ratings: the team's strength on a signal = the average of its 5 players' ratings, so a
player who moves team (or league) takes his rating along, and a new roster starts from its players' records
instead of the team's. Same Kalman updates, signals, scaling, league offsets and tuning as margin_ratings.py
(tuned per signal on 2025 H2 only, one-feature logistic fit on 2022-01 .. 2025-06).

Separate output so data/margin_features.csv stays as it is:
    python3 improved/margin_players.py         -> data/margin_player_features.csv  (swap 0/1, keyed on gameid)
    python3 improved/margin_players.py --fixed    no tuning: the settings chosen last time (daily update)
Also saves data/margin_player_state.pkl: the ratings after the last game, for margin_live.py.
"""
import argparse
import itertools
import math
import os
import time

import numpy as np
import pandas as pd

from common import HERE, TRAIN_END, VAL_END, load_games, model_folder, write_info
from margin_ratings import (GRID, LEAGUE, ROLES, TUNE_FROM, Kalman, home_leagues, load_inputs, logit_score,
                            save_state, saved_settings, signal_matrix)

OUT = os.path.join(HERE, "data", "margin_player_features.csv")
STATE = os.path.join(HERE, "data", "margin_player_state.pkl")
SIGNALS = ["win", "gold", "towers", "length"]


def run_players(y, B, R, dates, bhome, rhome, params, side_rate=0.002, final=None):
    """B, R: (n, 5) player keys. Expected blue margin = mean(blue players) - mean(red players) + league offsets."""
    T = Kalman(params["q"], params["v0"], params["shrink"])
    L = Kalman(LEAGUE["q"], LEAGUE["v0"], 1.0)
    side = 0.0
    n = len(y)
    diff, sd = np.empty(n), np.empty(n)
    for i in range(n):
        d = dates[i]
        bs = [T.get(k, d) for k in B[i]]
        rs = [T.get(k, d) for k in R[i]]
        cross = bhome[i] is not None and rhome[i] is not None and bhome[i] != rhome[i]
        if cross:
            ob, wb = L.get(bhome[i], d)
            orr, wr = L.get(rhome[i], d)
        else:
            ob = orr = wb = wr = 0.0
        mu = sum(m for m, _ in bs) / 5 - sum(m for m, _ in rs) / 5 + ob - orr
        var = (sum(v for _, v in bs) + sum(v for _, v in rs)) / 25 + wb + wr
        diff[i], sd[i] = mu, math.sqrt(var)
        yi = y[i]
        if yi != yi:
            continue
        e = yi - mu - side
        S = var + 1.0
        for k, (m, v) in zip(B[i], bs):
            g = v / 5 / S
            T.put(k, m + g * e, v - g * v / 5, d)
        for k, (m, v) in zip(R[i], rs):
            g = v / 5 / S
            T.put(k, m - g * e, v - g * v / 5, d)
        if cross:
            L.put(bhome[i], ob + wb / S * e, wb * (1 - wb / S), d)
            L.put(rhome[i], orr - wr / S * e, wr * (1 - wr / S), d)
        side += side_rate * (yi - side)
    if final is not None:
        final.update(team=T, league=L)
    return diff, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed", action="store_true",
                    help="no tuning: the settings chosen last time (models/margin_players/info.json); for the daily update")
    a = ap.parse_args()
    t0 = time.time()
    games = load_games()
    inp = load_inputs(games)
    S, _, scale = signal_matrix(inp, games)
    dates = list(games["date"])
    B = inp[[f"b_{r}" for r in ROLES]].fillna("?").to_numpy()
    R = inp[[f"r_{r}" for r in ROLES]].fillna("?").to_numpy()
    recent = {}
    bhome, rhome = home_leagues(inp, games, recent)
    y = games["blue_win"].to_numpy(float)
    fit = ((games["date"] >= TUNE_FROM) & (games["date"] < TRAIN_END)).to_numpy()
    ev = ((games["date"] >= TRAIN_END) & (games["date"] < VAL_END)).to_numpy()
    combos = [dict(zip(GRID, c)) for c in itertools.product(*GRID.values())]
    feats, chosen, rows, tables = {}, {}, [], {}
    fixed = saved_settings("margin_players") if a.fixed else None
    for sig in SIGNALS:
        best = None
        for c in ([fixed[sig]] if fixed else combos):
            fin = {}
            x, s = run_players(S[sig].to_numpy(), B, R, dates, bhome, rhome, c, final=fin)
            ll = logit_score(x, y, fit, ev)
            rows.append({"signal": sig, **c, "val_log_loss": ll})
            if best is None or ll < best[0]:
                best = (ll, c, x, s)
                tables[sig] = fin
        chosen[sig] = best[1]
        feats[f"mplayer_{sig}"], feats[f"mplayer_{sig}_sd"] = best[2], best[3]
        print(f"  {sig}: chosen {best[1]} (validation log loss of the one-feature fit {best[0]:.4f})  "
              f"({time.time() - t0:.0f}s)", flush=True)
    F = pd.DataFrame(feats)
    diff_cols = [c for c in F if not c.endswith("_sd")]
    sw = F.copy()
    sw[diff_cols] = -sw[diff_cols]
    out = pd.concat([F.assign(gameid=games["gameid"], swap=0), sw.assign(gameid=games["gameid"], swap=1)])
    out[["gameid", "swap"] + list(F.columns)].to_csv(OUT, index=False)
    save_state(STATE, {"kind": "players", "signals": tables, "recent": recent, "chosen": chosen,
                       "columns": list(F.columns), "games": len(games), "last_game": str(games["date"].max()),
                       "last_gameid": games["gameid"].iloc[-1]})
    folder = model_folder("margin_players")
    if not fixed:
        pd.DataFrame(rows).to_csv(os.path.join(folder, "grid.csv"), index=False)
    write_info("margin_players", "Player-following margin ratings (team = mean of its 5 players), walk-forward; "
               "features in data/margin_player_features.csv", {"grid.csv": "validation score of every setting tried"},
               settings={"chosen": chosen, "league_offsets": LEAGUE, "signal_scale": scale,
                         "tuned_on": "one-feature logistic fit 2022-01..2025-06, scored on 2025 H2",
                         "this_run": "settings reused (--fixed)" if fixed else "tuned"},
               state_file="data/margin_player_state.pkl: ratings after the last game (margin_live.py)")
    print(f"wrote {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
