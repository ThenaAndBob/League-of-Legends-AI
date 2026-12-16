"""
Margin-based team and player ratings: ratings that learn from HOW MUCH a team won by (gold, XP, towers,
dragons, barons, game length, lane leads), not only whether it won. New features for LightGBM, kept in their
own file (data/margin_features.csv, joined on gameid like the draft and gold-chain inputs).

Every rating is a Kalman-filter (TrueSkill-style, Gaussian) estimate:
  - one rating per team per signal: mean m and variance v. Expected blue margin on a signal =
    (m_blue + offset of blue's home league) - (m_red + offset of red's home league) + side term.
  - league offsets: learned only from games between teams of different home leagues (in a league's own games
    the two offsets cancel). A team's home league = the league of most of its last 30 games.
  - uncertainty grows with time off (q per day), and each new season (calendar year) the mean is pulled
    towards 0 by `shrink` and the variance grows: rosters change over the off-season.
  - lane ratings: one rating per PLAYER per role from the players' own gold + XP lead at 15 minutes over their
    lane opponent, for the 5 roles.
  - a signal missing for a game (e.g. no 15-minute stats) leaves that signal's ratings unchanged.
Every feature of a game uses only games BEFORE it (in games.csv order: date, then gameid); the game's own
result updates the ratings afterwards.

Signals (blue minus red, scaled to standard deviation 1 on training games before 2025-07):
  win (+1/-1), gd15 + xpd15 at 15 minutes, final gold difference, towers, dragons, barons,
  game length signed by the winner (a short win counts as more dominant), lane (per role, per player).

Settings (q, initial variance, new-season shrink) are chosen per signal on VALIDATION games (2025 H2) only:
a one-feature logistic regression on 2022-01 .. 2025-06 games, scored on 2025 H2.

    python3 improved/margin_ratings.py            tune, then write data/margin_features.csv
    python3 improved/margin_ratings.py --quick    no tuning: the prototype's settings (for testing)
    python3 improved/margin_ratings.py --fixed    no tuning: the settings chosen last time (daily update)
Also saves data/margin_state.pkl: every rating after the last game, so margin_live.py can score new games.
Raw data: oracle_raw/20*_LoL_esports_match_data_from_OraclesElixir.csv (2018 on); the columns this needs are
cached in data/margin_inputs.pkl (rebuilt when a raw file is newer).
"""
import argparse
import glob
import itertools
import json
import math
import os
import pickle
import sys
import time
from collections import Counter, defaultdict, deque

import numpy as np
import pandas as pd

from common import HERE, MODEL_DIR, TRAIN_END, VAL_END, load_games, model_folder, write_info

REPO = os.path.dirname(HERE)
RAW = os.path.join(REPO, "oracle_raw")
CACHE = os.path.join(HERE, "data", "margin_inputs.pkl")
OUT = os.path.join(HERE, "data", "margin_features.csv")
STATE = os.path.join(HERE, "data", "margin_state.pkl")
ROLES = ["top", "jng", "mid", "bot", "sup"]
COLS = ["gameid", "date", "league", "side", "position", "teamid", "teamname", "playerid", "playername", "result",
        "gamelength", "golddiffat15", "xpdiffat15", "totalgold", "towers", "opp_towers", "dragons", "opp_dragons",
        "barons", "opp_barons"]
SIGNALS = ["win", "early", "gold", "towers", "dragons", "barons", "length"]
TUNE_FROM = pd.Timestamp("2022-01-01")
GRID = {"q": [0.0002, 0.0005, 0.002, 0.008], "v0": [0.03, 0.1, 0.3, 1.0], "shrink": [0.75, 0.9, 1.0]}   # first grid (q .0005-.008, v0 .3-3, shrink .5-1) chose edges
QUICK = {"q": 0.002, "v0": 1.0, "shrink": 0.75}
LEAGUE = {"q": 0.0005, "v0": 1.0}      # league offsets: slow drift, fixed (not tuned)


# ------------------------------------------------------------------ inputs ----
def raw_files():
    return sorted(f for f in glob.glob(os.path.join(RAW, "20*_LoL_esports_match_data_from_OraclesElixir.csv"))
                  if int(os.path.basename(f)[:4]) >= 2018)


def load_inputs(games):
    """One row per game of games.csv (same order): team and player keys, raw signals for blue minus red."""
    files = raw_files()
    if not files:
        sys.exit(f"no Oracle's Elixir files in {RAW}")
    if os.path.exists(CACHE) and os.path.getmtime(CACHE) >= max(os.path.getmtime(f) for f in files):
        with open(CACHE, "rb") as f:
            inp = pickle.load(f)
        if set(games["gameid"]) <= set(inp["gameid"]):
            return inp.set_index("gameid").loc[games["gameid"]].reset_index()
        print("  margin inputs cache lacks some games: rebuilding it")
    t0 = time.time()
    raw = pd.concat([pd.read_csv(f, dtype=str, low_memory=False, usecols=lambda c: c in COLS) for f in files],
                    ignore_index=True)
    raw["position"] = raw["position"].str.lower()
    raw["side"] = raw["side"].str.lower()
    raw = raw[raw["gameid"].isin(set(games["gameid"]))]
    raw["teamkey"] = raw["teamid"].fillna(raw["teamname"]).fillna("?")          # as build_features.load_raw
    raw["playerkey"] = raw["playerid"].fillna(raw["playername"]).fillna("?")
    num = ["result", "gamelength", "golddiffat15", "xpdiffat15", "totalgold", "towers", "opp_towers", "dragons",
           "opp_dragons", "barons", "opp_barons"]
    for c in num:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    t = raw[raw["position"] == "team"].drop_duplicates(["gameid", "side"]).set_index(["gameid", "side"])
    b, r = t.xs("blue", level="side"), t.xs("red", level="side")
    inp = pd.DataFrame({"gameid": b.index})
    inp["bkey"] = b["teamkey"].to_numpy()
    inp["rkey"] = r["teamkey"].reindex(b.index).to_numpy()
    win = b["result"].to_numpy()
    sign = np.where(win == 1, 1.0, -1.0)
    inp["win"] = sign
    inp["gd15"] = b["golddiffat15"].to_numpy()
    inp["xpd15"] = b["xpdiffat15"].to_numpy()
    inp["gold"] = (b["totalgold"] - r["totalgold"].reindex(b.index)).to_numpy()
    inp["towers"] = (b["towers"] - b["opp_towers"]).to_numpy()
    inp["dragons"] = (b["dragons"] - b["opp_dragons"]).to_numpy()
    inp["barons"] = (b["barons"] - b["opp_barons"]).to_numpy()
    inp["length"] = sign * (2400 - b["gamelength"].to_numpy()) / 60      # minutes under 40, signed by the winner
    p = raw[raw["position"].isin(ROLES)].drop_duplicates(["gameid", "side", "position"])
    p = p.assign(lane=p["golddiffat15"] + 0.5 * p["xpdiffat15"]).set_index(["gameid", "side", "position"])
    for role in ROLES:
        for side, s in (("blue", "b"), ("red", "r")):
            q = p.xs((side, role), level=("side", "position"))
            inp[f"{s}_{role}"] = q["playerkey"].reindex(inp["gameid"]).to_numpy()
        lane_b = p.xs(("blue", role), level=("side", "position"))["lane"].reindex(inp["gameid"]).to_numpy()
        inp[f"lane_{role}"] = lane_b
    with open(CACHE, "wb") as f:
        pickle.dump(inp, f)
    print(f"  margin inputs: {len(inp):,} games from {len(files)} raw files -> {CACHE} ({time.time() - t0:.0f}s)")
    missing = sorted(set(games["gameid"]) - set(inp["gameid"]))
    if missing:
        sys.exit(f"{len(missing)} games of games.csv not found in the raw files, e.g. {missing[:3]}")
    return inp.set_index("gameid").loc[games["gameid"]].reset_index()


def signal_matrix(inp, games):
    """Signals scaled to sd 1 on training games (before 2025-07). Returns DataFrame (NaN = missing)."""
    early = inp["gd15"] / 1000 + 0.5 * inp["xpd15"] / 1000
    S = pd.DataFrame({"win": inp["win"], "early": early, "gold": inp["gold"] / 1000, "towers": inp["towers"],
                      "dragons": inp["dragons"], "barons": inp["barons"], "length": inp["length"]})
    lanes = inp[[f"lane_{r}" for r in ROLES]] / 1000
    tr = (games["date"] < TRAIN_END).to_numpy()
    scale = {c: float(S.loc[tr, c].std()) for c in S}
    lane_scale = float(np.nanstd(lanes.to_numpy()[tr]))
    S = S / pd.Series(scale)
    lanes = lanes / lane_scale
    # a few extreme values (data errors) would move a rating a lot: clip at 4 sd
    return S.clip(-4, 4), lanes.clip(-4, 4), {**scale, "lane": lane_scale}


# ------------------------------------------------------------------ ratings ----
class Kalman:
    """Ratings for one signal: entity -> [mean, variance, last date, season]."""

    def __init__(self, q, v0, shrink):
        self.q, self.v0, self.shrink = q, v0, shrink
        self.r = {}

    def get(self, key, date):
        e = self.r.get(key)
        if e is None:
            return 0.0, self.v0
        m, v, last, season = e
        days = (date - last).days
        if date.year != season:                      # new season: pull towards 0, more uncertainty
            m *= self.shrink
            v = v + (1 - self.shrink ** 2) * self.v0
        v = min(v + self.q * max(days, 0), self.v0 * 2)
        return m, v

    def put(self, key, m, v, date):
        self.r[key] = [m, v, date, date.year]


def run_signal(y, bkeys, rkeys, dates, bhome, rhome, params, side_rate=0.002, final=None):
    """One signal over all games. Returns pre-game (diff, sd) arrays: expected blue margin and its sd.
    final: a dict to receive the ratings after the last game (team and league-offset Kalman tables)."""
    T = Kalman(params["q"], params["v0"], params["shrink"])
    L = Kalman(LEAGUE["q"], LEAGUE["v0"], 1.0)
    side = 0.0
    n = len(y)
    diff, sd = np.empty(n), np.empty(n)
    for i in range(n):
        d = dates[i]
        mb, vb = T.get(bkeys[i], d)
        mr, vr = T.get(rkeys[i], d)
        cross = bhome[i] != rhome[i] and bhome[i] is not None and rhome[i] is not None
        if cross:
            ob, wb = L.get(bhome[i], d)
            orr, wr = L.get(rhome[i], d)
        else:
            ob = orr = wb = wr = 0.0
        mu = mb + ob - mr - orr
        var = vb + vr + wb + wr
        diff[i], sd[i] = mu, math.sqrt(var)
        yi = y[i]
        if yi != yi:                                   # missing: no update
            continue
        e = yi - mu - side
        S = var + 1.0
        T.put(bkeys[i], mb + vb / S * e, vb * (1 - vb / S), d)
        T.put(rkeys[i], mr - vr / S * e, vr * (1 - vr / S), d)
        if cross:
            L.put(bhome[i], ob + wb / S * e, wb * (1 - wb / S), d)
            L.put(rhome[i], orr - wr / S * e, wr * (1 - wr / S), d)
        side += side_rate * (yi - side)
    if final is not None:
        final.update(team=T, league=L)
    return diff, sd


def run_lanes(lanes, inp, dates, params, final=None):
    """Per role: player lane rating difference (blue player - red player) before each game.
    final: a dict to receive each role's player Kalman table after the last game."""
    out = {}
    for role in ROLES:
        y = lanes[f"lane_{role}"].to_numpy()
        T = Kalman(params["q"], params["v0"], params["shrink"])
        bk, rk = inp[f"b_{role}"].to_numpy(), inp[f"r_{role}"].to_numpy()
        diff = np.empty(len(y))
        for i in range(len(y)):
            d = dates[i]
            mb, vb = T.get(bk[i], d)
            mr, vr = T.get(rk[i], d)
            diff[i] = mb - mr
            if y[i] != y[i]:
                continue
            e = y[i] - (mb - mr)
            S = vb + vr + 1.0
            T.put(bk[i], mb + vb / S * e, vb * (1 - vb / S), d)
            T.put(rk[i], mr - vr / S * e, vr * (1 - vr / S), d)
        out[role] = diff
        if final is not None:
            final[role] = T
    return out


def home_league(q):
    return Counter(q).most_common(1)[0][0] if q else None


def home_leagues(inp, games, final=None):
    """Each team's home league before each game: the most common league of its last 30 games.
    final: a dict to receive team -> its last 30 leagues after the last game."""
    recent = defaultdict(lambda: deque(maxlen=30))
    bh, rh = [], []
    for bk, rk, lg in zip(inp["bkey"], inp["rkey"], games["league"]):
        for k, out in ((bk, bh), (rk, rh)):
            q = recent[k]
            out.append(home_league(q))
        recent[bk].append(lg)
        recent[rk].append(lg)
    if final is not None:
        final.update({k: list(q) for k, q in recent.items()})
    return np.array(bh, dtype=object), np.array(rh, dtype=object)


def save_state(path, st):
    """Kalman tables saved as plain data (no class objects), so the file loads anywhere."""
    def plain(T):
        return {"q": T.q, "v0": T.v0, "shrink": T.shrink, "r": T.r}
    out = dict(st)
    if "signals" in st:
        out["signals"] = {k: {"team": plain(v["team"]), "league": plain(v["league"])} for k, v in st["signals"].items()}
    if "lanes" in st:
        out["lanes"] = {k: plain(v) for k, v in st["lanes"].items()}
    with open(path, "wb") as f:
        pickle.dump(out, f)
    print(f"saved ratings after the last game -> {path}")


def kalman_from(d):
    T = Kalman(d["q"], d["v0"], d["shrink"])
    T.r = d["r"]
    return T


def saved_settings(name):
    path = os.path.join(MODEL_DIR, name, "info.json")
    if not os.path.exists(path):
        sys.exit(f"{path} not found: run {name}.py once without --fixed (it tunes the settings)")
    with open(path, encoding="utf-8") as f:
        return json.load(f)["settings"]["chosen"]


# ------------------------------------------------------------------ tuning ----
def logit_score(x, y, fit, ev):
    """One-feature logistic regression fit on `fit` rows, log loss on `ev` rows (Newton steps)."""
    a, b = 0.0, 0.0
    xf, yf = x[fit], y[fit]
    for _ in range(25):
        p = 1 / (1 + np.exp(-(a + b * xf)))
        g = np.array([np.sum(p - yf), np.sum((p - yf) * xf)])
        w = p * (1 - p)
        H = np.array([[w.sum(), (w * xf).sum()], [(w * xf).sum(), (w * xf * xf).sum()]]) + 1e-9 * np.eye(2)
        a, b = np.array([a, b]) - np.linalg.solve(H, g)
    p = np.clip(1 / (1 + np.exp(-(a + b * x[ev]))), 1e-6, 1 - 1e-6)
    ye = y[ev]
    return float(-np.mean(ye * np.log(p) + (1 - ye) * np.log(1 - p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fixed", action="store_true",
                    help="no tuning: the settings chosen last time (models/margin_ratings/info.json); for the daily update")
    a = ap.parse_args()
    t0 = time.time()
    games = load_games()
    inp = load_inputs(games)
    assert (inp["gameid"].to_numpy() == games["gameid"].to_numpy()).all()
    S, lanes, scale = signal_matrix(inp, games)
    dates = list(games["date"])
    bkeys, rkeys = inp["bkey"].to_numpy(), inp["rkey"].to_numpy()
    recent = {}
    bhome, rhome = home_leagues(inp, games, recent)
    y = games["blue_win"].to_numpy(float)
    fit = ((games["date"] >= TUNE_FROM) & (games["date"] < TRAIN_END)).to_numpy()
    ev = ((games["date"] >= TRAIN_END) & (games["date"] < VAL_END)).to_numpy()
    miss = S.isna().mean()
    print(f"{len(games):,} games; share missing per signal: " + ", ".join(f"{k} {v:.1%}" for k, v in miss.items())
          + f"; lanes {lanes.isna().mean().mean():.1%}")

    combos = [dict(zip(GRID, c)) for c in itertools.product(*GRID.values())]
    chosen, grid_rows = {}, []
    if a.fixed:
        chosen = saved_settings("margin_ratings")
        print(f"settings from the last tuning: {chosen}")
    for sig in ([] if a.fixed else SIGNALS + ["lane"]):
        if a.quick:
            chosen[sig] = QUICK
            continue
        best = None
        for c in combos:
            if sig == "lane":
                x = sum(run_lanes(lanes, inp, dates, c).values())
            else:
                x, _ = run_signal(S[sig].to_numpy(), bkeys, rkeys, dates, bhome, rhome, c)
            ll = logit_score(x, y, fit, ev)
            grid_rows.append({"signal": sig, **c, "val_log_loss": ll})
            if best is None or ll < best[0]:
                best = (ll, c)
        chosen[sig] = best[1]
        print(f"  {sig}: chosen {best[1]} (validation log loss of the one-feature fit {best[0]:.4f})  "
              f"({time.time() - t0:.0f}s)", flush=True)

    # final features with the chosen settings
    feats, tables, lane_tables = {}, {}, {}
    for sig in SIGNALS:
        tables[sig] = {}
        d, s = run_signal(S[sig].to_numpy(), bkeys, rkeys, dates, bhome, rhome, chosen[sig], final=tables[sig])
        feats[f"margin_{sig}"] = d
        feats[f"margin_{sig}_sd"] = s
    for role, d in run_lanes(lanes, inp, dates, chosen["lane"], final=lane_tables).items():
        feats[f"margin_lane_{role}"] = d
    F = pd.DataFrame(feats)
    sd_cols = [c for c in F if c.endswith("_sd")]
    diff_cols = [c for c in F if c not in sd_cols]
    swapped = F.copy()
    swapped[diff_cols] = -swapped[diff_cols]             # team 1 = red: differences flip, uncertainties don't
    out = pd.concat([F.assign(gameid=games["gameid"], swap=0), swapped.assign(gameid=games["gameid"], swap=1)])
    out[["gameid", "swap"] + list(F.columns)].to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(games):,} games x {F.shape[1]} features")
    save_state(STATE, {"kind": "team", "signals": tables, "lanes": lane_tables, "recent": recent,
                       "chosen": chosen, "columns": list(F.columns), "games": len(games),
                       "last_game": str(games["date"].max()), "last_gameid": games["gameid"].iloc[-1]})

    # how much each feature says on its own (validation, one-feature fits; for information)
    print("\none-feature logistic fits (fit 2022-01..2025-06, scored on 2025 H2):")
    for c in diff_cols:
        print(f"  {c:24s} {logit_score(F[c].to_numpy(), y, fit, ev):.4f}")
    folder = model_folder("margin_ratings")
    if grid_rows:
        pd.DataFrame(grid_rows).to_csv(os.path.join(folder, "grid.csv"), index=False)
    write_info("margin_ratings", "Margin-based Kalman ratings (team, league offset, per-role player lane), "
               "walk-forward; features in data/margin_features.csv",
               {"grid.csv": "validation score of every setting tried, per signal"},
               settings={"chosen": chosen, "league_offsets": LEAGUE, "signal_scale": scale,
                         "tuned_on": "one-feature logistic fit 2022-01..2025-06, scored on 2025 H2",
                         "this_run": "settings reused (--fixed)" if a.fixed else "tuned"},
               state_file="data/margin_state.pkl: ratings after the last game, for scoring new games (margin_live.py)")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
