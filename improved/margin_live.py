"""
Margin-rating features for NEW games (not in games.csv yet), from the ratings saved after the last game:
    data/margin_state.pkl          (margin_ratings.py: team ratings, league offsets, per-role lane ratings)
    data/margin_player_state.pkl   (margin_players.py: player-following ratings)
Gives exactly what the walk-forward gave each past game before it was played: the same formulas, read from
the ratings after the last game in the history.

    from margin_live import MarginLive
    M = MarginLive()                        # loads both states
    row = M.features(blue_team_key, red_team_key, blue_player_keys, red_player_keys, date)
        -> dict of margin_* and mplayer_* columns, blue = team 1 (negate the non-_sd ones for red = team 1)

Check that live scoring reproduces the walk-forward exactly:
    python3 improved/margin_live.py --check 300
        rebuilds the ratings WITHOUT the last 300 games, scores those 300 as if new, compares with
        data/margin_features.csv and data/margin_player_features.csv. Note: the history before a game also
        includes the games of the same day already played; for a run of new games, every one is scored from the
        state after the last saved game (the games between are not known yet), so only the FIRST new game of
        each team (and, for a cross-league game, of its leagues) matches exactly; the check reports both.
"""
import argparse
import math
import os
import pickle
import sys

import numpy as np
import pandas as pd

from common import HERE
from margin_ratings import ROLES, home_league, kalman_from

STATE = os.path.join(HERE, "data", "margin_state.pkl")
PLAYER_STATE = os.path.join(HERE, "data", "margin_player_state.pkl")


class MarginLive:
    def __init__(self, team_state=STATE, player_state=PLAYER_STATE, states=None):
        if states is None:
            states = []
            for p, what in ((team_state, "margin_ratings.py"), (player_state, "margin_players.py")):
                if not os.path.exists(p):
                    sys.exit(f"{p} not found: run {what} (or with --fixed) first")
                with open(p, "rb") as f:
                    states.append(pickle.load(f))
        self.team, self.players = states
        self.sig = {k: (kalman_from(v["team"]), kalman_from(v["league"])) for k, v in self.team["signals"].items()}
        self.lanes = {k: kalman_from(v) for k, v in self.team["lanes"].items()}
        self.psig = {k: (kalman_from(v["team"]), kalman_from(v["league"])) for k, v in self.players["signals"].items()}
        self.recent = self.team["recent"]
        self.columns = self.team["columns"] + self.players["columns"]
        self.last_game = self.team["last_game"]
        if self.team["last_gameid"] != self.players["last_gameid"]:
            sys.exit("margin_state.pkl and margin_player_state.pkl were built from different histories "
                     f"({self.team['last_gameid']} vs {self.players['last_gameid']}): rerun both")

    def known(self, key):
        return key in self.recent

    def features(self, bkey, rkey, bplayers, rplayers, date):
        date = pd.Timestamp(date)
        bh, rh = home_league(self.recent.get(bkey, [])), home_league(self.recent.get(rkey, []))
        cross = bh is not None and rh is not None and bh != rh
        out = {}

        def offsets(L):
            if not cross:
                return 0.0, 0.0
            ob, wb = L.get(bh, date)
            orr, wr = L.get(rh, date)
            return ob - orr, wb + wr

        for sig, (T, L) in self.sig.items():
            mb, vb = T.get(bkey, date)
            mr, vr = T.get(rkey, date)
            o, w = offsets(L)
            out[f"margin_{sig}"] = mb - mr + o
            out[f"margin_{sig}_sd"] = math.sqrt(vb + vr + w)
        for role, bp, rp in zip(ROLES, bplayers, rplayers):
            T = self.lanes[role]
            out[f"margin_lane_{role}"] = T.get(bp, date)[0] - T.get(rp, date)[0]
        for sig, (T, L) in self.psig.items():
            bs = [T.get(k, date) for k in bplayers]
            rs = [T.get(k, date) for k in rplayers]
            o, w = offsets(L)
            out[f"mplayer_{sig}"] = sum(m for m, _ in bs) / 5 - sum(m for m, _ in rs) / 5 + o
            out[f"mplayer_{sig}_sd"] = math.sqrt((sum(v for _, v in bs) + sum(v for _, v in rs)) / 25 + w)
        return {c: out[c] for c in self.columns}


def check(k):
    """Rebuild the states without the last k games, score them as new, compare with the walk-forward files."""
    import margin_players as mp
    import margin_ratings as mr
    from common import load_games
    games = load_games()
    inp = mr.load_inputs(games)
    S, lanes, _ = mr.signal_matrix(inp, games)
    n = len(games) - k
    g0, i0, S0, l0 = games.iloc[:n], inp.iloc[:n], S.iloc[:n], lanes.iloc[:n]
    dates = list(g0["date"])
    recent = {}
    bh, rh = mr.home_leagues(i0, g0, recent)
    chosen = mr.saved_settings("margin_ratings")
    pchosen = mr.saved_settings("margin_players")
    team = {"signals": {}, "lanes": {}, "recent": recent, "columns": [], "last_gameid": g0["gameid"].iloc[-1],
            "last_game": str(g0["date"].max())}
    for sig in mr.SIGNALS:
        fin = {}
        mr.run_signal(S0[sig].to_numpy(), i0["bkey"].to_numpy(), i0["rkey"].to_numpy(), dates, bh, rh, chosen[sig], final=fin)
        team["signals"][sig] = {"team": vars(fin["team"]), "league": vars(fin["league"])}
        team["columns"] += [f"margin_{sig}", f"margin_{sig}_sd"]
    lt = {}
    mr.run_lanes(l0, i0, dates, chosen["lane"], final=lt)
    team["lanes"] = {r: vars(t) for r, t in lt.items()}
    team["columns"] += [f"margin_lane_{r}" for r in ROLES]
    B = i0[[f"b_{r}" for r in ROLES]].fillna("?").to_numpy()
    R = i0[[f"r_{r}" for r in ROLES]].fillna("?").to_numpy()
    players = {"signals": {}, "columns": [], "last_gameid": g0["gameid"].iloc[-1]}
    for sig in mp.SIGNALS:
        fin = {}
        mp.run_players(S0[sig].to_numpy(), B, R, dates, bh, rh, pchosen[sig], final=fin)
        players["signals"][sig] = {"team": vars(fin["team"]), "league": vars(fin["league"])}
        players["columns"] += [f"mplayer_{sig}", f"mplayer_{sig}_sd"]
    M = MarginLive(states=[team, players])

    new = inp.iloc[n:]
    live = pd.DataFrame([M.features(r["bkey"], r["rkey"], [r[f"b_{x}"] if pd.notna(r[f"b_{x}"]) else "?" for x in ROLES],
                                    [r[f"r_{x}"] if pd.notna(r[f"r_{x}"]) else "?" for x in ROLES], d)
                         for (_, r), d in zip(new.iterrows(), games["date"].iloc[n:])])
    wf = pd.concat([pd.read_csv(os.path.join(HERE, "data", "margin_features.csv")).query("swap == 0").set_index("gameid"),
                    pd.read_csv(os.path.join(HERE, "data", "margin_player_features.csv")).query("swap == 0")
                    .set_index("gameid").drop(columns="swap")], axis=1).reindex(new["gameid"]).reset_index(drop=True)
    wf = wf[live.columns]
    # first new game of both teams and all 10 players, and (if it is cross-league) the first new cross-league game
    # of those leagues: nothing between the saved state and it that changes its ratings
    fbh, frh = mr.home_leagues(inp, games)
    seen, first = set(), []
    for (_, r), hb, hr in zip(new.iterrows(), fbh[n:], frh[n:]):
        keys = {r["bkey"], r["rkey"]} | {r[f"{s}_{x}"] for s in "br" for x in ROLES}
        if hb is not None and hr is not None and hb != hr:
            keys |= {("league", hb), ("league", hr)}
        first.append(not (keys & seen))
        seen |= keys
    first = np.array(first)
    diff = (live - wf).abs()
    print(f"{k} games scored as new from the ratings without them; {first.sum()} are the first new game of both "
          "teams, all 10 players and (cross-league) both leagues")
    print(f"  those: largest difference from the walk-forward {diff[first].to_numpy().max():.2e}")
    print(f"  all {k}: mean absolute difference per column (later games miss the new games between):")
    print("   " + ", ".join(f"{c} {v:.3f}" for c, v in diff.mean().items() if not c.endswith("_sd")))
    ok = diff[first].to_numpy().max() < 1e-9
    print("CHECK PASSED" if ok else "CHECK FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, default=0)
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check(a.check) else 1)
    M = MarginLive()
    print(f"margin states loaded: history up to {M.last_game}, {len(M.columns)} columns")
