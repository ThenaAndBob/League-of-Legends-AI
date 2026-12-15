"""
Build one row per game from the raw Oracle's Elixir CSVs, with PRE-GAME features
computed strictly from earlier games (walks through every game in date order,
reads the current state into features, THEN updates the state with the result).

Compared with lol_split_by_league.py this:
  - keeps history ACROSS leagues (international events keep each team's history)
  - adds team Elo, player Elo (handles roster changes) and roster continuity
  - computes champion / patch win rates globally, shrunk towards 50%
  - stores mid-game diffs (gold/xp/cs/kills at 10/15/20) as targets for the
    out-of-fold "gold chain" regressors

Output: improved/data/games.csv  (blue_* / red_* columns, label blue_win)

Usage:  python improved/build_features.py            (reads 20xx_*.csv from oracle_raw/, else the repo folder)
"""
import glob
import math
import os
import sys
from collections import defaultdict, deque

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT_DIR = os.path.join(HERE, "data")

FIRST_YEAR = 2018
ROLES = ["top", "jng", "mid", "bot", "sup"]
INTERNATIONAL = {"WLDs", "WLDS", "MSI", "EWC", "FST", "RR", "MSC", "IEM", "ASI", "WC",
                 "DCGI", "WSCI", "AC", "AmCh", "LTA"}
# Oracle's Elixir writes Worlds as "WLDs" (until 2026-12-14 only "WLDS" was listed: Worlds was treated as regional).
# Added 2026-12-15 (second referee report), events whose teams all come from other leagues in several regions:
# DCGI (2026: LCK, LPL, LEC, LCS, CBLOL, VCS teams), WSCI (2026), AC (2026: LCS and CBLOL teams), AmCh (2024) and
# LTA (the 2025 cross-conference games; LTA N and LTA S stay regional). Not flagged, though their teams also come
# from several leagues: EMEA Masters (EM, EUM) and other regional cups.

# Elo settings
ELO_START = 1500.0
K_NEW, K_EST, EST_GAMES = 40.0, 20.0, 30
PLAYER_K = 20.0
SEASON_REGRESS = 0.25          # pull 25% towards league mean at the start of each year
CHAMP_PRIOR = 10.0             # pseudo-games at 50% for champion win rates
TEAM_PATCH_PRIOR = 4.0

DIFF_TARGETS = [f"{s}diffat{m}" for m in (10, 15, 20) for s in ("gold", "xp", "cs")]
KILL_COLS = [f"{c}at{m}" for m in (10, 15, 20) for c in ("kills", "opp_kills")]

USECOLS = ["gameid", "league", "date", "game", "patch", "playoffs", "side", "position",
           "playername", "playerid", "teamname", "teamid", "champion", "result",
           "gamelength"] + DIFF_TARGETS + KILL_COLS


def expected(ra, rb):
    return 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))


def shrunk(w, g, prior):
    return (w + 0.5 * prior) / (g + prior)


def load_raw(files):
    frames = []
    for f in files:
        print(f"  loading {os.path.basename(f)}", flush=True)
        df = pd.read_csv(f, dtype=str, low_memory=False,
                         usecols=lambda c: c in USECOLS, encoding="utf-8")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["position"] = df["position"].str.lower()
    df["side"] = df["side"].str.lower()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "gameid"])
    # ids are missing in older years: fall back to names
    df["teamkey"] = df["teamid"].fillna(df["teamname"]).fillna("?")
    df["playerkey"] = df["playerid"].fillna(df["playername"]).fillna("?")
    return df


def assemble_games(df):
    """One record per complete game: (date, gameid, blue team row, red team row, blue players, red players),
    sorted by date then gameid. Games without exactly 1+1 team rows, 5+5 players and a clear result are skipped."""
    teams = df[df["position"] == "team"]
    players = df[df["position"].isin(ROLES)]

    # one record per game: blue team row, red team row, 5+5 players
    games = []
    t_by = {g: grp for g, grp in teams.groupby("gameid", sort=False)}
    p_by = {g: grp for g, grp in players.groupby("gameid", sort=False)}
    for gid, tg in t_by.items():
        b = tg[tg["side"] == "blue"]
        r = tg[tg["side"] == "red"]
        if len(b) != 1 or len(r) != 1:
            continue
        b, r = b.iloc[0], r.iloc[0]
        if b["result"] not in ("0", "1") or r["result"] not in ("0", "1") or b["result"] == r["result"]:
            continue
        pg = p_by.get(gid)
        if pg is None:
            continue
        bp, rp = pg[pg["side"] == "blue"], pg[pg["side"] == "red"]
        if len(bp) != 5 or len(rp) != 5:
            continue
        games.append((b["date"], gid, b, r, bp, rp))
    games.sort(key=lambda x: (x[0], str(x[1])))
    return games


def _deque20():
    return deque(maxlen=20)


def _zero_pair():
    return [0, 0]


class FeatureState:
    """The running history (Elo, form, head-to-head, champion / team / player win rates...).
    features(game) reads one game's pre-game features from it; update(game, rec) adds the game's result.
    Picklable, so the state after the whole history can be saved once and new games scored in seconds
    (see improved/history_state.py). compute_features below is exactly the old walk, using this class."""

    def __init__(self):
        self.team_elo, self.team_games, self.team_year = {}, defaultdict(int), {}
        self.team_last_date, self.team_form = {}, defaultdict(_deque20)
        self.team_last_roster = {}
        self.league_teams = defaultdict(set)
        self.player_elo, self.player_games = {}, defaultdict(int)
        self.h2h = defaultdict(int)                       # (winner, loser) -> wins
        self.series = defaultdict(_zero_pair)             # (teamA, teamB, day) -> [A wins, B wins]
        self.champ_w, self.champ_g = defaultdict(int), defaultdict(int)            # (patch, champ)
        self.tp_w, self.tp_g = defaultdict(int), defaultdict(int)                  # (patch, team)
        self.pc_w, self.pc_g = defaultdict(int), defaultdict(int)                  # (player, champ)
        self.last_date = None

    def league_mean(self, league):
        ts = [self.team_elo[t] for t in self.league_teams[league] if t in self.team_elo]
        return float(np.mean(ts)) if ts else ELO_START

    def get_team_elo(self, t, league, year):
        if t not in self.team_elo:
            self.team_elo[t] = self.league_mean(league) if league not in INTERNATIONAL else ELO_START
        elif self.team_year.get(t) is not None and self.team_year[t] != year:
            m = self.league_mean(league) if league not in INTERNATIONAL else ELO_START
            self.team_elo[t] = (1 - SEASON_REGRESS) * self.team_elo[t] + SEASON_REGRESS * m
        self.team_year[t] = year
        if league not in INTERNATIONAL:
            self.league_teams[league].add(t)
        return self.team_elo[t]

    def features(self, game):
        """Pre-game features of one game (date, gameid, blue team row, red team row, blue players, red players).
        Returns (rec, ctx); ctx is what update() needs."""
        date, gid, b, r, bp, rp = game
        league = b["league"]
        year = date.year
        patch = b["patch"]
        bt, rt = b["teamkey"], r["teamkey"]
        rec = {"gameid": gid, "date": date, "league": league, "patch": patch,
               "blue_team": b["teamname"], "red_team": r["teamname"],
               "playoffs": float(b["playoffs"] == "1"),
               "is_international": float(league in INTERNATIONAL),
               "game_in_series": float(pd.to_numeric(b["game"], errors="coerce") or 1)}

        day = date.strftime("%Y-%m-%d")
        skey = (min(bt, rt), max(bt, rt), day)
        s = self.series[skey]
        rec["blue_series_wins"], rec["red_series_wins"] = (s[0], s[1]) if bt <= rt else (s[1], s[0])
        rec["blue_h2h_wins"], rec["red_h2h_wins"] = self.h2h[(bt, rt)], self.h2h[(rt, bt)]

        side_players = {}
        for side, t, pl in (("blue", bt, bp), ("red", rt, rp)):
            elo = self.get_team_elo(t, league, year)
            form = self.team_form[t]
            last = self.team_last_date.get(t)
            pkeys = list(pl["playerkey"])
            champs = list(pl["champion"].fillna("?"))
            pel = []
            for pk in pkeys:
                if pk not in self.player_elo:
                    self.player_elo[pk] = elo   # a new player starts at their team's level
                pel.append(self.player_elo[pk])
            prev = self.team_last_roster.get(t)
            champ_w, champ_g, pc_w, pc_g = self.champ_w, self.champ_g, self.pc_w, self.pc_g
            rec.update({
                f"{side}_elo": elo,
                f"{side}_player_elo_mean": float(np.mean(pel)),
                f"{side}_player_elo_min": float(np.min(pel)),
                f"{side}_log_games": math.log1p(self.team_games[t]),
                f"{side}_player_log_games": float(np.mean([math.log1p(self.player_games[p]) for p in pkeys])),
                f"{side}_last5_wr": shrunk(sum(list(form)[-5:]), len(list(form)[-5:]), 2),
                f"{side}_last20_wr": shrunk(sum(form), len(form), 4),
                f"{side}_days_rest": min((date - last).days, 365) if last is not None else 365.0,
                f"{side}_roster_continuity": (len(set(pkeys) & prev) / 5.0) if prev else 0.0,
                f"{side}_patch_team_wr": shrunk(self.tp_w[(patch, t)], self.tp_g[(patch, t)], TEAM_PATCH_PRIOR),
                f"{side}_champ_wr_mean": float(np.mean([shrunk(champ_w[(patch, c)], champ_g[(patch, c)], CHAMP_PRIOR) for c in champs])),
                f"{side}_champ_log_games": float(np.mean([math.log1p(champ_g[(patch, c)]) for c in champs])),
                f"{side}_player_champ_log_games": float(np.mean([math.log1p(pc_g[(p, c)]) for p, c in zip(pkeys, champs)])),
                f"{side}_player_champ_wr": float(np.mean([shrunk(pc_w[(p, c)], pc_g[(p, c)], CHAMP_PRIOR) for p, c in zip(pkeys, champs)])),
            })
            side_players[side] = (pkeys, champs)

        blue_win = 1.0 if b["result"] == "1" else 0.0
        rec["blue_win"] = blue_win
        # mid-game targets, blue minus red (NaN where the league has no snapshot data)
        for c in DIFF_TARGETS:
            rec[f"target_{c}"] = pd.to_numeric(b.get(c), errors="coerce")
        for m in (10, 15, 20):
            k, ok = pd.to_numeric(b.get(f"killsat{m}"), errors="coerce"), pd.to_numeric(b.get(f"opp_killsat{m}"), errors="coerce")
            rec[f"target_killdiffat{m}"] = k - ok
        return rec, (date, patch, bt, rt, skey, side_players)

    def update(self, rec, ctx):
        """Add one game's result to the state."""
        date, patch, bt, rt, skey, side_players = ctx
        blue_win = rec["blue_win"]
        exp_b = expected(rec["blue_elo"], rec["red_elo"])
        for t, won, e in ((bt, blue_win, exp_b), (rt, 1 - blue_win, 1 - exp_b)):
            k = K_NEW if self.team_games[t] < EST_GAMES else K_EST
            self.team_elo[t] += k * (won - e)
            self.team_games[t] += 1
            self.team_form[t].append(won)
            self.team_last_date[t] = date
            self.tp_g[(patch, t)] += 1
            self.tp_w[(patch, t)] += won
        exp_pb = expected(rec["blue_player_elo_mean"], rec["red_player_elo_mean"])
        for side, won, e in (("blue", blue_win, exp_pb), ("red", 1 - blue_win, 1 - exp_pb)):
            pkeys, champs = side_players[side]
            for p, c in zip(pkeys, champs):
                self.player_elo[p] += PLAYER_K * (won - e)
                self.player_games[p] += 1
                self.champ_g[(patch, c)] += 1
                self.champ_w[(patch, c)] += won
                self.pc_g[(p, c)] += 1
                self.pc_w[(p, c)] += won
        self.team_last_roster[bt], self.team_last_roster[rt] = set(side_players["blue"][0]), set(side_players["red"][0])
        winner, loser = (bt, rt) if blue_win else (rt, bt)
        self.h2h[(winner, loser)] += 1
        self.series[skey][0 if winner == skey[0] else 1] += 1
        self.last_date = date if self.last_date is None else max(self.last_date, date)


def compute_features(games, no_update=frozenset(), state=None):
    """Walk the games in order: read each game's pre-game features from the running state, then add
    its result to the state. Games in no_update are featurised but their results are not added.
    state: a FeatureState to continue from (default: an empty history). It is updated in place."""
    state = FeatureState() if state is None else state
    rows = []
    for game in games:
        rec, ctx = state.features(game)
        rows.append(rec)
        if game[1] in no_update:
            continue
        state.update(rec, ctx)
    return pd.DataFrame(rows)


def main():
    files = []
    for folder in (os.path.join(REPO, "oracle_raw"), REPO):       # oracle_raw/ first, then the repo folder
        files = sorted(f for f in glob.glob(os.path.join(folder, "20*_LoL_esports_match_data_from_OraclesElixir.csv"))
                       if int(os.path.basename(f)[:4]) >= FIRST_YEAR)
        if files:
            print(f"  reading {len(files)} Oracle's Elixir file(s) from {folder}")
            break
    if not files:
        sys.exit("No Oracle's Elixir CSVs found (looked in oracle_raw/ and the repo folder).")
    df = load_raw(files)

    games = assemble_games(df)
    print(f"  {len(games):,} complete games", flush=True)
    out = compute_features(games)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "games.csv")
    out.to_csv(path, index=False, encoding="utf-8")
    print(f"  wrote {len(out):,} games -> {path}")
    print(f"  date range {out['date'].min()} .. {out['date'].max()}, blue win rate {out['blue_win'].mean():.3f}")


if __name__ == "__main__":
    main()
