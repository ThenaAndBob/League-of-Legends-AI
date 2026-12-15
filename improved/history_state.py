"""
Save the feature history (Elo, form, head-to-head, champion / team / player win rates ...) after walking
every Oracle's Elixir game, so score_game.py can score a new game in seconds instead of ~15 minutes.

Rerun after every Oracle's Elixir download (the saved state only knows the games in the files it read):

    python3 improved/history_state.py                    -> improved/data/history_state.pkl
    python3 improved/history_state.py --until 2026-11-01 (testing: history up to, not including, that day)

Also saved, for matching names typed by hand or read from the live feed:
  team names -> team id, player names -> player id (the most recent id each name was used with),
  the leagues, champions and patches seen, the latest patch, the date of the latest game.
"""
import argparse
import os
import pickle
import time

import pandas as pd

import build_features as bf
from score_outside import oracle_files

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "data", "history_state.pkl")


def patch_key(p):
    try:
        a, b = str(p).split(".")[:2]
        return (int(a), int(b))
    except ValueError:
        return (-1, -1)


def team_player_lookup(df, players):
    """(team key, player name) -> player id last used by that name in that team: tells apart two
    players who share a name (e.g. two 'Shanks')."""
    ref = df[players & df["playerid"].notna() & df["playername"].notna()].sort_values("date")
    return dict(zip(zip(ref["teamkey"], ref["playername"].str.strip().str.lower()), ref["playerid"]))


def ambiguous(df, players):
    ref = df[players & df["playerid"].notna() & df["playername"].notna()]
    n = ref.groupby(ref["playername"].str.strip().str.lower())["playerid"].nunique()
    return set(n[n > 1].index)


def shared_team_names(df, teams):
    """Team names used by more than one team id: name -> [(teamid, league, last date), newest first]."""
    ref = df[teams & df["teamid"].notna() & df["teamname"].notna()].copy()
    ref["low"] = ref["teamname"].str.strip().str.lower()
    last = ref.sort_values("date").groupby(["low", "teamid"]).agg(league=("league", "last"), date=("date", "last"))
    n = last.groupby(level=0).size()
    out = {}
    for low in n[n > 1].index:
        d = last.loc[low].sort_values("date", ascending=False)
        out[low] = [(tid, r["league"], str(r["date"].date())) for tid, r in d.iterrows()]
    return out


def split_team_names(df, teams):
    """Team names that appear both with a team id and in games WITHOUT one (Oracle's Elixir sometimes leaves the
    id out): the history then keeps two separate teams. name -> (games without id, last such date)."""
    t = df[teams & df["teamname"].notna()]
    with_id = set(t.loc[t["teamid"].notna(), "teamname"].str.strip().str.lower())
    no_id = t[t["teamid"].isna()].assign(low=lambda d: d["teamname"].str.strip().str.lower())
    no_id = no_id[no_id["low"].isin(with_id)]
    g = no_id.groupby("low").agg(n=("gameid", "nunique"), last=("date", "max"))
    return {k: (int(r["n"]), str(r["last"].date())) for k, r in g.iterrows()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", help="only games before this date (YYYY-MM-DD); for testing")
    ap.add_argument("--out", default=STATE)
    a = ap.parse_args()
    t0 = time.time()
    df = bf.load_raw(oracle_files())
    if a.until:
        df = df[df["date"] < pd.Timestamp(a.until)]
    games = bf.assemble_games(df)
    print(f"  {len(games):,} complete games, walking the history...", flush=True)
    state = bf.FeatureState()
    bf.compute_features(games, state=state)

    def lookup(idc, namec, rows):
        ref = df[rows & df[idc].notna() & df[namec].notna()].sort_values("date")
        return dict(zip(ref[namec].str.strip().str.lower(), ref[idc]))

    teams = df["position"] == "team"
    players = df["position"].isin(bf.ROLES)
    patches = sorted({str(p) for p in df["patch"].dropna()}, key=patch_key)
    names = {
        "team_by_name": lookup("teamid", "teamname", teams),
        "player_by_name": lookup("playerid", "playername", players),
        "player_by_team_name": team_player_lookup(df, players),
        "ambiguous_player_names": ambiguous(df, players),
        "shared_team_names": shared_team_names(df, teams),
        "split_team_names": split_team_names(df, teams),
        "team_name_of_key": dict(zip(df.loc[teams, "teamkey"], df.loc[teams, "teamname"])),
        "known_team_keys": set(df.loc[teams, "teamkey"]),
        "known_player_keys": set(df.loc[players, "playerkey"]),
        "leagues": set(df["league"].dropna()),
        "champions": set(df.loc[players, "champion"].dropna()),
        "latest_patch": patches[-1] if patches else None,
        "patches": set(patches),
        "last_game": str(state.last_date),
        "games": len(games),
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump({"state": state, "names": names}, f)
    print(f"saved {a.out}: {len(games):,} games up to {state.last_date}, latest patch {names['latest_patch']} "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
