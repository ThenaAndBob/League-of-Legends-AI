"""
Score the FINAL models (models/lgbm_final, models/mlp_final) on games from another source.

    python3 improved/score_outside.py path/to/outside.csv [--no-update] [--models lgbm_final,mlp_final]

The outside file must be in Oracle's Elixir's long format: one row per team (position = "team") and
one per player (position = top/jng/mid/bot/sup), 12 rows per game. Needed columns:
    gameid, league, date, side, position, teamname, playername, champion, result
Optional (reported when missing): patch, playoffs, game, teamid, playerid
A file in another format needs converting to this first.

Features are computed exactly as build_features.py does, by walking ALL games (Oracle's Elixir + the
outside games) in date order: each game's features come only from games before it.
  default      outside games also update the history (their results feed later games' features)
  --no-update  outside games are scored but never added to the history (use this if the outside data
               may repeat games that are already in Oracle's Elixir, or is too unreliable to learn from)

Nothing missing is zeroed out silently. The script reports:
  - missing columns and blank values, and what the model sees instead
  - games skipped (not 1+1 team rows and 5+5 players, or no clear result) and why
  - teams and players not found in the Oracle's Elixir history (they start with no history)
  - outside games that look like games already in Oracle's Elixir (same day, same two teams)

Output: improved/predictions/outside_<file name>.csv, and log loss / accuracy / Brier per league.
"""
import argparse
import glob
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

import build_features as bf
from common import HERE, MODEL_DIR, PRED_DIR, metrics, symmetric_predict

NEEDED = ["gameid", "league", "date", "side", "position", "teamname", "playername", "champion", "result"]
OPTIONAL = {
    "patch": "champion and team win rates on the patch are computed with an unknown patch (only games "
             "with the same unknown patch count), i.e. close to 50%",
    "playoffs": "treated as not playoffs (0)",
    "game": "treated as game 1 of the series",
    "teamid": "teams are matched to Oracle's Elixir history by team name instead",
    "playerid": "players are matched to Oracle's Elixir history by player name instead",
}


def oracle_files():
    for folder in (os.path.join(os.path.dirname(HERE), "oracle_raw"), os.path.dirname(HERE)):
        files = sorted(f for f in glob.glob(os.path.join(folder, "20*_LoL_esports_match_data_from_OraclesElixir.csv"))
                       if int(os.path.basename(f)[:4]) >= bf.FIRST_YEAR)
        if files:
            return files
    sys.exit("No Oracle's Elixir CSVs found (looked in oracle_raw/ and the repo folder).")


def load_outside(path):
    raw = pd.read_csv(path, dtype=str, low_memory=False, encoding="utf-8")
    missing = [c for c in NEEDED if c not in raw.columns]
    if missing:
        sys.exit(f"The outside file is missing required columns: {missing}. Nothing was scored.")
    print(f"\nOutside file: {len(raw):,} rows, {raw['gameid'].nunique():,} game ids")
    for c, effect in OPTIONAL.items():
        if c not in raw.columns:
            print(f"  MISSING column '{c}': {effect}")
            raw[c] = np.nan
        else:
            n = int(raw[c].isna().sum())
            if n:
                print(f"  {n:,} blank values in '{c}': {effect}")
    is_player = raw["position"].str.lower() != "team"
    for c in NEEDED:
        # team rows never have a player name or champion
        n = int(raw.loc[is_player, c].isna().sum()) if c in ("playername", "champion") else int(raw[c].isna().sum())
        if n:
            print(f"  {n:,} blank values in required column '{c}'"
                  + (" (champion shown to the model as unknown '?')" if c == "champion" else
                     " (those games will be skipped)" if c in ("date", "gameid", "side", "result") else ""))
    raw = raw[[c for c in raw.columns if c in bf.USECOLS]]
    raw["gameid"] = "OUTSIDE:" + raw["gameid"].astype(str)        # can never collide with an Oracle's Elixir id
    return raw


def prepare(raw):
    """The same cleaning as build_features.load_raw."""
    df = raw.copy()
    df["position"] = df["position"].str.lower()
    df["side"] = df["side"].str.lower()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "gameid"])
    df["teamkey"] = df["teamid"].fillna(df["teamname"]).fillna("?")
    df["playerkey"] = df["playerid"].fillna(df["playername"]).fillna("?")
    return df


def match_names(out, oe):
    """Where the outside data has no id, use the id Oracle's Elixir uses for that name (most recent).
    Reports names that aren't found: those teams/players start with no history."""
    for kind, idc, namec, keyc, pos in (("team", "teamid", "teamname", "teamkey", out["position"] == "team"),
                                         ("player", "playerid", "playername", "playerkey", out["position"] != "team")):
        ref = oe[oe[idc].notna() & oe[namec].notna()].sort_values("date")
        by_name = dict(zip(ref[namec].str.lower(), ref[idc]))
        known = set(oe[keyc])
        need = pos & out[idc].isna() & out[namec].notna()
        mapped = out.loc[need, namec].str.lower().map(by_name)
        out.loc[need & mapped.notna().reindex(out.index, fill_value=False), keyc] = mapped.dropna()
        unknown = sorted(set(out.loc[pos, keyc]) - known)
        names = out.loc[pos & out[keyc].isin(unknown), namec].dropna().unique()
        if len(names):
            shown = ", ".join(map(str, names[:30])) + (" ..." if len(names) > 30 else "")
            print(f"  {len(names):,} {kind} name(s) not recognised in the Oracle's Elixir history "
                  f"(they start with no history): {shown}")
    return out


def skipped_report(df, games):
    kept = {g[1] for g in games}
    t = df[df["position"] == "team"]
    p = df[df["position"].isin(bf.ROLES)]
    reasons = defaultdict(list)
    tcount = t.groupby("gameid")["side"].value_counts().unstack(fill_value=0)
    pcount = p.groupby("gameid")["side"].value_counts().unstack(fill_value=0)
    for gid in sorted(set(df["gameid"]) - kept):
        if gid not in tcount.index or tcount.loc[gid].get("blue", 0) != 1 or tcount.loc[gid].get("red", 0) != 1:
            reasons["not exactly one blue and one red team row"].append(gid)
        elif gid not in pcount.index or pcount.loc[gid].get("blue", 0) != 5 or pcount.loc[gid].get("red", 0) != 5:
            reasons["not 5 players per side"].append(gid)
        else:
            reasons["result missing or not one win and one loss"].append(gid)
    for r, gids in reasons.items():
        print(f"  SKIPPED {len(gids):,} game(s), {r}: {', '.join(g.replace('OUTSIDE:', '') for g in gids[:10])}"
              + (" ..." if len(gids) > 10 else ""))


def duplicates_report(out_games, oe_games):
    """Same calendar day and same two team keys in both sources."""
    def key(g):
        return (g[0].strftime("%Y-%m-%d"), *sorted((g[2]["teamkey"], g[3]["teamkey"])))
    e = {key(g) for g in oe_games}
    both = [g[1] for g in out_games if key(g) in e]
    if both:
        print(f"  {len(both):,} outside game(s) have the same day and teams as a game in Oracle's Elixir "
              f"(possible duplicates; consider --no-update)")


def load_model(name):
    """LightGBM models are scored in this process; PyTorch ones in a child process, because on macOS the
    two libraries' OpenMP copies crash when loaded together."""
    folder = os.path.join(MODEL_DIR, name)
    if name.startswith("lgbm"):
        import lightgbm as lgb
        booster = lgb.Booster(model_file=os.path.join(folder, "model.txt"))
        cols = booster.feature_name()
        return lambda X: booster.predict(X[cols])

    def predict(X):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            X.to_pickle(os.path.join(tmp, "X.pkl"))
            subprocess.run([sys.executable, __file__, "--mlp-child", folder, tmp], check=True)
            return np.load(os.path.join(tmp, "p.npy"))
    return predict


def mlp_child(folder, tmp):
    import torch
    import train_mlp
    d = torch.load(os.path.join(folder, "model.pt"), weights_only=False)
    model = train_mlp.Classifier(len(d["columns"]))
    model.load_state_dict(d["state"])
    model.eval()
    X = pd.read_pickle(os.path.join(tmp, "X.pkl"))
    Z = np.nan_to_num((X[d["columns"]].to_numpy(float) - d["mean"]) / d["std"], nan=0.0)
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(Z, dtype=torch.float32))).numpy()
    np.save(os.path.join(tmp, "p.npy"), p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--no-update", action="store_true")
    ap.add_argument("--models", default="lgbm_final,mlp_final")
    args = ap.parse_args()
    names = args.models.split(",")
    for n in names:
        if not os.path.isdir(os.path.join(MODEL_DIR, n)):
            sys.exit(f"models/{n}/ not found: run train_final.py first.")

    out_raw = load_outside(args.path)
    print("\nLoading Oracle's Elixir history (takes a few minutes)...")
    oe = bf.load_raw(oracle_files())
    out = match_names(prepare(out_raw), oe)

    out_games = bf.assemble_games(out)
    skipped_report(out, out_games)
    oe_games = bf.assemble_games(oe)
    duplicates_report(out_games, oe_games)
    print(f"  {len(out_games):,} outside games will be scored")
    if not out_games:
        sys.exit("No complete outside games to score.")

    all_games = sorted(oe_games + out_games, key=lambda g: (g[0], str(g[1])))
    no_update = {g[1] for g in out_games} if args.no_update else frozenset()
    print(f"\nComputing features for {len(all_games):,} games "
          f"(outside games {'do not ' if args.no_update else ''}update the history)...")
    feats = bf.compute_features(all_games, no_update=no_update)
    feats = feats[feats["gameid"].str.startswith("OUTSIDE:")].reset_index(drop=True)

    res = pd.DataFrame({"gameid": feats["gameid"].str.replace("OUTSIDE:", "", regex=False),
                        "date": feats["date"], "league": feats["league"],
                        "blue_team": feats["blue_team"], "red_team": feats["red_team"],
                        "blue_win": feats["blue_win"]})
    for n in names:
        res[f"p_blue_{n}"] = symmetric_predict(load_model(n), feats)

    os.makedirs(PRED_DIR, exist_ok=True)
    path = os.path.join(PRED_DIR, f"outside_{os.path.splitext(os.path.basename(args.path))[0]}.csv")
    res.to_csv(path, index=False)
    print(f"\nsaved {path}")

    rows = []
    for league, g in [("ALL", res)] + sorted(res.groupby("league"), key=lambda x: -len(x[1])):
        for n in names:
            m = metrics(g["blue_win"], g[f"p_blue_{n}"])
            rows.append({"league": league, "model": n, "games": m["n"], "log_loss": m["log_loss"],
                         "accuracy": m["accuracy"], "brier": m["brier"]})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print("\n" + table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n(log loss 0.6931 = always guessing 50%; leagues with few games are noisy)")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--mlp-child":
        mlp_child(sys.argv[2], sys.argv[3])
    else:
        main()
