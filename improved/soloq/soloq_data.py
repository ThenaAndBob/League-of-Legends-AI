"""
Load the downloaded solo-queue games (improved/soloq/data/<region>/games.csv, from fetch_soloq.py) into
one table that matches the pro data, and report everything that doesn't match. Nothing is dropped
silently: every removed or changed row is counted and printed.

    python3 improved/soloq/soloq_data.py        just the report (how many games, per region / month / patch)

Used by improved/draft_soloq.py through load_soloq().

Returned table: match_id, region, date (datetime, UTC), patch ("16.07", the pro data's format), blue_win,
blue_top .. red_sup (champion names, as Oracle's Elixir writes them).
"""
import glob
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(HERE, "data")
ROLES = ["top", "jng", "mid", "bot", "sup"]
PICK_COLS = [f"{s}_{r}" for s in ("blue", "red") for r in ROLES]


def pro_patch(p):
    """Riot '16.7' -> pro '16.07'. Anything else -> None (reported)."""
    try:
        major, minor = str(p).split(".")[:2]
        return f"{int(major)}.{int(minor):02d}"
    except (ValueError, AttributeError):
        return None


def load_soloq(pro_champions=None, verbose=True):
    """All regions' games, de-duplicated. pro_champions: set of champion names in the pro data; solo-queue
    names not in it are reported (a new champion, or a spelling that doesn't match: worth checking)."""
    say = print if verbose else (lambda *a, **k: None)
    files = sorted(glob.glob(os.path.join(DATA_ROOT, "*", "games.csv")))
    old = os.path.join(DATA_ROOT, "games.csv")           # single-folder layout from before the per-region change
    if os.path.exists(old):
        files.append(old)
    if not files:
        say(f"no solo-queue games yet: no games.csv under {DATA_ROOT}/<region>/")
        return pd.DataFrame(columns=["match_id", "region", "date", "patch", "blue_win"] + PICK_COLS)
    df = pd.concat([pd.read_csv(f, dtype=str) for f in files], ignore_index=True)
    say(f"solo queue: {len(df):,} rows from {len(files)} file(s)")

    n = len(df)
    df = df.drop_duplicates("match_id")
    if len(df) < n:
        say(f"  {n - len(df):,} duplicate games removed (same match id in two files / regions)")

    missing = df[PICK_COLS + ["blue_win", "date", "patch"]].isna().any(axis=1)
    if missing.any():
        say(f"  {int(missing.sum()):,} games with a blank pick, result, date or patch: removed")
        df = df[~missing]

    unknown = df[PICK_COLS].apply(lambda c: c.str.startswith("UNKNOWN_")).any(axis=1)
    if unknown.any():
        names = pd.Series(df.loc[unknown, PICK_COLS].to_numpy().ravel())
        names = names[names.str.startswith("UNKNOWN_")].value_counts()
        say(f"  {int(unknown.sum()):,} games contain a champion Data Dragon couldn't name: removed. Ids: "
            + ", ".join(f"{k} ({v})" for k, v in names.items()))
        df = df[~unknown]

    df = df.assign(patch=df["patch"].map(pro_patch), date=pd.to_datetime(df["date"], errors="coerce"),
                   blue_win=pd.to_numeric(df["blue_win"], errors="coerce"))
    bad = df["patch"].isna() | df["date"].isna() | ~df["blue_win"].isin([0, 1])
    if bad.any():
        say(f"  {int(bad.sum()):,} games with an unreadable patch, date or result: removed")
        df = df[~bad]
    df["blue_win"] = df["blue_win"].astype(int)

    if pro_champions is not None:
        names = pd.Series(df[PICK_COLS].to_numpy().ravel()).value_counts()
        new = names[~names.index.isin(pro_champions)]
        if len(new):
            say(f"  {len(new)} solo-queue champion name(s) never seen in pro games (kept: a champion not yet "
                "played in pro, or a spelling mismatch to check): "
                + ", ".join(f"{k} ({v:,} picks)" for k, v in new.items()))
    return df.sort_values("date").reset_index(drop=True)


def main():
    df = load_soloq()
    if df.empty:
        sys.exit(0)
    print(f"\n{len(df):,} usable games, {df['date'].min()} to {df['date'].max()}")
    print("\nper region:\n" + df.groupby("region").size().to_string())
    print("\nper month:\n" + df.groupby(df["date"].dt.to_period("M")).size().to_string())
    print("\nper patch:\n" + df.groupby("patch").size().to_string())
    print(f"\nblue win rate: {df['blue_win'].mean():.3f}")


if __name__ == "__main__":
    main()
