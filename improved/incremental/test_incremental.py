"""
Checks the incremental pipeline against YOUR original pipeline, on synthetic Oracle's Elixir data
(the real files are not needed). Run:  python3 improved/incremental/test_incremental.py

  1. resumable history (derived.py) == lol_split_by_league.compute_derived, all at once and in pieces
  2. full run of update.py (with patches like 14.10) == lol_split_by_league.py + test.py (oneLine, fix_winner, format,
     vectorise) + ai.py's column selection, column for column
  3. the same games fed in three runs (new players/champions/teams appear later, a game arrives
     late, a game is corrected, a same-timestamp game arrives out of order, a game is removed, a
     game becomes a remake, columns are re-typed) == one full run of the final data, game for game
  4. a run with nothing new writes nothing
  5. widen_first_layer keeps a model's outputs identical
  6. predictions: an unknown name is zeroed out with a message (registry.py and test.py's vectorise)
"""
import contextlib
import io
import os
import random
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from derived import LeagueHistory, lsl                        # noqa: E402
from load import load_all, per_league_report                  # noqa: E402
from original_spec import REPO, ai_columns                    # noqa: E402
from update import convert, run_update                        # noqa: E402
from widen import widen_first_layer                           # noqa: E402

ROLES = ["top", "jng", "mid", "bot", "sup"]
CHAMPS = ["Ahri", "Azir", "Kai'Sa", "Lee Sin", "Nautilus", "Orianna", "Rell", "Renekton", "Sejuani",
          "Varus", "Vi", "Wukong", "Xayah", "Yone", "Zeri", "Jax", "Ksante", "Rakan", "Ezreal", "Taliyah",
          "Gnar", "Maokai", "Syndra", "Caitlyn", "Braum", "Viego", "Corki", "Ashe", "Leona", "Poppy"]


# ------------------------------------------------------------- synthetic data ----
def make_games(seed=1):
    rng = random.Random(seed)
    games = []
    for league in ["LCK", "NLC", "LFL"]:                     # NLC is not in the 30 leagues
        teams = {f"{league} Team {c}": [f"{league[:2]}{c}{r}" for r in ROLES] for c in "ABCD"}
        day = 0
        for g in range(46):
            if g % 3 == 0:
                day += 1
                t1, t2 = rng.sample(sorted(teams), 2)
            date = (datetime(2024, 11, 1) + timedelta(days=20 * day)).strftime("%Y-%m-%d") + f" {10 + g % 3:02d}:00:00"
            games.append(dict(league=league, gameid=f"{league}_{g:03d}", date=date, t1=t1, t2=t2,
                              p1=list(teams[t1]), p2=list(teams[t2]), patch=["14.01", "14.02", "14.10"][min(day // 6, 2)],
                              champs=rng.sample(CHAMPS[:26], 10), bans=rng.sample(CHAMPS[:26], 10),
                              blue_won=rng.random() < 0.55, length=rng.randint(1500, 2400), game=g % 3 + 1,
                              split="Spring" if g < 30 else "Spring Playoffs", seed=rng.randint(0, 10 ** 9)))
    games[5]["length"] = 200                                   # a remake: skipped by process_league
    # the last 6 LFL games (last run only): new player, new champion (sorts first), new team
    for g in games[-6:]:
        g["p1"][2] = "NewKid"
        g["champs"][0] = "Aatrox"
    games[-1]["t2"] = "Brand New Team"
    games[10]["date"] = games[11]["date"]                     # two LCK games with the same timestamp
    return games


def raw_rows(g):
    rng = random.Random(g["seed"])
    year = g["date"][:4]
    base = dict(gameid=g["gameid"], datacompleteness="complete", url="", league=g["league"], year=year,
                split=g["split"], playoffs=0, date=g["date"], game=g["game"], patch=g["patch"])
    rows = []
    for side, team, players, won, champs, bans in [
            ("Blue", g["t1"], g["p1"], g["blue_won"], g["champs"][:5], g["bans"][:5]),
            ("Red", g["t2"], g["p2"], not g["blue_won"], g["champs"][5:], g["bans"][5:])]:
        common = dict(base, side=side, teamname=team, result=int(won), gamelength=g["length"])
        objs = {c: rng.randint(0, 5) for c in lsl.TEAM_OBJ_COLS if c not in ("gamelength", "result")}
        for i, (p, ch, r) in enumerate(zip(players, champs, ROLES)):
            stats = {c: rng.randint(0, 3000) for c in lsl.PLAYER_STAT_COLS}
            snaps = {c: rng.randint(-500, 5000) for m in lsl.MINUTES for c in lsl.SNAPSHOT_COLS[m]}
            rows.append({**common, **objs, **stats, **snaps,
                         "participantid": i + (1 if side == "Blue" else 6), "position": r, "playername": p,
                         "champion": ch, "firstpick": int(side == "Blue" and i == 0)})
        rows.append(dict(common, participantid=100 if side == "Blue" else 200, position="team", playername="",
                         champion="", firstpick=int(side == "Blue"), **objs,
                         **{f"ban{i + 1}": b for i, b in enumerate(bans)}))
    return rows


def write_raw(games, folder, floats=False):
    os.makedirs(folder, exist_ok=True)
    df = pd.DataFrame([r for g in games for r in raw_rows(g)])
    if floats:                                                 # same values, written as 123.0 instead of 123
        for c in ["kills", "deaths", "totalgold", "teamkills"]:
            df[c] = df[c].astype(float)
    files = []
    for year in ("2024", "2025"):
        path = os.path.join(folder, f"syn_{year}.csv")
        df[df["year"] == year].to_csv(path, index=False)
        files.append(path)
    return files


# -------------------------------------------------------------- the checks ----
def check_history(files):
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    ldf = df[df["league"] == "LCK"]
    want = lsl.compute_derived(ldf, "LCK")
    h = LeagueHistory("LCK")
    got = h.advance(ldf)
    assert got == want, "history differs from compute_derived (all at once)"
    order = ldf[ldf["position"] == "team"].sort_values(["date", "gameid"]).drop_duplicates("gameid")["gameid"].tolist()
    h, got = LeagueHistory("LCK"), {}
    for part in (order[:10], order[10:11], order[11:30], order[30:]):
        got.update(h.advance(ldf[ldf["gameid"].isin(part)]))
    assert got == want, "history differs from compute_derived (in pieces)"
    print("1. history == compute_derived, all at once and in 4 pieces: OK")


def run_original(files, folder):
    """Your pipeline, unchanged, in a scratch folder: lol_split_by_league.py, then test.py's steps."""
    for d in ["output", "oneLine_data", "prev_data", "correct_types", "vectorised"]:
        os.makedirs(os.path.join(folder, d), exist_ok=True)
    env = dict(os.environ, PYTHONPATH=REPO)
    subprocess.run([sys.executable, os.path.join(REPO, "lol_split_by_league.py"), "--local", *files,
                    "--outdir", "output"], cwd=folder, check=True, capture_output=True, env=env)
    code = ("import sys; sys.path.insert(0, %r); import test; f = test.bob\n"
            "f.oneLineAll(); f.combineAll()\n"
            "[f.fix_winner(x) for x in f.files]; f.fix_winner('all.csv'); f.from_winner_fix()\n" % REPO)
    subprocess.run([sys.executable, "-c", code], cwd=folder, check=True, capture_output=True, env=env)
    in_ignore, mid = ai_columns()
    v = pd.read_csv(os.path.join(folder, "vectorised", "all.csv"), header=None, dtype=str, keep_default_na=False)
    labels = list(v.iloc[0]); body = v.iloc[1:].to_numpy()
    num = np.vectorize(convert, otypes=[np.float64])(body)
    is_in = np.array([l not in in_ignore for l in labels])
    is_mid = np.array([l in in_ignore and l in mid for l in labels])
    return num[:, is_in], num[:, is_mid], num[:, labels.index("winner")]


def sorted_rows(*parts):
    m = np.hstack([p.reshape(len(p), -1) for p in parts])
    return m[np.lexsort(m.T[::-1])]


def check_full(files, folder, data_dir):
    Xo, Mo, Wo = run_original(files, folder)
    with contextlib.redirect_stdout(io.StringIO()):
        run_update(files, data_dir)
    d = load_all(data_dir)
    X = d.X.toarray()
    assert X.shape[1] == Xo.shape[1], f"columns: incremental {X.shape[1]} vs original {Xo.shape[1]}"
    assert X.shape[0] == Xo.shape[0], f"games: incremental {X.shape[0]} vs original {Xo.shape[0]}"
    a, b = sorted_rows(X, d.Ymid, d.winner), sorted_rows(Xo, Mo, Wo)
    assert np.allclose(a, b, atol=1e-4), f"max difference {np.abs(a - b).max()}"
    assert set(d.meta["league"]) == {"LCK", "LFL"}, "league column wrong"
    patch_col = d.registry.numeric_id[d.registry.columns.index("patch")]
    assert set(np.unique(X[:, patch_col])) == {1401, 1402, 1410}, np.unique(X[:, patch_col])
    print(f"2. full run == original pipeline: {X.shape[0]} games x {X.shape[1]} input columns, "
          f"{d.Ymid.shape[1]} mid-game targets, identical: OK")
    return d


def as_dicts(d):
    names = d.feature_names()
    out = {}
    for i, gid in enumerate(d.meta["gameid"]):
        row = d.X[i]
        out[gid] = ({names[j]: v for j, v in zip(row.indices, row.data)}, tuple(d.Ymid[i]), d.winner[i],
                    d.meta["league"][i])
    return out


def stages(games):
    """Three downloads. Run 1: an early LCK game (late) and one of two same-timestamp LCK games (tie)
    are missing, and an LFL game has a wrong value that is corrected later (changed). Run 2 adds the
    late game and the correction. Run 3 adds the tie game (it sorts BEFORE a game already processed),
    6 LFL games with a new player/champion/team, removes an LCK game, turns another into a remake,
    and writes some columns as decimals (123.0) without changing their values."""
    late, tie, changed, removed, remake = games[3], games[10], games[100], games[30], games[20]
    final = [dict(g) for g in games if g is not removed]
    for g in final:
        if g["gameid"] == remake["gameid"]:
            g["length"] = 200
    run1 = [dict(g) for g in games[:-20] if g is not late and g is not tie]
    for g in run1:
        if g["gameid"] == changed["gameid"]:
            g["length"] = 1111
    run2 = [g for g in games[:-6] if g is not tie]
    return run1, run2, final


def check_incremental(games, folder):
    run1, run2, final = stages(games)
    full_dir = os.path.join(folder, "data_final_full")
    with contextlib.redirect_stdout(io.StringIO()):
        run_update(write_raw(final, os.path.join(folder, "raw_final")), full_dir)
    full = load_all(full_dir)

    data_dir = os.path.join(folder, "data")
    logs = []
    for i, (gs, floats) in enumerate([(run1, False), (run2, False), (final, True)], 1):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            run_update(write_raw(gs, os.path.join(folder, f"raw{i}"), floats=floats), data_dir)
        logs.append(buf.getvalue())
    inc = load_all(data_dir)
    a, b = as_dicts(inc), as_dicts(full)
    assert a.keys() == b.keys(), f"games differ: {sorted(set(a) ^ set(b))}"
    bad = [g for g in a if a[g][0] != b[g][0] or a[g][1:] != b[g][1:]]
    assert not bad, f"{len(bad)} games differ, e.g. {bad[:3]}"
    assert "LCK_030" not in a and "LCK_020" not in a, "removed / remade game still loaded"
    assert "replaying history" in logs[1], "the late game should have caused a replay"
    lfl3 = [l for l in logs[2].splitlines() if l.startswith("  [LFL]")]
    assert lfl3 == ["  [LFL] 6 new/changed"], f"decimals should not count as changes: {lfl3}"
    lck3 = [l for l in logs[2].splitlines() if l.startswith("  [LCK]")][0]
    assert "1 removed" in lck3 and "replaying history" in lck3, lck3
    assert "NewKid" in logs[2] and "Aatrox" in logs[2], "new names should be reported"
    print(f"3. three runs == one full run of the final data, {len(a)} games compared feature by feature: OK")
    print("   (late game, corrected game, same-timestamp game out of order, removed game, game turned")
    print("    into a remake, new player/champion/team, columns re-typed as decimals)")
    print("   what the runs printed:")
    for i, log in enumerate(logs, 1):
        for line in log.strip().splitlines():
            if line.startswith(("  [", "  new names", "  input columns", "batch", "  registry", "  leagues")):
                print(f"   run {i}: {line.strip()}")

    n1 = inc.registry.n_features
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert run_update(write_raw(final, os.path.join(folder, "raw3")), data_dir) is None
    assert "No new, changed or removed games" in buf.getvalue()
    assert load_all(data_dir).registry.n_features == n1
    print("4. a run with nothing new writes nothing: OK")
    return inc


def check_widen():
    torch.manual_seed(0)
    n_old, n_new, extra = 20, 27, 5
    model = nn.Module(); model.net = nn.Sequential(nn.Linear(n_old + extra, 8), nn.ReLU(), nn.Linear(8, 1))
    x, e = torch.randn(4, n_old), torch.randn(4, extra)
    before = model.net(torch.cat([x, e], 1))
    widen_first_layer(model, n_old, n_new)
    after = model.net(torch.cat([x, torch.randn(4, n_new - n_old), e], 1))
    assert torch.allclose(before, after), "widening changed the output"
    print("5. widened model gives identical outputs (new columns at the X/extra boundary): OK")


def check_predictions(inc, folder):
    reg = inc.registry
    p = reg.columns.index("playername")
    row = [""] * len(reg.columns)
    row[p] = "NewKid"; row[p + 1] = "0"
    ids, _ = reg.encode(row, convert)
    assert len(ids) == 1
    row[p] = "NeverSeenBefore"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ids, _ = reg.encode(row, convert)
    assert ids == [] and "'NeverSeenBefore' in column 'playername#0' was not recognised and was zeroed out" in buf.getvalue()
    print(f"6a. registry: {buf.getvalue().strip()}")

    # test.py vectorise in prediction mode ("N"), as prediction_consumer.py calls it
    ct = pd.read_csv(os.path.join(folder, "correct_types", "all.csv"), dtype=str, keep_default_na=False)
    one = ct.iloc[:1].copy()
    col = list(ct.columns).index("playername")
    one.iloc[0, col] = "NeverSeenBefore"
    one.to_csv(os.path.join(folder, "pred.csv"), index=False)
    code = ("import sys; sys.path.insert(0, %r); import test\n"
            "test.bob.vectorise('pred', test.bob.default_to_count, 'N')\n" % REPO)
    r = subprocess.run([sys.executable, "-c", code], cwd=folder, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    msg = [l for l in r.stdout.splitlines() if "not recognised" in l]
    assert msg == ["Name 'NeverSeenBefore' in column 'playername' was not recognised and was zeroed out"], r.stdout[-500:]
    vec = pd.read_csv(os.path.join(folder, "pred_vectorised.csv"), header=None, dtype=str).to_numpy()
    lab = list(vec[0])
    first = lab.index("playername")
    width = lab.count("playername") // 10
    assert all(v == "0" for v in vec[1][first:first + width]), "unknown player's one-hot is not all zeros"
    print(f"6b. test.py vectorise: {msg[0]}, one-hot all zeros, no crash: OK")


def main():
    folder = tempfile.mkdtemp(prefix="lol_incremental_test_")
    try:
        games = make_games()
        files = write_raw(games, os.path.join(folder, "raw"))
        check_history(files)
        full = check_full(files, folder, os.path.join(folder, "data_full"))
        inc = check_incremental(games, folder)
        check_widen()
        check_predictions(inc, folder)
        print(per_league_report(full.meta["league"], (full.winner == -1).astype(float),
                                np.full(len(full.winner), 0.5)).to_string(index=False))
        print("all checks passed")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
