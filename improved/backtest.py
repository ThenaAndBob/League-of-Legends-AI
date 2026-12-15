"""
Multi-year walk-forward backtest, 2022-01 .. latest month: every game is scored by a model retrained on ALL games
before its month (recency-weighted, as in real use). Fixed rounds = the validation-chosen best iteration of the
matching once-trained model (no early stopping is possible inside a walk-forward).

Caveat (not hidden): the rounds and the margin-rating settings were chosen on 2025 H2, so months up to 2025-12
are not fully out-of-sample for those settings (no game RESULT of a scored month is ever used to train the model
that scores it). 2026 is fully out-of-sample.

Writes backtest/<name>.csv (gameid, date, league, blue_win, p_blue); does NOT touch predictions/ (the 2026 test
comparison stays as it is), then backtest/summary.md: log loss per year and per tier, paired differences
with a series-clustered bootstrap.

    python3 improved/backtest.py                    all models below
    python3 improved/backtest.py --models a,b       only these
    python3 improved/backtest.py --summary          only rewrite the summary from saved files
"""
import argparse
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import HERE, MODEL_DIR, Scaler, augmented, load_games, recency_weights, symmetric_predict, with_extra
from compare_models import boot_diff, fmt_ci, ll, series_ids, tier
from train_lgbm import PARAMS
from train_lgbm_margin import make_extra
from train_lgbm_nodraft import DRAFT

OUT = os.path.join(HERE, "backtest")
START = pd.Timestamp("2022-01-01")
# name: (rounds taken from, margin, players, draft)
MODELS = {
    "bt_elo_only": (None, False, False, False),
    "bt_lgbm_nodraft": ("lgbm_nodraft", False, False, False),
    "bt_lgbm_draft_rolling": ("lgbm_draft_rolling", False, False, True),
    "bt_lgbm_nodraft_margin_players": ("lgbm_nodraft_margin_players", True, True, False),
    "bt_lgbm_draft_rolling_margin_players": ("lgbm_draft_rolling_margin_players", True, True, True),
}
REFS = ["bt_lgbm_nodraft", "bt_lgbm_draft_rolling", "bt_elo_only"]


def run(name, games):
    src, margin, players, draft = MODELS[name]
    t0 = time.time()
    extra = make_extra(margin, draft, players) if (margin or draft) else None
    rounds = None
    if src:
        with open(os.path.join(MODEL_DIR, src, "info.json"), encoding="utf-8") as f:
            rounds = int(json.load(f)["settings"]["best_iteration"])
    scored = games[games["date"] >= START]
    month = scored["date"].dt.to_period("M")
    p = pd.Series(np.nan, index=scored.index)

    def design(df):
        if extra is None:
            X, y, _ = augmented(df)
        else:
            X, y = with_extra(df, extra)
        if not draft:
            X = X[[c for c in X.columns if not c.endswith(DRAFT)]]
        return X, y

    for m in sorted(month.unique()):
        start = m.start_time
        fit = games[games["date"] < start]
        rows = scored[month == m]
        if margin:      # margin ratings start in 2018 with no history: train from 2019 on
            fit = fit[fit["date"] >= pd.Timestamp("2019-01-01")]
        X, y = design(fit)
        w = np.concatenate([recency_weights(fit["date"], start)] * 2)
        if src is None:
            cols = ["diff_elo", "t1_is_blue"]
            sc = Scaler().fit(X[cols])
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[cols]), y)
            fn = lambda Xdf, lr=lr, sc=sc: lr.predict_proba(sc.transform(Xdf[cols]))[:, 1]
        else:
            b = lgb.train(PARAMS, lgb.Dataset(X, y, weight=w), num_boost_round=rounds)
            fn = lambda Xdf, b=b, cols=list(X.columns): b.predict(Xdf[cols])
        p[rows.index] = symmetric_predict(fn, rows, extra)
        if m.month == 1 or m == month.max():
            print(f"  {name} {m}: {len(rows):,} games, trained on {len(fit):,}  ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(OUT, exist_ok=True)
    out = scored[["gameid", "date", "league", "blue_win"]].assign(p_blue=p.to_numpy())
    out.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    print(f"  {name}: {len(out):,} games, log loss {ll(out['blue_win'].to_numpy(float), out['p_blue'].to_numpy()).mean():.4f}"
          f" ({time.time() - t0:.0f}s)")


def summary(games):
    rng = np.random.default_rng(0)
    P = {}
    for n in MODELS:
        f = os.path.join(OUT, f"{n}.csv")
        if os.path.exists(f):
            P[n] = pd.read_csv(f).set_index("gameid")["p_blue"]
    if not P:
        sys.exit("no backtest files yet")
    T = games[games["date"] >= START].copy()
    T["series"] = series_ids(T)
    T["tier"] = T.apply(tier, axis=1)
    T = T.set_index("gameid")
    ids = T.index
    for p in P.values():
        ids = ids.intersection(p.dropna().index)
    T = T.loc[ids]
    y = T["blue_win"].to_numpy(float)
    L = {n: ll(y, P[n].reindex(ids).to_numpy()) for n in P}
    years = sorted(T["date"].dt.year.unique())
    refs = [r for r in REFS if r in P]
    lines = ["# Walk-forward backtest, monthly refits", "",
             f"{len(ids):,} games from {START.date()} on, {T['series'].nunique():,} series. Every game scored by a model "
             "trained only on games before its month. Measured. Caveat: rounds and margin-rating settings were chosen "
             "on 2025 H2, so 2022-2025 is not fully out-of-sample for those settings; 2026 is.", "",
             "## Log loss per year", "", "| Model | " + " | ".join(f"{yr} ({(T['date'].dt.year == yr).sum():,})"
                                                                     for yr in years) + " | all |",
             "|---|" + "---|" * (len(years) + 1)]
    order = sorted(P, key=lambda n: L[n].mean())
    for n in order:
        lines.append(f"| {n} | " + " | ".join(f"{L[n][(T['date'].dt.year == yr).to_numpy()].mean():.4f}" for yr in years)
                     + f" | {L[n].mean():.4f} |")
    for r in refs:
        lines += ["", f"Difference vs **{r}** per year (95% interval resampling series; * excludes 0):", "",
                  "| Model | " + " | ".join(str(yr) for yr in years) + " | all |", "|---|" + "---|" * (len(years) + 1)]
        for n in order:
            if n == r:
                continue
            cells = []
            for yr in years + ["all"]:
                sel = np.ones(len(T), bool) if yr == "all" else (T["date"].dt.year == yr).to_numpy()
                cells.append(fmt_ci(*boot_diff(L[n][sel], L[r][sel], T["series"].to_numpy()[sel], rng)))
            lines.append(f"| {n} | " + " | ".join(cells) + " |")
    tiers = ["major", "other top", "second tier", "international"]
    lines += ["", "## Log loss per tier, all years", "",
              "| Model | " + " | ".join(f"{t} ({(T['tier'] == t).sum():,})" for t in tiers) + " |",
              "|---|" + "---|" * len(tiers)]
    for n in order:
        lines.append(f"| {n} | " + " | ".join(f"{L[n][(T['tier'] == t).to_numpy()].mean():.4f}" for t in tiers) + " |")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    games = load_games()
    if not a.summary:
        for n in a.models.split(","):
            run(n, games)
    summary(games)


if __name__ == "__main__":
    main()
