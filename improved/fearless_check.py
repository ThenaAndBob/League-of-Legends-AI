"""
Fearless-draft check. In Fearless draft a champion played in one game of a series can't be picked again in that
series, so late games are drafted from deeper champion pools. Question: did the models get worse on games 2-3+
relative to game 1 after each league switched?

1. Each league's switch, from the data: per league and month, the share of series of 2+ games in which NO
   champion appears in two games. The switch month = the first month from which that share stays >= 90%
   (months with at least 3 such series).
2. Log loss by game number (1, 2, 3+) before vs after the switch, on the walk-forward backtest predictions
   (backtest/*.csv, 2022 on) for leagues that switched, with the change in (game k minus game 1) and a
   series-clustered bootstrap interval.

    python3 improved/fearless_check.py     -> improved/fearless_check.md
"""
import os

import numpy as np
import pandas as pd

from common import HERE, load_games
from compare_models import ll, series_ids

OUT = os.path.join(HERE, "fearless_check.md")
BT = os.path.join(HERE, "backtest")
MODELS = ["bt_lgbm_nodraft", "bt_lgbm_draft_rolling", "bt_lgbm_draft_rolling_margin_players"]
N_BOOT = 2000


def main():
    g = load_games()
    g["series"] = series_ids(g)
    picks = pd.read_csv(os.path.join(HERE, "data", "draft_picks.csv")).set_index("gameid")
    g = g[g["gameid"].isin(picks.index)].copy()
    champs = picks.reindex(g["gameid"]).to_numpy()
    g["champs"] = [set(r) for r in champs]

    # 1. per series: any champion in two games?
    rows = []
    for sid, s in g.groupby("series"):
        if len(s) < 2:
            continue
        seen, rep = set(), False
        for c in s.sort_values("date")["champs"]:
            if seen & c:
                rep = True
            seen |= c
        rows.append({"series": sid, "league": s["league"].iloc[0], "month": s["date"].min().to_period("M"),
                     "fearless": not rep})
    S = pd.DataFrame(rows)
    share = S.groupby(["league", "month"]).agg(n=("fearless", "size"), share=("fearless", "mean")).reset_index()
    share = share[share["n"] >= 3]
    switch = {}
    for lg, d in share.groupby("league"):
        d = d.sort_values("month")
        ok = d["share"].to_numpy() >= 0.9
        for i in range(len(d)):
            if ok[i:].all() and len(d) - i >= 2:
                switch[lg] = d["month"].iloc[i]
                break
    lines = ["# Fearless-draft check", "",
             "Switch month per league, found from the data (first month from which >= 90% of series of 2+ games "
             "have no champion in two games; months with 3+ such series):", "",
             "| League | Switch | series after |", "|---|---|---|"]
    for lg, m in sorted(switch.items(), key=lambda x: x[1]):
        lines.append(f"| {lg} | {m} | {int(S[(S['league'] == lg) & (S['month'] >= m)].shape[0]):,} |")

    # 2. log loss by game number before / after, leagues that switched
    g["after"] = [lg in switch and d.to_period("M") >= switch[lg] for lg, d in zip(g["league"], g["date"])]
    g["switched_league"] = g["league"].isin(switch)
    g["gnum"] = np.where(g["game_in_series"] <= 1, "1", np.where(g["game_in_series"] == 2, "2", "3+"))
    rng = np.random.default_rng(0)
    for name in MODELS:
        f = os.path.join(BT, f"{name}.csv")
        if not os.path.exists(f):
            lines += ["", f"{name}: no backtest file, skipped"]
            continue
        p = pd.read_csv(f).set_index("gameid")["p_blue"]
        d = g[g["switched_league"] & g["gameid"].isin(p.index)].copy()
        d["ll"] = ll(d["blue_win"].to_numpy(float), p.reindex(d["gameid"]).to_numpy())
        lines += ["", f"## {name} (backtest, 2022 on; leagues that switched only)", "",
                  "| | game 1 | game 2 | game 3+ | game 2 minus 1 | game 3+ minus 1 |", "|---|---|---|---|---|---|"]
        res = {}
        for per, sel in (("before", ~d["after"]), ("after", d["after"])):
            x = d[sel]
            m = {k: x.loc[x["gnum"] == k, "ll"].mean() for k in ("1", "2", "3+")}
            n = {k: int((x["gnum"] == k).sum()) for k in ("1", "2", "3+")}
            res[per] = x
            lines.append(f"| {per} | {m['1']:.4f} ({n['1']:,}) | {m['2']:.4f} ({n['2']:,}) | {m['3+']:.4f} ({n['3+']:,}) | "
                         f"{m['2'] - m['1']:+.4f} | {m['3+'] - m['1']:+.4f} |")
        # change in the gap (after - before), bootstrap over series within each period
        for k in ("2", "3+"):
            stats = []
            parts = {}
            for per in ("before", "after"):
                x = res[per]
                sids = x["series"].unique()
                parts[per] = (x, sids)
            def gap(x):
                return x.loc[x["gnum"] == k, "ll"].mean() - x.loc[x["gnum"] == "1", "ll"].mean()
            point = gap(res["after"]) - gap(res["before"])
            for _ in range(N_BOOT):
                v = []
                for per in ("before", "after"):
                    x, sids = parts[per]
                    pick = rng.choice(sids, len(sids))
                    cnt = pd.Series(pick).value_counts()
                    xx = x[x["series"].isin(cnt.index)]
                    w = xx["series"].map(cnt).to_numpy()
                    a = xx["gnum"].to_numpy()
                    l = xx["ll"].to_numpy()
                    v.append(np.average(l[a == k], weights=w[a == k]) - np.average(l[a == "1"], weights=w[a == "1"]))
                stats.append(v[1] - v[0])
            lo, hi = np.percentile(stats, [2.5, 97.5])
            lines.append(f"\nChange in (game {k} minus game 1), after minus before: {point:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                         + (" *" if lo > 0 or hi < 0 else "") + " (positive = later games got relatively worse)")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
