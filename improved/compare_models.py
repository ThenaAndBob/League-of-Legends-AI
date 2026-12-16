"""
Compare every saved model on exactly the same 2026 test games, overall, by league tier and by game number in
the series, and against Pinnacle's closing price. Picks up new models automatically (any improved/predictions/
*.csv with test rows). Writes improved/compare_models.md.

    python3 improved/compare_models.py                       all models, references below
    python3 improved/compare_models.py --refs lgbm_nodraft   other references
    python3 improved/compare_models.py --models a,b,c        only these (plus the references)

Two scores:
  1. Against RESULTS (the usual test score): log loss, Brier, accuracy; paired differences against each
     reference with a bootstrap that resamples whole SERIES (games of one series are not independent).
  2. Against the CLOSING PRICE (Pinnacle, margin removed), on games whose price was matched to the right map
     (odds game number == Oracle's Elixir game number) and taken at most 10 minutes before the game:
     cross-entropy of the model's p(blue) against the market's p(blue). WARNING printed with it: this rewards
     agreeing with the market and penalises information the market lacks; it says how close a model is to the
     price, not whether it beats it.

Every model in a table is scored on the SAME games: the games every listed model has a prediction for. Models
that cover fewer than 99% of the test games are left out of the common table and listed separately.

Tiers (by year; from which leagues sent teams to MSI, Worlds or First Stand):
  international = is_international; major = LCK, LPL, LEC, LCS (+ LTA N in 2025);
  other top = 2026: CBLOL, LCP; 2025: LTA S, LCP; 2018-24: CBLOL, VCS, LJL, PCS, LMS, LLA, LLN, CLS, OPL, LCO,
  TCL, LCL, GPL;  second tier = everything else.
Series: same unordered pair of teams, same league, games at most 8 hours apart.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from common import HERE, VAL_END, load_games

PRED = os.path.join(HERE, "predictions")
ODDS = os.path.join(HERE, "odds", "data", "matched_games.csv")
OUT = os.path.join(HERE, "compare_models.md")
REFS = ["lgbm_nodraft", "lgbm_draft_rolling", "baseline_elo_only"]
N_BOOT = 2000
MAJOR = {"LCK", "LPL", "LEC", "LCS"}
OTHER_TOP = {2026: {"CBLOL", "LCP"}, 2025: {"LTA S", "LCP"}}
OTHER_TOP_OLD = {"CBLOL", "VCS", "LJL", "PCS", "LMS", "LLA", "LLN", "CLS", "OPL", "LCO", "TCL", "LCL", "GPL"}
WARN = ("WARNING: the closing-price score rewards agreeing with the market and penalises information the market "
        "lacks. It says how close a model is to Pinnacle's price, not whether it beats it.")


def tier(row):
    if row["is_international"] == 1:
        return "international"
    y, lg = row["date"].year, row["league"]
    if lg in MAJOR or (y == 2025 and lg == "LTA N"):
        return "major"
    if lg in OTHER_TOP.get(y, OTHER_TOP_OLD):
        return "other top"
    return "second tier"


def series_ids(g):
    """Same unordered team pair + league, games at most 8 h apart -> one series id."""
    g = g.sort_values("date")
    pair = g.apply(lambda r: tuple(sorted((str(r["blue_team"]), str(r["red_team"])))) + (r["league"],), axis=1)
    sid, out = 0, {}
    last = {}
    for i, p, d in zip(g.index, pair, g["date"]):
        if p not in last or (d - last[p][1]).total_seconds() > 8 * 3600:
            sid += 1
            last[p] = (sid, d)
        else:
            last[p] = (last[p][0], d)
        out[i] = last[p][0]
    return pd.Series(out).reindex(g.index)


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot_diff(a, b, clusters, rng):
    """Mean of a - b, 95% interval resampling clusters (series)."""
    d = a - b
    codes, uniq = pd.factorize(clusters)
    sums = np.bincount(codes, weights=d)
    cnt = np.bincount(codes)
    k = len(uniq)
    stats = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = rng.integers(0, k, k)
        stats[i] = sums[pick].sum() / cnt[pick].sum()
    return d.mean(), np.percentile(stats, 2.5), np.percentile(stats, 97.5)


def load_preds(only=None):
    preds, partial = {}, {}
    for f in sorted(glob.glob(os.path.join(PRED, "*.csv"))):
        name = os.path.basename(f)[:-4]
        if only and name not in only:
            continue
        d = pd.read_csv(f)
        d = d[d["set"] == "test"].drop_duplicates("gameid").set_index("gameid")["p_blue"]
        if len(d):
            preds[name] = d
    return preds


def fmt_ci(m, lo, hi):
    star = " *" if hi < 0 or lo > 0 else ""
    return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]{star}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default=",".join(REFS))
    ap.add_argument("--models", default="")
    a = ap.parse_args()
    refs = [r for r in a.refs.split(",") if r]
    only = set(a.models.split(",")) | set(refs) if a.models else None
    rng = np.random.default_rng(0)

    games = load_games()
    test = games[games["date"] >= VAL_END].copy()
    test["series"] = series_ids(test)
    test["tier"] = test.apply(tier, axis=1)
    test["game_group"] = np.where(test["game_in_series"] <= 1, "game 1",
                                  np.where(test["game_in_series"] == 2, "game 2", "game 3+"))
    test = test.set_index("gameid")
    preds = load_preds(only)
    missing_refs = [r for r in refs if r not in preds]
    if missing_refs:
        print(f"references without test predictions (left out): {missing_refs}")
        refs = [r for r in refs if r in preds]
    cover = {n: p.index.isin(test.index).sum() / len(test) for n, p in preds.items()}
    full = [n for n in preds if cover[n] >= 0.99]
    partial = {n: cover[n] for n in preds if n not in full}
    ids = test.index
    for n in full:
        ids = ids.intersection(preds[n].index)
    T = test.loc[ids]
    y = T["blue_win"].to_numpy(float)
    P = {n: preds[n].reindex(ids).to_numpy() for n in full}
    L = {n: ll(y, P[n]) for n in full}

    lines = ["# Model comparison on the same 2026 test games", "",
             f"{len(ids):,} test games (of {len(test):,}), {T['series'].nunique():,} series. Lower log loss and "
             "Brier are better. Differences are model minus reference; the 95% interval resamples whole series "
             f"({N_BOOT:,} times); * = the interval excludes 0. Everything below is measured.", ""]
    if partial:
        lines += ["Left out (cover less than 99% of the test games): " +
                  ", ".join(f"{n} ({c:.0%})" for n, c in partial.items()), ""]

    # 1. overall
    lines += ["## 1. Against results, all test games", "",
              "| Model | Log loss | Brier | Accuracy | " + " | ".join(f"vs {r}" for r in refs) + " |",
              "|---|---|---|---|" + "---|" * len(refs)]
    order = sorted(full, key=lambda n: L[n].mean())
    for n in order:
        cells = [fmt_ci(*boot_diff(L[n], L[r], T["series"].to_numpy(), rng)) if n != r else "-" for r in refs]
        lines.append(f"| {n} | {L[n].mean():.4f} | {np.mean((P[n] - y) ** 2):.4f} | "
                     f"{np.mean((P[n] > 0.5) == (y == 1)):.1%} | " + " | ".join(cells) + " |")

    # 2. by tier and by game number
    for col, title in (("tier", "league tier"), ("game_group", "game number in the series")):
        groups = [g for g in ["major", "other top", "second tier", "international", "game 1", "game 2", "game 3+"]
                  if g in set(T[col])]
        lines += ["", f"## 2. Log loss by {title}", "",
                  "| Model | " + " | ".join(f"{g} ({(T[col] == g).sum():,})" for g in groups) + " |",
                  "|---|" + "---|" * len(groups)]
        for n in order:
            lines.append(f"| {n} | " + " | ".join(f"{L[n][(T[col] == g).to_numpy()].mean():.4f}" for g in groups) + " |")
        for r in refs:
            lines += ["", f"Difference vs **{r}** by {title}:", "",
                      "| Model | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
            for n in order:
                if n == r:
                    continue
                cells = []
                for g in groups:
                    m = (T[col] == g).to_numpy()
                    cells.append(fmt_ci(*boot_diff(L[n][m], L[r][m], T["series"].to_numpy()[m], rng)))
                lines.append(f"| {n} | " + " | ".join(cells) + " |")

    # 3. against the closing price
    lines += ["", "## 3. Against Pinnacle's closing price", "", f"**{WARN}**", ""]
    if not os.path.exists(ODDS):
        lines.append(f"{ODDS} not found: section skipped.")
        print(f"{ODDS} not found: closing-price section skipped")
    else:
        m = pd.read_csv(ODDS).drop_duplicates("gameid").set_index("gameid")
        m = m[m["close_p_blue"].notna() & (m["close_minutes_before"] <= 10)]
        m = m[m.index.isin(T.index)]
        aligned = m["game_no"].to_numpy() == T.loc[m.index, "game_in_series"].to_numpy()
        dropped = int((~aligned).sum())
        m = m[aligned]
        q = m["close_p_blue"].to_numpy()
        Tm = T.loc[m.index]
        lines += [f"{len(m):,} games with a fresh closing price (at most 10 minutes before), matched to the right "
                  f"map ({dropped} dropped: odds game number differs from Oracle's Elixir's). "
                  "Cross-entropy against the market's p(blue); lower = closer to the market. "
                  "The market itself scores its own entropy, "
                  f"{np.mean(-(q * np.log(q) + (1 - q) * np.log(1 - q))):.4f}.", "",
                  "| Model | vs close | vs results, same games | " + " | ".join(f"vs close, minus {r}" for r in refs) + " |",
                  "|---|---|---|" + "---|" * len(refs)]
        ym = Tm["blue_win"].to_numpy(float)
        CE = {}
        for n in full:
            p = np.clip(preds[n].reindex(m.index).to_numpy(), 1e-6, 1 - 1e-6)
            CE[n] = -(q * np.log(p) + (1 - q) * np.log(1 - p))
        for n in sorted(full, key=lambda n: CE[n].mean()):
            cells = [fmt_ci(*boot_diff(CE[n], CE[r], Tm["series"].to_numpy(), rng)) if n != r else "-" for r in refs]
            lines.append(f"| {n} | {CE[n].mean():.4f} | {ll(ym, preds[n].reindex(m.index).to_numpy()).mean():.4f} | "
                         + " | ".join(cells) + " |")
        lines.append(f"| (market) | - | {ll(ym, q).mean():.4f} | " + " | ".join("-" for _ in refs) + " |")
        print(WARN)

        # 4. does the model beat the market on RESULTS? model log loss minus market log loss, by tier
        mm = pd.read_csv(ODDS).drop_duplicates("gameid").set_index("gameid")
        mm = mm[mm.index.isin(T.index)]
        mm = mm[mm["game_no"].to_numpy() == T.loc[mm.index, "game_in_series"].to_numpy()]
        lines += ["", "## 4. Model minus market on results (negative = the model beat the price)", "",
                  "Same results-based log loss for model and market, on the games that have the price. Close = "
                  "last price at most 10 minutes before; pre-draft = the last price at least 20 minutes before the game "
                  "(the fair test for pre-draft models), split into fresh (20-30 minutes before) and older prices "
                  "(over 30 minutes; the market knew less then, which flatters the model). Tiers: major, rest (other top + second tier), international.", ""]
        for col, label in (("close_p_blue", "close"), ("pre_draft_p_blue", "pre-draft, fresh (20-30 min before)"),
                           ("pre_draft_p_blue", "pre-draft, older (over 30 min before)")):
            g = mm[mm[col].notna()]
            if col == "close_p_blue":
                g = g[g["close_minutes_before"] <= 10]
            elif "fresh" in label:
                g = g[g["pre_draft_minutes_before"] <= 30]
            else:
                g = g[g["pre_draft_minutes_before"] > 30]
            Tg = T.loc[g.index]
            tiers = np.where(Tg["tier"] == "major", "major", np.where(Tg["tier"] == "international",
                                                                      "international", "rest"))
            yg = Tg["blue_win"].to_numpy(float)
            lm = ll(yg, g[col].to_numpy())
            groups = ["all", "major", "rest", "international"]
            lines += [f"Against the **{label}** price:", "",
                      "| Model | " + " | ".join(f"{k} ({(tiers == k).sum() if k != 'all' else len(g):,})"
                                               for k in groups) + " |", "|---|" + "---|" * len(groups)]
            for n in sorted(full, key=lambda n: ll(yg, preds[n].reindex(g.index).to_numpy()).mean()):
                lmod = ll(yg, preds[n].reindex(g.index).to_numpy())
                cells = []
                for k in groups:
                    sel = np.ones(len(g), bool) if k == "all" else tiers == k
                    cells.append(fmt_ci(*boot_diff(lmod[sel], lm[sel], Tg["series"].to_numpy()[sel], rng))
                                 if sel.sum() else "-")
                lines.append(f"| {n} | " + " | ".join(cells) + " |")
            lines.append("")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:8 + len(order)]))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
