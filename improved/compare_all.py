"""
Full comparison of every model, for picking one to price bets with.  Writes improved/results_all.md

  1. all models on their test set (+ validation), including your original approach's three runs
     (original, FIXED=1, FIXED=1 + patch fix) and what picking the epoch on the test set changed
  2. paired bootstrap: is the difference between two models on the SAME test games real?
  3. per league (test set)
  4. calibration where it matters for betting: confident predictions

The original runs' test set is "patch >= 16.00" (from their own data); the new models' is "date >= 2026".
Those are nearly the same games but not identical, so the paired comparisons use the patch-fixed run,
which records each game's id, and match it to the new models game by game.
"""
import glob
import os

import numpy as np
import pandas as pd

from common import HERE, PRED_DIR, load_games, metrics

NEW = ["baseline_constant", "baseline_elo_only", "baseline_logreg_all", "mlp", "mlp_gold", "lgbm", "lgbm_gold",
       "lgbm_nodraft", "lgbm_draft", "lgbm_draft_rolling", "lgbm_monthly", "lgbm_draft_monthly",
       "lgbm_soloq_monthly"]
ORIG = ["original_time_split", "original_time_split_fixed", "original_time_split_fixed_patchfix"]
DESCRIPTION = {
    "original_time_split": "your original approach (gold chain + Classifier + punish_weakness), as written",
    "original_time_split_fixed": "same, with the two punish_weakness bugs fixed",
    "original_time_split_fixed_patchfix": "same, bugs fixed AND patch numbers fixed (15.10 no longer = 15.01), rebuilt data",
    "baseline_constant": "always the blue-side win rate",
    "baseline_elo_only": "logistic regression on Elo difference + side",
    "baseline_logreg_all": "logistic regression on all new features",
    "mlp": "new MLP on the new features",
    "mlp_gold": "new MLP + out-of-fold gold-chain predictions",
    "lgbm": "LightGBM on the new features",
    "lgbm_gold": "LightGBM + out-of-fold gold-chain predictions",
    "lgbm_nodraft": "LightGBM without champion/draft features (usable before the draft)",
    "lgbm_draft": "LightGBM + out-of-fold draft-only model (strength, synergy, counters, triples)",
    "lgbm_draft_rolling": "LightGBM + the same draft model retrained monthly on earlier games only (walk-forward)",
    "lgbm_monthly": "LightGBM itself retrained monthly on all earlier games (walk-forward); rounds from lgbm",
    "lgbm_draft_monthly": "monthly LightGBM + monthly pro-only draft model",
    "lgbm_soloq_monthly": "monthly LightGBM + monthly solo-queue + pro draft model",
}
B = 5000


def per_game_ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def bootstrap(a, b, rng):
    """Mean of (a - b) per-game log loss, 95% CI, two-sided p, over resampled games."""
    d = a - b
    idx = rng.integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return d.mean(), lo, hi, 2 * min((bs > 0).mean(), (bs < 0).mean())


def fmt(m):
    return f"{m['log_loss']:.4f} | {m['brier']:.4f} | {m['accuracy']:.1%} | {m['ece']:.4f} | {m['n']:,}"


def main():
    games = load_games().set_index("gameid")
    rng = np.random.default_rng(0)
    L = ["# All models compared", "",
         "Log loss is the main score: it measures the probabilities themselves, which is what a bet's value "
         "depends on. 0.6931 = always saying 50%. Lower is better for log loss, Brier and ECE (calibration error).", ""]

    # ---- 1. overall ----------------------------------------------------------------
    test_p = {}          # name -> Series p_blue indexed by gameid (test set)
    rows = []
    for n in NEW:
        path = os.path.join(PRED_DIR, n + ".csv")
        if not os.path.exists(path):
            print(f"  missing predictions/{n}.csv: left out")
            continue
        d = pd.read_csv(path)
        mt = {}
        for s in ("val", "test"):
            x = d[d["set"] == s]
            mt[s] = metrics(games.loc[x["gameid"], "blue_win"].to_numpy(), x["p_blue"].to_numpy())
        test_p[n] = d[d["set"] == "test"].set_index("gameid")["p_blue"]
        rows.append((n, mt["test"], mt["val"], None))
    for n in ORIG:
        path = os.path.join(PRED_DIR, n + ".npz")
        if not os.path.exists(path):
            print(f"  missing predictions/{n}.npz: left out (run not finished?)")
            continue
        z = np.load(path, allow_pickle=True)
        # saved already flipped to the blue side: y = blue won, p = p(blue wins)
        rows.append((n, metrics(z["y_test"], z["p_test"]), metrics(z["y_val"], z["p_val"]),
                     metrics(z["y_test"], z["p_test_selected_on_test"])))
        if "gameid_test" in z.files:
            test_p[n] = pd.Series(z["p_test"], index=z["gameid_test"])
    L += ["## 1. Every model on its test set", "",
          "| Model | Test log loss | Brier | Accuracy | ECE | Games | Val log loss |", "|---|---|---|---|---|---|---|"]
    for n, t, v, _ in sorted(rows, key=lambda r: r[1]["log_loss"]):
        L.append(f"| {n} | {fmt(t)} | {v['log_loss']:.4f} |")
    flattered = [(n, t, s) for n, t, _, s in rows if s is not None]
    if flattered:
        L += ["", "### Your original approach: epoch chosen on validation vs on the test set", "",
              "The original code kept the epoch with the best TEST accuracy. That's choosing with the answers, "
              "so it isn't an honest score. In practice it changed little: accuracy (what it picked on) goes up "
              "only slightly, and log loss is WORSE, because the epochs with the best test accuracy are later, "
              "more overfitted ones. The honest column is the one to compare.", "",
              "| Run | Test log loss (honest) | Test log loss (epoch picked on test) | Accuracy honest | Accuracy picked on test |",
              "|---|---|---|---|---|"]
        for n, t, s in flattered:
            L.append(f"| {n} | {t['log_loss']:.4f} | {s['log_loss']:.4f} | {t['accuracy']:.1%} | {s['accuracy']:.1%} |")
    L += ["", "What each model is:", ""] + [f"- **{n}**: {DESCRIPTION[n]}" for n, *_ in rows if n in DESCRIPTION]

    # ---- 2. paired bootstrap ---------------------------------------------------------
    L += ["", f"## 2. Is the difference real? (paired bootstrap, {B:,} resamples of the test games)", "",
          "Difference = A minus B in log loss per game (negative = A better). If the 95% interval contains 0, "
          "the test set can't tell the two apart.", "",
          "| A | B | Games | Difference | 95% interval | p |", "|---|---|---|---|---|---|"]
    pairs = [("lgbm", "mlp"), ("lgbm", "baseline_logreg_all"), ("mlp", "baseline_logreg_all"),
             ("lgbm_draft", "lgbm"), ("lgbm_draft_rolling", "lgbm"), ("lgbm_draft_rolling", "lgbm_draft"), ("lgbm_monthly", "lgbm"),
         ("lgbm_draft_monthly", "lgbm_monthly"), ("lgbm_draft_monthly", "lgbm_draft_rolling"),
         ("lgbm_soloq_monthly", "lgbm_draft_monthly"), ("lgbm_draft", "lgbm_nodraft"), ("lgbm", "lgbm_gold"), ("mlp", "mlp_gold"), ("lgbm", "lgbm_nodraft"),
             ("baseline_logreg_all", "baseline_elo_only"),
             ("original_time_split_fixed_patchfix", "lgbm"), ("original_time_split_fixed_patchfix", "baseline_elo_only")]
    for a, b in pairs:
        if a not in test_p or b not in test_p:
            continue
        ids = test_p[a].index.intersection(test_p[b].index)
        y = games.loc[ids, "blue_win"].to_numpy()
        diff, lo, hi, p = bootstrap(per_game_ll(y, test_p[a].reindex(ids).to_numpy()),
                                    per_game_ll(y, test_p[b].reindex(ids).to_numpy()), rng)
        L.append(f"| {a} | {b} | {len(ids):,} | {diff:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {p:.3f} |")

    # ---- 3. per league ------------------------------------------------------------------
    show = [n for n in ("lgbm", "mlp", "lgbm_nodraft", "baseline_logreg_all", "baseline_elo_only",
                        "original_time_split_fixed_patchfix") if n in test_p]
    ids = test_p["lgbm"].index
    for n in show:
        ids = ids.intersection(test_p[n].index)
    t = games.loc[ids, ["league", "blue_win"]].copy()
    for n in show:
        t[n] = per_game_ll(t["blue_win"].to_numpy(), test_p[n].reindex(ids).to_numpy())
    best = t.groupby("league")[show].mean()
    cnt = t.groupby("league").size()
    sub = ("the test games every model below scored, including your original approach's runs: "
           f"{len(ids):,} of the {len(test_p['lgbm']):,} 2026 test games")
    L += ["", "## 3. Per league (log loss; same games for every model)", "", f"Games: {sub}.", "",
          "Leagues with fewer than 150 test games are noisy: a difference of 0.02 there can be luck.", "",
          "| League | Games | " + " | ".join(show) + " |", "|---|---|" + "---|" * len(show)]
    for lg in cnt.sort_values(ascending=False).index:
        vals = best.loc[lg]
        L.append(f"| {lg} | {cnt[lg]:,} | " + " | ".join(
            (f"**{vals[n]:.4f}**" if vals[n] == vals.min() else f"{vals[n]:.4f}") for n in show) + " |")
    L.append(f"| ALL | {len(t):,} | " + " | ".join(f"{t[n].mean():.4f}" for n in show) + " |")

    # ---- 4. confident predictions ---------------------------------------------------------
    L += ["", "## 4. Calibration of confident predictions", "", f"Games: {sub}.", "",
          "For betting, what matters most is whether the model's strong opinions are right: when it says "
          "75%, does that side win about 75% of the time?", "",
          "| Model | Band (prob. for the favourite) | Games | Avg predicted | Actually won |", "|---|---|---|---|---|"]
    for n in show:
        p = test_p[n].reindex(ids).to_numpy()
        y = games.loc[ids, "blue_win"].to_numpy()
        fav = np.maximum(p, 1 - p)
        won = np.where(p >= 0.5, y, 1 - y)
        for lo, hi in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.0)):
            m = (fav >= lo) & (fav < hi)
            if m.sum():
                L.append(f"| {n} | {lo:.0%}-{hi:.0%} | {m.sum():,} | {fav[m].mean():.3f} | {won[m].mean():.3f} |")

    out = os.path.join(HERE, "results_all.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
