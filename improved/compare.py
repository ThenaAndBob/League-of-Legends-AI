"""
Compare every model on the same held-out games (2026 test set, plus 2025 H2 validation).
Reads predictions/*.csv written by the training scripts, and the original approach's
results from original_time_split.py (predictions/original_time_split.npz) if present.

Writes improved/results.md
"""
import glob
import os

import numpy as np
import pandas as pd

from common import HERE, PRED_DIR, calibration_table, load_games, metrics

ORDER = ["original_time_split", "original_time_split_fixed", "baseline_constant", "baseline_elo_only", "baseline_logreg_all",
         "mlp", "mlp_gold", "lgbm", "lgbm_gold"]
ORIGINAL_LEAGUES = ["WLDs", "MSI", "EWC", "LCK", "LPL", "LEC", "LCP", "LTA", "LTA N", "LTA S", "LCS",
                    "NA LCS", "EU LCS", "CBLOL", "LJL", "PCS", "VCS", "LMS", "LCL", "LLA", "LAS", "LCO",
                    "TCL", "LPLOL", "LCKC", "LDL", "EUM", "EM", "LFL"]
DESCRIPTION = {
    "original_time_split": "Your original approach (gold chain + Classifier + punish_weakness loss), retrained on the time split",
    "original_time_split_fixed": "Same as above with the two punish_weakness.py bug fixes (real game length, one penalty per game)",
    "baseline_constant": "Always predict the blue-side win rate",
    "baseline_elo_only": "Logistic regression on team Elo difference + side",
    "baseline_logreg_all": "Logistic regression on all new pre-game features",
    "mlp": "New MLP: BCE loss, ReLU, centred inputs, side-swap, val early stopping",
    "mlp_gold": "New MLP + out-of-fold gold-chain predictions",
    "lgbm": "LightGBM on the new features",
    "lgbm_gold": "LightGBM + out-of-fold gold-chain predictions",
}


def main():
    games = load_games().set_index("gameid")
    results, calib = {}, {}
    for path in glob.glob(os.path.join(PRED_DIR, "*.csv")):
        name = os.path.basename(path)[:-4]
        p = pd.read_csv(path)
        for s in ("val", "test"):
            d = p[p["set"] == s]
            y = games.loc[d["gameid"], "blue_win"].to_numpy()
            results[(name, s)] = metrics(y, d["p_blue"].to_numpy())
            if s == "test":
                calib[name] = calibration_table(y, d["p_blue"].to_numpy())
    for oname in ("original_time_split", "original_time_split_fixed"):
        orig = os.path.join(PRED_DIR, oname + ".npz")
        if not os.path.exists(orig):
            continue
        z = np.load(orig)
        for s in ("val", "test"):
            results[(oname, s)] = metrics(z[f"y_{s}"], z[f"p_{s}"])
        # the original data only covers the 29 leagues, so its test set IS the like-for-like one
        results[(oname, "test_29")] = results[(oname, "test")]
        results[(oname + " (epoch picked on test)", "test_29")] = metrics(z["y_test"], z["p_test_selected_on_test"])
        calib[oname] = calibration_table(z["y_test"], z["p_test"])

    # like-for-like with the original pipeline: only the 29 leagues it uses (num_leagues=30)
    orig_leagues = {l.lower().replace(" ", "_") for l in ORIGINAL_LEAGUES}
    league_key = games["league"].str.lower().str.replace(" ", "_")
    for path in glob.glob(os.path.join(PRED_DIR, "*.csv")):
        name = os.path.basename(path)[:-4]
        d = pd.read_csv(path)
        d = d[(d["set"] == "test") & league_key.reindex(d["gameid"]).isin(orig_leagues).to_numpy()]
        results[(name, "test_29")] = metrics(games.loc[d["gameid"], "blue_win"].to_numpy(), d["p_blue"].to_numpy())

    names = [n for n in ORDER if (n, "test") in results]
    names_29 = names + sorted({n for n, s in results if s == "test_29"} - set(names))
    lines = ["# Model comparison", "",
             "Test set: games from 2026 (never used for training or for choosing epochs/settings).",
             "Validation: 2025 H2 (used for early stopping). Training: 2018 to June 2025.", "",
             "Lower is better for log loss, Brier and ECE (calibration error). "
             "Log loss is the main score for probabilities.", "",
             "| Model | Test log loss | Test Brier | Test accuracy | Test ECE | Val log loss | Games |",
             "|---|---|---|---|---|---|---|"]
    for n in names:
        t, v = results[(n, "test")], results.get((n, "val"))
        lines.append(f"| {n} | {t['log_loss']:.4f} | {t['brier']:.4f} | {t['accuracy']:.1%} | "
                     f"{t['ece']:.4f} | {v['log_loss']:.4f} | {t['n']:,} |" if v else
                     f"| {n} | {t['log_loss']:.4f} | {t['brier']:.4f} | {t['accuracy']:.1%} | {t['ece']:.4f} | - | {t['n']:,} |")
    lines += ["", "## Same comparison, only the 29 leagues the original pipeline uses", "",
              "| Model | Test log loss | Test Brier | Test accuracy | Test ECE | Games |", "|---|---|---|---|---|---|"]
    for n in names_29:
        t = results.get((n, "test_29"))
        if t:
            lines.append(f"| {n} | {t['log_loss']:.4f} | {t['brier']:.4f} | {t['accuracy']:.1%} | {t['ece']:.4f} | {t['n']:,} |")
    lines += ["", "## What each model is", ""]
    lines += [f"- **{n}**: {DESCRIPTION.get(n, '')}" for n in names if n in DESCRIPTION]
    lines += ["", "## Calibration on the test set", "",
              "For games the model put in each probability band: how often blue actually won.", ""]
    for n in names:
        if n not in calib:
            continue
        lines += [f"### {n}", "", "| Predicted band | Games | Avg predicted | Actual blue win rate |", "|---|---|---|---|"]
        lines += [f"| {lo:.1f}-{hi:.1f} | {c:,} | {pm:.3f} | {ym:.3f} |" for lo, hi, c, pm, ym in calib[n]]
        lines.append("")
    out = os.path.join(HERE, "results.md")
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines[:len(names) + 9]))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
