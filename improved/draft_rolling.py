"""
Rolling draft model: the draft-only model (draft_model.py, same settings as chosen there on validation)
retrained every month on all pro games BEFORE that month, then used to score that month's games.

Why: the frozen draft model stops learning in June 2025, so in 2026 it misses every new champion (Yunara,
Zaahen, Locke: 31% of test games contain one) and every balance change. Retraining monthly fixes that,
and every game's draft value comes only from earlier games (no random folds), so the stack into
LightGBM is time-ordered everywhere.

Games before 2019 get no draft value (blank: LightGBM treats it as missing).
Champion-roles a month's model hasn't seen are reported for every month, then treated as unknown.

    python3 improved/draft_rolling.py      -> improved/data/draft_rolling_preds.csv, models/draft_rolling/
    python3 improved/draft_rolling.py --update   only the months that have games without a value yet, plus
        the latest month already done (it may have gained games); earlier months are kept as they are.
        For update_daily.sh: without it, games after the last full run had no draft value in the final
        LightGBMs. Scores are not re-reported.
    python3 improved/train_lgbm_draft.py --rolling
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import draft_model as dm
from common import HERE, MODEL_DIR, load_games, metrics, model_folder, split, write_info

OUT = os.path.join(HERE, "data", "draft_rolling_preds.csv")
START = pd.Timestamp("2019-01-01")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true")
    update = ap.parse_args().update
    t0 = time.time()
    with open(os.path.join(MODEL_DIR, "draft_model", "info.json"), encoding="utf-8") as f:
        s = json.load(f)["settings"]
    cfg = {k: s[k] for k in ("level", "lam_main", "lam_patch", "lam_int", "half_life")}
    epochs = int(s["epochs"])
    print(f"settings from models/draft_model (chosen on validation): {cfg}, {epochs} epochs")

    games = load_games()
    B, R, vocab = dm.encode(dm.load_picks(games))
    y = games["blue_win"].to_numpy(float)
    patch_txt = pd.read_csv(os.path.join(HERE, "data", "games.csv"), usecols=["gameid", "patch"], dtype=str) \
        .set_index("gameid")["patch"].reindex(games["gameid"]).fillna("?").to_numpy()
    patch = pd.factorize(patch_txt)[0].astype(np.int64)
    dates = games["date"]
    month = dates.dt.to_period("M")

    draft = np.full(len(games), np.nan)      # draft advantage of blue (log-odds), side left out
    prob = np.full(len(games), np.nan)       # full draft-only probability (with side), for scoring
    unseen_rows = []
    months = sorted(month[dates >= START].unique())
    by_game_path = os.path.join(MODEL_DIR, "draft_rolling", "draft_by_game.csv")
    if update:
        if not os.path.exists(by_game_path):
            raise SystemExit(f"--update: {by_game_path} not found; run the full draft_rolling.py first")
        old = pd.read_csv(by_game_path).set_index("gameid").reindex(games["gameid"])
        draft[:] = old["draft_blue"].to_numpy()
        prob[:] = old["p_blue"].to_numpy()
        lacking = set(month[(dates >= START).to_numpy() & np.isnan(draft)])
        done = [m for m in months if m not in lacking]
        todo = sorted(lacking | ({done[-1]} if done else set()))
        print(f"--update: {len(months) - len(todo)} month(s) kept; recomputing {', '.join(map(str, todo)) or 'none'}")
        months = todo
    for m in months:
        start = m.start_time
        fit_rows = np.where(dates < start)[0]
        rows = np.where(month == m)[0]
        model, *_ = dm.fit(B, R, y, patch, dates, fit_rows, {**cfg, "end": start}, epochs=epochs)
        draft[rows] = dm.predict(model, B, R, rows, draft_only=True)
        prob[rows] = dm.predict(model, B, R, rows)
        # report champion-roles this month's model never saw (treated as unknown)
        seen = set(np.unique(np.concatenate([B[fit_rows].ravel(), R[fit_rows].ravel()])))
        T = np.concatenate([B[rows], R[rows]], 1)
        new = {vocab[t]: int((T == t).any(1).sum()) for t in np.unique(T) if t != 0 and t not in seen}
        affected = int(np.isin(T, [vocab.index(k) for k in new]).any(1).sum()) if new else 0
        unseen_rows += [{"month": str(m), "champion_role": k, "games": n} for k, n in new.items()]
        shown = ", ".join(f"{k} ({n})" for k, n in sorted(new.items(), key=lambda kv: -kv[1])[:6])
        print(f"  {m}: {len(rows):5,} games, model on {len(fit_rows):,} earlier games"
              + (f" | unseen champion-roles, treated as unknown, in {affected} games: {shown}"
                 + (" ..." if len(new) > 6 else "") if new else "")
              + f"  ({time.time() - t0:.0f}s)", flush=True)

    if update:
        keep = np.where(~np.isnan(draft))[0]
        g = games.loc[keep, "gameid"].to_numpy()
        pd.concat([pd.DataFrame({"gameid": g, "swap": 0, "draft_t1": draft[keep]}),
                   pd.DataFrame({"gameid": g, "swap": 1, "draft_t1": -draft[keep]})]).to_csv(OUT, index=False)
        pd.DataFrame({"gameid": games["gameid"], "month": month.astype(str), "draft_blue": draft, "p_blue": prob}) \
            .dropna().to_csv(by_game_path, index=False)
        up = os.path.join(MODEL_DIR, "draft_rolling", "unseen_champion_roles.csv")
        u = pd.read_csv(up) if os.path.exists(up) else pd.DataFrame(columns=["month", "champion_role", "games"])
        u = u[~u["month"].astype(str).isin([str(m) for m in months])]       # replace the recomputed months' rows
        pd.concat([u, pd.DataFrame(unseen_rows, columns=["month", "champion_role", "games"])]).to_csv(up, index=False)
        print(f"wrote {OUT} and {by_game_path} ({len(keep):,} games); done in {time.time() - t0:.0f}s")
        return

    keep = np.where(~np.isnan(draft))[0]
    g = games.loc[keep, "gameid"].to_numpy()
    pd.concat([pd.DataFrame({"gameid": g, "swap": 0, "draft_t1": draft[keep]}),
               pd.DataFrame({"gameid": g, "swap": 1, "draft_t1": -draft[keep]})]).to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(keep):,} games)")

    train, val, test = split(games)
    va, te = val.index.to_numpy(), test.index.to_numpy()
    frozen = pd.read_csv(os.path.join(HERE, "data", "draft_preds.csv"))
    print("\ndraft-only scores (rolling vs frozen at June 2025), log loss:")
    for name, rows in (("validation", va), ("test", te)):
        mr = metrics(y[rows], prob[rows])
        print(f"  {name}: rolling {mr['log_loss']:.4f} (acc {mr['accuracy']:.1%})")
    # the frozen model's full probabilities are in models/draft_model/ladder.csv: triples row
    lad = pd.read_csv(os.path.join(MODEL_DIR, "draft_model", "ladder.csv"))
    r = lad[lad["level"] == cfg["level"]].iloc[0]
    print(f"  frozen ({cfg['level']}): validation {r['val_log_loss']:.4f}, test {r['test_log_loss']:.4f}")
    const = y[train.index].mean()
    print(f"  always the blue win rate: test {metrics(y[te], np.full(len(te), const))['log_loss']:.4f}")

    folder = model_folder("draft_rolling")
    pd.DataFrame(unseen_rows).to_csv(os.path.join(folder, "unseen_champion_roles.csv"), index=False)
    pd.DataFrame({"gameid": games["gameid"], "month": month.astype(str), "draft_blue": draft, "p_blue": prob}) \
        .dropna().to_csv(os.path.join(folder, "draft_by_game.csv"), index=False)
    write_info("draft_rolling", "Draft-only model retrained monthly on all earlier pro games (walk-forward)",
               {"draft_by_game.csv": "per game: month, draft advantage of blue (log-odds), draft-only p(blue)",
                "unseen_champion_roles.csv": "per month: champion-roles the month's model hadn't seen (treated as unknown)"},
               settings={**cfg, "epochs": epochs, "refit": "monthly, on all games before the month", "start": str(START.date())},
               val_metrics=metrics(y[va], prob[va]), sets=(train, val, test))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
