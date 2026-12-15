"""
Shared pieces for the improved pipeline:
  - a TIME-BASED split (train / validation / test), so models are judged on later games
  - side-swap augmentation (every game also seen with red as "team 1")
  - symmetric prediction: average p(blue) from both orientations
  - centred + scaled inputs (mean and std from the training set only)
  - probability metrics: log loss, Brier score, accuracy, calibration error
"""
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "games.csv")
PRED_DIR = os.path.join(HERE, "predictions")
MODEL_DIR = os.path.join(HERE, "models")     # one folder per trained model

TRAIN_END = pd.Timestamp("2025-07-01")   # train: everything before this
VAL_END = pd.Timestamp("2026-01-01")     # validation: 2025 H2;  test: 2026 onwards

SIDE_FEATURES = [
    "elo", "player_elo_mean", "player_elo_min", "log_games", "player_log_games",
    "last5_wr", "last20_wr", "days_rest", "roster_continuity", "patch_team_wr",
    "champ_wr_mean", "champ_log_games", "player_champ_log_games", "player_champ_wr",
    "series_wins", "h2h_wins",
]
SHARED_FEATURES = ["playoffs", "is_international", "game_in_series"]
TARGETS = [f"target_{s}diffat{m}" for m in (10, 15, 20) for s in ("gold", "xp", "cs", "kill")]


def load_games():
    df = pd.read_csv(DATA, parse_dates=["date"], encoding="utf-8")
    return df.sort_values(["date", "gameid"]).reset_index(drop=True)


def split(df):
    train = df[df["date"] < TRAIN_END]
    val = df[(df["date"] >= TRAIN_END) & (df["date"] < VAL_END)]
    test = df[df["date"] >= VAL_END]
    return train, val, test


def oriented(df, swap):
    """Features with team1 = blue (swap=False) or team1 = red (swap=True)."""
    a, b = ("red", "blue") if swap else ("blue", "red")
    X = {}
    for f in SIDE_FEATURES:
        t1, t2 = df[f"{a}_{f}"].to_numpy(float), df[f"{b}_{f}"].to_numpy(float)
        X[f"t1_{f}"], X[f"t2_{f}"], X[f"diff_{f}"] = t1, t2, t1 - t2
    for f in SHARED_FEATURES:
        X[f] = df[f].to_numpy(float)
    X["t1_is_blue"] = np.full(len(df), 0.0 if swap else 1.0)
    X = pd.DataFrame(X)
    y = df["blue_win"].to_numpy(float)
    y = 1 - y if swap else y
    T = df[TARGETS].to_numpy(float) * (-1 if swap else 1)
    return X, y, T


def augmented(df):
    """Both orientations stacked; rows i and i+len(df) are the same game."""
    X1, y1, T1 = oriented(df, False)
    X2, y2, T2 = oriented(df, True)
    return pd.concat([X1, X2], ignore_index=True), np.concatenate([y1, y2]), np.vstack([T1, T2])


def symmetric_predict(predict_fn, df, extra=None):
    """p(blue wins) averaged over both orientations. predict_fn(X) -> p(team1 wins).
    extra: optional fn(df, swap) -> DataFrame of extra columns (e.g. stacked predictions)."""
    Xb, _, _ = oriented(df, False)
    Xr, _, _ = oriented(df, True)
    if extra is not None:
        Xb = pd.concat([Xb, extra(df, False)], axis=1)
        Xr = pd.concat([Xr, extra(df, True)], axis=1)
    return 0.5 * (predict_fn(Xb) + (1 - predict_fn(Xr)))


class Scaler:
    """Centre and scale with training-set statistics."""
    def fit(self, X):
        X = np.asarray(X, float)
        self.mean = np.nanmean(X, axis=0)
        self.std = np.nanstd(X, axis=0) + 1e-8
        return self

    def transform(self, X):
        Z = (np.asarray(X, float) - self.mean) / self.std
        return np.nan_to_num(Z, nan=0.0)


def recency_weights(dates, end, half_life_days=365):
    """Recent games count more (replaces the original patch-based loss weight)."""
    age = (end - pd.to_datetime(dates)).dt.days.to_numpy(float)
    return 0.5 ** (age / half_life_days)


# ---------------------------------------------------------------- metrics ----
def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def calibration_table(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.sum():
            rows.append((edges[b], edges[b + 1], int(m.sum()), float(p[m].mean()), float(y[m].mean())))
    return rows


def ece(y, p, bins=10):
    """Expected calibration error: average gap between predicted and actual win rate."""
    n = len(y)
    return float(sum(c / n * abs(pm - ym) for _, _, c, pm, ym in calibration_table(y, p, bins)))


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"log_loss": log_loss(y, p), "brier": brier(y, p),
            "accuracy": float(np.mean((p >= 0.5) == (y == 1))), "ece": ece(y, p),
            "n": int(len(y))}


def gold_chain_extra():
    """Returns fn(df, swap) -> DataFrame of out-of-fold gold-chain predictions for those games."""
    g = pd.read_csv(os.path.join(HERE, "data", "gold_chain_preds.csv"))
    by_swap = {s: g[g["swap"] == s].drop(columns="swap").drop_duplicates("gameid").set_index("gameid")
               for s in (0, 1)}

    def extra(df, swap):
        return by_swap[int(swap)].reindex(df["gameid"]).reset_index(drop=True)
    return extra


def with_extra(df, extra):
    """Augmented training matrix with extra columns attached in the same row order."""
    X, y, T = augmented(df)
    if extra is not None:
        E = pd.concat([extra(df, False), extra(df, True)], ignore_index=True)
        X = pd.concat([X, E], axis=1)
    return X, y


def save_predictions(name, df, p_val, p_test):
    """Every model writes its val/test predictions here; compare.py reads them all."""
    os.makedirs(PRED_DIR, exist_ok=True)
    out = pd.concat([
        pd.DataFrame({"gameid": df[0]["gameid"].to_numpy(), "set": "val", "p_blue": p_val}),
        pd.DataFrame({"gameid": df[1]["gameid"].to_numpy(), "set": "test", "p_blue": p_test}),
    ])
    out.to_csv(os.path.join(PRED_DIR, f"{name}.csv"), index=False)
    print(f"  saved predictions -> predictions/{name}.csv")
    out.to_csv(os.path.join(model_folder(name), "predictions.csv"), index=False)


def model_folder(name):
    """improved/models/<name>/ (created if needed)."""
    path = os.path.join(MODEL_DIR, name)
    os.makedirs(path, exist_ok=True)
    return path


def write_info(name, description, files, settings=None, val_metrics=None, sets=None, **extra):
    """improved/models/<name>/info.json: what the model is, what it was trained on, how to load it."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=HERE).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True, cwd=HERE).stdout.strip()
        if commit and dirty:              # trained with code that differs from the commit
            commit += " + uncommitted changes"
    except OSError:
        commit = ""
    info = {
        "name": name,
        "description": description,
        "data": "improved/data/games.csv",
        "split": {"train": f"before {TRAIN_END.date()}", "validation": f"{TRAIN_END.date()} to {VAL_END.date()}",
                  "test": f"from {VAL_END.date()}"},
        "games": {k: int(len(v)) for k, v in zip(("train", "validation", "test"), sets)} if sets else None,
        "files": files,
        "settings": settings or {},
        "validation_metrics": {k: round(float(v), 5) for k, v in (val_metrics or {}).items()},
        **extra,
        "git_commit": commit,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(model_folder(name), "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, default=str)
    print(f"  saved model -> models/{name}/")
