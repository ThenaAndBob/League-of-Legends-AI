"""
FINAL models: refitted on ALL games (train + 2025 H2 validation + 2026 test, up to the latest game),
for use on new games. New models; the evaluated ones (models/lgbm, models/mlp) are left as they are.

    python3 improved/train_final.py lgbm
    python3 improved/train_final.py mlp        (separate runs: see the note above train_lgbm_final)

Settings are the ones validation chose for the evaluated models (read from their info.json):
  - lgbm_final: same parameters, exactly best_iteration boosting rounds
  - mlp_final:  same network and settings, trained for exactly best_epoch epochs (no early stopping)
Recency weights are the same (half-life 365 days), with the end date moved to the latest game.

These models have NO held-out score: every game was used to train them. Their expected performance is
the evaluated models' 2026 test score, probably slightly pessimistic (they've seen more recent games).

best_iteration is NOT scaled for the extra data. Scaling by the extra effective data was tried: with the
recency weights ending at the latest game the older games count for less, so the total weight barely
changes (factor 0.93, i.e. FEWER rounds), and there's no validation set left to choose a better count.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from common import MODEL_DIR, Scaler, augmented, load_games, model_folder, recency_weights, write_info

NO_HOLDOUT = ("No held-out score: trained on every game up to the latest one. Expected performance is the "
              "2026 test score of the evaluated model ({ref}): {score}. Probably slightly pessimistic, since this "
              "model has also seen the 2025 H2 and 2026 games.")


def read_info(name):
    path = os.path.join(MODEL_DIR, name, "info.json")
    if not os.path.exists(path):
        sys.exit(f"{path} not found: train the evaluated model first (train_lgbm.py / train_mlp.py).")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_score(name):
    """The evaluated model's 2026 test metrics, from its saved predictions."""
    from common import metrics
    p = pd.read_csv(os.path.join(MODEL_DIR, name, "predictions.csv"))
    g = load_games().set_index("gameid")
    t = p[p["set"] == "test"]
    m = metrics(g.loc[t["gameid"], "blue_win"].to_numpy(), t["p_blue"].to_numpy())
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}


# LightGBM and PyTorch are imported only inside the function that uses them: on macOS each brings its own
# OpenMP library, and having both loaded in one process crashes (segfault) or hangs.
def train_lgbm_final(games, end):
    import lightgbm as lgb
    import train_lgbm
    ref = read_info("lgbm")
    best_it = int(ref["settings"]["best_iteration"])
    w_all = recency_weights(games["date"], end)
    rounds = best_it
    print(f"lgbm_final: {rounds} rounds (validation's best, not scaled)")

    X, y, _ = augmented(games)
    w = np.concatenate([w_all] * 2)
    booster = lgb.train(train_lgbm.PARAMS, lgb.Dataset(X, y, weight=w), num_boost_round=rounds)
    folder = model_folder("lgbm_final")
    booster.save_model(os.path.join(folder, "model.txt"))
    pd.DataFrame({"feature": X.columns, "gain": booster.feature_importance("gain")}).sort_values(
        "gain", ascending=False).to_csv(os.path.join(folder, "feature_importance.csv"), index=False)
    write_info("lgbm_final", "FINAL LightGBM on the new features, refitted on all games (for use on new games)",
               {"model.txt": "LightGBM booster; lightgbm.Booster(model_file=...); p = booster.predict("
                             "X[booster.feature_name()]), averaged over both side orientations (common.symmetric_predict)",
                "feature_importance.csv": "total gain per feature"},
               settings={**train_lgbm.PARAMS, "num_boost_round": rounds, "validation_best_iteration": best_it,
                         "rounds_scaled": False, "recency_half_life_days": 365,
                         "recency_end": str(end.date()), "gold_chain_inputs": False},
               sets=None, split="none: trained on every game (no validation or test set)", trained_on={"games": int(len(games)), "from": str(games["date"].min().date()),
                                      "to": str(games["date"].max().date())},
               held_out_score=NO_HOLDOUT.format(ref="models/lgbm", score=test_score("lgbm")))


def train_mlp_final(games, end):
    import torch
    import torch.nn as nn
    import train_mlp
    ref = read_info("mlp")
    epochs = int(ref["settings"]["best_epoch"])
    print(f"mlp_final: {epochs} epochs (validation's best)")
    torch.manual_seed(0)
    X, y, _ = augmented(games)
    w = np.concatenate([recency_weights(games["date"], end)] * 2)
    sc = Scaler().fit(X)
    Xt = torch.tensor(sc.transform(X), dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    wt = torch.tensor(w / w.mean(), dtype=torch.float32)
    model = train_mlp.Classifier(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        total = 0.0
        for i in range(0, len(perm), train_mlp.BATCH):
            b = perm[i:i + train_mlp.BATCH]
            opt.zero_grad()
            loss = (bce(model(Xt[b]), yt[b]) * wt[b]).mean()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        print(f"  epoch {epoch + 1:02d}  training loss {total / len(perm):.4f}", flush=True)
    folder = model_folder("mlp_final")
    torch.save({"state": model.state_dict(), "columns": list(X.columns), "mean": sc.mean, "std": sc.std},
               os.path.join(folder, "model.pt"))
    write_info("mlp_final", "FINAL MLP on the new features, refitted on all games (for use on new games)",
               {"model.pt": "torch.save of {state: train_mlp.Classifier state_dict, columns, mean, std}; "
                            "p = sigmoid(model((X[columns] - mean) / std)), averaged over both side orientations"},
               settings={"epochs": epochs, "batch": train_mlp.BATCH, "lr": 1e-3, "weight_decay": 1e-4,
                         "recency_half_life_days": 365, "recency_end": str(end.date()), "gold_chain_inputs": False},
               sets=None, split="none: trained on every game (no validation or test set)", trained_on={"games": int(len(games)), "from": str(games["date"].min().date()),
                                      "to": str(games["date"].max().date())},
               held_out_score=NO_HOLDOUT.format(ref="models/mlp", score=test_score("mlp")))


def main():
    which = sys.argv[1:]
    if len(which) != 1 or which[0] not in ("lgbm", "mlp"):
        sys.exit("usage: train_final.py lgbm | mlp   (one per run: LightGBM and PyTorch can't share a process on macOS)")
    games = load_games()
    end = games["date"].max()
    print(f"all games: {len(games):,}, {games['date'].min().date()} .. {end.date()}")
    if "lgbm" in which:
        train_lgbm_final(games, end)
    if "mlp" in which:
        train_mlp_final(games, end)


if __name__ == "__main__":
    main()
