"""
FINAL draft model: the draft-only model (draft_model.py, settings chosen there on validation) trained on
ALL pro games up to the latest one, saved so new games can be scored. Retrain it whenever new games are
in (weekly / every patch): new champions get a value only once it has seen them.

    python3 improved/draft_final.py          -> models/draft_final/

Use from code:
    from draft_final import load_draft, draft_values
    D = load_draft()
    d = draft_values(D, picks)   # picks: DataFrame blue_top .. red_sup (champion names); returns the draft
                                 # advantage of blue in log-odds (side advantage left out)

Champion-roles the model never saw are REPORTED and treated as unknown (no effect), as in draft_model.py.
"""
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch

import draft_model as dm
from common import MODEL_DIR, load_games, model_folder, write_info

FOLDER = os.path.join(MODEL_DIR, "draft_final")
PICK_COLS = [f"{s}_{r}" for s in ("blue", "red") for r in dm.ROLES]


def encode_with(vocab_index, picks, say=print):
    """Tokens with a FIXED vocabulary; anything not in it -> 0 (unknown), reported."""
    B = np.zeros((len(picks), 5), np.int64)
    R = np.zeros((len(picks), 5), np.int64)
    unknown = []
    for j, c in enumerate(PICK_COLS):
        role = c.split("_")[1]
        for i, name in enumerate(picks[c].to_numpy()):
            if name is None or (isinstance(name, float) and np.isnan(name)) or name == "?" or name == "":
                unknown.append((i, c, "(blank)"))
                continue
            t = vocab_index.get(f"{role}:{name}", 0)
            if t == 0:
                unknown.append((i, c, name))
            (B if j < 5 else R)[i, j % 5] = t
    if unknown:
        shown = ", ".join(f"{c}={n}" for _, c, n in unknown[:20]) + (" ..." if len(unknown) > 20 else "")
        say(f"  draft model: {len(unknown)} pick(s) it has no value for, treated as unknown (no effect): {shown}")
    return B, R


def load_draft(folder=FOLDER):
    if not os.path.exists(os.path.join(folder, "model.pt")):
        raise FileNotFoundError(f"{folder}/model.pt not found: run draft_final.py first")
    d = torch.load(os.path.join(folder, "model.pt"), weights_only=False)
    model = dm.DraftModel(*d["args"])
    model.load_state_dict(d["state"])
    model.eval()
    with open(os.path.join(folder, "explicit.pkl"), "rb") as f:
        ex = pickle.load(f)
    return {"model": model, "ex": ex, "vocab_index": {t: i for i, t in enumerate(d["vocab"])},
            "info": d["info"]}


def draft_values(D, picks, say=print):
    B, R = encode_with(D["vocab_index"], picks, say)
    ex = D["ex"]
    ex.patch = np.zeros(len(picks), np.int64)          # no per-patch adjustments in the chosen settings
    x = ex.ids(B, R)
    Bt, Rt, xt = dm.tensors(B, R, x, np.arange(len(picks)))
    with torch.no_grad():
        return D["model"].draft(Bt, Rt, xt).numpy()


def main():
    t0 = time.time()
    with open(os.path.join(MODEL_DIR, "draft_model", "info.json"), encoding="utf-8") as f:
        s = json.load(f)["settings"]
    cfg = {k: s[k] for k in ("level", "lam_main", "lam_patch", "lam_int", "half_life")}
    if cfg["lam_patch"] is not None:
        raise SystemExit("draft_final.py assumes no per-patch adjustments (lam_patch None); the chosen settings "
                         f"have lam_patch={cfg['lam_patch']}: scoring new games would need their patch too.")
    epochs = int(s["epochs"])
    games = load_games()
    end = games["date"].max()
    B, R, vocab = dm.encode(dm.load_picks(games))
    y = games["blue_win"].to_numpy(float)
    patch = np.zeros(len(games), np.int64)
    rows = np.arange(len(games))
    print(f"training on all {len(games):,} pro games, {games['date'].min().date()} .. {end.date()}: {cfg}, {epochs} epochs")
    model, *_ = dm.fit(B, R, y, patch, games["date"], rows, {**cfg, "end": end}, epochs=epochs)
    ex = model.ctx[3]
    ex.patch = None
    folder = model_folder("draft_final")
    args = (model.strength.num_embeddings, len(ex.pair_keys), len(ex.tri_keys), len(ex.match_keys),
            len(ex.patch_keys), cfg["level"])
    info = {"trained_to": str(end.date()), "games": int(len(games)), **cfg, "epochs": epochs}
    torch.save({"state": model.state_dict(), "args": args, "vocab": vocab, "info": info},
               os.path.join(folder, "model.pt"))
    with open(os.path.join(folder, "explicit.pkl"), "wb") as f:
        pickle.dump(ex, f)
    write_info("draft_final", "FINAL draft-only model on all pro games (for scoring new games)",
               {"model.pt": "torch.save of {state, args (DraftModel constructor), vocab, info}",
                "explicit.pkl": "the common pairs / triples / matchups with their own number"},
               settings={**cfg, "epochs": epochs, "recency_end": str(end.date())}, sets=None,
               split="none: trained on every pro game", trained_on={"games": int(len(games)), "to": str(end.date())},
               held_out_score="No held-out score. The monthly walk-forward version (models/draft_rolling) "
                              "scored 0.6845 draft-only log loss on 2026.")
    # check: the saved model reproduces the trained one
    Dl = load_draft(folder)
    picks = dm.load_picks(games).reset_index(drop=True).iloc[-200:]
    a = draft_values(Dl, picks, say=lambda *k: None)
    b = dm.predict(model, B, R, rows[-200:], draft_only=True)
    print(f"reload check: max difference {np.abs(a - b).max():.2e} on the last 200 games")
    print(f"saved -> {folder} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
