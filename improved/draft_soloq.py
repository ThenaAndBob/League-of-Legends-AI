"""
Draft model trained on solo-queue AND pro games together, scored on pro games only, walk-forward by month.

The model (extends draft_model.py's DraftModel; the pro-only versions are unchanged):
  - one shared champion-role vocabulary for both kinds of game
  - champion-role strength = shared value (mostly learned from solo queue's volume)
                           + per-patch adjustment (champion-role x patch, shrunk by lam_patch)
                           + pro-only adjustment (shrunk towards zero by lam_pro; used for pro games only)
  - synergy, counters, triples: the same structure as draft_model.py, learned from both
  - blue-side advantage: separate for solo queue and pro
  - game weights: continuous recency 0.5^(age_days / half_life) for both, times soloq_weight for solo-queue games

Walk-forward: each month's pro games are scored by a model trained on pro AND solo-queue games played
before that month only.

Settings: level, lam_main, lam_int and half_life come from models/draft_model (chosen on 2025 H2).
soloq_weight, lam_patch, lam_pro and epochs are chosen here on VALIDATION months 2026-01 .. 2026-04
(2025 H2 has no solo-queue data: Riot keeps one year of match history). TEST months: 2026-05 onwards.
The smaller test (~6,000 pro games) means differences must be larger to count as real.

Compared on the same pro games with: the pro-only rolling draft model (models/draft_rolling/), and the
same model trained on solo queue ONLY (how much of the draft value is just "this champion is strong
in solo queue on this patch").

    python3 improved/draft_soloq.py --check   data only: how many games, months covered; no training
    python3 improved/draft_soloq.py --smoke   code test: one tiny fit on a few thousand games, writes nothing
    python3 improved/draft_soloq.py           the full run (grid on validation months, then test months)
        -> data/draft_soloq_preds.csv (validation + test months), models/draft_soloq/,
           data/draft_soloq_stack.csv (walk-forward draft value of EVERY pro game from 2019, for
           train_lgbm_rolling.py --draft soloq and train_final_draft.py; before December 2025 there are no
           solo-queue games, so there it is the same model trained on pro games only)
    python3 improved/draft_soloq.py --final   train on ALL pro + solo-queue games up to the latest, with the
        settings the full run chose -> models/draft_soloq_final/ (used by score_game.py). Retrain it often:
        solo queue picks up new champions and patches within days.

The full run refuses to start unless every validation month has at least MIN_SOLOQ_PER_MONTH solo-queue
games before it (use --force to run anyway).
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import draft_model as dm
from common import HERE, MODEL_DIR, load_games, metrics, model_folder, recency_weights, write_info

sys.path.insert(0, os.path.join(HERE, "soloq"))
from soloq_data import PICK_COLS, load_soloq  # noqa: E402

OUT = os.path.join(HERE, "data", "draft_soloq_preds.csv")
STACK = os.path.join(HERE, "data", "draft_soloq_stack.csv")     # walk-forward draft value of every pro game from 2019
STACK_FROM = pd.Period("2019-01", "M")
FINAL = os.path.join(MODEL_DIR, "draft_soloq_final")
VAL_MONTHS = [pd.Period(m, "M") for m in ("2026-01", "2026-02", "2026-03", "2026-04")]
TEST_FROM = pd.Period("2026-05", "M")
MIN_SOLOQ_PER_MONTH = 20000          # solo-queue games needed before the first validation month

SOLOQ_WEIGHT = [0.1, 0.3, 1.0]       # one solo-queue game counts as this many pro games
LAM_PATCH = [None, 1e-3, 1e-2]       # per-patch champion adjustments (None = off)
LAM_PRO = [1e-2, 1e-1]               # L2 on the pro-only adjustment (bigger = pro trusts solo queue more)
EPOCHS = [1, 2]


# ------------------------------------------------------------------ model ----
class JointDraftModel(dm.DraftModel):
    def __init__(self, V, n_pairs, n_tris, n_match, n_patch, level):
        super().__init__(V, n_pairs, n_tris, n_match, n_patch, level)
        self.side_sq = nn.Parameter(torch.zeros(1))          # blue-side advantage in solo queue
        self.pro_adj = nn.Embedding(V, 1, padding_idx=0)      # pro-only champion-role adjustment
        nn.init.zeros_(self.pro_adj.weight)

    def draft(self, B, R, x):
        d = super().draft(B, R, x)
        return d + x["pro"] * (self.pro_adj(B).squeeze(-1).sum(1) - self.pro_adj(R).squeeze(-1).sum(1))

    def forward(self, B, R, x):
        return torch.where(x["pro"] > 0, self.side, self.side_sq) + self.draft(B, R, x)

    def penalty(self, lam_main, lam_patch, lam_int, lam_pro):
        total = 0.0
        for n, p in self.named_parameters():
            if n in ("side", "side_sq"):
                continue
            lam = (lam_main if n.startswith("strength") else (lam_patch or 0.0) if n.startswith("patch_w")
                   else lam_pro if n.startswith("pro_adj") else lam_int)
            total = total + lam * (p ** 2).sum()
        return total


def tensors(B, R, x, rows):
    Bt, Rt, t = dm.tensors(B, R, x, rows)
    t["pro"] = t["pro"].float()
    return Bt, Rt, t


def fit(D, fit_rows, cfg, epochs, seed=0):
    """D: the assembled data (see assemble). cfg: level, lam_main, lam_int, half_life, end,
    soloq_weight, lam_patch, lam_pro."""
    torch.manual_seed(seed)
    B, R, y = D["B"], D["R"], D["y"]
    w = recency_weights(D["dates"], cfg["end"], cfg["half_life"]) * np.where(D["pro"], 1.0, cfg["soloq_weight"])
    Bm, Rm = dm.mask_unseen(B, R, fit_rows)
    ex = dm.Explicit(Bm, Rm, fit_rows, B.max() + R.max() + 2, D["patch"])
    if cfg["lam_patch"] is None:
        ex.patch_keys = ex.patch_keys[:0]
    x = ex.ids(Bm, Rm)
    x["pro"] = D["pro"].astype(np.float32)
    V = int(max(B.max(), R.max())) + 1
    model = JointDraftModel(V, len(ex.pair_keys), len(ex.tri_keys), len(ex.match_keys), len(ex.patch_keys), cfg["level"])
    opt = torch.optim.Adam(model.parameters(), lr=dm.LR)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    Bt, Rt, xt = tensors(Bm, Rm, x, fit_rows)
    yt = torch.tensor(y[fit_rows], dtype=torch.float32)
    wt = torch.tensor(w[fit_rows] / w[fit_rows].mean(), dtype=torch.float32)
    n = len(fit_rows)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, dm.BATCH):
            b = perm[i:i + dm.BATCH]
            opt.zero_grad()
            loss = ((bce(model(Bt[b], Rt[b], {k: v[b] for k, v in xt.items()}), yt[b]) * wt[b]).mean()
                    + model.penalty(cfg["lam_main"], cfg["lam_patch"], cfg["lam_int"], cfg["lam_pro"]))
            loss.backward()
            opt.step()
            with torch.no_grad():                                  # keep the 'unknown' row at zero
                for name in ("strength", "patch_w", "syn_v", "pair_w", "cnt_a", "cnt_b", "match_w",
                             "tri_v", "tri_w", "comp_e", "pro_adj"):
                    if hasattr(model, name):
                        getattr(model, name).weight[0].zero_()
    model.eval()
    model.ctx = (Bm, Rm, x)
    model._ex = ex
    return model


def predict(model, rows, soloq_only=False, pro_side=None):
    """Pro rows: (draft advantage of blue in log-odds without side, p(blue)).
    soloq_only: the model never saw a pro game, so its pro side term is untrained: p uses pro_side
    (the pro blue rate's log-odds from the training months) instead."""
    Bm, Rm, x = model.ctx
    Bt, Rt, xt = tensors(Bm, Rm, x, rows)
    with torch.no_grad():
        d = model.draft(Bt, Rt, xt).numpy()
        logit = d + pro_side if soloq_only else model(Bt, Rt, xt).numpy()
    return d, 1 / (1 + np.exp(-logit))


# ------------------------------------------------------------------ data ----
def assemble(verbose=True):
    games = load_games()
    pro_picks = dm.load_picks(games).reset_index(drop=True)
    pro_champs = set(pd.Series(pro_picks.to_numpy().ravel()))
    sq = load_soloq(pro_champs, verbose=verbose)
    picks = pd.concat([pro_picks[PICK_COLS], sq[PICK_COLS]], ignore_index=True)
    B, R, vocab = dm.encode(picks)
    pro_patch = pd.read_csv(os.path.join(HERE, "data", "games.csv"), usecols=["gameid", "patch"], dtype=str) \
        .set_index("gameid")["patch"].reindex(games["gameid"]).fillna("?").to_numpy()
    patch_txt = np.concatenate([pro_patch, sq["patch"].to_numpy()])
    codes, uniques = pd.factorize(patch_txt)
    n_pro = len(games)
    return {"B": B, "R": R, "vocab": vocab,
            "y": np.concatenate([games["blue_win"].to_numpy(float), sq["blue_win"].to_numpy(float)]),
            "patch": codes.astype(np.int64), "patch_ids": {p: i for i, p in enumerate(uniques)},
            "dates": pd.to_datetime(pd.concat([games["date"], sq["date"]], ignore_index=True)),
            "pro": np.r_[np.ones(n_pro, bool), np.zeros(len(sq), bool)],
            "gameid": games["gameid"].to_numpy(), "n_pro": n_pro, "n_sq": len(sq)}


def coverage(D):
    month = D["dates"].dt.to_period("M")
    sq = month[~D["pro"]].value_counts().sort_index()
    print(f"\npro games: {D['n_pro']:,};  solo-queue games: {D['n_sq']:,}")
    if len(sq):
        print("solo-queue games per month:\n" + sq.to_string())
    before = int(((~D["pro"]) & (D["dates"] < VAL_MONTHS[0].start_time)).sum())
    print(f"solo-queue games before the first validation month ({VAL_MONTHS[0]}): {before:,} "
          f"(the full run wants at least {MIN_SOLOQ_PER_MONTH:,})")
    return before


# ------------------------------------------------------------------ walk-forward ----
def month_rows(D, m):
    month = D["dates"].dt.to_period("M")
    fit_all = np.where(D["dates"] < m.start_time)[0]
    scored = np.where(D["pro"] & (month == m).to_numpy())[0]
    return fit_all, scored


def run_months(D, months, cfg, epochs, soloq_only=False, label=""):
    """Walk-forward over months. Returns DataFrame: row, month, draft_blue, p_blue (pro games only)."""
    out = []
    for m in months:
        fit_rows, rows = month_rows(D, m)
        if soloq_only:
            pro_fit = fit_rows[D["pro"][fit_rows]]
            pro_side = float(np.log(D["y"][pro_fit].mean() / (1 - D["y"][pro_fit].mean())))
            fit_rows = fit_rows[~D["pro"][fit_rows]]
        if len(rows) == 0 or len(fit_rows) == 0:
            continue
        dm.report_unseen(D["B"], D["R"], fit_rows, rows, D["vocab"], f"{label} {m}")
        model = fit(D, fit_rows, {**cfg, "end": m.start_time}, epochs)
        d, p = predict(model, rows, soloq_only, pro_side if soloq_only else None)
        out.append(pd.DataFrame({"row": rows, "month": str(m), "draft_blue": d, "p_blue": p}))
    if not out:
        print(f"  [{label}] no months with both training and scored games")
        return pd.DataFrame({"row": np.array([], int), "month": [], "draft_blue": [], "p_blue": []})
    return pd.concat(out, ignore_index=True)


def score(D, res):
    if len(res) == 0:
        return {"log_loss": float("nan"), "accuracy": float("nan"), "n": 0}
    return metrics(D["y"][res["row"].to_numpy()], res["p_blue"].to_numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    with open(os.path.join(MODEL_DIR, "draft_model", "info.json"), encoding="utf-8") as f:
        s = json.load(f)["settings"]
    base = {k: s[k] for k in ("level", "lam_main", "lam_int", "half_life")}
    print(f"fixed settings from models/draft_model: {base}")

    D = assemble()
    before = coverage(D)
    if a.check:
        return
    if a.final:
        train_final(D)
        return
    if a.smoke:
        smoke(D, base)
        return
    if before < MIN_SOLOQ_PER_MONTH and not a.force:
        sys.exit("not enough solo-queue games before the validation months yet (see above); "
                 "rerun when more have downloaded, or use --force")

    # 1. choose soloq_weight, lam_patch, lam_pro, epochs on the validation months
    grid = []
    combos = list(itertools.product(SOLOQ_WEIGHT, LAM_PATCH, LAM_PRO, EPOCHS))
    print(f"\nchoosing settings on validation months {VAL_MONTHS[0]}..{VAL_MONTHS[-1]}: {len(combos)} combinations")
    for i, (sw, lp, lpr, ep) in enumerate(combos, 1):
        cfg = {**base, "soloq_weight": sw, "lam_patch": lp, "lam_pro": lpr}
        res = run_months(D, VAL_MONTHS, cfg, ep, label="val")
        m = score(D, res)
        grid.append({"soloq_weight": sw, "lam_patch": lp, "lam_pro": lpr, "epochs": ep,
                     "val_log_loss": m["log_loss"], "val_accuracy": m["accuracy"], "n": m["n"]})
        print(f"  [{i}/{len(combos)}] {grid[-1]}  ({time.time() - t0:.0f}s)", flush=True)
    grid = pd.DataFrame(grid).sort_values("val_log_loss")
    best = grid.iloc[0]
    cfg = {**base, "soloq_weight": float(best["soloq_weight"]),
           "lam_patch": None if pd.isna(best["lam_patch"]) else float(best["lam_patch"]),
           "lam_pro": float(best["lam_pro"])}
    epochs = int(best["epochs"])
    print(f"\nchosen on validation: {cfg}, {epochs} epoch(s)")

    # 2. walk forward over validation + test months with the chosen settings, plus the solo-queue-only model
    last = D["dates"][D["pro"]].max().to_period("M")
    test_months = list(pd.period_range(TEST_FROM, last, freq="M"))
    months = VAL_MONTHS + test_months
    joint = run_months(D, months, cfg, epochs, label="joint")
    sq_only = run_months(D, months, cfg, epochs, soloq_only=True, label="soloq-only")

    # 3. compare with the pro-only rolling draft model on the same pro games
    roll = pd.read_csv(os.path.join(MODEL_DIR, "draft_rolling", "draft_by_game.csv")).set_index("gameid")
    rows = []
    for name, ms in (("validation", VAL_MONTHS), ("test", test_months)):
        sel = joint[joint["month"].isin([str(m) for m in ms])]
        g = D["gameid"][sel["row"].to_numpy()]
        y = D["y"][sel["row"].to_numpy()]
        r_p = roll["p_blue"].reindex(g).to_numpy()
        so = sq_only.set_index("row")["p_blue"].reindex(sel["row"]).to_numpy()
        for model_name, p in (("joint (solo queue + pro)", sel["p_blue"].to_numpy()), ("solo queue only", so),
                              ("pro only, rolling", r_p), ("always the blue rate", np.full(len(y), y.mean()))):
            ok = ~np.isnan(p)
            mm = metrics(y[ok], p[ok])
            rows.append({"set": name, "model": model_name, "games": int(ok.sum()),
                         "log_loss": round(mm["log_loss"], 4), "accuracy": round(mm["accuracy"], 4)})
    table = pd.DataFrame(rows)
    print("\n" + table.to_string(index=False))
    print("('always the blue rate' uses the scored months' own blue rate: a reference line, not a fair model)")

    # 4. save: draft value for the stack (same layout as draft_preds.csv), model folder
    g = D["gameid"][joint["row"].to_numpy()]
    d = joint["draft_blue"].to_numpy()
    pd.concat([pd.DataFrame({"gameid": g, "swap": 0, "draft_t1": d}),
               pd.DataFrame({"gameid": g, "swap": 1, "draft_t1": -d})]).to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(g):,} pro games, {months[0]} .. {months[-1]})")
    folder = model_folder("draft_soloq")
    grid.to_csv(os.path.join(folder, "grid.csv"), index=False)
    table.to_csv(os.path.join(folder, "scores.csv"), index=False)
    joint.assign(gameid=g).drop(columns="row").to_csv(os.path.join(folder, "draft_by_game.csv"), index=False)
    write_info("draft_soloq", "Draft-only model on solo-queue + pro games (per-patch and pro-only champion "
               "adjustments), retrained monthly on earlier games, scored on pro games",
               {"grid.csv": "validation-month score of every setting tried",
                "scores.csv": "joint vs solo-queue-only vs pro-only rolling, validation and test months",
                "draft_by_game.csv": "per pro game: month, draft advantage of blue (log-odds), p(blue)"},
               settings={**cfg, "epochs": epochs, "val_months": [str(m) for m in VAL_MONTHS],
                         "test_months": f"{TEST_FROM} onwards", "solo_queue_games": D["n_sq"]})
    # 5. walk-forward draft value of every pro game from 2019 (the months above are reused), for the stack
    early = list(pd.period_range(STACK_FROM, VAL_MONTHS[0] - 1, freq="M"))
    mid = [m for m in pd.period_range(VAL_MONTHS[-1] + 1, TEST_FROM - 1, freq="M")]
    print(f"\nwalk-forward draft values for the stack: {early[0]} .. {early[-1]} (+ {len(mid)} month(s) between "
          "validation and test), the rest reused")
    more = run_months(D, early + mid, cfg, epochs, label="stack")
    allm = pd.concat([more, joint], ignore_index=True)
    g = D["gameid"][allm["row"].to_numpy()]
    d = allm["draft_blue"].to_numpy()
    pd.concat([pd.DataFrame({"gameid": g, "swap": 0, "draft_t1": d}),
               pd.DataFrame({"gameid": g, "swap": 1, "draft_t1": -d})]).to_csv(STACK, index=False)
    print(f"wrote {STACK} ({len(g):,} pro games)")
    print(f"done in {time.time() - t0:.0f}s")


def chosen_settings():
    path = os.path.join(MODEL_DIR, "draft_soloq", "info.json")
    if not os.path.exists(path):
        sys.exit(f"{path} not found: run the full draft_soloq.py first (it chooses the settings)")
    with open(path, encoding="utf-8") as f:
        s = json.load(f)["settings"]
    cfg = {k: s[k] for k in ("level", "lam_main", "lam_int", "half_life", "soloq_weight", "lam_patch", "lam_pro")}
    return cfg, int(s["epochs"])


def train_final(D):
    """All pro + solo-queue games up to the latest; saved for score_game.py."""
    import pickle
    cfg, epochs = chosen_settings()
    end = D["dates"].max()
    rows = np.arange(len(D["y"]))
    print(f"\nfinal: {D['n_pro']:,} pro + {D['n_sq']:,} solo-queue games up to {end}: {cfg}, {epochs} epoch(s)")
    model = fit(D, rows, {**cfg, "end": end}, epochs)
    Bm, Rm, x = model.ctx
    ex = model._ex
    ex.patch = None
    os.makedirs(FINAL, exist_ok=True)
    args = (model.strength.num_embeddings, len(ex.pair_keys), len(ex.tri_keys), len(ex.match_keys),
            len(ex.patch_keys), cfg["level"])
    torch.save({"state": model.state_dict(), "args": args, "vocab": D["vocab"], "patch_ids": D["patch_ids"],
                "cfg": cfg, "epochs": epochs, "trained_to": str(end)}, os.path.join(FINAL, "model.pt"))
    with open(os.path.join(FINAL, "explicit.pkl"), "wb") as f:
        pickle.dump(ex, f)
    write_info("draft_soloq_final", "FINAL solo-queue + pro draft model on all games (for scoring new games)",
               {"model.pt": "torch.save of {state, args (JointDraftModel), vocab, patch_ids, cfg}",
                "explicit.pkl": "common pairs / triples / matchups / champion-patch keys"},
               settings={**cfg, "epochs": epochs}, sets=None, split="none: trained on every game",
               trained_on={"pro_games": D["n_pro"], "solo_queue_games": D["n_sq"], "to": str(end)},
               held_out_score="See models/draft_soloq/scores.csv (walk-forward test months).")
    print(f"saved -> {FINAL}")


def load_final():
    import pickle
    d = torch.load(os.path.join(FINAL, "model.pt"), weights_only=False)
    model = JointDraftModel(*d["args"])
    model.load_state_dict(d["state"])
    model.eval()
    with open(os.path.join(FINAL, "explicit.pkl"), "rb") as f:
        ex = pickle.load(f)
    return {"model": model, "ex": ex, "vocab_index": {t: i for i, t in enumerate(d["vocab"])},
            "patch_ids": d["patch_ids"], "trained_to": d["trained_to"]}


def final_draft_values(F, picks, patches, say=print):
    """Pro games: draft advantage of blue (log-odds, side left out). picks: DataFrame blue_top .. red_sup;
    patches: list of patch strings ('16.23'). Unknown picks and patches with no solo-queue / pro games
    are reported (no effect)."""
    from draft_final import encode_with
    B, R = encode_with(F["vocab_index"], picks, say)
    unseen = sorted({p for p in patches if p not in F["patch_ids"]})
    if unseen:
        say(f"  solo-queue draft model: patch(es) {unseen} not in its training games: no per-patch adjustment")
    ex = F["ex"]
    ex.patch = np.array([F["patch_ids"].get(p, -1) for p in patches], np.int64)
    x = ex.ids(B, R)
    x["pro"] = np.ones(len(picks), np.float32)
    Bt, Rt, xt = tensors(B, R, x, np.arange(len(picks)))
    with torch.no_grad():
        return F["model"].draft(Bt, Rt, xt).numpy()


def smoke(D, base):
    """Code test only: runs every code path on a few thousand games; writes nothing; the scores mean nothing.
    With no solo-queue games yet, 3,000 older pro games are relabelled as 'solo queue' in memory."""
    D = dict(D)
    if D["n_sq"] == 0:
        print("\nsmoke test: no solo-queue games yet, so 3,000 pro games from 2025 are relabelled as "
              "solo queue IN MEMORY to exercise that code path (nothing is saved)")
        pro = D["pro"].copy()
        pro[np.where((D["dates"] >= "2025-06-01").to_numpy() & D["pro"])[0][:3000]] = False
        D["pro"] = pro
    m = VAL_MONTHS[0]
    keep = np.where((D["dates"] >= "2025-06-01").to_numpy() & (D["dates"] < (m + 1).start_time).to_numpy())[0]
    for k in ("B", "R", "y", "patch", "pro"):
        D[k] = D[k][keep]
    D["dates"] = D["dates"].iloc[keep].reset_index(drop=True)
    D["gameid"] = np.array([None] * len(keep))
    cfg = {**base, "soloq_weight": 0.3, "lam_patch": 1e-3, "lam_pro": 0.1}
    t = time.time()
    res = run_months(D, [m], cfg, 1, label="smoke")
    so = run_months(D, [m], cfg, 1, soloq_only=True, label="smoke soloq-only")
    print(f"smoke: joint {len(res)} pro games scored, soloq-only {len(so)}; "
          f"log loss {score(D, res)['log_loss']:.4f} / {score(D, so)['log_loss']:.4f} (meaningless); "
          f"{time.time() - t:.1f}s.")
    # the --final scoring path, on a model fitted here (nothing saved)
    fit_rows = np.where((D["dates"] < m.start_time).to_numpy())[0]
    model = fit(D, fit_rows, {**cfg, "end": m.start_time}, 1)
    F = {"model": model, "ex": model._ex, "vocab_index": {t: i for i, t in enumerate(D["vocab"])},
         "patch_ids": D["patch_ids"]}
    rows = np.where((D["dates"] >= m.start_time).to_numpy() & D["pro"])[0][:50]
    picks = pd.DataFrame([[D["vocab"][t].split(":", 1)[1] if t else "" for t in np.r_[D["B"][i], D["R"][i]]]
                          for i in rows], columns=PICK_COLS)
    inv = {i: p for p, i in D["patch_ids"].items()}
    a = final_draft_values(F, picks, [inv[D["patch"][i]] for i in rows], say=lambda *k: None)
    b, _ = predict(model, rows)
    print(f"smoke: scoring path vs training path, max difference {np.abs(a - b).max():.2e} on 50 games. Code paths OK.")


if __name__ == "__main__":
    main()
