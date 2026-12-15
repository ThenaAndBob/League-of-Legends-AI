"""
Draft-only model: predicts the winner from the 10 champions picked (by role) and NOTHING else
(no teams, players, Elo or form). Built as a ladder; each step adds one kind of interaction, and
each step is scored on the 2025 H2 validation set, so we learn what each one is worth:

  1 strength   one number per champion per role ("this champion mid is +0.08")
  2 synergy    + pairs of teammates: factorisation machine (each champion-role has a small vector;
                 pair value = dot product, so rare pairs borrow from similar champions)
                 + an explicit number for every pair played 30+ times in the training games
  3 counters   + blue champion vs red champion, all 25 pairs: factorisation machine
                 + explicit numbers for matchups played 30+ times
  4 triples    + groups of 3 teammates: third-order factorisation machine
                 + explicit numbers for triples played 30+ times
  5 neural     + a small network over the whole team (all 5 champions at once) that compares the
                 two teams: captures composition effects of any size from shared champion vectors

Score (log-odds that blue wins) = blue-side advantage + T(blue) - T(red) + counters(blue, red),
so swapping the teams exactly flips the draft part.

Champion strength can also change by patch: an optional per-patch adjustment for each champion-role
(shrunk towards its overall strength; only champion-role-patch combinations with 10+ games get one).

Regularisation is separate for (a) overall strength, (b) per-patch adjustments, (c) all interaction terms
(synergy, counters, triples, network), because interactions need much stronger shrinkage. The strength
step chooses (a), (b), whether to use patches at all, and the recency half-life (180 or 365 days) on
validation; later steps keep those and choose (c). Epochs are chosen by early stopping on validation.

Then, for the step with the best validation score:
  - training games get OUT-OF-FOLD predictions (5 folds, each predicted by a model that never saw it)
  - validation / test games get predictions from the model trained on all training games
  -> improved/data/draft_preds.csv (gameid, swap, draft_t1): the draft advantage of team 1, side
     advantage left out (the classifier has the side), for stacking into LightGBM (train_lgbm_draft.py)

    python3 improved/draft_model.py
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import HERE, TRAIN_END, load_games, metrics, model_folder, recency_weights, split, write_info

REPO = os.path.dirname(HERE)
ROLES = ["top", "jng", "mid", "bot", "sup"]
PICKS_CACHE = os.path.join(HERE, "data", "draft_picks.csv")
OUT = os.path.join(HERE, "data", "draft_preds.csv")
LEVELS = ["strength", "synergy", "counters", "triples", "neural"]
LAM_MAIN = [1e-3, 3e-3, 1e-2]          # L2 on overall champion strength
LAM_PATCH = [None, 1e-3, 1e-2]         # L2 on per-patch adjustments (None = no patch adjustments)
LAM_INT = [1e-3, 1e-2, 1e-1, 1.0]      # L2 on interaction terms
HALF_LIVES = [180, 365]
MIN_PATCH_GAMES = 10
K = 8                                  # factorisation-machine vector size
MIN_GAMES = 30                         # explicit pair / matchup / triple numbers need this many games
EPOCHS, PATIENCE, BATCH, LR = 60, 5, 2048, 3e-3
N_FOLDS = 5
torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))


# ------------------------------------------------------------------- data ----
def load_picks(games):
    """blue_top .. red_sup champion names per game, from the raw Oracle's Elixir files (cached).
    The cache is rebuilt when any raw file is newer than it, or when it lacks some of the games (until
    2026-12-15 it was never refreshed, so new games' picks came out as unknown)."""
    folder = os.path.join(REPO, "oracle_raw")
    files = sorted(f for f in glob.glob(os.path.join(folder, "20*_LoL_esports_match_data_from_OraclesElixir.csv"))
                   if int(os.path.basename(f)[:4]) >= 2018)
    p = None
    if os.path.exists(PICKS_CACHE):
        newest = max((os.path.getmtime(f) for f in files), default=0)
        if newest > os.path.getmtime(PICKS_CACHE):
            print(f"  picks cache {PICKS_CACHE} is older than the raw files: rebuilding it")
        else:
            p = pd.read_csv(PICKS_CACHE, dtype=str)
            lacking = int((~games["gameid"].isin(p["gameid"])).sum())
            if lacking:
                print(f"  picks cache lacks {lacking:,} of the games: rebuilding it")
                p = None
    if p is None:
        if not files:
            sys.exit(f"no Oracle's Elixir files in {folder}: can't read the champion picks")
        raw = pd.concat([pd.read_csv(f, dtype=str, low_memory=False, usecols=["gameid", "position", "side", "champion"])
                         for f in files], ignore_index=True)
        raw["position"] = raw["position"].str.lower()
        raw["side"] = raw["side"].str.lower()
        raw = raw[raw["position"].isin(ROLES)].drop_duplicates(["gameid", "side", "position"])
        raw["col"] = raw["side"] + "_" + raw["position"]
        p = raw.pivot(index="gameid", columns="col", values="champion").reset_index()
        p.to_csv(PICKS_CACHE, index=False)
    p = p.set_index("gameid").reindex(games["gameid"])
    cols = [f"{s}_{r}" for s in ("blue", "red") for r in ROLES]
    missing = int(p[cols].isna().any(axis=1).sum())
    if missing:
        print(f"  {missing:,} games have at least one missing champion: those picks are treated as unknown (no effect)")
    return p[cols].fillna("?")


def encode(picks):
    """Token per champion-role (e.g. 'mid:Ahri'); 0 = unknown. Returns blue, red arrays [n, 5] and vocab."""
    toks = {}
    arr = np.zeros((len(picks), 10), dtype=np.int64)
    for j, c in enumerate(picks.columns):
        role = c.split("_")[1]
        for i, name in enumerate(picks[c].to_numpy()):
            if name == "?":
                continue
            arr[i, j] = toks.setdefault(f"{role}:{name}", len(toks) + 1)
    vocab = ["?"] + sorted(toks, key=toks.get)
    return arr[:, :5], arr[:, 5:], vocab


I2 = [(a, b) for a in range(5) for b in range(a + 1, 5)]                             # 10 teammate pairs
I3 = [(a, b, c) for a in range(5) for b in range(a + 1, 5) for c in range(b + 1, 5)]  # 10 teammate triples
IX = [(a, b) for a in range(5) for b in range(5)]                                    # 25 blue-red pairs


class Explicit:
    """Ids for combinations seen MIN_GAMES+ times in the fitting games (0 = not common: no explicit term)."""

    def __init__(self, B, R, rows, V, patch):
        self.V = V
        self.patch = patch
        pk = np.concatenate([self._patchkeys(B[rows], patch[rows]), self._patchkeys(R[rows], patch[rows])]).ravel()
        pk = pk[pk >= 0]
        u, c = np.unique(pk, return_counts=True)
        self.patch_keys = u[c >= MIN_PATCH_GAMES]
        self.pair_keys = self._common(np.concatenate([self._pairs(B[rows]), self._pairs(R[rows])]).ravel())
        self.tri_keys = self._common(np.concatenate([self._tris(B[rows]), self._tris(R[rows])]).ravel())
        mk, _ = self._matchups(B[rows], R[rows])
        self.match_keys = self._common(mk.ravel())

    def _patchkeys(self, T, patch):
        return np.where(T > 0, T * 100000 + patch[:, None], -1)

    def _pairs(self, T):
        return np.stack([np.where((T[:, a] > 0) & (T[:, b] > 0), T[:, a] * self.V + T[:, b], -1) for a, b in I2], 1)

    def _tris(self, T):
        return np.stack([np.where((T[:, a] > 0) & (T[:, b] > 0) & (T[:, c] > 0),
                                  (T[:, a] * self.V + T[:, b]) * self.V + T[:, c], -1) for a, b, c in I3], 1)

    def _matchups(self, B, R):
        """Unordered key (lower token first); sign +1 when blue has the lower token: w = advantage of lower over higher."""
        keys, signs = [], []
        for a, b in IX:
            lo, hi = np.minimum(B[:, a], R[:, b]), np.maximum(B[:, a], R[:, b])
            ok = (B[:, a] > 0) & (R[:, b] > 0)
            keys.append(np.where(ok, lo * self.V + hi, -1))
            signs.append(np.where(B[:, a] < R[:, b], 1.0, -1.0))
        return np.stack(keys, 1), np.stack(signs, 1)

    @staticmethod
    def _common(k):
        k = k[k >= 0]
        u, c = np.unique(k, return_counts=True)
        return u[c >= MIN_GAMES]

    @staticmethod
    def _ids(keys, common):
        if len(common) == 0:
            return np.zeros_like(keys)
        idx = np.clip(np.searchsorted(common, keys), 0, len(common) - 1)
        hit = (keys >= 0) & (common[idx] == keys)
        return np.where(hit, idx + 1, 0)

    def ids(self, B, R):
        mk, ms = self._matchups(B, R)
        return {"pB": self._ids(self._pairs(B), self.pair_keys), "pR": self._ids(self._pairs(R), self.pair_keys),
                "tB": self._ids(self._tris(B), self.tri_keys), "tR": self._ids(self._tris(R), self.tri_keys),
                "m": self._ids(mk, self.match_keys), "ms": ms,
                "qB": self._ids(self._patchkeys(B, self.patch), self.patch_keys),
                "qR": self._ids(self._patchkeys(R, self.patch), self.patch_keys)}


# ------------------------------------------------------------------ model ----
class DraftModel(nn.Module):
    def __init__(self, V, n_pairs, n_tris, n_match, n_patch, level):
        super().__init__()
        self.lv = LEVELS.index(level)
        self.side = nn.Parameter(torch.zeros(1))
        self.strength = nn.Embedding(V, 1, padding_idx=0)
        nn.init.zeros_(self.strength.weight)
        self.patch_w = nn.Embedding(n_patch + 1, 1, padding_idx=0)      # per-patch adjustment (0 rows if off)
        nn.init.zeros_(self.patch_w.weight)

        def emb(n, d, scale=0.01):
            e = nn.Embedding(n, d, padding_idx=0)
            nn.init.normal_(e.weight, 0, scale)
            with torch.no_grad():
                e.weight[0].zero_()
            return e
        if self.lv >= 1:
            self.syn_v = emb(V, K)
            self.pair_w = emb(n_pairs + 1, 1, 0.0)
        if self.lv >= 2:
            self.cnt_a, self.cnt_b = emb(V, K), emb(V, K)
            self.match_w = emb(n_match + 1, 1, 0.0)
        if self.lv >= 3:
            self.tri_v = emb(V, K)
            self.tri_w = emb(n_tris + 1, 1, 0.0)
        if self.lv >= 4:
            self.comp_e = emb(V, 16, 0.1)
            self.phi = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 32))
            self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def team(self, T, pid, tid, qid):
        out = self.strength(T).squeeze(-1).sum(1) + self.patch_w(qid).squeeze(-1).sum(1)
        if self.lv >= 1:
            v = self.syn_v(T)                                              # [n, 5, K]
            out = out + 0.5 * (v.sum(1) ** 2 - (v ** 2).sum(1)).sum(1)     # sum over pairs of <v_i, v_j>
            out = out + self.pair_w(pid).squeeze(-1).sum(1)
        if self.lv >= 3:
            v = self.tri_v(T)
            p1, p2, p3 = v.sum(1), (v ** 2).sum(1), (v ** 3).sum(1)
            out = out + ((p1 ** 3 - 3 * p1 * p2 + 2 * p3) / 6).sum(1)      # sum over triples of v_i*v_j*v_k
            out = out + self.tri_w(tid).squeeze(-1).sum(1)
        return out

    def draft(self, B, R, x):
        """Draft advantage of blue (log-odds), side advantage NOT included."""
        d = self.team(B, x["pB"], x["tB"], x["qB"]) - self.team(R, x["pR"], x["tR"], x["qR"])
        if self.lv >= 2:
            d = d + (self.cnt_a(B).sum(1) * self.cnt_b(R).sum(1)).sum(1) - (self.cnt_a(R).sum(1) * self.cnt_b(B).sum(1)).sum(1)
            d = d + (self.match_w(x["m"]).squeeze(-1) * x["ms"]).sum(1)
        if self.lv >= 4:
            zb = self.phi(self.comp_e(B)).sum(1)
            zr = self.phi(self.comp_e(R)).sum(1)
            d = d + (self.head(torch.cat([zb, zr], 1)) - self.head(torch.cat([zr, zb], 1))).squeeze(-1)
        return d

    def forward(self, B, R, x):
        return self.side + self.draft(B, R, x)

    def penalty(self, lam_main, lam_patch, lam_int):
        total = 0.0
        for n, p in self.named_parameters():
            if n == "side":
                continue
            lam = lam_main if n.startswith("strength") else (lam_patch or 0.0) if n.startswith("patch_w") else lam_int
            total = total + lam * (p ** 2).sum()
        return total


def tensors(B, R, x, rows):
    t = {k: torch.tensor(v[rows]) for k, v in x.items()}
    t["ms"] = t["ms"].float()
    return torch.tensor(B[rows]), torch.tensor(R[rows]), t


def mask_unseen(B, R, fit_rows):
    """Champion-roles never seen in the fitting games become 'unknown' (0) everywhere.
    Reported by report_unseen (called in main for validation, test and every fold), not here, so the
    hyper-parameter search doesn't print the same list dozens of times."""
    seen = np.zeros(max(B.max(), R.max()) + 1, bool)
    seen[np.unique(np.concatenate([B[fit_rows].ravel(), R[fit_rows].ravel()]))] = True
    seen[0] = False
    return np.where(seen[B], B, 0), np.where(seen[R], R, 0)


def report_unseen(B, R, fit_rows, scored_rows, vocab, label):
    """Print every champion-role that appears in scored_rows but never in fit_rows: the model has no
    learned value for it, so it is treated as unknown (no effect) in those games."""
    seen = set(np.unique(np.concatenate([B[fit_rows].ravel(), R[fit_rows].ravel()])))
    T = np.concatenate([B[scored_rows], R[scored_rows]], 1)
    games = {}
    for t in np.unique(T):
        if t != 0 and t not in seen:
            games[int(t)] = int((T == t).any(1).sum())
    if not games:
        print(f"  [{label}] every champion-role in the scored games was seen in training")
        return
    affected = int(np.isin(T, list(games)).any(1).sum())
    print(f"  [{label}] {len(games)} champion-role(s) not seen in training, treated as unknown (no effect), "
          f"in {affected:,} of {len(scored_rows):,} games:")
    for t, n in sorted(games.items(), key=lambda kv: -kv[1]):
        print(f"      {vocab[t]}: {n} game(s)")


def fit(B, R, y, patch, dates, fit_rows, cfg, epochs=None, val_rows=None, seed=0):
    """Train on fit_rows. With val_rows: early stopping, returns (model, best_epoch, best_val_ll, history).
    Without: exactly `epochs` epochs."""
    """cfg: level, lam_main, lam_patch (None = no patch adjustments), lam_int, half_life."""
    torch.manual_seed(seed)
    level = cfg["level"]
    w = recency_weights(dates, cfg.get("end", TRAIN_END), cfg["half_life"])   # "end": recency measured from here
    Bm, Rm = mask_unseen(B, R, fit_rows)
    ex = Explicit(Bm, Rm, fit_rows, B.max() + R.max() + 2, patch)
    if cfg["lam_patch"] is None:
        ex.patch_keys = ex.patch_keys[:0]
    x = ex.ids(Bm, Rm)
    V = int(max(B.max(), R.max())) + 1
    model = DraftModel(V, len(ex.pair_keys), len(ex.tri_keys), len(ex.match_keys), len(ex.patch_keys), level)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    Bt, Rt, xt = tensors(Bm, Rm, x, fit_rows)
    yt = torch.tensor(y[fit_rows], dtype=torch.float32)
    wt = torch.tensor(w[fit_rows] / w[fit_rows].mean(), dtype=torch.float32)
    if val_rows is not None:
        Bv, Rv, xv = tensors(Bm, Rm, x, val_rows)
    best, best_ep, best_state, hist, bad = np.inf, 0, None, [], 0
    n = len(fit_rows)
    for ep in range(epochs or EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss = (bce(model(Bt[b], Rt[b], {k: v[b] for k, v in xt.items()}), yt[b]) * wt[b]).mean() + model.penalty(cfg["lam_main"], cfg["lam_patch"], cfg["lam_int"])
            loss.backward()
            opt.step()
            for name in ("strength", "patch_w", "syn_v", "pair_w", "cnt_a", "cnt_b", "match_w", "tri_v", "tri_w", "comp_e"):
                if hasattr(model, name):                     # keep the 'unknown' row at zero
                    with torch.no_grad():
                        getattr(model, name).weight[0].zero_()
        if val_rows is not None:
            model.eval()
            with torch.no_grad():
                p = torch.sigmoid(model(Bv, Rv, xv)).numpy()
            ll = metrics(y[val_rows], p)["log_loss"]
            hist.append(ll)
            if ll < best - 1e-5:
                best, best_ep, bad = ll, ep + 1, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    model.ctx = (Bm, Rm, x, ex)
    return model, best_ep, best, hist


def predict(model, B, R, rows, draft_only=False):
    Bm, Rm, x, _ = model.ctx
    Bt, Rt, xt = tensors(Bm, Rm, x, rows)
    with torch.no_grad():
        out = model.draft(Bt, Rt, xt) if draft_only else model(Bt, Rt, xt)
    return out.numpy() if draft_only else torch.sigmoid(out).numpy()


# ------------------------------------------------------------- reporting ----
def top_tables(model, vocab, B, R, rows, folder):
    """Pair synergies and matchups the final model believes in most (combos with 30+ games), saved as CSV."""
    Bm, Rm, x, ex = model.ctx
    V = ex.V
    out = {}
    if model.lv >= 1:
        sv = model.syn_v.weight.detach().numpy()
        pw = model.pair_w.weight.detach().numpy().ravel()
        rows_ = []
        for i, k in enumerate(ex.pair_keys):
            a, b = divmod(int(k), V)
            rows_.append((vocab[a], vocab[b], float(sv[a] @ sv[b] + pw[i + 1])))
        out["synergy"] = pd.DataFrame(rows_, columns=["champion_1", "champion_2", "synergy_logodds"])
    if model.lv >= 2:
        ca, cb = model.cnt_a.weight.detach().numpy(), model.cnt_b.weight.detach().numpy()
        mw = model.match_w.weight.detach().numpy().ravel()
        rows_ = []
        for i, k in enumerate(ex.match_keys):
            a, b = divmod(int(k), V)
            rows_.append((vocab[a], vocab[b], float(ca[a] @ cb[b] - ca[b] @ cb[a] + mw[i + 1])))
        out["counters"] = pd.DataFrame(rows_, columns=["champion", "against", "advantage_logodds"])
    s = model.strength.weight.detach().numpy().ravel()
    out["strength"] = pd.DataFrame({"champion_role": vocab[1:], "strength_logodds": s[1:len(vocab)]})
    for name, df in out.items():
        col = df.columns[-1]
        df = df.reindex(df[col].abs().sort_values(ascending=False).index)
        df.to_csv(os.path.join(folder, f"top_{name}.csv"), index=False)
    return out


def main():
    t0 = time.time()
    games = load_games()
    picks = load_picks(games)
    B, R, vocab = encode(picks)
    y = games["blue_win"].to_numpy(float)
    patch_txt = pd.read_csv(os.path.join(HERE, "data", "games.csv"), usecols=["gameid", "patch"], dtype=str) \
        .set_index("gameid")["patch"].reindex(games["gameid"]).fillna("?").to_numpy()
    patch = pd.factorize(patch_txt)[0].astype(np.int64)
    dates = games["date"]
    train, val, test = split(games)
    tr, va, te = train.index.to_numpy(), val.index.to_numpy(), test.index.to_numpy()
    print(f"{len(vocab) - 1} champion-role tokens, {len(set(patch_txt))} patches; "
          f"train {len(tr):,}, val {len(va):,}, test {len(te):,} games")
    report_unseen(B, R, tr, va, vocab, "validation, model trained on the training games")
    report_unseen(B, R, tr, te, vocab, "test, model trained on the training games")

    def run(cfg):
        m, ep, ll, _ = fit(B, R, y, patch, dates, tr, cfg, val_rows=va)
        desc = ", ".join(f"{k} {v}" for k, v in cfg.items() if k != "level")
        print(f"  {cfg['level']:9s} {desc}: val log loss {ll:.4f} at epoch {ep}  ({time.time() - t0:.0f}s)", flush=True)
        return {"cfg": cfg, "epochs": ep, "ll": ll, "model": m}

    # ---- the ladder ------------------------------------------------------------
    ladder = []
    runs = [run({"level": "strength", "lam_main": lm, "lam_patch": lp, "lam_int": 0.0, "half_life": hl})
            for hl in HALF_LIVES for lm in LAM_MAIN for lp in LAM_PATCH]
    best_strength = min(runs, key=lambda r: r["ll"])
    ladder.append(best_strength)
    base = best_strength["cfg"]
    for level in LEVELS[1:]:
        runs = [run({**base, "level": level, "lam_int": li}) for li in LAM_INT]
        ladder.append(min(runs, key=lambda r: r["ll"]))
    for r in ladder:
        r["val"] = metrics(y[va], predict(r["model"], B, R, va))
        r["test"] = metrics(y[te], predict(r["model"], B, R, te))
    print("\nLadder (each step's settings chosen on validation; test shown for information only):")
    print(f"  {'step':10s} {'val log loss':>12s} {'val acc':>8s} {'test log loss':>13s} {'test acc':>9s}  settings")
    for r in ladder:
        print(f"  {r['cfg']['level']:10s} {r['val']['log_loss']:12.4f} {r['val']['accuracy']:8.1%} "
              f"{r['test']['log_loss']:13.4f} {r['test']['accuracy']:9.1%}  "
              f"{ {k: v for k, v in r['cfg'].items() if k != 'level'} }, {r['epochs']} epochs")
    blue_rate = y[tr].mean()
    print(f"  (always the training blue win rate: val log loss {metrics(y[va], np.full(len(va), blue_rate))['log_loss']:.4f}, "
          f"test {metrics(y[te], np.full(len(te), blue_rate))['log_loss']:.4f})")

    chosen = min(ladder, key=lambda r: r["val"]["log_loss"])
    cfg, ep = chosen["cfg"], chosen["epochs"]
    level = cfg["level"]
    print(f"\nchosen: {level} {cfg}, {ep} epochs")

    # ---- out-of-fold predictions for stacking ---------------------------------
    folds = np.random.default_rng(1).integers(0, N_FOLDS, len(tr))
    d_all = np.full(len(games), np.nan)
    for k in range(N_FOLDS):
        report_unseen(B, R, tr[folds != k], tr[folds == k], vocab, f"fold {k + 1} held-out training games")
        m, *_ = fit(B, R, y, patch, dates, tr[folds != k], cfg, epochs=ep, seed=k + 1)
        d_all[tr[folds == k]] = predict(m, B, R, tr[folds == k], draft_only=True)
        print(f"  fold {k + 1}/{N_FOLDS} done", flush=True)
    full = chosen["model"]
    rest = np.concatenate([va, te])
    d_all[rest] = predict(full, B, R, rest, draft_only=True)
    keep = np.concatenate([tr, rest])
    g = games.loc[keep, "gameid"].to_numpy()
    d = d_all[keep]
    pd.concat([pd.DataFrame({"gameid": g, "swap": 0, "draft_t1": d}),
               pd.DataFrame({"gameid": g, "swap": 1, "draft_t1": -d})]).to_csv(OUT, index=False)
    print(f"  wrote {OUT}")

    # ---- save ------------------------------------------------------------------
    folder = model_folder("draft_model")
    torch.save({"state": full.state_dict(), "level": level, "vocab": vocab,
                "explicit": {k: getattr(full.ctx[3], k) for k in ("pair_keys", "tri_keys", "match_keys", "patch_keys")},
                "V_key": full.ctx[3].V}, os.path.join(folder, "model.pt"))
    top_tables(full, vocab, B, R, tr, folder)
    pd.DataFrame([{**r["cfg"], "epochs": r["epochs"],
                   **{f"val_{k}": v for k, v in r["val"].items()}, **{f"test_{k}": v for k, v in r["test"].items()}}
                  for r in ladder]).to_csv(os.path.join(folder, "ladder.csv"), index=False)
    write_info("draft_model", "Draft-only model (champions by role, nothing else), level chosen on validation",
               {"model.pt": "state_dict of draft_model.DraftModel + vocab + explicit combination keys",
                "ladder.csv": "every ladder step's validation and test scores",
                "top_strength.csv / top_synergy.csv / top_counters.csv": "learned values, largest first (log-odds)"},
               settings={**cfg, "epochs": ep, "fm_size": K, "min_games_explicit": MIN_GAMES,
                         "min_games_patch_adjustment": MIN_PATCH_GAMES, "folds": N_FOLDS},
               val_metrics=chosen["val"], sets=(train, val, test))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
