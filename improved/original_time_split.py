"""
Your ORIGINAL approach, retrained on a time split so it can be compared with the new
models on the same 2026 games. Nothing about the model is changed:

  - inputs:  exactly the columns ai.py keeps from vectorised/all.csv (all data, 29 leagues)
  - gold chain: gold_chain.py's Regressor, 3 chained models, same targets/loss/lr/batch,
                model after epoch index 5 used (as Trainer.predict loads "epoch=5")
  - classifier: classifier.py's Classifier, BCE * patch weight + punish_weakness, lr 1e-5,
                batch 32, 100 epochs, inputs X / std (as punish_weakness.py)

What IS different:
  - inputs are held as a SPARSE matrix. 51,080 of the columns are player-name one-hots
    (10 ones per game), so dense tensors need >32 GB. Scaling is divide-by-std only, which
    keeps zeros as zeros, so the maths is identical to the dense version.
  - split by patch instead of random: train < 15.13, validation 15.13-15.24 (2025 H2),
    test 16.x (2026). The epoch is chosen on validation log loss; the result of choosing
    it on the test set (as before) is saved as well, to show how much that flatters.

Run from the repo root:  python improved/original_time_split.py
Writes improved/predictions/<name>.npz and saves the trained models in improved/models/<name>/:
  gold_chain.pt          the 3 gold-chain Regressors + the scaling they were trained with
  classifier_best_val.pt the Classifier at the epoch with the best validation log loss (the result)
  classifier_best_test_acc.pt  the Classifier at the epoch with the best TEST accuracy (how epochs
                         were picked before; kept only to show how much that flatters)
  scaling.npz            std of every input column (inputs are divided by std + 1e-8) and the patch
                         offset used by the loss weights
  history.csv            per epoch: validation log loss/accuracy, test accuracy, seconds
  info.json              what was trained, on what data and split, settings, best epochs
SMOKE=1 runs write <name>_smoke instead, so they can't be mistaken for real results.
"""
import csv
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
os.chdir(REPO)
sys.path.insert(0, REPO)
from classifier import Classifier          # noqa: E402  (your classes, unchanged)
from gold_chain import Regressor           # noqa: E402

torch.manual_seed(15)
EPS = 1e-8
TRAIN_PATCH_END, VAL_PATCH_END = 1513, 1600
SMOKE = os.environ.get("SMOKE") == "1"       # tiny run to check the code end to end
# FIXED=1: same model with the two punish_weakness.py bug fixes (2026-12-13):
#   1. real game length (gamelength_sec / 600, tens of minutes) instead of X column 1610 (team1_last5)
#   2. one penalty per game instead of a (batch, batch) broadcast
FIXED = os.environ.get("FIXED") == "1"
# DATA=cache (default): the PC's vectorised/all.csv (cached), which has the old patch bug (15.10 -> 1501).
# DATA=new: improved/incremental/data (same pipeline, patch read as text, fresh download), with FIXED=1 only.
DATA = os.environ.get("DATA", "cache")
if DATA not in ("cache", "new"):
    sys.exit(f"DATA must be 'cache' or 'new', not {DATA!r}")
if DATA == "new" and not FIXED:
    sys.exit("DATA=new is only set up with FIXED=1 (the unfixed loss reads game length from a CSV position "
             "that only exists in the cached data)")
OUT_NAME = (("original_time_split_fixed" if FIXED else "original_time_split") + ("_patchfix" if DATA == "new" else "")
            + ("_smoke" if SMOKE else ""))
MODEL_DIR = os.path.join(HERE, "models", OUT_NAME)
CLS_EPOCHS = 1 if SMOKE else 100
GOLD_EPOCHS = 1 if SMOKE else 6
CACHE = os.path.join(HERE, "data", "original_sparse.npz")
# DEVICE=mps (default when available): the Mac GPU. Sparse matmul isn't supported there, so each batch is
# made dense before it goes to the GPU (same maths; results differ from the CPU only in rounding).
# DEVICE=cpu: the original sparse path.
DEVICE = torch.device(os.environ.get("DEVICE", "mps" if torch.backends.mps.is_available() else "cpu"))
CHUNK = 4096 if DEVICE.type == "cpu" else 512      # rows per prediction chunk (dense on the GPU)


# ----------------------------------------------------------------- columns ----
def original_column_lists():
    """in_ignore and mid-game outputs exactly as ai.py defines them (without running ai.py)."""
    src = open("ai.py", encoding="utf-8").read()
    head, tail = src.split("\nbob = AI()", 1)
    ns = {"__name__": "ai_columns"}
    exec(compile(head, "ai.py", "exec"), ns)
    ai = ns["AI"]()
    in_ignore = ai.TIME_CATEGORIES[1] + ai.TIME_CATEGORIES[2] + ai.DRAFT_LABELS
    tail_ns = {}
    for line in tail.splitlines():
        if line.replace(" ", "").startswith("o="):
            exec(line, tail_ns)
    return set(in_ignore), list(tail_ns["o"])


def to_float(s):
    try:
        return float(s)
    except ValueError:
        return 0.0                           # same as AI.convert()


def load_sparse(path, in_ignore, mid_outputs):
    t0 = time.time()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        labels = np.array(header)
        is_input = np.array([h not in in_ignore for h in header])
        is_winner = np.array([h in in_ignore and h == "winner" for h in header])
        is_mid = np.array([h in in_ignore and h in mid_outputs for h in header])
        in_pos = np.cumsum(is_input) - 1                      # CSV column -> X column
        mid_pos = np.cumsum(is_mid) - 1
        rows, cols, vals, mrows, mcols, mvals, winners = [], [], [], [], [], [], []
        for r, row in enumerate(reader):
            arr = np.array(row)
            nz = np.nonzero((arr != "0") & (arr != "") & (arr != "0.0"))[0]
            winners.append(to_float(row[np.argmax(is_winner)]))
            for c in nz:
                v = to_float(row[c])
                if v == 0.0:
                    continue
                if is_input[c]:
                    rows.append(r); cols.append(in_pos[c]); vals.append(v)
                elif is_mid[c]:
                    mrows.append(r); mcols.append(mid_pos[c]); mvals.append(v)
            if r % 10000 == 0:
                print(f"  read {r:,} rows ({time.time() - t0:.0f}s)", flush=True)
    n = r + 1
    X = sp.csr_matrix((np.array(vals, np.float32), (rows, cols)), shape=(n, int(is_input.sum())))
    Ymid = sp.csr_matrix((np.array(mvals, np.float32), (mrows, mcols)), shape=(n, int(is_mid.sum()))).toarray()
    input_labels = labels[is_input]
    print(f"  X {X.shape} with {X.nnz:,} non-zeros, mid outputs {Ymid.shape}, {time.time() - t0:.0f}s")
    return X, np.array(winners, np.float32), Ymid, input_labels, header


def read_game_length(game_length_index):
    """gamelength_sec straight from the CSV (it is not in X), in tens of minutes. Cached."""
    path = os.path.join(HERE, "data", "original_game_length.npy")
    if os.path.exists(path):
        return np.load(path)
    csv.field_size_limit(2 ** 31 - 1)
    with open("vectorised/all.csv", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        g = np.array([to_float(row[game_length_index]) / 600.0 for row in reader], np.float32)
    np.save(path, g)
    return g


# ------------------------------------------------------------ sparse maths ----
def col_std(X):
    """Unbiased column std of a sparse matrix (torch.std default)."""
    n = X.shape[0]
    mean = np.asarray(X.mean(axis=0)).ravel()
    sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
    var = (sq - mean ** 2) * n / (n - 1)
    return np.sqrt(np.maximum(var, 0)).astype(np.float32)


def to_torch(Xs):
    Xs = Xs.tocoo()
    idx = torch.tensor(np.vstack([Xs.row, Xs.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(Xs.data), Xs.shape)


def forward(model, xs, dense_extra=None):
    """model(x) where x = [sparse xs | dense_extra]. On the CPU the first Linear is a sparse matmul;
    on the GPU the batch is made dense first. Inputs come from the CPU; the output is on DEVICE."""
    first, rest = model.net[0], model.net[1:]
    p = xs.shape[1]
    if DEVICE.type == "cpu":
        h = torch.sparse.mm(to_torch(xs), first.weight[:, :p].T) + first.bias
    else:
        x = torch.from_numpy(xs.toarray().astype(np.float32, copy=False)).to(DEVICE)
        h = x @ first.weight[:, :p].T + first.bias
    if dense_extra is not None:
        h = h + dense_extra.to(DEVICE) @ first.weight[:, p:].T
    return rest(h)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# ------------------------------------------------------------- gold chain ----
def train_gold_chain(X, Ymid, patch_index, train_idx):
    """gold_chain.Trainer.train(), with train_idx in place of the random split."""
    Y_indices = []
    for minute in [0, 9, 18]:
        Y_indices.append([])
        for player in range(0, 360, 36):
            for item in [0, 1, 2, 6, 7, 8]:
                Y_indices[-1].append(player + minute + item)

    extra = None                               # raw true targets appended by the chain
    models = []
    scaling = {"std_x": None, "std_e": [], "y_mean": [], "y_std": [], "columns": Y_indices}
    for k, columns in enumerate(Y_indices):
        std_x = col_std(X[train_idx])
        Xs = X @ sp.diags(1.0 / (std_x + EPS))
        if extra is not None:
            std_e = extra[train_idx].std(axis=0, ddof=1)
            E = torch.tensor(extra / (std_e + EPS), dtype=torch.float32)
        else:
            E = None
        smallest = float(Xs[:, patch_index].min())

        Yc = Ymid[:, columns]
        y_mean, y_std = Yc[train_idx].mean(0), Yc[train_idx].std(0, ddof=1)
        scaling["std_x"] = std_x
        scaling["std_e"].append(None if extra is None else std_e)
        scaling["y_mean"].append(y_mean); scaling["y_std"].append(y_std)
        Yt = torch.tensor((Yc - y_mean) / (y_std + EPS), dtype=torch.float32)
        model = Regressor(X.shape[1] + (0 if extra is None else extra.shape[1])).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=5e-5, weight_decay=1e-2)
        mse = nn.MSELoss(reduction="none")
        patch_col = np.asarray(Xs[:, patch_index].todense()).ravel()
        state_epoch5 = None
        for epoch in range(GOLD_EPOCHS):       # epochs 0..5; Trainer.predict uses epoch=5
            model.train()
            perm = np.random.default_rng(epoch + 10 * k).permutation(train_idx)
            for i in range(0, len(perm), 32):
                b = perm[i:i + 32]
                opt.zero_grad()
                pred = forward(model, Xs[b], None if E is None else E[b])
                w = 100 * (1 - torch.exp(-1 * (torch.tensor(patch_col[b], dtype=torch.float32).unsqueeze(1) - smallest)))
                loss = (mse(pred, Yt[b].to(DEVICE)) * w.to(DEVICE)).mean()
                loss.backward()
                opt.step()
                if SMOKE and i > 32 * 5:
                    break
            print(f"  gold chain model {k} epoch {epoch} done", flush=True)
        state_epoch5 = {kk: v.clone() for kk, v in model.state_dict().items()}   # (same device as model)
        model.load_state_dict(state_epoch5)
        model.eval()
        models.append(model)
        extra = Yc if extra is None else np.hstack([extra, Yc])    # X = cat([X, Y_correct])
    return models, scaling


def chain_predict(models, Xs_cls, rows):
    """punish_weakness.py: temp = X/std; temp = cat(temp, model_k(temp)) for k = 0..2."""
    out = None
    with torch.no_grad():
        for m in models:
            outs = []
            for i in range(0, len(rows), CHUNK):
                b = rows[i:i + CHUNK]
                outs.append(forward(m, Xs_cls[b], None if out is None else out[i:i + CHUNK]).cpu())
            o = torch.cat(outs)
            out = o if out is None else torch.cat([out, o], dim=1)
    return out


# ------------------------------------------------------------- classifier ----
def punish_weakness(probabilities, real, gamelength):
    confidence = torch.abs(probabilities - 0.5)
    gamelength = gamelength - 3
    direction = 2.0 * real - 1.0
    soft_correct = torch.sigmoid(20.0 * direction * (probabilities - 0.5))
    x = (1 - confidence) * gamelength
    smooth_x = -torch.nn.functional.softplus(-x, beta=10.0)
    correct_punishment = soft_correct * 100.0 * (1.0 - torch.exp(smooth_x))
    incorrect_punishment = (1.0 - soft_correct) * 100.0
    return correct_punishment + incorrect_punishment


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def load_new_data():
    """improved/incremental/data: rows in the same column layout as all.csv, plus gameid/league per row."""
    sys.path.insert(0, os.path.join(HERE, "incremental"))
    from load import load_all
    d = load_all()
    reg = d.registry
    patch_index = reg.numeric_id[reg.columns.index("patch")]
    print(f"  loaded incremental data {d.X.shape}, patch -> X column {patch_index} '{d.feature_names()[patch_index]}'")
    return d.X.astype(np.float32).tocsr(), d.winner, d.Ymid, patch_index, d.gamelength_sec / 600.0, d.meta


def main():
    meta = None
    if DATA == "new":
        X, winner, Ymid, patch_index, game_length_new, meta = load_new_data()
    elif os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=False)
        X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        winner, Ymid, input_labels, header = z["winner"], z["Ymid"], z["input_labels"], list(z["header"])
        print(f"  loaded cached sparse data {X.shape}")
    else:
        in_ignore, mid_outputs = original_column_lists()
        X, winner, Ymid, input_labels, header = load_sparse("vectorised/all.csv", in_ignore, mid_outputs)
        np.savez(CACHE, data=X.data, indices=X.indices, indptr=X.indptr, shape=np.array(X.shape),
                 winner=winner, Ymid=Ymid, input_labels=input_labels, header=np.array(header))

    if DATA == "cache":
        patch_index = header.index("patch")                       # as punish_weakness.py
        game_length_index = header.index("gamelength_sec")
        print(f"  patch_index {patch_index} -> X column '{input_labels[patch_index]}'")
        print(f"  game_length_index {game_length_index} -> X column '{input_labels[game_length_index]}' "
              f"(gamelength_sec itself is not an input)")

    keep = ~(Ymid == 0).all(axis=1)                           # corrupt-data mask
    X, winner, Ymid = X[keep], winner[keep], Ymid[keep]
    if meta is not None:
        meta = meta[keep].reset_index(drop=True)
    patch = np.asarray(X[:, patch_index].todense()).ravel()
    train_idx = np.nonzero(patch < TRAIN_PATCH_END)[0]
    val_idx = np.nonzero((patch >= TRAIN_PATCH_END) & (patch < VAL_PATCH_END))[0]
    test_idx = np.nonzero(patch >= VAL_PATCH_END)[0]
    print(f"  games after mask {X.shape[0]:,}: train {len(train_idx):,}  val {len(val_idx):,}  test {len(test_idx):,}")

    print("training gold chain", flush=True)
    gold, gold_scaling = train_gold_chain(X, Ymid, patch_index, train_idx)

    std_x = col_std(X[train_idx])
    Xs = (X @ sp.diags(1.0 / (std_x + EPS))).tocsr()
    all_idx = np.arange(X.shape[0])
    G = chain_predict(gold, Xs, all_idx)                      # 180 stacked predictions
    Y = torch.tensor((winner + 1) / 2).unsqueeze(1)           # 1 = red (team2) wins
    if FIXED:
        gl = game_length_new[keep] if DATA == "new" else read_game_length(game_length_index)[keep]
        game_length = torch.tensor(gl, dtype=torch.float32)
        print(f"  FIXED: real game length (tens of minutes) min {game_length.min():.2f} "
              f"max {game_length.max():.2f} mean {game_length.mean():.2f}")
    else:
        game_length = torch.tensor(np.asarray(X[:, game_length_index].todense()).ravel(), dtype=torch.float32)
    patch_s = np.asarray(Xs[:, patch_index].todense()).ravel()
    smallest = float(patch_s.min())

    model = Classifier(shape=X.shape[1] + G.shape[1]).to(DEVICE)
    print(f"  training on {DEVICE}", flush=True)
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    opt = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-2)

    def predict(rows):
        model.eval()
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(forward(model, Xs[rows[i:i + CHUNK]], G[rows[i:i + CHUNK]])).cpu().numpy().ravel()
                                   for i in range(0, len(rows), CHUNK)])

    y_val, y_test = Y[val_idx].numpy().ravel(), Y[test_idx].numpy().ravel()
    best_val, best_test_acc = (np.inf, None, None), (-1, None, None)
    best_val_state = best_test_state = None
    best_val_epoch = best_test_epoch = None
    history = []
    rng = np.random.default_rng(15)
    for epoch in range(CLS_EPOCHS):
        t_epoch = time.time()
        model.train()
        perm = rng.permutation(train_idx)
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            opt.zero_grad()
            logits = forward(model, Xs[b], G[b])
            yb, glb = Y[b].to(DEVICE), game_length[b].to(DEVICE)
            loss = criterion(logits, yb).squeeze()
            w = 100 * (1 - torch.exp(-0.5 * (torch.tensor(patch_s[b], dtype=torch.float32).to(DEVICE) - smallest)))
            loss = loss * w
            # as in punish_weakness.py: game lengths have shape (32,) and probabilities (32, 1),
            # so this broadcasts to a 32x32 grid (every game paired with every game length)
            if FIXED:
                loss = loss + punish_weakness(torch.sigmoid(logits), yb, glb.unsqueeze(1)).squeeze(1)
            else:
                loss = loss + punish_weakness(torch.sigmoid(logits), yb, glb)
            loss.mean().backward()
            if SMOKE and i > 32 * 5:
                break
            opt.step()
        pv, pt = predict(val_idx), predict(test_idx)
        vll, tacc = log_loss(y_val, pv), float(np.mean((pt >= 0.5) == (y_test == 1)))
        vacc = float(np.mean((pv >= 0.5) == (y_val == 1)))
        secs = time.time() - t_epoch
        print(f"epoch {epoch + 1:03d}  val log loss {vll:.4f}  val acc {vacc:.4f}  "
              f"test acc {tacc:.4f}  ({secs:.0f}s)", flush=True)
        history.append({"epoch": epoch + 1, "val_log_loss": vll, "val_acc": vacc, "test_acc": tacc, "seconds": round(secs, 1)})
        if vll < best_val[0]:
            best_val = (vll, pv, pt)
            best_val_epoch = epoch + 1
            best_val_state = cpu_state(model)
        if tacc > best_test_acc[0]:
            best_test_acc = (tacc, pv, pt)
            best_test_epoch = epoch + 1
            best_test_state = cpu_state(model)

    os.makedirs(os.path.join(HERE, "predictions"), exist_ok=True)
    # convert to p(blue wins), y = blue won
    ids = {}
    if meta is not None:      # which game and league each prediction is (for per-league results)
        ids = {"gameid_val": meta["gameid"].to_numpy()[val_idx].astype(str),
               "league_val": meta["league"].to_numpy()[val_idx].astype(str),
               "gameid_test": meta["gameid"].to_numpy()[test_idx].astype(str),
               "league_test": meta["league"].to_numpy()[test_idx].astype(str)}
    np.savez(os.path.join(HERE, "predictions", OUT_NAME + ".npz"),
             y_val=1 - y_val, p_val=1 - best_val[1], y_test=1 - y_test, p_test=1 - best_val[2],
             p_test_selected_on_test=1 - best_test_acc[2], **ids)
    print(f"saved predictions/{OUT_NAME}.npz")

    # ---- save the models
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save({"models": [cpu_state(m) for m in gold],
                "input_sizes": [m.net[0].in_features for m in gold],
                "std_x": gold_scaling["std_x"], "std_e": gold_scaling["std_e"],
                "y_mean": gold_scaling["y_mean"], "y_std": gold_scaling["y_std"],
                "target_columns": gold_scaling["columns"]},
               os.path.join(MODEL_DIR, "gold_chain.pt"))
    torch.save({"state": best_val_state, "shape": X.shape[1] + G.shape[1], "epoch": best_val_epoch},
               os.path.join(MODEL_DIR, "classifier_best_val.pt"))
    torch.save({"state": best_test_state, "shape": X.shape[1] + G.shape[1], "epoch": best_test_epoch},
               os.path.join(MODEL_DIR, "classifier_best_test_acc.pt"))
    np.savez(os.path.join(MODEL_DIR, "scaling.npz"), std_x=std_x, eps=EPS, smallest_patch_scaled=smallest,
             patch_index=patch_index)
    with open(os.path.join(MODEL_DIR, "history.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader(); w.writerows(history)
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=REPO).stdout.strip()
    except OSError:
        commit = ""
    info = {
        "name": OUT_NAME,
        "description": ("Your original approach (gold chain + Classifier + punish_weakness loss), retrained on the time split"
                        + (", with the two punish_weakness bug fixes (real game length, one penalty per game)" if FIXED
                           else ", with the loss exactly as before (both bugs reproduced)")
                        + (", on the new data with the patch-number fix" if DATA == "new" else "")),
        "fixed_loss_bugs": FIXED,
        "smoke_test": SMOKE,
        "data": (os.path.relpath(CACHE, REPO) + " (the PC's vectorised/all.csv; patch read as a number, "
                 "so 15.10 -> 1501)") if DATA == "cache" else
                ("improved/incremental/data (incremental pipeline on the Oracle's Elixir download of 2026-12-13, "
                 "2018-2026; patch read as text, ties ordered by gameid)"),
        "split_by_patch": {"train": f"< {TRAIN_PATCH_END}", "validation": f"{TRAIN_PATCH_END}-{VAL_PATCH_END - 1}",
                           "test": f">= {VAL_PATCH_END}"},
        "games": {"train": int(len(train_idx)), "validation": int(len(val_idx)), "test": int(len(test_idx))},
        "inputs": int(X.shape[1]), "gold_chain_outputs": int(G.shape[1]),
        "gold_chain": {"epochs": GOLD_EPOCHS, "lr": 5e-5, "weight_decay": 1e-2, "batch": 32},
        "classifier": {"epochs": CLS_EPOCHS, "lr": 1e-5, "weight_decay": 1e-2, "batch": 32, "seed": 15},
        "best_val_epoch": best_val_epoch, "best_val_log_loss": float(best_val[0]),
        "best_test_acc_epoch": best_test_epoch, "best_test_acc": float(best_test_acc[0]),
        "device": str(DEVICE),
        "git_commit": commit, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(MODEL_DIR, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"saved models/{OUT_NAME}/")


if __name__ == "__main__":
    main()
