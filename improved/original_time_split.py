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
Writes improved/predictions/original_time_split.npz
"""
import csv
import math
import os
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
OUT_NAME = "original_time_split_fixed" if FIXED else "original_time_split"
CLS_EPOCHS = 1 if SMOKE else 100
GOLD_EPOCHS = 1 if SMOKE else 6
CACHE = os.path.join(HERE, "data", "original_sparse.npz")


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
    """model(x) where x = [sparse xs | dense_extra]; first Linear done as sparse matmul."""
    first, rest = model.net[0], model.net[1:]
    p = xs.shape[1]
    h = torch.sparse.mm(to_torch(xs), first.weight[:, :p].T) + first.bias
    if dense_extra is not None:
        h = h + dense_extra @ first.weight[:, p:].T
    return rest(h)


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
        Yt = torch.tensor((Yc - y_mean) / (y_std + EPS), dtype=torch.float32)
        model = Regressor(X.shape[1] + (0 if extra is None else extra.shape[1]))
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
                w = 100 * (1 - torch.exp(-1 * (torch.tensor(patch_col[b]).unsqueeze(1) - smallest)))
                loss = (mse(pred, Yt[b]) * w).mean()
                loss.backward()
                opt.step()
                if SMOKE and i > 32 * 5:
                    break
            print(f"  gold chain model {k} epoch {epoch} done", flush=True)
        state_epoch5 = {kk: v.clone() for kk, v in model.state_dict().items()}
        model.load_state_dict(state_epoch5)
        model.eval()
        models.append(model)
        extra = Yc if extra is None else np.hstack([extra, Yc])    # X = cat([X, Y_correct])
    return models


def chain_predict(models, Xs_cls, rows):
    """punish_weakness.py: temp = X/std; temp = cat(temp, model_k(temp)) for k = 0..2."""
    out = None
    with torch.no_grad():
        for m in models:
            outs = []
            for i in range(0, len(rows), 4096):
                b = rows[i:i + 4096]
                outs.append(forward(m, Xs_cls[b], None if out is None else out[i:i + 4096]))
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


def main():
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=False)
        X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        winner, Ymid, input_labels, header = z["winner"], z["Ymid"], z["input_labels"], list(z["header"])
        print(f"  loaded cached sparse data {X.shape}")
    else:
        in_ignore, mid_outputs = original_column_lists()
        X, winner, Ymid, input_labels, header = load_sparse("vectorised/all.csv", in_ignore, mid_outputs)
        np.savez(CACHE, data=X.data, indices=X.indices, indptr=X.indptr, shape=np.array(X.shape),
                 winner=winner, Ymid=Ymid, input_labels=input_labels, header=np.array(header))

    patch_index = header.index("patch")                       # as punish_weakness.py
    game_length_index = header.index("gamelength_sec")
    print(f"  patch_index {patch_index} -> X column '{input_labels[patch_index]}'")
    print(f"  game_length_index {game_length_index} -> X column '{input_labels[game_length_index]}' "
          f"(gamelength_sec itself is not an input)")

    keep = ~(Ymid == 0).all(axis=1)                           # corrupt-data mask
    X, winner, Ymid = X[keep], winner[keep], Ymid[keep]
    patch = np.asarray(X[:, patch_index].todense()).ravel()
    train_idx = np.nonzero(patch < TRAIN_PATCH_END)[0]
    val_idx = np.nonzero((patch >= TRAIN_PATCH_END) & (patch < VAL_PATCH_END))[0]
    test_idx = np.nonzero(patch >= VAL_PATCH_END)[0]
    print(f"  games after mask {X.shape[0]:,}: train {len(train_idx):,}  val {len(val_idx):,}  test {len(test_idx):,}")

    print("training gold chain", flush=True)
    gold = train_gold_chain(X, Ymid, patch_index, train_idx)

    std_x = col_std(X[train_idx])
    Xs = (X @ sp.diags(1.0 / (std_x + EPS))).tocsr()
    all_idx = np.arange(X.shape[0])
    G = chain_predict(gold, Xs, all_idx)                      # 180 stacked predictions
    Y = torch.tensor((winner + 1) / 2).unsqueeze(1)           # 1 = red (team2) wins
    if FIXED:
        game_length = torch.tensor(read_game_length(game_length_index)[keep], dtype=torch.float32)
        print(f"  FIXED: real game length (tens of minutes) min {game_length.min():.2f} "
              f"max {game_length.max():.2f} mean {game_length.mean():.2f}")
    else:
        game_length = torch.tensor(np.asarray(X[:, game_length_index].todense()).ravel(), dtype=torch.float32)
    patch_s = np.asarray(Xs[:, patch_index].todense()).ravel()
    smallest = float(patch_s.min())

    model = Classifier(shape=X.shape[1] + G.shape[1])
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    opt = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-2)

    def predict(rows):
        model.eval()
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(forward(model, Xs[rows[i:i + 4096]], G[rows[i:i + 4096]])).numpy().ravel()
                                   for i in range(0, len(rows), 4096)])

    y_val, y_test = Y[val_idx].numpy().ravel(), Y[test_idx].numpy().ravel()
    best_val, best_test_acc = (np.inf, None, None), (-1, None, None)
    rng = np.random.default_rng(15)
    for epoch in range(CLS_EPOCHS):
        model.train()
        perm = rng.permutation(train_idx)
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            opt.zero_grad()
            logits = forward(model, Xs[b], G[b])
            loss = criterion(logits, Y[b]).squeeze()
            w = 100 * (1 - torch.exp(-0.5 * (torch.tensor(patch_s[b]) - smallest)))
            loss = loss * w
            # as in punish_weakness.py: game lengths have shape (32,) and probabilities (32, 1),
            # so this broadcasts to a 32x32 grid (every game paired with every game length)
            if FIXED:
                loss = loss + punish_weakness(torch.sigmoid(logits), Y[b], game_length[b].unsqueeze(1)).squeeze(1)
            else:
                loss = loss + punish_weakness(torch.sigmoid(logits), Y[b], game_length[b])
            loss.mean().backward()
            if SMOKE and i > 32 * 5:
                break
            opt.step()
        pv, pt = predict(val_idx), predict(test_idx)
        vll, tacc = log_loss(y_val, pv), float(np.mean((pt >= 0.5) == (y_test == 1)))
        print(f"epoch {epoch + 1:03d}  val log loss {vll:.4f}  val acc {np.mean((pv >= 0.5) == (y_val == 1)):.4f}  "
              f"test acc {tacc:.4f}", flush=True)
        if vll < best_val[0]:
            best_val = (vll, pv, pt)
        if tacc > best_test_acc[0]:
            best_test_acc = (tacc, pv, pt)

    os.makedirs(os.path.join(HERE, "predictions"), exist_ok=True)
    # convert to p(blue wins), y = blue won
    np.savez(os.path.join(HERE, "predictions", OUT_NAME + ".npz"),
             y_val=1 - y_val, p_val=1 - best_val[1], y_test=1 - y_test, p_test=1 - best_val[2],
             p_test_selected_on_test=1 - best_test_acc[2])
    print(f"saved predictions/{OUT_NAME}.npz")


if __name__ == "__main__":
    main()
