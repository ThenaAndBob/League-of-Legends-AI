"""
Read everything update.py has written, as one dataset.

    from load import load_all, per_league_report
    d = load_all()
    d.X          sparse inputs (games x input columns), every batch padded to the current width
    d.winner     -1 = blue (team1) won, 1 = red (team2) won   (as in all.csv)
    d.Ymid       mid-game targets (gold chain), columns named in d.mid_labels
    d.meta       one row per game: gameid, league, datetime, patch, team1_blue, team2_red, batch
    d.feature_names()   names of X's columns, e.g. 'blue_top_pick=Ahri', 'playername#3=Faker'

A game that appears in several batches (re-emitted after a backfill or correction) is kept
only from the latest batch, and a game listed in a later batch's _removed.csv is dropped.

Per-league results for any model:
    per_league_report(d.meta["league"], y_true, p)    # y_true 0/1, p = predicted probability of y_true=1
"""
import glob
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from registry import FeatureRegistry  # noqa: E402

DEFAULT_DATA_DIR = os.path.join(HERE, "data")


@dataclass
class Dataset:
    X: sp.csr_matrix
    winner: np.ndarray
    Ymid: np.ndarray
    gamelength_sec: np.ndarray
    meta: pd.DataFrame
    mid_labels: list
    registry: FeatureRegistry

    def feature_names(self):
        return self.registry.feature_names()


def load_all(data_dir=DEFAULT_DATA_DIR):
    reg_path = os.path.join(data_dir, "registry.json")
    if not os.path.exists(reg_path):
        raise FileNotFoundError(f"No data in {data_dir}: run update.py first.")
    registry = FeatureRegistry.load(reg_path)
    Xs, winners, Ymids, lengths, metas, mid_labels = [], [], [], [], [], None
    removed_after = []      # per batch: games removed in that batch
    for path in sorted(glob.glob(os.path.join(data_dir, "batches", "batch_*.npz"))):
        z = np.load(path)
        removed_path = path[:-4] + "_removed.csv"
        removed_after.append(set(pd.read_csv(removed_path, dtype=str)["gameid"]) if os.path.exists(removed_path) else set())
        if int(z["n_rows"]) == 0:
            metas.append(pd.DataFrame(columns=["gameid"]))
            continue
        # old batches have fewer columns; their IDs are unchanged, so only the width grows
        Xs.append(sp.csr_matrix((z["data"], z["indices"], z["indptr"]),
                                shape=(int(z["n_rows"]), registry.n_features)))
        winners.append(z["winner"]); Ymids.append(z["Ymid"]); lengths.append(z["gamelength_sec"])
        mid_labels = list(z["mid_labels"])
        metas.append(pd.read_csv(path[:-4] + "_meta.csv", dtype=str, keep_default_na=False))
    # a game's row is valid if no later batch re-emitted or removed it
    latest = {}
    for b, (m, removed) in enumerate(zip(metas, removed_after)):
        for g in removed:
            latest.pop(g, None)
        for i, g in enumerate(m["gameid"]):
            latest[g] = (b, i)
    keep_pairs = {v for v in latest.values()}
    meta = pd.concat([m for m in metas if len(m)], ignore_index=True)
    keep = np.array([(b, i) in keep_pairs for b, m in enumerate(metas) for i in range(len(m))], bool)
    return Dataset(sp.vstack(Xs).tocsr()[keep], np.concatenate(winners)[keep], np.concatenate(Ymids)[keep],
                   np.concatenate(lengths)[keep], meta[keep].reset_index(drop=True), mid_labels, registry)


def per_league_report(leagues, y_true, p, min_games=1):
    """Log loss, Brier, accuracy and game count per league (plus 'ALL'), most games first."""
    leagues = np.asarray(leagues)
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    rows = []
    for name, m in [("ALL", np.ones(len(y), bool))] + [(l, leagues == l) for l in pd.unique(leagues)]:
        if m.sum() < min_games:
            continue
        yy, pp = y[m], p[m]
        rows.append({"league": name, "games": int(m.sum()),
                     "log_loss": float(-np.mean(yy * np.log(pp) + (1 - yy) * np.log(1 - pp))),
                     "brier": float(np.mean((pp - yy) ** 2)),
                     "accuracy": float(np.mean((pp >= 0.5) == (yy == 1)))})
    df = pd.DataFrame(rows)
    return pd.concat([df.iloc[:1], df.iloc[1:].sort_values("games", ascending=False)], ignore_index=True)
