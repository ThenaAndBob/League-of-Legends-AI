"""
Incremental version of the start of the pipeline (lol_split_by_league.py -> oneLine -> fix_winner
-> format -> vectorise -> all.csv), for the 'all' data only. Each run processes only games that are
new, changed or removed since the last run, and saves the result as one batch.

    python3 improved/incremental/update.py                 # Oracle's Elixir CSVs in the repo root
    python3 improved/incremental/update.py --local oracle_raw/20{18..26}_*.csv

Always give it ALL the yearly files, as for lol_split_by_league.py: it needs the whole history to
spot changed and removed games. Reading and hashing them takes a minute or two; only the new,
changed or removed games are then processed.

What it does per league (games are ordered by date, then gameid, as compute_derived orders them):
  - new games that all come after the last game processed: carry on the saved history
    (derived.py) for them only
  - a game that comes before the last one processed (backfill), a changed game (Oracle's Elixir
    fills in partial games later) or a removed game: replay that league's history from scratch, and
    re-emit every game from the earliest affected date on (their head-to-head, last 5 etc. may
    have changed). A re-emitted game replaces its earlier version when loading (load.py).
  - a game that was saved before but is now gone, or is now skipped by process_league (e.g. it
    became a remake), is listed in the batch's _removed.csv, and load.py drops it.

Games count as changed only if their values changed: a column that pandas reads as whole numbers
in one download and as decimals in the next does not count as a change.

The rows go through YOUR code wherever possible: lol_split_by_league.process_league (with the saved
history in place of compute_derived), and test.py's column lists and format_item. vectorise is
replaced by registry.py, which never renumbers old columns.

Output in improved/incremental/data/:
  batches/batch_NNNNN.npz          sparse inputs, winner (-1 blue / 1 red), mid-game targets, game length
  batches/batch_NNNNN_meta.csv     gameid, league, datetime, patch, teams for every row (per-league results)
  batches/batch_NNNNN_removed.csv  games saved earlier that no longer exist (or are now skipped)
  registry.json                    column numbers and names
  state.pkl                        per-game hashes and per-league history
Read it all back with load.py.
"""
import argparse
import contextlib
import csv
import glob
import io
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from derived import LeagueHistory, game_key, lsl  # noqa: E402
from original_spec import REPO, ai_columns, load_formatting, selected_league_files  # noqa: E402
from registry import FeatureRegistry            # noqa: E402

DEFAULT_DATA_DIR = os.path.join(HERE, "data")
META_COLUMNS = ["gameid", "league", "datetime", "patch", "team1_blue", "team2_red"]
RECENT_DAYS = 180          # for the league warnings


def convert(s):
    """ai.AI.convert"""
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0


# ----------------------------------------------------------------- raw data ----
def find_raw_files(local):
    if local:
        files = [os.path.abspath(f) for f in local]
        missing = [f for f in files if not os.path.exists(f)]
        if missing:
            sys.exit("These files were not found:\n  " + "\n  ".join(missing))
        return files
    files = sorted(f for f in glob.glob(os.path.join(REPO, "*.csv"))
                   if any(str(y) in os.path.basename(f) for y in range(2018, 2030)))
    if not files:
        sys.exit(f"No Oracle's Elixir CSVs found in {REPO}.\n"
                 "Download the yearly files (e.g. 2026_LoL_esports_match_data_from_OraclesElixir.csv) "
                 "into the repo root, or pass them with --local.")
    return files


def value_hashes(df):
    """One hash per row that depends on the values only, not on the type pandas guessed:
    3, 3.0 and "3" hash the same; text that isn't a number is hashed as text."""
    parts = {}
    for c in sorted(df.columns):
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            parts["n_" + c] = s.astype("float64")
            parts["t_" + c] = ""
        else:
            num = pd.to_numeric(s, errors="coerce")
            parts["n_" + c] = num
            parts["t_" + c] = s.where(num.isna(), "").fillna("").astype(str)
    return pd.util.hash_pandas_object(pd.DataFrame(parts, index=df.index), index=False).to_numpy()


def load_raw(files):
    """All files combined (as lol_split_by_league.main does) plus a hash of each game's rows.
    Hashes are taken per file, before combining, so a new file can't change old games' hashes."""
    frames, hashes = [], {}
    for f in files:
        df = pd.read_csv(f, low_memory=False, dtype=lsl.READ_AS_TEXT)
        df.columns = [c.lower().strip() for c in df.columns]
        gid_c = lsl.find_col(df, "gameid", "game_id")
        codes, uniques = pd.factorize(df[gid_c].astype(str))
        acc = np.zeros(len(uniques), np.uint64)
        np.add.at(acc, codes, value_hashes(df))     # order-independent, wraps mod 2^64
        hashes.update(zip(uniques, acc.tolist()))
        print(f"  {os.path.basename(f)}: {len(df):,} rows, {len(uniques):,} games", flush=True)
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    combined.columns = [c.lower().strip() for c in combined.columns]
    league_c = lsl.find_col(combined, "league", "leaguename")
    combined[league_c] = combined[league_c].astype(str).apply(lsl.normalize_league)
    return combined, hashes


def league_warnings(combined, league_c, date_c, team, selected):
    """Leagues in your list that stopped, and leagues with recent games that aren't in your list
    (a renamed league shows up as one of each)."""
    t = combined.loc[team, [league_c, date_c]].copy()
    t["d"] = pd.to_datetime(t[date_c], errors="coerce")
    newest = t["d"].max()
    cutoff = newest - pd.Timedelta(days=RECENT_DAYS)
    g = t.groupby(league_c)["d"].agg(["max", "count"])
    sel = [l for l in g.index if l in selected]
    stopped = [f"{l} (last {g.loc[l, 'max']:%Y-%m-%d})" for l in sel if g.loc[l, "max"] < cutoff]
    recent = t[t["d"] >= cutoff].groupby(league_c).size() // 2
    unlisted = [f"{l} ({n})" for l, n in recent.sort_values(ascending=False).items() if l not in selected]
    print(f"  leagues in your list with no games in the last {RECENT_DAYS} days: {', '.join(stopped) or 'none'}")
    print(f"  leagues NOT in your list with games in the last {RECENT_DAYS} days (games): {', '.join(unlisted) or 'none'}")


# -------------------------------------------------------------------- state ----
class State:
    def __init__(self):
        self.game_hash = {}          # gameid -> hash of its raw rows when last processed
        self.history = {}            # league -> LeagueHistory
        self.emitted = set()         # gameids that have a row in some batch
        self.output_columns = None   # process_league's column order (test.py's indices refer to it)
        self.batch_counter = 0


def load_state(data_dir):
    path = os.path.join(data_dir, "state.pkl")
    if not os.path.exists(path):
        return State()
    with open(path, "rb") as f:
        return pickle.load(f)


def save_atomic(path, write):
    tmp = path + ".tmp"
    write(tmp)
    os.replace(tmp, path)


def dump_state(state, data_dir):
    def write(p):
        with open(p, "wb") as f:
            pickle.dump(state, f)
    save_atomic(os.path.join(data_dir, "state.pkl"), write)


# ----------------------------------------------------------- row processing ----
def run_process_league(ldf, league, ctx):
    """lol_split_by_league.process_league, with our history in place of compute_derived."""
    original = lsl.compute_derived
    lsl.compute_derived = lambda _ldf, _league: ctx
    try:
        return lsl.process_league(ldf, league)
    finally:
        lsl.compute_derived = original


def to_csv_rows(df):
    """The rows exactly as test.py would read them back from the per-league CSV."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return list(csv.reader(buf))


def one_line(rows, fmt):
    """test.py intoOneLine: 1 game row + 10 player rows -> one row. rows[0] is the header."""
    header = rows[0]
    game_idx, player_idx = set(fmt.game), set(fmt.player)
    game_labels = [v for i, v in enumerate(header) if i in game_idx]
    player_labels = [v for i, v in enumerate(header) if i in player_idx]
    out, game_rows = [], []
    for count, row in enumerate(rows[1:], start=1):
        if (count - 1) % 11 == 0:
            out.append([item for i, item in enumerate(row) if i in game_idx])
            game_rows.append(row)
        else:
            out[-1].extend(item for i, item in enumerate(row) if i in player_idx)
    return game_labels + player_labels * 10, out, game_rows


def fix_winner_and_format(labels, rows, fmt):
    """test.py fix_winner (winner -> -1 blue / 1 red) then format (TO_FIX columns -> numbers)."""
    i1, i2, iw = labels.index("team1_blue"), labels.index("team2_red"), labels.index("winner")
    to_fix = [(i, fmt.TO_FIX.index(lab)) for i, lab in enumerate(labels) if lab in fmt.TO_FIX]
    for r, row in enumerate(rows):
        winner = row[iw]
        if winner == row[i1]:
            row[iw] = -1
        elif winner == row[i2]:
            row[iw] = 1
        else:
            print(f"winner={winner}, team1={row[i1]}, team2={row[i2]} on row {r}")
            print("Winner left empty? Putting a -1")
            row[iw] = -1
        for i, k in to_fix:
            row[i] = fmt.format_item(row[i], k)
        rows[r] = [str(v) for v in row]
    return rows


class Columns:
    """Which oneLine columns are one-hot (to_count groups) and which are numbers."""
    def __init__(self, labels, fmt, in_ignore, mid_outputs):
        self.labels = labels
        self.groups = [[p for p, lab in enumerate(labels) if lab in group] for group in fmt.default_to_count]
        in_group = {p for g in self.groups for p in g}
        self.cat = sorted(in_group)                                   # kept as text
        self.num = [p for p in range(len(labels)) if p not in in_group]  # converted with convert()
        self.input_mask = [lab not in in_ignore for lab in labels]
        self.mid = [p for p, lab in enumerate(labels) if lab in in_ignore and lab in mid_outputs]
        self.winner, self.length = labels.index("winner"), labels.index("gamelength_sec")


def compact(rows, cols):
    """Rows of text -> numbers for the numeric columns, text only for one-hot columns.
    Keeps memory low on a first run (tens of thousands of games)."""
    num = np.array([[convert(row[p]) for p in cols.num] for row in rows], np.float32).reshape(len(rows), len(cols.num))
    cat = [[row[p] for p in cols.cat] for row in rows]
    return num, cat


def encode(num, cat, cols, registry):
    """The same numbers vectorise + ai.py would give, as a sparse matrix in registry column order."""
    n = num.shape[0]
    blocks = []
    num_inputs = [(j, registry.numeric_id[p]) for j, p in enumerate(cols.num) if cols.input_mask[p]]
    if num_inputs:
        sub = sp.csr_matrix(num[:, [j for j, _ in num_inputs]])
        sub.eliminate_zeros()
        coo = sub.tocoo()
        ids = np.array([fid for _, fid in num_inputs])
        blocks.append((coo.row, ids[coo.col], coo.data))
    rows, idx = [], []
    for k, p in enumerate(cols.cat):
        if not cols.input_mask[p]:
            continue
        m = registry.onehot_id[p]
        for r in range(n):
            v = cat[r][k]
            if v != "":
                fid = m.get(v)
                if fid is None:
                    fid = registry._case_insensitive(p, v)     # as the original vectorise
                if fid is not None:
                    rows.append(r); idx.append(fid)
    blocks.append((np.array(rows, np.int64), np.array(idx, np.int64), np.ones(len(rows), np.float32)))
    r = np.concatenate([b[0] for b in blocks]); c = np.concatenate([b[1] for b in blocks])
    v = np.concatenate([b[2] for b in blocks]).astype(np.float32)
    X = sp.csr_matrix((v, (r, c)), shape=(n, registry.n_features))
    X.sort_indices()
    return X


# --------------------------------------------------------------------- main ----
def run_update(files, data_dir=DEFAULT_DATA_DIR):
    t0 = time.time()
    os.makedirs(os.path.join(data_dir, "batches"), exist_ok=True)
    fmt = load_formatting()
    in_ignore, mid_outputs = ai_columns()
    league_files = set(selected_league_files())
    state = load_state(data_dir)
    reg_path = os.path.join(data_dir, "registry.json")
    registry = FeatureRegistry.load(reg_path) if os.path.exists(reg_path) else None

    print("reading raw files", flush=True)
    combined, hashes = load_raw(files)
    league_c = lsl.find_col(combined, "league", "leaguename")
    gid_c = lsl.find_col(combined, "gameid", "game_id")
    pos_c = lsl.find_col(combined, "position")
    date_c = lsl.find_col(combined, "date", "datetime", "starttime")
    gids = combined[gid_c].astype(str).to_numpy()
    team = (combined[pos_c].astype(str).str.lower() == "team").to_numpy()
    game_date = pd.Series(combined.loc[team, date_c].to_numpy(), index=gids[team]).groupby(level=0).min().to_dict()
    league_upper = combined[league_c].astype(str).apply(lsl.normalize_league).str.upper().to_numpy()

    leagues = [str(l).strip() for l in sorted(combined[league_c].dropna().unique().tolist())]
    leagues = [l for l in leagues if l and lsl.safe_filename(l) + ".csv" in league_files]
    league_warnings(combined, league_c, date_c, team, set(leagues))

    header, cols = None, None
    nums, cats, metas = [], [], []
    candidates_removed, output_gids = set(), set()
    n_changed, n_reemitted, n_gone, replayed = 0, 0, 0, []
    new_hashes, new_history, dropped_hashes = {}, {}, set()
    for league in leagues:
        mask = league_upper == league.upper()
        league_gids = pd.unique(gids[mask])
        hist = state.history.get(league)
        league_gid_set = set(league_gids)
        gone = [g for g in hist.seen if g not in league_gid_set] if hist else []
        changed = [g for g in league_gids if state.game_hash.get(g) != hashes.get(g)]
        if not changed and not gone:
            continue
        ldf = combined[mask]
        keys = [game_key(game_date.get(g), g) for g in changed] + [game_key(hist.seen[g], g) for g in gone]
        earliest = min(keys)
        replay = (hist is None or bool(gone) or any(g in hist.seen for g in changed)
                  or (hist.last_key is not None and earliest < hist.last_key))
        if replay:
            hist_new = LeagueHistory(league)
            ctx = hist_new.advance(ldf)
            if hist is None:
                emit = set(league_gids)
            else:
                emit = {g for g in league_gids if game_key(game_date.get(g), g) >= earliest} | set(changed)
                replayed.append(league)
        else:
            hist_new = hist
            ctx = hist_new.advance(ldf[np.isin(gids[mask], changed)])
            emit = set(changed)
        print(f"  [{league}] {len(changed)} new/changed" + (f", {len(gone)} removed" if gone else "")
              + (f", replaying history, re-emitting {len(emit) - len(changed)} later games" if replay and hist else ""),
              flush=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = run_process_league(ldf[np.isin(gids[mask], list(emit))], league, ctx)
        if buf.getvalue().strip():
            print("    process_league:", buf.getvalue().strip(), flush=True)
        new_history[league] = hist_new
        new_hashes.update({g: hashes.get(g) for g in changed})
        dropped_hashes.update(gone)
        candidates_removed.update(emit)
        candidates_removed.update(gone)
        n_changed += len(changed); n_gone += len(gone); n_reemitted += len(emit) - len(changed)
        if out.empty:
            continue
        rows = to_csv_rows(out)
        if header is None:
            header = rows[0]
        if rows[0] != header or (state.output_columns is not None and rows[0] != state.output_columns):
            raise RuntimeError(
                "process_league's output columns changed (Oracle's Elixir probably added or removed a column). "
                "test.py picks columns by position, so the layout no longer matches. Delete "
                f"{data_dir} and rebuild from scratch, after checking test.py's index lists.")
        labels, ol_rows, game_rows = one_line(rows, fmt)
        del rows
        ol_rows = fix_winner_and_format(labels, ol_rows, fmt)
        if cols is None:
            cols = Columns(labels, fmt, in_ignore, mid_outputs)
        num, cat = compact(ol_rows, cols)
        del ol_rows
        nums.append(num); cats.extend(cat)
        metas.append(pd.DataFrame([[g[header.index(c)] for c in META_COLUMNS] for g in game_rows], columns=META_COLUMNS))
        output_gids.update(metas[-1]["gameid"])

    # saved earlier, but now gone or skipped by process_league
    removed = sorted(g for g in candidates_removed - output_gids if g in state.emitted)
    if not new_hashes and not dropped_hashes:
        print("No new, changed or removed games.")
        return None

    n_rows = sum(len(n) for n in nums)
    if registry is None and not n_rows:
        print("Nothing to save yet (no games have produced rows).")
        return None
    if n_rows:
        if registry is None:
            registry = FeatureRegistry(cols.labels, cols.groups, cols.input_mask)
        elif registry.columns != cols.labels:
            raise RuntimeError("The oneLine columns differ from the saved registry's. Rebuild from scratch.")
        pos_in_cat = {p: k for k, p in enumerate(cols.cat)}
        group_values = [{row[pos_in_cat[p]] for row in cats for p in g} - {""} for g in registry.groups]
        if registry.n_features == 0:
            registry.bootstrap(group_values)
            print(f"  registry created: {registry.n_features:,} input columns")
        else:
            before = registry.n_features
            for gi, names in registry.grow(group_values).items():
                group = "/".join(fmt.default_to_count[gi][:2]) + ("/..." if len(fmt.default_to_count[gi]) > 2 else "")
                shown = ", ".join(names[:10]) + (f" and {len(names) - 10} more" if len(names) > 10 else "")
                print(f"  new names in {group}: {shown}")
            print(f"  input columns: {before:,} -> {registry.n_features:,}")
        num = np.concatenate(nums)
        X = encode(num, cats, cols, registry)
        col_of = {p: j for j, p in enumerate(cols.num)}
        Ymid = num[:, [col_of[p] for p in cols.mid]]
        winner, gamelength = num[:, col_of[cols.winner]], num[:, col_of[cols.length]]
        mid_labels = np.array([cols.labels[p] for p in cols.mid])
        meta = pd.concat(metas, ignore_index=True)
    else:
        X = sp.csr_matrix((0, registry.n_features), dtype=np.float32)
        Ymid = np.zeros((0, 0), np.float32); winner = gamelength = np.zeros(0, np.float32)
        mid_labels = np.array([]); meta = pd.DataFrame(columns=META_COLUMNS)

    # ---- save: batch first, then registry and state (a crash in between only re-emits games next time)
    state.batch_counter += 1
    meta["batch"] = state.batch_counter
    stem = os.path.join(data_dir, "batches", f"batch_{state.batch_counter:05d}")
    np.savez(stem + ".npz", data=X.data, indices=X.indices, indptr=X.indptr,
             n_rows=n_rows, n_features=registry.n_features,
             winner=winner, Ymid=Ymid, gamelength_sec=gamelength, mid_labels=mid_labels)
    meta.to_csv(stem + "_meta.csv", index=False)
    pd.DataFrame({"gameid": removed}).to_csv(stem + "_removed.csv", index=False)
    save_atomic(reg_path, registry.save)
    for g in dropped_hashes:
        state.game_hash.pop(g, None)
    state.game_hash.update(new_hashes)
    state.history.update(new_history)
    state.emitted = (state.emitted - set(removed)) | output_gids
    if header is not None:
        state.output_columns = header
    dump_state(state, data_dir)

    print(f"batch {state.batch_counter}: {n_rows:,} games written ({n_changed:,} new/changed, "
          f"{n_reemitted:,} re-emitted" + (f" after replaying {', '.join(replayed)}" if replayed else "")
          + f"), {len(removed):,} removed, {registry.n_features:,} input columns, {time.time() - t0:.0f}s")
    return stem


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local", nargs="+", metavar="CSV", help="Oracle's Elixir CSVs (default: yearly CSVs in the repo root)")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    args = ap.parse_args()
    run_update(find_raw_files(args.local), args.data_dir)


if __name__ == "__main__":
    main()
