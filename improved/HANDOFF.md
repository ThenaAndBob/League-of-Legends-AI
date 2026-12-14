# Handoff: finishing the model comparison on the Mac

Written 2026-12-13 by Claude (Windows PC session) for a Claude Code session on the Mac.
Read this first, then `improved/results.md`.

## How the user wants you to work

- When they ask a question, answer that question directly, even if it sounds rhetorical or annoyed. Then do anything it implies.
- Don't change their existing code without asking. Improvements go in **new files** under `improved/` so old and new can be compared.
- Say what you're doing while long jobs run. Background jobs cost nothing while you wait, and they asked about that.
- Never present an estimate (time, accuracy) as measured.

## What's been done (all on branch `improvements`)

1. **Windows fixes** to their code (paths and `open()` calls): `test.py` `get_file_name` now uses `os.path.basename`; every CSV `open()` has `newline=""` and `encoding="utf-8"`; the hard-coded `/Users/gig/...` path in `lolesportsdata/get_live_games.py` is now repo-relative. All of this still works on the Mac.
2. **Two bugs fixed in `punish_weakness.py`** (each change has a `BUG FIX (2026-12-13)` comment):
   - Game length was read from `X[:, 1610]`, which is `team1_last5` (values -5..5), because `get_mapping` gives CSV positions and `X` has the ignored columns removed. Now read from the CSV, in tens of minutes (`GAME_LENGTH_UNIT_SECONDS = 600`, so the `- 3` means 30 min). That unit is an assumption; the user may change it.
   - A (batch,) vs (batch, 1) broadcast made the penalty (and the test loss) a (batch, batch) grid. Fixed with `unsqueeze(1)` / `squeeze(1)`.
3. **New pipeline in `improved/`** (the user asked for all of these):
   - `build_features.py`: one row per game from the raw Oracle's Elixir CSVs, pre-game features only, history kept across leagues: team Elo, player Elo, roster continuity, form, head-to-head, shrunk champion/patch win rates. Mid-game diffs are stored as targets.
   - `common.py`: time split (train < 2025-07-01, validation 2025 H2, test 2026), side-swap augmentation, symmetric prediction, scaler, metrics (log loss, Brier, accuracy, ECE, calibration).
   - `baselines.py`, `gold_chain_oof.py` (out-of-fold stacking), `train_mlp.py` (`--gold`), `train_lgbm.py` (`--gold`), `compare.py`.
   - `original_time_split.py`: **their original model** (gold chain + `Classifier` + `punish_weakness` loss, their classes imported unchanged) retrained on the time split. Inputs are held **sparse**: 51,080 of the 54,442 input columns are player-name one-hots, so dense tensors need more than 32 GB. Scaling is divide-by-std only, so the maths is identical. By default it reproduces the old buggy loss on purpose; `FIXED=1` applies the two bug fixes.
4. Results so far: `improved/results.md`. New models reach about 0.603–0.606 test log loss and 66.6–67.1% accuracy on 2026; LightGBM is best by a hair. The gold chain adds nothing.

## What's left (this is your job)

The original pipeline's own processing (`ai.py` building `tensors/all_*`) **runs out of memory** at 32 GB because of the dense one-hot columns. Don't try to rerun it; `original_time_split.py` replaces it, using the cache below.

1. Train the original model on the time split, as it behaved before the fixes. Probably a few hours on CPU; not timed.
   ```bash
   cd League-of-Legends-AI
   python3 improved/original_time_split.py 2>&1 | tee original_time_split.log
   ```
2. Same with the bug fixes:
   ```bash
   FIXED=1 python3 improved/original_time_split.py 2>&1 | tee original_time_split_fixed.log
   ```
   Run 1 and 2 one after the other, not together. They compete for CPU.
3. Build the comparison and report to the user:
   ```bash
   cd improved && python3 compare.py
   ```
   Tell them: test log loss, accuracy and calibration of original vs fixed vs new models (the 29-league table is the like-for-like one); how much picking the epoch on the test set flatters the original (the "(epoch picked on test)" row); and what the bug fixes changed.

`SMOKE=1` (works with `FIXED=1`) runs a tiny version end to end in about a minute, if you change anything.

## Data the Mac needs

It's committed on this branch as `improved/handoff/mac-handoff-data.zip` (72 MB). From the repo root:
```bash
unzip -o improved/handoff/mac-handoff-data.zip
```
That fills in:

| Path | What |
|---|---|
| `improved/data/original_sparse.npz` | cached sparse inputs/targets for `original_time_split.py` (from the 5.6 GB `vectorised/all.csv`) |
| `improved/data/original_game_length.npy` | real `gamelength_sec / 600` per row, for `FIXED=1` |
| `improved/data/games.csv`, `gold_chain_preds.csv` | features and out-of-fold predictions for the new models |
| `improved/predictions/*.csv` | new models' val/test predictions, for `compare.py` |

The raw Oracle's Elixir CSVs are **not** needed for the steps above. Only rerunning `build_features.py` needs them: the 2018–2026 files from the Oracle's Elixir Google Drive folder, in the repo root. Anonymous downloads hit Drive's quota, so the user downloads them while signed in.

## Setup

```bash
pip3 install torch numpy scipy pandas lightgbm scikit-learn
```
LightGBM on macOS may also need `brew install libomp`.

## Don't commit

Anything in `improved/data/`, `improved/predictions/`, `improved/models/`, the CSVs, or logs. Commit only with the user's OK.
The zip is in its own commit ("Add data for the Mac handoff") so it can be dropped later. The repo is public, and the user knows the zip is visible.
