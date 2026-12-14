# Referee report

This is an independent check of the work listed in `improved/CLAIMS_FOR_REVIEW.md`, for the owner, who wants to use
these probabilities to look for edges in betting markets. It was written on 2026-12-14 by a separate Claude session,
following `improved/REFEREE_BRIEF.md`.

- **Read-only.** I changed no existing file, committed nothing and retrained nothing. My check scripts ran from a
  temporary folder outside the repo and wrote nothing into it. They used about 4.5 minutes of CPU in total (timings in
  the appendix).
- **State reviewed:** branch `improvements`, commit `234a7d1`, plus the uncommitted working tree. The reviewed files had
  the same SHA-256 at the start and at the end of my checks (appendix).
- **Not covered:** another session was still working during the review: `improved/draft_soloq.py` and `improved/soloq/`
  changed at 20:56–20:58. That solo-queue work is not part of this report.

**In short:** I found no leakage, and every number I re-ran reproduced. The test scores are honest for what they
measure: how well the frozen models predict 2026 results. That is not what the owner needs.

- Nothing compares the models with bookmaker prices.
- Nothing can price a game that hasn't been played yet.
- The models are weakest in the major leagues.
- Their single-game probabilities are uncertain by a few points, about the size of the edges one would look for.

---

## 1. Problems, most serious first

### P1. No edge has been measured, and the repo has nothing to measure one with

The test compares probabilities with results, not with prices. A model with good log loss can still lose money if the
market's prices are better. The repo has no odds data:

- no file with "odds" or "bet" in its name;
- no mention of odds (other than log-odds), bookmakers or margin in `improved/`, apart from claim 21 itself.

Claim 21 is correct. Claim 20 ("use LightGBM; `lgbm_nodraft` before the draft, `lgbm_draft` after it") ranks test
scores. It is not evidence that betting with these models would pay.

### P2. Nothing can price an upcoming game, and the recommended models have no runnable version

- **Only finished games can be scored.** `score_outside.py` needs a `result` column (`score_outside.py:38`; it stops at
  `:60-62` without one). `assemble_games` then drops every game whose result isn't 0/1 (`build_features.py:92-93`), so
  an unplayed game is skipped. This is a backtesting tool, not a pricing tool.
- **The refitted models need the draft.** Only `lgbm_final` and `mlp_final` were refitted on all games. Both are
  trained on every input, champion features included (`train_final.py:63` and `:90`), so both need the finished draft.
  They are also `score_outside.py`'s default models (`:185`).
- **The recommended models can't be run on new games.**
  - `lgbm_draft` and `lgbm_draft_rolling` need a `draft_t1` input that no scoring path computes.
    `score_outside.py:154-155` would stop on the missing column (read from the code; I didn't run it).
  - `lgbm_nodraft` can be scored, but only the copy trained up to June 2025; there is no refit of it.
- **Measured:** pricing before the draft with the post-draft `lgbm`, champions shown as unknown (as `score_outside.py`
  would show them), gives a test log loss of 0.6058. `lgbm_nodraft` gives 0.6052. So that mistake would be cheap, but
  it is still not the setup the advice describes.
- **No series prices.** Nothing turns per-game probabilities into series prices (claim 22).

### P3. Calibration is good on average, but the blue-side bias moves by up to about 3 points, the size of a typical edge

On all 9,966 test games, each `lgbm` confidence band is within 1.5 points of the actual win rate. The recalibration
slope is 1.04 ± 0.06, so the model is neither over- nor under-confident overall. But it over-predicts blue, and by a
varying amount:

| Quarter | 2025Q3 | 2025Q4 | 2026Q1 | 2026Q2 | 2026Q3 | 2026Q4 |
|---|---|---|---|---|---|---|
| `lgbm` mean p(blue) − blue win rate, points | −0.6 | +1.6 | +2.7 | +1.2 | +0.1 | +0.5 |
| games | 3,060 | 740 | 2,430 | 3,533 | 3,368 | 635 |

- Each quarter's 95% interval is about ±2 points for the four large quarters and about ±4 points for the two small
  ones.
- In 2026 H1 the model gave blue 54.8% on average; blue won 52.9%.
- The real blue win rate moved between 52.5% and 54.7% from one half-year to the next, 2023–2026.
- A bias toward blue shows up as "edges" on blue that aren't real.
- Each confidence band's own 95% interval is ±1.7–1.9 points, so calibration is only known to about 2 points.
- **results_all.md section 4 covers 5,574 games, not 9,966.** It uses only the games the original runs also scored:
  `compare_all.py:130-132` intersects the game ids and `:152-154` reuses them. Its band counts add up to 5,574, but its
  header says "test set". On all 9,966 games the picture is similar: in `lgbm`'s 70–80% band, 0.747 was predicted and
  0.740 won.

### P4. Weakest in the major leagues

Log loss on the full 2026 test set, computed from the saved predictions:

| Leagues | Games | lgbm | lgbm_draft_rolling | lgbm_nodraft | Elo only | constant |
|---|---|---|---|---|---|---|
| LCK, LPL, LEC, LCS, LCP, CBLOL + MSI, EWC, FST, Worlds | 2,900 | 0.6307 | 0.6288 | 0.6345 | 0.6474 | 0.6881 |
| all other leagues | 7,066 | 0.5924 | 0.5893 | 0.5932 | 0.6255 | 0.6917 |
| all | 9,966 | 0.6035 | 0.6008 | 0.6052 | 0.6319 | 0.6907 |

- The headline 0.6035 is pulled down by minor leagues with lopsided matches: LAS 0.53, LJL 0.55, TCL 0.55, PCS 0.51
  (results_all.md section 3).
- LPL is the hardest of these major leagues (0.650).
- In CBLOL, Elo alone (0.641) beats `lgbm` (0.646).
- The major leagues are the games bookmakers price most carefully. That is general knowledge, not measured here.

### P5. The "best" model was picked on the test set, and the top models are closer together than the noise

- **Picked on test.** `lgbm_draft_rolling` was added after the test results were known (CLAIMS section F).
  - It beats `lgbm_draft` on test by 0.0015, p = 0.046. Resampling whole series, days or weeks gives p = 0.031–0.048.
  - It is not better on validation: 0.6193 vs 0.6186.
  - The p-value is one of 13 comparisons in results_all.md section 2. To keep the overall false-alarm rate at 5%, each
    would need p < 0.05/13 ≈ 0.004.
  - So "best so far" is not established. Its 0.6008 is now also slightly optimistic, because the test set chose it.
- **Single-game noise.** Models of equal quality disagree game by game:
  - `lgbm` vs `mlp`: median gap 2.2 points; 5+ points on 12.8% of games.
  - `lgbm` vs `lgbm_draft_rolling`: 5+ points on 16.3% of games.
  - Retraining the same `lgbm` on the Mac instead of the PC moves single games by up to 2.9 points (95th percentile
    1.2).
  - For the gold-chain variants, retraining moves single games by up to 10 points.
  - So a model-vs-market gap of a few points on one game is weak evidence on its own.
- **A small validation set, used twice.**
  - Validation has 3,800 games. The choices made on it rest on differences of 0.0001–0.002: the draft model's
    settings, picked from 34; LightGBM's rounds; the MLP's epochs, on an almost flat curve (REVIEW_NOTES item 2).
  - For `lgbm_draft` it was used twice. The draft input was tuned on validation, then LightGBM was early-stopped on
    validation. That flatters `lgbm_draft`'s validation score, which matters when reading claim 24.
- **Model type matters little.** Differences between model types are at most 0.003 log loss. Going from Elo alone to all
  the features gains 0.026.

### P6. Worlds is not flagged as international

`build_features.py:32` lists "WLDS", but Oracle's Elixir writes "WLDs". So all 1,104 Worlds games have
`is_international = 0`, and Worlds is treated as a domestic league in the Elo bookkeeping (`league_teams`). The effect on
the scores is probably small, but Worlds is the biggest event of the year.

### P7. Oracle's Elixir data quality: a few training rows see their own result (none found in test)

- **Duplicated games.** Some games are recorded twice, or several times under different team names. Examples:
  - UPL 2022-06-15: two games, each recorded twice.
  - DDH 2023-02-19 and NLC 2021-10-07.
  - ESLOL 2023-10-10/12: the same game four times, with four different blue teams.
- **27 rows**, all in 2021–2023 training data, match another game on the same day in gold, XP and CS difference at 10
  minutes and in gold and XP difference at 15 minutes.
  - A later copy's series, head-to-head, form and Elo features include its twin's result. That is a small leak in
    training, not in test.
- **Test: no duplicates found.** 98.2% of test rows have these stats, and none match. No two test games between the
  same teams start within 10 minutes of each other.
- **Timestamp ties.** 252 games share an exact timestamp and are put in order by game id (`build_features.py:101`). In
  32 of them the same team appears twice in a tie; all are before 2024.
- **Game numbers vs timestamps.** 47 same-day series (135 games, 6 in test) number their games in a different order from
  the timestamps. The features follow the timestamps. In the 6 test games the games are 40+ minutes apart, so the game
  number is the likely error.

### P8. Small errors in the write-ups

- results_all.md says that choosing the epoch on the test set makes the original's score "look better"
  (`compare_all.py:101-102`). Only accuracy rose, by 0.1–0.4 points; log loss got worse by 0.005–0.007.
  REVIEW_NOTES item 1 is right.
- **Claim 11:** the largest gap is 0.00066, not 0.0006.
- **Claim 17:** it counts the 90,735 rows of `draft_picks.csv`. On the 90,732 games actually used there are 90,682
  distinct drafts. The conclusion is the same.
- **Claim 14:** it leaves out the fifth ladder step, "neural". That step was tried and lost (validation 0.6867, test
  0.6878).
- **Claims 1 and 19:** they rely on checks whose scripts or files are gone. I redid claim 1. Claim 19's doctored-file
  test can't be checked.

### What checked out (no problem found)

- **Feature leakage (brief item 1).**
  - `build_features.py` reads every pre-game feature (lines 142–183) before it adds the game's result (197–220). That
    includes same-day series wins and head-to-head (read at 148–152, updated at 218–220).
  - Three tests on the raw 2018–2019 files (35 s):
    - Rebuilt from those two files alone, all 14,859 games are identical to `games.csv`, so nothing from 2020 or later
      reached them.
    - A build cut at 2019-01-01 is identical on all 6,734 games.
    - Flipping one game-2 result changes no feature of that game or of any earlier game, but does change game 3's series
      score, which shows the test can detect a change.
  - The full rebuild of all 90,732 games from `oracle_raw/` with the current code is identical in every feature, label
    and target (3 min 26 s).
  - Targets and game length are never inputs: see `common.py:47-61`, and none appear in the saved LightGBM models'
    feature lists.
- **Out-of-fold stacks.**
  - Neither stack is ever fit on validation or test games. The gold-chain folds use only training games
    (`gold_chain_oof.py:114,123`), and so do the draft folds (`draft_model.py:418-427`). Validation and test values
    come from a model fit on all training games.
  - **Random folds do let information from later games in.** A training game's value can come from a model that saw
    later training games. I measured the effect with two numbers: AUC (0.5 = no information) and the slope of the
    outcome on the value (1 = the value has the right strength).
    - The frozen draft model's out-of-fold values are more informative on 2023–25 training games (AUC 0.571, slope 1.20)
      than on test (AUC 0.548, slope 1.01).
    - That teaches LightGBM to over-trust the draft input, which can only hurt `lgbm_draft` on test, never flatter it.
  - The gold-chain out-of-fold values are no better on training games than on test: R² 0.09–0.21 on training vs
    0.13–0.29 on test, over four targets.
  - The rolling draft model is walk-forward everywhere (`draft_rolling.py:52`). It is about as informative in each
    training period as on test (AUC 0.546–0.563 vs 0.566).
- **Split and selection (brief item 2).**
  - Training is before 2025-07-01, validation is 2025 H2, test is 2026 onwards (`common.py:22-23,40-44`).
  - Within each script, every setting and epoch is chosen on validation or on an inner training holdout. That covers
    LightGBM and MLP early stopping, the draft ladder (`draft_model.py:391-398,412`), the gold chain's 10% holdout, and
    the original runs' epoch, picked by validation log loss.
  - The exception is the choice between models (P5).
- **`compare_all.py`.**
  - The bootstrap reproduces exactly with the same seed. I also resampled whole series (4,625), days (310) or weeks
    (49) instead of single games. That moves the intervals by at most 0.0005 for the ten comparisons among the new
    models, and by at most 0.002 for the three involving Elo alone or the original. No conclusion changes.
  - The original runs' side convention is right. Matched by game id, the patch-fixed run's labels agree with
    `games.csv` on 100% of its 5,574 test and 1,834 validation games. Flipping its probabilities would score 0.7831
    instead of 0.6731. The two earlier runs have the same label arrays in the same order.
  - The new models are matched by game id.

---

## 2. Claim by claim

| # | Claim (short) | Verdict | Reason |
|---|---|---|---|
| 1 | Incremental pipeline = original | Holds | Matched by row content (all inputs except patch, plus winner and mid-game targets): 49,551 of 49,590 rows identical. The other 39 are LDL 29, LCKC 8, LJL 2; 37 of them share an exact timestamp with another game in their league. 1,219 old EU Masters / EU LCS rows are in a different order, so comparing by row position shows false differences. The 2026 test rows are in the same order. `test_incremental.py` passes (7.6 s). |
| 2 | Patch bug, fixed by reading patch as text | Holds | Matched games change patch only from X.10 to X01 and from X.20 to X02 (e.g. 1510 → 1501). Exactly 192 games change split (15.20 moves from training to validation), and the logs agree (training 34,265 → 34,073, validation 1,642 → 1,834). The fix is at `lol_split_by_league.py:63,534`. In the two earlier runs, 714 test games on 16.10 and 16.20 also had wrong patch values; they stayed in test. |
| 3 | `build_features.py` refactor changed nothing | Holds | Full rebuild of all 90,732 games: every feature, label and target identical. The only differences, in the patch text, are 26 games with no patch recorded. |
| 4 | Features use only earlier games | Holds | See the code order and the three tests under "What checked out". A few dozen 2021–23 training rows see a duplicate's result (P7); none were found in test. |
| 5 | LightGBM best (0.6035), tied with MLP | Holds | Reproduced exactly: −0.0008 [−0.0024, +0.0008]. Resampling series, days or weeks gives the same. `lgbm_draft` and `lgbm_draft_rolling` now score better than both. |
| 6 | Both beat logistic regression | Holds for LightGBM, borderline for MLP | LightGBM: −0.0027, p 0.003–0.005 under every resampling. MLP: −0.0020, p 0.005–0.022, which is not significant once the 13 comparisons are allowed for. Both gains are small next to the 0.026 the features add over Elo. |
| 7 | Gold-chain inputs add nothing | Holds | −0.0001 [−0.0015, +0.0013] and −0.0004 [−0.0012, +0.0005], also with clustered resampling. The out-of-fold values are no better on training than on test, so the stacking isn't hiding a gain. |
| 8 | Original approach worse than Elo alone; overfits | Holds | On the same 5,574 games the original scores 0.6731 and Elo alone 0.6294; paired difference +0.0437 [+0.0349, +0.0522]. LightGBM scores 0.6098 on them. The original's best validation epochs are 9, 10 and 13, and its validation log loss at epoch 100 is 0.898, 0.840 and 0.834. The side convention checks out by game id. Each setting is one training run. |
| 9 | Bug fixes changed almost nothing; patch fix didn't help | Holds | Paired on the same games: the bug fixes gain 0.0007 [0.0002, 0.0011]. The patch fix loses 0.0030 [0.0004, 0.0056]. These intervals leave out the noise of retraining (one GPU run each). |
| 10 | Picking the epoch on test flattered accuracy, worsened log loss | Holds | Accuracy rose by 0.1, 0.3 and 0.4 points; log loss rose by 0.0057, 0.0072 and 0.0050. results_all.md's wording overstates the flattering (P8), so REVIEW_NOTES item 1 is right. |
| 11 | Mac retrains match the PC within 0.0006 | Holds (0.00066 at most) | The largest gap is `lgbm_gold` on test (0.60366 vs 0.60432). Single-game probabilities still differ by up to 0.029 (`lgbm`) and 0.10 (gold variants). |
| 12 | Calibration good enough for betting | Partly holds; can't tell | Average calibration on all 9,966 games is good (slope 1.04 ± 0.06). But the blue bias ranges from −0.6 to +2.7 points by quarter, the bands are only known to about ±2 points, and section 4 uses the 5,574-game subset (P3). Whether that is good enough can't be judged without odds. |
| 13 | `lgbm_nodraft` is 0.0017 worse; CI excludes 0 | Holds | [−0.0028, −0.0006], and about the same under every resampling. |
| 14 | Draft-only ladder; settings chosen on validation only | Numbers hold; step gains can't be judged | The numbers match `draft_model.log` and `ladder.csv`, and the level and penalties are chosen by validation log loss. The steps after "strength" add 0.0003, 0.0006 and 0.0001 on test. Per-step predictions weren't saved, so those gains can't be tested, and the validation gaps that chose them (≤ 0.0004 on 3,800 games) are noise-sized. The "neural" step is left out (P8). |
| 15 | Draft model stacked into LightGBM | Holds | Reproduced: −0.0012 [−0.0029, +0.0005] vs `lgbm`; −0.0029 [−0.0048, −0.0010] vs `lgbm_nodraft`. The stacking is leak-free (see "What checked out"). |
| 16 | Draft matters most in lopsided drafts | Holds | The draft favourite won 56.9% (±2.2) in the most lopsided fifth of test games and 51.6% (±2.2) in the most even. `lgbm_draft`'s gain over `lgbm`, from most even to most lopsided: −0.0019, +0.0023, +0.0002, +0.0001, +0.0055. On the leak concern: random folds can only hurt test, as measured under "What checked out". |
| 17 | 4-, 5- or 10-champion terms can't work | Holds | 90,682 distinct drafts in 90,732 games. Also no 5-champion team has 30+ training games, and 4-champion groups with 30+ training games appear in only 0.5% of test teams. |
| 18 | Final models: 243 rounds and 3 epochs, no held-out score | Holds | Logs and `info.json` agree; both were trained on 90,732 games up to 2026-12-06. That they will perform like the test scores is an assumption. Both need the finished draft (P2). |
| 19 | `score_outside.py` reports missing data | Partly holds; its test can't be checked | The reporting code is there (`score_outside.py:58-145`). The doctored test file and its output weren't saved. It can't score unplayed games or the draft-stacked models (P2). |
| 20 | Use `lgbm_nodraft` before the draft, `lgbm_draft` after | Doesn't hold as practical advice | Neither has a refitted copy, `lgbm_draft` can't be scored on new games with the current code, and claim 24 later prefers another model. It is fine as a ranking of test scores. |
| 21 | Beating bookmakers is unknown; needs odds | Holds | There is no odds data in the repo (P1). |
| 22 | Series prices need building from per-game probabilities | Holds | Nothing builds them yet. That needs a rule for who picks side in each game, and a model of how games within a series depend on each other. |
| 23 | Rolling draft-only 0.6845 vs frozen 0.6871 | Holds | Paired difference −0.0025 [−0.0040, −0.0011], and the walk-forward is genuine (`draft_rolling.py:52`). On validation the two are equal (0.6862 vs 0.6863), as expected: a champion the frozen model never saw (in that role) appears in 16.6% of validation games but 31.1% of test games. |
| 24 | `lgbm_draft_rolling` best so far (0.6008) | Numbers hold; "best" doesn't | Reproduced: −0.0027 [−0.0042, −0.0012] vs `lgbm` and −0.0015 [−0.0029, −0.0000] vs `lgbm_draft` (p 0.03–0.05). But it was picked on test, and validation slightly prefers `lgbm_draft`, partly because that model's draft input was tuned on validation (P5). The train/test mismatch caveat turns out small (walk-forward AUC 0.546–0.563 on training periods vs 0.566 on test). |

---

## 3. Verdict

**The owner can rely on:**

- **No leakage.** The 2026 test scores are honest estimates for the evaluated, frozen models, and everything reproduces
  from the saved files and the raw data.
- **The broad picture.**
  - The new features beat Elo alone by 0.026 log loss, and the original approach by about 0.06.
  - LightGBM, MLP and logistic regression differ by at most 0.003.
  - The draft adds a little: 0.002–0.004.
  - The gold chain adds nothing.
- **Average calibration** is good: slope about 1 on all 9,966 test games.

**The owner cannot rely on, yet:**

- **Making money.** Whether any model beats the bookmakers is untested.
- **The "best" model.** That `lgbm_draft_rolling` is best rests on test only, the gap is borderline, and validation
  disagrees.
- **Single-game precision.** Single-game probabilities aren't reliable to within a few points: models of equal quality
  differ by 5+ points on about 1 game in 7, and the bias toward blue reached 2.7 points in one quarter.
- **Live pricing.** Nothing scores an unplayed game. The two recommended models have no refitted copy that can be
  scored. There are no series prices.
- **The headline in the major leagues.** It is 0.631 there, against 0.604 overall.

**Before any real money,** in this order:

1. Get timestamped historical odds for the 2026 games and remove the margin. For `lgbm_nodraft` use prices from before
   the draft; for the draft models, use prices after the draft only where a bookmaker offers them.
2. Compare model and market on the same games: first log loss, then a betting simulation over 2026. Fix the model and
   the staking rules using 2025 data only.
3. Build a scorer for unplayed games. It needs the monthly draft refit and a monthly check of the blue-side bias.
4. Fix the WLDs flag.

---

## Appendix: my checks

The scripts ran from a temporary folder outside the repo; the brief asked for one file. Each row below says enough to
redo the check.

| Check | Inputs | Time |
|---|---|---|
| Recompute results_all.md sections 1–2; bootstrap with series, day and week clusters | `predictions/`, `data/games.csv` | 4 s |
| Calibration on all 9,966 test games, by quarter, half-year and league group | `predictions/` | 1 s |
| Leakage tests: truncation and result flip | `oracle_raw/` 2018–2019, `build_features` functions in memory | 35 s |
| Full rebuild compared with `games.csv` | `oracle_raw/` 2018–2026 | 3 min 26 s |
| Duplicates, timestamp ties, game order within series | `data/games.csv` | 2 s |
| Stacked inputs by period (AUC, slope, R²); claims 16 and 17 | `data/*_preds.csv`, `data/draft_picks.csv` | 2 s |
| `incremental/test_incremental.py` (synthetic data) | temporary folder | 7.6 s |
| Incremental vs cached original data, matched by row content; patch changes | `incremental/data/`, `data/original_sparse.npz` | 2 s |
| Original runs paired; rolling vs frozen draft-only; saved models' inputs; per league | `predictions/`, `models/` | 2 s |
| Disagreement between models; post-draft model with champions unknown | `predictions/`, `models/lgbm/model.txt` | 1.4 s |

The CPU total is about 4.5 minutes, most of it the full rebuild.

SHA-256 of the reviewed files (first 12 hex characters), identical at the start and end of my checks:

- `data/`: `games.csv` d1063056122a, `draft_preds.csv` 8f17237f111e, `draft_rolling_preds.csv` aa6204044790,
  `gold_chain_preds.csv` 0abde6f3bd81
- `predictions/`: `lgbm.csv` c86e21b65a70, `lgbm_draft.csv` 820e7a53565a, `lgbm_draft_rolling.csv` a96ea009df3e,
  `lgbm_nodraft.csv` 9da9877df798, `mlp.csv` 5b52db905d56, `original_time_split_fixed_patchfix.npz` 2cb249a42ab1
- write-ups: `results_all.md` 5aeea5d645ff, `CLAIMS_FOR_REVIEW.md` 156dd6eae74a
- code: `build_features.py` e19983b7e5d5, `common.py` c80800f50813, `compare_all.py` d84d30548e53
