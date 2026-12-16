# Claims to referee (Mac session, 2026-12-14)

Every claim the Mac session has made to the user, and where the evidence is. For a reviewer: check
each one, and say "holds", "doesn't hold" or "can't tell", with the reason.

Paths are relative to the repo root (`League-of-Legends-AI/`). Data, models and predictions are in
`improved/data/`, `improved/models/<name>/` (each has an `info.json`), `improved/predictions/`.
Training logs are `*.log` in the repo root.

## A. Data and pipeline

1. **Incremental pipeline = original pipeline.** `improved/incremental/` reproduces the user's
   `all.csv` processing. Evidence: `improved/incremental/test_incremental.py` (synthetic data, all
   checks pass) and a real run: 49,551 of 49,590 games identical to the PC's cache apart from the
   patch column; the other 39 are timestamp ties (37 share an exact timestamp with another game in
   their league; 2 LDL games affected through those). Comparison script was in a scratchpad and is gone;
   `improved/incremental/load.py` + `improved/data/original_sparse.npz` can redo it.
2. **Patch bug.** Pandas read "15.10" as 15.1 -> 1501 (same as 15.01). Fixed by reading patch as text
   (`lol_split_by_league.py`, `READ_AS_TEXT`). Effect: 192 patch-15.20 games moved from training to validation.
3. **`build_features.py` refactor changed nothing**: rebuilt `games.csv` identical on all 90,732 games.
4. **Features use only earlier games** (`build_features.py`: read state, then update). *Not independently
   checked beyond reading the code - please check, especially series/h2h/same-day games and the
   `gamelength`/target columns.*

## B. Model comparison (`improved/results_all.md`, made by `improved/compare_all.py`)

Split (`improved/common.py`): train before 2025-07-01, validation 2025 H2, test 2026 (9,966 games).
Original runs (`improved/original_time_split.py`) split by patch instead: test = patch >= 16.00 (5,574 games).

5. LightGBM is best on test log loss (0.6035), MLP 0.6043; tied (bootstrap diff -0.0008, CI [-0.0024, +0.0008]).
6. Both beat logistic regression on all features (0.6063) - real (CIs exclude 0).
7. Gold-chain inputs add nothing (lgbm vs lgbm_gold, mlp vs mlp_gold).
8. The user's original approach (gold chain + Classifier + punish_weakness) scores 0.6701-0.6731,
   worse than Elo alone (0.6319 on the date test set); on the same 5,574 games LightGBM 0.6098 vs 0.6731.
   It overfits: val log loss best around epoch 9-13, 0.83-0.90 by epoch 100.
9. The two punish_weakness bug fixes changed almost nothing (0.6708 -> 0.6701); the patch fix didn't help (0.6731).
   *Runs were on the Mac GPU (MPS), not bit-identical to CPU.*
10. "Epoch picked on test" flattered accuracy by 0.1-0.4 points but made log loss worse.
    *A separate review (`improved/REVIEW_NOTES.md`) already says the wording in `results_all.md`
    overstates this. Please confirm.*
11. Mac retrains match the PC's predictions (`improved/predictions_pc/`) to within 0.0007 log loss
    (corrected 2026-12-15: the largest gap is 0.00066, `lgbm_gold` on test; it was written as 0.0006).
12. Calibration is good enough for betting (section 4 of `results_all.md`: e.g. 75% predicted -> 74% won).

## C. Draft

13. `lgbm_nodraft` (no champion features) is 0.0017 worse than lgbm, CI excludes 0.
14. Draft-only model (`improved/draft_model.py`, ladder in `improved/models/draft_model/ladder.csv`,
    log `draft_model.log`): strength 0.6881 -> + synergy 0.6878 -> + counters 0.6872 -> + triples 0.6871
    test log loss (constant 0.6907). Settings chosen on validation only.
15. Draft model stacked into LightGBM (`improved/train_lgbm_draft.py`, out-of-fold for training games):
    0.6023, vs lgbm 0.6035: diff -0.0012, CI [-0.0029, +0.0005] (not certain); vs nodraft -0.0029 (certain).
16. Draft matters most in lopsided drafts: top fifth of |draft advantage| -> draft favourite wins 56.9%
    vs 51.6% in the most even fifth; the gain in LightGBM is concentrated there.
    *Concern to check: is the out-of-fold stacking really leak-free (folds are random, not by time:
    a training game's draft value can come from a model trained on LATER games)? Same for the gold chain.*
17. Explicit 4-, 5- or 10-champion terms can't work: 90,682 distinct drafts in the 90,732 games used
    (corrected 2026-12-15: 90,685 in 90,735 counted the rows of `draft_picks.csv`, not the games used).

## D. Final models and scoring new games

18. `improved/train_final.py`: `lgbm_final` (243 rounds = validation's best, not scaled) and `mlp_final`
    (3 epochs) refitted on all games to 2026-12-06; no held-out score.
19. `improved/score_outside.py` computes features the same way and reports missing data (tested on a
    doctored copy of real games: caught every planted problem).

## E. Betting advice given to the user

20. Use LightGBM; `lgbm_nodraft` before the draft, `lgbm_draft` after it.
21. Whether any model beats bookmakers is unknown: needs historical odds, de-vigged, compared on the same games.
22. Models predict single games; series prices need building from per-game probabilities.

## Known mistakes already caught and fixed (for context)

Shell loop that didn't split `train_mlp.py --gold`; a wait loop matching itself; LightGBM + PyTorch
crashing in one process on macOS; a sign flip in `compare_all.py` for the original runs (fixed: the saved
npz is already blue-side); duplicate check counting series instead of games; first draft ladder under-regularised.

## F. Added after the brief was written: rolling draft model

23. `improved/draft_rolling.py`: the draft model (same settings) retrained monthly on all EARLIER pro games
    (walk-forward from 2019; log `draft_rolling.log`). Draft-only test log loss 0.6845 vs frozen 0.6871
    (constant 0.6907). Unseen champion-roles are reported per month (`models/draft_rolling/unseen_champion_roles.csv`).
24. `lgbm_draft_rolling` (`train_lgbm_draft.py --rolling`): test 0.6008, best so far.
    vs lgbm -0.0027 [-0.0042, -0.0012]; vs lgbm_draft -0.0015 [-0.0029, -0.0000].
    *Caveat to check: on validation it is NOT better than lgbm_draft (0.6193 vs 0.6186). Note that the
    LightGBM itself is still trained only to June 2025; only its draft input is refreshed monthly.*
    *Also check: walk-forward draft values for training games come from models trained on fewer, older
    games than the validation/test ones - a train/test mismatch in how good the draft input is.*


## G. Corrections after the second referee report (2026-12-15; see `REFEREE_BRIEF_2.md`, `REFEREE_REPORT_2.md`)

- Claim 14: the ladder's fifth step, "neural", was tried and lost (validation 0.6867, test 0.6878).
- Claim 25: on the 110 Worlds test games, models moved by up to 0.0065 (`mlp_gold`, measured by the referee), not
  ±0.004 (my table left `mlp_gold` out).
- Claim 28: `lgbm_draft_final` has 247 rounds (the retrained `lgbm_draft_rolling`'s best iteration), not 263.
- Claim 29 did not hold: a team name used by two teams resolved silently. `score_game.py` now lists every team
  that uses the name, prefers the one from the game's league, and says which it took.
- Claim 33: the running download did not use the sampled order until 2026-12-15 19:33 (the switch-over script
  could not stop the old processes). Run 1 used 173,084 solo-queue games, not 172,814. "Riot keeps one year" is
  from `--days 365`, not measured.
- Claim 36 / pre-draft odds: the pre-draft returns were a matching bug in `odds/match_odds.py`, not a pricing
  quirk (REFEREE_REPORT_2 R1). Being fixed by the odds session.
- International events: DCGI, WSCI, AC, AmCh and the 2025 LTA cross-conference games are now flagged
  international too (`build_features.py`); everything was retrained.
- `update_daily.sh`: the picks cache now rebuilds itself, the walk-forward draft values are updated
  (`draft_rolling.py --update`), `train_final_draft.py` stops if a game from 2019 on lacks a draft value, and the
  solo-queue steps run only with `--soloq`.
- Claim 29, later change: since `7a5fe5b`, `score_game.py` takes a shared team name only when the game's league
  settles which team is meant, and otherwise refuses the game and asks for the team id (the user's decision).
- Predictions regenerated without `*_v1` copies: the retrain after the international-events fix rewrote
  `predictions/*.csv` (2026-12-15 19:51-19:57) without keeping the old files. Test log loss moved by at most
  0.0002-0.0003 (old scores: `results_all.md` at `8a5626c`), so no comparison is affected.

## H. Margin ratings and betting (2026-12-15/16; checked by the referee, no leakage found)
- Margin ratings (`margin_ratings.py`, `margin_players.py`), measured on the 2026 test set (9,966 games):
  lgbm_draft_rolling_margin_players 0.5887 vs lgbm_draft_rolling 0.6008, -0.0120 [-0.0148, -0.0091];
  lgbm_nodraft_margin_players 0.5944 vs lgbm_nodraft 0.6053, -0.0110. Backtest 2022-26 (`backtest/summary.md`):
  gain every year. Settings tuned on 2025 H2 only; the referee confirmed validation ranks the variants as the
  test does.
- Against Pinnacle (`compare_models.md` section 4, measured): at the close, -0.0007 [-0.0084, +0.0076]; at fresh
  pre-draft prices (20-30 min before) the pre-draft margin model is +0.0062 [-0.0046, +0.0175] (market ahead,
  not clearly); older pre-draft prices flatter models and are shown separately.
- Betting on 2026 at the close (measured, a hypothesis for the forward test, not proven: many rules were tried
  across the reviews): edge > 2%, +6.4% [+0.8%, +11.6%] on 1,747 bets; last-minute closes (after the draft),
  edge > 5%, +9.0% [+2.1%, +16.5%] on 1,100 bets. The referee found all of the profit on blue-side bets
  (+10.1% on 1,261 picked blue bets; red bets -3.3%); the market's mean closing p(blue) is 0.519, blue won 0.554.
- Live use: `margin_live.py` scores new games from the saved ratings (identical to the walk-forward on games
  with nothing new in between, `--check`); the player and lane ratings need the lineup that actually plays.
