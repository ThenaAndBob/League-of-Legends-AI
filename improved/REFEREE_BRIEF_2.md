# Referee brief 2

You are an independent referee for a League of Legends win-probability project. The owner wants to use
it to look for edges in betting markets. Other Claude sessions built and evaluated the models; your job is
to check their work, not to extend it.

A first referee reviewed commit `234a7d1` on 2026-12-14. Its report is `improved/REFEREE_REPORT.md`
(problems P1–P8, claims 1–24). This review covers **what was added or changed since then**, and whether the
first report's problems were dealt with properly.

Repo: `League-of-Legends-AI/`, branch `improvements`, commit `6fa2b09` plus uncommitted changes (see
"State" below). Read, in this order:

1. `improved/REFEREE_REPORT.md`, the first review;
2. this brief's claims (below);
3. `improved/CLAIMS_FOR_REVIEW.md` section F (claims 23–24) and `improved/results_all.md`, regenerated
   after the Worlds fix.

## Rules

- **Read and check only.** Don't edit any existing file, don't commit, don't retrain the big models.
- **Small checks of your own are welcome:** short scripts in a temporary folder outside the repo, reading
  saved predictions, re-running a bootstrap. Keep anything CPU-heavy short and say how long it took.
- **Things are still running:**
  - The solo-queue download (`improved/soloq/fetch_soloq.py`, three processes, logs
    `soloq_fetch_{kr,euw1,na1}.log`) keeps adding to `improved/soloq/data/`. Don't stop it.
  - A retrain of the solo-queue model may still be running. Its log is the newest `logs/draft_soloq_*.log`;
    wait until it says `done` and `lgbm_soloq_monthly:` before judging claims 33–35.
- **Report problems; don't fix them.** If something is missing or doesn't run, say so. Don't work around it
  silently.
- **Never present an estimate as measured.**
- **The Riot and OddsPapi keys** are in `improved/soloq/.riot_key` and `improved/odds/.oddspapi_key`. Don't
  print or copy them.

## State

- **Committed in `6fa2b09`:** everything below except `improved/odds/` and the latest `draft_soloq.py`
  change.
- **Uncommitted:**
  - `improved/draft_soloq.py`: lower solo-queue weights and patch-distance weighting, claim 34.
  - `improved/odds/`: built by another session, "btw: Current situation check"; still in progress.
- **The first solo-queue run's outputs** are backed up in
  `/private/tmp/claude-501/s/554191774092/scratchpad/soloq_run1/`.

## Claims to check

Numbers are log loss on the 2026 test games (lower is better). They are measured unless marked otherwise.

### G. Responses to the first report

25. **P6, Worlds flag fixed.** `build_features.py` `INTERNATIONAL` now includes `WLDs`; the other
    international leagues' spellings were checked for 2018–2026. Every model that uses the features was
    retrained (`retrain_all.sh`, log `logs/retrain_all_*.log`).
    - Test log loss moved by at most 0.0008 per model, in both directions.
    - On the 110 Worlds test games it moved by up to ±0.004.
    - Before/after predictions: `/private/tmp/claude-501/s/554191774092/scratchpad/predictions_before_worlds_fix/`
      vs `improved/predictions/`.
26. **P8, wording fixed.** `compare_all.py` and `results_all.md` now say that choosing the epoch on test
    raised only accuracy, and made log loss worse.
27. **P2, upcoming games can be priced.**
    - `history_state.py` saves the feature history (`build_features.FeatureState`) to
      `data/history_state.pkl`.
    - `score_game.py` scores games typed into a CSV (`--manual`) or read from the lolesports live feed
      (`--live`, `--watch`).
    - Claim: its features are **exactly** what `build_features.py` gives for the same game. It was checked
      on 78 past games with the history cut just before them: largest difference 2.27e-13. That check's
      script is in the scratchpad, not the repo.
    - Claim: the `FeatureState` refactor reproduces `games.csv` exactly, on all 90,732 rows and every column.
28. **Final models for pricing.**
    - `draft_final.py`: draft model on all games.
    - `train_final_draft.py`: `lgbm_nodraft_final` (248 rounds) and `lgbm_draft_final` (263 rounds).
    - Rounds come from the validation best iteration. There is no held-out score.
    - `score_game.py` removes the bookmaker margin by normalising implied probabilities.
29. **Name matching.**
    - `score_game.py` matches teams, players and leagues with `name_aliases.csv`, exact lookup, then
      (team, player) lookup.
    - It warns on names shared by several players, and suggests close matches for unknown names.
    - Claim: it never silently guesses; every unmatched or ambiguous name is reported.
30. **The live feed's silent fallbacks are worked around.** `lolesportsdata/get_live_games.py` defaults
    the split to "Summer", counts an unknown series winner as red, and passes raw champion ids through.
    `score_game.py` reads teams, the series score and the playoff stage itself and reports problems.
    - Tested only on finished Worlds 2026 games. No game was live during testing (off-season).

### H. Monthly refits

31. **`train_lgbm_rolling.py` refits LightGBM every month from 2025-07,** on all earlier games. Rounds are
    taken from the frozen models.
    - `lgbm_monthly`: 0.6036, vs 0.6036 for `lgbm`.
    - `lgbm_draft_monthly`: 0.6008, vs 0.6006 for `lgbm_draft_rolling`.
    - Claim: monthly refits give **no measurable gain** yet.
32. **Model choice (P5)** is still open. The top models are within noise, and `lgbm_draft_rolling` was
    picked on test.

### I. Solo queue

33. **Data.**
    - Source: Riot API, Challenger and Grandmaster players in KR, EUW1 and NA1.
    - The API keeps one year, so the data starts 2025-12-14.
    - `fetch_soloq.py` downloads every game ID once, sampled oldest-first: pass k takes every 10th game,
      offset k, so each pass covers the whole year.
    - `soloq/soloq_data.py` removes duplicates, blanks and unknown champions, converts patches (16.7 →
      16.07), and reports everything it removes or changes.
    - At first training: 172,814 games. They are heavily skewed to recent months: 1,388 in Dec 2025 vs
      22–29k a month in Sep–Nov 2026.
    - Claims: no game is fetched twice; the ID ordering puts other servers' IDs last.
34. **Model (`draft_soloq.py`).**
    - A draft-only model on pro plus solo-queue games, scored on pro games, walk-forward by month.
    - Each champion-role gets a shared strength, a per-patch adjustment and a pro-only adjustment, with
      separate blue-side terms for pro and solo queue.
    - Validation months were moved to 2026-05..07 and the test to 2026-08 onwards, because there was never
      enough solo-queue data before 2026-01. That change was made **before** any training, based on data
      counts only.
    - **Run 1:** solo-queue weight from {0.1, 0.3, 1.0}; 0.1 was chosen.
      - Test (3,141 pro games): joint 0.6848 vs pro-only rolling 0.6847, paired difference +0.0000
        [−0.0019, +0.0021].
      - Validation: −0.0004 [−0.0019, +0.0012].
      - Solo queue alone: 0.6873, vs 0.6891 for the months' own blue rate.
    - **Run 2** (uncommitted, may still be running):
      - Solo-queue weight from {0.01, 0.03, 0.1}.
      - New patch decay from {0.1, 0.3, 1.0}: a solo-queue game's weight × decay^(patches between its
        patch and the patches of the month's pro games).
      - **These changes were chosen after seeing run 1's test result,** at the owner's request, so run 2's
        test score is partly test-set reuse. Judge how much that matters.
      - Check that the target patches (the patches of the pro games being scored) can't leak results:
        `patch_factor` and `run_months`.
35. **Stack:** `train_lgbm_rolling.py --draft soloq` gives `lgbm_soloq_monthly`.
    - Run 1: 0.6007 vs `lgbm_draft_monthly` 0.6008, difference −0.0000 [−0.0008, +0.0008].
    - Before 2025-12 the solo-queue stack value is the pro-only joint model.
    - Claim: solo queue adds nothing measurable so far.

### J. Odds (another session's work, in progress, uncommitted)

36. **`improved/odds/`** has Pinnacle per-game odds from OddsPapi: `oddspapi_history.py`, `match_odds.py`
    and `evaluate_odds.py`. Results are in `results_vs_market.md`.
    - Prices older than 10 minutes before the game are dropped.
    - **After the draft:** `lgbm_draft_rolling` vs the closing price, 2,695 games: +0.007 worse than the
      market [−0.002, +0.016]. It is better in the major leagues and worse in the others. Flat-stake ROI
      +5.7% [−0.2%, +11.3%].
    - **Before the draft:** returns of +17–34%, including Elo alone. The other session attributes these to
      long-shot underdogs (odds ≥ 3.0) and calls it a pricing quirk, unusable.
    - Check:
      - the matching of games to odds and the blue/red orientation;
      - the margin removal;
      - whether "pre-draft" prices are really from before the draft and after sides are known;
      - whether the betting rules or thresholds were tuned on the same games they are scored on.

## What else to check

- **Leakage in the new code:** `FeatureState` and `score_game.py` (the dummy result of a scored game must
  never enter the history), the monthly refits (training strictly before each month), the solo-queue
  walk-forward (solo-queue games strictly before each month), and the patch weighting.
- **Silent failures.** The owner's standing rule is that nothing may fail or fall back silently. List any
  place in the new code that does, especially `score_game.py`, `soloq_data.py`, `fetch_soloq.py` and
  `match_odds.py`.
- **Betting readiness.** Given the odds results, what can the owner rely on today, and what is the
  shortest honest path to a real test? The first report suggested scoring games played after the model
  was frozen, against prices recorded at the time.
- **Operations:** `update_daily.sh` and `retrain_all.sh`. Do they run the steps in the right order?
  Would a failed step stop the chain, or carry on with stale files?

## Output

Write one file, `improved/REFEREE_REPORT_2.md`:

1. the most serious problems first, each with evidence (file:line or a number you computed);
2. a table for claims 25–36: holds / doesn't hold / can't tell, with the reason;
3. which of the first report's P1–P8 are now resolved, partly resolved or still open;
4. a short verdict on what the owner can and can't rely on.

Then stop.
