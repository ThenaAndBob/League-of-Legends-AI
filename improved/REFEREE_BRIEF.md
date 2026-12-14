# Referee brief

You are an independent referee for a League of Legends win-probability project, which the owner wants
to use to look for edges in betting markets. Another Claude session built and evaluated the models.
Your job is to check its work, not to extend it.

Repo: `League-of-Legends-AI/` (branch `improvements`). Start with `improved/CLAIMS_FOR_REVIEW.md`
(every claim, with where its evidence is), then `improved/HANDOFF.md`, `improved/results_all.md` and
`improved/REVIEW_NOTES.md` (an earlier, partial review).

## Rules

- Read and check. Don't edit any existing file, don't commit, don't retrain the big models.
- Small checks of your own are welcome (short scripts in a temp folder, reading the saved predictions,
  re-running the bootstrap). Keep anything CPU-heavy short and say how long it took.
- If something is missing or doesn't run, say so; don't work around it silently.
- Never present an estimate as measured.

## What to check

1. **Leakage.** Do `improved/build_features.py`'s features use only earlier games (incl. same-day,
   series and head-to-head features)? Are the out-of-fold stacks (`improved/gold_chain_oof.py`,
   `improved/draft_model.py`) leak-free, given their folds are random rather than by time? Does anything
   from validation/test reach training?
2. **Evaluation.** The date split in `improved/common.py`; that settings/epochs were chosen on validation
   only; `improved/compare_all.py` (bootstrap, the original runs' side convention, matching by gameid).
3. **Each claim** in `improved/CLAIMS_FOR_REVIEW.md`: holds / doesn't hold / can't tell, with the reason.
4. **Betting.** Are these probabilities usable for finding edges? What is missing or risky (odds data,
   margin, series pricing, when draft information is known, league coverage, calibration drift)?

## Output

Write one file, `improved/REFEREE_REPORT.md`: most serious problems first, each with evidence
(file:line or a number you computed), then the claim-by-claim table, then a short verdict on what the
owner can and can't rely on. Then stop.
