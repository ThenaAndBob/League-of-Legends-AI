#!/bin/bash
# Bring everything up to date for scoring new games, in the right order. Run from anywhere:
#     bash improved/update_daily.sh             all steps
#     bash improved/update_daily.sh --no-fetch  skip the solo-queue download (e.g. while a long fetch runs)
#
# Before running: put the latest Oracle's Elixir CSV(s) in oracle_raw/ (the history only knows what's there).
# Every step logs to logs/update_<date>.log; the script stops at the first step that fails.
#
#  1. solo queue: refresh the top-player lists, collect their new game ids, download new games
#     (only games not already downloaded; the three regions run in parallel)
#  2. pro games: rebuild data/games.csv from Oracle's Elixir    (build_features.py, ~15 min)
#  3. the saved history for score_game.py                       (history_state.py)
#  4. draft model on all pro games                              (draft_final.py)
#  5. solo-queue + pro draft model on all games                 (draft_soloq.py --final; skipped until the
#                                                                full draft_soloq.py has chosen its settings)
#  6. final LightGBMs                                           (train_final.py lgbm, train_final_draft.py)
#
# Steps 2 and 6 keep the settings the evaluation chose; they don't re-evaluate anything. Re-run the
# walk-forward evaluations (draft_rolling.py, draft_soloq.py, train_lgbm_rolling.py, compare_all.py)
# now and then (monthly, say) to check the models are still as good as their test scores say.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
LOG="logs/update_$(date +%Y-%m-%d_%H%M).log"
step() { echo "=== $(date '+%H:%M:%S') $*" | tee -a "$LOG"; }

if [ "${1:-}" != "--no-fetch" ]; then
  if pgrep -f "fetch_soloq.py" > /dev/null; then
    step "1. solo queue: a fetch is already running; skipped (rerun with --no-fetch to silence this)"
  else
    step "1. solo queue: players, new game ids, new games (kr, euw1, na1 in parallel)"
    pids=()
    for r in kr euw1 na1; do
      python3 -u improved/soloq/fetch_soloq.py all --regions "$r" --days 30 >> "logs/soloq_$r.log" 2>&1 &
      pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p"; done
    python3 improved/soloq/soloq_data.py 2>&1 | tail -20 | tee -a "$LOG"
  fi
fi

step "2. pro games: rebuilding data/games.csv"
python3 -u improved/build_features.py 2>&1 | grep -v "loading 20" | tee -a "$LOG"
step "3. saved history for score_game.py"
python3 -u improved/history_state.py 2>&1 | grep -v "loading 20" | tee -a "$LOG"
step "4. draft model on all pro games"
python3 -u improved/draft_final.py 2>&1 | tee -a "$LOG"
if [ -f improved/models/draft_soloq/info.json ]; then
  step "5. solo-queue + pro draft model on all games"
  python3 -u improved/draft_soloq.py --final 2>&1 | tail -5 | tee -a "$LOG"
else
  step "5. skipped: run the full improved/draft_soloq.py once first (it chooses the settings)"
fi
step "6. final LightGBMs"
python3 -u improved/train_final.py lgbm 2>&1 | grep -v "^\[LightGBM\]" | tee -a "$LOG"
python3 -u improved/train_final_draft.py 2>&1 | grep -v "^\[LightGBM\]" | tee -a "$LOG"
step "done. Score games with: python3 improved/score_game.py --manual FILE  or  --live [--watch 20]"
