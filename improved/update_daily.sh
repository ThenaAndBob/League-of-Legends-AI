#!/bin/bash
# Bring everything up to date for scoring new games, in the right order. Run from anywhere:
#     bash improved/update_daily.sh                       pro games only (steps 2-6)
#     bash improved/update_daily.sh --soloq               also the solo-queue download, draft model and
#                                                         lgbm_soloq_final (off by default: solo queue tested
#                                                         no better, 2026-12-15)
#     bash improved/update_daily.sh --soloq --no-fetch    the same without the download
#
# Before running: put the latest Oracle's Elixir CSV(s) in oracle_raw/ (the history only knows what's there).
# Every step logs to logs/update_<date>.log; the script stops at the first step that fails.
#
#  1. with --soloq only: solo queue: refresh the top-player lists, collect their new game ids, download new games
#     (only games not already downloaded; the three regions run in parallel)
#  2. pro games: rebuild data/games.csv from Oracle's Elixir    (build_features.py, ~15 min)
#  3. the saved history for score_game.py                       (history_state.py)
#  4. draft model on all pro games                              (draft_final.py; its picks cache rebuilds
#                                                                itself when the raw files are newer)
#  5. walk-forward draft values for the newest month(s)         (draft_rolling.py --update)
#     with --soloq: solo-queue + pro draft model on all games   (draft_soloq.py --final)
#  5c. margin ratings up to the latest game, settings kept      (margin_ratings.py --fixed, margin_players.py
#      --fixed; also save the ratings score_game.py reads for new games)
#  6. final LightGBMs                                           (train_final.py lgbm, train_final_draft.py,
#                                                                train_final_margin.py)
#     train_final_draft.py stops if a game from 2019 on has no draft value (stale walk-forward file)
#
# Steps 2 and 6 keep the settings the evaluation chose; they don't re-evaluate anything. Re-run the
# walk-forward evaluations (draft_rolling.py, draft_soloq.py, train_lgbm_rolling.py, backtest.py, compare_models.py)
# now and then (monthly, say) to check the models are still as good as their test scores say.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
LOG="logs/update_$(date +%Y-%m-%d_%H%M).log"
step() { echo "=== $(date '+%H:%M:%S') $*" | tee -a "$LOG"; }

NOFETCH=0; SOLOQ=0
for a in "$@"; do
  case "$a" in
    --no-fetch) NOFETCH=1 ;;
    --soloq) SOLOQ=1 ;;
    *) echo "unknown option $a"; exit 1 ;;
  esac
done

if [ "$NOFETCH" = 0 ] && [ "$SOLOQ" = 1 ]; then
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
step "5. walk-forward draft values for the newest month(s)"
python3 -u improved/draft_rolling.py --update 2>&1 | tee -a "$LOG"
SQ_ARG=""
if [ "$SOLOQ" = 1 ]; then
  if [ -f improved/models/draft_soloq/info.json ]; then
    step "5b. solo-queue + pro draft model on all games"
    python3 -u improved/draft_soloq.py --final 2>&1 | grep -v "every champion-role" | tee -a "$LOG"
    SQ_ARG="--soloq"
    echo "   note: lgbm_soloq_final uses data/draft_soloq_stack.csv, which only a full draft_soloq.py run refreshes" | tee -a "$LOG"
  else
    step "5b. --soloq: run the full improved/draft_soloq.py once first (it chooses the settings)"; exit 1
  fi
fi
step "5c. margin ratings (team and player-following), settings kept"
python3 -u improved/margin_ratings.py --fixed 2>&1 | grep -vE "^\s+margin_|one-feature" | tee -a "$LOG"
python3 -u improved/margin_players.py --fixed 2>&1 | tee -a "$LOG"
step "6. final LightGBMs"
python3 -u improved/train_final.py lgbm 2>&1 | grep -v "^\[LightGBM\]" | tee -a "$LOG"
python3 -u improved/train_final_draft.py $SQ_ARG 2>&1 | grep -v "^\[LightGBM\]" | tee -a "$LOG"
python3 -u improved/train_final_margin.py 2>&1 | grep -v "^\[LightGBM\]" | tee -a "$LOG"
step "done. Score games with: python3 improved/score_game.py --manual FILE  or  --live [--watch 20]"
