#!/bin/bash
# Rebuild improved/data/games.csv from Oracle's Elixir and retrain EVERY model that uses its features,
# in dependency order (e.g. after a change to build_features.py). About 40 minutes on the Mac.
#     bash improved/retrain_all.sh
# Not retrained: the draft-only models (draft_model.py, draft_rolling.py, draft_final.py, draft_soloq.py)
# use only the picks, results and dates, which don't depend on the features; rerun them separately if needed.
# Not affected: the original model (original_time_split.py), which doesn't use games.csv.
# Stops at the first failing step. Log: logs/retrain_all_<date>.log
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
LOG="logs/retrain_all_$(date +%Y-%m-%d_%H%M).log"
run() {
  echo "=== $(date '+%H:%M:%S') $*" | tee -a "$LOG"
  python3 -u "$@" 2>&1 | grep -v "^\[LightGBM\]\|loading 20" >> "$LOG"
}
run improved/build_features.py
run improved/history_state.py
run improved/baselines.py
run improved/gold_chain_oof.py
run improved/train_mlp.py
run improved/train_mlp.py --gold
run improved/train_lgbm.py
run improved/train_lgbm.py --gold
run improved/train_lgbm_nodraft.py
run improved/train_lgbm_draft.py
run improved/train_lgbm_draft.py --rolling
run improved/train_lgbm_rolling.py
run improved/train_lgbm_rolling.py --draft rolling
if [ -f improved/data/draft_soloq_stack.csv ]; then run improved/train_lgbm_rolling.py --draft soloq; fi
run improved/train_final.py lgbm
run improved/train_final.py mlp
run improved/train_final_draft.py
(cd improved && python3 -u compare_all.py >> "../$LOG" 2>&1)
echo "=== $(date '+%H:%M:%S') done" | tee -a "$LOG"
