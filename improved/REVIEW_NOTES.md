# Review notes (2026-12-14)

Open points from reviewing the Mac session's work. Nothing has been changed for these yet.

## 1. results_all.md overstates how much "epoch picked on the test set" flattered the original

The text in section 1 says choosing the epoch with the best TEST accuracy makes the original's score
"look better". The numbers show it barely did:

| Run | Test log loss (epoch picked on val) | Test log loss (epoch picked on test) | Accuracy (val) | Accuracy (test) |
|---|---|---|---|---|
| original_time_split | 0.6708 | 0.6765 | 59.5% | 59.6% |
| original_time_split_fixed | 0.6701 | 0.6773 | 59.6% | 59.9% |
| original_time_split_fixed_patchfix | 0.6731 | 0.6781 | 58.5% | 58.9% |

Accuracy rises only 0.1 to 0.4 points, and log loss is WORSE. The wording (in compare_all.py, which
writes results_all.md) should say so.

## 2. mlp_final's epoch count is a weak choice

train_final.py trains mlp_final for exactly 3 epochs, which is models/mlp's best validation epoch.
The validation log loss was almost flat over all 9 epochs (0.6209 to 0.6226; see
models/mlp/history.csv), so "3" is mostly noise. This matters little: on the test set, mlp and lgbm
are tied (paired bootstrap difference -0.0008, 95% interval [-0.0024, +0.0008]).
