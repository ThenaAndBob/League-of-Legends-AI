# Model comparison

Test set: games from 2026 (never used for training or for choosing epochs/settings).
Validation: 2025 H2 (used for early stopping). Training: 2018 to June 2025.

Lower is better for log loss, Brier and ECE (calibration error). Log loss is the main score for probabilities.

| Model | Test log loss | Test Brier | Test accuracy | Test ECE | Val log loss | Games |
|---|---|---|---|---|---|---|
| original_time_split | 0.6708 | 0.2389 | 59.5% | 0.0334 | 0.6565 | 5,574 |
| original_time_split_fixed | 0.6701 | 0.2386 | 59.6% | 0.0274 | 0.6565 | 5,574 |
| baseline_constant | 0.6907 | 0.2488 | 53.6% | 0.0052 | 0.6916 | 9,966 |
| baseline_elo_only | 0.6319 | 0.2210 | 64.1% | 0.0084 | 0.6470 | 9,966 |
| baseline_logreg_all | 0.6063 | 0.2096 | 66.7% | 0.0155 | 0.6229 | 9,966 |
| mlp | 0.6043 | 0.2089 | 66.6% | 0.0177 | 0.6209 | 9,966 |
| mlp_gold | 0.6047 | 0.2090 | 66.6% | 0.0170 | 0.6201 | 9,966 |
| lgbm | 0.6035 | 0.2084 | 67.0% | 0.0166 | 0.6204 | 9,966 |
| lgbm_gold | 0.6037 | 0.2086 | 66.6% | 0.0172 | 0.6204 | 9,966 |

## Same comparison, only the 29 leagues the original pipeline uses

| Model | Test log loss | Test Brier | Test accuracy | Test ECE | Games |
|---|---|---|---|---|---|
| original_time_split | 0.6708 | 0.2389 | 59.5% | 0.0334 | 5,574 |
| original_time_split_fixed | 0.6701 | 0.2386 | 59.6% | 0.0274 | 5,574 |
| baseline_constant | 0.6899 | 0.2484 | 54.2% | 0.0113 | 5,706 |
| baseline_elo_only | 0.6306 | 0.2202 | 64.7% | 0.0105 | 5,706 |
| baseline_logreg_all | 0.6145 | 0.2131 | 66.5% | 0.0189 | 5,706 |
| mlp | 0.6112 | 0.2117 | 66.2% | 0.0183 | 5,706 |
| mlp_gold | 0.6121 | 0.2121 | 66.2% | 0.0135 | 5,706 |
| lgbm | 0.6108 | 0.2115 | 66.5% | 0.0164 | 5,706 |
| lgbm_gold | 0.6112 | 0.2118 | 66.3% | 0.0140 | 5,706 |
| lgbm_nodraft | 0.6124 | 0.2121 | 66.8% | 0.0165 | 5,706 |
| original_time_split (epoch picked on test) | 0.6765 | 0.2417 | 59.6% | 0.0557 | 5,574 |
| original_time_split_fixed (epoch picked on test) | 0.6773 | 0.2421 | 59.9% | 0.0619 | 5,574 |

## What each model is

- **original_time_split**: Your original approach (gold chain + Classifier + punish_weakness loss), retrained on the time split
- **original_time_split_fixed**: Same as above with the two punish_weakness.py bug fixes (real game length, one penalty per game)
- **baseline_constant**: Always predict the blue-side win rate
- **baseline_elo_only**: Logistic regression on team Elo difference + side
- **baseline_logreg_all**: Logistic regression on all new pre-game features
- **mlp**: New MLP: BCE loss, ReLU, centred inputs, side-swap, val early stopping
- **mlp_gold**: New MLP + out-of-fold gold-chain predictions
- **lgbm**: LightGBM on the new features
- **lgbm_gold**: LightGBM + out-of-fold gold-chain predictions

## Calibration on the test set

For games the model put in each probability band: how often blue actually won.

### original_time_split

| Predicted band | Games | Avg predicted | Actual blue win rate |
|---|---|---|---|
| 0.2-0.3 | 232 | 0.283 | 0.302 |
| 0.3-0.4 | 844 | 0.351 | 0.428 |
| 0.4-0.5 | 1,171 | 0.453 | 0.470 |
| 0.5-0.6 | 1,835 | 0.554 | 0.571 |
| 0.6-0.7 | 1,492 | 0.627 | 0.672 |

### original_time_split_fixed

| Predicted band | Games | Avg predicted | Actual blue win rate |
|---|---|---|---|
| 0.2-0.3 | 150 | 0.285 | 0.313 |
| 0.3-0.4 | 853 | 0.350 | 0.416 |
| 0.4-0.5 | 1,191 | 0.453 | 0.462 |
| 0.5-0.6 | 1,774 | 0.554 | 0.571 |
| 0.6-0.7 | 1,606 | 0.632 | 0.663 |

### baseline_constant

| Predicted band | Games | Avg predicted | Actual blue win rate |
|---|---|---|---|
| 0.5-0.6 | 9,966 | 0.530 | 0.536 |

### baseline_elo_only

| Predicted band | Games | Avg predicted | Actual blue win rate |
|---|---|---|---|
| 0.0-0.1 | 18 | 0.070 | 0.167 |
| 0.1-0.2 | 197 | 0.160 | 0.203 |
| 0.2-0.3 | 560 | 0.257 | 0.221 |
| 0.3-0.4 | 1,212 | 0.355 | 0.339 |
| 0.4-0.5 | 1,968 | 0.454 | 0.444 |
| 0.5-0.6 | 2,362 | 0.549 | 0.551 |
| 0.6-0.7 | 1,990 | 0.646 | 0.646 |
| 0.7-0.8 | 1,150 | 0.743 | 0.752 |
| 0.8-0.9 | 453 | 0.840 | 0.839 |
| 0.9-1.0 | 56 | 0.924 | 0.946 |

### baseline_logreg_all

| Predicted band | Games | Avg predicted | Actual blue win rate |
|---|---|---|---|
| 0.0-0.1 | 82 | 0.071 | 0.146 |
| 0.1-0.2 | 433 | 0.158 | 0.155 |
| 0.2-0.3 | 765 | 0.252 | 0.226 |
| 0.3-0.4 | 1,129 | 0.352 | 0.362 |
| 0.4-0.5 | 1,593 | 0.451 | 0.430 |
| 0.5-0.6 | 1,769 | 0.550 | 0.546 |
| 0.6-0.7 | 1,776 | 0.650 | 0.628 |
| 0.7-0.8 | 1,345 | 0.747 | 0.729 |
| 0.8-0.9 | 835 | 0.847 | 0.854 |
| 0.9-1.0 | 239 | 0.927 | 0.908 |

### mlp

| Predicted band | Games | Avg predicted | Actual blue win rate |
|---|---|---|---|
| 0.0-0.1 | 85 | 0.072 | 0.129 |
| 0.1-0.2 | 412 | 0.157 | 0.136 |
| 0.2-0.3 | 712 | 0.253 | 0.221 |
| 0.3-0.4 | 1,101 | 0.353 | 0.353 |
| 0.4-0.5 | 1,584 | 0.453 | 0.432 |
| 0.5-0.6 | 1,805 | 0.551 | 0.538 |
| 0.6-0.7 | 1,767 | 0.649 | 0.620 |
| 0.7-0.8 | 1,394 | 0.747 | 0.728 |
| 0.8-0.9 | 869 | 0.848 | 0.852 |
| 0.9-1.0 | 237 | 0.929 | 0.920 |

### mlp_gold

| Predicted band | Games | Avg predicted | Actual blue win rate |
|---|---|---|---|
| 0.0-0.1 | 69 | 0.072 | 0.130 |
| 0.1-0.2 | 366 | 0.159 | 0.134 |
| 0.2-0.3 | 670 | 0.253 | 0.209 |
| 0.3-0.4 | 1,121 | 0.354 | 0.344 |
| 0.4-0.5 | 1,710 | 0.454 | 0.430 |
| 0.5-0.6 | 1,898 | 0.552 | 0.531 |
| 0.6-0.7 | 1,916 | 0.649 | 0.641 |
| 0.7-0.8 | 1,304 | 0.745 | 0.748 |
| 0.8-0.9 | 718 | 0.845 | 0.870 |
| 0.9-1.0 | 194 | 0.928 | 0.923 |

### lgbm

| Predicted band | Games | Avg predicted | Actual blue win rate |
|---|---|---|---|
| 0.0-0.1 | 52 | 0.087 | 0.135 |
| 0.1-0.2 | 492 | 0.154 | 0.144 |
| 0.2-0.3 | 684 | 0.251 | 0.234 |
| 0.3-0.4 | 1,112 | 0.355 | 0.342 |
| 0.4-0.5 | 1,557 | 0.453 | 0.425 |
| 0.5-0.6 | 1,856 | 0.551 | 0.533 |
| 0.6-0.7 | 1,769 | 0.650 | 0.646 |
| 0.7-0.8 | 1,469 | 0.746 | 0.728 |
| 0.8-0.9 | 848 | 0.848 | 0.874 |
| 0.9-1.0 | 127 | 0.912 | 0.898 |

### lgbm_gold

| Predicted band | Games | Avg predicted | Actual blue win rate |
|---|---|---|---|
| 0.0-0.1 | 127 | 0.083 | 0.102 |
| 0.1-0.2 | 439 | 0.152 | 0.178 |
| 0.2-0.3 | 707 | 0.253 | 0.216 |
| 0.3-0.4 | 938 | 0.355 | 0.344 |
| 0.4-0.5 | 1,704 | 0.454 | 0.434 |
| 0.5-0.6 | 1,881 | 0.547 | 0.532 |
| 0.6-0.7 | 1,649 | 0.649 | 0.629 |
| 0.7-0.8 | 1,461 | 0.746 | 0.738 |
| 0.8-0.9 | 814 | 0.852 | 0.840 |
| 0.9-1.0 | 246 | 0.916 | 0.939 |
