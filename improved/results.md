# Model comparison

Test set: games from 2026 (never used for training or for choosing epochs/settings).
Validation: 2025 H2 (used for early stopping). Training: 2018 to June 2025.

Lower is better for log loss, Brier and ECE (calibration error). Log loss is the main score for probabilities.

| Model | Test log loss | Test Brier | Test accuracy | Test ECE | Val log loss | Games |
|---|---|---|---|---|---|---|
| baseline_constant | 0.6907 | 0.2488 | 53.6% | 0.0052 | 0.6916 | 9,966 |
| baseline_elo_only | 0.6319 | 0.2210 | 64.1% | 0.0084 | 0.6470 | 9,966 |
| baseline_logreg_all | 0.6063 | 0.2096 | 66.7% | 0.0155 | 0.6229 | 9,966 |
| mlp | 0.6043 | 0.2089 | 66.6% | 0.0170 | 0.6206 | 9,966 |
| mlp_gold | 0.6047 | 0.2090 | 66.6% | 0.0131 | 0.6202 | 9,966 |
| lgbm | 0.6034 | 0.2084 | 67.1% | 0.0153 | 0.6204 | 9,966 |
| lgbm_gold | 0.6043 | 0.2089 | 66.7% | 0.0130 | 0.6207 | 9,966 |

## Same comparison, only the 29 leagues the original pipeline uses

| Model | Test log loss | Test Brier | Test accuracy | Test ECE | Games |
|---|---|---|---|---|---|
| baseline_constant | 0.6899 | 0.2484 | 54.2% | 0.0113 | 5,706 |
| baseline_elo_only | 0.6306 | 0.2202 | 64.7% | 0.0105 | 5,706 |
| baseline_logreg_all | 0.6145 | 0.2131 | 66.5% | 0.0189 | 5,706 |
| mlp | 0.6111 | 0.2117 | 66.1% | 0.0148 | 5,706 |
| mlp_gold | 0.6117 | 0.2119 | 66.3% | 0.0154 | 5,706 |
| lgbm | 0.6106 | 0.2114 | 66.7% | 0.0162 | 5,706 |
| lgbm_gold | 0.6115 | 0.2119 | 66.3% | 0.0144 | 5,706 |

## What each model is

- **baseline_constant**: Always predict the blue-side win rate
- **baseline_elo_only**: Logistic regression on team Elo difference + side
- **baseline_logreg_all**: Logistic regression on all new pre-game features
- **mlp**: New MLP: BCE loss, ReLU, centred inputs, side-swap, val early stopping
- **mlp_gold**: New MLP + out-of-fold gold-chain predictions
- **lgbm**: LightGBM on the new features
- **lgbm_gold**: LightGBM + out-of-fold gold-chain predictions

## Calibration on the test set

For games the model put in each probability band: how often blue actually won.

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
| 0.0-0.1 | 74 | 0.069 | 0.135 |
| 0.1-0.2 | 412 | 0.157 | 0.141 |
| 0.2-0.3 | 698 | 0.253 | 0.215 |
| 0.3-0.4 | 1,094 | 0.353 | 0.349 |
| 0.4-0.5 | 1,620 | 0.454 | 0.432 |
| 0.5-0.6 | 1,844 | 0.551 | 0.536 |
| 0.6-0.7 | 1,771 | 0.649 | 0.626 |
| 0.7-0.8 | 1,381 | 0.747 | 0.731 |
| 0.8-0.9 | 845 | 0.847 | 0.851 |
| 0.9-1.0 | 227 | 0.928 | 0.925 |

### mlp_gold

| Predicted band | Games | Avg predicted | Actual blue win rate |
|---|---|---|---|
| 0.0-0.1 | 82 | 0.074 | 0.122 |
| 0.1-0.2 | 384 | 0.158 | 0.135 |
| 0.2-0.3 | 720 | 0.254 | 0.210 |
| 0.3-0.4 | 1,139 | 0.355 | 0.356 |
| 0.4-0.5 | 1,659 | 0.452 | 0.438 |
| 0.5-0.6 | 1,845 | 0.552 | 0.531 |
| 0.6-0.7 | 1,863 | 0.649 | 0.645 |
| 0.7-0.8 | 1,314 | 0.745 | 0.742 |
| 0.8-0.9 | 759 | 0.846 | 0.858 |
| 0.9-1.0 | 201 | 0.930 | 0.920 |

### lgbm

| Predicted band | Games | Avg predicted | Actual blue win rate |
|---|---|---|---|
| 0.0-0.1 | 56 | 0.087 | 0.143 |
| 0.1-0.2 | 492 | 0.154 | 0.146 |
| 0.2-0.3 | 690 | 0.252 | 0.228 |
| 0.3-0.4 | 1,092 | 0.355 | 0.347 |
| 0.4-0.5 | 1,566 | 0.452 | 0.421 |
| 0.5-0.6 | 1,849 | 0.550 | 0.537 |
| 0.6-0.7 | 1,772 | 0.650 | 0.647 |
| 0.7-0.8 | 1,468 | 0.745 | 0.730 |
| 0.8-0.9 | 854 | 0.847 | 0.865 |
| 0.9-1.0 | 127 | 0.912 | 0.898 |

### lgbm_gold

| Predicted band | Games | Avg predicted | Actual blue win rate |
|---|---|---|---|
| 0.0-0.1 | 98 | 0.087 | 0.112 |
| 0.1-0.2 | 447 | 0.153 | 0.161 |
| 0.2-0.3 | 755 | 0.254 | 0.223 |
| 0.3-0.4 | 963 | 0.354 | 0.351 |
| 0.4-0.5 | 1,658 | 0.452 | 0.432 |
| 0.5-0.6 | 1,901 | 0.548 | 0.542 |
| 0.6-0.7 | 1,692 | 0.649 | 0.630 |
| 0.7-0.8 | 1,435 | 0.743 | 0.734 |
| 0.8-0.9 | 824 | 0.851 | 0.852 |
| 0.9-1.0 | 193 | 0.912 | 0.938 |
