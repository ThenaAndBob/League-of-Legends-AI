# All models compared

Log loss is the main score: it measures the probabilities themselves, which is what a bet's value depends on. 0.6931 = always saying 50%. Lower is better for log loss, Brier and ECE (calibration error).

## 1. Every model on its test set

| Model | Test log loss | Brier | Accuracy | ECE | Games | Val log loss |
|---|---|---|---|---|---|---|
| lgbm_draft_rolling | 0.6008 | 0.2072 | 67.7% | 0.0167 | 9,966 | 0.6194 |
| lgbm_draft_monthly | 0.6010 | 0.2074 | 67.2% | 0.0102 | 9,966 | 0.6198 |
| lgbm_draft | 0.6013 | 0.2075 | 67.4% | 0.0166 | 9,966 | 0.6184 |
| lgbm_soloq_monthly | 0.6013 | 0.2076 | 67.2% | 0.0105 | 9,966 | 0.6202 |
| lgbm_monthly | 0.6035 | 0.2085 | 66.7% | 0.0109 | 9,966 | 0.6212 |
| lgbm | 0.6035 | 0.2084 | 67.1% | 0.0160 | 9,966 | 0.6205 |
| lgbm_gold | 0.6042 | 0.2088 | 66.7% | 0.0149 | 9,966 | 0.6202 |
| mlp | 0.6043 | 0.2088 | 66.6% | 0.0180 | 9,966 | 0.6207 |
| mlp_gold | 0.6048 | 0.2090 | 66.7% | 0.0164 | 9,966 | 0.6202 |
| lgbm_nodraft | 0.6053 | 0.2092 | 67.0% | 0.0172 | 9,966 | 0.6218 |
| baseline_logreg_all | 0.6063 | 0.2096 | 66.7% | 0.0155 | 9,966 | 0.6229 |
| baseline_elo_only | 0.6319 | 0.2210 | 64.1% | 0.0084 | 9,966 | 0.6470 |
| original_time_split_fixed | 0.6701 | 0.2386 | 59.6% | 0.0274 | 5,574 | 0.6565 |
| original_time_split | 0.6708 | 0.2389 | 59.5% | 0.0334 | 5,574 | 0.6565 |
| original_time_split_fixed_patchfix | 0.6731 | 0.2401 | 58.5% | 0.0312 | 5,574 | 0.6550 |
| baseline_constant | 0.6907 | 0.2488 | 53.6% | 0.0052 | 9,966 | 0.6916 |

### Your original approach: epoch chosen on validation vs on the test set

The original code kept the epoch with the best TEST accuracy. That's choosing with the answers, so it isn't an honest score. In practice it changed little: accuracy (what it picked on) goes up only slightly, and log loss is WORSE, because the epochs with the best test accuracy are later, more overfitted ones. The honest column is the one to compare.

| Run | Test log loss (honest) | Test log loss (epoch picked on test) | Accuracy honest | Accuracy picked on test |
|---|---|---|---|---|
| original_time_split | 0.6708 | 0.6765 | 59.5% | 59.6% |
| original_time_split_fixed | 0.6701 | 0.6773 | 59.6% | 59.9% |
| original_time_split_fixed_patchfix | 0.6731 | 0.6781 | 58.5% | 58.9% |

What each model is:

- **baseline_constant**: always the blue-side win rate
- **baseline_elo_only**: logistic regression on Elo difference + side
- **baseline_logreg_all**: logistic regression on all new features
- **mlp**: new MLP on the new features
- **mlp_gold**: new MLP + out-of-fold gold-chain predictions
- **lgbm**: LightGBM on the new features
- **lgbm_gold**: LightGBM + out-of-fold gold-chain predictions
- **lgbm_nodraft**: LightGBM without champion/draft features (usable before the draft)
- **lgbm_draft**: LightGBM + out-of-fold draft-only model (strength, synergy, counters, triples)
- **lgbm_draft_rolling**: LightGBM + the same draft model retrained monthly on earlier games only (walk-forward)
- **lgbm_monthly**: LightGBM itself retrained monthly on all earlier games (walk-forward); rounds from lgbm
- **lgbm_draft_monthly**: monthly LightGBM + monthly pro-only draft model
- **lgbm_soloq_monthly**: monthly LightGBM + monthly solo-queue + pro draft model
- **original_time_split**: your original approach (gold chain + Classifier + punish_weakness), as written
- **original_time_split_fixed**: same, with the two punish_weakness bugs fixed
- **original_time_split_fixed_patchfix**: same, bugs fixed AND patch numbers fixed (15.10 no longer = 15.01), rebuilt data

## 2. Is the difference real? (paired bootstrap, 5,000 resamples of the test games)

Difference = A minus B in log loss per game (negative = A better). If the 95% interval contains 0, the test set can't tell the two apart.

| A | B | Games | Difference | 95% interval | p |
|---|---|---|---|---|---|
| lgbm | mlp | 9,966 | -0.0008 | [-0.0024, +0.0008] | 0.341 |
| lgbm | baseline_logreg_all | 9,966 | -0.0028 | [-0.0045, -0.0010] | 0.002 |
| mlp | baseline_logreg_all | 9,966 | -0.0020 | [-0.0034, -0.0005] | 0.006 |
| lgbm_draft | lgbm | 9,966 | -0.0022 | [-0.0036, -0.0007] | 0.002 |
| lgbm_draft_rolling | lgbm | 9,966 | -0.0027 | [-0.0042, -0.0012] | 0.000 |
| lgbm_draft_rolling | lgbm_draft | 9,966 | -0.0006 | [-0.0018, +0.0007] | 0.370 |
| lgbm_monthly | lgbm | 9,966 | -0.0000 | [-0.0012, +0.0012] | 0.978 |
| lgbm_draft_monthly | lgbm_monthly | 9,966 | -0.0025 | [-0.0040, -0.0010] | 0.002 |
| lgbm_draft_monthly | lgbm_draft_rolling | 9,966 | +0.0002 | [-0.0010, +0.0014] | 0.677 |
| lgbm_soloq_monthly | lgbm_draft_monthly | 9,966 | +0.0003 | [-0.0004, +0.0011] | 0.359 |
| lgbm_draft | lgbm_nodraft | 9,966 | -0.0040 | [-0.0056, -0.0024] | 0.000 |
| lgbm | lgbm_gold | 9,966 | -0.0007 | [-0.0021, +0.0006] | 0.265 |
| mlp | mlp_gold | 9,966 | -0.0005 | [-0.0014, +0.0004] | 0.287 |
| lgbm | lgbm_nodraft | 9,966 | -0.0018 | [-0.0030, -0.0007] | 0.001 |
| baseline_logreg_all | baseline_elo_only | 9,966 | -0.0256 | [-0.0303, -0.0210] | 0.000 |
| original_time_split_fixed_patchfix | lgbm | 5,574 | +0.0632 | [+0.0539, +0.0724] | 0.000 |
| original_time_split_fixed_patchfix | baseline_elo_only | 5,574 | +0.0437 | [+0.0345, +0.0525] | 0.000 |

## 3. Per league (log loss; same games for every model)

Games: the test games every model below scored, including your original approach's runs: 5,574 of the 9,966 2026 test games.

Leagues with fewer than 150 test games are noisy: a difference of 0.02 there can be luck.

| League | Games | lgbm | mlp | lgbm_nodraft | baseline_logreg_all | baseline_elo_only | original_time_split_fixed_patchfix |
|---|---|---|---|---|---|---|---|
| LAS | 576 | **0.5311** | 0.5334 | 0.5333 | 0.5342 | 0.5500 | 0.6714 |
| LPL | 543 | **0.6501** | 0.6511 | 0.6545 | 0.6584 | 0.6606 | 0.6606 |
| EM | 524 | 0.6025 | 0.5993 | **0.5977** | 0.6069 | 0.6129 | 0.6663 |
| LCK | 502 | 0.6261 | 0.6246 | 0.6354 | 0.6313 | 0.6365 | **0.6234** |
| LCKC | 491 | 0.6656 | 0.6649 | 0.6639 | 0.6648 | **0.6563** | 0.6880 |
| LEC | 382 | **0.6281** | 0.6322 | 0.6303 | 0.6309 | 0.6474 | 0.6321 |
| LJL | 363 | 0.5540 | 0.5598 | **0.5534** | 0.5625 | 0.6041 | 0.6934 |
| LCP | 301 | **0.6228** | 0.6344 | 0.6293 | 0.6370 | 0.6374 | 0.6671 |
| CBLOL | 299 | 0.6456 | 0.6417 | 0.6504 | 0.6541 | **0.6410** | 0.7066 |
| LCS | 283 | 0.6213 | 0.6197 | **0.6150** | 0.6220 | 0.6492 | 0.6717 |
| LFL | 275 | 0.6172 | 0.6058 | 0.6122 | **0.6052** | 0.6449 | 0.7166 |
| EWC | 232 | 0.6244 | **0.6216** | 0.6236 | 0.6233 | 0.6352 | 0.6560 |
| TCL | 219 | **0.5494** | 0.5573 | 0.5499 | 0.5506 | 0.5953 | 0.6807 |
| LPLOL | 162 | 0.6069 | 0.6013 | 0.6151 | **0.5977** | 0.6409 | 0.7282 |
| VCS | 155 | 0.6314 | **0.6287** | 0.6335 | 0.6405 | 0.6755 | 0.7466 |
| WLDs | 110 | 0.6409 | 0.6403 | **0.6362** | 0.6481 | 0.6700 | 0.6550 |
| PCS | 86 | **0.5138** | 0.5161 | 0.5166 | 0.5196 | 0.6090 | 0.6676 |
| MSI | 71 | 0.5782 | **0.5633** | 0.5933 | 0.5673 | 0.6539 | 0.7019 |
| ALL | 5,574 | 0.6099 | 0.6100 | 0.6114 | 0.6134 | 0.6294 | 0.6731 |

## 4. Calibration of confident predictions

Games: the test games every model below scored, including your original approach's runs: 5,574 of the 9,966 2026 test games.

For betting, what matters most is whether the model's strong opinions are right: when it says 75%, does that side win about 75% of the time?

| Model | Band (prob. for the favourite) | Games | Avg predicted | Actually won |
|---|---|---|---|---|
| lgbm | 50%-60% | 1,905 | 0.549 | 0.565 |
| lgbm | 60%-70% | 1,691 | 0.648 | 0.646 |
| lgbm | 70%-80% | 1,232 | 0.746 | 0.744 |
| lgbm | 80%-100% | 746 | 0.851 | 0.854 |
| mlp | 50%-60% | 1,923 | 0.549 | 0.561 |
| mlp | 60%-70% | 1,696 | 0.649 | 0.633 |
| mlp | 70%-80% | 1,173 | 0.746 | 0.741 |
| mlp | 80%-100% | 782 | 0.857 | 0.864 |
| lgbm_nodraft | 50%-60% | 1,972 | 0.550 | 0.570 |
| lgbm_nodraft | 60%-70% | 1,627 | 0.648 | 0.656 |
| lgbm_nodraft | 70%-80% | 1,226 | 0.745 | 0.734 |
| lgbm_nodraft | 80%-100% | 749 | 0.852 | 0.850 |
| baseline_logreg_all | 50%-60% | 1,924 | 0.550 | 0.573 |
| baseline_logreg_all | 60%-70% | 1,673 | 0.650 | 0.637 |
| baseline_logreg_all | 70%-80% | 1,193 | 0.747 | 0.734 |
| baseline_logreg_all | 80%-100% | 784 | 0.859 | 0.855 |
| baseline_elo_only | 50%-60% | 2,277 | 0.548 | 0.562 |
| baseline_elo_only | 60%-70% | 1,803 | 0.647 | 0.651 |
| baseline_elo_only | 70%-80% | 1,038 | 0.743 | 0.756 |
| baseline_elo_only | 80%-100% | 456 | 0.852 | 0.820 |
| original_time_split_fixed_patchfix | 50%-60% | 2,340 | 0.551 | 0.521 |
| original_time_split_fixed_patchfix | 60%-70% | 2,852 | 0.648 | 0.629 |
| original_time_split_fixed_patchfix | 70%-80% | 382 | 0.724 | 0.652 |
