# All models compared

Log loss is the main score: it measures the probabilities themselves, which is what a bet's value depends on. 0.6931 = always saying 50%. Lower is better for log loss, Brier and ECE (calibration error).

## 1. Every model on its test set

| Model | Test log loss | Brier | Accuracy | ECE | Games | Val log loss |
|---|---|---|---|---|---|---|
| lgbm_draft_rolling | 0.6006 | 0.2071 | 67.6% | 0.0166 | 9,966 | 0.6194 |
| lgbm_draft_monthly | 0.6008 | 0.2073 | 67.4% | 0.0134 | 9,966 | 0.6197 |
| lgbm_draft | 0.6016 | 0.2076 | 67.4% | 0.0166 | 9,966 | 0.6183 |
| lgbm_monthly | 0.6036 | 0.2085 | 66.8% | 0.0084 | 9,966 | 0.6212 |
| lgbm | 0.6036 | 0.2085 | 67.0% | 0.0167 | 9,966 | 0.6207 |
| lgbm_gold | 0.6045 | 0.2090 | 66.7% | 0.0145 | 9,966 | 0.6199 |
| mlp | 0.6046 | 0.2090 | 66.5% | 0.0180 | 9,966 | 0.6207 |
| mlp_gold | 0.6048 | 0.2090 | 66.7% | 0.0170 | 9,966 | 0.6199 |
| lgbm_nodraft | 0.6053 | 0.2092 | 66.9% | 0.0174 | 9,966 | 0.6219 |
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
- **original_time_split**: your original approach (gold chain + Classifier + punish_weakness), as written
- **original_time_split_fixed**: same, with the two punish_weakness bugs fixed
- **original_time_split_fixed_patchfix**: same, bugs fixed AND patch numbers fixed (15.10 no longer = 15.01), rebuilt data

## 2. Is the difference real? (paired bootstrap, 5,000 resamples of the test games)

Difference = A minus B in log loss per game (negative = A better). If the 95% interval contains 0, the test set can't tell the two apart.

| A | B | Games | Difference | 95% interval | p |
|---|---|---|---|---|---|
| lgbm | mlp | 9,966 | -0.0009 | [-0.0026, +0.0007] | 0.252 |
| lgbm | baseline_logreg_all | 9,966 | -0.0026 | [-0.0043, -0.0009] | 0.004 |
| mlp | baseline_logreg_all | 9,966 | -0.0017 | [-0.0031, -0.0002] | 0.021 |
| lgbm_draft | lgbm | 9,966 | -0.0020 | [-0.0035, -0.0006] | 0.006 |
| lgbm_draft_rolling | lgbm | 9,966 | -0.0031 | [-0.0045, -0.0015] | 0.000 |
| lgbm_draft_rolling | lgbm_draft | 9,966 | -0.0010 | [-0.0023, +0.0002] | 0.109 |
| lgbm_monthly | lgbm | 9,966 | -0.0000 | [-0.0011, +0.0011] | 0.968 |
| lgbm_draft_monthly | lgbm_monthly | 9,966 | -0.0028 | [-0.0043, -0.0014] | 0.000 |
| lgbm_draft_monthly | lgbm_draft_rolling | 9,966 | +0.0002 | [-0.0009, +0.0014] | 0.692 |
| lgbm_draft | lgbm_nodraft | 9,966 | -0.0037 | [-0.0054, -0.0020] | 0.000 |
| lgbm | lgbm_gold | 9,966 | -0.0009 | [-0.0022, +0.0005] | 0.207 |
| mlp | mlp_gold | 9,966 | -0.0003 | [-0.0012, +0.0007] | 0.577 |
| lgbm | lgbm_nodraft | 9,966 | -0.0017 | [-0.0028, -0.0005] | 0.003 |
| baseline_logreg_all | baseline_elo_only | 9,966 | -0.0256 | [-0.0304, -0.0207] | 0.000 |
| original_time_split_fixed_patchfix | lgbm | 5,574 | +0.0631 | [+0.0540, +0.0722] | 0.000 |
| original_time_split_fixed_patchfix | baseline_elo_only | 5,574 | +0.0437 | [+0.0348, +0.0523] | 0.000 |

## 3. Per league (test set, log loss; same games for every model)

Leagues with fewer than 150 test games are noisy: a difference of 0.02 there can be luck.

| League | Games | lgbm | mlp | lgbm_nodraft | baseline_logreg_all | baseline_elo_only | original_time_split_fixed_patchfix |
|---|---|---|---|---|---|---|---|
| LAS | 576 | **0.5317** | 0.5333 | 0.5320 | 0.5342 | 0.5500 | 0.6714 |
| LPL | 543 | **0.6502** | 0.6521 | 0.6543 | 0.6584 | 0.6606 | 0.6606 |
| EM | 524 | 0.6032 | 0.5992 | **0.5975** | 0.6069 | 0.6129 | 0.6663 |
| LCK | 502 | 0.6250 | 0.6264 | 0.6354 | 0.6313 | 0.6365 | **0.6234** |
| LCKC | 491 | 0.6655 | 0.6659 | 0.6651 | 0.6648 | **0.6563** | 0.6880 |
| LEC | 382 | **0.6264** | 0.6323 | 0.6305 | 0.6309 | 0.6474 | 0.6321 |
| LJL | 363 | 0.5550 | 0.5604 | **0.5536** | 0.5625 | 0.6041 | 0.6934 |
| LCP | 301 | **0.6227** | 0.6345 | 0.6283 | 0.6370 | 0.6374 | 0.6671 |
| CBLOL | 299 | 0.6462 | 0.6412 | 0.6500 | 0.6541 | **0.6410** | 0.7066 |
| LCS | 283 | 0.6225 | 0.6179 | **0.6152** | 0.6220 | 0.6492 | 0.6717 |
| LFL | 275 | 0.6173 | 0.6056 | 0.6118 | **0.6052** | 0.6449 | 0.7166 |
| EWC | 232 | 0.6235 | **0.6216** | 0.6242 | 0.6233 | 0.6352 | 0.6560 |
| TCL | 219 | **0.5495** | 0.5572 | 0.5501 | 0.5506 | 0.5953 | 0.6807 |
| LPLOL | 162 | 0.6058 | 0.6012 | 0.6153 | **0.5977** | 0.6409 | 0.7282 |
| VCS | 155 | 0.6317 | **0.6285** | 0.6346 | 0.6405 | 0.6755 | 0.7466 |
| WLDs | 110 | 0.6399 | 0.6427 | **0.6357** | 0.6481 | 0.6700 | 0.6550 |
| PCS | 86 | **0.5147** | 0.5161 | 0.5169 | 0.5196 | 0.6090 | 0.6676 |
| MSI | 71 | 0.5838 | **0.5605** | 0.5902 | 0.5673 | 0.6539 | 0.7019 |
| ALL | 5,574 | 0.6100 | 0.6103 | 0.6113 | 0.6134 | 0.6294 | 0.6731 |

## 4. Calibration of confident predictions (test set)

For betting, what matters most is whether the model's strong opinions are right: when it says 75%, does that side win about 75% of the time?

| Model | Band (prob. for the favourite) | Games | Avg predicted | Actually won |
|---|---|---|---|---|
| lgbm | 50%-60% | 1,938 | 0.549 | 0.568 |
| lgbm | 60%-70% | 1,687 | 0.648 | 0.644 |
| lgbm | 70%-80% | 1,228 | 0.745 | 0.743 |
| lgbm | 80%-100% | 721 | 0.849 | 0.861 |
| mlp | 50%-60% | 1,901 | 0.550 | 0.558 |
| mlp | 60%-70% | 1,684 | 0.649 | 0.629 |
| mlp | 70%-80% | 1,193 | 0.746 | 0.743 |
| mlp | 80%-100% | 796 | 0.858 | 0.863 |
| lgbm_nodraft | 50%-60% | 1,976 | 0.550 | 0.567 |
| lgbm_nodraft | 60%-70% | 1,607 | 0.647 | 0.653 |
| lgbm_nodraft | 70%-80% | 1,226 | 0.745 | 0.741 |
| lgbm_nodraft | 80%-100% | 765 | 0.851 | 0.851 |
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
