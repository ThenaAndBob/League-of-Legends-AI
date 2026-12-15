# Fearless-draft check

Switch month per league, found from the data (first month from which >= 90% of series of 2+ games have no champion in two games; months with 3+ such series):

| League | Switch | series after |
|---|---|---|
| NACL | 2024-06 | 308 |
| CBLOLA | 2024-07 | 14 |
| LRN | 2024-07 | 119 |
| LRS | 2024-07 | 114 |
| LCKC | 2024-09 | 390 |
| IC | 2024-10 | 39 |
| PRMP | 2024-10 | 46 |
| LCK | 2025-01 | 396 |
| LCP | 2025-01 | 213 |
| LTA N | 2025-01 | 63 |
| LTA S | 2025-01 | 63 |
| PRM | 2025-01 | 176 |
| RL | 2025-01 | 166 |
| AL | 2025-02 | 241 |
| CD | 2025-02 | 153 |
| EBL | 2025-02 | 150 |
| LEC | 2025-02 | 217 |
| LFL | 2025-02 | 126 |
| LIT | 2025-02 | 93 |
| LTA | 2025-02 | 13 |
| LVP SL | 2025-02 | 37 |
| PCS | 2025-02 | 145 |
| ROL | 2025-02 | 169 |
| EM | 2025-03 | 302 |
| FST | 2025-03 | 26 |
| HLL | 2025-03 | 141 |
| HW | 2025-03 | 35 |
| LAS | 2025-03 | 431 |
| LFL2 | 2025-03 | 15 |
| TCL | 2025-03 | 99 |
| VCS | 2025-03 | 108 |
| HC | 2025-04 | 144 |
| HM | 2025-04 | 141 |
| LJL | 2025-04 | 74 |
| LPL | 2025-04 | 473 |
| LPLOL | 2025-05 | 56 |
| AM | 2025-06 | 67 |
| MSI | 2025-06 | 39 |
| EWC | 2025-07 | 99 |
| WLDs | 2025-09 | 53 |
| KeSPA Cup | 2025-12 | 22 |
| CCWS | 2026-01 | 7 |
| LCS | 2026-01 | 101 |
| CBLOL | 2026-02 | 96 |
| LES | 2026-02 | 79 |
| NLC | 2026-06 | 50 |
| NL | 2026-08 | 9 |

## bt_lgbm_nodraft (backtest, 2022 on; leagues that switched only)

| | game 1 | game 2 | game 3+ | game 2 minus 1 | game 3+ minus 1 |
|---|---|---|---|---|---|
| before | 0.6023 (13,890) | 0.6243 (4,705) | 0.6541 (3,554) | +0.0220 | +0.0517 |
| after | 0.6000 (8,385) | 0.6050 (6,120) | 0.6391 (4,362) | +0.0050 | +0.0391 |

Change in (game 2 minus game 1), after minus before: -0.0170 [-0.0339, -0.0005] * (positive = later games got relatively worse)

Change in (game 3+ minus game 1), after minus before: -0.0126 [-0.0289, +0.0032] (positive = later games got relatively worse)

## bt_lgbm_draft_rolling (backtest, 2022 on; leagues that switched only)

| | game 1 | game 2 | game 3+ | game 2 minus 1 | game 3+ minus 1 |
|---|---|---|---|---|---|
| before | 0.5985 (13,890) | 0.6215 (4,705) | 0.6511 (3,554) | +0.0230 | +0.0526 |
| after | 0.5964 (8,385) | 0.6028 (6,120) | 0.6359 (4,362) | +0.0064 | +0.0395 |

Change in (game 2 minus game 1), after minus before: -0.0165 [-0.0324, +0.0007] (positive = later games got relatively worse)

Change in (game 3+ minus game 1), after minus before: -0.0131 [-0.0304, +0.0027] (positive = later games got relatively worse)

## bt_lgbm_draft_rolling_margin_players (backtest, 2022 on; leagues that switched only)

| | game 1 | game 2 | game 3+ | game 2 minus 1 | game 3+ minus 1 |
|---|---|---|---|---|---|
| before | 0.5913 (13,890) | 0.6164 (4,705) | 0.6428 (3,554) | +0.0251 | +0.0515 |
| after | 0.5839 (8,385) | 0.5900 (6,120) | 0.6274 (4,362) | +0.0061 | +0.0436 |

Change in (game 2 minus game 1), after minus before: -0.0189 [-0.0365, -0.0023] * (positive = later games got relatively worse)

Change in (game 3+ minus game 1), after minus before: -0.0079 [-0.0257, +0.0088] (positive = later games got relatively worse)
