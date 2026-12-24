# Patterns in the model's misses

Residual = actual K minus the live blend's out-of-sample prediction (each season predicted by a model fit on earlier seasons), 2023-2026, 19,808 starts. Every feature and candidate column (plus month and the prediction itself) was cut into deciles, and a group counted as a pattern only if its mean residual was off by more than 2.5 standard errors, in the same direction, in both 2023-24 and 2025-26.

## What showed up

Only one: fastball velocity compared with the pitcher's career norm.

| Velo vs career (mph) | Starts | Mean residual | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|
| -2 to -1.5 | 461 | -0.40 | -0.54 | -0.47 | -0.29 | -0.38 |
| -1.5 to -1 | 1,447 | -0.25 | -0.24 | -0.21 | -0.24 | -0.30 |
| -1 to -0.5 | 3,063 | -0.18 | -0.13 | -0.08 | -0.16 | -0.36 |
| -0.5 to 0 | 5,118 | -0.04 | -0.11 | -0.03 | +0.01 | -0.03 |
| 0 to 0.5 | 5,611 | +0.01 | -0.04 | +0.02 | +0.07 | -0.01 |
| +0.5 and up | 3,388 | +0.11 | +0.11 | +0.09 | +0.04 | +0.20 |

Pitchers throwing slower than usual strike out fewer than predicted, and faster than usual more.

## Does it help the model?

| Test | 2025 diff [95% CI] | 2026 diff [95% CI] | Verdict |
|---|---|---|---|
| + velo vs career | +0.0008 [-0.0022, +0.0039] | -0.0030 [-0.0059, -0.0001] | noise |
| + velo down 1+ mph flag | -0.0005 [-0.0018, +0.0010] | -0.0011 [-0.0030, +0.0009] | noise |
| + velo vs career, clipped at -2 / +1.5 | +0.0009 [-0.0021, +0.0040] | -0.0033 [-0.0060, -0.0006] | noise |

The pattern is real but too small to move MAE: a bias of 0.2-0.4 K on a fifth of starts, against a typical miss of 1.7 K, is worth about 0.002.

## Other checks

- Teams, opponents and individual pitchers: a group's average miss in 2023-24 does not predict its average miss in 2025-26 (correlations 0.18, -0.05 and -0.07).
- A pitcher's misses earlier in the season barely predict his next one (correlation 0.02-0.06).
- No month, rest, park, umpire, lineup or prediction-level group passed the test.

## What the lineup faced in its previous game

Built from each batting team's previous game (always an earlier date): did the opposing starter's hand switch from yesterday, how many games in a row the lineup has faced this hand, yesterday's starter's velocity and K rate, how far the lineup beat or missed its K expectation yesterday, and days since it last played.

| Test | 2025 diff [95% CI] | 2026 diff [95% CI] | Verdict |
|---|---|---|---|
| + opponent hand switch | -0.0003 [-0.0016, +0.0011] | -0.0004 [-0.0014, +0.0005] | noise |
| + same-hand streak | -0.0001 [-0.0012, +0.0011] | +0.0000 [-0.0014, +0.0014] | noise |
| + yesterday's starter velocity | +0.0012 [-0.0004, +0.0027] | -0.0015 [-0.0033, +0.0002] | noise |
| + yesterday's starter K rate | +0.0008 [-0.0009, +0.0023] | -0.0009 [-0.0026, +0.0009] | noise |
| + lineup K surprise yesterday | +0.0004 [-0.0010, +0.0019] | -0.0021 [-0.0040, -0.0003] | noise |
| + days since lineup last played | +0.0006 [-0.0011, +0.0025] | -0.0011 [-0.0028, +0.0007] | noise |
| + all six | +0.0003 [-0.0016, +0.0021] | -0.0002 [-0.0028, +0.0025] | noise |

Mean miss after a hand switch is -0.03 K vs -0.05 K without one. Team by team, the switch effect in 2023-24 does not predict 2025-26 (correlation -0.08). The Dodgers strike out a bit more than predicted after a switch in both periods (+0.22, +0.39), but with about 125 such games per period that is within chance, and other teams show no carry-over.
