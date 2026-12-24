# Arsenal-shape feature tests (Martin 2019)

Baseline: the live blend with its current features. Each test adds one feature (or group). Fit on seasons before the test season, scored on it. Diff = MAE with the change minus baseline MAE (negative is better), with a 95% paired-bootstrap interval over game dates. Kept only if better in both seasons with both intervals below zero. Under 0.005 and not in both seasons is noise.

| Test | MAE 2025 base → new | Diff 2025 [95% CI] | MAE 2026 base → new | Diff 2026 [95% CI] | Verdict |
|---|---|---|---|---|---|
| + strike rate | 1.7542 → 1.7541 | -0.0000 [-0.0020, +0.0019] | 1.7282 → 1.7251 | -0.0031 [-0.0052, -0.0011] | noise |
| + vertical movement IQR | 1.7542 → 1.7542 | +0.0001 [-0.0016, +0.0018] | 1.7282 → 1.7276 | -0.0006 [-0.0024, +0.0011] | noise |
| + max vertical movement | 1.7542 → 1.7549 | +0.0008 [-0.0005, +0.0022] | 1.7282 → 1.7280 | -0.0003 [-0.0019, +0.0013] | noise |
| + vertical movement range | 1.7542 → 1.7541 | -0.0001 [-0.0017, +0.0017] | 1.7282 → 1.7277 | -0.0005 [-0.0022, +0.0013] | noise |
| + horizontal movement IQR | 1.7542 → 1.7533 | -0.0008 [-0.0024, +0.0007] | 1.7282 → 1.7272 | -0.0010 [-0.0029, +0.0008] | noise |
| + velocity IQR | 1.7542 → 1.7535 | -0.0007 [-0.0023, +0.0010] | 1.7282 → 1.7264 | -0.0018 [-0.0037, -0.0001] | noise |
| + velocity range | 1.7542 → 1.7548 | +0.0006 [-0.0015, +0.0028] | 1.7282 → 1.7275 | -0.0007 [-0.0027, +0.0013] | noise |
| + release point IQR | 1.7542 → 1.7532 | -0.0009 [-0.0028, +0.0008] | 1.7282 → 1.7287 | +0.0004 [-0.0016, +0.0025] | noise |
| + pitch-mix entropy | 1.7542 → 1.7538 | -0.0004 [-0.0020, +0.0014] | 1.7282 → 1.7282 | -0.0001 [-0.0017, +0.0017] | noise |
| + paper's top three (strike rate, vert IQR, max vert) | 1.7542 → 1.7533 | -0.0008 [-0.0032, +0.0016] | 1.7282 → 1.7268 | -0.0015 [-0.0037, +0.0008] | noise |
| + all arsenal features | 1.7542 → 1.7512 | -0.0029 [-0.0056, -0.0003] | 1.7282 → 1.7276 | -0.0006 [-0.0034, +0.0020] | noise |

## Coverage and correlation with strikeouts

| Feature | Coverage | Corr with K |
|---|---|---|
| strike_rate_last5 | 0.968 | +0.095 |
| vmov_iqr_last5 | 0.968 | +0.121 |
| hmov_iqr_last5 | 0.968 | +0.019 |
| velo_iqr_last5 | 0.968 | +0.084 |
| rel_x_iqr_last5 | 0.968 | -0.036 |
| vmov_max_last5 | 0.968 | +0.061 |
| vmov_range_last5 | 0.968 | +0.096 |
| velo_range_last5 | 0.968 | +0.102 |
| pitch_entropy_last5 | 0.968 | -0.010 |

## Leakage check (rebuilt with data cut off before each date)

- 2026-03-25 strike_rate_last5: ok
- 2026-03-25 vmov_iqr_last5: ok
- 2026-03-25 hmov_iqr_last5: ok
- 2026-03-25 velo_iqr_last5: ok
- 2026-03-25 rel_x_iqr_last5: ok
- 2026-03-25 vmov_max_last5: ok
- 2026-03-25 vmov_range_last5: ok
- 2026-03-25 velo_range_last5: ok
- 2026-03-25 pitch_entropy_last5: ok
- 2026-05-15 strike_rate_last5: ok
- 2026-05-15 vmov_iqr_last5: ok
- 2026-05-15 hmov_iqr_last5: ok
- 2026-05-15 velo_iqr_last5: ok
- 2026-05-15 rel_x_iqr_last5: ok
- 2026-05-15 vmov_max_last5: ok
- 2026-05-15 vmov_range_last5: ok
- 2026-05-15 velo_range_last5: ok
- 2026-05-15 pitch_entropy_last5: ok
- 2026-08-13 strike_rate_last5: ok
- 2026-08-13 vmov_iqr_last5: ok
- 2026-08-13 hmov_iqr_last5: ok
- 2026-08-13 velo_iqr_last5: ok
- 2026-08-13 rel_x_iqr_last5: ok
- 2026-08-13 vmov_max_last5: ok
- 2026-08-13 vmov_range_last5: ok
- 2026-08-13 velo_range_last5: ok
- 2026-08-13 pitch_entropy_last5: ok

