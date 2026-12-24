# Ground-ball rate feature tests (Healey 2015)

Baseline: the live blend with its current features. Each test adds one feature (or group). Fit on seasons before the test season, scored on it. Diff = MAE with the change minus baseline MAE (negative is better), with a 95% paired-bootstrap interval over game dates. Kept only if better in both seasons with both intervals below zero. Under 0.005 and not in both seasons is noise.

| Test | MAE 2025 base → new | Diff 2025 [95% CI] | MAE 2026 base → new | Diff 2026 [95% CI] | Verdict |
|---|---|---|---|---|---|
| + pitcher GB rate | 1.7542 → 1.7556 | +0.0015 [-0.0003, +0.0032] | 1.7282 → 1.7271 | -0.0011 [-0.0029, +0.0005] | noise |
| + lineup GB rate | 1.7542 → 1.7546 | +0.0005 [-0.0010, +0.0020] | 1.7282 → 1.7286 | +0.0004 [-0.0011, +0.0018] | noise |
| + pitcher x lineup GB interaction (Healey) | 1.7542 → 1.7542 | +0.0001 [-0.0015, +0.0018] | 1.7282 → 1.7267 | -0.0015 [-0.0034, +0.0003] | noise |
| + both GB rates and the interaction | 1.7542 → 1.7544 | +0.0002 [-0.0019, +0.0024] | 1.7282 → 1.7265 | -0.0017 [-0.0035, -0.0000] | noise |

## Coverage and correlation with strikeouts

| Feature | Coverage | Corr with K |
|---|---|---|
| p_gb_rate | 0.999 | -0.008 |
| lineup_gb_rate | 0.999 | -0.011 |
| gb_interaction | 0.999 | -0.000 |

## Leakage check (rebuilt with data cut off before each date)

- 2026-03-25 p_gb_rate: ok
- 2026-03-25 lineup_gb_rate: ok
- 2026-03-25 gb_interaction: ok
- 2026-05-15 p_gb_rate: ok
- 2026-05-15 lineup_gb_rate: ok
- 2026-05-15 gb_interaction: ok
- 2026-08-13 p_gb_rate: ok
- 2026-08-13 lineup_gb_rate: ok
- 2026-08-13 gb_interaction: ok

