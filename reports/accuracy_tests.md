# Accuracy tests: how the prediction is made

Baseline: the live blend (linear + Poisson boosting, 50/50, 32 features). One change at a time, fit on seasons before the test season. Diff = MAE with the change minus baseline (negative is better), with a 95% paired-bootstrap interval over game dates. Kept only if better in both seasons with both intervals below zero; under 0.005 and not in both seasons is noise. RMSE is shown because a median lowers MAE but can raise RMSE.

| Test | MAE 2025 base → new | Diff 2025 [95% CI] | MAE 2026 base → new | Diff 2026 [95% CI] | RMSE 2025 base → new | RMSE 2026 base → new | Verdict |
|---|---|---|---|---|---|---|---|
| A. report the median (negbin, fit on previous season) | 1.7542 → 1.7358 | -0.0184 [-0.0270, -0.0096] | 1.7282 → 1.7088 | -0.0194 [-0.0281, -0.0102] | 2.2116 → 2.2352 | 2.1611 → 2.1871 | keep |
| A. report the median (empirical, fit on previous season) | 1.7542 → 1.7374 | -0.0168 [-0.0246, -0.0087] | 1.7282 → 1.7100 | -0.0182 [-0.0273, -0.0092] | 2.2116 → 2.2330 | 2.1611 → 2.1854 | keep |
| A. constant shift fit on previous season | 1.7542 → 1.7513 | -0.0029 [-0.0054, -0.0005] | 1.7282 → 1.7223 | -0.0059 [-0.0089, -0.0030] | 2.2116 → 2.2132 | 2.1611 → 2.1606 | keep |
| B. boosting settings tuned on inner seasons | 1.7542 → 1.7531 | -0.0011 [-0.0031, +0.0011] | 1.7282 → 1.7267 | -0.0015 [-0.0041, +0.0009] | 2.2116 → 2.2109 | 2.1611 → 2.1607 | noise |
| C. blend weight tuned on inner seasons | 1.7542 → 1.7535 | -0.0007 [-0.0017, +0.0004] | 1.7282 → 1.7294 | +0.0011 [-0.0006, +0.0027] | 2.2116 → 2.2113 | 2.1611 → 2.1633 | noise |
| D. boosting averaged over 5 seeds | 1.7542 → 1.7550 | +0.0008 [-0.0015, +0.0029] | 1.7282 → 1.7265 | -0.0017 [-0.0037, +0.0003] | 2.2116 → 2.2112 | 2.1611 → 2.1603 | noise |
| E. + random forest, 3-way average | 1.7542 → 1.7553 | +0.0011 [-0.0014, +0.0039] | 1.7282 → 1.7281 | -0.0001 [-0.0029, +0.0026] | 2.2116 → 2.2137 | 2.1611 → 2.1610 | noise |

## Settings picked inside training

- 2025: shift fit on 2024 = -0.10; negbin alpha = 0.0000
- 2025: tuned boosting = lr 0.05, leaves 15, min leaf 40 (inner MAE 1.7658)
- 2025: tuned linear weight = 0.6
- 2026: shift fit on 2025 = -0.10; negbin alpha = 0.0046
- 2026: tuned boosting = lr 0.05, leaves 7, min leaf 150 (inner MAE 1.7553)
- 2026: tuned linear weight = 0.7
