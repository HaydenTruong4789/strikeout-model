"""Accuracy ideas that are not new features: how the point prediction is made.

Earlier rounds (``compare_features.py``, ``test_form_matchup.py``,
``test_chase.py``) showed new pre-game features are now mostly noise. This
script tests changes to the model and to the number it reports instead, one at
a time against the live blend with its current 32 features, fit on seasons
before 2025 and 2026 and scored on each, with the same paired bootstrap over
game dates and the same rule (better in both seasons with both intervals below
zero; under 0.005 and not in both seasons is noise).

Tests:

A. Report the median instead of the mean. Strikeouts are whole numbers and
   MAE is minimised by the median of the predictive distribution, not its
   mean. The distribution (negative binomial, or the model's own past misses)
   is fit on season S-1 predictions from a model trained before S-1, so no
   test-season information is used. A plain constant shift fit the same way
   is included to separate "skew" from "bias".
B. Boosting settings tuned on season folds inside training (fit before S-1,
   validate on S-1, and fit before S-2, validate on S-2).
C. Blend weight tuned the same way.
D. Boosting averaged over 5 seeds (less run-to-run noise from early stopping).
E. A third model (random forest) in the blend.

Usage::

    python src/compare_accuracy.py
"""

from __future__ import annotations

import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from build_features import FEATURES, FEATURES_PATH, TARGET
from compare_features import NOISE, paired_bootstrap, verdict
from distribution import Distribution
from train import SEED, make_forest, make_linear

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "accuracy_tests.md"
SEASONS = [2025, 2026]

LIVE_BOOST = dict(learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0)
BOOST_GRID = [
    dict(learning_rate=lr, max_iter=1000, max_leaf_nodes=leaves, min_samples_leaf=msl, l2_regularization=1.0)
    for lr, leaves, msl in itertools.product([0.02, 0.05], [7, 15, 31], [40, 150])
]
WEIGHTS = [0.3, 0.4, 0.5, 0.6, 0.7]  # weight on the linear model


def boost(params: dict, seed: int = SEED) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="poisson", early_stopping=True, validation_fraction=0.1,
                                         random_state=seed, **params)


def fit_parts(tr: pd.DataFrame, te: pd.DataFrame, boost_params: dict = LIVE_BOOST,
              seeds=(SEED,)) -> tuple[np.ndarray, np.ndarray]:
    X, y = tr[FEATURES], tr[TARGET]
    lin = make_linear().fit(X, y).predict(te[FEATURES])
    bst = np.mean([boost(boost_params, s).fit(X, y).predict(te[FEATURES]) for s in seeds], axis=0)
    return lin, bst


def blend(lin, bst, w: float = 0.5) -> np.ndarray:
    return np.clip(w * lin + (1 - w) * bst, 0, None)


def inner_folds(df: pd.DataFrame, s: int) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    return [(df[df["season"] < v], df[df["season"] == v]) for v in (s - 2, s - 1)]


def mae(y, p) -> float:
    return float(np.abs(np.asarray(y) - np.asarray(p)).mean())


def rmse(y, p) -> float:
    return float(np.sqrt(((np.asarray(y) - np.asarray(p)) ** 2).mean()))


def median_from_pmf(pmf: np.ndarray) -> np.ndarray:
    return (np.cumsum(pmf, axis=1) >= 0.5).argmax(axis=1).astype(float)


def run(df: pd.DataFrame, n_boot: int = 2000) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    preds: dict[str, dict[int, np.ndarray]] = {}
    ys, dates = {}, {}
    for s in SEASONS:
        t0 = time.time()
        tr, te = df[df["season"] < s], df[df["season"] == s]
        ys[s], dates[s] = te[TARGET].to_numpy(float), te["game_date"]
        lin, bst = fit_parts(tr, te)
        base = blend(lin, bst)
        preds.setdefault("base", {})[s] = base

        # A. distribution fit on S-1 out-of-sample predictions
        early, prev = df[df["season"] < s - 1], df[df["season"] == s - 1]
        mu_prev = blend(*fit_parts(early, prev))
        y_prev = prev[TARGET].to_numpy(int)
        for m in ("negbin", "empirical"):
            dist = Distribution(m).fit(y_prev, mu_prev)
            name = f"A. report the median ({m}, fit on previous season)"
            preds.setdefault(name, {})[s] = median_from_pmf(dist.pmf(base))
        shifts = np.arange(-1.0, 1.001, 0.05)
        best = float(shifts[np.argmin([mae(y_prev, mu_prev + c) for c in shifts])])
        preds.setdefault("A. constant shift fit on previous season", {})[s] = np.clip(base + best, 0, None)
        notes.append(f"{s}: shift fit on {s - 1} = {best:+.2f}; negbin alpha = "
                     f"{Distribution('negbin').fit(y_prev, mu_prev).alpha:.4f}")

        # B, C. tune on inner season folds
        folds = inner_folds(df, s)
        fold_lin = [make_linear().fit(a[FEATURES], a[TARGET]).predict(b[FEATURES]) for a, b in folds]
        scores = []
        for p in BOOST_GRID:
            sc = np.mean([mae(b[TARGET], blend(fl, boost(p).fit(a[FEATURES], a[TARGET]).predict(b[FEATURES])))
                          for (a, b), fl in zip(folds, fold_lin, strict=True)])
            scores.append(sc)
        bp = BOOST_GRID[int(np.argmin(scores))]
        notes.append(f"{s}: tuned boosting = lr {bp['learning_rate']}, leaves {bp['max_leaf_nodes']}, "
                     f"min leaf {bp['min_samples_leaf']} (inner MAE {min(scores):.4f})")
        _, bst_t = fit_parts(tr, te, bp)
        preds.setdefault("B. boosting settings tuned on inner seasons", {})[s] = blend(lin, bst_t)

        fold_bst = [boost(LIVE_BOOST).fit(a[FEATURES], a[TARGET]).predict(b[FEATURES]) for a, b in folds]
        wsc = [np.mean([mae(b[TARGET], blend(fl, fb, w)) for (_, b), fl, fb
                        in zip(folds, fold_lin, fold_bst, strict=True)])
               for w in WEIGHTS]
        w = WEIGHTS[int(np.argmin(wsc))]
        notes.append(f"{s}: tuned linear weight = {w}")
        preds.setdefault("C. blend weight tuned on inner seasons", {})[s] = blend(lin, bst, w)

        # D. seed bagging
        _, bst5 = fit_parts(tr, te, seeds=range(5))
        preds.setdefault("D. boosting averaged over 5 seeds", {})[s] = blend(lin, bst5)

        # E. three-way blend with a random forest
        rf = make_forest(n_estimators=300, max_depth=10, min_samples_leaf=30).fit(tr[FEATURES], tr[TARGET])
        preds.setdefault("E. + random forest, 3-way average", {})[s] = np.clip(
            (lin + bst + rf.predict(te[FEATURES])) / 3, 0, None)
        print(f"{s} done ({time.time() - t0:.0f}s)")

    rows = []
    for name, by in preds.items():
        if name == "base":
            continue
        per = []
        for s in SEASONS:
            y, b, n = ys[s], preds["base"][s], by[s]
            d, lo, hi = paired_bootstrap(y, b, n, dates[s], n_boot)
            per.append(dict(season=s, base=mae(y, b), new=mae(y, n), diff=d, lo=lo, hi=hi,
                            rb=rmse(y, b), rn=rmse(y, n)))
        row = {"test": name, "verdict": verdict(per, "change")}
        for r in per:
            row[r["season"]] = r
        rows.append(row)
        print(name, [f"{r['diff']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]" for r in per], row["verdict"])
    return pd.DataFrame(rows), notes


def write_report(res: pd.DataFrame, notes: list[str]) -> None:
    lines = ["# Accuracy tests: how the prediction is made", "",
             "Baseline: the live blend (linear + Poisson boosting, 50/50, 32 features). One change at a time, fit on "
             "seasons before the test season. Diff = MAE with the change minus baseline (negative is better), with a "
             f"95% paired-bootstrap interval over game dates. Kept only if better in both seasons with both intervals "
             f"below zero; under {NOISE} and not in both seasons is noise. RMSE is shown because a median lowers MAE "
             "but can raise RMSE.", "",
             "| Test | MAE 2025 base → new | Diff 2025 [95% CI] | MAE 2026 base → new | Diff 2026 [95% CI] "
             "| RMSE 2025 base → new | RMSE 2026 base → new | Verdict |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in res.iterrows():
        a, b = r[2025], r[2026]
        lines.append(f"| {r['test']} | {a['base']:.4f} → {a['new']:.4f} | {a['diff']:+.4f} [{a['lo']:+.4f}, "
                     f"{a['hi']:+.4f}] | {b['base']:.4f} → {b['new']:.4f} | {b['diff']:+.4f} [{b['lo']:+.4f}, "
                     f"{b['hi']:+.4f}] | {a['rb']:.4f} → {a['rn']:.4f} | {b['rb']:.4f} → {b['rn']:.4f} "
                     f"| {r['verdict']} |")
    lines += ["", "## Settings picked inside training", ""] + [f"- {n}" for n in notes] + [""]
    REPORT_PATH.write_text("\n".join(lines))
    print(f"wrote {REPORT_PATH}")


def main() -> int:
    df = pd.read_parquet(FEATURES_PATH)
    res, notes = run(df)
    write_report(res, notes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
