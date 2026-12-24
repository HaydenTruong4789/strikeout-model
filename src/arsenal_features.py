"""Arsenal-shape candidate features from Martin (2019), built from the raw Statcast cache.

Martin, "Predicting Major League Baseball Strikeout Rates from Differences in
Velocity and Movement Among Player Pitch Types" (MIT Sloan research papers,
2019) found that, after maximum velocity and strike rate, the spread of
vertical movement across a pitcher's pitches (IQR, maximum) predicted season
strikeout rate best, ahead of velocity spread, horizontal movement, release
points, pitch-mix entropy and number of pitch types.

Per pitcher-game summaries (cached in ``data/raw/statcast_agg/arsenal/``):

* strike rate: strikes (called, swinging, foul, in play) / pitches
* IQR of vertical movement (pfx_z), horizontal movement (pfx_x), velocity and
  horizontal release point, over all his pitches in the game
* max and range of pitch-type mean vertical movement, and range of pitch-type
  mean velocity (types with 5+ pitches)
* pitch-type entropy (Shannon, bits)

Candidate features are the averages over his previous five starts.
Statcast types replace the paper's clustering.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from build_features import prior_rolling, to_date
from chase_features import read_raw
from fetch_data import STATCAST_AGG_DIR, STATCAST_RAW_DIR

ARSENAL_DIR = STATCAST_AGG_DIR / "arsenal"
RAW_COLS = ["game_pk", "game_date", "pitcher", "pitch_type", "type", "release_speed", "pfx_x", "pfx_z",
            "release_pos_x"]
GAME_COLS = ["strike_rate", "vmov_iqr", "hmov_iqr", "velo_iqr", "rel_x_iqr", "vmov_max", "vmov_range",
             "velo_range", "pitch_entropy"]
ARSENAL_FEATURES = [f"{c}_last5" for c in GAME_COLS]


def iqr(s: pd.Series) -> float:
    s = s.dropna()
    return float(s.quantile(0.75) - s.quantile(0.25)) if len(s) >= 10 else np.nan


def summarize_game(g: pd.DataFrame) -> pd.Series:
    out = {
        "strike_rate": g["type"].isin(["S", "X"]).mean() if len(g) else np.nan,
        "vmov_iqr": iqr(g["pfx_z"]), "hmov_iqr": iqr(g["pfx_x"]),
        "velo_iqr": iqr(g["release_speed"]), "rel_x_iqr": iqr(g["release_pos_x"]),
    }
    counts = g["pitch_type"].value_counts()
    p = counts / counts.sum()
    out["pitch_entropy"] = float(-(p * np.log2(p)).sum()) if len(p) else np.nan
    types = counts[counts >= 5].index
    means = g[g["pitch_type"].isin(types)].groupby("pitch_type")[["pfx_z", "release_speed"]].mean()
    if len(means):
        out["vmov_max"] = means["pfx_z"].max()
        out["vmov_range"] = means["pfx_z"].max() - means["pfx_z"].min()
        out["velo_range"] = means["release_speed"].max() - means["release_speed"].min()
    else:
        out.update(vmov_max=np.nan, vmov_range=np.nan, velo_range=np.nan)
    out["n_pitches"] = len(g)
    return pd.Series(out)


def summarize_arsenal(pitches: pd.DataFrame) -> pd.DataFrame:
    df = pitches.copy()
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
    for c in ["release_speed", "pfx_x", "pfx_z", "release_pos_x"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    out = df.groupby(["game_pk", "pitcher", "game_date"]).apply(summarize_game, include_groups=False)
    return out.reset_index().rename(columns={"pitcher": "pitcher_id"})


def build_arsenal_cache(force: bool = False) -> pd.DataFrame:
    ARSENAL_DIR.mkdir(parents=True, exist_ok=True)
    raws = sorted(STATCAST_RAW_DIR.glob("*.parquet"))
    if not raws:
        raise RuntimeError(f"No raw Statcast chunks in {STATCAST_RAW_DIR}.")
    for path in raws:
        if force or not (ARSENAL_DIR / path.name).exists():
            summarize_arsenal(read_raw(path, RAW_COLS)).to_parquet(ARSENAL_DIR / path.name, index=False)
    return pd.concat([pd.read_parquet(f) for f in sorted(ARSENAL_DIR.glob("*.parquet"))], ignore_index=True)


def add_arsenal_features(df: pd.DataFrame, arsenal: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` (one row per start) with the five-start arsenal averages added."""
    df = df.drop(columns=ARSENAL_FEATURES, errors="ignore")
    df["game_date"] = to_date(df["game_date"])
    ars = arsenal.drop(columns="game_date").copy()
    ars["pitcher_id"] = ars["pitcher_id"].astype("int64")
    ars = ars.groupby(["game_pk", "pitcher_id"], as_index=False).first()
    starts = df[["game_pk", "pitcher_id", "game_date"]].assign(_i=np.arange(len(df)))
    starts = starts.merge(ars, on=["game_pk", "pitcher_id"], how="left")
    starts = starts.sort_values(["pitcher_id", "game_date", "game_pk"])
    for c in GAME_COLS:
        starts[f"{c}_last5"] = prior_rolling(starts, c, 5, how="mean")
    starts = starts.sort_values("_i")
    for c in ARSENAL_FEATURES:
        df[c] = starts[c].to_numpy()
    return df
