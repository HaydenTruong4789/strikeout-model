"""Ground-ball rate candidate features, from Healey (2015), built from the raw Statcast cache.

Healey, "Modeling the Probability of a Strikeout for a Batter/Pitcher Matchup"
(IEEE TKDE, 2015) found that a batter x pitcher ground-ball rate interaction is
significant for predicting strikeout probability, on top of log5 of the two K
rates. Our model already has the lineup's and pitcher's K rates and a tested
log5 matchup, so the new piece is ground-ball rate.

GB rate = ground balls / batted balls (Statcast ``bb_type``). Per pitcher-game
and batter-game counts are cached in ``data/raw/statcast_agg/gb/``.

Candidate features (all from games before the one being predicted):

* ``p_gb_rate``: the pitcher's GB rate over all earlier games, shrunk to the league.
* ``lineup_gb_rate``: the opposing lineup's GB rate (each batter's earlier
  games, shrunk, weighted by expected PAs per batting slot).
* ``gb_interaction``: (pitcher GB - league) x (lineup GB - league), Healey's
  interaction, centered so it is separate from the two main effects.

A per-batter version of the interaction averaged over the lineup is the same
number, since the pitcher's term is constant within a game, so it is not built.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from build_features import LINEUP_PA_WEIGHTS, opponent_lineups, prior_totals, shrunk_rate, to_date
from chase_features import read_raw
from fetch_data import STATCAST_AGG_DIR, STATCAST_RAW_DIR

GB_DIR = STATCAST_AGG_DIR / "gb"
COUNT_COLS = ["bip", "gb"]
SHRINK = {"pitcher": 150, "batter": 80}  # batted balls of prior weight
RAW_COLS = ["game_pk", "game_date", "pitcher", "batter", "bb_type"]
GB_FEATURES = ["p_gb_rate", "lineup_gb_rate", "gb_interaction"]


def summarize_gb(pitches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pitches.dropna(subset=["bb_type"]).copy()
    df["bip"] = 1
    df["gb"] = (df["bb_type"] == "ground_ball").astype(int)
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
    agg = {c: (c, "sum") for c in COUNT_COLS}
    pit = df.groupby(["game_pk", "pitcher"], as_index=False).agg(game_date=("game_date", "first"), **agg)
    bat = df.groupby(["game_pk", "batter"], as_index=False).agg(game_date=("game_date", "first"), **agg)
    return pit.rename(columns={"pitcher": "pitcher_id"}), bat.rename(columns={"batter": "batter_id"})


def build_gb_cache(force: bool = False) -> dict[str, pd.DataFrame]:
    out_p, out_b = GB_DIR / "pitcher", GB_DIR / "batter"
    out_p.mkdir(parents=True, exist_ok=True)
    out_b.mkdir(parents=True, exist_ok=True)
    raws = sorted(STATCAST_RAW_DIR.glob("*.parquet"))
    if not raws:
        raise RuntimeError(f"No raw Statcast chunks in {STATCAST_RAW_DIR}.")
    for path in raws:
        if not force and (out_p / path.name).exists() and (out_b / path.name).exists():
            continue
        pit, bat = summarize_gb(read_raw(path, RAW_COLS))
        bat.to_parquet(out_b / path.name, index=False)
        pit.to_parquet(out_p / path.name, index=False)

    def load(d: Path) -> pd.DataFrame:
        return pd.concat([pd.read_parquet(f) for f in sorted(d.glob("*.parquet"))], ignore_index=True)

    return {"pitcher": load(out_p), "batter": load(out_b)}


def add_gb_features(df: pd.DataFrame, lineups: pd.DataFrame, gb: dict[str, pd.DataFrame],
                    lineup_source: str = "posted") -> pd.DataFrame:
    """Return ``df`` (one row per start) with the ground-ball candidate columns added."""
    df = df.drop(columns=GB_FEATURES, errors="ignore")
    df["game_date"] = to_date(df["game_date"])
    pit = gb["pitcher"].copy()
    pit["game_date"] = to_date(pit["game_date"])
    pit["pitcher_id"] = pit["pitcher_id"].astype("int64")

    left = df[["pitcher_id", "game_date"]].copy()
    left = prior_totals(left, pit, ["pitcher_id"], COUNT_COLS, prefix="p_")
    left = prior_totals(left, pit, [], COUNT_COLS, prefix="lg_")
    lg = left["lg_gb"] / left["lg_bip"].where(left["lg_bip"] > 0)
    df["p_gb_rate"] = shrunk_rate(left["p_gb"], left["p_bip"], lg, SHRINK["pitcher"]).to_numpy()
    df["_lg_gb"] = lg.to_numpy()

    bat = gb["batter"].copy()
    bat["game_date"] = to_date(bat["game_date"])
    bat["batter_id"] = bat["batter_id"].astype("int64")
    lu = opponent_lineups(df, lineups, lineup_source)
    lu["batter_id"] = lu["batter_id"].astype("int64")
    lu = prior_totals(lu, bat, ["batter_id"], COUNT_COLS, prefix="b_")
    lu = prior_totals(lu, bat, [], COUNT_COLS, prefix="lg_")
    lg_b = lu["lg_gb"] / lu["lg_bip"].where(lu["lg_bip"] > 0)
    lu["gbr"] = shrunk_rate(lu["b_gb"], lu["b_bip"], lg_b, SHRINK["batter"])
    lu["w"] = LINEUP_PA_WEIGHTS[(lu["batting_order"].clip(1, 9) - 1).astype(int)]
    g = [lu["game_pk"], lu["pitcher_id"]]
    w = lu["w"].where(lu["gbr"].notna())
    lineup = ((lu["gbr"] * w).groupby(g).sum(min_count=1) / w.groupby(g).sum(min_count=1)).rename("lineup_gb_rate")
    lineup = lineup.reset_index()
    df = df.merge(lineup, on=["game_pk", "pitcher_id"], how="left")
    df["gb_interaction"] = (df["p_gb_rate"] - df["_lg_gb"]) * (df["lineup_gb_rate"] - df["_lg_gb"])
    return df.drop(columns=["_lg_gb"])
