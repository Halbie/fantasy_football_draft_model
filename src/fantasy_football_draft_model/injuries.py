"""
injuries.py: Loads the NFL's weekly injury reports and turns them into one row
per player per season. durability_model.py uses these to test whether injury
history helps project the number of games played.

How it works:
1. First it downloads nflverse's injury reports for each season. This data
   starts in 2009.
2. Then it counts up how many games each player was ruled out for and how many
   weeks he missed practice.
3. It adds those numbers to the player data for both this season's injuries
   and the last few seasons' history.

Limits:
1.  A player who isn't on the report wasn't necessarily healthy. He could've
    been on injured reserve before the season even started.
2.  It sorts injuries by matching keywords, so it only gives a rough idea of
    the injury type. That isn't enough to build off of though.
"""
from __future__ import annotations
import logging
import re

import numpy as np
import pandas as pd
from fantasy_football_draft_model.config import DEFAULT_CONFIG
from fantasy_football_draft_model.data import _fetch, _current_last_completed_season

logger = logging.getLogger(__name__)

INJURIES_BASE = DEFAULT_CONFIG.injuries.injuries_base_url
FIRST_SEASON = DEFAULT_CONFIG.injuries.first_season
TRAILING_WINDOW = DEFAULT_CONFIG.injuries.trailing_seasons_window
SOFT_TISSUE_KEYWORDS = [k.lower() for k in DEFAULT_CONFIG.injuries.soft_tissue_keywords]
STRUCTURAL_KEYWORDS = [k.lower() for k in DEFAULT_CONFIG.injuries.structural_keywords]
MISSED_GAME_STATUSES = set(DEFAULT_CONFIG.injuries.missed_game_statuses)
DNP_STATUS = DEFAULT_CONFIG.injuries.dnp_practice_status

# The columns to keep from each report.
RAW_KEEP_COLS = [
    "season", "game_type", "team", "week", "gsis_id", "position",
    "report_primary_injury", "report_secondary_injury", "report_status",
    "practice_primary_injury", "practice_status",
]


def load_injury_reports(force_refresh: bool = False, through_season: int | None = None) -> pd.DataFrame:
    """Load every weekly injury report from 2009 through the last completed
    season, regular season only."""
    last = through_season or _current_last_completed_season()
    frames = []
    # Downloads each season, skipping any it can't get.
    for season in range(FIRST_SEASON, last + 1):
        url = INJURIES_BASE.format(season=season)
        cache_name = f"injuries_{season}.csv"
        try:
            path = _fetch(
                url, cache_name, force_refresh,
                timeout=DEFAULT_CONFIG.injuries.request_timeout,
                max_retries=DEFAULT_CONFIG.injuries.max_retries,
                backoff_factor=DEFAULT_CONFIG.injuries.backoff_factor,
            )
        except Exception as e:
            logger.warning("Skipping injury report season %d due to fetch error: %s", season, e)
            continue
        try:
            header = pd.read_csv(path, nrows=0)
            cols = [c for c in RAW_KEEP_COLS if c in header.columns]
            frames.append(pd.read_csv(path, usecols=cols, low_memory=False)[cols])
        except Exception as e:
            logger.warning("Could not parse injury report season %d (%s) -- skipping.", season, e)

    if not frames:
        raise RuntimeError(
            "No injury report files loaded -- check your network connection and "
            "verify that data_cache/ isn't full of empty or corrupted downloads."
        )

    # Combines the seasons and drops playoffs.
    df = pd.concat(frames, ignore_index=True)
    df = df[df["game_type"] == "REG"].copy()
    return df.rename(columns={"gsis_id": "player_id"})


def classify_body_region(injury_text) -> str:
    """Sort one injury into soft tissue, structural, other, or none if it's
    blank."""
    if pd.isna(injury_text) or not str(injury_text).strip():
        return "none"
    text = str(injury_text).lower()
    if any(kw in text for kw in SOFT_TISSUE_KEYWORDS):
        return "soft_tissue"
    if any(kw in text for kw in STRUCTURAL_KEYWORDS):
        return "structural"
    return "other"


# Does the same as `classify_body_region`, but for a whole column at once.
_SOFT_TISSUE_RE = "|".join(re.escape(k) for k in SOFT_TISSUE_KEYWORDS)
_STRUCTURAL_RE = "|".join(re.escape(k) for k in STRUCTURAL_KEYWORDS)


def classify_body_region_series(s: pd.Series) -> pd.Series:
    text = s.astype("string").str.strip()
    blank = text.isna() | (text == "")
    lowered = text.str.lower().fillna("")
    soft = lowered.str.contains(_SOFT_TISSUE_RE, regex=True, na=False)
    structural = lowered.str.contains(_STRUCTURAL_RE, regex=True, na=False)
    out = pd.Series("other", index=s.index, dtype=object)
    out[structural & ~soft] = "structural"
    out[soft] = "soft_tissue"
    out[blank] = "none"
    return out


def build_player_season_injury_features(injuries: pd.DataFrame) -> pd.DataFrame:
    """Turn the weekly reports into one row per player per season. It leaves out
    any player who was never on the report that season."""
    df = injuries.copy()
    df["report_status"] = df["report_status"].fillna("")
    for col in ("practice_status", "report_primary_injury",
                "practice_primary_injury", "week"):
        if col not in df.columns:
            df[col] = np.nan if col == "week" else ""
    if df["week"].isna().all():
        # Uses row order if there are no week numbers.
        df["week"] = np.arange(len(df))

    # Sorts the injuries from both the game report and the practice report.
    region_report = classify_body_region_series(df["report_primary_injury"])
    region_practice = classify_body_region_series(df["practice_primary_injury"])

    # Marks what happened each week: ruled out, on the report, or missed
    # practice. An "injured week" is one where he was ruled out or missed
    # practice.
    df["_missed"] = df["report_status"].isin(MISSED_GAME_STATUSES)
    df["_on_report"] = df["report_status"] != ""
    df["_dnp"] = df["practice_status"].fillna("").str.strip() == DNP_STATUS
    df["_bad"] = df["_missed"] | df["_dnp"]
    df["_structural"] = (region_report == "structural") | (region_practice == "structural")
    df["_soft_tissue"] = (region_report == "soft_tissue") | (region_practice == "soft_tissue")

    # Adds up each player's season.
    out = df.groupby(["player_id", "season"], as_index=False).agg(
        games_missed=("_missed", "sum"),
        weeks_dnp=("_dnp", "sum"),
        weeks_on_report=("_on_report", "sum"),
        weeks_in_report_file=("_on_report", "size"),
        n_distinct_designations=("report_primary_injury", "nunique"),
        had_structural_injury=("_structural", "any"),
        had_soft_tissue_injury=("_soft_tissue", "any"),
    )
    int_cols = ["games_missed", "weeks_dnp", "weeks_on_report", "weeks_in_report_file",
                "n_distinct_designations", "had_structural_injury", "had_soft_tissue_injury"]
    out[int_cols] = out[int_cols].astype(int)
    # Adds his longest streak of "injured weeks" and whether he ended on one.
    out = out.merge(_severity_shape(df), on=["player_id", "season"], how="left")
    fill = ["max_unavailable_streak", "last_report_unavailable"]
    out[fill] = out[fill].fillna(0).astype(int)
    return out


def _severity_shape(df: pd.DataFrame) -> pd.DataFrame:
    """Find each player's longest streak of injured weeks in a row, and whether
    his last week on the report was one. Missing six straight weeks is very
    different from missing six scattered ones."""
    d = df.sort_values(["player_id", "season", "week"])
    bad = d["_bad"].to_numpy()
    grp = d.groupby(["player_id", "season"], sort=False)
    # Counts injured weeks in a row, starting over after any week that isn't one.
    block = (~pd.Series(bad, index=d.index)).groupby(
        [d["player_id"], d["season"]], sort=False).cumsum()
    run = pd.Series(bad, index=d.index).groupby(
        [d["player_id"], d["season"], block], sort=False).cumsum()
    d = d.assign(_run=run)
    out = d.groupby(["player_id", "season"], as_index=False).agg(
        max_unavailable_streak=("_run", "max"))
    # Checks each player's last week on the report.
    last = grp.tail(1)[["player_id", "season", "_bad"]].rename(
        columns={"_bad": "last_report_unavailable"})
    return out.merge(last, on=["player_id", "season"], how="left")


# Injury history from previous seasons.
FEATURE_COLS = [
    "games_missed_prior_season",
    "games_missed_trailing_3yr",
    "n_distinct_designations_prior_season",
    "had_structural_injury_prior_season",
    "had_soft_tissue_injury_prior_season",
]

# Injuries from the same season as the rest of a player's stats. These can
# explain why he played fewer games that season.
CURRENT_FEATURE_COLS = [
    "injury_games_missed",
    "injury_weeks_dnp",
    "injury_weeks_on_report",
    "injury_max_unavailable_streak",
    "injury_last_report_unavailable",
    "injury_n_distinct_designations",
    "injury_report_present",
    "injury_data_available",
]


def add_current_season_injury_features(
    frame: pd.DataFrame, season_injury_features: pd.DataFrame
) -> pd.DataFrame:
    """Add each player's injuries from that same season."""
    # Looks up each player's season in the injury table.
    sif = season_injury_features.set_index(["player_id", "season"])
    out = frame.copy()
    idx = pd.MultiIndex.from_arrays([out["player_id"], out["season"]])
    hit = sif.reindex(idx).reset_index(drop=True)

    out["injury_data_available"] = (out["season"] >= FIRST_SEASON).astype(int)
    out["injury_report_present"] = hit["weeks_on_report"].notna().to_numpy().astype(int)
    # Copies over the injury numbers, using 0 for players who weren't on it.
    for src, dst in [("games_missed", "injury_games_missed"),
                     ("weeks_dnp", "injury_weeks_dnp"),
                     ("weeks_on_report", "injury_weeks_on_report"),
                     ("max_unavailable_streak", "injury_max_unavailable_streak"),
                     ("last_report_unavailable", "injury_last_report_unavailable"),
                     ("n_distinct_designations", "injury_n_distinct_designations")]:
        out[dst] = hit[src].fillna(0).to_numpy() if src in hit.columns else 0.0
    return out


def add_trailing_injury_history(
    panel: pd.DataFrame,
    season_injury_features: pd.DataFrame,
    trailing_window: int = TRAILING_WINDOW,
) -> pd.DataFrame:
    """Add each player's injury history from the seasons before this one. Players
    with no history get 0."""
    sif = season_injury_features.set_index(["player_id", "season"])
    out = panel.copy()

    # Adds last season's numbers.
    prior = sif.reindex(
        pd.MultiIndex.from_arrays([out["player_id"], out["season"] - 1])
    ).reset_index(drop=True)
    out["games_missed_prior_season"] = prior["games_missed"].fillna(0).to_numpy()
    out["n_distinct_designations_prior_season"] = prior["n_distinct_designations"].fillna(0).to_numpy()
    out["had_structural_injury_prior_season"] = prior["had_structural_injury"].fillna(0).to_numpy()
    out["had_soft_tissue_injury_prior_season"] = prior["had_soft_tissue_injury"].fillna(0).to_numpy()

    # Adds up his missed games over the three seasons before this one.
    trailing_sum = pd.Series(0.0, index=out.index)
    for lag in range(1, trailing_window + 1):
        lagged = sif.reindex(
            pd.MultiIndex.from_arrays([out["player_id"], out["season"] - lag])
        ).reset_index(drop=True)
        trailing_sum = trailing_sum.add(lagged["games_missed"].fillna(0).to_numpy(), fill_value=0.0)
    out["games_missed_trailing_3yr"] = trailing_sum.to_numpy()

    return out


# Saves the finished table so the board doesn't have to rebuild it every time.
ARTIFACT_NAME = "player_season_injury_features"


def artifact_key(through_season: int) -> dict:
    """List everything the saved table depends on."""
    return {
        "seasons": [FIRST_SEASON, int(through_season)],
        "missed_game_statuses": sorted(MISSED_GAME_STATUSES),
        "soft_tissue_keywords": sorted(SOFT_TISSUE_KEYWORDS),
        "structural_keywords": sorted(STRUCTURAL_KEYWORDS),
        "schema": 2,
        "dnp_practice_status": DNP_STATUS,
    }


def load_cached_injury_features(through_season: int) -> pd.DataFrame | None:
    """Load the saved table."""
    from fantasy_football_draft_model import artifacts

    return artifacts.load_frame(ARTIFACT_NAME, artifact_key(through_season))


def build_and_cache_injury_features(through_season: int, force_refresh: bool = False) -> pd.DataFrame:
    """Build the injury table and save it."""
    from fantasy_football_draft_model import artifacts

    reports = load_injury_reports(force_refresh=force_refresh, through_season=through_season)
    feats = build_player_season_injury_features(reports)
    artifacts.save_frame(ARTIFACT_NAME, feats, artifact_key(through_season),
                         note="per-(player, season) games missed / report burden / body-region flags")
    return feats
