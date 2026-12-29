"""
team_context.py: Builds stats about each team's offense, which the model uses
as features for every player on that team.

It measures three things for each team and season, plus how much each one
changed from the year before:
1.  Pace: how many plays the offense runs per game.
2.  Pass rate over expected (PROE): how much more a team passes than you'd
    expect given the situation. This comes from nflfastR's model.
3.  11 personnel rate: how often a team lines up with 1 RB, 1 TE, and 3 WRs.

How it works:
1. First it loads nflverse's play-by-play data.
2. Then it keeps only real run and pass plays, leaving out kneels and spikes.
3. It averages those plays for each team.

Every player on a team gets the same numbers no matter his role.
The data starts in different years: 1999 for pace, 2006 for PROE, and 2016
for personnel.
"""
from __future__ import annotations
import logging
import re

import numpy as np
import pandas as pd
from fantasy_football_draft_model.config import DEFAULT_CONFIG
from fantasy_football_draft_model.data import _fetch

logger = logging.getLogger(__name__)

PBP_BASE = DEFAULT_CONFIG.team_context.pbp_base_url
PARTICIPATION_BASE = DEFAULT_CONFIG.team_context.participation_base_url
PERSONNEL_FIRST_SEASON = DEFAULT_CONFIG.team_context.personnel_first_season
MIN_TEAM_SEASON_PLAYS = DEFAULT_CONFIG.team_context.min_team_season_plays

# The columns to keep from each file.
PBP_KEEP_COLS = [
    "game_id", "season", "week", "season_type", "posteam",
    "play_type", "pass_oe", "qb_kneel", "qb_spike", "play_id",
]
PARTICIPATION_KEEP_COLS = [
    "nflverse_game_id", "play_id", "possession_team", "offense_personnel",
]

# The three stats we are looking at, and how much each one changed from last
# season.
TEAM_CONTEXT_COLS = ["team_proe", "team_pace", "team_personnel_11_rate"]
TEAM_CONTEXT_DELTA_COLS = [f"{c}_delta" for c in TEAM_CONTEXT_COLS]
TEAM_CONTEXT_FEATURE_COLS = TEAM_CONTEXT_COLS + TEAM_CONTEXT_DELTA_COLS


def _load_one_season(base_url: str, cache_prefix: str, season: int, force_refresh: bool,
                      keep_cols: list[str], compression: str | None = None) -> pd.DataFrame | None:
    """Loads one season of a file, keeping only the columns we need."""
    url = base_url.format(season=season)
    ext = ".csv.gz" if compression == "gzip" else ".csv"
    cache_name = f"{cache_prefix}_{season}{ext}"
    try:
        path = _fetch(
            url, cache_name, force_refresh,
            timeout=DEFAULT_CONFIG.team_context.request_timeout,
            max_retries=DEFAULT_CONFIG.team_context.max_retries,
            backoff_factor=DEFAULT_CONFIG.team_context.backoff_factor,
        )
    except Exception as e:
        logger.warning("Skipping %s season %d due to fetch error: %s", cache_prefix, season, e)
        return None
    try:
        header = pd.read_csv(path, nrows=0, compression=compression)
        cols = [c for c in keep_cols if c in header.columns]
        return pd.read_csv(path, compression=compression, usecols=cols, low_memory=False)[cols]
    except Exception as e:
        logger.warning("Could not parse %s season %d (%s) -- skipping.", cache_prefix, season, e)
        return None


def _qualifying_plays(pbp: pd.DataFrame) -> pd.DataFrame:
    """Keeps only run and pass plays, removing kneels and spikes."""
    mask = (
        pbp["play_type"].isin(["pass", "run"])
        & (pbp.get("qb_kneel", 0).fillna(0) == 0)
        & (pbp.get("qb_spike", 0).fillna(0) == 0)
    )
    return pbp[mask].copy()


_PERSONNEL_11_RE_RB = re.compile(r"\b1\s*RB\b")
_PERSONNEL_11_RE_TE = re.compile(r"\b1\s*TE\b")


def is_11_personnel(personnel_str) -> bool | float:
    """Checks if a play used 11 personnel (1 RB, 1 TE, 3 WRs)."""
    if pd.isna(personnel_str) or not str(personnel_str).strip():
        return np.nan
    s = str(personnel_str)
    return bool(_PERSONNEL_11_RE_RB.search(s) and _PERSONNEL_11_RE_TE.search(s))


def build_team_season_pbp_features(pbp: pd.DataFrame) -> pd.DataFrame:
    """Calculates each team's pace and PROE for the season."""
    scrim = _qualifying_plays(pbp)

    # Pace = plays divided by games.
    games_per_team = pbp.groupby(["season", "posteam"])["game_id"].nunique()
    plays_per_team = scrim.groupby(["season", "posteam"]).size()
    pace = (plays_per_team / games_per_team).rename("team_pace")

    # PROE = average of nflfastR's number on every play.
    proe = scrim.dropna(subset=["pass_oe"]).groupby(["season", "posteam"])["pass_oe"].mean().rename("team_proe")

    n_plays = plays_per_team.rename("n_qualifying_plays")

    # Combines them. Drops teams with too few plays.
    out = pd.concat([pace, proe, n_plays], axis=1).reset_index()
    out = out.rename(columns={"posteam": "team"})
    out = out[out["n_qualifying_plays"].fillna(0) >= MIN_TEAM_SEASON_PLAYS]
    return out


def build_team_season_personnel_features(pbp: pd.DataFrame, participation: pd.DataFrame) -> pd.DataFrame:
    """Calculates how often each team used 11 personnel."""
    # Matches each play to the personnel on the field.
    scrim = _qualifying_plays(pbp)[["game_id", "play_id", "season", "posteam"]]
    part = participation[["game_id", "play_id", "offense_personnel"]].drop_duplicates(
        subset=["game_id", "play_id"]
    )
    merged = scrim.merge(part, on=["game_id", "play_id"], how="inner")
    merged["is_11"] = merged["offense_personnel"].apply(is_11_personnel)
    merged = merged.dropna(subset=["is_11"])

    # Averages it for each team, dropping teams with too few plays.
    rate = merged.groupby(["season", "posteam"])["is_11"].mean().rename("team_personnel_11_rate")
    n = merged.groupby(["season", "posteam"]).size().rename("n_personnel_plays")
    out = pd.concat([rate, n], axis=1).reset_index()
    out = out.rename(columns={"posteam": "team"})
    out = out[out["n_personnel_plays"].fillna(0) >= MIN_TEAM_SEASON_PLAYS]
    return out[["team", "season", "team_personnel_11_rate"]]


def _add_deltas(ctx: pd.DataFrame) -> pd.DataFrame:
    """Adds how much each stat changed from the team's previous season."""
    ctx = ctx.sort_values(["team", "season"]).reset_index(drop=True)
    for col in TEAM_CONTEXT_COLS:
        if col not in ctx.columns:
            ctx[col] = np.nan
        ctx[f"{col}_delta"] = ctx[col] - ctx.groupby("team")[col].shift(1)
    return ctx


def build_team_season_context_from_seasons(
    seasons, force_refresh: bool = False, include_personnel: bool = True
) -> pd.DataFrame:
    """Builds the full table of team stats by season."""
    parts = []
    for season in seasons:
        # Loads regular season plays.
        pbp = _load_one_season(PBP_BASE, "pbp", season, force_refresh,
                                PBP_KEEP_COLS, compression="gzip")
        if pbp is None or not len(pbp):
            continue
        if "season_type" in pbp.columns:
            pbp = pbp[pbp["season_type"] == "REG"]
        if not len(pbp):
            continue

        feats = build_team_season_pbp_features(pbp)[["team", "season", "team_pace", "team_proe"]]

        # Adds the personnel rate for all seasons we have data for.
        if include_personnel and season >= PERSONNEL_FIRST_SEASON:
            part = _load_one_season(PARTICIPATION_BASE, "pbp_participation", season,
                                     force_refresh, PARTICIPATION_KEEP_COLS)
            if part is not None and len(part):
                part = part.rename(columns={"nflverse_game_id": "game_id"})
                pers = build_team_season_personnel_features(pbp, part)
                feats = feats.merge(pers, on=["team", "season"], how="left")
        if "team_personnel_11_rate" not in feats.columns:
            feats["team_personnel_11_rate"] = np.nan

        parts.append(feats)
        logger.info("team_context: aggregated %d (season %d), %d team-seasons",
                     len(pbp), season, len(feats))

    if not parts:
        raise RuntimeError(
            "No play-by-play seasons could be aggregated -- check your network connection "
            "and verify that data_cache/ isn't full of empty or corrupted downloads."
        )
    # Combines seasons and adds yearly changes.
    return _add_deltas(pd.concat(parts, ignore_index=True))


# Saves the finished table.
ARTIFACT_NAME = "team_season_context"


def artifact_key(seasons) -> dict:
    """Lists everything the saved table depends on."""
    ss = list(seasons)
    return {
        "seasons": [min(ss), max(ss)] if ss else [],
        "min_team_season_plays": MIN_TEAM_SEASON_PLAYS,
        "personnel_first_season": PERSONNEL_FIRST_SEASON,
    }


def load_cached_team_context(seasons) -> pd.DataFrame | None:
    """Loads the saved table."""
    from fantasy_football_draft_model import artifacts

    return artifacts.load_frame(ARTIFACT_NAME, artifact_key(seasons))


def build_and_cache_team_context(seasons, force_refresh: bool = False) -> pd.DataFrame:
    """Builds the team table and saves it."""
    from fantasy_football_draft_model import artifacts

    ctx = build_team_season_context_from_seasons(seasons, force_refresh=force_refresh)
    artifacts.save_frame(ARTIFACT_NAME, ctx, artifact_key(seasons),
                         note="team-season pace/PROE/11-personnel + YoY deltas, from nflverse pbp")
    return ctx


def add_team_context_features(panel: pd.DataFrame, team_context: pd.DataFrame,
                               team_col: str = "recent_team", season_col: str = "season") -> pd.DataFrame:
    """Adds each team's stats to its players."""
    out = panel.merge(
        team_context, left_on=[team_col, season_col], right_on=["team", "season"], how="left",
        suffixes=("", "_team_ctx_dup"),
    )
    if "team" in out.columns and team_col != "team":
        out = out.drop(columns=["team"])
    if season_col != "season" and "season" in out.columns:
        out = out.drop(columns=["season"])

    # Fills missing cells with the median.
    for col in TEAM_CONTEXT_FEATURE_COLS:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out[f"{col}_missing"] = out[col].isna().astype(int)
        med = out[col].median()
        out[col] = out[col].fillna(med if pd.notna(med) else 0.0)

    return out
