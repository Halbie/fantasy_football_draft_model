"""
scheme_data.py: Tracks each team's offensive scheme (like West Coast or Air
Coryell), and flags when a player's scheme changes.

The schemes come from scheme_data.csv, which has one row per team per season.
The data came from Pro Football Reference.

It gives the model three things about each player:
1.  Whether his team changed schemes since last season.
2.  Whether he switched teams.
3.  Whether the team he switched to runs a different scheme than his old one.

I only used these yes or no flags instead of giving each scheme its own feature.
Some schemes only show up a few times, so the model couldn't learn much from them.
"""
from __future__ import annotations
import os

import pandas as pd

from fantasy_football_draft_model import paths

# Looks for the scheme table in data_cache/ first, then in the main folder.
_CSV_CANDIDATES = (
    os.path.join(paths.CACHE_DIR, "scheme_data.csv"),
    os.path.join(paths.ROOT, "scheme_data.csv"),
)


def _default_csv_path() -> str:
    for p in _CSV_CANDIDATES:
        if os.path.exists(p):
            return p
    return _CSV_CANDIDATES[0]


CSV_PATH = _default_csv_path()

# The columns it adds.
SCHEME_CHANGE_COL = "scheme_changed"
MISMATCH_COL = "new_team_scheme_mismatch"
SWITCH_COL = "team_switched"
SCHEME_FEATURE_COLS = [
    SCHEME_CHANGE_COL, f"{SCHEME_CHANGE_COL}_missing",
    SWITCH_COL,
    MISMATCH_COL, f"{MISMATCH_COL}_missing",
]


def load_scheme_data(path: str | None = None) -> pd.DataFrame:
    """Loads the scheme table."""
    path = _default_csv_path() if path is None else path
    df = pd.read_csv(path, dtype={"season": int})
    df = df.dropna(subset=["scheme_family"])
    df["scheme_family"] = df["scheme_family"].astype(str).str.strip()
    return df[["team", "season", "scheme_family", "confidence"]]


def _prior_team_lookup(stats_history: pd.DataFrame, team_col: str) -> pd.DataFrame:
    """Finds the team each player was on the season before."""
    hist = stats_history[["player_id", "season", team_col]].dropna(subset=[team_col]).drop_duplicates(
        subset=["player_id", "season"], keep="last"
    )
    hist = hist.rename(columns={team_col: "prior_team"})
    hist["season"] = hist["season"] + 1  # Moves each row up to the next season.
    return hist


def add_scheme_features(
    panel: pd.DataFrame,
    scheme_df: pd.DataFrame,
    stats_history: pd.DataFrame,
    team_col: str = "recent_team",
) -> pd.DataFrame:
    """Adds the scheme flags to each player's season. If a scheme is missing from the
    table, the flag is 0 and a second column marks it as missing."""
    # Adds the scheme of the player's team this season.
    out = panel.merge(
        scheme_df[["team", "season", "scheme_family"]],
        left_on=[team_col, "season"], right_on=["team", "season"], how="left",
        suffixes=("", "_scheme_dup"),
    )
    if "team" in out.columns and team_col != "team":
        out = out.drop(columns=["team"])

    # Adds that same team's scheme last season.
    prior_scheme = scheme_df[["team", "season", "scheme_family"]].copy()
    prior_scheme["season"] = prior_scheme["season"] + 1
    prior_scheme = prior_scheme.rename(columns={"scheme_family": "prior_scheme_family"})
    out = out.merge(
        prior_scheme, left_on=[team_col, "season"], right_on=["team", "season"], how="left",
        suffixes=("", "_prior_dup"),
    )
    if "team" in out.columns and team_col != "team":
        out = out.drop(columns=["team"])

    # Flags whether the team changed schemes.
    out[f"{SCHEME_CHANGE_COL}_missing"] = (
        out["scheme_family"].isna() | out["prior_scheme_family"].isna()
    ).astype(int)
    out[SCHEME_CHANGE_COL] = (
        out["scheme_family"].notna() & out["prior_scheme_family"].notna()
        & (out["scheme_family"] != out["prior_scheme_family"])
    ).astype(int)

    # Flags whether the player switched teams.
    prior_team = _prior_team_lookup(stats_history, team_col)
    out = out.merge(prior_team, on=["player_id", "season"], how="left")

    out[SWITCH_COL] = (
        out["prior_team"].notna() & out[team_col].notna()
        & (out["prior_team"] != out[team_col])
    ).astype(int)

    # Adds his old team's scheme last season.
    old_team_scheme = scheme_df[["team", "season", "scheme_family"]].rename(
        columns={"team": "prior_team", "scheme_family": "old_team_scheme_family"}
    )
    old_team_scheme_prior_season = old_team_scheme.copy()
    old_team_scheme_prior_season["season"] = old_team_scheme_prior_season["season"] + 1
    out = out.merge(old_team_scheme_prior_season, on=["prior_team", "season"], how="left")

    # Flags whether he switched into a different scheme.
    both_known = out["scheme_family"].notna() & out["old_team_scheme_family"].notna()
    out[f"{MISMATCH_COL}_missing"] = (out[SWITCH_COL] == 1) & ~both_known
    out[f"{MISMATCH_COL}_missing"] = out[f"{MISMATCH_COL}_missing"].astype(int)
    out[MISMATCH_COL] = (
        (out[SWITCH_COL] == 1) & both_known
        & (out["scheme_family"] != out["old_team_scheme_family"])
    ).astype(int)

    out = out.drop(columns=["scheme_family", "prior_scheme_family", "prior_team",
                             "old_team_scheme_family"], errors="ignore")
    return out


ROOKIE_SCHEME_FEATURE_COLS = [SCHEME_CHANGE_COL, f"{SCHEME_CHANGE_COL}_missing"]


def add_rookie_scheme_features(
    pool: pd.DataFrame,
    scheme_df: pd.DataFrame | None,
    team_col: str = "latest_team",
    season_col: str = "draft_year",
) -> pd.DataFrame:
    """Does the same for rookies, checking if the team that drafted him changed
    schemes that year."""
    out = pool.copy()
    if scheme_df is None or not len(scheme_df) or team_col not in out.columns or season_col not in out.columns:
        out[SCHEME_CHANGE_COL] = 0
        out[f"{SCHEME_CHANGE_COL}_missing"] = 1
        return out

    cur = scheme_df[["team", "season", "scheme_family"]].rename(
        columns={"team": team_col, "season": season_col}
    )
    prior = cur.copy()
    prior[season_col] = prior[season_col] + 1
    prior = prior.rename(columns={"scheme_family": "prior_scheme_family"})

    out = out.merge(cur, on=[team_col, season_col], how="left")
    out = out.merge(prior, on=[team_col, season_col], how="left")

    out[f"{SCHEME_CHANGE_COL}_missing"] = (
        out["scheme_family"].isna() | out["prior_scheme_family"].isna()
    ).astype(int)
    out[SCHEME_CHANGE_COL] = (
        out["scheme_family"].notna() & out["prior_scheme_family"].notna()
        & (out["scheme_family"] != out["prior_scheme_family"])
    ).astype(int)
    out = out.drop(columns=["scheme_family", "prior_scheme_family"], errors="ignore")
    return out
