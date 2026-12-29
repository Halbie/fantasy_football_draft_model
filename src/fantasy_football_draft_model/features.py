"""
features.py: Turns raw nfl season stats into rows for the model to train on.

Each row is one player-season. The model uses this season's stats to predict
next season's PPR points per game. I used rates (per game, per target, per
carry, shares) instead of season totals.

Small samples are noisy, so I shrank each rate toward the median for that
position and season using Empirical Bayes shrinkage:

    w = exposure / (exposure + M)
    shrunk = w * raw + (1 - w) * position_season_median

1. Estimate M for each feature: M is how much exposure it takes before a
   stat is more signal than noise. A per-game stat and a per-play efficiency
   stat stabilize at very different rates, so each one got its own M.
2. I measured per-game stats in games, and per-play
   stats in attempts, carries or targets (FEATURE_EXPOSURE_COL).
3. Each position was fit on its own. For instance, a QB's and an RB's
   rushing stats are entirely different, so I estimated M separately for them.
4. Fall back when needed: If it can't estimate M, it uses
   PRIOR_GAMES_WEIGHT and prints that it's a fallback.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import pandas as pd
from fantasy_football_draft_model.config import DEFAULT_CONFIG
from fantasy_football_draft_model.team_context import (
    TEAM_CONTEXT_FEATURE_COLS, add_team_context_features,
)
from fantasy_football_draft_model.scheme_data import SCHEME_FEATURE_COLS, add_scheme_features

POSITIONS = ["QB", "RB", "WR", "TE"]
MIN_GAMES = 4

# The minimum per-game opportunity a row needs before we use it at all, for
# positions where games alone isn't enough.
#
# nflverse counts a game for a backup QB who takes three snaps in garbage
# time, so a QB can clear MIN_GAMES without really playing. His points per
# game are then near zero regardless of how good he is.
# These rows caused the twelve biggest misses in the QB backtest.
# ex. Mitchell Trubisky 2021, 1.62 PPG in 5 games.
#
# I set it at 8 attempts per game, about a quarter of a starter's workload.
# That's low enough to keep every real starter and mid-season
# replacement, and only removes QBs who didn't really play. Positions not
# listed here only use MIN_GAMES, since for RB, WR and TE games played and
# opportunity already go together.
POSITION_MIN_EXPOSURE_PER_GAME: dict[str, tuple[str, float]] = {
    "QB": ("attempts", 8.0),
}

# The M to fall back on if it can't estimate a feature's M (from config.py).
PRIOR_GAMES_WEIGHT = DEFAULT_CONFIG.features.prior_games_weight

# Production rises and then falls with age, so I included age and age squared
# to let the model fit a curve instead of a straight line. I centered age at
# 27, roughly the commonly cited NFL peak, before squaring.
# Centered, age_sq measures how far a player is from his prime in either direction.
AGE_CENTER = 27.0

# I add an `undrafted` flag, so the model can learn a separate adjustment for undrafted free agents.
BASE_FEATURES = ["age", "age_sq", "experience", "games", "ppr_ppg", "draft_round", "draft_pick", "undrafted"]

# Team offense features: pace, pass rate, personnel (team_context.py), and
# scheme changes (scheme_data.py). Each position gets its own weight for each of these features.
CONTEXT_FEATURES = TEAM_CONTEXT_FEATURE_COLS + SCHEME_FEATURE_COLS
BASE_FEATURES = BASE_FEATURES + CONTEXT_FEATURES

# The full feature list for each position's model.
POS_FEATURES = {
    "QB": BASE_FEATURES + [
        "att_pg", "cmp_pg", "pass_yds_pg", "pass_td_pg", "int_pg",
        "pass_epa_per_att", "cpoe", "cpoe_missing", "carries_pg", "rush_yds_pg",
        "rush_td_pg",
    ],
    "RB": BASE_FEATURES + [
        "carries_pg", "rush_yds_pg", "rush_td_pg", "rush_epa_per_carry",
        "tgt_pg", "rec_pg", "rec_yds_pg", "rec_td_pg", "target_share", "wopr",
    ],
    "WR": BASE_FEATURES + [
        "tgt_pg", "rec_pg", "rec_yds_pg", "rec_td_pg", "rec_epa_per_tgt",
        "target_share", "air_yards_share", "wopr", "racr",
    ],
    "TE": BASE_FEATURES + [
        "tgt_pg", "rec_pg", "rec_yds_pg", "rec_td_pg", "rec_epa_per_tgt",
        "target_share", "air_yards_share", "wopr",
    ],
}

# Features that get Empirical Bayes shrinkage.
RATE_FEATURES = [
    "ppr_ppg", "att_pg", "cmp_pg", "pass_yds_pg", "pass_td_pg", "int_pg",
    "pass_epa_per_att", "cpoe", "carries_pg", "rush_yds_pg", "rush_td_pg",
    "rush_epa_per_carry", "tgt_pg", "rec_pg", "rec_yds_pg", "rec_td_pg",
    "rec_epa_per_tgt", "target_share", "air_yards_share", "wopr", "racr"
]

# The exposure unit for each feature.
#
# A per-game stat like att_pg averages over games, so games is the right
# measure. But a per-play stat like rec_epa_per_tgt or target_share depends
# on how many targets a player got, not how many games he played. A 4-game
# season with 40 targets tells you as much as a 17-game season with 40
# targets.
FEATURE_EXPOSURE_COL = {
    "cpoe": "attempts",
    "pass_epa_per_att": "attempts",
    "rush_epa_per_carry": "carries",
    "rec_epa_per_tgt": "targets",
    "target_share": "targets",
    "air_yards_share": "targets",
    "wopr": "targets",
    "racr": "targets",
}

# The minimum exposure a row needs before we use it to estimate M, for
# features measured in attempts, carries, or targets.
#
# A ratio with a tiny denominator can blow up (one season had 90 EPA per
# target on a couple of targets). The estimator squares deviations, so
# one row like that could outweigh thousands of normal ones. 10 was a judgment
# call and I purposely set it low. The results barely changed between 5 and 20.
# Games-based features already have their own floor (MIN_GAMES), so this
# isn't applied to games.
MIN_EXPOSURE_FOR_M = 10

# The highest M can go, as a safety limit. It's well above every real
# estimate (the largest was around 1,100 carries for rush_epa_per_carry),
# so it shouldn't get hit.
M_CEILING = 2000.0


def _safe_div(a, b):
    """Divide, returning NaN instead of an error where b is 0."""
    return a / b.replace(0, np.nan)


def _causal_position_median(df: pd.DataFrame, col: str) -> pd.Series:
    """The median of `col` for each position, using only the same season and
    earlier seasons. It's the fallback when a position-season has too few
    rows for its own median.
    """
    ordered = df[["position", "season", col]].sort_values("season")
    causal = ordered.groupby("position")[col].expanding().median().reset_index(level=0, drop=True)
    return causal.reindex(df.index)


@dataclass(frozen=True)
class StabilizationEstimate:
    """`source` tells you whether M was actually estimated or is just a fallback.
    """
    M: float
    source: str          # "estimated" | "no_signal" | "fallback:<reason>" | "clipped_*"
    sigma_noise_sq: float | None = None
    sigma_true_sq: float | None = None
    n_rows: int = 0
    n_players: int = 0

    @property
    def is_estimate(self) -> bool:
        """True unless M is a fallback."""
        return not self.source.startswith("fallback")


def _estimate_stabilization_M(
    df: pd.DataFrame,
    col: str,
    games_col: str = "games",
    player_col: str = "player_id",
    # Minimum number of players with 2+ seasons, from config.py.
    min_players: int = DEFAULT_CONFIG.features.min_players_for_stabilization,
    min_exposure: float = 1.0,
    floor: float = 1.0,
    ceiling: float = M_CEILING,
    detail: bool = False,
):
    """Estimate a feature's M.

    Returns a float by default, or a `StabilizationEstimate` with
    `detail=True`.

    Comparing players with different games played
    doesn't work, because players with 16 games are mostly starters and
    players with 4 are mostly backups. So I measured both kinds of variance
    within each player's own seasons, using a standard random-effects model:

        x_ij = theta_i + e_ij,   Var(e_ij) = sigma_noise^2 / w_ij

    where i is the player, j his season, theta_i his true talent, and w_ij
    that season's exposure.

    1. How much did a player's seasons vary around his own
       average:

           sigma_noise^2 = sum w_ij (x_ij - xbar_i)^2 / (N - k)

       with N seasons and k players. Low-exposure seasons get very little weight.

    2. How much do players' averages differ beyond what noise
       explains. It weights each player by how precisely we know his
       average, u_i = W_i / sigma_noise^2:

           Q = sum u_i (xbar_i - xbar_w)^2
           C = sum u_i - sum u_i^2 / sum u_i
           sigma_true^2 = max(0, (Q - (k - 1)) / C)

    3. M = sigma_noise^2 / sigma_true^2. The exposure where noise and talent
       variance are equal, so shrinkage pulls a player at M exposure halfway.

    Two outcomes that aren't regular estimates:
      - No signal: If there's no talent variance beyond noise, it returns the
        ceiling, meaning it shrinks this feature as much as possible.
      - Fallback: If it can't do the math at all because there are too few players with
        repeat seasons, it returns PRIOR_GAMES_WEIGHT and flags it.
    """
    d = df[[player_col, col, games_col]].dropna().copy()
    # Drops rows with too little exposure (see MIN_EXPOSURE_FOR_M).
    d = d[d[games_col] >= max(float(min_exposure), np.nextafter(0.0, 1.0))]
    # Keep only players with at least 2 seasons, since within-player
    # variance needs repeat seasons.
    d = d[d.groupby(player_col)[col].transform("size") >= 2]
    n_players = int(d[player_col].nunique())

    # Packages a result as a float, or as a StabilizationEstimate if detail=True.
    def _out(M, source, sn=None, st=None):
        est = StabilizationEstimate(float(M), source, sn, st, len(d), n_players)
        return est if detail else est.M

    # Not enough repeat players to estimate anything.
    if n_players < min_players:
        return _out(PRIOR_GAMES_WEIGHT, "fallback:too_few_repeat_players")

    # Each season's exposure (w) and stat value (x), plus each player's total
    # exposure (W) and exposure-weighted total (S).
    w = d[games_col].to_numpy(dtype=float)
    x = d[col].to_numpy(dtype=float)
    d["_wx"] = w * x
    W = d.groupby(player_col)[games_col].transform("sum").to_numpy(dtype=float)
    S = d.groupby(player_col)["_wx"].transform("sum").to_numpy(dtype=float)

    n_rows = len(d)
    # Noise variance: weighted spread of each season around the player's own
    # average, divided by N - k.
    sigma_noise_sq = float(np.sum(w * (x - S / W) ** 2) / (n_rows - n_players))
    if not np.isfinite(sigma_noise_sq) or sigma_noise_sq <= 0:
        return _out(PRIOR_GAMES_WEIGHT, "fallback:degenerate_noise_estimate")

    # One row per player: total exposure and average.
    per = d.assign(_W=W, _S=S).groupby(player_col)[["_W", "_S"]].first()
    player_totals = per["_W"].to_numpy(dtype=float)
    player_means = (per["_S"] / per["_W"]).to_numpy(dtype=float)

    # Talent variance with DerSimonian-Laird.
    u = player_totals / sigma_noise_sq          # 1 / Var(player mean)
    u_sum = float(np.sum(u))
    grand_mean = float(np.sum(u * player_means) / u_sum)
    Q = float(np.sum(u * (player_means - grand_mean) ** 2))
    C = u_sum - float(np.sum(u ** 2)) / u_sum
    if not np.isfinite(Q) or not np.isfinite(C) or C <= 0:
        return _out(PRIOR_GAMES_WEIGHT, "fallback:degenerate_between_estimate",
                    sigma_noise_sq)

    sigma_true_sq = max(0.0, (Q - (n_players - 1)) / C)
    if sigma_true_sq <= 0:
        # If no talent variance beyond noise, shrink as much as possible.
        return _out(ceiling, "no_signal", sigma_noise_sq, sigma_true_sq)

    # M is noise over talent.
    raw_M = sigma_noise_sq / sigma_true_sq
    if raw_M > ceiling:
        return _out(ceiling, "clipped_at_ceiling", sigma_noise_sq, sigma_true_sq)
    if raw_M < floor:
        return _out(floor, "clipped_at_floor", sigma_noise_sq, sigma_true_sq)
    return _out(raw_M, "estimated", sigma_noise_sq, sigma_true_sq)


def apply_empirical_bayes_shrinkage(df: pd.DataFrame, fit_seasons_max: int | None = None,
                                     verbose: bool = True) -> pd.DataFrame:
    """Shrink each stat toward the median for its position and season,
    using the M estimated for each feature and each position.

    fit_seasons_max: If given, it estimates M using only seasons up to this
    one.

    Fit per position: Pooling different positions causes inconsistent Ms.
    It only uses the pooled M for a feature if one position doesn't have
    enough data, and only uses PRIOR_GAMES_WEIGHT if the pooled one fails too.

    Prints each M with a note on how it was calculated (estimated, pooled,
    fallback, ...).
    """
    df = df.copy()
    # Which positions use each feature.
    feature_positions = {
        feat: [pos for pos in POSITIONS if feat in POS_FEATURES[pos]]
        for feat in RATE_FEATURES
    }

    # Build the position masks once, since they don't change in the loop.
    pos_masks = {pos: (df["position"] == pos).to_numpy() for pos in POSITIONS}
    season_ok = (None if fit_seasons_max is None
                 else (df["season"] <= fit_seasons_max).to_numpy())

    if verbose:
        print("  Empirical Bayes stabilization points "
              "(per-feature x per-position M, in each feature's own exposure unit):")
    # Estimate M and apply shrinkage for one feature at a time.
    for col in RATE_FEATURES:
        if col not in df.columns:
            continue

        # Pick the feature's unit. Default to games.
        exposure_col = FEATURE_EXPOSURE_COL.get(col, "games")
        if exposure_col not in df.columns:
            exposure_col = "games"

        # Take the rows from positions that use this feature, limited to the
        # fitting seasons if you passed fit_seasons_max.
        relevant_pos = feature_positions[col]
        narrow = df[["player_id", "position", "season", col, exposure_col]]
        in_scope = np.logical_or.reduce([pos_masks[p] for p in relevant_pos])
        if season_ok is not None:
            in_scope = in_scope & season_ok
        fit_scope = narrow[in_scope]

        # Games already have a floor (MIN_GAMES). Other exposure units use
        # MIN_EXPOSURE_FOR_M.
        min_exposure = 1.0 if exposure_col == "games" else MIN_EXPOSURE_FOR_M

        # Estimate M pooled across positions and for each position individually.
        pooled = _estimate_stabilization_M(fit_scope, col, games_col=exposure_col,
                                            min_exposure=min_exposure, detail=True)
        parts = []
        for pos in relevant_pos:
            est = _estimate_stabilization_M(
                fit_scope[fit_scope["position"] == pos], col,
                games_col=exposure_col, min_exposure=min_exposure, detail=True)
            if not est.is_estimate and pooled.is_estimate:
                # Use the pooled M if this position alone can't support an
                # estimate.
                est = StabilizationEstimate(pooled.M, f"pooled:{pooled.source}",
                                            pooled.sigma_noise_sq, pooled.sigma_true_sq,
                                            pooled.n_rows, pooled.n_players)

            # Apply the shrinkage to this position.
            mask = pos_masks[pos]
            scope = narrow[mask]
            if not len(scope):
                continue
            # Weight on the player's own stat: exposure / (exposure + M).
            exposure = scope[exposure_col].fillna(0.0)
            w = exposure / (exposure + est.M)
            # Shrink toward the median for that position and season.
            prior = scope.groupby(["season", "position"])[col].transform("median")
            # If a position-season has no median, use the past-seasons median
            # instead, and 0 as a last resort.
            if prior.isna().any():
                prior = prior.fillna(_causal_position_median(scope, col))
            prior = prior.fillna(0)
            df.loc[mask, col] = w * scope[col] + (1.0 - w) * prior

            # Note for the console line showing where M came from.
            note = {
                "estimated": "",
                "no_signal": "!nosignal",
                "clipped_at_ceiling": "!ceil",
                "clipped_at_floor": "!floor",
            }.get(est.source, "!POOLED" if est.source.startswith("pooled")
                  else "!FALLBACK")
            parts.append(f"{pos}={est.M:.1f}{note}(n={est.n_players})")

        if verbose:
            print(f"    {col:<20} {exposure_col:<9} " + "  ".join(parts))

    return df


def apply_position_min_exposure(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Drop anything below the position's per-game opportunity floor (see
    POSITION_MIN_EXPOSURE_PER_GAME). Right now this only affects QBs.

    add_rate_features runs this first, so it keeps these rows out of the
    training rows, their labels, the shrinkage medians, the rookie panel, and
    the draft board.
    """
    if not POSITION_MIN_EXPOSURE_PER_GAME:
        return df
    # Mark which rows to keep, position by position.
    keep = pd.Series(True, index=df.index)
    for pos, (col, per_game) in POSITION_MIN_EXPOSURE_PER_GAME.items():
        mask = df["position"] == pos
        if not mask.any():
            continue
        if col not in df.columns:
            # Skip the filter if the opportunity column isn't there.
            continue
        # Per-game rate, keeping rows at or above the floor.
        rate = df.loc[mask, col].fillna(0.0) / df.loc[mask, "games"].replace(0, np.nan)
        keep.loc[mask] = rate.fillna(0.0) >= per_game
        if verbose:
            dropped = int((~keep.loc[mask]).sum())
            print(f"  {pos}: dropped {dropped} of {int(mask.sum())} season rows "
                  f"below {per_game:g} {col}/game")
    return df[keep].copy()


def add_rate_features(stats: pd.DataFrame, bio: pd.DataFrame, fit_seasons_max: int | None = None,
                       verbose: bool = True) -> pd.DataFrame:
    """Build every feature from the raw season stats and player bios.

    Filters to real seasons, turns totals into rates, applies shrinkage, and
    adds age, experience, and draft capital. `fit_seasons_max` limits which
    seasons to estimate M from (see apply_empirical_bayes_shrinkage).
    """
    # Keep QB/RB/WR/TE seasons with at least MIN_GAMES games, then apply the
    # QB attempts floor.
    df = stats.copy()
    df = df[df["position"].isin(POSITIONS) & (df["games"] >= MIN_GAMES)].copy()
    df = apply_position_min_exposure(df, verbose=verbose)

    # Turn season totals into per-game and per-play rates.
    g = df["games"]
    df["ppr_ppg"] = _safe_div(df["fantasy_points_ppr"], g)
    df["att_pg"] = _safe_div(df["attempts"], g)
    df["cmp_pg"] = _safe_div(df["completions"], g)
    df["pass_yds_pg"] = _safe_div(df["passing_yards"], g)
    df["pass_td_pg"] = _safe_div(df["passing_tds"], g)
    df["int_pg"] = _safe_div(df["passing_interceptions"], g)
    df["pass_epa_per_att"] = _safe_div(df["passing_epa"], df["attempts"].replace(0, np.nan))
    # CPOE doesn't exist before 2006, when nflverse's completion model starts.
    # It flags those seasons with cpoe_missing and leaves cpoe blank
    # so the missing years don't affect M. It fills it
    # with 0 at the end, and the flag tells the model it was never measured.
    df["cpoe_missing"] = df["passing_cpoe"].isna().astype(int)
    df["cpoe"] = df["passing_cpoe"]
    df["carries_pg"] = _safe_div(df["carries"], g)
    df["rush_yds_pg"] = _safe_div(df["rushing_yards"], g)
    df["rush_td_pg"] = _safe_div(df["rushing_tds"], g)
    df["rush_epa_per_carry"] = _safe_div(df["rushing_epa"], df["carries"].replace(0, np.nan))
    df["tgt_pg"] = _safe_div(df["targets"], g)
    df["rec_pg"] = _safe_div(df["receptions"], g)
    df["rec_yds_pg"] = _safe_div(df["receiving_yards"], g)
    df["rec_td_pg"] = _safe_div(df["receiving_tds"], g)
    df["rec_epa_per_tgt"] = _safe_div(df["receiving_epa"], df["targets"].replace(0, np.nan))
    # Share stats are 0 if there's no data.
    df["target_share"] = df["target_share"].fillna(0)
    df["air_yards_share"] = df["air_yards_share"].fillna(0)
    df["wopr"] = df["wopr"].fillna(0)
    df["racr"] = df["racr"].fillna(0)

    # Save the raw points per game before shrinkage.
    df["ppr_ppg_raw"] = df["ppr_ppg"].copy()

    # Shrink the small-sample rate stats.
    df = apply_empirical_bayes_shrinkage(df, fit_seasons_max=fit_seasons_max, verbose=verbose)

    # Add the bio columns we don't already have.
    bio_cols = ["player_id"] + [c for c in bio.columns if c != "player_id" and c not in df.columns]
    df = df.merge(bio[bio_cols], on="player_id", how="left")
    # Age in that season.
    df["birth_year"] = pd.to_datetime(df["birth_date"], errors="coerce").dt.year
    df["age"] = df["season"] - df["birth_year"]

    # Auto fill any missing ages with the position-season median, then the position
    # median.
    season_pos_median = df.groupby(["season", "position"])["age"].transform("median")
    df["age"] = df["age"].fillna(season_pos_median)
    df["age"] = df["age"].fillna(df.groupby("position")["age"].transform("median"))

    # Squared distance from age 27.
    df["age_sq"] = (df["age"] - AGE_CENTER) ** 2

    # Years in the league, 0 for rookies.
    df["experience"] = (df["season"] - df["rookie_season"]).clip(lower=0)
    df["experience"] = df["experience"].fillna(0)

    # Set the undrafted flag.
    df["undrafted"] = df["draft_round"].isna().astype(int)

    for col in ("draft_round", "draft_pick"):
        if df[col].isna().any():
            df[col] = df[col].fillna(_causal_position_median(df, col))
    # For the first season there is no median, so it uses the overall median.
    df["draft_round"] = df["draft_round"].fillna(df["draft_round"].median())
    df["draft_pick"] = df["draft_pick"].fillna(df["draft_pick"].median())

    # Fill the per-play efficiency stats with 0 where they're missing.
    for col in ["pass_epa_per_att", "rush_epa_per_carry", "rec_epa_per_tgt", "cpoe"]:
        df[col] = df[col].fillna(0)

    return df


def add_context_features(
    df: pd.DataFrame,
    stats_history: pd.DataFrame,
    team_context_df: pd.DataFrame | None,
    scheme_df: pd.DataFrame | None,
    team_col: str = "recent_team",
) -> pd.DataFrame:
    """Add the team offense features (CONTEXT_FEATURES) to `df`.

    `stats_history` is the raw stats table.
    """
    out = df.copy()

    # Team context features.
    if team_context_df is not None and len(team_context_df):
        out = add_team_context_features(out, team_context_df, team_col=team_col)
    else:
        for col in TEAM_CONTEXT_FEATURE_COLS:
            out[col] = 0.0

    # Scheme features.
    if scheme_df is not None and len(scheme_df):
        out = add_scheme_features(out, scheme_df, stats_history, team_col=team_col)
    else:
        for col in SCHEME_FEATURE_COLS:
            out[col] = 0

    return out


def build_supervised_panel(df: pd.DataFrame, position: str) -> pd.DataFrame:
    """Build one position's training rows: this season's features (X), next
    season's points per game (y), and identifying columns."""
    pos_df = df[df["position"] == position].copy()
    # Use the raw points per game for labels.
    nxt = pos_df[["player_id", "season", "ppr_ppg_raw", "games"]].copy()
    nxt["season"] = nxt["season"] - 1  # shift back a season to line up with the features
    nxt = nxt.rename(columns={"ppr_ppg_raw": "label_ppg", "games": "label_games"})

    # Keep players who played both seasons, with at least MIN_GAMES the next
    # season, and drop rows missing any feature.
    panel = pos_df.merge(nxt, on=["player_id", "season"], how="inner")
    panel = panel[panel["label_games"] >= MIN_GAMES].copy()

    feats = POS_FEATURES[position]
    panel = panel.dropna(subset=feats + ["label_ppg"])
    return panel


def latest_season_inputs(df: pd.DataFrame, position: str, season: int) -> pd.DataFrame:
    """Feature rows for the most recent season, used to project next season."""
    pos_df = df[(df["position"] == position) & (df["season"] == season)].copy()
    feats = POS_FEATURES[position]
    pos_df = pos_df.dropna(subset=feats)

    # Drop anyone whose bio says he last played before this
    # season, meaning they are retired. If more than 20% look retired,
    # the bio data is probably stale, so it skips the filter and warns you.
    if "last_season" in pos_df.columns and len(pos_df):
        stale_mask = pos_df["last_season"].notna() & (pos_df["last_season"] < season)
        stale_frac = stale_mask.mean()
        if stale_frac > 0.20:
            print(f"  WARNING ({position}): {stale_frac:.0%} of {season} players have a bio "
                  f"last_season before {season}. Skipping retired-player filter for {position}.")
        elif stale_mask.any():
            name_col = "player_display_name" if "player_display_name" in pos_df.columns else "player_name"
            dropped = pos_df.loc[stale_mask, name_col].astype(str).tolist()
            print(f"  Dropping {stale_mask.sum()} {position}(s) not on roster past "
                  f"{int(pos_df.loc[stale_mask, 'last_season'].max())}: {', '.join(dropped)}")
            pos_df = pos_df[~stale_mask]

    return pos_df