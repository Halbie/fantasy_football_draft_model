"""
valuation.py: Turns per-game projections into season totals, value over
replacement (VOR), and tiers.

1. Projects games played. A per-position model of next-season games from either age
   (fit_age_games_model), or the durability model, whichever tests better.
2. Builds season projections. Points per game times games, with a floor and
   ceiling for each player (build_projections).
3. Finds replacement level value. It simulates every team filling its starting
   lineup, including FLEX, and uses the best player left at each position
   (_simulate_replacement_levels).
4. Calculates and assigns tiers. A tier break is a gap between two players that's big enough to
   matter and stands out from the gaps around it (assign_tiers).
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from fantasy_football_draft_model.config import DEFAULT_CONFIG
from sklearn.isotonic import IsotonicRegression

# The smallest VOR gap worth starting a new tier over, in points per game.
# compute_tier_gaps converts it to season points.
#
# I originally used the model's prediction error as the threshold, but that
# was 44-64 points while the gaps between neighboring players are usually
# a few points at most. Almost no gap cleared it, so every position came out as one
# tier.
#
# Now I set it at a quarter of a point per game (about 4 points a season), which
# is about the smallest difference a drafter can act on.
MIN_TIER_GAP_PPG = 0.25

# The widest a single tier can span, in points per game.
#
# The test in _detect_tier_breaks looks for gaps that stand out from their
# neighbors. At the top of a board every gap is big, so none of them stand out,
# and the top six RBs came out as one tier from 141 VOR down to 68, which is obviously not reasonable. 
# Now any tier wider than this gets split at its biggest gap until it fits.
#
# On the blended board this limit applies to the isotonic fit instead of raw
# VOR, so a tier's raw VOR range can be wider when my model and
# the market disagree about those players.
MAX_TIER_SPREAD_PPG = 1.0

# How deep tiering goes, in roster spots per team (from config.py). Tiers only
# cover players who will get drafted (teams x roster spots). Everyone
# deeper defaults to tier 0.
DRAFTABLE_ROSTER_SPOTS = DEFAULT_CONFIG.valuation.default_roster_spots

# Numbers of age buckets to try for the age -> games model. Kept small since
# there are only a few hundred player-seasons per position.
AGE_BUCKET_CANDIDATES = [2, 3, 4, 5]
MIN_ROWS_FOR_AGE_MODEL = 40  # below this, it uses one bucket for all ages


def _quantile_edges(age_values: pd.Series, k: int) -> np.ndarray:
    """Bin edges for k age buckets, based on this position's own ages so each
    bucket holds about the same number of players."""
    qs = np.linspace(0, 1, k + 1)
    edges = np.unique(np.quantile(age_values.dropna().to_numpy(), qs))
    if len(edges) < 3:
        # If too many players share the same ages to make k buckets, it uses
        # one bucket instead.
        edges = np.array([age_values.min(), age_values.max()])
    # Make the outer edges open so every age lands in a bucket.
    edges = edges.astype(float)
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def _bucket_mae_cv(sub: pd.DataFrame, edges: np.ndarray) -> float:
    """Average error of a bucket scheme, tested one season at a time. Each
    held-out season is predicted from bucket medians fit on the other seasons."""
    sub = sub.copy()
    sub["bucket"] = pd.cut(sub["age"], bins=edges, labels=False, include_lowest=True)
    seasons = sub["season"].unique()
    if len(seasons) < 3:
        return float("inf")

    # Fit bucket medians on the other seasons to score this season.
    abs_errs = []
    for s in seasons:
        train = sub[sub["season"] != s]
        test = sub[sub["season"] == s]
        if len(train) < 10 or len(test) == 0:
            continue
        bucket_median = train.groupby("bucket")["label_games"].median()
        fallback = train["label_games"].median()
        preds = test["bucket"].map(bucket_median).fillna(fallback)
        abs_errs.extend(np.abs(test["label_games"].to_numpy() - preds.to_numpy()).tolist())

    return float(np.mean(abs_errs)) if abs_errs else float("inf")


def fit_age_games_model(panel_all_positions: pd.DataFrame) -> dict:
    """Pick the number of age buckets with the lowest
    held-out error for each position, then refit those buckets on every season.

    Returns {position: {"edges", "medians", "k", "cv_mae"}}.
    """
    out = {}
    for pos in sorted(panel_all_positions["position"].dropna().unique()):
        sub = panel_all_positions.loc[
            panel_all_positions["position"] == pos, ["age", "season", "label_games"]
        ].dropna()

        # If not enough data, uses one bucket for all ages.
        if len(sub) < MIN_ROWS_FOR_AGE_MODEL or sub["age"].nunique() < 3:
            edges = np.array([-np.inf, np.inf])
            medians = pd.Series({0: float(sub["label_games"].median()) if len(sub) else 15.0})
            out[pos] = {"edges": edges, "medians": medians, "k": 1, "cv_mae": None}
            continue

        # Tries each bucket count and keeps the one with the lowest error.
        best_edges, best_mae, best_k = None, float("inf"), None
        for k in AGE_BUCKET_CANDIDATES:
            if k >= sub["age"].nunique():
                continue
            edges = _quantile_edges(sub["age"], k)
            mae = _bucket_mae_cv(sub, edges)
            if mae < best_mae - 1e-9:
                best_edges, best_mae, best_k = edges, mae, k

        if best_edges is None:
            edges = np.array([-np.inf, np.inf])
            medians = pd.Series({0: float(sub["label_games"].median())})
            out[pos] = {"edges": edges, "medians": medians, "k": 1, "cv_mae": None}
            continue

        # Refits the winning buckets on every season.
        sub = sub.copy()
        sub["bucket"] = pd.cut(sub["age"], bins=best_edges, labels=False, include_lowest=True)
        medians = sub.groupby("bucket")["label_games"].median()
        out[pos] = {"edges": best_edges, "medians": medians, "k": best_k, "cv_mae": round(best_mae, 2)}

    return out


def project_games(position: str, age: float, age_games_model: dict) -> float:
    """Projected games for one player from his age bucket."""
    m = age_games_model.get(position)
    if m is None or pd.isna(age):
        return 15.0
    bucket = pd.cut([age], bins=m["edges"], labels=False, include_lowest=True)[0]
    val = m["medians"].get(bucket, np.nan)
    if pd.isna(val):
        val = float(m["medians"].median()) if len(m["medians"]) else 15.0
    return float(val)


def project_games_batch(position: str, ages, age_games_model: dict) -> np.ndarray:
    """project_games for a whole column at once."""
    ages = np.asarray(pd.to_numeric(pd.Series(ages), errors="coerce"), dtype=float)
    m = age_games_model.get(position)
    if m is None:
        return np.full(len(ages), 15.0)
    fallback = float(m["medians"].median()) if len(m["medians"]) else 15.0
    buckets = pd.cut(ages, bins=m["edges"], labels=False, include_lowest=True)
    vals = pd.Series(buckets).map(m["medians"]).to_numpy(dtype=float)
    vals = np.where(np.isnan(vals), fallback, vals)
    return np.where(np.isnan(ages), 15.0, vals)


# Metrics key records how the per-player range did against the constant one.
BAND_PINBALL_EDGE_KEY = "pinball_edge_vs_flat"


def choose_band(metrics: dict, has_quantile_models: bool) -> str:
    """Which floor/ceiling range should we use for one position? "Conditional" (the
    per-player quantile models) or "flat" (the same range around every
    player's projection).

    It only uses the per-player range if it beats the constant one on the
    test seasons, measured by pinball loss. Most of the time I found it didn't:

        pos   pinball edge   per-player coverage (target 0.60)
        QB       -0.022      0.514
        RB       +0.016      0.619
        WR       -0.038      0.628
        TE       -0.030      0.564

    Only RB used the per-player range.
    """
    if not has_quantile_models:
        return "flat"
    band = metrics.get("conditional_band") or {}
    edge = band.get(BAND_PINBALL_EDGE_KEY)
    if edge is None:
        # No comparison available, so it uses the constant range.
        return "flat"
    return "conditional" if edge > 0 else "flat"


def build_projections(df, model_results, panel_lookup_source, season_inputs_by_pos,
                       age_games_model: dict | None = None, durability_model: dict | None = None,
                       mover_correction: dict | None = None) -> pd.DataFrame:
    """Turns each player's per-game projection into season points, a floor,
    and a ceiling.

    The floor and ceiling come from the per-player quantile models where they
    beat the constant range.
    """

    from fantasy_football_draft_model.features import POS_FEATURES

    # Fit the age/games model.
    if age_games_model is None:
        age_games_model = fit_age_games_model(panel_lookup_source)
    if durability_model is not None:
        from fantasy_football_draft_model import durability_model as durability_module
    else:
        durability_module = None

    # Project each position's players.
    rows = []
    for pos, inputs in season_inputs_by_pos.items():
        feats = POS_FEATURES[pos]
        model = model_results[pos]["model"]
        q20_model = model_results[pos].get("q20_model")
        q80_model = model_results[pos].get("q80_model")
        metrics = model_results[pos]["metrics"]
        resid_p20 = metrics["resid_p20"]
        resid_p80 = metrics["resid_p80"]
        # Per-game projection from the position's model.
        pred_ppg = np.asarray(model.predict(inputs[feats]), dtype=float)

        # Add the mover correction for players changing teams.
        move_delta = np.zeros(len(inputs), dtype=float)
        if mover_correction and len(inputs):
            from fantasy_football_draft_model import roster
            move_delta = roster.predict_mover_correction(
                mover_correction.get(pos), inputs, pred_ppg)
            pred_ppg = pred_ppg + move_delta

        # Per-player floor and ceiling.
        band = choose_band(metrics, q20_model is not None and q80_model is not None)
        if band == "conditional" and len(inputs):
            pred_q20 = np.asarray(q20_model.predict(inputs[feats]), dtype=float) + move_delta
            pred_q80 = np.asarray(q80_model.predict(inputs[feats]), dtype=float) + move_delta
            # Checks floor is below ceiling
            floor_ppg_arr = np.maximum(0.0, np.minimum(pred_q20, pred_q80))
            ceil_ppg_arr = np.maximum(0.0, np.maximum(pred_q20, pred_q80))
        else:
            floor_ppg_arr = None
            ceil_ppg_arr = None

        # Projected games for the whole position at once.
        if durability_model is not None:
            games_arr = durability_module.build_games_projection_batch(
                pos, inputs, age_games_model, durability_model)
        else:
            games_arr = project_games_batch(pos, inputs["age"], age_games_model)

        # Season totals for each player. Without per-player ranges, the
        # floor and ceiling are the projection plus the constant range.
        for i, (_, r) in enumerate(inputs.iterrows()):
            g = float(games_arr[i])
            proj_total = pred_ppg[i] * g
            if floor_ppg_arr is not None:
                floor_ppg = float(floor_ppg_arr[i])
                ceil_ppg = float(ceil_ppg_arr[i])
            else:
                floor_ppg = max(0.0, pred_ppg[i] + resid_p20)
                ceil_ppg = max(0.0, pred_ppg[i] + resid_p80)
            rows.append({
                "player_id": r["player_id"],
                "name": r.get("player_display_name", r.get("player_name")),
                "pos": pos,
                "team": r.get("recent_team"),
                "age": round(r["age"], 1) if pd.notna(r["age"]) else None,
                "pred_ppg": round(float(pred_ppg[i]), 2),
                "mover_adj_ppg": round(float(move_delta[i]), 3),
                "proj_games": round(g, 1),
                "proj_points": round(proj_total, 1),
                "floor_points": round(floor_ppg * g, 1),
                "ceil_points": round(ceil_ppg * g, 1),
            })
    return pd.DataFrame(rows)


def _simulate_replacement_levels(proj: pd.DataFrame, teams: int, starters: dict) -> dict:
    """Replacement level at each position, from a simulation of every team
    filling its starting lineup.

    It fills each position's own slots first with its top projected players.
    Then it fills FLEX with whichever RB, WR, or TE is next best. Replacement
    level is the best player left at each position.
    """
    df = proj[["pos", "proj_points"]].copy()
    df["is_starter"] = False

    # Fill each position's own starting slots.
    for pos in ["QB", "RB", "WR", "TE"]:
        n = int(round(teams * starters.get(pos, 0)))
        idx = df[df.pos == pos].sort_values("proj_points", ascending=False).head(n).index
        df.loc[idx, "is_starter"] = True

    # Fill the FLEX slots with the best remaining RBs, WRs, and TEs.
    n_flex = int(round(teams * starters.get("FLEX", 0)))
    flex_pool = df[df.pos.isin(["RB", "WR", "TE"]) & (~df.is_starter)] \
        .sort_values("proj_points", ascending=False)
    df.loc[flex_pool.head(n_flex).index, "is_starter"] = True

    # Replacement level is the best player left at each position.
    replacement = {}
    for pos in ["QB", "RB", "WR", "TE"]:
        remaining = df[(df.pos == pos) & (~df.is_starter)].sort_values("proj_points", ascending=False)
        if len(remaining):
            replacement[pos] = float(remaining.iloc[0]["proj_points"])
        else:
            # If every player at the position is a starter, it uses the
            # worst starter instead.
            starters_here = df[(df.pos == pos) & df.is_starter].sort_values("proj_points")
            replacement[pos] = float(starters_here.iloc[0]["proj_points"]) if len(starters_here) else 0.0
    return replacement


def compute_tier_gaps(proj: pd.DataFrame) -> dict:
    """The two tier limits for each position, converted from points per game
    to season VOR using the position's median projected games:

        {pos: {"min_gap": float, "max_spread": float}}

    `min_gap`     the smallest gap that can start a new tier
    `max_spread`  the widest a tier can span
    """
    bounds = {}
    for pos in ["QB", "RB", "WR", "TE"]:
        sub = proj[proj.pos == pos]
        typical_games = float(sub["proj_games"].median()) if len(sub) else 15.0
        bounds[pos] = {
            "min_gap": round(MIN_TIER_GAP_PPG * typical_games, 1),
            "max_spread": round(MAX_TIER_SPREAD_PPG * typical_games, 1),
        }
    return bounds


# How much bigger a gap has to be than the gaps around it to count as a tier
# break. I used a robust z-score (median and MAD instead of mean and standard
# deviation), so one huge gap can't throw off how every other gap is judged.
GAP_Z_THRESHOLD = 1.5

# How many gaps on each side count as "around it." The VOR draft board is steep at the
# top but nearly flat at the bottom, so judging every gap against the whole
# position breaks the top into single-player tiers and lumps the bottom into
# one block. Judging each gap against its neighbors fixes that. Windows of 3,
# 5, and 8 give the same tiers.
GAP_WINDOW = 5
_MAD_TO_SIGMA = 1.4826  # converts MAD to a standard deviation for normal data


def _detect_tier_breaks(vor_sorted_desc: np.ndarray, min_gap: float,
                         window: int = GAP_WINDOW) -> np.ndarray:
    """Mark which gaps between neighboring players (VOR sorted best first) are
    tier breaks. Returns one True/False per gap.

    A gap is a tier break when it clears both tests:
      1. It's bigger than `min_gap`, so tiny differences never start a tier.
      2. It stands out from the `window` gaps on either side (robust z-score
         above GAP_Z_THRESHOLD).

    Each test alone failed. The floor alone made each of the top six RBs its
    own tier. The local test alone split the low end WRs into tiers over gaps
    that were not that significant. But together, the two tests work.

    I also tried clustering (k-means, Jenks, gap statistic, silhouette), but a
    VOR board is a smooth curve, not separate groups, so each of them either
    found one or two tiers or put the cuts in the wrong places.
    """
    n = len(vor_sorted_desc)
    if n < 2:
        return np.zeros(0, dtype=bool)

    # Gap between each player and the next one.
    gaps = -np.diff(vor_sorted_desc)
    if len(gaps) < 3:
        return gaps > min_gap

    # For each gap that clears the floor, compare it to the gaps around it.
    breaks = np.zeros(len(gaps), dtype=bool)
    for i in range(len(gaps)):
        if gaps[i] <= min_gap:
            continue
        lo, hi = max(0, i - window), min(len(gaps), i + window + 1)
        others = np.delete(gaps[lo:hi], i - lo)
        if len(others) < 3:
            continue
        med = float(np.median(others))
        mad = float(np.median(np.abs(others - med))) * _MAD_TO_SIGMA
        breaks[i] = (gaps[i] - med) / max(mad, 1e-6) > GAP_Z_THRESHOLD
    return breaks


def _split_wide_tiers(vor_sorted_desc: np.ndarray, breaks: np.ndarray,
                       max_spread: float) -> np.ndarray:
    """Split any tier wider than `max_spread` at its biggest gap, until none
    are too wide. """
    if max_spread <= 0 or len(vor_sorted_desc) < 2:
        return breaks
    breaks = breaks.copy()
    gaps = -np.diff(vor_sorted_desc)
    # Find the first tier that's too wide and split it.
    while True:
        edges = [0] + [i + 1 for i in np.flatnonzero(breaks)] + [len(vor_sorted_desc)]
        for start, stop in zip(edges[:-1], edges[1:]):
            if stop - start < 2:
                continue
            if vor_sorted_desc[start] - vor_sorted_desc[stop - 1] <= max_spread:
                continue
            breaks[start + int(np.argmax(gaps[start:stop - 1]))] = True
            break          # start over, since the new halves may still be too wide
        else:
            return breaks


def _as_bounds(bounds) -> dict:
    """Read the tier limits as {"min_gap", "max_spread"}."""
    if isinstance(bounds, dict):
        return {"min_gap": float(bounds.get("min_gap", 0.0)),
                "max_spread": float(bounds.get("max_spread", 0.0))}
    return {"min_gap": float(bounds), "max_spread": 0.0}


def _isotonic_decreasing(values: np.ndarray) -> np.ndarray:
    """The closest non-increasing sequence to `values` (isotonic regression).

    This lets tiers work on the blended board, which isn't sorted purely by VOR. In
    blend order VOR goes up and down since the ADP doesn't impact VOR, so the gaps would go negative. Isotonic
    regression flattens a run where the board and market disagree into one
    value, which makes that run one tier.
    """
    # Fits on  known values.
    v = np.asarray(values, dtype=float)
    x = np.arange(len(v), dtype=float)
    known = ~np.isnan(v)
    if known.sum() == 0:
        return np.zeros(len(v))
    if known.sum() == 1:
        return np.full(len(v), float(v[known][0]))
    fit = IsotonicRegression(increasing=False, out_of_bounds="clip")
    fit.fit(x[known], v[known])
    out = np.full(len(v), np.nan)
    out[known] = fit.predict(x[known])
    # Carry values forward for missing players.
    return pd.Series(out).ffill().bfill().to_numpy(dtype=float)


def assign_tiers(values_in_board_order, bounds, *, enforce_monotone: bool = False) -> np.ndarray:
    """Tier numbers 1 to k for one position's players, in the order the board
    lists them .
    """
    # Make sure tiers are ordered properly.
    v = np.asarray(values_in_board_order, dtype=float)
    if len(v) == 0:
        return np.zeros(0, dtype=int)
    if enforce_monotone:
        v = _isotonic_decreasing(v)
    elif np.isnan(v).any():
        raise ValueError("values contain NaN; pass enforce_monotone=True to fit them in")
    elif len(v) > 1 and np.diff(v).max() > 1e-9:
        raise ValueError(
            "values are not non-increasing in board order -- this board is not "
            "sorted by the value being tiered. Pass enforce_monotone=True.")
    if len(v) == 1:
        return np.ones(1, dtype=int)

    # Find the breaks and split any tier that's too wide.
    b = _as_bounds(bounds)
    breaks = _detect_tier_breaks(v, b["min_gap"])
    breaks = _split_wide_tiers(v, breaks, b["max_spread"])
    # Tier number = 1 + number of breaks at or before this player.
    return np.concatenate([[1], 1 + np.cumsum(breaks)]).astype(int)


def draftable_pool_size(teams: int, roster_spots: int = DRAFTABLE_ROSTER_SPOTS) -> int:
    """How many players off the top of a board get tiered (teams x roster
    spots)."""
    return max(1, int(teams) * int(roster_spots))


def tier_board(board: pd.DataFrame, *, value_col: str = "vor",
               pool_size: int | None = None, tier_gaps: dict | None = None,
               enforce_monotone: bool = False) -> pd.Series:
    """Tier every position on `board`, in the correct ranking order form the board.
    """
    tier = pd.Series(0, index=board.index, dtype=int)
    if not len(board):
        return tier

    # Limit to the top `pool_size` players and work out the tier limits.
    n = len(board) if pool_size is None else min(len(board), int(pool_size))
    pool_idx = board.index[:n]
    pool = board.loc[pool_idx]
    bounds = compute_tier_gaps(pool) if tier_gaps is None else tier_gaps

    # Tier each position separately.
    for pos in ["QB", "RB", "WR", "TE"]:
        idx = pool.index[pool["pos"] == pos]
        if not len(idx):
            continue
        tier.loc[idx] = assign_tiers(pool.loc[idx, value_col].to_numpy(dtype=float),
                                     bounds.get(pos, 0.0),
                                     enforce_monotone=enforce_monotone)
    return tier


def add_vor_and_tiers(proj: pd.DataFrame, teams: int, starters: dict,
                      tier_gaps: dict | None = None,
                      pool_size: int | None = None) -> pd.DataFrame:
    # Calculate VOR against the simulated replacement level.
    out = proj.copy()
    replacement = _simulate_replacement_levels(out, teams, starters)

    out["replacement_pts"] = out["pos"].map(replacement)
    out["vor"] = (out["proj_points"] - out["replacement_pts"]).round(1)

    # Sort by VOR and tier in that order.
    out = out.sort_values("vor", ascending=False).reset_index(drop=True)
    out["tier"] = tier_board(out, value_col="vor", pool_size=pool_size,
                             tier_gaps=tier_gaps, enforce_monotone=False)
    return out

# Estimated games taken off a player's projection when he has an injury designation on
# draft day.
#
#   IR  Players on IR miss at least four games, and often the whole season. I estimated a 9 game loss.
#   O   Out: estimated 3 games missed.
#   D   Doubtful: about one game.
#   Q   Questionable usually ends up playing and shows up on about a fifth of
#       the board, so it doesn't take off any games.
GAMES_LOST_BY_DESIGNATION = {"IR": 9.0, "O": 3.0, "D": 1.0, "Q": 0.0}
MIN_PROJ_GAMES = 1.0


def apply_availability_discount(
    df: pd.DataFrame,
    injury_col: str = "injury",
    games_lost: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Take the games a player with an injury designation won't play off his
    projection, and recompute his VOR.

    This doesn't double count the durability model. That model predicts a
    typical season and doesn't use the preseason injury report.

    Points, floor, and ceiling all scale with the games projected. VOR uses the
    same replacement level as before.
    """
    # Nothing changes if no injury column.
    lost = dict(GAMES_LOST_BY_DESIGNATION if games_lost is None else games_lost)
    out = df.copy()
    if injury_col not in out.columns:
        out["games_lost"] = 0.0
        for col in ("proj_games", "proj_points", "floor_points", "ceil_points", "vor"):
            if col in out.columns:
                out[f"{col}_full"] = out[col]
        return out, {"n_discounted": 0, "games_lost": lost, "names": []}

    # Games lost for each player.
    out["games_lost"] = out[injury_col].map(lost).fillna(0.0)
    out["proj_games_full"] = out["proj_games"]
    out["proj_points_full"] = out["proj_points"]
    out["vor_full"] = out["vor"]
    for col in ("floor_points", "ceil_points"):
        if col in out.columns:
            out[f"{col}_full"] = out[col]

    # Take the games off, scale points, floor, and ceiling, and recompute VOR.
    out["proj_games"] = np.maximum(out["proj_games"] - out["games_lost"], MIN_PROJ_GAMES)
    hit = out["games_lost"] > 0
    scale = np.where(out["proj_games_full"] > 0,
                     out["proj_games"] / out["proj_games_full"].replace(0, np.nan), 1.0)
    for col in ("proj_points", "floor_points", "ceil_points"):
        if col in out.columns:
            out.loc[hit, col] = out.loc[hit, col] * scale[hit]
    out["vor"] = out["proj_points"] - out["replacement_pts"]

    # List each injured player and how many points it cost him.
    names = [
        f"{r['name']} ({r[injury_col]}, {r['proj_points_full']:.0f}->{r['proj_points']:.0f})"
        for _, r in out[hit].sort_values("vor_full", ascending=False).iterrows()
    ]
    return out, {"n_discounted": int(hit.sum()), "games_lost": lost, "names": names}
