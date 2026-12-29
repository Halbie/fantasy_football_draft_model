"""
roster.py: Finds which team each player will play for this season, and
corrects the projections of players who changed teams.

Does two main things:

1. Fixes the team label (`current_team_map` and `apply_current_teams`):
   The board used to show nflverse's `recent_team`, which is last season's
   team. On the 2026 board that was wrong for 110 of 579 players. Now the
   board shows `team` (this season), `prev_team` (last season), and
   `changed_team`. It keeps `prev_team` because the position models still
   build each projection from last season's offense.

   It takes each player's team from the ADP file first (ESPN's 2026 draft
   results), then nflverse's `players.csv`, then `recent_team`. nflverse
   covers far more players, so it does most of the fixing while the ADP
   file confirms it.

2. Corrects mover projections (`fit_mover_correction` and
   `predict_mover_correction`):
   A player who changed teams gets a projection built from the offense he
   left. The model fixes this with a small second model per position, fit on
   movers only, that predicts how far off the main model was from the move
   itself.

   I first tried adding the move as features in the main model. Both
   versions helped movers but hurt everyone else because extra columns
   changed the ridge fit for every row, even rows where they were 0. Over the 2020-2025
   holdout seasons the second model instead:
     * cut mover MAE by 0.113 PPG (t = -3.20), better in all 6 test years
     * left everyone else alone
     * cut overall MAE by 0.030 PPG (t = -3.18)

   Each position's correction ships to the final model only if it beats no
   correction on leave-one-year-out MAE. On the 2026 data it shipped for QB
   and WR but not RB and TE.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from fantasy_football_draft_model.market_blend import key, team_key

logger = logging.getLogger(__name__)

TARGET_TEAM_COL = "target_team"

# Positions that can hold a fantasy roster spot. `players.csv` lists every
# player who has ever been on an NFL roster, and the name key strips
# suffixes and punctuation. So a skill player could share a key with a
# defender. For example, in 2026 four board players shared a key and a last
# season with a defender (Justin Jefferson WR MIN and Justin Jefferson LB CLE).
# Filtering to these positions removed all four scenarios.
FANTASY_POSITIONS = frozenset({"QB", "RB", "HB", "FB", "WR", "TE"})


def current_team_map(
    bio: pd.DataFrame | None = None,
    market_details: pd.DataFrame | None = None,
    market_team_col: str = "team_abbr",
    market_name_col: str = "name",
    positions: frozenset[str] | None = None,
) -> tuple[dict[str, str], dict]:
    """Map each player's name key to his current team.
    """
    positions = FANTASY_POSITIONS if positions is None else positions

    # Keeps only fantasy positions.
    from_bio: dict[str, str] = {}
    ambiguous: list[dict] = []
    n_dropped_pos = 0
    if bio is not None and len(bio) and "latest_team" in bio.columns:
        b = bio.dropna(subset=["latest_team"]).copy()
        if positions and "position" in b.columns:
            before = len(b)
            b = b[b["position"].isin(positions)]
            n_dropped_pos = before - len(b)
        b["k"] = b["display_name"].map(key)
        b["t"] = b["latest_team"].map(team_key)

        # Sorts so that when two players share a name key, the one with the
        # most recent `last_season` stays.
        sort_cols = [c for c in ("last_season", "display_name", "latest_team")
                     if c in b.columns]
        if sort_cols:
            b = b.sort_values(sort_cols, kind="stable")

        # Records any names that still tie after the filter.
        if "last_season" in b.columns:
            for k, g in b[b["k"].duplicated(keep=False)].groupby("k", sort=True):
                top = g[g["last_season"] == g["last_season"].max()]
                if len(top) > 1 and top["t"].nunique() > 1:
                    ambiguous.append({
                        "k": k,
                        "teams": sorted(top["t"].unique()),
                        "chose": top["t"].iloc[-1],
                    })

        from_bio = dict(zip(b["k"], b["t"]))

    # Builds the map from the market file.
    from_market: dict[str, str] = {}
    if market_details is not None and len(market_details) and market_team_col in market_details.columns:
        m = market_details.dropna(subset=[market_team_col]).copy()
        m["k"] = m[market_name_col].map(key)
        m["t"] = m[market_team_col].map(team_key)
        from_market = dict(zip(m["k"], m["t"]))

    # Lists players the two sources disagree on.
    conflicts = [
        {"k": k, "market": t, "bio": from_bio[k]}
        for k, t in from_market.items()
        if k in from_bio and from_bio[k] != t
    ]

    merged = dict(from_bio)
    merged.update(from_market)  # ADP file wins ties.

    report = {
        "n_market": len(from_market),
        "n_bio": len(from_bio),
        "n_both": len(set(from_market) & set(from_bio)),
        "n_agree": len(set(from_market) & set(from_bio)) - len(conflicts),
        "n_conflict": len(conflicts),
        "conflicts": conflicts,
        "n_total": len(merged),
        "n_bio_dropped_position": n_dropped_pos,
        "ambiguous": ambiguous,
    }
    return merged, report


def add_target_team(
    stats: pd.DataFrame,
    current_teams: dict[str, str] | None = None,
    latest_season: int | None = None,
    team_col: str = "recent_team",
    out_col: str = TARGET_TEAM_COL,
    name_col: str = "player_display_name",
) -> pd.DataFrame:
    """Add `target_team`, the team each player plays for the next season."""
    out = stats.copy()
    if latest_season is None:
        latest_season = int(out["season"].max())

    norm = out[team_col].map(team_key).replace("", np.nan)

    # Shifts each row's team back a season so it joins onto the season before.
    nxt = pd.DataFrame({
        "player_id": out["player_id"],
        "season": out["season"] - 1,
        "_next_team": norm,
    }).dropna(subset=["_next_team"]).drop_duplicates(subset=["player_id", "season"], keep="last")

    out = out.merge(nxt, on=["player_id", "season"], how="left")
    out[out_col] = out["_next_team"]

    # For the latest season there is no next-season row, so it uses the roster map.
    latest_mask = out["season"] == latest_season
    if current_teams:
        mapped = out.loc[latest_mask, name_col].map(key).map(current_teams)
        out.loc[latest_mask, out_col] = mapped.map(team_key).replace("", np.nan)
    else:
        out.loc[latest_mask, out_col] = np.nan

    # Fills any gaps with the player's own team.
    out[out_col] = out[out_col].fillna(norm)
    out = out.drop(columns=["_next_team"])
    return out


def target_team_report(stats_with_target: pd.DataFrame, latest_season: int,
                       team_col: str = "recent_team",
                       out_col: str = TARGET_TEAM_COL) -> dict:
    """Count how many rows changed team, split into the latest season for the
    draft board and past seasons for the model."""
    s = stats_with_target
    norm = s[team_col].map(team_key)
    moved = norm.ne(s[out_col]) & s[out_col].notna()

    cur = s["season"] == latest_season
    return {
        "latest_rows": int(cur.sum()),
        "latest_moved": int((moved & cur).sum()),
        "hist_rows": int((~cur).sum()),
        "hist_moved": int((moved & ~cur).sum()),
    }


# How does the offense a player is joining differ from the one they leave?
MOVE_FEATURE_COLS = ["moving_teams", "move_proe_gap", "move_pace_gap",
                     "move_personnel_gap", "move_context_missing"]


def add_move_features(panel: pd.DataFrame, team_context: pd.DataFrame,
                      team_col: str = "recent_team",
                      target_col: str = TARGET_TEAM_COL,
                      season_col: str = "season") -> pd.DataFrame:
    """Adds a flag for players who switch teams, and the gaps between their old
    and new offenses."""
    out = panel.copy()
    if target_col not in out.columns:
        raise KeyError(f"{target_col!r} missing -- call add_target_team on the stats "
                       f"table before add_rate_features so it survives into the panel")
    if team_context is None or not len(team_context):
        team_context = pd.DataFrame(columns=["team", "season"])

    # Flags players whose next team differs from their current one.
    origin = out[team_col].map(team_key)
    dest = out[target_col].fillna(origin)
    out["moving_teams"] = (origin != dest).astype(int)

    # Looks up each team's PROE, pace, and 11 personnel rate for that season.
    pairs = [("team_proe", "move_proe_gap"), ("team_pace", "move_pace_gap"),
             ("team_personnel_11_rate", "move_personnel_gap")]
    have = [c for c, _ in pairs if c in team_context.columns]
    ctx = team_context[["team", "season"] + have].copy()

    def _lookup(teams: pd.Series) -> pd.DataFrame:
        left = pd.DataFrame({"team": teams.to_numpy(), "season": out[season_col].to_numpy()})
        return left.merge(ctx, on=["team", "season"], how="left")

    o, d = _lookup(origin), _lookup(dest)

    missing = pd.Series(False, index=out.index)
    for col, gap in pairs:
        if col not in have:
            # Flags a missing column the same way as a missing row.
            out[gap] = 0.0
            missing |= out["moving_teams"] == 1
            continue
        ov, dv = o[col].to_numpy(), d[col].to_numpy()
        both = pd.notna(ov) & pd.notna(dv)
        out[gap] = np.where(both, np.nan_to_num(dv) - np.nan_to_num(ov), 0.0)
        missing |= (out["moving_teams"] == 1) & ~both
    out["move_context_missing"] = ((out["moving_teams"] == 1) & missing.to_numpy()).astype(int)
    for _, gap in pairs:
        out.loc[out["moving_teams"] == 0, gap] = 0.0
    return out


# Relabels the board with this year's team for each player,
# keeping the team we built his projection from next to it.
def apply_current_teams(proj: pd.DataFrame, current_teams: dict[str, str],
                        name_col: str = "name", team_col: str = "team",
                        prev_col: str = "prev_team",
                        flag_col: str = "changed_team") -> tuple[pd.DataFrame, dict]:
    """Relabel the board with each player's current team.

    `prev_col` keeps last season's team, and `flag_col` marks players who moved.
    """
    out = proj.copy()
    # Saves the old team and swaps in the new one.
    out[prev_col] = out[team_col].map(team_key)
    mapped = out[name_col].map(key).map(current_teams)
    out[team_col] = mapped.map(team_key).replace("", np.nan).fillna(out[prev_col])
    out[flag_col] = out[team_col].ne(out[prev_col])

    # Counts how many rows we mapped, missed, and changed.
    report = {
        "n_rows": len(out),
        "n_mapped": int(mapped.notna().sum()),
        "n_unmapped": int(mapped.isna().sum()),
        "n_changed": int(out[flag_col].sum()),
    }
    return out, report


# The position model predicts for everyone as before.
# A second, small ridge model fit only on movers predicts the main
# model's error from the move itself. It adds that correction to `pred_ppg`
# for players who switched teams. Each position's correction has to beat no
# correction on leave-one-year-out MAE to ship to the final model.

MOVER_CORRECTION_FEATURES = [
    "move_proe_gap", "move_pace_gap", "move_personnel_gap", "move_context_missing",
    # The offense the player is joining.
    "dest_proe", "dest_pace", "dest_personnel",
    # Lets the correction scale with the player's projected PPG.
    "base_pred_ppg",
]

# Minimum players who switched teams for it to be worth trying a correction.
MIN_MOVER_ROWS = 60

# Caps the correction at 3 PPG either way.
MAX_CORRECTION_PPG = 3.0


def add_destination_context(panel: pd.DataFrame, team_context: pd.DataFrame,
                            target_col: str = TARGET_TEAM_COL,
                            season_col: str = "season") -> pd.DataFrame:
    """Add the stats of the offense each player is joining, as it looked last season."""
    out = panel.copy()
    if team_context is None or not len(team_context):
        team_context = pd.DataFrame(columns=["team", "season"])
    pairs = [("team_proe", "dest_proe"), ("team_pace", "dest_pace"),
             ("team_personnel_11_rate", "dest_personnel")]
    have = [c for c, _ in pairs if c in team_context.columns]
    ctx = team_context[["team", "season"] + have]

    # Looks up the destination team's context.
    left = pd.DataFrame({"team": out[target_col].to_numpy(),
                         "season": out[season_col].to_numpy()})
    got = left.merge(ctx, on=["team", "season"], how="left")
    for col, dest in pairs:
        if col not in have:
            out[dest] = 0.0
            continue
        v = pd.to_numeric(got[col], errors="coerce")
        out[dest] = v.fillna(v.median() if pd.notna(v.median()) else 0.0).to_numpy()
    return out


def _correction_design(rows: pd.DataFrame, base_pred: np.ndarray) -> pd.DataFrame:
    """Build the second model's inputs in a fixed column order."""
    X = rows.reindex(columns=[c for c in MOVER_CORRECTION_FEATURES
                              if c != "base_pred_ppg"]).copy()
    for c in MOVER_CORRECTION_FEATURES:
        if c == "base_pred_ppg":
            continue
        if c not in X.columns:
            X[c] = 0.0
    X["base_pred_ppg"] = np.asarray(base_pred, dtype=float)
    return X[MOVER_CORRECTION_FEATURES].astype(float)


def fit_mover_correction(panel: pd.DataFrame, base_pred: np.ndarray,
                         position: str, verbose: bool = True) -> dict:
    """Fit the second-stage correction for one position.

    `panel` is the position's training rows, and `base_pred` is the main
    model's prediction for those rows in the same order. Returns the model,
    whether it shipped, both LOO MAEs, and `n`. If `shipped` is False, it
    doesn't apply anything for this position.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    say = print if verbose else (lambda *a, **k: None)
    if "moving_teams" not in panel.columns:
        say(f"    {position}: panel carries no move features -- no correction "
            f"(run roster.add_move_features upstream)")
        return {"model": None, "shipped": False, "n": 0, "has_move_features": False,
                "loo_mae_base": float("nan"), "loo_mae_corrected": float("nan")}
    # Keeps only the players who switched teams.
    mask = panel["moving_teams"].to_numpy() == 1
    rows = panel.loc[mask]
    n = int(mask.sum())
    out = {"model": None, "shipped": False, "n": n, "has_move_features": True,
           "loo_mae_base": float("nan"), "loo_mae_corrected": float("nan")}
    if n < MIN_MOVER_ROWS:
        say(f"    {position}: {n} training movers < {MIN_MOVER_ROWS} -- no correction attempted")
        return out

    # Sets up the inputs, the main model's error as the target, and games
    # played as the weights.
    X = _correction_design(rows, np.asarray(base_pred)[mask])
    resid = rows["label_ppg"].to_numpy() - np.asarray(base_pred)[mask]
    years = (rows["label_year"] if "label_year" in rows.columns
             else rows["season"] + 1).to_numpy()
    w = rows["label_games"].to_numpy()

    def _new():
        return Pipeline([("scaler", StandardScaler()),
                         ("ridge", RidgeCV(alphas=np.logspace(-1, 4, 24)))])

    # Leaves out one year at a time, not one row, because players in the same
    # season share team context and would leak across folds.
    base_err, corr_err = [], []
    for y in np.unique(years):
        tr, te = years != y, years == y
        if tr.sum() < MIN_MOVER_ROWS or te.sum() < 5:
            continue
        m = _new().fit(X[tr], resid[tr], ridge__sample_weight=w[tr])
        d = np.clip(m.predict(X[te]), -MAX_CORRECTION_PPG, MAX_CORRECTION_PPG)
        base_err.append(np.abs(resid[te]))
        corr_err.append(np.abs(resid[te] - d))
    if not base_err:
        say(f"    {position}: not enough distinct mover-years to gate -- no correction")
        return out

    # Compares the average error with and without the correction.
    out["loo_mae_base"] = float(np.mean(np.concatenate(base_err)))
    out["loo_mae_corrected"] = float(np.mean(np.concatenate(corr_err)))
    gain = out["loo_mae_base"] - out["loo_mae_corrected"]

    # Ships it only if it lowers the error.
    if gain <= 0:
        say(f"    {position}: mover correction did not beat doing nothing on "
            f"leave-one-year-out MAE ({out['loo_mae_corrected']:.3f} vs "
            f"{out['loo_mae_base']:.3f}) -- NOT shipping it for this position.")
        return out

    out["model"] = _new().fit(X, resid, ridge__sample_weight=w)
    out["shipped"] = True
    say(f"    {position}: mover correction ships (n={n}, LOO MAE "
        f"{out['loo_mae_base']:.3f} -> {out['loo_mae_corrected']:.3f}, "
        f"{gain:+.3f})")
    return out


def format_mover_correction(position: str, fit: dict) -> str:
    """Return the one-line verdict for a position's correction."""
    if fit.get("shipped"):
        gain = fit["loo_mae_base"] - fit["loo_mae_corrected"]
        return (f"    {position}: mover correction ships (n={fit['n']}, LOO MAE "
                f"{fit['loo_mae_base']:.3f} -> {fit['loo_mae_corrected']:.3f}, "
                f"{gain:+.3f})")
    if fit.get("n", 0) < MIN_MOVER_ROWS:
        if not fit.get("has_move_features", True):
            return (f"    {position}: panel carries no move features -- no correction "
                    f"(run roster.add_move_features upstream)")
        return (f"    {position}: {fit.get('n', 0)} training movers < {MIN_MOVER_ROWS} "
                f"-- no correction attempted")
    if fit.get("loo_mae_base") is None or not np.isfinite(fit.get("loo_mae_base", float("nan"))):
        return f"    {position}: not enough distinct mover-years to gate -- no correction"
    return (f"    {position}: mover correction did not beat doing nothing on "
            f"leave-one-year-out MAE ({fit['loo_mae_corrected']:.3f} vs "
            f"{fit['loo_mae_base']:.3f}) -- NOT shipping it for this position.")


def predict_mover_correction(fit: dict, rows: pd.DataFrame,
                             base_pred: np.ndarray) -> np.ndarray:
    """Returns the PPG correction to add to `base_pred`."""
    delta = np.zeros(len(rows), dtype=float)
    if not fit or not fit.get("shipped") or fit.get("model") is None:
        return delta
    if "moving_teams" not in rows.columns:
        return delta
    # Predicts only for movers.
    mask = rows["moving_teams"].to_numpy() == 1
    if not mask.any():
        return delta
    X = _correction_design(rows.loc[mask], np.asarray(base_pred, dtype=float)[mask])
    delta[mask] = np.clip(fit["model"].predict(X), -MAX_CORRECTION_PPG, MAX_CORRECTION_PPG)
    return delta
