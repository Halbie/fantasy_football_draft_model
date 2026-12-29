"""
rookie_model.py: Projects rookies, who have no NFL stats for the main model
to use.

The main model builds every projection from a player's previous season, so
it can't train on or project a rookie. So I gave rookies their own, albeit
much simpler, model.

How it works:
1. Use draft capital: Where a player was drafted is the main thing we know
   about a rookie before he plays. The model turns his draft pick into three
   columns (see DRAFT_CAPITAL_FEATURES) and adds his age and an undrafted flag.
2. Fit a model per position: It reuses model.py's `_fit` and trains on each
   past rookie's own rookie-season PPG.
3. Add a floor and ceiling: It adds the 20th and 80th percentile of its
   errors on the test seasons to each projection.

I tried adding a few more feature blocks, but none of them helped:
1.  College production: Never beat draft capital alone. Also, college data
    only goes back to 2013, so most rows were missing.
2.  Combine results: About half of players skip the combine.
3.  The drafting team's offense: Didn't help the model.

Limits:
1.  Each position only has a few hundred past rookies, so the rookie
    projections are rougher than the main model's.
2.  Projected games come from the same age curve as everyone else, so it
    doesn't capture bust risk. The floor and ceiling only reflect how much
    rookies who played varied, not whether a specific rookie is primed to
    break out or bust.
"""
from __future__ import annotations
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error

from fantasy_football_draft_model.features import POSITIONS, MIN_GAMES
from fantasy_football_draft_model.model import _fit
from fantasy_football_draft_model import paths

logger = logging.getLogger(__name__)

ROOKIE_BACKTEST_CUTOFF_SEASON = 2020

# Draft capital: the value of a draft pick drops off roughly exponentially,
# much faster at the top of the draft than at the bottom. A single linear
# slope on pick number flattened the top of the draft, which is where the
# fantasy-relevant rookies are. So I used two exponential decays (one fast
# and one slow) plus the log of the pick, and let the ridge weight them.
DRAFT_VALUE_DECAYS = (20.0, 60.0)
DRAFT_CAPITAL_FEATURES = (
    [f"draft_pick_value_{int(k)}" for k in DRAFT_VALUE_DECAYS] + ["log_draft_pick"]
)
ROOKIE_BASE_FEATURES = DRAFT_CAPITAL_FEATURES + ["undrafted", "age"]


def add_draft_capital_basis(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn `draft_pick` into the draft capital columns, for both training and
    prediction."""
    out = frame.copy()
    pick = pd.to_numeric(out["draft_pick"], errors="coerce").clip(lower=1.0)
    for k in DRAFT_VALUE_DECAYS:
        out[f"draft_pick_value_{int(k)}"] = np.exp(-pick / k)
    out["log_draft_pick"] = np.log(pick)
    return out

# Minimum rookies at a position to fit, train, and test the model.
MIN_ROOKIE_ROWS = 30
MIN_ROOKIE_TRAIN = 20
MIN_ROOKIE_TEST = 5

# Minimum rows in each cross-validation test fold. A single QB draft class
# can have only 4 or 5 rookies, so it merges thin draft classes into bigger folds
# that give a more reliable score.
ROOKIE_MIN_CV_TEST_SIZE = 15



def rookie_features_for_position(position: str) -> list[str]:
    """Return the features a position's model uses. Every position uses the
    same list right now."""
    return list(ROOKIE_BASE_FEATURES)


def build_rookie_panel(df: pd.DataFrame, bio: pd.DataFrame, position: str) -> pd.DataFrame:
    """Return every past rookie season at a position with enough games played.
    `bio` isn't used anymore."""
    rookies = df[
        (df["position"] == position)
        & (df["season"] == df["rookie_season"])
        & (df["games"] >= MIN_GAMES)
    ].copy()

    rookies = add_draft_capital_basis(rookies)
    rookies = rookies.dropna(subset=ROOKIE_BASE_FEATURES + ["ppr_ppg_raw"])
    return rookies


def backtest_and_train_rookie(df: pd.DataFrame, bio: pd.DataFrame, position: str) -> dict | None:
    """Fit the rookie model, test it on later seasons, then refit on every
    season."""
    panel = build_rookie_panel(df, bio, position)
    if len(panel) < MIN_ROOKIE_ROWS:
        return None

    feats = rookie_features_for_position(position)

    # Trains on seasons before the cutoff (2020) and tests on the rest.
    train = panel[panel["season"] < ROOKIE_BACKTEST_CUTOFF_SEASON].copy()
    test = panel[panel["season"] >= ROOKIE_BACKTEST_CUTOFF_SEASON].copy()
    if len(train) < MIN_ROOKIE_TRAIN or len(test) < MIN_ROOKIE_TEST:
        return None

    # Weights each row by games played, out of 17.
    train_weights = train["games"] / 17.0
    full_weights = panel["games"] / 17.0

    bt = _fit(train[feats], train["ppr_ppg_raw"], train["season"],
              sample_weights=train_weights, min_test_size=ROOKIE_MIN_CV_TEST_SIZE)
    preds = bt.predict(test[feats])
    resid = test["ppr_ppg_raw"].values - preds

    # Records how well it did on the test seasons, plus the 20th and 80th
    # percentile errors it uses for the floor and ceiling.
    metrics = {
        "position": position,
        "n_train": len(train),
        "n_test": len(test),
        "model_selected": "draft_capital_only",
        "r2_oos": round(float(r2_score(test["ppr_ppg_raw"], preds)), 3),
        "mae_oos": round(float(mean_absolute_error(test["ppr_ppg_raw"], preds)), 2),
        "resid_std": round(float(np.std(resid, ddof=1)), 2),
        "resid_p20": round(float(np.percentile(resid, 20)), 2),
        "resid_p80": round(float(np.percentile(resid, 80)), 2),
    }
    chosen_feats = feats

    # Refits on every season for the final model.
    prod_model = _fit(panel[chosen_feats], panel["ppr_ppg_raw"], panel["season"],
                       sample_weights=full_weights, min_test_size=ROOKIE_MIN_CV_TEST_SIZE)

    return {
        "metrics": metrics,
        "model": prod_model,
        "alpha": prod_model.best_params_["ridge__alpha"],
        "features": chosen_feats,
    }


def backtest_and_train_rookie_cached(
    df: pd.DataFrame, bio: pd.DataFrame, position: str,
    refit: bool = False,
) -> dict | None:
    from fantasy_football_draft_model import artifacts

    panel = build_rookie_panel(df, bio, position)
    feats = rookie_features_for_position(position)
    present = [c for c in feats + ["ppr_ppg_raw", "season", "games"] if c in panel.columns]
    # Reuses the saved fit only if the panel, features, cutoff, fold size, and
    # code all match.
    key = {
        "position": position,
        "features": list(feats),
        "panel": artifacts.hash_frame(panel, present) if len(panel) else "empty",
        "n_rows": int(len(panel)),
        "cutoff": ROOKIE_BACKTEST_CUTOFF_SEASON,
        "min_cv_test_size": ROOKIE_MIN_CV_TEST_SIZE,
        "code": artifacts.hash_files(
            *paths.source_files("rookie_model.py", "model.py", "features.py")
        ),
    }
    name = f"rookie_model_{position}"

    if not refit:
        cached = artifacts.load_object(name, key)
        if cached is not None:
            logger.info("%s rookie model: loaded from cache.", position)
            return cached["result"]

    # Fits and saves the result.
    result = backtest_and_train_rookie(df, bio, position)
    artifacts.save_object(name, {"result": result}, key, note=f"{position} rookie prior model")
    return result


def run_all_rookie_cached(df: pd.DataFrame, bio: pd.DataFrame,
                           refit: bool = False, say=None) -> dict:
    """Fit or load the rookie model for every position. `say` prints progress
    if the fits take more than a few seconds."""
    import time

    say = say or (lambda *a, **k: None)
    t0 = time.perf_counter()
    out = {
        pos: backtest_and_train_rookie_cached(df, bio, pos, refit=refit)
        for pos in POSITIONS
    }
    elapsed = time.perf_counter() - t0
    if elapsed > 5:
        say(f"  rookie models: fitted and cached ({elapsed:.0f}s)")
    return out


def bio_draft_class_status(bio: pd.DataFrame, target_season: int) -> dict:
    """Check whether `bio` has this year's draft class yet, and the newest
    class it does have."""
    max_draft_year = bio["draft_year"].max()
    has_target = bool((bio["draft_year"] == target_season).any())
    return {
        "target_season": target_season,
        "has_target_draft_class": has_target,
        "newest_draft_year_in_bio": None if pd.isna(max_draft_year) else int(max_draft_year),
    }


def latest_rookie_inputs(bio: pd.DataFrame, position: str, target_season: int) -> pd.DataFrame:
    # Pulls the incoming class from the player bio file.
    pool = bio[(bio["draft_year"] == target_season) & (bio["position"] == position)].copy()
    bio_has_target_season = bool((bio["draft_year"] == target_season).any())
    used_fallback = False

    # Falls back to the draft picks file if bio has no one from this class.
    if pool.empty and not bio_has_target_season:
        from fantasy_football_draft_model.data import load_draft_picks
        dp = load_draft_picks()
        pool = dp[(dp["draft_year"] == target_season) & (dp["position"] == position)].copy()
        used_fallback = True

    if pool.empty:
        return pool

    if used_fallback:
        # The draft picks file only has drafted players.
        pool["undrafted"] = 0
        pool["age"] = pool["age"].fillna(pool["age"].median())
    else:
        # Gets age from birth year, and marks anyone without a draft round as
        # undrafted.
        pool["birth_year"] = pd.to_datetime(pool["birth_date"], errors="coerce").dt.year
        pool["age"] = target_season - pool["birth_year"]
        pool["age"] = pool["age"].fillna(pool["age"].median())
        pool["undrafted"] = pool["draft_round"].isna().astype(int)

    # Fills a missing draft slot with the median slot of the drafted rookies.
    drafted = pool[pool["undrafted"] == 0]
    round_fallback = float(drafted["draft_round"].median()) if len(drafted) else 20.0
    pick_fallback = float(drafted["draft_pick"].median()) if len(drafted) else 260.0
    pool["draft_round"] = pool["draft_round"].fillna(round_fallback)
    pool["draft_pick"] = pool["draft_pick"].fillna(pick_fallback)
    # Adds the same draft capital columns the model trained on.
    pool = add_draft_capital_basis(pool)

    return pool


def build_rookie_projections(
    bio: pd.DataFrame,
    rookie_results: dict,
    target_season: int,
    age_games_model: dict,
) -> pd.DataFrame:
    """Project this year's rookies with the same columns as the veteran board,
    so they go through the same VOR and tiers. It marks them as rookie
    projections. Projected games use the same age curve (`age_games_model`)
    as the veterans."""
    from fantasy_football_draft_model.valuation import project_games

    rows = []
    for pos, result in rookie_results.items():
        if result is None:
            continue
        pool = latest_rookie_inputs(bio, pos, target_season)
        if pool.empty:
            continue

        model = result["model"]
        resid_p20 = result["metrics"]["resid_p20"]
        resid_p80 = result["metrics"]["resid_p80"]
        # Uses the features this position's model was fit on.
        feats = result.get("features", rookie_features_for_position(pos))
        pred_ppg = model.predict(pool[feats])

        # Projects season points, floor, and ceiling for each rookie.
        for i, (_, r) in enumerate(pool.iterrows()):
            g = project_games(pos, r["age"], age_games_model)
            proj_total = pred_ppg[i] * g
            floor_ppg = max(0.0, pred_ppg[i] + resid_p20)
            ceil_ppg = max(0.0, pred_ppg[i] + resid_p80)
            rows.append({
                "player_id": r["player_id"],
                "name": r.get("display_name"),
                "pos": pos,
                "team": r.get("latest_team"),
                "age": round(r["age"], 1) if pd.notna(r["age"]) else None,
                "pred_ppg": round(float(pred_ppg[i]), 2),
                "proj_games": round(g, 1),
                "proj_points": round(proj_total, 1),
                "floor_points": round(floor_ppg * g, 1),
                "ceil_points": round(ceil_ppg * g, 1),
                "model": "rookie_prior",
            })
    return pd.DataFrame(rows)
