"""
durability_model.py: Projects how many games each player will play next
season.

The age model in valuation.py only looks at a player's age, which did about as
well as just guessing the same number of games for everyone at each position.
This model adds how much he played in each of the last two seasons to the
equation.

How it works:
1. First it divides a player's games by the length of the season (either 16 or
   17 games), for this season and the one before.
2. Then it separates hurt starters from backups by looking at the two seasons
   together (PLAYING_TIME_COLS). A starter who got hurt and a career backup can
   both play 7 games in a season.
3. Then it tests this model against the base age model.
4. It only uses this model if it beats the age model.

I originally tried adding the weekly injury report, but it didn't help:
1.  It only lists a body part and not a diagnosis, so a torn ACL and a bruised
    knee looked the same.
2.  Players on injured reserve stopped showing up on it, so the worst injuries
    were often missing.
3.  Two seasons of playing time already cover most of what the injury report
    would tell us.

I retained the injury report test in case better data becomes available and
changes the answer.
"""
from __future__ import annotations
import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from fantasy_football_draft_model.injuries import (
    CURRENT_FEATURE_COLS, FEATURE_COLS as INJURY_HISTORY_COLS,
)
from fantasy_football_draft_model.model import WeightedScaler

logger = logging.getLogger(__name__)

# Minimum rows to fit a position, and to train on in each test fold.
MIN_ROWS_FOR_DURABILITY_MODEL = 60
MIN_TRAIN_ROWS_PER_FOLD = 40

# Ridge penalty. I kept it the same for every model so the comparison only
# depends on which features each one gets.
DURABILITY_ALPHA = 10.0

# Finds the season length using a high quantile instead of the absolute max. A
# player traded midseason could skip both teams' bye weeks and show one more
# game than the season actually had.
SEASON_LENGTH_QUANTILE = 0.995

# Playing time over the last two seasons. The last three columns combine both
# seasons, so we can tell a hurt starter from a backup.
PLAYING_TIME_COLS = [
    "games", "availability", "games_prev_season", "availability_prev_season",
    "avail_x_prev", "avail_best_2yr", "avail_worst_2yr",
]
AGE_COLS = ["age", "age_sq"]


def season_length(stats: pd.DataFrame, positions=("QB", "RB", "WR", "TE")) -> pd.Series:
    """Return the number of games in each season."""
    skill = stats[stats["position"].isin(list(positions))]
    return skill.groupby("season")["games"].quantile(SEASON_LENGTH_QUANTILE).round()


def add_availability_features(frame: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Add the playing time features to each player's season."""
    out = frame.copy()
    # Divides games played by the length of the season.
    sl = season_length(stats).rename("season_games")
    out = out.drop(columns=[c for c in ["season_games"] if c in out.columns])
    out = out.merge(sl, left_on="season", right_index=True, how="left")
    out["season_games"] = out["season_games"].fillna(sl.median())
    out["availability"] = (out["games"] / out["season_games"]).clip(upper=1.0)

    # Adds last season's games from the raw stats.
    prev = stats[["player_id", "season", "games"]].dropna(subset=["player_id"]).copy()
    prev = prev.groupby(["player_id", "season"], as_index=False)["games"].max()
    prev["season"] += 1
    prev = prev.rename(columns={"games": "games_prev_season"})
    out = out.drop(columns=[c for c in ["games_prev_season"] if c in out.columns])
    out = out.merge(prev, on=["player_id", "season"], how="left")
    out["games_prev_season"] = out["games_prev_season"].fillna(0.0)
    # Uses last season's own length, since the NFL went from 16 to 17 games in
    # 2021.
    prev_len = (out["season"] - 1).map(sl.to_dict()).astype(float)
    out["availability_prev_season"] = (
        out["games_prev_season"] / prev_len.fillna(sl.median())).clip(upper=1.0)

    # Combines the two seasons.
    a, ap = out["availability"], out["availability_prev_season"]
    out["avail_x_prev"] = a * ap
    out["avail_best_2yr"] = np.maximum(a, ap)
    out["avail_worst_2yr"] = np.minimum(a, ap)

    if "age_sq" not in out.columns:
        from fantasy_football_draft_model.features import AGE_CENTER
        out["age_sq"] = (out["age"] - AGE_CENTER) ** 2
    return out


# The playing time model, which the injury models need to beat.
BASE_CANDIDATE = "playing_time"


def candidate_feature_sets() -> dict[str, list[str]]:
    """Return the features each model uses. The first uses age and playing time.
    The rest test the injury report."""
    return {
        BASE_CANDIDATE: AGE_COLS + PLAYING_TIME_COLS,
        "playing_time_injury": AGE_COLS + PLAYING_TIME_COLS + CURRENT_FEATURE_COLS,
        "playing_time_injury_history": (AGE_COLS + PLAYING_TIME_COLS
                                        + CURRENT_FEATURE_COLS + INJURY_HISTORY_COLS),
        "age_injury_only": AGE_COLS + CURRENT_FEATURE_COLS + INJURY_HISTORY_COLS,
    }


def injury_candidates() -> list[str]:
    return [k for k in candidate_feature_sets() if k != BASE_CANDIDATE]


def _new_model() -> Pipeline:
    return Pipeline([("scaler", WeightedScaler()), ("ridge", Ridge(alpha=DURABILITY_ALPHA))])


def _loso_errors(sub: pd.DataFrame, feats: list[str]) -> np.ndarray:
    """Leave out one season at a time, and return the error on every row by season."""
    errs: list[float] = []
    seasons: list[int] = []
    for s in sorted(sub["season"].unique()):
        train = sub[sub["season"] != s]
        test = sub[sub["season"] == s]
        if len(train) < MIN_TRAIN_ROWS_PER_FOLD or not len(test):
            continue
        m = _new_model()
        m.fit(train[feats], train["label_games"])
        cap = float(test["season_games"].iloc[0])
        pred = np.clip(m.predict(test[feats]), 0.0, cap)
        errs.extend(np.abs(test["label_games"].to_numpy() - pred).tolist())
        seasons.extend([int(s)] * len(test))
    return np.asarray(errs, dtype=float), np.asarray(seasons, dtype=int)


def _mae(errs: np.ndarray) -> float:
    return float(np.mean(errs)) if len(errs) else float("inf")


# How many standard errors a model has to win by. I used 2 because comparing
# several models at once makes it easy for one to win by sheer luck.
BEAT_SE_MULTIPLE = 2.0


def _beats(rich: np.ndarray, simple: np.ndarray,
           se_multiple: float = BEAT_SE_MULTIPLE) -> tuple[bool, float, float]:
    """Check if a new model beats the simpler one by more than luck."""
    if len(rich) != len(simple) or not len(rich):
        return (False, float("nan"), float("nan"))
    diff = simple - rich                      # positive => rich is better
    delta = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else float("inf")
    return (delta > se_multiple * se, delta, se)


def fit_durability_model(panel: pd.DataFrame, baseline_cv_mae: dict) -> dict:
    """Test every model at each position, and use the winner.

    `baseline_cv_mae` is the age model's error at each position. `edge_mae` is
    how many games closer the winner is than the basic age model. If it isn't above
    0, the projection uses the age model instead.
    """
    from fantasy_football_draft_model.injuries import FIRST_SEASON as INJURY_FIRST_SEASON

    out = {}
    sets = candidate_feature_sets()
    all_cols = sorted({c for f in sets.values() for c in f})

    for pos in sorted(panel["position"].dropna().unique()):
        sub = panel[panel["position"] == pos].copy()
        # Fills any missing feature with 0.
        for c in all_cols:
            if c not in sub.columns:
                sub[c] = 0.0
            sub[c] = pd.to_numeric(sub[c], errors="coerce").fillna(0.0)
        sub = sub.dropna(subset=["age", "season", "label_games", "season_games"])

        # Skips positions without enough data.
        base = baseline_cv_mae.get(pos)
        blank = {"method": "insufficient_data", "model": None, "features": None,
                 "cv_mae": None, "baseline_cv_mae": base, "edge_mae": None,
                 "candidates": {}, "injury_era": {}}
        if len(sub) < MIN_ROWS_FOR_DURABILITY_MODEL or sub["season"].nunique() < 3:
            out[pos] = blank
            continue

        # Scores every model using the same left-out season strategy.
        scored = {name: _loso_errors(sub, feats) for name, feats in sets.items()}
        if not len(scored[BASE_CANDIDATE][0]):
            out[pos] = blank
            continue

        pt_errs, pt_seasons = scored[BASE_CANDIDATE]
        era_mask = pt_seasons >= INJURY_FIRST_SEASON
        candidates = {name: round(_mae(e), 3) for name, (e, _) in scored.items()}

        # Compares the injury models to playing time, but only on seasons that
        # have an injury report (2009 on). Models train on all seasons though.
        era_table: dict[str, dict] = {}
        winner, winner_delta = None, 0.0
        if era_mask.sum() >= MIN_ROWS_FOR_DURABILITY_MODEL:
            era_table[BASE_CANDIDATE] = {"cv_mae": round(_mae(pt_errs[era_mask]), 3),
                                          "delta_vs_playing_time": 0.0, "se": None,
                                          "shipped": False}
            for name in injury_candidates():
                errs = scored[name][0]
                if len(errs) != len(pt_errs):
                    continue
                ok, delta, se = _beats(errs[era_mask], pt_errs[era_mask])
                era_table[name] = {
                    "cv_mae": round(_mae(errs[era_mask]), 3),
                    "delta_vs_playing_time": round(delta, 4) if np.isfinite(delta) else None,
                    "se": round(se, 4) if np.isfinite(se) else None,
                    "shipped": False,
                }
                if ok and delta > winner_delta:
                    winner, winner_delta = name, delta
        if winner is not None:
            era_table[winner]["shipped"] = True

        # Uses the playing time model unless an injury model won.
        best = winner or BASE_CANDIDATE
        best_mae = _mae(scored[best][0])
        edge = (base - best_mae) if base is not None else None

        # Fits on every season if it beat the basic age model.
        model = None
        if edge is not None and edge > 0:
            model = _new_model()
            model.fit(sub[sets[best]], sub["label_games"])

        out[pos] = {
            "method": best,
            "model": model,
            "features": list(sets[best]),
            "cv_mae": round(best_mae, 3),
            "baseline_cv_mae": base,
            "edge_mae": round(edge, 3) if edge is not None else None,
            "candidates": candidates,
            "injury_era": era_table,
            "n_rows": len(sub),
            "n_injury_era_scored": int(era_mask.sum()),
            "season_games_cap": float(sub["season_games"].max()),
        }
    return out


def project_games_durability(position: str, row: pd.Series, durability_model: dict,
                              fallback: float = 15.0) -> float:
    """Project games for one player using his position's model."""
    m = durability_model.get(position)
    if m is None or m.get("model") is None or m.get("features") is None:
        return fallback
    if pd.isna(row.get("age")):
        return fallback
    x = pd.DataFrame([{c: row.get(c, 0.0) for c in m["features"]}])
    x = x.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    cap = m.get("season_games_cap") or 18.0
    return float(np.clip(m["model"].predict(x)[0], 0.0, cap))


def build_games_projection(position: str, row: pd.Series, age_games_model: dict,
                            durability_model: dict) -> float:
    """Project games for one player. It uses this model if it beat the age model
    at his position. Otherwise it uses the age model."""
    from fantasy_football_draft_model.valuation import project_games

    m = durability_model.get(position)
    if m is not None and m.get("edge_mae") is not None and m["edge_mae"] > 0:
        return project_games_durability(
            position, row, durability_model,
            fallback=project_games(position, row.get("age"), age_games_model))
    return project_games(position, row.get("age"), age_games_model)


def build_games_projection_batch(position: str, rows: pd.DataFrame,
                                  age_games_model: dict,
                                  durability_model: dict) -> np.ndarray:
    """Do the same as `build_games_projection`, but for every player at a
    position at once."""
    from fantasy_football_draft_model.valuation import project_games_batch

    fallback = project_games_batch(position, rows["age"], age_games_model)
    m = durability_model.get(position)
    if m is None or m.get("edge_mae") is None or m["edge_mae"] <= 0:
        return fallback
    if m.get("model") is None or m.get("features") is None:
        return fallback

    # Projects every player, keeping games between 0 and a full season.
    feats = list(m["features"])
    X = pd.DataFrame({c: (rows[c] if c in rows.columns else 0.0) for c in feats},
                     index=rows.index)
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    cap = m.get("season_games_cap") or 18.0
    pred = np.clip(m["model"].predict(X), 0.0, cap)
    has_age = pd.to_numeric(rows["age"], errors="coerce").notna().to_numpy()
    return np.where(has_age, pred, fallback)
