"""
model.py: The models that project each player's PPR points per game next season.

There is a unique model for each position (QB, RB, WR, TE). For each one I:

1. Split the data by time: Trained it on seasons through 2019, and tested on 2020-2025.
   This way the model was tested and graded on seasons it never saw.
2. Adjusted weight by games played: I weighted each row by games / 17,
   so seasons with only a few games count less in the fit.
3. Fit and compared three different models: Ridge regression, gradient-boosted trees
   (GBM), and a blend of the two. Whichever has the lowest error on the test
   seasons ships as final.
4. Compared against a simple baseline: I compare every result to just
   guessing a player scores the same next season as he did this season.
5. Built floor and ceiling bands: Two quantile regression models predict each
   player's 20th and 80th percentile outcome. I check that the real
   result lands inside that band around 60% of the time for previous seasons.
6. Cache the fitted models: Fitting all four positions takes a few minutes,
   so the results are saved and only refit when the data, features, settings
   or this code change.
"""
from __future__ import annotations
import logging
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, QuantileRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, d2_pinball_score
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from fantasy_football_draft_model.features import POS_FEATURES, build_supervised_panel
from fantasy_football_draft_model.config import DEFAULT_CONFIG
from fantasy_football_draft_model import paths

logger = logging.getLogger(__name__)

# A few settings are read from config.py, including the Ridge penalty values to try, and the
# cutoff year that splits training seasons from test seasons.
ALPHAS = DEFAULT_CONFIG.model.alphas
BACKTEST_CUTOFF_LABEL_YEAR = DEFAULT_CONFIG.model.backtest_cutoff_label_year

# Floor and ceiling percentiles. Each player gets his own range, predicted
# from his own stats.
QUANTILE_LOW = 0.20
QUANTILE_HIGH = 0.80

# Penalty values to try for the quantile models.
QUANTILE_ALPHAS = [0.01, 0.1, 1.0]
QUANTILE_SOLVER = "highs"  # exact linear program solver
# The fewest past seasons needed for cross-validation.
MIN_TRAIN_YEARS = DEFAULT_CONFIG.model.min_train_years

# Settings to try for the gradient-boosted tree model (GBM). GBM is a
# nonlinear, tree-based model, so comparing it to Ridge tests whether a more
# flexible model does better.
GBM_PARAM_GRID = {
    "gbm__learning_rate": [0.05, 0.1],
    "gbm__max_iter": [200],
    "gbm__max_leaf_nodes": [15, 31],
}

class WeightedScaler(BaseEstimator, TransformerMixin):
    """A standard scaler that uses sample weights.
    Each feature's mean and variance are weighted
    by games played just like the model itself.

    I compute variance directly as a weighted average of squared differences,
    which can't go negative from rounding errors when a feature is constant."""

    def fit(self, X, y=None, sample_weight=None):
        # Without weights this is a normal mean and standard deviation.
        # With weights, both are weighted by games played.
        X = np.asarray(X, dtype=np.float64)
        if sample_weight is None:
            self.mean_ = np.mean(X, axis=0)
            self.scale_ = np.std(X, axis=0)
        else:
            w = np.asarray(sample_weight, dtype=np.float64)
            self.mean_ = np.average(X, axis=0, weights=w)
            variance = np.average((X - self.mean_) ** 2, axis=0, weights=w)
            self.scale_ = np.sqrt(variance)

        # A constant feature has a standard deviation of 0. I override it to 1 so we
        # never divide by 0.
        self.scale_[self.scale_ == 0.0] = 1.0
        return self

    def transform(self, X):
        # Standardize each feature using the mean and scale from fit().
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) / self.scale_


def last_train_season(cutoff_label_year: int = BACKTEST_CUTOFF_LABEL_YEAR) -> int:
    """The newest season whose features can be used in training.

    Each row's label year relates to a year after its feature season (stats
    from 2018 predict 2019). Training uses label years before the cutoff, so
    the last safe feature season is cutoff - 2, not cutoff - 1.
    """
    return cutoff_label_year - 2


def _blocked_time_series_splits(
    label_years: np.ndarray, min_train_years: int = MIN_TRAIN_YEARS, min_test_size: int | None = None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Building time-ordered cross-validation folds.

    Each fold tests on the next season (or seasons) and trains on every
    season before it.

    `min_test_size`: If one season has too few rows, I grow the
    test block to include the next season too, until it's big enough. This
    came up for small groups like rookie QBs, where one season could have only
    4 or 5 players. A fold scored on so few players doesn't actually mean anything,
    so I expand the test block.
    """
    # Start testing once there are `min_train_years` seasons to train on.
    years = np.sort(np.unique(label_years))
    splits = []
    i = min_train_years
    while i < len(years):
        # Test on this season, and keep adding seasons if the block is too
        # small. Train on every season before the test block.
        j = i
        test_idx = np.where(label_years == years[j])[0]
        while min_test_size is not None and len(test_idx) < min_test_size and j + 1 < len(years):
            j += 1
            test_idx = np.where(np.isin(label_years, years[i:j + 1]))[0]
        train_idx = np.where(np.isin(label_years, years[:i]))[0]
        if len(train_idx) > 0 and len(test_idx) > 0:
            splits.append((train_idx, test_idx))
        i = j + 1
    return splits


class _WeightedR2Scorer:
    """Scores each model in the cross-validation search using weighted R².

    I train and score the models with games-played weights.

    For each fold, `.loc[X.index]` pulls the weights for exactly the rows in
    that fold.

    I made this a class instead of a function defined inside another function,
    because the fitted models keep a reference to it and Python can't save
    a function defined that way. Without this, none of the fitted
    models could be cached.
    """

    def __init__(self, sample_weights: pd.Series):
        self.sample_weights = sample_weights

    def __call__(self, estimator, X, y):
        w = self.sample_weights.loc[X.index].to_numpy()
        return r2_score(y, estimator.predict(X), sample_weight=w)


def _weighted_r2_scorer(sample_weights: pd.Series) -> _WeightedR2Scorer:
    return _WeightedR2Scorer(sample_weights)


# How many CPU cores each grid search can use. -1 means all of them. When
# several positions are fit at once, run_all_cached sets this to 1 in each
# worker so they won't fight over the same cores.
INNER_N_JOBS = -1


def _fit(
    X: pd.DataFrame,
    y: pd.Series,
    label_years: np.ndarray,
    sample_weights: pd.Series | None = None,
    min_test_size: int | None = None,
) -> GridSearchCV:
    """Fit the Ridge model, picking its penalty (alpha) with time-ordered
    cross-validation and the weighted R² scorer."""
    # Build the folds. Need at least 2 folds for cross validation.
    cv_splits = _blocked_time_series_splits(np.asarray(label_years), min_test_size=min_test_size)
    if len(cv_splits) < 2:
        raise ValueError(
            f"Only {len(cv_splits)} blocked time-series CV fold(s) available "
            f"(need >=2). label_years span: {np.unique(label_years)}"
        )
    # Standardize the features and fit Ridge.
    pipeline = Pipeline([("scaler", WeightedScaler()), ("ridge", Ridge())])

    scoring = _weighted_r2_scorer(sample_weights) if sample_weights is not None else None

    search = GridSearchCV(
        pipeline,
        param_grid={"ridge__alpha": ALPHAS},
        cv=cv_splits,
        scoring=scoring,
        refit=True,
        n_jobs=1,
    )

    # Pass the games-played weights to both the scaler and the model.
    fit_kwargs = {}
    if sample_weights is not None:
        w = sample_weights.loc[X.index].to_numpy()
        fit_kwargs["scaler__sample_weight"] = w
        fit_kwargs["ridge__sample_weight"] = w

    search.fit(X, y, **fit_kwargs)
    return search

def _fit_gbm(
    X: pd.DataFrame,
    y: pd.Series,
    label_years: np.ndarray,
    sample_weights: pd.Series | None = None,
) -> GridSearchCV:
    """Fit the gradient-boosted tree model (GBM) with the same folds and weights as the ridge model.

    Two big differences from Ridge:
      - No scaling: Tree splits don't depend on the scale of the features.
      - No early stopping: GBM's early stopping holds out random rows, which
        could include rows from later seasons than the ones it trains on.
        Instead, the settings in GBM_PARAM_GRID control model size.
    """
    cv_splits = _blocked_time_series_splits(np.asarray(label_years))
    if len(cv_splits) < 2:
        raise ValueError(
            f"Only {len(cv_splits)} blocked time-series CV fold(s) available "
            f"(need >=2). label_years span: {np.unique(label_years)}"
        )
    pipeline = Pipeline([
        ("gbm", HistGradientBoostingRegressor(early_stopping=False, random_state=0)),
    ])

    scoring = _weighted_r2_scorer(sample_weights) if sample_weights is not None else None

    search = GridSearchCV(
        pipeline,
        param_grid=GBM_PARAM_GRID,
        cv=cv_splits,
        scoring=scoring,
        refit=True,
        n_jobs=INNER_N_JOBS,
    )

    fit_kwargs = {}
    if sample_weights is not None:
        w = sample_weights.loc[X.index].to_numpy()
        fit_kwargs["gbm__sample_weight"] = w

    search.fit(X, y, **fit_kwargs)
    return search

class StackedEnsemble:
    """A blend of the Ridge and GBM models: weight * ridge + (1 - weight) * gbm.

    The weight is picked by how well each model predicted rows it hadn't been
    trained on. I used a simple weighted average instead of fitting a second
    model on top, since there isn't enough data to fit anything more complex
    without overfitting.

    It has a `.predict(X)` method, so it can be used anywhere the Ridge model
    could.
    """

    def __init__(self, ridge_model: GridSearchCV, gbm_model: GridSearchCV, weight: float,
                 oof_ridge_mae: float | None = None, oof_gbm_mae: float | None = None,
                 oof_blend_mae: float | None = None):
        self.ridge_model = ridge_model
        self.gbm_model = gbm_model
        self.weight = float(np.clip(weight, 0.0, 1.0))
        self.oof_ridge_mae = oof_ridge_mae
        self.oof_gbm_mae = oof_gbm_mae
        self.oof_blend_mae = oof_blend_mae

    def predict(self, X):
        # Predict with both models and take the weighted average.
        rp = np.asarray(self.ridge_model.predict(X), dtype=float)
        gp = np.asarray(self.gbm_model.predict(X), dtype=float)
        return self.weight * rp + (1.0 - self.weight) * gp


# Blend weights to try, from 0 (all GBM) to 1 (all Ridge) in steps of 0.05.
BLEND_WEIGHT_GRID = np.linspace(0.0, 1.0, 21)


def _oof_stacking_predictions(
    X: pd.DataFrame, y: pd.Series, label_years: np.ndarray, sample_weights: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ridge and GBM predictions on training rows they didn't use.

    For each time-ordered fold, both models are fit on the earlier seasons
    and predict the later one. These predictions are what the blend weight is
    chosen from, so the weight isn't picked using rows the models were trained
    on.

    Returns (actual, ridge predictions, gbm predictions, row weights).
    """
    splits = _blocked_time_series_splits(np.asarray(label_years))
    # Fit both models on each fold's training seasons and predict its test
    # season. Skips a fold if it's too small to cross-validate inside.
    true_parts, ridge_parts, gbm_parts, w_parts = [], [], [], []
    for train_idx, test_idx in splits:
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_te = X.iloc[test_idx]
        w_tr = sample_weights.iloc[train_idx]
        fold_years = np.asarray(label_years)[train_idx]
        try:
            r_fold = _fit(X_tr, y_tr, fold_years, sample_weights=w_tr)
            g_fold = _fit_gbm(X_tr, y_tr, fold_years, sample_weights=w_tr)
        except ValueError:
            continue
        true_parts.append(y.iloc[test_idx].to_numpy())
        ridge_parts.append(np.asarray(r_fold.predict(X_te), dtype=float))
        gbm_parts.append(np.asarray(g_fold.predict(X_te), dtype=float))
        w_parts.append(sample_weights.iloc[test_idx].to_numpy())

    # Stacks the fold results into single arrays.
    if not true_parts:
        return (np.array([]), np.array([]), np.array([]), np.array([]))
    return (
        np.concatenate(true_parts), np.concatenate(ridge_parts),
        np.concatenate(gbm_parts), np.concatenate(w_parts),
    )


def _fit_stacked_ensemble(
    X: pd.DataFrame, y: pd.Series, label_years: np.ndarray, sample_weights: pd.Series,
    ridge_full: GridSearchCV | None = None, gbm_full: GridSearchCV | None = None,
) -> StackedEnsemble:
    """Fit the blended model.

    First it picks the blend weight using the out-of-fold predictions, then it fits
    both models on all of `X` and `y` for the final version.

    If you already fit Ridge or GBM on this exact data, you can pass
    them in as `ridge_full` / `gbm_full` to skip refitting them, saving time.
    """
    oof_true, oof_ridge, oof_gbm, oof_w = _oof_stacking_predictions(X, y, label_years, sample_weights)

    # I default to a 50/50 blend if fewer than 20 out-of-fold rows.
    if len(oof_true) < 20:
        best_w = 0.5
        oof_ridge_mae = oof_gbm_mae = oof_blend_mae = None
    else:
        # Tries every weight on the grid and keeps the one with the lowest
        # weighted mean absolute error (MAE).
        best_w, best_mae = 0.5, float("inf")
        for w in BLEND_WEIGHT_GRID:
            blend = w * oof_ridge + (1.0 - w) * oof_gbm
            mae = mean_absolute_error(oof_true, blend, sample_weight=oof_w)
            if mae < best_mae - 1e-9:
                best_mae, best_w = mae, w
        # Records each model's error alone for comparison.
        oof_ridge_mae = mean_absolute_error(oof_true, oof_ridge, sample_weight=oof_w)
        oof_gbm_mae = mean_absolute_error(oof_true, oof_gbm, sample_weight=oof_w)
        oof_blend_mae = best_mae

    # Fits the final versions on all the data, unless they were passed in.
    if ridge_full is None:
        ridge_full = _fit(X, y, label_years, sample_weights=sample_weights)
    if gbm_full is None:
        gbm_full = _fit_gbm(X, y, label_years, sample_weights=sample_weights)
    return StackedEnsemble(ridge_full, gbm_full, best_w, oof_ridge_mae, oof_gbm_mae, oof_blend_mae)


class _WeightedPinballScorer:
    """Scores each quantile model in the cross-validation search, with the
    same games-played weights I trained it with.

    It uses the D² pinball score, which is like R² but for quantile models.
    Higher is better.
    """

    def __init__(self, sample_weights: pd.Series, quantile: float):
        self.sample_weights = sample_weights
        self.quantile = quantile

    def __call__(self, estimator, X, y):
        w = self.sample_weights.loc[X.index].to_numpy()
        return d2_pinball_score(y, estimator.predict(X), sample_weight=w, alpha=self.quantile)


def _weighted_pinball_scorer(sample_weights: pd.Series, quantile: float) -> _WeightedPinballScorer:
    return _WeightedPinballScorer(sample_weights, quantile)


def _fit_quantile(
    X: pd.DataFrame,
    y: pd.Series,
    label_years: np.ndarray,
    quantile: float,
    sample_weights: pd.Series | None = None,
) -> GridSearchCV:
    """Fits a quantile regression model that predicts a given percentile of a
    player's next-season points per game from his own stats.

    Called twice, at QUANTILE_LOW (20th) and QUANTILE_HIGH (80th).
    Uses the same folds, weighted scaler, and weighted scoring as the Ridge model.
    """
    cv_splits = _blocked_time_series_splits(np.asarray(label_years))
    if len(cv_splits) < 2:
        raise ValueError(
            f"Only {len(cv_splits)} blocked time-series CV fold(s) available "
            f"(need >=2). label_years span: {np.unique(label_years)}"
        )
    pipeline = Pipeline([
        ("scaler", WeightedScaler()),
        ("quantile", QuantileRegressor(quantile=quantile, solver=QUANTILE_SOLVER)),
    ])

    scoring = _weighted_pinball_scorer(sample_weights, quantile) if sample_weights is not None else None

    search = GridSearchCV(
        pipeline,
        param_grid={"quantile__alpha": QUANTILE_ALPHAS},
        cv=cv_splits,
        scoring=scoring,
        refit=True,
        n_jobs=INNER_N_JOBS,
    )

    fit_kwargs = {}
    if sample_weights is not None:
        w = sample_weights.loc[X.index].to_numpy()
        fit_kwargs["scaler__sample_weight"] = w
        fit_kwargs["quantile__sample_weight"] = w

    search.fit(X, y, **fit_kwargs)
    return search


def _pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Missing high and missing low are penalized by different amounts."""
    diff = y_true - y_pred
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def _conditional_band_metrics(
    y_test: np.ndarray,
    mean_preds_test: np.ndarray,
    pred_q20_test: np.ndarray,
    pred_q80_test: np.ndarray,
    resid_p20: float,
    resid_p80: float,
) -> dict:
    """Check the per-player floor/ceiling band on the test seasons.

      1. Does the real result land inside [floor, ceiling] 60%
         of the time? Reported with a Wilson confidence interval.
      2. How does it compare against a constant floor/ceiling per position?

    The two quantile models are fit separately, so it is theoretically possible for a floor
    to come out above the ceiling.
    Model catches them and swaps for reasonable floor/ceiling.
    """
    # Swap any rows where the floor came out above the ceiling, and count them.
    lo = np.minimum(pred_q20_test, pred_q80_test)
    hi = np.maximum(pred_q20_test, pred_q80_test)
    n_crossed = int(np.sum(pred_q20_test > pred_q80_test))

    # How often the real result landed inside the band.
    total = len(y_test)
    covered = int(np.sum((y_test >= lo) & (y_test <= hi)))
    rate = covered / total if total else None
    ci_lo, ci_hi = _wilson_ci(covered, total) if total else (float("nan"), float("nan"))

    # The same range around every player's projection.
    flat_lo = mean_preds_test + resid_p20
    flat_hi = mean_preds_test + resid_p80
    flat_lo, flat_hi = np.minimum(flat_lo, flat_hi), np.maximum(flat_lo, flat_hi)

    # Average pinball loss of the floor and ceiling, for each range.
    pinball_conditional = 0.5 * (
        _pinball_loss(y_test, lo, QUANTILE_LOW) + _pinball_loss(y_test, hi, QUANTILE_HIGH)
    )
    pinball_flat = 0.5 * (
        _pinball_loss(y_test, flat_lo, QUANTILE_LOW) + _pinball_loss(y_test, flat_hi, QUANTILE_HIGH)
    )

    band_width = hi - lo

    return {
        "coverage_target": 0.60,
        "coverage_n": total,
        "coverage_covered": covered,
        "coverage_rate": round(rate, 3) if rate is not None else None,
        "coverage_ci_low": round(ci_lo, 3) if not np.isnan(ci_lo) else None,
        "coverage_ci_high": round(ci_hi, 3) if not np.isnan(ci_hi) else None,
        # Lower pinball loss is better. An edge above 0 means the per-player
        # range beat the constant range.
        "pinball_conditional": round(pinball_conditional, 4),
        "pinball_flat_baseline": round(pinball_flat, 4),
        "pinball_edge_vs_flat": round(pinball_flat - pinball_conditional, 4),
        "band_width_mean": round(float(np.mean(band_width)), 2),
        "band_width_std": round(float(np.std(band_width)), 2),
        "n_quantile_crossings": n_crossed,
    }


def _wilson_ci(covered: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson confidence interval for a proportion (here, coverage rate).

    I used Wilson because samples are small and Wilson stays accurate near 0% or 100%.
    """
    if total == 0:
        return (float("nan"), float("nan"))
    phat = covered / total
    denom = 1 + z**2 / total
    center = phat + z**2 / (2 * total)
    margin = z * np.sqrt((phat * (1 - phat) + z**2 / (4 * total)) / total)
    return ((center - margin) / denom, (center + margin) / denom)


def _loyo_band_coverage(test: pd.DataFrame, resid: np.ndarray) -> dict:
    """Check the flat floor/ceiling range's coverage, leaving out one test
    season at a time.

    For each test season, I built the 20th/80th
    percentile range from the other seasons and checked how often that held-out
    season lands inside it.

    With only about 5 test seasons, the coverage number has uncertainty, which is why
    I included a Wilson confidence interval.
    """
    # For each test season, build the range from the other seasons and count
    # how many of this season's results land inside it.
    years = np.sort(test["label_year"].unique())
    covered = 0
    total = 0
    for y in years:
        is_y = (test["label_year"] == y).to_numpy()
        other_resid = resid[~is_y]
        if len(other_resid) < 5:
            continue  # too few rows left to build a band
        p20 = np.percentile(other_resid, 20)
        p80 = np.percentile(other_resid, 80)
        y_resid = resid[is_y]
        covered += int(((y_resid >= p20) & (y_resid <= p80)).sum())
        total += len(y_resid)

    # Overall coverage rate and its confidence interval.
    if total == 0:
        return {
            "coverage_n": 0, "coverage_covered": 0, "coverage_rate": None,
            "coverage_ci_low": None, "coverage_ci_high": None,
        }

    rate = covered / total
    lo, hi = _wilson_ci(covered, total)
    return {
        "coverage_n": total,
        "coverage_covered": covered,
        "coverage_rate": round(rate, 3),
        "coverage_ci_low": round(lo, 3),
        "coverage_ci_high": round(hi, 3),
    }


def walk_forward_backtest(
    df: pd.DataFrame,
    position: str,
    min_train_years: int = MIN_TRAIN_YEARS,
    include_gbm: bool = True,
) -> pd.DataFrame:
    """Walk-forward backtest: for each test season, retrain on every season
    before it and test on that season only, then move forward a season.

    This is stricter than backtest_and_train, which fits one model on the
    seasons before the cutoff and tests it on all the later seasons at once.
    Retraining every season shows whether the model holds up going forward.
    Comparing the two on the most recent season shows whether the single
    model has gone stale.

    A season is skipped if there aren't yet enough earlier seasons to
    cross-validate.

    Returns one row per position and season, with the model's results, the
    simple baseline's, and (if include_gbm) the GBM's.
    """
    # Build this position's training rows and its list of test seasons.
    panel = build_supervised_panel(df, position)
    feats = POS_FEATURES[position]
    panel["label_year"] = panel["season"] + 1

    test_years = sorted(
        panel.loc[panel["label_year"] >= BACKTEST_CUTOFF_LABEL_YEAR, "label_year"].unique()
    )

    rows = []
    for y in test_years:
        # Train on every season before y, test on season y.
        train = panel[panel["label_year"] < y].copy()
        test = panel[panel["label_year"] == y].copy()
        if test.empty:
            continue

        train_label_years = np.sort(train["label_year"].unique())
        if len(train_label_years) < min_train_years:
            continue  # not enough distinct prior years yet to form real CV folds

        # Fit Ridge on the training seasons.
        train_weights = train["games"] / 17.0
        try:
            wf_model = _fit(train[feats], train["label_ppg"], train["label_year"], sample_weights=train_weights)
        except ValueError:
            continue  # not enough seasons to form 2 folds

        # Score the model and the simple baseline on the test season.
        preds = wf_model.predict(test[feats])
        baseline_preds = test["ppr_ppg_raw"].to_numpy()
        baseline_r2 = r2_score(test["label_ppg"], baseline_preds)
        baseline_mae = mean_absolute_error(test["label_ppg"], baseline_preds)
        model_r2 = r2_score(test["label_ppg"], preds)
        model_mae = mean_absolute_error(test["label_ppg"], preds)

        row = {
            "position": position,
            "label_year": int(y),
            "train_span": f"{int(train_label_years.min())}-{int(train_label_years.max())}",
            "n_train_years": len(train_label_years),
            "n_train": len(train),
            "n_test": len(test),
            "alpha": wf_model.best_params_["ridge__alpha"],
            "r2": round(float(model_r2), 3),
            "mae": round(float(model_mae), 2),
            "baseline_r2": round(float(baseline_r2), 3),
            "baseline_mae": round(float(baseline_mae), 2),
            "r2_edge_vs_baseline": round(float(model_r2 - baseline_r2), 3),
            "mae_edge_vs_baseline": round(float(baseline_mae - model_mae), 2),
        }

        # Fit and score GBM model the same way, and compare against Ridge.
        # A positive edge means Ridge did better.
        if include_gbm:
            gbm_model = _fit_gbm(train[feats], train["label_ppg"], train["label_year"],
                                  sample_weights=train_weights)
            gbm_preds = gbm_model.predict(test[feats])
            gbm_r2 = float(r2_score(test["label_ppg"], gbm_preds))
            gbm_mae = float(mean_absolute_error(test["label_ppg"], gbm_preds))
            row.update({
                "gbm_r2": round(gbm_r2, 3),
                "gbm_mae": round(gbm_mae, 2),
                "r2_edge_vs_gbm": round(float(model_r2) - gbm_r2, 3),
                "mae_edge_vs_gbm": round(gbm_mae - float(model_mae), 2),
            })
        rows.append(row)

    return pd.DataFrame(rows)


# Columns for an empty walk-forward result.
WALK_FORWARD_COLUMNS = [
    "position", "label_year", "train_span", "n_train_years", "n_train", "n_test",
    "alpha", "r2", "mae", "baseline_r2", "baseline_mae",
    "r2_edge_vs_baseline", "mae_edge_vs_baseline",
]


def run_all_walk_forward(df: pd.DataFrame, include_gbm: bool = True) -> pd.DataFrame:
    """Run walk_forward_backtest for every position and combine the results.
    Leaves out positions with too little history."""
    frames = [walk_forward_backtest(df, pos, include_gbm=include_gbm) for pos in POS_FEATURES]
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=WALK_FORWARD_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def backtest_and_train(df: pd.DataFrame, position: str,
                        panel: pd.DataFrame | None = None) -> dict:
    """Backtest one position's models and fit the final versions.

    Returns the final model, the floor and ceiling models, Ridge's
    coefficients, and a `metrics` dict with every backtest result.

    `panel` lets you pass in this position's panel if you already built
    one. When it's given, `df` isn't used.
    """
    # Build this position's rows.
    if panel is None:
        panel = build_supervised_panel(df, position)
    else:
        panel = panel.copy()
    feats = POS_FEATURES[position]
    panel["label_year"] = panel["season"] + 1

    # Train on seasons before the cutoff, test on the rest.
    train = panel[panel["label_year"] < BACKTEST_CUTOFF_LABEL_YEAR].copy()
    test = panel[panel["label_year"] >= BACKTEST_CUTOFF_LABEL_YEAR].copy()

    # Weight each row by games played out of a 17-game season.
    train_weights = train["games"] / 17.0
    full_weights = panel["games"] / 17.0

    # Fit Ridge on the training seasons and score it on the test seasons.
    bt_model = _fit(train[feats], train["label_ppg"], train["label_year"], sample_weights=train_weights)
    preds = bt_model.predict(test[feats])
    resid = test["label_ppg"].values - preds

    # Guess that each player scores the same as last season.
    baseline_preds = test["ppr_ppg_raw"].to_numpy()
    baseline_r2 = r2_score(test["label_ppg"], baseline_preds)
    baseline_mae = mean_absolute_error(test["label_ppg"], baseline_preds)

    # Fit GBM the same way.
    gbm_model = _fit_gbm(train[feats], train["label_ppg"], train["label_year"], sample_weights=train_weights)
    gbm_preds = gbm_model.predict(test[feats])
    gbm_r2 = r2_score(test["label_ppg"], gbm_preds)
    gbm_mae = mean_absolute_error(test["label_ppg"], gbm_preds)

    # Fit the Ridge + GBM blend, passing in the two models we just fit so
    # they aren't fit again. The blend weight is picked on training data only.
    ens_model = _fit_stacked_ensemble(train[feats], train["label_ppg"], train["label_year"],
                                       train_weights, ridge_full=bt_model, gbm_full=gbm_model)
    ens_preds = ens_model.predict(test[feats])
    ens_r2 = r2_score(test["label_ppg"], ens_preds)
    ens_mae = mean_absolute_error(test["label_ppg"], ens_preds)

    # Collect every result. Each "edge" is how much the model beat the
    # comparison. Positive = better.
    metrics = {
        "position": position,
        "n_train": len(train),
        "n_test": len(test),
        "r2_oos": round(r2_score(test["label_ppg"], preds), 3),
        "mae_oos": round(mean_absolute_error(test["label_ppg"], preds), 2),
        "resid_std": round(float(np.std(resid, ddof=1)), 2),
        "resid_p20": round(float(np.percentile(resid, 20)), 2),
        "resid_p80": round(float(np.percentile(resid, 80)), 2),
        "coverage_target": 0.60,
        "baseline_r2_oos": round(float(baseline_r2), 3),
        "baseline_mae_oos": round(float(baseline_mae), 2),
        "r2_edge_vs_baseline": round(r2_score(test["label_ppg"], preds) - baseline_r2, 3),
        "mae_edge_vs_baseline": round(baseline_mae - mean_absolute_error(test["label_ppg"], preds), 2),
        "gbm_r2_oos": round(float(gbm_r2), 3),
        "gbm_mae_oos": round(float(gbm_mae), 2),
        "r2_edge_vs_gbm": round(r2_score(test["label_ppg"], preds) - gbm_r2, 3),
        "mae_edge_vs_gbm": round(gbm_mae - mean_absolute_error(test["label_ppg"], preds), 2),
        "ensemble_blend_weight_ridge": round(ens_model.weight, 2),
        "ensemble_oof_ridge_mae": ens_model.oof_ridge_mae,
        "ensemble_oof_gbm_mae": ens_model.oof_gbm_mae,
        "ensemble_oof_blend_mae": ens_model.oof_blend_mae,
        "ensemble_r2_oos": round(float(ens_r2), 3),
        "ensemble_mae_oos": round(float(ens_mae), 2),
        "mae_edge_ensemble_vs_best_solo": round(min(mean_absolute_error(test["label_ppg"], preds), gbm_mae) - ens_mae, 3),
    }
    # Coverage of the flat floor/ceiling range, one test season left out at a time.
    metrics.update(_loyo_band_coverage(test, resid))

    # Per-player floor/ceiling range: fit the 20th and 80th percentile models on
    # the training seasons and check them on the test seasons.
    q20_bt = _fit_quantile(train[feats], train["label_ppg"], train["label_year"],
                            QUANTILE_LOW, sample_weights=train_weights)
    q80_bt = _fit_quantile(train[feats], train["label_ppg"], train["label_year"],
                            QUANTILE_HIGH, sample_weights=train_weights)
    pred_q20_test = q20_bt.predict(test[feats])
    pred_q80_test = q80_bt.predict(test[feats])
    metrics["conditional_band"] = _conditional_band_metrics(
        test["label_ppg"].to_numpy(), preds, pred_q20_test, pred_q80_test,
        metrics["resid_p20"], metrics["resid_p80"],
    )

    # Results for just the most recent test season, from the same model. The
    # staleness check compares this against the walk-forward model for that
    # season, which is retrained through the season before.
    final_year = int(test["label_year"].max()) if len(test) else None
    if final_year is not None:
        final = test[test["label_year"] == final_year]
        final_preds = bt_model.predict(final[feats])
        metrics["final_year"] = final_year
        metrics["final_year_n_test"] = len(final)
        metrics["final_year_r2"] = round(float(r2_score(final["label_ppg"], final_preds)), 3)
        metrics["final_year_mae"] = round(float(mean_absolute_error(final["label_ppg"], final_preds)), 2)
    else:
        metrics["final_year"] = None
        metrics["final_year_n_test"] = 0
        metrics["final_year_r2"] = None
        metrics["final_year_mae"] = None

    # Fit the final Ridge on all seasons, and save its coefficients sorted by
    # size so you can see which features matter most.
    prod_ridge = _fit(panel[feats], panel["label_ppg"], panel["label_year"], sample_weights=full_weights)
    coefs = pd.Series(
        prod_ridge.best_estimator_.named_steps["ridge"].coef_, index=feats
    ).sort_values(key=np.abs, ascending=False)

    # Choose the model to ship as final. Whichever of Ridge, GBM or the blend had the
    # lowest mean absolute error on the test seasons is used. The blend usually won,
    # but not always.
    solo_ridge_mae = mean_absolute_error(test["label_ppg"], preds)
    candidates_oos_mae = {"ridge": solo_ridge_mae, "gbm": gbm_mae, "ensemble": ens_mae}
    shipped_name = min(candidates_oos_mae, key=candidates_oos_mae.get)
    metrics["shipped_model"] = shipped_name
    if shipped_name != "ensemble":
        print(f"    {position}: ensemble did not beat solo {shipped_name} on held-out MAE "
              f"({ens_mae:.2f} vs {candidates_oos_mae[shipped_name]:.2f}) -- shipping {shipped_name}.")

    # Fit the winning model on all seasons.
    if shipped_name == "ensemble":
        prod_model = _fit_stacked_ensemble(panel[feats], panel["label_ppg"], panel["label_year"],
                                            full_weights, ridge_full=prod_ridge)
    elif shipped_name == "gbm":
        prod_model = _fit_gbm(panel[feats], panel["label_ppg"], panel["label_year"], sample_weights=full_weights)
    else:
        prod_model = prod_ridge

    # Fit the final floor and ceiling models on all seasons. These are what
    # valuation.py uses on the draft board. They stay linear no matter which
    # point model shipped.
    prod_q20 = _fit_quantile(panel[feats], panel["label_ppg"], panel["label_year"],
                              QUANTILE_LOW, sample_weights=full_weights)
    prod_q80 = _fit_quantile(panel[feats], panel["label_ppg"], panel["label_year"],
                              QUANTILE_HIGH, sample_weights=full_weights)

    return {
        "metrics": metrics,
        "model": prod_model,
        "q20_model": prod_q20,
        "q80_model": prod_q80,
        "coefs": coefs,
        "alpha": prod_ridge.best_params_["ridge__alpha"],
    }


# Cached fitting
# Fitting all four positions takes a while, and the result is always
# the same for the same inputs. So it saves the fitted models, and reuses them as
# long as none of these have changed:
#
#   panel     a fingerprint (hash) of the exact rows and features fed to the fit
#   features  the position's feature list
#   config    the settings this fit reads (penalty values, cutoff, ...)
#   code      a fingerprint of model.py and features.py, so a code change
#             always forces a refit
#
# config.py as a whole is not in the code fingerprint. It holds settings for
# the whole project, and only six of them matter here. Those six are already
# in `config`, and anything that changes the features changes `panel`, so
# editing an unrelated setting doesn't cause it to throw away the fitted models.
#
# If nothing matches, it just refits and saves. `refit=True` forces a refit.
def position_cache_key(panel: pd.DataFrame, position: str) -> dict:
    """Everything the fit depends on, for one position. A saved model is only
    reused if its key matches this exactly."""
    from fantasy_football_draft_model import artifacts

    feats = POS_FEATURES[position]
    return {
        "position": position,
        "features": list(feats),
        "panel": artifacts.hash_frame(panel, feats + ["label_ppg", "label_year", "games"]),
        "n_rows": int(len(panel)),
        "config": {
            "alphas": list(ALPHAS),
            "quantile_alphas": list(QUANTILE_ALPHAS),
            "gbm_grid": {k: list(v) for k, v in GBM_PARAM_GRID.items()},
            "cutoff": BACKTEST_CUTOFF_LABEL_YEAR,
            "min_train_years": MIN_TRAIN_YEARS,
            "quantiles": [QUANTILE_LOW, QUANTILE_HIGH],
        },
        "code": artifacts.hash_files(*paths.source_files("model.py", "features.py")),
    }


def backtest_and_train_cached(df: pd.DataFrame, position: str, refit: bool = False) -> dict:
    """`backtest_and_train`, served from `data_cache/derived/` when the
    inputs haven't changed. Returns the same thing either way."""
    return run_all_cached(df, refit=refit, positions=(position,))[position]


def _fit_one_position(panel: pd.DataFrame, position: str, inner_n_jobs: int) -> dict:
    """Fit one position in a parallel worker. Sets how many cores this
    worker's grid searches can use."""
    global INNER_N_JOBS
    INNER_N_JOBS = inner_n_jobs
    return backtest_and_train(None, position, panel=panel)


def run_all_cached(df: pd.DataFrame, refit: bool = False,
                    positions: tuple[str, ...] | None = None,
                    n_jobs: int | None = None,
                    say=None) -> dict:
    """Load each position's fitted models from the cache, and fit only the
    positions that aren't cached. board.py and research/pipeline.py call this.

    If more than one position needs fitting, they're fit in parallel, one
    process each. Before a draft, all four are cached, so this just
    reads four files in a few seconds. After a code change, all four need
    fitting, so running them side by side saves time.

    Always gives results in QB, RB, WR, TE order.

    `say` is a print function for regular progress messages, so a long refit doesn't
    look like the program froze.
    """
    import time

    from fantasy_football_draft_model import artifacts

    say = say or (lambda *a, **k: None)

    positions = tuple(POS_FEATURES) if positions is None else tuple(positions)

    results: dict = {}
    pending: list[tuple[str, pd.DataFrame, dict]] = []
    # Check the cache for each position. Cached ones go straight into the
    # results, and the rest are queued for a new fitting.
    for pos in positions:
        panel = build_supervised_panel(df, pos)
        panel = panel.assign(label_year=panel["season"] + 1)
        key = position_cache_key(panel, pos)
        cached = None if refit else artifacts.load_object(f"model_{pos}", key)
        if cached is not None:
            logger.info("%s: loaded fitted models from cache (no refit needed).", pos)
            results[pos] = cached
        else:
            pending.append((pos, panel, key))

    if results and not refit:
        say(f"  fitted models: {len(results)}/{len(positions)} loaded from cache "
            f"({', '.join(p for p in positions if p in results)})")

    if pending:
        # Fit the biggest positions first, since the total time is set by
        # whichever finishes last. Panel size is a good stand-in for fit time
        # WR should be biggest, TE the smallest.
        pending.sort(key=lambda item: -len(item[1]))
        cores = os.cpu_count() or 1
        if n_jobs is None:
            n_jobs = min(len(pending), cores)
        n_jobs = max(1, min(n_jobs, len(pending)))
        inner = max(1, cores // n_jobs)

        # Tells you it is starting a refit and estimates how long it will take.
        why = "--refit was passed" if refit else (
            "no cached fit matches the current data and code")
        say(f"  REFIT: {len(pending)} position(s) to fit ({', '.join(p for p, _, _ in pending)}) "
            f"-- {why}.")
        say(f"         ~2 minutes per position, {n_jobs} at a time on {cores} core(s). "
            f"This is the slow part; it happens once.")
        say("         The result is cached, so the next run reads it back in seconds.")
        t0 = time.perf_counter()

        if n_jobs == 1:
            fitted = (backtest_and_train(None, pos, panel=panel) for pos, panel, _ in pending)
        else:
            from joblib import Parallel, delayed
            logger.info("Fitting %d position(s) across %d process(es) x %d core(s) each: %s",
                        len(pending), n_jobs, inner, ", ".join(p for p, _, _ in pending))
            # The generator hands back each position as soon as it finishes,
            # so it's saved right away. If the run gets interrupted, the
            # finished positions are saved.
            fitted = Parallel(n_jobs=n_jobs, return_as="generator")(
                delayed(_fit_one_position)(panel, pos, inner) for pos, panel, _ in pending
            )

        # Saves each fitted position to the cache and reports progress.
        done = 0
        for (pos, _, key), result in zip(pending, fitted):
            artifacts.save_object(f"model_{pos}", result, key,
                                  note=f"{pos}: fitted models + backtest metrics")
            results[pos] = result
            done += 1
            say(f"         [{done}/{len(pending)}] {pos} fitted and cached "
                f"({time.perf_counter() - t0:.0f}s elapsed)")

    return {pos: results[pos] for pos in positions}
