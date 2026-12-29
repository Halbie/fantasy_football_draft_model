"""
test_pipeline.py — Unit tests covering core algorithmic pipeline logic:
  1. Blocked time-series CV splits (no temporal leakage)
  2. Empirical Bayes shrinkage math, variance-decomposition M estimation & fallback
  3. Replacement level simulation, VOR calculation, and tier breaking
  4. LOYO coverage calibration & Wilson score confidence intervals
  5. Age-to-games bucket selection model (LOO-CV MAE & sparse fallbacks)
  6. Persistence-baseline comparison in backtest metrics
  7. Walk-forward (expanding-window) backtest
  8. Closing-the-loop strategy backtest (VOR draft vs. ADP-proxy draft)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from fantasy_football_draft_model import model as model_module
from fantasy_football_draft_model.features import (
    apply_empirical_bayes_shrinkage,
    apply_position_min_exposure,
    _estimate_stabilization_M,
    M_CEILING,
    PRIOR_GAMES_WEIGHT,
    POSITION_MIN_EXPOSURE_PER_GAME,
)
from fantasy_football_draft_model.model import (
    _blocked_time_series_splits,
    _wilson_ci,
    _loyo_band_coverage,
    backtest_and_train,
    walk_forward_backtest,
)
from fantasy_football_draft_model import valuation as valuation_module
from fantasy_football_draft_model.valuation import (
    apply_availability_discount,
    choose_band,
    _detect_tier_breaks,
    _isotonic_decreasing,
    _simulate_replacement_levels,
    _split_wide_tiers,
    add_vor_and_tiers,
    assign_tiers,
    compute_tier_gaps,
    draftable_pool_size,
    fit_age_games_model,
    tier_board,
)


# =====================================================================
# 1. Blocked Time-Series Cross-Validation Splits
# =====================================================================
def test_blocked_time_series_splits_no_leakage():
    label_years = np.array([2015, 2015, 2016, 2016, 2017, 2017, 2018, 2019])
    splits = _blocked_time_series_splits(label_years, min_train_years=2)

    # With min_train_years=2 and unique years [2015, 2016, 2017, 2018, 2019],
    # test years should be 2017, 2018, 2019 (3 folds)
    assert len(splits) == 3

    for train_idx, test_idx in splits:
        train_years = label_years[train_idx]
        test_years = label_years[test_idx]

        # Test set must consist of exactly one year
        assert len(np.unique(test_years)) == 1

        # Every training year must strictly precede the test year (no future leakage)
        assert train_years.max() < test_years.min()


def test_blocked_time_series_splits_insufficient_years():
    label_years = np.array([2018, 2018, 2019])
    # Demanding min_train_years=3 with only 2 unique years should produce 0 splits
    splits = _blocked_time_series_splits(label_years, min_train_years=3)
    assert len(splits) == 0


# =====================================================================
# 2. Empirical Bayes Shrinkage & Stabilization M
# =====================================================================
def test_estimate_stabilization_m_fallback_on_small_sample():
    # Fewer than min_players repeat-players should trigger fallback M
    df = pd.DataFrame(
        {
            "player_id": ["P1", "P1"],
            "games": [10, 12],
            "ppr_ppg": [15.0, 18.0],
        }
    )
    m = _estimate_stabilization_M(df, "ppr_ppg", min_players=20)
    assert m == PRIOR_GAMES_WEIGHT


def test_estimate_stabilization_m_recovers_known_m():
    """Generates synthetic multi-season player panel with known noise variance
    (sigma_noise^2) and true talent variance (sigma_true^2), asserting that
    _estimate_stabilization_M recovers M = sigma_noise^2 / sigma_true^2.
    """
    rng = np.random.default_rng(42)
    n_players = 350
    n_seasons = 5
    sigma_true = 2.0   # sigma_true_sq = 4.0
    sigma_noise = 6.0  # sigma_noise_sq = 36.0
    # True M = 36.0 / 4.0 = 9.0 games

    thetas = rng.normal(15.0, sigma_true, size=n_players)
    rows = []
    for i in range(n_players):
        for s in range(n_seasons):
            g = 16
            # Observed PPG = true talent + per-game noise standard deviation / sqrt(g)
            x = thetas[i] + rng.normal(0.0, sigma_noise / np.sqrt(g))
            rows.append({
                "player_id": f"P{i}",
                "season": 2015 + s,
                "position": "WR",
                "games": g,
                "ppr_ppg": x,
            })
    df = pd.DataFrame(rows)

    m = _estimate_stabilization_M(df, "ppr_ppg", min_players=20)
    # Recovered M should closely approximate the true ratio (9.0)
    assert 6.0 <= m <= 12.0


def test_estimate_stabilization_m_recovers_known_m_with_unequal_exposure():
    """The balanced case above (every player, every season, exactly 16 games)
    is the easy one -- with equal exposures the between-player estimator
    reduces to a plain variance and almost anything works.

    Real data is not balanced: per-target and per-attempt exposures span
    three orders of magnitude in the same column. This builds a panel with
    that shape and a KNOWN answer, which is the case the previous estimator
    failed on: `var(player_means) - mean(sigma_noise^2 / W_i)` is dominated
    by the smallest-exposure players and over-subtracts, driving
    sigma_true^2 negative and the whole feature onto the fallback.
    """
    rng = np.random.default_rng(7)
    n_players, n_seasons = 400, 4
    sigma_true, sigma_noise = 0.5, 5.0     # true M = 25.0 / 0.25 = 100.0

    thetas = rng.normal(1.0, sigma_true, size=n_players)
    rows = []
    for i in range(n_players):
        for s in range(n_seasons):
            # Exposure spanning ~2 to ~600, log-uniform: a handful of
            # near-zero-exposure seasons alongside heavy-usage ones.
            w = float(np.clip(np.exp(rng.uniform(np.log(2), np.log(600))), 1, None))
            x = thetas[i] + rng.normal(0.0, sigma_noise / np.sqrt(w))
            rows.append({"player_id": f"P{i}", "season": 2015 + s,
                         "position": "WR", "targets": w, "x": x})
    df = pd.DataFrame(rows)

    est = _estimate_stabilization_M(df, "x", games_col="targets",
                                    min_players=20, detail=True)
    assert est.source == "estimated", f"expected a real estimate, got {est.source}"
    assert 70.0 <= est.M <= 140.0, f"recovered M={est.M:.1f}, true M=100.0"


def test_estimate_stabilization_m_reports_no_signal_rather_than_falling_back():
    """A feature that is pure noise -- every player shares one true value --
    has no between-player signal at all. The right answer is to shrink it as
    hard as possible, NOT to return PRIOR_GAMES_WEIGHT (which means almost
    no shrinkage, i.e. passing pure noise through to the model). That
    inversion is what the old `sigma_true_sq <= 0 -> fallback` branch did.
    """
    rng = np.random.default_rng(11)
    rows = []
    for i in range(300):
        for s in range(4):
            w = 40.0
            rows.append({"player_id": f"P{i}", "season": 2015 + s, "position": "WR",
                         "targets": w, "x": 1.0 + rng.normal(0.0, 5.0 / np.sqrt(w))})
    df = pd.DataFrame(rows)

    est = _estimate_stabilization_M(df, "x", games_col="targets",
                                    min_players=20, detail=True)
    assert est.source == "no_signal"
    assert est.M == M_CEILING
    assert est.M > PRIOR_GAMES_WEIGHT * 10


def test_min_exposure_excludes_degenerate_ratio_rows():
    """Rows whose ratio denominator is near zero are unbounded and dominate a
    squared-deviation estimator. `min_exposure` is what keeps them out of the
    decomposition; without it a handful of them wrecks the estimate.

    Mirrors the real failure: rec_epa_per_tgt's 1-5-target seasons implied a
    noise variance ~100x the value every other exposure bin agreed on.
    """
    rng = np.random.default_rng(3)
    rows = []
    thetas = rng.normal(1.0, 0.5, size=300)   # one true value PER PLAYER
    for i, th in enumerate(thetas):
        for s in range(4):
            w = 60.0
            rows.append({"player_id": f"P{i}", "season": 2015 + s, "position": "WR",
                         "targets": w, "x": th + rng.normal(0, 4.0 / np.sqrt(w))})
    # 30 junk rows: one or two targets, wildly out-of-range ratio values.
    for j in range(30):
        rows.append({"player_id": f"J{j}", "season": 2016, "position": "WR",
                     "targets": 1.0, "x": 90.0})
        rows.append({"player_id": f"J{j}", "season": 2017, "position": "WR",
                     "targets": 2.0, "x": -70.0})
    df = pd.DataFrame(rows)

    polluted = _estimate_stabilization_M(df, "x", games_col="targets",
                                         min_players=20, min_exposure=1, detail=True)
    guarded = _estimate_stabilization_M(df, "x", games_col="targets",
                                        min_players=20, min_exposure=10, detail=True)
    # The junk inflates the noise estimate by orders of magnitude; the floor
    # removes it and leaves a usable estimate.
    assert polluted.sigma_noise_sq > 20 * guarded.sigma_noise_sq
    assert guarded.source == "estimated"
    assert guarded.M < polluted.M


def test_real_pipeline_features_all_get_real_M_estimates():
    """Regression guard for the bug this suite was extended for: a feature
    silently sitting on PRIOR_GAMES_WEIGHT is indistinguishable, in a bare
    float, from one that genuinely estimated a nearby value. Build a panel
    shaped like the real one for each exposure unit and assert nothing lands
    on the fallback.
    """
    rng = np.random.default_rng(19)
    for unit, lo, hi, true_M in [("games", 4, 17, 9.0), ("targets", 10, 200, 100.0),
                                 ("attempts", 30, 650, 400.0)]:
        sigma_noise = 5.0
        sigma_true = sigma_noise / np.sqrt(true_M)
        thetas = rng.normal(2.0, sigma_true, size=250)
        rows = []
        for i, th in enumerate(thetas):
            for s in range(4):
                w = float(rng.uniform(lo, hi))
                rows.append({"player_id": f"P{i}", "season": 2015 + s, "position": "WR",
                             unit: w, "x": th + rng.normal(0.0, sigma_noise / np.sqrt(w))})
        est = _estimate_stabilization_M(pd.DataFrame(rows), "x", games_col=unit,
                                        min_players=20, detail=True)
        assert est.is_estimate, f"{unit}: landed on {est.source}"
        assert est.M != PRIOR_GAMES_WEIGHT, f"{unit}: returned the fallback value"


def test_apply_empirical_bayes_shrinkage_pulls_small_sample_to_median():
    # P1 played only 1 game with extreme PPG (30.0)
    # P2-P5 played full 16-game seasons with typical PPG (10.0)
    df = pd.DataFrame(
        {
            "player_id": ["P1", "P2", "P3", "P4", "P5"],
            "season": [2022] * 5,
            "position": ["WR"] * 5,
            "games": [1, 16, 16, 16, 16],
            "ppr_ppg": [30.0, 10.0, 10.0, 10.0, 10.0],
        }
    )

    shrunk_df = apply_empirical_bayes_shrinkage(df)
    p1_shrunk = shrunk_df.loc[
        shrunk_df["player_id"] == "P1", "ppr_ppg"
    ].iloc[0]

    # Positional median is 10.0; P1's 1-game 30.0 should be shrunk heavily toward 10.0
    assert 10.0 < p1_shrunk < 20.0


def test_apply_empirical_bayes_shrinkage_fits_a_separate_m_per_position():
    """A feature shared by two positions must get each position's OWN M.

    Constructed so the two positions genuinely differ: QB rows carry a large
    between-player spread relative to their noise (small M -> light
    shrinkage), RB rows are pure noise around one common mean (no detectable
    between-player signal -> shrink hard). Pooling them would blend the two
    into a single intermediate constant applied to both.

    The check is behavioral rather than on M itself: the low-games row at
    each position is compared against its own position-season median, and
    the QB row must retain visibly more of its raw value than the RB row.
    """
    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):
        theta = 20.0 + rng.normal(0.0, 8.0)          # wide true spread
        for season in (2020, 2021):
            rows.append({"player_id": f"QB{i}", "season": season, "position": "QB",
                         "games": 16, "ppr_ppg": theta + rng.normal(0.0, 0.5)})
    for i in range(40):
        for season in (2020, 2021):                   # no true spread at all
            rows.append({"player_id": f"RB{i}", "season": season, "position": "RB",
                         "games": 16, "ppr_ppg": 20.0 + rng.normal(0.0, 8.0)})
    # One extreme low-exposure row per position, identical raw value.
    for pos in ("QB", "RB"):
        rows.append({"player_id": f"{pos}_thin", "season": 2020, "position": pos,
                     "games": 2, "ppr_ppg": 60.0})
        rows.append({"player_id": f"{pos}_thin", "season": 2021, "position": pos,
                     "games": 2, "ppr_ppg": 60.0})

    out = apply_empirical_bayes_shrinkage(pd.DataFrame(rows), verbose=False)
    kept = {}
    for pos in ("QB", "RB"):
        thin = out[(out.player_id == f"{pos}_thin") & (out.season == 2020)]["ppr_ppg"].iloc[0]
        median = out[(out.position == pos) & (out.season == 2020)]["ppr_ppg"].median()
        kept[pos] = (thin - median) / (60.0 - median)

    assert kept["QB"] > kept["RB"], (
        f"expected the wide-spread position to shrink LESS, got QB={kept['QB']:.3f} "
        f"RB={kept['RB']:.3f} -- a single pooled M would make these equal")
    # And a pooled M literally would: same M, same games, same raw value.
    assert abs(kept["QB"] - kept["RB"]) > 0.05


def test_choose_band_ships_the_band_that_won_the_backtest():
    """The conditional floor/ceiling band has to earn its place on the board
    the same way the point model does -- by winning the held-out
    comparison, not by existing."""
    def m(edge):
        return {"conditional_band": {"pinball_edge_vs_flat": edge}}

    assert choose_band(m(0.02), has_quantile_models=True) == "conditional"
    assert choose_band(m(-0.02), has_quantile_models=True) == "flat"
    # a tie goes to the simpler band
    assert choose_band(m(0.0), has_quantile_models=True) == "flat"
    # no quantile models at all -> the flat band, as before
    assert choose_band(m(0.02), has_quantile_models=False) == "flat"
    # a result dict predating the comparison carries no evidence either way
    assert choose_band({}, has_quantile_models=True) == "flat"


def test_position_min_exposure_drops_mop_up_rows_only_where_configured():
    """QB rows that clear MIN_GAMES on garbage-time appearances are dropped;
    a real starter with the same games count is kept; positions with no
    configured floor are untouched."""
    assert POSITION_MIN_EXPOSURE_PER_GAME["QB"] == ("attempts", 8.0)
    df = pd.DataFrame({
        "player_id": ["starter", "mop_up", "committee", "wr"],
        "position": ["QB", "QB", "QB", "WR"],
        "games": [5, 5, 5, 5],
        # 30/g clears easily; 1.4/g is mop-up; 9/g is a genuine
        # bridge/committee starter and must survive a deliberately loose floor.
        "attempts": [150, 7, 45, 0],
    })
    kept = set(apply_position_min_exposure(df)["player_id"])
    assert kept == {"starter", "committee", "wr"}


def test_position_min_exposure_is_inert_without_the_opportunity_column():
    """A frame that never carried raw `attempts` (e.g. a synthetic test
    frame) degrades to MIN_GAMES alone rather than raising."""
    df = pd.DataFrame({"player_id": ["a"], "position": ["QB"], "games": [16]})
    assert len(apply_position_min_exposure(df)) == 1


def test_cpoe_missing_rows_do_not_inform_its_stabilization_point():
    """passing_cpoe is structurally absent before 2006. Those rows must not
    reach _estimate_stabilization_M as fabricated zeros.

    Fitting on real rows plus a block of fake zeros inflates the
    within-player mean square, which drives M up for a reason that has
    nothing to do with how fast CPOE stabilizes.
    """
    rng = np.random.default_rng(1)
    real, polluted = [], []
    for i in range(40):
        theta = rng.normal(0.0, 3.0)
        for season in (2006, 2007, 2008):
            row = {"player_id": f"P{i}", "attempts": 500,
                   "cpoe": theta + rng.normal(0.0, 1.0)}
            real.append(row)
            polluted.append(row)
        # the pre-2006 seam, as it used to be encoded: a hard 0.0
        polluted.append({"player_id": f"P{i}", "attempts": 500, "cpoe": 0.0})

    m_real = _estimate_stabilization_M(pd.DataFrame(real), "cpoe",
                                       games_col="attempts", min_players=20)
    m_polluted = _estimate_stabilization_M(pd.DataFrame(polluted), "cpoe",
                                           games_col="attempts", min_players=20)
    assert m_polluted > m_real * 1.2, (
        f"fake zeros should visibly inflate M (real={m_real:.1f}, "
        f"polluted={m_polluted:.1f}) -- this test is what makes the NaN-through-"
        f"shrinkage handling in add_rate_features worth keeping")


# =====================================================================
# 3. VOR and Tier Calculation
# =====================================================================
def test_simulate_replacement_levels():
    # 1 team, starters: 1 QB, 1 RB, 1 FLEX (RB/WR/TE)
    proj = pd.DataFrame(
        {
            "pos": ["QB", "QB", "RB", "RB", "RB"],
            "proj_points": [300.0, 200.0, 250.0, 180.0, 100.0],
        }
    )
    starters = {"QB": 1, "RB": 1, "FLEX": 1}

    # QB1 (300) takes QB slot -> QB2 (200) is replacement
    # RB1 (250) takes RB slot -> RB2 (180) takes FLEX -> RB3 (100) is replacement
    repl = _simulate_replacement_levels(proj, teams=1, starters=starters)

    assert repl["QB"] == 200.0
    assert repl["RB"] == 100.0


def test_add_vor_and_tiers():
    proj = pd.DataFrame(
        {
            "player_id": ["P1", "P2", "P3"],
            "name": ["Alpha", "Beta", "Gamma"],
            "pos": ["WR", "WR", "WR"],
            "proj_points": [200.0, 180.0, 100.0],
            "proj_games": [16.0, 16.0, 16.0],
        }
    )
    starters = {"WR": 2}
    tier_gaps = {"WR": 50.0}  # Requires a 50+ point VOR gap for a tier break

    board = add_vor_and_tiers(proj, teams=1, starters=starters, tier_gaps=tier_gaps)

    # Replacement WR is WR3 (100.0 pts)
    # Expected VORs: WR1 = +100.0, WR2 = +80.0, WR3 = 0.0
    assert list(board["vor"]) == [100.0, 80.0, 0.0]

    # Tier break check:
    # Gap between WR1 and WR2 is 20 pts (<= 50) -> Tier 1
    # Gap between WR2 and WR3 is 80 pts (> 50) -> Tier 2
    assert list(board["tier"]) == [1, 1, 2]


def _ramp_board(pos, vor_values, games=14.0):
    """A projection frame whose VOR comes out equal to `vor_values`. The
    last player is replacement level, so proj_points = vor + replacement."""
    base = 100.0
    return pd.DataFrame({
        "player_id": [f"{pos}{i}" for i in range(len(vor_values))],
        "name": [f"{pos} {i}" for i in range(len(vor_values))],
        "pos": pos,
        "proj_points": [base + v for v in vor_values],
        "proj_games": games,
    })


def test_tier_floor_is_on_the_scale_of_gaps_not_projection_error():
    """Regression guard for the bug that put every player in tier 1.

    The floor used to be one standard deviation of the PPG model's own
    per-player error, scaled to a season -- 44-64 VOR points on a real
    board, when consecutive-player gaps are 0.5-3. Nothing ever cleared it.
    Whatever compute_tier_gaps returns has to live on the scale of the gaps
    it is judging, not on the scale of a single player's projection error.
    """
    proj = _ramp_board("WR", list(np.linspace(140, 0, 40)))
    bounds = compute_tier_gaps(proj)["WR"]
    gaps = np.abs(np.diff(np.sort(proj["proj_points"].to_numpy())))
    assert bounds["min_gap"] < 5 * float(np.median(gaps)), (
        f"min_gap {bounds['min_gap']} dwarfs the median gap {np.median(gaps):.2f}"
    )
    assert bounds["min_gap"] < bounds["max_spread"]


def test_real_shaped_board_gets_usable_tiers_at_every_position():
    """End-to-end shape check on VOR curves taken from a real board: a
    convex ramp, steep at the top and flat at the bottom. Every position
    must come out with several tiers, and no tier may swallow the whole
    draftable pool -- which is exactly what used to happen."""
    curves = {
        "QB": [105.2, 75.9, 57.2, 50.9, 42.8, 36.4, 34.4, 30.8, 26.3, 25.8, 15.2, 14.1, 0.0],
        "RB": [141.0, 129.0, 109.6, 91.5, 83.2, 68.3, 42.2, 36.1, 34.2, 34.1, 31.6, 31.0,
               30.4, 26.9, 25.9, 23.7, 23.2, 15.1, 13.1, 12.4, 9.9, 5.0, 2.8, 0.9, 0.0],
        "WR": [140.9, 134.9, 116.0, 96.0, 75.3, 73.0, 63.7, 62.4, 54.6, 51.6, 45.6, 43.4,
               42.1, 39.8, 36.8, 36.1, 30.4, 29.8, 28.4, 25.2, 23.8, 19.5, 17.6, 16.8, 0.0],
        "TE": [82.3, 29.9, 29.7, 15.1, 12.5, 11.1, 10.4, 10.0, 9.4, 6.6, 4.6, 1.5, 0.0],
    }
    frames = [_ramp_board(pos, vals) for pos, vals in curves.items()]
    proj = pd.concat(frames, ignore_index=True)
    starters = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1}
    board = add_vor_and_tiers(proj, teams=1, starters=starters,
                              tier_gaps=compute_tier_gaps(proj))

    for pos in curves:
        sub = board[board.pos == pos].sort_values("vor", ascending=False)
        n_tiers = sub["tier"].nunique()
        biggest = sub.groupby("tier").size().max()
        assert n_tiers >= 3, f"{pos}: only {n_tiers} tier(s) -- tiering is degenerate"
        assert biggest < len(sub) * 0.75, (
            f"{pos}: one tier holds {biggest} of {len(sub)} players"
        )


def test_no_tier_spans_more_than_the_max_spread():
    """The user-facing promise: within a tier, any player is a defensible
    pick. That requires a bound on how far a tier may span, because the
    local-outlier test alone cannot break up a uniformly-steep run."""
    curves = {"RB": [141.0, 129.0, 109.6, 91.5, 83.2, 68.3, 42.2, 36.1, 34.2, 31.6, 0.0]}
    proj = _ramp_board("RB", curves["RB"])
    bounds = compute_tier_gaps(proj)
    board = add_vor_and_tiers(proj, teams=1, starters={"RB": 2}, tier_gaps=bounds)
    for tier, grp in board.groupby("tier"):
        spread = grp["vor"].max() - grp["vor"].min()
        assert spread <= bounds["RB"]["max_spread"] + 1e-6, (
            f"tier {tier} spans {spread:.1f} > max_spread {bounds['RB']['max_spread']}"
        )


def test_uniformly_steep_run_is_split_even_though_no_gap_is_an_outlier():
    """The specific failure `_split_wide_tiers` exists for: an evenly-spaced
    steep ramp has no locally-outlying gap, so the outlier test alone leaves
    it as one tier no matter how far it spans."""
    v = np.array([140.0, 125.0, 110.0, 95.0, 80.0, 65.0])   # every gap exactly 15
    assert not _detect_tier_breaks(v, min_gap=3.0).any(), "setup: no gap should stand out"
    split = _split_wide_tiers(v, _detect_tier_breaks(v, min_gap=3.0), max_spread=14.0)
    assert split.any(), "a 75-point run must not survive as a single tier"


def test_flat_tail_does_not_fragment():
    """The counterpart bound: in a nearly-flat stretch the local scale
    collapses, so a 3-point gap among 0.3-point gaps looks like a huge
    outlier. The absolute floor is what stops that becoming a tier."""
    rng = np.random.default_rng(5)
    v = np.sort(rng.uniform(-40, -20, size=60))[::-1]      # flat, no real cliffs
    breaks = _detect_tier_breaks(v, min_gap=3.5)
    assert breaks.sum() <= 2, f"flat tail produced {breaks.sum() + 1} tiers"


# ---------------------------------------------------------------------
# 3b. Tiers must describe the board they are written on
# ---------------------------------------------------------------------
def test_tiers_descend_in_the_order_the_board_is_written_in():
    """THE BUG THIS SECTION EXISTS FOR.

    Tiers were computed once in VOR order and then carried unchanged onto
    the blended board, which is sorted by `0.4*board_rank + 0.6*market_rank`
    instead. On the 2026 blended board the tier column ran backwards across
    42% of consecutive pairs (QB read T2, T1, T4, T3, T5, T9, ...). A tier
    number that does not descend as you read down a board cannot answer the
    only question tiers are for -- how many players are left before the next
    cliff -- so it is worse than no column at all.

    Whatever order a board is in, `tier_board` must tier THAT order.
    """
    rng = np.random.default_rng(11)
    n = 40
    vor = np.sort(rng.uniform(-60, 140, size=n))[::-1]
    shuffled = rng.permutation(n)              # a board ordered by something else
    board = pd.DataFrame({
        "pos": "WR",
        "vor": vor[shuffled],
        "proj_games": 14.0,
    })
    tiers = tier_board(board, enforce_monotone=True).to_numpy()
    assert (np.diff(tiers) >= 0).all(), (
        f"tiers go backwards down the board: {tiers.tolist()}")
    assert tiers.max() >= 3, "a 200-point spread should not be one or two tiers"


def test_disagreement_between_board_and_market_pools_into_one_tier():
    """The reason the re-tiering fits a monotone curve rather than repairing
    the ordering: where the board's values contradict the board's ORDER, the
    two sources behind that order disagree about those players, and "we
    cannot tell you which of these is better" is the definition of a tier.

    Here five players are listed in exactly the reverse of their VOR order,
    with a clean cliff on either side. The reversed run must come out as one
    tier, and the cliffs must still be found.
    """
    vor = np.array([120.0, 118.0,
                    40.0, 44.0, 48.0, 52.0, 56.0,    # ordered against their values
                    -30.0, -32.0])
    tiers = assign_tiers(vor, {"min_gap": 3.5, "max_spread": 14.0},
                         enforce_monotone=True)
    assert len(set(tiers[2:7])) == 1, f"the contradicted run split: {tiers.tolist()}"
    assert tiers[0] < tiers[2] < tiers[7], f"cliffs lost: {tiers.tolist()}"


def test_assign_tiers_refuses_unsorted_values_unless_asked_to_fit_them():
    """Silently tiering a board whose values are not in its order is exactly
    how the original bug shipped: `-np.diff(vor)` goes negative, every
    "gap" is meaningless, and nothing complains."""
    with pytest.raises(ValueError, match="non-increasing"):
        assign_tiers(np.array([10.0, 40.0, 20.0]), {"min_gap": 1.0})
    with pytest.raises(ValueError, match="NaN"):
        assign_tiers(np.array([40.0, np.nan, 20.0]), {"min_gap": 1.0})


def test_a_player_the_board_cannot_project_still_gets_a_tier():
    """Market-only players (4 of the 183 on the 2026 blended board) have no
    VOR at all. They constrain nothing, but they sit on the board you draft
    from, so they must come out with the tier of the slot they occupy."""
    vor = np.array([100.0, 96.0, np.nan, 20.0, 18.0])
    tiers = assign_tiers(vor, {"min_gap": 3.5, "max_spread": 90.0},
                         enforce_monotone=True)
    assert tiers[2] in (tiers[1], tiers[3]), f"market-only slot orphaned: {tiers.tolist()}"
    assert (np.diff(tiers) >= 0).all()


def test_isotonic_fit_is_decreasing_and_leaves_an_already_sorted_board_alone():
    already = np.array([100.0, 80.0, 40.0, 5.0])
    assert np.allclose(_isotonic_decreasing(already), already)
    fitted = _isotonic_decreasing(np.array([10.0, 90.0, 50.0, np.nan, 1.0]))
    assert np.isfinite(fitted).all()
    assert (np.diff(fitted) <= 1e-9).all()


def test_tiering_stops_at_the_draftable_pool():
    """Tiers used to run to the bottom of all 579 projected players, which
    is what pushed tier numbers to T20-T28: below replacement the VOR span
    keeps widening and the max-spread bound has to keep cutting it. Those
    tiers described players nobody drafts. Everyone past the pool gets
    tier 0 -- untiered, not "the worst tier"."""
    proj = _ramp_board("RB", list(np.linspace(140, -120, 100)))
    pool = 24
    board = add_vor_and_tiers(proj, teams=1, starters={"RB": 2}, pool_size=pool)
    assert int((board.tier > 0).sum()) == pool
    assert (board.head(pool)["tier"] > 0).all(), "the pool is the TOP of the board"
    assert (board.tail(len(board) - pool)["tier"] == 0).all()
    # And the bound is what keeps the numbers legible.
    deep = add_vor_and_tiers(proj, teams=1, starters={"RB": 2}, pool_size=None)
    assert deep["tier"].max() > board["tier"].max()


def test_draftable_pool_size_is_a_whole_draft():
    # teams x roster spots, with the spots read from config rather than
    # restated here. This asserted the literal `12 * 15`, which pins the
    # DEFAULT rather than the rule -- so configuring a real league's roster
    # size broke a test whose own name says it is about the rule. The explicit
    # roster_spots case below is what actually guards the arithmetic.
    from fantasy_football_draft_model.valuation import DRAFTABLE_ROSTER_SPOTS

    assert draftable_pool_size(12) == 12 * DRAFTABLE_ROSTER_SPOTS
    assert draftable_pool_size(10, roster_spots=16) == 160
    assert draftable_pool_size(0) >= 1


# =====================================================================
# 4. LOYO Coverage Calibration & Wilson Confidence Intervals
# =====================================================================
def test_wilson_ci_bounds():
    # Total = 0 boundary check
    low_zero, high_zero = _wilson_ci(0, 0)
    assert np.isnan(low_zero) and np.isnan(high_zero)

    # 50% success rate on 100 trials
    low, high = _wilson_ci(50, 100)
    assert 0.40 <= low <= 0.42
    assert 0.58 <= high <= 0.60

    # Extreme boundary (0% coverage)
    low_0, high_0 = _wilson_ci(0, 20)
    assert low_0 >= 0.0
    assert high_0 < 0.20


def test_loyo_band_coverage_synthetic():
    rng = np.random.default_rng(123)
    n_years = 5
    rows_per_year = 100

    years = []
    resids = []
    for y in range(n_years):
        label_year = 2018 + y
        r = rng.normal(0.0, 1.0, size=rows_per_year)
        years.extend([label_year] * rows_per_year)
        resids.extend(r)

    test_df = pd.DataFrame({"label_year": years})
    resid_arr = np.array(resids)

    cov = _loyo_band_coverage(test_df, resid_arr)

    assert cov["coverage_n"] == n_years * rows_per_year
    assert cov["coverage_rate"] is not None
    # 60% empirical band (P20 to P80) on standard normal residuals should hover near 0.60
    assert 0.50 <= cov["coverage_rate"] <= 0.70
    assert cov["coverage_ci_low"] <= cov["coverage_rate"] <= cov["coverage_ci_high"]


# =====================================================================
# 5. Age-Games Model Selection & Fallbacks
# =====================================================================
def test_fit_age_games_model_selects_buckets_and_fits():
    rng = np.random.default_rng(99)
    rows = []
    # Generate 5 seasons of synthetic age vs next-season games data
    for s in range(5):
        season = 2018 + s
        for i in range(120):
            age = float(rng.uniform(21, 35))
            # Clear durability drop-off after age 28
            base_games = 16.0 if age < 28 else 8.0
            label_games = float(np.clip(base_games + rng.normal(0, 1.5), 1, 17))
            rows.append({
                "position": "RB",
                "season": season,
                "age": age,
                "label_games": label_games,
            })

    panel = pd.DataFrame(rows)
    model = fit_age_games_model(panel)

    assert "RB" in model
    rb_fit = model["RB"]
    # Model should validate multiple buckets (k >= 2) due to distinct aging effect
    assert rb_fit["k"] >= 2
    assert rb_fit["cv_mae"] is not None
    assert len(rb_fit["medians"]) == rb_fit["k"]


def test_fit_age_games_model_fallback_sparse_data():
    # Only 10 rows (below MIN_ROWS_FOR_AGE_MODEL threshold of 40)
    panel = pd.DataFrame({
        "position": ["TE"] * 10,
        "season": [2022] * 10,
        "age": [24.0 + i for i in range(10)],
        "label_games": [14.0] * 10,
    })

    model = fit_age_games_model(panel)
    assert "TE" in model
    te_fit = model["TE"]
    # Sparse data falls back to a single global bucket
    assert te_fit["k"] == 1
    assert te_fit["cv_mae"] is None
    assert te_fit["medians"].iloc[0] == 14.0


# =====================================================================
# 6. Persistence Baseline
# =====================================================================
def _synthetic_panel(n_seasons=16, n_players=6, rng_seed=0):
    """Panel where label_ppg is a near-perfect linear function of x1, while
    ppr_ppg_raw (the persistence baseline's predictor) is pure noise -- i.e.
    a case constructed so the regression SHOULD dominate the naive baseline,
    to sanity-check the edge-metric wiring end to end."""
    rng = np.random.default_rng(rng_seed)
    rows = []
    first_season = 2000
    for i in range(n_seasons):
        season = first_season + i
        for p in range(n_players):
            x1 = rng.uniform(0, 10)
            rows.append({
                "player_id": f"P{p}",
                "season": season,
                "games": 16,
                "x1": x1,
                "label_ppg": 2.0 * x1 + rng.normal(0, 0.05),  # tightly linear in x1
                "ppr_ppg_raw": rng.uniform(0, 20),            # unrelated to label_ppg
            })
    return pd.DataFrame(rows)


def test_backtest_reports_baseline_and_positive_edge(monkeypatch):
    panel = _synthetic_panel()
    monkeypatch.setattr(model_module, "POS_FEATURES", {"TESTPOS": ["x1"]})
    monkeypatch.setattr(model_module, "build_supervised_panel", lambda df, pos: panel.copy())
    monkeypatch.setattr(model_module, "BACKTEST_CUTOFF_LABEL_YEAR", 2010)

    result = backtest_and_train(pd.DataFrame(), "TESTPOS")
    m = result["metrics"]

    assert "baseline_r2_oos" in m and "baseline_mae_oos" in m
    assert m["n_test"] > 0
    assert m["r2_edge_vs_baseline"] > 0
    assert m["mae_edge_vs_baseline"] > 0
    assert m["r2_oos"] > m["baseline_r2_oos"]
    assert m["mae_oos"] < m["baseline_mae_oos"]
    assert m["final_year"] == panel["season"].max() + 1
    assert 0 < m["final_year_n_test"] <= m["n_test"]


# =====================================================================
# 7. Walk-Forward Backtest
# =====================================================================
def test_walk_forward_backtest_one_row_per_test_year(monkeypatch):
    panel = _synthetic_panel(n_seasons=16)
    monkeypatch.setattr(model_module, "POS_FEATURES", {"TESTPOS": ["x1"]})
    monkeypatch.setattr(model_module, "build_supervised_panel", lambda df, pos: panel.copy())
    monkeypatch.setattr(model_module, "BACKTEST_CUTOFF_LABEL_YEAR", 2010)

    wf = walk_forward_backtest(pd.DataFrame(), "TESTPOS")

    assert list(wf["label_year"]) == sorted(wf["label_year"].tolist())
    assert wf["label_year"].is_unique
    assert (wf["n_train"].diff().dropna() > 0).all()

    for _, row in wf.iterrows():
        train_end = int(row["train_span"].split("-")[1])
        assert train_end == row["label_year"] - 1

    assert np.allclose(wf["r2"] - wf["baseline_r2"], wf["r2_edge_vs_baseline"], atol=1e-6)


def test_walk_forward_matches_static_on_first_fold(monkeypatch):
    panel = _synthetic_panel(n_seasons=16)
    monkeypatch.setattr(model_module, "POS_FEATURES", {"TESTPOS": ["x1"]})
    monkeypatch.setattr(model_module, "build_supervised_panel", lambda df, pos: panel.copy())
    monkeypatch.setattr(model_module, "BACKTEST_CUTOFF_LABEL_YEAR", 2010)

    wf = walk_forward_backtest(pd.DataFrame(), "TESTPOS")
    first_fold = wf.sort_values("label_year").iloc[0]

    static_test = panel.copy()
    static_test["label_year"] = static_test["season"] + 1

    assert int(first_fold["label_year"]) == 2010
    assert first_fold["n_train"] == len(static_test[static_test["label_year"] < 2010])


# =====================================================================
# 8. The draft simulation -- DELETED, and why it must not come back
# =====================================================================
# This file used to carry two sections here: a synthetic-data check that
# `strategy_backtest.run_strategy_backtest` could detect an edge it had been
# handed, and a set of unit tests on that module's bootstrap CI and sign
# test. Both are gone because the module is: measured over six seasons the
# simulation had no power to answer the question it existed for. Every arm's
# 95% CI contained zero on both draft geometries, season SD ran 40-80 points
# against means of +/-25, and the SAME blend rule scored +109.5 in 2023 and
# -124.7 in 2024. That is not a harness failure -- ADP-vs-ADP was exactly 0.0
# in all twelve configurations and the oracle arm ran +478 to +686. One
# season is one observation of a strategy, and six of them cannot resolve an
# effect that size.
#
# What replaced it: `research.pipeline.report_market_edge`, which regresses
# realized VOR on the board's rank GIVEN ADP over the same six seasons --
# 1,047 player-seasons rather than six, SEs clustered by player, t = +5.36.
# The board corrects the market; it does not replace it, and that claim is
# the one the data can carry.
#
# So do not re-add a draft simulation to the reporting path on the strength
# of a promising mean. The check it would have to pass first is a control
# arm and a power calculation, not a positive point estimate. The finding
# lives in the project notes under "adp-benchmark"; this comment is here so
# deleting the code did not delete the reason.



def test_backtest_benchmarks_against_gbm(monkeypatch):
    panel = _synthetic_panel()
    monkeypatch.setattr(model_module, "POS_FEATURES", {"TESTPOS": ["x1"]})
    monkeypatch.setattr(model_module, "build_supervised_panel", lambda df, pos: panel.copy())
    monkeypatch.setattr(model_module, "BACKTEST_CUTOFF_LABEL_YEAR", 2010)

    result = backtest_and_train(pd.DataFrame(), "TESTPOS")
    m = result["metrics"]

    # Benchmark is reported, on the same test set as the Ridge model.
    assert "gbm_r2_oos" in m and "gbm_mae_oos" in m
    assert "r2_edge_vs_gbm" in m and "mae_edge_vs_gbm" in m

    # Edge sign convention matches the persistence-baseline edges: Ridge minus
    # GBM for R2, GBM minus Ridge for MAE (positive => Ridge won). Tolerance
    # accounts for the fields being independently rounded.
    assert abs((m["r2_oos"] - m["gbm_r2_oos"]) - m["r2_edge_vs_gbm"]) < 0.01
    assert abs((m["gbm_mae_oos"] - m["mae_oos"]) - m["mae_edge_vs_gbm"]) < 0.01

    # On a panel that is near-perfectly linear in x1, the linear model should
    # not be materially worse than the tree ensemble.
    assert m["r2_edge_vs_gbm"] >= -0.05

# =====================================================================
# 10. Draft-day availability: the games a designated player will not play
# =====================================================================
# This is the deduction the web console has always applied and the terminal
# board did not, which meant the two draft tools in this repo could put
# different numbers on the same man on the same morning.
def _availability_board():
    return pd.DataFrame({
        "name": ["Healthy", "OnIR", "Out", "Doubtful", "Questionable"],
        "pos": ["WR"] * 5,
        "injury": [None, "IR", "O", "D", "Q"],
        "proj_games": [14.0, 14.0, 14.0, 14.0, 14.0],
        "proj_points": [280.0, 280.0, 280.0, 280.0, 280.0],
        "floor_points": [200.0, 200.0, 200.0, 200.0, 200.0],
        "ceil_points": [340.0, 340.0, 340.0, 340.0, 340.0],
        "replacement_pts": [130.0] * 5,
        "vor": [150.0] * 5,
    })


def test_availability_discount_scales_points_with_the_surviving_games():
    out, rep = apply_availability_discount(_availability_board())
    by = out.set_index("name")
    assert rep["n_discounted"] == 3          # IR, O, D -- questionable is not one
    for name, lost in [("OnIR", 9.0), ("Out", 3.0), ("Doubtful", 1.0)]:
        r = by.loc[name]
        assert r["proj_games"] == pytest.approx(14.0 - lost)
        scale = (14.0 - lost) / 14.0
        assert r["proj_points"] == pytest.approx(280.0 * scale)
        assert r["floor_points"] == pytest.approx(200.0 * scale)
        assert r["ceil_points"] == pytest.approx(340.0 * scale)


def test_questionable_moves_nothing_and_neither_does_an_undesignated_player():
    """A weekly label that usually resolves to 'plays' sits on roughly a
    fifth of a blended board. Discounting that many rows on a coin-flip
    signal to fix a handful makes every one of them worse."""
    out = apply_availability_discount(_availability_board())[0].set_index("name")
    for name in ("Healthy", "Questionable"):
        assert out.loc[name, "proj_points"] == 280.0
        assert out.loc[name, "vor"] == 150.0
        assert out.loc[name, "games_lost"] == 0.0


def test_replacement_level_does_not_move_because_one_man_got_hurt():
    """VOR is recomputed against an UNCHANGED replacement level -- what a
    waiver-wire receiver is worth is a fact about the pool, not about
    whoever just landed on injured reserve."""
    out = apply_availability_discount(_availability_board())
    board = out[0].set_index("name")
    assert (board["replacement_pts"] == 130.0).all()
    ir = board.loc["OnIR"]
    assert ir["vor"] == pytest.approx(ir["proj_points"] - 130.0)
    assert ir["vor"] < ir["vor_full"]


def test_the_discount_survives_a_board_with_no_injury_column_at_all():
    """The full 579-player board carries no injury column -- only the
    blend does. A board built without one must come through untouched
    rather than raising, and must still carry the *_full columns the
    caller reads."""
    df = _availability_board().drop(columns=["injury"])
    out, rep = apply_availability_discount(df)
    assert rep["n_discounted"] == 0
    assert (out["proj_points"] == 280.0).all()
    assert (out["vor_full"] == 150.0).all()


def test_nobody_is_projected_to_zero_games():
    """A man the board still has to RANK cannot be projected to no season
    at all -- the ordering has to put him somewhere."""
    df = _availability_board()
    df["proj_games"] = 4.0                      # already a part-season, then IR
    out = apply_availability_discount(df)[0].set_index("name")
    assert out.loc["OnIR", "proj_games"] == valuation_module.MIN_PROJ_GAMES
    assert out.loc["OnIR", "proj_points"] > 0
