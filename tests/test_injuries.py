"""
test_injuries.py — unit tests for injuries.py's pure feature-engineering
logic (body-region classification, per-player-season aggregation, leak-free
trailing-history joins) and durability_model.py's leave-one-season-out
validation gate. All synthetic data, no network access -- these validate
the logic before a real nflverse injuries_{season}.csv pull is involved.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from fantasy_football_draft_model.injuries import (
    classify_body_region,
    build_player_season_injury_features,
    add_trailing_injury_history,
    FEATURE_COLS,
)
from fantasy_football_draft_model import durability_model as dm


# =====================================================================
# Body-region classification
# =====================================================================
def test_classify_body_region_soft_tissue():
    assert classify_body_region("Hamstring") == "soft_tissue"
    assert classify_body_region("groin") == "soft_tissue"
    assert classify_body_region("Right Calf") == "soft_tissue"


def test_classify_body_region_structural():
    assert classify_body_region("Knee") == "structural"
    assert classify_body_region("ACL") == "structural"
    assert classify_body_region("Left Ankle") == "structural"


def test_classify_body_region_other_vs_none():
    # "Illness" and "Not injury related..." match neither list -- 'other',
    # not silently folded into either bucket.
    assert classify_body_region("Illness") == "other"
    assert classify_body_region("Not injury related - resting player") == "other"
    # Blank/NaN is a distinct 'none' category -- no report text at all,
    # different from an unrecognized term.
    assert classify_body_region(None) == "none"
    assert classify_body_region(np.nan) == "none"
    assert classify_body_region("") == "none"


def test_classify_body_region_case_insensitive_substring():
    assert classify_body_region("HAMSTRING") == "soft_tissue"
    assert classify_body_region("hamstring strain") == "soft_tissue"


# =====================================================================
# Per-player-season aggregation
# =====================================================================
def _weekly_rows(player_id, season, statuses, injuries_text=None, practice_text=None):
    n = len(statuses)
    injuries_text = injuries_text or [None] * n
    practice_text = practice_text or [None] * n
    return pd.DataFrame({
        "player_id": [player_id] * n,
        "season": [season] * n,
        "game_type": ["REG"] * n,
        "week": list(range(1, n + 1)),
        "report_status": statuses,
        "report_primary_injury": injuries_text,
        "practice_primary_injury": practice_text,
    })


def test_build_player_season_injury_features_counts_out_weeks_as_games_missed():
    df = _weekly_rows(
        "p1", 2022,
        statuses=["Questionable", "Out", "Out", None],
        injuries_text=["Hamstring", "Hamstring", "Hamstring", None],
    )
    out = build_player_season_injury_features(df)
    row = out[(out.player_id == "p1") & (out.season == 2022)].iloc[0]
    assert row["games_missed"] == 2  # only the two "Out" weeks
    assert row["weeks_on_report"] == 3  # Questionable + Out + Out
    assert row["n_distinct_designations"] == 1  # same injury text all 3 weeks
    assert row["had_soft_tissue_injury"] == 1
    assert row["had_structural_injury"] == 0


def test_build_player_season_injury_features_doubtful_not_counted_as_missed():
    # config.py's InjuryConfig.missed_game_statuses is ["Out"] only --
    # Doubtful is deliberately excluded (see that config's docstring).
    df = _weekly_rows("p1", 2022, statuses=["Doubtful", "Doubtful"],
                       injuries_text=["Knee", "Knee"])
    out = build_player_season_injury_features(df)
    row = out.iloc[0]
    assert row["games_missed"] == 0
    assert row["weeks_on_report"] == 2
    assert row["had_structural_injury"] == 1


def test_build_player_season_injury_features_distinct_designations_counts_unique_injuries():
    df = _weekly_rows(
        "p1", 2022,
        statuses=["Questionable"] * 3,
        injuries_text=["Hamstring", "Shoulder", "Hamstring"],
    )
    out = build_player_season_injury_features(df)
    assert out.iloc[0]["n_distinct_designations"] == 2


def test_build_player_season_injury_features_practice_only_injury_still_flags_region():
    # A player who only ever shows an injury on the PRACTICE report (never
    # carries a game-report designation) should still get the body-region
    # flag -- practice_primary_injury is checked, not just report_primary_injury.
    df = _weekly_rows(
        "p1", 2022,
        statuses=[None, None],
        injuries_text=[None, None],
        practice_text=["Knee", "Knee"],
    )
    out = build_player_season_injury_features(df)
    row = out.iloc[0]
    assert row["games_missed"] == 0
    assert row["had_structural_injury"] == 1


def test_build_player_season_injury_features_multiple_players_and_seasons():
    df = pd.concat([
        _weekly_rows("p1", 2021, statuses=["Out", "Out"], injuries_text=["Knee", "Knee"]),
        _weekly_rows("p1", 2022, statuses=["Questionable"], injuries_text=["Ankle"]),
        _weekly_rows("p2", 2022, statuses=["Out"], injuries_text=["Hamstring"]),
    ], ignore_index=True)
    out = build_player_season_injury_features(df)
    assert len(out) == 3
    assert set(zip(out.player_id, out.season)) == {("p1", 2021), ("p1", 2022), ("p2", 2022)}


# =====================================================================
# Leak-free trailing-history join
# =====================================================================
def _season_injury_features_fixture():
    return pd.DataFrame({
        "player_id": ["p1", "p1", "p1", "p2"],
        "season": [2020, 2021, 2022, 2021],
        "games_missed": [2, 5, 0, 3],
        "weeks_on_report": [3, 6, 1, 4],
        "n_distinct_designations": [1, 2, 0, 1],
        "had_structural_injury": [0, 1, 0, 0],
        "had_soft_tissue_injury": [1, 0, 0, 1],
    })


def test_add_trailing_injury_history_uses_only_prior_season():
    sif = _season_injury_features_fixture()
    panel = pd.DataFrame({"player_id": ["p1", "p1"], "season": [2022, 2023]})
    out = add_trailing_injury_history(panel, sif, trailing_window=3)

    row_2022 = out[out.season == 2022].iloc[0]
    # season=2022 row must pull season-1 == 2021's games_missed (5), NOT
    # 2022's own games_missed (0) -- that would be leakage of the very
    # season this row's "prior" feature is supposed to predate.
    assert row_2022["games_missed_prior_season"] == 5

    row_2023 = out[out.season == 2023].iloc[0]
    # 2023's prior season (2022) has games_missed=0 on file.
    assert row_2023["games_missed_prior_season"] == 0


def test_add_trailing_injury_history_trailing_sum_only_looks_backward():
    sif = _season_injury_features_fixture()
    panel = pd.DataFrame({"player_id": ["p1"], "season": [2023]})
    out = add_trailing_injury_history(panel, sif, trailing_window=3)
    # trailing window for season=2023, window=3 -> seasons 2020, 2021, 2022
    # -> games_missed 2 + 5 + 0 = 7. Must NOT include 2023 itself (doesn't
    # exist in sif here anyway, but the point is the lag arithmetic).
    assert out.iloc[0]["games_missed_trailing_3yr"] == 7


def test_add_trailing_injury_history_missing_history_fills_zero_not_nan():
    sif = _season_injury_features_fixture()
    # p3 has no injury-report row at all in any season.
    panel = pd.DataFrame({"player_id": ["p3"], "season": [2022]})
    out = add_trailing_injury_history(panel, sif, trailing_window=3)
    row = out.iloc[0]
    for col in FEATURE_COLS:
        assert row[col] == 0
        assert not pd.isna(row[col])


def test_add_trailing_injury_history_different_players_dont_leak_into_each_other():
    sif = _season_injury_features_fixture()
    panel = pd.DataFrame({"player_id": ["p2"], "season": [2022]})
    out = add_trailing_injury_history(panel, sif, trailing_window=3)
    row = out.iloc[0]
    # p2's only history is season=2021, games_missed=3 -- p1's much larger
    # 2021 games_missed=5 must not leak in.
    assert row["games_missed_prior_season"] == 3
    assert row["games_missed_trailing_3yr"] == 3


# =====================================================================
# Durability model: leave-one-season-out honesty gate
# =====================================================================
def _synthetic_durability_panel(seed, driver, n=600, position="WR"):
    """A panel shaped like the real one: age, two years of playing time,
    and an injury block. `driver` says what next-season games ACTUALLY
    depend on -- "playing_time", "injury", or "noise" -- so the candidate
    selection can be tested against a known answer in each regime.
    """
    rng = np.random.default_rng(seed)
    seasons = rng.choice(np.arange(2012, 2024), n)
    season_games = np.where(seasons >= 2021, 17.0, 16.0)
    age = rng.uniform(22, 33, n)

    games = np.clip(rng.normal(12.5, 3.5, n), 1, season_games)
    games_prev = np.clip(rng.normal(11.0, 4.5, n), 0, 16)
    games_missed_trailing = rng.poisson(1.2, n).astype(float)
    structural = rng.binomial(1, 0.2, n).astype(float)

    raw = season_games - 0.15 * np.clip(age - 28, 0, None)
    if driver == "playing_time":
        raw = raw - 0.55 * (season_games - games) - 0.25 * (16 - games_prev)
    elif driver == "injury":
        raw = raw - 1.6 * games_missed_trailing - 3.0 * structural
    raw = raw + rng.normal(0, 2.0, n)

    return pd.DataFrame({
        "position": position,
        "age": age,
        "age_sq": (age - 27.0) ** 2,
        "season": seasons,
        "season_games": season_games,
        "games": games,
        "availability": games / season_games,
        "games_prev_season": games_prev,
        "availability_prev_season": games_prev / 16.0,
        "label_games": np.clip(raw, 0, season_games),
        # injury block
        "games_missed_prior_season": games_missed_trailing,
        "games_missed_trailing_3yr": games_missed_trailing,
        "n_distinct_designations_prior_season": rng.poisson(1.0, n).astype(float),
        "had_structural_injury_prior_season": structural,
        "had_soft_tissue_injury_prior_season": rng.binomial(1, 0.2, n).astype(float),
        "injury_data_available": 1,
        "injury_report_present": 1,
        "injury_games_missed": games_missed_trailing,
        "injury_weeks_dnp": rng.poisson(0.8, n).astype(float),
        "injury_weeks_on_report": rng.poisson(2.0, n).astype(float),
        "injury_max_unavailable_streak": rng.poisson(0.5, n).astype(float),
        "injury_last_report_unavailable": rng.binomial(1, 0.12, n).astype(float),
        "injury_n_distinct_designations": rng.poisson(1.0, n).astype(float),
    })


def test_durability_ships_playing_time_when_that_is_what_drives_games():
    panel = _synthetic_durability_panel(seed=42, driver="playing_time")
    from fantasy_football_draft_model.valuation import fit_age_games_model
    baseline = {"WR": fit_age_games_model(panel)["WR"]["cv_mae"]}

    result = dm.fit_durability_model(panel, baseline)["WR"]
    assert result["method"] == dm.BASE_CANDIDATE
    assert result["edge_mae"] > 0.05, "should beat the age-only baseline outright"
    assert result["model"] is not None


def test_durability_ships_an_injury_candidate_when_injuries_genuinely_drive_games():
    """The gate has to be able to say yes, or 'injuries don't help' on real
    data would be an untestable claim about the gate rather than a finding
    about the data."""
    panel = _synthetic_durability_panel(seed=11, driver="injury")
    from fantasy_football_draft_model.valuation import fit_age_games_model
    baseline = {"WR": fit_age_games_model(panel)["WR"]["cv_mae"]}

    result = dm.fit_durability_model(panel, baseline)["WR"]
    assert result["method"] in dm.injury_candidates()
    assert result["injury_era"][result["method"]]["shipped"] is True
    assert result["edge_mae"] > 0.05


def test_durability_keeps_playing_time_when_the_injury_block_is_noise():
    """The standard-error gate: an injury candidate that is only
    coin-flip-ahead must not be shipped."""
    panel = _synthetic_durability_panel(seed=7, driver="playing_time")
    from fantasy_football_draft_model.valuation import fit_age_games_model
    baseline = {"WR": fit_age_games_model(panel)["WR"]["cv_mae"]}

    result = dm.fit_durability_model(panel, baseline)["WR"]
    assert result["method"] == dm.BASE_CANDIDATE
    assert not any(v["shipped"] for v in result["injury_era"].values())


def test_beats_rejects_coin_flips_and_accepts_real_improvements():
    """The gate is a claim about a FALSE-SHIP RATE, so test it against the
    null rather than against one lucky draw. Two independent samples from
    the same distribution are, by construction, not an improvement -- the
    gate has to say so nearly always, across seeds."""
    false_ships = 0
    trials = 200
    for seed in range(trials):
        rng = np.random.default_rng(seed)
        simple = np.abs(rng.normal(3.0, 2.0, 400))
        coin_flip = np.abs(rng.normal(3.0, 2.0, 400))
        if dm._beats(coin_flip, simple)[0]:
            false_ships += 1
    # 2 SE one-sided is ~2.3% under the null; allow headroom for the
    # non-normal (folded) error distribution without letting a regression
    # to a 1-SE gate (~16%) pass.
    assert false_ships / trials < 0.06, f"false-ship rate {false_ships / trials:.1%}"

    # a real, uniform half-game improvement -> shipped
    rng = np.random.default_rng(0)
    simple = np.abs(rng.normal(3.0, 2.0, 400))
    ok, delta, se = dm._beats(simple - 0.5, simple)
    assert ok and delta > dm.BEAT_SE_MULTIPLE * se


def test_fit_durability_model_insufficient_data_returns_none_edge():
    tiny_panel = _synthetic_durability_panel(seed=1, driver="injury", n=20)
    result = dm.fit_durability_model(tiny_panel, {"WR": 3.0})["WR"]
    assert result["method"] == "insufficient_data"
    assert result["edge_mae"] is None
    assert result["model"] is None


def test_build_games_projection_uses_baseline_when_edge_not_positive():
    # durability model claims a negative edge for this position -> must
    # route to the plain age-only baseline, not the augmented model.
    durability = {"WR": {"method": "playing_time", "model": object(), "features": ["age"],
                          "cv_mae": 5.0, "baseline_cv_mae": 3.0, "edge_mae": -2.0}}
    age_games_model = {"WR": {"edges": np.array([-np.inf, np.inf]),
                               "medians": pd.Series({0: 14.0}), "k": 1, "cv_mae": 3.0}}
    row = pd.Series({"age": 27.0, "games": 4.0, "availability": 0.25})
    pred = dm.build_games_projection("WR", row, age_games_model, durability)
    assert pred == 14.0


def test_durability_separates_a_hurt_starter_from_a_backup():
    """The distinction this model exists to draw. Two players who each
    played a quarter of THIS season: one after a full season, one after
    another quarter-season. A purely additive availability model gives them
    nearly the same projection; PLAYING_TIME_COLS' interaction terms are
    what let them come apart.
    """
    rng = np.random.default_rng(3)
    n = 800
    seasons = rng.choice(np.arange(2012, 2024), n)
    season_games = np.where(seasons >= 2021, 17.0, 16.0)
    av = rng.uniform(0.2, 1.0, n)
    av_prev = rng.uniform(0.0, 1.0, n)
    # Truth: what you'll play next year depends on the BEST of your last two
    # years far more than on the most recent one -- i.e. exactly the shape a
    # flat additive model cannot represent.
    truth = 4.0 + 11.0 * np.maximum(av, av_prev) + rng.normal(0, 1.5, n)
    panel = pd.DataFrame({
        "position": "RB", "season": seasons, "season_games": season_games,
        "age": rng.uniform(23, 30, n), "age_sq": 0.0,
        "games": av * season_games, "availability": av,
        "games_prev_season": av_prev * 16, "availability_prev_season": av_prev,
        "avail_x_prev": av * av_prev,
        "avail_best_2yr": np.maximum(av, av_prev),
        "avail_worst_2yr": np.minimum(av, av_prev),
        "label_games": np.clip(truth, 0, season_games),
    })
    from fantasy_football_draft_model.valuation import fit_age_games_model
    age_model = fit_age_games_model(panel)
    durability = dm.fit_durability_model(panel, {"RB": age_model["RB"]["cv_mae"]})
    assert durability["RB"]["edge_mae"] > 0

    common = {"age": 26.0, "age_sq": 1.0, "season_games": 17.0,
              "games": 4.0, "availability": 4 / 17}
    hurt_starter = pd.Series({**common, "games_prev_season": 16.0,
                              "availability_prev_season": 1.0,
                              "avail_x_prev": 4 / 17, "avail_best_2yr": 1.0,
                              "avail_worst_2yr": 4 / 17})
    backup = pd.Series({**common, "games_prev_season": 4.0,
                        "availability_prev_season": 0.25,
                        "avail_x_prev": (4 / 17) * 0.25, "avail_best_2yr": 0.25,
                        "avail_worst_2yr": 4 / 17})
    hurt = dm.build_games_projection("RB", hurt_starter, age_model, durability)
    bench = dm.build_games_projection("RB", backup, age_model, durability)
    assert hurt > bench + 3.0, (
        f"same current availability, very different history: {hurt:.1f} vs {bench:.1f}")


def test_build_games_projection_routes_to_durability_model_when_edge_positive():
    panel = _synthetic_durability_panel(seed=42, driver="playing_time")
    from fantasy_football_draft_model.valuation import fit_age_games_model
    age_games_model = fit_age_games_model(panel)
    durability = dm.fit_durability_model(panel, {"WR": age_games_model["WR"]["cv_mae"]})
    assert durability["WR"]["edge_mae"] > 0

    common = {"age": 27.0, "age_sq": 0.0, "season_games": 17.0}
    healthy = pd.Series({**common, "games": 17.0, "availability": 1.0,
                         "games_prev_season": 16.0, "availability_prev_season": 1.0})
    absent = pd.Series({**common, "games": 4.0, "availability": 4 / 17,
                        "games_prev_season": 2.0, "availability_prev_season": 2 / 16})
    hi = dm.build_games_projection("WR", healthy, age_games_model, durability)
    lo = dm.build_games_projection("WR", absent, age_games_model, durability)
    assert hi > lo + 1.0, f"playing time must move the projection ({hi:.1f} vs {lo:.1f})"
    # and it must never be routed to the age-only constant when it shipped
    assert hi != age_games_model["WR"]["medians"].iloc[0]


# =====================================================================
# Same-season vs prior-season injury alignment
# =====================================================================
def test_current_season_injury_features_read_the_same_season_not_the_prior_one():
    """The distinction FEATURE_COLS got wrong for the games model: what
    explains season Y's missed games is season Y's injury state."""
    from fantasy_football_draft_model.injuries import add_current_season_injury_features
    sif = pd.DataFrame({
        "player_id": ["p1", "p1"], "season": [2021, 2022],
        "games_missed": [0, 6], "weeks_dnp": [0, 4], "weeks_on_report": [1, 9],
        "weeks_in_report_file": [1, 12], "n_distinct_designations": [1, 2],
        "had_structural_injury": [0, 1], "had_soft_tissue_injury": [0, 0],
        "max_unavailable_streak": [0, 5], "last_report_unavailable": [0, 1],
    })
    panel = pd.DataFrame({"player_id": ["p1", "p1"], "season": [2021, 2022]})
    out = add_current_season_injury_features(panel, sif)
    assert list(out["injury_games_missed"]) == [0, 6]
    assert list(out["injury_max_unavailable_streak"]) == [0, 5]
    assert list(out["injury_data_available"]) == [1, 1]


def test_injury_data_available_flags_seasons_before_the_report_existed():
    from fantasy_football_draft_model.injuries import (
        add_current_season_injury_features, FIRST_SEASON,
    )
    sif = pd.DataFrame({"player_id": [], "season": [], "games_missed": [],
                        "weeks_dnp": [], "weeks_on_report": [],
                        "n_distinct_designations": [], "max_unavailable_streak": [],
                        "last_report_unavailable": []})
    panel = pd.DataFrame({"player_id": ["p1", "p1"],
                          "season": [FIRST_SEASON - 1, FIRST_SEASON]})
    out = add_current_season_injury_features(panel, sif)
    assert list(out["injury_data_available"]) == [0, 1]
    # no report row either way, so the counts are zero -- the flag is what
    # tells those two rows apart
    assert list(out["injury_report_present"]) == [0, 0]


# =====================================================================
# Availability features
# =====================================================================
def test_season_length_ignores_the_league_aggregate_row():
    """nflverse's season file carries one row per season with a null
    position and `games` equal to the league's total game count. A plain
    .max() picks that up and reports a 256-game season."""
    stats = pd.DataFrame({
        "player_id": ["agg", "a", "b", "agg", "c"],
        "position": [None, "WR", "QB", None, "WR"],
        "season": [2019, 2019, 2019, 2022, 2022],
        "games": [256, 16, 15, 272, 17],
    })
    sl = dm.season_length(stats)
    assert sl.loc[2019] == 16
    assert sl.loc[2022] == 17


def test_add_availability_features_uses_the_prior_seasons_own_length():
    stats = pd.DataFrame({
        # `b` is the full-season player each year, which is what fixes the
        # season LENGTH; `a` is the one being measured against it.
        "player_id": ["a", "a", "a", "b", "b", "b"],
        "position": ["WR"] * 6,
        "season": [2019, 2020, 2021, 2019, 2020, 2021],
        "games": [16, 8, 17, 16, 16, 17],
    })
    frame = pd.DataFrame({"player_id": ["a"], "season": [2021], "games": [17], "age": [27.0]})
    out = dm.add_availability_features(frame, stats)
    r = out.iloc[0]
    assert r["season_games"] == 17          # 2021 was a 17-game season
    assert r["availability"] == pytest.approx(1.0)
    assert r["games_prev_season"] == 8       # 2020
    # 8 of a SIXTEEN-game 2020, not of a 17-game 2021
    assert r["availability_prev_season"] == pytest.approx(0.5)


def test_add_availability_features_treats_a_first_year_player_as_zero_prior_games():
    stats = pd.DataFrame({"player_id": ["rookie"], "position": ["WR"],
                          "season": [2022], "games": [17]})
    frame = pd.DataFrame({"player_id": ["rookie"], "season": [2022],
                          "games": [17], "age": [22.0]})
    out = dm.add_availability_features(frame, stats)
    assert out.iloc[0]["games_prev_season"] == 0.0
    assert out.iloc[0]["availability_prev_season"] == 0.0