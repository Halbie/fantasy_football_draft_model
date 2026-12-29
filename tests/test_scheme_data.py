"""
test_scheme_data.py: Tests the scheme flags in scheme_data.py, like whether a
player's team changed schemes or he switched into a different one.
"""
from __future__ import annotations
import pandas as pd
from fantasy_football_draft_model.scheme_data import add_scheme_features, add_rookie_scheme_features


def _scheme_df():
    return pd.DataFrame({
        "team": ["SF", "SF", "SF", "KC", "KC", "KC"],
        "season": [2021, 2022, 2023, 2021, 2022, 2023],
        "scheme_family": ["West Coast", "West Coast", "Shanahan Wide Zone",
                           "Air Raid", "Air Raid", "Air Raid"],
    })


def test_add_scheme_features_flags_change_when_own_team_scheme_changes():
    # SF's own scheme changed between 2022 and 2023 -- a row describing the
    # 2023 season for an SF player should read scheme_changed=1.
    panel = pd.DataFrame({"player_id": ["p1"], "season": [2023], "recent_team": ["SF"]})
    stats_history = pd.DataFrame({"player_id": ["p1"], "season": [2022], "recent_team": ["SF"]})
    out = add_scheme_features(panel, _scheme_df(), stats_history)
    row = out.iloc[0]
    assert row["scheme_changed"] == 1
    assert row["scheme_changed_missing"] == 0


def test_add_scheme_features_no_change_flag_when_scheme_stays_same():
    panel = pd.DataFrame({"player_id": ["p1"], "season": [2022], "recent_team": ["SF"]})
    stats_history = pd.DataFrame({"player_id": ["p1"], "season": [2021], "recent_team": ["SF"]})
    out = add_scheme_features(panel, _scheme_df(), stats_history)
    row = out.iloc[0]
    assert row["scheme_changed"] == 0
    assert row["scheme_changed_missing"] == 0


def test_add_scheme_features_missing_flag_when_either_season_absent_from_csv():
    # 2020 isn't in scheme_df at all for SF -- "don't know" must show up as
    # missing=1, NOT be silently coded as 0 (no change).
    panel = pd.DataFrame({"player_id": ["p1"], "season": [2021], "recent_team": ["SF"]})
    stats_history = pd.DataFrame({"player_id": ["p1"], "season": [2020], "recent_team": ["SF"]})
    out = add_scheme_features(panel, _scheme_df(), stats_history)
    row = out.iloc[0]
    assert row["scheme_changed_missing"] == 1
    assert row["scheme_changed"] == 0  # honest default, not a guess


def test_add_scheme_features_team_switch_detected_from_stats_history():
    # Player's prior-season team (from stats_history, not scheme_df) was
    # KC; this season he's on SF -- team_switched must be 1.
    panel = pd.DataFrame({"player_id": ["p1"], "season": [2023], "recent_team": ["SF"]})
    stats_history = pd.DataFrame({"player_id": ["p1"], "season": [2022], "recent_team": ["KC"]})
    out = add_scheme_features(panel, _scheme_df(), stats_history)
    assert out.iloc[0]["team_switched"] == 1


def test_add_scheme_features_mismatch_when_switching_into_different_family():
    # KC (Air Raid, 2022) -> SF (Shanahan Wide Zone, 2023): both known,
    # both different -- mismatch=1.
    panel = pd.DataFrame({"player_id": ["p1"], "season": [2023], "recent_team": ["SF"]})
    stats_history = pd.DataFrame({"player_id": ["p1"], "season": [2022], "recent_team": ["KC"]})
    out = add_scheme_features(panel, _scheme_df(), stats_history)
    row = out.iloc[0]
    assert row["team_switched"] == 1
    assert row["new_team_scheme_mismatch"] == 1
    assert row["new_team_scheme_mismatch_missing"] == 0


def test_add_scheme_features_no_mismatch_when_not_switching_teams():
    # Stayed on SF -- team_switched=0, and mismatch must be 0 (not
    # evaluated as "different from itself"), never missing either, since
    # a non-switch is fully knowable regardless of scheme_df coverage.
    panel = pd.DataFrame({"player_id": ["p1"], "season": [2022], "recent_team": ["SF"]})
    stats_history = pd.DataFrame({"player_id": ["p1"], "season": [2021], "recent_team": ["SF"]})
    out = add_scheme_features(panel, _scheme_df(), stats_history)
    row = out.iloc[0]
    assert row["team_switched"] == 0
    assert row["new_team_scheme_mismatch"] == 0
    assert row["new_team_scheme_mismatch_missing"] == 0


def test_add_scheme_features_mismatch_missing_when_switched_but_old_team_scheme_unknown():
    # Player switched from a team NOT in scheme_df at all (MIA) onto SF in
    # 2021 -- switched=1 but mismatch is unknowable.
    #
    # The prior-season row must be 2020, not some earlier year: prior_team is
    # the team the season IMMEDIATELY before (scheme_data._prior_team_lookup
    # shifts by exactly one), so a history row two seasons back joins onto
    # nothing and the row reads as no switch at all. This fixture used to say
    # 2019, which is why the test failed -- on the fixture, not on the code.
    panel = pd.DataFrame({"player_id": ["p1"], "season": [2021], "recent_team": ["SF"]})
    stats_history = pd.DataFrame({"player_id": ["p1"], "season": [2020], "recent_team": ["MIA"]})
    out = add_scheme_features(panel, _scheme_df(), stats_history)
    row = out.iloc[0]
    assert row["team_switched"] == 1
    assert row["new_team_scheme_mismatch_missing"] == 1
    assert row["new_team_scheme_mismatch"] == 0


def test_add_scheme_features_no_prior_row_means_no_switch_first_row_on_file():
    # Rookie / first row on file for this player -- no prior_team at all,
    # so team_switched must be 0 (a newcomer didn't "switch" into their
    # first team), not NaN-propagated into a truthy comparison.
    # stats_history is the FULL multi-season table in real usage -- never
    # actually empty, even when THIS player has no row in it -- so the
    # realistic fixture is "some other player's history, none of it this
    # rookie's," not a wholesale empty frame.
    panel = pd.DataFrame({"player_id": ["rookie1"], "season": [2023], "recent_team": ["SF"]})
    stats_history = pd.DataFrame({"player_id": ["someone_else"], "season": [2022], "recent_team": ["KC"]})
    out = add_scheme_features(panel, _scheme_df(), stats_history)
    assert out.iloc[0]["team_switched"] == 0


def test_add_rookie_scheme_features_flags_change_for_drafting_team():
    pool = pd.DataFrame({"latest_team": ["SF"], "draft_year": [2023]})
    out = add_rookie_scheme_features(pool, _scheme_df())
    row = out.iloc[0]
    assert row["scheme_changed"] == 1  # SF changed scheme between 2022 and 2023
    assert row["scheme_changed_missing"] == 0


def test_add_rookie_scheme_features_none_scheme_df_defaults_to_honest_unknown():
    pool = pd.DataFrame({"latest_team": ["SF"], "draft_year": [2023]})
    out = add_rookie_scheme_features(pool, None)
    row = out.iloc[0]
    assert row["scheme_changed"] == 0
    assert row["scheme_changed_missing"] == 1


def test_add_rookie_scheme_features_missing_team_col_defaults_to_honest_unknown():
    # pool doesn't even carry the expected team/season columns -- must
    # degrade gracefully to the same honest default, not KeyError.
    pool = pd.DataFrame({"player_id": ["p1"]})
    out = add_rookie_scheme_features(pool, _scheme_df())
    row = out.iloc[0]
    assert row["scheme_changed"] == 0
    assert row["scheme_changed_missing"] == 1
