"""test_roster.py -- the current-team map, the target_team column and the
board relabel.

The relabel is the piece that ships, so most of these are about it: that it
corrects the team, that it keeps the OLD team visible, and that it never
silently drops a player it has no opinion about.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fantasy_football_draft_model import roster


# ---------------------------------------------------------------- team map

def _bio(rows):
    return pd.DataFrame(rows, columns=["display_name", "latest_team", "last_season"])


def test_bio_only_map_normalizes_spelling():
    m, rep = roster.current_team_map(bio=_bio([("Kenny Gainwell", "JAX", 2026)]))
    assert m["kennygainwell"] == "JAC"      # nflverse JAX -> the one spelling
    assert rep["n_bio"] == 1 and rep["n_market"] == 0


def test_market_full_name_resolves_and_wins_over_bio():
    bio = _bio([("Kenny Gainwell", "PIT", 2026)])
    mkt = pd.DataFrame({"name": ["Kenneth Gainwell"], "team_abbr": ["TB"]})
    m, rep = roster.current_team_map(bio=bio, market_details=mkt)
    # ALIASES makes Kenneth/Kenny one key -- the bug that hid him in two
    # buckets at once on the 2026 board.
    assert m["kennygainwell"] == "TB"
    assert rep["n_conflict"] == 1
    assert rep["conflicts"][0] == {"k": "kennygainwell", "market": "TB", "bio": "PIT"}


def test_agreement_is_counted_not_flagged():
    bio = _bio([("A B", "KAN", 2026), ("C D", "SFO", 2026)])
    mkt = pd.DataFrame({"name": ["A B", "C D"], "team_abbr": ["KC", "SF"]})
    _, rep = roster.current_team_map(bio=bio, market_details=mkt)
    assert (rep["n_both"], rep["n_agree"], rep["n_conflict"]) == (2, 2, 0)


def test_missing_sources_are_not_errors():
    m, rep = roster.current_team_map(bio=None, market_details=None)
    assert m == {} and rep["n_total"] == 0


# ------------------------------------------------------------ target_team

def _stats(rows):
    return pd.DataFrame(rows, columns=["player_id", "player_display_name",
                                       "season", "recent_team"])


def test_target_team_is_next_seasons_team():
    s = _stats([("1", "A B", 2024, "JAX"), ("1", "A B", 2025, "NOR")])
    out = roster.add_target_team(s, current_teams={}, latest_season=2025)
    assert out.loc[out.season == 2024, "target_team"].iloc[0] == "NO"


def test_latest_season_comes_from_the_current_map():
    s = _stats([("1", "A B", 2025, "SEA")])
    out = roster.add_target_team(s, current_teams={"ab": "KC"}, latest_season=2025)
    assert out["target_team"].iloc[0] == "KC"


def test_unmapped_latest_row_keeps_last_seasons_team():
    s = _stats([("1", "A B", 2025, "SEA")])
    out = roster.add_target_team(s, current_teams={"someoneelse": "KC"}, latest_season=2025)
    assert out["target_team"].iloc[0] == "SEA"


def test_no_next_season_row_falls_back_rather_than_nulling_the_join_key():
    # A player who retires after 2023 has no 2024 row. Leaving NaN here would
    # null out every context feature on that row instead of leaving it alone.
    s = _stats([("1", "A B", 2023, "DET"), ("2", "C D", 2023, "GNB"),
                ("2", "C D", 2024, "GNB")])
    out = roster.add_target_team(s, current_teams={}, latest_season=2024)
    assert out.loc[(out.player_id == "1"), "target_team"].iloc[0] == "DET"
    assert out["target_team"].notna().all()


def test_target_team_report_counts_both_halves():
    s = _stats([("1", "A B", 2024, "JAX"), ("1", "A B", 2025, "NOR"),
                ("2", "C D", 2024, "GNB"), ("2", "C D", 2025, "GNB")])
    out = roster.add_target_team(s, current_teams={"ab": "NO", "cd": "GB"},
                                 latest_season=2025)
    rep = roster.target_team_report(out, 2025)
    assert rep["hist_moved"] == 1 and rep["hist_rows"] == 2
    assert rep["latest_moved"] == 0 and rep["latest_rows"] == 2


# ------------------------------------------------------------ move features

def _ctx():
    return pd.DataFrame({
        "team": ["JAC", "NO", "GB"], "season": [2025, 2025, 2025],
        "team_proe": [0.01, 0.05, 0.02], "team_pace": [28.0, 26.0, 27.0],
        "team_personnel_11_rate": [0.60, 0.70, 0.65],
    })


def test_move_gaps_are_zero_for_a_stayer():
    p = pd.DataFrame({"recent_team": ["GB"], "target_team": ["GB"], "season": [2025]})
    out = roster.add_move_features(p, _ctx())
    assert out["moving_teams"].iloc[0] == 0
    assert out[["move_proe_gap", "move_pace_gap", "move_personnel_gap"]].iloc[0].eq(0).all()
    assert out["move_context_missing"].iloc[0] == 0


def test_move_gaps_are_destination_minus_origin():
    p = pd.DataFrame({"recent_team": ["JAX"], "target_team": ["NO"], "season": [2025]})
    out = roster.add_move_features(p, _ctx())
    assert out["moving_teams"].iloc[0] == 1
    assert out["move_proe_gap"].iloc[0] == pytest.approx(0.04)
    assert out["move_pace_gap"].iloc[0] == pytest.approx(-2.0)


def test_unmeasured_move_is_flagged_not_silently_zero():
    p = pd.DataFrame({"recent_team": ["JAX"], "target_team": ["SEA"], "season": [2025]})
    out = roster.add_move_features(p, _ctx())          # SEA absent from context
    assert out["moving_teams"].iloc[0] == 1
    assert out["move_proe_gap"].iloc[0] == 0.0
    assert out["move_context_missing"].iloc[0] == 1


def test_move_features_require_target_team():
    p = pd.DataFrame({"recent_team": ["GB"], "season": [2025]})
    with pytest.raises(KeyError, match="target_team"):
        roster.add_move_features(p, _ctx())


# --------------------------------------------------------- the board relabel

def _proj():
    return pd.DataFrame({
        "name": ["Kenny Gainwell", "Travis Etienne", "Josh Jacobs", "Nobody Known"],
        "pos": ["RB", "RB", "RB", "WR"],
        "team": ["PIT", "JAX", "GNB", "CHI"],
        "vor": [5.0, 20.0, 30.0, 1.0],
    })


CURRENT = {"kennygainwell": "TB", "travisetienne": "NO", "joshjacobs": "GB"}


def test_relabel_corrects_the_team_and_keeps_the_old_one():
    out, rep = roster.apply_current_teams(_proj(), CURRENT)
    row = out[out.name == "Travis Etienne"].iloc[0]
    assert row["team"] == "NO"
    assert row["prev_team"] == "JAC"        # normalized, not raw "JAX"
    assert bool(row["changed_team"]) is True
    assert rep["n_changed"] == 2            # Gainwell and Etienne


def test_spelling_only_difference_is_not_a_team_change():
    # nflverse says GNB, everyone else says GB. Before normalization this
    # read as 9 phantom movers on the 2026 board.
    out, _ = roster.apply_current_teams(_proj(), CURRENT)
    row = out[out.name == "Josh Jacobs"].iloc[0]
    assert row["team"] == "GB" and row["prev_team"] == "GB"
    assert bool(row["changed_team"]) is False


def test_unmapped_player_keeps_his_team_and_is_counted():
    out, rep = roster.apply_current_teams(_proj(), CURRENT)
    row = out[out.name == "Nobody Known"].iloc[0]
    assert row["team"] == "CHI" and row["prev_team"] == "CHI"
    assert bool(row["changed_team"]) is False
    assert rep["n_unmapped"] == 1 and rep["n_mapped"] == 3


def test_relabel_never_drops_or_reorders_rows():
    src = _proj()
    out, _ = roster.apply_current_teams(src, CURRENT)
    assert len(out) == len(src)
    assert out["name"].tolist() == src["name"].tolist()
    assert out["vor"].tolist() == src["vor"].tolist()


def test_relabel_does_not_mutate_its_input():
    src = _proj()
    roster.apply_current_teams(src, CURRENT)
    assert src["team"].tolist() == ["PIT", "JAX", "GNB", "CHI"]
    assert "prev_team" not in src.columns


def test_empty_map_is_a_no_op_relabel():
    out, rep = roster.apply_current_teams(_proj(), {})
    assert (out["team"] == out["prev_team"]).all()
    assert rep["n_changed"] == 0 and rep["n_unmapped"] == 4


# ------------------------------------------------ destination context + gate

def _panel(n_movers=80, n_stayers=200, seed=0):
    """A synthetic supervised panel where the move genuinely carries signal:
    label_ppg = 10 + 40*move_proe_gap for movers, 10 for stayers. A working
    correction must find that and a working gate must let it through."""
    rng = np.random.default_rng(seed)
    n = n_movers + n_stayers
    moving = np.array([1] * n_movers + [0] * n_stayers)
    gap = np.where(moving == 1, rng.normal(0, 0.05, n), 0.0)
    return pd.DataFrame({
        "player_id": [f"p{i}" for i in range(n)],
        "position": "WR",
        "season": rng.integers(2015, 2023, n),
        "moving_teams": moving,
        "move_proe_gap": gap,
        "move_pace_gap": np.where(moving == 1, rng.normal(0, 1.0, n), 0.0),
        "move_personnel_gap": np.where(moving == 1, rng.normal(0, 0.05, n), 0.0),
        "move_context_missing": 0,
        "dest_proe": rng.normal(0, 0.03, n),
        "dest_pace": rng.normal(27, 1.0, n),
        "dest_personnel": rng.normal(0.6, 0.05, n),
        "label_ppg": 10.0 + 40.0 * gap + rng.normal(0, 0.3, n),
        "label_games": 16,
    })


def test_destination_context_reads_the_team_being_joined():
    p = pd.DataFrame({"target_team": ["NO", "GB"], "season": [2025, 2025]})
    out = roster.add_destination_context(p, _ctx())
    assert out["dest_pace"].tolist() == [26.0, 27.0]
    assert out["dest_proe"].tolist() == pytest.approx([0.05, 0.02])


def test_destination_context_fills_unknown_teams_rather_than_nan():
    p = pd.DataFrame({"target_team": ["NO", "SEA"], "season": [2025, 2025]})
    out = roster.add_destination_context(p, _ctx())
    assert out[["dest_proe", "dest_pace", "dest_personnel"]].notna().all().all()


def test_missing_context_table_degrades_instead_of_raising():
    p = pd.DataFrame({"recent_team": ["JAX"], "target_team": ["NO"], "season": [2025]})
    out = roster.add_destination_context(roster.add_move_features(p, None), None)
    assert out["moving_teams"].iloc[0] == 1          # still knowable without context
    assert out["move_context_missing"].iloc[0] == 1
    assert out["move_proe_gap"].iloc[0] == 0.0


def test_gate_ships_a_correction_that_helps():
    panel = _panel()
    base = np.full(len(panel), 10.0)                 # a model that ignores the move
    fit = roster.fit_mover_correction(panel, base, "WR", verbose=False)
    assert fit["shipped"] is True
    assert fit["loo_mae_corrected"] < fit["loo_mae_base"]


def test_gate_rejects_a_correction_that_does_not_help():
    panel = _panel()
    panel["label_ppg"] = 10.0                        # the move carries nothing
    base = np.full(len(panel), 10.0)
    fit = roster.fit_mover_correction(panel, base, "WR", verbose=False)
    assert fit["shipped"] is False
    assert fit["model"] is None


def test_too_few_movers_means_no_correction_attempted():
    panel = _panel(n_movers=roster.MIN_MOVER_ROWS - 1)
    fit = roster.fit_mover_correction(panel, np.full(len(panel), 10.0), "WR", verbose=False)
    assert fit["shipped"] is False and fit["n"] == roster.MIN_MOVER_ROWS - 1


def test_panel_without_move_features_is_not_an_error():
    panel = _panel().drop(columns=["moving_teams"])
    fit = roster.fit_mover_correction(panel, np.full(len(panel), 10.0), "WR", verbose=False)
    assert fit["shipped"] is False


# ------------------------------------------------------------ applying it

def test_correction_is_exactly_zero_for_every_stayer():
    panel = _panel()
    base = np.full(len(panel), 10.0)
    fit = roster.fit_mover_correction(panel, base, "WR", verbose=False)
    delta = roster.predict_mover_correction(fit, panel, base)
    assert fit["shipped"] is True
    assert delta[panel.moving_teams.to_numpy() == 0].tolist() == [0.0] * 200
    assert np.abs(delta[panel.moving_teams.to_numpy() == 1]).max() > 0


def test_correction_moves_in_the_direction_of_the_signal():
    panel = _panel()
    base = np.full(len(panel), 10.0)
    fit = roster.fit_mover_correction(panel, base, "WR", verbose=False)
    delta = roster.predict_mover_correction(fit, panel, base)
    mv = panel.moving_teams.to_numpy() == 1
    # label was built as 10 + 40*gap, so delta must track gap positively
    assert np.corrcoef(delta[mv], panel.loc[mv, "move_proe_gap"])[0, 1] > 0.8


def test_rejected_fit_applies_nothing():
    panel = _panel()
    panel["label_ppg"] = 10.0
    base = np.full(len(panel), 10.0)
    fit = roster.fit_mover_correction(panel, base, "WR", verbose=False)
    assert not np.any(roster.predict_mover_correction(fit, panel, base))


def test_correction_is_clipped():
    panel = _panel()
    # An absurd signal the second stage would happily extrapolate off a cliff.
    panel["label_ppg"] = 10.0 + 4000.0 * panel["move_proe_gap"]
    base = np.full(len(panel), 10.0)
    fit = roster.fit_mover_correction(panel, base, "WR", verbose=False)
    delta = roster.predict_mover_correction(fit, panel, base)
    assert np.abs(delta).max() <= roster.MAX_CORRECTION_PPG + 1e-9
    assert np.abs(delta).max() == pytest.approx(roster.MAX_CORRECTION_PPG)


def test_empty_or_missing_fit_is_a_no_op():
    panel = _panel()
    base = np.full(len(panel), 10.0)
    for bad in (None, {}, {"shipped": False, "model": None}):
        assert not np.any(roster.predict_mover_correction(bad, panel, base))


# ------------------------------------------- name-key collisions with defenders

def _bio_pos(rows):
    return pd.DataFrame(rows, columns=["display_name", "latest_team",
                                       "last_season", "position"])


def test_a_defender_cannot_win_a_skill_players_team():
    """players.csv has a LB Justin Jefferson on CLE and a WR Justin Jefferson
    on MIN, both with last_season 2026. The name key strips punctuation and
    suffixes, so they collide, and before the position filter the winner was
    whichever row pandas happened to sort last."""
    bio = _bio_pos([
        ("Justin Jefferson", "CLE", 2026, "LB"),
        ("Justin Jefferson", "MIN", 2026, "WR"),
    ])
    m, rep = roster.current_team_map(bio=bio)
    assert m["justinjefferson"] == "MIN"
    assert rep["n_bio"] == 1
    assert rep["n_bio_dropped_position"] == 1


def test_the_suffix_stripped_collision_is_caught_too():
    """`Michael Carter II` (CB) and `Michael Carter` (RB) normalize to ONE
    key because key() strips the suffix -- so the position filter, not the
    name, is what keeps them apart."""
    bio = _bio_pos([
        ("Michael Carter II", "PHI", 2026, "CB"),
        ("Michael Carter", "TEN", 2026, "RB"),
    ])
    m, _ = roster.current_team_map(bio=bio)
    assert m["michaelcarter"] == "TEN"


def test_the_winner_does_not_depend_on_row_order():
    """The old code sorted with pandas' default (quicksort, NOT stable), so
    two rows tied on last_season resolved differently on different builds --
    the same file gave Jefferson MIN on one machine and CLE on another. The
    map must be a function of the data, never of row order."""
    rows = [
        ("Devin Neal", "NO", 2026, "RB"),
        ("Devin Neal", "JAC", 2026, "SAF"),
        ("A B", "KC", 2025, "WR"),
        ("A B", "SF", 2026, "WR"),
    ]
    first, _ = roster.current_team_map(bio=_bio_pos(rows))
    for order in ([1, 0, 3, 2], [3, 2, 1, 0], [2, 0, 3, 1]):
        again, _ = roster.current_team_map(bio=_bio_pos([rows[i] for i in order]))
        assert again == first
    assert first["devinneal"] == "NO"
    assert first["ab"] == "SF"          # last_season still wins on a real tiebreak


def test_a_remaining_tie_between_two_skill_players_is_reported():
    """Two fantasy-position players who still collide are resolved by a
    convention, so the report says so rather than hiding it."""
    bio = _bio_pos([
        ("Ryan Griffin", "CHI", 2019, "TE"),
        ("Ryan Griffin", "TB", 2019, "QB"),
    ])
    _, rep = roster.current_team_map(bio=bio)
    amb = rep["ambiguous"]
    assert len(amb) == 1
    assert amb[0]["k"] == "ryangriffin"
    assert amb[0]["teams"] == ["CHI", "TB"]
    assert amb[0]["chose"] in ("CHI", "TB")


def test_position_filter_is_skippable_and_absent_column_is_fine():
    """An empty `positions` restores the old behaviour, and a bio frame with
    no position column (every fixture above, and an older cached frame) must
    still work rather than filtering everything away."""
    bio = _bio_pos([("Justin Jefferson", "CLE", 2026, "LB")])
    m, rep = roster.current_team_map(bio=bio, positions=frozenset())
    assert m["justinjefferson"] == "CLE"
    assert rep["n_bio_dropped_position"] == 0

    bare = _bio([("Kenny Gainwell", "JAX", 2026)])
    m2, rep2 = roster.current_team_map(bio=bare)
    assert m2["kennygainwell"] == "JAC" and rep2["n_bio"] == 1


def test_market_still_wins_over_a_correctly_filtered_bio():
    """The filter must not change the source priority: a real offseason move
    the market knows about still overrides bio."""
    bio = _bio_pos([("Keenan Allen", "LAC", 2026, "WR")])
    mkt = pd.DataFrame({"name": ["Keenan Allen"], "team_abbr": ["IND"]})
    m, rep = roster.current_team_map(bio=bio, market_details=mkt)
    assert m["keenanallen"] == "IND"
    assert rep["n_conflict"] == 1
