"""Tests for market_blend.py -- the join and the blend arithmetic.

The blend is one line of arithmetic sitting on top of a fuzzy name join, and
the join is where it will break. Most of what's here checks that a player who
should have matched did, that a player who didn't match is reported rather
than dropped, and that the two ranks really are on a common scale.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from fantasy_football_draft_model.market_blend import (
    BLEND_W, MARKET_ONLY_FADE, TILT_DAMPING, add_blend_rank, format_report, key, load_market,
    team_key,
)


# ------------------------------------------------------------------ fixtures
def _market_tsv(rows) -> str:
    fd, path = tempfile.mkstemp(suffix=".tsv")
    with os.fdopen(fd, "w") as f:
        for i, (name, pos, team) in enumerate(rows, start=1):
            f.write(f"{name}\t{pos}\t{team}\t{i}\t{i}\t0.0\n")
    return path


def _board(rows) -> pd.DataFrame:
    return pd.DataFrame(
        [{"name": n, "pos": p, "team": t, "vor": v} for n, p, t, v in rows]
    )


# ------------------------------------------------------------------ key()
def test_key_strips_suffix_punctuation_and_accents():
    assert key("Michael Pittman Jr.") == "michaelpittman"
    assert key("Ja'Marr Chase") == "jamarrchase"
    assert key("Amon-Ra St. Brown") == "amonrastbrown"
    assert key("Kenneth Walker III") == "kennethwalker"


def test_key_applies_aliases():
    # The alias table is the one the scored seasons joined on, so a player who joined in
    # the six-season study joins here too.
    assert key("Nathaniel Dell") == key("Tank Dell")
    assert key("Cam Ward") == key("Cameron Ward")


def test_key_is_stable_across_casing_and_spacing():
    assert key("  d.k. METCALF ") == key("DK Metcalf")


# ------------------------------------------------------------------ load_market
def test_load_market_drops_kickers_and_defenses():
    path = _market_tsv([
        ("Bijan Robinson", "RB", "Atlanta Falcons"),
        ("Brandon Aubrey", "K", "Dallas Cowboys"),
        ("Baltimore D/ST", "D/ST", "Baltimore Ravens"),
        ("Puka Nacua", "WR", "Los Angeles Rams"),
    ])
    m = load_market(path)
    assert list(m["name"]) == ["Bijan Robinson", "Puka Nacua"]
    assert list(m.market_rank_pool) == [1, 2]


def test_load_market_rejects_duplicate_players():
    path = _market_tsv([
        ("Josh Allen", "QB", "Buffalo Bills"),
        ("Josh Allen", "QB", "Buffalo Bills"),
    ])
    with pytest.raises(ValueError, match="duplicate"):
        load_market(path)


def test_load_market_orders_by_the_market_column_not_file_order():
    fd, path = tempfile.mkstemp(suffix=".tsv")
    with os.fdopen(fd, "w") as f:
        f.write("Second Guy\tRB\tX\t9.0\t9.0\t0.0\n")
        f.write("First Guy\tRB\tX\t1.0\t1.0\t0.0\n")
    m = load_market(path)
    assert list(m["name"]) == ["First Guy", "Second Guy"]


# ------------------------------------------------------------- blend endpoints
def _simple_case():
    # Board order: A B C D.  Market order: D C B A.  Maximum disagreement.
    board = _board([("A", "RB", "X", 100.0), ("B", "RB", "X", 90.0),
                    ("C", "WR", "X", 80.0), ("D", "WR", "X", 70.0)])
    path = _market_tsv([("D", "WR", "X"), ("C", "WR", "X"),
                        ("B", "RB", "X"), ("A", "RB", "X")])
    return board, load_market(path)


def test_w_of_one_reproduces_board_order():
    board, market = _simple_case()
    out, _ = add_blend_rank(board, market, w=1.0)
    assert list(out["name"]) == ["A", "B", "C", "D"]


def test_w_of_zero_reproduces_market_order():
    board, market = _simple_case()
    out, _ = add_blend_rank(board, market, w=0.0)
    assert list(out["name"]) == ["D", "C", "B", "A"]
    # and the blend moves nobody off the market at w=0
    assert (out["move"] == 0).all()


def test_default_weight_lands_between_the_two():
    board, market = _simple_case()
    out, _ = add_blend_rank(board, market)
    pos = {r["name"]: r.blend_rank for _, r in out.iterrows()}
    # 0.4*board + 0.6*market, so the market's #1 (D) still leads.
    assert pos["D"] < pos["A"]
    assert out.blend_w.eq(BLEND_W).all()


def test_blend_score_is_the_documented_arithmetic():
    board, market = _simple_case()
    out, _ = add_blend_rank(board, market, w=0.4)
    expected = 0.4 * out["board_rank"] + 0.6 * out["market_rank"]
    assert np.allclose(out["blend_score"], expected)


def test_weight_outside_unit_interval_is_rejected():
    board, market = _simple_case()
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="blend weight"):
            add_blend_rank(board, market, w=bad)


# ------------------------------------------------------------- shared universe
def test_ranks_are_recomputed_over_the_intersection():
    # The board carries two extra players the market never ranks. If the
    # board's raw 1..5 ranks leaked through, the shared players' board ranks
    # would not be a clean 1..3.
    board = _board([("A", "RB", "X", 100.0), ("Extra1", "RB", "X", 95.0),
                    ("B", "RB", "X", 90.0), ("Extra2", "WR", "X", 85.0),
                    ("C", "WR", "X", 80.0)])
    path = _market_tsv([("A", "RB", "X"), ("B", "RB", "X"), ("C", "WR", "X")])
    out, rep = add_blend_rank(board, load_market(path))
    assert sorted(out["board_rank"]) == [1.0, 2.0, 3.0]
    assert sorted(out["market_rank"]) == [1.0, 2.0, 3.0]
    assert rep["n_shared"] == 3


def test_board_only_players_are_reported_not_dropped():
    board = _board([("A", "RB", "X", 100.0), ("Sleeper", "RB", "X", 50.0)])
    path = _market_tsv([("A", "RB", "X")])
    out, rep = add_blend_rank(board, load_market(path))
    assert "Sleeper" not in set(out["name"])
    assert list(rep["board_only"]["name"]) == ["Sleeper"]


def test_market_only_players_are_reported_not_dropped():
    board = _board([("A", "RB", "X", 100.0)])
    path = _market_tsv([("A", "RB", "X"), ("MissedLastYear", "RB", "X")])
    out, rep = add_blend_rank(board, load_market(path))
    assert list(rep["market_only"]["name"]) == ["MissedLastYear"]
    assert "MissedLastYear" in format_report(rep)


def test_board_only_is_ordered_by_vor():
    board = _board([("A", "RB", "X", 100.0), ("Low", "RB", "X", 10.0),
                    ("High", "RB", "X", 60.0)])
    path = _market_tsv([("A", "RB", "X")])
    _, rep = add_blend_rank(board, load_market(path))
    assert list(rep["board_only"]["name"]) == ["High", "Low"]


# ------------------------------------------------------------------- tilt/move
def test_tilt_is_positive_when_the_board_is_higher_than_the_market():
    board = _board([("Darling", "RB", "X", 100.0), ("Fader", "WR", "X", 90.0)])
    path = _market_tsv([("Fader", "WR", "X"), ("Darling", "RB", "X")])
    out, _ = add_blend_rank(board, load_market(path))
    tilt = {r["name"]: r.tilt for _, r in out.iterrows()}
    assert tilt["Darling"] > 0      # board 1, market 2
    assert tilt["Fader"] < 0


def test_move_is_zero_when_board_and_market_agree_exactly():
    board = _board([("A", "RB", "X", 100.0), ("B", "RB", "X", 90.0),
                    ("C", "WR", "X", 80.0)])
    path = _market_tsv([("A", "RB", "X"), ("B", "RB", "X"), ("C", "WR", "X")])
    out, _ = add_blend_rank(board, load_market(path))
    assert (out["move"] == 0).all()
    assert (out["tilt"] == 0).all()


# ---------------------------------------------------------------- name joining
def test_join_survives_punctuation_differences_between_sources():
    board = _board([("Michael Pittman Jr.", "WR", "X", 100.0),
                    ("Amon-Ra St. Brown", "WR", "X", 90.0)])
    path = _market_tsv([("Amon Ra St Brown", "WR", "X"),
                        ("Michael Pittman", "WR", "X")])
    out, rep = add_blend_rank(board, load_market(path))
    assert rep["n_shared"] == 2
    assert len(rep["market_only"]) == 0


def test_duplicate_board_rows_keep_the_higher_vor_one():
    board = _board([("A", "RB", "X", 100.0), ("A", "RB", "Y", 5.0),
                    ("B", "RB", "X", 90.0)])
    path = _market_tsv([("A", "RB", "X"), ("B", "RB", "X")])
    out, rep = add_blend_rank(board, load_market(path))
    assert rep["n_shared"] == 2
    assert out.loc[out["name"] == "A", "vor"].iloc[0] == 100.0


# -------------------------------------------------------------------- ordering
def test_blend_rank_is_dense_and_ties_are_broken():
    board = _board([(c, "RB", "X", 100.0 - i) for i, c in enumerate("ABCDEFGH")])
    path = _market_tsv([(c, "RB", "X") for c in "HGFEDCBA"])
    out, _ = add_blend_rank(board, load_market(path))
    assert sorted(out["blend_rank"]) == [float(i) for i in range(1, 9)]
    assert out["blend_rank"].is_monotonic_increasing


def test_gainwell_alias_joins_the_two_spellings():
    # FanDuel's 2026 list says "Kenneth Gainwell"; nflverse says "Kenny".
    # Without the alias he lands in both the market-only and board-only
    # buckets and is silently unblended.
    assert key("Kenneth Gainwell") == key("Kenny Gainwell")


# ============================================================ tilt damping
def _damping_case():
    # Market order A B C D E F. The board agrees except that it loves F (a QB)
    # and slots him third -- a +3 tilt on one player, so the blend has a real
    # move to make and damping has something to shrink.
    board = _board([("A", "RB", "X", 100.0), ("B", "RB", "X", 95.0),
                    ("F", "QB", "X", 90.0), ("C", "WR", "X", 85.0),
                    ("D", "WR", "X", 80.0), ("E", "WR", "X", 75.0)])
    path = _market_tsv([("A", "RB", "X"), ("B", "RB", "X"), ("C", "WR", "X"),
                        ("D", "WR", "X"), ("E", "WR", "X"), ("F", "QB", "X")])
    return board, load_market(path)


def _pull(d, n, col):
    return float(d.loc[d["name"] == n, col].iloc[0])


def test_damping_pulls_that_position_back_toward_its_market_rank():
    board, market = _damping_case()
    full, _ = add_blend_rank(board, market, damping={})
    damped, _ = add_blend_rank(board, market, damping={"QB": 0.5})
    mkt = _pull(full, "F", "market_rank")
    assert abs(_pull(damped, "F", "blend_score") - mkt) < \
           abs(_pull(full, "F", "blend_score") - mkt)


def test_damping_touches_only_the_named_position():
    board, market = _damping_case()

    full = add_blend_rank(board, market, damping={})[0]
    damped = add_blend_rank(board, market, damping={"QB": 0.5})[0]
    for name in ["A", "B", "C", "D", "E"]:
        assert _pull(damped, name, "blend_w") == BLEND_W
        assert _pull(damped, name, "blend_score") == _pull(full, name, "blend_score")
    assert _pull(damped, "F", "blend_w") == pytest.approx(BLEND_W * 0.5)


def test_damping_never_pushes_a_player_further_from_the_market():
    board, market = _damping_case()
    full = add_blend_rank(board, market, damping={})[0]
    for lam in [0.0, 0.25, 0.5, 0.75, 1.0]:
        d = add_blend_rank(board, market, damping={"QB": lam})[0]
        mkt = _pull(d, "F", "market_rank")
        assert abs(_pull(d, "F", "blend_score") - mkt) <= \
               abs(_pull(full, "F", "blend_score") - mkt) + 1e-9


def test_damping_of_zero_pins_that_position_to_its_market_rank():
    board, market = _damping_case()
    out, _ = add_blend_rank(board, market, damping={"QB": 0.0})
    row = out[out["name"] == "F"].iloc[0]
    assert row.blend_score == row.market_rank


def test_damping_of_one_is_identical_to_no_damping():
    board, market = _damping_case()
    a, _ = add_blend_rank(board, market, damping={"QB": 1.0})
    b, _ = add_blend_rank(board, market, damping={})
    assert list(a["name"]) == list(b["name"])
    assert np.allclose(a["blend_score"], b["blend_score"])


def test_blend_w_column_records_the_effective_weight_per_player():
    board, market = _damping_case()
    out, _ = add_blend_rank(board, market, damping={"QB": 0.5})
    w = {r["name"]: r.blend_w for _, r in out.iterrows()}
    assert w["F"] == pytest.approx(BLEND_W * 0.5)
    assert w["C"] == pytest.approx(BLEND_W)


def test_damping_outside_unit_interval_is_rejected():
    board, market = _damping_case()
    with pytest.raises(ValueError, match="damping for QB"):
        add_blend_rank(board, market, damping={"QB": 1.4})


def test_shipped_default_damps_qb_and_nothing_else():
    assert set(TILT_DAMPING) == {"QB"}
    assert 0.0 < TILT_DAMPING["QB"] < 1.0


# ================================================ market-only carry and fade
def _carry_case(n_board=6):
    board = _board([(c, "RB", "X", 100.0 - i) for i, c in enumerate("ABCDEF"[:n_board])])
    # "Hurt" sits third in the market and the board cannot project him.
    path = _market_tsv([("A", "RB", "X"), ("B", "RB", "X"), ("Hurt", "RB", "X"),
                        ("C", "RB", "X"), ("D", "RB", "X"), ("E", "RB", "X"),
                        ("F", "RB", "X")])
    return board, load_market(path)


def test_market_only_player_is_carried_onto_the_board():
    board, market = _carry_case()
    out, rep = add_blend_rank(board, market, fade={})
    assert "Hurt" in set(out["name"])
    assert rep["n_carried"] == 1
    row = out[out["name"] == "Hurt"].iloc[0]
    assert row.source == "market-only"
    assert pd.isna(row.board_rank)
    assert pd.isna(row.tilt)          # no board opinion means no tilt


def test_carrying_can_be_switched_off():
    board, market = _carry_case()
    out, rep = add_blend_rank(board, market, carry_market_only=False)
    assert "Hurt" not in set(out["name"])
    assert rep["n_carried"] == 0
    assert list(rep["market_only"]["name"]) == ["Hurt"]


def test_the_fade_pushes_a_carried_player_down_the_board():
    board, market = _carry_case()
    unfaded, _ = add_blend_rank(board, market, fade={})
    faded, _ = add_blend_rank(board, market, fade={"RB": 3})
    pos = lambda d: float(d.loc[d["name"] == "Hurt", "blend_rank"].iloc[0])
    assert pos(faded) > pos(unfaded)


def test_fade_of_zero_for_a_position_leaves_it_where_the_market_had_it():
    board, market = _carry_case()
    a, _ = add_blend_rank(board, market, fade={"RB": 0})
    b, _ = add_blend_rank(board, market, fade={})
    assert list(a["name"]) == list(b["name"])


def test_qb_is_exempt_from_the_shipped_fade():
    # The market underprices blind-spot QBs -- they are mostly backups, not
    # injured starters -- so fading them is measured to lose rho.
    assert MARKET_ONLY_FADE["QB"] == 0
    assert all(MARKET_ONLY_FADE[p] > 0 for p in ["RB", "WR", "TE"])


def test_carried_players_do_not_disturb_the_blended_players_order():
    board, market = _carry_case()
    with_carry, _ = add_blend_rank(board, market)
    without, _ = add_blend_rank(board, market, carry_market_only=False)
    order = lambda d: list(d[d.source == "blend"]["name"]) if "source" in d else list(d["name"])
    assert order(with_carry) == order(without)


def test_blend_rank_stays_dense_with_carried_players_present():
    board, market = _carry_case()
    out, _ = add_blend_rank(board, market)
    assert sorted(out["blend_rank"]) == [float(i) for i in range(1, len(out) + 1)]


def test_carried_player_rank_is_rescaled_onto_the_board_scale():
    # Market has 7 players, board shares 6. A market rank of 3/7 should land
    # near 3/7 of the way down a 6-slot board, not at raw rank 3.
    board, market = _carry_case()
    out, _ = add_blend_rank(board, market, fade={})
    row = out[out["name"] == "Hurt"].iloc[0]
    assert row.market_rank == pytest.approx(3 / 7 * 6)


def test_report_records_the_settings_actually_used():
    board, market = _carry_case()
    _, rep = add_blend_rank(board, market, w=0.3, damping={"QB": 0.25},
                            fade={"RB": 12})
    assert rep["w"] == 0.3
    assert rep["damping"] == {"QB": 0.25}
    assert rep["fade"] == {"RB": 12}
    txt = format_report(rep)
    assert "QB x0.25" in txt and "Hurt" in txt


# ================================================================ team keys
def test_team_key_normalizes_abbreviations_and_full_names():
    assert team_key("JAX") == team_key("JAC") == "JAC"
    assert team_key("Jacksonville Jaguars") == "JAC"
    assert team_key("SFO") == team_key("San Francisco 49ers") == "SF"
    assert team_key("LA") == team_key("Los Angeles Rams") == "LAR"
    assert team_key(None) == "" and team_key(float("nan")) == ""


def test_changed_team_is_false_on_a_spelling_difference_only():
    # nflverse says JAX, the ranking site says Jacksonville Jaguars. Same team.
    board = _board([("A", "RB", "JAX", 100.0)])
    path = _market_tsv([("A", "RB", "Jacksonville Jaguars")])
    out, _ = add_blend_rank(board, load_market(path))
    assert not out.changed_team.iloc[0]
    assert out.market_team.iloc[0] == "JAC"


def test_changed_team_is_true_on_a_real_move():
    # The board's team is where he played LAST season, so this flag doubles as
    # a warning that the projection used the wrong offense's context.
    board = _board([("A", "RB", "PIT", 100.0)])
    path = _market_tsv([("A", "RB", "Tampa Bay Buccaneers")])
    out, _ = add_blend_rank(board, load_market(path))
    assert out.changed_team.iloc[0]
    assert out.team.iloc[0] == "PIT" and out.market_team.iloc[0] == "TB"


def test_carried_players_are_never_flagged_as_having_changed_team():
    board = _board([("A", "RB", "X", 100.0)])
    path = _market_tsv([("A", "RB", "X"), ("Hurt", "RB", "Denver Broncos")])
    out, _ = add_blend_rank(board, load_market(path))
    row = out[out["name"] == "Hurt"].iloc[0]
    assert not row.changed_team     # no board team to disagree with
    assert row.market_team == "DEN"


# ---------------------------------------------------------------------------
# Team columns after roster.apply_current_teams started relabelling the board.
# `changed_team` used to be derived HERE from board-vs-market; the board now
# sets it from its own prev_team, and this module cross-checks instead.

def _team_board():
    return pd.DataFrame({
        "name": ["A B", "C D", "E F"], "pos": ["RB", "WR", "QB"],
        "team": ["JAX", "PHI", "KAN"], "vor": [10.0, 5.0, 1.0],
    })


def _team_market(extra=()):
    rows = [("A B", "RB", "New Orleans Saints"),
            ("C D", "WR", "Philadelphia Eagles"),
            ("E F", "QB", "Kansas City Chiefs")] + list(extra)
    return load_market(_market_tsv(rows))


def test_board_without_prev_team_still_blends():
    """An older board CSV has no prev_team column. It must not crash, and
    changed_team falls back to the board-vs-market comparison it always was."""
    out, rep = add_blend_rank(_team_board(), _team_market())
    row = out[out.name == "A B"].iloc[0]
    assert row["prev_team"] == "JAC"
    assert bool(row["changed_team"]) is True
    assert rep["n_changed_team"] == 1


def test_board_with_prev_team_keeps_the_boards_own_flag():
    b = _team_board().assign(team=["NO", "PHI", "KC"],
                             prev_team=["JAC", "PHI", "KC"],
                             changed_team=[True, False, False])
    out, rep = add_blend_rank(b, _team_market())
    row = out[out.name == "A B"].iloc[0]
    assert row["team"] == "NO" and row["prev_team"] == "JAC"
    assert bool(row["changed_team"]) is True
    assert rep["n_changed_team"] == 1


def test_agreeing_sources_raise_no_conflict():
    b = _team_board().assign(team=["NO", "PHI", "KC"],
                             prev_team=["JAC", "PHI", "KC"],
                             changed_team=[True, False, False])
    out, rep = add_blend_rank(b, _team_market())
    assert not out["team_source_conflict"].any()
    assert len(rep["team_conflicts"]) == 0
    assert "disagree on the team" not in format_report(rep)


def test_disagreeing_sources_are_reported_not_silently_resolved():
    b = _team_board().assign(team=["DEN", "PHI", "KC"],      # board says DEN
                             prev_team=["JAC", "PHI", "KC"],
                             changed_team=[True, False, False])
    out, rep = add_blend_rank(b, _team_market())             # market says NO
    assert out.loc[out.name == "A B", "team_source_conflict"].iloc[0]
    assert len(rep["team_conflicts"]) == 1
    assert "disagree on the team" in format_report(rep)


def test_spelling_differences_are_not_conflicts():
    b = _team_board().assign(team=["NOR", "PHI", "KAN"],     # nflverse spelling
                             prev_team=["JAC", "PHI", "KC"],
                             changed_team=[True, False, False])
    out, _ = add_blend_rank(b, _team_market())               # full names
    assert not out["team_source_conflict"].any()


def test_market_only_players_carry_no_team_history():
    board = _team_board()
    market = _team_market(extra=[("G H", "RB", "Chicago Bears")])
    out, _ = add_blend_rank(board, market)
    row = out[out.name == "G H"].iloc[0]
    assert row["source"] == "market-only"
    assert pd.isna(row["prev_team"])
    assert bool(row["changed_team"]) is False
    assert bool(row["team_source_conflict"]) is False


# ------------------------------------------------------- tiers on the blend
def _tierable_board(n=30, seed=3):
    """A board with everything valuation.tier_board needs, spread over a
    realistic convex VOR curve."""
    rng = np.random.default_rng(seed)
    vor = np.sort(rng.uniform(-60.0, 150.0, size=n))[::-1]
    return pd.DataFrame({
        "name": [f"Player {chr(65 + i // 26)}{chr(97 + i % 26)}" for i in range(n)],
        "pos": "RB",
        "team": "X",
        "vor": vor.round(1),
        "proj_games": 14.0,
        "tier": 0,          # whatever VOR-order tiering left here
    })


def test_blended_board_tiers_descend_in_blend_order():
    """THE BUG. `tier` arrives computed in the board's VOR order, and this
    board is not in that order -- the blend moves players tens of slots. On
    the 2026 board the carried-through column ran backwards across 42% of
    consecutive pairs (QB read T2, T1, T4, T3, T5, T9). Reading down the
    blended board, tiers must never go up."""
    board = _tierable_board()
    # Market in the exact reverse of the board: maximum disagreement.
    market = load_market(_market_tsv([(n, "RB", "X") for n in reversed(board["name"].tolist())]))
    out, _ = add_blend_rank(board, market)

    tiers = out["tier"].to_numpy()
    assert (np.diff(tiers) >= 0).all(), f"tiers go backwards: {tiers.tolist()}"
    assert tiers.min() >= 1, "every player on the board you draft from needs a tier"


def test_blend_retiering_does_not_just_copy_the_vor_tiers():
    """A guard against the fix silently regressing to a passthrough. The
    market here agrees with the board about the broad shape but reorders one
    stretch of it, which is what a real market does -- so the blended board
    keeps real tier structure, and that structure is not the one that came
    in on the VOR board."""
    from fantasy_football_draft_model import valuation
    board = _tierable_board()
    names = board["name"].tolist()
    reordered = names[:8] + names[8:16][::-1] + names[16:]
    market = load_market(_market_tsv([(n, "RB", "X") for n in reordered]))
    out, _ = add_blend_rank(board, market)

    assert out["tier"].nunique() > 2, "a convex board should keep several tiers"
    vor_order_tiers = valuation.tier_board(
        board.sort_values("vor", ascending=False).reset_index(drop=True))
    by_name = dict(zip(board.sort_values("vor", ascending=False)["name"], vor_order_tiers))
    assert any(out.loc[i, "tier"] != by_name[out.loc[i, "name"]] for i in out.index), (
        "blended tiers are identical to the VOR-order tiers -- re-tiering is a no-op")


def test_a_board_with_no_projections_is_still_blendable():
    """The blend has to keep working on a bare name/pos/team/vor frame --
    that is what most of this file's fixtures are, and what an older board
    CSV on disk looks like. Re-tiering is skipped, not attempted."""
    board, market = _simple_case()
    out, _ = add_blend_rank(board, market)
    assert len(out) == 4
    assert "proj_games" not in out.columns


def test_market_only_player_gets_the_tier_of_the_slot_above_him():
    """He has no VOR, so the board has no opinion on him; he takes the tier
    of the last player ahead of him it could evaluate rather than becoming a
    tier of his own."""
    board = _tierable_board(n=20)
    names = board["name"].tolist()
    market = load_market(_market_tsv(
        [(n, "RB", "X") for n in names[:10]] + [("Ghost Player", "RB", "X")]
        + [(n, "RB", "X") for n in names[10:]]))
    out, _ = add_blend_rank(board, market)
    ghost = out.index[out["name"] == "Ghost Player"][0]
    assert out.loc[ghost, "source"] == "market-only"
    assert ghost > 0
    assert out.loc[ghost, "tier"] == out.loc[ghost - 1, "tier"]


# ================================================ ESPN's spellings and "FA"
def test_espn_washington_abbreviation_normalizes_to_the_board_spelling():
    """ESPN prints WSH, nflverse prints WAS. Without the TEAM_NORM entry
    every Washington player looks like a team change and a source conflict."""
    assert team_key("WSH") == team_key("WAS") == "WAS"
    assert team_key("Washington Commanders") == "WAS"

    board = _board([("A", "WR", "WAS", 100.0)])
    out, _ = add_blend_rank(board, load_market(_market_tsv([("A", "WR", "WSH")])))
    assert not out.changed_team.iloc[0]
    assert not out.team_source_conflict.iloc[0]


def test_free_agent_placeholder_is_not_a_team():
    """ESPN carries unsigned players as "FA". That is the absence of an
    opinion, not a franchise, and must normalize the same way a blank does."""
    assert team_key("FA") == "" == team_key(None)
    assert team_key("f/a") == "" and team_key("N/A") == ""


def test_a_market_with_no_team_opinion_raises_no_alarm():
    """A source that leaves the team blank -- or prints FA -- must not be
    scored as disagreeing with the board. 17 of the 2026 ESPN skill players
    are FA; flagging them would bury the two real conflicts in noise."""
    board = _board([("A", "RB", "PIT", 100.0), ("B", "RB", "PIT", 90.0)])
    path = _market_tsv([("A", "RB", "FA"), ("B", "RB", "")])
    out, _ = add_blend_rank(board, load_market(path))
    assert (out.market_team == "").all()
    assert not out.team_source_conflict.any()
    assert not out.changed_team.any()


def test_a_real_move_still_flags_when_other_rows_are_free_agents():
    """The FA exemption must not switch the alarm off for everyone else."""
    board = _board([("A", "RB", "PIT", 100.0), ("B", "RB", "CLE", 90.0)])
    path = _market_tsv([("A", "RB", "FA"), ("B", "RB", "DET")])
    out, _ = add_blend_rank(board, load_market(path))
    by = out.set_index("name")
    assert not by.loc["A", "team_source_conflict"]
    assert by.loc["B", "team_source_conflict"]
