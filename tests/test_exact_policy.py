"""The closed-form continuation, against cases where the answer is known.

Most of these do not compare against the rollout. Agreement with a Monte Carlo
estimate is a weak test -- it passes for anything within sampling noise of
right, which is a wide target. Where the answer can be written down by hand,
these check the number itself; the rollout comparison is kept for the one thing
hand-calculation cannot cover, which is a real board.
"""
from __future__ import annotations

import numpy as np
import pytest

from fantasy_football_draft_model.draft_mdp import (
    AvailabilityModel, DraftMDP, rules_from_starters, survival_prob,
)
from fantasy_football_draft_model.exact_policy import (
    StateGraph, continuation_value, recommend_exact, survival_table,
)

POS = ("QB", "RB", "WR", "TE")
STARTERS = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1}


def rules():
    return rules_from_starters(STARTERS, positions=POS)


# --- the state graph -------------------------------------------------------

def test_state_graph_only_reaches_states_the_roster_allows():
    """A position stops absorbing picks once its dedicated slots and FLEX are
    full, which is what keeps the state space small enough to enumerate."""
    g = StateGraph([0, 0, 0, 0], rules(), n_picks=6)
    for s in g.states:
        counts = dict(zip(POS, s))
        assert counts["QB"] <= 1, "QB has one slot and is not FLEX-eligible"
        # RB: 2 dedicated + at most the single FLEX
        assert counts["RB"] <= 3 and counts["WR"] <= 3 and counts["TE"] <= 2
        assert sum(s) <= 6


def test_state_graph_successors_are_consistent_with_its_own_states():
    g = StateGraph([0, 0, 0, 0], rules(), n_picks=6)
    for si, s in enumerate(g.states):
        for p in range(len(POS)):
            if not g.legal[si, p]:
                assert g.succ[si, p] == -1
                continue
            t = list(s)
            t[p] += 1
            assert g.states[g.succ[si, p]] == tuple(t)
            assert g.spent[g.succ[si, p]] == g.spent[si] + 1


def test_states_with_no_picks_left_are_absorbing():
    g = StateGraph([0, 0, 0, 0], rules(), n_picks=2)
    done = np.flatnonzero(g.spent >= 2)
    assert len(done)
    assert not g.legal[done].any()


# --- the continuation, by hand ---------------------------------------------

def test_one_pick_one_player_is_just_his_value_times_his_survival():
    r = rules()
    vor = np.array([100.0])
    pidx = np.array([1])                       # RB
    surv = np.array([[0.4]])
    got = continuation_value(vor, pidx, surv, [0, 0, 0, 0], r)
    assert got == pytest.approx(40.0)


def test_a_player_at_a_full_position_is_skipped_entirely():
    """The QB slot is taken, so the best QB on the board contributes nothing
    and the pick falls through to the running back behind him."""
    r = rules()
    vor = np.array([500.0, 10.0])
    pidx = np.array([0, 1])                    # QB then RB
    surv = np.array([[1.0, 1.0]])
    got = continuation_value(vor, pidx, surv, [1, 0, 0, 0], r)
    assert got == pytest.approx(10.0)


def test_second_pick_goes_to_the_second_man_only_if_the_first_was_taken():
    """Two picks, two backs. Pick 1 takes A if he lasts, else B. Pick 2 takes
    whoever is left. Written out: A contributes a*va at pick 1; B contributes
    b1*vb when A survived to pick 1 (B is then the pick-2 man, so he needs to
    last to pick 2), and b0*vb when A did not."""
    r = rules()
    va, vb = 100.0, 60.0
    a1, a2 = 0.5, 0.2                          # A survives to pick 1 / pick 2
    b1, b2 = 0.9, 0.7
    vor = np.array([va, vb])
    pidx = np.array([1, 1])                    # both RB, two dedicated slots
    surv = np.array([[a1, b1], [a2, b2]])
    got = continuation_value(vor, pidx, surv, [0, 0, 0, 0], r)
    want = va * a1 + vb * (a1 * b2 + (1 - a1) * b1)
    assert got == pytest.approx(want)


def test_certain_survival_and_open_slots_is_just_the_top_of_the_board():
    r = rules()
    vor = np.array([90.0, 80.0, 70.0, 60.0])
    pidx = np.array([1, 2, 1, 2])
    surv = np.ones((3, 4))
    got = continuation_value(vor, pidx, surv, [0, 0, 0, 0], r)
    assert got == pytest.approx(90.0 + 80.0 + 70.0)


def test_nobody_survives_is_worth_nothing():
    r = rules()
    got = continuation_value(np.array([90.0, 80.0]), np.array([1, 2]),
                             np.zeros((2, 2)), [0, 0, 0, 0], r)
    assert got == 0.0


def test_the_horizon_caps_what_can_be_taken():
    """Three picks of horizon cannot collect four players however deep the
    board is -- the bug this pins let a shortened horizon look like a full
    roster."""
    r = rules()
    vor = np.array([50.0] * 8)
    pidx = np.array([1, 2, 1, 2, 1, 2, 3, 3])
    for n_picks in (1, 2, 3):
        surv = np.ones((n_picks, 8))
        got = continuation_value(vor, pidx, surv, [0, 0, 0, 0], r)
        assert got == pytest.approx(50.0 * n_picks)


def test_early_stop_does_not_change_the_answer():
    """The walk abandons a board once no probability mass can still spend a
    pick. That is an optimization and must be invisible."""
    rng = np.random.default_rng(0)
    r = rules()
    vor = np.sort(rng.uniform(0, 200, 300))[::-1]
    pidx = rng.integers(0, 4, 300)
    surv = np.sort(rng.uniform(0, 1, (4, 300)), axis=0)[::-1]
    loose = continuation_value(vor, pidx, surv, [0, 0, 0, 0], r, tol=1e-12)
    tight = continuation_value(vor, pidx, surv, [0, 0, 0, 0], r, tol=0.0)
    assert loose == pytest.approx(tight, rel=1e-12, abs=1e-9)


# --- the recommendation ----------------------------------------------------

def _mdp(n=40, seed=0, my_picks=None):
    rng = np.random.default_rng(seed)
    names = [f"p{i}" for i in range(n)]
    positions = [POS[i % 4] for i in range(n)]
    vor = np.sort(rng.uniform(0, 200, n))[::-1]
    players = {nm: {"pos": p, "vor": float(v)} for nm, p, v in zip(names, positions, vor)}
    avail = AvailabilityModel(
        expected_pick=dict(zip(names, rng.uniform(1, 160, n))),
        sigma=dict(zip(names, rng.uniform(4, 25, n))), is_real_adp=True)
    return DraftMDP(players=players, availability=avail, rules=rules(), my_picks=my_picks)


def test_recommendation_is_deterministic():
    """The whole reason for the closed form: a tool a person consults twice
    must not answer differently the second time."""
    mdp = _mdp()
    a = recommend_exact(mdp, set(), {p: 0 for p in POS}, [5, 20, 29, 44])
    b = recommend_exact(mdp, set(), {p: 0 for p in POS}, [5, 20, 29, 44])
    assert [(r.player_id, r.total_value) for r in a] == [(r.player_id, r.total_value) for r in b]


def test_no_standard_error_is_reported_because_nothing_is_estimated():
    mdp = _mdp()
    rows = recommend_exact(mdp, set(), {p: 0 for p in POS}, [5, 20, 29])
    assert rows and all(r.std_error == 0.0 for r in rows)


def test_the_immediate_reward_is_the_realized_best_available():
    """The board is observed at the pick being made, so the current reward is
    a fact and not an expectation. Conflating the two is how a draft optimizer
    quietly becomes a greedy one with extra steps."""
    mdp = _mdp()
    rows = recommend_exact(mdp, set(), {p: 0 for p in POS}, [5, 20, 29])
    ids, vor, pidx, _, _ = mdp._board(set())
    for r in rows:
        best = max(float(v) for v, i in zip(vor, pidx)
                   if mdp.rules.positions[i] == r.position)
        assert r.immediate_vor == pytest.approx(best)


def test_the_last_pick_of_the_horizon_is_exactly_greedy():
    mdp = _mdp()
    rows = recommend_exact(mdp, set(), {p: 0 for p in POS}, [100])
    assert rows
    assert all(r.continuation_value == 0.0 for r in rows)
    assert rows[0].total_value == max(r.immediate_vor for r in rows)


def test_regret_is_measured_against_the_top_action():
    mdp = _mdp()
    rows = recommend_exact(mdp, set(), {p: 0 for p in POS}, [5, 20, 29])
    assert rows[0].regret == 0.0
    assert all(r.regret <= 0 for r in rows)
    assert rows == sorted(rows, key=lambda r: -r.total_value)


def test_a_full_starting_lineup_has_no_legal_action():
    mdp = _mdp()
    full = {"QB": 1, "RB": 3, "WR": 2, "TE": 1}      # 2 RB + FLEX
    assert recommend_exact(mdp, set(), full, [5, 20]) == []


def test_my_own_picks_come_off_the_field_axis():
    """At a turn the field makes no pick between my two, so nothing can be
    taken and the continuation must not charge me for the wait."""
    picks = [24, 25, 48, 49]
    mdp = _mdp(my_picks=picks)
    surv = survival_table(np.array([30.0]), np.array([8.0]),
                          [_f(25, picks)], _f(24, picks))
    assert surv[0, 0] == pytest.approx(1.0)


def _f(pick, my_picks):
    from fantasy_football_draft_model.draft_mdp import field_pick_index
    return field_pick_index(float(pick), my_picks)


def test_survival_table_is_the_kernel_and_not_a_second_copy_of_it():
    mu = np.array([10.0, 50.0, 120.0])
    sd = np.array([5.0, 12.0, 30.0])
    table = survival_table(mu, sd, [40.0, 70.0], 20.0)
    for j, t in enumerate([40.0, 70.0]):
        np.testing.assert_allclose(table[j], survival_prob(mu, sd, t, 20.0))


def test_it_agrees_with_the_rollout_it_replaces():
    """The one comparison against the simulation. Loose on purpose -- the
    rollout is the estimate here, and it is the thing being checked."""
    mdp = _mdp(n=60, seed=3)
    counts = {p: 0 for p in POS}
    picks = [5, 20, 29, 44, 53]
    exact = {r.position: r.total_value for r in recommend_exact(mdp, set(), counts, picks)}
    mc = {r.position: r.total_value for r in mdp.recommend(set(), counts, picks)}
    assert set(exact) == set(mc)
    for p in exact:
        assert exact[p] == pytest.approx(mc[p], abs=8.0), p


# --- the tabulated CDF -----------------------------------------------------

def test_the_table_reproduces_scipy_to_the_error_it_claims():
    from scipy.special import log_ndtr
    from fantasy_football_draft_model import logphi_table
    t = logphi_table.build(z_min=-60.0)
    z = np.linspace(-59.9, 9.9, 20001)
    err = np.abs(logphi_table.lookup(t, z) - log_ndtr(z)).max()
    assert err < 2e-5, err
    # stated as a probability, which is how the page uses it
    assert np.expm1(2 * err) < 1e-4


def test_required_z_min_covers_the_board_it_was_sized_from():
    """The floor is data-driven because a fixed one is unsafe: two z values
    below a shared floor clamp to the same number, their ratio comes out at 1,
    and a player who should have gone forty picks ago reads as certain to
    last. This pins the sizing, not the constant."""
    from fantasy_football_draft_model import logphi_table
    mu = np.array([1.0, 40.0, 200.0])
    sd = np.array([2.0, 9.0, 25.0])
    z0 = logphi_table.required_z_min(mu, sd, max_pick=320)
    n_below, lowest = logphi_table.pairs_below_floor(mu, sd, z0, max_pick=320)
    assert n_below == 0
    assert z0 < lowest


def test_a_too_shallow_floor_is_reported_rather_than_tolerated():
    from fantasy_football_draft_model import logphi_table
    mu = np.array([1.0])
    sd = np.array([2.0])
    n_below, _ = logphi_table.pairs_below_floor(mu, sd, z_min=-10.0, max_pick=320)
    assert n_below > 0
