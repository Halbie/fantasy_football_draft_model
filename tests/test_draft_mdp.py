"""
test_draft_mdp.py — tests for the MDP draft policy.

The tests here are organized around the claims draft_mdp.py actually makes,
because a decision layer is easy to write and hard to know is right: it
produces a plausible-looking answer whether or not the value model behind it
is sound. Every section below exists because some version of this module was
wrong in exactly that way and looked fine.

  1. Roster rules       -- the state space matches the draft's real slot rules
  2. Availability       -- conditional survival is a proper conditional
  3. expected_kth_best  -- the closed form is EXACT, vs. brute-force enumeration
  4. Independence cost  -- how far the independence assumption actually is off
  5. Policy correctness -- the rollout DOMINATES greedy (the whole point)
  6. Plumbing           -- the harness wires the policy in without cheating
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from fantasy_football_draft_model import draft_mdp
from fantasy_football_draft_model.draft_mdp import MDP_CFG
from fantasy_football_draft_model.draft_mdp import (
    AvailabilityModel,
    DraftMDP,
    calibrate_sigma_coef,
    claim_slot,
    expected_kth_best,
    greedy_pick,
    monte_carlo_kth_best,
    my_pick_numbers,
    needs_slot,
    field_pick_index,
    market_availability,
    rank_based_availability,
    remaining_starter_picks,
    rules_from_starters,
    saturated_adp_mask,
    slot_usage,
    slots_filled,
    survival_prob,
)

STARTERS = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1}
POSITIONS = ("QB", "RB", "WR", "TE")


def _rules():
    return rules_from_starters(STARTERS, positions=POSITIONS)


# =====================================================================
# 1. Roster rules
# =====================================================================
def test_flex_absorbs_overflow_only_from_flex_eligible_positions():
    counts = {"QB": 1, "RB": 2, "WR": 2, "TE": 1}
    dedicated, flex_used = slot_usage(counts, STARTERS)
    assert flex_used == 0
    assert dedicated == {"QB": 1, "RB": 2, "WR": 2, "TE": 1}

    # A third RB has no dedicated slot left, so he takes the FLEX.
    counts["RB"] = 3
    _, flex_used = slot_usage(counts, STARTERS)
    assert flex_used == 1
    # ...and now nothing else fits anywhere.
    for pos in POSITIONS:
        assert not needs_slot(counts, STARTERS, pos)


def test_second_qb_is_never_legal_because_qb_cannot_take_flex():
    """QB is not FLEX-eligible, so once the QB slot is full a second QB has
    nowhere to go -- even while a FLEX slot sits open. Worth pinning down:
    the natural way to write the slot bookkeeping (increment a FLEX counter
    on any overflow) quietly gets this wrong."""
    counts = {"QB": 1}
    assert not needs_slot(counts, STARTERS, "QB")
    assert needs_slot(counts, STARTERS, "RB")


def test_horizon_is_exactly_the_starting_lineup():
    r = _rules()
    assert r.rounds == sum(STARTERS.values()) == 7


def test_vector_spec_agrees_with_scalar_needs_slot():
    """The rollout evaluates roster legality as array logic and the rest of
    the module uses `needs_slot`. If those two ever disagree the policy
    optimizes a different draft than the one being simulated, so check them
    against each other over every reachable roster."""
    r = _rules()
    starters_vec, flex_mask, flex_cap = r.vector_spec()
    for combo in itertools.product(range(4), repeat=len(POSITIONS)):
        counts = dict(zip(POSITIONS, combo))
        arr = np.array(combo)
        over = np.maximum(arr - starters_vec, 0)
        flex_used = int((over * flex_mask).sum())
        for i, pos in enumerate(POSITIONS):
            vector_says = bool(
                (arr[i] < starters_vec[i]) or (flex_mask[i] and flex_used < flex_cap)
            )
            assert vector_says == needs_slot(counts, STARTERS, pos), (counts, pos)


# =====================================================================
# 2. Availability model
# =====================================================================
def test_survival_is_monotone_decreasing_in_pick_number():
    mu = np.array([10.0, 40.0]),
    mu = np.array([10.0, 40.0])
    sd = np.array([5.0, 8.0])
    prev = survival_prob(mu, sd, 1)
    for t in range(2, 80):
        cur = survival_prob(mu, sd, t)
        assert np.all(cur <= prev + 1e-12)
        prev = cur


def test_conditioning_rescues_a_player_who_has_slid_past_his_adp():
    """The bug this guards against cost the policy ~40 VOR per roster.

    A player with ADP 3 who is somehow still available at pick 30 has an
    unconditional survival probability of essentially zero at every future
    pick -- so an unconditional model says his position is worth nothing
    going forward and the policy grabs it immediately. Conditioned on the
    board actually observed, he has a real chance of lasting a few more
    picks."""
    mu, sd = np.array([3.0]), np.array([4.0])
    uncond = survival_prob(mu, sd, 33)[0]
    cond = survival_prob(mu, sd, 33, given_available_at=30)[0]
    assert uncond < 1e-6            # unconditionally he should be long gone
    assert cond > 100 * uncond      # conditionally, far from hopeless
    assert 0.0 <= cond <= 1.0


def test_conditional_survival_is_one_at_the_conditioning_pick():
    mu, sd = np.array([3.0, 50.0, 200.0]), np.array([4.0, 9.0, 20.0])
    got = survival_prob(mu, sd, 30, given_available_at=30)
    assert np.allclose(got, 1.0)


def test_conditional_survival_matches_the_definition_where_it_is_computable():
    """P(D>=t' | D>=t0) == P(D>=t')/P(D>=t0), checked in a range where both
    terms are large enough to divide directly without the log-space
    machinery -- so this tests the identity, not the implementation's own
    numerics."""
    mu, sd = np.array([60.0]), np.array([10.0])
    direct = survival_prob(mu, sd, 62)[0] / survival_prob(mu, sd, 55)[0]
    assert survival_prob(mu, sd, 62, given_available_at=55)[0] == pytest.approx(direct, rel=1e-9)


def test_calibrate_sigma_recovers_a_known_dispersion():
    rng = np.random.default_rng(0)
    true_c = 2.5
    ranks = np.arange(1, 400, dtype=float)
    adp_rank = {i: float(r) for i, r in enumerate(ranks)}
    realized = {
        i: float(r + rng.normal(0.0, true_c * np.sqrt(r))) for i, r in enumerate(ranks)
    }
    assert calibrate_sigma_coef(adp_rank, realized) == pytest.approx(true_c, rel=0.12)


def test_calibrate_sigma_is_floored_against_a_degenerate_sample():
    """Zero observed slippage means "my simulated field was deterministic",
    not "drafts have no uncertainty". The floor is what stops that becoming
    a kernel with perfect foresight."""
    adp_rank = {i: float(i + 1) for i in range(50)}
    assert calibrate_sigma_coef(adp_rank, dict(adp_rank)) == draft_mdp.MDP_CFG.min_sigma_coef


# =====================================================================
# 3. expected_kth_best -- exactness
# =====================================================================
@pytest.mark.parametrize("k", [1, 2, 3])
def test_expected_kth_best_matches_brute_force_enumeration(k):
    """The closed form claims to be exact, not approximate, so it is checked
    against summing over all 2^n availability outcomes explicitly."""
    rng = np.random.default_rng(11)
    n = 9
    for _ in range(4):
        vor = np.sort(rng.uniform(0.0, 20.0, n))[::-1]
        p = rng.uniform(0.05, 0.95, n)

        total = 0.0
        for bits in itertools.product([0, 1], repeat=n):
            prob = 1.0
            for i, b in enumerate(bits):
                prob *= p[i] if b else (1.0 - p[i])
            available = [i for i, b in enumerate(bits) if b]
            if len(available) >= k:
                total += prob * vor[available[k - 1]]

        assert expected_kth_best(vor, p, k) == pytest.approx(total, abs=1e-9)


def test_exhausted_position_contributes_zero_not_an_error():
    """VOR is measured against replacement, so 'nobody left' is worth 0 by
    construction -- the identity has to close without a special case."""
    assert expected_kth_best(np.array([]), np.array([]), 1) == 0.0
    assert expected_kth_best(np.array([10.0]), np.array([0.0]), 1) == pytest.approx(0.0)
    # Only one player on the board, but I need the 2nd best: also 0.
    assert expected_kth_best(np.array([10.0]), np.array([1.0]), 2) == pytest.approx(0.0)


def test_expected_best_is_bounded_by_the_best_player_on_the_board():
    rng = np.random.default_rng(3)
    vor = np.sort(rng.uniform(0.0, 50.0, 40))[::-1]
    p = rng.uniform(0.0, 1.0, 40)
    assert 0.0 <= expected_kth_best(vor, p, 1) <= vor[0] + 1e-9


# =====================================================================
# 4. What the independence assumption costs
# =====================================================================
def test_independence_assumption_error_is_measured_not_assumed():
    """draft_mdp claims the independence assumption is cheap at realistic
    pool sizes. This measures it rather than repeating the claim: the
    closed form (independent availability) vs. a constrained Monte Carlo
    that removes exactly `picks_before` players.

    The tolerance is deliberately loose -- the two models genuinely differ,
    and the assertion worth making is that the gap is a small fraction of
    the board's scale, not that it is zero. If this ever fails loudly, the
    conclusion is to switch the solver, not to widen the tolerance.
    """
    rng = np.random.default_rng(5)
    n = 60
    vor = np.sort(rng.uniform(0.0, 60.0, n))[::-1]
    picks_before = 20
    # Independent model, matched to the same expected number removed.
    weights = 1.0 / np.arange(1, n + 1, dtype=float)
    p_gone = picks_before * weights / weights.sum()
    surv = np.clip(1.0 - p_gone, 0.0, 1.0)

    closed = expected_kth_best(vor, surv, 1)
    mc = monte_carlo_kth_best(vor, pick_number=picks_before + 1,
                              picks_before=picks_before, n_sims=4000, seed=1)
    assert abs(closed - mc) < 0.15 * vor[0]


# =====================================================================
# 5. Policy correctness -- the claim that matters
# =====================================================================
def test_policy_takes_the_scarce_position_over_the_higher_vor_one():
    """The canonical case greedy gets wrong, with hand-checkable numbers.

    I need one A and one B, picking at #1 and #4. A is deep (10.0 then 9.0);
    B has a cliff (9.5 then 1.0). A1 and B1 are both certain to be gone by
    pick 4; A2 and B2 are certain to survive.

        greedy: takes A1 (10.0 > 9.5), then is left with B2 -> 11.0
        correct: takes B1 (9.5), then A2 still there -> 18.5
    """
    players = {
        "A1": {"pos": "A", "vor": 10.0}, "A2": {"pos": "A", "vor": 9.0},
        "B1": {"pos": "B", "vor": 9.5}, "B2": {"pos": "B", "vor": 1.0},
    }
    availability = AvailabilityModel(
        expected_pick={"A1": 2, "B1": 2, "A2": 99, "B2": 99},
        sigma={k: 0.0 for k in players},
    )
    rules = rules_from_starters({"A": 1, "B": 1}, positions=("A", "B"), flex_eligible=())
    mdp = DraftMDP(players, availability, rules)

    assert greedy_pick(["A1", "B1", "A2", "B2"], set(), {}, {"A": 1, "B": 1}, players) == "A1"
    assert mdp.pick(set(), {}, [1, 4]) == "B1"

    rec = {a.position: a for a in mdp.recommend(set(), {}, [1, 4])}
    assert rec["B"].total_value == pytest.approx(18.5)
    assert rec["A"].total_value == pytest.approx(11.0)
    assert rec["A"].regret == pytest.approx(-7.5)


def test_last_pick_of_the_horizon_is_exactly_greedy():
    """With no continuation left there is nothing to plan for, so the policy
    must collapse to best-available -- and do it exactly, not approximately.
    A simulation-noise-driven answer at the final pick would be strictly
    worse than the trivially correct one."""
    players = {
        "X": {"pos": "A", "vor": 5.0}, "Y": {"pos": "A", "vor": 7.0},
        "Z": {"pos": "B", "vor": 6.0},
    }
    availability = AvailabilityModel(
        expected_pick={k: 99 for k in players}, sigma={k: 5.0 for k in players}
    )
    rules = rules_from_starters({"A": 1}, positions=("A", "B"), flex_eligible=())
    mdp = DraftMDP(players, availability, rules)
    rec = mdp.recommend(set(), {}, [40])
    assert rec[0].player_id == "Y"
    assert rec[0].continuation_value == 0.0
    assert rec[0].std_error == 0.0


def _random_board(seed, n_per_pos=14, horizon_end=60):
    rng = np.random.default_rng(seed)
    players, gone = {}, {}
    for pos in POSITIONS:
        vals = np.sort(rng.uniform(0.0, 50.0, n_per_pos))[::-1]
        for i in range(n_per_pos):
            pid = f"{pos}{i}"
            players[pid] = {"pos": pos, "vor": float(vals[i])}
            gone[pid] = float(rng.integers(1, horizon_end))
    return players, gone


# The simulated draft these two tests are graded in.
#
# A player is visible at my pick `t` iff the FIELD has not reached him yet.
# `gone[p]` is his draft position on an axis with my own picks removed, so
# the threshold is `field_pick_index(t, my_picks)` and not `t`.
#
# This used to be a bare `gone[p] >= t`, and that fiction has a hole in it:
# a player with `gone[p] == t` is offered to me at my pick `t`, and if I take
# someone else he is gone at `t + 1` -- taken by whom? Pick `t` was mine and I
# spent it elsewhere. My own picks were removing players I declined. Real
# drafts do not do that, and the availability kernel no longer thinks they do
# (`draft_mdp.field_pick_index`), so the environment says it too.
#
# THIS MATTERS FOR WHAT THE TWO TESTS BELOW PROVE. One step of policy
# improvement dominates its base policy only when the policy's model of
# availability IS the environment's rule. Measured over these 20 boards, all
# four model x environment combinations:
#
#   environment    policy model    loses   wins   mean edge
#   all picks      raw                 0     12      +9.69   <- matched
#   all picks      corrected           8      9      +2.51
#   field picks    raw                 1     10      +3.90
#   field picks    corrected           0     12      +4.90   <- matched
#
# Both matched pairs are clean and both mismatched pairs lose, which is the
# theorem doing its job. It is also what caught a bug in the correction: a
# first version shifted only the survival TARGET by my picks and left the
# conditioning point alone, which drifts the two ends of the window apart as
# the draft goes on. It lost 1 of 20 in its own matched cell. Mapping both
# ends fixed it. If you change either side of this pair, re-run all four
# cells -- a matched pair that still loses is a real modelling bug, and it is
# the only signal that will tell you.
#
# Note the mean edge falls from +9.69 to +4.90 on the corrected pair. That is
# not a regression: it is the part of the policy's old measured edge that came
# from planning against attrition the field was never going to inflict.
MY_PICKS = [3, 10, 15, 22, 27, 34, 39]


def _visible_at(players, gone, drafted, t):
    """The board the field has left me at my pick `t`."""
    threshold = field_pick_index(t, MY_PICKS)
    return {p: r for p, r in players.items()
            if gone[p] >= threshold and p not in drafted}


def test_rollout_policy_dominates_greedy_on_randomized_boards():
    """The central claim. Rollout is one step of policy improvement over
    greedy, so the improvement theorem says it cannot do worse -- and on
    deterministic boards, where the Q-estimates are exact, "cannot do worse"
    should hold outright rather than on average.

    Deterministic availability is used deliberately: it removes Monte Carlo
    error from the comparison, so a failure here is a modeling bug rather
    than an unlucky sample.
    """
    rules = _rules()
    my_picks = MY_PICKS

    wins = ties = 0
    for seed in range(20):
        players, gone = _random_board(seed)
        availability = AvailabilityModel(expected_pick=gone, sigma={p: 0.0 for p in players})

        def play(policy):
            drafted, counts, total = set(), {}, 0.0
            for j, t in enumerate(my_picks):
                visible = _visible_at(players, gone, drafted, t)
                pid = policy(visible, drafted, counts, my_picks[j:])
                if pid is None:
                    break
                drafted.add(pid)
                total += players[pid]["vor"]
                claim_slot(counts, STARTERS, players[pid]["pos"])
            return total

        def greedy(visible, drafted, counts, remaining):
            order = sorted(visible, key=lambda p: -visible[p]["vor"])
            return greedy_pick(order, set(), counts, STARTERS, visible)

        def rollout(visible, drafted, counts, remaining):
            # my_picks is what takes my own picks off the kernel's axis, and
            # it has to be the same schedule the environment above uses.
            return DraftMDP(visible, availability, rules,
                            my_picks=my_picks).pick(set(), counts, remaining)

        g, r = play(greedy), play(rollout)
        assert r >= g - 1e-9, f"seed {seed}: rollout {r:.2f} < greedy {g:.2f}"
        wins += r > g + 1e-9
        ties += abs(r - g) <= 1e-9

    # Dominance alone would be satisfied by a policy that just copies
    # greedy, so also require that it actually deviates and gains.
    assert wins >= 8, f"rollout only improved on {wins}/20 boards -- suspiciously inert"


def test_rollout_closes_most_of_the_gap_to_the_true_optimum():
    """Rollout is not exact-optimal and this does not pretend otherwise --
    it pins down roughly how much of the greedy-to-optimal gap one
    improvement step recovers, so a future regression that quietly makes
    the policy worse shows up as a number rather than as a vibe.

    The optimum is computed by exhaustive enumeration over every legal
    position ordering, which is only feasible because the horizon is 7
    picks over 4 positions.
    """
    rules = _rules()
    my_picks = MY_PICKS
    gaps_closed = []

    # 24 boards, not 8. At 8 this statistic is noise: the per-board values
    # run 0% to 100% with a standard error around 9%, so the same policy
    # measured 59% on one sample of 8 and 68% on 40. A number quoted as the
    # policy's headline has to be sampled well enough to move only when the
    # policy does -- which is the entire point of pinning it.
    for seed in range(24):
        players, gone = _random_board(seed)
        availability = AvailabilityModel(expected_pick=gone, sigma={p: 0.0 for p in players})

        def play_sequence(seq):
            drafted, counts, total = set(), {}, 0.0
            for j, pos in enumerate(seq):
                if not needs_slot(counts, STARTERS, pos):
                    return None
                # The optimum has to be computed against the SAME
                # environment the policies are graded in, or the gap it
                # defines is measured against a draft nobody played.
                visible = _visible_at(players, gone, drafted, my_picks[j])
                cands = [p for p in visible if visible[p]["pos"] == pos]
                if not cands:
                    return None
                best = max(cands, key=lambda p: players[p]["vor"])
                drafted.add(best)
                total += players[best]["vor"]
                claim_slot(counts, STARTERS, pos)
            return total

        optimum = max(
            v for v in (play_sequence(s) for s in itertools.product(POSITIONS, repeat=rules.rounds))
            if v is not None
        )

        def play(policy):
            drafted, counts, total = set(), {}, 0.0
            for j, t in enumerate(my_picks):
                visible = _visible_at(players, gone, drafted, t)
                pid = policy(visible, counts, my_picks[j:])
                if pid is None:
                    break
                drafted.add(pid)
                total += players[pid]["vor"]
                claim_slot(counts, STARTERS, players[pid]["pos"])
            return total

        greedy_total = play(
            lambda vis, counts, rem: greedy_pick(
                sorted(vis, key=lambda p: -vis[p]["vor"]), set(), counts, STARTERS, vis
            )
        )
        rollout_total = play(
            lambda vis, counts, rem: DraftMDP(
                vis, availability, rules, my_picks=my_picks).pick(set(), counts, rem)
        )
        if optimum - greedy_total > 1e-9:
            gaps_closed.append((rollout_total - greedy_total) / (optimum - greedy_total))

    assert gaps_closed, "no board had a greedy-to-optimum gap to close"
    # Measured 68% over these 24 boards (median 92%, SE 9%), and the same 68%
    # over 40. The threshold is deliberately well below it: this is a floor
    # that catches a policy quietly degrading, not a target to tune against.
    assert np.mean(gaps_closed) > 0.5, (
        f"rollout closed only {np.mean(gaps_closed):.0%} of the greedy-to-optimum gap"
    )


def test_policy_never_drafts_into_an_illegal_roster_slot():
    rules = _rules()
    players, gone = _random_board(99, n_per_pos=20, horizon_end=200)
    availability = AvailabilityModel(
        expected_pick=gone, sigma={p: 3.0 for p in players}
    )
    mdp = DraftMDP(players, availability, rules)
    my_picks = my_pick_numbers(12, 5, rules.rounds)

    drafted, counts = set(), {}
    for j in range(rules.rounds):
        pid = mdp.pick(drafted, counts, my_picks[j:])
        assert pid is not None
        assert needs_slot(counts, STARTERS, players[pid]["pos"])
        drafted.add(pid)
        claim_slot(counts, STARTERS, players[pid]["pos"])

    dedicated, flex_used = slot_usage(counts, STARTERS)
    assert sum(counts.values()) == rules.rounds
    assert flex_used <= STARTERS["FLEX"]
    for pos in POSITIONS:
        assert dedicated[pos] <= STARTERS[pos]


def test_monte_carlo_error_is_reported_and_shrinks_with_more_paths():
    """`std_error` is the only thing standing between the improvement
    theorem's exact-Q assumption and what the policy actually computes, so
    it needs to be real rather than decorative."""
    players, gone = _random_board(7, n_per_pos=20, horizon_end=120)
    availability = AvailabilityModel(expected_pick=gone, sigma={p: 8.0 for p in players})
    rules = _rules()
    picks = my_pick_numbers(12, 5, rules.rounds)

    few = DraftMDP(players, availability, rules, n_sims=50).recommend(set(), {}, picks)
    many = DraftMDP(players, availability, rules, n_sims=800).recommend(set(), {}, picks)
    assert all(a.std_error > 0 for a in few)
    assert max(a.std_error for a in many) < max(a.std_error for a in few)


def test_scarcity_curve_reports_a_nonnegative_cost_of_waiting():
    """Availability only decreases, so the expected best available at a
    later pick can never exceed what is on the board right now."""
    players, gone = _random_board(2, n_per_pos=25, horizon_end=150)
    availability = AvailabilityModel(expected_pick=gone, sigma={p: 6.0 for p in players})
    mdp = DraftMDP(players, availability, _rules())
    for pos, (now, later) in mdp.scarcity_curve(set(), 10, 34).items():
        assert later <= now + 1e-9, pos


# =====================================================================
# 6. Plumbing: the backtest harness -- DELETED with the harness
# =====================================================================
# Two tests lived here, both about `strategy_backtest.simulate_snake_draft`:
# that swapping my own arm to the DP left every other team's decision rule
# untouched, and that asking for the DP arm without a policy raised rather
# than silently falling back to greedy. That second one guarded the most
# expensive failure mode there is, because a silent fallback reads as the
# finding "the policy adds nothing".
#
# They are gone because the module is. The six-season simulation had no
# power to separate any arm from any other -- every 95% CI contained zero on
# both geometries, and the same rule scored +109.5 one season and -124.7 the
# next. `research.pipeline.report_market_edge` replaced it with an incremental
# regression over 1,047 player-seasons.
#
# If a draft simulation is ever rebuilt, rebuild BOTH of these with it. The
# silent-fallback guard in particular is not optional: it is the difference
# between measuring a policy and measuring nothing while believing you
# measured a policy.


def test_rank_based_availability_is_flagged_as_not_real_market_data():
    model = rank_based_availability(["a", "b", "c"], [1.0, 2.0, 3.0])
    assert model.is_real_adp is False
    assert model.sigma["c"] > model.sigma["a"]  # dispersion grows down the board


# =====================================================================
# 10. The horizon is slots still open, not picks already spent
# =====================================================================
# Every case here is a roster where the two numbers differ, which is
# exactly where the old `rounds - len(my_picks)` arithmetic was wrong.
# It is not a conservative error: a horizon shorter than the number of
# slots left makes the rollout plan over fewer future picks than exist,
# undervalues every continuation, and pushes the recommendation toward
# taking a need immediately.
HORIZON_CASES = [
    ({},                                        0, "empty roster"),
    ({"RB": 1, "WR": 1},                        2, "two dedicated slots"),
    ({"RB": 3, "WR": 2, "TE": 1},               6, "third RB takes FLEX"),
    ({"RB": 4, "WR": 2, "TE": 1},               6, "fourth RB is bench, fills nothing"),
    ({"QB": 3, "RB": 2, "WR": 2, "TE": 1},      6, "two backup QBs fill nothing"),
    ({"QB": 1, "RB": 3, "WR": 2, "TE": 1},      7, "starting lineup full"),
    ({"RB": 1, "WR": 1, "K": 1, "DST": 1},      2, "positions outside the policy's roster"),
]


@pytest.mark.parametrize("counts,expected,why", HORIZON_CASES)
def test_slots_filled_counts_slots_not_picks(counts, expected, why):
    assert slots_filled(counts, STARTERS) == expected, why


@pytest.mark.parametrize("counts,filled,why", HORIZON_CASES)
def test_horizon_is_exactly_the_slots_still_open(counts, filled, why):
    horizon = sum(STARTERS.values())
    upcoming = my_pick_numbers(12, 5, 15)
    picks = remaining_starter_picks(upcoming, counts, STARTERS)
    assert len(picks) == horizon - filled, why
    # The picks themselves are the next ones I hold, in order.
    assert picks == upcoming[: horizon - filled]


@pytest.mark.parametrize("counts,filled,why", HORIZON_CASES)
def test_horizon_never_empties_while_a_slot_is_still_open(counts, filled, why):
    """The state that broke the web console: an empty horizon reads as
    'your starting lineup is full', so it must never be reachable while
    a position can still fill a starting slot."""
    picks = remaining_starter_picks(my_pick_numbers(12, 5, 15), counts, STARTERS)
    still_open = [p for p in POSITIONS if needs_slot(counts, STARTERS, p)]
    assert bool(picks) or not still_open, f"{why}: empty horizon with {still_open} open"


def test_horizon_is_bounded_by_the_picks_i_actually_hold():
    """Slots left is a cap, not a promise -- late in the draft the binding
    constraint is how many picks remain."""
    assert remaining_starter_picks([200], {}, STARTERS) == [200]
    assert remaining_starter_picks([], {}, STARTERS) == []


# =====================================================================
# 11. A saturated ADP is not a market read
# =====================================================================
def test_saturated_adp_ceiling_is_detected_as_a_cluster():
    # 20 players spread over real values, then 10 pinned at the ceiling.
    adp = list(np.linspace(1.0, 150.0, 20)) + [170.0] * 10
    mask = saturated_adp_mask(adp)
    assert mask.sum() == 10
    assert mask[20:].all() and not mask[:20].any()


def test_deepest_few_players_are_not_a_ceiling():
    """A series that simply has a last player has no ceiling to strip. The
    rule fires on a CLUSTER at one value, so a handful inside eps of the
    maximum must be left alone -- otherwise this quietly discards the
    market's read on whoever happens to be ranked deepest."""
    adp = list(np.linspace(1.0, 170.0, 60))
    assert saturated_adp_mask(adp).sum() == 0


def test_missing_adp_is_not_saturated_and_an_empty_series_is_safe():
    adp = np.array([1.0, 2.0, np.nan, 170.0, 170.0, 170.0, 170.0, 170.0, 170.0])
    mask = saturated_adp_mask(adp)
    assert not mask[2]                      # NaN takes the caller's own fallback
    assert mask.sum() == 6
    assert saturated_adp_mask([np.nan, np.nan]).sum() == 0
    assert saturated_adp_mask([]).sum() == 0


def test_ceiling_must_be_stripped_before_a_rank_fillna_not_after():
    """Order-of-operations, pinned because getting it backwards is silent.
    Once missing ADPs have been filled with board ranks the column's
    maximum is the board's own depth, and the ceiling is no longer the
    largest value in it -- so the mask finds nothing."""
    real = np.array([5.0, 40.0, 170.0, 170.0, 170.0, 170.0, 170.0, np.nan, np.nan])
    ranks = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 300.0, 579.0])
    assert saturated_adp_mask(real).sum() == 5

    after_fillna = np.where(np.isnan(real), ranks, real)
    assert saturated_adp_mask(after_fillna).sum() == 0


# =====================================================================
# 12. The field's picks are the only ones that can cost me a player
# =====================================================================
def test_field_pick_index_removes_my_own_picks_from_the_axis():
    mine = my_pick_numbers(12, 1, 15)          # 1, 24, 25, 48, 49, ...
    assert field_pick_index(1, mine) == 1      # nothing of mine is before it
    assert field_pick_index(24, mine) == 23    # pick 1 was mine
    assert field_pick_index(25, mine) == 23    # ...and so was 24
    assert field_pick_index(48, mine) == 45    # 1, 24, 25
    assert field_pick_index(49, mine) == 45


def test_a_turn_costs_nothing_because_the_field_never_picks_in_it():
    """THE CASE THIS EXISTS FOR. Slot 1 in a 12-team draft picks at 24 and
    then at 25. The window holds exactly one pick, it is mine, and the
    field makes none -- so every player on the board at 24 is still there
    at 25, with probability one. The uncorrected kernel charged a full
    pick of attrition here and gave an ADP-2.5 player a 14% chance of
    surviving a pick nobody but me could make."""
    mine = my_pick_numbers(12, 1, 15)
    now = field_pick_index(24, mine)
    target = field_pick_index(25, mine)
    assert target == now
    mu = np.array([2.5, 12.0, 40.0, 120.0])
    sd = np.array([4.4, 6.0, 9.0, 15.0])
    surv = survival_prob(mu, sd, target, given_available_at=now)
    assert np.allclose(surv, 1.0), f"a turn cost somebody: {surv}"


@pytest.mark.parametrize("teams,slot", [(12, 1), (12, 5), (12, 12), (10, 3), (14, 7)])
def test_the_window_between_my_picks_is_exactly_the_field_picks_in_it(teams, slot):
    """The invariant the whole correction rests on, stated directly and
    checked against a literal count rather than against the formula."""
    mine = my_pick_numbers(teams, slot, 15)
    for a, b in zip(mine, mine[1:]):
        by_field = sum(1 for p in range(int(a), int(b)) if p not in mine)
        assert field_pick_index(b, mine) - field_pick_index(a, mine) == by_field


def test_no_schedule_leaves_the_kernel_exactly_as_it_was():
    """A caller with no snake schedule -- a synthetic board, a one-off
    query -- must get the old behaviour rather than a silently different
    kernel."""
    for pick in (1, 12, 137.5):
        assert field_pick_index(pick, None) == float(pick)
        assert field_pick_index(pick, []) == float(pick)


def test_the_correction_never_invents_availability_it_only_stops_charging_me():
    """It can only make a player MORE likely to survive, never less --
    it removes hazard, it does not add any."""
    mine = my_pick_numbers(12, 5, 15)
    mu = np.array([3.0, 25.0, 60.0, 150.0])
    sd = np.array([5.0, 8.0, 12.0, 20.0])
    for a, b in zip(mine, mine[1:]):
        raw = survival_prob(mu, sd, b, given_available_at=a)
        fixed = survival_prob(mu, sd, field_pick_index(b, mine),
                              given_available_at=field_pick_index(a, mine))
        assert np.all(fixed >= raw - 1e-12), f"{a}->{b}: {fixed} < {raw}"


def test_scarcity_curve_prices_a_turn_at_zero_and_a_real_wait_above_it():
    players = {f"WR{i}": {"pos": "WR", "vor": 100.0 - 3.0 * i} for i in range(40)}
    players.update({f"RB{i}": {"pos": "RB", "vor": 95.0 - 4.0 * i} for i in range(40)})
    mine = my_pick_numbers(12, 1, 15)          # ... 24, 25, 48 ...
    avail = AvailabilityModel(
        expected_pick={p: float(i + 1) for i, p in enumerate(players)},
        sigma={p: 6.0 for p in players},
        is_real_adp=True,
    )
    rules = rules_from_starters(STARTERS, positions=("RB", "WR"))
    mdp = DraftMDP(players, avail, rules, my_picks=mine)

    turn = mdp.scarcity_curve(set(), 24, 25)
    for pos, (now, later) in turn.items():
        assert now - later == pytest.approx(0.0, abs=1e-9), f"{pos} decayed across a turn"

    wait = mdp.scarcity_curve(set(), 25, 48)
    assert any(now - later > 1.0 for now, later in wait.values()), (
        "22 field picks cost nothing -- the correction has eaten the signal")


# =====================================================================
# 13. The kernel is a model of the FIELD, so our board may not enter it
# =====================================================================
def _market(n_real=120, n_pinned=40, n_unranked=200, ceiling=170.0):
    """A market shaped like ESPN's: an ADP that resolves for a while, then
    floors out, over a ranking that keeps going."""
    rank = np.arange(1, n_real + n_pinned + 1, dtype=float)
    adp = np.concatenate([
        np.linspace(1.0, ceiling - 5.0, n_real),
        np.full(n_pinned, ceiling),
    ])
    adp = np.concatenate([adp, np.full(n_unranked, np.nan)])
    rank = np.concatenate([rank, np.full(n_unranked, np.nan)])
    return adp, rank


def test_the_three_tiers_of_market_knowledge():
    adp, rank = _market()
    k = market_availability(adp, rank)
    assert list(k.source[:120]) == ["adp"] * 120
    assert list(k.source[120:160]) == ["rank"] * 40
    assert list(k.source[160:]) == ["unranked"] * 200


def test_a_pinned_player_is_placed_by_rank_not_by_the_ceiling():
    """His ADP floored out; his RANK did not. ESPN's ranking runs to 246
    while its ADP stops moving at 170, so the market still has a read on
    him -- it just has to be taken off the rank."""
    adp, rank = _market()
    k = market_availability(adp, rank)
    pinned = k.expected_pick[120:160]
    resolved = k.expected_pick[:120].max()
    assert (pinned >= 170.0).all(), "a pinned player was left in front of the ceiling"
    assert (pinned >= resolved).all(), "extrapolation walked him past a player with a real ADP"
    assert (np.diff(pinned) >= 0).all(), "rank order was not preserved through the extrapolation"
    assert pinned.max() > pinned.min(), "the extrapolation collapsed to one value"


def test_an_unranked_player_is_placed_past_the_end_of_the_list_all_alike():
    """The market's statement about him is 'not among the players I rank'.
    It gives no basis for ordering these against each other, and inventing
    one from our board is the entire bug this function exists to fix."""
    adp, rank = _market()
    k = market_availability(adp, rank)
    un = k.expected_pick[160:]
    assert len(set(np.round(un, 6))) == 1
    assert un[0] >= k.expected_pick[:160].max()


def test_the_kernel_does_not_move_when_our_board_is_reordered():
    """THE INVARIANT THE WHOLE THING RESTS ON. The other eleven teams
    cannot see this repo's board, so nothing about our ranking may reach
    the availability kernel. Reversing the board's own order -- which is
    the largest possible change to our opinion -- must leave every
    expected pick and every sigma exactly where it was."""
    adp, rank = _market()
    k = market_availability(adp, rank)
    for shuffle in (lambda x: x[::-1], lambda x: np.roll(x, 37)):
        # The board's order is not an input at all, so the only way it could
        # leak in is through row order. Permute, recompute, permute back.
        idx = shuffle(np.arange(len(adp)))
        k2 = market_availability(adp[idx], rank[idx])
        inv = np.argsort(idx)
        assert np.allclose(k2.expected_pick[inv], k.expected_pick)
        assert np.allclose(k2.sigma[inv], k.sigma)
        assert list(k2.source[inv]) == list(k.source)


def test_nobody_off_market_is_placed_in_front_of_someone_the_market_priced():
    """The failure this replaced: a player the market could not place got
    OUR board rank as his expected pick, which put forty of them inside a
    12x15 draft's 180 picks while ESPN had them undrafted. The policy reads
    that as scarcity and spends a mid-round pick on a man nobody else in
    the league wants -- see test_draft_cli for that count on a real-shaped
    board. The invariant here is the general one: whatever the market
    resolved bounds whatever it did not."""
    adp, rank = _market()
    k = market_availability(adp, rank)
    resolved = k.expected_pick[k.source == "adp"].max()
    assert (k.expected_pick[k.source != "adp"] >= resolved).all()
    # ...and the three tiers stay in order: priced, then ranked, then absent.
    assert (k.expected_pick[k.source == "rank"].max()
            <= k.expected_pick[k.source == "unranked"].min() + 1e-9)


def test_sigma_scales_with_the_market_pick_not_with_a_board_rank():
    adp, rank = _market()
    k = market_availability(adp, rank)
    assert np.allclose(k.sigma, MDP_CFG.fallback_sigma_coef * np.sqrt(k.expected_pick))
    assert k.sigma[0] < k.sigma[-1]      # dispersion grows down the market


def test_a_market_that_never_saturates_keeps_every_value_it_gave():
    adp = np.linspace(1.0, 200.0, 150)
    rank = np.arange(1, 151, dtype=float)
    k = market_availability(adp, rank)
    assert (k.source == "adp").all()
    assert np.allclose(k.expected_pick, adp)


def test_no_usable_market_returns_none_rather_than_inventing_one():
    """The caller's signal to fall back to `rank_based_availability` AND to
    say so in the UI. Silently manufacturing a market is worse than
    admitting there isn't one."""
    assert market_availability([np.nan] * 50, [np.nan] * 50) is None
    assert market_availability([1.0, 2.0], [1.0, 2.0]) is None          # too few to fit
    assert market_availability([], []) is None


def test_a_rank_that_does_not_predict_its_own_adp_falls_back_to_identity():
    """A provider whose ranking runs backwards against its own ADP is not
    one we can extrapolate along. Rank itself is then the honest reading,
    rather than a fitted line with a negative slope that would place deep
    players early."""
    rng = np.random.default_rng(0)
    rank = np.arange(1, 121, dtype=float)
    adp = rank[::-1].copy()                       # perfectly inverted
    adp = np.concatenate([adp, np.full(20, 200.0)])
    rank = np.concatenate([rank, np.arange(121, 141, dtype=float)])
    k = market_availability(adp, rank)
    assert k.slope > 0


# =====================================================================
# 14. The no-market fallback has to carry positional demand itself
# =====================================================================
# Everywhere else a real ADP prices the fact that the 12th quarterback goes
# around pick 100 while the 12th running back goes around 29. On this path
# there is no ADP, and our own ordering knows nothing about how many
# quarterbacks a league starts -- so board-rank-as-expected-pick is biased,
# and biased by an amount that depends on the position.
def _fallback(pos_list):
    ids = list(range(len(pos_list)))
    ranks = [float(i + 1) for i in ids]
    return rank_based_availability(ids, ranks, positions=pos_list)


def test_the_same_board_rank_means_a_different_pick_at_each_position():
    """The whole content of the correction. Four players, one at each
    position, each the best his position has on our board -- the market
    takes them 25 picks apart."""
    a = _fallback(["RB", "WR", "TE", "QB"])
    picks = {p: a.expected_pick[i] for i, p in enumerate(["RB", "WR", "TE", "QB"])}
    assert picks["RB"] < picks["WR"] < picks["TE"] < picks["QB"], picks
    # RB1 goes essentially first overall; QB1 waits more than two rounds.
    assert picks["RB"] < 5
    assert picks["QB"] > 20
    assert picks["QB"] - picks["RB"] > 20


def test_a_quarterbacks_pick_is_read_off_his_QB_rank_not_the_whole_board():
    """Our QB1 is our QB1 whether he is board #3 or board #40. What moves
    his expected pick is how many quarterbacks we like better, because
    that is what the league is choosing between."""
    deep = _fallback(["RB"] * 30 + ["QB"])
    shallow = _fallback(["QB"])
    qb_deep = deep.expected_pick[30]
    qb_shallow = shallow.expected_pick[0]
    assert qb_deep == pytest.approx(qb_shallow), (
        "his expected pick moved because of players at other positions")


def test_within_a_position_a_better_player_is_expected_earlier():
    a = _fallback(["WR"] * 40)
    picks = [a.expected_pick[i] for i in range(40)]
    assert all(x < y for x, y in zip(picks, picks[1:]))


def test_the_fallback_puts_the_top_of_the_board_at_the_top_of_the_draft():
    """The failure of the first attempt at this, which fitted a line in
    OVERALL board rank: it could not pass near the origin and put a
    consensus RB1 at pick 30. That is the part of the board people
    actually draft from, and the raw rank it replaced was better there."""
    a = _fallback(["RB", "WR"] * 20)
    assert a.expected_pick[0] < 4, "our best running back is not a first-round pick"
    assert a.expected_pick[1] < 6


def test_dispersion_still_grows_down_the_board_and_rides_the_pick():
    a = _fallback(["WR"] * 30)
    sd = [a.sigma[i] for i in range(30)]
    assert all(x < y for x, y in zip(sd, sd[1:]))
    mu = np.array([a.expected_pick[i] for i in range(30)])
    assert np.allclose(np.array(sd), MDP_CFG.fallback_sigma_coef * np.sqrt(mu))


def test_the_fallback_is_still_flagged_as_not_real_market_data():
    """A better heuristic is still a heuristic. The CLI has to keep saying
    which one you are looking at."""
    assert _fallback(["RB", "QB"]).is_real_adp is False
    assert rank_based_availability([1, 2], [1.0, 2.0]).is_real_adp is False


def test_no_positions_given_still_beats_treating_a_rank_as_a_pick():
    """A caller with no position column gets the pooled law, not the
    identity -- board rank 200 is not pick 200 in a 180-pick draft."""
    n = 579                                   # the real board's depth
    a = rank_based_availability(list(range(n)), [float(i + 1) for i in range(n)])
    picks = [a.expected_pick[i] for i in range(n)]
    assert picks[0] < 6, "the best player on the board is not a first-round pick"
    assert all(x < y for x, y in zip(picks, picks[1:]))
    # The law COMPRESSES: a 579-player board is drafted in 180 picks, so a
    # deep rank must not be echoed back as a pick number. Board rank 240
    # lands inside the draft; the very bottom lands past it.
    assert picks[239] < 240, "board rank 240 was read as pick 240 outright"
    assert picks[-1] > 12 * 15
