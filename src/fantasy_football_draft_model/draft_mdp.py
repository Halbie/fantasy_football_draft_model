"""
draft_mdp.py: Calculates which player is actually the most valuable in the
draft based on position fall-off.

Taking the highest-VOR player who fills a need (I call this the greedy method
throughout) ignores what happens before your next pick. The right question at
each pick isn't "who is the best player available?" but "which player adds
the most over what will be left at my next pick?" If the top WR is worth 2 VOR
more than the top RB, but RBs fall off a cliff before the next pick while
similar WRs will still be there, taking the RB is the correct move.

The model answers three questions at each pick:
1. How many players have you taken at each position (QB, RB, WR, TE)?
   This decides which roster slots are still open.
2. Which position should you draft? The player is then the best available at
   that position.
3. Who will the other teams take before your next pick? It models each
   player's draft position as Normal(ADP, sigma^2), so he's still available
   at pick t if his drawn draft position is at least t.

Notes on the availability model:
  - It conditions on the current board. It knows who is still on the board
    right now, so it conditions its estimates on player X being here at pick Y.
  - The model falls apart slightly after the starting lineup is filled out. It
    resorts to straight VOR and doesn't prioritize certain positional backups
    over others.

For each position you could take now, it simulates a bunch of possible drafts
where you take that position and then pick using the "greedy" model the rest
of the way. It averages the total VOR, and the position with the highest
average wins. The policy improvement theorem guarantees this does at least as
well as greedy.

Assumptions:
- Other teams draft by ADP with some randomness. It doesn't model other
  teams' roster needs.
- It treats players' availability as independent. In reality exactly
  `teams - 1` players leave between my picks. monte_carlo_kth_best handles
  that constraint, and the tests measure the difference.
- The rollout's estimates come from a finite number of simulations, so each
  one has a standard error.
- It only plans the starting lineup. Bench picks fall back to best available
  by VOR.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
# Vectorized Normal distribution functions (CDF, log-CDF, and inverse CDF).
from scipy.special import log_ndtr, ndtr, ndtri

from fantasy_football_draft_model.config import DEFAULT_CONFIG

# Positions that can go in a FLEX spot.
FLEX_ELIGIBLE: tuple[str, ...] = ("RB", "WR", "TE")

# Draft settings from config.py.
MDP_CFG = DEFAULT_CONFIG.draft_mdp

# Fallback number of players drafted in a default league.
DEFAULT_POOL_SIZE = DEFAULT_CONFIG.valuation.default_teams * 15


# Roster state
def slot_usage(
    counts: dict[str, int],
    starters: dict[str, int],
    flex_eligible: Sequence[str] = FLEX_ELIGIBLE,
) -> tuple[dict[str, int], int]:
    """Turn the number of players taken at each position into (dedicated slots
    filled, FLEX slots used).

    A player fills his position's slot if one is open. If none is open, he goes
    to FLEX.
    """
    # Each position fills its own slots first. Anything past that goes to
    # FLEX if the position is FLEX-eligible.
    dedicated = {}
    flex_used = 0
    for pos, n in counts.items():
        cap = starters.get(pos, 0)
        dedicated[pos] = min(n, cap)
        if pos in flex_eligible:
            flex_used += max(0, n - cap)
    return dedicated, flex_used


def slots_filled(
    counts: dict[str, int],
    starters: dict[str, int],
    flex_eligible: Sequence[str] = FLEX_ELIGIBLE,
) -> int:
    """How many starting slots these picks actually fill.

    Doesn't count backups, kickers, or D/ST. The draft's horizon depends on
    slots left instead of picks made, so a bench or kicker pick doesn't
    shorten it.
    """
    dedicated, flex_used = slot_usage(counts, starters, flex_eligible)
    return int(sum(dedicated.values()) + min(flex_used, starters.get("FLEX", 0)))


def remaining_starter_picks(
    upcoming_picks: Sequence[int],
    counts: dict[str, int],
    starters: dict[str, int],
    flex_eligible: Sequence[str] = FLEX_ELIGIBLE,
) -> list[int]:
    """My next few picks that the draft plan covers: one for each starting slot
    still open.

    K and D/ST don't count as starters.
    """
    horizon = int(sum(starters.values()))
    left = horizon - slots_filled(counts, starters, flex_eligible)
    return list(upcoming_picks)[: max(left, 0)]


def needs_slot(
    counts: dict[str, int],
    starters: dict[str, int],
    pos: str,
    flex_eligible: Sequence[str] = FLEX_ELIGIBLE,
) -> bool:
    """True if a player at `pos` could still fill a starting slot, either his
    own position or FLEX."""
    # An open slot at his own position.
    if counts.get(pos, 0) < starters.get(pos, 0):
        return True
    # Otherwise checks for an open FLEX slot.
    if pos in flex_eligible:
        _, flex_used = slot_usage(counts, starters, flex_eligible)
        return flex_used < starters.get("FLEX", 0)
    return False


def claim_slot(
    counts: dict[str, int],
    starters: dict[str, int],
    pos: str,
    flex_eligible: Sequence[str] = FLEX_ELIGIBLE,
) -> None:
    """Record a pick at `pos` (changes `counts`). slot_usage works out the
    slots from the counts when needed, so this just adds one."""
    counts[pos] = counts.get(pos, 0) + 1


@dataclass(frozen=True)
class RosterRules:
    """The roster the draft plan is filling, and how many picks it takes."""
    starters: dict[str, int]
    positions: tuple[str, ...]
    flex_eligible: tuple[str, ...] = FLEX_ELIGIBLE

    @property
    def rounds(self) -> int:
        """Number of picks the plan covers: one per starting slot."""
        return int(sum(self.starters.values()))

    def vector_spec(self) -> tuple[np.ndarray, np.ndarray, int]:
        """The roster rules as numpy arrays: (slots per position, FLEX
        eligible or not, number of FLEX slots).
        """
        starters_vec = np.array(
            [int(self.starters.get(p, 0)) for p in self.positions], dtype=int
        )
        flex_mask = np.array([p in self.flex_eligible for p in self.positions], dtype=bool)
        return starters_vec, flex_mask, int(self.starters.get("FLEX", 0))


def rules_from_starters(
    starters: dict[str, int],
    positions: Sequence[str] | None = None,
    flex_eligible: Sequence[str] = FLEX_ELIGIBLE,
) -> RosterRules:
    """Builds RosterRules from a league's starting lineup. `positions` defaults
    to every position except FLEX, since FLEX isn't a position you draft."""
    if positions is None:
        positions = tuple(p for p in starters if p != "FLEX")
    return RosterRules(
        starters=dict(starters),
        positions=tuple(positions),
        flex_eligible=tuple(p for p in flex_eligible if p in positions),
    )


# Availability model
def survival_prob(
    expected_pick: np.ndarray,
    sigma: np.ndarray,
    target_pick: float,
    given_available_at: float | None = None,
) -> np.ndarray:
    """The chance a player is still on the board at pick `target_pick`, with
    his draft position modeled as Normal(expected_pick, sigma^2).

    He survives to pick t if his draft position is at least t:
    Phi((mu - t) / sigma).

    given_available_at: Pass in the current pick whenever you're making a real
    pick.
    Given player X is here now, will he be around at your next pick?

        P(D >= t' | D >= t_now) = Phi((mu - t')/sigma) / Phi((mu - t_now)/sigma)

    Originally a player who slid past his ADP would look guaranteed to be gone
    by the next pick, since I didn't condition the algorithm on his
    availability at the current pick. That bug cost about 36 VOR per roster
    against greedy on the 2020 test board before I fixed it. It uses log CDFs
    because both terms can be tiny while their ratio is fine.

    sigma <= 0 means a fixed draft position.
    """
    # Start with the fixed-position answer (1 if his pick is at or after the
    # target, else 0), then fill in players with real spread.
    mu = np.asarray(expected_pick, dtype=float)
    sd = np.asarray(sigma, dtype=float)
    out = np.where(mu >= target_pick, 1.0, 0.0).astype(float)
    ok = sd > 0
    if np.any(ok):
        z_target = (mu[ok] - float(target_pick)) / sd[ok]
        if given_available_at is None:
            out[ok] = ndtr(z_target)
        else:
            z_now = (mu[ok] - float(given_available_at)) / sd[ok]
            # Keeps the ratio at or below 1 in case the target pick is before
            # the current one.
            out[ok] = np.exp(np.minimum(log_ndtr(z_target) - log_ndtr(z_now), 0.0))
    return np.clip(out, 0.0, 1.0)


@dataclass
class AvailabilityModel:
    """Each player's expected draft position and spread.

    `is_real_adp` says whether `expected_pick` came from ADP or from the
    board-rank fallback for players without ADP.
    """
    expected_pick: dict
    sigma: dict
    is_real_adp: bool = False

    def vector(self, player_ids: Sequence) -> tuple[np.ndarray, np.ndarray]:
        """Expected picks and spreads for these players, as arrays."""
        mu = np.array([self.expected_pick[p] for p in player_ids], dtype=float)
        sd = np.array([self.sigma[p] for p in player_ids], dtype=float)
        return mu, sd


ADP_CEILING_EPS = 1.0
ADP_CEILING_MIN_PINNED = 5


def saturated_adp_mask(
    adp: Sequence[float],
    eps: float = ADP_CEILING_EPS,
    min_pinned: int = ADP_CEILING_MIN_PINNED,
) -> np.ndarray:
    """Flags ADP values that are just the end of the provider's board.

    Some ADP sources cover a smaller draft board and list everyone below a
    certain pick at the same value. For instance, ESPN's 2026 file puts 40
    players at exactly 170.0 and 83 within a pick of it. There, 170 means
    rarely drafted, not that the player actually goes at pick 170.
    """
    # Flags every real ADP within eps of the maximum if enough players bunch
    # there to mark the end of the provider's board.
    a = np.asarray(adp, dtype=float)
    real = ~np.isnan(a)
    if not real.any():
        return np.zeros(a.shape, dtype=bool)
    ceiling = float(np.nanmax(a))
    pinned = real & (a >= ceiling - eps)
    if int(pinned.sum()) < min_pinned:
        return np.zeros(a.shape, dtype=bool)
    return pinned


# The fewest ADP values needed to fit the pick-vs-rank line.
MIN_ADP_FIT_ROWS = 30


@dataclass(frozen=True)
class MarketKernel:
    """Expected draft position and spread for every player."""
    expected_pick: np.ndarray
    sigma: np.ndarray
    source: np.ndarray          # "adp" | "rank" | "unranked", per row
    slope: float
    intercept: float
    unranked_pick: float

    def report(self) -> str:
        """How many players came from each source."""
        n = {k: int((self.source == k).sum()) for k in ("adp", "rank", "unranked")}
        return (f"market kernel: {n['adp']} on real ADP, {n['rank']} extrapolated from "
                f"market rank (pick ~ {self.slope:.2f}*rank {self.intercept:+.1f}), "
                f"{n['unranked']} unranked -> pick {self.unranked_pick:.0f}")


def market_availability(
    adp: Sequence[float],
    market_rank: Sequence[float],
    sigma_coef: float | None = None,
    ceiling_eps: float = 1.0,
    ceiling_min_pinned: int = 5,
) -> MarketKernel | None:
    """The model predicts what the other teams will do. It only uses market
    data since the other teams can't see my board.

    Each player's expected pick comes from his real ADP, from his market rank
    if his ADP is stuck at the end of the board, or one spot past the last
    ranked player if he's unranked.

    Spread is sigma_coef * sqrt(expected pick).

    Returns None when there's no usable market.
    """
    if sigma_coef is None:
        sigma_coef = MDP_CFG.fallback_sigma_coef
    a = np.asarray(adp, dtype=float)
    r = np.asarray(market_rank, dtype=float)
    if a.shape != r.shape or not r.size or not np.isfinite(r).any():
        return None

    saturated = saturated_adp_mask(a, eps=ceiling_eps, min_pinned=ceiling_min_pinned)
    real = np.isfinite(a) & ~saturated
    ranked = np.isfinite(r)
    if int(real.sum()) < MIN_ADP_FIT_ROWS:
        return None

    # Fits pick ~ slope * rank + intercept on players with ADP. It skips the
    # ones near the end of the draft because the bunching there flattens the
    # slope.
    fit = real & ranked
    if saturated.any():
        fit = fit & (a < float(np.nanmax(a[saturated])) - 10.0)
    if int(fit.sum()) < MIN_ADP_FIT_ROWS:
        fit = real & ranked
    slope, intercept = np.polyfit(r[fit], a[fit], 1)
    if not np.isfinite(slope) or slope <= 0:
        # Uses rank as the pick if rank doesn't predict ADP.
        slope, intercept = 1.0, 0.0

    # Estimated pick from rank.
    from_rank = slope * r + intercept
    unranked_pick = float(slope * (np.nanmax(r) + 1.0) + intercept)

    # Makes sure no off-market player lands earlier than the deepest real ADP.
    # It shifts the whole off-market group back together to keep their order.
    floor = float(np.nanmax(a[real])) if real.any() else 1.0
    if saturated.any():
        floor = max(floor, float(np.nanmax(a[saturated])))
    off = ~real
    shift = 0.0
    if off.any():
        tail_start = float(np.nanmin(np.where(ranked, from_rank, unranked_pick)[off]))
        shift = max(0.0, floor - tail_start)
    from_rank = from_rank + shift
    unranked_pick = unranked_pick + shift

    # Sets each player's expected pick and spread.
    mu = np.where(real, a, np.where(ranked, from_rank, unranked_pick))
    mu = np.maximum(mu, 1.0)

    source = np.where(real, "adp", np.where(ranked, "rank", "unranked"))
    sigma = sigma_coef * np.sqrt(mu)
    return MarketKernel(expected_pick=mu, sigma=sigma, source=source,
                        slope=float(slope), intercept=float(intercept),
                        unranked_pick=unranked_pick)


def _rank_within(groups: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Rank 1..n within each group, by ascending `order`."""
    out = np.empty(order.shape, dtype=float)
    for g in np.unique(groups):
        m = groups == g
        out[m] = np.argsort(np.argsort(order[m])) + 1.0
    return out


def rank_based_availability(
    player_ids: Sequence,
    ranks: Sequence[float],
    sigma_coef: float | None = None,
    positions: Sequence[str] | None = None,
    pool_size: float | None = None,
) -> AvailabilityModel:
    """Turns a player's board rank into an expected draft position if there's
    no ADP data.

    This is the last fallback since it isn't based on any actual market data.

    It maps each player's rank within his position through that position's
    own curve (config.DraftMDPConfig.fallback_pick_by_pos). Tested leaving out
    one season at a time over seven seasons of ADP, it beat using raw
    positionless rank in 7 of 7 seasons (average miss of 26.1 picks vs 52.0).
    Spread is sigma_coef * sqrt(expected pick). `sigma_coef` is a set value
    from config.py.
    """
    if sigma_coef is None:
        sigma_coef = MDP_CFG.fallback_sigma_coef
    r = np.asarray(ranks, dtype=float)
    # Expected pick = scale * k^exponent using the pooled curve or each
    # position's own curve.
    pooled = MDP_CFG.fallback_pick_pooled
    if positions is None:
        exp_ = np.full(r.shape, pooled[0])
        scale = np.full(r.shape, pooled[1])
        k = np.clip(r, 1.0, None)
    else:
        by_pos = MDP_CFG.fallback_pick_by_pos
        coef = [by_pos.get(p, pooled) for p in positions]
        exp_ = np.array([c[0] for c in coef], dtype=float)
        scale = np.array([c[1] for c in coef], dtype=float)
        # Ranks each player within his position.
        k = _rank_within(np.asarray(positions), r)

    # Expected pick and range.
    mu = np.maximum(scale * np.power(k, exp_), 1.0)
    sd = sigma_coef * np.sqrt(mu)
    return AvailabilityModel(
        expected_pick={pid: float(v) for pid, v in zip(player_ids, mu)},
        sigma={pid: float(v) for pid, v in zip(player_ids, sd)},
        is_real_adp=False,
    )


def calibrate_sigma_coef(
    adp_rank: dict, realized_pick: dict, floor: float | None = None
) -> float:
    """Estimate c in sigma = c * sqrt(rank) from how far players' draft
    picks landed from their rank.

    If the miss r_i = actual - rank is Normal(0, c^2 * rank_i), the best
    estimate would be c = sqrt(mean(r_i^2 / rank_i)).

    `floor` keeps c from going below a set minimum, since simulated drafts
    usually spread out less than real ones.
    """
    if floor is None:
        floor = MDP_CFG.min_sigma_coef
    # Average squared miss scaled by rank.
    num, n = 0.0, 0
    for pid, rank in adp_rank.items():
        if pid not in realized_pick or rank <= 0:
            continue
        resid = float(realized_pick[pid]) - float(rank)
        num += (resid * resid) / float(rank)
        n += 1
    if n == 0:
        return float(MDP_CFG.fallback_sigma_coef)
    return float(max(floor, np.sqrt(num / n)))


# Expected k-th best available
def expected_kth_best(
    vor_sorted_desc: np.ndarray, surv_sorted_desc: np.ndarray, k: int
) -> float:
    """Expected VOR of the k-th best available player at a position, given
    each player's chance of being available.

    Sorts the position by VOR, best first. Player i is the k-th best available
    when he's available and exactly k-1 players ranked above him are too:

        E[V_k] = sum_i  v_i * p_i * P(exactly k-1 of the players above i are available)

    This tracks that inner probability going down the board. f[m] is the
    chance exactly m of the players seen so far are available, updated for
    each new player as f'[m] = f[m]*(1-p_i) + f[m-1]*p_i.

    If fewer than k players last, the pick is just replacement level, which is
    worth 0 VOR, meaning it adds nothing.
    """
    n = len(vor_sorted_desc)
    if n == 0 or k < 1:
        return 0.0
    # f[m] = P(exactly m of the players seen so far are available)
    f = [0.0] * k
    f[0] = 1.0
    total = 0.0
    for i in range(n):
        p = float(surv_sorted_desc[i])
        # Player i contributes when exactly k-1 better players lasted.
        total += float(vor_sorted_desc[i]) * p * f[k - 1]
        # Fold player i into the distribution for everyone below him.
        for m in range(k - 1, 0, -1):
            f[m] = f[m] * (1.0 - p) + f[m - 1] * p
        f[0] = f[0] * (1.0 - p)
    return total


def monte_carlo_kth_best(
    vor_sorted_desc: np.ndarray,
    pick_number: int,
    picks_before: int,
    n_sims: int = 2000,
    seed: int = 0,
    weights: np.ndarray | None = None,
) -> float:
    """Simulated version of expected_kth_best (for k=1) where availability
    isn't independent.

    This removes players without replacement, more likely the better they are
    (or by `weights`). It's a lot slower than the formula, so I only use it in
    tests to check the two agree.
    """
    n = len(vor_sorted_desc)
    if n == 0:
        return 0.0
    take = int(min(max(picks_before, 0), n))
    if take == 0:
        return float(vor_sorted_desc[0])
    # Default to the n-th best player getting weight 1/n.
    if weights is None:
        weights = 1.0 / np.arange(1, n + 1, dtype=float)
    w = np.asarray(weights, dtype=float)
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(n_sims):
        # Picks which `take` players get drafted and scores the best one left.
        keys = np.log(w) + rng.gumbel(size=n)
        gone = np.argpartition(-keys, take - 1)[:take]
        mask = np.ones(n, dtype=bool)
        mask[gone] = False
        survivors = np.flatnonzero(mask)
        total += float(vor_sorted_desc[survivors[0]]) if survivors.size else 0.0
    return total / n_sims


# For each position you could take now, it simulates a bunch of drafts where
# you take that position and then pick using the "greedy" model. It keeps the
# position with the best average total VOR:
#
#     Q(a) = E[ reward(a) + value of picking greedily afterwards ]
#     best action = argmax_a Q(a)
#
# This does at least as well as greedy as long as the Q estimates are accurate.


@dataclass
class ActionValue:
    """What taking `position` now is worth over the rest of the draft."""
    position: str
    player_id: object
    immediate_vor: float
    continuation_value: float
    total_value: float
    regret: float          # total_value shortfall vs. the best action
    std_error: float = 0.0  # Monte Carlo standard error on total_value


class DraftMDP:
    """The draft decision model.

    You build it with the player pool and an AvailabilityModel, then call
    `recommend` at each pick. It re-simulates from the current board every
    time.
    """

    def __init__(
        self,
        players: dict,
        availability: AvailabilityModel,
        rules: RosterRules,
        max_candidates_per_pos: int | None = None,
        n_sims: int | None = None,
        seed: int = 0,
        my_picks: Sequence[int] | None = None,
    ):
        """`players` maps player_id to {"pos": str, "vor": float}.

        `my_picks` is my full list of overall pick numbers for the draft. The
        availability model needs it to skip your own picks when counting how
        many picks the other teams make.
        """
        self.players = players
        self.availability = availability
        self.rules = rules
        self.my_picks = list(my_picks) if my_picks else None
        self.max_candidates = (
            MDP_CFG.max_candidates_per_pos
            if max_candidates_per_pos is None
            else max_candidates_per_pos
        )
        self.n_sims = MDP_CFG.rollout_sims if n_sims is None else n_sims
        self.seed = seed

    # Board assembly
    def _board(self, drafted: set):
        """Sorting best first makes the best available player the first one
        that fits. It keeps the top `max_candidates` at each position.
        """
        # Group undrafted players by position.
        by_pos: dict[str, list] = {p: [] for p in self.rules.positions}
        for pid, rec in self.players.items():
            if pid in drafted:
                continue
            if rec["pos"] in by_pos:
                by_pos[rec["pos"]].append(pid)

        # Keep the top `max_candidates` by VOR at each position.
        ids: list = []
        for pos, plist in by_pos.items():
            plist.sort(key=lambda p: -float(self.players[p]["vor"]))
            ids.extend(plist[: self.max_candidates])
        if not ids:
            return [], np.empty(0), np.empty(0, dtype=int), np.empty(0), np.empty(0)

        # Sort everyone by VOR, best first, and line up their positions and
        # availability numbers.
        vor = np.array([float(self.players[p]["vor"]) for p in ids])
        order = np.argsort(-vor, kind="stable")
        ids = [ids[i] for i in order]
        vor = vor[order]
        pos_index = {p: i for i, p in enumerate(self.rules.positions)}
        pidx = np.array([pos_index[self.players[p]["pos"]] for p in ids], dtype=int)
        mu, sd = self.availability.vector(ids)
        return ids, vor, pidx, mu, sd

    # Availability paths
    def _sample_draft_positions(
        self, mu: np.ndarray, sd: np.ndarray, current_pick: float, n_sims: int, rng
    ) -> np.ndarray:
        """Draw a draft position for every player in every simulated draft, as
        an (n_sims, n_players) array.

        Each draw comes from Normal(mu, sigma) cut off below at the current pick:

            D = mu + sigma * Phi^-1( F + u * (1 - F) ),  F = Phi((t_now - mu)/sigma)

        For a player who has slid past his ADP, the draws pile up just after
        the current pick.
        """
        n = len(mu)
        out = np.empty((n_sims, n), dtype=float)
        # Players with no spread go at their expected pick.
        fixed = sd <= 0
        if np.any(fixed):
            out[:, fixed] = np.maximum(mu[fixed], current_pick)[None, :]
        # Everyone else gets a truncated normal draw.
        var = ~fixed
        if np.any(var):
            m, s = mu[var], sd[var]
            f = ndtr((current_pick - m) / s)
            u = rng.random((n_sims, int(var.sum())))
            # Keep q away from 0 and 1 so the inverse CDF stays finite.
            q = np.clip(f[None, :] + u * (1.0 - f)[None, :], 1e-12, 1.0 - 1e-12)
            out[:, var] = m[None, :] + s[None, :] * ndtri(q)
        return out

    # Vectorized "greedy" base policy
    def _rollout(
        self,
        vor: np.ndarray,
        pidx: np.ndarray,
        draft_pos: np.ndarray,
        future_picks: Sequence[int],
        counts0: np.ndarray,
        taken0: np.ndarray,
    ) -> np.ndarray:
        """Runs the "greedy" model over `future_picks` in every simulated draft at
        once. Returns each simulated draft's total VOR.

        The roster check works on arrays since each simulated draft can have
        different open slots.
        """
        # Start every simulated draft from the same roster and taken players.
        n_sims = draft_pos.shape[0]
        starters_vec, flex_mask, flex_cap = self.rules.vector_spec()

        counts = np.repeat(counts0[None, :], n_sims, axis=0)
        taken = np.repeat(taken0[None, :], n_sims, axis=0)
        total = np.zeros(n_sims)

        for t in future_picks:
            # Players still available at this pick.
            available = (draft_pos >= t) & (~taken)

            # Which positions each simulated draft can still fill.
            dedicated_ok = counts < starters_vec[None, :]
            over = np.maximum(counts - starters_vec[None, :], 0)
            flex_used = (over * flex_mask[None, :]).sum(axis=1)
            flex_ok = flex_mask[None, :] & (flex_used < flex_cap)[:, None]
            allowed_pos = dedicated_ok | flex_ok

            # Available players at an open position.
            valid = available & allowed_pos[:, pidx]
            has_any = valid.any(axis=1)
            # The board is sorted best first, so the first valid player is
            # the best available.
            choice = np.argmax(valid, axis=1)

            # Add his VOR, mark him taken, and fill the slot.
            total += np.where(has_any, vor[choice], 0.0)
            rows = np.flatnonzero(has_any)
            if rows.size:
                taken[rows, choice[rows]] = True
                np.add.at(counts, (rows, pidx[choice[rows]]), 1)

        return total

    # Public API
    def recommend(
        self,
        drafted: set,
        counts: dict[str, int],
        my_remaining_picks: Sequence[int],
    ) -> list[ActionValue]:
        """Rank every possible option at the pick I'm making now.

        `my_remaining_picks[0]` is the current pick, and the rest are later
        picks. It simulates the rest of the draft after the current pick.
        """
        if not my_remaining_picks:
            return []
        # Positions that can still fill a starting slot.
        state_counts = dict(counts)
        eligible = [
            p for p in self.rules.positions
            if needs_slot(state_counts, self.rules.starters, p, self.rules.flex_eligible)
        ]
        if not eligible:
            return []

        # Builds the board.
        ids, vor, pidx, mu, sd = self._board(drafted)
        if not ids:
            return []
        pos_index = {p: i for i, p in enumerate(self.rules.positions)}

        # Best available at each open position.
        best_at: dict[str, int] = {}
        for p in eligible:
            hits = np.flatnonzero(pidx == pos_index[p])
            if hits.size:
                best_at[p] = int(hits[0])
        if not best_at:
            return []

        current = float(my_remaining_picks[0])
        # Converts your later picks to "field" pick numbers that skip your own
        # picks.
        future = [
            field_pick_index(int(t), self.my_picks) for t in my_remaining_picks[1:]
        ]
        # How many players you already have at each position.
        counts0 = np.array(
            [int(state_counts.get(p, 0)) for p in self.rules.positions], dtype=int
        )

        if not future:
            # Last pick: just take the best available.
            rows = [
                ActionValue(p, ids[i], float(vor[i]), 0.0, float(vor[i]), 0.0, 0.0)
                for p, i in best_at.items()
            ]
        else:
            # Draw one set of simulated drafts and score every option on it
            # (common random numbers).
            rng = np.random.default_rng(self.seed + len(drafted))
            draft_pos = self._sample_draft_positions(
                mu, sd, field_pick_index(current, self.my_picks), self.n_sims, rng
            )
            rows = []
            # For each option it takes that player and simulates "greedy" for
            # the rest of the draft. Then it averages the total.
            for p, i in best_at.items():
                taken0 = np.zeros(len(ids), dtype=bool)
                taken0[i] = True
                c0 = counts0.copy()
                c0[pos_index[p]] += 1
                cont = self._rollout(vor, pidx, draft_pos, future, c0, taken0)
                mean = float(cont.mean())
                se = float(cont.std(ddof=1) / np.sqrt(len(cont))) if len(cont) > 1 else 0.0
                rows.append(ActionValue(
                    position=p,
                    player_id=ids[i],
                    immediate_vor=float(vor[i]),
                    continuation_value=mean,
                    total_value=float(vor[i]) + mean,
                    regret=0.0,
                    std_error=se,
                ))

        # Sorts best first and records how far each option is behind the best.
        rows.sort(key=lambda a: a.total_value, reverse=True)
        best = rows[0].total_value
        for a in rows:
            a.regret = a.total_value - best
        return rows

    def pick(
        self,
        drafted: set,
        counts: dict[str, int],
        my_remaining_picks: Sequence[int],
    ):
        """The recommended pick, or None if there are no options."""
        rec = self.recommend(drafted, counts, my_remaining_picks)
        return rec[0].player_id if rec else None

    def scarcity_curve(
        self, drafted: set, current_pick: int, target_pick: int,
        my_picks: Sequence[int] | None = None,
    ) -> dict[str, tuple[float, float]]:
        """Tells you the best available player now and the expected best
        available at `target_pick` for each position. The difference is how
        much it expects that position to drop off while you wait.

        `my_picks` makes it skip your own picks.
        """
        if my_picks is None:
            my_picks = self.my_picks
        target = field_pick_index(target_pick, my_picks)
        now = field_pick_index(current_pick, my_picks)
        # The top players, their survival odds at the
        # target pick, and the expected best one left for each position.
        out = {}
        for pos in self.rules.positions:
            ids = [
                pid for pid, rec in self.players.items()
                if rec["pos"] == pos and pid not in drafted
            ]
            if not ids:
                continue
            ids.sort(key=lambda p: -float(self.players[p]["vor"]))
            ids = ids[: self.max_candidates]
            vor = np.array([float(self.players[p]["vor"]) for p in ids])
            mu, sd = self.availability.vector(ids)
            surv = survival_prob(mu, sd, target, given_available_at=now)
            out[pos] = (float(vor[0]), expected_kth_best(vor, surv, 1))
        return out


def my_pick_numbers(teams: int, slot: int, rounds: int) -> list[int]:
    """Overall pick numbers for `slot` in a snake draft."""
    # Odd rounds go 1 to N, even rounds go N to 1.
    out = []
    for r in range(1, rounds + 1):
        s = slot if r % 2 == 1 else teams - slot + 1
        out.append((r - 1) * teams + s)
    return out


def field_pick_index(pick: float, my_picks: Sequence[int] | None) -> float:
    """Converts an overall pick number into how many picks the other teams
    have made by then.

    In a 12-team draft, slot 1 picks at 24 and 25, and nobody else picks in
    between, so waiting doesn't cost anything.
    """
    # Subtract how many of my picks come before this one.
    if not my_picks:
        return float(pick)
    mine_before = sum(1 for p in my_picks if float(p) < float(pick))
    return float(pick) - mine_before


def greedy_pick(
    board_order: Sequence,
    drafted: set,
    counts: dict[str, int],
    starters: dict[str, int],
    players: dict,
    flex_eligible: Sequence[str] = FLEX_ELIGIBLE,
):
    """The "greedy" baseline: the first player in a fixed order who is available
    and fills a slot I still need. Used for testing."""
    for pid in board_order:
        if pid in drafted:
            continue
        if needs_slot(counts, starters, players[pid]["pos"], flex_eligible):
            return pid
    return None
