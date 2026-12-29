"""
exact_policy.py: Calculates the rest of the draft with an exact formula instead
of simulation.

DraftMDP.recommend estimates what happens after each pick by simulating the
"greedy" model over many possible drafts. That estimate has a standard error,
and two runs can give two slightly different answers. The expected value has an exact
recursion, which we compute here. The war room pulls directly from here.

It goes through the board from best to worst VOR and tracks the probability of each
roster state:
1. Defines each player's level: L_i is the last of my picks where player i is
   still on the board, so P(L_i >= j) = survival_prob(..., t_j, now).
2. Goes through the board best first: With m picks already made, "greedy" takes
   player i at pick m+1 exactly when his position is still open and
   L_i >= m+1.
3. Changes probability: The chance he's taken moves from the current roster
   state to the next one. It also adds his VOR times that chance to the total.

This works because of two aspects of the "greedy" model:
  - A better player it already skipped is gone for good. He was skipped
    because he didn't last to an earlier pick, so he can't be there later.
  - A position that's full stays full.

The state is how many players you've taken at each position.

The VOR of the player taken now is still the real best available.
Only the rest of the draft uses the formula.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from fantasy_football_draft_model.draft_mdp import (
    ActionValue, RosterRules, field_pick_index, needs_slot, survival_prob,
)

__all__ = ["StateGraph", "continuation_value", "survival_table", "recommend_exact"]


def _legal_positions(counts_vec: tuple[int, ...], rules: RosterRules) -> list[int]:
    """Indices of the positions that can still fill a starting slot."""
    counts = {p: counts_vec[i] for i, p in enumerate(rules.positions)}
    return [i for i, p in enumerate(rules.positions)
            if needs_slot(counts, rules.starters, p, rules.flex_eligible)]


class StateGraph:
    """Every roster state reachable from `counts0` within `n_picks`, with each
    state's open positions and next states worked out ahead of time.

    It builds this once to avoid checking roster rules for every player.
    """

    __slots__ = ("index", "states", "legal", "succ", "spent", "n_pos")

    def __init__(self, counts0: Sequence[int], rules: RosterRules, n_picks: int):
        # Find every reachable state, one pick at a time, starting from the
        # current roster.
        start = tuple(int(c) for c in counts0)
        base = sum(start)
        self.n_pos = len(rules.positions)
        self.index = {start: 0}
        self.states = [start]
        frontier = [start]
        while frontier:
            nxt = []
            for s in frontier:
                if sum(s) - base >= n_picks:
                    continue
                for p in _legal_positions(s, rules):
                    t = list(s)
                    t[p] += 1
                    t = tuple(t)
                    if t not in self.index:
                        self.index[t] = len(self.states)
                        self.states.append(t)
                        nxt.append(t)
            frontier = nxt
        # Record how many picks each state has used, plus which positions are
        # open and which state each pick leads to (succ).
        n = len(self.states)
        self.spent = np.array([sum(s) - base for s in self.states], dtype=np.int64)
        self.legal = np.zeros((n, self.n_pos), dtype=bool)
        self.succ = np.full((n, self.n_pos), -1, dtype=np.int64)
        for si, s in enumerate(self.states):
            if self.spent[si] >= n_picks:
                continue
            for p in _legal_positions(s, rules):
                t = list(s)
                t[p] += 1
                self.legal[si, p] = True
                self.succ[si, p] = self.index[tuple(t)]


# Stops going through the board once this little probability is left on states that can
# still take a player.
MASS_TOLERANCE = 1e-12


def continuation_value(
    vor: np.ndarray,
    pidx: np.ndarray,
    surv: np.ndarray,
    counts0: Sequence[int],
    rules: RosterRules,
    graph: StateGraph | None = None,
    tol: float = MASS_TOLERANCE,
) -> float:
    """Expected total VOR from remaining picks under the "greedy" model.

    `surv[j, i]` is the chance player i survives to my (j+1)-th remaining pick
    (the table survival_table builds). Rows are picks, and columns are the
    board sorted by VOR, best first.

    The board must already leave out the player this option takes, and
    `counts0` must already include him.

    It stops early once the chance of still having a pick left drops below
    `tol`.
    """
    n_picks = surv.shape[0]
    n = len(vor)
    if n_picks == 0 or n == 0:
        return 0.0
    g = graph if graph is not None else StateGraph(counts0, rules, n_picks)

    # w[s] is the chance of being in roster state s.
    w = np.zeros(len(g.states))
    w[0] = 1.0
    live = g.spent < n_picks          # states that can still take a player
    total = 0.0
    # Go through the board best first.
    for i in range(n):
        if w[live].sum() <= tol:      # probability of still having a pick to use
            break
        # States where this player's position is still open.
        p = int(pidx[i])
        movers = g.legal[:, p] & (w > 0.0)
        if not movers.any():
            continue
        # The chance he's still there at each state's next pick.
        # It moves that probability to the next state and adds his VOR times it to
        # the total.
        idx = np.flatnonzero(movers)
        q = surv[g.spent[idx], i]
        flow = w[idx] * q
        total += float(vor[i]) * float(flow.sum())
        w[idx] -= flow
        np.add.at(w, g.succ[idx, p], flow)
    return total


def survival_table(
    mu: np.ndarray,
    sd: np.ndarray,
    future_picks: Sequence[float],
    now: float,
) -> np.ndarray:
    """Survival odds for every player at every future pick, as a
    (len(future_picks), n_players) array.
    """
    return np.array([survival_prob(mu, sd, float(t), now) for t in future_picks],
                    dtype=float)


def recommend_exact(mdp, drafted: set, counts: dict[str, int],
                    my_remaining_picks: Sequence[int]) -> list[ActionValue]:
    """DraftMDP.recommend, with the rest of the draft calculated.

    It takes the same inputs and returns results in the same order as
    `recommend`, so the two can be compared directly. `std_error` is 0.0
    since there's no simulation.
    """
    # Positions that can still fill a starting slot.
    if not my_remaining_picks:
        return []
    rules = mdp.rules
    state_counts = dict(counts)
    eligible = [p for p in rules.positions
                if needs_slot(state_counts, rules.starters, p, rules.flex_eligible)]
    if not eligible:
        return []

    # Builds the board.
    ids, vor, pidx, mu, sd = mdp._board(drafted)
    if not ids:
        return []
    pos_index = {p: i for i, p in enumerate(rules.positions)}

    # Best available at each open position.
    best_at: dict[str, int] = {}
    for p in eligible:
        hits = np.flatnonzero(pidx == pos_index[p])
        if hits.size:
            best_at[p] = int(hits[0])
    if not best_at:
        return []

    # Converts the current and later picks to "field" pick numbers that skip
    # your own picks.
    now = field_pick_index(float(my_remaining_picks[0]), mdp.my_picks)
    future = [field_pick_index(int(t), mdp.my_picks) for t in my_remaining_picks[1:]]
    counts0 = [int(state_counts.get(p, 0)) for p in rules.positions]

    # On the last pick it takes the best available.
    if not future:
        rows = [ActionValue(p, ids[i], float(vor[i]), 0.0, float(vor[i]), 0.0, 0.0)
                for p, i in best_at.items()]
    else:
        # For each option it takes that player and calculates the expected
        # VOR from the rest of the draft.
        surv = survival_table(mu, sd, future, now)
        rows = []
        for p, i in best_at.items():
            keep = np.ones(len(ids), dtype=bool)
            keep[i] = False
            c0 = list(counts0)
            c0[pos_index[p]] += 1
            graph = StateGraph(c0, rules, len(future))
            cont = continuation_value(vor[keep], pidx[keep], surv[:, keep], c0, rules,
                                      graph=graph)
            rows.append(ActionValue(position=p, player_id=ids[i],
                                    immediate_vor=float(vor[i]),
                                    continuation_value=cont,
                                    total_value=float(vor[i]) + cont,
                                    regret=0.0, std_error=0.0))

    # Sorts best first and records how far each option is behind that one.
    rows.sort(key=lambda a: a.total_value, reverse=True)
    best = rows[0].total_value
    for a in rows:
        a.regret = a.total_value - best
    return rows
