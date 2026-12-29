"""Generate the parity fixtures the browser's view layer is tested against.

    ff-fixtures        # or: python -m fantasy_football_draft_model.warroom.fixtures

`web/draftview.js` re-expresses decision rules that live in `fantasy_football_draft_model`.
A re-expression can drift, so it is pinned: this module writes draft states and
the answers Python gives for them into `web/fixtures/`, and `test_parity.mjs`
asserts the JavaScript reproduces them.

**The tolerance is 1e-9, and that is the point of the closed form.** The old
fixture suite could only check the rollout STATISTICALLY -- two Monte Carlo
estimates of the same quantity differ, so the test could assert a distribution
matched and never that an answer did. With `exact_policy` there is one number
on each side and they either agree to floating-point or the port is wrong.

The states come from letting the field draft off its own ADP, not from random
subsets: an arbitrary set of missing players is not a board any draft produces,
and a port's bugs live in the states it will actually see.
"""
from __future__ import annotations

import json
import os

import numpy as np

from fantasy_football_draft_model import paths
from fantasy_football_draft_model.draft_mdp import (
    AvailabilityModel, DraftMDP, expected_kth_best, field_pick_index, my_pick_numbers,
    rules_from_starters, survival_prob,
)
from fantasy_football_draft_model.exact_policy import recommend_exact
from fantasy_football_draft_model.research.exact_vs_rollout import load_board, sample_states

POSITIONS = ("QB", "RB", "WR", "TE")
STARTERS = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1}
FIXTURE_DIR = os.path.join(paths.WEB_DIR, "fixtures")


def _player_rows(board):
    # FULL precision, deliberately. Rounding here makes the fixture and the
    # Python that generated its answers disagree about the inputs, and the
    # resulting 1e-5 mismatch reads as a port bug rather than as the rounding
    # it actually is -- which is a slow afternoon.
    return [{"n": r["name"], "p": r["pos"], "v": float(r["vor"]),
             "adp": float(r["adp"]), "sd": float(r["adp_stdev"])}
            for _, r in board.iterrows()]


def survival_cases(board, n: int = 400, seed: int = 3) -> list[dict]:
    """(mu, sigma, now, target) -> survival, across the whole usable z range.

    Deliberately includes the extremes: players whose expected pick is far
    behind the current one (the conditioning case the unconditional form gets
    catastrophically wrong) and far ahead of it (where the table's top edge
    saturates to log 1).
    """
    rng = np.random.default_rng(seed)
    mu = board["adp"].to_numpy(float)
    sd = board["adp_stdev"].to_numpy(float)
    out = []
    for _ in range(n):
        i = int(rng.integers(len(mu)))
        now = float(rng.integers(1, 220))
        target = now + float(rng.integers(0, 40))
        out.append({"mu": float(mu[i]), "sd": float(sd[i]), "now": now, "target": target,
                    "surv": float(survival_prob(np.array([mu[i]]), np.array([sd[i]]),
                                                target, now)[0])})
    return out


def kth_best_cases(n: int = 60, seed: int = 5) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        m = int(rng.integers(1, 40))
        vor = np.sort(rng.uniform(0, 200, m))[::-1]
        surv = rng.uniform(0, 1, m)
        k = int(rng.integers(1, min(4, m) + 1))
        out.append({"vor": [float(x) for x in vor], "surv": [float(x) for x in surv],
                    "k": k, "expected": float(expected_kth_best(vor, surv, k))})
    return out


def policy_cases(board, teams: int = 12, per_slot: int = 8, seed: int = 11) -> list[dict]:
    rules = rules_from_starters(STARTERS, positions=POSITIONS)
    rounds = sum(STARTERS.values())
    rng = np.random.default_rng(seed)
    players = {r["name"]: {"pos": r["pos"], "vor": float(r["vor"])}
               for _, r in board.iterrows()}
    avail = AvailabilityModel(expected_pick=dict(zip(board["name"], board["adp"])),
                              sigma=dict(zip(board["name"], board["adp_stdev"])),
                              is_real_adp=True)
    out = []
    for slot in range(1, teams + 1):
        picks = my_pick_numbers(teams, slot, rounds)
        mdp = DraftMDP(players=players, availability=avail, rules=rules, my_picks=picks)
        for drafted, counts, remaining in sample_states(board, rng, teams, slot,
                                                        rounds, per_slot):
            rows = recommend_exact(mdp, drafted, counts, remaining)
            if not rows:
                continue
            out.append({
                "teams": teams, "slot": slot, "rounds": rounds,
                "drafted": sorted(drafted), "counts": counts,
                "remainingPicks": [int(t) for t in remaining],
                "myPicks": picks,
                "expected": [{"position": a.position, "player": a.player_id,
                              "immediate": a.immediate_vor,
                              "continuation": a.continuation_value,
                              "total": a.total_value} for a in rows],
            })
    return out


def scarcity_cases(board, teams: int = 12, n: int = 60, seed: int = 13) -> list[dict]:
    """`scarcityCurve` is `expected_kth_best` composed with the survival table
    on the FIELD's pick axis. It gets its own fixture because the composition
    is where the axis bug lived: shifting only the target and not the origin
    drifts the two ends of the window apart by the picks already made."""
    rng = np.random.default_rng(seed)
    rounds = sum(STARTERS.values())
    rows = _player_rows(board)
    out = []
    for _ in range(n):
        slot = int(rng.integers(1, teams + 1))
        picks = my_pick_numbers(teams, slot, rounds)
        j = int(rng.integers(0, len(picks) - 1))
        cur, tgt = picks[j], picks[j + 1]
        gone = set(rng.choice([r["n"] for r in rows],
                              size=int(rng.integers(0, min(120, len(rows)))),
                              replace=False))
        pool = [r for r in rows if r["n"] not in gone]
        now_f = field_pick_index(float(cur), picks)
        tgt_f = field_pick_index(float(tgt), picks)
        curve = {}
        for pos in POSITIONS:
            ids = sorted([r for r in pool if r["p"] == pos], key=lambda r: -r["v"])[:120]
            if not ids:
                continue
            vor = np.array([r["v"] for r in ids])
            mu = np.array([r["adp"] for r in ids])
            sd = np.array([r["sd"] for r in ids])
            surv = survival_prob(mu, sd, tgt_f, now_f)
            curve[pos] = {"now": float(vor[0]),
                          "later": float(expected_kth_best(vor, surv, 1)),
                          "best": ids[0]["n"]}
        out.append({"teams": teams, "slot": slot, "currentPick": int(cur),
                    "targetPick": int(tgt), "myPicks": picks,
                    "gone": sorted(gone), "expected": curve})
    return out


def main() -> None:
    board = load_board()
    os.makedirs(FIXTURE_DIR, exist_ok=True)
    bundles = {
        "players.json": _player_rows(board),
        "survival.json": survival_cases(board),
        "kth_best.json": kth_best_cases(),
        "policy.json": policy_cases(board),
        "scarcity.json": scarcity_cases(board),
    }
    for name, data in bundles.items():
        path = os.path.join(FIXTURE_DIR, name)
        with open(path, "w") as f:
            json.dump(data, f, separators=(",", ":"))
        print(f"  {name:16s} {len(data):5d} cases  {os.path.getsize(path):>9,} bytes")
    print(f"\nfixtures in {FIXTURE_DIR}")
    print("run `node --test web/` (or node web/test_parity.mjs) to check the port")


if __name__ == "__main__":
    main()
