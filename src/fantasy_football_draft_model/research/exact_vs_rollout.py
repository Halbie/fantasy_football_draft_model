"""
exact_vs_rollout.py: Checks that exact_policy.py and draft_mdp.py recommend the same
players. draft_mdp.py estimates each pick by simulating drafts, and exact_policy.py
calculates it directly.

How to run it:
    python -m fantasy_football_draft_model.research.exact_vs_rollout --states 400 --sims 400

Reports:
1.  How often the two models recommend the same player, and whether it was close when they don't.
2.  Whether the simulations are off in one direction.
3.  How much faster the exact version is.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from fantasy_football_draft_model import paths
from fantasy_football_draft_model.config import STARTERS
from fantasy_football_draft_model.draft_mdp import (
    AvailabilityModel, DraftMDP, market_availability, my_pick_numbers, rules_from_starters,
)
from fantasy_football_draft_model.exact_policy import recommend_exact

POSITIONS = ("QB", "RB", "WR", "TE")


def load_board(season: int = 2026) -> pd.DataFrame:
    """Loads the draft board with ADP, the same way the draft tools do."""
    board = pd.read_csv(f"{paths.OUT_DIR}/draft_board_{season}.csv")
    blend = pd.read_csv(f"{paths.OUT_DIR}/draft_board_{season}_blended.csv")
    board = board.merge(blend[["name", "adp", "market_rank"]].drop_duplicates("name"),
                        on="name", how="left")
    board = board[board["pos"].isin(POSITIONS)].copy()
    kernel = market_availability(board["adp"].to_numpy(float),
                                 board["market_rank"].to_numpy(float))
    if kernel is not None:
        board["adp"] = kernel.expected_pick
        board["adp_stdev"] = kernel.sigma
    return board.dropna(subset=["vor", "adp", "adp_stdev"]).reset_index(drop=True)


def build_mdp(board: pd.DataFrame, teams: int, slot: int, n_sims: int, seed: int):
    """Sets up the draft policy for one draft slot."""
    starters = {p: STARTERS.get(p, 0) for p in POSITIONS}
    starters["FLEX"] = STARTERS.get("FLEX", 0)
    rules = rules_from_starters(starters, positions=POSITIONS)
    rounds = sum(starters.values())
    return DraftMDP(
        players={r["name"]: {"pos": r["pos"], "vor": float(r["vor"])}
                 for _, r in board.iterrows()},
        availability=AvailabilityModel(
            expected_pick=dict(zip(board["name"], board["adp"])),
            sigma=dict(zip(board["name"], board["adp_stdev"])),
            is_real_adp=True),
        rules=rules, n_sims=n_sims, seed=seed,
        my_picks=my_pick_numbers(teams, slot, rounds),
    ), rules, rounds


def sample_states(board, rng, teams, slot, rounds, n_states):
    """Makes realistic draft situations by having every team pick by ADP."""
    my_picks = set(my_pick_numbers(teams, slot, rounds))
    names = board["name"].to_numpy()
    adp = board["adp"].to_numpy(float)
    sd = board["adp_stdev"].to_numpy(float)
    pos = board["pos"].to_numpy()
    out = []
    while len(out) < n_states:
        # Shuffles the draft order a little each time.
        order = np.argsort(adp + rng.normal(0, np.maximum(sd, 1e-6)))
        drafted, counts, mine = set(), {p: 0 for p in POSITIONS}, []
        for pick in range(1, teams * rounds + 1):
            if pick in my_picks:
                mine.append(pick)
                remaining = [p for p in my_pick_numbers(teams, slot, rounds) if p >= pick]
                if len(out) < n_states and len(remaining) > 1:
                    out.append((set(drafted), dict(counts), list(remaining)))
                # Takes the next player by ADP for our own pick.
                avail = [i for i in order if names[i] not in drafted]
                if not avail:
                    break
                i = avail[0]
                drafted.add(names[i]); counts[pos[i]] += 1
            else:
                for i in order:
                    if names[i] not in drafted:
                        drafted.add(names[i]); break
    return out[:n_states]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--states", type=int, default=400)
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--teams", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    board = load_board()
    rng = np.random.default_rng(args.seed)
    rows, timings = [], {"rollout": 0.0, "exact": 0.0}

    # Asks both versions for a pick in each situation.
    for slot in range(1, args.teams + 1):
        mdp, rules, rounds = build_mdp(board, args.teams, slot, args.sims, seed=slot)
        states = sample_states(board, rng, args.teams, slot, rounds,
                               max(1, args.states // args.teams))
        for drafted, counts, remaining in states:
            t0 = time.perf_counter()
            mc = mdp.recommend(drafted, counts, remaining)
            timings["rollout"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            ex = recommend_exact(mdp, drafted, counts, remaining)
            timings["exact"] += time.perf_counter() - t0
            if not mc or not ex:
                continue
            mcv = {a.position: a for a in mc}
            exv = {a.position: a for a in ex}
            shared = set(mcv) & set(exv)
            gap = (mc[0].total_value - mc[1].total_value) if len(mc) > 1 else np.inf
            se = max((a.std_error for a in mc), default=0.0)
            rows.append({
                "picks_left": len(remaining),
                "same_player": mc[0].player_id == ex[0].player_id,
                "same_position": mc[0].position == ex[0].position,
                "mc_margin": gap,
                "mc_se": se,
                "within_se": gap <= 2 * se,
                **{f"d_{p}": mcv[p].continuation_value - exv[p].continuation_value
                   for p in shared},
            })

    # Compares their answers.
    df = pd.DataFrame(rows)
    diffs = pd.concat([df[c].dropna() for c in df.columns if c.startswith("d_")])
    n = len(df)
    agree = df["same_player"].mean()
    dis = df[~df["same_player"]]

    print("=" * 74)
    print("CLOSED-FORM CONTINUATION vs THE ROLLOUT IT REPLACES")
    print("=" * 74)
    print(f"\n{n} draft states, {args.sims} sims per rollout evaluation, "
          f"{args.teams} slots\n")
    print(f"  1. same player recommended     : {agree:6.1%}  ({n - len(dis)}/{n})")
    print(f"     same position               : {df['same_position'].mean():6.1%}")
    if len(dis):
        print(f"\n     of the {len(dis)} disagreements, the rollout could not itself")
        print(f"     separate the top two in {dis['within_se'].mean():.0%} of them")
        print(f"     (margin <= 2 x its own SE); median margin {dis['mc_margin'].median():.3f} VOR")
    print("\n  2. rollout minus exact, per action continuation")
    print(f"     mean   {diffs.mean():+.4f} VOR      (bias: should be ~0)")
    print(f"     SD     {diffs.std():.4f}")
    print(f"     |max|  {diffs.abs().max():.4f}")
    print(f"     mean |error| as a share of the rollout's own SE: "
          f"{(diffs.abs().mean() / max(df['mc_se'].mean(), 1e-9)):.2f}")
    print("\n  3. cost")
    print(f"     rollout {timings['rollout']:7.2f}s   exact {timings['exact']:7.2f}s   "
          f"speedup {timings['rollout'] / max(timings['exact'], 1e-9):.0f}x")
    print(f"\n  The rollout's SE averages {df['mc_se'].mean():.3f} VOR. The exact form has")
    print("  none: it is the same expectation, summed rather than sampled.")
    out = f"{paths.OUT_DIR}/exact_vs_rollout.csv"
    df.to_csv(out, index=False)
    print(f"\n  [wrote {out}]")


if __name__ == "__main__":
    main()
