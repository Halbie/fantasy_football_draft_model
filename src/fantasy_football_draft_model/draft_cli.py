"""
draft_cli.py: A live draft board that runs in the terminal. It tells you who
to take with each pick and what it costs you to wait until your next pick.

How to run it:
    ff-draft --slot x                   # you pick xth
    ff-draft --slot x --adp my_adp.csv  # uses your own ADP file (name, adp, adp_stdev)
    ff-draft --board output/draft_board_2026.csv --teams y --slot x  # y teams

It shows the best position to take right now, and how many points you'd lose over
the rest of your starting lineup by taking a different one. It also shows how much
worse the best player at each position will probably be by your next pick, as well
as the odds each player lasts until then.

The recommendations only cover your starting lineup. Once it's full, it just lists
the best players available.

Commands once it's running:
    list [POS]            everything above, or just one position
    rec                   just the recommendation
    draft <name> me       draft a player to your team
    draft <name> opp      mark a player drafted by someone else
    undo                  undo the last pick
    roster                show your roster and its total VOR
    quit
"""
from __future__ import annotations
import argparse
import difflib
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from rich import box

from fantasy_football_draft_model import paths
from fantasy_football_draft_model.config import DEFAULT_TEAMS, ROSTER_SPOTS, STARTERS
from fantasy_football_draft_model.valuation import (
    apply_availability_discount, draftable_pool_size, tier_board,
)
from fantasy_football_draft_model.draft_mdp import (
    AvailabilityModel,
    DraftMDP,
    my_pick_numbers,
    needs_slot,
    field_pick_index,
    market_availability,
    rank_based_availability,
    remaining_starter_picks,
    rules_from_starters,
    survival_prob,
)

console = Console()

OUT_DIR = paths.OUT_DIR


def tier_label(tier) -> str:
    """Labels a player's tier."""
    try:
        t = int(tier)
    except (TypeError, ValueError):
        return "--"
    return f"T{t}" if t > 0 else "--"


BOARD_RE = re.compile(r"^draft_board_(\d{4})\.csv$")


def newest_board() -> str | None:
    """Finds the board from the most recent season in output/."""
    found = []
    for path in glob.glob(os.path.join(OUT_DIR, "draft_board_*.csv")):
        m = BOARD_RE.match(os.path.basename(path))
        if m:
            found.append((int(m.group(1)), path))
    return max(found)[1] if found else None


def blend_for(board_path: str) -> str | None:
    """Finds the blended board saved next to this one, which has each player's
    ADP. It drafts from the full board, as the blended one only has
    players included in the market ranking."""
    m = BOARD_RE.match(os.path.basename(board_path))
    if not m:
        return None
    path = os.path.join(os.path.dirname(board_path),
                        f"draft_board_{m.group(1)}_blended.csv")
    return path if os.path.exists(path) else None


class Draft:
    """Keeps track of who's been taken, your roster, and what to do next."""
    def __init__(self, board_path, teams, slot, adp_path=None, rounds=15,
                 starters=None, blend_path=None):
        self.board = pd.read_csv(board_path)
        self.board["drafted_by"] = None
        # Adds the market columns from the blended draft board.
        if blend_path:
            blend = pd.read_csv(blend_path)
            cols = [c for c in ("adp", "market_rank", "blend_rank", "injury")
                    if c in blend.columns]
            if cols:
                self.board = self.board.merge(
                    blend[["name"] + cols].drop_duplicates(subset=["name"]),
                    on="name", how="left", suffixes=("", "_blend"))

        self.teams = teams
        self.slot = slot
        self.rounds = rounds
        self.starters = dict(STARTERS if starters is None else starters)
        self.log = []

        # Takes games away from players who are already hurt on draft day.
        # Re-sorts the board.
        self.board, self.availability = apply_availability_discount(self.board)
        if self.availability["n_discounted"]:
            self.board = self.board.sort_values(
                ["vor", "vor_full"], ascending=False).reset_index(drop=True)
            # Makes new tiers to match the new order.
            self.board["tier"] = tier_board(
                self.board, value_col="vor",
                pool_size=draftable_pool_size(self.teams),
                enforce_monotone=False)
        # Saves source of ADP.
        self._adp_from_file = os.path.basename(adp_path) if adp_path else None
        self._blend_name = os.path.basename(blend_path) if blend_path else None
        # Saves each recommendation until the next pick. You can type `list` again
        # and get an instant response.
        self._cache: dict = {}
        self._cache_at = None

        if adp_path:
            # Uses your unique ADP file if you gave it one.
            adp_df = pd.read_csv(adp_path)
            self.board = self.board.drop(columns=[c for c in ("adp", "adp_stdev")
                                                   if c in self.board.columns])
            self.board = self.board.merge(adp_df[["name", "adp", "adp_stdev"]], on="name", how="left")

        # Predicts when each player will get drafted based on ADP.
        for col in ("adp", "adp_stdev", "market_rank"):
            if col not in self.board.columns:
                self.board[col] = float("nan")
        # Ranks players by ADP if there's no market rank.
        mkt_rank = self.board["market_rank"]
        if mkt_rank.isna().all():
            mkt_rank = self.board["adp"].rank(method="first")
        kernel = market_availability(self.board["adp"].to_numpy(dtype=float),
                                     mkt_rank.to_numpy(dtype=float))

        self.market_kernel = kernel
        self.n_adp_saturated = 0
        self.n_adp_market = 0
        if kernel is not None:
            self.n_adp_market = int((kernel.source == "adp").sum())
            self.n_adp_saturated = int((kernel.source == "rank").sum())
            self.board["adp"] = kernel.expected_pick
            self.board["market_source"] = kernel.source
            # Uses the spread from the ADP file.
            self.board["adp_stdev"] = self.board["adp_stdev"].fillna(
                pd.Series(kernel.sigma, index=self.board.index))
        else:
            # Uses our own board if there's no market data, adjusted for position.
            rank = self.board["vor"].rank(ascending=False, method="first")
            fallback = rank_based_availability(
                self.board.index, rank,
                positions=self.board["pos"].tolist(),
                pool_size=draftable_pool_size(self.teams))
            self.board["adp"] = pd.Series(
                {i: fallback.expected_pick[i] for i in self.board.index})
            self.board["market_source"] = "board"
            self.board["adp_stdev"] = self.board["adp_stdev"].fillna(
                pd.Series({i: fallback.sigma[i] for i in self.board.index}))

        # Describes the ADP source in words.
        if kernel is None:
            self.adp_source = None
        elif self._adp_from_file:
            self.adp_source = f"{self._adp_from_file} (name, adp, adp_stdev)"
        else:
            extrap = (f", {self.n_adp_saturated} past its ADP ceiling and placed by "
                      f"market rank" if self.n_adp_saturated else "")
            n_un = int((kernel.source == "unranked").sum())
            self.adp_source = (f"{self._blend_name} — real ADP for {self.n_adp_market} of "
                               f"{len(self.board)} players{extrap}, {n_un} unranked by the "
                               f"market and placed past its list; spread modelled")
        self.adp_is_real = self.adp_source is not None

        # Sets up the draft policy, using player names.
        self.rules = rules_from_starters(
            self.starters,
            positions=tuple(sorted(self.board["pos"].dropna().unique())),
        )
        self.mdp = DraftMDP(
            players={
                r["name"]: {"pos": r["pos"], "vor": float(r["vor"])}
                for _, r in self.board.iterrows()
            },
            availability=AvailabilityModel(
                expected_pick=dict(zip(self.board["name"], self.board["adp"])),
                sigma=dict(zip(self.board["name"], self.board["adp_stdev"])),
                is_real_adp=self.adp_is_real,
            ),
            rules=self.rules,
            my_picks=self.my_pick_numbers(),
        )

    # Clears the saved results after every pick.
    def _invalidate(self):
        self._cache = {}
        self._cache_at = None

    def _memo(self, key, fn):
        """Reuses a saved result if there hasn't been a new pick."""
        if self._cache_at != len(self.log):
            self._cache = {}
            self._cache_at = len(self.log)
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def drafted_names(self) -> set:
        return set(self.board.loc[self.board.drafted_by.notna(), "name"])

    def my_counts(self) -> dict:
        mine = self.board[self.board.drafted_by == "me"]
        return mine["pos"].value_counts().to_dict()

    def starters_full(self) -> bool:
        counts = self.my_counts()
        return not any(
            needs_slot(counts, self.starters, p, self.rules.flex_eligible)
            for p in self.rules.positions
        )

    def my_pick_numbers(self) -> list:
        """Lists all of your picks in a snake draft format."""
        return my_pick_numbers(self.teams, self.slot, self.rounds)

    def my_remaining_starter_picks(self) -> list:
        """Lists your upcoming picks, up to the number of starting spots you
        still have to fill."""
        upcoming = [p for p in self.my_pick_numbers() if p >= self.current_pick()]
        return remaining_starter_picks(
            upcoming, self.my_counts(), self.starters, self.rules.flex_eligible)

    def recommendation(self):
        """Gets a recommendation for your next pick."""
        if self.starters_full():
            return []
        picks = self.my_remaining_starter_picks()
        if not picks:
            return []
        return self._memo(
            "rec", lambda: self.mdp.recommend(self.drafted_names(), self.my_counts(), picks)
        )

    def current_pick(self):
        return len(self.log) + 1

    def my_next_pick(self):
        cp = self.current_pick()
        for p in self.my_pick_numbers():
            if p >= cp:
                return p
        return cp

    def survival_target(self):
        """Finds your next pick, which the odds of each player lasting are based on."""
        cp = self.current_pick()
        if self.my_next_pick() != cp:
            return self.my_next_pick()
        later = [p for p in self.my_pick_numbers() if p > cp]
        return later[0] if later else cp

    def find_player(self, name):
        """Finds a player by name. It can adjust to typos."""
        avail = self.board[self.board.drafted_by.isna()]
        matches = avail[avail.name.str.lower() == name.lower()]
        if len(matches):
            return matches.index[0]
        close = difflib.get_close_matches(name, avail.name.tolist(), n=1, cutoff=0.5)
        if close:
            return avail[avail.name == close[0]].index[0]
        return None

    def draft(self, name, by):
        idx = self.find_player(name)
        if idx is None:
            console.print(f"[red]No available player matches '{name}'.[/red]")
            return
        self.board.loc[idx, "drafted_by"] = by
        self.log.append(idx)
        self._invalidate()
        console.print(f"[green]{'YOU' if by=='me' else 'OPP'} drafted {self.board.loc[idx,'name']}[/green] "
                       f"(pick #{self.current_pick()-1})")

    def undo(self):
        if not self.log:
            console.print("[yellow]Nothing to undo.[/yellow]")
            return
        idx = self.log.pop()
        name = self.board.loc[idx, "name"]
        self.board.loc[idx, "drafted_by"] = None
        self._invalidate()
        console.print(f"[yellow]Undid pick: {name}[/yellow]")

    def available(self, pos=None):
        """Lists every player left, with the odds he lasts until your next pick."""
        df = self.board[self.board.drafted_by.isna()].copy()
        if pos:
            df = df[df.pos == pos.upper()]
        if not len(df):
            df["surv"] = np.empty(0, dtype=float)
            return df
        df["surv"] = survival_prob(
            df["adp"].to_numpy(dtype=float),
            df["adp_stdev"].to_numpy(dtype=float),
            field_pick_index(self.survival_target(), self.my_pick_numbers()),
            given_available_at=field_pick_index(self.current_pick(),
                                                self.my_pick_numbers()),
        )
        return df.sort_values("vor", ascending=False)

    def show_recommendation(self):
        """Shows the pick recommendation. "Regret" is how many points you'd lose over
        the rest of your starting lineup by taking that position instead."""
        if self.starters_full():
            console.print("[yellow]Starting lineup full — the policy's horizon is done; "
                           "remaining picks fall back to best available by VOR.[/yellow]")
            return
        rec = self.recommendation()
        if not rec:
            console.print("[yellow]No legal action left for the policy.[/yellow]")
            return
        picks = self.my_remaining_starter_picks()
        nxt = f"#{picks[1]}" if len(picks) > 1 else "none — last starter pick"
        t = Table(box=box.SIMPLE_HEAVY,
                  title=f"Policy recommendation for your pick #{picks[0]} "
                        f"(you pick again at {nxt})")
        for col in ["Pos", "Take", "VOR now", "Rest of draft", "Total", "Regret", "+/- MC"]:
            t.add_column(col)
        for a in rec:
            t.add_row(a.position, str(a.player_id), f"{a.immediate_vor:+.1f}",
                       f"{a.continuation_value:+.1f}", f"{a.total_value:+.1f}",
                       "—" if a.regret == 0 else f"{a.regret:+.1f}",
                       f"{a.std_error:.1f}")
        console.print(t)
        if not self.adp_is_real:
            console.print("[yellow]Planning against a rank-based pseudo-ADP, not real market "
                           "data — treat the regret column as directional.[/yellow]")

    def show_decay(self):
        """Shows how much worse the best player at each position will probably be
        when you pick next."""
        picks = self.my_remaining_starter_picks()
        if len(picks) < 2:
            return
        curve = self._memo(
            "decay", lambda: self.mdp.scarcity_curve(self.drafted_names(), picks[0], picks[1])
        )
        if not curve:
            return
        t = Table(box=box.SIMPLE_HEAVY, title=f"Cost of waiting until pick #{picks[1]}")
        for col in ["Pos", "Best now", f"E(best at #{picks[1]})", "Decay"]:
            t.add_column(col)
        for pos, (now, later) in sorted(curve.items(), key=lambda kv: kv[1][0] - kv[1][1], reverse=True):
            t.add_row(pos, f"{now:+.1f}", f"{later:+.1f}", f"{now - later:.1f}")
        console.print(t)

    def show_list(self, pos=None, n=20):
        """Shows your recommended pick, the cost of waiting until your next pick,
        and the best players available."""
        self.show_recommendation()
        if pos is None:
            self.show_decay()
        df = self.available(pos).head(n)
        t = Table(box=box.SIMPLE_HEAVY, title=f"Best Available{' — ' + pos.upper() if pos else ''}  "
                                               f"(still there at #{self.survival_target()})")
        has_mkt = "market_rank" in df.columns
        cols = ["#", "Player", "Pos", "Tier", "Proj", "Floor/Ceil", "VOR"]
        if has_mkt:
            cols.append("Mkt")
        cols.append(f"Surv%{'' if self.adp_is_real else ' (est.)'}")
        for col in cols:
            t.add_column(col)
        for i, (_, r) in enumerate(df.iterrows(), 1):
            row = [str(i), r["name"], r["pos"], tier_label(r["tier"]),
                   f"{r['proj_points']:.1f}", f"{r['floor_points']:.0f}/{r['ceil_points']:.0f}",
                   f"{r['vor']:+.1f}"]
            if has_mkt:
                row.append("—" if pd.isna(r.get("market_rank")) else f"{int(r['market_rank'])}")
            row.append(f"{r['surv']*100:.0f}%")
            t.add_row(*row)
        console.print(t)

    def show_roster(self):
        mine = self.board[self.board.drafted_by == "me"].sort_values("vor", ascending=False)
        t = Table(box=box.SIMPLE_HEAVY, title="My Roster")
        for col in ["Player", "Pos", "Tier", "Proj", "VOR"]:
            t.add_column(col)
        for _, r in mine.iterrows():
            t.add_row(r["name"], r["pos"], tier_label(r["tier"]),
                       f"{r['proj_points']:.1f}", f"{r['vor']:+.1f}")
        console.print(t)
        console.print(f"[bold]Portfolio VOR: {mine['vor'].sum():+.1f}[/bold]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", default=None,
                    help="Draft board CSV. Defaults to the newest season's full board "
                         "in output/, plus the market columns from its blended board "
                         "if there is one.")
    ap.add_argument("--teams", type=int, default=DEFAULT_TEAMS)
    ap.add_argument("--slot", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=ROSTER_SPOTS,
                    help=f"Total rounds in the draft (default {ROSTER_SPOTS}, from "
                         f"config.ValuationConfig.default_roster_spots). The policy's own "
                         f"horizon is the starting lineup regardless; this sets the pick "
                         f"schedule.")
    ap.add_argument("--adp", default=None)
    args = ap.parse_args()

    # Finds the draft board.
    board_path = args.board or newest_board()
    if board_path is None:
        console.print("[red]No draft board found in output/. Run `ff-board` first "
                       "(or pass --board <path>).[/red]")
        sys.exit(1)
    if not os.path.exists(board_path):
        console.print(f"[red]No such board: {board_path}[/red]")
        sys.exit(1)

    blend_path = blend_for(board_path)
    d = Draft(board_path, args.teams, args.slot, args.adp, rounds=args.rounds,
              blend_path=blend_path)
    console.print(f"[bold cyan]Draft loaded: {len(d.board)} players from "
                  f"{os.path.basename(board_path)}, {args.teams} teams, "
                  f"you pick from slot {args.slot}.[/bold cyan]")
    if d.adp_is_real:
        console.print(f"[cyan]Market: {d.adp_source}[/cyan]")
    else:
        console.print("[yellow]No ADP available — survival % uses a rank-based pseudo-ADP, "
                       "not real market data. Pass --adp yourfile.csv, or rebuild with "
                       "`ff-board --market ... --market-details ...` so the blended "
                       "board carries one.[/yellow]")
    console.print("Commands: list [POS] | rec | draft <name> me|opp | undo | roster | quit\n")

    # Always waits for your next command.
    d.show_list()
    while True:
        try:
            cmd = console.input("[bold]> [/bold]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not cmd:
            continue
        parts = cmd.split()
        op = parts[0].lower()
        if op == "quit":
            break
        elif op == "list":
            d.show_list(parts[1] if len(parts) > 1 else None)
        elif op == "rec":
            d.show_recommendation()
        elif op == "roster":
            d.show_roster()
        elif op == "undo":
            d.undo()
        elif op == "draft" and len(parts) >= 3:
            by = parts[-1].lower()
            name = " ".join(parts[1:-1])
            if by not in ("me", "opp"):
                console.print("[red]Use: draft <name> me|opp[/red]")
                continue
            d.draft(name, by)
        else:
            console.print("[red]Unknown command. Use: list [POS] | rec | draft <name> me|opp | undo | roster | quit[/red]")


if __name__ == "__main__":
    main()
