"""market_blend.py: Combine my board's ranking with the market's (ADP).

    from fantasy_football_draft_model.market_blend import load_market, add_blend_rank
    market = load_market("data_cache/adp_2026_espn_adp_ppr.tsv")
    blended, report = add_blend_rank(board, market)

Over six seasons (2020-2025) the board lost to ADP head to head in five of
six years. But, using a pooled regression with ADP already in it, board rank came
in at t = +5.36 (standard errors clustered by player).
So I used the board to correct the market, not replace it entirely. Full results are
in docs/results.md.

I used a blend of 0.40 * board_rank + 0.60 * market_rank

With each year held out, the blend beat pure ADP in five of six seasons.
The exception was 2021, almost all of it because of one player, Deshaun Watson.
Watson ranked 15th in my board but he never ended up playing.

How the blend works:
1. Create a shared universe: The board has over 500 players and the market around 300, so
   their raw ranks aren't on the same scale. Both are re-ranked over the
   players they share before blending.
2. Dampen QB impact: The model was not as successful at predicting QB results.
   Therefore, QB gets half the board weight (TILT_DAMPING).
3. Add market-only players: Some players the market ranks but the board can't project
   (usually because they missed last season). I used their market
   rank and pushed down 60 spots (MARKET_ONLY_FADE), since over six seasons those
   players finished 37.4 PPR points of VOR below players drafted near them
   (t = -4.17). I exempt QBs, since the biggest positive surprises in that
   group were backup QBs.
4. Add board-only players: Some players are ranked by the board but not the market.
   They aren't blended and come straight back in `report["board_only"]`.

The 2026 market file is ESPN's average draft position.
"""
from __future__ import annotations

import os
import re
import unicodedata

import numpy as np
import pandas as pd

from fantasy_football_draft_model import valuation

# How much weight I gave the board in the blend (the market gets the rest).
# Chosen by leaving out one season at a time over 2020-2025 and picking the
# weight that did best on the held-out season.
BLEND_W = 0.40

# Per-position multiplier on the board's weight: Since QBs were harder to predict,
# the blend moves QBs half as far off the market.
# Positions not listed get full weight.
TILT_DAMPING = {"QB": 0.50}

# How many spots to push down a player the market ranks but the board can't
# project (usually because he missed last season). Over six seasons those
# players scored 37.4 PPR points of VOR less than players drafted near them
# (p < 0.001). I exempt QBs since the market underpriced these QBs, mainly backups who got a chance, as opposed to injured starters.
MARKET_ONLY_FADE = {"QB": 0, "RB": 60, "WR": 60, "TE": 60}

# Column names for the headerless market files, and positions.
MARKET_COLUMNS = ["name", "pos", "team", "market", "prev", "delta"]
POSITIONS = ["QB", "RB", "WR", "TE"]

# The board and the market files each say what team a player is on, and I
# compare the two to catch mistakes. Additionally, different sources use different abbreviations,
# so every abbreviation is mapped to one standard version before comparing.
# Old franchise codes (STL, OAK, SD) map to the team's current code.
TEAM_NORM = {
    "JAX": "JAC", "NOR": "NO", "SFO": "SF", "LVR": "LV", "LA": "LAR",
    "GNB": "GB", "KAN": "KC", "NWE": "NE", "TAM": "TB", "NWO": "NO",
    "STL": "LAR", "OAK": "LV", "SD": "LAC", "SDG": "LAC",
    "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU",
    "WSH": "WAS",
}
# Some sources use full team names instead of abbreviations.
TEAM_FULL = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAC",
    "Kansas City Chiefs": "KC", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LAR",
    "Las Vegas Raiders": "LV", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "Seattle Seahawks": "SEA", "San Francisco 49ers": "SF", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}


# Values that show up in a team column but aren't teams. ESPN lists unsigned
# players as "FA" (17 of them in 2026). These are treated the same as a blank team.
NON_TEAMS = {"FA", "F/A", "NONE", "-", "--", "N/A", "NA"}


def team_key(team) -> str:
    """One spelling for one franchise, from an abbreviation or a full name.

    Returns "" for a missing team or a placeholder like "FA".
    """
    # Missing values (None or pandas' NaN) mean no team.
    if team is None or (isinstance(team, float) and np.isnan(team)):
        return ""
    # Full names ("Buffalo Bills") map straight to an abbreviation.
    t = str(team).strip()
    if t in TEAM_FULL:
        return TEAM_FULL[t]
    # Otherwise it's an abbreviation. In which case, uppercase it, drop placeholders, and
    # translate alternate spellings. Anything not in TEAM_NORM is already
    # the standard spelling and passes through unchanged.
    t = t.upper()
    if t in NON_TEAMS:
        return ""
    return TEAM_NORM.get(t, t)

# Patterns used by key(): name suffixes like "Jr." and "III", and any
# character that isn't a lowercase letter or a space.
_SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")
_PUNCT = re.compile(r"[^a-z ]")

# Players whose names are spelled differently across sources, mapped to the
# board's (nflverse) spelling. Keys and values are already normalized by
# key(). Before adding ALIASES, Kenneth/Kenny Gainwell showed up as two different people,
# one market-only and one board-only, and never got blended.
ALIASES = {
    "joshuapalmer": "joshpalmer",
    "hollywoodbrown": "marquisebrown",
    "chigokonkwo": "chigoziemokonkwo",
    "camward": "cameronward",
    "gabedavis": "gabrieldavis",
    "camakers": "cameronakers",
    "mitchelltrubisky": "mitchtrubisky",
    "joshuadobbs": "joshdobbs",
    "nathanieldell": "tankdell",
    "jacorycroskeymerritt": "billcroskeymerritt",
    "kennethgainwell": "kennygainwell",
}


def key(name: str) -> str:
    """Normalize a player name for joining.

    Example: "Amon-Ra St. Brown" -> "amonrastbrown"
    """
    # Strip accents: split letters like "é" into "e" plus an accent mark,
    # and drop the accent marks.
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(c for c in s if not unicodedata.combining(c))
    # Lowercase, turn hyphens and periods into spaces, and drop apostrophes,
    # so "Ja'Marr" and "Jamarr" match.
    s = s.lower().replace("-", " ").replace(".", " ").replace("'", "")
    # Remove any other punctuation, then suffixes like "jr" and "iii".
    s = _SUFFIX.sub("", _PUNCT.sub("", s))
    # Remove all spaces, then apply any known alias.
    s = "".join(s.split())
    return ALIASES.get(s, s)


def load_market(path: str, source: str | None = None) -> pd.DataFrame:
    """Read a market file in the `data_cache/adp_*.tsv` schema.

    Six headerless tab-separated columns: name, pos, team, market, prev,
    delta. Only the order of the column is used, not the magnitude of ADP.

    Filtered to QB/RB/WR/TE: kickers and defenses are not a part of the project.
    """
    # Read the file, keep only the four skill positions, and add each
    # player's normalized name (`k`).
    m = pd.read_csv(path, sep="\t", header=None, names=MARKET_COLUMNS)
    m = m[m.pos.isin(POSITIONS)].copy()
    m["k"] = m["name"].map(key)

    # Two players with the same normalized name would make the join
    # ambiguous, so if that occurs, we stop with an error that names them.
    dupes = m[m.k.duplicated(keep=False)]
    if len(dupes):
        raise ValueError(
            "market file has duplicate players after name normalization: "
            + ", ".join(sorted(dupes["name"].unique()))
        )

    # Sort by the market column and number the players 1, 2, 3, ... This is
    # the market's rank over its whole list, which we will blend with the board.
    m = m.sort_values("market").reset_index(drop=True)
    m["market_rank_pool"] = np.arange(1, len(m) + 1)
    m["market_source"] = source or os.path.basename(path)
    return m


def add_blend_rank(board: pd.DataFrame, market: pd.DataFrame,
                   w: float = BLEND_W,
                   damping: dict | None = None,
                   carry_market_only: bool = True,
                   fade: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Blend the board's VOR ordering with a market ordering.

    Returns (blended, report).

    `blended` is the draftable board, sorted by `blend_rank`, carrying:
        source        "blend" for most players, "market-only" for players with no board rank
        board_rank    the board rank, recomputed over the shared set
                      (NaN for market-only players)
        market_rank   the market's rank on the shared scale
        blend_rank    rank of  w_pos * board_rank + (1 - w_pos) * market_rank,
                      where w_pos = w * damping.get(pos, 1.0)
        blend_score   the weighted sum, before ranking
        tilt          market_rank - board_rank. Positive = the board is
                      higher on this player than the market is (NaN for
                      market-only)
        move          blend_rank - market_rank. How far the board
                      moves the player off the market rank
        blend_w       the effective board weight used for that player's
                      position
    """
    # Check the settings. If weights are outside 0 to 1, the blend would extrapolate past one of the rankings, not blend them.
    if not 0.0 <= w <= 1.0:
        raise ValueError(f"blend weight must be in [0, 1], got {w}")
    damping = TILT_DAMPING if damping is None else damping
    fade = MARKET_ONLY_FADE if fade is None else fade
    for pos, lam in damping.items():
        if not 0.0 <= lam <= 1.0:
            raise ValueError(f"damping for {pos} must be in [0, 1], got {lam}")

    # Rank the board by value over replacement (VOR), best first. If a name appears twice, keep the
    # higher-valued one.
    b = board.sort_values("vor", ascending=False).reset_index(drop=True).copy()
    b["k"] = b["name"].map(key)
    b = b[~b.k.duplicated(keep="first")]
    b["board_rank_full"] = np.arange(1, len(b) + 1)

    # The players both sources rank.
    shared_keys = set(b.k) & set(market.k)

    # Join the shared players' board rows to their market rows. The market's
    # team column is renamed so it doesn't overwrite the board's.
    both = (b[b.k.isin(shared_keys)]
            .merge(market[["k", "market_rank_pool", "market", "market_source", "team"]]
                   .rename(columns={"team": "market_team"}), on="k")
            .reset_index(drop=True))
    # Cross check the teams. The board already has each player's current team
    # (set in roster.py, with last season's team kept as `prev_team`). The
    # market file names a team too, so if the two disagree something is probably wrong.
    # On the 2026 files this was not an issue.
    #
    # Older board files don't have a `prev_team` column. For those, last
    # season's team and `changed_team` are worked out here.
    both["market_team"] = both["market_team"].map(team_key)
    has_market_team = both["market_team"] != ""
    if "prev_team" not in both.columns:
        both["prev_team"] = both["team"].map(team_key)
        both["changed_team"] = (has_market_team &
                                (both["prev_team"] != both["market_team"]))
    both["team_source_conflict"] = (has_market_team &
                                    (both["team"].map(team_key) != both["market_team"]))

    # Re-rank both sides over just the shared players. The board's raw ranks
    # go 1 to 579 and the market's 1 to about 280, so they aren't on the same
    # scale until both are renumbered 1, 2, 3, ... over the same set. The
    # 0.40 weight was measured using this basis.
    both["board_rank"] = both["board_rank_full"].rank(method="first")
    both["market_rank"] = both["market_rank_pool"].rank(method="first")

    # Each player's board weight: BLEND_W, times the damping for his
    # position (1.0 if no damping for his position).
    both["blend_w"] = w * both["pos"].map(damping).fillna(1.0)

    # The blend is a weighted average of the two ranks. Lower is better.
    both["blend_score"] = (both["blend_w"] * both["board_rank"]
                           + (1.0 - both["blend_w"]) * both["market_rank"])

    # Tilt: how much higher the board is on a player than the market is.
    # Positive means the board ranks him higher than the market
    both["tilt"] = both["market_rank"] - both["board_rank"]
    both["source"] = "blend"

    # Players the market ranks but aren't on the board.
    n_shared = len(both)
    market_only = (market[~market.k.isin(shared_keys)]
                   .sort_values("market_rank_pool")
                   .reset_index(drop=True))

    # Brings market-only players onto the board so they can still be drafted.
    # In case there's no such players, `carried` starts as an empty frame with the right columns.
    carried = market_only.iloc[:0]
    if carry_market_only and len(market_only) and n_shared:
        carried = market_only.copy()
        # Rescale the market rank from the market's full list onto the
        # shared scale (e.g. 100th of 281 becomes about 88th of 246).
        # This assumes market-only players are spread evenly through the market's list,
        # but most of them are at the bottom, so the few early ones get about a 12 spot
        # head start. The 60 spot fade was tuned using this formula, so it absorbs that.
        # There are no board rankings, so the board columns are left blank.
        implied = carried["market_rank_pool"] / len(market) * n_shared
        carried["market_rank"] = implied
        carried["board_rank"] = np.nan
        carried["tilt"] = np.nan
        carried["blend_w"] = np.nan
        carried["blend_score"] = implied + carried["pos"].map(fade).fillna(0.0)
        carried["source"] = "market-only"
        # With no board row, the market file is the only team source, so
        # there's nothing to cross-check or compare to last season.
        carried["market_team"] = carried["team"].map(team_key)
        carried["prev_team"] = pd.NA
        carried["changed_team"] = False
        carried["team_source_conflict"] = False

    # Combine blended and carried players, rank everyone by blend score, and
    # record how far each player moved from his market rank.
    out = pd.concat([both, carried], ignore_index=True, sort=False)
    out["blend_rank"] = out["blend_score"].rank(method="first")
    out["move"] = out["blend_rank"] - out["market_rank"]
    out = out.sort_values("blend_rank").reset_index(drop=True)

    # Recompute tiers in blend order.
    # tier_board fits value to the new order, meaning where the board and market
    # disagree, players flatten into the same tier.
    #
    # Skipped for boards without projections (my tests use tiny boards with
    # only name, pos, team and vor).
    if {"pos", "vor", "proj_games"} <= set(out.columns):
        out["tier"] = valuation.tier_board(out, value_col="vor",
                                           enforce_monotone=True)

    # Summary of what happened, for printing above the board and for tests.
    report = {
        "w": w,
        "damping": dict(damping),
        "fade": dict(fade),
        "n_board": len(b),
        "n_market": len(market),
        "n_shared": n_shared,
        "n_carried": len(carried),
        "board_only": (b[~b.k.isin(shared_keys)]
                       .sort_values("vor", ascending=False)
                       .reset_index(drop=True)),
        "market_only": market_only,
        "market_source": (market["market_source"].iloc[0] if len(market) else None),
        "n_changed_team": int(both["changed_team"].fillna(False).sum()),
        "team_conflicts": both.loc[both["team_source_conflict"],
                                   ["name", "pos", "team", "prev_team", "market_team"]]
                              .reset_index(drop=True),
    }
    return out, report


def format_report(report: dict) -> str:
    """A few lines of coverage and settings, for printing above a board."""
    # Line 1: which market file, the weights, and any damping.
    # Line 2: how many players each side had and how many were blended.
    damp = ", ".join(f"{p} x{l:.2f}" for p, l in sorted(report["damping"].items()))
    lines = [
        f"market: {report['market_source']}  (w = {report['w']:.2f} board / "
        f"{1 - report['w']:.2f} market"
        + (f"; tilt damped {damp}" if damp else "") + ")",
        f"board {report['n_board']} players, market {report['n_market']}, "
        f"blended on the {report['n_shared']} they share",
    ]
    # Market-only players: list the first 12 with their fade.
    mo = report["market_only"]
    if len(mo):
        fade = report["fade"]
        names = ", ".join(
            f"{r['name']} ({r.pos}{'' if not fade.get(r.pos) else f', +{fade[r.pos]}'})"
            for _, r in mo.head(12).iterrows())
        verb = (f"carried at market rank, faded per position ({report['n_carried']})"
                if report["n_carried"] else f"DROPPED ({len(mo)})")
        lines.append(f"board has no projection, {verb}: {names}")
    # Board-only players and the team-change count.
    bo = report["board_only"]
    if len(bo):
        lines.append(f"board ranks but the market does not ({len(bo)}): "
                     "unblended, see report['board_only']")
    lines.append(f"changed teams this offseason: {report.get('n_changed_team', 0)} "
                 f"of {report['n_shared']} blended (`changed_team`; `prev_team` is the "
                 f"offense their projection was built from)")
    # Team conflicts cause a "!!" line since they likely mean a data error that needs attention
    tc = report.get("team_conflicts")
    if tc is not None and len(tc):
        lines.append(f"!! {len(tc)} player(s) where the market and nflverse disagree on "
                     f"the team: " + ", ".join(
                         f"{r['name']} (board {r['team']}, market {r['market_team']})"
                         for _, r in tc.head(10).iterrows()))
    return "\n".join(lines)
