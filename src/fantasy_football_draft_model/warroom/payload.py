"""Board CSVs -> players.json for warroom.html.

ONE ORDER, EVERYWHERE. The app draws the blended board, so every ordinal and
cardinal thing it shows has to be computed in blend order:

  * `tier` is cut by valuation.tier_board on THIS board, in THIS order, off
    the same fitted value the app displays. Taking it off
    draft_board_<season>.csv (tiered in VOR order) reproduces valuation.py's
    bug #2 -- measured at 18-25% order violations per position. Taking it off
    the blended csv is closer but still a seam: that fit ran over a different
    row set (market-only in, model-only tail out), so a few of its cuts land
    inside this board's plateaus. tier_board with enforce_monotone=False also
    RAISES if the values aren't non-increasing, which pins the invariant.

  * `v` is the position's own VOR curve laid onto the board's order -- the
    MONOTONE REARRANGEMENT (sort the position's values descending, assign the
    k-th to the k-th player in board order). Raw VOR is not monotone down a
    blend-ordered board (the market and the model disagree), so a board sorted
    by blend rank and a policy that argmaxes raw VOR name different players --
    measured on the 2026 board at 70% of position-states, median 6 board slots
    apart, max 40.

    NOT valuation._isotonic_decreasing, and the difference matters. Both impose
    the order; isotonic finds the least-squares monotone sequence, which POOLS
    each disagreement run to its mean. Inside the pipeline that is the right
    call -- the output is a tier id, and "one tier" is exactly what a pooled
    run means. Here the output is a name, and pooling destroys the very
    distinctions the tool exists to draw: on this board it produced identical
    values for 29 TEs, 21 RBs, 14 WRs and 11 QBs, leaving 17-24 distinct values
    across a position's top 60. The rearrangement preserves the value multiset,
    so the top 60 carries 56-59 distinct values and every cliff in the curve
    survives.

    It also overclaims less than it looks. It composes two claims each source
    actually makes -- "the k-th best WR is worth v_k" (the model's curve) and
    "this player is the k-th best WR" (the blend's ordering). It never asserts
    a value for a player that the model didn't measure for that slot.

Raw VOR is kept as `vraw` for the detail panel, and drives the bargain verdict.

AVAILABILITY. `proj_games` comes from durability_model's playing-time model,
which is deliberately blind to the current injury report -- that was measured
and the report lost every head-to-head as a predictor of a player's TYPICAL
season. It is not blind because the report is worthless; it is blind because
last season's availability already carries the same information about a
player's baseline.

A designation carried into draft day is a different object. It is not a
prediction about a typical season, it is an observation about THIS one: a man
on injured reserve on the day you draft is not going to play the games the
playing-time model expects of him. So the board takes a games deduction off
the designated players before anything ordinal is computed -- see
`GAMES_LOST_BY_DESIGNATION`.

The deduction hits the MODEL side of the blend only, and that asymmetry is the
point. ESPN's ADP already prices whatever the market knows about these men;
the model's own ranking is the half that was ignorant. Adjusting `vor`, then
re-deriving `board_rank` and re-scoring the same blend, corrects the ignorant
half and leaves the informed one alone.
"""
import sys
import json
import os
import numpy as np
import pandas as pd

SEASON = 2026
POS = ["QB", "RB", "WR", "TE"]

# ---- where the repo is ----------------------------------------------------
# One resolver for the whole package -- see fantasy_football_draft_model/paths.py for why this
# is not `os.path.dirname(__file__)` any more.
from fantasy_football_draft_model import paths
from fantasy_football_draft_model.valuation import (
    tier_board, draftable_pool_size, compute_tier_gaps, apply_availability_discount,
    GAMES_LOST_BY_DESIGNATION, _simulate_replacement_levels,
)
from fantasy_football_draft_model.draft_mdp import market_availability
from fantasy_football_draft_model import logphi_table
from fantasy_football_draft_model import blurbs as blurbs_mod
from fantasy_football_draft_model.config import (
    DEFAULT_CONFIG, DEFAULT_TEAMS, ROSTER_SPOTS, STARTERS,
)

ROOT = paths.ROOT
OUT = paths.OUT_DIR
PAYLOAD = os.path.join(OUT, "warroom_payload.json")

# The region the scouting notes are expected to cover. Only a reporting bound
# -- a blurb written for anyone gets shipped -- but the build says out loud how
# much of it is filled in, so "the top 200 have notes" is checked rather than
# remembered. See fantasy_football_draft_model/blurbs.py.
BLURB_SCOPE = 200


# ===========================================================================
# EVERY LEAGUE SIZE IS BUILT HERE, IN PYTHON. NONE OF IT IS BUILT IN THE PAGE.
# ===========================================================================
# The war room lets you change league size, and league size changes the board:
# VOR is a gap to replacement level, replacement level is simulated from
# teams x starters, and that gap is not a constant shift -- it lands
# differently on each position, so the board REORDERS. Sixteen teams moves the
# replacement back 21 points and the replacement tight end 10, which is why
# the top of the board swaps.
#
# There were two ways to make the setting honest and only one of them is
# allowed here.
#
# The tempting one is to recompute in the browser. The replacement simulation
# itself would port -- it is a greedy roster fill, no fitting, no sampling.
# But nothing downstream of it would stay put: a new VOR is a new board_rank,
# a new board_rank is a new blend_score, a re-sorted board is a new set of
# tier cuts, and `v` is the monotone rearrangement onto that order. Shipping
# that means shipping most of valuation.py AND market_blend.py -- the QB
# damping, the 60-spot blind-spot fade, compute_tier_gaps, the rearrangement
# -- into JavaScript. That is draftmath.js again, and the README's first
# claim is that it is gone.
#
# So every size is built here, by the same code, through the same ~30 gates,
# and the page switches between finished answers. The browser still holds no
# model. What it holds is more of the results.
#
# Starting lineup is deliberately NOT part of this. The cross-product of sizes
# and lineup shapes is not worth precomputing, and a lineup change is rare
# enough to be worth a rebuild -- config.ValuationConfig is where it lives.
#
# ONLY THE CONFIGURED SIZE SHIPS TODAY, AND THE REASON IS A REAL DEFECT.
# ---------------------------------------------------------------------
# Building all seven works and every one passes the gates below. What does NOT
# hold across them is an invariant that has to: WITHIN A POSITION, LEAGUE SIZE
# MUST NOT REORDER ANYBODY. Replacement level is constant within a position, so
# league size shifts every back's VOR by the same amount -- the model's opinion
# of RB1 vs RB2 cannot move, and the market's never moves. Measured on the 2026
# board, the blended order flipped 15 same-position pairs between 12 and 16
# teams anyway, 3 of them inside the top 60.
#
# The cause is that `market_blend.add_blend_rank` blends in RANK space. A rank
# gap is ordinal: one slot means the same thing whether the VOR gap is 0.1
# points or 30, and the number of slots between two backs depends on how many
# receivers happen to sit between them. League size moves those receivers.
#
#     12 teams  Bijan 0.4x1 + 0.6x2 = 1.60   Gibbs 0.4x3 + 0.6x1 = 1.80
#     16 teams  Bijan 0.4x1 + 0.6x2 = 1.60   Gibbs 0.4x2 + 0.6x1 = 1.40
#
# Bijan's VOR lead is +30.6 points at both sizes and the market has them 1 and
# 2 at both sizes. Jaxon Smith-Njigba moving is the entire difference.
#
# This is a pre-existing property of the blend, not of the revaluation -- it was
# simply unobservable while league size was fixed. Fixing it means changing the
# coordinate the blend combines in, which changes the shipped board and
# invalidates the leave-one-season-out weight of 0.40 until it is re-measured.
# That is a decision to make deliberately, with `ff-pooled` re-run, not a patch
# to slip in before a draft. So: one size ships, `_invariant_fails` below is the
# gate that stops the others coming back silently, and the machinery stays.
SHIP_ALL_SIZES = False
LEAGUE_SIZES = (8, 10, 12, 14, 16, 18, 20)


def _invariant_fails(built: dict, canonical_teams: int) -> list:
    """League size may reorder players ACROSS positions -- that is the whole
    point, scarcity is real -- but never WITHIN one. Within a position,
    replacement level is a constant, so every player's VOR moves by the same
    amount and neither the model's nor the market's ranking of two team-mates
    at the same position can change. Anything that reorders them is arithmetic
    on the coordinate rather than an opinion about football."""
    ref = built[canonical_teams][0]
    ref_order = {p: list(ref.loc[ref.pos == p].sort_values("rank")["name"])
                 for p in POS}
    out = []
    for teams, (board, _k, _a) in sorted(built.items()):
        if teams == canonical_teams:
            continue
        for p in POS:
            got = list(board.loc[board.pos == p].sort_values("rank")["name"])
            if got != ref_order[p]:
                moved = [n for n, m in zip(ref_order[p], got) if n != m]
                out.append(f"{teams} teams: {p} reorders {len(moved)} player(s) against the "
                           f"{canonical_teams}-team board (e.g. {', '.join(moved[:3])}) -- "
                           f"league size must not reorder within a position")
    return out


def _revalue(full: pd.DataFrame, teams: int) -> pd.DataFrame:
    """The board's replacement levels and VOR at a different league size.

    Same call `valuation.add_vor_and_tiers` makes when `ff-board` builds the
    CSV, on the same undiscounted projections -- so the size the CSV was built
    at reproduces the CSV's own numbers exactly, which `main` asserts before
    trusting any of this.
    """
    out = full.copy()
    levels = _simulate_replacement_levels(out, teams, STARTERS)
    out["replacement_pts"] = out["pos"].map(levels)
    out["vor"] = (out["proj_points"] - out["replacement_pts"]).round(1)
    return out


def _build(full: pd.DataFrame, blend_raw: pd.DataFrame, teams: int,
           verbose: bool = True):
    """One league size, end to end: revalue, re-blend, order, fit the curve,
    band, tier, price the market, and gate. Returns (board, kernel, avail,
    fails) -- `fails` non-empty means this size must not ship."""
    full = _revalue(full, teams)

    # market-only rows carry no projection and no VOR (2026: retired QBs, unsigned
    # free agents). They are dropped, not imputed -- same call market_blend makes
    # for the board_only file.
    blend = blend_raw[blend_raw.source == "blend"].copy()
    bcols = ["name", "blend_rank", "market_rank", "board_rank", "blend_w", "adp", "injury", "tier"]
    b = blend[bcols].drop_duplicates(subset=["name"]).rename(columns={"tier": "blend_tier"})
    df = full.merge(b, on="name", how="left")

    # ===========================================================================
    # AVAILABILITY: take the games a designated player is not going to play off
    # his projection, BEFORE anything ordinal is computed.
    # ===========================================================================
    # The deduction is stated assumptions about a designation, not measured
    # coefficients -- so the table is named in one place, printed on every build,
    # and shown to the reader in the app. It lives in `valuation.GAMES_LOST_BY_DESIGNATION` and the
    # arithmetic in `valuation.apply_availability_discount`, because `draft_cli.py`
    # applies the identical deduction. Two copies of it is how the two draft tools
    # in this repo end up putting different numbers on the same man on the same
    # morning -- which is what they did until the terminal board started calling
    # this too.
    df, avail = apply_availability_discount(df)
    if verbose and avail["n_discounted"]:
        print(f"availability: {avail['n_discounted']} designated players discounted "
              + ", ".join(f"{k} -{v:g}g" for k, v in GAMES_LOST_BY_DESIGNATION.items() if v))

    # ---- re-derive the blend on the adjusted values -----------------------------
    # add_blend_rank scores  blend_w * board_rank + (1 - blend_w) * market_rank,
    # and every one of those three columns is in the blended CSV -- so the blend is
    # reproducible here exactly, without rebuilding it (which would lose the QB
    # damping and the blind-spot fade baked into the stored weights).
    #
    # `board_rank` is the board's own VOR order over the shared universe. Sorting
    # by (-vor_full, board_rank) reproduces it exactly, which is asserted below;
    # sorting by (-vor, board_rank) is therefore the same ranking with the
    # discounted men moved to where their real projection puts them.
    shared = df[df.board_rank.notna()].copy()
    # Only at the CSV's own league size. `board_rank` in the blended file is the
    # order ff-board wrote, so it reproduces from that file's VOR and no other --
    # at a different size this frame is deliberately a different ordering, and
    # asserting the old one would be asserting that the revaluation did nothing.
    # `main` checks CSV-vs-config agreement separately, before any of this runs.
    if teams == DEFAULT_TEAMS:
        check = shared.sort_values(["vor_full", "board_rank"], ascending=[False, True])
        if not np.array_equal(check["board_rank"].to_numpy(), np.arange(1, len(check) + 1)):
            sys.exit("board_rank is not reproducible from (vor, board_rank) -- "
                     "the blended CSV and this script disagree about the board's order")

    shared = shared.sort_values(["vor", "board_rank"], ascending=[False, True]).reset_index(drop=True)
    shared["board_rank_adj"] = np.arange(1, len(shared) + 1)
    shared["blend_score"] = (shared["blend_w"] * shared["board_rank_adj"]
                             + (1.0 - shared["blend_w"]) * shared["market_rank"])
    # Re-seat them on the SAME blend_rank values the file already used, so the
    # market-only rows this payload drops keep their slots and the diff against the
    # previous board is exactly "who moved".
    seats = np.sort(shared["blend_rank"].to_numpy())
    shared = shared.sort_values(["blend_score", "blend_rank"]).reset_index(drop=True)
    shared["blend_rank_adj"] = seats
    moved = shared[shared.blend_rank_adj != shared.blend_rank]
    if verbose and len(moved):
        print(f"availability: {len(moved)} board slots moved; "
              f"largest {int((moved.blend_rank_adj - moved.blend_rank).abs().max())}")
    df = df.merge(shared[["name", "board_rank_adj", "blend_rank_adj"]], on="name", how="left")
    df["blend_rank"] = df["blend_rank_adj"]

    # ---- board order: the blend where it ranks him, model VOR below that -------
    blended = df[df.blend_rank.notna()].sort_values("blend_rank")
    tail = df[df.blend_rank.isna()].sort_values("vor", ascending=False)
    board = pd.concat([blended, tail], ignore_index=True)
    board["rank"] = np.arange(1, len(board) + 1)
    # Position rank, in the ONE order. This is the board's answer to "he's the
    # how-manyth receiver", so it is read off the board's order and nothing else --
    # deriving it from any other sort would put a second order on the page.
    board["pos_rank"] = board.groupby("pos").cumcount() + 1

    # ---- the curve: the position's own numbers, laid onto this board's order ---
    # ONE PERMUTATION, not one per column. The rearrangement is defined by the
    # ORDER of the position's VOR, and every projected quantity travels with the
    # row it belongs to. That matters: independently sorting floor and ceiling
    # would hand a player a floor from one man and a ceiling from another, and a
    # projection that had nothing to do with either.
    #
    # The claim it composes stays the same one each source actually makes -- "the
    # k-th best receiver projects for P_k, floor F_k, ceiling C_k, worth V_k"
    # (the model's curve) and "this man is the k-th best receiver" (the blend's
    # ordering). It never invents a number the model didn't measure for that slot.
    def rearrangement_order(values):
        """Indices that put `values` in non-increasing order, ties in input order."""
        return np.argsort(-np.asarray(values, dtype=float), kind="stable")

    # Columns that ride the curve. `vor` leads because it defines the order.
    # Floor and ceiling are deliberately NOT here -- see the band block below.
    CURVE_COLS = ["vor", "proj_points"]
    for col in CURVE_COLS:
        board[col + "_fit"] = np.nan
    for pos in POS:
        m = (board["pos"] == pos).to_numpy()
        order = rearrangement_order(board.loc[m, "vor"].to_numpy(float))
        for col in CURVE_COLS:
            board.loc[m, col + "_fit"] = board.loc[m, col].to_numpy(float)[order]
    board["v_fit"] = board["vor_fit"]

    # VOR is points minus a replacement level that is CONSTANT within a position,
    # so ordering by VOR and ordering by points are the same ordering, and the two
    # fitted columns differ by exactly that constant. Asserting it is what makes
    # "projected points and value are the same curve" a fact rather than a hope --
    # if it ever fails, the board is showing a projection and a value that describe
    # different players.
    for pos in POS:
        m = board["pos"] == pos
        repl = board.loc[m, "replacement_pts"].dropna().unique()
        if len(repl) != 1:
            sys.exit(f"{pos}: replacement level is not constant ({repl}) -- the fitted "
                     f"projection and the fitted value can no longer be the same curve")
        gap = (board.loc[m, "proj_points_fit"] - board.loc[m, "v_fit"] - repl[0]).abs().max()
        if gap > 1e-6:
            sys.exit(f"{pos}: fitted projection and fitted value disagree by {gap:.4f}")

    # ---- the band: HIS risk, re-anchored on the slot's projection -------------
    # The band is the one column that must NOT ride the rearrangement, and the
    # reason is the rule the rest of this file enforces, not an exception to it.
    #
    # The board is ordered by EXPECTED value. Anything the order is built from --
    # projection, VOR, rank -- has to be shown in that order, or the page argues
    # with itself. Uncertainty is not what the board is ordered by. It is the thing
    # that says why two men at the same value are different bets, and a floor and
    # ceiling taken off the k-th SLOT carry none of it: rearranged, the band was a
    # second copy of the value curve wearing a range's clothes. Every player at a
    # given slot got the same width, and the spread that actually distinguishes
    # them -- on this board, relative widths from 0.34 to 0.66 among the top 120,
    # nearly 2x between comparable men -- was flattened out of the display.
    #
    # So: keep HIS band, move it to his slot. The transform is the ratio, which
    #   * preserves his own floor/projection and ceiling/projection exactly, so
    #     his risk and his upside survive as HIS (asserted below to 1e-9);
    #   * preserves the skew -- a man whose upside runs further than his downside
    #     keeps that shape;
    #   * cannot break the bracket: floor <= projection <= ceiling holds for any
    #     positive scale, so the band can never contradict the number it surrounds;
    #   * cannot go negative, since his own floor never is;
    #   * is the same operation the availability discount above already applies to
    #     floor and ceiling, so the two do not fight.
    #
    # MEASURED, and the honest caveat. Across the board, band width scales with
    # level as width ~ proj^0.29 (0.41 over the top 120), not proj^1.0 -- so for a
    # man whose slot projection is far above his own, the ratio widens his band
    # more than the population would. In the region anyone drafts from that barely
    # bites: the scale is 0.88-1.28 over the top 120 (median 1.00), which moves the
    # width by a median 5.1 points, 7%. Deep in the tail it is large, and there it
    # is the SAFE direction to be wrong in -- a man the model can barely see keeps
    # a band that says so, instead of being handed a tight one around a slot
    # number that has nothing to do with him. An exponent fitted between the two
    # would buy a few points of width in the draftable rows at the cost of a power
    # law nobody can read off the page; it is not worth it.
    BAND_MIN_PROJ = 1.0     # below this a ratio is division by noise, not a profile
    band_scale = board["proj_points_fit"] / board["proj_points"].where(
        board["proj_points"] >= BAND_MIN_PROJ)
    board["band_scale"] = band_scale
    board["floor_points_fit"] = board["floor_points"] * band_scale
    board["ceil_points_fit"] = board["ceil_points"] * band_scale
    n_noband = int(board["proj_points_fit"].notna().sum()
                   - board["floor_points_fit"].notna().sum())
    if verbose:
        print(f"band: re-anchored on the slot projection, ratio preserved; "
              f"{n_noband} row(s) below {BAND_MIN_PROJ:.0f} projected points carry no band")

    # ---- tier: cut on that fit, in this order, bounded to the draftable pool ---
    # The depth bound is teams x roster spots; deeper players get tier 0
    # ("deep bench"), which is what the app renders.
    #
    # This was the literal 12, which is the one number in this file that has to
    # follow the league and was the only one that could not. A 16-team league
    # tiered 180 players because a comment three files away said 12 was "the
    # project default" -- and nothing surfaced the mismatch, because 180 is a
    # plausible-looking number. It comes from config now, with everything else.
    TIER_TEAMS = teams
    board["tier_final"] = tier_board(
        board, value_col="v_fit", pool_size=draftable_pool_size(TIER_TEAMS),
        enforce_monotone=False,   # strict: raises if v_fit is not non-increasing
    ).astype(int)

    # ---- ADP: the kernel comes from the market, never from our board ----------
    # THE AVAILABILITY KERNEL IS A MODEL OF WHAT THE OTHER ELEVEN TEAMS DO, AND
    # THEY CANNOT SEE THIS BOARD. So no part of it may be a function of our own
    # ranking -- which is exactly what it used to be for every player the market
    # could not place. ESPN's ADP series floors out (83 players within a pick of
    # 170.0 on the 2026 board), and 333 more are not in its list at all; all of
    # them used to take the BOARD's order as their expected draft position.
    #
    # That is not a neutral approximation. It told the policy that a man only we
    # rate is about to be taken, when the truth is the opposite -- a player only
    # we like is a player only we will bid for, so he is the one we can wait on.
    # The bias correlates +0.79 with tilt, i.e. it was worst exactly where this
    # board's edge lives. Forty players landed inside a 12x15 draft's 180 picks
    # on our opinion alone while ESPN had them undrafted.
    #
    # `draft_mdp.market_availability` builds the whole kernel -- expected pick and
    # spread -- from the market and nothing else, in three honest tiers: a real
    # ADP where there is one; an extrapolation along the pick-vs-rank line where
    # the ADP has floored out but the RANK still resolves (ESPN's runs to 246);
    # and one shared value past the end of the list for everyone it does not rank,
    # because the market gives no basis for ordering those against each other and
    # inventing one from our board is the whole mistake.
    kernel = market_availability(board["adp"].to_numpy(dtype=float),
                                 board["market_rank"].to_numpy(dtype=float))
    if kernel is None:
        sys.exit("no usable market on this board -- the payload's survival column "
                 "and policy would be planning against our own ranking")
    board["adp"] = kernel.expected_pick
    board["adp_stdev"] = kernel.sigma
    board["market_source"] = kernel.source
    board["has_market"] = board["market_source"] != "unranked"
    board["adp_real"] = board["market_source"] == "adp"
    if verbose:
        print(kernel.report())

    # ===========================================================================
    # Consistency gates. Every one of these was violated by the previous payload.
    # ===========================================================================
    fails = []
    for pos in POS:
        s = board[board.pos == pos]
        v = s["v_fit"].to_numpy(float)
        bad_v = int((np.diff(v) > 1e-9).sum())
        if bad_v:
            fails.append(f"{pos}: value rises {bad_v}x down the board")

        # The projection is on the same curve, so it obeys the same rule. Raw
        # proj_points does NOT -- on this board it rises 60-90 times down a
        # position, which is the whole reason the column is fitted.
        pjf = s["proj_points_fit"].to_numpy(float)
        bad_p = int((np.diff(pjf) > 1e-6).sum())
        if bad_p:
            fails.append(f"{pos}: fitted projection rises {bad_p}x down the board")
        # ---- the band. Four things have to be true at once: it surrounds the
        # number it is drawn around, it is HIS risk and not the slot's, it never
        # promises a ceiling the model never measured at this position, and it
        # never falls below zero points.
        band = s[["floor_points_fit", "proj_points_fit", "ceil_points_fit",
                  "floor_points", "proj_points", "ceil_points"]].dropna()
        if len(band):
            off = int(((band.floor_points_fit > band.proj_points_fit + 1e-6)
                       | (band.ceil_points_fit < band.proj_points_fit - 1e-6)).sum())
            if off:
                fails.append(f"{pos}: {off} rows where the floor/ceiling "
                             f"no longer brackets the fitted projection")
            # THE ONE THAT MATTERS. His floor and ceiling as fractions of his own
            # projection must survive the move to his slot exactly -- that IS
            # "player-specific risk and upside" stated as an equation. If this
            # drifts, the band has stopped being his.
            for side in ("floor", "ceil"):
                own = band[f"{side}_points"] / band["proj_points"]
                new_ = band[f"{side}_points_fit"] / band["proj_points_fit"]
                drift = float((own - new_).abs().max())
                if drift > 1e-9:
                    fails.append(f"{pos}: the {side} ratio moved by {drift:.2e} -- "
                                 f"the band is no longer this player's")
            neg = int((band.floor_points_fit < -1e-9).sum())
            if neg:
                fails.append(f"{pos}: {neg} rows with a floor below zero points")
            # No invented upside: the re-anchored ceiling may not run past the
            # highest ceiling the model actually measured at this position (5% of
            # slack for the top man's own rounding, no more).
            cap = float(s["ceil_points"].max()) * 1.05
            over = int((band.ceil_points_fit > cap).sum())
            if over:
                fails.append(f"{pos}: {over} ceilings above {cap:.0f}, higher than "
                             f"anything the model measured at the position")
            # RESOLUTION, band edition. The failure this replaced: the band rode
            # the rearrangement, so its width was a second copy of the value curve
            # and fell monotonically down every position -- every man at a slot got
            # the slot's risk. A band that is actually his does not do that.
            top = s.head(60)
            w = (top["ceil_points_fit"] - top["floor_points_fit"]).dropna().to_numpy()
            if len(w) > 10 and int((np.diff(w) > 1e-9).sum()) == 0:
                fails.append(f"{pos}: band width never rises down the top 60 -- it is "
                             f"tracking the value curve, not the player")

        t = s.loc[s.tier_final > 0, "tier_final"].to_numpy(int)
        bad_t = int((np.diff(t) < 0).sum())
        if bad_t:
            fails.append(f"{pos}: tier runs backwards {bad_t}x down the board")

        # the guarantee the UI depends on: for every prefix of the board, the
        # top-of-board player at a position IS the max-value player there.
        sub = s.reset_index(drop=True)
        for gone in range(0, min(len(sub), 120)):
            rest = sub.iloc[gone:]
            if len(rest) < 2:
                break
            if rest["v_fit"].iloc[0] < rest["v_fit"].max() - 1e-9:
                fails.append(f"{pos}: top of board is not the best value after {gone} gone")
                break

        # RESOLUTION. The failure this replaced: isotonic pooling left 17-24
        # distinct values across a position's top 60, with runs of 29/21/14/11
        # players sharing one number. A helper that has to name a player cannot
        # work at that resolution.
        top = s.head(60)
        distinct = int(top["v_fit"].round(4).nunique())
        if distinct < 50:
            fails.append(f"{pos}: only {distinct}/60 distinct values in the top 60")
        vv = top["v_fit"].round(4).to_numpy()
        run = best = 1
        for a, c in zip(vv, vv[1:]):
            run = run + 1 if a == c else 1
            best = max(best, run)
        if best > 3:
            fails.append(f"{pos}: {best} players share one value in the top 60")

        # CONCENTRATION, as a SHARE of the position's tiered pool rather than
        # as a headcount. What this gate is for is the degenerate cut -- one
        # bucket holding most of a position, which tells a drafter nothing. The
        # bound used to be a flat `> 12 players`, and a flat count cannot say
        # that, because it scales with the pool instead of with the
        # concentration. Measured on two boards three days apart, nearly
        # identical in value (WR top-40 VOR agrees to 1-4 points):
        #
        #     board   pos   tiered   largest   share
        #     Aug 26  RB      54       12       22%   passed
        #     Aug 26  TE      29        8       28%   passed
        #     Aug 29  WR      69       14       20%   FAILED
        #
        # The run it failed was the LEAST concentrated of the three. It failed
        # for having 69 tiered receivers rather than 54 backs -- a bigger pool,
        # not a worse cut -- and the board it passed on was sitting on 12 of 12.
        # A threshold two boards straddle by luck is not pinning an invariant.
        #
        # A third of the position is the bound now: unambiguously degenerate,
        # and clear of the 28% both boards actually reach at TE. `min_flag`
        # keeps a thin pool from tripping it on 3 of 8.
        sizes = s.loc[s.tier_final > 0].groupby("tier_final").size()
        n_tiered = int(sizes.sum()) if len(sizes) else 0
        if n_tiered and sizes.max() > max(12, n_tiered / 3):
            fails.append(f"{pos}: largest tier holds {sizes.max()} of {n_tiered} "
                         f"tiered players ({sizes.max() / n_tiered:.0%}) -- the cut "
                         f"has degenerated")

        tiers_seen = sorted(set(s.loc[s.tier_final > 0, "tier_final"]))
        if tiers_seen and tiers_seen != list(range(1, len(tiers_seen) + 1)):
            fails.append(f"{pos}: tier ids not contiguous from 1: {tiers_seen}")

        # POSITION RANK is a second number claiming to describe the same order, so
        # it has to be that order: 1..n, ascending, with no gaps and no ties.
        pr = s["pos_rank"].to_numpy(int)
        if not np.array_equal(pr, np.arange(1, len(pr) + 1)):
            fails.append(f"{pos}: pos_rank is not 1..{len(pr)} down the board")

    # AVAILABILITY has to actually cost the designated player something, or the
    # discount is decorative. The rearrangement is the trap: it assigns the k-th
    # largest value to the k-th man in board order, so a haircut that does not move
    # him down the order is laundered straight back out of his value.
    for _, r in board[board.games_lost > 0].iterrows():
        if r["proj_points"] >= r["proj_points_full"] - 1e-9:
            fails.append(f"{r['name']} ({r['injury']}): projection not discounted")
        if pd.notna(r["board_rank"]) and r["board_rank_adj"] < r["board_rank"]:
            fails.append(f"{r['name']} ({r['injury']}): discount moved him UP the model's board")

    return board, kernel, avail, fails


def _overlay(board: pd.DataFrame, order: list) -> dict:
    """One league size's answers, as parallel arrays indexed against the
    canonical player list.

    Columnar, not a list of objects: eight fields x 579 players x seven sizes
    is 32,000 numbers, and repeating the key names beside each one is most of
    a megabyte for nothing.
    """
    by_name = {r["name"]: r for _, r in board.iterrows()}
    rows = [by_name[n] for n in order]

    def col(f, nd=None, cast=float):
        out = []
        for r in rows:
            v = r[f]
            out.append(None if pd.isna(v) else (int(v) if cast is int else round(float(v), nd)))
        return out

    return {
        "i":    col("rank", cast=int),
        "pr":   col("pos_rank", cast=int),
        "v":    col("v_fit", 1),
        "vraw": col("vor", 1),
        "pj":   col("proj_points_fit", 1),
        "fl":   col("floor_points_fit", 0),
        "ce":   col("ceil_points_fit", 0),
        "tr":   col("tier_final", cast=int),
        "tiers": {p: int(board.loc[board.pos == p, "tier_final"].max()) for p in POS},
        "tier_pool": int(draftable_pool_size(int(board.attrs["teams"]))),
    }


def main() -> None:
    # Reported here, not at import: importing a module should not print.
    print(f"repo root: {ROOT}")
    full = pd.read_csv(f"{OUT}/draft_board_{SEASON}.csv")
    blend_raw = pd.read_csv(f"{OUT}/draft_board_{SEASON}_blended.csv")

    # THE CSV AND THE CONFIG HAVE TO AGREE ABOUT THE LEAGUE.
    # Recomputing replacement at the configured size must reproduce the levels
    # ff-board wrote. If it does not, the board on disk was built for a
    # different league than config.py describes -- which is exactly the failure
    # that shipped a 12-team board into a 16-team draft, and it is silent
    # because every number still looks plausible. Cheap to check, so check it.
    _at_cfg = _revalue(full, DEFAULT_TEAMS)
    _drift = float((_at_cfg["replacement_pts"] - full["replacement_pts"]).abs().max())
    if _drift > 1e-6:
        sys.exit(
            f"the board on disk was not built for a {DEFAULT_TEAMS}-team league "
            f"(replacement level differs by up to {_drift:.1f} points).\n"
            f"Re-run `ff-board` -- it reads the same config this does."
        )

    sizes = sorted(set(LEAGUE_SIZES) | {DEFAULT_TEAMS}) if SHIP_ALL_SIZES else [DEFAULT_TEAMS]
    built = {}
    for teams in sizes:
        board, kernel, avail, fails = _build(full, blend_raw, teams,
                                             verbose=(teams == DEFAULT_TEAMS))
        if fails:
            print(f"CONSISTENCY FAILURES at {teams} teams:")
            for f in fails:
                print("  -", f)
            sys.exit(1)
        board.attrs["teams"] = teams
        built[teams] = (board, kernel, avail)
    bad = _invariant_fails(built, DEFAULT_TEAMS)
    if bad:
        print("LEAGUE-SIZE INVARIANT VIOLATED:")
        for b in bad:
            print("  -", b)
        sys.exit(1)
    print(f"consistency gates: all pass, at every league size ({', '.join(map(str, sizes))})")

    board, kernel, avail = built[DEFAULT_TEAMS]

    # ---------------------------------------------------------------------------
    def num(v, nd=1):
        return None if pd.isna(v) else round(float(v), nd)

    players = []
    for _, r in board.iterrows():
        players.append({
            "i":   int(r["rank"]),                     # board rank -- the ONE order
            "pr":  int(r["pos_rank"]),                 # rank at his position, same order
            "n":   r["name"],
            "p":   r["pos"],
            "t":   None if pd.isna(r["team"]) else r["team"],
            "ag":  num(r["age"], 0),
            # The curve, in board order -- projection, band and value are one
            # rearrangement, so they always describe the same slot.
            "pj":  num(r["proj_points_fit"], 1),
            "fl":  num(r["floor_points_fit"], 0),
            "ce":  num(r["ceil_points_fit"], 0),
            "v":   num(r["v_fit"], 1),
            # the model's own unfitted numbers for THIS man, for the detail panel
            "vraw": num(r["vor"], 1),
            "pjr": num(r["proj_points"], 1),
            "tr":  int(r["tier_final"]),
            "gp":  num(r["proj_games"], 1),
            # availability: what the designation cost him, so the app can show its
            # working instead of quietly serving a smaller number
            "gl":  num(r["games_lost"], 1) or None,    # games deducted (None if 0)
            "pj0": num(r["proj_points_full"], 1) if r["games_lost"] > 0 else None,
            "gp0": num(r["proj_games_full"], 1) if r["games_lost"] > 0 else None,
            "adp": num(r["adp"], 1),
            "sd":  num(r["adp_stdev"], 2),
            "mk":  None if pd.isna(r["market_rank"]) else round(float(r["market_rank"])),
            "hm":  bool(r["has_market"]),
            "ar":  bool(r["adp_real"]),      # ADP is a real market estimate, not the ceiling
            "ct":  bool(r["changed_team"]) if not pd.isna(r["changed_team"]) else False,
            "pt":  None if pd.isna(r["prev_team"]) else r["prev_team"],
            "inj": None if pd.isna(r.get("injury")) else r["injury"],
        })

    # The canonical order every variant is indexed against: this board's own.
    canonical = [p["n"] for p in players]

    # ---- the scouting notes ---------------------------------------------------
    # The ONE thing on this page that the model did not produce. Everything else
    # in `players` is derived from the board and reproducible from it; a blurb is
    # a sentence a person wrote, joined on by name, and it travels in its own
    # field so that nothing downstream can mistake it for a number.
    #
    # It is attached HERE, after the board is final, for the same reason `tier`
    # is cut here: the join has to be against the roster the page actually draws,
    # or the coverage report describes a different board than the reader sees.
    notes = blurbs_mod.attach(canonical, scope=BLURB_SCOPE)
    for p in players:
        p["bl"] = notes.get(p["n"])

    meta = {
        "season": SEASON,
        "market": "ESPN PPR ADP",
        # THE HEADLINE WEIGHT IS THE UNDAMPED ONE, and it is derived rather
        # than sampled. This was `blend_raw.blend_w.dropna().iloc[0]` -- the
        # weight belonging to whichever player happens to sit at the top of the
        # file. `blend_w` is per-POSITION, not global (market_blend.BLEND_W =
        # 0.40, damped to 0.20 at QB), so that line read 0.40 only because the
        # 2026 board opens with a running back. A board that opened with a
        # quarterback would have printed "blended 20%" across a page where 245
        # of 246 players are blended at 40%, and nothing would have caught it:
        # the number is only ever displayed.
        #
        # The mode is the right statistic here. It is the weight the board
        # actually runs at, with the damped positions as the documented
        # exception, and it does not depend on row order.
        #
        # The per-position weights ride along beside it so the page can be
        # exact about QB whenever it wants to be -- the ORDERING already is:
        # the blend re-derived above multiplies each row by its own blend_w.
        "blend_w": float(blend_raw.blend_w.dropna().mode().iat[0]),
        "blend_w_by_pos": {
            p: float(w) for p, w in
            blend_raw.dropna(subset=["blend_w"]).groupby("pos")["blend_w"].first().items()
        },
        "n_market": int(board.has_market.sum()),
        "n_adp_real": int(board.adp_real.sum()),
        "n_adp_from_rank": int((board.market_source == "rank").sum()),
        "n_unranked": int((board.market_source == "unranked").sum()),
        "n_total": len(players),
        # How much of the board carries a hand-written note, and over what
        # region that was asked for. The page prints the second number, so a
        # reader can tell "no note" from "notes stop here".
        "n_blurbs": len(notes.covered),
        "blurb_scope": BLURB_SCOPE,
        "n_blurbs_in_scope": notes.coverage(canonical[:BLURB_SCOPE])[0],
        "sigma_coef": float(DEFAULT_CONFIG.draft_mdp.fallback_sigma_coef),
        "market_fit": {"slope": kernel.slope, "intercept": kernel.intercept,
                       "unranked_pick": kernel.unranked_pick},
        "tiers": {p: int(board.loc[board.pos == p, "tier_final"].max()) for p in POS},
        "tier_pool": int(draftable_pool_size(DEFAULT_TEAMS)),
        "tier_bounds": {k: (v if not isinstance(v, dict) else
                            {kk: float(vv) for kk, vv in v.items()})
                        for k, v in compute_tier_gaps(
                            board.head(draftable_pool_size(DEFAULT_TEAMS))).items()},
        "tier_teams": DEFAULT_TEAMS,
        # THE LEAGUE, SO THE PAGE OPENS SET FOR IT.
        # The app used to hard-code teams 12 / rounds 15 in its own DEFAULT_CFG,
        # a third copy of a setting that already existed twice in Python. A
        # reader in a 16-team league then had to know to change it, and the
        # board they were changing it over had been valued at 12 teams anyway.
        # One source, carried with the data it describes.
        "league": {
            "teams": int(DEFAULT_TEAMS),
            "roster_spots": int(ROSTER_SPOTS),
            "starters": {k: int(v) for k, v in STARTERS.items()},
        },
        "games_lost": {k: v for k, v in GAMES_LOST_BY_DESIGNATION.items() if v},
        "n_discounted": avail["n_discounted"],
        # EVERY SHIPPED LEAGUE SIZE'S ANSWERS. See LEAGUE_SIZES at the top for
        # why these are precomputed rather than recomputed in the page. The
        # arrays are indexed against `players` above, so the app applies one by
        # walking the two together -- no join, no name matching at runtime.
        "league_sizes": [int(t) for t in sizes],
        "variants": {str(t): _overlay(built[t][0], canonical) for t in sizes},
    }

    # ===========================================================================
    # THE NORMAL CDF TRAVELS WITH THE BOARD.
    # ===========================================================================
    # The page needs survival probabilities and no longer carries an
    # implementation of the normal CDF to get them -- it reads this table. Two
    # properties have to hold for that substitution to be free, and both are
    # measured here on THIS board rather than argued for in general, so a change
    # to the kernel's sigma, to the grid, or to the depth of the board fails the
    # build instead of quietly coarsening the arithmetic on the page.
    # See fantasy_football_draft_model/logphi_table.py.
    _mu = board["adp"].to_numpy(float)
    _sd = board["adp_stdev"].to_numpy(float)
    _max_pick = 320                       # 16 teams x 20 rounds, past any real draft
    LOGPHI = logphi_table.build(z_min=logphi_table.required_z_min(_mu, _sd, _max_pick))

    _log_err = logphi_table.measure_error(LOGPHI, _mu, _sd, _max_pick)
    _rel_err = float(np.expm1(2 * _log_err))
    _n_below, _z_min_seen = logphi_table.pairs_below_floor(_mu, _sd, LOGPHI["z0"], _max_pick)

    if _rel_err > 1e-4:
        fails.append(f"logPhi table: {_rel_err:.2e} relative error on a survival "
                     f"probability -- too coarse to substitute for the CDF")
    if _n_below:
        fails.append(f"logPhi table: {_n_below} (player, pick) pairs fall below "
                     f"z={LOGPHI['z0']}, where the view layer returns 0. The floor is "
                     f"sized from the board, so this means the board or the draft "
                     f"length outgrew it -- widen it, do not clamp.")
    if fails:
        print("CONSISTENCY FAILURES:")
        for f in fails:
            print("  -", f)
        sys.exit(1)

    # The market kernel is priced off ADP and rank, which no league size
    # touches, so one table serves every variant. Asserted rather than assumed:
    # a per-player (mu, sigma) that moved with league size would mean the
    # availability model had started reading our own board, which is the one
    # thing draft_mdp.market_availability exists to prevent.
    for t, (b_, k_, _a) in built.items():
        ref = board.set_index("name")[["adp", "adp_stdev"]]
        cmp_ = b_.set_index("name")[["adp", "adp_stdev"]].reindex(ref.index)
        if not np.allclose(ref.to_numpy(float), cmp_.to_numpy(float), atol=1e-9):
            sys.exit(f"the availability kernel moved between {DEFAULT_TEAMS} and {t} "
                     f"teams -- it must be a function of the market alone")

    meta["logphi"] = LOGPHI
    meta["logphi_check"] = {
        "grid": [LOGPHI["z0"], round(LOGPHI["z0"] + LOGPHI["dz"] * (len(LOGPHI["v"]) - 1), 6),
                 LOGPHI["dz"]],
        "points": len(LOGPHI["v"]),
        "max_log_error": _log_err,
        "max_relative_error_on_a_probability": _rel_err,
        "pairs_below_floor": _n_below,
        "lowest_z_on_this_board": _z_min_seen,
    }
    json.dump({"meta": meta, "players": players}, open(PAYLOAD, "w"),
              separators=(",", ":"))

    _shown = {k: v for k, v in meta.items() if k != "logphi"}
    print(json.dumps(_shown, indent=2))
    print(f"\nlog-Phi table: {len(LOGPHI['v'])} points, worst relative error on a "
          f"survival probability {_rel_err:.2e}")
    print(f"  covers z >= {LOGPHI['z0']:.0f}, which is every (player, pick) pair this "
          f"board can produce inside {_max_pick} picks")
    print("payload:", PAYLOAD, os.path.getsize(PAYLOAD), "bytes")
    print("\nresolution and tier shape:")
    for pos in POS:
        s60 = board[board.pos == pos].head(60)
        tt = board[(board.pos == pos) & (board.tier_final > 0)].groupby("tier_final").size()
        print(f"  {pos}: {s60.v_fit.round(4).nunique()}/60 distinct values in the top 60 · "
              f"{len(tt)} tiers · largest {tt.max()} · median {int(tt.median())}")
    print("\ntop 12 of the board:")
    for p in players[:12]:
        print(f"  {p['i']:3d} {p['p']} {p['n']:<24} value {p['v']:>7.1f}   raw {p['vraw']:>7.1f}   tier {p['tr']}")

    # The blurb report goes LAST, with the other things a human has to act on,
    # and it is not fatal: a missing note is an editorial gap, not a broken
    # board. An unmatched heading is different in kind -- it is a paragraph
    # somebody wrote that nobody will ever read -- so it is named here rather
    # than counted, which is the only way a typo in a 200-entry file surfaces.
    print(f"\nscouting notes: {notes.coverage(canonical[:BLURB_SCOPE])[0]}/{BLURB_SCOPE} "
          f"of the top {BLURB_SCOPE}, {len(notes.covered)} on the board, from "
          f"{os.path.relpath(notes.path, ROOT)}")
    for line in notes.notes(scope=BLURB_SCOPE):
        print("NOTE:", line)



if __name__ == "__main__":
    main()
