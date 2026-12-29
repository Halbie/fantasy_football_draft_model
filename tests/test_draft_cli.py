"""The terminal draft board's own wiring.

Everything here is about the seam between a CSV on disk and the decision
kernel: what draft_cli hands `AvailabilityModel` and `DraftMDP`, and what
it therefore recommends. Every check below pins a defect the board shipped
with, and they are all the same failure shape -- a number that looked real,
was not, and reached the policy anyway.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from fantasy_football_draft_model import draft_cli

POSITIONS = ["QB", "RB", "WR", "TE"]


def _write_board(tmp_path, n_per_pos=40, injuries=None, adp_ceiling=True):
    """A board shaped like the real one: a full 4-position pool written as
    `draft_board_2026.csv`, plus the blended companion beside it carrying
    the market columns and the injury designations."""
    rows = []
    for pos in POSITIONS:
        repl = {"QB": 220.0, "RB": 130.0, "WR": 130.0, "TE": 120.0}[pos]
        for i in range(n_per_pos):
            pts = 300.0 - 4.0 * i
            rows.append({
                "player_id": f"{pos}{i}", "name": f"{pos} Player {i}", "pos": pos,
                "team": "ATL", "age": 25.0, "pred_ppg": pts / 14.0,
                "mover_adj_ppg": 0.0, "proj_games": 14.0, "proj_points": pts,
                "floor_points": pts * 0.7, "ceil_points": pts * 1.2,
                "model": "veteran_ridge", "prev_team": "ATL", "changed_team": False,
                "replacement_pts": repl, "vor": round(pts - repl, 1), "tier": 0,
            })
    board = pd.DataFrame(rows).sort_values("vor", ascending=False).reset_index(drop=True)
    board["tier"] = np.minimum(board.groupby("pos").cumcount() // 4 + 1, 9)

    # The blend covers the shared universe only, exactly as market_blend
    # writes it: the top slice of the board, never all of it.
    shared = board.head(90).copy().reset_index(drop=True)
    shared["market_rank"] = np.arange(1, len(shared) + 1, dtype=float)
    shared["board_rank"] = np.arange(1, len(shared) + 1, dtype=float)
    shared["blend_rank"] = np.arange(1, len(shared) + 1, dtype=float)
    shared["blend_w"] = 0.4
    shared["source"] = "blend"
    # A REAL adp for the front of the board, then the provider's ceiling for
    # everyone it could not resolve -- the shape ESPN's export actually has,
    # including the part that matters most: the RANK keeps resolving past the
    # point where the ADP value stops moving.
    adp = np.linspace(1.0, 150.0, 60).tolist()
    adp += [170.0] * (len(shared) - 60) if adp_ceiling else \
        np.linspace(151.0, 200.0, len(shared) - 60).tolist()
    shared["adp"] = adp
    shared["injury"] = shared["name"].map(injuries or {})

    bp = tmp_path / "draft_board_2026.csv"
    board.to_csv(bp, index=False)
    shared.to_csv(tmp_path / "draft_board_2026_blended.csv", index=False)
    return str(bp), str(tmp_path / "draft_board_2026_blended.csv"), board, shared


def _draft(tmp_path, **kw):
    bp, blp, board, shared = _write_board(tmp_path, **kw)
    return draft_cli.Draft(bp, teams=12, slot=5, blend_path=blp), board, shared


# =====================================================================
# 1. A saturated ADP must not reach the availability kernel
# =====================================================================
def test_ceiling_adp_is_replaced_by_the_markets_own_ranking(tmp_path):
    """`fillna(rank)` handled a MISSING adp and not a SATURATED one, so the
    players the provider could not resolve carried a fake expected pick
    into both the survival column and the MDP's kernel: fed to
    `survival_prob` as a mean, 170.0 asserts that a player the board ranks
    240th goes at pick 170.

    The first fix for that reached for OUR board rank, which is worse and
    wrong in a more interesting way -- see section 4. What replaces the
    ceiling is the market's own ranking, which keeps resolving long after
    the ADP value has stopped moving."""
    d, board, shared = _draft(tmp_path)
    pinned = shared[shared.adp >= 169.0]
    assert len(pinned) == 30

    got = d.board.set_index("name")
    priced = got[got.market_source == "adp"]["adp"].max()
    # The tail is SHIFTED to start at the deepest resolved pick, never
    # clamped onto it -- clamping would pile everyone whose extrapolation
    # fell short onto one value and flatten away the market's ordering of
    # them, which is the only information about those players there is.
    tail = [got.loc[n, "adp"] for n in pinned.sort_values("market_rank")["name"]]
    assert all(x < y for x, y in zip(tail, tail[1:])), "the pinned tail lost its ordering"
    assert tail[-1] - tail[0] > 5, "the pinned tail was collapsed onto the ceiling"
    for name in pinned["name"]:
        assert got.loc[name, "market_source"] == "rank"
        assert got.loc[name, "adp"] >= priced, (
            f"{name} was placed in front of players the market actually priced")
    # ...and the front of the board keeps its real market read, untouched.
    front = shared.iloc[0]["name"]
    assert got.loc[front, "adp"] == pytest.approx(shared.iloc[0]["adp"])
    assert got.loc[front, "market_source"] == "adp"


def test_the_pinned_tail_is_not_placed_by_our_own_vor_order(tmp_path):
    """The specific regression to prevent. Our board's order and the
    market's disagree; if the kernel ever tracks ours again, this fails."""
    d, _, shared = _draft(tmp_path)
    got = d.board.set_index("name")
    pinned = shared[shared.adp >= 169.0]["name"].tolist()
    board_rank = d.board["vor"].rank(ascending=False, method="first")
    board_rank.index = d.board["name"]
    matches = sum(got.loc[n, "adp"] == pytest.approx(board_rank[n]) for n in pinned)
    assert matches == 0, f"{matches} pinned players carry our VOR rank as their expected pick"


def test_an_unsaturated_market_file_loses_nothing(tmp_path):
    """The guard cuts both ways: a provider whose series resolves all the
    way down must come through with every value intact."""
    d, _, shared = _draft(tmp_path, adp_ceiling=False)
    assert d.n_adp_saturated == 0
    assert d.n_adp_market == len(shared)
    got = d.board.set_index("name")
    for _, r in shared.iterrows():
        assert got.loc[r["name"], "adp"] == pytest.approx(r["adp"])


# =====================================================================
# 2. Draft-day availability, and the tiers that have to follow it
# =====================================================================
INJURED = {"RB Player 3": "IR", "WR Player 5": "O", "TE Player 2": "Q"}


def test_a_designated_player_is_marked_down_before_anything_ordinal(tmp_path):
    d, board, _ = _draft(tmp_path, injuries=INJURED)
    got = d.board.set_index("name")
    before = board.set_index("name")

    ir = got.loc["RB Player 3"]
    assert ir["proj_games"] == pytest.approx(14.0 - 9.0)
    assert ir["proj_points"] < before.loc["RB Player 3", "proj_points"]
    assert ir["vor"] < ir["vor_full"]
    # Questionable moves nothing, and it is the only designation that doesn't.
    assert got.loc["TE Player 2", "vor"] == pytest.approx(
        before.loc["TE Player 2", "vor"])
    assert d.availability["n_discounted"] == 2


def test_the_discount_moves_him_down_the_board_it_does_not_just_annotate_him(tmp_path):
    """A haircut that leaves the ordering alone is a haircut the board
    launders straight back out: everything downstream -- the policy, the
    survival column, best-available -- reads the ORDER."""
    d, board, _ = _draft(tmp_path, injuries=INJURED)
    order = list(d.board["name"])
    assert order == sorted(order, key=lambda n: -d.board.set_index("name").loc[n, "vor"])
    before = list(board["name"]).index("RB Player 3")
    after = order.index("RB Player 3")
    assert after > before


def test_tiers_are_recut_in_the_order_the_board_now_reads_in(tmp_path):
    """The tier column arrives from a CSV cut on the UNDISCOUNTED values.
    Left alone it ran backwards at exactly the positions with a designated
    player in them, and a tier that does not descend as you read down the
    board cannot answer the question tiers exist for -- how many are left
    before the next cliff."""
    d, _, _ = _draft(tmp_path, injuries=INJURED)
    tiered = d.board[d.board.tier > 0]
    for pos, g in tiered.groupby("pos"):
        t = g["tier"].to_numpy()
        assert (t[1:] >= t[:-1]).all(), f"{pos} tier runs backwards down the board"
        ids = sorted(set(t.tolist()))
        assert ids == list(range(1, len(ids) + 1)), f"{pos} tier ids are not 1..k"


def test_a_board_with_no_designations_is_left_exactly_as_it_was(tmp_path):
    d, board, _ = _draft(tmp_path)
    assert d.availability["n_discounted"] == 0
    assert list(d.board["name"]) == list(board["name"])
    assert d.board["vor"].tolist() == board["vor"].tolist()
    assert d.board["tier"].tolist() == board["tier"].tolist()


# =====================================================================
# 3. The policy horizon is slots still open, not picks already spent
# =====================================================================
def test_a_bench_pick_does_not_shorten_the_policys_horizon(tmp_path):
    """Drafting past a position's capacity fills no starting slot, so it
    cannot cost the policy a pick of planning. Counting picks instead of
    slots made the rollout plan over fewer future picks than the roster
    still had holes, which undervalues every continuation."""
    d, _, _ = _draft(tmp_path)
    horizon = sum(d.starters.values())
    assert len(d.my_remaining_starter_picks()) == horizon

    # RB2 + FLEX, then a fourth back who fills nothing.
    for i in range(4):
        d.board.loc[d.board.name == f"RB Player {i}", "drafted_by"] = "me"
    still_open = [p for p in POSITIONS
                  if draft_cli.needs_slot(d.my_counts(), d.starters,
                                          p, d.rules.flex_eligible)]
    picks = d.my_remaining_starter_picks()
    assert still_open, "QB, WR and TE are all still open here"
    assert len(picks) == horizon - 3, "three of the four RBs took a slot"
    assert picks, "an empty horizon here reads as 'your starting lineup is full'"


# =====================================================================
# 4. The availability kernel comes from the market, never from our board
# =====================================================================
# The other eleven teams cannot see this board, so nothing about our
# ranking may reach the model of what they will do. This used to be
# violated in the one place it mattered: every player the market could not
# place -- a saturated ADP, or no listing at all -- took OUR VOR rank as
# his expected draft position.
def test_a_player_the_market_does_not_price_is_never_told_to_go_early(tmp_path):
    """The concrete failure. On the real 2026 board forty players landed
    inside a 12x15 draft's 180 picks on our opinion alone while ESPN had
    them undrafted -- AJ Barner reported to the policy as 'goes at pick
    85' against an ESPN rank of 170. The policy reads that as scarcity and
    spends a mid-round pick on a man nobody else in the league wants,
    which is the exact inverse of the right play: a player only we like is
    a player only we will bid for, so he is the one we can wait on."""
    d, board, shared = _draft(tmp_path)
    got = d.board.set_index("name")
    priced = got[got.market_source == "adp"]["adp"].max()

    off_market = got[got.market_source != "adp"]
    assert len(off_market) > 50, "the fixture has to actually exercise the tail"
    assert (off_market["adp"] >= priced).all(), (
        "a player the market could not price was placed in front of one it did")

    # And specifically: our board's own favourites among them are not rushed.
    ours = off_market.nsmallest(10, "vor").index.tolist()
    assert all(got.loc[n, "adp"] >= priced for n in ours)


def test_the_kernel_is_unchanged_when_our_board_is_reordered(tmp_path):
    """THE INVARIANT, end to end. Reverse every VOR on the board -- the
    largest possible change to our opinion of who is good -- and the
    expected draft positions must not move by so much as a pick, because
    the league has no idea what our opinion is."""
    bp, blp, board, _ = _write_board(tmp_path)
    a = draft_cli.Draft(bp, teams=12, slot=5, blend_path=blp)

    flipped = board.copy()
    flipped["vor"] = -flipped["vor"]
    flipped["proj_points"] = flipped["proj_points"].to_numpy()[::-1]
    flipped.to_csv(tmp_path / "draft_board_2026.csv", index=False)
    b = draft_cli.Draft(str(tmp_path / "draft_board_2026.csv"), teams=12, slot=5,
                        blend_path=blp)

    pa = a.board.set_index("name")[["adp", "adp_stdev", "market_source"]]
    pb = b.board.set_index("name")[["adp", "adp_stdev", "market_source"]]
    common = pa.index.intersection(pb.index)
    assert len(common) == len(pa)
    assert np.allclose(pa.loc[common, "adp"], pb.loc[common, "adp"])
    assert np.allclose(pa.loc[common, "adp_stdev"], pb.loc[common, "adp_stdev"])
    assert (pa.loc[common, "market_source"] == pb.loc[common, "market_source"]).all()


def test_a_pinned_player_keeps_the_markets_ordering_of_him(tmp_path):
    """His ADP floored out; his rank did not. Discarding the rank threw
    away the only real information left about him."""
    d, _, shared = _draft(tmp_path)
    got = d.board.set_index("name")
    pinned = shared[shared.adp >= 169.0].sort_values("market_rank")
    picks = [got.loc[n, "adp"] for n in pinned["name"]]
    assert all(x <= y + 1e-9 for x, y in zip(picks, picks[1:])), (
        "the market's own ordering of its unresolved tail was not preserved")
    assert len(set(np.round(picks, 6))) > 1, "they were all collapsed to one value"


def test_with_no_market_at_all_it_says_so_instead_of_pretending(tmp_path):
    """Board rank is the only ordering left, and then the policy is
    planning against our own opinion of who goes when. That is a much
    weaker thing than planning against a real market, and the UI has to
    say which one you are looking at."""
    bp, _, _, _ = _write_board(tmp_path)
    d = draft_cli.Draft(bp, teams=12, slot=5)          # no blend, no --adp
    assert d.market_kernel is None
    assert d.adp_is_real is False
    assert d.adp_source is None
    assert (d.board["market_source"] == "board").all()
