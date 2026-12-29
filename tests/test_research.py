"""The benchmark and the pooled study, on data where the answer is known.

These are the tests for the code behind this project's headline claim, so they
check the parts that would let a wrong number look right: the shared-universe
construction, the sign convention on every rank, the clustering, and the
out-of-sample discipline in the blend-weight search.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fantasy_football_draft_model.research import adp_benchmark as ab
from fantasy_football_draft_model.research import pooled


# =====================================================================
# The shared universe
# =====================================================================
def _adp(names, adps, poss):
    d = pd.DataFrame({"name": names, "adp": adps, "pos": poss})
    d["k"] = d.name.str.lower().str.replace(" ", "")
    d["adp_rank_all"] = d.adp.rank().astype(int)
    d["actual_vor"] = 0.0
    d["actual_pts"] = 0.0
    return d


def _board(names, vors, poss):
    d = pd.DataFrame({"name": names, "vor": vors, "pos": poss}).sort_values(
        "vor", ascending=False).reset_index(drop=True)
    d["k"] = d.name.str.lower().str.replace(" ", "")
    d["model_rank_all"] = np.arange(1, len(d) + 1)
    return d


def test_both_ranks_are_re_derived_over_the_intersection():
    """The whole trick. A 5-row board and a 4-row market list do not share a
    rank scale, so comparing rank k on one against rank k on the other is
    arithmetic on two different units."""
    adp = _adp(["a", "b", "c", "d"], [1.0, 2.0, 3.0, 4.0], ["RB"] * 4)
    board = _board(["a", "b", "c", "e", "f"], [90, 80, 70, 95, 60], ["RB"] * 5)
    shared = ab.build_shared(adp, board)
    assert set(shared.k) == {"a", "b", "c"}
    # e was the board's best player; over the intersection a is rank 1.
    assert sorted(shared.model_rank) == [1.0, 2.0, 3.0]
    assert sorted(shared.adp_rank) == [1.0, 2.0, 3.0]


def test_tilt_is_positive_when_the_board_likes_a_player_more_than_the_market():
    adp = _adp(["a", "b"], [1.0, 2.0], ["RB", "RB"])
    board = _board(["a", "b"], [10.0, 99.0], ["RB", "RB"])   # board prefers b
    shared = ab.build_shared(adp, board).set_index("k")
    assert shared.loc["b", "tilt"] > 0
    assert shared.loc["a", "tilt"] < 0
    assert shared.tilt.sum() == pytest.approx(0.0)


def test_a_board_out_of_vor_order_is_refused_rather_than_re_sorted():
    """The file's own order IS the board's ranking, because vor is stored
    rounded and re-sorting it invents a tiebreak the board already made."""
    import tempfile
    import os
    d = pd.DataFrame({"name": ["a", "b"], "pos": ["RB", "RB"], "vor": [1.0, 9.0]})
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "b.csv")
        d.to_csv(p, index=False)
        with pytest.raises(SystemExit, match="not in VOR order"):
            ab.load_board(p)


def test_a_perfect_board_beats_the_market_and_a_reversed_one_loses():
    adp = _adp(list("abcd"), [1.0, 2.0, 3.0, 4.0], ["RB"] * 4)
    adp["actual_vor"] = [10.0, 20.0, 30.0, 40.0]          # ADP had it backwards
    board = _board(list("abcd"), [1.0, 2.0, 3.0, 4.0], ["RB"] * 4)
    shared = ab.build_shared(adp, board)
    assert ab.spearman(-shared.model_rank, shared.actual_vor) == pytest.approx(1.0)
    assert ab.spearman(-shared.adp_rank, shared.actual_vor) == pytest.approx(-1.0)


# =====================================================================
# The pooled regression
# =====================================================================
def _panel(n_players=60, n_seasons=4, board_signal=0.6, seed=0):
    """A panel where the board carries real incremental signal by construction,
    with each player's own persistent quality shared across seasons -- which is
    what the clustering exists to handle."""
    rng = np.random.default_rng(seed)
    quality = rng.normal(size=n_players)
    rows = []
    for s in range(2020, 2020 + n_seasons):
        market = quality + rng.normal(0, 1.0, n_players)
        board = quality + rng.normal(0, 1.0, n_players)
        truth = quality + board_signal * (board - market) + rng.normal(0, 0.5, n_players)
        d = pd.DataFrame({
            "k": [f"p{i}" for i in range(n_players)],
            "pos": ["RB", "WR", "QB", "TE"] * (n_players // 4),
            "season": s,
            "adp_rank": (-pd.Series(market)).rank(),
            "model_rank": (-pd.Series(board)).rank(),
            "actual_vor": truth,
        })
        d["blend_rank"] = (0.5 * d.model_rank + 0.5 * d.adp_rank).rank()
        d["tilt"] = d.adp_rank - d.model_rank
        n = len(d)
        d["p_market"] = d.adp_rank.rank() / n
        d["p_board"] = d.model_rank.rank() / n
        d["p_truth"] = (-d.actual_vor).rank() / n
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def test_the_board_coefficient_is_positive_when_the_board_carries_signal():
    reg, r2_base = pooled.incremental_regression(_panel())
    assert reg.loc["board_rank", "coef"] > 0
    assert reg.loc["board_rank", "t"] > 3
    assert reg.attrs["r2"] > r2_base


def test_a_board_that_is_pure_noise_earns_nothing():
    """The specification has to be able to say no, or a positive result from it
    means nothing."""
    p = _panel(board_signal=0.0, seed=5)
    rng = np.random.default_rng(1)
    p["p_board"] = rng.permutation(p.p_board.to_numpy())
    reg, _ = pooled.incremental_regression(p)
    assert abs(reg.loc["board_rank", "t"]) < 2.6


def test_season_dummies_come_out_at_zero_on_percentile_ranks():
    """The check that pooling seasons of different pool sizes is sound. If a
    dummy moves, the ranks are not comparable across seasons and every number
    downstream is measuring depth rather than skill."""
    reg, _ = pooled.incremental_regression(_panel())
    dummies = [i for i in reg.index if i.startswith("d_")]
    assert dummies
    assert reg.loc[dummies, "coef"].abs().max() < 1e-6


def test_clustering_by_player_widens_the_standard_error():
    """633 of 1,047 rows are repeat appearances of the same player. Treating
    them as independent is the difference between t = 5.4 and something
    considerably more flattering."""
    p = _panel(n_seasons=6)
    X = pooled._design(p, True)
    y = p.p_truth.to_numpy()
    clustered = pooled.ols_clustered(X, y, p.k)
    independent = pooled.ols_clustered(X, y, pd.Series(np.arange(len(p)), index=p.index))
    assert clustered.loc["board_rank", "se"] > independent.loc["board_rank", "se"]


def test_ols_clustered_recovers_a_known_slope():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    y = 2.5 * x + rng.normal(0, 0.1, 500)
    X = pd.DataFrame({"const": 1.0, "x": x})
    out = pooled.ols_clustered(X, y, pd.Series(np.arange(500)))
    assert out.loc["x", "coef"] == pytest.approx(2.5, abs=0.02)
    assert out.loc["x", "t"] > 50


# =====================================================================
# The blend weight
# =====================================================================
def test_the_sweep_ends_at_pure_market_and_pure_board():
    p = _panel()
    sweep = pooled.blend_sweep(p)
    for season, d in p.groupby("season"):
        assert sweep.loc[season, 0.0] == pytest.approx(
            pooled.spearman(-d.adp_rank, d.actual_vor))
        assert sweep.loc[season, 1.0] == pytest.approx(
            pooled.spearman(-d.model_rank, d.actual_vor))


def test_the_held_out_weight_never_sees_the_season_it_is_scored_on():
    """The one property that makes the chosen weight a result rather than a
    curve fitted to six points and read back to itself."""
    p = _panel(n_seasons=5)
    sweep = pooled.blend_sweep(p)
    loo = pooled.leave_one_season_out(sweep)
    for _, r in loo.iterrows():
        others = sweep.drop(index=r.held_out)
        assert r.w_trained == pytest.approx(float(others.mean(axis=0).idxmax()))
        # and the score reported IS the held-out season's
        assert r.blend_rho == pytest.approx(float(sweep.loc[r.held_out, r.w_trained]))


def test_a_blend_helps_when_both_sources_are_noisy_views_of_the_same_truth():
    sweep = pooled.blend_sweep(_panel(board_signal=0.0, seed=9))
    best = float(sweep.mean(axis=0).idxmax())
    assert 0.0 < best < 1.0


# =====================================================================
# Tilt
# =====================================================================
def test_partial_corr_is_positive_when_the_disagreement_pays():
    p = _panel(board_signal=1.2, seed=2)
    out = pooled.tilt_partial_corr(p, n_boot=60).set_index("scope")
    assert out.loc["ALL", "partial_corr"] > 0.1
    assert out.loc["ALL", "P_positive"] > 0.95


def test_partial_corr_is_indistinguishable_from_zero_on_a_noise_tilt():
    p = _panel(board_signal=0.0, seed=4)
    rng = np.random.default_rng(3)
    p["tilt"] = rng.normal(size=len(p))
    out = pooled.tilt_partial_corr(p, n_boot=200).set_index("scope")
    lo, hi = out.loc["ALL", ["lo", "hi"]]
    assert lo < 0 < hi
