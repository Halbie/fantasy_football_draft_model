"""
test_rookie_model.py — unit tests for rookie_model.py: the draft-capital
decay basis, the feature routing, and the two properties that removed
everything else -- a block has to be computable for the INCOMING class, and
the fit has to stay monotone in draft position.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from fantasy_football_draft_model.rookie_model import (
    add_draft_capital_basis,
    backtest_and_train_rookie,
    build_rookie_panel,
    rookie_features_for_position,
    DRAFT_CAPITAL_FEATURES,
    ROOKIE_BASE_FEATURES,
)


# =====================================================================
# Feature routing
# =====================================================================
def test_every_position_gets_exactly_the_draft_capital_block():
    for pos in ["QB", "RB", "WR", "TE"]:
        assert rookie_features_for_position(pos) == list(ROOKIE_BASE_FEATURES)


def test_rookie_features_carry_no_raw_linear_pick_or_round():
    for pos in ["QB", "RB", "WR", "TE"]:
        feats = rookie_features_for_position(pos)
        assert "draft_pick" not in feats
        assert "draft_round" not in feats


def test_no_removed_block_creeps_back_in():
    """College, combine and drafting-team context were each measured and
    removed (see the module docstring). This pins that none of them quietly
    returns through a merge."""
    gone = ["forty", "bench", "vertical", "broad_jump", "cone", "shuttle",
            "primary_dominator_rating", "yprr_proxy", "usage_pass", "usage_rush",
            "pass_comp_pct", "seasons_before_breakout",
            "team_proe", "team_pace", "team_personnel_11_rate", "scheme_changed"]
    for pos in ["QB", "RB", "WR", "TE"]:
        feats = set(rookie_features_for_position(pos))
        assert not (feats & set(gone)), f"{pos} still routes a removed block"
        assert not any(f.endswith("_missing") and f[:-8] in gone for f in feats)


def test_incoming_class_gets_every_column_the_model_was_fit_on():
    """The failure that removed the team-context block: a feature the
    training panel has and `latest_rookie_inputs` cannot produce for a
    season that hasn't happened yet. Any future block has to survive this.
    """
    from fantasy_football_draft_model.rookie_model import latest_rookie_inputs
    bio = pd.DataFrame({
        "player_id": ["r1", "r2"], "pfr_id": ["a", "b"],
        "display_name": ["A", "B"], "position": ["QB", "QB"],
        "draft_year": [2026, 2026], "draft_round": [1, 3], "draft_pick": [4, 70],
        "birth_date": ["2003-01-01", "2003-01-01"], "latest_team": ["LVR", "ARI"],
    })
    pool = latest_rookie_inputs(bio, "QB", 2026)
    missing = [c for c in rookie_features_for_position("QB") if c not in pool.columns]
    assert not missing, f"incoming class is missing trained-on columns: {missing}"
    assert pool[rookie_features_for_position("QB")].notna().all().all()


# =====================================================================
# Draft capital enters as a decay basis, not a linear pick number
# =====================================================================
def test_draft_capital_basis_resolves_the_top_of_the_draft():
    """The whole point of the decay basis: a linear `draft_pick` term makes
    picks 1->10 and 200->210 look like the same amount of information. The
    basis must make the early gap far larger than the late one."""
    picks = pd.DataFrame({"draft_pick": [1.0, 10.0, 200.0, 210.0]})
    out = add_draft_capital_basis(picks)
    assert set(DRAFT_CAPITAL_FEATURES).issubset(out.columns)
    for col in DRAFT_CAPITAL_FEATURES:
        early = abs(out[col].iloc[0] - out[col].iloc[1])
        late = abs(out[col].iloc[2] - out[col].iloc[3])
        assert early > 5 * late, f"{col}: early gap {early:.4f} vs late {late:.4f}"


def test_draft_capital_basis_is_monotone_and_finite_at_the_edges():
    out = add_draft_capital_basis(pd.DataFrame({"draft_pick": [1, 32, 100, 262, 0, np.nan]}))
    real = out.iloc[:4]
    for col in [c for c in DRAFT_CAPITAL_FEATURES if c.startswith("draft_pick_value")]:
        assert real[col].is_monotonic_decreasing
    assert out["log_draft_pick"].iloc[:5].notna().all()
    # pick 0 is clipped to 1 rather than sent to log(0) = -inf
    assert np.isfinite(out["log_draft_pick"].iloc[4])
    # a genuinely missing pick stays missing (callers impute before this runs)
    assert pd.isna(out["log_draft_pick"].iloc[5])


# =====================================================================
# Panel construction
# =====================================================================
def _minimal_rookie_frame(position: str, n: int = 1) -> pd.DataFrame:
    return pd.DataFrame({
        "player_id": [f"p{i}" for i in range(n)],
        "position": [position] * n,
        "season": [2023] * n,
        "rookie_season": [2023] * n,
        "games": [16] * n,
        "draft_round": [1] * n,
        "draft_pick": [10] * n,
        "undrafted": [0] * n,
        "age": [22.0] * n,
        "ppr_ppg_raw": [12.5] * n,
    })


def test_build_rookie_panel_derives_the_basis():
    df = _minimal_rookie_frame("QB")
    bio = pd.DataFrame({"player_id": ["p0"], "pfr_id": ["pfr1"]})
    panel = build_rookie_panel(df, bio, "QB")
    assert len(panel) == 1
    for col in ROOKIE_BASE_FEATURES:
        assert panel[col].notna().all()


def test_build_rookie_panel_ignores_bio_entirely():
    """`bio` is vestigial now that the combine bridge is gone -- passing a
    completely empty one must not change the panel."""
    df = _minimal_rookie_frame("WR", n=3)
    full = build_rookie_panel(df, pd.DataFrame({"player_id": ["p0"], "pfr_id": ["x"]}), "WR")
    empty = build_rookie_panel(df, pd.DataFrame(columns=["player_id", "pfr_id"]), "WR")
    assert len(full) == len(empty) == 3
    pd.testing.assert_series_equal(full["log_draft_pick"], empty["log_draft_pick"])


# =====================================================================
# End-to-end fit
# =====================================================================
def _synthetic_rookie_panel(seed, n=400):
    rng = np.random.default_rng(seed)
    seasons = rng.integers(2008, 2026, n)
    pick = rng.integers(1, 260, n).astype(float)
    ppg = 16.0 * np.exp(-pick / 60.0) + rng.normal(0, 2.5, n)
    return pd.DataFrame({
        "player_id": [f"p{i}" for i in range(n)],
        "position": "WR", "season": seasons, "rookie_season": seasons,
        "games": rng.integers(4, 18, n), "draft_round": 1 + pick // 32,
        "draft_pick": pick, "undrafted": 0, "age": rng.uniform(21, 24, n),
        "ppr_ppg_raw": np.clip(ppg, 0, None),
    })


def test_backtest_and_train_rookie_fits_and_reports_draft_capital_only():
    panel = _synthetic_rookie_panel(seed=1)
    res = backtest_and_train_rookie(panel, pd.DataFrame(columns=["player_id", "pfr_id"]), "WR")
    assert res is not None
    assert res["metrics"]["model_selected"] == "draft_capital_only"
    assert res["features"] == list(ROOKIE_BASE_FEATURES)
    # draft capital genuinely drives this synthetic panel, so the fit should
    # be clearly better than nothing
    assert res["metrics"]["r2_oos"] > 0.3


def test_rookie_predictions_are_monotone_in_draft_position():
    """The one property a draft-capital-only model must have: an earlier
    pick never projects lower than a later one."""
    panel = _synthetic_rookie_panel(seed=4)
    res = backtest_and_train_rookie(panel, pd.DataFrame(columns=["player_id", "pfr_id"]), "WR")
    rows = add_draft_capital_basis(pd.DataFrame({"draft_pick": [1.0, 15.0, 60.0, 150.0, 250.0]}))
    rows["undrafted"] = 0
    rows["age"] = 22.0
    preds = res["model"].predict(rows[res["features"]])
    assert all(a >= b - 1e-9 for a, b in zip(preds, preds[1:])), preds
