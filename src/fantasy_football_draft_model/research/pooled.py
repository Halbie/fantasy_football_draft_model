"""
pooled.py: Tests whether our board knows anything about players that the market
(ADP) doesn't, using six seasons of results (2020 to 2025).

How to run it:
    ff-pooled

On its own, our model lost to ADP in five of the six seasons. However, when
combined with ADP, it outperformed basic ADP in five of the six.

1. First it loads each season's results found by adp_benchmark.py.
2. Then it turns every player ranking into a percentile.
3. It runs a regression that predicts how players finished using both ADP and
   our model.
4. It finds the best weight for blending the two, always testing it on a season it
   wasn't created from.
5. It checks how often our board was right when it disagreed with ADP, and at which
   positions.

I clustered the standard errors by player so that being right or wrong about the
same player every year wouldn't count as new evidence each time.
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

from fantasy_football_draft_model import paths

POSITIONS = ["QB", "RB", "WR", "TE"]


def load_seasons(out_dir: str | None = None) -> pd.DataFrame:
    """Loads every season's results and ranks players within each season."""
    out_dir = out_dir or paths.OUT_DIR
    frames = []
    for path in sorted(glob.glob(os.path.join(out_dir, "adp_vs_model_*_shared.csv"))):
        m = re.search(r"adp_vs_model_(\d{4})_", os.path.basename(path))
        if not m:
            continue
        d = pd.read_csv(path)
        d["season"] = int(m.group(1))
        d["source_file"] = os.path.basename(path)
        n = len(d)
        # A lower number is better for all three of these.
        d["p_market"] = d.adp_rank.rank() / n
        d["p_board"] = d.model_rank.rank() / n
        d["p_truth"] = (-d.actual_vor).rank() / n
        frames.append(d)
    if not frames:
        raise SystemExit(
            f"no scored seasons in {out_dir}.\n"
            "Each one is produced by `ff-benchmark <season> <adp_tsv> <board_csv> <tag>`.")
    return pd.concat(frames, ignore_index=True)


def ols_clustered(X: pd.DataFrame, y: np.ndarray, cluster: pd.Series) -> pd.DataFrame:
    """Runs a linear regression with standard errors clustered by player."""
    # Fits the regression.
    Xv = X.to_numpy(float)
    beta, *_ = np.linalg.lstsq(Xv, y, rcond=None)
    resid = y - Xv @ beta
    XtX_inv = np.linalg.pinv(Xv.T @ Xv)
    # Adds up each player's errors first, so his seasons count together.
    meat = np.zeros((Xv.shape[1], Xv.shape[1]))
    for _, idx in cluster.groupby(cluster).indices.items():
        s_g = Xv[idx].T @ resid[idx]
        meat += np.outer(s_g, s_g)
    # Calculates the standard errors, t-statistics, and p-values.
    G = cluster.nunique()
    cov = XtX_inv @ (meat * (G / max(G - 1, 1))) @ XtX_inv
    se = np.sqrt(np.diag(cov))
    t = beta / np.where(se > 0, se, np.nan)
    r2 = 1.0 - resid.var() / y.var()
    out = pd.DataFrame({"coef": beta, "se": se, "t": t}, index=X.columns)
    out["p"] = 2 * _norm_sf(np.abs(out.t.to_numpy()))
    out.attrs["r2"] = float(r2)
    out.attrs["n_clusters"] = int(G)
    return out


def _norm_sf(z):
    """Finds the area under the normal curve above z."""
    from scipy.special import ndtr
    return 1.0 - ndtr(z)


def _design(pooled: pd.DataFrame, with_board: bool) -> pd.DataFrame:
    """Sets up the regression's inputs: ADP, the season, and our board if you want
    it."""
    X = pd.get_dummies(pooled.season, prefix="d", drop_first=True).astype(float)
    X.insert(0, "const", 1.0)
    X["adp_rank"] = pooled.p_market.to_numpy()
    if with_board:
        X["board_rank"] = pooled.p_board.to_numpy()
    return X


def incremental_regression(pooled: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Predicts how players finished using ADP, then again with our board added."""
    y = pooled.p_truth.to_numpy()
    base = ols_clustered(_design(pooled, False), y, pooled.k)
    full = ols_clustered(_design(pooled, True), y, pooled.k)
    return full, base.attrs["r2"]


def era_check(pooled: pd.DataFrame, split: int = 2023) -> pd.DataFrame:
    """Checks if our board got more or less useful starting in 2023."""
    X = _design(pooled, True).drop(columns=[c for c in _design(pooled, True) if c.startswith("d")])
    post = (pooled.season >= split).astype(float).to_numpy()
    X[f"board_x_post{split}"] = X.board_rank.to_numpy() * post
    X[f"post{split}"] = post
    return ols_clustered(X, pooled.p_truth.to_numpy(), pooled.k)


def spearman(a, b) -> float:
    """Calculates the rank correlation, or how closely two rankings match."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def season_table(pooled: pd.DataFrame) -> pd.DataFrame:
    """Scores ADP, our board, and a 50/50 blend in each season, along with how much
    our board adds to ADP. `t_ols` uses normal standard errors, and `t_robust` uses
    ones that hold up if some players are harder to predict than others."""
    rows = []
    for season, d in pooled.groupby("season"):
        n = len(d)
        truth = d.actual_vor.to_numpy()
        # Uses the saved 50/50 blend if there is one.
        blend = d.blend_rank if "blend_rank" in d else 0.5 * d.model_rank + 0.5 * d.adp_rank
        X = pd.DataFrame({"const": 1.0, "adp_rank": d.adp_rank.rank() / n,
                          "board_rank": d.model_rank.rank() / n})
        y = ((-d.actual_vor).rank() / n).to_numpy()
        rows.append({"season": season, "n": n,
                     "ADP": spearman(-d.adp_rank, truth),
                     "BOARD": spearman(-d.model_rank, truth),
                     "edge": spearman(-d.model_rank, truth) - spearman(-d.adp_rank, truth),
                     "BLEND50": spearman(-blend, truth),
                     "t_ols": _ols_t(X, y, "board_rank"),
                     "t_robust": ols_clustered(X, y, d.k).loc["board_rank", "t"]})
    return pd.DataFrame(rows)


def _ols_t(X: pd.DataFrame, y: np.ndarray, term: str) -> float:
    """Calculates a normal t-statistic for one input."""
    Xv = X.to_numpy(float)
    beta, *_ = np.linalg.lstsq(Xv, y, rcond=None)
    resid = y - Xv @ beta
    s2 = resid @ resid / (len(y) - Xv.shape[1])
    cov = s2 * np.linalg.pinv(Xv.T @ Xv)
    j = list(X.columns).index(term)
    return float(beta[j] / np.sqrt(cov[j, j]))


def blend_sweep(pooled: pd.DataFrame, weights=None) -> pd.DataFrame:
    """Scores every blend weight from 0 (all ADP) to 1 (all our board) in each
    season."""
    weights = np.round(np.arange(0, 1.01, 0.1), 2) if weights is None else weights
    rows = {}
    for season, d in pooled.groupby("season"):
        rows[season] = {w: spearman(-(w * d.model_rank + (1 - w) * d.adp_rank),
                                    d.actual_vor) for w in weights}
    return pd.DataFrame(rows).T


def leave_one_season_out(sweep: pd.DataFrame) -> pd.DataFrame:
    """Picks the best weight using five seasons, then tests it on the sixth. Does
    this once for each season."""
    rows = []
    for season in sweep.index:
        others = sweep.drop(index=season)
        w = float(others.mean(axis=0).idxmax())
        rows.append({"held_out": season, "w_trained": w,
                     "blend_rho": float(sweep.loc[season, w]),
                     "adp_rho": float(sweep.loc[season, 0.0]),
                     "board_rho": float(sweep.loc[season, 1.0])})
    return pd.DataFrame(rows)


def fade_test(pooled: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Looks at every pair of players that our board and ADP put in a different
    order, and finds how often our board was right."""
    rng = np.random.default_rng(seed)
    per_season = {}
    for season, d in pooled.groupby("season"):
        # Finds every pair they disagree on.
        b = d.model_rank.to_numpy()
        a = d.adp_rank.to_numpy()
        v = d.actual_vor.to_numpy()
        disagree = np.sign(b[:, None] - b[None, :]) != np.sign(a[:, None] - a[None, :])
        iu = np.triu(np.ones_like(disagree, dtype=bool), 1) & disagree
        i, j = np.nonzero(iu)
        # Checks if the player our board liked more finished better.
        board_prefers_i = b[i] < b[j]
        board_right = np.where(board_prefers_i, v[i] > v[j], v[j] > v[i])
        per_season[season] = (d.k.to_numpy()[i], d.k.to_numpy()[j], board_right)

    # Combines the seasons.
    keys_i = np.concatenate([v[0] for v in per_season.values()])
    keys_j = np.concatenate([v[1] for v in per_season.values()])
    right = np.concatenate([v[2] for v in per_season.values()])
    players = pd.unique(pooled.k)
    idx = {p: n for n, p in enumerate(players)}
    ii = np.array([idx[k] for k in keys_i])
    jj = np.array([idx[k] for k in keys_j])

    # Repeats this with random groups of players to get a range. Uses players and
    # not pairs, since one player is in many pairs.
    boot = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(players), len(players))
        w = np.bincount(pick, minlength=len(players)).astype(float)
        wt = w[ii] * w[jj]
        boot[b] = np.average(right, weights=wt) if wt.sum() else np.nan
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {"pairs": len(right), "rate": float(right.mean()),
            "lo": float(lo), "hi": float(hi),
            "p_above_half": float(np.nanmean(boot > 0.5))}


def tilt_partial_corr(pooled: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Checks if players do better when our board likes them more than ADP does.
    "Tilt" is how many spots higher our board ranks a player."""
    rng = np.random.default_rng(seed)
    players = pd.unique(pooled.k)
    idx = pd.Series(np.arange(len(players)), index=players)
    rows = []
    for scope in ["ALL"] + POSITIONS:
        d = pooled if scope == "ALL" else pooled[pooled.pos == scope]
        if len(d) < 30:
            continue
        est = _partial(d)
        # Repeats this with random groups of players to get a range.
        member = idx[d.k].to_numpy()
        boot = np.empty(n_boot)
        for b in range(n_boot):
            pick = rng.integers(0, len(players), len(players))
            w = np.bincount(pick, minlength=len(players)).astype(float)
            sel = np.repeat(np.arange(len(d)), w[member].astype(int))
            boot[b] = _partial(d.iloc[sel]) if len(sel) > 10 else np.nan
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        rows.append({"scope": scope, "n": len(d), "partial_corr": est,
                     "lo": lo, "hi": hi, "P_positive": float(np.nanmean(boot > 0))})
    return pd.DataFrame(rows)


def _partial(d: pd.DataFrame) -> float:
    """Finds how tilt relates to how players finished, after taking out what ADP
    already explains."""
    n = len(d)
    x = (d.tilt.rank() / n).to_numpy()
    y = ((-d.actual_vor).rank() / n).to_numpy()
    z = np.column_stack([np.ones(n), (d.adp_rank.rank() / n).to_numpy()])
    rx = x - z @ np.linalg.lstsq(z, x, rcond=None)[0]
    ry = y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    # Flips the sign, so positive means our board was right to disagree.
    return float(-np.corrcoef(rx, ry)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default=None, help="write the report here as well")
    args = ap.parse_args()

    # Loads the seasons.
    pooled = load_seasons()
    seasons = sorted(pooled.season.unique())
    lines: list[str] = []

    def say(s=""):
        print(s)
        lines.append(s)

    say(f"seasons: {', '.join(str(s) for s in seasons)}")
    say(f"files:   {', '.join(sorted(pooled.source_file.unique()))}")

    # Does our board add anything to ADP?
    say("\n" + "=" * 78)
    say("POOLED: rank(realized VOR) ~ ADP rank + board rank, season FE, "
        "SEs clustered by player")
    say("=" * 78)
    reg, r2_base = incremental_regression(pooled)
    say(f"   n = {len(pooled)} player-seasons, {pooled.k.nunique()} distinct players, "
        f"{len(pooled) - pooled.k.nunique()} repeat rows")
    for name, r in reg.iterrows():
        say(f"   {name:<12s} {r.coef:+8.4f}   SE {r.se:6.4f}   t {r.t:+6.2f}   p {r.p:.4f}")
    say(f"   R2  ADP + season FE = {r2_base:.3f}   ->  + board rank = "
        f"{reg.attrs['r2']:.3f}  (delta {reg.attrs['r2'] - r2_base:+.3f})")
    say("\n   Read this, never the univariate rho below: the board LOSES to the market")
    say("   head to head almost every season. It is a correction to the market, not a")
    say("   replacement for it, and that is what the coefficient measures.")

    # How did each season go?
    say("\n" + "=" * 78)
    say("PER-SEASON SUMMARY")
    say("=" * 78)
    st = season_table(pooled)
    say(st.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # What blend weight works best?
    say("\n" + "=" * 78)
    say("BLEND WEIGHT, CHOSEN OUT OF SAMPLE (leave one season out)")
    say("=" * 78)
    sweep = blend_sweep(pooled)
    say("   w = weight on the BOARD rank (w=0 is pure ADP, w=1 is pure board)")
    say("   in-sample Spearman by season:")
    say(sweep.to_string(float_format=lambda v: f"{v:.3f}"))
    say(f"\n   best w on all seasons pooled : {sweep.mean(axis=0).idxmax():.2f}")
    loo = leave_one_season_out(sweep)
    for _, r in loo.iterrows():
        say(f"   trained on the other {len(seasons)-1} -> w = {r.w_trained:.2f}   "
            f"held-out {int(r.held_out)}: blend {r.blend_rho:.3f}  vs ADP {r.adp_rho:.3f}  "
            f"vs board {r.board_rho:.3f}")
    beats_adp = int((loo.blend_rho > loo.adp_rho).sum())
    beats_board = int((loo.blend_rho > loo.board_rho).sum())
    say(f"\n   held-out blend beats pure ADP in {beats_adp}/{len(loo)}, "
        f"pure board in {beats_board}/{len(loo)}")

    # Who was right when they disagreed?
    say("\n" + "=" * 78)
    say("FADE TEST, POOLED, BOOTSTRAPPED BY PLAYER")
    say("=" * 78)
    f = fade_test(pooled, n_boot=args.boot)
    say(f"   pooled disagreeing pairs : {f['pairs']:,}")
    say(f"   board's call was right   : {f['rate']:.1%}")
    say(f"   player-level bootstrap CI: [{f['lo']:.1%}, {f['hi']:.1%}]   "
        f"P(>50%) = {f['p_above_half']:.3f}")
    say("   (players are resampled once and all of their rows move together, so a")
    say("    player the board is repeatedly wrong about counts once, not six times)")

    # Which positions does our board help with?
    say("\n" + "=" * 78)
    say("POOLED BY POSITION: does the board's disagreement with the market pay?")
    say("=" * 78)
    say("   partial corr(tilt, realized VOR | ADP), bootstrapped by PLAYER")
    tp = tilt_partial_corr(pooled, n_boot=args.boot)
    say(tp.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Did anything change starting in 2023?
    say("\n" + "=" * 78)
    say("ERA CHECK: is the incremental signal different before and after 2023?")
    say("=" * 78)
    ec = era_check(pooled)
    for name, r in ec.iterrows():
        say(f"   {name:<18s} {r.coef:+8.4f}   SE {r.se:6.4f}   t {r.t:+6.2f}   p {r.p:.4f}")
    say("   (an interaction indistinguishable from 0 means the edge has not changed")
    say("    across eras -- the seasons are measuring one thing, not two)")

    # Saves the report.
    out = args.out or os.path.join(paths.OUT_DIR, f"pooled_{seasons[0]}_{seasons[-1]}.md")
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\n[wrote {out}]")


if __name__ == "__main__":
    main()
