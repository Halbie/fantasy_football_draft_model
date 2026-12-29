"""
pipeline.py: Builds the draft board, then runs all of the tests that show how well the model runs.

How to run it:
    ff-research                      # everything
    ff-research --skip-walk-forward  # skips the slowest test
    ff-research --refit              # fits the models again

It reports:
1.  How accurate the model is on seasons it never trained on. It compares it to assuming each
    player repeats last season.
2.  How accurate it is when it retrains every year.
3.  How often players land between their floor and ceiling.
4.  Which stats matter most at each position.
5.  How the rookie models and tiers look.
6.  Whether our draft board is better than ADP.
"""
from __future__ import annotations

import argparse
import glob
import logging
import os
import re

import numpy as np
import pandas as pd

from fantasy_football_draft_model import valuation
from fantasy_football_draft_model.config import DEFAULT_TEAMS, STARTERS
from fantasy_football_draft_model.features import POSITIONS
from fantasy_football_draft_model.model import (
    BACKTEST_CUTOFF_LABEL_YEAR, run_all_cached, run_all_walk_forward,
)
from fantasy_football_draft_model.board import (
    OUT_DIR, build_board, load_inputs, print_top, save_board,
)
from fantasy_football_draft_model.rookie_model import run_all_rookie_cached

logger = logging.getLogger(__name__)


def report_static_backtest(results: dict) -> pd.DataFrame:
    """Prints how accurate each model is on the test seasons."""
    print(f"\n--- OUT-OF-TIME BACKTEST (train < {BACKTEST_CUTOFF_LABEL_YEAR} label-year, "
          f"test {BACKTEST_CUTOFF_LABEL_YEAR}+) ---")
    for pos in POSITIONS:
        m = results[pos]["metrics"]
        print(f"{pos}:  n_train={m['n_train']:>4}  n_test={m['n_test']:>3}  "
              f"R2={m['r2_oos']:+.3f}   MAE={m['mae_oos']:>5.2f} pts/gm   "
              f"P20/P80 resid=[{m['resid_p20']:>+5.2f}, {m['resid_p80']:>+5.2f}] pts/gm")

    print("\n--- MODEL vs. PERSISTENCE BASELINE (\"next year = this year's PPG\"), same test set ---")
    for pos in POSITIONS:
        m = results[pos]["metrics"]
        flag = "" if m["r2_edge_vs_baseline"] > 0 and m["mae_edge_vs_baseline"] > 0 else "  <-- no edge over naive persistence"
        print(f"{pos}:  model R2={m['r2_oos']:+.3f} vs baseline R2={m['baseline_r2_oos']:+.3f}  "
              f"(edge {m['r2_edge_vs_baseline']:+.3f})   "
              f"model MAE={m['mae_oos']:.2f} vs baseline MAE={m['baseline_mae_oos']:.2f}  "
              f"(edge {m['mae_edge_vs_baseline']:+.2f} pts/gm){flag}")

    print("\n--- MODEL vs. GRADIENT-BOOSTING BENCHMARK (HistGradientBoosting, "
          "same leak-free harness: same blocked CV, weighting, train/test split) ---")
    for pos in POSITIONS:
        m = results[pos]["metrics"]
        flag = "" if m["mae_edge_vs_gbm"] >= 0 else "  <-- GBM beat Ridge on OOS MAE"
        print(f"{pos}:  Ridge R2={m['r2_oos']:+.3f} vs GBM R2={m['gbm_r2_oos']:+.3f}  "
              f"(edge {m['r2_edge_vs_gbm']:+.3f})   "
              f"Ridge MAE={m['mae_oos']:.2f} vs GBM MAE={m['gbm_mae_oos']:.2f}  "
              f"(edge {m['mae_edge_vs_gbm']:+.2f} pts/gm){flag}")

    print("\n--- STACKED ENSEMBLE (Ridge + GBM blended, weight learned from out-of-fold "
          "train predictions, shipped only if it wins the held-out test) ---")
    for pos in POSITIONS:
        m = results[pos]["metrics"]
        oof_note = ""
        if m["ensemble_oof_ridge_mae"] is not None:
            oof_note = (f"  [OOF-train MAE: ridge={m['ensemble_oof_ridge_mae']:.2f} "
                        f"gbm={m['ensemble_oof_gbm_mae']:.2f} blend={m['ensemble_oof_blend_mae']:.2f}]")
        print(f"{pos}:  blend={m['ensemble_blend_weight_ridge']:.2f}*ridge + "
              f"{1 - m['ensemble_blend_weight_ridge']:.2f}*gbm   "
              f"ensemble MAE={m['ensemble_mae_oos']:.2f} pts/gm (held-out)   "
              f"shipped -> {m['shipped_model']}{oof_note}")

    return pd.DataFrame([results[pos]["metrics"] for pos in POSITIONS])


def report_walk_forward(df: pd.DataFrame, results: dict) -> pd.DataFrame:
    """Prints how accurate the model is when it retrains before every season."""
    print("\n--- WALK-FORWARD BACKTEST (expanding window, retrained each year, "
          "scored on that year only) ---")
    print("    (the static backtest above fits ONE model through the cutoff and grades it")
    print("     against every out-of-sample year at once -- this retrains every period and")
    print("     only ever grades the immediate next year, so per-year decay is visible)")
    wf = run_all_walk_forward(df)
    if not len(wf):
        print("No walk-forward folds available for any position (not enough pre-cutoff "
              "history to form >=2 blocked CV folds this early) -- see model.MIN_TRAIN_YEARS.")
        return wf

    for pos in POSITIONS:
        sub = wf[wf.position == pos].sort_values("label_year")
        if not len(sub):
            print(f"{pos}: no walk-forward folds available (not enough pre-cutoff history)")
            continue
        print(f"\n{pos}:")
        for _, r in sub.iterrows():
            flag = "" if r["r2_edge_vs_baseline"] > 0 else "  <-- no edge over persistence this year"
            gbm = ""
            if "gbm_r2" in sub.columns and pd.notna(r.get("gbm_r2")):
                gbm = f"   [GBM R2={r['gbm_r2']:+.3f} MAE={r['gbm_mae']:.2f}]"
            print(f"   {int(r['label_year'])}  (trained {r['train_span']}, "
                  f"n_train={int(r['n_train']):>4})   "
                  f"R2={r['r2']:+.3f} (base {r['baseline_r2']:+.3f})   "
                  f"MAE={r['mae']:>5.2f} (base {r['baseline_mae']:>5.2f}){gbm}{flag}")

    # Compares a model trained once to one that retrains every year, using the same
    # final season.
    print("\n--- STALENESS CHECK: static (fit once, never retrained) vs. walk-forward "
          "(retrained through the prior year), same final out-of-sample year ---")
    for pos in POSITIONS:
        sub = wf[wf.position == pos].sort_values("label_year")
        m = results[pos]["metrics"]
        if not len(sub) or m["final_year"] is None:
            continue
        match = sub[sub["label_year"] == m["final_year"]]
        if not len(match):
            continue
        wf_final = match.iloc[0]
        print(f"{pos}  (year {m['final_year']}, n={m['final_year_n_test']}):  "
              f"static (trained through label_year {BACKTEST_CUTOFF_LABEL_YEAR - 1}) "
              f"R2={m['final_year_r2']:+.3f} MAE={m['final_year_mae']:.2f}   vs.   "
              f"walk-forward (trained through {wf_final['train_span'].split('-')[1]}) "
              f"R2={wf_final['r2']:+.3f} MAE={wf_final['mae']:.2f}")
    return wf


def report_calibration(results: dict) -> pd.DataFrame:
    """Prints how often players landed between their floor and ceiling."""
    print("\n--- CALIBRATION: LEAVE-ONE-YEAR-OUT COVERAGE OF [P20,P80] BAND (target 60%) ---")
    print("    (band refit on all-but-one backtest year each time, coverage measured on")
    print("     the held-out year -- NOT measured on the same residuals P20/P80 came from)")
    rows = []
    for pos in POSITIONS:
        m = results[pos]["metrics"]
        rows.append({"pos": pos, "coverage_target": m["coverage_target"], "n": m["coverage_n"],
                     "covered": m["coverage_covered"], "coverage_rate": m["coverage_rate"],
                     "ci_low": m["coverage_ci_low"], "ci_high": m["coverage_ci_high"]})
        if m["coverage_n"]:
            flag = "" if (m["coverage_ci_low"] <= 0.60 <= m["coverage_ci_high"]) else "  <-- 60% target outside CI"
            print(f"{pos}:  n={m['coverage_n']:>3}  observed={m['coverage_rate']*100:5.1f}%   "
                  f"95% CI=[{m['coverage_ci_low']*100:5.1f}%, {m['coverage_ci_high']*100:5.1f}%]{flag}")
        else:
            print(f"{pos}:  not enough backtest years to compute an out-of-sample calibration check")

    print("\n--- FLOOR/CEILING BAND: CONDITIONAL (per-player quantile regression) vs FLAT ---")
    print("    (pinball loss on the held-out test rows -- the proper scoring rule for a")
    print("     quantile forecast. edge > 0 means the conditional band beat the flat one;")
    print("     valuation.choose_band ships the winner per position, flat on a tie.)")
    for pos in POSITIONS:
        m = results[pos]["metrics"]
        cb = m.get("conditional_band")
        if not cb:
            print(f"{pos}:  no conditional band fit")
            continue
        shipped = valuation.choose_band(m, has_quantile_models=True)
        cov, lo, hi = cb["coverage_rate"], cb["coverage_ci_low"], cb["coverage_ci_high"]
        cal = "" if (lo is not None and lo <= 0.60 <= hi) else "  <-- 60% target outside CI"
        rows_i = next(r for r in rows if r["pos"] == pos)
        rows_i["conditional_coverage"] = cov
        rows_i["pinball_edge_vs_flat"] = cb["pinball_edge_vs_flat"]
        rows_i["shipped_band"] = shipped
        print(f"{pos}:  pinball edge={cb['pinball_edge_vs_flat']:+.4f}   conditional coverage="
              f"{cov * 100:5.1f}% [{lo * 100:.1f}%, {hi * 100:.1f}%]   mean width="
              f"{cb['band_width_mean']:.1f}   -> shipping {shipped.upper()} band{cal}")
    return pd.DataFrame(rows)


def report_coefficients(results: dict) -> pd.DataFrame:
    """Prints the five stats that matter most at each position."""
    print("\n--- TOP REGRESSION DRIVERS (standardized coefficients) ---")
    rows = []
    for pos in POSITIONS:
        print(f"\n{pos} (alpha={results[pos]['alpha']:.2f}):")
        for feat, val in results[pos]["coefs"].head(5).items():
            print(f"   {feat:<22} {val:+.3f}")
            rows.append({"pos": pos, "feature": feat, "coef": round(val, 4)})
    return pd.DataFrame(rows)


def report_rookie_models(rookie_results: dict) -> None:
    """Prints how accurate the rookie models are."""
    print("\n--- ROOKIE PRIOR MODEL (no prior NFL season -- see rookie_model.py for why "
          "this is a genuinely different, lower-evidence model) ---")
    for pos in POSITIONS:
        r = rookie_results[pos]
        if r is None:
            print(f"{pos}: skipped -- not enough historical rookie rows to validate a fit")
            continue
        m = r["metrics"]
        print(f"{pos}:  n_train={m['n_train']:>4}  n_test={m['n_test']:>3}  "
              f"R2={m['r2_oos']:+.3f}   MAE={m['mae_oos']:>5.2f} pts/gm  "
              f"[{m['model_selected']}]")
    print("    (draft capital is the whole model -- college production, combine")
    print("     measurables and drafting-team context were each measured across five")
    print("     train/test cutoffs and removed; see rookie_model.py's docstring)")


def report_tiers(board: pd.DataFrame, extras: dict) -> None:
    """Prints how many tiers each position has."""
    pool = extras.get("tier_pool_size")
    print(f"\n--- TIERS (top {pool} players = the ones who get drafted; minimum gap = "
          "MIN_TIER_GAP_PPG x the tiered pool's median proj_games, and a boundary "
          "must also be an outlier against the gaps around it) ---")
    for pos in POSITIONS:
        sub = board[(board.pos == pos) & (board.tier > 0)]
        if not len(sub):
            print(f"{pos}: no players in the draftable pool")
            continue
        n_tiers = int(sub["tier"].max())
        biggest = int(sub.groupby("tier").size().max())
        bnd = extras['tier_gaps'][pos]
        print(f"{pos}: min gap {bnd['min_gap']:>4.1f} / max spread {bnd['max_spread']:>4.1f} pts   "
              f"{n_tiers} tiers over {len(sub)} draftable players "
              f"(biggest {biggest}, {len(sub) / n_tiers:.1f} avg)   "
              f"[projection error for scale: "
              f"resid_std={extras['resid_std_by_pos'][pos]:.2f} pts/gm]")
    print("Tiers on the BLENDED board are recomputed in blend order "
          "(market_blend.add_blend_rank) and will differ from these.")


def report_market_edge() -> pd.DataFrame:
    """Tests if our board adds anything to ADP, using every season we've scored. This is
    a shorter version of pooled.py."""
    print("\n" + "=" * 70)
    print("DOES THE BOARD ADD SIGNAL THE MARKET DOESN'T ALREADY HAVE?")
    print("(regression on every season we've scored)")
    print("=" * 70)

    # Loads the scored seasons.
    paths = sorted(glob.glob(f"{OUT_DIR}/adp_vs_model_*_shared.csv"))
    if not paths:
        print("\nNo scored seasons in output/ -- this report needs at least one")
        print("adp_vs_model_<season>_shared.csv, produced by scoring a past season's")
        print("board against that season's real ADP and realized VOR.")
        return pd.DataFrame()

    frames = []
    for path in paths:
        m = re.search(r"adp_vs_model_(\d{4})_", os.path.basename(path))
        if not m:
            continue
        d = pd.read_csv(path)
        d["season"] = int(m.group(1))
        n = len(d)
        # Turns ranks into percentiles so seasons of different sizes match up.
        d["p_market"] = d.adp_rank.rank() / n
        d["p_board"] = d.model_rank.rank() / n
        d["p_truth"] = (-d.actual_vor).rank() / n
        frames.append(d[["season", "k", "pos", "p_market", "p_board", "p_truth"]])
    pooled = pd.concat(frames, ignore_index=True)
    seasons = sorted(pooled.season.unique())
    print(f"\nSeasons scored: {', '.join(str(s) for s in seasons)}   "
          f"({len(pooled)} player-seasons, {pooled.k.nunique()} distinct players)")

    # Runs the regression with ADP, then again with our board added.
    X0 = pd.get_dummies(pooled.season, prefix="yr", drop_first=True).astype(float)
    X0.insert(0, "const", 1.0)
    X0["p_market"] = pooled.p_market.to_numpy()
    X1 = X0.copy()
    X1["p_board"] = pooled.p_board.to_numpy()
    y = pooled.p_truth.to_numpy()

    def ols(X):
        Xv = X.to_numpy(float)
        beta, *_ = np.linalg.lstsq(Xv, y, rcond=None)
        resid = y - Xv @ beta
        r2 = 1.0 - resid.var() / y.var()
        return beta, resid, r2, Xv

    b0, _, r2_0, _ = ols(X0)
    b1, resid, r2_1, Xv = ols(X1)

    # Clusters the standard errors by player, since most players show up in several
    # seasons.
    XtX_inv = np.linalg.pinv(Xv.T @ Xv)
    meat = np.zeros((Xv.shape[1], Xv.shape[1]))
    for _, idx in pooled.groupby("k").indices.items():
        Xg, ug = Xv[idx], resid[idx]
        s_g = Xg.T @ ug
        meat += np.outer(s_g, s_g)
    G = pooled.k.nunique()
    scale = G / max(G - 1, 1)
    cov = XtX_inv @ (meat * scale) @ XtX_inv
    j = list(X1.columns).index("p_board")
    coef, se = b1[j], float(np.sqrt(cov[j, j]))
    t = coef / se if se else float("nan")

    print(f"\n  market rank alone            R2 = {r2_0:.3f}")
    print(f"  market rank + board rank     R2 = {r2_1:.3f}")
    print(f"\n  board_rank coefficient {coef:+.3f}  (SE {se:.3f} clustered by player, "
          f"{G} clusters)")
    print(f"  t = {t:+.2f}")
    if abs(t) > 2.58:
        print("\n  The board carries signal the market does not. That is the result this")
        print("  project actually has, and the only one that survived six seasons.")
    else:
        print("\n  Not distinguishable from zero on the seasons scored so far.")
    print("\n  Read this, never the univariate rho: the board LOSES to the market")
    print("  head-to-head at almost every season. It is a correction to the market,")
    print("  not a replacement for it. See docs/results.md for the full study.")

    out = pd.DataFrame([{"n_player_seasons": len(pooled), "n_players": G,
                         "seasons": ",".join(str(s) for s in seasons),
                         "r2_market_only": r2_0, "r2_with_board": r2_1,
                         "board_coef": coef, "board_se_clustered": se, "board_t": t}])
    return out


def main() -> None:
    # Reads the options you typed.
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teams", type=int, default=DEFAULT_TEAMS)
    ap.add_argument("--refit", action="store_true",
                    help="Ignore cached model fits and refit everything.")
    ap.add_argument("--skip-walk-forward", action="store_true",
                    help="Skip the per-year retrain-and-score decay curve.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    os.makedirs(OUT_DIR, exist_ok=True)
    starters = dict(STARTERS)

    print("=" * 70)
    print("FANTASY FOOTBALL DRAFT MODEL: real nflverse data, out-of-time backtested regression")
    print("=" * 70)

    # Loads the data and fits the models.
    inputs = load_inputs()
    results = run_all_cached(inputs.df, refit=args.refit, n_jobs=1, say=print)
    rookie_results = run_all_rookie_cached(inputs.df, inputs.bio, refit=args.refit, say=print)

    # Runs each report.
    report_static_backtest(results).to_csv(f"{OUT_DIR}/backtest_metrics.csv", index=False)

    if not args.skip_walk_forward:
        wf = report_walk_forward(inputs.df, results)
        if len(wf):
            wf.to_csv(f"{OUT_DIR}/walk_forward_backtest.csv", index=False)

    report_calibration(results).to_csv(f"{OUT_DIR}/calibration.csv", index=False)
    report_coefficients(results).to_csv(f"{OUT_DIR}/model_coefficients.csv", index=False)

    # Builds the draft board.
    print(f"\n--- PROJECTING SEASON {inputs.target_season} FROM {inputs.latest} ACTUALS ---")
    print("\n--- NEXT-SEASON-GAMES MODEL (candidates validated leave-one-season-out; "
          "age-only bucket lookup is the incumbent each must beat) ---")
    board, extras = build_board(inputs, results, rookie_results, teams=args.teams,
                                 starters=starters, refit=args.refit)
    for pos in POSITIONS:
        m = extras["age_games_model"][pos]
        mae = f"{m['cv_mae']:.2f} games" if m["cv_mae"] is not None else "n/a (insufficient data, used global median)"
        print(f"{pos}: {m['k']} age buckets  leave-one-season-out MAE={mae}")

    report_rookie_models(rookie_results)
    report_tiers(board, extras)

    path = save_board(board, inputs.latest)
    print(f"\nSaved {len(board)} projected players -> {path}")
    print_top(board)

    edge = report_market_edge()
    if len(edge):
        edge.to_csv(f"{OUT_DIR}/market_edge.csv", index=False)

    for w in inputs.warnings:
        print(f"\nNOTE: {w}")


if __name__ == "__main__":
    main()
