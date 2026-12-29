"""
adp_benchmark.py: Compares a season's generated draft board to that season's real
ADP, using how players actually finished.

How to run it:
    ff-benchmark 2025 data_cache/adp_2025_sharp_ppr.tsv \\
                 output/draft_board_2025_current_code.csv sharp

How it works:
1. First it loads the ADP list and our model's draft board for that season.
2. Then it finds how many points each player really scored, and turns that into VOR.
3. It keeps the players on both lists and ranks them again.

It also reports the players our board missed, so we can figure out why that was.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from fantasy_football_draft_model import paths
from fantasy_football_draft_model.config import STARTERS

# I tested every season as a 12-team league, no matter what size is in config.py.
# That way the results don't change when you change your own league.
BENCHMARK_TEAMS = 12
from fantasy_football_draft_model.market_blend import key as name_key
from fantasy_football_draft_model.valuation import _simulate_replacement_levels

POSITIONS = ["QB", "RB", "WR", "TE"]
BLEND_50 = 0.5


def load_adp(path: str) -> pd.DataFrame:
    """Loads the ADP file."""
    cols = ["name", "pos", "team", "adp", "prev_adp", "delta"]
    d = pd.read_csv(path, sep="\t", header=None, names=cols,
                    engine="python", on_bad_lines="skip")
    d["adp"] = pd.to_numeric(d.adp, errors="coerce")
    d = d.dropna(subset=["adp"])
    # Keeps only fantasy positions, using the first one listed.
    d["pos"] = d.pos.astype(str).str.strip().str.upper().str.split(r"[,/ ]").str[0]
    d = d[d.pos.isin(POSITIONS)].copy()
    d["k"] = d.name.map(name_key)
    d = d.drop_duplicates("k").sort_values("adp").reset_index(drop=True)
    d["adp_rank_all"] = np.arange(1, len(d) + 1)
    return d


def load_board(path: str) -> pd.DataFrame:
    """Loads our board. The order of the file is the ranking, so it stops if the
    file is out of order."""
    b = pd.read_csv(path)
    b = b[b.pos.isin(POSITIONS)].copy()
    b["k"] = b.name.map(name_key)
    b = b.drop_duplicates("k").reset_index(drop=True)
    if not b.vor.is_monotonic_decreasing:
        raise SystemExit(
            f"{os.path.basename(path)} is not in VOR order -- this reads the file's "
            "own ordering as the board's ranking, so an unsorted file would be "
            "scored against a ranking nobody produced.")
    b["model_rank_all"] = np.arange(1, len(b) + 1)
    return b


def realized(season: int, adp: pd.DataFrame, say) -> pd.DataFrame:
    """Finds what every player on the ADP list actually scored, and his VOR."""
    # Loads the season's real stats.
    from fantasy_football_draft_model import data
    stats = data.load_season_stats(through_season=season)
    s = stats[stats.season == season].copy()
    if s.empty:
        raise SystemExit(f"no stat rows for {season} -- has the season finished?")
    s["k"] = s["player_display_name"].map(name_key) if "player_display_name" in s \
        else s["player_name"].map(name_key)
    agg = (s.groupby("k")
             .agg(actual_pts=("fantasy_points_ppr", "sum"), g=("games", "sum"),
                  nflverse_pos=("position", "first"))
             .reset_index())

    # Matches them to the ADP list. Keeps players that nflverse lists at another
    # position, like Travis Hunter at CB.
    out = adp.merge(agg, on="k", how="left")
    rescued = out[(out.actual_pts.notna())
                  & (~out.nflverse_pos.isin(POSITIONS))
                  & (out.actual_pts > 0)]
    if len(rescued):
        say(f"\n>> rescued {len(rescued)} ADP players whose nflverse row is filed "
            f"under a non-skill position:")
        for _, r in rescued.iterrows():
            say(f"     {r['name']:<25s} {r.pos:<3s} ADP {r.adp:6.1f}   "
                f"{season} PPR {r.actual_pts:6.1f}")

    # Lists players with no stats, so you can check that they really didn't play.
    missing = out[out.actual_pts.isna()]
    if len(missing):
        say(f"\n!! {len(missing)} ADP players with NO row in stats_player_reg_{season} "
            f"(treated as 0 points) -- verify these are genuine zeros, not name "
            f"mismatches:")
        for _, r in missing.sort_values("adp").iterrows():
            say(f"     {r['name']:<25s} {r.pos:<3s} ADP {r.adp:6.1f}   key={r.k}")
    out["actual_pts"] = out.actual_pts.fillna(0.0)
    out["g"] = out.g.fillna(0.0)

    # Calculates VOR the same way the board does, using real points.
    frame = out.rename(columns={"actual_pts": "proj_points"})[["pos", "proj_points"]]
    levels = _simulate_replacement_levels(frame, BENCHMARK_TEAMS, STARTERS)
    out["replacement"] = out.pos.map(levels)
    out["actual_vor"] = out.actual_pts - out.replacement
    return out, levels


def build_shared(adp_scored: pd.DataFrame, board: pd.DataFrame) -> pd.DataFrame:
    """Keeps only the players on both lists, and ranks them again."""
    cols = ["k", "model_rank_all", "vor", "proj_points", "pred_ppg", "tier"]
    have = [c for c in cols if c in board.columns]
    m = adp_scored.merge(board[have], on="k", how="inner").copy()
    n = len(m)
    m["model_rank"] = m.model_rank_all.rank(method="first")
    m["adp_rank"] = m.adp.rank(method="first")
    m["blend_rank"] = (BLEND_50 * m.model_rank + (1 - BLEND_50) * m.adp_rank) \
        .rank(method="first")
    # Positive tilt means our board likes him more than ADP does.
    m["tilt"] = m.adp_rank - m.model_rank
    # Ranks how players actually finished.
    m["actual_rank"] = (-m.actual_vor).rank(method="first")
    m["actual_pos_rank"] = m.groupby("pos").actual_pts.rank(ascending=False,
                                                            method="first")
    m["pos_finish"] = m.pos + m.actual_pos_rank.astype(int).astype(str)
    assert n == len(m)
    return m


def spearman(a, b) -> float:
    """Calculates the rank correlation, or how closely two rankings match."""
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def report(season, shared, joined, levels, adp_path, board_path, say):
    """Prints the full report for one season."""
    # Which players did our board miss?
    say("\n" + "=" * 78)
    say("1. COVERAGE")
    say("=" * 78)
    blind = joined[~joined.k.isin(shared.k)]
    total = joined.actual_pts.clip(lower=0).sum()
    say(f"ADP players (QB/RB/WR/TE)         : {len(joined)}")
    say(f"  priced by the board             : {len(shared)}")
    say(f"  invisible to the board          : {len(blind)}  "
        f"({int((blind.adp_rank_all <= 100).sum())} of them inside ADP's top 100)")
    say(f"Realized PPR points in the blind spot: {blind.actual_pts.sum():.0f} "
        f"({blind.actual_pts.sum() / max(total, 1):.1%} of the ADP pool's total)")
    if len(blind):
        say("\nBiggest misses by ADP:")
        for _, r in blind.nsmallest(10, "adp").iterrows():
            say(f"   {r['name']:<22s} {r.pos:<3s} ADP {r.adp:6.1f}   "
                f"{season} PPR {r.actual_pts:6.1f}")
    say(f"\nReplacement level from realized {season} points "
        f"({BENCHMARK_TEAMS}tm, {'/'.join(str(STARTERS.get(p, 0)) for p in POSITIONS)}"
        f"/{STARTERS.get('FLEX', 0)}):")
    say("   " + "   ".join(f"{p} {levels[p]:.0f}" for p in POSITIONS))

    # Which ranking was closer to how players finished?
    say("\n" + "=" * 78)
    say(f"2. RANK ACCURACY vs REALIZED VALUE (shared universe, n={len(shared)})")
    say("=" * 78)
    say(f"{'truth':>20s} {'scope':>5s} {'n':>4s} {'ADP':>6s} {'MODEL':>6s} "
        f"{'edge':>6s} {'BLEND50':>8s}")
    for truth_name, truth_col in [("raw PPR points", "actual_pts"),
                                  ("VOR over replacement", "actual_vor")]:
        for scope in ["ALL"] + POSITIONS:
            d = shared if scope == "ALL" else shared[shared.pos == scope]
            if len(d) < 5:
                continue
            a = spearman(-d.adp_rank, d[truth_col])
            b = spearman(-d.model_rank, d[truth_col])
            bl = spearman(-d.blend_rank, d[truth_col])
            say(f"{truth_name:>20s} {scope:>5s} {len(d):>4d} {a:6.3f} {b:6.3f} "
                f"{b - a:+6.3f} {bl:8.3f}")

    # Does our board add anything to ADP?
    say("\n" + "=" * 78)
    say("3. DOES THE BOARD ADD ANYTHING GIVEN ADP?  "
        "rank(realized VOR) ~ ADP rank + board rank")
    say("=" * 78)
    n = len(shared)
    X = np.column_stack([np.ones(n), shared.adp_rank.rank() / n,
                         shared.model_rank.rank() / n])
    y = ((-shared.actual_vor).rank() / n).to_numpy()
    X0 = X[:, :2]
    def _fit(M):
        b, *_ = np.linalg.lstsq(M, y, rcond=None)
        r = y - M @ b
        return b, r, 1 - r.var() / y.var()
    b0, _, r2_0 = _fit(X0)
    b1, resid, r2_1 = _fit(X)
    s2 = resid @ resid / (n - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
    from scipy.special import ndtr
    say(f"   ADP alone                 : R2 = {r2_0:.3f}")
    say(f"   ADP + board rank          : R2 = {r2_1:.3f}   (delta {r2_1 - r2_0:+.3f})")
    for j, label in [(2, "board-rank coefficient"), (1, "ADP-rank coefficient  ")]:
        t = b1[j] / se[j]
        say(f"   {label}    {b1[j]:+.4f}  SE {se[j]:.4f}  t = {t:+.2f}  "
            f"p = {2 * (1 - ndtr(abs(t))):.4f}")
    say("   (all three rank variables run 1 = best, so a POSITIVE coefficient means:")
    say("    among players the market prices the same, the ones the board ranks")
    say("    higher finished better.)")

    # How many of the top players did each one find?
    say("\n" + "=" * 78)
    say("4. TOP-N PRECISION (hits = finished top-N in realized VOR)")
    say("=" * 78)
    say(f"{'N':>5s} {'ADP':>6s} {'MODEL':>7s} {'edge':>6s} {'BLEND':>7s}")
    for N in (12, 24, 36, 60, 100):
        truth = set(shared.nsmallest(N, "actual_rank").k)
        hits = {c: len(truth & set(shared.nsmallest(N, c).k))
                for c in ("adp_rank", "model_rank", "blend_rank")}
        say(f"{N:>5d} {hits['adp_rank']:>6d} {hits['model_rank']:>7d} "
            f"{hits['model_rank'] - hits['adp_rank']:>+6d} {hits['blend_rank']:>7d}")

    # Which positions does our board like more than ADP does?
    say("\n" + "=" * 78)
    say("5. POSITIONAL TILT")
    say("=" * 78)
    t = shared.groupby("pos").tilt.agg(n="size", mean_tilt="mean", median_tilt="median")
    say(t.to_string(float_format=lambda v: f"{v:.1f}"))
    say("(+ = the board ranks that position higher than the market does; "
        "tilts sum to ~0)")
    say("\nDoes a bigger tilt predict better realized value, controlling for ADP?")
    for scope in ["ALL"] + POSITIONS:
        d = shared if scope == "ALL" else shared[shared.pos == scope]
        if len(d) < 10:
            continue
        r, p = _partial_corr(d)
        say(f"   {scope:<4s} partial corr(tilt, realized VOR | ADP) = {r:+.3f}  "
            f"(p={p:.3f}, n={len(d)})")

    # Where did they disagree the most?
    say("\n" + "=" * 78)
    say("6. THE BOARD'S BIGGEST BETS AGAINST THE MARKET")
    say("=" * 78)
    for label, frame in [("BUYS  -- board higher than market", shared.nlargest(12, "tilt")),
                         ("FADES -- board lower than market", shared.nsmallest(12, "tilt"))]:
        say(f"\n{label}")
        say(f"   {'player':<22s} {'pos':<4s} {'ADP':>5s} {'model':>6s} {'tilt':>6s} "
            f"{season:>9d} {'finish':>8s}")
        for _, r in frame.iterrows():
            say(f"   {r['name']:<22s} {r.pos:<4s} {r.adp_rank:5.0f} {r.model_rank:6.0f} "
                f"{r.tilt:+6.0f} {r.actual_pts:9.1f} {r.pos_finish:>8s}")


def _partial_corr(d: pd.DataFrame):
    """Finds how tilt relates to how players finished, after taking out what ADP
    already explains."""
    from scipy.special import ndtr
    n = len(d)
    x = (d.tilt.rank() / n).to_numpy()
    y = ((-d.actual_vor).rank() / n).to_numpy()
    Z = np.column_stack([np.ones(n), (d.adp_rank.rank() / n).to_numpy()])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    r = -float(np.corrcoef(rx, ry)[0, 1])
    t = r * np.sqrt(max(n - 3, 1) / max(1 - r * r, 1e-12))
    return r, float(2 * (1 - ndtr(abs(t))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("season", type=int)
    ap.add_argument("adp", help="market TSV, e.g. data_cache/adp_2025_sharp_ppr.tsv")
    ap.add_argument("board", help="that season's leak-free board CSV (see ff-rebuild)")
    ap.add_argument("tag", help="a short source label, e.g. ffc / cbs / sharp")
    ap.add_argument("--check", action="store_true",
                    help="compare against the previously scored file instead of "
                         "overwriting it -- the regression test for this script")
    args = ap.parse_args()

    lines: list[str] = []
    def say(s=""):
        print(s)
        lines.append(s)

    say(f"SEASON: {args.season}   ADP: {args.adp}")
    say(f"BOARD : {args.board}")
    # Loads both lists and compares them.
    adp = load_adp(args.adp)
    board = load_board(args.board)
    say(f"        ({len(adp)} skill players in the market file, "
        f"{len(board)} on the board)")

    joined, levels = realized(args.season, adp, say)
    shared = build_shared(joined, board)
    report(args.season, shared, joined, levels, args.adp, args.board, say)

    # Saves the results, or just checks them if you used --check.
    stem = f"adp_vs_model_{args.season}_{args.tag}"
    shared_path = os.path.join(paths.OUT_DIR, f"{stem}_shared.csv")
    if args.check:
        _check(shared_path, shared, say)
    else:
        os.makedirs(paths.OUT_DIR, exist_ok=True)
        shared.to_csv(shared_path, index=False)
        joined.to_csv(os.path.join(paths.OUT_DIR, f"{stem}_joined.csv"), index=False)
        with open(os.path.join(paths.OUT_DIR, f"edge_{args.season}.log"), "w") as f:
            f.write("\n".join(lines) + "\n")
        say(f"\n[wrote {shared_path}]")


def _check(path: str, fresh: pd.DataFrame, say) -> None:
    """Compares a new run to the saved results, to make sure they still match."""
    if not os.path.exists(path):
        raise SystemExit(f"--check: nothing to compare against at {path}")
    old = pd.read_csv(path)
    say("\n" + "=" * 78)
    say(f"CHECK against {os.path.basename(path)}")
    say("=" * 78)
    if len(old) != len(fresh):
        say(f"   !! row count moved: {len(old)} -> {len(fresh)}")
    common = sorted(set(old.k) & set(fresh.k))
    say(f"   {len(common)} players in both, {len(set(old.k) - set(fresh.k))} dropped, "
        f"{len(set(fresh.k) - set(old.k))} added")
    a = old.set_index("k").loc[common]
    b = fresh.set_index("k").loc[common]
    for col in ["adp_rank", "model_rank", "blend_rank", "actual_pts", "actual_vor"]:
        if col not in a or col not in b:
            continue
        d = float((a[col].astype(float) - b[col].astype(float)).abs().max())
        say(f"   {col:<12s} max |diff| {d:.6f}")
    # A rank can move a spot or two because of ties, but the correlations shouldn't
    # change.
    say("")
    for col, label in [("adp_rank", "market"), ("model_rank", "board"),
                       ("blend_rank", "blend50")]:
        ra = spearman(-a[col], a.actual_vor)
        rb = spearman(-b[col], b.actual_vor)
        flag = "" if abs(ra - rb) < 5e-4 else "   <-- MOVED"
        say(f"   rho vs realized VOR, {label:<8s} was {ra:.4f}   now {rb:.4f}{flag}")
    say("\n   A rank difference of one or two spots is tie-breaking. A moved rho is not.")


if __name__ == "__main__":
    main()
