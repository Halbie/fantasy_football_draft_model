"""
rebuild_board.py: Rebuilds a past season's draft board using only what we knew before
that season. pooled.py needs these simulated boards to compare our model to ADP.

How to run it:
    ff-rebuild 2022    # saves output/draft_board_2022_current_code.csv

To keep the future out of an old board, it cuts four things off after the prior season:
1.  The player stats.
2.  The saved team and injury tables.
3.  The seasons used to test and choose the models.
4.  The seasons used to build the rate stats.

The older boards have fewer seasons to choose their models from, so they're slightly less
reliable.
"""
from __future__ import annotations

import argparse
import contextlib
import os

from fantasy_football_draft_model import paths


@contextlib.contextmanager
def truncated_to(through: int, verbose: bool = True):
    """Cuts everything off after one season, then puts it all back when it's done."""
    from fantasy_football_draft_model import artifacts, board as board_mod, data, injuries
    from fantasy_football_draft_model import model, rookie_model, team_context

    say = print if verbose else (lambda *a, **k: None)
    # Moves the test cutoff back if it falls after that season.
    cutoff = min(model.BACKTEST_CUTOFF_LABEL_YEAR, through)

    # Makes versions of each loader that stop at that season.
    def stats_through(*a, **kw):
        kw["through_season"] = through
        return data.load_season_stats(*a, **kw)

    def team_ctx(seasons):
        df = artifacts.load_frame(team_context.ARTIFACT_NAME, None)
        if df is None:
            return None
        return df[df.season <= through].copy() if "season" in df else df

    def injury_feats(_through_season):
        df = artifacts.load_frame(injuries.ARTIFACT_NAME, None)
        if df is None:
            return None
        return df[df.season <= through].copy() if "season" in df else df

    # Saves the originals, then swaps in the new versions.
    saved = {
        "load_season_stats": board_mod.load_season_stats,
        "last_train_season": board_mod.last_train_season,
        "tc": team_context.load_cached_team_context,
        "inj": injuries.load_cached_injury_features,
        "m_cut": model.BACKTEST_CUTOFF_LABEL_YEAR,
        "r_cut": rookie_model.ROOKIE_BACKTEST_CUTOFF_SEASON,
    }
    board_mod.load_season_stats = stats_through
    board_mod.last_train_season = lambda *a, **kw: model.last_train_season(cutoff)
    team_context.load_cached_team_context = team_ctx
    injuries.load_cached_injury_features = injury_feats
    model.BACKTEST_CUTOFF_LABEL_YEAR = cutoff
    rookie_model.ROOKIE_BACKTEST_CUTOFF_SEASON = cutoff
    say(f"  truncated to {through}; model-selection cutoff {cutoff} "
        f"(default {saved['m_cut']}), rate-feature window ends "
        f"{model.last_train_season(cutoff)}")
    # Runs the build, then puts the originals back.
    try:
        yield cutoff
    finally:
        board_mod.load_season_stats = saved["load_season_stats"]
        board_mod.last_train_season = saved["last_train_season"]
        team_context.load_cached_team_context = saved["tc"]
        injuries.load_cached_injury_features = saved["inj"]
        model.BACKTEST_CUTOFF_LABEL_YEAR = saved["m_cut"]
        rookie_model.ROOKIE_BACKTEST_CUTOFF_SEASON = saved["r_cut"]


def rebuild(target: int, refit: bool = True, verbose: bool = True) -> str:
    """Builds the board for one season, using only the seasons before it."""
    from fantasy_football_draft_model import board as board_mod

    through = target - 1
    if verbose:
        print(f"rebuilding the {target} board from data through {through}")

    with truncated_to(through, verbose=verbose):
        inputs = board_mod.load_inputs(verbose=verbose)
        _assert_no_leak(inputs, through)
        board, _extras = board_mod.build_board(inputs, refit=refit, verbose=verbose)

    out = os.path.join(paths.OUT_DIR, f"draft_board_{target}_current_code.csv")
    os.makedirs(paths.OUT_DIR, exist_ok=True)
    board.to_csv(out, index=False)
    if verbose:
        print(f"[wrote {out}]  {len(board)} players")
    return out


def _assert_no_leak(inputs, through: int) -> None:
    """Stops the build if any data from that season or later got in."""
    for attr in ("panel", "full_panel", "stats"):
        frame = getattr(inputs, attr, None)
        if frame is None or "season" not in getattr(frame, "columns", []):
            continue
        latest = int(frame.season.max())
        if latest > through:
            raise SystemExit(
                f"LEAK: inputs.{attr} runs to season {latest}, but this board may "
                f"only see {through}. Do not score this board -- fix the truncation.")
    if getattr(inputs, "latest", through) > through:
        raise SystemExit(
            f"LEAK: inputs.latest is {inputs.latest}, expected {through}.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("season", type=int,
                    help="the season to build a board FOR; everything is cut at season-1")
    ap.add_argument("--no-refit", action="store_true",
                    help="reuse cached fits. They were trained on the full panel, so "
                         "this IS a leak -- smoke tests only, never a scored board")
    args = ap.parse_args()
    if args.no_refit:
        print("!! --no-refit reuses fits trained on later seasons. That is a leak.\n"
              "   Do not score the resulting board.")
    rebuild(args.season, refit=not args.no_refit)


if __name__ == "__main__":
    main()
