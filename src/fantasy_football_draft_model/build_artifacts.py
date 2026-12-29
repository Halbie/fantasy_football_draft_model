"""
build_artifacts.py: Builds the two tables (team stats and injuries) that take the longest to make, so the draft
board can just load them each time.

How to run it:
    ff-build                      # builds anything that's missing or out of date
    ff-build --status             # shows what's already built
    ff-build --force              # builds everything again
    ff-build --only team_context  # builds just one


Team stats table includes each team's pace, pass rate, and personnel.
Injuries table tells us each player's injuries by season.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from fantasy_football_draft_model import paths

logger = logging.getLogger(__name__)

HERE = paths.ROOT
ARTIFACT_NAMES = ["team_context", "injuries"]


def _print_status() -> None:
    """Prints what's built and when."""
    from fantasy_football_draft_model import artifacts
    from fantasy_football_draft_model import scheme_data

    print("=" * 78)
    print("DERIVED ARTIFACTS  (data_cache/derived/)")
    print("=" * 78)
    rows = artifacts.status()
    if not rows:
        print("  (none built yet -- run `ff-build`)")
    for r in rows:
        built = r["built_at"] or "unknown"
        extent = f"{r['rows']:,} rows" if r.get("rows") is not None else "—"
        print(f"  {r['name']:<34} {r['size_kb']:>9,.1f} KB  {extent:>12}   built {built}")

    print()
    print("=" * 78)
    print("EXTERNALLY-SOURCED CACHES  (built by their own scripts, not this one)")
    print("=" * 78)
    scheme_path = scheme_data.CSV_PATH
    if os.path.exists(scheme_path):
        import pandas as pd
        n = len(pd.read_csv(scheme_path))
        print(f"  scheme_data.csv                    {n:,} team-seasons")
    else:
        print("  scheme_data.csv                    MISSING -- scheme features will be all-unknown")


def _latest_season() -> int:
    """Finds the newest season we have stats for."""
    global _LATEST
    if _LATEST is None:
        from fantasy_football_draft_model.data import load_season_stats, latest_available_season
        _LATEST = latest_available_season(load_season_stats())
    return _LATEST


_LATEST: int | None = None


def build_team_context(force: bool) -> None:
    """Builds the team stats, unless they're already up to date."""
    from fantasy_football_draft_model import team_context
    from fantasy_football_draft_model.config import DEFAULT_CONFIG

    latest = _latest_season()
    seasons = range(DEFAULT_CONFIG.ingestion.first_season, latest + 1)

    if not force and team_context.load_cached_team_context(seasons) is not None:
        print(f"  team_season_context: already current for {seasons.start}-{latest}, skipping.")
        return

    print(f"  team_season_context: aggregating play-by-play {seasons.start}-{latest}. "
          f"This is the slow one (hundreds of MB of I/O); it only has to happen once.")
    ctx = team_context.build_and_cache_team_context(seasons, force_refresh=force)
    print(f"  team_season_context: built {len(ctx):,} team-season rows.")


def build_injuries(force: bool) -> None:
    """Builds the injury table, unless it's already up to date."""
    from fantasy_football_draft_model import injuries

    latest = _latest_season()
    if not force and injuries.load_cached_injury_features(latest) is not None:
        print(f"  player_season_injury_features: already current through {latest}, skipping.")
        return

    print(f"  player_season_injury_features: aggregating weekly injury reports "
          f"{injuries.FIRST_SEASON}-{latest}.")
    feats = injuries.build_and_cache_injury_features(latest, force_refresh=force)
    print(f"  player_season_injury_features: built {len(feats):,} player-season rows.")


BUILDERS = {
    "team_context": build_team_context,
    "injuries": build_injuries,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true",
                    help="Report what's already built and exit. Spends nothing.")
    ap.add_argument("--force", action="store_true",
                    help="Rebuild from raw data even if the cached artifact looks current. "
                         "Use this when nflverse revises a season already on disk.")
    ap.add_argument("--only", choices=sorted(BUILDERS), default=None,
                    help="Build just one artifact.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    if args.status:
        _print_status()
        return

    # Builds each table, and keeps going if one fails.
    targets = [args.only] if args.only else ARTIFACT_NAMES
    print("=" * 78)
    print(f"BUILDING DERIVED ARTIFACTS: {', '.join(targets)}")
    print("=" * 78)
    failed = []
    for name in targets:
        try:
            BUILDERS[name](args.force)
        except Exception as e:
            logger.error("Failed to build %s: %s", name, e)
            failed.append(name)

    print()
    _print_status()
    if failed:
        print(f"\nFAILED: {', '.join(failed)}. The pipeline will still run, with those "
              f"features filled to their honest all-missing default.", file=sys.stderr)
        sys.exit(1)
    print("\nDone. `ff-board` will now read these instead of rebuilding them.")


if __name__ == "__main__":
    main()
