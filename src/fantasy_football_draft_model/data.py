"""
data.py: Downloads the NFL data that everything is built on.

The data comes from nflverse (https://github.com/nflverse/nflverse-data):
1.  Season stats: every player's regular season stats since 1999.
2.  Player info: birth dates, rookie seasons, and where they were drafted.
3.  Draft picks: every NFL draft pick since 1980.
"""
from __future__ import annotations
import glob
import logging
import os
import time
import urllib.request
from datetime import date
import pandas as pd
from fantasy_football_draft_model.config import DEFAULT_CONFIG
from fantasy_football_draft_model import paths

logger = logging.getLogger(__name__)

CACHE_DIR = paths.CACHE_DIR
os.makedirs(CACHE_DIR, exist_ok=True)

# Loads download settings from config.py.
STATS_BASE = DEFAULT_CONFIG.ingestion.stats_base_url
PLAYERS_URL = DEFAULT_CONFIG.ingestion.players_url
FIRST_SEASON = DEFAULT_CONFIG.ingestion.first_season


def _fetch(
    url: str,
    cache_name: str,
    force: bool = False,
    timeout: float = 30.0,
    max_retries: int = 3,
    backoff_factor: float = 1.0,
) -> str:
    """Downloads a file, or uses a saved copy if it exists."""
    path = os.path.join(CACHE_DIR, cache_name)

    if not force and os.path.exists(path) and os.path.getsize(path) > 0:
        return path

    tmp_path = path + ".tmp"
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as response, open(tmp_path, "wb") as out_file:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    out_file.write(chunk)

            if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
                os.replace(tmp_path, path)
                return path
            else:
                raise RuntimeError(f"Downloaded empty file from {url}")
        except Exception as e:
            last_err = e
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            if attempt < max_retries:
                time.sleep(backoff_factor * (2 ** (attempt - 1)))

    if os.path.exists(path) and os.path.getsize(path) > 0:
        logger.warning(
            "Download failed for %s (%s). Falling back to cached file.",
            cache_name,
            last_err,
        )
        return path

    raise RuntimeError(
        f"Failed to fetch {cache_name} from {url} and no valid cache found: {last_err}"
    ) from last_err


def _current_last_completed_season() -> int:
    """Finds the last season that's completely over. January still counts as part
    of the previous season."""
    today = date.today()
    return today.year - 2 if today.month == 1 else today.year - 1


# Identifies a finished season by the number of games played.
MIN_EXPECTED_GAMES = DEFAULT_CONFIG.ingestion.min_expected_games


def _most_games_played(season_df: pd.DataFrame) -> float:
    """Finds the most games any player played that season. Leaves out the row for
    the whole league, which counts every game."""
    reg = season_df[(season_df["season_type"] == "REG") & season_df["player_id"].notna()]
    return reg["games"].max() if len(reg) else 0


def _stats_cache_key(last: int, explicit_override: bool) -> dict:
    """Lists everything the stats table depends on."""
    from fantasy_football_draft_model import artifacts

    paths = sorted(glob.glob(os.path.join(CACHE_DIR, "stats_player_reg_*.csv")))
    return {
        "files": artifacts.hash_files(*paths),
        "n_files": len(paths),
        "first_season": FIRST_SEASON,
        "through_season": last,
        "explicit_override": explicit_override,
        "min_expected_games": MIN_EXPECTED_GAMES,
    }


def load_season_stats(force_refresh: bool = False, through_season: int | None = None) -> pd.DataFrame:
    """Loads every player's season stats since 1999, regular season only."""
    from fantasy_football_draft_model import artifacts

    last = through_season or _current_last_completed_season()
    explicit_override = through_season is not None

    cache_key = None
    if not force_refresh:
        cache_key = _stats_cache_key(last, explicit_override)
        cached = artifacts.load_object("season_stats", cache_key)
        if cached is not None:
            return cached

    # Downloads each season.
    frames = []
    for season in range(FIRST_SEASON, last + 1):
        url = STATS_BASE.format(season=season)
        cache_name = f"stats_player_reg_{season}.csv"
        try:
            path = _fetch(url, cache_name, force_refresh)
        except Exception as e:
            logger.warning("Skipping season %d due to fetch error: %s", season, e)
            continue
        season_df = pd.read_csv(path, low_memory=False)
        # Checks if the season looks finished. If it doesn't, it downloads the
        # file again, and skips the season if it actually isn't finished.
        max_games = _most_games_played(season_df)
        if pd.notna(max_games) and max_games < MIN_EXPECTED_GAMES:
            if explicit_override:
                logger.warning(
                    "%d REG data tops out at %d games played (expected ~16-17 for a completed season) "
                    "-- looks like a mid-season snapshot. Including it anyway since through_season=%d was passed explicitly.",
                    season,
                    int(max_games),
                    season,
                )
            else:
                if not force_refresh:
                    try:
                        path = _fetch(url, cache_name, force=True)
                        season_df = pd.read_csv(path, low_memory=False)
                        max_games = _most_games_played(season_df)
                    except Exception as e:
                        logger.warning("Failed to re-check season %d from remote: %s", season, e)

                if pd.notna(max_games) and max_games < MIN_EXPECTED_GAMES:
                    logger.warning(
                        "%d REG data tops out at %d games played (expected ~16-17 for a completed season). "
                        "Skipping automatically and purging incomplete cache.",
                        season,
                        int(max_games),
                    )
                    if os.path.exists(path):
                        try:
                            os.remove(path)
                        except OSError:
                            pass
                    continue
        frames.append(season_df)

    if not frames:
        raise RuntimeError(
            "No season files loaded -- check your network connection and "
            "verify that data_cache/ isn't full of empty or corrupted downloads."
        )

    # Combines the seasons.
    df = pd.concat(frames, ignore_index=True)
    df = df[df["season_type"] == "REG"].copy()

    # Saves the finished table.
    artifacts.save_object("season_stats", df,
                          _stats_cache_key(last, explicit_override),
                          note=f"concatenated REG player-seasons {FIRST_SEASON}-{last}")
    return df


def load_player_bio(force_refresh: bool = False) -> pd.DataFrame:
    """Loads each player's birth date, rookie season, draft pick, and team."""
    path = _fetch(PLAYERS_URL, "players.csv", force_refresh)
    df = pd.read_csv(path, low_memory=False)
    keep = ["gsis_id", "pfr_id", "display_name", "position", "birth_date", "rookie_season",
            "last_season", "draft_year", "draft_round", "draft_pick", "latest_team", "status"]
    return df[keep].rename(columns={"gsis_id": "player_id"})


DRAFT_PICKS_URL = "https://github.com/nflverse/nflverse-data/releases/download/draft_picks/draft_picks.csv"


def load_draft_picks(force_refresh: bool = False) -> pd.DataFrame:
    """Loads every draft pick since 1980. This file leaves out undrafted players."""
    path = _fetch(DRAFT_PICKS_URL, "draft_picks.csv", force_refresh)
    df = pd.read_csv(path, low_memory=False)
    keep = ["season", "round", "pick", "position", "college", "age", "gsis_id",
            "pfr_player_id", "pfr_player_name", "team"]
    df = df[keep].rename(columns={
        "season": "draft_year",
        "round": "draft_round",
        "pick": "draft_pick",
        "gsis_id": "player_id",
        "pfr_player_id": "pfr_id",
        "pfr_player_name": "display_name",
        "team": "latest_team",
    })
    # Makes a temporary ID for rookies who don't have an NFL ID in our system yet.
    missing_id = df["player_id"].isna()
    df.loc[missing_id, "player_id"] = "dp_" + df.loc[missing_id, "pfr_id"].astype(str)
    return df


def latest_available_season(stats: pd.DataFrame) -> int:
    """Finds the newest season in the stats."""
    return int(stats["season"].max())


if __name__ == "__main__":
    # Run this file directly to download everything again.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    s = load_season_stats(force_refresh=True)
    b = load_player_bio(force_refresh=True)
    dp = load_draft_picks(force_refresh=True)
    logger.info("season stats: %s, seasons %d-%d", s.shape, s.season.min(), s.season.max())
    logger.info("player bio:   %s", b.shape)
    logger.info("draft picks:  %s, newest draft_year %d", dp.shape, dp.draft_year.max())
    logger.info("Latest completed season in this pull: %d", latest_available_season(s))
